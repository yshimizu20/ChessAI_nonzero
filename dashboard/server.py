"""Local game dashboard server (tasks/todo_dashboard.md §4).

    python -B -m dashboard.server [--port 8321] [--device cpu|mps] [--no-browser]

Run from the repo root. Stdlib only: a ThreadingHTTPServer serves
dashboard/index.html and a few JSON routes; ONE worker thread plays the
queued games with dashboard.engine. Every game lives in GAMES, a dict in this
process, and is gone when the process exits: nothing is written anywhere
(-B keeps Python from writing bytecode; responses are no-store).

Routes
    GET    /                         index.html
    GET    /api/models               checkpoints under runs/ that load as ChessModel/PolicyModel
    GET    /api/device               {available, default}
    GET    /api/games                job list
    POST   /api/games                queue a game (JSON GameCfg) -> {id}
    GET    /api/games/<id>?since=N   status + record (plies[N:])
    POST   /api/games/<id>/stop      stop after the current search
    DELETE /api/games/<id>           stop and forget
"""

import argparse
import glob
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import torch

import match
from chess_engine.model.model import ChessModel, PolicyModel, is_policy_only, value_head_shape
from dashboard import engine

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = "runs"

# ---- model catalog -------------------------------------------------------

_REF_POLICY = PolicyModel().state_dict()
_REF_VALUE_KEYS = set(ChessModel(verbose=False).state_dict()) - set(_REF_POLICY)
_ref_value_cache = {}  # (value_channels, value_hidden) -> reference state_dict
_catalog_cache = {}  # path -> (mtime, entry or None)


def _shapes_match(sd, ref):
    return all(k in sd and hasattr(sd[k], "shape") and tuple(sd[k].shape) == tuple(v.shape)
               for k, v in ref.items())


def _classify(path):
    """Catalog entry for a .pth, or None when play.load_model could not load
    it as a ChessModel/PolicyModel (optimizer states, other trunk geometries,
    a malformed head): every key and shape must equal the reference module's."""
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        return None
    if not isinstance(sd, dict) or not _shapes_match(sd, _REF_POLICY):
        return None
    if is_policy_only(sd):
        if set(sd) != set(_REF_POLICY):
            return None
    else:
        try:
            geom = value_head_shape(sd)  # (channels, hidden): wider heads load too
            ref = _ref_value_cache.get(geom)
            if ref is None:
                ref = _ref_value_cache[geom] = ChessModel(
                    verbose=False, value_channels=geom[0], value_hidden=geom[1]).state_dict()
        except Exception:
            return None
        if set(sd) != set(ref) or not _shapes_match(sd, ref):
            return None
    rel = os.path.relpath(path, RUNS_DIR)
    parts = rel.split(os.sep)
    return dict(path=path, label=rel[:-len(".pth")], group="/".join(parts[:-1]),
                has_value_head=not is_policy_only(sd))


def model_catalog():
    entries = []
    for path in sorted(glob.glob(os.path.join(RUNS_DIR, "**", "*.pth"), recursive=True)):
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        cached = _catalog_cache.get(path)
        if cached is None or cached[0] != mtime:
            cached = (mtime, _classify(path))
            _catalog_cache[path] = cached
        if cached[1] is not None:
            entries.append(dict(cached[1], mtime=mtime))
    return entries


# ---- devices and model cache -------------------------------------------

def available_devices():
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


_models = {}  # (path, device, cpu_freeze) -> module, for the process lifetime


def get_model(path, device, cpu_freeze):
    key = (path, device, bool(cpu_freeze))
    if key not in _models:
        from play import load_model  # play.py resolves CHECKPOINT_DIR at import: keep it lazy
        _models[key] = load_model(path, torch.device(device), inference=bool(cpu_freeze))
    return _models[key]


# ---- jobs ----------------------------------------------------------------

GAMES = {}  # id -> job dict; guarded by LOCK
LOCK = threading.Lock()
JOBS = queue.Queue()
_next_id = [0]

SIDE_FIELDS = dict(model=str, engine=str, sims=int, c_puct=float, prior_temp=float,
                   dirichlet_eps=float, dirichlet_alpha=float, temperature=float,
                   tree_reuse=bool, repetition_draws=bool, prior_reshape=(float, type(None)),
                   value_model=(str, type(None)))
SIDE_DEFAULTS = dict(engine="mcts", sims=100, c_puct=1.5, prior_temp=1.0, dirichlet_eps=0.0,
                     dirichlet_alpha=0.3, temperature=0.0, tree_reuse=True,
                     repetition_draws=True, prior_reshape=None, value_model=None)
GAME_DEFAULTS = dict(open_plies=0, seed=0, max_plies=300, device="cpu", cpu_freeze=True)
MIN_TEMP = 1e-3
MAX_SEED = 2**63 - 1  # torch.Generator.manual_seed's range (and random.Random is happy)


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_side(raw, name, catalog):
    """Normalised side cfg or raise ValueError with a user-facing message."""
    if not isinstance(raw, dict):
        raise ValueError(f"{name}: must be an object")
    cfg = dict(SIDE_DEFAULTS)
    cfg.update({k: raw[k] for k in SIDE_FIELDS if k in raw})
    if "model" not in cfg:
        raise ValueError(f"{name}: model is required")
    for k, typ in SIDE_FIELDS.items():
        v = cfg[k]
        is_float = typ is float or (isinstance(typ, tuple) and float in typ)
        if is_float and isinstance(v, int) and not isinstance(v, bool):
            cfg[k] = v = float(v)  # JSON "1.0" arrives as int 1
        if typ is int and isinstance(v, bool) or not isinstance(v, typ):
            raise ValueError(f"{name}.{k}: wrong type")
    if cfg["engine"] not in engine.ENGINES:
        raise ValueError(f"{name}.engine: must be one of {engine.ENGINES}")
    entry = catalog.get(cfg["model"])
    if entry is None:
        raise ValueError(f"{name}.model: not in the catalog")
    mcts = cfg["engine"] == "mcts"
    if mcts and not entry["has_value_head"]:
        raise ValueError(f"{name}: {entry['label']} is policy-only; mcts needs a value head")
    if cfg["sims"] < 1:
        raise ValueError(f"{name}.sims: must be >= 1")
    for k in ("c_puct", "prior_temp", "dirichlet_eps", "dirichlet_alpha", "temperature"):
        if not _finite(cfg[k]):
            raise ValueError(f"{name}.{k}: must be a finite number")
    # floors keep logits / T finite in float32 (a 1e-300 temperature underflows)
    if cfg["prior_temp"] < MIN_TEMP:
        raise ValueError(f"{name}.prior_temp: must be >= {MIN_TEMP}")
    if cfg["dirichlet_alpha"] < MIN_TEMP:
        raise ValueError(f"{name}.dirichlet_alpha: must be >= {MIN_TEMP}")
    if not 0 <= cfg["dirichlet_eps"] <= 1:
        raise ValueError(f"{name}.dirichlet_eps: must be in [0, 1]")
    if cfg["temperature"] != 0 and not MIN_TEMP <= cfg["temperature"]:
        raise ValueError(f"{name}.temperature: must be 0 or >= {MIN_TEMP}")
    if cfg["prior_reshape"] is not None:
        if not mcts:
            raise ValueError(f"{name}.prior_reshape: mcts only")
        if not _finite(cfg["prior_reshape"]):
            raise ValueError(f"{name}.prior_reshape: must be a finite number")
    if cfg["value_model"] is not None:
        if not mcts:
            raise ValueError(f"{name}.value_model: mcts only")
        ventry = catalog.get(cfg["value_model"])
        if ventry is None:
            raise ValueError(f"{name}.value_model: not in the catalog")
        if not ventry["has_value_head"]:
            raise ValueError(f"{name}.value_model: {ventry['label']} has no value head")
    cfg["model_label"] = entry["label"]
    cfg["value_label"] = catalog[cfg["value_model"]]["label"] if cfg["value_model"] else None
    return cfg


def validate_game(raw):
    if not isinstance(raw, dict):
        raise ValueError("body must be a JSON object")
    catalog = {e["path"]: e for e in model_catalog()}
    cfg = dict(GAME_DEFAULTS)
    cfg.update({k: raw[k] for k in GAME_DEFAULTS if k in raw})
    cfg["white"] = validate_side(raw.get("white"), "white", catalog)
    cfg["black"] = validate_side(raw.get("black"), "black", catalog)
    for k in ("open_plies", "seed", "max_plies"):
        if not isinstance(cfg[k], int) or isinstance(cfg[k], bool):
            raise ValueError(f"{k}: must be an integer")
    if cfg["open_plies"] < 0:
        raise ValueError("open_plies: must be >= 0")
    if not -MAX_SEED - 1 <= cfg["seed"] <= MAX_SEED:
        raise ValueError("seed: out of range")
    if cfg["max_plies"] < 1:
        raise ValueError("max_plies: must be >= 1")
    if cfg["device"] not in available_devices():
        raise ValueError(f"device: must be one of {available_devices()}")
    cfg["cpu_freeze"] = bool(cfg["cpu_freeze"])
    return cfg


def _summary(cfg):
    def one(s):
        txt = s["model_label"]
        txt += f" · {s['engine']}"
        if s["engine"] == "mcts":
            txt += f" {s['sims']}"
        return txt
    return dict(white=one(cfg["white"]), black=one(cfg["black"]))


def submit_game(cfg):
    with LOCK:
        _next_id[0] += 1
        gid = _next_id[0]
        GAMES[gid] = dict(id=gid, status="queued", cfg=cfg, summary=_summary(cfg), plies=[],
                          result=None, ending=None, error=None, total_ms=None,
                          created=time.time(), started=None, finished=None, stop=False)
    JOBS.put(gid)
    return gid


def _public_cfg(cfg):
    """The cfg as submitted, without model modules."""
    out = dict(cfg)
    for colour in ("white", "black"):
        out[colour] = {k: v for k, v in cfg[colour].items() if k not in ("model",)}
    return out


def snapshot(gid, since=0):
    """A copy of the job for JSON, taken under the lock; None if unknown."""
    with LOCK:
        job = GAMES.get(gid)
        if job is None:
            return None
        return dict(id=gid, status=job["status"], summary=job["summary"],
                    cfg=_public_cfg(job["cfg"]), plies=list(job["plies"][since:]),
                    plies_done=len(job["plies"]), since=since, result=job["result"],
                    ending=job["ending"], error=job["error"], total_ms=job["total_ms"],
                    created=job["created"], started=job["started"], finished=job["finished"])


def job_list():
    with LOCK:
        return [dict(id=j["id"], status=j["status"], summary=j["summary"],
                     plies_done=len(j["plies"]), result=j["result"], ending=j["ending"],
                     error=j["error"], created=j["created"], started=j["started"],
                     finished=j["finished"], total_ms=j["total_ms"],
                     last_san=j["plies"][-1]["san"] if j["plies"] else None,
                     device=j["cfg"]["device"])
                for j in sorted(GAMES.values(), key=lambda j: j["id"])]


def _set(gid, **fields):
    with LOCK:
        job = GAMES.get(gid)
        if job is not None:
            job.update(fields)
        return job is not None


def _should_stop(gid):
    with LOCK:
        job = GAMES.get(gid)
        return job is None or job["stop"]


def run_job(gid):
    with LOCK:
        job = GAMES.get(gid)
        if job is None or job["stop"]:  # deleted or stopped while queued
            if job is not None:
                job.update(status="stopped", finished=time.time(), ending="STOPPED", result="*")
            return
        cfg = job["cfg"]
        job.update(status="loading", started=time.time())
    try:
        dev, freeze = cfg["device"], cfg["cpu_freeze"]
        sides = {}
        for colour in ("white", "black"):
            s = cfg[colour]
            opts = {k: s[k] for k in engine.SIDE_DEFAULTS if k in s and k != "value_model"}
            opts["value_model"] = (get_model(s["value_model"], dev, freeze)
                                   if s["value_model"] else None)
            sides[colour] = engine.side(get_model(s["model"], dev, freeze), **opts)
        opening = match.random_opening(cfg["seed"], cfg["open_plies"])
        if not _set(gid, status="running"):
            return

        def on_ply(rec):
            with LOCK:
                job = GAMES.get(gid)
                if job is not None:
                    job["plies"].append(rec)

        rec = engine.play_recorded_game(
            sides["white"], sides["black"], dev, opening, cfg["max_plies"], seed=cfg["seed"],
            on_ply=on_ply, should_stop=lambda: _should_stop(gid))
        _set(gid, status="stopped" if rec["ending"] == "STOPPED" else "done",
             result=rec["result"], ending=rec["ending"], total_ms=rec["total_ms"],
             finished=time.time())
    except Exception as exc:  # one bad job must not kill the only worker
        _set(gid, status="error", error=f"{type(exc).__name__}: {exc}",
             traceback=traceback.format_exc(), finished=time.time())


def worker():
    torch.set_num_threads(1)  # as match._init_worker: no OpenMP spin, arena numerics
    while True:
        gid = JOBS.get()
        try:
            run_job(gid)
        except Exception:  # pragma: no cover - run_job already catches
            traceback.print_exc()


# ---- HTTP ---------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "chess-dashboard/1"

    def log_message(self, fmt, *args):  # quiet: one line per request is noise here
        pass

    def _send(self, status, body, content_type="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            return json.loads(raw or b"null")
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}")

    def _error(self, status, message):
        self._send(status, dict(error=message))

    def _game_id(self, parts):
        try:
            return int(parts[2])
        except (IndexError, ValueError):
            return None

    def do_GET(self):
        url = urlparse(self.path)
        parts = url.path.strip("/").split("/")
        if url.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as fh:
                return self._send(HTTPStatus.OK, fh.read(), "text/html; charset=utf-8")
        if url.path == "/api/models":
            return self._send(HTTPStatus.OK, model_catalog())
        if url.path == "/api/device":
            devs = available_devices()
            return self._send(HTTPStatus.OK, dict(available=devs, default=DEFAULT_DEVICE[0]))
        if url.path == "/api/games":
            return self._send(HTTPStatus.OK, job_list())
        if parts[:2] == ["api", "games"] and len(parts) == 3:
            gid = self._game_id(parts)
            since = parse_qs(url.query).get("since", ["0"])[0]
            try:
                since = max(0, int(since))
            except ValueError:
                return self._error(HTTPStatus.BAD_REQUEST, "since must be an integer")
            snap = snapshot(gid, since) if gid is not None else None
            if snap is None:
                return self._error(HTTPStatus.NOT_FOUND, "no such game")
            return self._send(HTTPStatus.OK, snap)
        self._error(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self):
        parts = urlparse(self.path).path.strip("/").split("/")
        if parts == ["api", "games"]:
            try:
                cfg = validate_game(self._json_body())
            except ValueError as exc:
                return self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return self._send(HTTPStatus.CREATED, dict(id=submit_game(cfg)))
        if parts[:2] == ["api", "games"] and len(parts) == 4 and parts[3] == "stop":
            gid = self._game_id(parts)
            with LOCK:
                job = GAMES.get(gid)
                if job is None:
                    return self._error(HTTPStatus.NOT_FOUND, "no such game")
                if job["status"] in ("queued", "loading", "running"):
                    job["stop"] = True
                    if job["status"] == "running":
                        job["status"] = "stopping"
            return self._send(HTTPStatus.OK, dict(ok=True))
        self._error(HTTPStatus.NOT_FOUND, "not found")

    def do_DELETE(self):
        parts = urlparse(self.path).path.strip("/").split("/")
        if parts[:2] == ["api", "games"] and len(parts) == 3:
            gid = self._game_id(parts)
            with LOCK:
                job = GAMES.pop(gid, None)  # the worker sees the missing id and stops
            if job is None:
                return self._error(HTTPStatus.NOT_FOUND, "no such game")
            return self._send(HTTPStatus.OK, dict(ok=True))
        self._error(HTTPStatus.NOT_FOUND, "not found")


DEFAULT_DEVICE = ["cpu"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8321)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"],
                        help="default device offered by the form")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True  # belt and braces with -B: later imports write nothing
    if not os.path.isdir(RUNS_DIR):
        parser.error(f"{RUNS_DIR}/ not found: run from the repo root")
    if args.device not in available_devices():
        parser.error(f"--device {args.device} is not available here")
    DEFAULT_DEVICE[0] = args.device

    threading.Thread(target=worker, name="game-worker", daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    url = f"http://{args.host}:{args.port}/"
    print(f"dashboard at {url}  (Ctrl-C to quit; games live in memory only)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
