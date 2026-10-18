"""Continuous self-play loop, stage 1: moving generator + replay buffer + incremental update.

Plan: tasks/todo_continuous_loop.md (Rev 2) in the main checkout. Generation k = 1..N:

  1. generate  selfplay_gen.py with gen_{k-1} (gen_0 = gen_03): 25,000 games, 100 sims,
               gen_08's exact settings (MPS lockstep 64, 8 workers, chunk 625), seed
               400000 + 1000k -> <out>/gen_k/selfplay
  2. buffer    the selfplay dirs of the last 12 generations (buffer_dirs). Seeded with
               gen_07/selfplay and gen_08/selfplay as generations -1 and 0. Nothing is
               copied. Never in any training sample: the fixed holdout (10 parts of
               gen_08/selfplay, <out>/holdout_parts.json, written once) and every
               generation's "newest" holdout (its own parts 0-1, <out>/newest_parts.json).
  3. train     expert_train.py from gen_{k-1}: a 2M-position two-stage sample of the buffer
               (two_stage_sample), one epoch, lr 1e-4, --export final (no hidden gate),
               evaluated on <out>/holdout and <out>/gen_k/holdout_newest
  4. monitor   recorded only, never decides who generates:
               M1 MCTS 100 sims vs the Stockfish ladder, 1000 games at three fixed levels
                  (ladder_levels), fit_free elo50 +- SE (fit_elo fallback, flagged)
               M2 raw policy on the ladder 0:fixed:1320,..,1720:1000
               M3 value 1-ply vs gen_03, 500 games;  M4 MCTS 100 sims vs gen_03, 500 games
               M5 the generator's prior on 10K of gen_k's own states (expert_train diag)
               -> <out>/gen_k/monitor.json, <out>/summary.md regenerated
  5. gen_k generates generation k+1. No gate.

Generation 0 runs M1..M4 on gen_03 itself. At generation 6 only, the driver stops if the
WLS slope of M1 over generations 0..6 has slope + 2 SE < -10 Elo/gen (collapse_stop).

Profiles (--profile): rev2 (default) is the design above. matched40k is plan Rev 3,
gen_08's data budget with a moving generator: 4 generations x 10,000 games, seed
700000 + 1000k, buffer = this run's own generations only (no seed windows, no newest-part
exclusion), training = one pass over every buffer position (sample = buffer size),
per-generation monitors M3 + M5 only, no generation 0, no collapse stop; after the last
generation: (a) MCTS 100 sims vs gen_03, 1000 games, seed 710000 (the gate: PASS iff
Elo - 2 SE > 0), (b) the same vs gen_08, seed 720000, (c) M1 on the 1940/2040/2140
ladder -> <out>/gen_N/final/final.json and summary.md.

Usage:
    python -m chess_engine.continuous_loop run --out runs/default/expert_iter/cont --generations 12
    python -m chess_engine.continuous_loop run --profile matched40k \
        --out runs/default/expert_iter/cont40k --generations 4
    python -m chess_engine.continuous_loop run --out ... --generations 0   # generation 0 only
    python -m chess_engine.continuous_loop summary --out ...               # rebuild summary.md
    python -m chess_engine.continuous_loop --test                          # the unit tests

Resumable at step granularity: <out>/state.json (LoopState) records each finished step;
a rerun skips them. Self-play resumes per part, sf_elo per game; match and diag rerun.
Every step logs to <out>/gen_k/<step>.log with a command header, uptime stamps and an
EXIT line. A failed step stops the driver (exit 1); rerun the same command to retry.

This module imports no torch at module level: expert_train imports two_stage_sample.
"""

import argparse
import datetime
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERT = os.path.join(ROOT, "runs", "default", "expert_iter")
GEN03 = os.path.join(EXPERT, "gen_03", "model.pth")
SEED_DIRS = ((-1, os.path.join(EXPERT, "gen_07", "selfplay")),
             (0, os.path.join(EXPERT, "gen_08", "selfplay")))
FIXED_HOLDOUT_DIR = os.path.join(EXPERT, "gen_08", "selfplay")
FIXED_HOLDOUT_PARTS = tuple(range(10))
NEWEST_PARTS = (0, 1)
SF_ELO = ("/Users/yukohshimizu/Desktop/ChessAI_nonzero_main-research-stockfish-elo/"
          "bench/stockfish_elo/sf_elo.py")
STOCKFISH = "/opt/homebrew/bin/stockfish"

KEEP = 12
GAMES = 25_000
SAMPLE_POSITIONS = 2_000_000
M1_GAMES, M1_SIMS = 1000, 100
M1_START = (1940, 2040, 2140)
M1_STEP, M1_RECENTRE = 100, 60
M2_TRACK = "0:fixed:1320,1420,1520,1620,1720:1000"
M34_GAMES = 500
M5_POSITIONS = 10_000
COLLAPSE_GEN, COLLAPSE_FLOOR = 6, -10.0
SF_LOWEST, SF_HIGHEST = 1320, 3190

STEPS_GEN0 = ("m1", "m2", "m3", "m4", "monitor")
STEPS = ("selfplay", "train", "m1", "m2", "m3", "m4", "m5", "monitor")
FINAL_STEPS = ("final_gate", "final_vs08", "final_m1", "final_report")
FINAL_GAMES = 1000
GEN08 = os.path.join(EXPERT, "gen_08", "model.pth")


@dataclass(frozen=True)
class Profile:
    """One run design. rev2 = plan Rev 2 (the 12-generation run, deferred);
    matched40k = plan Rev 3 (gen_08's data budget, 4 x 10,000 games, moving
    generator; the only change against the gen_03 -> gen_08 path).

    sample_positions None = every position of the buffer, one pass (the driver
    reads the count from the dirs' meta.json and checks the realised sample)."""
    name: str
    games: int
    seed_base: int                 # selfplay --seed = seed_base + 1000 k
    keep: int                      # buffer: the last `keep` generations
    seed_buffer: bool              # gen_07 / gen_08 windows as generations -1, 0
    newest_holdout: bool           # each generation's parts 0-1 out of training
    sample_positions: Optional[int]
    gen0_steps: tuple
    gen_monitors: tuple            # subset of m1..m5, after train, per generation
    collapse: bool                 # the generation-6 stop rule (needs m1)
    m3_seed_base: int
    m4_seed_base: int
    final: tuple                   # steps after the last generation
    final_gate_seed: int = 0
    final_vs08_seed: int = 0

    def steps(self, k):
        if k == 0:
            return self.gen0_steps
        return ("selfplay", "train") + self.gen_monitors + ("monitor",)


REV2 = Profile(name="rev2", games=GAMES, seed_base=400_000, keep=KEEP, seed_buffer=True,
               newest_holdout=True, sample_positions=SAMPLE_POSITIONS, gen0_steps=STEPS_GEN0,
               gen_monitors=("m1", "m2", "m3", "m4", "m5"), collapse=True,
               m3_seed_base=600_000, m4_seed_base=500_000, final=())
MATCHED40K = Profile(name="matched40k", games=10_000, seed_base=700_000, keep=KEEP,
                     seed_buffer=False, newest_holdout=False, sample_positions=None,
                     gen0_steps=(), gen_monitors=("m3", "m5"), collapse=False,
                     m3_seed_base=730_000, m4_seed_base=740_000, final=FINAL_STEPS,
                     final_gate_seed=710_000, final_vs08_seed=720_000)
PROFILES = {p.name: p for p in (REV2, MATCHED40K)}


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------

def buffer_dirs(manifest, k, keep=KEEP):
    """Selfplay dirs of generations k-keep+1 .. k, oldest first.
    manifest: [{"gen": int, "dir": str}, ...]."""
    rows = sorted((e for e in manifest if k - keep < e["gen"] <= k), key=lambda e: e["gen"])
    return [e["dir"] for e in rows]


def two_stage_sample(parts, counts, n, rng):
    """Position-uniform sample of n rows from parts of `counts` positions each.

    Stage 1 draws parts uniformly without replacement until the drawn parts hold
    >= 2n positions (or every part is drawn); stage 2 draws min(n, drawn
    positions) rows uniformly without replacement from the drawn parts. Every
    part is equally likely to be drawn and every row of the drawn pool equally
    likely to be taken, so a part's expected share of the sample is its share of
    positions. (Plan Rev 2 drew stage-1 parts with probability proportional to
    size: with stage 2 also uniform over the pool, that weights a part ~count^2;
    measured 0.060 vs 0.069 buffer share for 45K- vs 55K-position parts.)
    -> [(part, sorted int64 rows)], in the order of `parts`, parts with no row
    left out. rng: numpy Generator."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if len(parts) != len(counts):
        raise ValueError("parts and counts differ in length")
    counts = np.asarray(counts, dtype=np.int64)
    if (counts < 0).any():
        raise ValueError("negative position count")
    live = np.flatnonzero(counts > 0)
    if len(live) == 0:
        raise ValueError("no positions in any part")
    order = live[rng.permutation(len(live))]
    n_drawn = min(int(np.searchsorted(np.cumsum(counts[order]), 2 * n)) + 1, len(order))
    drawn = np.sort(order[:n_drawn])
    bounds = np.concatenate([[0], np.cumsum(counts[drawn])])
    pick = np.sort(rng.choice(int(bounds[-1]), size=min(n, int(bounds[-1])), replace=False))
    which = np.searchsorted(bounds, pick, side="right") - 1
    out = []
    for j, p in enumerate(drawn):
        rows = pick[which == j] - bounds[j]
        if len(rows):
            out.append((parts[p], rows.astype(np.int64)))
    return out


def wls_slope(points):
    """Inverse-variance weighted least-squares line through (x, y, se) points.
    -> dict(slope, se, intercept, chi2_red, n). se treats the per-point SEs as
    known (not rescaled by the residuals); chi2_red (residual chi-square / (n-2),
    nan for n = 2) says whether the scatter matches them."""
    pts = [(float(x), float(y), float(s)) for x, y, s in points]
    if len(pts) < 2 or len({x for x, _, _ in pts}) < 2:
        raise ValueError("need points at two or more distinct x")
    if any(not (math.isfinite(s) and s > 0) for _, _, s in pts):
        raise ValueError("every se must be finite and > 0")
    w = np.array([1 / s ** 2 for _, _, s in pts])
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    xm, ym = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
    sxx = (w * (x - xm) ** 2).sum()
    slope = (w * (x - xm) * (y - ym)).sum() / sxx
    intercept = ym - slope * xm
    chi2 = (w * (y - intercept - slope * x) ** 2).sum()
    return dict(slope=float(slope), se=float(1 / math.sqrt(sxx)), intercept=float(intercept),
                chi2_red=float(chi2 / (len(pts) - 2)) if len(pts) > 2 else float("nan"),
                n=len(pts))


def snap10(x):
    return int(round(x / 10) * 10)


def ladder_levels(prev_fit, prev_levels, step=M1_STEP, recentre=M1_RECENTRE):
    """M1's three levels for the next generation: prev_levels unchanged unless the
    previous fit is more than `recentre` from their centre (or there is no fit:
    keep them); then three levels `step` apart centred on the fit snapped to 10,
    the centre clamped so every level is inside Stockfish's UCI_Elo range."""
    prev_levels = [int(v) for v in prev_levels]
    centre = prev_levels[len(prev_levels) // 2]
    if prev_fit is None or not math.isfinite(prev_fit) or abs(prev_fit - centre) <= recentre:
        return prev_levels
    c = min(max(snap10(prev_fit), SF_LOWEST + step), SF_HIGHEST - step)
    return [c - step, c, c + step]


def collapse_stop(slope, se, floor=COLLAPSE_FLOOR):
    """The generation-6 stop rule: slope + 2 SE < floor (Elo per generation)."""
    return slope + 2 * se < floor


def reading(slope, se):
    """§2: PASS if slope - 2 SE > 0, FAIL if slope + 2 SE < 0, else INCONCLUSIVE."""
    if slope - 2 * se > 0:
        return "PASS"
    if slope + 2 * se < 0:
        return "FAIL"
    return "INCONCLUSIVE"


def ladder_point(result):
    """One sf_elo summary result -> dict(elo, se, stat, flag, scale, games, levels).
    stat fit_free (elo50) when its scale is identified (finite SE), else fit_elo
    with flag True; elo None when neither fits (all games one way)."""
    base = dict(games=result.get("games"), levels=result.get("levels"),
                scale=result.get("scale"))
    se50 = result.get("se50")
    if result.get("elo50") is not None and se50 is not None and math.isfinite(se50) and se50 > 0:
        return dict(base, elo=result["elo50"], se=se50, stat="fit_free", flag=False)
    if result.get("elo") is not None and result.get("se") is not None:
        return dict(base, elo=result["elo"], se=result["se"], stat="fit_elo", flag=True,
                    note=result.get("error"))
    return dict(base, elo=None, se=None, stat=None, flag=True, note=result.get("error"))


def model_path(out, k):
    """The net of generation k: gen_03 for k = 0, else <out>/gen_k/model.pth."""
    return GEN03 if k == 0 else os.path.join(out, f"gen_{k}", "model.pth")


def gen_dir(out, k):
    return os.path.join(out, f"gen_{k}")


def part_name(j):
    return f"part_{j:05d}.npz"


def selfplay_cmd(py, out, k, prof=REV2):
    return [py, "-m", "chess_engine.selfplay_gen", "--model", model_path(out, k - 1),
            "--out-dir", os.path.join(gen_dir(out, k), "selfplay"), "--games", str(prof.games),
            "--sims", "100", "--workers", "8", "--seed", str(prof.seed_base + 1000 * k),
            "--device", "mps", "--lockstep", "on", "--lockstep-games", "64",
            "--chunk", "625", "--tree-reuse", "on"]


def train_cmd(py, out, k, data_dirs, prof=REV2, sample_n=None):
    """sample_n: the sample size when prof.sample_positions is None (= the
    buffer's position count: every position, one pass)."""
    g = gen_dir(out, k)
    n = prof.sample_positions if prof.sample_positions is not None else sample_n
    if n is None:
        raise ValueError(f"profile {prof.name} needs sample_n (the buffer's position count)")
    exclude = [os.path.join(out, "holdout_parts.json")]
    holdout = [os.path.join(out, "holdout")]
    if prof.newest_holdout:
        exclude.append(os.path.join(out, "newest_parts.json"))
        holdout.append(os.path.join(g, "holdout_newest"))
    return [py, "-m", "chess_engine.expert_train", "--model", model_path(out, k - 1),
            "--data", *data_dirs, "--exclude-parts", *exclude,
            "--sample-positions", str(n), "--sample-seed", str(k),
            "--holdout-dir", *holdout,
            "--train", "both", "--epochs", "1", "--lr", "1e-4", "--export", "final",
            "--out", model_path(out, k)]


def sf_elo_cmd(py, sf_elo, stockfish, model, track, out_dir, workers=12):
    return [py, sf_elo, "--model", model, "--stockfish", stockfish, "--track", track,
            "--workers", str(workers), "--out", out_dir]


def m1_track(levels):
    return f"{M1_SIMS}:fixed:{','.join(str(v) for v in levels)}:{M1_GAMES}"


def match_cmd(py, model_a, out_dir, engine, seed, model_b=GEN03, games=M34_GAMES):
    """match.py as every earlier gate ran it (gen_08/gate.log: mcts 100 sims,
    c_puct 1.5, cpu, paired openings seed + pair)."""
    cmd = [py, "match.py", "--model-a", model_a, "--model-b", model_b, "--engine", engine]
    if engine == "mcts":
        cmd += ["--sims", "100", "--c-puct", "1.5"]
    return cmd + ["--games", str(games), "--workers", "8", "--device", "cpu",
                  "--seed", str(seed),
                  "--results-json", os.path.join(out_dir, "results.json"),
                  "--summary-json", os.path.join(out_dir, "summary.json")]


def diag_cmd(py, out, k):
    g = gen_dir(out, k)
    return [py, "-m", "chess_engine.expert_train", "diag", "--model", model_path(out, k - 1),
            "--data", os.path.join(g, "selfplay"), "--n", str(M5_POSITIONS),
            "--seed", str(k), "--out", os.path.join(g, "m5.json")]


def m3_seed(k, prof=REV2):
    return prof.m3_seed_base + k


def m4_seed(k, prof=REV2):
    return prof.m4_seed_base + k


def buffer_positions(dirs):
    """Total positions of finished selfplay dirs (their meta.json 'positions';
    expert_train checks the parts add up to it)."""
    total = 0
    for d in dirs:
        meta = _read_json(os.path.join(d, "meta.json"))
        if not meta.get("finished_utc"):
            raise StepFailed(f"{d}: selfplay not finished")
        total += int(meta["positions"])
    return total


def gate_reading(elo, se):
    """Rev 3 (a), fixed in advance: PASS if Elo - 2 SE > 0; otherwise FAIL,
    split into 'worse' (Elo + 2 SE < 0) and 'flat' (within 2 SE of 0)."""
    if not (_finite(elo) and _finite(se)):
        return "UNDEFINED"
    if elo - 2 * se > 0:
        return "PASS"
    if elo + 2 * se < 0:
        return "FAIL (worse)"
    return "FAIL (flat)"


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_json(path):
    with open(path) as f:
        return json.load(f)


class LoopState:
    """Owns <out>/state.json: the buffer manifest, per-step done markers, the M1
    ladder per generation, the stop flag. Every change is saved at once
    (tmp + os.replace), so a killed driver resumes from the last finished step."""

    def __init__(self, out):
        self.out = out
        self.path = os.path.join(out, "state.json")
        if os.path.exists(self.path):
            self.s = _read_json(self.path)
        else:
            self.s = {"created_utc": _utc_now(), "manifest": [], "steps": {}, "ladder": {},
                      "newest_parts": {}, "stopped": None}

    def save(self):
        _write_json(self.s, self.path)

    def bind_profile(self, name):
        """Record the run's profile once; refuse a resume under another one.
        A state.json from before profiles existed is the rev2 run once anything
        is in it (a finished step, or a buffer manifest: setup ran)."""
        legacy = "rev2" if (self.s["steps"] or self.s["manifest"]) else None
        have = self.s.get("profile", legacy)
        if have is not None and have != name:
            raise StepFailed(f"{self.path} belongs to profile {have!r}, not {name!r}")
        if self.s.get("profile") != name:
            self.s["profile"] = name
            self.save()

    @property
    def manifest(self):
        return list(self.s["manifest"])

    def add_buffer(self, gen, path):
        if not any(e["gen"] == gen for e in self.s["manifest"]):
            self.s["manifest"].append({"gen": gen, "dir": path})
            self.save()

    def done(self, k, step):
        return step in self.s["steps"].get(str(k), {})

    def mark(self, k, step, **info):
        self.s["steps"].setdefault(str(k), {})[step] = {"done_utc": _utc_now(), **info}
        self.save()

    def generation(self):
        """Last generation whose monitor step finished (-1: none)."""
        done = [int(k) for k, steps in self.s["steps"].items() if "monitor" in steps]
        return max(done, default=-1)

    def set_ladder(self, k, levels):
        self.s["ladder"][str(k)] = list(levels)
        self.save()

    def ladder(self, k):
        return self.s["ladder"].get(str(k))

    def set_newest(self, k, paths):
        self.s["newest_parts"][str(k)] = list(paths)
        self.save()

    def newest_parts(self):
        return [p for k in sorted(self.s["newest_parts"], key=int)
                for p in self.s["newest_parts"][k]]

    def stop(self, reason):
        self.s["stopped"] = reason
        self.save()

    @property
    def stopped(self):
        return self.s["stopped"]

    def recover_train(self, k):
        """Stale-file recovery before a training retry: with no model.pth, a
        report / meta / sample mix left by a killed run is deleted (the model is
        published last, so its presence means the run completed). -> deleted paths."""
        g = gen_dir(self.out, k)
        if os.path.exists(os.path.join(g, "model.pth")):
            return []
        gone = []
        for name in ("train.report.json", "model.meta.json", "sample_mix.json"):
            p = os.path.join(g, name)
            if os.path.lexists(p):
                os.unlink(p)
                gone.append(p)
        return gone


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

class StepFailed(Exception):
    pass


def _uptime():
    try:
        return subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return "?"


def _git_short():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return "?"


def log(msg):
    print(f"[{_utc_now()}] {msg}", flush=True)


class Driver:
    """Runs the generations as subprocesses; owns nothing but the LoopState and
    the tool paths."""

    def __init__(self, out, py, sf_elo, stockfish, m1_workers, lock_fd=None, prof=REV2):
        self.out, self.py, self.sf_elo, self.stockfish = out, py, sf_elo, stockfish
        self.m1_workers, self.lock_fd, self.prof = m1_workers, lock_fd, prof
        self.state = LoopState(out)

    # -- plumbing --------------------------------------------------------------

    def run_step(self, cmd, log_path, cwd=ROOT):
        """Run one step's subprocess, logging to log_path. The child inherits the
        driver.lock descriptor, so the flock stays held while it runs even if the
        driver is SIGKILLed: a restart refuses instead of running the step twice.
        Any exception in the driver (SIGTERM / SIGINT arrive as one, main) first
        terminates the child."""
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        t0 = time.time()
        with open(log_path, "a") as fh:
            fh.write(f"$ {' '.join(cmd)}  # git={_git_short()} start={_utc_now()} "
                     f"uptime={_uptime()}\n")
            fh.flush()
            child = subprocess.Popen(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT,
                                     pass_fds=() if self.lock_fd is None else (self.lock_fd,))
            try:
                rc = child.wait()
            except BaseException:
                child.terminate()
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                fh.write(f"EXIT killed-with-driver end={_utc_now()}\n")
                raise
            fh.write(f"EXIT {rc} end={_utc_now()} uptime={_uptime()}\n")
        secs = round(time.time() - t0, 1)
        log(f"  {os.path.relpath(log_path, self.out)}: EXIT {rc} in {secs:.0f}s")
        if rc != 0:
            raise StepFailed(f"{log_path}: exit {rc}")
        return secs

    def setup(self):
        """holdout_parts.json + holdout/ (written once), the seed buffer entries."""
        hp = os.path.join(self.out, "holdout_parts.json")
        parts = [os.path.join(FIXED_HOLDOUT_DIR, part_name(j)) for j in FIXED_HOLDOUT_PARTS]
        if not os.path.exists(hp):
            for p in parts:
                if not os.path.isfile(p):
                    raise StepFailed(f"fixed holdout part missing: {p}")
            _write_json(parts, hp)
        elif _read_json(hp) != parts:
            raise StepFailed(f"{hp} differs from the fixed holdout this code defines")
        link_dir(os.path.join(self.out, "holdout"), parts)
        if self.prof.seed_buffer:
            for gen, path in SEED_DIRS:
                self.state.add_buffer(gen, path)
        if self.prof.newest_holdout and not os.path.exists(
                os.path.join(self.out, "newest_parts.json")):
            _write_json([], os.path.join(self.out, "newest_parts.json"))

    def step(self, k, name, fn):
        if self.state.done(k, name):
            return
        log(f"gen {k}: {name}")
        info = fn(k) or {}
        self.state.mark(k, name, **info)

    # -- steps -------------------------------------------------------------------

    def do_selfplay(self, k):
        g = gen_dir(self.out, k)
        for p in stale_selfplay_tmp(os.path.join(g, "selfplay")):
            os.unlink(p)
            log(f"  removed stale {p} (killed during the first meta.json write)")
        secs = self.run_step(selfplay_cmd(self.py, self.out, k, self.prof),
                             os.path.join(g, "selfplay.log"))
        meta = _read_json(os.path.join(g, "selfplay", "meta.json"))
        if not meta.get("finished_utc"):
            raise StepFailed(f"gen {k} selfplay meta lacks finished_utc")
        return dict(seconds=secs, games_kept=meta["games_kept"],
                    wall_seconds=meta.get("wall_seconds"))

    def do_train(self, k):
        g = gen_dir(self.out, k)
        sp = os.path.join(g, "selfplay")
        if self.prof.newest_holdout:
            newest = [os.path.join(sp, part_name(j)) for j in NEWEST_PARTS]
            self.state.set_newest(k, newest)
            _write_json(self.state.newest_parts(), os.path.join(self.out, "newest_parts.json"))
            link_dir(os.path.join(g, "holdout_newest"), newest)
        self.state.add_buffer(k, sp)
        dirs = buffer_dirs(self.state.manifest, k, self.prof.keep)
        sample_n = buffer_positions(dirs) if self.prof.sample_positions is None else None
        _write_json({"generation": k, "dirs": dirs, "keep": self.prof.keep,
                     "profile": self.prof.name, "positions": sample_n},
                    os.path.join(self.out, "buffer.json"))
        if os.path.exists(os.path.join(g, "model.pth")):
            log(f"  gen {k}: model.pth exists (published before the marker); marking done")
            if sample_n is not None:
                check_full_pass(os.path.join(g, "sample_mix.json"), sample_n)
            return dict(seconds=None, recovered=True, sample_n=sample_n)
        for p in self.state.recover_train(k):
            log(f"  removed stale {p}")
        secs = self.run_step(train_cmd(self.py, self.out, k, dirs, self.prof, sample_n),
                             os.path.join(g, "train.log"))
        if sample_n is not None:
            check_full_pass(os.path.join(g, "sample_mix.json"), sample_n)
        return dict(seconds=secs, buffer=dirs, sample_n=sample_n)

    def do_m1(self, k):
        levels = self.state.ladder(k)
        if levels is None:
            if k == 0:
                levels = list(M1_START)
            else:
                prev = _read_json(os.path.join(gen_dir(self.out, k - 1), "monitor.json"))["m1"]
                levels = ladder_levels(prev["elo"], self.state.ladder(k - 1))
            self.state.set_ladder(k, levels)
        g = gen_dir(self.out, k)
        secs = self.run_step(sf_elo_cmd(self.py, self.sf_elo, self.stockfish,
                                        model_path(self.out, k), m1_track(levels),
                                        os.path.join(g, "m1"), self.m1_workers),
                             os.path.join(g, "m1.log"), cwd=sf_root(self.sf_elo))
        return dict(seconds=secs, levels=levels)

    def do_m2(self, k):
        g = gen_dir(self.out, k)
        secs = self.run_step(sf_elo_cmd(self.py, self.sf_elo, self.stockfish,
                                        model_path(self.out, k), M2_TRACK,
                                        os.path.join(g, "m2"), self.m1_workers),
                             os.path.join(g, "m2.log"), cwd=sf_root(self.sf_elo))
        return dict(seconds=secs)

    def _match(self, k, name, engine, seed):
        g = gen_dir(self.out, k)
        d = os.path.join(g, name)
        os.makedirs(d, exist_ok=True)
        secs = self.run_step(match_cmd(self.py, model_path(self.out, k), d, engine, seed),
                             os.path.join(g, f"{name}.log"))
        return dict(seconds=secs)

    def do_m3(self, k):
        return self._match(k, "m3", "value", m3_seed(k, self.prof))

    def do_m4(self, k):
        return self._match(k, "m4", "mcts", m4_seed(k, self.prof))

    # -- final measurements on the last generation's net (Rev 3) -----------------

    def final_dir(self, n):
        return final_dir(self.out, n)

    def _final_match(self, n, name, model_b, seed):
        d = os.path.join(self.final_dir(n), name)
        os.makedirs(d, exist_ok=True)
        secs = self.run_step(match_cmd(self.py, model_path(self.out, n), d, "mcts", seed,
                                       model_b=model_b, games=FINAL_GAMES),
                             os.path.join(self.final_dir(n), f"{name}.log"))
        return dict(seconds=secs, seed=seed)

    def do_final_gate(self, n):
        return self._final_match(n, "gate", GEN03, self.prof.final_gate_seed)

    def do_final_vs08(self, n):
        return self._final_match(n, "vs08", GEN08, self.prof.final_vs08_seed)

    def do_final_m1(self, n):
        secs = self.run_step(sf_elo_cmd(self.py, self.sf_elo, self.stockfish,
                                        model_path(self.out, n), m1_track(M1_START),
                                        os.path.join(self.final_dir(n), "m1"), self.m1_workers),
                             os.path.join(self.final_dir(n), "m1.log"), cwd=sf_root(self.sf_elo))
        return dict(seconds=secs, levels=list(M1_START))

    def do_final_report(self, n):
        rep = collect_final(self.out, n)
        _write_json(rep, os.path.join(self.final_dir(n), "final.json"))
        write_summary(self.out)
        g, v, m = rep["gate"], rep["vs08"], rep["m1"]
        log(f"  final L{n}: gate vs gen_03 {fmt_pm(g['elo'], g['elo_se'])} -> {rep['reading']}"
            f" | vs gen_08 {fmt_pm(v['elo'], v['elo_se'])}"
            f" | M1 {fmt_pm(m['elo'], m['se'])} ({m['stat']})")
        return {"reading": rep["reading"]}

    def do_m5(self, k):
        g = gen_dir(self.out, k)
        return dict(seconds=self.run_step(diag_cmd(self.py, self.out, k),
                                          os.path.join(g, "m5.log")))

    def do_monitor(self, k):
        mon = collect_monitor(self.out, k, self.state.ladder(k), self.prof.steps(k))
        _write_json(mon, os.path.join(gen_dir(self.out, k), "monitor.json"))
        write_summary(self.out)
        parts = []
        if "m1" in mon:
            p = mon["m1"]
            parts.append(f"M1 {fmt_pm(p['elo'], p['se'])} ({p['stat']}) levels "
                         f"{p['levels_played']}")
        if "m2" in mon:
            parts.append(f"M2 {fmt_pm(mon['m2']['elo'], mon['m2']['se'])}")
        for key in ("m3", "m4"):
            if key in mon:
                parts.append(f"{key.upper()} {fmt_pm(mon[key]['elo'], mon[key]['elo_se'])}")
        t = mon.get("train")
        if t:
            parts.append(f"train {t['positions']['train']} pos, fixed holdout CE "
                         f"{t['holdout_policy_ce'][0]:.4f} -> {t['holdout_policy_ce'][1]:.4f}")
        log(f"  gen {k} " + " | ".join(parts))
        if "m1" in mon and mon["m1"]["elo"] is None:
            p = mon["m1"]
            # A slope without this point would hide the most extreme result
            # (every M1 game won or lost): stop for a human instead.
            raise StepFailed(f"gen {k}: M1 has no Elo fit ({p.get('note')}); monitor.json "
                             f"written, step not marked; the slope cannot drop this point")
        return {}

    # -- the loop ------------------------------------------------------------------

    def run(self, generations):
        os.makedirs(self.out, exist_ok=True)
        if self.state.stopped:
            log(f"stopped earlier: {self.state.stopped}; nothing to do")
            return 0
        self.state.bind_profile(self.prof.name)
        self.setup()
        steps = {"selfplay": self.do_selfplay, "train": self.do_train, "m1": self.do_m1,
                 "m2": self.do_m2, "m3": self.do_m3, "m4": self.do_m4, "m5": self.do_m5,
                 "monitor": self.do_monitor}
        for k in range(0, generations + 1):
            for name in self.prof.steps(k):
                self.step(k, name, steps[name])
            if self.prof.collapse and k == COLLAPSE_GEN:
                fit = m1_slope(self.out, k)
                if fit is not None and collapse_stop(fit["slope"], fit["se"]):
                    reason = (f"collapse stop at gen {k}: M1 slope {fit['slope']:+.1f} "
                              f"+- {fit['se']:.1f} Elo/gen, slope + 2 SE < {COLLAPSE_FLOOR}")
                    self.state.stop(reason)
                    log(reason)
                    return 0
        if self.prof.final and generations >= 1:
            final = {"final_gate": self.do_final_gate, "final_vs08": self.do_final_vs08,
                     "final_m1": self.do_final_m1, "final_report": self.do_final_report}
            for name in self.prof.final:
                self.step(generations, name, final[name])
        log(f"done: generations 0..{generations}"
            + (f" + final measurements on gen {generations}" if self.prof.final else ""))
        return 0


def final_dir(out, n):
    """The final measurements of the generation-n net: <out>/gen_n/final (per
    target generation, so a longer rerun never reuses a shorter run's games)."""
    return os.path.join(gen_dir(out, n), "final")


def latest_final(out):
    """final.json of the highest generation that has one, else None."""
    best = None
    for k in monitors(out):
        p = os.path.join(final_dir(out, k), "final.json")
        if os.path.exists(p):
            best = p
    return None if best is None else _read_json(best)


def sf_root(sf_elo):
    """The sf_elo worktree root (bench/stockfish_elo/sf_elo.py -> its repo root)."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sf_elo))))


def stale_selfplay_tmp(sp_dir):
    """Temp files a selfplay_gen run killed during its first meta.json write
    leaves in an otherwise empty out dir (selfplay_gen then refuses the dir).
    -> their paths when the dir has no meta.json and holds only *.tmp files,
    else []: parts or anything else are never touched."""
    if not os.path.isdir(sp_dir) or os.path.exists(os.path.join(sp_dir, "meta.json")):
        return []
    names = os.listdir(sp_dir)
    if not names or not all(n.endswith(".tmp") for n in names):
        return []
    return [os.path.join(sp_dir, n) for n in sorted(names)]


def link_dir(path, targets):
    """A dir of symlinks named by each target's basename (nothing copied).
    Refuses a name collision or an existing link to another target."""
    os.makedirs(path, exist_ok=True)
    names = [os.path.basename(t) for t in targets]
    if len(set(names)) != len(names):
        raise StepFailed(f"{path}: two targets share a basename")
    for t, name in zip(targets, names):
        link = os.path.join(path, name)
        if os.path.lexists(link):
            if os.path.realpath(link) != os.path.realpath(t):
                raise StepFailed(f"{link} points elsewhere than {t}")
            continue
        os.symlink(os.path.abspath(t), link)


# ---------------------------------------------------------------------------
# Monitor + summary
# ---------------------------------------------------------------------------

def _finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def fmt_pm(v, se):
    if not (_finite(v) and _finite(se)):
        return "n/a"
    return f"{v:+.1f} ± {se:.1f}" if abs(v) < 1000 else f"{v:.0f} ± {se:.0f}"


def _match_summary(path):
    s = _read_json(path)
    return {k: s.get(k) for k in ("games", "W", "D", "L", "unfinished", "elo", "elo_se",
                                  "seconds", "avg_plies")}


def _train_summary(g):
    rp = os.path.join(g, "train.report.json")
    if not os.path.exists(rp):
        return None
    rep = _read_json(rp)
    first, last = rep["epochs"][0], rep["epochs"][-1]
    out = {"positions": rep["positions"], "train_seconds": rep["train_seconds"],
           "export": rep.get("export"), "holdout_policy_ce": [first["holdout_policy_ce"],
                                                              last["holdout_policy_ce"]],
           "holdout_value_mse": [first["holdout_value_mse"], last["holdout_value_mse"]],
           "train_policy_loss": last.get("train_policy_loss"),
           "train_value_loss": last.get("train_value_loss"),
           "extra_holdouts": {name: {"policy_ce": [first["extra_holdouts"][name]["holdout_policy_ce"],
                                                   m["holdout_policy_ce"]],
                                     "value_mse": [first["extra_holdouts"][name]["holdout_value_mse"],
                                                   m["holdout_value_mse"]]}
                              for name, m in last.get("extra_holdouts", {}).items()},
           "drift": rep.get("drift")}
    mp = os.path.join(g, "sample_mix.json")
    if os.path.exists(mp):
        mix = _read_json(mp)
        out["sample_mix"] = [{"dir": d["dir"], "share_buffer": d["share_buffer"],
                              "share_sample": d["share_sample"]} for d in mix["dirs"]]
    return out


def check_full_pass(mix_path, n):
    """matched40k trains on every buffer position: the realised sample must be
    the whole buffer (n positions), else the step fails."""
    mix = _read_json(mix_path)
    if not (mix["n_sampled"] == mix["positions_available"] == n):
        raise StepFailed(f"{mix_path}: sampled {mix['n_sampled']} of "
                         f"{mix['positions_available']} positions, buffer meta says {n}: "
                         f"not one full pass")


def collect_monitor(out, k, levels, steps=None):
    """monitor.json for generation k from the monitors in `steps` (default:
    rev2's, M1..M4 plus M5 and train for k > 0)."""
    if steps is None:
        steps = REV2.steps(k)
    g = gen_dir(out, k)
    mon = {"generation": k, "model": model_path(out, k), "written_utc": _utc_now()}
    if "m1" in steps:
        m1 = _read_json(os.path.join(g, "m1", "summary.json"))["results"][0]
        p1 = ladder_point(m1)
        p1.update(levels_played=levels, fit_elo=[m1.get("elo"), m1.get("se")])
        mon["m1"] = p1
    if "m2" in steps:
        m2 = _read_json(os.path.join(g, "m2", "summary.json"))["results"][0]
        p2 = ladder_point(m2)
        p2.update(fit_elo=[m2.get("elo"), m2.get("se")])
        mon["m2"] = p2
    for key in ("m3", "m4"):
        if key in steps:
            mon[key] = _match_summary(os.path.join(g, key, "summary.json"))
    if "m5" in steps:
        mon["m5"] = _read_json(os.path.join(g, "m5.json"))
    if "train" in steps:
        mon["train"] = _train_summary(g)
    return mon


def collect_final(out, n):
    """final.json: the Rev 3 measurements on the generation-n net and the reading."""
    f = final_dir(out, n)
    gate = _match_summary(os.path.join(f, "gate", "summary.json"))
    m1 = _read_json(os.path.join(f, "m1", "summary.json"))["results"][0]
    p1 = ladder_point(m1)
    p1.update(levels_played=list(M1_START), fit_elo=[m1.get("elo"), m1.get("se")])
    return {"generation": n, "model": model_path(out, n), "written_utc": _utc_now(),
            "gate": gate, "vs08": _match_summary(os.path.join(f, "vs08", "summary.json")),
            "m1": p1, "reading": gate_reading(gate["elo"], gate["elo_se"])}


def monitors(out):
    """{k: monitor.json} for every generation that has one."""
    res = {}
    for name in os.listdir(out):
        if name.startswith("gen_") and name[4:].isdigit():
            p = os.path.join(out, name, "monitor.json")
            if os.path.exists(p):
                res[int(name[4:])] = _read_json(p)
    return dict(sorted(res.items()))


def m1_slope(out, upto=None):
    pts = [(k, m["m1"]["elo"], m["m1"]["se"]) for k, m in monitors(out).items()
           if "m1" in m and m["m1"]["elo"] is not None and (upto is None or k <= upto)]
    try:
        return wls_slope(pts)
    except ValueError:
        return None


def write_summary(out):
    """summary.md from every monitor.json (sections only for the monitors the
    run records) plus final/final.json when the final measurements are done."""
    mons = monitors(out)
    has = lambda key: {k: m for k, m in mons.items() if key in m}
    L = ["# Continuous loop, stage 1: summary", "",
         f"Regenerated {_utc_now()} from {len(mons)} monitor.json file(s). "
         "Plan: tasks/todo_continuous_loop.md. Monitors are recorded only; no gate.", ""]
    fr = latest_final(out)
    if fr is not None:
        g, v, m = fr["gate"], fr["vs08"], fr["m1"]
        L += [f"## Final measurements on gen {fr['generation']} (Rev 3)", "",
              f"- (a) gate vs gen_03, MCTS 100 sims, {g['games']} games: "
              f"{fmt_pm(g['elo'], g['elo_se'])} (W-D-L {g['W']}-{g['D']}-{g['L']}, "
              f"unfinished {g['unfinished']}) -> **{fr['reading']}**",
              f"- (b) vs gen_08, MCTS 100 sims, {v['games']} games: "
              f"{fmt_pm(v['elo'], v['elo_se'])} (W-D-L {v['W']}-{v['D']}-{v['L']}) [context]",
              f"- (c) M1 Stockfish ladder 100 sims, levels {m.get('levels_played')}: "
              f"{fmt_pm(m['elo'], m['se'])} ({m['stat']}{', FLAG' if m['flag'] else ''}) "
              f"[context; gen_03 = 2037 ± 24 on the adaptive 100:v1 track]", ""]
    m1s = has("m1")
    if m1s:
        L += ["## M1: MCTS 100 sims vs the Stockfish ladder (1000 games, fixed openings)", "",
              "| gen | levels | elo50 ± SE | stat | scale | flag |", "|---|---|---|---|---|---|"]
        for k, m in m1s.items():
            p = m["m1"]
            L.append(f"| {k} | {p.get('levels_played')} | {fmt_pm(p['elo'], p['se'])} "
                     f"| {p['stat']} "
                     f"| {p['scale'] if p.get('scale') is None else round(p['scale'])} "
                     f"| {'FLAG' if p['flag'] else ''} |")
        L.append("")
    if has("m2"):
        L += ["## M2: raw policy on the ladder (0:fixed:1320..1720:1000)", "",
              "| gen | elo50 ± SE | stat | fit_elo ± SE |", "|---|---|---|---|"]
        for k, m in has("m2").items():
            p = m["m2"]
            fe = p.get("fit_elo") or [None, None]
            L.append(f"| {k} | {fmt_pm(p['elo'], p['se'])} | {p['stat']} "
                     f"| {fmt_pm(fe[0], fe[1])} |")
        L.append("")
    for key, title in (("m3", "M3: value 1-ply vs gen_03 (500 games)"),
                       ("m4", "M4: MCTS 100 sims vs gen_03 (500 games)")):
        if not has(key):
            continue
        L += [f"## {title}", "", "| gen | Elo ± SE | W-D-L | unfinished |", "|---|---|---|---|"]
        for k, m in has(key).items():
            s = m[key]
            L.append(f"| {k} | {fmt_pm(s['elo'], s['elo_se'])} | {s['W']}-{s['D']}-{s['L']} "
                     f"| {s['unfinished']} |")
        L.append("")
    L += ["## M5: the generator's prior on its own data; self-play outcome", "",
          "| gen | prior entropy | pi argmax != prior top1 | mean plies | W-D-L | capped share |",
          "|---|---|---|---|---|---|"]
    for k, m in has("m5").items():
        d = m["m5"]
        L.append(f"| {k} | {d['prior_entropy_mean']:.3f} | {d['pi_argmax_ne_prior_top1']:.3f} "
                 f"| {d['mean_plies']:.1f} | {d['W']}-{d['D']}-{d['L']} | {d['capped_share']:.4f} |")
    trains = {k: m["train"] for k, m in mons.items() if m.get("train")}
    newest = any(t["extra_holdouts"] for t in trains.values())
    if newest:   # rev2: a newest-data holdout per generation
        L += ["", "## Training: start -> after the epoch", "",
              "| gen | train pos | fixed holdout CE | fixed vMSE | newest CE | newest vMSE | s |",
              "|---|---|---|---|---|---|---|"]
    else:        # matched40k: no newest holdout (all data trains); train loss instead
        L += ["", "## Training: start -> after the epoch", "",
              "| gen | train pos | train CE | train vMSE | fixed holdout CE | fixed vMSE | s |",
              "|---|---|---|---|---|---|---|"]
    for k, t in trains.items():
        fixed = (f"| {t['holdout_policy_ce'][0]:.4f} -> {t['holdout_policy_ce'][1]:.4f} "
                 f"| {t['holdout_value_mse'][0]:.4f} -> {t['holdout_value_mse'][1]:.4f} ")
        if newest:
            ex = list(t["extra_holdouts"].values())
            nce = f"{ex[0]['policy_ce'][0]:.4f} -> {ex[0]['policy_ce'][1]:.4f}" if ex else ""
            nmse = f"{ex[0]['value_mse'][0]:.4f} -> {ex[0]['value_mse'][1]:.4f}" if ex else ""
            L.append(f"| {k} | {t['positions']['train']} {fixed}| {nce} | {nmse} "
                     f"| {t['train_seconds']} |")
        else:
            tpl, tvl = t.get("train_policy_loss"), t.get("train_value_loss")
            L.append(f"| {k} | {t['positions']['train']} "
                     f"| {'' if tpl is None else f'{tpl:.4f}'} "
                     f"| {'' if tvl is None else f'{tvl:.4f}'} {fixed}| {t['train_seconds']} |")
    if not m1s and not has("m4"):
        L.append("")
        _write_text(os.path.join(out, "summary.md"), L)
        return
    L += ["", "## Slope (§2)", ""]
    if m1s:
        no_fit = [k for k, m in m1s.items() if m["m1"]["elo"] is None]
        fit = m1_slope(out)
        if no_fit:
            L.append(f"**Reading undefined: generation(s) {no_fit} have no M1 fit** (every game "
                     f"one way); a slope without them would hide that. The driver stops there.")
        if fit is None:
            L.append("M1 slope: fewer than two generations with an M1 fit.")
        else:
            verdict = "undefined (missing points)" if no_fit else reading(fit["slope"], fit["se"])
            L.append(f"M1 WLS slope over {fit['n']} points: {fit['slope']:+.2f} ± "
                     f"{fit['se']:.2f} Elo/gen (known-variance SE; reduced chi2 "
                     f"{fit['chi2_red']:.2f}). Reading if final: **{verdict}**.")
            ks = list(m1s)
            a, b = m1s[ks[0]]["m1"], m1s[ks[-1]]["m1"]
            if a["elo"] is None or b["elo"] is None:
                L.append(f"M1(gen {ks[-1]}) - M1(gen {ks[0]}): undefined (a point has no fit).")
            else:
                L.append(f"M1(gen {ks[-1]}) - M1(gen {ks[0]}) = {b['elo'] - a['elo']:+.1f} ± "
                         f"{math.hypot(a['se'], b['se']):.1f}.")
    m4s = has("m4")
    if m4s:
        m4_ok = {k for k, m in m4s.items() if _finite(m["m4"].get("elo"))
                 and _finite(m["m4"].get("elo_se")) and m["m4"]["elo_se"] > 0}
        m4 = [(k, m4s[k]["m4"]["elo"], m4s[k]["m4"]["elo_se"]) for k in sorted(m4_ok)]
        m4_missing = [k for k in m4s if k not in m4_ok]
        tail = f"; no finite Elo at gen(s) {m4_missing}, left out" if m4_missing else ""
        try:
            f4 = wls_slope(m4)
            L.append(f"M4 WLS slope: {f4['slope']:+.2f} ± {f4['se']:.2f} Elo/gen "
                     f"({f4['n']} points{tail}).")
        except ValueError:
            L.append(f"M4 slope: fewer than two points{tail}.")
    _write_text(os.path.join(out, "summary.md"), L)


def _write_text(path, lines):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test", action="store_true", help="run tests/test_continuous_loop.py")
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--generations", type=int, required=True)
    r.add_argument("--sf-elo", default=SF_ELO)
    r.add_argument("--stockfish", default=STOCKFISH)
    r.add_argument("--m1-workers", type=int, default=12)
    r.add_argument("--profile", default="rev2", choices=sorted(PROFILES),
                   help="rev2: plan Rev 2 (12 x 25K, seeded buffer, M1-M5 per generation); "
                        "matched40k: plan Rev 3 (4 x 10K, own generations only, one full "
                        "pass, M3+M5 per generation, final gate / vs gen_08 / M1)")
    s = sub.add_parser("summary")
    s.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.test:
        import pytest
        return pytest.main(["-q", os.path.join(ROOT, "tests", "test_continuous_loop.py")])
    if args.cmd == "summary":
        write_summary(os.path.abspath(args.out))
        return 0
    if args.cmd != "run":
        print("continuous_loop: give run, summary or --test", file=sys.stderr)
        return 1
    if args.generations < 0:
        print("continuous_loop: --generations must be >= 0", file=sys.stderr)
        return 1
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    lock = open(os.path.join(out, "driver.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"continuous_loop: another driver holds {out}/driver.lock", file=sys.stderr)
        return 1
    log(f"driver pid {os.getpid()} git {_git_short()} profile {args.profile} out {out} "
        f"generations 0..{args.generations} uptime {_uptime()}")

    def on_signal(signum, _frame):
        raise SystemExit(f"signal {signum}")

    signal.signal(signal.SIGTERM, on_signal)
    try:
        return Driver(out, sys.executable, args.sf_elo, args.stockfish,
                      args.m1_workers, lock_fd=lock.fileno(),
                      prof=PROFILES[args.profile]).run(args.generations)
    except StepFailed as e:
        log(f"STEP FAILED: {e}")
        return 1
    except (SystemExit, KeyboardInterrupt) as e:
        log(f"driver stopped ({e!r}); the running step's child was terminated")
        return 1


if __name__ == "__main__":
    sys.exit(main())
