"""Self-play recorder for expert iteration: MCTS(net) vs MCTS(net), record (s, pi, z).

Plan: tasks/todo_expert_iteration.md §4 in the main checkout. Both sides of
every game are the SAME net inside the same PUCT search. At every ply the
root visit distribution pi (Dirichlet noise at the root, as searched) is
recorded over EVERY legal move (0 for unvisited ones), the move is sampled
from pi for the first --temp-plies plies and is the argmax visit count
(ties -> smallest UCI) after that. z is the final result from the side to
move at each recorded position. Games end by chess_engine.rules.outcome
(python-chess automatic endings plus threefold repetition as a draw). Games
that hit --max-plies are discarded whole (no trustworthy z) and counted as
`capped`.

--tree-reuse on (default off): the next search starts from the subtree under
the move just played (mcts.subtree / run_search reuse_root) and tops its root
up to --sims visits, so pi keeps the same total mass but about half of it was
searched before this root got its Dirichlet noise. Off is today's search.

Usage:
    python -m chess_engine.selfplay_gen --model <best.pth> --out-dir <gen_N/selfplay> \\
        --games 3000 [--sims 100] [--c-puct 1.5] [--dirichlet-eps 0.25] \\
        [--dirichlet-alpha 0.3] [--temp-plies 30] [--max-plies 300] \\
        [--chunk 50] [--workers 8] [--seed 0] [--device cpu] [--repetition-draws on] \\
        [--tree-reuse off]

Output, in --out-dir:
    meta.json            written FIRST (args, model sha256, git HEAD, start time);
                         totals + finished_utc added when every part exists
    part_XXXXX.npz       one per chunk of --chunk games (see PART_KEYS)

Resume: re-run the same command. An existing part is skipped; meta.json must
match the current arguments (all but --workers) or the run refuses. Part
bytes depend only on (model, args, chunk index): the zip entries carry a fixed
timestamp, so a regenerated part is byte-identical to the one it replaces.

Exit codes: 0 done, 1 refused.
"""

import argparse
import datetime
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import chess
import numpy as np
import torch

import play
from chess_engine import rules
from chess_engine.detach_policy import _under_saved_models, sha256_file
from chess_engine.model.model import is_policy_only
from chess_engine.rl_policy import (_atomic_write, git_head, legal_flat_indices,
                                    save_json, state_int8)
from chess_engine.search.mcts import root_visit_policy, run_search, subtree
from chess_engine.value_data_gen import z_from_result

GAME_SEED_STRIDE = 1_000_003
PART_KEYS = ("states", "pi_off", "pi_idx", "pi_prob", "z", "game", "ply", "stats")
STATS_FIELDS = ("games_kept", "capped", "W", "D", "L")  # W/D/L White-absolute
ARG_KEYS_UNLOCKED = ("workers",)  # may change across a resume
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
DONE_KEYS = STATS_FIELDS + ("positions", "mean_plies", "wall_seconds", "jobs_run",
                            "jobs_skipped", "finished_utc")  # written at completion


# ---------------------------------------------------------------------------
# One game
# ---------------------------------------------------------------------------

def play_one_game(model, device, game_seed, cfg):
    """MCTS self-play of one game. -> (records, result, fens).

    records: one (state int8 (21,8,8), idx int16 (k,), probs float32 (k,),
    stm_white, ply) per position, where idx lists every legal move's canonical
    flat index and probs is pi over them. result is rules.outcome(board).result()
    (threefold repetition is a draw) or "*" if the game hit cfg["max_plies"]. fens (FEN before each recorded move) are for
    tests only; a FEN drops an ep_square no pawn can use, which state plane 20
    still shows, so rebuild states by replaying moves, not from the FEN. cfg keys: sims, c_puct, dirichlet_eps, dirichlet_alpha,
    temp_plies, max_plies, start_fen (None = the initial position),
    repetition_draws (bool: the search scores repeated positions as draws),
    tree_reuse (bool, absent = off: each search starts from the previous
    search's subtree under the move played).
    """
    board = chess.Board(cfg["start_fen"]) if cfg.get("start_fen") else chess.Board()
    gen = torch.Generator().manual_seed(game_seed)
    records, fens = [], []
    tree_reuse = cfg.get("tree_reuse", False)  # absent = off, which is today's search
    reuse = None
    while rules.outcome(board) is None and len(board.move_stack) < cfg["max_plies"]:
        root = run_search(model, board, device, num_simulations=cfg["sims"],
                          c_puct=cfg["c_puct"], prior_temp=1.0,
                          dirichlet_eps=cfg["dirichlet_eps"],
                          dirichlet_alpha=cfg["dirichlet_alpha"], generator=gen,
                          repetition_draws=cfg["repetition_draws"],
                          reuse_root=reuse)
        pi = root_visit_policy(root)
        moves, idx = legal_flat_indices(board)
        probs = np.array([pi.get(m, 0.0) for m in moves], dtype=np.float32)
        if abs(float(probs.sum()) - 1.0) >= 1e-4:
            raise AssertionError(f"pi sums to {probs.sum()} in {board.fen()}")
        ply = len(board.move_stack)
        records.append((state_int8(board), idx.astype(np.int16), probs,
                        board.turn == chess.WHITE, ply))
        fens.append(board.fen())
        if ply < cfg["temp_plies"]:
            k = int(torch.multinomial(torch.from_numpy(probs), 1, generator=gen))
        else:
            best = probs.max()
            k = min((i for i in range(len(moves)) if probs[i] == best),
                    key=lambda i: moves[i].uci())
        if tree_reuse:
            reuse = subtree(root, [moves[k]])
        board.push(moves[k])
    o = rules.outcome(board)
    result = o.result() if o is not None else "*"
    return records, result, fens


def z_labels(records, result):
    """int8 z per record from its side to move; result must be decided."""
    z = [z_from_result(result, stm_white) for _, _, _, stm_white, _ in records]
    if any(v is None for v in z):
        raise ValueError(f"no z for result {result!r}")
    return np.asarray(z, dtype=np.int8)


# ---------------------------------------------------------------------------
# One chunk -> one part file
# ---------------------------------------------------------------------------

def play_chunk(model, device, games, seed, cfg):
    """Play the global game indices `games`. -> dict of part arrays (PART_KEYS)."""
    states, idxs, probs, zs, game_ids, plies = [], [], [], [], [], []
    stats = dict.fromkeys(STATS_FIELDS, 0)
    for g in games:
        records, result, _ = play_one_game(model, device, seed * GAME_SEED_STRIDE + g, cfg)
        if result == "*":
            stats["capped"] += 1
            continue
        stats["games_kept"] += 1
        stats[{"1-0": "W", "1/2-1/2": "D", "0-1": "L"}[result]] += 1
        zs.append(z_labels(records, result))
        for state, idx, prob, _, ply in records:
            states.append(state)
            idxs.append(idx)
            probs.append(prob)
            game_ids.append(g)
            plies.append(ply)
    lens = np.array([len(i) for i in idxs], dtype=np.int64)
    return {
        "states": (np.stack(states) if states
                   else np.zeros((0, 21, 8, 8), dtype=np.int8)),
        "pi_off": np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
        "pi_idx": (np.concatenate(idxs) if idxs else np.zeros(0)).astype(np.int16),
        "pi_prob": (np.concatenate(probs) if probs else np.zeros(0)).astype(np.float32),
        "z": (np.concatenate(zs) if zs else np.zeros(0)).astype(np.int8),
        "game": np.asarray(game_ids, dtype=np.int32),
        "ply": np.asarray(plies, dtype=np.int16),
        "stats": np.array([stats[k] for k in STATS_FIELDS], dtype=np.int64),
    }


def write_part(arrays, path):
    """Compressed .npz with fixed zip timestamps (deterministic bytes), atomically."""
    def write(f):
        with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for key in PART_KEYS:
                info = zipfile.ZipInfo(f"{key}.npy", date_time=_ZIP_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                with zf.open(info, "w", force_zip64=True) as fh:
                    np.lib.format.write_array(fh, np.ascontiguousarray(arrays[key]),
                                              allow_pickle=False)
    _atomic_write(write, path)


def part_path(out_dir, j):
    return os.path.join(out_dir, f"part_{j:05d}.npz")


def part_stats(path):
    with np.load(path) as part:
        stats = dict(zip(STATS_FIELDS, (int(v) for v in part["stats"])))
        stats["positions"] = int(part["z"].shape[0])
    return stats


# ---------------------------------------------------------------------------
# Worker plumbing: ship a path, never a model (MPS does not survive fork)
# ---------------------------------------------------------------------------

_W = {}


def _worker_init(model_path, device):
    torch.set_num_threads(1)
    _W.update(model=play.load_model(model_path, torch.device(device)),
              device=torch.device(device))


def _run_job(job):
    """job = (j, games, seed, cfg, path). Writes the part; returns (j, stats, seconds)."""
    j, games, seed, cfg, path = job
    t0 = time.perf_counter()
    with torch.no_grad():
        write_part(play_chunk(_W["model"], _W["device"], games, seed, cfg), path)
    return j, part_stats(path), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def fail(msg):
    print(f"selfplay_gen: {msg}", file=sys.stderr)
    return 1


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def locked_args(args):
    d = dict(vars(args))
    d["model"] = os.path.abspath(d["model"])
    d["out_dir"] = os.path.abspath(d["out_dir"])
    for key in ARG_KEYS_UNLOCKED:
        d.pop(key)
    return d


def validate(args):
    """Refusal message, or None."""
    if _under_saved_models(args.out_dir):
        return f"refusing to write under a saved_models directory: {args.out_dir}"
    if not os.path.isfile(args.model):
        return f"--model not found: {args.model}"
    if args.games < 1 or args.chunk < 1 or args.games % args.chunk:
        return f"--games ({args.games}) must be a positive multiple of --chunk ({args.chunk})"
    if args.sims < 1 or args.workers < 1 or args.max_plies < 1:
        return "--sims, --workers and --max-plies must be >= 1"
    return None


def generate(args):
    if (msg := validate(args)) is not None:
        return fail(msg)
    state_dict = torch.load(args.model, map_location="cpu", weights_only=True)
    if is_policy_only(state_dict):
        return fail(f"{args.model} is policy-only; MCTS needs a value head")
    model_sha = sha256_file(args.model)
    meta_path = os.path.join(args.out_dir, "meta.json")
    n_jobs = args.games // args.chunk
    expected = {os.path.basename(part_path(args.out_dir, j)) for j in range(n_jobs)}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("args") != locked_args(args) or meta.get("model_sha256") != model_sha:
            return fail(f"{meta_path} was written with different arguments or model; "
                        f"refusing to mix runs (have {meta.get('args')}, "
                        f"sha {meta.get('model_sha256')})")
        stray = sorted(n for n in os.listdir(args.out_dir)
                       if n.startswith("part_") and n not in expected)
        if stray:
            return fail(f"unexpected part files in {args.out_dir}: {stray[:5]}")
    elif os.path.isdir(args.out_dir) and os.listdir(args.out_dir):
        return fail(f"{args.out_dir} is not empty but has no meta.json; "
                    f"refusing to adopt files of unknown provenance")
    else:
        os.makedirs(args.out_dir, exist_ok=True)
        meta = {"args": locked_args(args), "model_sha256": model_sha,
                "git_head": git_head(), "started_utc": _utc_now()}
        save_json(meta, meta_path)

    cfg = {k: getattr(args, k) for k in ("sims", "c_puct", "dirichlet_eps",
                                         "dirichlet_alpha", "temp_plies",
                                         "max_plies", "start_fen")}
    cfg["repetition_draws"] = args.repetition_draws == "on"
    cfg["tree_reuse"] = args.tree_reuse == "on"
    jobs, skipped = [], []
    for j in range(n_jobs):
        path = part_path(args.out_dir, j)
        if os.path.exists(path):
            skipped.append(j)
        else:
            jobs.append((j, list(range(j * args.chunk, (j + 1) * args.chunk)),
                         args.seed, cfg, path))
    if jobs and "finished_utc" in meta:
        # A part went missing after completion: the directory is incomplete
        # until every job has rerun, so stop advertising completion first.
        for key in DONE_KEYS:
            meta.pop(key, None)
        save_json(meta, meta_path)
    for j in skipped:
        print(f"job {j:5d}  skipped (part exists)", flush=True)
    print(f"{len(jobs)} jobs to run, {len(skipped)} skipped | {args.chunk} games/job | "
          f"sims {args.sims} | workers {args.workers}", flush=True)

    t0 = time.perf_counter()
    done_games = 0

    def report(j, stats, seconds):
        nonlocal done_games
        done_games += args.chunk
        elapsed = time.perf_counter() - t0
        eta = elapsed / done_games * (len(jobs) * args.chunk - done_games)
        print(f"job {j:5d}  games {stats['games_kept']:3d}  pos {stats['positions']:6d}  "
              f"{stats['W']}-{stats['D']}-{stats['L']}  capped {stats['capped']}  "
              f"{seconds / args.chunk:.2f} s/game (worker)  "
              f"{elapsed / done_games:.2f} s/game (wall)  ETA {eta / 60:.1f} min",
              flush=True)

    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init,
                                 initargs=(args.model, args.device)) as ex:
            for fut in as_completed([ex.submit(_run_job, job) for job in jobs]):
                report(*fut.result())
    elif jobs:
        threads = torch.get_num_threads()
        try:
            _worker_init(args.model, args.device)
            for job in jobs:
                report(*_run_job(job))
        finally:
            torch.set_num_threads(threads)
    wall = time.perf_counter() - t0

    totals = dict.fromkeys(STATS_FIELDS + ("positions",), 0)
    for j in range(n_jobs):
        for key, value in part_stats(part_path(args.out_dir, j)).items():
            totals[key] += value
    meta.update(totals)
    meta["mean_plies"] = (round(totals["positions"] / totals["games_kept"], 2)
                          if totals["games_kept"] else None)
    meta["wall_seconds"] = round(wall, 1)  # this invocation only (resumes restart it)
    meta["jobs_run"], meta["jobs_skipped"] = len(jobs), len(skipped)
    meta["finished_utc"] = _utc_now()
    save_json(meta, meta_path)
    print(f"done: {totals['games_kept']} games kept, {totals['capped']} capped, "
          f"{totals['positions']} positions, W-D-L {totals['W']}-{totals['D']}-{totals['L']}, "
          f"mean plies {meta['mean_plies']}, wall {wall:.0f}s", flush=True)
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="full ChessModel .pth (policy + value)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--sims", type=int, default=100)
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--dirichlet-eps", type=float, default=0.25)
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--temp-plies", type=int, default=30,
                   help="sample from pi for plies < this, argmax after")
    p.add_argument("--max-plies", type=int, default=300,
                   help="games reaching this are discarded (counted as capped)")
    p.add_argument("--chunk", type=int, default=50, help="games per job / part file")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--repetition-draws", default="on", choices=["on", "off"],
                   help="the search scores repeated positions as draws (off = "
                        "fivefold only). A meta.json written before this flag "
                        "existed lacks it, so such a run refuses to resume")
    p.add_argument("--tree-reuse", default="off", choices=["on", "off"],
                   help="start each search from the previous search's subtree "
                        "under the move played, topped up to --sims root visits. "
                        "A meta.json written before this flag existed lacks it, "
                        "so such a run refuses to resume")
    p.add_argument("--start-fen", default=None,
                   help="testing: start every game from this FEN instead of the initial position")
    return p.parse_args(argv)


def main(argv=None):
    return generate(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
