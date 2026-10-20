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

--tree-reuse on (the default since 2026-10-07): the next search starts from
the subtree under the move just played (mcts.subtree / run_search reuse_root)
and tops its root up to --sims visits, so pi keeps the same total mass but
about half of it was searched before this root got its Dirichlet noise
(tasks/todo_reuse_noise.md: reuse keeps about 0.78 of the root noise). On
prints a warning every run as a reminder that pi is not the fresh-search pi.
--tree-reuse off: each search starts from a fresh root (the search before
2026-10-07).

--cpu-freeze on (the default since 2026-10-11; --device cpu only, other
devices ignore it): every worker loads play.load_model(inference=True), a
frozen channels_last copy (play.freeze_for_cpu), as match.py does. A one-off
check on 2026-10-11 (240 gen_03 games, 8 workers, tree reuse on, loaded
machine, no evidence file in the repo) ran 176.3 pos/s frozen vs 103.6 eager
(1.70x) with the same positions and W-D-L. The frozen net rounds differently
from eager (~1e-5), so its parts are not byte-comparable with an eager run's;
--cpu-freeze off restores the eager net (what revisions before this flag ran).

--mps-freeze {off,on,on_cl} (default off; --device mps only, other devices
ignore it): workers load play.load_model(mps_freeze=...), a traced and frozen
copy of the net on MPS (play.freeze_for_device; on_cl = channels_last). It
rounds differently from the eager MPS net (<= 6e-6 on gen_03), so its parts
are not byte-comparable with an off run's. Speed is the open question of
tasks/todo_overnight_speed.md (D1); off is what revisions before this flag ran.

--lockstep on (default off): each worker plays --lockstep-games games of its
chunk at once. Every step collects the one position each game's search is
waiting on and evaluates all of them in ONE batched forward
(inference.policy_value_eval_batch); a finished game is replaced from the
chunk at once. Each game's search is unchanged (mcts.search_coroutine:
simulations stay sequential, no virtual loss unless --vl-k > 1) and draws from its own
generator, so with identical evaluator outputs the parts are byte-identical
to --lockstep off. A batched forward is not bit-identical to batch-1
forwards, though (~1e-5 in logits on MPS, ~1e-4 batched on CPU), so a
lockstep run's parts are not byte-comparable with a sequential run's, and an
MPS run's not with a CPU run's. Intended with --device mps (the GPU pays off
in batches: several workers share it); on cpu it is the plumbing path. Use
--chunk >= 4 x --lockstep-games: the last --lockstep-games games of each
chunk finish in a shrinking batch. meta.json gains batch_hist ({batch size:
steps}) and peak_rss_mb (max over workers), both for this invocation only.
Recommended on this Mac (M4 Pro, sweep of 2026-10-04,
bench/batched_mcts/results/sweep/sweep_summary.md): --workers 8
--lockstep-games 64 --chunk 625 --games 10000, two chunks per worker; one
chunk per worker (8 x 64, chunk 512) ran 116.7 pos/s, and 4 workers at B
64-256 ran 37-44% slower. Throughput follows the cores in use: at B 64 most
of a worker's time is per-evaluation work, not the per-call MPS cost, and at
4 workers a bigger B cost more CPU per evaluation (cause not established).
Peak RSS per worker rose from ~455 MB at --chunk 128 to ~1165 MB at 512;
a linear estimate from those two points is ~1.85 MB per game of --chunk.

--pipeline {auto,on,off} (default off; on needs --lockstep on): each worker
splits its --lockstep-games games in two halves (half 0 gets the odd game)
and overlaps them: while the device runs one half's batched forward
(inference.submit_policy_value_batch, which does not wait), Python advances
the other half's searches, then waits for the first half's outputs
(collect_policy_value_batch); search.lockstep.run_lockstep(halves=2). At most
one call is in flight at every wait. It pays two net calls per step for
hiding the wait, so it can only help where the forward runs asynchronously
(MPS, CUDA); auto = on iff --lockstep on and --device is not cpu. Each
search is unchanged, so with identical evaluator outputs the parts are
byte-identical to --pipeline off
(bench/batched_mcts/gate_pipeline_identity.py); a forward of half the batch
rounds differently from the full one, though, so a real run's parts are not
byte-comparable with an off run's. meta.json locks the literal (auto) and
records the resolved value as pipeline_resolved. Speed is D3 of
tasks/todo_overnight_speed.md; off is what revisions before this flag ran.

--vl-k K (default 1; K > 1 needs --lockstep on) and --vl-frac F (default 1.0,
in (0, 1]): virtual loss. During the first ceil(F x new) of each search's new
simulations (new = --sims minus the visits a reused root carries), the
search collects up to K walks per step, each walk marking its path as a
temporary loss so the next takes another path, and sends the K leaves in
one request (mcts.search_coroutine vl_k / vl_frac); the rest run one by one.
"The first 60 of 100 sims in groups of 4, the last 40 one by one" is --vl-k 4
--vl-frac 0.6. Fewer steps per move means fewer net calls, but it changes the
search (pi differs from --vl-k 1), so it is measured for speed first (D5 of
tasks/todo_overnight_speed.md). --vl-k 1 is today's search exactly; F is then
unused. meta.json gains vl_collisions (walks that hit a leaf already pending
in their step, summed over every search; this invocation only, like
batch_hist).

Usage:
    python -m chess_engine.selfplay_gen --model <best.pth> --out-dir <gen_N/selfplay> \\
        --games 3000 [--sims 100] [--c-puct 1.5] [--dirichlet-eps 0.25] \\
        [--dirichlet-alpha 0.3] [--temp-plies 30] [--max-plies 300] \\
        [--chunk 50] [--workers 8] [--seed 0] [--device cpu] [--repetition-draws on] \\
        [--tree-reuse off] [--cpu-freeze on] [--mps-freeze off] [--lockstep off] \\
        [--lockstep-games 64] [--pipeline off] [--vl-k 1] [--vl-frac 1.0]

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
import resource
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

import chess
import numpy as np
import torch

import play
from chess_engine import rules
from chess_engine.inference import (collect_policy_value_batch, policy_value_eval_batch,
                                    submit_policy_value_batch)
from chess_engine.model.model import is_policy_only
from chess_engine.search.lockstep import run_lockstep
from chess_engine.search.mcts import root_visit_policy, run_search, subtree
from chess_engine.utils.fileio import (_atomic_write, _under_saved_models, git_head,
                                       save_json, sha256_file)
from chess_engine.utils.moves import legal_flat_indices, state_int8, z_from_result

GAME_SEED_STRIDE = 1_000_003
PART_KEYS = ("states", "pi_off", "pi_idx", "pi_prob", "z", "game", "ply", "stats")
Q_KEYS = ("pi_n", "pi_q")  # --store-q on only: root visits and Q per pi entry (NaN = unvisited)
STATS_FIELDS = ("games_kept", "capped", "W", "D", "L")  # W/D/L White-absolute
ARG_KEYS_UNLOCKED = ("workers",)  # may change across a resume
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
DONE_KEYS = STATS_FIELDS + ("positions", "mean_plies", "wall_seconds", "jobs_run",
                            "jobs_skipped", "batch_hist", "peak_rss_mb",
                            "vl_collisions", "finished_utc")  # written at completion
# --device choices -> availability check in the parent (no silent fallback to
# cpu). cuda is not checked: torch.cuda.is_available() in the parent can
# initialise the driver and break CUDA in fork-started workers (Linux).
DEVICE_AVAILABLE = {"cpu": lambda: True,
                    "mps": lambda: torch.backends.mps.is_available(),
                    "cuda": lambda: True}


# ---------------------------------------------------------------------------
# One game
# ---------------------------------------------------------------------------

def play_one_game(model, device, game_seed, cfg):
    """MCTS self-play of one game (run_search per ply). -> (records, result, fens).

    records: one (state int8 (21,8,8), idx int16 (k,), probs float32 (k,),
    stm_white, ply) per position, where idx lists every legal move's canonical
    flat index and probs is pi over them. result is rules.outcome(board).result()
    (threefold repetition is a draw) or "*" if the game hit cfg["max_plies"]. fens (FEN before each recorded move) are for
    tests only; a FEN drops an ep_square no pawn can use, which state plane 20
    still shows, so rebuild states by replaying moves, not from the FEN. cfg keys: sims, c_puct, dirichlet_eps, dirichlet_alpha,
    temp_plies, max_plies, start_fen (None = the initial position),
    repetition_draws (bool: the search scores repeated positions as draws),
    tree_reuse (bool, absent = off: each search starts from the previous
    search's subtree under the move played), vl_k / vl_frac (absent = 1 /
    1.0; run_search refuses vl_k > 1, which needs play_chunk_lockstep).
    """
    game = _game_coroutine(game_seed, cfg)
    try:
        board, kwargs, _ = next(game)
    except StopIteration as done:
        return done.value
    while True:
        root = run_search(model, board, device, **kwargs)  # outside the try
        try:
            board, kwargs, _ = game.send(root)
        except StopIteration as done:
            return done.value


def _game_coroutine(game_seed, cfg, tally=None):
    """play_one_game's game as a generator: yields a search request (board,
    run_search kwargs, model index 0), receives the searched root, returns
    (records, result, fens). The board is the game's live board (full move_stack); nothing
    touches it while the game waits, and the search copies it. tally (a
    Counter, optional): "vl_collisions" += each searched root's
    vl_collisions."""
    board = chess.Board(cfg["start_fen"]) if cfg.get("start_fen") else chess.Board()
    gen = torch.Generator().manual_seed(game_seed)
    records, fens = [], []
    tree_reuse = cfg.get("tree_reuse", False)  # absent = off (a fresh root); the CLI default is on
    reuse = None
    while rules.outcome(board) is None and len(board.move_stack) < cfg["max_plies"]:
        root = yield board, dict(num_simulations=cfg["sims"], c_puct=cfg["c_puct"],
                                 prior_temp=1.0, dirichlet_eps=cfg["dirichlet_eps"],
                                 dirichlet_alpha=cfg["dirichlet_alpha"], generator=gen,
                                 repetition_draws=cfg["repetition_draws"],
                                 reuse_root=reuse, vl_k=cfg.get("vl_k", 1),
                                 vl_frac=cfg.get("vl_frac", 1.0)), 0
        if tally is not None:
            tally["vl_collisions"] += root.vl_collisions
        pi = root_visit_policy(root)
        moves, idx = legal_flat_indices(board)
        probs = np.array([pi.get(m, 0.0) for m in moves], dtype=np.float32)
        if abs(float(probs.sum()) - 1.0) >= 1e-4:
            raise AssertionError(f"pi sums to {probs.sum()} in {board.fen()}")
        ply = len(board.move_stack)
        # --store-q on appends (N, Q) as a 6th element; off keeps the 5-tuple
        nq = (root_n_q(root, moves),) if cfg.get("store_q", False) else ()
        records.append((state_int8(board), idx.astype(np.int16), probs,
                        board.turn == chess.WHITE, ply) + nq)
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


def root_n_q(root, moves):
    """(N int32, Q float32) per move of `moves` (legal order) from the searched
    root; Q = W / N from the root's side to move, NaN where N == 0."""
    at = {m: i for i, m in enumerate(root.moves)}
    n = np.array([root.N[at[m]] if m in at else 0 for m in moves], dtype=np.int32)
    w = np.array([root.W[at[m]] if m in at else 0.0 for m in moves], dtype=np.float64)
    q = np.full(len(moves), np.nan, dtype=np.float32)
    q[n > 0] = (w[n > 0] / n[n > 0]).astype(np.float32)
    return n, q


def z_labels(records, result):
    """int8 z per record from its side to move; result must be decided."""
    z = [z_from_result(result, rec[3]) for rec in records]
    if any(v is None for v in z):
        raise ValueError(f"no z for result {result!r}")
    return np.asarray(z, dtype=np.int8)


# ---------------------------------------------------------------------------
# One chunk -> one part file
# ---------------------------------------------------------------------------

def _kept(game_result):
    """A finished game's (records, result) for _assemble; a capped game's
    records are dropped at once (it is discarded whole)."""
    records, result, _ = game_result
    return ([], result) if result == "*" else (records, result)


def play_chunk(model, device, games, seed, cfg):
    """Play the global game indices `games`, one after another. -> dict of
    part arrays (PART_KEYS)."""
    games = list(games)  # iterated twice: play, then assemble
    results = {}
    for g in games:
        results[g] = _kept(play_one_game(model, device, seed * GAME_SEED_STRIDE + g, cfg))
    return _assemble(games, results)


def play_chunk_lockstep(model, device, games, seed, cfg, batch_games, batch_hist=None,
                        halves=1, tally=None):
    """play_chunk with up to `batch_games` games in flight: one batched net
    call per step over every game waiting for an evaluation. -> the same part
    arrays, assembled in `games` order. `batch_hist` (a Counter) counts the
    batch sizes of the steps (positions per call). halves=2: --pipeline on
    (two halves, one call each per step, overlapped; module docstring).
    tally (a Counter): _game_coroutine's, summed over the chunk's games.

    Each game is a _game_coroutine (model index 0, prior_temp 1.0) played by
    the shared driver, search.lockstep.run_lockstep: a finished game is
    replaced from the queue after the step.
    """
    games = list(games)  # iterated twice: the queue, then assemble
    starts = [(g, partial(_lockstep_game, seed * GAME_SEED_STRIDE + g, cfg, tally))
              for g in games]
    results = run_lockstep(starts, (model,), device, 1.0, batch_games, batch_hist,
                           evaluate=policy_value_eval_batch, halves=halves,
                           submit=submit_policy_value_batch,
                           collect=collect_policy_value_batch)
    return _assemble(games, results)


def _lockstep_game(game_seed, cfg, tally=None):
    """_game_coroutine for run_lockstep, returning _kept's (records, result):
    a capped game's records are dropped as soon as it ends. Without a tally
    the call is _game_coroutine(game_seed, cfg), as before --vl-k."""
    game = _game_coroutine(game_seed, cfg) if tally is None else _game_coroutine(game_seed, cfg, tally)
    return _kept((yield from game))


def _assemble(games, results):
    """Part arrays from {g: (records, result)}, iterating `games` in order, so
    the bytes do not depend on the order games finished in."""
    states, idxs, probs, zs, game_ids, plies, ns, qs = [], [], [], [], [], [], [], []
    stats = dict.fromkeys(STATS_FIELDS, 0)
    for g in games:
        records, result = results[g]
        if result == "*":
            stats["capped"] += 1
            continue
        stats["games_kept"] += 1
        stats[{"1-0": "W", "1/2-1/2": "D", "0-1": "L"}[result]] += 1
        zs.append(z_labels(records, result))
        for rec in records:
            state, idx, prob, _, ply = rec[:5]
            if len(rec) > 5:
                ns.append(rec[5][0])
                qs.append(rec[5][1])
            states.append(state)
            idxs.append(idx)
            probs.append(prob)
            game_ids.append(g)
            plies.append(ply)
    lens = np.array([len(i) for i in idxs], dtype=np.int64)
    if ns and len(ns) != len(idxs):
        raise AssertionError(f"{len(ns)} of {len(idxs)} records carry root N/Q")
    extra = {}
    if ns:
        extra = {"pi_n": np.concatenate(ns).astype(np.int32),
                 "pi_q": np.concatenate(qs).astype(np.float32)}
    return extra | {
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
            for key in PART_KEYS + tuple(k for k in Q_KEYS if k in arrays):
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


def _worker_init(model_path, device, cpu_freeze=False, mps_freeze="off"):
    """cpu_freeze: on a CPU device, load the frozen net (play.load_model
    inference=True); mps_freeze: on an MPS device, the frozen MPS net
    (play.load_model mps_freeze). Each other device ignores it."""
    torch.set_num_threads(1)
    _W.update(model=play.load_model(model_path, torch.device(device), inference=cpu_freeze,
                                    mps_freeze=mps_freeze),
              device=torch.device(device))


def _peak_rss_mb():
    """This process's peak resident set size so far, in MB (ru_maxrss is in
    bytes on macOS, kilobytes on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2 ** 20 if sys.platform == "darwin" else 2 ** 10)


def _run_job(job):
    """job = (j, games, seed, cfg, path). Writes the part; returns (j, stats,
    seconds, batch_hist {size: steps} ({} unless lockstep), peak_rss_mb).
    stats is part_stats plus "vl_collisions" (this run's, not in the part)."""
    j, games, seed, cfg, path = job
    t0 = time.perf_counter()
    hist, tally = Counter(), Counter()
    with torch.no_grad():
        if cfg.get("lockstep", False):  # absent = off, which is the sequential path
            arrays = play_chunk_lockstep(_W["model"], _W["device"], games, seed, cfg,
                                         cfg["lockstep_games"], hist,
                                         halves=2 if cfg.get("pipeline", False) else 1,
                                         tally=tally)
        else:
            arrays = play_chunk(_W["model"], _W["device"], games, seed, cfg)
        write_part(arrays, path)
    stats = part_stats(path)
    stats["vl_collisions"] = tally["vl_collisions"]
    return j, stats, time.perf_counter() - t0, dict(hist), _peak_rss_mb()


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
    if args.lockstep_games < 1:
        return f"--lockstep-games ({args.lockstep_games}) must be >= 1"
    if args.pipeline == "on" and args.lockstep != "on":
        return "--pipeline on needs --lockstep on (it splits the lockstep batch in two)"
    if args.vl_k < 1:
        return f"--vl-k ({args.vl_k}) must be >= 1"
    if args.vl_k > 1 and args.lockstep != "on":
        return "--vl-k > 1 needs --lockstep on (virtual loss batches several leaves of a search)"
    if not 0 < args.vl_frac <= 1:
        return f"--vl-frac ({args.vl_frac}) must be in (0, 1]"
    if not DEVICE_AVAILABLE[args.device]():
        return f"--device {args.device} is not available on this machine; use --device cpu"
    return None


def pipeline_resolved(args):
    """--pipeline as a bool: on / off as given; auto = on iff --lockstep on
    and --device is not cpu (the forward runs asynchronously only on a
    device)."""
    if args.pipeline == "auto":
        return args.lockstep == "on" and args.device != "cpu"
    return args.pipeline == "on"


def chunk_warning(args):
    """Warning message when lockstep runs on chunks too small to keep its
    batch full (--chunk < 4 x --lockstep-games), or None. Not a refusal:
    the run is correct, only slower."""
    if args.lockstep == "on" and args.chunk < 4 * args.lockstep_games:
        return (f"warning: --chunk {args.chunk} < 4 x --lockstep-games "
                f"({4 * args.lockstep_games}): each chunk ends in a shrinking batch, "
                f"so lockstep runs well below its batch size")
    return None


def reuse_warning(args):
    """Warning when self-play reuses trees (the default), or None. Not a
    refusal: reuse is faster, but part of each pi was searched before the
    root's Dirichlet noise, so the training data differs from a fresh-root
    search (--tree-reuse off)."""
    if args.tree_reuse == "on":
        return ("warning: --tree-reuse on (default): about half of each move's visits "
                "were searched before this root's Dirichlet noise, so pi differs from "
                "a fresh-root (--tree-reuse off) search")
    return None


def generate(args):
    if (msg := validate(args)) is not None:
        return fail(msg)
    if (msg := chunk_warning(args)) is not None:
        print(f"selfplay_gen: {msg}", file=sys.stderr)
    if (msg := reuse_warning(args)) is not None:
        print(f"selfplay_gen: {msg}", file=sys.stderr)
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
                "pipeline_resolved": pipeline_resolved(args),  # a function of locked args
                "git_head": git_head(), "started_utc": _utc_now()}
        save_json(meta, meta_path)

    cfg = {k: getattr(args, k) for k in ("sims", "c_puct", "dirichlet_eps",
                                         "dirichlet_alpha", "temp_plies",
                                         "max_plies", "start_fen")}
    cfg["repetition_draws"] = args.repetition_draws == "on"
    cfg["tree_reuse"] = args.tree_reuse == "on"
    cfg["lockstep"] = args.lockstep == "on"
    cfg["lockstep_games"] = args.lockstep_games
    cfg["pipeline"] = pipeline_resolved(args)
    cfg["vl_k"], cfg["vl_frac"] = args.vl_k, args.vl_frac
    cfg["store_q"] = args.store_q == "on"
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
    freeze = (f" | cpu_freeze {args.cpu_freeze}" if args.device == "cpu" else
              f" | mps_freeze {args.mps_freeze}" if args.device == "mps" else "")
    if cfg["lockstep"]:
        freeze += f" | pipeline {'on' if cfg['pipeline'] else 'off'}"
        if args.vl_k > 1:
            freeze += f" | vl_k {args.vl_k} vl_frac {args.vl_frac}"
    print(f"{len(jobs)} jobs to run, {len(skipped)} skipped | {args.chunk} games/job | "
          f"sims {args.sims} | workers {args.workers}{freeze}", flush=True)

    t0 = time.perf_counter()
    done_games = vl_collisions = 0
    batch_hist, peak_rss = Counter(), []

    def report(j, stats, seconds, hist, peak_rss_mb):
        nonlocal done_games, vl_collisions
        done_games += args.chunk
        vl_collisions += stats["vl_collisions"]
        batch_hist.update(hist)
        peak_rss.append(peak_rss_mb)
        elapsed = time.perf_counter() - t0
        eta = elapsed / done_games * (len(jobs) * args.chunk - done_games)
        steps = sum(hist.values())
        mean_batch = (f"{sum(b * n for b, n in hist.items()) / steps:.1f}"
                      if steps else "-")
        print(f"job {j:5d}  games {stats['games_kept']:3d}  pos {stats['positions']:6d}  "
              f"{stats['W']}-{stats['D']}-{stats['L']}  capped {stats['capped']}  "
              f"{seconds / args.chunk:.2f} s/game (worker)  "
              f"{elapsed / done_games:.2f} s/game (wall)  ETA {eta / 60:.1f} min  "
              f"mean batch {mean_batch} | peak rss {peak_rss_mb:.0f} MB",
              flush=True)

    init_args = (args.model, args.device, args.cpu_freeze == "on", args.mps_freeze)
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init,
                                 initargs=init_args) as ex:
            for fut in as_completed([ex.submit(_run_job, job) for job in jobs]):
                report(*fut.result())
    elif jobs:
        threads = torch.get_num_threads()
        try:
            _worker_init(*init_args)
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
    if cfg["lockstep"]:  # this invocation only, like wall_seconds
        meta["batch_hist"] = {str(b): batch_hist[b] for b in sorted(batch_hist)}
        meta["vl_collisions"] = vl_collisions
    meta["peak_rss_mb"] = round(max(peak_rss), 1) if peak_rss else None  # max over jobs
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
    p.add_argument("--device", default="cpu", choices=list(DEVICE_AVAILABLE))
    p.add_argument("--store-q", default="off", choices=["on", "off"],
                   help="on: each part also stores pi_n (root visits) and pi_q (root Q from "
                        "the side to move, NaN if unvisited) per pi entry, for the "
                        "completed-Q target (chess_engine.cq_target)")
    p.add_argument("--repetition-draws", default="on", choices=["on", "off"],
                   help="the search scores repeated positions as draws (off = "
                        "fivefold only). A meta.json written before this flag "
                        "existed lacks it, so such a run refuses to resume")
    p.add_argument("--tree-reuse", default="on", choices=["on", "off"],
                   help="start each search from the previous search's subtree "
                        "under the move played, topped up to --sims root visits "
                        "(default on since 2026-10-07; off = a fresh root each move). "
                        "A meta.json written before this flag existed lacks it, "
                        "so such a run refuses to resume")
    p.add_argument("--cpu-freeze", default="on", choices=["on", "off"],
                   help="--device cpu: on (default) = workers load the frozen "
                        "channels_last net (play.freeze_for_cpu, see above); off = "
                        "the eager net. Other devices ignore it. A meta.json written "
                        "before this flag existed lacks it, so such a run refuses "
                        "to resume")
    p.add_argument("--mps-freeze", default="off", choices=list(play.MPS_FREEZE),
                   help="--device mps: on = workers load the traced, frozen MPS net "
                        "(play.freeze_for_device), on_cl = the same with channels_last; "
                        "off (default) = the eager net. Other devices ignore it. A "
                        "meta.json written before this flag existed lacks it, so such "
                        "a run refuses to resume")
    p.add_argument("--lockstep", default="off", choices=["on", "off"],
                   help="play --lockstep-games games per worker at once, one batched "
                        "net call per step (see above; use with --device mps). A "
                        "meta.json written before this flag existed lacks it, so "
                        "such a run refuses to resume")
    p.add_argument("--lockstep-games", type=int, default=64,
                   help="with --lockstep on: games in flight per worker (>= 1). "
                        "A meta.json written before this flag existed lacks it, "
                        "so such a run refuses to resume")
    p.add_argument("--pipeline", default="off", choices=["auto", "on", "off"],
                   help="with --lockstep on: split each worker's games in two halves "
                        "and overlap one half's forward with the other half's search "
                        "(see above). on needs --lockstep on; auto = on iff --lockstep "
                        "on and --device is not cpu; off (default) = one batch. A "
                        "meta.json written before this flag existed lacks it, so such "
                        "a run refuses to resume")
    p.add_argument("--vl-k", type=int, default=1,
                   help="virtual loss: walks per step of each search (see above); "
                        "> 1 needs --lockstep on; 1 (default) = today's search. A "
                        "meta.json written before this flag existed lacks it, so such "
                        "a run refuses to resume")
    p.add_argument("--vl-frac", type=float, default=1.0,
                   help="with --vl-k > 1: the share of each search's new simulations "
                        "run in groups, in (0, 1] (default 1.0 = all; 0.6 = the first "
                        "60%%, the rest one by one). A meta.json written before this "
                        "flag existed lacks it, so such a run refuses to resume")
    p.add_argument("--start-fen", default=None,
                   help="testing: start every game from this FEN instead of the initial position")
    return p.parse_args(argv)


def main(argv=None):
    return generate(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
