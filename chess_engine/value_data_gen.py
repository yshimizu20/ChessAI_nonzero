"""Generate value-head training data via policy-only self-play (AlphaGo stage 4).

Protocol per game (Silver et al. 2016, Methods):
  1. Draw a random ply U.
  2. Plies 1..U-1: both sides sample from the policy head at temperature 1.
  3. Ply U: one uniformly random legal move (guarantees a distinct position).
  4. Record the position right after the random move (FEN).
  5. Play out the rest near-greedy (PLAYOUT_TEMP) until the game ends.
  6. Emit one sample: (fen, z) with z = final result from the recorded
     position's side-to-move perspective. One position per game.

A game is discarded when it ends before ply U+1 or is still unfinished at the
ply cap (a game that *ends* exactly at the cap keeps its label). Game-over uses
the automatic rules only (checkmate, stalemate, insufficient material, fivefold
repetition, 75-move) — never claimable draws: a claim merely being *available*
does not mean the policy would take it, and counting it as over would mislabel
positions the playout was winning.

The policy comes from a run's latest checkpoint: --run selects a run the same
way run.py does (defaulting to CHESS_RUN, then the default run) and the model
is the highest-numbered model_*.pth trained so far in that run — never a
hard-coded step. Each worker process appends to its own invocation-scoped part
file; the parent merges the parts into the run's single output CSV when the
pool finishes (also on a crashed pool, so completed samples are never
stranded), and no two processes ever share a file handle. Sampling is seeded
per chunk index, so the same --seed reproduces the same data regardless of
worker scheduling.

Usage:
    python -m chess_engine.value_data_gen --games 200
    python -m chess_engine.value_data_gen --games 100000 --run 10m --workers 8
"""

import argparse
import glob
import json
import os
import random
import re
import time
import uuid
from concurrent.futures import ProcessPoolExecutor

import chess
import torch

from chess_engine.inference import select_policy_move
from chess_engine.model.model import ChessModel
from chess_engine.utils import run_config

SAMPLE_TEMP = 1.0     # plies 1..U-1: sample from the policy distribution
PLAYOUT_TEMP = 0.2    # plies U+1..: near-greedy (0 would loop mirror games)
U_MAX = 100           # random ply U ~ uniform(1, U_MAX)
MAX_PLIES = 400       # games still unfinished here are discarded

_RESULT_W = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}
_MODEL_RE = re.compile(r"^model_(\d+)\.pth$")


def z_from_result(result, stm_white):
    """Value label for the recorded position: result from its side-to-move view."""
    w = _RESULT_W.get(result)
    if w is None:
        return None
    if w == 0.0:
        return 0.0  # not -0.0 for Black draws: keep one textual encoding
    return w if stm_white else -w


def resolve_latest_model(run_name=None):
    """Path to the highest-step model_*.pth of a run's saved_models directory.

    Pure filename logic (no torch), so it is cheap and testable. Filenames that
    merely resemble checkpoints (model_backup.pth) are ignored rather than
    crashing the resolve. Raises if the run has no saved model yet: silently
    generating data with random weights would poison a night of samples.
    """
    models_dir = run_config.saved_models_dir(run_name)
    try:
        steps = {int(m.group(1)): m.group(0)
                 for m in map(_MODEL_RE.match, os.listdir(models_dir)) if m}
    except FileNotFoundError:
        steps = {}
    if not steps:
        raise FileNotFoundError(
            f"no model_<step>.pth in {models_dir!r}; train run "
            f"{run_config.resolve_run_name(run_name)!r} first or pass --model"
        )
    return os.path.abspath(os.path.join(models_dir, steps[max(steps)]))


def play_one_game(model, device, rng, torch_gen=None,
                  u_max=U_MAX, max_plies=MAX_PLIES):
    """Play one game under the U-protocol.

    Returns (fen, z) for the single sampled position, or None if the game is
    discarded (ended before ply U+1, or hit the ply cap unfinished).
    """
    if not 0 < u_max < max_plies:
        raise ValueError(f"need 0 < u_max < max_plies, got {u_max=} {max_plies=}")
    board = chess.Board()
    u = rng.randint(1, u_max)

    # Plies 1..U-1: policy sampling at temperature 1.
    for _ in range(u - 1):
        if board.is_game_over():
            return None
        board.push(select_policy_move(model, board, device,
                                      temperature=SAMPLE_TEMP, generator=torch_gen))

    # Ply U: one uniformly random legal move.
    if board.is_game_over():
        return None
    board.push(rng.choice(list(board.legal_moves)))

    # The training sample is the position handed to the next player.
    if board.is_game_over():
        return None
    fen = board.fen()
    stm_white = board.turn == chess.WHITE

    # Playout: near-greedy to the end.
    plies = board.ply()
    while not board.is_game_over() and plies < max_plies:
        board.push(select_policy_move(model, board, device,
                                      temperature=PLAYOUT_TEMP, generator=torch_gen))
        plies += 1

    if not board.is_game_over():
        return None  # unfinished at the ply cap: no trustworthy label

    z = z_from_result(board.result(), stm_white)
    if z is None:
        return None
    return fen, z


# ---- worker plumbing ----
# Each worker loads the model once and owns one part file; results go straight
# to that file instead of through IPC, and the parent merges parts at the end.
# RNG state is per *chunk*, not per worker, so output is reproducible for a
# given seed no matter which worker picks up which chunk.
_W = {}


def _worker_init(model_path, parts_prefix):
    torch.set_num_threads(1)
    model = ChessModel(verbose=False)
    if model_path is not None:
        model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    _W.update(
        model=model,
        device=torch.device("cpu"),
        # Line-buffered so every completed sample is on disk immediately; a
        # crashed run keeps everything generated so far.
        fp=open(f"{parts_prefix}{os.getpid()}.part", "a", buffering=1),
    )


def _play_chunk(job):
    """Play one chunk of games. job = (chunk_index, n_games, base_seed)."""
    idx, n_games, base_seed = job
    chunk_seed = (base_seed * 1_000_003 + idx) % 2**31
    rng = random.Random(chunk_seed)
    torch_gen = torch.Generator().manual_seed(chunk_seed)
    kept = 0
    with torch.no_grad():
        for _ in range(n_games):
            sample = play_one_game(_W["model"], _W["device"], rng,
                                   torch_gen=torch_gen)
            if sample is not None:
                fen, z = sample
                _W["fp"].write(f"{fen},{z}\n")
                kept += 1
    return n_games, kept


def _merge_parts(parts_prefix, out_csv):
    """Append every part file's lines to out_csv, then delete the parts."""
    merged = 0
    for part in sorted(glob.glob(f"{parts_prefix}*.part")):
        with open(part) as src, open(out_csv, "a") as dst:
            for line in src:
                dst.write(line)
                merged += 1
        os.remove(part)
    return merged


def generate(n_games, run_name=None, out_csv=None, model_path=None,
             workers=None, seed=0, chunk=25):
    """Play n_games with a run's latest policy; append samples to the run's CSV.

    Returns the number of samples kept. One output file per run (appended
    across invocations); worker part files are invocation-scoped and merged
    into it at the end — including when the pool dies mid-run, so completed
    samples always reach the CSV.
    """
    run_name = run_config.resolve_run_name(run_name)
    if model_path is None:
        model_path = resolve_latest_model(run_name)
    else:
        # Workers are spawned processes whose cwd may differ; a relative path
        # would crash them inside _worker_init (surfacing as BrokenProcessPool).
        model_path = os.path.abspath(model_path)
    if out_csv is None:
        out_csv = os.path.join(run_config.run_dir(run_name), "value_data.csv")
    if workers is None:
        workers = max(1, (os.cpu_count() or 4) - 2)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    # Ensure the CSV exists even if this invocation keeps zero samples, so the
    # meta line count below never hits a missing file.
    open(out_csv, "a").close()

    # Unique invocation token: parts of a crashed or concurrent invocation are
    # never merged by this one (a plain timestamp could collide).
    parts_prefix = f"{out_csv}.{uuid.uuid4().hex}-"

    t0 = time.time()
    kept = 0
    played = 0
    sizes = [chunk] * (n_games // chunk)
    if n_games % chunk:
        sizes.append(n_games % chunk)
    jobs = [(i, size, seed) for i, size in enumerate(sizes)]

    try:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_worker_init,
            initargs=(model_path, parts_prefix),
        ) as ex:
            for n_played, n_kept in ex.map(_play_chunk, jobs):
                kept += n_kept
                played += n_played
                if played % (chunk * workers) < chunk:
                    rate = played / (time.time() - t0)
                    print(f"{played}/{n_games} games, kept {kept} "
                          f"({rate:.1f} games/s)", flush=True)
    finally:
        merged = _merge_parts(parts_prefix, out_csv)

    meta = {
        "run": run_name,
        "model_path": model_path,
        "games_played": played,
        "samples_kept": kept,
        "samples_merged": merged,
        "discard_rate": round(1 - kept / played, 4) if played else None,
        "sample_temp": SAMPLE_TEMP,
        "playout_temp": PLAYOUT_TEMP,
        "u_max": U_MAX,
        "max_plies": MAX_PLIES,
        "seed": seed,
        "workers": workers,
        "wall_seconds": round(time.time() - t0, 1),
        "total_lines_in_csv": sum(1 for _ in open(out_csv)),
    }
    with open(os.path.splitext(os.fspath(out_csv))[0] + ".meta.json", "w") as fp:
        json.dump(meta, fp, indent=2)
    print(f"done: kept {kept}/{played} games -> {out_csv} "
          f"(total {meta['total_lines_in_csv']} lines, {time.time()-t0:.0f}s)",
          flush=True)
    return kept


def load_samples(csv_path):
    """Read a generated CSV back into (fens, zs) lists.

    FEN never contains a comma, so rsplit on the last comma is unambiguous.
    Malformed lines raise with the file and line number, so a truncated or
    hand-edited file is diagnosable.
    """
    fens, zs = [], []
    with open(csv_path) as fp:
        for lineno, line in enumerate(fp, 1):
            line = line.strip()
            if not line:
                continue
            try:
                fen, z = line.rsplit(",", 1)
                zs.append(float(z))
            except ValueError as exc:
                raise ValueError(f"{csv_path}:{lineno}: bad sample line "
                                 f"{line!r}") from exc
            fens.append(fen)
    return fens, zs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--run", default=None,
                        help="run name (default: CHESS_RUN, then the default run)")
    parser.add_argument("--out", default=None,
                        help="output CSV (default: runs/<run>/value_data.csv)")
    parser.add_argument("--model", default=None,
                        help="explicit .pth path (default: the run's latest checkpoint)")
    parser.add_argument("--workers", type=int, default=None,
                        help="worker processes (default: cpu_count - 2)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate(args.games, run_name=args.run, out_csv=args.out,
             model_path=args.model, workers=args.workers, seed=args.seed)
