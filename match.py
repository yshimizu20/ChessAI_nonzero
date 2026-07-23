"""Play a match between two ChessModel checkpoints and report W-L-D stats.

Two checkpoints play N games. Colors alternate and each opening is played twice
with reversed colors (paired), so the score is not biased by who got White or by
opening luck. A few random opening plies are injected per pair so the otherwise
deterministic (argmax) engines produce distinct games.

This is a qualitative comparison, not an Elo rating.

Checkpoints are given by run number (e.g. 100000) or a full .pth path.

Examples:
    python match.py --model-a 100000 --model-b 50000 --games 20

    # tiny model -> CPU is faster than MPS; parallelize only for many games
    python match.py --model-a 100000 --model-b 50000 --games 500 --workers 8
"""

import argparse
import random
import time
from concurrent.futures import ProcessPoolExecutor

import chess
import torch

from play import load_model
from chess_engine.inference import select_policy_move, select_policy_topk_value_move
from chess_engine.search import select_mcts_move

ENGINES = ["policy", "topk-value", "mcts"]


def random_opening(seed, n_plies):
    """Deterministic list of random legal moves from the start position."""
    board = chess.Board()
    rng = random.Random(seed)
    moves = []
    for _ in range(n_plies):
        if board.is_game_over():
            break
        move = rng.choice(list(board.legal_moves))
        moves.append(move)
        board.push(move)
    return moves


def select_move(model, board, device, engine, temperature, mcts_opts):
    """Dispatch a move to the chosen engine (mirrors play.py)."""
    if engine == "mcts":
        return select_mcts_move(
            model, board, device,
            num_simulations=mcts_opts["sims"], c_puct=mcts_opts["c_puct"],
            temperature=temperature, prior_temp=mcts_opts["prior_temp"],
            dirichlet_eps=mcts_opts["dirichlet_eps"],
            dirichlet_alpha=mcts_opts["dirichlet_alpha"],
        )
    if engine == "topk-value":
        return select_policy_topk_value_move(model, board, device)
    return select_policy_move(model, board, device, temperature=temperature)


def play_game(model_white, model_black, device, opening, max_plies,
              white_engine, black_engine, temperature, mcts_opts):
    """Play one game from an opening line. Returns (result_str, total_plies).

    The engine follows the model: each side uses whichever engine its model was
    assigned, regardless of color.
    """
    board = chess.Board()
    for move in opening:
        board.push(move)

    plies = len(opening)
    while not board.is_game_over() and plies < max_plies:
        if board.turn == chess.WHITE:
            move = select_move(model_white, board, device, white_engine, temperature, mcts_opts)
        else:
            move = select_move(model_black, board, device, black_engine, temperature, mcts_opts)
        board.push(move)
        plies += 1

    result = board.result() if board.is_game_over() else "*"  # '*' = hit ply cap
    return result, plies


def score_for_a(result, a_is_white):
    """Map a game result to 'A' / 'B' / 'draw' / 'unfinished'."""
    if result == "*":
        return "unfinished"
    if result == "1/2-1/2":
        return "draw"
    white_won = result == "1-0"
    a_won = white_won == a_is_white
    return "A" if a_won else "B"


# ---- worker plumbing (models loaded once per process) ----
_CFG = {}


def _init_worker(path_a, path_b, device_str, max_plies, engine_a, engine_b,
                 temperature, open_plies, mcts_opts):
    torch.set_num_threads(1)
    device = torch.device(device_str)
    _CFG.update(
        device=device,
        model_a=load_model(path_a, device),
        model_b=load_model(path_b, device),
        max_plies=max_plies,
        engine_a=engine_a,
        engine_b=engine_b,
        temperature=temperature,
        open_plies=open_plies,
        mcts_opts=mcts_opts,
    )


def _play_job(job):
    game_idx, a_is_white, pair_seed = job
    opening = random_opening(pair_seed, _CFG["open_plies"])
    if a_is_white:
        white, white_engine = _CFG["model_a"], _CFG["engine_a"]
        black, black_engine = _CFG["model_b"], _CFG["engine_b"]
    else:
        white, white_engine = _CFG["model_b"], _CFG["engine_b"]
        black, black_engine = _CFG["model_a"], _CFG["engine_a"]
    result, plies = play_game(
        white, black, _CFG["device"], opening, _CFG["max_plies"],
        white_engine, black_engine, _CFG["temperature"], _CFG["mcts_opts"],
    )
    return game_idx, a_is_white, result, plies


def build_jobs(games, seed):
    """Paired openings: each pair plays the same opening twice, colors reversed."""
    jobs = []
    pair = 0
    while len(jobs) < games:
        pair_seed = seed + pair
        jobs.append((len(jobs), True, pair_seed))   # A is White
        if len(jobs) < games:
            jobs.append((len(jobs), False, pair_seed))  # A is Black, same opening
        pair += 1
    return jobs


def bar(n, total):
    width = round(20 * n / total) if total else 0
    return "█" * width


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-a", required=True, help="run number or checkpoint path (Model A)")
    parser.add_argument("--model-b", required=True, help="run number or checkpoint path (Model B)")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--engine", default="policy", choices=ENGINES,
                        help="default engine for both models")
    parser.add_argument("--engine-a", default=None, choices=ENGINES,
                        help="engine for Model A (defaults to --engine)")
    parser.add_argument("--engine-b", default=None, choices=ENGINES,
                        help="engine for Model B (defaults to --engine)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="sampling temperature (0 = argmax; ignored by topk-value)")
    parser.add_argument("--sims", type=int, default=100, help="mcts: simulations per move")
    parser.add_argument("--c-puct", type=float, default=1.5, help="mcts: exploration constant")
    parser.add_argument("--prior-temp", type=float, default=1.0, help="mcts: policy-prior temperature")
    parser.add_argument("--dirichlet-eps", type=float, default=0.0, help="mcts: root noise weight (0 = off)")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3, help="mcts: root noise alpha")
    parser.add_argument("--open-plies", type=int, default=6, help="random plies injected per opening")
    parser.add_argument("--max-plies", type=int, default=300, help="ply cap; unfinished games count as '*'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"],
                        help="cpu is fastest for this small model")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel processes; only worth it for many games")
    args = parser.parse_args()

    engine_a = args.engine_a or args.engine
    engine_b = args.engine_b or args.engine
    mcts_opts = {
        "sims": args.sims,
        "c_puct": args.c_puct,
        "prior_temp": args.prior_temp,
        "dirichlet_eps": args.dirichlet_eps,
        "dirichlet_alpha": args.dirichlet_alpha,
    }

    jobs = build_jobs(args.games, args.seed)
    print(f"Model A: {args.model_a}  (engine={engine_a})")
    print(f"Model B: {args.model_b}  (engine={engine_b})")
    print(f"{args.games} games | device={args.device} | workers={args.workers}\n")

    t0 = time.time()
    if args.workers > 1:
        init_args = (args.model_a, args.model_b, args.device, args.max_plies,
                     engine_a, engine_b, args.temperature, args.open_plies, mcts_opts)
        with ProcessPoolExecutor(max_workers=args.workers,
                                 initializer=_init_worker, initargs=init_args) as ex:
            results = list(ex.map(_play_job, jobs))
    else:
        _init_worker(args.model_a, args.model_b, args.device, args.max_plies,
                     engine_a, engine_b, args.temperature, args.open_plies, mcts_opts)
        results = [_play_job(job) for job in jobs]
    dt = time.time() - t0

    tally = {"A": 0, "B": 0, "draw": 0, "unfinished": 0}
    total_plies = 0
    for _, a_is_white, result, plies in results:
        tally[score_for_a(result, a_is_white)] += 1
        total_plies += plies

    n = len(results)
    decisive = tally["A"] + tally["B"] + tally["draw"]
    a_points = tally["A"] + 0.5 * tally["draw"]

    print(f"  A wins:     {tally['A']:>3}  {bar(tally['A'], n)}")
    print(f"  B wins:     {tally['B']:>3}  {bar(tally['B'], n)}")
    print(f"  draws:      {tally['draw']:>3}  {bar(tally['draw'], n)}")
    print(f"  unfinished: {tally['unfinished']:>3}  {bar(tally['unfinished'], n)}  (hit {args.max_plies}-ply cap)")
    if decisive:
        print(f"\n  A score: {a_points:.1f}/{decisive} completed ({tally['A']}-{tally['B']}-{tally['draw']} W-L-D)")
    print(f"  avg length {total_plies / n:.0f} plies | {dt:.1f}s total | {dt / n:.2f}s/game")


if __name__ == "__main__":
    main()
