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

    # same trunk both sides, A's leaves scored by a separate value net, and
    # each side searching at its own c_puct
    python match.py --model-a 100000 --model-b 100000 \
        --value-model-a runs/10m/value_net/model_225000_vnet_fb2.pth \
        --engine mcts --c-puct-a 0.5 --c-puct-b 1.5 --games 500

    # MCTS tree reuse on one side only (each side keeps its own tree and
    # descends it by its own move plus the reply); per-game results to JSON
    python match.py --model-a 100000 --model-b 100000 --engine mcts \
        --tree-reuse-a on --tree-reuse-b off --results-json results.json
"""

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor

import chess
import torch

from play import load_model
from chess_engine import rules
from chess_engine.inference import select_policy_move, select_policy_topk_value_move
from chess_engine.rl_policy import elo_from_counts
from chess_engine.search import select_mcts_move
from chess_engine.search.mcts import pick_move, run_search, subtree

ENGINES = ["policy", "topk-value", "mcts"]


def random_opening(seed, n_plies):
    """Deterministic list of random legal moves from the start position.

    Stops early if the line ends the game (rules.outcome, so a threefold
    repetition counts): an opening never passes through a finished game.
    """
    board = chess.Board()
    rng = random.Random(seed)
    moves = []
    for _ in range(n_plies):
        if rules.outcome(board) is not None:
            break
        move = rng.choice(list(board.legal_moves))
        moves.append(move)
        board.push(move)
    return moves


def select_move(model, board, device, engine, temperature, mcts_opts,
                value_model=None):
    """Dispatch a move to the chosen engine (mirrors play.py).

    `value_model` (mcts only) scores leaves from a separate network, so priors
    and values can come from different checkpoints with different trunks.
    """
    if engine == "mcts":
        return select_mcts_move(
            model, board, device,
            num_simulations=mcts_opts["sims"], c_puct=mcts_opts["c_puct"],
            temperature=temperature, prior_temp=mcts_opts["prior_temp"],
            dirichlet_eps=mcts_opts["dirichlet_eps"],
            dirichlet_alpha=mcts_opts["dirichlet_alpha"],
            value_model=value_model,
            # required: an arena log must say which search rule it ran under
            repetition_draws=mcts_opts["repetition_draws"],
        )
    if engine == "topk-value":
        return select_policy_topk_value_move(model, board, device)
    return select_policy_move(model, board, device, temperature=temperature)


def select_mcts_move_reusing(model, board, device, temperature, mcts_opts,
                             value_model, tree):
    """MCTS move that reuses this side's previous tree. -> (move, new tree).

    `tree` is (root, plies at that search) from this side's previous call, or
    None on its first move. The kept subtree is the one under every move played
    since (its own move and the reply); subtree() returning None means a fresh
    search.
    """
    reuse = None
    if tree is not None:
        root, plies_at_search = tree
        reuse = subtree(root, board.move_stack[plies_at_search:])
    root = run_search(
        model, board, device,
        num_simulations=mcts_opts["sims"], c_puct=mcts_opts["c_puct"],
        prior_temp=mcts_opts["prior_temp"],
        dirichlet_eps=mcts_opts["dirichlet_eps"],
        dirichlet_alpha=mcts_opts["dirichlet_alpha"],
        value_model=value_model,
        repetition_draws=mcts_opts["repetition_draws"],
        reuse_root=reuse,
    )
    return pick_move(root, temperature), (root, len(board.move_stack))


def play_game(model_white, model_black, device, opening, max_plies,
              white_engine, black_engine, temperature, mcts_opts,
              value_white=None, value_black=None, mcts_opts_black=None):
    """Play one game from an opening line. Returns (result_str, total_plies).

    `mcts_opts` applies to White; `mcts_opts_black` (default: the same dict)
    applies to Black, so the two sides can search with different settings.
    An mcts side whose options say tree_reuse keeps its own search tree
    across its moves (select_mcts_move_reusing).

    The engine follows the model: each side uses whichever engine its model was
    assigned, regardless of color.
    """
    result, plies, _ = play_game_ending(
        model_white, model_black, device, opening, max_plies, white_engine,
        black_engine, temperature, mcts_opts, value_white, value_black,
        mcts_opts_black)
    return result, plies


def play_game_ending(model_white, model_black, device, opening, max_plies,
                     white_engine, black_engine, temperature, mcts_opts,
                     value_white=None, value_black=None, mcts_opts_black=None):
    """play_game, plus how it ended: -> (result_str, total_plies, ending).

    `ending` is the rules.outcome termination name (e.g. "CHECKMATE",
    "THREEFOLD_REPETITION") or "UNFINISHED" for a game that hit the ply cap.
    The opening is replayed move by move with the game-over check after each
    one, so an opening that finishes the game (e.g. reaches a threefold) ends
    it there instead of playing on.
    """
    board = chess.Board()
    for move in opening:
        board.push(move)
        if rules.outcome(board) is not None:
            break

    if mcts_opts_black is None:
        mcts_opts_black = mcts_opts
    plies = len(board.move_stack)
    trees = {chess.WHITE: None, chess.BLACK: None}  # colour -> (root, plies at search)
    while rules.outcome(board) is None and plies < max_plies:
        if board.turn == chess.WHITE:
            model, engine, opts, value = model_white, white_engine, mcts_opts, value_white
        else:
            model, engine, opts, value = model_black, black_engine, mcts_opts_black, value_black
        # absent key = off: off is today's search, so old option dicts are safe
        if engine == "mcts" and opts.get("tree_reuse", False):
            move, trees[board.turn] = select_mcts_move_reusing(
                model, board, device, temperature, opts, value, trees[board.turn])
        else:
            move = select_move(model, board, device, engine, temperature, opts, value)
        board.push(move)
        plies += 1

    outcome = rules.outcome(board)  # threefold repetition is an automatic draw
    if outcome is None:
        return "*", plies, "UNFINISHED"  # '*' = hit ply cap
    return outcome.result(), plies, outcome.termination.name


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
                 temperature, open_plies, mcts_opts, value_path_a=None,
                 value_path_b=None, mcts_opts_b=None, cpu_freeze=False):
    """Load this process's models into _CFG. cpu_freeze: on a CPU device,
    play.load_model(inference=True) (frozen channels_last nets; other devices
    ignore it)."""
    torch.set_num_threads(1)
    device = torch.device(device_str)

    def load(path):
        return load_model(path, device, inference=cpu_freeze)

    _CFG.update(
        device=device,
        model_a=load(path_a),
        model_b=load(path_b),
        value_a=load(value_path_a) if value_path_a else None,
        value_b=load(value_path_b) if value_path_b else None,
        max_plies=max_plies,
        engine_a=engine_a,
        engine_b=engine_b,
        temperature=temperature,
        open_plies=open_plies,
        mcts_opts_a=mcts_opts,
        mcts_opts_b=mcts_opts if mcts_opts_b is None else mcts_opts_b,
    )


def _play_job(job):
    game_idx, a_is_white, pair_seed = job
    opening = random_opening(pair_seed, _CFG["open_plies"])
    if a_is_white:
        white, white_engine, value_white = _CFG["model_a"], _CFG["engine_a"], _CFG["value_a"]
        black, black_engine, value_black = _CFG["model_b"], _CFG["engine_b"], _CFG["value_b"]
        opts_white, opts_black = _CFG["mcts_opts_a"], _CFG["mcts_opts_b"]
    else:
        white, white_engine, value_white = _CFG["model_b"], _CFG["engine_b"], _CFG["value_b"]
        black, black_engine, value_black = _CFG["model_a"], _CFG["engine_a"], _CFG["value_a"]
        # search options follow the MODEL across the colour swap, like the
        # model/engine/value triples above -- never the colour
        opts_white, opts_black = _CFG["mcts_opts_b"], _CFG["mcts_opts_a"]
    result, plies, ending = play_game_ending(
        white, black, _CFG["device"], opening, _CFG["max_plies"],
        white_engine, black_engine, _CFG["temperature"], opts_white,
        value_white, value_black, opts_black,
    )
    return game_idx, a_is_white, result, plies, ending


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


def format_endings(results):
    """'CHECKMATE 312, THREEFOLD_REPETITION 41, ...': game endings by
    termination, most common first (ties by name), from _play_job results."""
    counts = {}
    for *_, ending in results:
        counts[ending] = counts.get(ending, 0) + 1
    return ", ".join(f"{name} {k}" for name, k in
                     sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def bar(n, total):
    width = round(20 * n / total) if total else 0
    return "█" * width


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-a", required=True, help="run number or checkpoint path (Model A)")
    parser.add_argument("--model-b", required=True, help="run number or checkpoint path (Model B)")
    parser.add_argument("--value-model-a", default=None,
                        help="mcts: score Model A's leaves with this separate "
                             "value net (priors still come from --model-a)")
    parser.add_argument("--value-model-b", default=None,
                        help="mcts: score Model B's leaves with this separate "
                             "value net (priors still come from --model-b)")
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
    parser.add_argument("--c-puct-a", type=float, default=None,
                        help="mcts: exploration constant for Model A "
                             "(defaults to --c-puct)")
    parser.add_argument("--c-puct-b", type=float, default=None,
                        help="mcts: exploration constant for Model B "
                             "(defaults to --c-puct)")
    parser.add_argument("--repetition-draws", default="on", choices=["on", "off"],
                        help="mcts: score repeated positions in the search as "
                             "draws (off = fivefold only, the old search rule). "
                             "Games are adjudicated at threefold either way")
    parser.add_argument("--repetition-draws-a", default=None, choices=["on", "off"],
                        help="mcts: --repetition-draws for Model A "
                             "(defaults to --repetition-draws)")
    parser.add_argument("--repetition-draws-b", default=None, choices=["on", "off"],
                        help="mcts: --repetition-draws for Model B "
                             "(defaults to --repetition-draws)")
    parser.add_argument("--tree-reuse", default="off", choices=["on", "off"],
                        help="mcts: each side starts its search from the subtree "
                             "of its previous search under the two moves played "
                             "since, topped up to --sims root visits")
    parser.add_argument("--tree-reuse-a", default=None, choices=["on", "off"],
                        help="mcts: --tree-reuse for Model A (defaults to --tree-reuse)")
    parser.add_argument("--tree-reuse-b", default=None, choices=["on", "off"],
                        help="mcts: --tree-reuse for Model B (defaults to --tree-reuse)")
    parser.add_argument("--prior-temp", type=float, default=1.0, help="mcts: policy-prior temperature")
    parser.add_argument("--dirichlet-eps", type=float, default=0.0, help="mcts: root noise weight (0 = off)")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3, help="mcts: root noise alpha")
    parser.add_argument("--open-plies", type=int, default=6, help="random plies injected per opening")
    parser.add_argument("--max-plies", type=int, default=300, help="ply cap; unfinished games count as '*'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"],
                        help="cpu is fastest for this small model")
    parser.add_argument("--cpu-freeze", default="on", choices=["on", "off"],
                        help="--device cpu: play with frozen channels_last nets "
                             "(play.freeze_for_cpu, ~2.3x faster forwards, rounding "
                             "differs from eager by ~1e-5); off = the eager nets")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel processes; only worth it for many games")
    parser.add_argument("--results-json", default=None,
                        help="write the per-game results, in game order, as a JSON "
                             "list of [game_idx, a_is_white, result, plies, ending]")
    args = parser.parse_args()

    engine_a = args.engine_a or args.engine
    engine_b = args.engine_b or args.engine
    c_puct_a = args.c_puct if args.c_puct_a is None else args.c_puct_a
    c_puct_b = args.c_puct if args.c_puct_b is None else args.c_puct_b
    rep_a = args.repetition_draws_a or args.repetition_draws
    rep_b = args.repetition_draws_b or args.repetition_draws
    reuse_a = args.tree_reuse_a or args.tree_reuse
    reuse_b = args.tree_reuse_b or args.tree_reuse

    def _opts(c_puct, rep, reuse):
        return {
            "sims": args.sims,
            "c_puct": c_puct,
            "prior_temp": args.prior_temp,
            "dirichlet_eps": args.dirichlet_eps,
            "dirichlet_alpha": args.dirichlet_alpha,
            "repetition_draws": rep == "on",
            "tree_reuse": reuse == "on",
        }

    mcts_opts_a = _opts(c_puct_a, rep_a, reuse_a)
    mcts_opts_b = _opts(c_puct_b, rep_b, reuse_b)

    cpu_freeze = args.cpu_freeze == "on"
    jobs = build_jobs(args.games, args.seed)
    va = f"  value={args.value_model_a}" if args.value_model_a else ""
    vb = f"  value={args.value_model_b}" if args.value_model_b else ""
    ca = f"  c_puct={c_puct_a}" if c_puct_a != c_puct_b else ""
    cb = f"  c_puct={c_puct_b}" if c_puct_a != c_puct_b else ""
    ra = f"  repetition_draws={rep_a}" if rep_a != rep_b else ""
    rb = f"  repetition_draws={rep_b}" if rep_a != rep_b else ""
    rep = f" | repetition_draws={rep_a}" if rep_a == rep_b else ""
    ta = f"  tree_reuse={reuse_a}" if reuse_a != reuse_b else ""
    tb = f"  tree_reuse={reuse_b}" if reuse_a != reuse_b else ""
    reuse = f" | tree_reuse={reuse_a}" if reuse_a == reuse_b else ""
    print(f"Model A: {args.model_a}  (engine={engine_a}){va}{ca}{ra}{ta}")
    print(f"Model B: {args.model_b}  (engine={engine_b}){vb}{cb}{rb}{tb}")
    freeze = f" | cpu_freeze={args.cpu_freeze}" if args.device == "cpu" else ""
    print(f"{args.games} games | device={args.device}{freeze} | "
          f"workers={args.workers}{rep}{reuse}\n")

    t0 = time.time()
    if args.workers > 1:
        init_args = (args.model_a, args.model_b, args.device, args.max_plies,
                     engine_a, engine_b, args.temperature, args.open_plies, mcts_opts_a,
                     args.value_model_a, args.value_model_b, mcts_opts_b, cpu_freeze)
        with ProcessPoolExecutor(max_workers=args.workers,
                                 initializer=_init_worker, initargs=init_args) as ex:
            results = list(ex.map(_play_job, jobs))
    else:
        _init_worker(args.model_a, args.model_b, args.device, args.max_plies,
                     engine_a, engine_b, args.temperature, args.open_plies, mcts_opts_a,
                     args.value_model_a, args.value_model_b, mcts_opts_b, cpu_freeze)
        results = [_play_job(job) for job in jobs]
    dt = time.time() - t0
    if args.results_json:
        with open(args.results_json, "w") as f:
            json.dump(results, f)

    tally = {"A": 0, "B": 0, "draw": 0, "unfinished": 0}
    total_plies = 0
    for _, a_is_white, result, plies, _ in results:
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
        _, elo, se = elo_from_counts(tally["A"], tally["B"], tally["draw"])
        if elo is not None:
            print(f"  Elo(A vs B): {elo:+.1f} +/- {se:.1f} (SE, completed games)")
    print(f"  avg length {total_plies / n:.0f} plies | {dt:.1f}s total | {dt / n:.2f}s/game")
    print(f"  endings: {format_endings(results)}")


if __name__ == "__main__":
    main()
