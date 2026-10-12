"""Play a match between two ChessModel checkpoints and report W-L-D stats.

Two checkpoints play N games. Colors alternate and each opening is played twice
with reversed colors (paired), so the score is not biased by who got White or by
opening luck. A few random opening plies are injected per pair so the otherwise
deterministic (argmax) engines produce distinct games.

The printed Elo +/- SE is the logistic Elo of A's score over completed games
with the standard error of independent games (rl_policy.elo_from_counts; it
ignores the pairing): a match statistic between these two checkpoints, not a
rating on any external scale.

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

    # lockstep: 16 games in flight per worker, batched forwards on the GPU
    python match.py --model-a 100000 --model-b 50000 --engine mcts --games 500 \
        --device mps --workers 8 --lockstep on --lockstep-games 16

--tree-reuse on (the default since 2026-10-07; mcts only): each side starts
its search from the subtree of its previous search. With --dirichlet-eps 0 a
reused search matched the fresh search's move on every ply tested
(tasks/todo_tree_reuse.md) with fewer evaluations; an arena is still not
byte-identical to an off one. --tree-reuse off (or -a/-b off on an mcts side)
prints a warning. Arenas before 2026-10-07 ran off.

--prior-boost-a/-b DELTA (default off): that side's search moves DELTA of
prior mass onto rank 1 at every expansion, taken from ranks 3-10
(inference.reshape_priors; tasks/todo_prior_reshape_gen03.md). A negative
DELTA moves it the other way. Refused unless that side's engine is mcts and
DELTA is finite.

--cpu-freeze on (the default; --device cpu only): every net is loaded with
play.load_model(inference=True), a frozen channels_last copy (play.freeze_for_cpu).
A 500-game gen_03 vs gen_00 arena at 5 workers ran 1.79x faster than eager
(1.116 vs 1.998 s/game, means of two runs each) with the same W-L-D (tasks/todo_cpu_analysis.md §12,
bench/batched_mcts/results/mcts_speed/arena_s1g2_*_20261006*). The frozen
nets round differently from eager (~1e-5), so a frozen game can differ from
an eager one; --cpu-freeze off restores the eager nets.

--lockstep on (mcts on both sides; default off): each worker plays its share
of the games (every --workers-th job) with up to --lockstep-games of them in
flight. Every step collects the one position each game's search is waiting
on and evaluates them in at most TWO batched forwards, one per model
(inference.policy_value_eval_batch). Pairs are jobs (2k, 2k+1), so with an
even --workers each worker gets one colour assignment only. Its games do not
stay in phase (searches yield different numbers of requests), so each step's
two forwards carry about half the games each: mean batch 4.0 at
--lockstep-games 8, 8 workers (bench/batched_mcts/results/mcts_speed/
arena_step2_gate2_day_B8.summary.json, batch_hist). Each game's searches are the sequential
ones (mcts.search_coroutine), so with identical evaluator outputs the games
equal --lockstep off move for move (bench/batched_mcts/gate_arena_identity.py).
A batched forward rounds differently from batch-1 forwards, so real lockstep
games can differ. Refused with --temperature above 0 (the move draw uses the
global torch RNG, whose order lockstep would change) and --dirichlet-eps above
0 (the noise is seeded from OS entropy, so no run reproduces another and no
identity check is possible), with --value-model-a/-b, with
--prior-boost-a/-b, with non-mcts engines and with --workers below 1. Game
order, openings and seeds do not depend on --lockstep-games or --workers.

--mps-freeze {off,on,on_cl} (default off; --device mps only, other devices
ignore it): the two nets are loaded with play.load_model(mps_freeze=...), a
traced and frozen copy on MPS (play.freeze_for_device; on_cl = channels_last).
Refused with --value-model-a/-b: the value nets would stay eager
(_init_worker), a mix no arena has checked.

--lockstep auto / --device auto (defaults stay off / cpu until D2 of
tasks/todo_overnight_speed.md passes; resolve_auto): lockstep on MPS
(--lockstep-games 64, --mps-freeze AUTO_MPS_FREEZE) when lockstep supports the
configuration (mcts on both sides, --temperature 0, --dirichlet-eps 0, no
value model, no prior boost; match has one --prior-temp) and MPS is present;
every other configuration resolves to today's sequential frozen CPU. Explicit
flags win: --lockstep-games and --mps-freeze when given, --device mps with
--lockstep auto (lockstep if supported, else sequential MPS), --lockstep on
with --device auto (MPS when present), --device auto with --lockstep off
(cpu). The header line and --summary-json's "args" show the resolved values;
"args_cli" keeps the command line as parsed.
"""

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import chess
import torch

from play import MPS_FREEZE, load_model
from chess_engine import rules
from chess_engine.inference import (policy_value_eval_batch, select_policy_move,
                                    select_policy_topk_value_move,
                                    select_value_move)
from chess_engine.rl_policy import elo_from_counts
from chess_engine.search import select_mcts_move
from chess_engine.search.lockstep import run_lockstep
from chess_engine.search.mcts import pick_move, run_search, subtree

ENGINES = ["policy", "topk-value", "value", "mcts"]
LOCKSTEP_GAMES = 16  # --lockstep-games when not given
AUTO_LOCKSTEP_GAMES = 64  # ... when --lockstep auto picks lockstep
AUTO_MPS_FREEZE = "off"  # --mps-freeze when --lockstep auto picks lockstep (set by D2)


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
            # absent key = off: old option dicts are safe
            prior_reshape=mcts_opts.get("prior_reshape"),
        )
    if engine == "topk-value":
        return select_policy_topk_value_move(model, board, device)
    if engine == "value":
        return select_value_move(model, board, device)
    return select_policy_move(model, board, device, temperature=temperature)


def _search_kwargs(mcts_opts, reuse_root):
    """search_coroutine keyword arguments from a side's mcts options
    (run_search takes these plus prior_temp, prior_reshape and value_model)."""
    return dict(num_simulations=mcts_opts["sims"], c_puct=mcts_opts["c_puct"],
                dirichlet_eps=mcts_opts["dirichlet_eps"],
                dirichlet_alpha=mcts_opts["dirichlet_alpha"],
                repetition_draws=mcts_opts["repetition_draws"],
                reuse_root=reuse_root)


def _reuse_root(tree, board):
    """The subtree of this side's previous search to start from, or None.

    `tree` is (root, plies at that search) or None on the side's first move.
    The kept subtree is the one under every move played since (its own move
    and the reply); subtree() returning None means a fresh search.
    """
    if tree is None:
        return None
    root, plies_at_search = tree
    return subtree(root, board.move_stack[plies_at_search:])


def select_mcts_move_reusing(model, board, device, temperature, mcts_opts,
                             value_model, tree):
    """MCTS move that reuses this side's previous tree. -> (move, new tree).

    `tree` is (root, plies at that search) from this side's previous call, or
    None on its first move (_reuse_root).
    """
    root = run_search(model, board, device, prior_temp=mcts_opts["prior_temp"],
                      prior_reshape=mcts_opts.get("prior_reshape"),
                      value_model=value_model,
                      **_search_kwargs(mcts_opts, _reuse_root(tree, board)))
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
    """
    return play_game_moves(model_white, model_black, device, opening, max_plies,
                           white_engine, black_engine, temperature, mcts_opts,
                           value_white, value_black, mcts_opts_black)[:3]


def _game_flow(opening, max_plies):
    """One game's course as a generator: yields the live board whenever a
    move is due and receives that move; returns (result_str, total_plies,
    ending, uci moves from the start position, opening included).

    The opening is replayed move by move with the game-over check after each
    one, so an opening that finishes the game (e.g. reaches a threefold) ends
    it there instead of playing on. Shared by the sequential games
    (play_game_moves) and the lockstep ones (play_jobs_lockstep).
    """
    board = chess.Board()
    for move in opening:
        board.push(move)
        if rules.outcome(board) is not None:
            break
    plies = len(board.move_stack)
    while rules.outcome(board) is None and plies < max_plies:
        board.push((yield board))
        plies += 1
    outcome = rules.outcome(board)  # threefold repetition is an automatic draw
    uci = [m.uci() for m in board.move_stack]
    if outcome is None:
        return "*", plies, "UNFINISHED", uci  # '*' = hit ply cap
    return outcome.result(), plies, outcome.termination.name, uci


def play_game_moves(model_white, model_black, device, opening, max_plies,
                    white_engine, black_engine, temperature, mcts_opts,
                    value_white=None, value_black=None, mcts_opts_black=None):
    """play_game_ending plus the game's moves: -> (result_str, total_plies,
    ending, uci moves from the start position)."""
    if mcts_opts_black is None:
        mcts_opts_black = mcts_opts
    trees = {chess.WHITE: None, chess.BLACK: None}  # colour -> (root, plies at search)
    game, move = _game_flow(opening, max_plies), None
    while True:
        try:
            board = game.send(move)  # the first send(None) starts it
        except StopIteration as done:
            return done.value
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
                 value_path_b=None, mcts_opts_b=None, cpu_freeze=False,
                 mps_freeze="off"):
    """Load this process's models into _CFG. cpu_freeze: on a CPU device,
    play.load_model(inference=True) (frozen channels_last nets; other devices
    ignore it). mps_freeze: on an MPS device, the two nets (never the value
    nets) are play.load_model(mps_freeze=...) frozen copies; other devices
    ignore it."""
    torch.set_num_threads(1)
    device = torch.device(device_str)

    def load(path, mps_freeze="off"):
        return load_model(path, device, inference=cpu_freeze, mps_freeze=mps_freeze)

    _CFG.update(
        device=device,
        model_a=load(path_a, mps_freeze),
        model_b=load(path_b, mps_freeze),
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
    """One game of the match. -> (game_idx, a_is_white, result, plies, ending,
    uci moves)."""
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
    result, plies, ending, uci = play_game_moves(
        white, black, _CFG["device"], opening, _CFG["max_plies"],
        white_engine, black_engine, _CFG["temperature"], opts_white,
        value_white, value_black, opts_black,
    )
    return game_idx, a_is_white, result, plies, ending, uci


def _lockstep_game(job, opts, open_plies, max_plies, temperature):
    """One arena game for search.lockstep.run_lockstep: _game_flow from the
    job's opening, each move searched by its side's net (model index 0 = "a",
    1 = "b") with that side's options (_search_kwargs), each colour keeping
    its own tree when its side reuses trees (_reuse_root), the move picked by
    pick_move. Returns _play_job's tuple."""
    game_idx, a_is_white, pair_seed = job
    flow = _game_flow(random_opening(pair_seed, open_plies), max_plies)
    trees = {chess.WHITE: None, chess.BLACK: None}  # colour -> (root, plies at search)
    move = None
    while True:
        try:
            board = flow.send(move)  # the first send(None) starts it
        except StopIteration as done:
            return (game_idx, a_is_white, *done.value)
        side = 0 if (board.turn == chess.WHITE) == a_is_white else 1
        reuse_on = opts[side].get("tree_reuse", False)
        reuse = _reuse_root(trees[board.turn], board) if reuse_on else None
        root = yield board, _search_kwargs(opts[side], reuse), side
        if reuse_on:
            trees[board.turn] = (root, len(board.move_stack))
        move = pick_move(root, temperature)
        root = None  # not held through the next search (a kept tree lives in `trees`)


def play_jobs_lockstep(jobs, batch_games, batch_hist=None):
    """Play `jobs` (build_jobs tuples) with up to `batch_games` games in
    flight, on this process's _CFG. -> _play_job's tuples, in `jobs` order.
    `batch_hist` (a Counter) counts the sizes of the batched forwards.

    Each game is a _lockstep_game played by the shared driver
    (search.lockstep.run_lockstep): every step evaluates the waiting position
    of every game in flight in at most two batched forwards, "a" then "b",
    then hands each search its result; a finished game is replaced from the
    queue after the step. Each move's search is a search_coroutine with
    _play_job's options and each game's course is _game_flow, so the games
    are the sequential ones when the batched evaluator returns what the
    per-board one does. mcts only, temperature and Dirichlet noise 0, no
    value models: refused here and by main.
    """
    cfg = _CFG
    if batch_games < 1:
        raise ValueError("lockstep needs batch_games >= 1")
    if cfg["engine_a"] != "mcts" or cfg["engine_b"] != "mcts":
        raise ValueError("lockstep needs the mcts engine on both sides")
    if cfg["value_a"] is not None or cfg["value_b"] is not None:
        raise ValueError("lockstep does not support value models")
    if any(cfg[k].get("prior_reshape") is not None for k in ("mcts_opts_a", "mcts_opts_b")):
        raise ValueError("lockstep does not support prior_reshape")
    if cfg["temperature"] > 0 or any(cfg[k]["dirichlet_eps"] > 0
                                     for k in ("mcts_opts_a", "mcts_opts_b")):
        raise ValueError("lockstep needs temperature 0 and Dirichlet eps 0")
    opts = (cfg["mcts_opts_a"], cfg["mcts_opts_b"])
    prior_temp = opts[0]["prior_temp"]
    if opts[1]["prior_temp"] != prior_temp:  # a statement: python -O keeps it
        raise ValueError("lockstep needs one prior_temp for both models")
    starts = [(job[0], partial(_lockstep_game, job, opts, cfg["open_plies"],
                               cfg["max_plies"], cfg["temperature"])) for job in jobs]
    results = run_lockstep(starts, (cfg["model_a"], cfg["model_b"]), cfg["device"],
                           prior_temp, batch_games, batch_hist,
                           evaluate=policy_value_eval_batch)
    return [results[job[0]] for job in jobs]


def _play_lockstep_chunk(task):
    """Worker entry: (jobs, batch_games) -> (results, batch-size Counter)."""
    jobs, batch_games = task
    hist = Counter()
    return play_jobs_lockstep(jobs, batch_games, hist), hist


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
    for row in results:
        ending = row[4]
        counts[ending] = counts.get(ending, 0) + 1
    return ", ".join(f"{name} {k}" for name, k in
                     sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def bar(n, total):
    width = round(20 * n / total) if total else 0
    return "█" * width


def reuse_warning(engine_a, engine_b, reuse_a, reuse_b):
    """Warning when an mcts side plays with tree reuse off, or None. Not a
    refusal: off is a valid search, only slower (reuse is the default)."""
    off = [name for name, engine, reuse in (("A", engine_a, reuse_a), ("B", engine_b, reuse_b))
           if engine == "mcts" and reuse == "off"]
    if not off:
        return None
    return (f"warning: tree reuse is off for Model {' and '.join(off)}: each search "
            f"starts fresh, so the arena is slower than the default (--tree-reuse on)")


def lockstep_refusal(args, engine_a, engine_b):
    """Why lockstep cannot play this configuration (the first reason, as
    main's error message), or None when it can. --lockstep-games and
    --workers are checked in main once lockstep is resolved."""
    if engine_a != "mcts" or engine_b != "mcts":
        return "--lockstep on needs the mcts engine on both sides"
    if args.temperature > 0 or args.dirichlet_eps > 0:
        return ("--lockstep on needs --temperature 0 (the move draw uses the "
                "global torch RNG) and --dirichlet-eps 0 (the noise is not "
                "reproducible)")
    if args.value_model_a or args.value_model_b:
        return "--lockstep on does not support --value-model-a/-b"
    if args.prior_boost_a is not None or args.prior_boost_b is not None:
        return "--lockstep on does not support --prior-boost-a/-b"
    return None


def resolve_auto(args, engine_a, engine_b, mps_available):
    """--lockstep / --device / --lockstep-games / --mps-freeze as the run
    plays them. -> (lockstep bool, device str, lockstep_games, mps_freeze).

    --lockstep auto picks lockstep when lockstep_refusal finds nothing,
    --temperature and --dirichlet-eps are exactly 0, and the device is (or,
    under --device auto, resolves to) mps; --device auto
    is mps when lockstep is on (explicitly or by auto) and `mps_available`,
    else cpu. A given --lockstep-games / --mps-freeze wins; otherwise they
    are AUTO_LOCKSTEP_GAMES / AUTO_MPS_FREEZE when auto picked lockstep, else
    LOCKSTEP_GAMES / "off". Pure: main passes torch.backends.mps.is_available().
    """
    # exactly 0: a negative or NaN value passes lockstep_refusal's "> 0" test
    supported = (lockstep_refusal(args, engine_a, engine_b) is None
                 and args.temperature == 0 and args.dirichlet_eps == 0)
    if args.lockstep == "auto":
        if args.device == "auto":
            lockstep = supported and mps_available
            device = "mps" if lockstep else "cpu"
        else:
            device = args.device
            lockstep = supported and device == "mps"
    else:
        lockstep = args.lockstep == "on"
        device = args.device
        if device == "auto":
            device = "mps" if lockstep and mps_available else "cpu"
    by_auto = lockstep and args.lockstep == "auto"
    games = args.lockstep_games
    if games is None:
        games = AUTO_LOCKSTEP_GAMES if by_auto else LOCKSTEP_GAMES
    mps_freeze = args.mps_freeze
    if mps_freeze is None:
        mps_freeze = AUTO_MPS_FREEZE if by_auto else "off"
    return lockstep, device, games, mps_freeze


def build_parser():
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
                        help="sampling temperature (0 = argmax; ignored by topk-value and value)")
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
    parser.add_argument("--tree-reuse", default="on", choices=["on", "off"],
                        help="mcts: each side starts its search from the subtree "
                             "of its previous search under the two moves played "
                             "since, topped up to --sims root visits (default on; "
                             "off prints a warning)")
    parser.add_argument("--tree-reuse-a", default=None, choices=["on", "off"],
                        help="mcts: --tree-reuse for Model A (defaults to --tree-reuse)")
    parser.add_argument("--tree-reuse-b", default=None, choices=["on", "off"],
                        help="mcts: --tree-reuse for Model B (defaults to --tree-reuse)")
    parser.add_argument("--prior-temp", type=float, default=1.0, help="mcts: policy-prior temperature")
    parser.add_argument("--prior-boost-a", type=float, default=None,
                        help="mcts: Model A's search moves this much prior mass "
                             "onto rank 1 from ranks 3-10 at every expansion "
                             "(inference.reshape_priors; default off)")
    parser.add_argument("--prior-boost-b", type=float, default=None,
                        help="mcts: --prior-boost-a for Model B")
    parser.add_argument("--dirichlet-eps", type=float, default=0.0, help="mcts: root noise weight (0 = off)")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3, help="mcts: root noise alpha")
    parser.add_argument("--open-plies", type=int, default=6, help="random plies injected per opening")
    parser.add_argument("--max-plies", type=int, default=300, help="ply cap; unfinished games count as '*'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "mps", "cuda"],
                        help="cpu is fastest for this small model without lockstep; "
                             "auto = mps when lockstep is on and MPS is present, else "
                             "cpu (module docstring)")
    parser.add_argument("--cpu-freeze", default="on", choices=["on", "off"],
                        help="--device cpu: on (default) = play with frozen "
                             "channels_last nets (play.freeze_for_cpu, ~2.3x faster "
                             "forwards, 1.79x faster 500-game arenas at 5 workers; "
                             "rounding differs from eager by ~1e-5 at batch 1); "
                             "off = the eager nets. Other devices ignore it")
    parser.add_argument("--mps-freeze", default=None, choices=list(MPS_FREEZE),
                        help="--device mps: on = play with traced, frozen nets "
                             "(play.freeze_for_device), on_cl = the same with "
                             "channels_last, off = the eager nets. Default off, or "
                             "AUTO_MPS_FREEZE when --lockstep auto picks lockstep. "
                             "Other devices ignore it; refused with --value-model-a/-b")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel processes; only worth it for many games")
    parser.add_argument("--lockstep", default="off", choices=["auto", "on", "off"],
                        help="mcts: each worker plays --lockstep-games games at once "
                             "with batched forwards (module docstring); off = one "
                             "game per worker, one forward per position; auto = on "
                             "when lockstep supports the configuration and the "
                             "device is (or --device auto finds) mps, else off")
    parser.add_argument("--lockstep-games", type=int, default=None,
                        help="--lockstep on: games in flight per worker (each "
                             "step's two forwards, one per model, carry about half "
                             f"of them each). Default {LOCKSTEP_GAMES}, or "
                             f"{AUTO_LOCKSTEP_GAMES} when --lockstep auto picks lockstep")
    parser.add_argument("--results-json", default=None,
                        help="write the per-game results, in game order, as a JSON "
                             "list of [game_idx, a_is_white, result, plies, ending, "
                             "uci moves from the start position]")
    parser.add_argument("--summary-json", default=None,
                        help="write the run's totals (W-L-D, Elo, seconds per game, "
                             "options) as one JSON object: \"args\" holds the resolved "
                             "options, \"args_cli\" the command line as parsed")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    engine_a = args.engine_a or args.engine
    engine_b = args.engine_b or args.engine
    c_puct_a = args.c_puct if args.c_puct_a is None else args.c_puct_a
    c_puct_b = args.c_puct if args.c_puct_b is None else args.c_puct_b
    rep_a = args.repetition_draws_a or args.repetition_draws
    rep_b = args.repetition_draws_b or args.repetition_draws
    reuse_a = args.tree_reuse_a or args.tree_reuse
    reuse_b = args.tree_reuse_b or args.tree_reuse
    if (msg := reuse_warning(engine_a, engine_b, reuse_a, reuse_b)) is not None:
        print(f"match: {msg}", file=sys.stderr)
    for side, boost, engine in (("a", args.prior_boost_a, engine_a),
                                ("b", args.prior_boost_b, engine_b)):
        if boost is not None and (engine != "mcts" or not math.isfinite(boost)):
            parser.error(f"--prior-boost-{side} needs the mcts engine on that side "
                         "and a finite value")
    if args.lockstep == "on" and (msg := lockstep_refusal(args, engine_a, engine_b)):
        parser.error(msg)
    lockstep, device, lockstep_games, mps_freeze = resolve_auto(
        args, engine_a, engine_b, torch.backends.mps.is_available())
    if lockstep:
        if lockstep_games < 1:
            parser.error("--lockstep-games must be >= 1")
        if args.workers < 1:
            parser.error("--lockstep on needs --workers >= 1")
    if mps_freeze != "off" and (args.value_model_a or args.value_model_b):
        parser.error("--mps-freeze does not support --value-model-a/-b")
    resolved = dict(vars(args), lockstep="on" if lockstep else "off", device=device,
                    lockstep_games=lockstep_games, mps_freeze=mps_freeze)

    def _opts(c_puct, rep, reuse, boost):
        return {
            "sims": args.sims,
            "c_puct": c_puct,
            "prior_temp": args.prior_temp,
            "prior_reshape": boost,
            "dirichlet_eps": args.dirichlet_eps,
            "dirichlet_alpha": args.dirichlet_alpha,
            "repetition_draws": rep == "on",
            "tree_reuse": reuse == "on",
        }

    mcts_opts_a = _opts(c_puct_a, rep_a, reuse_a, args.prior_boost_a)
    mcts_opts_b = _opts(c_puct_b, rep_b, reuse_b, args.prior_boost_b)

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
    pa = f"  prior_boost={args.prior_boost_a:+g}" if args.prior_boost_a is not None else ""
    pb = f"  prior_boost={args.prior_boost_b:+g}" if args.prior_boost_b is not None else ""
    print(f"Model A: {args.model_a}  (engine={engine_a}){va}{ca}{ra}{ta}{pa}")
    print(f"Model B: {args.model_b}  (engine={engine_b}){vb}{cb}{rb}{tb}{pb}")
    auto_dev = " (auto)" if args.device == "auto" else ""
    freeze = (f" | cpu_freeze={args.cpu_freeze}" if device == "cpu" else
              f" | mps_freeze={mps_freeze}" if device == "mps" else "")
    auto_ls = f" | lockstep={resolved['lockstep']} (auto)" if args.lockstep == "auto" else ""
    ls = f" | lockstep_games={lockstep_games}" if lockstep else ""
    print(f"{args.games} games | device={device}{auto_dev}{freeze} | "
          f"workers={args.workers}{auto_ls}{ls}{rep}{reuse}\n")

    init_args = (args.model_a, args.model_b, device, args.max_plies,
                 engine_a, engine_b, args.temperature, args.open_plies, mcts_opts_a,
                 args.value_model_a, args.value_model_b, mcts_opts_b, cpu_freeze,
                 mps_freeze)
    hist = Counter()
    t0 = time.time()
    if lockstep:
        # every --workers-th job per worker; pairs are (2k, 2k+1), so with an
        # even --workers a worker gets one colour assignment only
        tasks = [(jobs[i::args.workers], lockstep_games)
                 for i in range(min(args.workers, len(jobs)))]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers,
                                     initializer=_init_worker, initargs=init_args) as ex:
                chunks = list(ex.map(_play_lockstep_chunk, tasks))
        else:
            _init_worker(*init_args)
            chunks = [_play_lockstep_chunk(task) for task in tasks]
        results = sorted((r for rows, _ in chunks for r in rows), key=lambda r: r[0])
        for _, h in chunks:
            hist.update(h)
    elif args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 initializer=_init_worker, initargs=init_args) as ex:
            results = list(ex.map(_play_job, jobs))
    else:
        _init_worker(*init_args)
        results = [_play_job(job) for job in jobs]
    dt = time.time() - t0
    if args.results_json:
        with open(args.results_json, "w") as f:
            json.dump(results, f)

    tally = {"A": 0, "B": 0, "draw": 0, "unfinished": 0}
    total_plies = 0
    for _, a_is_white, result, plies, *_ in results:
        tally[score_for_a(result, a_is_white)] += 1
        total_plies += plies

    n = len(results)
    decisive = tally["A"] + tally["B"] + tally["draw"]
    a_points = tally["A"] + 0.5 * tally["draw"]

    print(f"  A wins:     {tally['A']:>3}  {bar(tally['A'], n)}")
    print(f"  B wins:     {tally['B']:>3}  {bar(tally['B'], n)}")
    print(f"  draws:      {tally['draw']:>3}  {bar(tally['draw'], n)}")
    print(f"  unfinished: {tally['unfinished']:>3}  {bar(tally['unfinished'], n)}  (hit {args.max_plies}-ply cap)")
    _, elo, se = elo_from_counts(tally["A"], tally["B"], tally["draw"])
    if decisive:
        print(f"\n  A score: {a_points:.1f}/{decisive} completed ({tally['A']}-{tally['B']}-{tally['draw']} W-L-D)")
        if elo is not None:
            print(f"  Elo(A vs B): {elo:+.1f} +/- {se:.1f} (SE, completed games)")
    print(f"  avg length {total_plies / n:.0f} plies | {dt:.1f}s total | {dt / n:.2f}s/game")
    print(f"  endings: {format_endings(results)}")
    forwards = sum(hist.values())
    if lockstep:
        print(f"  lockstep: {forwards} batched forwards, mean batch "
              f"{sum(b * k for b, k in hist.items()) / max(forwards, 1):.1f}")
    if args.summary_json:
        summary = {"args": resolved, "args_cli": vars(args), "games": n, "seconds": round(dt, 2),
                   "s_per_game": round(dt / n, 4), "avg_plies": round(total_plies / n, 2),
                   "W": tally["A"], "L": tally["B"], "D": tally["draw"],
                   "unfinished": tally["unfinished"],
                   "elo": None if elo is None else round(elo, 2),
                   "elo_se": None if se is None else round(se, 2),
                   "batch_hist": {str(b): hist[b] for b in sorted(hist)}}
        with open(args.summary_json, "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
