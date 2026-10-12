"""Report only (tasks/todo_overnight_speed.md §5, after the gates table): a
first look at what virtual loss (C4) does to the search. No gate.

  python bench/batched_mcts/vl_report.py <model.pth> <out.json> [--positions 500] [--sims 100]
      [--batch 64]
  python bench/batched_mcts/vl_report.py --test

Positions: random-move games, seed 0, 0-119 plies (gate_freeze.py's
generator; a position with no legal move is skipped and replaced), full move
stacks. Each position is a one-move game through search.lockstep.run_lockstep
(the production driver; it flattens a search's list of requests, and drive /
run_search refuse vl_k > 1): the game yields one search request (Dirichlet
off, --sims simulations, c_puct 1.5, repetition draws on, a fresh tree) and
returns root_visit_policy(root). CPU, the eager net (play.load_model), the
batched evaluator, --batch games in flight. Configurations, as search kwargs:
  k1   vl_k 1               (today's path)
  v4   vl_k 4, vl_frac 1.0  (selfplay_gen --vl-k 4)
  v46  vl_k 4, vl_frac 0.6  (selfplay_gen --vl-k 4 --vl-frac 0.6)
Per configuration against k1, over the positions: top-move agreement (the
argmax of pi, ties by UCI as pick_move at temperature 0) and the total
variation distance 0.5 * sum |pi - pi_k1| (mean, median, max); mean
collisions per search if the searched root exposes `vl_collisions` (an
assumption about C4's API; null otherwise). Writes <out.json>, prints one
line per configuration.

Needs C4: on a tree whose search_coroutine has no vl_k argument it exits 2
with "vl_report: needs C4 ...".

--test: on a random-init net (8 positions, 8 simulations) with a stand-in
search_coroutine that accepts vl_k and vl_frac (vl_k > 1 searches half
the simulations, so pi differs): k1 vs itself agrees on every move with TVD 0;
the stand-in differs; a search without vl_k gives the "needs C4" exit; the
TVD and top-move helpers on fixed numbers.
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
from functools import partial

import chess
import torch

CONFIGS = {"k1": {"vl_k": 1, "vl_frac": 1.0}, "v4": {"vl_k": 4, "vl_frac": 1.0},
           "v46": {"vl_k": 4, "vl_frac": 0.6}}
C_PUCT = 1.5


def positions(n, seed=0):
    """n boards with a legal move: random-move games of 0-119 plies."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        board = chess.Board()
        for _ in range(rng.randrange(120)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            out.append(board)
    return out


def one_move_game(board, kwargs):
    """A run_lockstep game: one search request, then pi and the collision count."""
    from chess_engine.search.mcts import root_visit_policy
    root = yield board, dict(kwargs), 0
    return root_visit_policy(root), getattr(root, "vl_collisions", None)


def top_move(pi):
    best = max(pi.values())
    return min((m for m, p in pi.items() if p == best), key=lambda m: m.uci())


def tvd(a, b):
    return 0.5 * sum(abs(a.get(m, 0.0) - b.get(m, 0.0)) for m in set(a) | set(b))


class NeedsC4(Exception):
    pass


def search_all(model, boards, sims, batch, cfg):
    """{index: (pi, collisions)} for one configuration."""
    from chess_engine.search.lockstep import run_lockstep
    kwargs = dict(num_simulations=sims, c_puct=C_PUCT, dirichlet_eps=0.0,
                  repetition_draws=True, **cfg)
    starts = [(i, partial(one_move_game, b, kwargs)) for i, b in enumerate(boards)]
    try:
        with torch.no_grad():
            return run_lockstep(starts, (model,), torch.device("cpu"), 1.0, batch)
    except TypeError as e:
        if "vl_k" in str(e) or "vl_frac" in str(e):
            raise NeedsC4(str(e)) from None
        raise


def report(results, n):
    """Per configuration vs k1: agreement, TVD stats, mean collisions."""
    ref = results["k1"]
    out = {}
    for name, res in results.items():
        d = [tvd(res[i][0], ref[i][0]) for i in range(n)]
        agree = sum(top_move(res[i][0]) == top_move(ref[i][0]) for i in range(n)) / n
        coll = [res[i][1] for i in range(n) if res[i][1] is not None]
        out[name] = {"top_move_agreement": agree, "tvd_mean": statistics.fmean(d),
                     "tvd_median": statistics.median(d), "tvd_max": max(d),
                     "collisions_mean": statistics.fmean(coll) if coll else None,
                     "collisions_reported": len(coll)}
    return out


def run(model, out_path, n, sims, batch, model_path=None):
    boards = positions(n)
    results, seconds = {}, {}
    for name, cfg in CONFIGS.items():
        t0 = time.perf_counter()
        results[name] = search_all(model, boards, sims, batch, cfg)
        seconds[name] = round(time.perf_counter() - t0, 1)
    rows = report(results, n)
    for name, r in rows.items():
        print(f"vl_report {name} {CONFIGS[name]} vs k1: top move agrees {r['top_move_agreement']:.1%}, "
              f"TVD mean {r['tvd_mean']:.4f} median {r['tvd_median']:.4f} max {r['tvd_max']:.4f}, "
              f"collisions per search {r['collisions_mean']} ({seconds[name]} s)", flush=True)
    out = {"kind": "vl_report", "model": model_path, "positions": n, "seed": 0, "sims": sims,
           "c_puct": C_PUCT, "dirichlet_eps": 0.0, "batch_games": batch, "configs": CONFIGS,
           "seconds": seconds, "vs_k1": rows, "torch": torch.__version__}
    if model_path:
        from chess_engine.utils.fileio import sha256_file
        out["model_sha256"] = sha256_file(model_path)[:16]
        src = ".source_rev"
        out["source_rev"] = open(src).read().strip() if os.path.exists(src) else None
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    return rows


def self_test():
    import tempfile

    from chess_engine.model.model import ChessModel
    from chess_engine.search import lockstep, mcts
    m = [chess.Move.from_uci(u) for u in ("e2e4", "d2d4", "c2c4")]
    assert tvd({m[0]: 0.5, m[1]: 0.5}, {m[0]: 0.5, m[2]: 0.5}) == 0.5
    assert tvd({m[0]: 1.0}, {m[0]: 1.0}) == 0.0
    assert top_move({m[0]: 0.4, m[1]: 0.4, m[2]: 0.2}) == m[1]  # tie -> smaller UCI (d2d4)
    torch.manual_seed(0)
    net = ChessModel(verbose=False).eval()
    real = lockstep.search_coroutine

    def stand_in(board, vl_k=1, vl_frac=1.0, num_simulations=100, **kw):
        return real(board, num_simulations if vl_k == 1 else num_simulations // 2, **kw)

    def old_api(board, num_simulations=100, c_puct=1.5, dirichlet_eps=0.0,
                dirichlet_alpha=0.3, generator=None, repetition_draws=True, reuse_root=None):
        return real(board, num_simulations, c_puct, dirichlet_eps, dirichlet_alpha,
                    generator, repetition_draws, reuse_root)
    try:
        lockstep.search_coroutine = stand_in
        with tempfile.TemporaryDirectory() as d:
            rows = run(net, os.path.join(d, "out.json"), 8, 8, 4)
        assert rows["k1"]["top_move_agreement"] == 1.0 and rows["k1"]["tvd_max"] == 0.0, rows
        assert rows["v4"]["tvd_max"] > 0, rows
        # C4's _Node has a vl_collisions slot (0 after a vl_k 1 search); before C4 it is absent
        has_slot = "vl_collisions" in getattr(mcts._Node, "__slots__", ())
        assert rows["k1"]["collisions_mean"] == (0 if has_slot else None), rows["k1"]
        lockstep.search_coroutine = old_api
        try:
            search_all(net, positions(2), 4, 2, CONFIGS["v4"])
            raise SystemExit("self-test: a search without vl_k did not raise NeedsC4")
        except NeedsC4:
            pass
    finally:
        lockstep.search_coroutine = real
    assert getattr(mcts, "search_coroutine") is real
    print("vl_report self-test: TVD and top move on fixed numbers; k1 vs itself agrees with "
          "TVD 0; a vl_k stand-in differs; a search without vl_k -> needs C4")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model")
    p.add_argument("out_json")
    p.add_argument("--positions", type=int, default=500)
    p.add_argument("--sims", type=int, default=100)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args(argv)
    import play
    model = play.load_model(a.model, torch.device("cpu"))  # eager
    try:
        run(model, a.out_json, a.positions, a.sims, a.batch, os.path.abspath(a.model))
    except NeedsC4 as e:
        print(f"vl_report: needs C4 (search_coroutine(..., vl_k, vl_frac), "
              f"tasks/todo_overnight_speed.md §4 step 3): {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    sys.exit(main())
