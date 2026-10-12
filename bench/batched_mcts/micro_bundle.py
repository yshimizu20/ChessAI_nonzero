"""Bundle G2 of tasks/todo_overnight_speed.md §5: per-call CPU costs of the
three bundle items on ONE source tree. Run it on PRE and on TIP (PYTHONPATH=
<snapshot>); overnight_speed_lib.check_c9_g2 / check_c7b_g2 / check_c8_g2
compare the two JSON files (each item >= 1.3x cheaper; C7b's select not
slower). An API a tree does not have is recorded as "absent" (or the part's
error), never a crash, so PRE (no bundle) runs too.

  python bench/batched_mcts/micro_bundle.py <model.pth> <games.results.json> <out.json> [--quick]
  python bench/batched_mcts/micro_bundle.py --test

Positions: every POS_STRIDE-th ply of the first POS_GAMES games of a
match.py --results-json (UCI move lists, full move stacks), positions with a
legal move; the B 64 batch is random.Random(0).sample of them. Parts (from
bench/batched_mcts/micro_profile2.py cpu, branch research/mcts-profile2,
commit 9f9c1fa; adapted to call each tree's own functions):
  C9   encode per board at B 64: torch.stack([createStateObj(b) ...]) (both
       trees; what submit_policy_value_batch did before C9) and
       chess_engine.utils.state.createStateBatch(boards) if the tree has it
       ("absent" otherwise); batch_equal: the two encodings are equal.
  C7b  expand per node: mcts._expand_with(fresh mcts._Node(), priors) on the
       priors of EXPAND_POSITIONS real positions (frozen CPU net), fresh nodes
       kept alive while timed; select per node: mcts._select(node, C_PUCT) on
       every expanded node with visits of TREE_POSITIONS real SIMS-simulation
       searches (run_search, frozen CPU net), weighted by the node's sum_n
       (how often a search selects from it).
  C8   priors per board at B 64: collect_policy_value_batch on a PendingBatch
       whose outputs are already on the host (submit_policy_value_batch of
       the eager CPU net, the same (B, 73, 8, 8) layout the MPS path copies
       back): the per-board prior math (PRE) or the batched one (TIP), plus
       _host_outputs' permute and tolist, the same in both. Timed twice:
       collect_us_per_board as is, and priors_us_per_board with the tree's
       legal-move index functions (LEGAL_FNS: _legal_move_indices before C8,
       _legal_flat_indices from C8 on) answered from a memo (the prior math
       alone, as profile2's 21.6 vs 8.1 us; legal-move generation is no bundle
       item); legal_memo_hits_per_board = 1.0 when collect reaches the memo
       once per board, legal_memo_fns names the functions it reached.
Times: best-of-REPEAT means, us per call (per board / per node as named).
The tree walk reads either node.children (an {move: edge} mapping whose
edges have .child) or C7b's per-node `child` list.
"""
import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time

import chess
import torch

POS_GAMES, POS_STRIDE, REPEAT = 60, 8, 5
TREE_POSITIONS, SIMS, C_PUCT = 24, 100, 1.5
EXPAND_POSITIONS, BATCH = 100, 64
QUICK = dict(POS_GAMES=4, TREE_POSITIONS=2, EXPAND_POSITIONS=8, REPEAT=2)


def best_us(f, n, repeat=None):
    """Best-of-`repeat` mean microseconds per call of f() over n calls."""
    f()
    t = []
    for _ in range(repeat or REPEAT):
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        t.append(time.perf_counter() - t0)
    return min(t) / n * 1e6


def positions(results_path, games=None):
    out = []
    for g in json.load(open(results_path))[:games or POS_GAMES]:
        b = chess.Board()
        for i, u in enumerate(g[5]):
            b.push(chess.Move.from_uci(u))
            if i % POS_STRIDE == POS_STRIDE - 1 and not b.is_game_over():
                out.append(b.copy())
    return out


def _part(fn):
    """Run one part; an error (an API this tree lacks) is recorded, not raised."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - recorded in the JSON, compared by the lib
        return {"error": f"{type(e).__name__}: {e}"}


def c9_part(batch, state):
    """encode per board at B len(batch); `state` = chess_engine.utils.state (or a stand-in)."""
    n = len(batch)
    out = {"batch": n, "encode_stack_us_per_board":
           best_us(lambda: torch.stack([state.createStateObj(b) for b in batch]), 20) / n}
    make = getattr(state, "createStateBatch", None)
    if make is None:
        out["create_state_batch"] = "absent"
        return out
    out["create_state_batch"] = "present"
    out["encode_batch_us_per_board"] = best_us(lambda: make(batch), 20) / n
    ref = torch.stack([state.createStateObj(b) for b in batch])
    got = torch.as_tensor(make(batch))
    out["batch_equal"] = bool(got.shape == ref.shape and torch.equal(got.to(ref.dtype), ref))
    return out


def child_nodes(node):
    """A node's created children, for either tree layout (C7b: `child` list)."""
    kids = getattr(node, "child", None)
    if isinstance(kids, list):
        return [c for c in kids if c is not None]
    return [e.child for e in node.children.values() if e.child is not None]


def c7b_part(model, boards, tree_boards, mcts, policy_value_eval):
    cpu = torch.device("cpu")
    pri = [policy_value_eval(model, b, cpu)[0] for b in boards]

    def expand_us(p, n=50):
        best = math.inf
        for _ in range(REPEAT):
            holders = [mcts._Node() for _ in range(n)]  # alive while timed
            t0 = time.perf_counter()
            for h in holders:
                mcts._expand_with(h, p)
            best = min(best, time.perf_counter() - t0)
        return best / n * 1e6
    out = {"expand_positions": len(pri),
           "expand_us_per_node": sum(expand_us(p) for p in pri) / len(pri)}
    nodes = []
    for b in tree_boards:
        stack = [mcts.run_search(model, b, cpu, num_simulations=SIMS, c_puct=C_PUCT)]
        while stack:
            n = stack.pop()
            if n.expanded and n.terminal is None and n.sum_n > 0:
                nodes.append((n, n.sum_n))
            stack += [c for c in child_nodes(n) if c.terminal is None]
    wsum = sum(w for _, w in nodes)
    out["select_nodes"], out["tree_positions"] = len(nodes), len(tree_boards)
    out["select_us_per_node"] = sum(w * best_us(lambda: mcts._select(n, C_PUCT), 20)
                                    for n, w in nodes) / wsum
    return out


LEGAL_FNS = ("_legal_move_indices", "_legal_flat_indices")  # per-board legal-move indices


def c8_part(eager, batch, inference):
    """collect per board, as is (full) and with the tree's LEGAL_FNS answered
    from a memo (priors: the prior math alone, what profile2's 21.6 vs 8.1 us
    measured; legal-move generation is not a bundle item). memo hits per
    board say whether this tree's collect reaches those module functions."""
    pending = inference.submit_policy_value_batch(eager, batch, torch.device("cpu"))
    n = len(batch)
    out = {"batch": n, "collect_us_per_board":
           best_us(lambda: inference.collect_policy_value_batch(pending, 1.0), 20) / n}
    real = {f: getattr(inference, f) for f in LEGAL_FNS if hasattr(inference, f)}
    hits = dict.fromkeys(real, 0)

    def cached(f):
        memo = {id(b): real[f](b) for b in pending.boards}

        def call(b):
            hits[f] += 1
            return memo[id(b)]
        return call
    for f in real:
        setattr(inference, f, cached(f))
    try:
        inference.collect_policy_value_batch(pending, 1.0)
        out["legal_memo_hits_per_board"] = sum(hits.values()) / n
        out["legal_memo_fns"] = sorted(f for f, h in hits.items() if h)
        out["priors_us_per_board"] = best_us(
            lambda: inference.collect_policy_value_batch(pending, 1.0), 20) / n
    finally:
        for f, fn in real.items():
            setattr(inference, f, fn)
    return out


def source_rev():
    if os.path.exists(".source_rev"):
        return open(".source_rev").read().strip()
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def run(model_path, results_path, out_path, quick=False):
    if quick:
        globals().update(QUICK)
    import play
    from chess_engine import inference
    from chess_engine.search import mcts
    from chess_engine.utils import state
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    boards = positions(results_path)
    rng = random.Random(0)
    batch = rng.sample(boards, min(BATCH, len(boards)))
    frozen = play.load_model(model_path, cpu, inference=True)
    eager = play.load_model(model_path, cpu)
    la = os.getloadavg()
    t0 = time.time()
    out = {"kind": "micro_bundle", "source_rev": source_rev(), "model": model_path,
           "model_sha256": hashlib.sha256(open(model_path, "rb").read()).hexdigest(),
           "results": results_path, "positions": len(boards), "quick": quick,
           "repeat": REPEAT, "sims": SIMS, "c_puct": C_PUCT,
           "c9": _part(lambda: c9_part(batch, state)),
           "c7b": _part(lambda: c7b_part(frozen, boards[:EXPAND_POSITIONS],
                                         rng.sample(boards, min(TREE_POSITIONS, len(boards))),
                                         mcts, inference.policy_value_eval)),
           "c8": _part(lambda: c8_part(eager, batch, inference)),
           "loadavg_before": la, "loadavg_after": os.getloadavg(),
           "wall_seconds": round(time.time() - t0, 1), "torch": torch.__version__}
    with open(out_path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(out_path + ".tmp", out_path)
    print(json.dumps({k: out[k] for k in ("source_rev", "c9", "c7b", "c8")}), flush=True)
    return 0


def self_test():
    import tempfile
    import types

    from chess_engine.model.model import ChessModel
    from chess_engine.utils import state
    rng = random.Random(1)
    games = []
    for g in range(3):
        b, moves = chess.Board(), []
        while len(moves) < 40 and not b.is_game_over():
            m = rng.choice(list(b.legal_moves))
            moves.append(m.uci())
            b.push(m)
        games.append([g, True, "*", len(moves), "X", moves])
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        model = os.path.join(d, "model.pth")
        torch.save(ChessModel(verbose=False).state_dict(), model)
        res = os.path.join(d, "games.results.json")
        json.dump(games, open(res, "w"))
        out = os.path.join(d, "out.json")
        run(model, res, out, quick=True)
        got = json.load(open(out))
        boards = positions(res)[:8]
    for part, key in (("c9", "encode_stack_us_per_board"), ("c7b", "expand_us_per_node"),
                      ("c7b", "select_us_per_node"), ("c8", "collect_us_per_board"),
                      ("c8", "priors_us_per_board")):
        assert got[part].get(key, 0) > 0, (part, key, got[part])
    assert got["c8"]["legal_memo_hits_per_board"] == 1.0, got["c8"]  # either tree's LEGAL_FNS
    assert len(got["c8"]["legal_memo_fns"]) == 1, got["c8"]
    from chess_engine import inference
    assert all(getattr(inference, f).__module__ == inference.__name__
               for f in LEGAL_FNS if hasattr(inference, f))  # memo undone
    assert got["c8"]["priors_us_per_board"] < got["c8"]["collect_us_per_board"], got["c8"]
    # C9 either way, whatever this tree has: absent -> "absent"; present -> timed and compared
    old = types.SimpleNamespace(createStateObj=state.createStateObj)
    assert c9_part(boards, old)["create_state_batch"] == "absent"
    new = types.SimpleNamespace(createStateObj=state.createStateObj,
                                createStateBatch=lambda bs: torch.stack(
                                    [state.createStateObj(b) for b in bs]).numpy())
    c9 = c9_part(boards, new)
    assert c9["create_state_batch"] == "present" and c9["batch_equal"], c9
    wrong = types.SimpleNamespace(createStateObj=state.createStateObj,
                                  createStateBatch=lambda bs: torch.zeros(len(bs), 21, 8, 8))
    assert c9_part(boards, wrong)["batch_equal"] is False
    assert "error" in _part(lambda: 1 / 0)
    print("micro_bundle self-test: every part timed on this tree (random-init net, quick); "
          "createStateBatch absent -> 'absent', present and equal -> timed, unequal -> "
          "batch_equal false; a part's error is recorded, not raised")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model")
    p.add_argument("results_json")
    p.add_argument("out_json")
    p.add_argument("--quick", action="store_true", help="few positions and repeats (dry runs)")
    a = p.parse_args(argv)
    return run(os.path.abspath(a.model), os.path.abspath(a.results_json), a.out_json, a.quick)


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    sys.exit(main())
