"""C8 gate (bundle row) of tasks/todo_overnight_speed.md §5: the priors of
collect_policy_value_batch (inference._priors_batch: one gather, a padded
softmax) vs inference._priors_from_policy per board on the same batched CPU
policy, on 2,000 random-move positions (tests/test_state_batch.random_positions,
seeds 0-3, 500 each) with a CPU eager net, in batches of 64 and of 1, at
prior_temp 1.0 (self-play) and at prior_temp 1.3 with prior_reshape 0.016.
Keys must be in board.legal_moves order. Reports the max abs prior diff,
whether every prior is the same Python float, and how many boards fall in
each row-length bucket of inference._SOFTMAX_BUCKETS.

Writes <out.json>, prints it as one JSON line; exit 0 if every prior is finite
and the max abs diff is <= 1e-6, else 1 (a NaN or inf prior is a failure).

Usage (checkout root, PYTHONPATH=.):
    python bench/batched_mcts/gate_priors_batch.py <model.pth> <out.json>
    python bench/batched_mcts/gate_priors_batch.py --test   # a corrupted or NaN prior must raise
"""
import json
import math
import sys
from collections import Counter

import torch

import play
from chess_engine.inference import _legal_flat_indices, collect_policy_value_batch
from chess_engine.model.model import ChessModel
from tests.test_priors_batch import bucket, check_batches
from tests.test_state_batch import random_positions

SEEDS, PER_SEED, TOL = range(4), 500, 1e-6
SETTINGS = [(64, 1.0, None), (1, 1.0, None), (64, 1.3, 0.016), (1, 1.3, 0.016)]


def main(model_path, out_path):
    torch.set_num_threads(1)
    model = play.load_model(model_path, torch.device("cpu"))  # eager
    boards = [b for seed in SEEDS for b in random_positions(PER_SEED, seed)]
    buckets = Counter(bucket(len(_legal_flat_indices(b)[0])) for b in boards)
    row = {"gate": "C8_priors_batch", "positions": len(boards), "tol": TOL,
           "buckets": {f"moves>={lo}": buckets[lo] for lo in sorted(buckets)}, "runs": []}
    ok = True
    for batch, prior_temp, reshape in SETTINGS:
        run = {"batch": batch, "prior_temp": prior_temp, "prior_reshape": reshape}
        try:
            with torch.no_grad():
                worst, exact = check_batches(model, boards, batch, prior_temp, reshape, tol=TOL)
            run.update(max_abs_diff=worst, exact=exact)
        except AssertionError as e:
            run.update(max_abs_diff=None, exact=False, error=str(e))
            ok = False
        row["runs"].append(run)
    diffs = [r["max_abs_diff"] for r in row["runs"]]
    row["max_abs_diff"] = None if None in diffs else max(diffs)  # None: a run failed
    row["exact"] = all(r["exact"] for r in row["runs"])
    ok = ok and row["max_abs_diff"] is not None and math.isfinite(row["max_abs_diff"])
    row["pass"] = ok
    with open(out_path, "w") as f:
        json.dump(row, f, indent=1)
    print(json.dumps(row), flush=True)
    return 0 if ok else 1


def self_test():
    torch.manual_seed(0)
    net = ChessModel(verbose=False).eval()
    boards = random_positions(100, 0)
    with torch.no_grad():
        assert check_batches(net, boards, 64) == (0.0, True)
        for delta in (1e-5, -1e-5, math.nan):
            def bad(pending, prior_temp, prior_reshape, delta=delta):
                out = collect_policy_value_batch(pending, prior_temp, prior_reshape)
                priors, value = out[-1]
                priors = dict(priors)
                first = next(iter(priors))
                priors[first] = math.nan if math.isnan(delta) else priors[first] + delta
                return out[:-1] + [(priors, value)]
            try:
                check_batches(net, boards, 64, collect=bad)
            except AssertionError as e:
                assert ("not finite" if math.isnan(delta) else "prior diff") in str(e), str(e)
            else:
                raise AssertionError(f"a prior corrupted by {delta} passed")
    print("gate_priors_batch self-test: clean passes exactly; a prior off by +-1e-5 raises; "
          "a NaN prior raises")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    sys.exit(main(*sys.argv[1:]))
