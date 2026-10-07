"""Step 1 gate 1 of tasks/todo_cpu_analysis.md §5: the frozen CPU net
(play.freeze_for_cpu, what match.py --cpu-freeze on plays with) against eager.

1 thread, CPU, batch 1. Over 256 positions (random-move games, seed 0, plies
0-119): the max abs difference of the policy logits and of the value against
eager. Timing: 5 interleaved rounds of 300 forwards per variant (eager,
eager channels_last, frozen), rotating over the positions; the median round
per variant gives us per position. Pass: frozen >= 1.5x faster than eager
AND both max abs diffs <= 1e-4 (the size of difference a batched forward
already has, inference.py). Prints one JSON line, writes it to <out_json>,
exit 0 pass / 1 fail.

Usage (checkout root, PYTHONPATH=.):
    python bench/batched_mcts/gate_freeze.py <model.pth> <out_json>
    python bench/batched_mcts/gate_freeze.py --test     # the check's self-test
"""
import json
import random
import statistics
import subprocess
import sys
import time

import chess
import torch

import play
from chess_engine.utils.state import createStateObj

MIN_SPEEDUP = 1.5
MAX_ABS_DIFF = 1e-4
POSITIONS, ROUNDS, CALLS = 256, 5, 300


def check(speedup, policy_diff, value_diff):
    """Raise AssertionError, with the numbers, unless the gate passes."""
    assert speedup >= MIN_SPEEDUP, f"frozen speedup {speedup:.3f}x < {MIN_SPEEDUP}x"
    assert policy_diff <= MAX_ABS_DIFF, f"policy max abs diff {policy_diff:.2e} > {MAX_ABS_DIFF:.0e}"
    assert value_diff <= MAX_ABS_DIFF, f"value max abs diff {value_diff:.2e} > {MAX_ABS_DIFF:.0e}"


def self_test():
    check(1.9, 5e-6, 1e-6)
    for dirty in ((1.49, 5e-6, 1e-6), (1.9, 1.1e-4, 1e-6), (1.9, 5e-6, 1.1e-4)):
        try:
            check(*dirty)
        except AssertionError:
            continue
        raise SystemExit(f"self-test: check{dirty} did not raise")
    print("gate_freeze self-test: passes clean, raises on each of 3 dirty inputs")


def positions(n, seed=0):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        board = chess.Board()
        for _ in range(rng.randrange(120)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        out.append(createStateObj(board).unsqueeze(0))
    return out


def per_position_us(model, xs, convert=None):
    xs = [convert(x) for x in xs] if convert else xs
    with torch.no_grad():
        model(xs[0])
        t = time.perf_counter()
        for i in range(CALLS):
            model(xs[i % len(xs)])
    return (time.perf_counter() - t) / CALLS * 1e6


def main(model_path, out_json):
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    eager = play.load_model(model_path, cpu)
    frozen = play.load_model(model_path, cpu, inference=True)
    assert isinstance(frozen, torch.jit.ScriptModule), type(frozen)
    cl = play.load_model(model_path, cpu).to(memory_format=torch.channels_last)
    to_cl = lambda x: x.contiguous(memory_format=torch.channels_last)  # noqa: E731
    xs = positions(POSITIONS)

    pdiff = vdiff = 0.0
    with torch.no_grad():
        for x in xs:
            p, v = eager(x)
            pf, vf = frozen(x)
            pdiff = max(pdiff, float((p - pf).abs().max()))
            vdiff = max(vdiff, float((v - vf).abs().max()))

    rounds = {"eager": [], "channels_last": [], "frozen": []}
    for _ in range(ROUNDS):
        rounds["eager"].append(per_position_us(eager, xs))
        rounds["channels_last"].append(per_position_us(cl, xs, to_cl))
        rounds["frozen"].append(per_position_us(frozen, xs))
    us = {k: round(statistics.median(v), 1) for k, v in rounds.items()}
    speedup = us["eager"] / us["frozen"]
    row = {"gate": "step1_gate1_freeze", "us_per_position_median": us,
           "rounds_us": {k: [round(t, 1) for t in v] for k, v in rounds.items()},
           "speedup_frozen_vs_eager": round(speedup, 3),
           "speedup_channels_last_vs_eager": round(us["eager"] / us["channels_last"], 3),
           "policy_max_abs_diff": pdiff, "value_max_abs_diff": vdiff,
           "positions": POSITIONS, "thresholds": {"min_speedup": MIN_SPEEDUP,
                                                  "max_abs_diff": MAX_ABS_DIFF},
           "torch": torch.__version__,
           "loadavg": subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True,
                                     text=True).stdout.strip(),
           "power": subprocess.run(["pmset", "-g", "batt"], capture_output=True,
                                   text=True).stdout.splitlines()[0]}
    try:
        check(speedup, pdiff, vdiff)
        row["passed"] = True
    except AssertionError as e:
        row["passed"], row["failure"] = False, str(e)
    print(json.dumps(row))
    with open(out_json, "w") as f:
        json.dump(row, f, indent=1)
    return 0 if row["passed"] else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    sys.exit(main(*sys.argv[1:]))
