"""Item 2 G1 (overlap) of tasks/todo_overnight_speed.md §5: does the loop
order of run_lockstep(halves=2) hide the wait for the device?

MPS, one process, B 32 per half (64 positions: random-move games, seed 0,
plies 0-119, as gate_freeze.py; positions with no legal move skipped). The loop
is the driver's, with the real submit_policy_value_batch and the two halves
of collect_policy_value_batch (the wait = inference._host_outputs, timed;
then the per-board prior math):

    submit(A); loop: work(T) -> wait(A) + priors(A) -> submit(B) -> swap A, B

On MPS the wait is the event of submit (the output copies are queued in
submit); the first build, with two blocking .cpu() calls in collect, measured
ratio 1.58 (eager) / 1.43 (frozen): MPS held the kernels until the .cpu(), so
the GPU sat idle during the CPU work; an event record (commit) alone gave
0.48, the rest being the .cpu() sync round trips (~0.2-0.5 ms each).

work(T) stands for advancing the other half: a CPU busy-loop of T seconds,
T = the median time of one plain call of the same net (submit, wait, priors;
calibrated first). (i) work(T), (ii) no work. Gate: median wait (i) <=
0.20 x median wait (ii). Report only: two calls queued (submit A, submit B,
then wait for A, then B): each wait and the second submit's time. Rounds
alternate (ii) and (i) so drift hits both.

Prints one JSON line, writes it to <out_json>; exit 0 pass, 1 fail, 2 no MPS.

Usage (checkout root, PYTHONPATH=., machine otherwise idle):
    python bench/batched_mcts/micro_pipeline.py <model.pth> <out_json> [--mps-freeze off|on|on_cl]
    python bench/batched_mcts/micro_pipeline.py --test     # the check's self-test
"""
import argparse
import json
import os
import platform
import random
import statistics
import sys
import time

import chess
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_pipeline_identity import source_rev  # noqa: E402

import play  # noqa: E402
from chess_engine.inference import (_host_outputs, _priors_from_policy,  # noqa: E402
                                    submit_policy_value_batch)
from chess_engine.utils.fileio import sha256_file  # noqa: E402

MAX_RATIO = 0.20
B, WARMUP, CALIBRATE, ROUNDS, STEPS, QUEUED = 32, 30, 60, 6, 40, 60


def check(wait_busy, wait_idle):
    """-> the ratio; AssertionError, with the numbers, unless it is <= MAX_RATIO."""
    assert wait_idle > 0, f"wait without CPU work is {wait_idle:.3e} s: nothing to hide"
    ratio = wait_busy / wait_idle
    assert ratio <= MAX_RATIO, (f"collect wait with CPU work {wait_busy * 1e3:.3f} ms = "
                                f"{ratio:.3f} x the wait without ({wait_idle * 1e3:.3f} ms) "
                                f"> {MAX_RATIO}")
    return ratio


def self_test():
    assert check(0.1e-3, 1e-3) == 0.1 / 1.0
    check(0.2e-3, 1e-3)
    for dirty in ((0.21e-3, 1e-3), (1e-3, 1e-3), (1e-4, 0.0)):
        try:
            check(*dirty)
        except AssertionError:
            continue
        raise SystemExit(f"self-test: check{dirty} did not raise")
    print("micro_pipeline self-test: passes clean (0.10, 0.20), raises on each of 3 dirty "
          "inputs (0.21, 1.0, zero wait)")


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


def _busy(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def _wait_and_priors(pending):
    """collect_policy_value_batch, with its wait timed. -> wait seconds."""
    t0 = time.perf_counter()
    policy, values = _host_outputs(pending)
    wait = time.perf_counter() - t0
    [(_priors_from_policy(b, policy[i], 1.0), values[i]) for i, b in enumerate(pending.boards)]
    return wait


def _plain_call(model, boards, device):
    t0 = time.perf_counter()
    _wait_and_priors(submit_policy_value_batch(model, boards, device))
    return time.perf_counter() - t0


def _loop(model, halves, device, work, steps):
    """The driver's loop order for `steps` collects. -> (waits, submit times)."""
    waits, submits = [], []
    t0 = time.perf_counter()
    pending = submit_policy_value_batch(model, halves[0], device)
    submits.append(time.perf_counter() - t0)
    a = 0
    for _ in range(steps):
        _busy(work)                     # advance(B)
        waits.append(_wait_and_priors(pending))   # collect(A)
        a = 1 - a
        t0 = time.perf_counter()
        pending = submit_policy_value_batch(model, halves[a], device)   # submit(B)
        submits.append(time.perf_counter() - t0)
    _wait_and_priors(pending)
    return waits, submits


def _stats(xs):
    xs = sorted(xs)
    q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]  # noqa: E731
    return {"median_ms": round(statistics.median(xs) * 1e3, 4), "p10_ms": round(q(0.1) * 1e3, 4),
            "p90_ms": round(q(0.9) * 1e3, 4), "n": len(xs)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("model")
    p.add_argument("out_json")
    p.add_argument("--mps-freeze", default="off", choices=list(play.MPS_FREEZE))
    args = p.parse_args(argv)
    if not torch.backends.mps.is_available():
        print("micro_pipeline: MPS is not available", file=sys.stderr)
        return 2
    torch.set_num_threads(1)
    device = torch.device("mps")
    model = play.load_model(args.model, device, mps_freeze=args.mps_freeze)
    boards = positions(2 * B)
    halves = (boards[:B], boards[B:])
    with torch.no_grad():
        for i in range(WARMUP):
            _plain_call(model, halves[i % 2], device)
        call = statistics.median(_plain_call(model, halves[i % 2], device)
                                 for i in range(CALIBRATE))
        waits = {"idle": [], "busy": []}
        submits = {"idle": [], "busy": []}
        for _ in range(ROUNDS):
            for name, work in (("idle", 0.0), ("busy", call)):
                w, s = _loop(model, halves, device, work, STEPS)
                waits[name] += w
                submits[name] += s
        queued = {"submit_b": [], "wait_a": [], "wait_b": []}
        for i in range(QUEUED):
            pa = submit_policy_value_batch(model, halves[0], device)
            t0 = time.perf_counter()
            pb = submit_policy_value_batch(model, halves[1], device)
            queued["submit_b"].append(time.perf_counter() - t0)
            queued["wait_a"].append(_wait_and_priors(pa))
            queued["wait_b"].append(_wait_and_priors(pb))
    wait_busy, wait_idle = (statistics.median(waits[k]) for k in ("busy", "idle"))
    ratio = wait_busy / wait_idle if wait_idle > 0 else float("inf")
    try:
        check(wait_busy, wait_idle)
        verdict, reason = "PASS", None
    except AssertionError as e:
        verdict, reason = "FAIL", str(e)
    row = {"gate": "item2_G1_overlap", "verdict": verdict, "reason": reason,
           "ratio": round(ratio, 4), "max_ratio": MAX_RATIO,
           "mps_freeze": args.mps_freeze, "batch_per_half": B,
           "call_ms": round(call * 1e3, 4),
           "wait_busy": _stats(waits["busy"]), "wait_idle": _stats(waits["idle"]),
           "submit_busy": _stats(submits["busy"]), "submit_idle": _stats(submits["idle"]),
           "two_queued": {k: _stats(v) for k, v in queued.items()},
           "model": args.model, "model_sha256": sha256_file(args.model)[:16],
           "source_rev": source_rev(), "torch": torch.__version__, "machine": platform.machine(),
           "load_avg": [round(x, 2) for x in os.getloadavg()]}
    print(json.dumps(row))
    with open(args.out_json, "w") as f:
        json.dump(row, f, indent=1)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    sys.exit(main())
