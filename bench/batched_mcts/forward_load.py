"""Step 4 third arm of tasks/todo_cpu_analysis.md §5: one process that only runs
back-to-back B 64 MPS forwards of the net (the micro_cpu.py --concurrent loop
body, no MCTS), until SIGTERM / SIGINT. Prints the call count and ms per call
on exit. run_h5.sh starts seven of them as the "forward" load.

Usage (checkout root, PYTHONPATH=.): python bench/batched_mcts/forward_load.py <model.pth>
"""
import signal
import sys
import time

import torch

from match import load_model


def main(model_path):
    torch.set_num_threads(1)
    model = load_model(model_path, torch.device("mps"))
    x = torch.randn(64, 21, 8, 8).to("mps")
    stop = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.append(1))
    t0, n = time.perf_counter(), 0
    with torch.no_grad():
        while not stop:
            p, v = model(x)
            p.cpu(), v.cpu()
            n += 1
    wall = time.perf_counter() - t0
    print(f"forward_load: {n} calls, {wall / max(n, 1) * 1e3:.2f} ms per call", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
