"""Gate 6b of tasks/todo_batched_mcts.md: lockstep plumbing is byte-identical
with the real net, given identical evaluator outputs.

Patches selfplay_gen.policy_value_eval_batch with the §3.5 identity stub (the
batched evaluator calls the per-board one), loads the model on CPU, and plays
games 0-15 (seed 5, default cfg) with play_chunk and with
play_chunk_lockstep(batch_games=8). Compares write_part bytes and prints one
JSON line (also written to <out_json>) with the batch-size histogram, the
source revision (.source_rev of a git-archive snapshot, else git HEAD) and
the model's path and sha256.

Usage (from the NEW checkout, PYTHONPATH=.):
    python bench/batched_mcts/gate_6b.py <model.pth> <on|off tree reuse> <scratch dir> <out_json>
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter

import torch

import play
from chess_engine import selfplay_gen
from chess_engine.inference import policy_value_eval

CFG = dict(sims=100, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3,
           temp_plies=30, max_plies=300, start_fen=None, repetition_draws=True)


def stub(model, boards, device, prior_temp):
    return [policy_value_eval(model, b, device, prior_temp) for b in boards]


def main(model_path, reuse, scratch, out_json):
    torch.set_num_threads(1)
    selfplay_gen.policy_value_eval_batch = stub
    cpu = torch.device("cpu")
    model = play.load_model(model_path, cpu)
    cfg = dict(CFG, tree_reuse=reuse == "on")
    games, seed = range(16), 5
    os.makedirs(scratch, exist_ok=True)
    paths, seconds = {}, {}
    hist = Counter()
    with torch.no_grad():
        for name in ("sequential", "lockstep"):
            t0 = time.perf_counter()
            if name == "sequential":
                arrays = selfplay_gen.play_chunk(model, cpu, games, seed, cfg)
            else:
                arrays = selfplay_gen.play_chunk_lockstep(model, cpu, games, seed, cfg, 8, hist)
            seconds[name] = round(time.perf_counter() - t0, 1)
            paths[name] = os.path.join(scratch, f"6b_{reuse}_{name}.npz")
            selfplay_gen.write_part(arrays, paths[name])
    blobs = {k: open(p, "rb").read() for k, p in paths.items()}
    stats = dict(zip(selfplay_gen.STATS_FIELDS, (int(v) for v in arrays["stats"])))
    rev = (open(".source_rev").read().strip() if os.path.exists(".source_rev") else
           subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip() or "unknown")
    row = {"gate": "6b", "tree_reuse": reuse, "source_rev": rev, "model": model_path,
           "model_sha256": hashlib.sha256(open(model_path, "rb").read()).hexdigest()[:16], "identical": blobs["sequential"] == blobs["lockstep"],
           "sha256": {k: hashlib.sha256(b).hexdigest()[:16] for k, b in blobs.items()},
           "bytes": len(blobs["sequential"]), "positions": int(arrays["z"].shape[0]),
           "stats": stats, "seconds": seconds, "steps": sum(hist.values()),
           "batch_hist": {str(b): hist[b] for b in sorted(hist)}}
    print(json.dumps(row))
    with open(out_json, "w") as f:
        json.dump(row, f, indent=1)
    return 0 if row["identical"] else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
