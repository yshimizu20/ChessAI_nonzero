"""Item 2 G1 (identity) of tasks/todo_overnight_speed.md §5: the pipelined
lockstep halves (selfplay_gen --pipeline on, run_lockstep halves=2) play
parts byte-identical to one batch (--pipeline off), given identical
evaluator outputs.

Patches selfplay_gen's three batched evaluators (policy_value_eval_batch for
halves=1, submit_ / collect_policy_value_batch for halves=2) with gate_6b's
identity stub: each board gets policy_value_eval's batch-1 output, computed
at collect time (a real forward of half the batch rounds differently from
the full one, so real forwards cannot be compared byte for byte). Loads the
eager net on CPU, 1 thread, and plays games 0-31 (seed 3, sims 20, the CLI
defaults otherwise) with play_chunk_lockstep(batch_games=8) at halves 1 and
2, tree reuse off and on. Each run's part goes to <scratch>/<reuse>_h<halves>/
and the two are compared with compare_parts.compare. Prints one JSON line per
cell (tree reuse), writes the list to <out_json>; exit 0 iff every cell is
byte-identical.

Usage (checkout root, PYTHONPATH=.):
    python bench/batched_mcts/gate_pipeline_identity.py <model.pth> <scratch dir> <out_json>
    python bench/batched_mcts/gate_pipeline_identity.py --test
--test: on a random-init net (KQK start, 6 games, sims 4, batch 4):
identical runs pass; a copy of a part with one flipped byte fails; a halves=2
stub whose collect uses another prior_temp fails.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_parts  # noqa: E402

import play  # noqa: E402
from chess_engine import selfplay_gen  # noqa: E402
from chess_engine.inference import policy_value_eval  # noqa: E402

CFG = dict(sims=20, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3,
           temp_plies=30, max_plies=300, start_fen=None, repetition_draws=True)
GAMES, SEED, BATCH = range(32), 3, 8


def install_stub(collect_temp_scale=1.0):
    """Patch selfplay_gen's evaluators with the per-board identity stub.
    collect_temp_scale != 1 makes halves=2's collect use another prior_temp
    (the self-test's dirty evaluator)."""
    def evaluate(model, boards, device, prior_temp):
        return [policy_value_eval(model, b, device, prior_temp) for b in boards]

    def submit(model, boards, device):
        return model, list(boards), device

    def collect(handle, prior_temp):
        model, boards, device = handle
        return evaluate(model, boards, device, prior_temp * collect_temp_scale)

    selfplay_gen.policy_value_eval_batch = evaluate
    selfplay_gen.submit_policy_value_batch = submit
    selfplay_gen.collect_policy_value_batch = collect


def play_cell(model, cfg, games, seed, batch, scratch, reuse):
    """Play halves 1 and 2 for one tree-reuse setting; write the parts. ->
    {halves: (run dir name, seconds, batch_hist)}."""
    runs = {}
    cpu = torch.device("cpu")
    for halves in (1, 2):
        name = f"{reuse}_h{halves}"
        os.makedirs(os.path.join(scratch, name), exist_ok=True)
        hist = Counter()
        t0 = time.perf_counter()
        with torch.no_grad():
            arrays = selfplay_gen.play_chunk_lockstep(model, cpu, games, seed,
                                                      dict(cfg, tree_reuse=reuse == "on"),
                                                      batch, hist, halves=halves)
        seconds = round(time.perf_counter() - t0, 1)
        selfplay_gen.write_part(arrays, os.path.join(scratch, name, "part_00000.npz"))
        runs[halves] = (name, seconds, {str(b): hist[b] for b in sorted(hist)})
    return runs


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def source_rev():
    """.source_rev of a git-archive snapshot, else the short HEAD, with
    "-dirty" when tracked files differ from it (the evidence then comes from
    the working tree of the commit that adds it)."""
    if os.path.exists(".source_rev"):
        with open(".source_rev") as f:
            return f.read().strip()
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip() or "unknown"
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"]).returncode != 0
    return head + ("-dirty" if dirty else "")


def main(model_path, scratch, out_json):
    torch.set_num_threads(1)
    install_stub()
    model = play.load_model(model_path, torch.device("cpu"))  # eager (--cpu-freeze off)
    rows, ok = [], True
    for reuse in ("off", "on"):
        runs = play_cell(model, CFG, GAMES, SEED, BATCH, scratch, reuse)
        lines = []
        identical = compare_parts.compare(scratch, runs[1][0], runs[2][0], out=lines.append)
        part = os.path.join(scratch, runs[1][0], "part_00000.npz")
        stats = selfplay_gen.part_stats(part)
        row = {"gate": "item2_G1_identity", "tree_reuse": reuse, "identical": identical,
               "source_rev": source_rev(), "model": model_path,
               "model_sha256": selfplay_gen.sha256_file(model_path)[:16],
               "games": len(GAMES), "seed": SEED, "batch_games": BATCH, "cfg": CFG,
               "positions": stats["positions"], "games_kept": stats["games_kept"],
               "capped": stats["capped"],
               "sha256": {f"h{h}": _sha(os.path.join(scratch, r[0], "part_00000.npz"))
                          for h, r in runs.items()},
               "seconds": {f"h{h}": r[1] for h, r in runs.items()},
               "batch_hist": {f"h{h}": r[2] for h, r in runs.items()},
               "compare": lines}
        print(json.dumps(row), flush=True)
        rows.append(row)
        ok &= identical
    with open(out_json, "w") as f:
        json.dump(rows, f, indent=1)
    return 0 if ok else 1


def self_test():
    from chess_engine.model.model import ChessModel
    torch.manual_seed(0)
    net = ChessModel(verbose=False).eval()
    cfg = dict(CFG, sims=4, temp_plies=4, max_plies=40, start_fen="7k/8/6K1/8/8/8/8/Q7 w - - 0 1")
    quiet = lambda *_: None  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        install_stub()
        runs = play_cell(net, cfg, range(6), 0, 4, d, "on")
        assert compare_parts.compare(d, runs[1][0], runs[2][0], out=quiet), "clean run differs"
        shutil.copytree(os.path.join(d, runs[2][0]), os.path.join(d, "flipped"))
        path = os.path.join(d, "flipped", "part_00000.npz")
        with open(path, "rb") as f:
            data = bytearray(f.read())
        data[len(data) // 2] ^= 0x01
        with open(path, "wb") as f:
            f.write(bytes(data))
        assert not compare_parts.compare(d, runs[1][0], "flipped", out=quiet), "flip passed"
        install_stub(collect_temp_scale=1.5)
        dirty = play_cell(net, cfg, range(6), 0, 4, os.path.join(d, "dirty"), "on")
        assert not compare_parts.compare(os.path.join(d, "dirty"), dirty[1][0], dirty[2][0],
                                         out=quiet), "a dirty halves=2 evaluator passed"
    print("gate_pipeline_identity self-test: identical runs pass; a flipped byte and a "
          "dirty halves=2 evaluator each fail")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    sys.exit(main(*sys.argv[1:]))
