"""C4 G1 (identity) of tasks/todo_overnight_speed.md §5: with --vl-k 1 the
virtual-loss commit plays self-play parts byte-identical to the commit
before it (PRE_REV), sequential and lockstep, tree reuse off and on.

Each side plays the same four cells in its own process, with its own code:
the checkout (cwd and PYTHONPATH = the checkout root) and a git-archive
snapshot of PRE_REV under <scratch>/pre_<rev> (cwd and PYTHONPATH = the
snapshot; it is made here with `git archive <rev> | tar -x`, with a
.source_rev file). Cells: sequential (selfplay_gen.play_chunk) and lockstep
(play_chunk_lockstep, batch 8, one batch: halves 1), each with tree reuse
off and on; cfg vl_k 1 / vl_frac 1.0 (a revision without the keys ignores
them). Lockstep uses gate_6b's identity stub: each board gets
policy_value_eval's batch-1 output (a real batched forward rounds
differently from batch 1, so real forwards cannot be compared byte for
byte). Both sides load the eager net on CPU (--cpu-freeze off), 1 thread,
and play games 0-15 (seed 3, sims 20, the CLI defaults otherwise). Parts go
to <scratch>/{new,old}/<cell>/part_00000.npz and each cell is compared with
compare_parts.compare. Prints one JSON line per cell, writes the list to
<out_json>; exit 0 iff every cell is byte-identical.

Usage (checkout root, PYTHONPATH=.):
    python bench/batched_mcts/gate_vl_identity.py <model.pth> <scratch dir> <out_json> [<pre rev>]
    python bench/batched_mcts/gate_vl_identity.py --test
(`play <model> <out dir> <cfg json>` is the per-side worker the gate starts.)
--test: in one process, on a random-init net (KQK start, 6 games, sims 4,
batch 4): two plays of the four cells compare identical; a copy of a part
with one flipped byte fails; a side whose lockstep cells use --vl-k 4 (a
changed search) fails.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_parts  # noqa: E402
from gate_pipeline_identity import _sha, source_rev  # noqa: E402

PRE_REV = "95b9ae5"  # items 1 and 2 of the plan: the commit before C4
CFG = dict(sims=20, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3,
           temp_plies=30, max_plies=300, start_fen=None, repetition_draws=True,
           vl_k=1, vl_frac=1.0)
GAMES, SEED, BATCH = 16, 3, 8
CELLS = [(mode, reuse) for mode in ("sequential", "lockstep") for reuse in ("off", "on")]


def install_stub(selfplay_gen):
    """Patch selfplay_gen's batched evaluator with the per-board identity stub."""
    from chess_engine.inference import policy_value_eval

    def evaluate(model, boards, device, prior_temp):
        return [policy_value_eval(model, b, device, prior_temp) for b in boards]

    selfplay_gen.policy_value_eval_batch = evaluate


def play_cells(model, cfg, games, seed, batch, out_dir, lockstep_cfg=None):
    """Play the four CELLS with this process's code; write each part. ->
    {cell name: seconds}. lockstep_cfg: overrides for the lockstep cells
    (the self-test's dirty side)."""
    from chess_engine import selfplay_gen
    install_stub(selfplay_gen)
    cpu, seconds = torch.device("cpu"), {}
    for mode, reuse in CELLS:
        name = f"{mode}_reuse_{reuse}"
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)
        cell_cfg = dict(cfg, tree_reuse=reuse == "on")
        t0 = time.perf_counter()
        with torch.no_grad():
            if mode == "sequential":
                arrays = selfplay_gen.play_chunk(model, cpu, range(games), seed, cell_cfg)
            else:
                arrays = selfplay_gen.play_chunk_lockstep(
                    model, cpu, range(games), seed, dict(cell_cfg, **(lockstep_cfg or {})),
                    batch)
        seconds[name] = round(time.perf_counter() - t0, 1)
        selfplay_gen.write_part(arrays, os.path.join(out_dir, name, "part_00000.npz"))
    return seconds


def play_main(model_path, out_dir, cfg_json):
    """The per-side worker: this process's code (cwd / PYTHONPATH) plays the
    cells; writes <out_dir>/side.json (source rev, seconds)."""
    import play
    torch.set_num_threads(1)
    cfg = json.loads(cfg_json)
    model = play.load_model(model_path, torch.device("cpu"))  # eager (--cpu-freeze off)
    seconds = play_cells(model, cfg, GAMES, SEED, BATCH, out_dir)
    with open(os.path.join(out_dir, "side.json"), "w") as f:
        json.dump({"source_rev": source_rev(), "seconds": seconds}, f)
    return 0


def snapshot(rev, scratch):
    """git archive of `rev` under <scratch>/pre_<rev> (made once), with .source_rev."""
    dest = os.path.join(scratch, f"pre_{rev}")
    if not os.path.exists(os.path.join(dest, ".source_rev")):
        shutil.rmtree(dest, ignore_errors=True)
        os.makedirs(dest)
        archive = subprocess.run(["git", "archive", rev], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", dest], input=archive.stdout, check=True)
        with open(os.path.join(dest, ".source_rev"), "w") as f:
            f.write(rev + "\n")
    return dest


def main(model_path, scratch, out_json, pre_rev=PRE_REV):
    model_path, scratch = os.path.abspath(model_path), os.path.abspath(scratch)
    here, root = os.path.abspath(__file__), os.getcwd()
    sides = {"new": root, "old": snapshot(pre_rev, scratch)}
    procs = {}
    for side, code in sides.items():
        out = os.path.join(scratch, side)
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        env = dict(os.environ, PYTHONPATH=code)
        procs[side] = subprocess.Popen([sys.executable, here, "play", model_path, out,
                                        json.dumps(CFG)], cwd=code, env=env)
    if any(p.wait() != 0 for p in procs.values()):
        print("gate_vl_identity: a side failed", file=sys.stderr)
        return 1
    meta = {}
    for side in sides:
        with open(os.path.join(scratch, side, "side.json")) as f:
            meta[side] = json.load(f)
    from chess_engine import selfplay_gen
    rows, ok = [], True
    for mode, reuse in CELLS:
        name = f"{mode}_reuse_{reuse}"
        lines = []
        identical = compare_parts.compare(scratch, f"old/{name}", f"new/{name}",
                                          out=lines.append)
        part = {s: os.path.join(scratch, s, name, "part_00000.npz") for s in sides}
        stats = selfplay_gen.part_stats(part["new"])
        row = {"gate": "C4_G1_identity", "cell": name, "identical": identical,
               "source_rev": {s: meta[s]["source_rev"] for s in sides},
               "model": model_path, "model_sha256": selfplay_gen.sha256_file(model_path)[:16],
               "games": GAMES, "seed": SEED, "batch_games": BATCH, "cfg": CFG,
               "positions": stats["positions"], "games_kept": stats["games_kept"],
               "capped": stats["capped"], "sha256": {s: _sha(p) for s, p in part.items()},
               "seconds": {s: meta[s]["seconds"][name] for s in sides}, "compare": lines}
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
    names = [f"{m}_reuse_{r}" for m, r in CELLS]
    with tempfile.TemporaryDirectory() as d:
        for side in ("a", "b"):
            play_cells(net, cfg, 6, 0, 4, os.path.join(d, side))
        for name in names:
            assert compare_parts.compare(d, f"a/{name}", f"b/{name}", out=quiet), name
        shutil.copytree(os.path.join(d, "b", names[0]), os.path.join(d, "flipped"))
        path = os.path.join(d, "flipped", "part_00000.npz")
        with open(path, "rb") as f:
            data = bytearray(f.read())
        data[len(data) // 2] ^= 0x01
        with open(path, "wb") as f:
            f.write(bytes(data))
        assert not compare_parts.compare(d, f"a/{names[0]}", "flipped", out=quiet), "flip passed"
        play_cells(net, cfg, 6, 0, 4, os.path.join(d, "dirty"), lockstep_cfg=dict(vl_k=4))
        for name in names:
            same = compare_parts.compare(d, f"a/{name}", f"dirty/{name}", out=quiet)
            assert same == name.startswith("sequential"), f"dirty {name}: identical={same}"
    print("gate_vl_identity self-test: identical plays pass; a flipped byte and a vl-k 4 "
          "lockstep side each fail")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    if sys.argv[1:2] == ["play"]:
        sys.exit(play_main(*sys.argv[2:]))
    sys.exit(main(*sys.argv[1:]))
