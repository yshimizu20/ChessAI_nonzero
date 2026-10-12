"""Cross-revision identity (tasks/todo_overnight_speed.md §4 step 7, §5 bundle
G1): two source snapshots play byte-identical self-play parts and arena
results on CPU.

  python bench/batched_mcts/gate_identity_xrev.py <snapshot_A> <snapshot_B> <out.json> [--stub]
      [--model-a gen_03.pth] [--model-b gen_00.pth]
  python bench/batched_mcts/gate_identity_xrev.py --test

A snapshot is a source tree (a git-archive with .source_rev, or a checkout).
Every run is a subprocess with cwd and PYTHONPATH = that snapshot, so each
side runs its own chess_engine; A and B run at the same time. CPU,
--cpu-freeze off on both sides (a frozen CPU net is a separate question),
tree reuse off and on. Cells, per reuse value:
  seq_k1   selfplay_gen --lockstep off
  lock_k1  selfplay_gen --lockstep on --lockstep-games 8
  lock_k4  selfplay_gen --lockstep on --lockstep-games 8 --vl-k 4   (only if
           BOTH snapshots' --help lists --vl-k)
  arena    match.py, sequential (--lockstep off --workers 4): 16 games, seed
           0, sims 20, mcts, --model-a vs --model-b (gen_03 vs gen_00)
Self-play: --model-a, 32 games, --chunk 16, --workers 2, sims 20, seed 3, the
CLI defaults otherwise. A cell passes when both runs exit 0 and the parts
are byte-identical (compare_parts.compare) or the results.json files are
(filecmp). Rejection (each snapshot that lists --vl-k): --vl-k 4 with
--lockstep off must exit 1 with a "selfplay_gen: ..." message naming --vl-k
and lockstep. --stub: a few games of KQK, 4 simulations, short ply caps.

Prints one line per cell, writes the list to <out.json> (work dirs in
<out stem>_work/, replaced on each run). Exit 0 iff every cell passes and
every rejection holds; 1 otherwise.

--test: this checkout against itself (--stub sizes, a random-init net, tree
reuse on) passes; one flipped byte in an A part and in an A results.json
each fail the comparison; the rejection predicate on fixed outputs.
"""
import argparse
import filecmp
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_parts  # noqa: E402

KQK = "7k/8/6K1/8/8/8/8/Q7 w - - 0 1"
FULL = dict(sp=["--games", "32", "--chunk", "16", "--workers", "2", "--sims", "20"],
            ar=["--games", "16", "--sims", "20"])
STUB = dict(sp=["--games", "4", "--chunk", "2", "--workers", "2", "--sims", "4",
                "--max-plies", "40", "--start-fen", KQK],
            ar=["--games", "2", "--sims", "4", "--max-plies", "20"])
SP_CELLS = {"seq_k1": ["--lockstep", "off"],
            "lock_k1": ["--lockstep", "on", "--lockstep-games", "8"],
            "lock_k4": ["--lockstep", "on", "--lockstep-games", "8", "--vl-k", "4"]}
REJECT = ["--vl-k", "4", "--lockstep", "off"]


def run_in(snap, args, log):
    """`python <args>` with cwd and PYTHONPATH = snap; -> (exit code, stderr text)."""
    env = dict(os.environ, PYTHONPATH=".")
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, *args], cwd=snap, env=env, stdout=f,
                           stderr=subprocess.PIPE, text=True)
    with open(log, "a") as f:
        f.write(r.stderr)
    return r.returncode, r.stderr


def both(fn, a, b):
    with ThreadPoolExecutor(2) as ex:
        fa, fb = ex.submit(fn, a), ex.submit(fn, b)
        return fa.result(), fb.result()


def rev(snap):
    p = os.path.join(snap, ".source_rev")
    if os.path.exists(p):
        return open(p).read().strip()
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=snap, capture_output=True,
                       text=True)
    return r.stdout.strip() or "unknown"


def accepts_vl_k(snap, work):
    rc, _ = run_in(snap, ["-m", "chess_engine.selfplay_gen", "--help"],
                   os.path.join(work, f"help_{os.path.basename(snap.rstrip('/'))}.txt"))
    with open(os.path.join(work, f"help_{os.path.basename(snap.rstrip('/'))}.txt")) as f:
        return rc == 0 and "--vl-k" in f.read()


def rejection_ok(rc, stderr):
    """--vl-k without lockstep: exit 1 (validate's fail), message names --vl-k and lockstep."""
    msg = stderr.strip().splitlines()[-1] if stderr.strip() else ""
    return rc == 1 and msg.startswith("selfplay_gen:") and "--vl-k" in msg and "lockstep" in msg


def same_parts(work, a, b):
    lines = []
    ok = compare_parts.compare(work, a, b, out=lines.append)
    return ok, " ".join(lines)


def same_results(pa, pb):
    ok = os.path.exists(pa) and os.path.exists(pb) and filecmp.cmp(pa, pb, shallow=False)
    return ok, f"{os.path.basename(pa)} {'byte-identical' if ok else 'DIFFERENT or missing'}"


def gate(snap_a, snap_b, out_json, stub=False, model_a=None, model_b=None, reuses=("off", "on")):
    sizes = STUB if stub else FULL
    snaps = {"A": os.path.abspath(snap_a), "B": os.path.abspath(snap_b)}
    work = os.path.splitext(os.path.abspath(out_json))[0] + "_work"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    vl_side = {k: accepts_vl_k(s, work) for k, s in snaps.items()}  # rejection: per snapshot
    vl = all(vl_side.values())                                        # lock_k4: both
    revs = {k: rev(s) for k, s in snaps.items()}
    rows = []

    def record(row):
        rows.append(row)
        print(json.dumps(row), flush=True)
    for side, s in snaps.items():
        if vl_side[side]:
            d = os.path.join(work, f"{side}_reject")
            rc, err = run_in(s, ["-m", "chess_engine.selfplay_gen", "--model", model_a,
                                 "--out-dir", d, *sizes["sp"], "--seed", "3", "--device", "cpu",
                                 "--cpu-freeze", "off", *REJECT], d + ".log")
            record({"cell": "reject_vl_k_sequential", "side": side, "rev": revs[side],
                    "pass": rejection_ok(rc, err), "exit": rc,
                    "message": err.strip().splitlines()[-1] if err.strip() else ""})
    cells = [c for c in SP_CELLS if vl or c != "lock_k4"]
    for reuse in reuses:
        for cell in cells:
            name = f"{cell}_reuse_{reuse}"

            def sp(side):
                d = os.path.join(work, f"{side}_{name}")
                return run_in(snaps[side], [
                    "-m", "chess_engine.selfplay_gen", "--model", model_a, "--out-dir", d,
                    *sizes["sp"], "--seed", "3", "--device", "cpu", "--cpu-freeze", "off",
                    "--tree-reuse", reuse, *SP_CELLS[cell]], d + ".log")[0]
            rc = both(sp, "A", "B")
            ok, detail = same_parts(work, f"A_{name}", f"B_{name}") if rc == (0, 0) else (
                False, "a run failed (see its .log)")
            record({"cell": name, "kind": "selfplay", "pass": ok, "exit": rc, "detail": detail})

        def ar(side):
            p = os.path.join(work, f"{side}_arena_reuse_{reuse}.results.json")
            return run_in(snaps[side], [
                "match.py", "--model-a", model_a, "--model-b", model_b, "--engine", "mcts",
                *sizes["ar"], "--seed", "0", "--device", "cpu", "--workers", "4",
                "--lockstep", "off", "--cpu-freeze", "off", "--tree-reuse", reuse,
                "--results-json", p], p + ".log")[0]
        rc = both(ar, "A", "B")
        ok, detail = same_results(*(os.path.join(work, f"{s}_arena_reuse_{reuse}.results.json")
                                    for s in "AB")) if rc == (0, 0) else (
            False, "a run failed (see its .log)")
        record({"cell": f"arena_reuse_{reuse}", "kind": "arena", "pass": ok, "exit": rc,
                "detail": detail})
    out = {"kind": "gate_identity_xrev", "A": snaps["A"], "B": snaps["B"], "rev_a": revs["A"],
           "rev_b": revs["B"], "stub": stub, "vl_k_cells": vl, "vl_k_sides": vl_side, "model_a": model_a,
           "model_b": model_b, "cells": rows, "pass": all(r["pass"] for r in rows)}
    with open(out_json, "w") as f:
        json.dump(out, f, indent=1)
    print(f"gate_identity_xrev {revs['A']} vs {revs['B']}: "
          f"{sum(r['pass'] for r in rows)}/{len(rows)} cells pass"
          f"{'' if vl else ' (--vl-k on ' + (', '.join(k for k, v in vl_side.items() if v) or 'neither side') + ' only: lock_k4 skipped, rejection on the sides that have it)'}"
          f" -> {'PASS' if out['pass'] else 'FAIL'}", flush=True)
    return out


def flip_byte(path):
    with open(path, "r+b") as f:
        f.seek(os.path.getsize(path) // 2)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 1]))


def self_test():
    import tempfile

    import torch

    from chess_engine.model.model import ChessModel
    assert rejection_ok(1, "selfplay_gen: --vl-k 4 needs --lockstep on\n")
    assert not rejection_ok(0, "selfplay_gen: --vl-k 4 needs --lockstep on\n")
    assert not rejection_ok(2, "usage: ...\nerror: unrecognized arguments: --vl-k 4\n")
    assert not rejection_ok(1, "selfplay_gen: --device mps is not available\n")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        model = os.path.join(d, "model.pth")
        torch.save(ChessModel(verbose=False).state_dict(), model)
        out = gate(root, root, os.path.join(d, "out.json"), stub=True, model_a=model,
                   model_b=model, reuses=("on",))
        assert out["pass"], out["cells"]
        work = os.path.join(d, "out_work")
        part = sorted(n for n in os.listdir(os.path.join(work, "A_seq_k1_reuse_on"))
                      if n.startswith("part_"))[0]
        flip_byte(os.path.join(work, "A_seq_k1_reuse_on", part))
        assert not same_parts(work, "A_seq_k1_reuse_on", "B_seq_k1_reuse_on")[0]
        res = [os.path.join(work, f"{s}_arena_reuse_on.results.json") for s in "AB"]
        flip_byte(res[0])
        assert not same_results(*res)[0]
        # a pre-C4 B (no --vl-k): A's rejection still runs; no lock_k4 cell
        real = accepts_vl_k
        globals()["accepts_vl_k"] = lambda snap, work: snap != os.path.abspath(d)
        try:
            mixed = gate(root, d, os.path.join(d, "mixed.json"), stub=True, model_a=model,
                         model_b=model, reuses=())
        finally:
            globals()["accepts_vl_k"] = real
        assert [(r["cell"], r.get("side")) for r in mixed["cells"]] == [
            ("reject_vl_k_sequential", "A")] and mixed["cells"][0]["pass"], mixed["cells"]
        assert mixed["vl_k_sides"] == {"A": True, "B": False} and not mixed["vl_k_cells"], mixed
    print("gate_identity_xrev self-test: this checkout vs itself passes (stub, reuse on); a "
          "flipped byte in a part and in a results.json each fail; the rejection predicate; "
          "a snapshot without --vl-k: the other's rejection still runs, no lock_k4 cell")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("snapshot_a")
    p.add_argument("snapshot_b")
    p.add_argument("out_json")
    p.add_argument("--stub", action="store_true")
    p.add_argument("--model-a", default="runs/default/expert_iter/gen_03/model.pth")
    p.add_argument("--model-b", default="runs/default/expert_iter/gen_00/model.pth")
    a = p.parse_args(argv)
    for m in (a.model_a, a.model_b):
        if not os.path.exists(m):
            p.error(f"no model at {m}")
    out = gate(a.snapshot_a, a.snapshot_b, a.out_json, a.stub, os.path.abspath(a.model_a),
               os.path.abspath(a.model_b))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    sys.exit(main())
