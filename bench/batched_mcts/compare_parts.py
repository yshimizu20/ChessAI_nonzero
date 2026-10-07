"""Compare self-play runs' part files against a reference run, array by array.

Usage: python bench/batched_mcts/compare_parts.py <out root> <reference run> <run> ...
       python bench/batched_mcts/compare_parts.py --test
(run = out-dir name under <out root>, e.g. 6d_set1_1_BASE). Prints, per run:
parts byte-identical to the reference, arrays that differ, and for pi_prob
differences of equal shape, the number of positions whose pi differs and
the max |d pi| (one visit at 100 sims = 0.01).

Exit 0 only if every run's part files are byte-identical to the reference's
and the inventories are equal; exit 1 on any differing part, any part missing
on either side, an empty reference (no part files) or no run to compare.
--test: self-test (identical copy passes; one flipped byte, a missing part,
an extra part and an empty reference each fail).
"""
import filecmp
import os
import shutil
import sys
import tempfile

import numpy as np


def _parts(path):
    return sorted(n for n in os.listdir(path) if n.startswith("part_"))


def compare(root, ref, *runs, out=print):
    """-> True when every run equals the reference byte for byte."""
    parts = _parts(os.path.join(root, ref))
    if not parts:
        out(f"{ref}: no part files: an empty reference compares nothing")
        return False
    if not runs:
        out("no run to compare")
        return False
    ok = True
    for run in runs:
        have = _parts(os.path.join(root, run)) if os.path.isdir(os.path.join(root, run)) else []
        missing, extra = sorted(set(parts) - set(have)), sorted(set(have) - set(parts))
        same, keys, rows, dmax, positions = 0, set(), 0, 0.0, 0
        for name in parts:
            if name in missing:
                continue
            pa, pb = os.path.join(root, ref, name), os.path.join(root, run, name)
            if filecmp.cmp(pa, pb, shallow=False):
                same += 1
                with np.load(pa) as a:
                    positions += len(a["z"])
                continue
            try:
                with np.load(pa) as a, np.load(pb) as b:
                    positions += len(a["z"])
                    diff = [k for k in a.files if k not in b.files or a[k].shape != b[k].shape
                            or not np.array_equal(a[k], b[k])]
                    keys.update(diff or ["<zip bytes>"])
                    if diff == ["pi_prob"]:
                        d = a["pi_prob"] != b["pi_prob"]
                        rows += len(set(np.searchsorted(a["pi_off"], np.nonzero(d)[0],
                                                        side="right") - 1))
                        dmax = max(dmax, float(np.abs(a["pi_prob"] - b["pi_prob"]).max()))
            except Exception as e:  # an unreadable part is a difference, not a crash
                keys.add(f"<unreadable: {type(e).__name__}>")
        identical = same == len(parts) and not missing and not extra
        ok &= identical
        out(f"{run} vs {ref}: {same}/{len(parts)} parts byte-identical; missing {missing or '-'}; "
            f"extra {extra or '-'}; arrays differing {sorted(keys) or '-'}; positions with "
            f"different pi {rows} of {positions}; max |d pi| {dmax:.4f} -> "
            f"{'IDENTICAL' if identical else 'DIFFERENT'}")
    return ok


def self_test():
    quiet = lambda *_: None  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        ref = os.path.join(d, "ref")
        os.makedirs(ref)
        for j in range(2):
            np.savez(os.path.join(ref, f"part_{j:05d}.npz"), z=np.arange(5 + j, dtype=np.int8),
                     pi_off=np.arange(3), pi_prob=np.linspace(0, 1, 7, dtype=np.float32))
        def run(name, edit):
            path = os.path.join(d, name)
            shutil.copytree(ref, path)
            edit(path)
            return name
        same = run("same", lambda p: None)
        def flip(p):
            f = os.path.join(p, "part_00001.npz")
            data = bytearray(open(f, "rb").read())
            data[len(data) // 2] ^= 0x01
            open(f, "wb").write(bytes(data))
        flipped = run("flipped", flip)
        missing = run("missing", lambda p: os.remove(os.path.join(p, "part_00000.npz")))
        extra = run("extra", lambda p: shutil.copy(os.path.join(p, "part_00000.npz"),
                                                    os.path.join(p, "part_00009.npz")))
        os.makedirs(os.path.join(d, "empty"))
        assert compare(d, "ref", same, out=quiet)
        for bad in (flipped, missing, extra):
            assert not compare(d, "ref", bad, out=quiet), bad
        assert not compare(d, "ref", same, flipped, out=quiet)
        assert not compare(d, "empty", same, out=quiet)
        assert not compare(d, "ref", out=quiet)
    print("compare_parts self-test: identical passes; flipped byte, missing part, extra part, "
          "empty reference and no run each fail")


def main(root, ref, *runs):
    return 0 if compare(root, ref, *runs) else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    sys.exit(main(*sys.argv[1:]))
