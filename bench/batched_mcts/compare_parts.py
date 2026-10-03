"""Compare gate-6d runs' part files against a reference run, array by array.

Usage: python bench/batched_mcts/compare_parts.py <out root> <reference run> <run> ...
(run = out-dir name under <out root>, e.g. 6d_set1_1_BASE). Prints, per run:
parts byte-identical to the reference, arrays that differ, and for pi_prob
differences of equal shape, the number of positions whose pi differs and
the max |d pi| (one visit at 100 sims = 0.01).
"""
import filecmp
import os
import sys

import numpy as np


def main(root, ref, *runs):
    parts = sorted(n for n in os.listdir(os.path.join(root, ref)) if n.startswith("part_"))
    for run in runs:
        same, keys, rows, dmax, positions = 0, set(), 0, 0.0, 0
        for name in parts:
            pa, pb = os.path.join(root, ref, name), os.path.join(root, run, name)
            with np.load(pa) as a, np.load(pb) as b:
                positions += len(a["z"])
                if filecmp.cmp(pa, pb, shallow=False):
                    same += 1
                    continue
                diff = [k for k in a.files if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])]
                keys.update(diff)
                if diff == ["pi_prob"]:
                    d = a["pi_prob"] != b["pi_prob"]
                    rows += len(set(np.searchsorted(a["pi_off"], np.nonzero(d)[0], side="right") - 1))
                    dmax = max(dmax, float(np.abs(a["pi_prob"] - b["pi_prob"]).max()))
        print(f"{run} vs {ref}: {same}/{len(parts)} parts byte-identical; arrays differing "
              f"{sorted(keys) or '-'}; positions with different pi {rows} of {positions}; "
              f"max |d pi| {dmax:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
