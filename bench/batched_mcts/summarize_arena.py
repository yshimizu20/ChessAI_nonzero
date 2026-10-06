"""Summarize arena runs written by run_arena.sh, and pick B for the lockstep
arena (tasks/todo_cpu_analysis.md §5 step 2 gate 2).

Usage (checkout root):
  python bench/batched_mcts/summarize_arena.py table <results dir> <run name> ...
  python bench/batched_mcts/summarize_arena.py pick_b <results dir> <run name> ...
  python bench/batched_mcts/summarize_arena.py --test

table: one Markdown row per run: source revision, device, workers, lockstep
games, seconds per game (summary.json: wall seconds / games), W-L-D, Elo +/-
SE, mean batch, and the load verdict of summarize_6d.sample_verdict (same
definitions: contaminated / unmonitored; a run on --device cpu counts as
CPU-only, so a GPU sample above 20% contaminates it).

pick_b: among lockstep runs, the fastest in seconds per game; a run within
2% of the fastest with a smaller B wins (ties keep the smaller B). Prints the
table, then one line `B=<b> <reason>`. Exit 1 (the pick is still printed) if
the runs differ in source revision or in any match.py argument other than
--lockstep-games and the output paths (INVALID), or if any run is
contaminated or unmonitored (PROVISIONAL). A run with no load samples counts
as unmonitored.
"""
import json
import os
import sys

from summarize_6d import sample_verdict

TIE = 0.02
PER_RUN_ARGS = {"lockstep_games", "results_json", "summary_json"}  # may differ within a sweep


def load(res, name):
    base = os.path.join(res, f"arena_{name}")
    summary = json.load(open(base + ".summary.json"))
    samples = [json.loads(line) for line in open(base + ".samples.jsonl") if line.strip()]
    rev = open(base + ".log").readline().split("source ")[-1].split(":")[0]
    return summary, samples, rev


def row(res, name):
    summary, samples, rev = load(res, name)
    a = summary["args"]
    hist = {int(b): k for b, k in summary.get("batch_hist", {}).items()}
    steps = sum(hist.values())
    v = sample_verdict(samples, summary["seconds"], a["device"] == "cpu")
    return {"name": name, "rev": rev, "device": a["device"], "workers": a["workers"],
            "games": summary["games"],
            "B": a["lockstep_games"] if a.get("lockstep") == "on" else None,
            "cpu_freeze": a.get("cpu_freeze"), "s_per_game": summary["s_per_game"],
            "W": summary["W"], "L": summary["L"], "D": summary["D"],
            "unfinished": summary["unfinished"], "elo": summary["elo"],
            "elo_se": summary["elo_se"], "avg_plies": summary["avg_plies"],
            "mean_batch": sum(b * k for b, k in hist.items()) / steps if steps else None,
            "verdict": v,
            "setup": (rev, json.dumps({k: x for k, x in sorted(a.items())
                                       if k not in PER_RUN_ARGS}))}


def table(rows):
    print("| run | rev | device | workers | B | freeze | s/game | W-L-D (unf) | Elo +/- SE | "
          "plies | mean batch | load1 min-max | GPU mean | flagged | verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        v = r["verdict"]
        state = ("CONTAMINATED" if v["contaminated"] else "") + \
                (" UNMONITORED" if v["unmonitored"] else "") or "clean"
        elo = "-" if r["elo"] is None else f"{r['elo']:+.1f} +/- {r['elo_se']:.1f}"
        mb = "-" if r["mean_batch"] is None else f"{r['mean_batch']:.1f}"
        lo = v["load1_min_max"] or [float("nan")] * 2  # no samples: unmonitored
        gpu = "-" if v["gpu_util_mean"] is None else f"{v['gpu_util_mean']:.0f}%"
        print(f"| {r['name']} | {r['rev']} | {r['device']} | {r['workers']} | {r['B'] or '-'} "
              f"| {r['cpu_freeze']} | {r['s_per_game']:.3f} | {r['W']}-{r['L']}-{r['D']} "
              f"({r['unfinished']}) | {elo} | {r['avg_plies']:.0f} | {mb} | "
              f"{lo[0]:.1f}-{lo[1]:.1f} | {gpu} | {v['flagged_share']:.0%} / "
              f"{v['max_consecutive_flagged']} | {state.strip()} |")


def pick(rows):
    """-> (B, reason): fastest s/game; a smaller B within TIE of it wins."""
    best = min(rows, key=lambda r: r["s_per_game"])
    near = [r for r in rows if r["s_per_game"] <= best["s_per_game"] * (1 + TIE)]
    win = min(near, key=lambda r: r["B"])
    reason = (f"fastest B={best['B']} at {best['s_per_game']:.3f} s/game"
              + ("" if win is best else
                 f"; B={win['B']} at {win['s_per_game']:.3f} is within {TIE:.0%}, smaller wins"))
    return win["B"], reason


def self_test():
    def r(b, s):
        return {"B": b, "s_per_game": s}
    assert pick([r(8, 1.00), r(16, 0.90), r(32, 0.89)])[0] == 16   # 16 within 2% of 32's 0.89
    assert pick([r(8, 1.00), r(16, 0.95), r(32, 0.90)])[0] == 32   # 16 is 5.6% slower
    assert pick([r(8, 0.91), r(16, 0.90), r(32, 0.95)])[0] == 8    # 8 within 2% of 16
    assert pick([r(8, 1.2), r(16, 1.1), r(32, 1.0)])[0] == 32
    v = sample_verdict([], 100.0, False)  # a sampler that never wrote: no crash, unmonitored
    assert v["unmonitored"] and v["load1_min_max"] is None
    table([dict(name="x", rev="r", device="mps", workers=8, B=8, cpu_freeze="on",
                s_per_game=1.0, W=1, L=0, D=0, unfinished=0, elo=None, elo_se=None,
                avg_plies=9.0, mean_batch=None, verdict=v)])
    print("summarize_arena self-test: pick_b keeps the smaller B within 2%, else the fastest; "
          "a run without samples prints as unmonitored")


def main(cmd, res, *names):
    rows = [row(res, n) for n in names]
    table(rows)
    if cmd == "table":
        return 0
    if any(r["B"] is None for r in rows):
        print("pick_b: every run must be a lockstep run")
        return 1
    setups = {r["setup"] for r in rows}
    bad = [r["name"] for r in rows if r["verdict"]["contaminated"] or r["verdict"]["unmonitored"]]
    b, reason = pick(rows)
    flag = " PROVISIONAL (not clean: " + ", ".join(bad) + ")" if bad else ""
    if len(setups) > 1:
        flag += (" INVALID (source revision or match.py arguments differ: "
                 + "; ".join(f"{r['name']}={r['setup'][0]} {r['setup'][1]}" for r in rows) + ")")
    print(f"B={b} {reason}{flag}")
    return 1 if flag else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    sys.exit(main(*sys.argv[1:]))
