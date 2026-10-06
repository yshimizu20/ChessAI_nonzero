"""Decide B 32 vs B 64 at 8 workers (tasks/todo_overnight_2026-10-05.md §6) and
the profile order B_win, B_other (§4).

Usage: python bench/batched_mcts/decide_b.py <results dir>
       python bench/batched_mcts/decide_b.py --test
Reads 6d_<run>.meta.json + .samples.jsonl of RUNS that exist in <results dir>
(a run without both files is "not run"), judges each with summarize_6d.py,
and prints one line per run, the margin, the verdict and, last, a line
`B_win=<B> B_other=<B> default=<B>` for the driver to parse.

Rules, fixed in advance (§6):
- valid = summarize_6d says neither contaminated nor unmonitored. Only valid
  runs enter the rules; an invalid run is printed with its numbers and why.
- B is read from meta.json args.lockstep_games, never from the run name.
  Every run must share all other args (out_dir aside): same game set.
- m = max(2%, (max - min) / min of pos/s over the valid B 64 runs); with
  fewer than 2 valid B 64 runs m is the 2% floor (said so).
- 8 x 64 pos/s = mean over the valid B 64 runs; 8 x 32 likewise.
- gap = (winner - loser) / winner: the loser's shortfall from the winner
  (plan §4.4 of tasks/todo_lockstep_defaults.md: "cells within m of the
  winner tie with it"; sweep_md.py reports the runner-up the same way).
  gap <= m -> tie -> B 64 stays (user decision 2026-10-05: the default
  changes only on a clear win; the plan's draft had "tie -> smaller B").
  Else the higher pos/s wins.
- 32 wins clearly -> default 32, B_win 32. No valid B 32 run -> no verdict
  on B 32, B_win 64, default stays 64. No valid B 64 run -> no verdict, B_win 64.
"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_6d import load, summarize  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# S1 (2026-10-04), R2 (repeat of S1), R1 (B 32). All 8 workers (workers is not in meta.json).
RUNS = ("sweep_P8_B64", "sweep_P8_B64_r2", "sweep_P8_B32")
M_FLOOR = 0.02
FREE_ARGS = ("out_dir", "lockstep_games")


def run_row(name, meta, samples):
    r = summarize(name, meta, samples)
    s = r["samples"]
    r["B"] = meta["args"]["lockstep_games"]
    r["why_invalid"] = [w for w in ("contaminated", "unmonitored") if s[w]]
    r["valid"] = not r["why_invalid"]
    return r


def load_rows(res):
    rows, missing = [], []
    for name in RUNS:
        paths = [os.path.join(res, f"6d_{name}.{ext}") for ext in ("meta.json", "samples.jsonl")]
        if all(os.path.exists(p) for p in paths):
            rows.append(run_row(name, *load(res, name)))
        else:
            missing.append(name)
    return rows, missing


def decide(rows):
    """{"B_win", "B_other", "default", "m", "m_measured", "p64", "p32", "gap", "verdict", "lines"}."""
    base = {k: v for k, v in rows[0]["args"].items() if k not in FREE_ARGS}
    for r in rows[1:]:
        other = {k: v for k, v in r["args"].items() if k not in FREE_ARGS}
        if other != base:
            diff = sorted(k for k in set(base) | set(other) if base.get(k) != other.get(k))
            raise SystemExit(f"decide_b: {r['name']} differs from {rows[0]['name']} in {diff}")
    bad = [r["name"] for r in rows if r["B"] not in (32, 64)]
    if bad:
        raise SystemExit(f"decide_b: B must be 32 or 64: {bad}")
    lines = []
    for r in rows:
        lines.append(f"- {r['name']}: B {r['B']}, {r['pos_per_s']:.2f} pos/s, "
                     + ("valid" if r["valid"] else f"INVALID ({' and '.join(r['why_invalid'])}): excluded"))
    v64 = [r["pos_per_s"] for r in rows if r["valid"] and r["B"] == 64]
    v32 = [r["pos_per_s"] for r in rows if r["valid"] and r["B"] == 32]
    out = {"m_measured": len(v64) >= 2, "p64": None, "p32": None, "gap": None}
    if len(v64) >= 2:
        spread = (max(v64) - min(v64)) / min(v64)
        out["m"] = max(M_FLOOR, spread)
        lines.append(f"- m = max({M_FLOOR:.0%}, (max - min) / min over {len(v64)} valid B 64 runs = "
                     f"{spread:.2%}) = {out['m']:.2%}")
    else:
        out["m"] = M_FLOOR
        lines.append(f"- m = {M_FLOOR:.0%} (floor: {len(v64)} valid B 64 run(s), no measured spread)")
    if v64:
        out["p64"] = sum(v64) / len(v64)
        lines.append(f"- 8 x 64 = mean of {len(v64)} valid run(s) = {out['p64']:.2f} pos/s")
    if v32:
        out["p32"] = sum(v32) / len(v32)
        lines.append(f"- 8 x 32 = mean of {len(v32)} valid run(s) = {out['p32']:.2f} pos/s")
    if not v64:
        out.update(B_win=64, default=64, verdict="no valid 8 x 64 run: no verdict; B_win 64, default unchanged")
    elif not v32:
        out.update(B_win=64, default=64, verdict="no valid B 32 run: no verdict on B 32; B_win 64, default unchanged")
    else:
        p32, p64 = out["p32"], out["p64"]
        out["gap"] = abs(p32 - p64) / max(p32, p64)
        rel = f"8 x 32 is {p32 / p64 - 1:+.2%} vs 8 x 64 (gap {out['gap']:.2%}, m {out['m']:.2%})"
        if out["gap"] <= out["m"]:
            out.update(B_win=64, default=64, verdict=f"TIE within m -> no clear win: B 64 stays, default unchanged ({rel})")
        elif p32 > p64:
            out.update(B_win=32, default=32, verdict=f"B 32 WINS ({rel})")
        else:
            out.update(B_win=64, default=64, verdict=f"B 64 WINS ({rel}); default unchanged")
    out["B_other"] = 32 if out["B_win"] == 64 else 64
    out["lines"] = lines
    return out


def report(rows, missing):
    d = decide(rows)
    print("\n".join(d["lines"] + [f"- not run: {name}" for name in missing]))
    print(f"verdict: {d['verdict']}")
    print(f"B_win={d['B_win']} B_other={d['B_other']} default={d['default']}")
    return d


def self_test():
    res = os.path.join(HERE, "results", "sweep")
    meta, samples = load(res, "sweep_P8_B64")

    def fake(name, B, wall_factor=1.0, contaminate=False):
        m, s = copy.deepcopy(meta), copy.deepcopy(samples)
        m["args"]["lockstep_games"] = B
        m["wall_seconds"] = round(m["wall_seconds"] * wall_factor, 1)
        if contaminate:  # a foreign process at 300% CPU in every sample
            for x in s:
                x["top"].append({"pid": 1, "cpu_pct": 300.0, "rss_mb": 1.0, "comm": "intruder", "in_run": False})
        if wall_factor != 1.0:  # keep sample coverage >= 90% of the new wall
            s = s * 2
        return run_row(name, m, s)

    s1 = run_row("sweep_P8_B64", meta, samples)
    cases = [
        ("S1 alone", [s1], dict(B_win=64, default=64, m=M_FLOOR, m_measured=False)),
        ("S1 + R1 equal: tie", [s1, fake("sweep_P8_B32", 32)], dict(B_win=64, default=64, m=M_FLOOR)),
        ("R1 10% slower", [s1, fake("sweep_P8_B32", 32, 1.1)], dict(B_win=64, default=64, B_other=32)),
        ("R1 1.98% faster: tie", [s1, fake("sweep_P8_B32", 32, 0.9802)], dict(B_win=64, default=64)),
        ("R1 2.1% faster: 32 clear win", [s1, fake("sweep_P8_B32", 32, 0.979)], dict(B_win=32, default=32)),
        ("R1 2.1% slower: 64", [s1, fake("sweep_P8_B32", 32, 1 / 0.979)], dict(B_win=64)),
        ("R1 10% faster", [s1, fake("sweep_P8_B32", 32, 1 / 1.1)], dict(B_win=32, default=32)),
        ("R2 5% apart, R1 4% faster: tie", [s1, fake("sweep_P8_B64_r2", 64, 1.05),
                                            fake("sweep_P8_B32", 32, 0.98)],
         dict(B_win=64, default=64, m_measured=True)),
        ("R2 5% apart, R1 8% faster: 32", [s1, fake("sweep_P8_B64_r2", 64, 1.05),
                                           fake("sweep_P8_B32", 32, 0.94)],
         dict(B_win=32, default=32, m_measured=True)),
        ("R1 contaminated", [s1, fake("sweep_P8_B32", 32, contaminate=True)], dict(B_win=64, default=64)),
    ]
    failures = []
    for label, rows, want in cases:
        d = decide(rows)
        got = {k: d[k] for k in want}
        ok = all(abs(got[k] - want[k]) < 1e-9 if isinstance(want[k], float) else got[k] == want[k] for k in want)
        print(f"self-test {label}: {'ok' if ok else 'FAIL'} ({d['verdict']})")
        if not ok:
            failures.append((label, got, want))
    m = copy.deepcopy(meta)
    m["args"]["seed"] = 12
    try:
        decide([s1, run_row("sweep_P8_B32", m, samples)])
        failures.append(("different seed accepted", None, None))
    except SystemExit as e:
        print(f"self-test different args: ok ({e})")
    if failures:
        raise SystemExit(f"decide_b self-test FAILED: {failures}")
    print("decide_b self-test: all passed")
    return 0


def main(argv):
    if argv == ["--test"]:
        return self_test()
    if len(argv) != 1:
        raise SystemExit(__doc__)
    rows, missing = load_rows(argv[0])
    if not rows:
        raise SystemExit(f"decide_b: none of {RUNS} in {argv[0]}")
    report(rows, missing)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
