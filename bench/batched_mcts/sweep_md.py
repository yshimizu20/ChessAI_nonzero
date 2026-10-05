"""Write bench/batched_mcts/results/sweep/sweep_summary.md (tasks/todo_lockstep_defaults.md §4.3-4.4).

Usage: python bench/batched_mcts/sweep_md.py [<results dir>]   (default results/sweep; gates/ is its sibling)
R1 (8 x 32) and R2 (repeat of S1) of tasks/todo_overnight_2026-10-05.md are
included when their files exist; the decision (m, 8 x 64 = mean of the valid
B 64 runs, winner, default) is decide_b.py's, quoted, never recomputed here.
Every number in the summary is computed here from the committed evidence:
results/sweep/6d_<cell>.meta.json and .samples.jsonl, results/sweep/profile_summary.md,
results/gates/6d_set*_GPU.meta.json (RSS at chunk 128).

Definitions, stated once:
- evaluations = sum(b * steps) over batch_hist; pos/s = positions / wall_seconds.
- mid-run window = samples from 20% to 60% of each run's sample list (all
  workers busy, before the drain). cores busy = mean over that window of the
  summed %CPU of the run's processes / 100 (ps %CPU, a decaying average).
- CPU ms per evaluation = cores busy (window) / (evaluations / wall_seconds)
  (whole run), in ms: an estimate that applies the window's CPU to the run's
  mean evaluation rate.
- per-call share = net calls per second per worker x c_call (the "with sync"
  band of profile_summary.md: wall-clock time per call inside the worker, GPU
  waits included, from one cProfiled worker at B 16): an estimate of the share
  of a worker's time spent inside batched net calls, not a measurement.
- sampler gaps: consecutive samples more than GAP_S apart (the sampler polls
  every 5 s; a longer gap means it did not run, e.g. the Mac slept).
- RSS model: a line through two points, peak_rss_mb at chunk 128 (mean of the
  four 6d GPU runs) and at chunk 512 (S1); a linear estimate, not a law.
"""
import glob
import json
from datetime import datetime
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decide_b  # noqa: E402
RES = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "results", "sweep")
GATES = os.path.join(os.path.dirname(RES), "gates")
CELLS = [("S1", "sweep_P8_B64", 8, 64), ("S2", "sweep_P4_B64", 4, 64),
         ("S3", "sweep_P4_B128", 4, 128), ("S4", "sweep_P4_B256", 4, 256),
         ("R2", "sweep_P8_B64_r2", 8, 64), ("R1", "sweep_P8_B32", 8, 32)]  # R1/R2: overnight 2026-10-05
BASE_POS_S, M_FLOOR, WINDOW, GAP_S = 57.2, 0.02, (0.2, 0.6), 60
PROD_GAMES, PROD_CHUNK, BIG_CHUNK = 10_000, 625, 1250
KNOWN_HEADS = {"7f5db05", "01cc491"}  # 01cc491 vs 7f5db05: selfplay_gen.py docstring only (run_overnight.sh pre-flight)


def c_call_band():
    text = open(os.path.join(RES, "profile_summary.md")).read()
    lo, hi = re.search(r"^- with sync: \*\*([\d.]+)-([\d.]+) ms\*\*", text, re.M).groups()
    return float(lo) / 1e3, float(hi) / 1e3


def cell(code, name, W, B, c_lo, c_hi):
    meta = json.load(open(os.path.join(RES, f"6d_{name}.meta.json")))
    hist = {int(k): v for k, v in meta["batch_hist"].items()}
    evals, calls, wall = sum(b * n for b, n in hist.items()), sum(hist.values()), meta["wall_seconds"]
    samples = [json.loads(line) for line in open(os.path.join(RES, f"6d_{name}.samples.jsonl")) if line.strip()]
    mid = samples[int(len(samples) * WINDOW[0]):int(len(samples) * WINDOW[1])]
    cores = sum(sum(p["cpu_pct"] for p in s["run"]) for s in mid) / len(mid) / 100 if mid else None
    ts = [datetime.fromisoformat(x["utc"].replace("Z", "+00:00")).timestamp() for x in samples]
    gaps = [b - a for a, b in zip(ts, ts[1:]) if b - a > GAP_S]
    calls_w = calls / wall / W
    assert meta["args"]["lockstep_games"] == B, (name, meta["args"]["lockstep_games"])
    return {"code": code, "name": name, "W": W, "B": B, "pos_s": meta["positions"] / wall,
            "head": meta["git_head"][:7], "drain": (sum(n for b, n in hist.items() if b < B) / calls),
            "cores": cores, "cpu_ms_eval": None if cores is None else cores / (evals / wall) * 1e3,
            "calls_s": calls / wall, "gaps": gaps, "model": meta["model_sha256"],
            "share": (calls_w * c_lo, calls_w * c_hi), "rss": meta["peak_rss_mb"], "wall": wall}


def main():
    c_lo, c_hi = c_call_band()
    have = [c for c in CELLS if all(os.path.exists(os.path.join(RES, f"6d_{c[1]}.{x}"))
                                    for x in ("meta.json", "samples.jsonl"))]
    rows = sorted((cell(*c, c_lo, c_hi) for c in have), key=lambda r: -r["pos_s"])
    d = decide_b.decide(decide_b.load_rows(RES)[0])
    by = {r["code"]: r for r in rows}
    ref = d["p32"] if d["B_win"] == 32 else d["p64"]  # the decided configuration's pos/s (decide_b); None: no valid run
    tie = d["gap"] is not None and d["gap"] <= d["m"]
    models = {r["model"] for r in rows}
    assert len(models) == 1, f"cells use different models: {models}"
    frozen = [c for c in ("S1", "S2", "S3", "S4") if c not in by or by[c]["cores"] is None]
    assert not frozen, f"sweep cells without mid-run samples (the prose needs S1-S4): {frozen}"
    best = {"W": 8, "B": d["B_win"], "pos_s": ref}
    night = [c for c in ("R1", "R2") if c in by]
    table = subprocess.run([sys.executable, os.path.join(HERE, "summarize_6d.py"), RES] + [c[1] for c in have],
                           capture_output=True, text=True, check=True).stdout
    g = [json.load(open(f))["peak_rss_mb"] for f in sorted(glob.glob(os.path.join(GATES, "6d_set*_GPU.meta.json")))]
    rss128, rss512 = sum(g) / len(g), next(r["rss"] for r in rows if r["code"] == "S1")
    slope = (rss512 - rss128) / (512 - 128)
    est = lambda c: rss128 + slope * (c - 128)  # noqa: E731
    w = best["W"]
    defaults_tag = "(today's defaults)" if best["B"] == 64 else "(new default)"
    heads = ", ".join(f"{r['code']} `{r['head']}`" for r in sorted(rows, key=lambda r: r["code"]))
    out = ["# Lockstep (workers x batch) sweep, 2026-10-04" + (" (+ R1/R2, 2026-10-05)" if night else ""), "",
           "Generated by `bench/batched_mcts/sweep_md.py` (definitions in its docstring). Plan: "
           "`tasks/todo_lockstep_defaults.md` §4.3. Every cell: `--games 4096 --seed 11 --device mps --lockstep on`, "
           "gen_03, 100 simulations, `--chunk = 4096 / --workers` (one chunk per worker), run from "
           f"`research/lockstep-defaults` through `run_6d.sh`; git_head per cell: {heads}"
           + (" (R1/R2: `tasks/todo_overnight_2026-10-05.md`, same args as S1 but `--lockstep-games`; "
              + ("the code diff since 7f5db05 is a selfplay_gen.py docstring only, checked by the overnight pre-flight)."
                 if {r["head"] for r in rows} <= KNOWN_HEADS else "a cell has an unchecked git_head: code identity not shown).")
              if night else "."), "",
           "## summarize_6d.py table", "", table.rstrip(), "",
           "## Ranking and decision (§4.4)", "",
           f"| rank | cell | workers x B | pos/s | vs decided config | cores busy (mid-run) | CPU ms per evaluation | "
           f"net calls/s | time in net calls per worker | steps with b < B | peak RSS MB per worker |",
           "|" + "---|" * 11]
    for i, r in enumerate(rows, 1):
        out.append(f"| {i} | {r['code']} `{r['name']}` | {r['W']} x {r['B']} | {r['pos_s']:.1f} | "
                   f"{'-' if ref is None else format(r['pos_s'] / ref - 1, '+.1%')} | "
                   f"{'-' if r['cores'] is None else format(r['cores'], '.2f')} | "
                   f"{'-' if r['cpu_ms_eval'] is None else format(r['cpu_ms_eval'], '.3f')} | "
                   f"{r['calls_s']:.0f} | {r['share'][0]:.0%}-{r['share'][1]:.0%} | {r['drain']:.1%} | {r['rss']:.0f} |")
    out += ["", "`decide_b.py` (rules of `tasks/todo_overnight_2026-10-05.md` §6; a tie keeps B 64, user decision "
            "2026-10-05):", ""] + d["lines"] + [f"- **verdict: {d['verdict']}**"]
    if "R1" in by:
        out += [f"- B 32 vs B 64 differ in drain share by construction (chunk / B = 16 for R1, 8 for S1/R2): steps "
                f"with b < B are {by['R1']['drain']:.1%} (R1) vs {by['S1']['drain']:.1%} (S1); mean batch and the "
                f"b<32 / b<8 shares are in the summarize_6d table above."]
    kind = ("Kept (tie within m, no measured winner)" if tie else
            "No verdict, kept" if ref is None or d["gap"] is None else "Winner")
    shown = f"{ref:.1f} pos/s" if ref is not None else "no valid run at this B"
    base = (f" = {ref / BASE_POS_S:.2f}x the CPU comparator (BASE {BASE_POS_S} pos/s from 6d, `--games 1024`, "
            f"8 CPU workers; a different game set, so approximate)") if ref is not None else ""
    worst = -(min(by[c]['pos_s'] for c in ('S2', 'S3', 'S4')) / by['S1']['pos_s'] - 1)
    least = -(max(by[c]['pos_s'] for c in ('S2', 'S3', 'S4')) / by['S1']['pos_s'] - 1)
    out += [f"- **{kind}: {w} workers x B {best['B']}, {shown}**{base}. "
            + ("`--lockstep-games` default -> 32." if d["default"] == 32 else
               "These are today's defaults: no default changes."),
            f"- Against the 4-worker cells: S2-S4 are {least:.0%}-{worst:.0%} slower than S1"
            + (f", outside m ({d['m']:.0%})." if least > d["m"] else f"; m is {d['m']:.0%}, so not all are outside it."),
            "", "## Why fewer processes with bigger batches lost (the §2.3 hypothesis is falsified)", "",
            f"- Throughput follows the cores in use. This Mac is an M4 Pro (10 performance + 4 efficiency cores); "
            f"{best['W']} workers fit on the performance cores. S2 ({by['S2']['W']} workers) used "
            f"{by['S2']['cores']:.2f} cores against S1's {by['S1']['cores']:.2f} and needed less CPU per evaluation "
            f"({by['S2']['cpu_ms_eval']:.3f} vs {by['S1']['cpu_ms_eval']:.3f} ms), "
            + ("but not enough to make up for half the cores." if by['S2']['pos_s'] < by['S1']['pos_s'] else
               "and it was faster: this sentence's premise no longer holds."),
            f"- Estimated time inside batched net calls: {by['S1']['share'][0]:.0%}-{by['S1']['share'][1]:.0%} of an S1 "
            f"worker's time (calls per worker per second x the profiled time per call with sync, `profile_summary.md`; "
            f"wall-clock, GPU waits included; one cProfiled worker at B 16 carried over to 8 workers at B 64, and the time "
            f"per call rises with B, `profile_batch.md`, while cProfile inflates it: an estimate of unknown bias, not a "
            f"measured split). "
            f"§2.3 sized the per-call cost from a profile at mean batch 6, where it dominates; the estimate says that at "
            f"B 64 most of a worker's time is per-evaluation work, which a bigger B cannot amortize (`profile_load.md` "
            f"ranks the same way under load).",
            f"- At 4 workers, B 128 and B 256 needed more CPU per evaluation than B 64 "
            f"({by['S3']['cpu_ms_eval']:.3f} and {by['S4']['cpu_ms_eval']:.3f} vs {by['S2']['cpu_ms_eval']:.3f} ms). "
            f"Hypothesis, not tested: more live games touch more memory per step. `profile_batch.md` (1 worker, short "
            f"runs, different game sets) is consistent with it: per evaluation, `copy._reconstruct` (the `board.copy()` "
            f"move stack) and `_legal_move_indices` grow from B 64 to B 128, while the net-call ops cost more per call "
            f"but less per evaluation. Those runs do not reach the sweep's batch sizes and share no caches across "
            f"processes, so they cannot size the effect or prove the cause.",
            "", "## Production recommendation (§4.4)", "",
            f"- `--workers {w} --lockstep-games {best['B']}` {defaults_tag}, `--chunk >= {4 * best['B']}`, "
            f"`--games` a multiple of {w} x chunk.",
            f"- Memory: peak RSS per worker {rss128:.0f} MB at chunk 128 (6d GPU runs, mean) and {rss512:.0f} MB at "
            f"chunk 512 (S1): {slope:.2f} MB per game of chunk on a line through those two points. Linear estimate "
            f"(not measured): {est(PROD_CHUNK):.0f} MB at chunk {PROD_CHUNK}, {est(BIG_CHUNK):.0f} MB at chunk "
            f"{BIG_CHUNK} (x {w} workers = {w * est(BIG_CHUNK) / 1024:.1f} GiB on a 24 GB Mac). Both points are at "
            f"B 64" + (f"; R1 (B 32) peaked at {by['R1']['rss']:.0f} MB at chunk 512, so the line does not hold for "
                       f"B 32" if "R1" in by else "") + ".",
            f"- **Recommended for ~{PROD_GAMES:,} games: `--workers {w} --lockstep-games {best['B']} --chunk "
            f"{PROD_CHUNK} --games {PROD_GAMES}`** ({PROD_GAMES // (w * PROD_CHUNK)} chunks per worker, one drain "
            f"between them; " + (f"estimated {w * est(PROD_CHUNK) / 1024:.1f} GiB of worker memory)." if best["B"] == 64
                                 else f"memory not estimated at B {best['B']}: the line above is B 64 only)."),
            f"- One chunk per worker at that game count, `--chunk {BIG_CHUNK} --games {PROD_GAMES}`, has no drain "
            f"between chunks; that is an extrapolation (the sweep measured chunk 512 at 4,096 games, which still "
            f"drains once at the end), and it needs the memory above" + ("" if best["B"] == 64 else " (a B 64 figure)") + ".",
            "", "## Deviations from the plan (user decisions, 2026-10-04)", "",
            f"- S2 is flagged contaminated (see its contamination line above: `mediaanalysisd`). The rule says rerun "
            f"once; the user decided not to rerun, because the gap to S1 ({by['S2']['pos_s'] / by['S1']['pos_s'] - 1:+.1%}) "
            f"is far larger than that load could explain (a judgment: the flags detect foreign load, they do not "
            f"measure its throughput effect).",
            f"- S5 (2 x 256) and S6 (repeat) were not run, at the user's decision, after S2-S4 lost to S1 by "
            f"{-(by['S2']['pos_s'] / by['S1']['pos_s'] - 1):.0%}-"
            f"{-(min(by[c]['pos_s'] for c in ('S2', 'S3', 'S4')) / by['S1']['pos_s'] - 1):.0%}."
            + (" R2 (overnight 2026-10-05) is the repeat of S1 that measures m." if d["m_measured"] else
               " So m is the floor, not a measured spread" + (" (R2 not run or invalid)" if night else "")
               + "; the 4-worker ranking does not depend on it."),
            "- Sampler gaps over " + str(GAP_S) + " s: " + ("; ".join(
                f"{r['code']} {len(r['gaps'])} (longest {max(r['gaps']):.0f} s)" for r in rows if r["gaps"]) or "none")
            + ". No load sample exists inside a gap, so that time is not monitored; sample coverage counts samples and "
            "does not see a gap. A gap can also mean the Mac slept.",
            "- `profile_batch.md` (B 64 vs B 128) is an addition, with 50 simulations and games = B, to keep each "
            "run under 1/10 of a sweep cell."]
    with open(os.path.join(RES, "sweep_summary.md"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out[out.index("## Ranking and decision (§4.4)"):]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
