"""Summarize gate-6d runs of tasks/todo_batched_mcts.md from their copied
meta.json and sampler files (written by run_6d.sh).

Usage: python bench/batched_mcts/summarize_6d.py <results dir> <run name> ...
A run name is `set<s>_<n>_<arm>` for the gated runs (arm BASE, GPU or NEWCPU);
any other name is reported but not gated. Prints a Markdown report.

Definitions, stated once:
- throughput = positions / wall_seconds (meta.json; positions = kept games'
  recorded positions). Arm statistic = sum positions / sum wall_seconds over
  the arm's runs in a set. Ratio = GPU / BASE; pass if >= 2.0.
- draw rate = D / games_kept.
- batch histogram (lockstep runs): mean batch = sum(b * steps) / sum(steps);
  share < k = steps with b < k / all steps.
- flagged sample: a sample in which a process outside the run (not a run
  process, not the sampler) shows > 100 %CPU in the top-12 list.
  flagged share = flagged samples / all samples; max consecutive = the longest
  run of flagged samples in a row.
- contamination: flagged share > 10%, or 12 or more consecutive flagged
  samples (one busy minute), or, during a CPU-only arm (BASE, NEWCPU, or a
  name containing "cpu"/"base"), any sample with GPU utilization > 20 %.
  Smaller flags are printed, never counted. A GPU run cannot tell its own GPU
  use from a foreign one (the blind spot is reported, not detected).
- unmonitored: a sample with no GPU reading, or fewer samples than 90% of
  wall_seconds / 5. Unmonitored is not clean.
- sampler RSS = max over samples per run process PID (5-s samples miss short
  peaks; meta peak_rss_mb is the exact per-worker high-water mark).
- set verdict: needs >= 2 BASE and >= 2 GPU runs. The threshold result
  (ratio >= 2.0 or not) is reported apart from the gate verdict: a set with
  any contaminated or unmonitored run is INCONCLUSIVE whatever its ratio; two
  GPU runs more than 20% apart make the set SUSPECT (run another set).
"""
import json
import os
import sys

FOREIGN_CPU, GPU_IDLE_MAX, RATIO_GATE = 100.0, 20, 2.0
COVERAGE_MIN, INTERVAL_S, GPU_SPREAD_MAX = 0.9, 5, 0.2
FLAGGED_SHARE_MAX, CONSECUTIVE_MAX = 0.10, 12


def load(res, name):
    meta = json.load(open(os.path.join(res, f"6d_{name}.meta.json")))
    samples = [json.loads(line) for line in open(os.path.join(res, f"6d_{name}.samples.jsonl"))
               if line.strip()]
    return meta, samples


def cpu_only(name):
    arm = name.split("_")[-1].lower()
    return arm in ("base", "newcpu") or "cpu" in arm or "base" in arm


def summarize(name, meta, samples):
    pos, wall = meta["positions"], meta["wall_seconds"]
    row = {"name": name, "positions": pos, "wall_s": wall, "pos_per_s": pos / wall,
           "mean_plies": meta["mean_plies"], "draw_rate": meta["D"] / meta["games_kept"],
           "capped": meta["capped"], "games_kept": meta["games_kept"],
           "peak_rss_mb": meta.get("peak_rss_mb"), "args": meta["args"]}
    hist = {int(b): n for b, n in meta.get("batch_hist", {}).items()}
    if hist:
        steps = sum(hist.values())
        row["batch"] = {"steps": steps,
                        "mean": sum(b * n for b, n in hist.items()) / steps,
                        "share_lt32": sum(n for b, n in hist.items() if b < 32) / steps,
                        "share_lt8": sum(n for b, n in hist.items() if b < 8) / steps}
    row["samples"] = sample_verdict(samples, wall, cpu_only(name))
    return row


def sample_verdict(samples, wall, cpu_only_run):
    """The load-sample statistics and verdicts of the module docstring for one
    run of `wall` seconds (also used by summarize_arena.py)."""
    foreign, gpu_hot, rss = [], [], {}
    n_flagged = streak = max_streak = 0
    for s in samples:
        hits = [(s["utc"], p["comm"], p["cpu_pct"]) for p in s["top"]
                if not p["in_run"] and p["pid"] != s["sampler_pid"] and p["cpu_pct"] > FOREIGN_CPU]
        foreign += hits
        streak = streak + 1 if hits else 0
        n_flagged += bool(hits)
        max_streak = max(max_streak, streak)
        if cpu_only_run and (s["gpu_util_pct"] or 0) > GPU_IDLE_MAX:
            gpu_hot.append((s["utc"], s["gpu_util_pct"]))
        for p in s["run"]:
            rss[p["pid"]] = max(rss.get(p["pid"], 0), p["rss_mb"])
    gpu = [s["gpu_util_pct"] for s in samples if s["gpu_util_pct"] is not None]
    loads = [s["load_avg"][0] for s in samples]
    missing_gpu = len(samples) - len(gpu)
    coverage = len(samples) / (wall / INTERVAL_S)
    flagged_share = n_flagged / len(samples) if samples else 0.0
    return {"n": len(samples), "foreign_cpu_gt100": foreign, "gpu_gt20_cpu_run": gpu_hot,
            "flagged_share": flagged_share, "max_consecutive_flagged": max_streak,
            "contaminated": bool(flagged_share > FLAGGED_SHARE_MAX
                                 or max_streak >= CONSECUTIVE_MAX or gpu_hot),
            "missing_gpu": missing_gpu, "coverage": coverage,
            "unmonitored": bool(missing_gpu or coverage < COVERAGE_MIN),
            "gpu_util_mean": sum(gpu) / len(gpu) if gpu else None,
            "gpu_util_max": max(gpu) if gpu else None,
            "load1_min_max": [min(loads), max(loads)] if loads else None,
            "run_procs_max": max((len(s["run"]) for s in samples), default=0),
            "sampler_max_rss_mb": sorted(rss.values(), reverse=True)}


def main(res, *names):
    rows = [summarize(n, *load(res, n)) for n in names]
    print("| run | positions | wall s | pos/s | mean plies | draw rate | capped | "
          "peak rss MB (meta) | sampler max rss MB (top 3) | mean batch | b<32 | b<8 | "
          "GPU util mean/max | load1 | sample coverage | flagged share | max consecutive | "
          "contaminated |")
    print("|" + "---|" * 18)
    for r in rows:
        b, s = r.get("batch"), r["samples"]
        bt = (f"{b['mean']:.1f} | {b['share_lt32']:.1%} | {b['share_lt8']:.1%}" if b else "- | - | -")
        print(f"| {r['name']} | {r['positions']} | {r['wall_s']} | {r['pos_per_s']:.1f} | "
              f"{r['mean_plies']} | {r['draw_rate']:.3f} | {r['capped']} | {r['peak_rss_mb']} | "
              f"{', '.join(f'{v:.0f}' for v in s['sampler_max_rss_mb'][:3])} | {bt} | "
              f"{s['gpu_util_mean'] if s['gpu_util_mean'] is None else round(s['gpu_util_mean'])}/"
              f"{s['gpu_util_max']} | {'-' if s['load1_min_max'] is None else '%.1f-%.1f' % tuple(s['load1_min_max'])} | "
              f"{s['coverage']:.0%}{' UNMONITORED' if s['unmonitored'] else ''} | "
              f"{s['flagged_share']:.1%} | {s['max_consecutive_flagged']} | "
              f"{'YES' if s['contaminated'] else 'no'} |")
    for r in rows:
        s = r["samples"]
        if s["foreign_cpu_gt100"] or s["gpu_gt20_cpu_run"]:
            names = {}
            for _, comm, _ in s["foreign_cpu_gt100"]:
                names[comm] = names.get(comm, 0) + 1
            top = ", ".join(f"{c} x{k}" for c, k in sorted(names.items(), key=lambda kv: -kv[1])[:5])
            print(f"\n{r['name']} {'contamination' if s['contaminated'] else 'flags (within tolerance)'}: "
                  f"{s['flagged_share']:.1%} of {s['n']} samples with a foreign process > 100% CPU "
                  f"(max {s['max_consecutive_flagged']} in a row; top: {top or '-'}); "
                  f"GPU > 20% in a CPU run {s['gpu_gt20_cpu_run'][:10]}")
        if s["unmonitored"]:
            print(f"\n{r['name']} unmonitored: {s['missing_gpu']} samples without a GPU reading; "
                  f"coverage {s['coverage']:.0%} of wall / {INTERVAL_S} s")
    sets = {}
    for r in rows:
        parts = r["name"].split("_")
        if len(parts) == 3 and parts[0].startswith("set") and parts[2] in ("BASE", "GPU", "NEWCPU"):
            sets.setdefault(parts[0], {}).setdefault(parts[2], []).append(r)
    for set_name, arms in sorted(sets.items()):
        stat = {a: sum(r["positions"] for r in rs) / sum(r["wall_s"] for r in rs)
                for a, rs in arms.items()}
        runs = [r for rs in arms.values() for r in rs]
        flags = [w for w in ("contaminated", "unmonitored") if any(r["samples"][w] for r in runs)]
        print(f"\n{set_name}: " + ", ".join(f"{a} {v:.1f} pos/s ({len(arms[a])} runs)"
                                           for a, v in sorted(stat.items())))
        n_base, n_gpu = len(arms.get("BASE", [])), len(arms.get("GPU", []))
        if n_base >= 2 and n_gpu >= 2:
            ratio = stat["GPU"] / stat["BASE"]
            gpu = [r["pos_per_s"] for r in arms["GPU"]]
            spread = (max(gpu) - min(gpu)) / min(gpu)
            if flags:
                verdict = f"INCONCLUSIVE ({' and '.join(flags)})"
            elif spread > GPU_SPREAD_MAX:
                verdict = "SUSPECT (GPU runs > 20% apart; run another set)"
            else:
                verdict = "PASS" if ratio >= RATIO_GATE else "FAIL"
            print(f"{set_name}: GPU / BASE = {ratio:.3f}, "
                  f"{'at or above' if ratio >= RATIO_GATE else 'below'} the {RATIO_GATE} threshold; "
                  f"GPU runs {spread:.1%} apart; gate verdict: {verdict}")
        else:
            print(f"{set_name}: incomplete ({n_base} BASE, {n_gpu} GPU runs; need 2 each): no verdict")
        if "NEWCPU" in stat and "BASE" in stat:
            r_new = stat["NEWCPU"] / stat["BASE"]
            note = "below 0.9 -> profile the sequential path" if r_new < 0.9 else "no regression"
            print(f"{set_name}: NEWCPU / BASE = {r_new:.3f} ({note})")
    for arm in ("BASE", "GPU"):
        t = [r["wall_s"] for arms in sets.values() for r in arms.get(arm, [])]
        if len(sets) > 1 and t:
            print(f"all sets: {arm} wall {min(t)}-{max(t)} s ({(max(t) - min(t)) / min(t):.2%} spread)")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
