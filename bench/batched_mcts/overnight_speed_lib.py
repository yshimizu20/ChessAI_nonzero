"""Checks and decisions of tasks/todo_overnight_speed.md §5 (Rev 2.1) for the
overnight speed queue (run_overnight_speed.sh, §6).

Every check raises AssertionError with the offending numbers and prints one
line on success. `--test` runs a self-test per check: it passes on clean
input and raises on dirty input. numpy only (the chess env has no scipy); the
sampler rule is summarize_6d.sample_verdict's, imported, not copied.

Usage (any directory; the evidence paths are arguments):
  python overnight_speed_lib.py --test
  python overnight_speed_lib.py manifest <out.json> <arena seed> key=value ...
  python overnight_speed_lib.py orders <manifest.json>      # "cpu,cand cand,cpu ..." (8 blocks)
  python overnight_speed_lib.py freeze <micro_mps.json>     # "F_sp F_ar": a variant or none
  python overnight_speed_lib.py sp-slots <F_sp|none> <no_pipeline 0|1>   # the sp runs, in order
  python overnight_speed_lib.py validate-micro <out.json> <kind> <source_rev> <model sha prefix>
  python overnight_speed_lib.py validate-cell <res> <name> <source_rev> <model sha prefix> -- <selfplay flags>
  python overnight_speed_lib.py validate-arena <res> <name> <games> <source_rev> <sha A> <sha B> -- <match.py flags>
  python overnight_speed_lib.py clean <6d|arena> <res> <name>   # exit 0 clean, 1 not clean
  python overnight_speed_lib.py prod <res> <tag>            # "NET PIPE" (PROD rule; fallback "off off")
  python overnight_speed_lib.py decide <res> <tag>          # writes <res>/decisions_<tag>.json
Any crash (a missing file, a bad JSON) exits 4, so a caller can tell it from a verdict.

Run names (the queue writes them; decide reads them):
  self-play cell  <item>_<arm>_<i>_<tag>   item sp / vl / py; <i> numbers an arm's runs in
                  queue order (E0_1 ... E0_2); its one rerun is <item>_<arm>_<i>r_<tag>
  arena arm       ar_b<k>_<cpu|cand>_<tag>, k 1-6 the blocks, 7-8 the spares
  micro           micro_mps_<tag>.json, micro_bundle_pre_<tag>.json, micro_bundle_tip_<tag>.json

Definitions, stated once:
- clean: arm_verdict says neither contaminated nor unmonitored. Contaminated:
  a foreign process > 100 %CPU in > 10% of samples or in 12 consecutive
  samples (summarize_6d.sample_verdict, unchanged); a CPU-only arena arm also
  when GPU > 20% in >= 3 consecutive samples after its first 60 s (the
  reading lingers after an MPS run: 31-46% at a CPU arm's start in the dry
  run; summarize_6d's own rule, any sample > 20%, is not used here).
  Unmonitored is not clean (as summarize_6d / summarize_arena treat it).
- a run slot resolves to its first run if clean, else to its rerun if one
  exists (clean or not), else to the unclean first run (-> INCONCLUSIVE).
- arm pos/s = sum positions / sum wall_seconds over the arm's resolved runs;
  ratio = cand arm / base arm (G3: >= 1.05).
- positions per game = sum positions / sum games_kept (arena: avg_plies);
  within 5% of the base arm (vl block: report only).
- arena speed per block = base s/game / cand s/game (summary seconds / games;
  > 1 = the candidate is faster); the sign-flip test runs on its logarithm.
Verdicts: PASS, FAIL, INCONCLUSIVE (not clean after its rerun, or fewer than 6
clean arena blocks), INVALID (a run did not finish, positions per game more
than 5% apart, or a run's flags are not the configuration the gate names),
INCOMPLETE (a planned run's evidence is missing: failed and quarantined, or
never run), SKIPPED (not planned: the item is not in ITEMS, or a §6 fallback),
NOT PASSED (D4 only: a bundle G2 did not pass; the py ratio is still reported).
decide always writes decisions_<tag>.json: an evidence file it cannot read (cut
off mid-write, malformed) makes the gates that read it INCONCLUSIVE, with the
reason, and no other gate: each gate reads its own evidence. An unreadable
micro_mps leaves F_sp and F_ar unknown, so D1, D3 and D2 are INCONCLUSIVE too;
an unreadable manifest makes every gate INCONCLUSIVE (PROD falls back to E0).
"""
import contextlib
import datetime
import itertools
import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_6d import GPU_IDLE_MAX, INTERVAL_S, sample_verdict  # noqa: E402
import summarize_arena  # noqa: E402

MIN_FREEZE_SPEEDUP = 1.10   # G2 item 1: best variant per call vs eager
FREEZE_PROCS = 8            # G2 is read at B x 8 processes
SP_BATCH, AR_BATCH = 64, 16  # F_sp at B 64, F_ar at B 16
MIN_POS_RATIO = 1.05        # every G3 pos/s gate (D1, D3, D4, D5 per arm)
PPG_TOL = 0.05              # positions per game within 5% of the base arm
ALPHA = 0.05                # D2 (a): one-sided paired sign-flip test
MIN_SAME_SHARE = 0.95       # D2 (b): share of games with the CPU run's move list
MIN_BUNDLE_RATIO = 1.3      # bundle G2: each item >= 1.3x cheaper per call
MIN_SELECT_RATIO = 1.0      # bundle G2: C7b's select not slower
AR_BLOCKS, AR_SPARES = 6, 2
GPU_SETTLE_S = 60           # a CPU arm's GPU rule skips its first 60 s (12 samples at 5 s)
GPU_HOT_RUN = 3             # ... then needs GPU > 20% in >= 3 consecutive samples
FREEZE_VARIANTS = ("on", "on_cl")  # micro_mps "eager" is --mps-freeze off

SP_LAYOUTS = {
    "full": ("E0", "F0", "E2", "F2", "F2", "E2", "F0", "E0"),
    "no_freeze": ("E0", "E2", "E2", "E0"),     # F_sp failed G2
    "no_pipeline": ("E0", "F0", "F0", "E0"),   # item 2 out
}
VL_ARMS = ("K1", "V4", "V46", "V46", "V4", "K1")
PY_ARMS = ("PRE", "TIP", "TIP", "PRE")


# ---------------------------------------------------------------- the checks
def check_freeze_g2(micro, batch, procs=FREEZE_PROCS, min_speedup=MIN_FREEZE_SPEEDUP):
    """Item 1 G2 at B `batch` x `procs`: the best frozen variant per call vs
    eager. -> (variant, {variant: speedup}); AssertionError below min_speedup."""
    assert micro.get("procs") == procs, f"micro_mps ran {micro.get('procs')} processes, G2 needs {procs}"
    s = micro["summary"][str(batch)]
    eager = s["eager"]["us_per_call"]
    speed = {v: eager / s[v]["us_per_call"] for v in FREEZE_VARIANTS if v in s}
    assert speed, f"B {batch}: no frozen variant measured ({sorted(s)})"
    best = max(speed, key=lambda v: (speed[v], -FREEZE_VARIANTS.index(v)))  # tie -> "on"
    nums = ", ".join(f"{v} {speed[v]:.3f}x" for v in speed)
    assert speed[best] >= min_speedup, (f"B {batch} x {procs}: best frozen variant {best} "
                                        f"{speed[best]:.3f}x < {min_speedup}x (eager "
                                        f"{eager:.1f} us/call; {nums})")
    print(f"freeze G2 B {batch} x {procs}: {best} {speed[best]:.3f}x >= {min_speedup}x "
          f"(eager {eager:.1f} us/call; {nums})")
    return best, speed


def arm_verdict(samples, wall, cpu_only):
    """summarize_6d.sample_verdict with the CPU-only GPU rule replaced (see
    "clean" above); the foreign-CPU rule, coverage and unmonitored as there."""
    v = sample_verdict(samples, wall, False)
    if not cpu_only:
        return v
    skip = int(GPU_SETTLE_S / INTERVAL_S)
    run, longest = [], []
    for s in samples[skip:]:
        run = run + [(s["utc"], s["gpu_util_pct"])] if (s["gpu_util_pct"] or 0) > GPU_IDLE_MAX else []
        longest = run if len(run) > len(longest) else longest
    hot = longest if len(longest) >= GPU_HOT_RUN else []
    return dict(v, gpu_gt20_cpu_run=hot, gpu_hot_max_run=len(longest),
                gpu_gt20_settle=[(s["utc"], s["gpu_util_pct"]) for s in samples[:skip]
                                 if (s["gpu_util_pct"] or 0) > GPU_IDLE_MAX],
                contaminated=bool(v["contaminated"] or hot))


def verdict_text(v):
    """A sampler verdict in one line: the foreign-CPU, GPU and coverage numbers."""
    def num(x, fmt):
        return "-" if x is None else format(x, fmt)
    return (f"contaminated {v['contaminated']}, unmonitored {v['unmonitored']}; foreign CPU: "
            f"flagged {v['flagged_share']:.1%}, max {v['max_consecutive_flagged']} in a row; "
            f"GPU: mean {num(v.get('gpu_util_mean'), '.0f')}%, max {num(v.get('gpu_util_max'), '.0f')}%"
            + (f", > {GPU_IDLE_MAX}% streak after {GPU_SETTLE_S} s {v['gpu_hot_max_run']} "
               f"(CPU arm, contaminated at {GPU_HOT_RUN})" if "gpu_hot_max_run" in v else "")
            + f", missing GPU {v.get('missing_gpu', '-')}; coverage {v['coverage']:.0%}")


def check_clean(runs):
    """runs: [(name, sample_verdict dict)]. AssertionError naming every run
    that is contaminated or unmonitored."""
    bad = [f"{n} ({verdict_text(v)})" for n, v in runs if v["contaminated"] or v["unmonitored"]]
    assert not bad, "not clean: " + "; ".join(bad)
    print(f"clean: {len(runs)} runs ({', '.join(n for n, _ in runs)})")


def check_cell_finished(name, meta):
    """A self-play cell ran every job and every game (kept + capped = --games)."""
    games = int(meta["args"]["games"])
    played = meta.get("games_kept", 0) + meta.get("capped", 0)
    assert meta.get("jobs_skipped") == 0 and "finished_utc" in meta and played == games, (
        f"{name}: jobs_skipped {meta.get('jobs_skipped')}, finished "
        f"{'finished_utc' in meta}, games kept + capped {played} != --games {games}")
    print(f"finished: {name}: {played} games ({meta.get('games_kept', 0)} kept, "
          f"{meta.get('capped', 0)} capped at max plies), {meta['positions']} positions")


def check_arena_finished(name, summary, results, games):
    """An arena ran all `games`, one result row per game index (a game cut at
    max plies is unfinished, not missing: reported, not refused)."""
    idx = sorted(r[0] for r in results)
    assert summary["games"] == games and idx == list(range(games)), (
        f"{name}: summary games {summary['games']}, results rows {len(results)} "
        f"(indices {idx[:3]}...{idx[-3:]}), want {games}, one per index")
    print(f"finished: {name}: {games} games ({summary.get('unfinished', '-')} unfinished at "
          f"max plies)")


def check_ppg(base_ppg, cand_ppg, label="", tol=PPG_TOL):
    """Positions per game of the candidate within `tol` of the base arm."""
    d = cand_ppg / base_ppg - 1  # reported only: the test has no subtraction (exact edges)
    assert (1 - tol) * base_ppg <= cand_ppg <= (1 + tol) * base_ppg, (
        f"{label}: positions per game {cand_ppg:.2f} vs base "
        f"{base_ppg:.2f}: {d:+.1%} outside +/-{tol:.0%}")
    print(f"positions per game {label}: {cand_ppg:.2f} vs {base_ppg:.2f} ({d:+.1%}, "
          f"within {tol:.0%})")
    return d


def arm_pos_per_s(metas):
    return sum(m["positions"] for m in metas) / sum(m["wall_seconds"] for m in metas)


def arm_ppg(metas):
    return sum(m["positions"] for m in metas) / sum(m["games_kept"] for m in metas)


def check_pos_ratio(base_metas, cand_metas, label="", min_ratio=MIN_POS_RATIO):
    """G3: cand arm pos/s / base arm pos/s >= min_ratio. -> (ratio, base, cand)."""
    b, c = arm_pos_per_s(base_metas), arm_pos_per_s(cand_metas)
    r = c / b
    assert r >= min_ratio, (f"{label}: pos/s {c:.2f} / {b:.2f} = {r:.4f} < {min_ratio} "
                            f"({len(cand_metas)} + {len(base_metas)} runs)")
    print(f"pos/s {label}: {c:.2f} / {b:.2f} = {r:.4f} >= {min_ratio}")
    return r, b, c


def paired_signflip_test(base, cand):
    """One-sided paired sign-flip (randomization) test that `cand` is faster.

    base, cand: per-block wall seconds (lower = faster), block i of one equal
    to block i of the other. d_i = log(base_i / cand_i); under H0 the two runs
    of a block are exchangeable (their order was drawn at random), so each d_i
    is as likely to carry either sign. T = sum d_i; over all 2^n sign
    labelings s, p = #{sum s_i |d_i| >= T} / 2^n (6 blocks: 64 labelings,
    exactly the randomization used). -> (p, geometric-mean ratio base/cand,
    min ratio, max ratio)."""
    base, cand = np.asarray(base, dtype=np.float64), np.asarray(cand, dtype=np.float64)
    assert base.ndim == 1 and base.shape == cand.shape and len(base) >= 1, (base, cand)
    assert (base > 0).all() and (cand > 0).all(), (base, cand)
    d = np.log(base / cand)
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
    t = signs @ np.abs(d)
    p = np.count_nonzero(t >= d.sum() - 1e-12) / len(t)
    r = base / cand
    return float(p), float(np.exp(d.mean())), float(r.min()), float(r.max())


def check_signflip(base, cand, alpha=ALPHA):
    """D2 (a): p < alpha. -> (p, gm, min, max)."""
    p, gm, lo, hi = paired_signflip_test(base, cand)
    assert p < alpha, (f"sign-flip p {p:.4f} >= {alpha} ({len(base)} blocks; ratio gm "
                       f"{gm:.3f}, min {lo:.3f}, max {hi:.3f})")
    print(f"sign-flip: p {p:.4f} < {alpha} ({len(base)} blocks; ratio gm {gm:.3f}, "
          f"min {lo:.3f}, max {hi:.3f})")
    return p, gm, lo, hi


def check_same_moves(cpu_rows, cand_rows, label="", min_share=MIN_SAME_SHARE):
    """D2 (b): share of games, paired by game index, whose UCI move list
    (results.json column 5) equals the CPU run's. -> (share, differing game
    indices); AssertionError, listing them, below min_share."""
    a = {r[0]: r[5] for r in cpu_rows}
    b = {r[0]: r[5] for r in cand_rows}
    assert set(a) == set(b), f"{label}: game indices differ: {sorted(set(a) ^ set(b))[:10]}"
    diff = sorted(g for g in a if a[g] != b[g])
    share = (len(a) - len(diff)) / len(a)
    assert share >= min_share, (f"{label}: {len(diff)} of {len(a)} games differ "
                                f"({share:.1%} same < {min_share:.0%}): games {diff}")
    print(f"same moves {label}: {share:.1%} of {len(a)} games (>= {min_share:.0%}); "
          f"differing {diff or '-'}")
    return share, diff


def _bundle_ratio(pre, tip, part, key):
    a, b = pre[part].get(key), tip[part].get(key)
    assert a is not None and b is not None, (f"{part}.{key}: PRE {a}, TIP {b} "
                                             f"(absent: {tip[part].get('error') or pre[part].get('error')})")
    return a / b


def check_c9_g2(pre, tip, min_ratio=MIN_BUNDLE_RATIO):
    """C9: encode per board, PRE stacked createStateObj / TIP createStateBatch."""
    assert tip["c9"].get("create_state_batch") == "present", \
        f"C9: createStateBatch {tip['c9'].get('create_state_batch')} in TIP"
    r = pre["c9"]["encode_stack_us_per_board"] / tip["c9"]["encode_batch_us_per_board"]
    assert r >= min_ratio, (f"C9 encode per board: PRE {pre['c9']['encode_stack_us_per_board']:.2f}"
                            f" / TIP {tip['c9']['encode_batch_us_per_board']:.2f} us = {r:.3f}x "
                            f"< {min_ratio}x")
    print(f"C9 G2: encode {r:.3f}x cheaper per board (>= {min_ratio}x)")
    return r


def check_c7b_g2(pre, tip, min_ratio=MIN_BUNDLE_RATIO, min_select=MIN_SELECT_RATIO):
    """C7b: expand per node >= min_ratio cheaper; select per node not slower."""
    e = _bundle_ratio(pre, tip, "c7b", "expand_us_per_node")
    s = _bundle_ratio(pre, tip, "c7b", "select_us_per_node")
    assert e >= min_ratio and s >= min_select, (f"C7b: expand {e:.3f}x (>= {min_ratio}x), "
                                                f"select {s:.3f}x (>= {min_select}x)")
    print(f"C7b G2: expand {e:.3f}x cheaper per node (>= {min_ratio}x), select {s:.3f}x "
          f"(>= {min_select}x)")
    return e, s


def check_c8_g2(pre, tip, min_ratio=MIN_BUNDLE_RATIO):
    """C8: priors per board at B 64 (collect_policy_value_batch on host outputs):
    the prior math alone (legal indices memoized) when both trees' collect
    reached the memo, else the whole collect. -> ratio."""
    memo = all(x["c8"].get("legal_memo_hits_per_board") == 1.0 for x in (pre, tip))
    key = "priors_us_per_board" if memo else "collect_us_per_board"
    r = _bundle_ratio(pre, tip, "c8", key)
    assert r >= min_ratio, f"C8 {key} at B 64: {r:.3f}x < {min_ratio}x"
    print(f"C8 G2: {key} {r:.3f}x cheaper at B 64 (>= {min_ratio}x)")
    return r


def check_flags(name, args, expect):
    """A run's recorded options (meta / summary "args") equal `expect`
    ({key: value}, compared as strings: argparse types differ by flag)."""
    bad = {k: (args.get(k), v) for k, v in expect.items() if str(args.get(k)) != str(v)}
    assert not bad, f"{name}: options (have, want): {bad}"
    print(f"flags: {name}: {', '.join(f'{k}={v}' for k, v in expect.items())}")


def prod_rule(d1, d3, f_sp):
    """§6 PROD = (net, pipeline): F_sp if D1 passed else eager (off); pipeline
    on if D3 passed else off. Anything undecided falls back to E0."""
    return (f_sp if d1 == "PASS" and f_sp else "off"), ("on" if d3 == "PASS" else "off")


def draw_arena_orders(seed, blocks=AR_BLOCKS, spares=AR_SPARES):
    """The arena block orders, drawn before the launch: each block is
    (cpu, cand) or (cand, cpu), one fair coin per block (random.Random(seed))."""
    rng = random.Random(seed)
    orders = [["cpu", "cand"] if rng.random() < 0.5 else ["cand", "cpu"]
              for _ in range(blocks + spares)]
    return {"seed": seed, "blocks": orders[:blocks], "spares": orders[blocks:]}


# ---------------------------------------------------------------- evidence
def cell_name(item, slot, tag, rerun=False):
    return f"{item}_{slot}{'r' if rerun else ''}_{tag}"


def slots(arms):
    """('E0', 'F0', 'E0') -> ['E0_1', 'F0_1', 'E0_2']: each arm's runs numbered in order."""
    seen, out = {}, []
    for a in arms:
        seen[a] = seen.get(a, 0) + 1
        out.append(f"{a}_{seen[a]}")
    return out


def sp_layout(f_sp, no_pipeline):
    """§6 sp arms: None = skipped (F_sp failed G2 and item 2 is out)."""
    if not f_sp and no_pipeline:
        return None
    return "no_freeze" if not f_sp else "no_pipeline" if no_pipeline else "full"


def load_cell(res, name):
    meta_p = os.path.join(res, f"6d_{name}.meta.json")
    if not os.path.exists(meta_p):
        return None
    samples_p = os.path.join(res, f"6d_{name}.samples.jsonl")
    meta = json.load(open(meta_p))
    samples = ([json.loads(x) for x in open(samples_p) if x.strip()]
               if os.path.exists(samples_p) else [])
    v = arm_verdict(samples, meta["wall_seconds"], False)  # every queue cell runs on MPS
    return {"name": name, "meta": meta, "verdict": v,
            "clean": not (v["contaminated"] or v["unmonitored"]),
            "files": [os.path.basename(meta_p), os.path.basename(samples_p)]}


def resolve_cell(res, item, slot, tag):
    first = load_cell(res, cell_name(item, slot, tag))
    if first is None or first["clean"]:
        return first
    rerun = load_cell(res, cell_name(item, slot, tag, rerun=True))
    return rerun or first


def load_arena(res, name):
    if not os.path.exists(os.path.join(res, f"arena_{name}.summary.json")):
        return None
    row = summarize_arena.row(res, name)
    summary, samples, _ = summarize_arena.load(res, name)
    v = row["verdict"] = arm_verdict(samples, summary["seconds"], summary["args"]["device"] == "cpu")
    results = json.load(open(os.path.join(res, f"arena_{name}.results.json")))
    return {"name": name, "row": row, "summary": summary, "results": results, "verdict": v,
            "clean": not (v["contaminated"] or v["unmonitored"]),
            "files": [f"arena_{name}.{x}" for x in ("summary.json", "results.json",
                                                    "samples.jsonl", "log")]}


def _gate(gate, verdict, line, evidence=(), **numbers):
    g = {"gate": gate, "verdict": verdict, "line": f"{gate} {verdict}: {line}",
         "evidence": sorted(set(evidence)), "numbers": numbers}
    print(g["line"], flush=True)
    return g


class _Stop(Exception):
    """A gate stage failed: (verdict, message)."""


def _stage(verdict, fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except AssertionError as e:
        raise _Stop(verdict, str(e)) from None


def compare_cells(res, tag, gate, item, arms, base, cand, ppg_gate=True, expect=None):
    """G3 of one (base, cand) pair of self-play arms of `item` laid out as `arms`."""
    want = [s for s in slots(arms) if s.rsplit("_", 1)[0] in (base, cand)]
    runs = {s: resolve_cell(res, item, s, tag) for s in want}
    ev = [f for r in runs.values() if r for f in r["files"]]
    label = f"{cand}/{base}"
    try:
        missing = [cell_name(item, s, tag) for s, r in runs.items() if r is None]
        if missing:
            raise _Stop("INCOMPLETE", f"missing {missing}")
        _stage("INCONCLUSIVE", check_clean, [(r["name"], r["verdict"]) for r in runs.values()])
        for r in runs.values():
            _stage("INVALID", check_cell_finished, r["name"], r["meta"])
            if expect:
                arm = next(s for s in want if runs[s] is r).rsplit("_", 1)[0]
                _stage("INVALID", check_flags, r["name"], r["meta"]["args"], expect(arm))
        b = [r["meta"] for s, r in runs.items() if s.startswith(base + "_")]
        c = [r["meta"] for s, r in runs.items() if s.startswith(cand + "_")]
        ppg = arm_ppg(c) / arm_ppg(b) - 1
        if ppg_gate:
            _stage("INVALID", check_ppg, arm_ppg(b), arm_ppg(c), label)
        try:
            ratio, pb, pc = check_pos_ratio(b, c, label)
            verdict = "PASS"
        except AssertionError:
            pb, pc = arm_pos_per_s(b), arm_pos_per_s(c)
            ratio, verdict = pc / pb, "FAIL"
        nums = {"ratio": round(ratio, 4), "base_pos_s": round(pb, 2), "cand_pos_s": round(pc, 2),
                "ppg_diff": round(ppg, 4), "threshold": MIN_POS_RATIO,
                "runs": {s: r["name"] for s, r in runs.items()}}
        coll = [r["meta"].get("vl_collisions") for s, r in runs.items() if s.startswith(cand + "_")]
        if any(x is not None for x in coll):
            nums["cand_vl_collisions"] = coll
        return _gate(gate, verdict, f"{label} pos/s {pc:.2f} / {pb:.2f} = {ratio:.4f} "
                     f"({'>=' if verdict == 'PASS' else '<'} {MIN_POS_RATIO}); positions per "
                     f"game {ppg:+.1%}{'' if ppg_gate else ' (report only)'}", ev, **nums)
    except _Stop as s:
        return _gate(gate, s.args[0], f"{label}: {s.args[1]}", ev)


def freeze_from_micro(path):
    """-> (F_sp, F_ar, [gate dicts]); a variant name or None each. A file that
    cannot be read raises (both gates read it); a malformed batch makes its gate
    alone INCONCLUSIVE."""
    if not os.path.exists(path):
        return None, None, [_gate(g, "INCOMPLETE", f"missing {os.path.basename(path)}")
                            for g in ("G2_F_sp", "G2_F_ar")]
    micro = json.load(open(path))
    out, gates = [], []
    for gate, b in (("G2_F_sp", SP_BATCH), ("G2_F_ar", AR_BATCH)):
        try:
            s = micro["summary"].get(str(b), {})
            speed = {v: s["eager"]["us_per_call"] / s[v]["us_per_call"]
                     for v in FREEZE_VARIANTS if v in s and "eager" in s}
        except Exception as e:  # noqa: BLE001
            out.append(None)
            gates += _unreadable([gate], e)
            continue
        try:
            best, speed = check_freeze_g2(micro, b)
            out.append(best)
            gates.append(_gate(gate, "PASS", f"{best} at B {b} x {FREEZE_PROCS}: "
                               f"{speed[best]:.3f}x >= {MIN_FREEZE_SPEEDUP}x",
                               [os.path.basename(path)], variant=best, speedups=speed))
        except (AssertionError, KeyError) as e:
            out.append(None)
            gates.append(_gate(gate, "FAIL", f"B {b}: {e}", [os.path.basename(path)],
                               variant=None, speedups=speed))
    return out[0], out[1], gates


def decide_sp(res, tag, man):
    """-> (F_sp, F_ar, gates [G2s, D1, D3, PROD], (net, pipeline)). D1 and D3 each
    read their own cells; F_sp and F_ar are UNKNOWN if micro_mps cannot be read."""
    try:
        f_sp, f_ar, gates = freeze_from_micro(os.path.join(res, f"micro_mps_{tag}.json"))
    except Exception as e:  # noqa: BLE001
        f_sp = f_ar = UNKNOWN
        gates = _unreadable(("G2_F_sp", "G2_F_ar"), e)
    no_pipe = str(man.get("no_pipeline", "0")) == "1"
    layout = None if f_sp == UNKNOWN else sp_layout(f_sp, no_pipe)
    if "sp" not in man.get("items", "").split():
        d1 = _gate("D1", "SKIPPED", "sp not in ITEMS")
        d3 = _gate("D3", "SKIPPED", "sp not in ITEMS")
    elif f_sp == UNKNOWN:
        d1 = _gate("D1", "INCONCLUSIVE", "F_sp unknown: micro_mps unreadable")
        d3 = _gate("D3", "INCONCLUSIVE", "F_sp unknown: micro_mps unreadable")
    elif layout is None:
        d1 = _gate("D1", "SKIPPED", "F_sp failed G2 and item 2 is out: sp skipped")
        d3 = _gate("D3", "SKIPPED", "F_sp failed G2 and item 2 is out: sp skipped")
    else:
        arms = SP_LAYOUTS[layout]
        flags = {"E0": {"mps_freeze": "off", "pipeline": "off"},
                 "F0": {"mps_freeze": f_sp, "pipeline": "off"},
                 "E2": {"mps_freeze": "off", "pipeline": "on"},
                 "F2": {"mps_freeze": f_sp, "pipeline": "on"}}
        if layout == "no_freeze":
            d1 = _gate("D1", "SKIPPED", "F_sp failed G2: no frozen arm (sp = E0 E2 E2 E0)")
        else:
            d1 = _isolated("D1", compare_cells, res, tag, "D1", "sp", arms, "E0", "F0",
                           expect=flags.get)
        if layout == "no_pipeline":
            d3 = _gate("D3", "SKIPPED", "item 2 out: no pipeline arm (sp = E0 F0 F0 E0)")
        else:
            net = "F" if d1["verdict"] == "PASS" else "E"
            d3 = _isolated("D3", compare_cells, res, tag, "D3", "sp", arms, f"{net}0", f"{net}2",
                           expect=flags.get)
    net, pipe = prod_rule(d1["verdict"], d3["verdict"], f_sp)
    prod = _gate("PROD", "SET", f"--mps-freeze {net} --pipeline {pipe} (D1 {d1['verdict']}, "
                 f"D3 {d3['verdict']}; fallback E0)", net=net, pipeline=pipe)
    return f_sp, f_ar, gates + [d1, d3, prod], (net, pipe)


def decide_bundle(res, tag):
    paths = {k: os.path.join(res, f"micro_bundle_{k}_{tag}.json") for k in ("pre", "tip")}
    ev = [os.path.basename(p) for p in paths.values()]
    if not all(os.path.exists(p) for p in paths.values()):
        return [_gate(g, "INCOMPLETE", "missing " + ", ".join(
            os.path.basename(p) for p in paths.values() if not os.path.exists(p)), ev)
            for g in ("G2_C9", "G2_C7b", "G2_C8")]
    pre, tip = (json.load(open(paths[k])) for k in ("pre", "tip"))
    out = []
    for gate, fn in (("G2_C9", check_c9_g2), ("G2_C7b", check_c7b_g2), ("G2_C8", check_c8_g2)):
        try:
            r = fn(pre, tip)
            line = (f"expand {r[0]:.3f}x, select {r[1]:.3f}x" if isinstance(r, tuple)
                    else f"{r:.3f}x cheaper per call")
            out.append(_gate(gate, "PASS", line, ev, ratio=r))
        except (AssertionError, KeyError, TypeError, ZeroDivisionError) as e:
            out.append(_gate(gate, "FAIL", f"{type(e).__name__}: {e}", ev))
        except Exception as e:  # noqa: BLE001 - this gate alone
            out += _unreadable([gate], e)
    return out


def decide_ar(res, tag, man, f_ar):
    """D2: the first 6 clean blocks (spares replace unclean ones)."""
    games = int(man["arena_games"])
    cand_freeze = f_ar or "off"
    blocks, ev, seen = [], [], []
    for k in range(1, AR_BLOCKS + AR_SPARES + 1):
        cpu, cand = (load_arena(res, f"ar_b{k}_{a}_{tag}") for a in ("cpu", "cand"))
        if cpu is None and cand is None:
            continue
        seen.append(k)
        ev += [f for r in (cpu, cand) if r for f in r["files"]]
        if cpu and cand and cpu["clean"] and cand["clean"] and len(blocks) < AR_BLOCKS:
            blocks.append((k, cpu, cand))
    try:
        if len(blocks) < AR_BLOCKS:
            raise _Stop("INCONCLUSIVE", f"{len(blocks)} clean blocks of {seen or 'none'} "
                        f"run (need {AR_BLOCKS})")
        for k, cpu, cand in blocks:
            for r in (cpu, cand):
                _stage("INVALID", check_arena_finished, r["name"], r["summary"], r["results"], games)
            _stage("INVALID", check_flags, cpu["name"], cpu["summary"]["args"],
                   {"device": "cpu", "lockstep": "off", "cpu_freeze": "on", "workers": 8})
            _stage("INVALID", check_flags, cand["name"], cand["summary"]["args"],
                   {"device": "mps", "lockstep": "on", "lockstep_games": 64,
                    "mps_freeze": cand_freeze, "workers": 8})
            _stage("INVALID", check_ppg, cpu["summary"]["avg_plies"], cand["summary"]["avg_plies"],
                   f"block {k}")
        sec = [(cpu["summary"]["seconds"] / games, cand["summary"]["seconds"] / games)
               for _, cpu, cand in blocks]
        p, gm, lo, hi = paired_signflip_test([a for a, _ in sec], [b for _, b in sec])
        same = {}
        for k, cpu, cand in blocks:
            a = {r[0]: r[5] for r in cpu["results"]}
            diff = sorted(g for g, mv in ((r[0], r[5]) for r in cand["results"]) if a.get(g) != mv)
            same[k] = {"share": 1 - len(diff) / games, "differing": diff}
        elo = {}
        for arm, i in (("cpu", 1), ("cand", 2)):
            w = sum(b[i]["summary"]["W"] for b in blocks)
            l_ = sum(b[i]["summary"]["L"] for b in blocks)
            d = sum(b[i]["summary"]["D"] for b in blocks)
            s = (w + 0.5 * d) / max(w + l_ + d, 1)
            elo[arm] = {"W": w, "L": l_, "D": d,
                        "elo": None if s in (0, 1) else round(-400 * math.log10(1 / s - 1), 1),
                        "per_block": [b[i]["summary"]["elo"] for b in blocks]}
        nums = {"p": p, "ratio_gm": round(gm, 4), "ratio_min": round(lo, 4),
                "ratio_max": round(hi, 4), "blocks": [k for k, _, _ in blocks],
                "s_per_game": [[round(a, 4), round(b, 4)] for a, b in sec],
                "same_moves": same, "elo": elo, "candidate_mps_freeze": cand_freeze,
                "reference_1_5x_met": gm >= 1.5}
        try:
            check_signflip([a for a, _ in sec], [b for _, b in sec])
            a_ok = True
        except AssertionError:
            a_ok = False
        b_bad = {k: v["differing"] for k, v in same.items() if v["share"] < MIN_SAME_SHARE}
        for k, cpu, cand in blocks:
            try:
                check_same_moves(cpu["results"], cand["results"], f"block {k}")
            except AssertionError:
                pass
        line = (f"MPS lockstep (--mps-freeze {cand_freeze}) vs sequential frozen CPU: "
                f"ratio gm {gm:.3f} (min {lo:.3f}, max {hi:.3f}; 1.5x reference "
                f"{'met' if gm >= 1.5 else 'not met'}), sign-flip p {p:.4f} "
                f"({'<' if a_ok else '>='} {ALPHA}); same moves min "
                f"{min(v['share'] for v in same.values()):.1%}")
        if b_bad:
            line += (f"; (b) below {MIN_SAME_SHARE:.0%} in blocks {sorted(b_bad)}: differing "
                     f"games {b_bad}; Elo CPU {elo['cpu']['elo']}, cand {elo['cand']['elo']}")
        return _gate("D2", "PASS" if a_ok and not b_bad else "FAIL", line, ev, **nums)
    except _Stop as s:
        return _gate("D2", s.args[0], s.args[1], ev)


GATES = ("G2_F_sp", "G2_F_ar", "D1", "D3", "PROD", "G2_C9", "G2_C7b", "G2_C8",
         "D5_V4", "D5_V46", "D5", "D4", "D2")


UNKNOWN = "unknown"  # F_sp / F_ar when micro_mps cannot be read


def _unreadable(names, e):
    """INCONCLUSIVE gates for evidence decide could not read (a file cut off
    mid-write, malformed JSON, a missing key)."""
    return [_gate(g, "INCONCLUSIVE", f"evidence unreadable: {type(e).__name__}: {e}")
            for g in names]


def _isolated(gate, fn, *a, **kw):
    """One gate from its own evidence: fn's gate, or this gate alone INCONCLUSIVE
    when its evidence cannot be read; every other gate keeps its inputs."""
    try:
        return fn(*a, **kw)
    except Exception as e:  # noqa: BLE001 - every gate says why
        return _unreadable([gate], e)[0]


def _fallback_prod(why):
    return _gate("PROD", "SET", f"--mps-freeze off --pipeline off ({why}; fallback E0)",
                 net="off", pipeline="off")


def decide_d4(res, tag, prod_flags, bundle):
    """D4 (py: TIP vs PRE under PROD); NOT PASSED whenever a bundle G2 did not
    pass, whatever the py ratio (still reported)."""
    d4 = compare_cells(res, tag, "D4", "py", PY_ARMS, "PRE", "TIP", expect=lambda arm: prod_flags)
    bad = [f"{g['gate']} {g['verdict']}" for g in bundle if g["verdict"] != "PASS"]
    if not bad:
        return d4
    return _gate("D4", "NOT PASSED", f"bundle G2 failed for {', '.join(bad)}; py: {d4['line']}",
                 d4["evidence"], py_verdict=d4["verdict"], **d4["numbers"])


def decide(res, tag):
    """Every gate of the plan -> <res>/decisions_<tag>.json, always written."""
    man_p = os.path.join(res, f"manifest_{tag}.json")
    try:
        man = json.load(open(man_p))
        items = man.get("items", "").split()
    except Exception as e:  # noqa: BLE001 - every gate says why
        out = {"tag": tag, "manifest": os.path.basename(man_p), "F_sp": None, "F_ar": None,
               "prod": {"mps_freeze": "off", "pipeline": "off"},
               "gates": [_fallback_prod("manifest unreadable") if g == "PROD" else
                         _unreadable([g], e)[0] for g in GATES]}
        return _write_decisions(res, tag, out)
    try:
        f_sp, f_ar, gates, (net, pipe) = decide_sp(res, tag, man)
    except Exception as e:  # noqa: BLE001 - a backstop: decide_sp isolates each gate
        f_sp = f_ar = UNKNOWN
        net, pipe = "off", "off"
        gates = _unreadable(("G2_F_sp", "G2_F_ar", "D1", "D3"), e) + [
            _fallback_prod("sp evidence unreadable")]
    try:
        bundle = decide_bundle(res, tag)
    except Exception as e:  # noqa: BLE001
        bundle = _unreadable(("G2_C9", "G2_C7b", "G2_C8"), e)
    gates += bundle
    prod_flags = {"mps_freeze": net, "pipeline": pipe}
    if "vl" in items:
        vl_flags = {"K1": {"vl_k": 1}, "V4": {"vl_k": 4, "vl_frac": 1.0},
                    "V46": {"vl_k": 4, "vl_frac": 0.6}}
        expect = lambda arm: dict(prod_flags, **vl_flags[arm])  # noqa: E731
        d5 = [_isolated(f"D5_{a}", compare_cells, res, tag, f"D5_{a}", "vl", VL_ARMS, "K1", a,
                        ppg_gate=False, expect=expect) for a in ("V4", "V46")]
        v = [g["verdict"] for g in d5]
        other = [x for x in v if x not in ("PASS", "FAIL")]
        overall = "PASS" if "PASS" in v else other[0] if other else "FAIL"
        gates += d5 + [_gate("D5", overall, f"V4 {v[0]}, V46 {v[1]} (useless for speed only "
                             f"if both fail; any pass feeds the next plan)")]
    else:
        gates.append(_gate("D5", "SKIPPED", "vl not in ITEMS"))
    if "py" in items:
        gates.append(_isolated("D4", decide_d4, res, tag, prod_flags, bundle))
    else:
        gates.append(_gate("D4", "SKIPPED", "py not in ITEMS"))
    if "ar" in items and f_ar == UNKNOWN:
        gates.append(_gate("D2", "INCONCLUSIVE", "F_ar unknown: micro_mps unreadable"))
    elif "ar" in items:
        gates.append(_isolated("D2", decide_ar, res, tag, man, f_ar))
    else:
        gates.append(_gate("D2", "SKIPPED", "ar not in ITEMS"))
    out = {"tag": tag, "manifest": os.path.basename(man_p),
           "F_sp": f_sp, "F_ar": f_ar, "prod": {"mps_freeze": net, "pipeline": pipe},
           "gates": gates}
    return _write_decisions(res, tag, out)


def _write_decisions(res, tag, out):
    out["written_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    path = os.path.join(res, f"decisions_{tag}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)
    print(f"decide: {len(out['gates'])} gates -> {path}")
    return 0


# ---------------------------------------------------------------- CLI helpers
def _flag_pairs(argv):
    """['--mps-freeze', 'on', '--games', '64'] -> {'mps_freeze': 'on', 'games': '64'}."""
    assert len(argv) % 2 == 0, f"flags must come in pairs: {argv}"
    out = {}
    for k, v in zip(argv[::2], argv[1::2]):
        assert k.startswith("--"), k
        out[k[2:].replace("-", "_")] = v
    return out


def validate_cell(res, name, rev, sha, flags):
    meta = json.load(open(os.path.join(res, f"6d_{name}.meta.json")))
    assert meta["source_rev"] == rev, (name, "source", meta["source_rev"], rev)
    assert meta["model_sha256"].startswith(sha), (name, "model", meta["model_sha256"])
    check_cell_finished(name, meta)
    want = _flag_pairs(flags)
    want.pop("workers", None)  # selfplay_gen does not lock --workers (ARG_KEYS_UNLOCKED)
    check_flags(name, meta["args"], want)
    coll = meta.get("vl_collisions")
    print(f"  {name}: {meta['positions']} positions, {meta['wall_seconds']} s, "
          f"{meta['positions'] / meta['wall_seconds']:.2f} pos/s"
          + ("" if coll is None else f", vl_collisions {coll}"))


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_arena(res, name, games, rev, sha_a, sha_b, flags):
    p = os.path.join(res, f"arena_{name}")
    summary = json.load(open(p + ".summary.json"))
    results = json.load(open(p + ".results.json"))
    head = open(p + ".log").readline()
    assert f": source {rev}:" in head, (name, "source", head)
    check_arena_finished(name, summary, results, int(games))
    want = _flag_pairs(flags)
    for side, sha in (("model_a", sha_a), ("model_b", sha_b)):
        path = want.pop(side, None)  # the recorded path may differ in form: compare files
        got = summary["args"][side]
        assert path is None or os.path.realpath(got) == os.path.realpath(path), (name, side, got, path)
        assert _sha256(got).startswith(sha), (name, side, "model sha", _sha256(got)[:16], sha)
    check_flags(name, summary["args"], want)
    print(f"  {name}: {summary['s_per_game']:.3f} s/game, W-L-D {summary['W']}-{summary['L']}-"
          f"{summary['D']}, Elo {summary['elo']} +/- {summary['elo_se']}")


def validate_micro(path, kind, rev, sha):
    m = json.load(open(path))
    assert m["kind"] == kind, (path, m["kind"], kind)
    assert m["source_rev"] == rev, (path, "source", m["source_rev"], rev)
    assert m["model_sha256"].startswith(sha), (path, "model", m["model_sha256"])
    print(f"  {os.path.basename(path)}: {kind}, source {rev}")


def is_clean(kind, res, name):
    r = load_cell(res, name) if kind == "6d" else load_arena(res, name)
    assert r is not None, f"no evidence for {kind} {name} in {res}"
    v = r["verdict"]
    print(f"clean {name}: {'yes' if r['clean'] else 'NO'} ({verdict_text(v)})")
    return r["clean"]


# ---------------------------------------------------------------- self-test
def _raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except AssertionError:
        return True
    raise SystemExit(f"self-test: {fn.__name__} did not raise on {str(a)[:300]}")


def _verdict(contaminated=False, unmonitored=False):
    return {"contaminated": contaminated, "unmonitored": unmonitored, "flagged_share": 0.0,
            "max_consecutive_flagged": 0, "coverage": 1.0}


def self_test():
    import io
    import tempfile
    quiet = contextlib.redirect_stdout(io.StringIO())
    with quiet:
        # freeze G2
        def micro(e, on, cl, procs=8):
            return {"procs": procs, "summary": {"64": {"eager": {"us_per_call": e},
                                                       "on": {"us_per_call": on},
                                                       "on_cl": {"us_per_call": cl}}}}
        assert check_freeze_g2(micro(1100, 1000, 900), 64)[0] == "on_cl"   # 1.222x
        assert check_freeze_g2(micro(1100, 1000, 1000), 64)[0] == "on"     # tie -> on, 1.10x
        _raises(check_freeze_g2, micro(1000, 950, 920), 64)                # 1.087x
        _raises(check_freeze_g2, micro(1100, 900, 900, procs=4), 64)       # not x 8
        # clean, finished, ppg, pos/s
        check_clean([("a", _verdict()), ("b", _verdict())])
        _raises(check_clean, [("a", _verdict()), ("b", _verdict(contaminated=True))])
        _raises(check_clean, [("a", _verdict(unmonitored=True))])
        # CPU arm GPU rule: skip the first 60 s (12 samples), then >= 3 in a row > 20%
        def samples(gpu_at, n=40, gpu=40, foreign_at=()):
            return [{"utc": str(i), "load_avg": [1, 1, 1], "sampler_pid": 1, "run": [],
                     "gpu_util_pct": gpu if i + 1 in gpu_at else 0,
                     "top": [{"pid": 9, "cpu_pct": 400.0, "comm": "x", "in_run": False}]
                     if i + 1 in foreign_at else []} for i in range(n)]
        wall = 40 * INTERVAL_S
        assert not arm_verdict(samples(range(1, 11)), wall, True)["contaminated"]  # 1-10 only
        assert arm_verdict(samples(range(20, 23)), wall, True)["contaminated"]     # 20-22
        assert arm_verdict(samples(range(13, 16)), wall, True)["contaminated"]     # first 3 counted
        assert not arm_verdict(samples(range(12, 15)), wall, True)["contaminated"]  # 12 in the skip
        assert not arm_verdict(samples((20, 21, 23, 24)), wall, True)["contaminated"]  # 2 + 2
        assert not arm_verdict(samples(range(1, 41)), wall, False)["contaminated"]  # MPS arm
        assert sample_verdict(samples(range(1, 11)), wall, True)["contaminated"]  # the old rule
        assert arm_verdict(samples((), foreign_at=range(1, 13)), wall, True)["contaminated"]
        assert not arm_verdict(samples((), foreign_at=range(1, 5)), wall, True)["contaminated"]
        # the 12-in-a-row rule alone: 12 / 200 flagged (6% < 10%) -> contaminated; 11 -> clean
        v = arm_verdict(samples((), n=200, foreign_at=range(50, 62)), 200 * INTERVAL_S, False)
        assert v["contaminated"] and v["flagged_share"] <= 0.10 and v["max_consecutive_flagged"] == 12, v
        assert not arm_verdict(samples((), n=200, foreign_at=range(50, 61)), 200 * INTERVAL_S,
                               False)["contaminated"]
        # a dirty line carries the GPU numbers (a GPU-only contamination is visible)
        try:
            check_clean([("g", arm_verdict(samples(range(20, 23)), wall, True))])
            raise SystemExit("self-test: check_clean passed a GPU-contaminated CPU arm")
        except AssertionError as e:
            assert "GPU: mean" in str(e) and "streak after 60 s 3" in str(e) and "missing GPU 0" in str(e), e
        m = {"args": {"games": 64}, "games_kept": 60, "capped": 4, "jobs_skipped": 0,
             "finished_utc": "x", "positions": 9000, "wall_seconds": 100.0}
        check_cell_finished("m", m)
        _raises(check_cell_finished, "m", dict(m, capped=3))
        _raises(check_cell_finished, "m", dict(m, games_kept=59))           # a game missing
        _raises(check_cell_finished, "m", dict(m, jobs_skipped=1))
        rows = [[g, True, "1-0", 9, "X", ["e2e4"]] for g in range(4)]
        check_arena_finished("a", {"games": 4, "unfinished": 1}, rows, 4)
        _raises(check_arena_finished, "a", {"games": 4}, rows[:3], 4)
        _raises(check_arena_finished, "a", {"games": 4}, rows[:3] + rows[2:3], 4)  # index twice
        _raises(check_arena_finished, "a", {"games": 3}, rows[:3], 4)
        check_ppg(100.0, 104.9)
        check_ppg(100.0, 105.0), check_ppg(100.0, 95.0)                    # both exact edges
        check_ppg(106.75, 1.05 * 106.75), check_ppg(106.75, 0.95 * 106.75)
        _raises(check_ppg, 100.0, 105.0000001)
        _raises(check_ppg, 100.0, 94.9999999)
        _raises(check_ppg, 100.0, 105.1)
        _raises(check_ppg, 100.0, 94.0)
        base = [dict(positions=1000, wall_seconds=10.0)] * 2
        assert abs(check_pos_ratio(base, [dict(positions=1050, wall_seconds=10.0)] * 2)[0]
                   - 1.05) < 1e-12
        _raises(check_pos_ratio, base, [dict(positions=1049, wall_seconds=10.0)] * 2)
        # sign-flip: all 6 in favour -> 1/64; mixed signs -> > 0.05
        p, gm, lo, hi = paired_signflip_test([10.0] * 6, [8, 9, 8.5, 9.5, 7, 8])
        assert p == 1 / 64 and lo == 10 / 9.5 and hi == 10 / 7, (p, lo, hi)
        assert abs(gm - math.exp(np.mean(np.log(10 / np.array([8, 9, 8.5, 9.5, 7, 8]))))) < 1e-12
        check_signflip([10.0] * 6, [8, 9, 8.5, 9.5, 7, 8])
        p_mixed = paired_signflip_test([10.0] * 6, [8, 12, 9, 11, 10.5, 9.8])[0]
        assert p_mixed > 0.05, p_mixed
        _raises(check_signflip, [10.0] * 6, [8, 12, 9, 11, 10.5, 9.8])
        _raises(check_signflip, [10.0] * 6, [11.0] * 6)                    # all against: p = 1
        assert paired_signflip_test([10.0] * 6, [11.0] * 6)[0] == 1.0
        # same moves, by game index
        cpu = [[g, True, "1-0", 3, "X", ["e2e4", "e7e5", f"g{g}"]] for g in range(100)]
        cand = [list(r) for r in reversed(cpu)]                            # order does not matter
        assert check_same_moves(cpu, cand) == (1.0, [])
        by = {r[0]: r for r in cand}
        for g in (0, 7, 50, 98, 99):
            by[g][5] = ["d2d4"]
        assert check_same_moves(cpu, cand) == (0.95, [0, 7, 50, 98, 99])   # 95% passes
        by[3][5] = ["d2d4"]
        _raises(check_same_moves, cpu, cand)                               # 94% does not
        _raises(check_same_moves, cpu, cand[1:])                           # a game missing
        # bundle G2
        pre = {"c9": {"encode_stack_us_per_board": 13.0, "create_state_batch": "absent"},
               "c7b": {"expand_us_per_node": 6.9, "select_us_per_node": 10.0},
               "c8": {"collect_us_per_board": 50.0, "priors_us_per_board": 21.6,
                      "legal_memo_hits_per_board": 1.0}}
        tip = {"c9": {"encode_stack_us_per_board": 13.0, "encode_batch_us_per_board": 10.0,
                      "create_state_batch": "present"},
               "c7b": {"expand_us_per_node": 1.4, "select_us_per_node": 10.0},
               "c8": {"collect_us_per_board": 37.0, "priors_us_per_board": 8.1,
                      "legal_memo_hits_per_board": 1.0}}
        check_c9_g2(pre, tip), check_c7b_g2(pre, tip), check_c8_g2(pre, tip)
        _raises(check_c9_g2, pre, dict(tip, c9=dict(tip["c9"], encode_batch_us_per_board=10.1)))
        _raises(check_c9_g2, pre, dict(tip, c9={"create_state_batch": "absent"}))
        _raises(check_c7b_g2, pre, dict(tip, c7b=dict(tip["c7b"], select_us_per_node=10.01)))
        _raises(check_c7b_g2, pre, dict(tip, c7b=dict(tip["c7b"], expand_us_per_node=5.4)))
        _raises(check_c7b_g2, pre, dict(tip, c7b={"error": "TypeError: _expand_with"}))
        _raises(check_c8_g2, pre, dict(tip, c8=dict(tip["c8"], priors_us_per_board=16.7)))
        assert abs(check_c8_g2(pre, dict(tip, c8={"collect_us_per_board": 38.0})) - 50 / 38) < 1e-12
        _raises(check_c8_g2, pre, dict(tip, c8={"collect_us_per_board": 38.5}))  # no memo: whole
        # flags, PROD rule, arena orders
        check_flags("x", {"mps_freeze": "on", "vl_k": 4, "vl_frac": 0.6},
                    {"mps_freeze": "on", "vl_k": "4", "vl_frac": "0.6"})
        _raises(check_flags, "x", {"mps_freeze": "off"}, {"mps_freeze": "on"})
        _raises(check_flags, "x", {}, {"vl_k": "4"})
        assert prod_rule("PASS", "PASS", "on_cl") == ("on_cl", "on")
        assert prod_rule("FAIL", "PASS", "on_cl") == ("off", "on")
        assert prod_rule("PASS", "INCONCLUSIVE", "on") == ("on", "off")
        assert prod_rule("SKIPPED", "SKIPPED", None) == ("off", "off")           # fallback E0
        o = draw_arena_orders(0)
        assert o == draw_arena_orders(0) and len(o["blocks"]) == 6 and len(o["spares"]) == 2
        assert all(sorted(b) == ["cand", "cpu"] for b in o["blocks"] + o["spares"])
        assert any(draw_arena_orders(s) != o for s in range(1, 5))
        assert slots(SP_LAYOUTS["full"]) == ["E0_1", "F0_1", "E2_1", "F2_1", "F2_2", "E2_2",
                                             "F0_2", "E0_2"]
        assert [sp_layout(f, n) for f, n in (("on", 0), (None, 0), ("on", 1), (None, 1))] == \
            ["full", "no_freeze", "no_pipeline", None]
        # the validators: provenance, every game, flags
        with tempfile.TemporaryDirectory() as res:
            _validator_cases(res)
        # decide end to end on fake evidence: D1 pass, D3 fail, PROD (F, off); D2 pass;
        # bundle G2 fails -> D4 NOT PASSED although py's ratio passes
        def decided(res):
            decide(res, "T")
            return {g["gate"]: g["verdict"] for g in json.load(open(
                os.path.join(res, "decisions_T.json")))["gates"]}
        with tempfile.TemporaryDirectory() as res:
            _fake_queue(res)
            got = decided(res)
            # a cut-off write (truncated JSON) -> only that gate INCONCLUSIVE, decisions written
            meta = os.path.join(res, "6d_py_TIP_1_T.meta.json")
            text = open(meta).read()
            open(meta, "w").write(text[:len(text) // 2])
            cut = decided(res)
            open(os.path.join(res, "manifest_T.json"), "w").write('{"items": "sp')
            no_man = json.load(open(os.path.join(res, "decisions_T.json"))) if decided(res) else None
        with tempfile.TemporaryDirectory() as res:
            _fake_queue(res, bundle_ok=True)
            ok = decided(res)

        # one gate's evidence unreadable -> that gate alone INCONCLUSIVE; every other gate
        # (line and numbers), F_sp, F_ar and PROD as in the clean run (F_ar on_cl: D2 reads it)
        def full(res):
            decide(res, "T")
            d = json.load(open(os.path.join(res, "decisions_T.json")))
            return {g["gate"]: g for g in d["gates"]}, (d["F_sp"], d["F_ar"], d["prod"])
        cut_one = {}
        with tempfile.TemporaryDirectory() as res:
            _fake_queue(res, f_ar_ok=True)
            clean = full(res)
            for gate, f in (("D3", "6d_sp_F2_2_T.meta.json"),
                            ("D2", "arena_ar_b3_cand_T.summary.json"),
                            ("micro", "micro_mps_T.json")):
                p = os.path.join(res, f)
                text = open(p).read()
                open(p, "w").write(text[:len(text) // 2])
                cut_one[gate] = full(res)
                open(p, "w").write(text)
            micro = json.load(open(os.path.join(res, "micro_mps_T.json")))
            micro["summary"]["16"]["on_cl"] = {}  # one batch malformed: G2_F_ar alone
            json.dump(micro, open(os.path.join(res, "micro_mps_T.json"), "w"))
            one_batch = freeze_from_micro(os.path.join(res, "micro_mps_T.json"))
    want = {"G2_F_sp": "PASS", "G2_F_ar": "FAIL", "D1": "PASS", "D3": "FAIL", "PROD": "SET",
            "G2_C9": "FAIL", "G2_C7b": "FAIL", "G2_C8": "FAIL",
            "D5_V4": "INCOMPLETE", "D5_V46": "INCOMPLETE", "D5": "INCOMPLETE",
            "D4": "NOT PASSED", "D2": "PASS"}
    assert got == want, {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
    assert cut == dict(want, D4="INCONCLUSIVE"), cut
    assert ok == dict(want, G2_C9="PASS", G2_C7b="PASS", G2_C8="PASS", D4="PASS"), ok
    assert [g["gate"] for g in no_man["gates"]] == list(GATES), no_man
    assert all(g["verdict"] == ("SET" if g["gate"] == "PROD" else "INCONCLUSIVE")
               for g in no_man["gates"]), no_man
    assert no_man["prod"] == {"mps_freeze": "off", "pipeline": "off"}, no_man
    gates0, picks0 = clean
    assert {g: x["verdict"] for g, x in gates0.items()} == dict(want, G2_F_ar="PASS"), gates0
    assert picks0 == ("on_cl", "on_cl", {"mps_freeze": "on_cl", "pipeline": "off"}), picks0
    for gate in ("D3", "D2"):
        gates1, picks1 = cut_one[gate]
        assert gates1[gate]["verdict"] == "INCONCLUSIVE" and "unreadable" in gates1[gate]["line"], \
            gates1[gate]
        assert picks1 == picks0, (gate, picks1)
        same = lambda g: (gates1[g]["numbers"] == gates0[g]["numbers"] if g == "PROD"  # noqa: E731
                          else gates1[g] == gates0[g])  # PROD's line quotes D1 and D3
        changed = sorted(g for g in GATES if g != gate and not same(g))
        assert not changed, (gate, {g: (gates0[g]["line"], gates1[g]["line"]) for g in changed})
    gates1, picks1 = cut_one["micro"]  # F_sp, F_ar unknown: the gates that need them too
    need_f = ("G2_F_sp", "G2_F_ar", "D1", "D3", "D2")
    assert all(gates1[g]["verdict"] == "INCONCLUSIVE" for g in need_f), gates1
    assert picks1 == (UNKNOWN, UNKNOWN, {"mps_freeze": "off", "pipeline": "off"}), picks1
    assert all(gates1[g] == gates0[g] for g in ("G2_C9", "G2_C7b", "G2_C8", "D5_V4", "D5_V46", "D5"))
    assert one_batch[:2] == ("on_cl", None), one_batch
    assert [g["verdict"] for g in one_batch[2]] == ["PASS", "INCONCLUSIVE"], one_batch
    print("overnight_speed_lib self-test: freeze G2 (1.10x edge, tie, x 8), clean (CPU arm "
          "GPU rule: first 60 s skipped, 3 in a row; 12 in a row at 6% flagged; GPU numbers in "
          "the dirty line), finished (a missing game, an index twice), positions per game (both "
          "exact 5% edges), pos/s ratio (1.05 edge), sign-flip (6 in favour p = 1/64, mixed "
          "p > 0.05, all against p = 1), same moves (95% edge, by game index), bundle G2 (1.3x "
          "edge, select not slower, absent), flags, PROD rule, arena orders, validate-cell / "
          "-arena / -micro (source, model sha, a missing game, flags) and decide on fake "
          "evidence (D4 NOT PASSED on a failed bundle G2; a truncated file or manifest -> "
          "INCONCLUSIVE, decisions written; a truncated F2 cell or arena summary -> D3 or D2 "
          "alone INCONCLUSIVE, every other gate as clean; a truncated micro_mps -> F unknown): "
          "each passes clean and raises dirty")


def _validator_cases(res):
    """validate_cell / validate_arena / validate_micro: clean passes; a wrong
    source revision, model sha, a missing game and a wrong flag each raise."""
    sha = "1ab412b3cbaed2ed" + "0" * 48
    meta = {"source_rev": "abc1234", "model_sha256": sha, "games_kept": 60, "capped": 4,
            "jobs_skipped": 0, "finished_utc": "x", "positions": 9000, "wall_seconds": 100.0,
            "args": {"games": 64, "seed": 11, "device": "mps", "vl_k": 4, "vl_frac": 0.6}}
    flags = ["--games", "64", "--seed", "11", "--workers", "8", "--vl-k", "4", "--vl-frac", "0.6"]

    def cell(**kw):
        json.dump(dict(meta, **kw), open(os.path.join(res, "6d_c.meta.json"), "w"))
    cell()
    validate_cell(res, "c", "abc1234", "1ab412b3", flags)
    _raises(validate_cell, res, "c", "abc1235", "1ab412b3", flags)
    _raises(validate_cell, res, "c", "abc1234", "8ab599c0", flags)
    _raises(validate_cell, res, "c", "abc1234", "1ab412b3", flags[:-1] + ["1.0"])
    cell(games_kept=59)
    _raises(validate_cell, res, "c", "abc1234", "1ab412b3", flags)
    ma, mb = (os.path.join(res, f"m{x}.pth") for x in "ab")
    open(ma, "wb").write(b"a"), open(mb, "wb").write(b"b")
    sa, sb = _sha256(ma)[:16], _sha256(mb)[:16]
    rows = [[g, True, "1-0", 9, "X", ["e2e4"]] for g in range(4)]
    args = {"model_a": ma, "model_b": mb, "games": 4, "device": "cpu", "cpu_freeze": "on"}
    aflags = ["--model-a", ma, "--model-b", mb, "--games", "4", "--device", "cpu", "--cpu-freeze", "on"]

    def arena(results=rows, **kw):
        json.dump({"games": 4, "unfinished": 0, "s_per_game": 1.0, "W": 2, "L": 1, "D": 1,
                   "elo": 88.7, "elo_se": 9.9, "args": dict(args, **kw)},
                  open(os.path.join(res, "arena_a.summary.json"), "w"))
        json.dump(results, open(os.path.join(res, "arena_a.results.json"), "w"))
        open(os.path.join(res, "arena_a.log"), "w").write("run_arena: a: source abc1234: match.py\n")
    arena()
    validate_arena(res, "a", "4", "abc1234", sa, sb, aflags)
    _raises(validate_arena, res, "a", "4", "abc1235", sa, sb, aflags)
    _raises(validate_arena, res, "a", "4", "abc1234", sb, sb, aflags)          # model A's sha
    _raises(validate_arena, res, "a", "4", "abc1234", sa, sa, aflags)          # model B's sha
    _raises(validate_arena, res, "a", "4", "abc1234", sa, sb, aflags[:7] + ["mps"] + aflags[8:])
    _raises(validate_arena, res, "a", "4", "abc1234", sa, sb, ["--model-a", mb] + aflags[2:])
    arena(results=rows[:3])
    _raises(validate_arena, res, "a", "4", "abc1234", sa, sb, aflags)          # a game missing
    mp = os.path.join(res, "micro.json")
    json.dump({"kind": "micro_bundle", "source_rev": "abc1234", "model_sha256": sha}, open(mp, "w"))
    validate_micro(mp, "micro_bundle", "abc1234", "1ab412b3")
    _raises(validate_micro, mp, "micro_mps", "abc1234", "1ab412b3")
    _raises(validate_micro, mp, "micro_bundle", "abc1235", "1ab412b3")
    _raises(validate_micro, mp, "micro_bundle", "abc1234", "8ab599c0")


def _fake_queue(res, tag="T", bundle_ok=False, f_ar_ok=False):
    """Evidence for decide's self-test: micro F_sp on_cl / F_ar none (f_ar_ok: on_cl,
    and the candidate arms run with it), sp full layout
    (F0 +8% pos/s, F2 -1% vs F0; one F2 run contaminated and rerun clean), a PRE-only
    bundle JSON (C9 absent; bundle_ok: a passing pair), vl incomplete, py TIP +10% pos/s
    under PROD (on_cl, off), 6 arena blocks + 1 spare (block 2 contaminated -> spare 7)."""
    json.dump({"items": "sp vl py ar", "no_pipeline": "0", "arena_games": "4"},
              open(os.path.join(res, f"manifest_{tag}.json"), "w"))
    json.dump({"procs": 8, "summary": {
        "64": {"eager": {"us_per_call": 1200}, "on": {"us_per_call": 1150},
               "on_cl": {"us_per_call": 1000}},
        "16": {"eager": {"us_per_call": 500}, "on": {"us_per_call": 480},
               "on_cl": {"us_per_call": 450 if f_ar_ok else 470}}}},
        open(os.path.join(res, f"micro_mps_{tag}.json"), "w"))
    json.dump({"c9": {"encode_stack_us_per_board": 13.0, "create_state_batch": "absent"},
               "c7b": {"expand_us_per_node": 6.9, "select_us_per_node": 10.0},
               "c8": {"collect_us_per_board": 50.0}},
              open(os.path.join(res, f"micro_bundle_pre_{tag}.json"), "w"))
    json.dump({"c9": {"create_state_batch": "present", "encode_batch_us_per_board": 5.0},
               "c7b": {"expand_us_per_node": 1.4, "select_us_per_node": 9.0},
               "c8": {"collect_us_per_board": 30.0}} if bundle_ok else
              {"c9": {"create_state_batch": "absent"}, "c7b": {}, "c8": {}},
              open(os.path.join(res, f"micro_bundle_tip_{tag}.json"), "w"))
    sample = {"utc": "t", "load_avg": [1, 1, 1], "gpu_util_pct": 50, "sampler_pid": 1,
              "run": [], "top": []}
    hot = dict(sample, top=[{"pid": 9, "cpu_pct": 400.0, "comm": "x", "in_run": False}])
    pos_s = {"E0": 10.0, "F0": 10.8, "E2": 10.0, "F2": 10.69}  # F0/E0 1.08, F2/F0 0.99
    freeze = {"E": "off", "F": "on_cl"}
    for slot in slots(SP_LAYOUTS["full"]) + ["F2_1r"]:
        arm = slot.split("_")[0]
        meta = {"positions": 1000, "wall_seconds": 1000 / pos_s[arm], "games_kept": 10, "capped": 0,
                "jobs_skipped": 0, "finished_utc": "x",
                "args": {"games": 10, "mps_freeze": freeze[arm[0]],
                         "pipeline": "on" if arm[1] == "2" else "off"}}
        name = f"6d_sp_{slot}_{tag}"
        json.dump(meta, open(os.path.join(res, name + ".meta.json"), "w"))
        rows = [hot] * 20 if slot == "F2_1" else [sample] * 20
        with open(os.path.join(res, name + ".samples.jsonl"), "w") as f:
            f.writelines(json.dumps(s) + "\n" for s in rows)
    for slot in slots(PY_ARMS):
        meta = {"positions": 1000, "wall_seconds": 100.0 if slot.startswith("PRE") else 1000 / 11,
                "games_kept": 10, "capped": 0, "jobs_skipped": 0, "finished_utc": "x",
                "args": {"games": 10, "mps_freeze": "on_cl", "pipeline": "off"}}
        name = f"6d_py_{slot}_{tag}"
        json.dump(meta, open(os.path.join(res, name + ".meta.json"), "w"))
        with open(os.path.join(res, name + ".samples.jsonl"), "w") as f:
            f.writelines(json.dumps(sample) + "\n" for _ in range(20))
    moves = [[g, g % 2 == 0, "1-0", 3, "X", ["e2e4", "e7e5", "d2d4"]] for g in range(4)]
    for k in range(1, 8):
        for arm, sec in (("cpu", 40.0), ("cand", 20.0 + k)):
            name = f"arena_ar_b{k}_{arm}_{tag}"
            args = ({"device": "cpu", "lockstep": "off", "cpu_freeze": "on", "workers": 8}
                    if arm == "cpu" else {"device": "mps", "lockstep": "on", "lockstep_games": 64,
                                          "mps_freeze": "on_cl" if f_ar_ok else "off",
                                          "workers": 8})
            json.dump({"games": 4, "seconds": sec, "s_per_game": sec / 4, "avg_plies": 3.0,
                       "W": 2, "L": 1, "D": 1, "unfinished": 0, "elo": 88.7, "elo_se": 9.9,
                       "args": args}, open(os.path.join(res, name + ".summary.json"), "w"))
            json.dump(moves, open(os.path.join(res, name + ".results.json"), "w"))
            with open(os.path.join(res, name + ".log"), "w") as f:
                f.write(f"run_arena: x: source abc: match.py ({arm})\n")
            rows = [dict(sample, gpu_util_pct=0)] * 20 if arm == "cpu" else [sample] * 20
            if k == 2 and arm == "cand":
                rows = [hot] * 20
            with open(os.path.join(res, name + ".samples.jsonl"), "w") as f:
                f.writelines(json.dumps(s) + "\n" for s in rows)
    # 20 samples cover any wall <= 100 s (coverage = samples / (wall / 5))


def main(argv):
    cmd, rest = argv[0], argv[1:]
    if cmd == "manifest":
        out, seed, kv = rest[0], int(rest[1]), dict(x.split("=", 1) for x in rest[2:])
        man = dict({k.lower(): v for k, v in kv.items()}, arena_orders=draw_arena_orders(seed),
                   written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
        with open(out, "w") as f:
            json.dump(man, f, indent=1)
        print(f"manifest {out}: arena orders (seed {seed}) blocks "
              f"{[','.join(o) for o in man['arena_orders']['blocks']]} spares "
              f"{[','.join(o) for o in man['arena_orders']['spares']]}")
        return 0
    if cmd == "orders":
        o = json.load(open(rest[0]))["arena_orders"]
        print(" ".join(",".join(x) for x in o["blocks"] + o["spares"]))
        return 0
    if cmd == "freeze":  # the value on stdout, the gate lines on stderr (the log)
        with contextlib.redirect_stdout(sys.stderr):
            f_sp, f_ar, _ = freeze_from_micro(rest[0])
        print(f"{f_sp or 'none'} {f_ar or 'none'}")
        return 0
    if cmd == "sp-slots":
        layout = sp_layout(None if rest[0] == "none" else rest[0], rest[1] == "1")
        print(" ".join(slots(SP_LAYOUTS[layout])) if layout else "")
        return 0
    if cmd == "validate-micro":
        validate_micro(*rest)
        return 0
    if cmd in ("validate-cell", "validate-arena"):
        sep = rest.index("--")
        (validate_cell if cmd == "validate-cell" else validate_arena)(*rest[:sep], rest[sep + 1:])
        return 0
    if cmd == "clean":
        return 0 if is_clean(*rest) else 1
    if cmd == "prod":
        res, tag = rest
        with contextlib.redirect_stdout(sys.stderr):
            _, _, _, (net, pipe) = decide_sp(res, tag, json.load(open(os.path.join(
                res, f"manifest_{tag}.json"))))
        print(f"{net} {pipe}")
        return 0
    if cmd == "decide":
        return decide(*rest)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    try:
        sys.exit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except BaseException as e:  # not a verdict: a missing run, a broken file, a failed validation
        print(f"overnight_speed_lib: ERROR {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(4)
