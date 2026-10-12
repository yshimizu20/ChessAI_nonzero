# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
# ---

# %% [markdown]
# # Overnight speed queue: the timing gates of `tasks/todo_overnight_speed.md` §5
#
# **Decisions this feeds (§1):** D1 frozen MPS net for self-play, D2 MPS
# lockstep arena vs the sequential frozen CPU arena, D3 pipelined halves,
# D4 the C9 / C7b / C8 bundle, D5 virtual loss (feeds the next plan). One
# chart per timing gate, each with the threshold fixed in §5 before the run.
# The verdict lines come from `decisions_20261012.json`, written by
# `overnight_speed_lib.decide` at the end of the queue (2026-10-12, 05:42 to
# 12:11 EDT, 390 min, exit 0, 30 runs = 29 planned + 1 rerun, all printed
# from the queue log in the first cell); the check cell below
# recomputes every gate from the evidence files and asserts it matches.
#
# **Outcome in one line:** the bundle ships (D4 PASS, 1.29x self-play
# throughput); virtual loss at vl-frac 1.0 is worth a quality study (D5
# V4 PASS, 1.09x); the frozen MPS net (D1), the pipeline (D3) and the MPS
# lockstep arena (D2) stay off. PRE acdc54e, TIP 5f7a1e2, model gen_03.
#
# Conventions for every chart:
# - Every bar is one run of the queue (`*_<TAG>`), files in
#   `results/overnight_speed/`. A rerun (`_<i>r_`) replaces a contaminated
#   first run; both are drawn.
# - A hatched grey bar is a CONTAMINATED or UNMONITORED run (the sampler rule
#   in the lib docstring). It is drawn for context; no ratio uses it.
# - Self-play cells: positions per second, **higher is better**. Arena arms:
#   seconds per game, **lower is better**. Micro points: microseconds per
#   call or per board / node, **lower is better**.
# - The dashed red line is the pass line of the gate. Two exceptions, said
#   again on the chart: the item 1 micro bars are the mean of 4 repeats (the
#   dots are the repeats), and D2's dashed line is the observed geometric
#   mean (its gate is a p-value, not a ratio).

# %%
import json
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, ".")
import overnight_speed_lib as L  # noqa: E402

RES = os.environ.get("OVERNIGHT_SPEED_RES", "results/overnight_speed")
TAG = os.environ.get("OVERNIGHT_SPEED_TAG", "20261012")
GREY, BASE_C, CAND_C, ALT_C, LINE_C = "#9aa0a6", "#4c78a8", "#f58518", "#54a24b", "#d62728"

DEC = json.load(open(f"{RES}/decisions_{TAG}.json"))
GATE = {g["gate"]: g for g in DEC["gates"]}
MAN = json.load(open(f"{RES}/manifest_{TAG}.json"))
print(f"decisions {DEC['written_utc']}: PRE {MAN['pre']} TIP {MAN['tip']} HEAD {MAN['head']}; "
      f"items {MAN['items']}; F_sp {DEC['F_sp']} F_ar {DEC['F_ar']}; PROD {DEC['prod']}")
for g in DEC["gates"]:
    print(f"  {g['line']}")
log = open(f"{RES}/overnight_speed_{TAG}.log").read().splitlines()
ok_items = [ln.split("ITEM ")[1].split(" OK")[0] for ln in log if " OK" in ln and "ITEM " in ln]
n_rerun = sum(n.rsplit("_", 1)[0].endswith("r") for n in ok_items)
print(f"queue: {next(ln for ln in log if 'pre-flight passed' in ln)[:21]} -> "
      f"{next(ln for ln in log if 'DONE:' in ln)}; {len(ok_items)} runs OK = "
      f"{len(ok_items) - n_rerun} planned + {n_rerun} rerun(s); "
      f"not clean: {[ln.split()[0] for ln in log if 'contamination:' in ln]}")
ovl = json.load(open(f"{RES}/micro_pipeline_freeze_off.json"))
print(f"day: item 2 overlap gate (micro_pipeline_freeze_off.json): collect wait ratio {ovl['ratio']:.4f} "
      f"(gate <= {ovl['max_ratio']}), {ovl['verdict']}")
vlr = json.load(open(f"{RES}/vl_report_gen03.json"))
print(f"day: vl_report_gen03.json, {vlr['positions']} positions, sims {vlr['sims']}: " + "; ".join(
    f"{k} top move agrees {v['top_move_agreement']:.1%}, TVD mean {v['tvd_mean']:.3f}, "
    f"median {v['tvd_median']:.3f}" for k, v in vlr["vs_k1"].items() if k != "k1"))
old = {n: json.load(open(f"results/mcts_speed/arena_{n}.summary.json"))["s_per_game"]
       for n in ("s2seq_frozen_w8_20261006r", "s2rec_B64_20261006")}
print(f"2026-10-06 reference (results/mcts_speed): sequential frozen CPU {old['s2seq_frozen_w8_20261006r']:.3f} "
      f"/ lockstep MPS {old['s2rec_B64_20261006']:.3f} s/game = "
      f"{old['s2seq_frozen_w8_20261006r'] / old['s2rec_B64_20261006']:.3f}x, one run per arm")


def forwards(meta):
    """(number of model forwards, mean boards per forward) from a cell's batch_hist."""
    h = {int(b): c for b, c in (meta.get("batch_hist") or {}).items()}
    n = sum(h.values())
    return n, (sum(b * c for b, c in h.items()) / n if n else float("nan"))


def cells(item, arms):
    """Every run of the item's slots in queue order: first runs and reruns, each
    with its clean flag; None for a slot that never ran."""
    out = []
    for s in L.slots(arms):
        first = L.load_cell(RES, L.cell_name(item, s, TAG))
        rerun = L.load_cell(RES, L.cell_name(item, s, TAG, rerun=True))
        for r, suffix in ((first, ""), (rerun, " r")):
            if r is not None:
                r["slot"], r["label"] = s, s.replace("_", " ") + suffix
                r["pos_per_s"] = r["meta"]["positions"] / r["meta"]["wall_seconds"]
                r["ppg"] = r["meta"]["positions"] / max(r["meta"]["games_kept"], 1)
                r["forwards"], r["mean_batch"] = forwards(r["meta"])
                out.append(r)
    return out


def bars(ax, labels, values, colors, dirty_flags, fmt):
    """One bar per run; contaminated runs hatched grey; the value printed on each bar."""
    cs = [GREY if d else c for c, d in zip(colors, dirty_flags)]
    b = ax.bar(labels, values, color=cs, edgecolor="black", linewidth=0.6)
    for rect, v, d in zip(b, values, dirty_flags):
        if d:
            rect.set_hatch("//")
        ax.annotate(fmt.format(v) + ("\nNOT CLEAN" if d else ""),
                    (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
    ax.margins(y=0.2)
    ax.tick_params(axis="x", labelsize=9)
    return b


def gate_line(ax, y, text, x):
    ax.axhline(y, color=LINE_C, ls="--", lw=1)
    ax.text(x, y, text, color=LINE_C, ha="center", va="center", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": LINE_C, "pad": 2})


def pos_chart(gate, item, arms, base, cand, colors, title, note):
    """The G3 chart of one (base, cand) pair: every run of both arms, the pass
    line at clean base arm pos/s x 1.05, the verdict in the title."""
    g = GATE[gate]
    rows = [r for r in cells(item, arms) if r["slot"].rsplit("_", 1)[0] in (base, cand)]
    if not rows:
        print(f"{gate}: no runs ({g['line']})")
        return
    n = g["numbers"]
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(rows) + 2), 4.2))
    bars(ax, [r["label"] for r in rows], [r["pos_per_s"] for r in rows],
         [colors[r["slot"].rsplit("_", 1)[0]] for r in rows], [not r["clean"] for r in rows], "{:.1f}")
    if "base_pos_s" in n:
        gate_line(ax, n["base_pos_s"] * n["threshold"],
                  f"pass line: {base} arm x {n['threshold']} = {n['base_pos_s'] * n['threshold']:.1f}",
                  len(rows) / 2 - 0.5)
        head = f"{title}: {cand}/{base} = {n['ratio']:.4f}x -> {g['verdict']} (gate {n['threshold']}x)"
    else:
        head = f"{title}: {g['verdict']} ({g['line'].split(':', 1)[1].strip()[:70]})"
    ax.set_ylabel("positions per second (higher is better)")
    ax.set_title(head + "\n" + note, fontsize=10)
    plt.tight_layout()
    plt.show()
    print(f"{gate}: " + "; ".join(f"{r['label']} {r['pos_per_s']:.2f} pos/s, {r['meta']['positions']} positions, "
                                  f"{r['ppg']:.1f} pos/game, {r['forwards']} forwards of mean batch "
                                  f"{r['mean_batch']:.1f}, {'clean' if r['clean'] else L.verdict_text(r['verdict'])}"
                                  for r in rows))
    print(f"{gate}: {g['line']}")


# %% [markdown]
# ### Check: the decisions file matches the evidence
# A check, not a result: `decide` is rerun on the same evidence into a scratch
# copy of the decisions and every gate's verdict and numbers must be equal to
# the file the queue wrote. It raises on any difference.

# %%
import contextlib  # noqa: E402
import io  # noqa: E402
import tempfile  # noqa: E402

with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
    for f in os.listdir(RES):
        if f.endswith(f"_{TAG}.json") or f.endswith(f"_{TAG}.samples.jsonl") or \
           f.endswith(f"_{TAG}.meta.json") or f.endswith(f"_{TAG}.summary.json") or \
           f.endswith(f"_{TAG}.results.json") or f.endswith(f"_{TAG}.log"):
            os.symlink(os.path.abspath(os.path.join(RES, f)), os.path.join(td, f))
    os.unlink(os.path.join(td, f"decisions_{TAG}.json"))
    L.decide(td, TAG)
    again = json.load(open(os.path.join(td, f"decisions_{TAG}.json")))
for a, b in zip(DEC["gates"], again["gates"]):
    assert (a["gate"], a["verdict"], a["numbers"]) == (b["gate"], b["verdict"], b["numbers"]), \
        f"decide drift on {a['gate']}: file {a['verdict']} {a['numbers']} vs now {b['verdict']} {b['numbers']}"
assert (DEC["F_sp"], DEC["F_ar"], DEC["prod"]) == (again["F_sp"], again["F_ar"], again["prod"])
print(f"check passed: {len(DEC['gates'])} gates of decisions_{TAG}.json reproduced from the evidence")

# %% [markdown]
# ## Item 1 G2: is a frozen MPS net ≥ 1.10x cheaper per call than eager?
# **Problem:** `torch.jit.freeze` only pays if the per-call cost drops with 8
# processes sharing the GPU, at the self-play batch (B 64) and the arena
# batch (B 16). **Answer: no at B 64 (1.032x, FAIL), yes at B 16 (1.124x,
# PASS).** So no frozen self-play arm ran (D1 SKIPPED) and the arena
# candidate of D2 used `--mps-freeze on`. The bars are microseconds per
# forward call, the mean over 8 processes and over the 4 repeats (A B B A);
# the dots are the repeats. The pass line is eager / 1.1. Freezing saves
# 3% at B 64 and 11% at B 16; the micro does not separate GPU service,
# queue delay and launch cost, so where the saving comes from is not
# measured here ("launch cpu" below is the process CPU time of the whole
# forward loop, transfers included).

# %%
micro = json.load(open(f"{RES}/micro_mps_{TAG}.json"))
pts = {}
for p in micro["points"]:
    pts.setdefault((p["variant"], p["B"]), []).append(p)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, B, gate in zip(axes, (L.SP_BATCH, L.AR_BATCH), ("G2_F_sp", "G2_F_ar")):
    g = GATE[gate]
    order = ["eager"] + list(L.FREEZE_VARIANTS)
    vals = [micro["summary"][str(B)][v]["us_per_call"] for v in order]
    ok = [all(p["overlap"] >= micro["min_overlap"] for p in pts[(v, B)]) for v in order]
    bars(ax, [f"--mps-freeze\n{'off' if v == 'eager' else v}" for v in order], vals,
         [BASE_C, CAND_C, ALT_C], [not o for o in ok], "{:.0f} us")
    for i, v in enumerate(order):
        ax.plot([i] * len(pts[(v, B)]), [p["us_per_call"] for p in pts[(v, B)]], "k.", ms=5)
    gate_line(ax, vals[0] / L.MIN_FREEZE_SPEEDUP, f"pass line: eager / {L.MIN_FREEZE_SPEEDUP}", 1.0)
    sp = g["numbers"].get("speedups", {})
    ax.set_title(f"{gate} ({'self-play' if B == L.SP_BATCH else 'arena'} B {B} x {micro['procs']}): "
                 f"{g['verdict']}\n" + ", ".join(f"{k} {v:.3f}x" for k, v in sp.items()) +
                 f" -> F = {g['numbers'].get('variant')}", fontsize=10)
    ax.set_ylabel("us per forward call (lower is better)\nmean of 8 processes x 4 repeats; dots = repeats")
plt.tight_layout()
plt.show()
for gate in ("G2_F_sp", "G2_F_ar"):
    print(f"{gate}: {GATE[gate]['line']}")
sm = micro["summary"]
print("micro_mps derived: " + "; ".join(
    f"B {B}: on saves {1 - sm[B]['on']['us_per_call'] / sm[B]['eager']['us_per_call']:.1%} per call vs eager"
    for B in sm) + f"; eager B 16 / B 64 = {sm['16']['eager']['us_per_call'] / sm['64']['eager']['us_per_call']:.3f}")
print("micro_mps: " + "; ".join(f"{v} B{B} {s['us_per_call']:.1f} us/call (launch cpu {s['cpu_us_per_call']:.1f}), "
                                f"{s['points']} repeats, overlap min "
                                f"{min(p['overlap'] for p in pts[(v, int(B))]):.3f}"
                                for B, by_v in micro["summary"].items() for v, s in by_v.items()))

# %% [markdown]
# ## D1: does the frozen MPS net raise self-play throughput ≥ 5%?
# **Problem:** a cheaper forward call only matters if the 8 self-play workers
# were waiting on it. **Answer: SKIPPED.** F_sp failed G2 above, so by the §6
# rule no frozen self-play arm ran and only the two E0 runs exist (drawn for
# reference: 297 and 298 pos/s, the session's baseline). `--mps-freeze` stays
# `off` by default.

# %%
SP_COLORS = {"E0": BASE_C, "F0": CAND_C, "E2": ALT_C, "F2": "#b279a2"}
layout = L.SP_LAYOUTS.get(L.sp_layout(DEC["F_sp"], MAN.get("no_pipeline") == "1"), ())
pos_chart("D1", "sp", layout, "E0", "F0", SP_COLORS, "D1 frozen MPS net",
          f"MPS lockstep, 8 workers x B 64, 4096 games, seed 11\nE = eager, F = --mps-freeze {DEC['F_sp']}; A B B A order")

# %% [markdown]
# ## D3: do pipelined lockstep halves raise self-play throughput ≥ 5%?
# **Problem:** with two halves of the games in flight, the CPU tree work of
# one half should overlap the GPU forward of the other. **Answer: no, it is
# slower: 0.929x, FAIL (gate 1.05x).** Pipeline on gives 276 pos/s against
# 297 off, on the eager net (PROD, since D1 was skipped), same positions per
# game. The day gate showed the submit/collect split itself overlaps
# (collect wait ratio 0.005, printed in the first cell). What the cells
# measure: with the halves, the same positions take 590,950 forwards of
# mean batch 27 instead of 308,123 of mean batch 52 (printed below), i.e.
# 1.9x the calls at half the batch. The item 1 micro measured B 16 and
# B 64 only (a B 16 call costs 61% of a B 64 call), so it does not bound the
# cost of two B 27 calls; that the doubled calls explain the 7% loss is a
# hypothesis, not measured here. `--pipeline` stays `off` by default.
# Analogy: two half-full trucks on a road that charges per truck.

# %%
net = "F" if DEC["prod"]["mps_freeze"] != "off" else "E"
pos_chart("D3", "sp", layout, f"{net}0", f"{net}2", SP_COLORS, "D3 pipelined halves",
          f"MPS lockstep, 8 workers x B 64, 4096 games, seed 11; net {net} = --mps-freeze "
          f"{DEC['prod']['mps_freeze']}\n0 = --pipeline off, 2 = --pipeline on; A B B A order")
d3 = {a: [r for r in cells("sp", layout) if r["slot"].startswith(a + "_") and r["clean"]]
      for a in (f"{net}0", f"{net}2")}
if all(d3.values()):
    f0 = sum(r["forwards"] for r in d3[f"{net}0"]) / len(d3[f"{net}0"])
    f2 = sum(r["forwards"] for r in d3[f"{net}2"]) / len(d3[f"{net}2"])
    print(f"D3 derived: pipeline on makes {f2 / f0:.2f}x the forwards of off (clean runs)")

# %% [markdown]
# ## Bundle G2: is each of C9 / C7b / C8 ≥ 1.3x cheaper per call?
# **Problem:** each bundle item replaces one hot loop (encode per board,
# expand per node, priors per board). **Answer: all three pass: C9 3.90x,
# C7b expand 11.5x (select 1.06x, not slower), C8 2.45x (gate 1.3x each).**
# PRE vs TIP on the same positions; the pass line is PRE / 1.3. These are
# per-call costs on a quiet machine (load printed below); D4 asks whether
# they add up to self-play throughput.

# %%
pre = json.load(open(f"{RES}/micro_bundle_pre_{TAG}.json"))
tip = json.load(open(f"{RES}/micro_bundle_tip_{TAG}.json"))
panels = [("G2_C9", "encode us/board", "c9", "encode_stack_us_per_board", "encode_batch_us_per_board"),
          ("G2_C7b", "expand us/node", "c7b", "expand_us_per_node", "expand_us_per_node"),
          ("G2_C8", "priors us/board", "c8", "priors_us_per_board", "priors_us_per_board"),
          ("G2_C7b", "select us/node (not slower)", "c7b", "select_us_per_node", "select_us_per_node")]
fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
for ax, (gate, ylabel, part, kpre, ktip) in zip(axes, panels):
    a, b = pre[part][kpre], tip[part][ktip]
    bars(ax, [f"PRE\n{MAN['pre']}", f"TIP\n{MAN['tip']}"], [a, b], [BASE_C, CAND_C], [False, False], "{:.2f}")
    if "select" not in ylabel:
        gate_line(ax, a / L.MIN_BUNDLE_RATIO, f"PRE / {L.MIN_BUNDLE_RATIO}", 0.5)
    ax.set_ylabel(ylabel + " (lower is better)")
    ax.set_title(f"{gate}: {a / b:.3f}x -> {GATE[gate]['verdict']}", fontsize=10)
fig.suptitle(f"Bundle G2 per call: C9 {GATE['G2_C9']['numbers'].get('ratio', float('nan')):.2f}x, "
             f"C7b expand {GATE['G2_C7b']['numbers'].get('ratio', [float('nan')] * 2)[0]:.2f}x, "
             f"C8 {GATE['G2_C8']['numbers'].get('ratio', float('nan')):.2f}x (gate 1.3x each); "
             f"{tip['positions']} positions, sims {tip['sims']}", fontsize=10)
plt.tight_layout()
plt.show()
for gate in ("G2_C9", "G2_C7b", "G2_C8"):
    print(f"{gate}: {GATE[gate]['line']}")
print(f"bundle: C8 full collect {pre['c8']['collect_us_per_board']:.2f} -> {tip['c8']['collect_us_per_board']:.2f} "
      f"us/board; C9 batch_equal {tip['c9']['batch_equal']}; load avg before PRE {pre['loadavg_before']}, "
      f"TIP {tip['loadavg_before']}")

# %% [markdown]
# ## D4: does the bundle raise self-play throughput ≥ 5%?
# **Problem:** the three per-call wins above are worth keeping only if the
# end-to-end self-play rate moves. **Answer: yes, 1.289x, PASS (gate
# 1.05x).** TIP plays the same 4096 games at 379 pos/s against 294 for PRE,
# all four runs clean, A B B A order, identical positions per game (the
# bundle is byte-identical by the day gates; same forwards and batches,
# printed below). **Decision:** the bundle stays on the branch as the default
# code path (it has no switch). The gain is of the size of push/pop
# (1.306x in `mcts_speed_results`). Both were CPU-side changes to the
# lockstep loop, so CPU-side work is a large share of self-play time; how
# large, and the GPU's share, is not measured by these cells.
# Analogy: the oven did not change; the prep line did.

# %%
pos_chart("D4", "py", L.PY_ARMS, "PRE", "TIP", {"PRE": BASE_C, "TIP": CAND_C}, "D4 bundle C9+C7b+C8",
          f"MPS lockstep, 8 workers x B 64, 4096 games, seed 11\nPROD = --mps-freeze "
          f"{DEC['prod']['mps_freeze']} --pipeline {DEC['prod']['pipeline']}; A B B A order")

# %% [markdown]
# ## D5: does virtual loss (vl-k 4) raise self-play throughput ≥ 5% per arm?
# **Problem:** k leaves per forward instead of one, at the cost of a changed
# search (so positions per game is report only here). **Answer: V4 (vl-k 4,
# vl-frac 1.0) passes at 1.088x; V46 (vl-frac 0.6) fails at 1.038x (gate
# 1.05x each); D5 PASS.** Both vs the K1 arm at 297 pos/s. The first V46 run
# was contaminated (Spotlight `mds_stores`, 12% of samples, printed below
# with the run); its rerun is the one used and is drawn beside it. What
# the cells measure (printed below): V4 does 84,054 forwards of mean batch
# 199 where K1 does 308,123 of mean batch 52: 3.7x fewer calls, each 3.9x
# larger, for a 9% gain. GPU time per position at B 199 is not measured
# here, so the cells do not say how much of the step the forward is; they
# say that cutting calls 3.7x bought 9%. Collisions: 7,923 per cell of
# about 324k positions. **Next plan:** the quality side.
# The day report (`vl_report_gen03.json`, 500 positions, printed in the
# first cell): V4 top move agrees with K1 on 96.0%, TVD of pi 0.061 mean;
# V46 99.0% and 0.030. A training A/B decides whether 9% speed is worth
# that; `--vl-k` stays 1 by default until then.

# %%
VL_COLORS = {"K1": BASE_C, "V4": CAND_C, "V46": ALT_C}
rows = cells("vl", L.VL_ARMS)
if rows:
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(rows) + 2), 4.2))
    bars(ax, [r["label"] for r in rows], [r["pos_per_s"] for r in rows],
         [VL_COLORS[r["slot"].rsplit("_", 1)[0]] for r in rows], [not r["clean"] for r in rows], "{:.1f}")
    n4, n46 = GATE["D5_V4"]["numbers"], GATE["D5_V46"]["numbers"]
    base = n4.get("base_pos_s") or n46.get("base_pos_s")
    if base:
        gate_line(ax, base * L.MIN_POS_RATIO, f"pass line: K1 arm x {L.MIN_POS_RATIO} = {base * L.MIN_POS_RATIO:.1f}",
                  len(rows) / 2 - 0.5)
    ax.set_ylabel("positions per second (higher is better)")
    ax.set_title(f"D5 virtual loss: V4/K1 {n4.get('ratio', float('nan')):.4f}x -> {GATE['D5_V4']['verdict']}, "
                 f"V46/K1 {n46.get('ratio', float('nan')):.4f}x -> {GATE['D5_V46']['verdict']} (gate 1.05x each)\n"
                 f"positions per game vs K1: V4 {n4.get('ppg_diff', float('nan')):+.1%}, V46 "
                 f"{n46.get('ppg_diff', float('nan')):+.1%} (report only); collisions per cell: "
                 f"V4 {n4.get('cand_vl_collisions')}, V46 {n46.get('cand_vl_collisions')}", fontsize=10)
    plt.tight_layout()
    plt.show()
    print("D5: " + "; ".join(f"{r['label']} {r['pos_per_s']:.2f} pos/s, {r['meta']['positions']} positions, "
                             f"{r['ppg']:.1f} pos/game, {r['forwards']} forwards of mean batch {r['mean_batch']:.1f}, "
                             f"collisions {r['meta'].get('vl_collisions')}, "
                             f"{'clean' if r['clean'] else L.verdict_text(r['verdict'])}" for r in rows))
for gate in ("D5_V4", "D5_V46", "D5"):
    print(f"{gate}: {GATE[gate]['line']}")
k1 = [r for r in rows if r["slot"].startswith("K1_") and r["clean"]]
for arm in ("V4", "V46"):
    c = [r for r in rows if r["slot"].startswith(arm + "_") and r["clean"]]
    if k1 and c:
        fk, bk = sum(r["forwards"] for r in k1) / len(k1), sum(r["mean_batch"] for r in k1) / len(k1)
        fc, bc = sum(r["forwards"] for r in c) / len(c), sum(r["mean_batch"] for r in c) / len(c)
        print(f"D5 derived {arm} vs K1 (clean runs): forwards {fk / fc:.2f}x fewer, mean batch {bc / bk:.2f}x larger")

# %% [markdown]
# ## D2: is the MPS lockstep arena significantly faster than the sequential frozen CPU arena?
# **Problem:** the 2026-10-06 run saw a near tie (1.064x) from one run per
# arm. Six paired blocks, each one CPU run and one candidate run in a
# pre-drawn random order, give a paired sign-flip test on the per-block log
# ratios (64 labelings, p < 0.05 one-sided). **Answer: no. The MPS lockstep
# arena is slower in all six blocks: 0.951x (0.934 to 0.969), p = 1.0, FAIL.**
# The candidate ran the frozen net (F_ar passed G2) with B 64 games per
# process; the sequential frozen CPU arena takes 0.595 to 0.616 s per game,
# lockstep 0.635 to 0.644. Part (b) holds: every block's 500 games have the
# same move lists in both arms (the arena is deterministic at temperature 0,
# so every block replays the same games; blocks differ only in timing and
# order). The 2026-10-06 one-run comparison gave 1.064x the other way
# (printed in the first cell); with six paired blocks the sign is settled.
# **Decision:** `match.py` keeps `--device cpu` sequential with the frozen
# net as its default; `--lockstep auto` is not made the default.
# What the arena runs measure: the candidate's forwards carry a mean of 15
# boards for a 64-game lockstep, 40% of them below 8 boards (printed below).
# A plausible reason is that games end at different plies and the group
# empties, but that is not measured here.
# Left: seconds per game per block, both arms. Right: the per-block ratio
# (CPU / candidate, > 1 = candidate faster); the dashed line is the observed
# geometric mean, not a gate (the gate is p < 0.05); the 1.5x line is the
# user's earlier reference, not a gate.
# Analogy: a bus is faster than eight cars only while it is full.

# %%
g = GATE["D2"]
n = g["numbers"]
arenas = {}
for k in range(1, L.AR_BLOCKS + L.AR_SPARES + 1):
    for arm in ("cpu", "cand"):
        r = L.load_arena(RES, f"ar_b{k}_{arm}_{TAG}")
        if r is not None:
            arenas[(k, arm)] = r
if "s_per_game" in n:
    ks = n["blocks"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [3, 2]})
    w = 0.38
    xs = list(range(len(ks)))
    cpu_v = [a for a, _ in n["s_per_game"]]
    cand_v = [b for _, b in n["s_per_game"]]
    b1 = ax1.bar([x - w / 2 for x in xs], cpu_v, w, color=BASE_C, edgecolor="black", linewidth=0.6,
                 label="sequential frozen CPU")
    b2 = ax1.bar([x + w / 2 for x in xs], cand_v, w, color=CAND_C, edgecolor="black", linewidth=0.6,
                 label=f"MPS lockstep B 64, --mps-freeze {n['candidate_mps_freeze']}")
    for rects, vals in ((b1, cpu_v), (b2, cand_v)):
        for rect, v in zip(rects, vals):
            ax1.annotate(f"{v:.3f}", (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                         ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    orders = {k: MAN["arena_orders"]["blocks"][k - 1] if k <= L.AR_BLOCKS else
              MAN["arena_orders"]["spares"][k - L.AR_BLOCKS - 1] for k in ks}
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"block {k}\n{'/'.join(orders[k])}\nsame moves {n['same_moves'][str(k)]['share']:.0%}"
                         for k in ks], fontsize=8)
    ax1.set_ylabel("seconds per game (lower is better)")
    ax1.margins(y=0.3)
    ax1.legend(fontsize=8, loc="upper center", ncol=2)
    ax1.set_title(f"per block: both arms, {MAN['arena_games']} games each, run order under the block", fontsize=10)
    ratios = [a / b for a, b in n["s_per_game"]]
    ax2.bar([str(k) for k in ks], ratios, color=CAND_C, edgecolor="black", linewidth=0.6)
    for i, r in enumerate(ratios):
        ax2.annotate(f"{r:.3f}", (i, r), ha="center", va="bottom", fontsize=8, xytext=(0, 2),
                     textcoords="offset points")
    ax2.axhline(1.0, color="black", lw=0.8)
    ax2.axhline(n["ratio_gm"], color=LINE_C, ls="--", lw=1)
    ax2.text(-0.4, n["ratio_gm"] * 0.97, f"geometric mean {n['ratio_gm']:.3f}x", color=LINE_C, ha="left",
             va="top", fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax2.axhline(1.5, color=GREY, ls=":", lw=1)
    ax2.text(0, 1.5, "1.5x reference (not a gate)", color=GREY, ha="left", va="bottom", fontsize=8)
    ax2.set_ylabel("CPU s/game / candidate s/game (> 1 = candidate faster)")
    ax2.set_xlabel("block")
    ax2.margins(y=0.25)
    ax2.set_title(f"sign-flip p = {n['p']:.4f} (one-sided, 64 labelings, gate < {L.ALPHA})", fontsize=10)
    fig.suptitle(f"D2 MPS lockstep arena vs sequential frozen CPU: {n['ratio_gm']:.3f}x "
                 f"(min {n['ratio_min']:.3f}, max {n['ratio_max']:.3f}), p {n['p']:.4f} -> {g['verdict']}; "
                 f"same moves min {min(v['share'] for v in n['same_moves'].values()):.1%} (gate 95%)",
                 fontsize=10)
    plt.tight_layout()
    plt.show()
    print("D2 blocks: " + "; ".join(f"b{k} cpu {a:.3f} cand {b:.3f} s/game ratio {a / b:.4f}, order "
                                    f"{'/'.join(orders[k])}, W-L-D cpu {arenas[(k, 'cpu')]['summary']['W']}-"
                                    f"{arenas[(k, 'cpu')]['summary']['L']}-{arenas[(k, 'cpu')]['summary']['D']}"
                                    for k, (a, b) in zip(ks, n["s_per_game"])))
    print(f"D2 Elo pooled: cpu {n['elo']['cpu']}, cand {n['elo']['cand']}")
    mb = [(k, arenas[(k, "cand")]["row"]["mean_batch"],
           arenas[(k, "cand")]["summary"]["args"].get("lockstep_games")) for k in ks]
    hist = {int(b): c for b, c in arenas[(ks[0], "cand")]["summary"].get("batch_hist", {}).items()}
    steps = sum(hist.values()) or 1
    print(f"D2 candidate boards per forward: mean per block {[(k, round(m, 1)) for k, m, _ in mb]} for "
          f"--lockstep-games {mb[0][2]}; block {ks[0]}: {sum(c for b, c in hist.items() if b < 8) / steps:.1%} "
          f"of {steps} forwards below 8 boards, {sum(c for b, c in hist.items() if b < 32) / steps:.1%} below 32")
unclean = [f"{k} {arm}: {L.verdict_text(r['verdict'])}" for (k, arm), r in sorted(arenas.items()) if not r["clean"]]
print(f"D2 arena arms run: {sorted(arenas)}; not clean: {unclean or 'none'}")
print(f"D2: {g['line']}")

# %% [markdown]
# ## Decisions
# One line per gate, from `decisions_20261012.json` (printed in full in the
# first cell). Defaults change only on a PASS (D1-D4); D5 feeds the next plan.
#
# | decision | verdict | default after this run |
# |---|---|---|
# | D1 frozen MPS self-play | SKIPPED (G2 1.032x < 1.1x) | `--mps-freeze off` |
# | D2 MPS lockstep arena | FAIL (0.951x, p 1.0) | `match.py` sequential frozen CPU; `--lockstep auto` not default |
# | D3 pipelined halves | FAIL (0.929x) | `--pipeline off` |
# | D4 bundle C9 + C7b + C8 | PASS (1.289x) | on the branch, no switch; merge |
# | D5 virtual loss | V4 PASS (1.088x), V46 FAIL (1.038x) | `--vl-k 1`; quality study next |

# %%
for gate in L.GATES:
    print(f"{GATE[gate]['verdict']:>12}  {gate}: {GATE[gate]['line']}")
