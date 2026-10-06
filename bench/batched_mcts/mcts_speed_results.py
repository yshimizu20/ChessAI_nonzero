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
# # Faster MCTS: the timing gates of `tasks/todo_cpu_analysis.md` §5
#
# **Decision:** which change ships as a default for each workload (the arena
# and self-play). One chart per timing gate, each with the threshold fixed in
# §5 before the runs.
#
# Conventions for every chart:
# - Every bar is one run of the overnight queue (`*_20261006`) or of the
#   morning reruns (`*_20261006r`), files in `results/mcts_speed/`.
# - A hatched grey bar is a CONTAMINATED run (the sampler rule of
#   `summarize_6d.py`). It is drawn for context only; no ratio uses it.
# - Arena runs: seconds per game = wall seconds / 500 games (`summary.json`).
#   **Lower is better.** Self-play runs: positions per second. **Higher is better.**
# - All arena arms play gen_03 vs gen_00, 500 games, seed 0. The check cell
#   below asserts that they played the same games, so a time difference is
#   not a difference in the games.

# %%
import hashlib
import json
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, ".")
import summarize_6d as S6  # noqa: E402
import summarize_arena as SA  # noqa: E402

RES = "results/mcts_speed"
GREY, BASE_C, CAND_C, LINE_C = "#9aa0a6", "#4c78a8", "#f58518", "#d62728"


def arena(name):
    """summarize_arena.row: s/game, W-L-D, Elo, args and the load verdict of one arena run."""
    return SA.row(RES, name)


def selfplay(name, res=RES):
    """summarize_6d.summarize: pos/s and the load verdict of one self-play run."""
    return S6.summarize(name, *S6.load(res, name))


def dirty(r):
    v = r["verdict"] if "verdict" in r else r["samples"]
    return bool(v["contaminated"] or v["unmonitored"])


def bars(ax, labels, values, colors, dirty_flags, fmt):
    """One bar per run; contaminated runs hatched grey; the value printed on each bar."""
    cs = [GREY if d else c for c, d in zip(colors, dirty_flags)]
    b = ax.bar(labels, values, color=cs, hatch=None, edgecolor="black", linewidth=0.6)
    for rect, d in zip(b, dirty_flags):
        if d:
            rect.set_hatch("//")
    for rect, v, d in zip(b, values, dirty_flags):
        ax.annotate(fmt.format(v) + ("\nCONTAMINATED" if d else ""),
                    (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
    ax.margins(y=0.18)
    ax.tick_params(axis="x", labelsize=9)
    return b


def gate_line(ax, y, text, x):
    """The pass line of a gate: dashed red, labelled at bar position x on a white box."""
    ax.axhline(y, color=LINE_C, ls="--", lw=1)
    ax.text(x, y, text, color=LINE_C, ha="center", va="center", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": LINE_C, "pad": 2})


# %% [markdown]
# ### Check: every arena arm played the same 500 games
# A check, not a result: it raises if any arena arm below differs in its
# per-game results (UCI move lists included) or falls outside the §5 step 2
# gate 3 Elo band against the step 1 eager arm.

# %%
ARENAS = ["s1g2_eager_1_20261006", "s1g2_eager_1_20261006r", "s1g2_frozen_1_20261006",
          "s1g2_frozen_2_20261006", "s1g2_eager_2_20261006", "s2rec_B64_20261006",
          "s2seq_frozen_w8_20261006r", "s3g3_base_20261006", "s3g3_cand_20261006"]
R = {n: arena(n) for n in ARENAS}
digest = {n: hashlib.sha256(open(f"{RES}/arena_{n}.results.json", "rb").read()).hexdigest()[:16]
          for n in ARENAS}
assert len(set(digest.values())) == 1, f"arena arms played different games: {digest}"
d, band, inside = SA.elo_band(R["s1g2_eager_1_20261006r"], R["s2rec_B64_20261006"])
assert inside, f"Elo band: |dElo| {d:.1f} > band {band:.1f}"
print(f"check passed: {len(ARENAS)} arena results.json identical (sha256 {digest[ARENAS[0]]}); "
      f"W-L-D {R[ARENAS[0]]['W']}-{R[ARENAS[0]]['L']}-{R[ARENAS[0]]['D']}; "
      f"Elo band eager vs lockstep |dElo| {d:.1f} <= {band:.1f}")

# %% [markdown]
# ## Step 1 gate 2: does the frozen CPU net make the arena ≥ 1.3x faster?
# **Yes: 1.790x, PASS (gate 1.3x).** The frozen net plays the same 500 games
# in 1.116 s per game against 1.998 s for the eager net (means of the clean
# arms). The night run of eager 1 was CONTAMINATED by one GPU sample in this
# CPU-only run (printed below); its 07:05 rerun is clean and within 0.2% of
# eager 2. **Decision:** the `match.py --cpu-freeze` default is now `on`.
# Analogy: the same driver on the same route, in a lighter car.

# %%
order = ["s1g2_eager_1_20261006", "s1g2_eager_1_20261006r", "s1g2_frozen_1_20261006",
         "s1g2_frozen_2_20261006", "s1g2_eager_2_20261006"]
labels = ["eager 1\n(night)", "eager 1\n(rerun)", "frozen 1", "frozen 2", "eager 2"]
rows = [R[n] for n in order]
clean_base = [r for r in rows if r["cpu_freeze"] == "off" and not dirty(r)]
clean_cand = [r for r in rows if r["cpu_freeze"] == "on" and not dirty(r)]
ratio1, verdict1 = SA.ratio(clean_base, clean_cand, 1.3)
eager_mean = sum(r["s_per_game"] for r in clean_base) / len(clean_base)
fig, ax = plt.subplots(figsize=(8, 4.2))
bars(ax, labels, [r["s_per_game"] for r in rows],
     [BASE_C if r["cpu_freeze"] == "off" else CAND_C for r in rows], [dirty(r) for r in rows],
     "{:.3f}")
gate_line(ax, eager_mean / 1.3, f"pass line: clean eager mean / 1.3 = {eager_mean / 1.3:.3f}", 2.5)
ax.set_ylabel("seconds per game (lower is better)")
ax.set_title(f"Step 1 gate 2: frozen CPU net is {ratio1:.3f}x faster per game -> {verdict1} "
             f"(gate 1.3x)\nCPU, 5 workers, 500 games; blue = eager, orange = frozen; "
             f"run order A B B A, rerun of eager 1 at 07:05", fontsize=10)
plt.tight_layout()
plt.show()
print(f"s1g2: clean eager {[r['name'] for r in clean_base]} mean {eager_mean:.3f}; "
      f"clean frozen mean {sum(r['s_per_game'] for r in clean_cand) / len(clean_cand):.3f}; "
      f"ratio {ratio1:.4f} {verdict1}; eager 1 night: GPU > 20% samples in a CPU run "
      f"{R['s1g2_eager_1_20261006']['verdict']['gpu_gt20_cpu_run']}, foreign > 100% CPU "
      f"{len(R['s1g2_eager_1_20261006']['verdict']['foreign_cpu_gt100'])}; rerun vs eager 2 "
      f"{R['s1g2_eager_1_20261006r']['s_per_game'] / R['s1g2_eager_2_20261006']['s_per_game'] - 1:+.2%}")

# %% [markdown]
# ## Step 2: is the lockstep MPS arena ≥ 1.5x faster than the sequential CPU arena?
# **No: 1.064x, FAIL (gate 1.5x). The sequential CPU arena stays the
# default; lockstep stays an opt-in.** At 8 workers each, lockstep MPS (B 64)
# takes 0.826 s per game and the frozen sequential CPU arena 0.879 s: a near
# tie. Against the eager sequential arena, lockstep is 1.903x faster. That is
# the comparison the §12 stub's reopen rule used, but the gate compares
# against the step 1 baseline, which is the frozen net.
#
# **Correction to the §12 stub.** The stub predicted about 1.73 s per game at
# B 64 (black tick), from a B trend fitted to contaminated day runs. The
# measurement is 2.09x lower. Lockstep beats the eager arena by 1.9x and ties
# the frozen one. The verdict (sequential stays) holds because step 1 made
# sequential faster, not because of the stub's prediction.
#
# Convention: one run per arm, not the A B B A of §5, so the timing verdict
# is provisional. To pass, a repeat would have to move the ratio from 1.064
# to 1.5.

# %%
order = ["s3g3_cand_20261006", "s2seq_frozen_w8_20261006r", "s2rec_B64_20261006"]
labels = ["sequential CPU\neager", "sequential CPU\nfrozen", "lockstep MPS\nB 64"]
rows = [R[n] for n in order]
seq_frozen, lock = R["s2seq_frozen_w8_20261006r"], R["s2rec_B64_20261006"]
ratio2 = seq_frozen["s_per_game"] / lock["s_per_game"]
day_b32 = json.load(open(f"{RES}/arena_step2_gate2_day_B32.summary.json"))["s_per_game"]
stub_pred = day_b32 * 0.75  # the §12 stub's trend: x0.75 per doubling of B, from B 32
fig, ax = plt.subplots(figsize=(8, 4.2))
bars(ax, labels, [r["s_per_game"] for r in rows], [BASE_C, BASE_C, CAND_C],
     [dirty(r) for r in rows], "{:.3f}")
gate_line(ax, seq_frozen["s_per_game"] / 1.5,
          f"pass line: lockstep must be below frozen / 1.5 = {seq_frozen['s_per_game'] / 1.5:.3f}", 1.5)
ax.plot([2], [stub_pred], marker="_", ms=40, mew=2, color="black")
ax.annotate(f"§12 stub prediction {stub_pred:.2f}", (2, stub_pred), xytext=(0, 5),
            textcoords="offset points", fontsize=8, ha="center")
ax.set_ylabel("seconds per game (lower is better)")
ax.set_title(f"Step 2: lockstep is {ratio2:.3f}x faster than the frozen sequential arena "
             f"-> {'PASS' if ratio2 >= 1.5 else 'FAIL'} (gate 1.5x)\n8 workers each, 500 games, "
             f"one run per arm (not A B B A); mean batch {lock['mean_batch']:.1f}", fontsize=10)
plt.tight_layout()
plt.show()
print(f"s2: eager seq {rows[0]['s_per_game']:.3f}, frozen seq {seq_frozen['s_per_game']:.3f}, "
      f"lockstep {lock['s_per_game']:.3f} s/game; frozen/lockstep {ratio2:.4f}; "
      f"eager/lockstep {rows[0]['s_per_game'] / lock['s_per_game']:.4f}; stub prediction "
      f"{stub_pred:.3f} (measured is {stub_pred / lock['s_per_game']:.2f}x lower); "
      f"lockstep mean batch {lock['mean_batch']:.2f}")

# %% [markdown]
# ## Step 3 gate 2: does push/pop raise self-play throughput ≥ 5%?
# **Yes: 1.3057x, PASS (gate 1.05x).** Push/pop instead of a `Board.copy()`
# per simulation takes self-play from 117.54 to 153.47 positions per second in
# the same session. That is far above the plan's 1.05x-1.10x expectation. The
# base is within 1% of the old S1/R2 baseline (printed below), so there is no
# drift. Push/pop is already on the branch (`98e5a32`); no flag to change.

# %%
ctx = [selfplay("sweep_P8_B64", "results/sweep"), selfplay("sweep_P8_B64_r2", "results/sweep")]
base, cand = selfplay("s3g2_base_20261006"), selfplay("s3g2_cand_20261006")
rows = ctx + [base, cand]
ratio3 = cand["pos_per_s"] / base["pos_per_s"]
fig, ax = plt.subplots(figsize=(8, 4.2))
bars(ax, ["S1\n(old baseline)", "R2\n(old baseline)", "base\n(copy)", "candidate\n(push/pop)"],
     [r["pos_per_s"] for r in rows], [GREY, GREY, BASE_C, CAND_C], [dirty(r) for r in rows],
     "{:.1f}")
gate_line(ax, base["pos_per_s"] * 1.05, f"pass line: base x 1.05 = {base['pos_per_s'] * 1.05:.1f}", 3)
ax.set_ylabel("positions per second (higher is better)")
ax.set_title(f"Step 3 gate 2: push/pop gives {ratio3:.4f}x self-play throughput -> "
             f"{'PASS' if ratio3 >= 1.05 else 'FAIL'} (gate 1.05x)\nMPS lockstep, 8 workers x B 64, "
             f"4096 games, seed 11; S1 and R2 = the old baseline", fontsize=10)
plt.tight_layout()
plt.show()
print(f"s3g2: S1 {ctx[0]['pos_per_s']:.2f}, R2 {ctx[1]['pos_per_s']:.2f}, base "
      f"{base['pos_per_s']:.2f}, cand {cand['pos_per_s']:.2f} pos/s; cand/base {ratio3:.4f}; "
      f"base vs S1/R2 mean {base['pos_per_s'] / ((ctx[0]['pos_per_s'] + ctx[1]['pos_per_s']) / 2) - 1:+.2%}")

# %% [markdown]
# ## Step 3 gate 3: how much does push/pop speed up the arena? (report only)
# **1.096x (report only, no gate).** Push/pop takes the sequential CPU
# arena from 1.723 to 1.572 s per game, close to the ~10% that §5 expected
# for 109-ply arena games. Both arms ran the **eager** net: the queue chose
# eager because the night s1g2 pass was not clean. With the frozen default,
# the forward takes a smaller share of each move. This gain on the frozen path
# was not measured.

# %%
b3, c3 = R["s3g3_base_20261006"], R["s3g3_cand_20261006"]
ratio33 = b3["s_per_game"] / c3["s_per_game"]
fig, ax = plt.subplots(figsize=(6, 4.2))
bars(ax, ["base\n(copy)", "candidate\n(push/pop)"], [b3["s_per_game"], c3["s_per_game"]],
     [BASE_C, CAND_C], [dirty(b3), dirty(c3)], "{:.3f}")
ax.set_ylabel("seconds per game (lower is better)")
ax.set_title(f"Step 3 gate 3: push/pop makes the arena {ratio33:.3f}x faster (report only)\n"
             f"sequential CPU, eager net, 8 workers, 500 games, one run each", fontsize=10)
plt.tight_layout()
plt.show()
print(f"s3g3: base {b3['s_per_game']:.3f}, cand {c3['s_per_game']:.3f} s/game; ratio {ratio33:.4f}")

# %% [markdown]
# ## Step 4 (H5): is the extra time per position under load GPU queueing or CPU contention?
# **GPU queueing, by the §5 rule.** One self-play worker takes 35.07 ms per
# position alone, 51.62 ms beside 7 self-play workers (+47%), and 58.36 ms
# beside 7 processes that only run B 64 forwards and no MCTS (+66%). The
# forward-only load uses less CPU than the self-play load and more GPU (both
# printed below), yet it slows the worker more. So the slowdown follows the
# GPU load, not the CPU load. §5 says: if the third arm matches the loaded
# arm, the time is GPU queueing. Here it is above it. The test cannot exclude
# some CPU contention in the self-play-load arm. **Decision (§5 rule, >= 30%):**
# the next plan is GPU-side: fewer and larger submissions, or one forward
# server for all workers.
#
# Convention: the night alone arm is CONTAMINATED (mediaanalysisd); the 07:24
# rerun is clean. During the rerun, suggestd held about one core, and it was
# absent from the two load arms. If it slowed the alone arm, both gaps are
# understated; this was not measured.
# Analogy: eight cooks share one oven. Add seven more cooks who only use the
# oven, and each meal takes longer; the counter space is not the problem.

# %%
def h5(name):
    r = selfplay("h5_" + name)
    r["ms"] = 1000 * r["wall_s"] / r["positions"]
    return r


arms = [h5("s4_alone_20261006"), h5("s4_alone_20261006r"), h5("s4_loaded_20261006"),
        h5("s4_fwdload_20261006")]
alone = arms[1] if not dirty(arms[1]) else None
assert alone is not None, "the s4 alone rerun is contaminated too: no clean alone arm"
loaded, fwd = arms[2], arms[3]
slow_load = loaded["ms"] / alone["ms"] - 1
slow_fwd = fwd["ms"] / alone["ms"] - 1
fig, ax = plt.subplots(figsize=(8.5, 4.2))
bars(ax, ["alone\n(night)", "alone\n(rerun)", "+ 7 self-play\nworkers", "+ 7 forward-only\nloaders"],
     [a["ms"] for a in arms], [BASE_C, BASE_C, CAND_C, CAND_C], [dirty(a) for a in arms], "{:.1f} ms")
gate_line(ax, alone["ms"] * 1.3, f"30% line: alone (rerun) x 1.3 = {alone['ms'] * 1.3:.1f}", 0.5)
ax.set_ylabel("ms per position of the measured worker\n(lower is better)")
ax.set_title(f"Step 4: GPU-only load slows the worker by {slow_fwd:+.0%}, full self-play load by "
             f"{slow_load:+.0%}\n-> the slowdown follows the GPU load, not the CPU load "
             f"(§5: third arm >= loaded -> GPU queueing -> GPU-side plan)", fontsize=10)
plt.tight_layout()
plt.show()
def run_cpu(name):
    """Mean over samples of the summed %CPU of every run process (measured worker + load)."""
    S = S6.load(RES, name)[1]
    return sum(sum(p["cpu_pct"] for p in s["run"]) for s in S) / len(S)


print("s4: " + "; ".join(f"{a['name']} {a['ms']:.2f} ms/pos, {a['pos_per_s']:.2f} pos/s, "
                         f"GPU mean {a['samples']['gpu_util_mean']:.0f}%, "
                         f"run processes {run_cpu(a['name']):.0f}% CPU, "
                         f"{'CONTAMINATED' if dirty(a) else 'clean'}" for a in arms))
print(f"s4: loaded/alone {loaded['ms'] / alone['ms']:.4f}; fwdload/alone {fwd['ms'] / alone['ms']:.4f}; "
      f"extra under self-play load as share of the loaded time {1 - alone['ms'] / loaded['ms']:.1%}")
