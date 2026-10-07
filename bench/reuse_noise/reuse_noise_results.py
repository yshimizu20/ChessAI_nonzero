# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
# ---

# %% [markdown]
# # Does self-play tree reuse keep the root noise? (`tasks/todo_reuse_noise.md`)
#
# **Decision:** is the noise loss from self-play tree reuse small enough to
# spend a training A/B (reuse-on data against reuse-off data)?
#
# **Problem:** a reused root inherits `k` visits that were spent before it
# got its Dirichlet noise, so only the `100 - k` new visits can follow the
# noise. The question is how much of the noise's effect on the training
# target `pi` and on the played move is left.
#
# **How it is measured:** 512 games of today's self-play (gen_03, reuse off).
# At every ply, the same position is searched six ways: A (today's search),
# B (reused tree, the SAME noise draw as A), B' (reused, noise weight scaled
# up by `100 / (100 - k)`), A0 and B0 (A and B without noise), and C (fresh,
# another noise draw). The noise effect is "with noise minus without noise",
# so A - A0 is what the noise does today and B - B0 is what it does under
# reuse.
#
# Conventions for the chart:
# - **G1, S_pi**: the share of A's noise shift in `pi` that B makes in the
#   SAME direction (the slope of B's shift on A's). 1 = all of it; 0 = none.
# - **G2, R_top**: of the plies where the noise changes A's top move, the
#   share where B makes the same change.
# - Higher is better on both panels. A gate passes when the LOWER end of the
#   95% interval (bootstrap over games) is at or above the dashed 0.50 line,
#   which was fixed before the run.
# - Sample: reused plies with more than one legal move and no stale
#   repetition draw dropped (there B0 == A0 exactly, check 1). Plies with a
#   stale draw are in the reference section.

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display

sys.path.insert(0, ".")
import reuse_noise_lib as L  # noqa: E402

RES = os.environ.get("RN_RES", "results")  # the smoke run: RN_RES=results/smoke
B_C, BP_C, INK, MUTED = "#2a78d6", "#eb6834", "#2b2b2b", "#8a8a85"

plies, games_df, metas = L.load(RES)
L.run_checks(plies, games_df, metas)
GAMES = list(range(metas[0]["n_games"]))
d, dropped = L.primary(plies)
print(f"primary sample: {len(d)} plies; dropped {dropped}")

# %%
T = {(m, x): L.table(d, GAMES, m, x) for m in ("S_pi", "R_top", "R_tv") for x in ("B", "Bp")}
V = L.verdicts(d, GAMES)
DECISION = L.decision(V)
DIS = pd.concat([L.table(d, GAMES, "disagree", p) for p in ("A,B", "A,C", "A,A0", "B,B0")])
for (m, x), t in T.items():
    r = t.iloc[0]
    print(f"{m:5s} {x:2s} overall {r.value:.3f} [{r.lo:.3f}, {r.hi:.3f}] den {r.den:.0f} {r.status}")
print("verdicts:", V)
print("decision:", DECISION)

# %%
NAMES = {"B": "B: reuse as it is", "Bp": "B': reuse, eps scaled by 100/(100-k)"}
SPLITS = ["overall"] + [f"k {lo}-{hi}" for lo, hi in L.K_BINS]


def gate_panel(ax, metric, gate_name, expectation=False):
    xs = np.arange(len(SPLITS))
    for j, (x, c) in enumerate((("B", B_C), ("Bp", BP_C))):
        t = T[(metric, x)].set_index("split").loc[SPLITS]
        off = (j - 0.5) * 0.22
        ok = t.lo.notna()
        ax.errorbar(xs[ok] + off, t.value[ok], yerr=[t.value[ok] - t.lo[ok], t.hi[ok] - t.value[ok]],
                    fmt="o", ms=7, color=c, lw=2, capsize=3,
                    label=f"{NAMES[x]} — {gate_name} {V[x][gate_name]}")
        ax.plot(xs[~ok] + off, t.value[~ok], "o", ms=7, mfc="white", color=c)
        r = t.loc["overall"]
        above = r.value >= T[(metric, "Bp" if x == "B" else "B")].iloc[0].value
        ax.annotate(f"{r.value:.2f}\n[{r.lo:.2f}, {r.hi:.2f}]", (xs[0] + off, r.hi if above else r.lo),
                    xytext=(0, 6 if above else -6), textcoords="offset points", ha="center",
                    va="bottom" if above else "top", fontsize=8, color=INK)
    ax.axhline(L.THRESHOLD, color=INK, ls="--", lw=1)
    ax.text(len(SPLITS) - 0.5, L.THRESHOLD, " gate 0.50", va="center", ha="left", fontsize=8, color=INK)
    if expectation:
        mids = [(lo + hi) / 2 for lo, hi in L.K_BINS]
        ax.plot(xs[1:], [(100 - k) / 100 for k in mids], color=MUTED, ls=":", lw=2,
                label="if noise acted on new visits only: (100 - k)/100")
    ax.axvline(0.5, color=MUTED, lw=0.8)
    ax.set_xticks(xs, ["all plies"] + [f"k {lo}-{hi}" for lo, hi in L.K_BINS])
    ax.set_xlim(-0.5, len(SPLITS) - 0.1)
    ax.grid(axis="y", color="#e6e6e3", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", fontsize=8, frameon=False)


fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
gate_panel(axes[0], "S_pi", "G1", expectation=True)
axes[0].set_title("G1: share of the noise's shift in pi that reuse keeps,\n"
                  "in the same direction (S_pi)", fontsize=10, loc="left")
axes[0].set_ylabel("share kept (1 = all of A's noise effect)")
axes[0].set_xlabel("inherited visits k at the reused root (of 100)")
gate_panel(axes[1], "R_top", "G2")
den = T[("R_top", "B")].iloc[0].den
axes[1].set_title(f"G2: when the noise changes A's top move, share where reuse makes\n"
                  f"the same change (R_top, over {den:.0f} such plies)", fontsize=10, loc="left")
axes[1].set_xlabel("inherited visits k at the reused root (of 100)")
dis = DIS.set_index(["search", "split"]).value
axes[1].text(0.99, 0.98, f"scale, all plies: the top move differs A vs B on {dis[('A,B', 'overall')]:.1%};\n"
             f"A vs C (a new noise draw) on {dis[('A,C', 'overall')]:.1%}",
             transform=axes[1].transAxes, ha="right", va="top", fontsize=8, color=INK)
axes[0].set_ylim(bottom=min(0, axes[0].get_ylim()[0]))
fig.suptitle(f"Decision: {DECISION}.   Open marker = no CI (too few games in the bin).",
             fontsize=11, x=0.01, ha="left")
fig.tight_layout()
plt.show()

# %% [markdown]
# **Answer: both gates pass, so reuse as it is goes to the training A/B.**
# Reuse keeps 0.784 of the noise's shift in `pi` (G1, 95% CI 0.763-0.802)
# and, when the noise changes A's top move, makes the same change 0.789 of the
# time (G2, 0.773-0.805), against a 0.50 gate. The loss sits almost all in
# the `k 80-99` bin (S_pi 0.327, R_top 0.301): there only a handful of new
# visits are left to follow the noise. Below `k 80` reuse keeps far more
# than the dotted `(100 - k)/100` line, so the front-loading worry of the plan
# did not hold. B' (eps scaled up) overshoots the shift (S_pi 1.081) and
# makes the same top-move change LESS often (R_top 0.680), so it is not the
# better option. For scale: B's top move differs from A's on 1.9% of plies; a
# new noise draw (C) changes it on 9.6%.

# %% [markdown]
# **Limits.** `k` comes from reuse-off trees (A at `t-1`), and B reuses one
# step from A's tree. Real reuse-on self-play chains reused searches, so its
# `k` and stale-draw frequency can differ. The per-`k` points transfer; the
# "all plies" values are weighted by the reuse-off `k` distribution. The
# training A/B is the test of chained reuse.

# %%
def fmt(t, cols=("split", "plies", "value", "lo", "hi", "den", "n_games", "status"), pct=False):
    t = t.loc[:, list(cols)].copy()
    for c in ("value", "lo", "hi"):
        t[c] = t[c].map(lambda v: "n/a" if pd.isna(v) else (f"{v:.1%}" if pct else f"{v:.3f}"))
    return t.to_html(index=False)


stale = L.stale_sample(plies)
parts = [f"<p>Primary sample: {len(d)} plies of {len(GAMES)} games. Dropped: {dropped}.</p>"]
for m, desc in (("S_pi", "G1: shift kept in the same direction"),
                ("R_top", "G2: same top-move change"),
                ("R_tv", "size of the shift only, TV(X,B0) / TV(A,A0)")):
    for x in ("B", "Bp"):
        parts.append(f"<h4>{m} {NAMES[x]} — {desc}</h4>" + fmt(T[(m, x)]))
for p in ("A,B", "A,C", "A,A0", "B,B0"):
    parts.append(f"<h4>Top-move disagreement {p} (agreement = 100% - this)</h4>"
                 + fmt(DIS[DIS.search == p], pct=True))
for x, desc in (("A", "pi_A(m*) - pi_A0(m*)"), ("B", "pi_B(m*) - pi_B0(m*)"),
                ("Bp", "pi_B'(m*) - pi_B0(m*)")):
    parts.append(f"<h4>Mean visit share the noise buys the boosted move m* = argmax(eta - P): {desc}</h4>"
                 + fmt(L.table(d, GAMES, "boost", x)))
parts.append(f"<h4>Plies with stale repetition draws dropped ({len(stale)}), B against B0</h4>")
if len(stale):
    for m in ("S_pi", "R_top"):
        for x in ("B", "Bp"):
            parts.append(f"<p>{m} {NAMES[x]}</p>" + fmt(L.table(stale, GAMES, m, x).iloc[:1]))
parts.append("<h4>Games</h4>" + games_df.termination.value_counts().to_frame().to_html()
             + f"<p>k: median {d.k.median():.0f}, mean {d.k.mean():.1f}; "
             f"B' eps: median {d.eps_bp.median():.3f}, max {d.eps_bp.max():.3f}</p>"
             + f"<p>Model sha256 {metas[0]['model_sha256']}, commit {metas[0]['git_commit']}, "
             f"wall {max(m['wall_seconds'] for m in metas) / 60:.1f} min (slowest worker).</p>")
display(HTML("<details><summary><b>All numbers, for reference</b></summary>" + "".join(parts)
             + "</details>"))
