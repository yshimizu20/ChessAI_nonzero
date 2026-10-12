"""Loaders, checks and statistics for the reuse-noise study (tasks/todo_reuse_noise.md §5-7).

    python bench/reuse_noise/reuse_noise_lib.py --test    # checks pass clean, raise dirty

Every ratio is a ratio of sums over plies, with a percentile bootstrap over
GAMES (plies of one game are not independent). A zero denominator is n/a,
never 0 and never dropped.
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

K_BINS = [(0, 19), (20, 39), (40, 59), (60, 79), (80, 99)]
PHASES = {"ply < 30": lambda d: d.ply < 30, "ply >= 30": lambda d: d.ply >= 30}
N_BOOT, BOOT_SEED = 2000, 20261007
MIN_GAMES_CI = 30        # a bin with fewer games in its denominator gets no CI
MAX_UNDEFINED = 0.01     # more undefined bootstrap resamples than this -> CI n/a
MIN_RTOP_DEN = 500       # fewer R_top denominator plies -> gate INCONCLUSIVE
THRESHOLD = 0.50         # G1 and G2, fixed in advance (§7)


# --------------------------------------------------------------------------- load

def load(res):
    """-> (plies, games, metas) from one results directory."""
    def jsonl(pat):
        rows = []
        for f in sorted(glob.glob(os.path.join(res, pat))):
            with open(f) as fh:
                rows += [json.loads(line) for line in fh if line.strip()]
        return pd.DataFrame(rows)
    metas = []
    for f in sorted(glob.glob(os.path.join(res, "rn_meta_w*.json"))):
        with open(f) as fh:
            metas.append(json.load(fh))
    return jsonl("rn_w*.jsonl"), jsonl("rn_games_w*.jsonl"), metas


# --------------------------------------------------------------------------- checks

A_FIELDS = ("top_A", "top_A0", "top_C", "tv_AC", "tv_AA0", "dot_AA", "m_star",
            "pi_A_m", "pi_A0_m")                         # every ply with n_moves > 1
B_FIELDS = ("k", "stale_removed", "eps_bp", "top_B", "top_Bp", "top_B0", "tv_AB",
            "tv_BB0", "tv_BpB0", "tv_B0A0", "dot_BA", "dot_BpA", "pi_B_m", "pi_B0_m",
            "pi_Bp_m", "maxdiff_ab_p", "maxdiff_b0a0_n", "maxdiff_b0a0_w",
            "maxdiff_b0a0_p", "b0_eq_a0", "p_eq_ab")     # every reused ply
FLAGS = ("reused", "b0_eq_a0", "p_eq_ab")


def check_fields(plies):
    """Every field a ply needs is present, finite, and every flag a real bool:
    a NaN flag would read True, and a NaN term would drop out of a sum."""
    errs = []
    base = ("game", "ply", "n_moves", "reused")
    multi = plies.n_moves > 1 if "n_moves" in plies else None
    for cols, rows, name in ((base, pd.Series(True, index=plies.index), "every ply"),
                             (A_FIELDS, multi, "n_moves > 1"),
                             (B_FIELDS, None, "reused")):
        if name == "reused":
            if "reused" not in plies or plies.reused.map(lambda v: not isinstance(v, bool)).any():
                errs.append("'reused' is missing or not bool")
                break
            rows = multi & plies.reused
        missing = [c for c in cols if c not in plies]
        if missing:
            errs.append(f"{name}: columns missing {missing}")
            continue
        for c in cols:
            v = plies.loc[rows, c]
            if c in FLAGS:
                bad = v.map(lambda x: not isinstance(x, bool))
            elif v.map(lambda x: isinstance(x, str)).all():
                bad = v.isna()
            else:
                bad = ~np.isfinite(pd.to_numeric(v, errors="coerce").astype(float))
            if bad.any():
                errs.append(f"{name}: {c} missing/non-finite/non-bool on {int(bad.sum())} plies, "
                            f"e.g. {plies.loc[v.index[bad], ['game', 'ply']].head(3).values.tolist()}")
    if errs:
        raise AssertionError("fields:\n  " + "\n  ".join(errs))
    print(f"check fields: every required field present and finite on {len(plies)} ply rows")


def check_harness(plies):
    """B0 == A0 (every root edge n, w, p) on every reused ply with nothing stale."""
    d = plies[plies.reused & (plies.stale_removed == 0)]
    bad = d[~d.b0_eq_a0.astype(bool)]
    if len(bad) or not len(d):
        raise AssertionError(f"harness: B0 != A0 on {len(bad)} of {len(d)} plies:\n"
                             + bad[["game", "ply", "k", "maxdiff_b0a0_n", "maxdiff_b0a0_w",
                                    "maxdiff_b0a0_p"]].head(20).to_string())
    print(f"check harness: B0 == A0 on all {len(d)} reused plies with no stale draw")


def check_same_noise(plies):
    """A and B root priors equal on every reused ply (same eta, same net)."""
    d = plies[plies.reused]
    bad = d[~d.p_eq_ab.astype(bool)]
    if len(bad) or not len(d):
        raise AssertionError(f"same noise: A and B priors differ on {len(bad)} of {len(d)} plies:\n"
                             + bad[["game", "ply", "maxdiff_ab_p"]].head(20).to_string())
    print(f"check same noise: A and B root priors equal on all {len(d)} reused plies")


def check_coverage(plies, games, metas):
    """Game set == range(--games); one meta per worker; one game row with a
    termination per game; ply rows exactly 1 .. final_ply-1; tallies match."""
    errs = []
    if not metas:
        raise AssertionError("coverage: no meta files")
    n = {m["n_games"] for m in metas}
    if len(n) != 1:
        errs.append(f"metas disagree on --games: {n}")
    n = max(n)
    assigned = sorted(g for m in metas for g in m["games"])
    if assigned != list(range(n)):
        errs.append(f"metas assign {len(assigned)} games, not range({n})")
    workers = sorted(m["worker"] for m in metas)
    want = {m.get("n_workers") for m in metas}
    if want != {None} and want != {len(metas)}:
        errs.append(f"{len(metas)} worker metas, n_workers {want}")
    if want == {None} and any(not m["games"] for m in metas):
        errs.append("a meta without n_workers has an empty assignment: missing metas undetectable")
    if workers != list(range(len(metas))):
        errs.append(f"worker metas {workers}")
    if sorted(games.game) != list(range(n)):
        errs.append(f"{len(games)} game rows for {n} games (dups or gaps)")
    ok_term = games.termination.notna() & (games.termination != "")
    capped = games.termination == "max_plies"
    if (~ok_term).any():
        errs.append(f"games without termination: {games.game[~ok_term].tolist()[:20]}")
    if (capped & (games.final_ply < metas[0]["cfg"]["max_plies"])).any():
        errs.append("a max_plies game ended before max_plies")
    by = plies.groupby("game")
    for g in games.itertuples():
        if g.game not in by.groups:
            if g.final_ply > 1 or (g.rows, g.plies_one_move, g.plies_no_reuse) != (0, 0, 0):
                errs.append(f"game {g.game}: no ply rows, final_ply {g.final_ply}, "
                            f"tallies {(g.rows, g.plies_one_move, g.plies_no_reuse)}")
            continue
        d = by.get_group(g.game)
        if sorted(d.ply) != list(range(1, g.final_ply)):
            errs.append(f"game {g.game}: ply rows {len(d)} != plies 1..{g.final_ply - 1}")
        tallies = (len(d), int((d.n_moves == 1).sum()), int(((d.n_moves > 1) & ~d.reused).sum()))
        if tallies != (g.rows, g.plies_one_move, g.plies_no_reuse):
            errs.append(f"game {g.game}: tallies {tallies} != game row "
                        f"{(g.rows, g.plies_one_move, g.plies_no_reuse)}")
    extra = set(plies.game) - set(games.game)
    if extra:
        errs.append(f"ply rows for unknown games {sorted(extra)[:20]}")
    if errs:
        raise AssertionError("coverage:\n  " + "\n  ".join(errs[:30]))
    print(f"check coverage: {n} games, {len(metas)} workers, {len(plies)} ply rows reconcile")


def run_checks(plies, games, metas):
    check_fields(plies)
    check_harness(plies)
    check_same_noise(plies)
    check_coverage(plies, games, metas)


# --------------------------------------------------------------------------- sample

def primary(plies):
    """-> (primary sample, {reason: plies dropped}). Primary = reused,
    n_moves > 1, stale_removed == 0 (where B0 == A0, check 1)."""
    one = plies.n_moves == 1
    no_reuse = ~one & ~plies.reused
    stale = ~one & plies.reused & (plies.stale_removed > 0)
    keep = ~one & ~no_reuse & ~stale
    dropped = {"one legal move": int(one.sum()), "no reuse (subtree None)": int(no_reuse.sum()),
               "stale draws dropped": int(stale.sum())}
    return plies[keep].copy(), dropped


def stale_sample(plies):
    return plies[(plies.n_moves > 1) & plies.reused & (plies.stale_removed > 0)].copy()


# --------------------------------------------------------------------------- metrics

def metric_cols(d, metric, x="B"):
    """-> (num, den) per ply for `metric` of search x ('B' or 'Bp')."""
    one = pd.Series(1.0, index=d.index)
    if metric == "S_pi":
        return d[f"dot_{x}A"], d.dot_AA
    if metric == "R_tv":
        return d[f"tv_{x}B0"], d.tv_AA0
    if metric == "R_top":
        den = (d.top_A != d.top_A0).astype(float)
        return den * (d[f"top_{x}"] == d.top_A), den
    if metric == "boost":          # mean pi_X(m*) - pi_X0(m*); x='A' for A vs A0
        base = "A0" if x == "A" else "B0"
        return d[f"pi_{x}_m"] - d[f"pi_{base}_m"], one
    if metric == "disagree":       # x is a pair like 'A,B'
        a, b = x.split(",")
        return (d[f"top_{a}"] != d[f"top_{b}"]).astype(float), one
    raise ValueError(metric)


def ratio_ci(d, games, num, den):
    """Ratio of sums with a percentile bootstrap over `games` (all game ids,
    so a game with no plies here still counts as a draw of zero). -> dict."""
    g_num = pd.Series(num.values, index=d.game.values).groupby(level=0).sum()
    g_den = pd.Series(den.values, index=d.game.values).groupby(level=0).sum()
    g_num = g_num.reindex(games, fill_value=0.0).to_numpy(float)
    g_den = g_den.reindex(games, fill_value=0.0).to_numpy(float)
    den_sum = g_den.sum()
    n_games = int((g_den != 0).sum())
    out = dict(value=np.nan, lo=np.nan, hi=np.nan, den=float(den_sum), n_games=n_games,
               undefined=0.0, status="ok")
    if den_sum == 0:
        out["status"] = "n/a: zero denominator"
        return out
    out["value"] = g_num.sum() / den_sum
    if n_games < MIN_GAMES_CI:
        out["status"] = f"no CI: {n_games} games < {MIN_GAMES_CI}"
        return out
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(games), (N_BOOT, len(games)))
    bn, bd = g_num[idx].sum(1), g_den[idx].sum(1)
    ok = bd != 0
    out["undefined"] = float(1 - ok.mean())
    if out["undefined"] > MAX_UNDEFINED:
        out["status"] = f"CI n/a: {out['undefined']:.1%} resamples undefined"
        return out
    r = bn[ok] / bd[ok]
    out["lo"], out["hi"] = np.percentile(r, [2.5, 97.5])
    return out


def k_bin(k):
    for lo, hi in K_BINS:
        if lo <= k <= hi:
            return f"{lo}-{hi}"
    raise ValueError(k)


def table(d, games, metric, x):
    """One row per split: overall, the phases, the k bins."""
    splits = [("overall", d)]
    splits += [(name, d[f(d)]) for name, f in PHASES.items()]
    kb = d.k.map(k_bin)
    splits += [(f"k {lo}-{hi}", d[kb == f"{lo}-{hi}"]) for lo, hi in K_BINS]
    rows = []
    for name, s in splits:
        num, den = metric_cols(s, metric, x)
        rows.append(dict(metric=metric, search=x, split=name, plies=len(s),
                         **ratio_ci(s, games, num, den)))
    return pd.DataFrame(rows)


def gate(r, min_den=0):
    """PASS / FAIL / INCONCLUSIVE from one overall ratio_ci row."""
    if np.isnan(r["lo"]) or r["den"] < min_den:
        return "INCONCLUSIVE"
    return "PASS" if r["lo"] >= THRESHOLD else "FAIL"


def verdicts(d, games):
    """-> {search: {'G1': .., 'G2': ..}}. Both gates are always evaluated, so
    decision() can apply the INCONCLUSIVE rule (§7) before first-fail-stops."""
    return {x: {"G1": gate(table(d, games, "S_pi", x).iloc[0]),
                "G2": gate(table(d, games, "R_top", x).iloc[0], MIN_RTOP_DEN)}
            for x in ("B", "Bp")}


def decision(v):
    """§7 outcomes. INCONCLUSIVE is tested before pass/fail, per search."""
    if "INCONCLUSIVE" in v["B"].values():
        return "INCONCLUSIVE: report and wait"
    if v["B"]["G1"] == "PASS" and v["B"]["G2"] == "PASS":
        return "propose the training A/B with reuse as it is"
    if "INCONCLUSIVE" in v["Bp"].values():
        return "B fails; B' INCONCLUSIVE: report and wait"
    if v["Bp"]["G1"] == "PASS" and v["Bp"]["G2"] == "PASS":
        return "propose the training A/B with scaled eps (B')"
    return "self-play reuse stays off; no training A/B"


# --------------------------------------------------------------------------- self-test

def _synthetic(n_games=40, plies_per=20, seed=0):
    rng = np.random.default_rng(seed)
    rows, grows, metas = [], [], []
    for g in range(n_games):
        final = plies_per + 1
        for t in range(1, final):
            dAA = rng.uniform(0.01, 0.1)
            top_A0 = "e2e4"
            top_A = "d2d4" if t % 3 == 0 else "e2e4"
            rows.append(dict(game=g, ply=t, n_moves=20, reused=True, k=int(rng.integers(0, 100)),
                             stale_removed=0, eps_bp=0.3, top_A=top_A, top_A0=top_A0,
                             top_B=top_A, top_Bp=top_A, top_B0=top_A0, top_C="e2e4",
                             tv_AC=0.1, tv_AA0=0.1, tv_AB=0.05, tv_BB0=0.08, tv_BpB0=0.1,
                             tv_B0A0=0.0, dot_AA=dAA, dot_BA=0.8 * dAA, dot_BpA=dAA,
                             m_star="a2a3", pi_A_m=0.1, pi_A0_m=0.0, pi_B_m=0.08, pi_B0_m=0.0,
                             pi_Bp_m=0.1, b0_eq_a0=True, p_eq_ab=True, maxdiff_ab_p=0.0,
                             maxdiff_b0a0_n=0.0, maxdiff_b0a0_w=0.0, maxdiff_b0a0_p=0.0))
        grows.append(dict(game=g, game_seed=g, final_ply=final, termination="CHECKMATE",
                          rows=plies_per, plies_one_move=0, plies_no_reuse=0))
    metas.append(dict(worker=0, games=list(range(n_games)), n_games=n_games,
                      cfg=dict(max_plies=300)))
    return pd.DataFrame(rows), pd.DataFrame(grows), metas


def _raises(f, *a):
    try:
        f(*a)
    except AssertionError:
        return True
    return False


def self_test():
    import contextlib
    import io
    p, g, m = _synthetic()
    with contextlib.redirect_stdout(io.StringIO()):
        run_checks(p, g, m)                                   # clean passes
    bad = p.copy(); bad.loc[5, "b0_eq_a0"] = False
    assert _raises(check_harness, bad), "harness check did not raise"
    ok = p.copy(); ok.loc[5, ["b0_eq_a0", "stale_removed"]] = [False, 3]
    with contextlib.redirect_stdout(io.StringIO()):
        check_harness(ok)                                     # stale plies are exempt
    bad = p.copy(); bad.loc[7, "p_eq_ab"] = False
    assert _raises(check_same_noise, bad), "same-noise check did not raise"
    assert _raises(check_coverage, p.drop(index=3), g, m), "missing ply row not caught"
    assert _raises(check_coverage, pd.concat([p, p.iloc[[0]]]), g, m), "dup ply row not caught"
    assert _raises(check_coverage, p, g.iloc[1:], m), "missing game row not caught"
    bad_g = g.copy(); bad_g.loc[0, "rows"] = 99
    assert _raises(check_coverage, p, bad_g, m), "tally mismatch not caught"
    bad_m = [dict(m[0], n_games=41)]
    assert _raises(check_coverage, p, g, bad_m), "game count mismatch not caught"
    assert _raises(check_coverage, p, g, []), "no meta not caught"

    games = list(range(40))
    r = ratio_ci(p, games, *metric_cols(p, "S_pi", "B"))
    assert abs(r["value"] - 0.8) < 1e-12 and r["lo"] <= 0.8 <= r["hi"], r
    r = ratio_ci(p, games, *metric_cols(p, "R_top", "B"))
    assert r["value"] == 1.0 and r["den"] == 40 * 6, r
    z = p.assign(dot_AA=0.0)
    assert ratio_ci(z, games, *metric_cols(z, "S_pi", "B"))["status"].startswith("n/a")
    few = p[p.game < 5]
    assert ratio_ci(few, games, *metric_cols(few, "S_pi", "B"))["status"].startswith("no CI")
    # With >= MIN_GAMES_CI games in the denominator a resample is undefined
    # with odds ~exp(-30), so the rule is reachable only with the floor lowered.
    global MIN_GAMES_CI
    floor, MIN_GAMES_CI = MIN_GAMES_CI, 1
    try:
        sparse = p[(p.game < 2) & (p.ply == 3)]               # 2 of 400 games have den > 0
        assert ratio_ci(sparse, list(range(400)), *metric_cols(sparse, "R_top", "B"))[
            "status"].startswith("CI n/a"), "undefined-resample rule not applied"
    finally:
        MIN_GAMES_CI = floor
    assert gate(dict(lo=0.5, den=600), 500) == "PASS"
    assert gate(dict(lo=0.49, den=600), 500) == "FAIL"
    assert gate(dict(lo=0.9, den=100), 500) == "INCONCLUSIVE"
    assert gate(dict(lo=np.nan, den=600)) == "INCONCLUSIVE"
    v = verdicts(p, games)
    assert v["B"] == {"G1": "PASS", "G2": "INCONCLUSIVE"}, v   # 240 R_top plies < 500
    assert decision(v).startswith("INCONCLUSIVE")
    assert decision({"B": {"G1": "FAIL", "G2": "FAIL"}, "Bp": {"G1": "PASS", "G2": "PASS"}}
                    ).endswith("(B')")
    assert decision({"B": {"G1": "FAIL", "G2": "FAIL"}, "Bp": {"G1": "FAIL", "G2": "PASS"}}
                    ).startswith("self-play reuse stays off")
    assert decision({"B": {"G1": "FAIL", "G2": "INCONCLUSIVE"}, "Bp": {"G1": "FAIL", "G2": "FAIL"}}
                    ).startswith("INCONCLUSIVE"), "G1 fail bypassed the INCONCLUSIVE rule"
    for col, val in (("dot_AA", np.nan), ("b0_eq_a0", np.nan), ("stale_removed", np.nan),
                     ("reused", 1)):
        bad = p.copy(); bad[col] = bad[col].astype(object); bad.loc[4, col] = val
        assert _raises(check_fields, bad), f"check_fields missed {col}={val}"
    assert _raises(check_fields, p.drop(columns="dot_BA")), "missing column not caught"
    with contextlib.redirect_stdout(io.StringIO()):
        check_fields(p.assign(**{c: np.nan for c in B_FIELDS if c not in FLAGS},
                              reused=False))              # not reused: B fields may be absent
    bad_g = g.copy(); bad_g.loc[0, "final_ply"] = 1        # rows gone, tally still 20
    assert _raises(check_coverage, p[p.game != 0], bad_g, m), "empty game tally not caught"
    assert _raises(check_coverage, p, g, [dict(m[0], n_workers=4)]), "missing worker meta not caught"
    with contextlib.redirect_stdout(io.StringIO()):
        check_coverage(p, g, [dict(m[0], n_workers=1)])
    print("reuse_noise_lib self-test: clean passes, every dirty case raises")


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test()
    else:
        sys.exit(__doc__)
