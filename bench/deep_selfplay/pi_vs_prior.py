"""Q1 of tasks/todo_deep_selfplay.md §3 (main checkout): how far does recorded
self-play pi move from gen_03's prior at 800 sims, compared with 100 sims?

    python -m bench.deep_selfplay.pi_vs_prior --model <gen_03.pth> --deep <deep800/selfplay_b*> \\
        --base <gen_08/selfplay> <gen_07/selfplay> [--n 20000] [--n-control 1000] [--workers 5]
    python -m bench.deep_selfplay.pi_vs_prior --test    # checks pass clean, raise dirty

--deep takes one directory or several (a window recorded in batches): the
batches are one window when their meta.json args agree except seed,
out_dir and games; their parts are pooled, and game ids get a per-batch offset
(BATCH_GAME_STRIDE) so the game clusters of two batches never merge.

Every window must be finished and played by --model (meta.json model_sha256),
so "the prior" is the prior of the net whose search made pi. Per window, a
fixed random sample of --n recorded positions (np.random.default_rng(0),
uniform over the window's positions, without replacement). The prior is
--model's policy on the STORED state planes, on CPU: logits gathered at the
stored legal-move indices (pi_idx, from_sq * 73 + plane), softmax over them in
float64 (the trainer's and the search's prior math; the search's float32
softmax differs by < 1e-6).

Per position (pi = the recorded root visit shares, prior = --model's):
  differs   pi argmax != prior top-1; a pi tie counts as agreement when the
            prior top-1 is among the tied moves
  rank_*    prior rank of the pi argmax (the best-ranked of tied argmaxes),
            binned 1 / 2 / 3-5 / 6-10 / 11+ (so rank_1 = 1 - differs)
  kl        KL(pi || prior), nats
  h_pi, h_prior   entropies, nats
  pi_*, prior_*   pi mass and prior mass at prior rank 1 / 2 / 3-10 / 11+
Prior ranks: descending prior, ties by flat index.

Ply buckets use the recorder's ply (plies already played, 0-based):
"1-30" = ply 0-29 (the --temp-plies 30 sampling phase), "31-80" = ply 30-79,
"81+" = ply 80 and up.

Uncertainty: every statistic is a mean over positions. SE = game-clustered
(CR1) standard error, because positions of one game are not independent; with
one position per game it is the classical s / sqrt(n). A difference between
two windows is unpaired: SE = sqrt(se1^2 + se2^2).

Same-position control: --n-control positions of the --deep window
(default_rng(1)). Each board is rebuilt by replaying its game through the
stored states (exact move history, so repetition counting is right), then
searched twice on CPU with mcts.run_search from a fresh root with the
window's self-play settings (c_puct, Dirichlet eps / alpha, repetition draws,
read from its meta.json), at 100 and at 800 sims, with the same generator
seed per position (1_000_003 * i + 7), so both searches mix in the same root
noise. Reported next to the stored (tree-reuse) 800-sim pi of the same
positions, with the paired differences fresh 800 - fresh 100 and
stored - fresh 800.

Writes bench/deep_selfplay/results/pi_vs_prior.json and .md and prints the .md.
"""

import argparse
import datetime
import glob
import json
import math
import os
import subprocess
import sys
import time
from multiprocessing import get_context

import chess
import numpy as np
import torch

import play
from chess_engine.inference import policy_value_eval_batch
from chess_engine.search.mcts import root_visit_policy, run_search
from chess_engine.utils.fileio import sha256_file
from chess_engine.utils.moves import flatten_logits, legal_flat_indices, state_int8

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT_DIR = os.path.join(HERE, "results")

SAMPLE_SEED, CONTROL_SEED = 0, 1
CONTROL_SIMS = (100, 800)
BANDS = [("1", 0, 1), ("2", 1, 2), ("3-10", 2, 10), ("11+", 10, None)]  # slices of the rank order
RANK_BINS = [("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11+", 11, 10 ** 9)]
PLY_BUCKETS = [("1-30", 0, 29), ("31-80", 30, 79), ("81+", 80, 10 ** 9)]  # 0-based ply, inclusive
STATS = (["differs", "kl", "h_pi", "h_prior"] + [f"pi_{b}" for b, _, _ in BANDS]
         + [f"prior_{b}" for b, _, _ in BANDS] + [f"rank_{b}" for b, _, _ in RANK_BINS])
FORWARD_BATCH = 1024
BATCH_GAME_STRIDE = 10_000_000  # game-id offset per batch of a --deep window; > any --games


def control_seed(i):
    return 1_000_003 * i + 7


# ---------------------------------------------------------------- per position

def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def position_stats(logp, pi, idx):
    """STATS for one position. logp: log prior (float64) and pi (visit shares)
    over the same legal moves, in the same order; idx: their flat indices
    (rank ties are broken by it)."""
    prior = np.exp(logp)
    order = np.lexsort((idx, -prior))  # prior descending, ties by flat index
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(1, len(order) + 1)
    best = int(rank[pi == pi.max()].min())
    nz = pi > 0
    s = {"differs": float(best != 1),
         "kl": float((pi[nz] * (np.log(pi[nz]) - logp[nz])).sum()),
         "h_pi": entropy(pi), "h_prior": entropy(prior)}
    ps, qs = prior[order], pi[order]
    for name, lo, hi in BANDS:
        s[f"pi_{name}"] = float(qs[lo:hi].sum())
        s[f"prior_{name}"] = float(ps[lo:hi].sum())
    for name, lo, hi in RANK_BINS:
        s[f"rank_{name}"] = float(lo <= best <= hi)
    return s


def stats_table(logps, pis, idxs):
    """{stat: float64 array over positions}."""
    rows = [position_stats(lp, q, i) for lp, q, i in zip(logps, pis, idxs)]
    return {k: np.array([r[k] for r in rows], dtype=np.float64) for k in STATS}


# ---------------------------------------------------------------- statistics

def cluster_se(x, groups):
    """CR1 game-clustered SE of mean(x); None below 2 positions or 2 groups."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2:
        return None
    _, codes = np.unique(groups, return_inverse=True)
    g = int(codes.max()) + 1
    if g < 2:
        return None
    s = np.bincount(codes, weights=x - x.mean(), minlength=g)
    return float(math.sqrt(g / (g - 1) * float((s ** 2).sum())) / n)


def summarize(S, games, mask=None):
    """{"n", "games", stat: {"mean", "se"}} over the positions in mask."""
    m = np.ones(len(games), dtype=bool) if mask is None else mask
    out = {"n": int(m.sum()), "games": int(len(np.unique(games[m])))}
    for k in STATS:
        x = S[k][m]
        out[k] = {"mean": float(x.mean()) if len(x) else None, "se": cluster_se(x, games[m])}
    return out


def paired(Sa, Sb, games, mask=None):
    """Per-position b - a, as summarize gives it."""
    return summarize({k: Sb[k] - Sa[k] for k in STATS}, games, mask)


def unpaired(a, b):
    """b - a from two summaries."""
    out = {"n": [a["n"], b["n"]]}
    for k in STATS:
        if a[k]["mean"] is None or b[k]["mean"] is None:
            out[k] = {"mean": None, "se": None}
            continue
        se = (None if a[k]["se"] is None or b[k]["se"] is None
              else math.sqrt(a[k]["se"] ** 2 + b[k]["se"] ** 2))
        out[k] = {"mean": b[k]["mean"] - a[k]["mean"], "se": se}
    return out


def by_bucket(fn, plies):
    """{bucket label: fn(mask)} over PLY_BUCKETS."""
    return {lab: fn((plies >= lo) & (plies <= hi)) for lab, lo, hi in PLY_BUCKETS}


# ---------------------------------------------------------------- windows

def open_window(d, model_sha):
    """(meta, part paths, positions per part) of a finished window played by
    the net with sha256 model_sha; raises otherwise."""
    with open(os.path.join(d, "meta.json")) as fh:
        meta = json.load(fh)
    if meta.get("model_sha256") != model_sha:
        raise ValueError(f"{d}: played by {meta.get('model_sha256')}, not --model ({model_sha})")
    if "finished_utc" not in meta:
        raise ValueError(f"{d}: window not finished (meta.json has no finished_utc)")
    parts = sorted(glob.glob(os.path.join(d, "part_*.npz")))
    sizes = []
    for p in parts:
        with np.load(p) as z:
            sizes.append(int(z["ply"].shape[0]))
    if sum(sizes) != meta["positions"]:
        raise ValueError(f"{d}: parts hold {sum(sizes)} positions, meta.json says {meta['positions']}")
    return meta, parts, np.array(sizes, dtype=np.int64)


def open_windows(dirs, model_sha):
    """open_window over one directory or a list of batches of one window ->
    (meta, part paths, positions per part, game-id offset per part). Batches
    must agree on every meta.json arg except seed, out_dir and games; the pooled meta
    sums games, games_kept and positions, and lists the seeds when they differ."""
    dirs = [dirs] if isinstance(dirs, str) else list(dirs)
    metas, parts, sizes, base = [], [], [], []
    for b, d in enumerate(dirs):
        m, p, s = open_window(d, model_sha)
        metas.append(m)
        parts += p
        sizes.append(s)
        base += [b * BATCH_GAME_STRIDE] * len(p)
        if m["args"]["games"] > BATCH_GAME_STRIDE:
            raise ValueError(f"{d}: {m['args']['games']} games > BATCH_GAME_STRIDE")
    loose = ("seed", "out_dir", "games")
    first = {k: v for k, v in metas[0]["args"].items() if k not in loose}
    for d, m in zip(dirs[1:], metas[1:]):
        if {k: v for k, v in m["args"].items() if k not in loose} != first:
            raise ValueError(f"{d}: meta.json args differ from {dirs[0]} beyond seed, out_dir and games")
    meta = dict(metas[0], args=dict(metas[0]["args"]))
    if len(dirs) > 1:
        seeds = [m["args"]["seed"] for m in metas]
        meta["args"]["seed"] = seeds if len(set(seeds)) > 1 else seeds[0]
        meta["args"]["games"] = sum(m["args"]["games"] for m in metas)
        for k in ("games_kept", "positions"):
            meta[k] = sum(m[k] for m in metas)
        heads = sorted({m.get("git_head") or "" for m in metas})
        meta["git_head"] = heads[0] if len(heads) == 1 else ",".join(h[:7] for h in heads)
    return meta, parts, np.concatenate(sizes), np.array(base, dtype=np.int64)


def sample_positions(sizes, n, seed, eligible=None):
    """(part index, row) arrays of n positions drawn uniformly without
    replacement (default_rng(seed)), sorted; eligible: optional bool mask over
    the window's positions in part order."""
    total = int(sizes.sum())
    pool = np.arange(total) if eligible is None else np.nonzero(eligible)[0]
    if n > len(pool):
        raise ValueError(f"asked for {n} positions, the window has {len(pool)}")
    sel = np.sort(np.random.default_rng(seed).choice(pool, size=n, replace=False))
    starts = np.concatenate([[0], np.cumsum(sizes)])
    part = np.searchsorted(starts, sel, side="right") - 1
    return part, sel - starts[part]


def load_positions(parts, part_of, rows, with_games=False, game_base=None):
    """Records of the sampled positions, in sample order: dict of lists
    state (21,8,8) int8, idx int64, pi float32, ply, game (+ game_base of its
    part, from open_windows). with_games: also "history", per position the
    whole game's (states, idxs, pis, plies) up to and including it (for the
    replay)."""
    R = {k: [] for k in ("state", "idx", "pi", "ply", "game")}
    if with_games:
        R["history"] = []
    for j in np.unique(part_of):
        with np.load(parts[j]) as z:
            states, off, pidx, pprob = z["states"], z["pi_off"], z["pi_idx"], z["pi_prob"]
            ply, game = z["ply"], z["game"]
        for r in rows[part_of == j]:
            R["state"].append(states[r])
            R["idx"].append(pidx[off[r]:off[r + 1]].astype(np.int64))
            R["pi"].append(pprob[off[r]:off[r + 1]])
            R["ply"].append(int(ply[r]))
            R["game"].append(int(game[r]) + (0 if game_base is None else int(game_base[j])))
            if with_games:
                g = np.nonzero(game == game[r])[0]
                g = g[ply[g] <= ply[r]]
                if not np.array_equal(ply[g], np.arange(ply[r] + 1)):
                    raise ValueError(f"{parts[j]} game {game[r]}: plies are not 0..{ply[r]}")
                R["history"].append((states[g], [pidx[off[k]:off[k + 1]].astype(np.int64) for k in g],
                                     [pprob[off[k]:off[k + 1]] for k in g]))
    return R


def log_priors(model, states, idxs):
    """log prior (float64) per position over its stored legal-move indices,
    from one CPU forward per FORWARD_BATCH stored states."""
    out = []
    with torch.no_grad():
        for a in range(0, len(states), FORWARD_BATCH):
            x = torch.from_numpy(np.stack(states[a:a + FORWARD_BATCH])).float()
            flat = flatten_logits(model(x)[0])  # (B, 4672), from_sq * 73 + plane
            for j, idx in enumerate(idxs[a:a + FORWARD_BATCH]):
                out.append(torch.log_softmax(flat[j, torch.from_numpy(idx)].double(), 0).numpy())
    return out


def replay(history, temp_plies):
    """(board, uci moves) of the last record of one game's `history`
    (states, idxs, pis for plies 0..t), rebuilt from the start position: at
    every ply the move is the pi-supported legal move whose next state equals
    the stored one. Raises if a stored state or legal-move list disagrees with
    the replay, or a ply >= temp_plies did not play the argmax (ties by UCI)."""
    states, idxs, pis = history
    board, moves = chess.Board(), []
    for k in range(len(states)):
        if not np.array_equal(state_int8(board), states[k]):
            raise AssertionError(f"ply {k}: stored state differs from the replayed board {board.fen()}")
        legal, li = legal_flat_indices(board)
        if not np.array_equal(li, idxs[k]):
            raise AssertionError(f"ply {k}: stored legal-move indices differ from {board.fen()}")
        if k == len(states) - 1:
            return board, moves
        best = pis[k].max()
        rule = min((m for m, p in zip(legal, pis[k]) if p == best), key=lambda m: m.uci())
        cand = [m for m, p in zip(legal, pis[k]) if p > 0]
        cand.sort(key=lambda m: m != rule)  # the argmax first: right at every ply >= temp_plies
        played = None
        for m in cand:
            board.push(m)
            hit = np.array_equal(state_int8(board), states[k + 1])
            board.pop()
            if hit:
                played = m
                break
        if played is None:
            raise AssertionError(f"ply {k}: no pi-supported move reaches the next stored state")
        if k >= temp_plies and played != rule:
            raise AssertionError(f"ply {k} >= temp_plies: played {played.uci()}, argmax rule {rule.uci()}")
        board.push(played)
        moves.append(played.uci())
    raise AssertionError("empty history")


# ---------------------------------------------------------------- control searches

_W = {}


def _init_worker(model_path, settings):
    torch.set_num_threads(1)
    _W["model"] = play.load_model(model_path, "cpu")
    _W["settings"] = settings


def control_search(model, moves, seed, settings, sims):
    """Fresh-root run_search on the replayed board -> pi in legal_flat_indices order."""
    board = chess.Board()
    for u in moves:
        board.push_uci(u)
    root = run_search(model, board, "cpu", num_simulations=sims, c_puct=settings["c_puct"],
                      prior_temp=1.0, dirichlet_eps=settings["dirichlet_eps"],
                      dirichlet_alpha=settings["dirichlet_alpha"],
                      generator=torch.Generator().manual_seed(seed),
                      repetition_draws=settings["repetition_draws"])
    pi = root_visit_policy(root)
    legal, _ = legal_flat_indices(board)
    if set(pi) != set(legal):
        raise AssertionError(f"root moves differ from the legal moves in {board.fen()}")
    return np.array([pi[m] for m in legal], dtype=np.float64)


def _control_job(job):
    i, moves, seed = job
    return i, {s: control_search(_W["model"], moves, seed, _W["settings"], s) for s in CONTROL_SIMS}


def search_settings(meta):
    a = meta["args"]
    return {"c_puct": a["c_puct"], "dirichlet_eps": a["dirichlet_eps"],
            "dirichlet_alpha": a["dirichlet_alpha"], "repetition_draws": a["repetition_draws"] == "on"}


def run_control(model_path, R, meta, workers):
    """{sims: [pi per control position]} from the pool, in R's order."""
    settings = search_settings(meta)
    jobs = [(i, R["moves"][i], control_seed(i)) for i in range(len(R["moves"]))]
    with get_context("spawn").Pool(workers, initializer=_init_worker,
                                   initargs=(model_path, settings)) as pool:
        res = dict(pool.imap_unordered(_control_job, jobs, chunksize=4))
    return {s: [res[i][s] for i in range(len(jobs))] for s in CONTROL_SIMS}


# ---------------------------------------------------------------- main

def as_dirs(d):
    return [d] if isinstance(d, str) else list(d)


def dir_text(d):
    """A window's directory, or its first batch + the batch count."""
    ds = [os.path.relpath(os.path.abspath(x), REPO) for x in as_dirs(d)]
    return ds[0] if len(ds) == 1 else f"{ds[0]} + {len(ds) - 1} more batches"


def window_label(d, seen):
    lab = os.path.basename(os.path.dirname(os.path.normpath(as_dirs(d)[0])))
    while lab in seen:
        lab += "'"
    seen.add(lab)
    return lab


def analyse_window(model, d, model_sha, n):
    meta, parts, sizes, base = open_windows(d, model_sha)
    part_of, rows = sample_positions(sizes, n, SAMPLE_SEED)
    R = load_positions(parts, part_of, rows, game_base=base)
    S = stats_table(log_priors(model, R["state"], R["idx"]), [p.astype(np.float64) for p in R["pi"]], R["idx"])
    games, plies = np.array(R["game"]), np.array(R["ply"])
    a = meta["args"]
    info = {"dir": dir_text(d), "sims": a["sims"], "seed": a["seed"],
            "games": a["games"], "games_kept": meta["games_kept"], "positions": meta["positions"],
            "tree_reuse": a.get("tree_reuse"), "git_head": meta.get("git_head")}
    return {"info": info, "all": summarize(S, games),
            "by_ply": by_bucket(lambda m: summarize(S, games, m), plies)}, (S, games, plies)


def analyse_control(model, model_path, d, model_sha, n, workers):
    meta, parts, sizes, base = open_windows(d, model_sha)
    part_of, rows = sample_positions(sizes, n, CONTROL_SEED)
    R = load_positions(parts, part_of, rows, with_games=True, game_base=base)
    t0 = time.time()
    R["moves"] = [replay(h, meta["args"]["temp_plies"])[1] for h in R["history"]]
    t_replay = time.time() - t0
    logp = log_priors(model, R["state"], R["idx"])
    t0 = time.time()
    fresh = run_control(model_path, R, meta, workers)
    t_search = time.time() - t0
    games, plies = np.array(R["game"]), np.array(R["ply"])
    S = {"stored": stats_table(logp, [p.astype(np.float64) for p in R["pi"]], R["idx"])}
    for s in CONTROL_SIMS:
        S[f"fresh{s}"] = stats_table(logp, fresh[s], R["idx"])
    lo, hi = (f"fresh{s}" for s in CONTROL_SIMS)
    out = {"n": n, "seed": CONTROL_SEED, "settings": search_settings(meta),
           "stored_sims": meta["args"]["sims"], "stored_tree_reuse": meta["args"].get("tree_reuse"),
           "replay_s": round(t_replay, 1), "search_s": round(t_search, 1)}
    out["all"] = {k: summarize(v, games) for k, v in S.items()}
    out["all"][f"{hi}-{lo}"] = paired(S[lo], S[hi], games)
    out["all"][f"stored-{hi}"] = paired(S[hi], S["stored"], games)
    out["by_ply"] = by_bucket(lambda m: {**{k: summarize(v, games, m) for k, v in S.items()},
                                         f"{hi}-{lo}": paired(S[lo], S[hi], games, m)}, plies)
    return out


def git_short():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True, cwd=REPO).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def run(a):
    torch.set_num_threads(a.workers)
    t0, load0 = time.time(), os.getloadavg()
    sha = sha256_file(a.model)
    model = play.load_model(a.model, "cpu")
    out = {"config": {"date": datetime.datetime.now().isoformat(timespec="seconds"), "head": git_short(),
                      "model": os.path.relpath(os.path.abspath(a.model), REPO), "model_sha256": sha,
                      "n": a.n, "sample_seed": SAMPLE_SEED, "n_control": a.n_control,
                      "workers": a.workers, "loadavg_start": load0},
           "windows": {}}
    seen, deep_label, raw = set(), None, {}
    for d in [a.deep] + a.base:
        lab = window_label(d, seen)
        deep_label = deep_label or lab
        out["windows"][lab], raw[lab] = analyse_window(model, d, sha, a.n)
        print(f"  {lab}: {a.n} positions, {time.time() - t0:.0f} s", flush=True)
    W = out["windows"]
    out["deep_minus_base"] = {
        f"{deep_label}-{b}": {"all": unpaired(W[b]["all"], W[deep_label]["all"]),
                              "by_ply": {lab: unpaired(W[b]["by_ply"][lab], W[deep_label]["by_ply"][lab])
                                         for lab, _, _ in PLY_BUCKETS}}
        for b in W if b != deep_label}
    if a.n_control:
        out["control"] = analyse_control(model, a.model, a.deep, sha, a.n_control, a.workers)
        print(f"  control: {a.n_control} positions, {time.time() - t0:.0f} s", flush=True)
    out["config"].update(wall_s=round(time.time() - t0, 1), loadavg_end=os.getloadavg())
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "pi_vs_prior.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    md = write_md(out, deep_label)
    with open(os.path.join(a.out, "pi_vs_prior.md"), "w") as fh:
        fh.write(md)
    print(md)


# ---------------------------------------------------------------- report

def ms(d, k=3, sign=False):
    if d is None or d.get("mean") is None:
        return "—"
    se = "—" if d.get("se") is None else f"{d['se']:.{k}f}"
    return f"{d['mean']:{'+' if sign else ''}.{k}f} ± {se}"


MAIN_COLS = [("differs", "π argmax ≠ prior top-1"), ("kl", "KL(π‖prior)"), ("h_pi", "H(π)"),
             ("h_prior", "H(prior)")]
MASS_COLS = [(f"{w}_{b}", f"{'π' if w == 'pi' else w} r{b}") for b, _, _ in BANDS for w in ("pi", "prior")]
RANK_COLS = [(f"rank_{b}", b) for b, _, _ in RANK_BINS]


def table(L, head, rows, cols, k=3, sign=False):
    """rows: [(label cells..., summary)]; cols: [(stat, header)]. A row with
    a label starting with Δ (a difference) is signed."""
    L += ["| " + " | ".join(head + [h for _, h in cols]) + " |",
          "|" + "---|" * (len(head) + len(cols))]
    for *labels, s in rows:
        sg = sign or any(str(x).startswith("Δ") for x in labels)
        L.append("| " + " | ".join([str(x) for x in labels] + [ms(s[c], k, sg) for c, _ in cols]) + " |")
    L.append("")


def diff_tables(L, head, rows):
    """Every STATS difference of `rows`, signed, in three tables."""
    for cols in (MAIN_COLS, RANK_COLS, MASS_COLS):
        table(L, head, rows, cols, k=4 if cols is MASS_COLS else 3, sign=True)


def expectation_lines(C):
    """Plan §5's expectation, first in the report: the share of pi argmax !=
    prior top-1 is higher at 800 than at 100 sims on the same positions.
    Direction and uncertainty are stated separately; no threshold is added."""
    lo, hi = (f"fresh{s}" for s in CONTROL_SIMS)
    a, b = CONTROL_SIMS
    d = C["all"][f"{hi}-{lo}"]["differs"]
    L = ["## Plan §5 expectation", "",
         f"Expectation: on the same positions, the share of π argmax ≠ prior top-1 is higher at {b} sims "
         f"than at {a} sims."]
    if d["mean"] is None:
        return L + ["Observed: not available (no control positions).", ""]
    if d["se"] is None:
        dist = "SE not available"
    elif d["se"] == 0:
        dist = "SE 0: the distance in SE is undefined"
    else:
        dist = f"{d['mean'] / d['se']:+.1f} SE from 0"
    higher = d["mean"] > 0
    L.append(f"Observed: fresh {b} − fresh {a} = {ms(d, 3, True)} ({dist}). **Direction: "
             f"{'higher' if higher else 'NOT higher'}.**")
    if not higher:
        L.append("Deeper search does not move π away from the prior here, so Q2 is unlikely to differ from "
                 "gens 04–08 (plan §5).")
    return L + [""]


def write_md(out, deep):
    c, W = out["config"], out["windows"]
    L = [f"# Self-play π vs gen_03's prior: 800 vs 100 sims (tasks/todo_deep_selfplay.md §3)", "",
         f"{c['date']}, HEAD {c['head']}, model {c['model']} (sha {c['model_sha256'][:12]}). "
         f"{c['n']} positions per window (default_rng({c['sample_seed']}), uniform over its positions). "
         f"Prior = the model's policy on the stored states, softmax over the stored legal moves. "
         f"Mean ± game-clustered SE. Wall {c['wall_s']:.0f} s, {c['workers']} workers, load avg "
         f"{c['loadavg_start'][0]:.1f} → {c['loadavg_end'][0]:.1f}.", "",
         "Conventions. Prior ranks: descending prior, ties by flat index. π argmax ≠ prior top-1: a π tie "
         "counts as agreement when the prior top-1 is among the tied maxima. Argmax rank: the best prior rank "
         "among the π maxima, so rank 1 = 1 − (π argmax ≠ prior top-1); the engine (pick_move) would take "
         "the smallest-UCI maximum, which is the move the earlier π-rank study ranked. Mass r1 / r2 / r3-10 / "
         "r11+: π or prior mass on the moves of that prior rank. Ply buckets use the recorder's 0-based ply: "
         "1-30 = ply 0-29 (the temperature phase), 31-80 = ply 30-79, 81+ = ply 80 and up.", "",
         "| window | dir | sims | seed | games kept | positions | tree reuse | git |",
         "|---|---|---|---|---|---|---|---|"]
    for lab, w in W.items():
        i = w["info"]
        L.append(f"| {lab} | {i['dir']} | {i['sims']} | {i['seed']} | {i['games_kept']} | "
                 f"{i['positions']} | {i['tree_reuse']} | {(i['git_head'] or '')[:7]} |")
    L.append("")
    if "control" in out:
        L += expectation_lines(out["control"])

    L += ["## Overall", ""]
    table(L, ["window", "sims", "n (games)"],
          [(lab, w["info"]["sims"], f"{w['all']['n']} ({w['all']['games']})", w["all"]) for lab, w in W.items()],
          MAIN_COLS)
    L += ["Prior rank of the π argmax (share of positions):", ""]
    table(L, ["window"], [(lab, w["all"]) for lab, w in W.items()], RANK_COLS)
    L += ["π mass and prior mass by prior rank:", ""]
    table(L, ["window"], [(lab, w["all"]) for lab, w in W.items()], MASS_COLS, k=4)
    L += ["Differences, deep − base (unpaired; different positions):", ""]
    diff_tables(L, ["pair"], [(p, d["all"]) for p, d in out["deep_minus_base"].items()])

    L += ["## By ply bucket", ""]
    rows = [(lab, w_lab, f"{w['by_ply'][lab]['n']} ({w['by_ply'][lab]['games']})", w["by_ply"][lab])
            for lab, _, _ in PLY_BUCKETS for w_lab, w in W.items()]
    table(L, ["plies", "window", "n (games)"], rows, MAIN_COLS)
    L += ["Prior rank of the π argmax, by ply bucket:", ""]
    table(L, ["plies", "window"], [r[:2] + r[3:] for r in rows], RANK_COLS)
    L += ["π mass and prior mass by prior rank, by ply bucket:", ""]
    table(L, ["plies", "window"], [r[:2] + r[3:] for r in rows], MASS_COLS, k=4)
    rows = [(lab, p, d["by_ply"][lab]) for lab, _, _ in PLY_BUCKETS for p, d in out["deep_minus_base"].items()]
    L += ["Deep − base by ply bucket (unpaired):", ""]
    diff_tables(L, ["plies", "pair"], rows)

    if "control" in out:
        C = out["control"]
        lo, hi = (f"fresh{s}" for s in CONTROL_SIMS)
        st = C["settings"]
        L += [f"## Same-position control ({C['n']} positions of {deep}, default_rng({C['seed']}))", "",
              f"Fresh-root run_search on the replayed board, c_puct {st['c_puct']}, Dirichlet eps "
              f"{st['dirichlet_eps']} alpha {st['dirichlet_alpha']}, repetition draws "
              f"{'on' if st['repetition_draws'] else 'off'}, seed 1_000_003·i + 7 for both sims (same root "
              f"noise). stored = the window's own π ({C['stored_sims']} sims, tree reuse "
              f"{C['stored_tree_reuse']}). Paired rows: per-position "
              f"difference. Replay {C['replay_s']:.0f} s, searches {C['search_s']:.0f} s.", ""]
        a, b = CONTROL_SIMS
        names = {"stored": "stored", lo: f"fresh {a}", hi: f"fresh {b}",
                 f"{hi}-{lo}": f"Δ fresh {b} − fresh {a} (paired)", f"stored-{hi}": f"Δ stored − fresh {b} (paired)"}
        keys = ["stored", lo, hi, f"{hi}-{lo}", f"stored-{hi}"]
        table(L, ["search"], [(names[k], C["all"][k]) for k in keys], MAIN_COLS)
        L += ["Prior rank of the π argmax:", ""]
        table(L, ["search"], [(names[k], C["all"][k]) for k in keys], RANK_COLS)
        L += ["π mass and prior mass by prior rank (the prior is the same in every row):", ""]
        table(L, ["search"], [(names[k], C["all"][k]) for k in keys], MASS_COLS, k=4)
        rows = [(lab, names[k], f"{C['by_ply'][lab][k]['n']}", C["by_ply"][lab][k])
                for lab, _, _ in PLY_BUCKETS for k in ("stored", lo, hi, f"{hi}-{lo}")]
        L += ["Control by ply bucket:", ""]
        table(L, ["plies", "search", "n"], rows, MAIN_COLS)
        L += ["Control by ply bucket, prior rank of the π argmax:", ""]
        table(L, ["plies", "search"], [r[:2] + r[3:] for r in rows], RANK_COLS)
        L += ["Control by ply bucket, π mass and prior mass by prior rank:", ""]
        table(L, ["plies", "search"], [r[:2] + r[3:] for r in rows], MASS_COLS, k=4)
    return "\n".join(L)


# ---------------------------------------------------------------- self-test
#
# pi_rank_profile (runs/default/expert_iter/head_diag_gen08) is the earlier
# measurement of this quantity at 100 sims, but on positions of the head
# round-robin MATCH games (positions.json), not of a self-play window, with a
# fresh root (no tree reuse). Its rows therefore are not a subset of any
# window. Measured 2026-10-12 on the gen_08 window (played by gen_03): differs
# 0.204 +/- 0.003 on the default 20,000-position sample (Codex review), and
# 0.185 / 0.172 +/- 0.006 on 4,000 positions with ply >= 10 (seeds 0 / 5);
# a fresh-root 100-sim re-search of 400 such positions (seed 11) gave 0.212 +/- 0.020.
# The rows give 0.328 (gen_03/selfplay: gen_03's search) and 0.321
# (gen_08/selfplay: gen_08's search). So the self-test reproduces that study ON ITS
# OWN positions and seeds, per position, for both its gen_03 and gen_08
# self-play rows, and checks the window path (record format, replay, prior)
# separately on gen_08-window positions.

EI = os.path.join(REPO, "runs/default/expert_iter")
REF_MODELS = {"gen_03/selfplay": os.path.join(EI, "gen_03/model.pth"),
              "gen_08/selfplay": os.path.join(EI, "gen_08/model.pth")}
REF_POSITIONS = os.path.join(EI, "head_diag_gen08/positions.json")
REF_ROWS = os.path.join(EI, "head_diag_gen08/pi_rank_profile_rows.json")
REF_SETTINGS = {"c_puct": 1.5, "dirichlet_eps": 0.25, "dirichlet_alpha": 0.3, "repetition_draws": True}
REF_SIMS = 100
REF_BANDS = {"1": [0], "2": [1], "3-10": [2, 3, 4], "11+": [5]}  # this module's bands as pi_rank_profile columns
REF_WINDOW = os.path.join(EI, "gen_08/selfplay")
BATCH_WINDOW = os.path.join(EI, "gen_07/selfplay")  # a second "batch": same args as REF_WINDOW but seed
TEST_BATCH_N = 2000
TEST_N, TEST_CONTROL_N = 50, 3
MIN_EQUAL = 0.9  # share of positions whose search result must match the saved row
                 # (eager vs frozen net and the pi-tie rule may flip a few)


def check_reproduction(S, ref, label, prior_tol=1e-3):
    """Raise unless S (stats_table of the reference positions) matches the
    saved pi_rank_profile records `ref` (one per position): every prior band
    mass and prior entropy within prior_tol (the prior is deterministic), and
    in >= MIN_EQUAL of the positions the same differs flag and the same pi
    band masses (within 1e-9)."""
    n = len(ref)
    bad = []
    d_prior = max(max(abs(S[f"prior_{b}"][i] - sum(r["prior"][c] for c in cols))
                      for b, cols in REF_BANDS.items()) for i, r in enumerate(ref))
    d_h = max(abs(S["h_prior"][i] - r["h_prior"]) for i, r in enumerate(ref))
    if d_prior > prior_tol or d_h > prior_tol:
        bad.append(f"prior: max |Δ band mass| {d_prior:.2e}, max |Δ H(prior)| {d_h:.2e} > {prior_tol:.0e}")
    same_flag = np.mean([S["differs"][i] == float(r["rank"] != 1) for i, r in enumerate(ref)])
    same_pi = np.mean([all(abs(S[f"pi_{b}"][i] - sum(r["pi"][c] for c in cols)) < 1e-9
                           for b, cols in REF_BANDS.items()) for i, r in enumerate(ref)])
    if same_flag < MIN_EQUAL or same_pi < MIN_EQUAL:
        bad.append(f"search: differs equal in {same_flag:.2f}, pi bands equal in {same_pi:.2f} "
                   f"of {n} positions (need {MIN_EQUAL})")
    if bad:
        raise AssertionError(f"{label} not reproduced:\n  " + "\n  ".join(bad))
    return same_flag, same_pi, max(d_prior, d_h)


def reference_inputs(model, positions):
    """(boards, log priors, flat indices, fresh-root pi) for the reference
    positions: pi_rank_profile's self-play search (REF_SETTINGS, REF_SIMS,
    seed 1_000_003 * i + 7 = control_seed(i)) through control_search."""
    boards = []
    for p in positions:
        b = chess.Board()
        for u in p["moves"]:
            b.push_uci(u)
        boards.append(b)
    logps, idxs, pis = [], [], []
    for i, (b, (priors, _)) in enumerate(zip(boards, policy_value_eval_batch(model, boards, "cpu"))):
        legal, idx = legal_flat_indices(b)
        logps.append(np.log(np.array([priors[m] for m in legal], dtype=np.float64)))
        idxs.append(idx)
        pis.append(control_search(model, positions[i]["moves"], control_seed(i), REF_SETTINGS, REF_SIMS))
    return boards, logps, idxs, pis


def check_prior_identity(logps, boards, model, tol=1e-4):
    """Raise unless the stored-state prior equals policy_value_eval_batch's
    prior on the replayed board (same move order), within tol. -> max |Δ|."""
    worst = 0.0
    for i, ((priors, _), lp, b) in enumerate(zip(policy_value_eval_batch(model, boards, "cpu"), logps, boards)):
        legal, _ = legal_flat_indices(b)
        if list(priors) != legal:
            raise AssertionError(f"position {i}: search prior's move order differs from the stored order")
        d = float(np.abs(np.array(list(priors.values())) - np.exp(lp)).max())
        if d > tol:
            raise AssertionError(f"position {i}: stored-state prior differs by {d:.2e} > {tol:.0e} in {b.fen()}")
        worst = max(worst, d)
    return worst


def expect_raise(fn, what):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError(f"dirty check did not raise: {what}")


def swap_top_bottom(logps):
    out = []
    for lp in logps:
        lp = lp.copy()
        o = np.argsort(-lp)
        lp[o[0]], lp[o[-1]] = lp[o[-1]], lp[o[0]]
        out.append(lp)
    return out


def test_synthetic():
    lp = np.log(np.array([0.5, 0.3, 0.2]))
    idx = np.array([7, 3, 5])
    s = position_stats(lp, np.exp(lp), idx)
    assert s["differs"] == 0 and abs(s["kl"]) < 1e-12 and s["rank_1"] == 1 and abs(s["pi_1"] - 0.5) < 1e-12, s
    s = position_stats(lp, np.array([0.0, 1.0, 0.0]), idx)
    assert s["differs"] == 1 and s["rank_2"] == 1 and abs(s["kl"] + math.log(0.3)) < 1e-12 and s["h_pi"] == 0, s
    s = position_stats(lp, np.array([0.5, 0.0, 0.5]), idx)  # tie that includes the prior top-1
    assert s["differs"] == 0 and s["rank_1"] == 1 and abs(s["pi_3-10"] - 0.5) < 1e-12, s
    s = position_stats(np.log(np.array([0.4, 0.4, 0.2])), np.array([0.0, 1.0, 0.0]), np.array([9, 2, 4]))
    assert s["differs"] == 0, "prior tie: flat index 2 is rank 1"
    for b in (s, position_stats(lp, np.array([0.2, 0.2, 0.6]), idx)):
        assert abs(sum(b[f"pi_{n}"] for n, _, _ in BANDS) - 1) < 1e-12
        assert sum(b[f"rank_{n}"] for n, _, _ in RANK_BINS) == 1
    x, g = np.array([1.0, 2.0, 4.0, 7.0]), np.arange(4)
    assert abs(cluster_se(x, g) - x.std(ddof=1) / 2) < 1e-12, "singletons: classical SE"
    assert cluster_se(np.repeat(x, 2), np.repeat(g, 2)) > np.repeat(x, 2).std(ddof=1) / math.sqrt(8)
    try:
        expect_raise(lambda: None, "a clean call")
    except AssertionError:
        pass
    else:
        raise AssertionError("expect_raise accepted a call that did not raise")


def self_test():
    torch.set_num_threads(1)  # light: the test may run beside self-play
    test_synthetic()

    # 1. pi_rank_profile reproduced on its own first TEST_N positions, both rows
    with open(REF_POSITIONS) as fh:
        positions = json.load(fh)[:TEST_N]
    with open(REF_ROWS) as fh:
        rows = json.load(fh)[:TEST_N]
    if [r["i"] for r in rows] != list(range(TEST_N)):
        raise AssertionError("pi_rank_profile_rows.json is not in position order")
    done = []
    for key, path in REF_MODELS.items():
        net = play.load_model(path, "cpu")
        _, logps, idxs, pis = reference_inputs(net, positions)
        ref = [r[key] for r in rows]
        flag, same_pi, d = check_reproduction(stats_table(logps, pis, idxs), ref, key)
        done.append(f"{key} differs equal {flag:.2f}, pi bands equal {same_pi:.2f}, prior |Δ| {d:.0e}")
        if key == "gen_03/selfplay":  # dirty: a wrong prior, and pi moved to the prior's last rank
            expect_raise(lambda: check_reproduction(stats_table(swap_top_bottom(logps), pis, idxs), ref, key),
                         "prior with top and bottom swapped")
            worst = [np.eye(len(lp))[np.argmin(lp)] for lp in logps]
            expect_raise(lambda: check_reproduction(stats_table(logps, worst, idxs), ref, key),
                         "pi on the prior's last rank")

    # 2. the window path on TEST_N gen_08-window positions: replay, stored-state prior
    model = play.load_model(REF_MODELS["gen_03/selfplay"], "cpu")
    meta, parts, sizes = open_window(REF_WINDOW, sha256_file(REF_MODELS["gen_03/selfplay"]))
    part_of, prow = sample_positions(sizes, TEST_N, SAMPLE_SEED)
    R = load_positions(parts, part_of, prow, with_games=True)
    temp = meta["args"]["temp_plies"]
    boards = [replay(h, temp)[0] for h in R["history"]]
    logp = log_priors(model, R["state"], R["idx"])
    d_prior = check_prior_identity(logp, boards, model)
    expect_raise(lambda: check_prior_identity(swap_top_bottom(logp), boards, model),
                 "stored-state prior with top and bottom swapped")
    k = int(np.argmax([len(h[0]) for h in R["history"]]))  # the longest history
    st, ix, pv = R["history"][k]
    st = st.copy()
    st[len(st) // 2] = np.flip(st[len(st) // 2], axis=1)
    expect_raise(lambda: replay((st, ix, pv), temp), "a mirrored stored state")

    # 3. control path: same seed -> same search
    settings = search_settings(meta)
    for i in range(TEST_CONTROL_N):
        moves = [m.uci() for m in boards[i].move_stack]
        a = control_search(model, moves, control_seed(i), settings, CONTROL_SIMS[0])
        b = control_search(model, moves, control_seed(i), settings, CONTROL_SIMS[0])
        assert np.array_equal(a, b) and abs(a.sum() - 1) < 1e-9 and len(a) == len(R["idx"][i]), (i, a, b)
    # 4. a window in batches: gen_07 + gen_08 differ only in seed and out_dir, so they pool
    n_batches = check_batches(sha256_file(REF_MODELS["gen_03/selfplay"]))
    print(f"PASS pi_vs_prior self-test: pi_rank_profile reproduced on its first {TEST_N} positions "
          f"({'; '.join(done)}); {TEST_N} gen_08-window positions replayed exactly, stored-state prior == "
          f"search prior (max |Δ| {d_prior:.0e}); 5 dirty inputs raised; control search deterministic per seed; "
          f"{n_batches} batches pooled with distinct game ids",
          flush=True)


def check_batches(sha):
    """open_windows on one dir == open_window; on two batches (gen_07, gen_08 windows): sizes and
    positions add up, the second batch's games carry the offset, a game key never spans two
    batches, and batches whose args differ beyond seed / out_dir / games raise. -> number of batches."""
    meta1, parts1, sizes1 = open_window(REF_WINDOW, sha)
    m, p, s, base = open_windows(REF_WINDOW, sha)
    assert p == parts1 and np.array_equal(s, sizes1) and not base.any() and m == meta1
    dirs = [BATCH_WINDOW, REF_WINDOW]
    m, p, s, base = open_windows(dirs, sha)
    n0 = len(open_window(BATCH_WINDOW, sha)[1])
    assert m["positions"] == int(s.sum()) == open_window(BATCH_WINDOW, sha)[0]["positions"] + meta1["positions"]
    assert m["args"]["seed"] == [700, 800] and list(base) == [0] * n0 + [BATCH_GAME_STRIDE] * len(parts1), m["args"]["seed"]
    part_of, rows = sample_positions(s, TEST_BATCH_N, SAMPLE_SEED)
    R = load_positions(p, part_of, rows, game_base=base)
    games, batch = np.array(R["game"]), (part_of >= n0).astype(int)
    assert np.array_equal(games // BATCH_GAME_STRIDE, batch), "game key does not carry its batch"
    raw = games % BATCH_GAME_STRIDE
    assert len(set(zip(batch, raw))) == len(set(games)) > len(set(raw)), \
        "the offset changes nothing: the test sample has no game id shared by both batches"
    real = open_window

    def other_sims(d, model_sha):
        mm, pp, ss = real(d, model_sha)
        return (dict(mm, args=dict(mm["args"], sims=mm["args"]["sims"] * 8)) if d == REF_WINDOW else mm), pp, ss
    globals()["open_window"] = other_sims  # open_windows looks it up at call time
    try:
        open_windows(dirs, sha)
    except ValueError:
        pass
    else:
        raise AssertionError("dirty check did not raise: batches whose sims differ")
    finally:
        globals()["open_window"] = real
    return len(dirs)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", help="the net that played every window (gen_03)")
    ap.add_argument("--deep", nargs="+", help="the 800-sim self-play window directory, or its batches")
    ap.add_argument("--base", nargs="+", default=[], help="100-sim window directories")
    ap.add_argument("--n", type=int, default=20000, help="positions per window")
    ap.add_argument("--n-control", type=int, default=1000, help="same-position control size (0 = skip)")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--test", action="store_true", help="self-test only")
    a = ap.parse_args(argv)
    if not a.test and not (a.model and a.deep and a.base):
        ap.error("--model, --deep and --base are required (or --test)")
    return a


def main(argv=None):
    a = parse_args(argv)
    if a.test:
        self_test()
    else:
        run(a)


if __name__ == "__main__":
    sys.exit(main())
