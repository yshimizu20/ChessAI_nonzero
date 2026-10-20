"""Completed-Q policy target (Gumbel MuZero, Danihelka et al. 2022) for a self-play dir.

Reads a selfplay_gen output dir recorded with --store-q on (parts carry pi_n, the
root visits, and pi_q, the root Q from the side to move, NaN where unvisited) and
writes a copy whose pi_prob is the completed-Q target instead of the visit shares:

    target(a) = softmax( log prior(a) + sigma(Qc(a)) )
    Qc(a)     = Q(a) if N(a) > 0 else v_mix
    v_mix     = (v + sum_b N(b) / sum_{N(b)>0} p(b) * sum_{N(b)>0} p(b) Q(b)) / (1 + sum_b N(b))
    sigma(q)  = (c_visit + max_b N(b)) * c_scale * (q + 1) / 2

prior p and root value v come from the generator net (--model) on the stored
states (prior temperature 1, no noise). Q is mapped from [-1, 1] to [0, 1] by a
fixed affine map (no min-max rescale). Every other array is copied unchanged, so
expert_train reads the output dir like any recorder dir.

    python -m chess_engine.cq_target --model <generator.pth> --src <selfplay dir> \\
        --out <new dir> [--c-visit 50] [--c-scale 0.1] [--device mps]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

import play
from chess_engine.selfplay_gen import write_part
from chess_engine.utils.fileio import save_json
from chess_engine.utils.moves import flatten_logits


def _seg(op, x, off):
    return op.reduceat(x, off[:-1]) if len(off) > 1 else np.zeros(0, dtype=x.dtype)


def completed_q_target(off, logp, n, q, v, c_visit=50.0, c_scale=0.1):
    """Completed-Q target per ragged row. off (R+1,) int64 row offsets; logp,
    n, q per entry (log prior, visits, Q with NaN where n == 0); v (R,) root
    value. -> (M,) float64 target, each row summing to 1."""
    off = np.asarray(off, dtype=np.int64)
    lens = np.diff(off)
    if (lens <= 0).any():
        raise ValueError(f"{int((lens <= 0).sum())} row(s) with no legal move")
    logp = np.asarray(logp, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    vis = n > 0
    if np.isnan(q[vis]).any() or not np.isnan(q[~vis]).all():
        raise ValueError("q must be finite exactly where n > 0")
    row = np.repeat(np.arange(len(lens)), lens)
    p = np.exp(logp)
    n_tot = _seg(np.add, n, off)
    n_max = _seg(np.maximum, n, off)
    p_vis = _seg(np.add, np.where(vis, p, 0.0), off)
    pq_vis = _seg(np.add, np.where(vis, p * np.nan_to_num(q), 0.0), off)
    weighted = np.divide(pq_vis, p_vis, out=np.zeros_like(pq_vis), where=p_vis > 0)
    v_mix = (np.asarray(v, dtype=np.float64) + n_tot * weighted) / (1.0 + n_tot)
    qc = np.where(vis, np.nan_to_num(q), v_mix[row])
    logits = logp + (c_visit + n_max[row]) * c_scale * (qc + 1.0) / 2.0
    e = np.exp(logits - _seg(np.maximum, logits, off)[row])
    return e / _seg(np.add, e, off)[row]


def prior_and_value(model, states, off, idx, device, batch=1024):
    """(log prior per pi entry, root value per row) from `model` on int8 states."""
    lens = np.diff(off)
    row = np.repeat(np.arange(len(lens)), lens)
    logp = np.empty(len(idx), dtype=np.float64)
    v = np.empty(len(lens), dtype=np.float64)
    with torch.no_grad():
        for a in range(0, len(lens), batch):
            b = min(a + batch, len(lens))
            policy, value = model(torch.from_numpy(states[a:b]).float().to(device))
            flat = flatten_logits(policy).float().cpu().numpy()
            v[a:b] = value.squeeze(1).float().cpu().numpy()
            s, t = off[a], off[b]
            lg = flat[row[s:t] - a, idx[s:t].astype(np.int64)].astype(np.float64)
            r = row[s:t] - a
            o = off[a:b + 1] - s
            m = np.maximum.reduceat(lg, o[:-1])
            ex = np.exp(lg - m[r])
            logp[s:t] = lg - m[r] - np.log(np.add.reduceat(ex, o[:-1]))[r]
    return logp, v


def convert(model, model_path, src, out, device, c_visit, c_scale):
    meta = json.load(open(os.path.join(src, "meta.json")))
    if not meta.get("finished_utc"):
        raise SystemExit(f"{src}: recorder did not finish")
    os.makedirs(out, exist_ok=False)
    parts = sorted(glob.glob(os.path.join(src, "part_*.npz")))
    for k, path in enumerate(parts):
        with np.load(path) as f:
            arrays = {key: f[key] for key in f.files}
        if "pi_n" not in arrays:
            raise SystemExit(f"{path} has no pi_n/pi_q: record with --store-q on")
        off, idx = arrays["pi_off"], arrays["pi_idx"]
        logp, v = prior_and_value(model, arrays["states"], off, idx, device)
        target = completed_q_target(off, logp, arrays["pi_n"], arrays["pi_q"], v, c_visit, c_scale)
        lens = np.diff(off)
        tv = float(np.abs(target - arrays["pi_prob"].astype(np.float64)).sum() / 2 / max(1, len(lens)))
        arrays["pi_prob"] = target.astype(np.float32)
        write_part(arrays, os.path.join(out, os.path.basename(path)))
        print(f"{k + 1}/{len(parts)} {os.path.basename(path)}: {len(lens)} positions, "
              f"mean TV(target, visits) {tv:.4f}", flush=True)
    meta["cq_target"] = {"src": os.path.abspath(src), "generator": os.path.abspath(model_path),
                         "c_visit": c_visit, "c_scale": c_scale, "q_map": "affine [-1,1]->[0,1]"}
    save_json(meta, os.path.join(out, "meta.json"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="the generator net of --src")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--c-visit", type=float, default=50.0)
    p.add_argument("--c-scale", type=float, default=0.1)
    p.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    a = p.parse_args(argv)
    model = play.load_model(a.model, torch.device(a.device))
    model.eval()
    convert(model, a.model, a.src, a.out, torch.device(a.device), a.c_visit, a.c_scale)
    return 0


if __name__ == "__main__":
    sys.exit(main())
