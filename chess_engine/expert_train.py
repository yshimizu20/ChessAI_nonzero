"""Expert-iteration trainer: fit BOTH heads to self-play search targets.

Plan: tasks/todo_expert_iteration.md §5 in the main checkout. Starting from
the current best full ChessModel, train the policy head toward the recorded
MCTS visit distribution pi and the value head toward the game outcome z
(side-to-move), on the parts written by chess_engine/selfplay_gen.py. This is
ordinary supervised training (BatchNorm in train mode), not on-policy RL.

    loss = -sum(pi * log softmax_legal(policy)) + (tanh(value) - z)^2

Usage:
    python -m chess_engine.expert_train --model <best.pth> \\
        --data <gen_N/selfplay> [<gen_N-1/selfplay> ...] --out <gen_N/model.pth> \\
        [--epochs 8] [--batch 1024] [--lr 1e-4] [--wd 1e-4] [--holdout-frac 0.05] \\
        [--patience 2] [--seed 0] [--device mps]

Holdout is split by GAME, keyed by (recorder seed, game index), so a game is
on the same side of the split in every generation whose window contains it.
Each epoch ends with a holdout evaluation (eval mode); the best epoch by
holdout_policy_ce + holdout_value_mse is kept (epoch 0 = the start net, so a
run that never improves writes the start weights back, best_epoch 0).

Writes <out> (state_dict, loadable by play.load_model), <out stem>.meta.json
and train.report.json beside <out>. Refuses if any of them exists.

Exit codes: 0 done, 1 refused, 2 non-finite loss (<out stem>.error.pth saved).
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

import play
from chess_engine.model.model import is_policy_only
from chess_engine.policy_metrics import build_probe, masked_log_probs, policy_drift
from chess_engine.utils.fileio import (_fsync_dir, _under_saved_models, cpu_state_dict,
                                       git_head, sha256_file)
from chess_engine.utils.moves import N_MOVES, flatten_logits

HOLDOUT_BUCKETS = 10_000


def fail(msg):
    print(f"expert_train: {msg}", file=sys.stderr)
    return 1


def publish_exclusive(write, path):
    """write(fileobj) to a temp file beside `path`, then hard-link it in:
    atomic, and fails with FileExistsError instead of replacing anything."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
        _fsync_dir(os.path.dirname(os.path.abspath(path)))
    finally:
        os.unlink(tmp)


def _torch_writer(obj):
    return lambda f: torch.save(obj, f)


def _json_writer(obj):
    return lambda f: f.write((json.dumps(obj, indent=2) + "\n").encode())


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class Data:
    states: torch.Tensor    # (n,21,8,8) int8, CPU
    z: torch.Tensor         # (n,) float32
    pi_off: torch.Tensor    # (n+1,) int64 into pi_idx / pi_prob
    pi_idx: torch.Tensor    # (m,) int16 canonical flat index
    pi_prob: torch.Tensor   # (m,) float32 visit fraction
    holdout: torch.Tensor   # (n,) bool
    game_key: np.ndarray    # (n,) int64 = data dir index * 2**32 + game
    sources: list           # one dict per --data dir (path + recorder meta totals)


def holdout_games(recorder_seed, games, frac):
    """Bool per game id: in the holdout. Deterministic in (recorder seed, game)."""
    cut = round(frac * HOLDOUT_BUCKETS)
    return np.array([int.from_bytes(hashlib.blake2b(f"{recorder_seed}:{int(g)}".encode(),
                                                    digest_size=8).digest(), "big")
                     % HOLDOUT_BUCKETS < cut for g in games], dtype=bool)


def read_data_meta(data_dir):
    """The recorder's meta.json, or raise ValueError if the run did not finish."""
    path = os.path.join(data_dir, "meta.json")
    if not os.path.isfile(path):
        raise ValueError(f"{data_dir} has no meta.json")
    with open(path) as f:
        meta = json.load(f)
    if not meta.get("finished_utc"):
        raise ValueError(f"{path} lacks finished_utc: the recorder did not finish")
    return meta


def load_data(data_dirs, holdout_frac):
    states, z, off, idx, prob, holdout, game_key, sources = [], [], [], [], [], [], [], []
    seeds, m_total = set(), 0
    for d_i, data_dir in enumerate(data_dirs):
        meta = read_data_meta(data_dir)
        seed = meta["args"]["seed"]
        if seed in seeds:
            raise ValueError(f"two --data dirs share recorder seed {seed}: same games twice?")
        seeds.add(seed)
        parts = sorted(glob.glob(os.path.join(data_dir, "part_*.npz")))
        n_expected = meta["args"]["games"] // meta["args"]["chunk"]
        if len(parts) != n_expected:
            raise ValueError(f"{data_dir}: {len(parts)} parts, meta expects {n_expected}")
        n_dir = 0
        for path in parts:
            with np.load(path) as part:
                n = len(part["z"])
                if n == 0:
                    continue
                states.append(part["states"])
                z.append(part["z"].astype(np.float32))
                off.append(part["pi_off"][1:] + m_total)
                idx.append(part["pi_idx"])
                prob.append(part["pi_prob"])
                m_total += int(part["pi_off"][-1])
                games = part["game"].astype(np.int64)
                uniq, inv = np.unique(games, return_inverse=True)
                holdout.append(holdout_games(seed, uniq, holdout_frac)[inv])
                game_key.append(d_i * 2**32 + games)
                n_dir += n
        if n_dir != meta["positions"]:
            raise ValueError(f"{data_dir}: {n_dir} positions in parts, meta says {meta['positions']}")
        sources.append({"dir": os.path.abspath(data_dir), "recorder_seed": seed,
                        "model_sha256": meta["model_sha256"],
                        **{k: meta.get(k) for k in ("games_kept", "capped", "positions",
                                                "W", "D", "L", "mean_plies")}})
    if not states:
        raise ValueError("no positions in any --data dir")
    return Data(
        states=torch.from_numpy(np.concatenate(states)),
        z=torch.from_numpy(np.concatenate(z)),
        pi_off=torch.from_numpy(np.concatenate([[0]] + off).astype(np.int64)),
        pi_idx=torch.from_numpy(np.concatenate(idx)),
        pi_prob=torch.from_numpy(np.concatenate(prob)),
        holdout=torch.from_numpy(np.concatenate(holdout)),
        game_key=np.concatenate(game_key),
        sources=sources,
    )


def dense_targets(rows, pi_off, pi_idx, pi_prob, device):
    """(T (B,4672) float32 pi, M (B,4672) bool legal mask) for rows, on device.

    One vectorized gather of the ragged entries; no Python loop over the batch.
    """
    starts = pi_off[rows]
    lens = pi_off[rows + 1] - starts
    row_of = torch.repeat_interleave(torch.arange(len(rows)), lens)
    first = torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens)
    src = torch.repeat_interleave(starts, lens) + (torch.arange(len(row_of)) - first)
    row_of, cols = row_of.to(device), pi_idx[src].long().to(device)
    T = torch.zeros(len(rows), N_MOVES, device=device)
    T[row_of, cols] = pi_prob[src].to(device)
    M = torch.zeros(len(rows), N_MOVES, dtype=torch.bool, device=device)
    M[row_of, cols] = True
    return T, M


def batch(data, rows, device):
    x = data.states[rows].float().to(device)
    T, M = dense_targets(rows, data.pi_off, data.pi_idx, data.pi_prob, device)
    return x, T, M, data.z[rows].to(device)


# ---------------------------------------------------------------------------
# Loss, epoch, evaluation
# ---------------------------------------------------------------------------

def expert_loss(policy, value, T, M, z):
    """(policy_loss, value_loss, masked flat logits). policy (B,73,8,8) logits,
    value (B,1) after tanh, T/M dense pi and legal mask, z (B,) side-to-move."""
    if policy.requires_grad and policy.device.type == "mps":
        policy.register_hook(lambda g: g.contiguous())  # MPS conv-backward crash (T14)
    flat = flatten_logits(policy).masked_fill(~M, float("-inf"))
    logp = torch.log_softmax(flat, 1).masked_fill(~M, 0.0)
    policy_loss = -(T * logp).sum(1).mean()
    value_loss = F.mse_loss(value.squeeze(1), z)
    return policy_loss, value_loss, flat


class NonFinite(Exception):
    pass


def train_epoch(model, opt, data, rows, batch_size, device, gen):
    model.train()
    perm = rows[torch.randperm(len(rows), generator=gen)]
    sums, n = np.zeros(2), 0
    for lo in range(0, len(perm), batch_size):
        b = perm[lo:lo + batch_size]
        x, T, M, z = batch(data, b, device)
        policy, value = model(x, apply_tanh=True)
        policy_loss, value_loss, _ = expert_loss(policy, value, T, M, z)
        loss = policy_loss + value_loss
        losses = torch.stack([policy_loss, value_loss]).detach().cpu().numpy()
        if not np.isfinite(losses).all():
            raise NonFinite(f"non-finite loss {losses.tolist()} at batch offset {lo}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sums += losses * len(b)
        n += len(b)
    return {"train_policy_loss": sums[0] / n, "train_value_loss": sums[1] / n}


def evaluate(model, data, rows, batch_size, device):
    """Holdout metrics in eval mode. top1_vs_pi: the net's argmax move is one of
    pi's most-visited moves (ties in pi count as a hit for any of them)."""
    model.eval()
    ce = mse = hits = 0.0
    with torch.no_grad():
        for lo in range(0, len(rows), batch_size):
            b = rows[lo:lo + batch_size]
            x, T, M, z = batch(data, b, device)
            policy, value = model(x, apply_tanh=True)
            policy_loss, value_loss, flat = expert_loss(policy, value, T, M, z)
            ce += float(policy_loss) * len(b)
            mse += float(value_loss) * len(b)
            pick = T.gather(1, flat.argmax(1, keepdim=True)).squeeze(1)
            hits += float((pick == T.max(1).values).sum())
    n = len(rows)
    if not (np.isfinite(ce) and np.isfinite(mse)):
        raise NonFinite(f"non-finite holdout loss: policy CE sum {ce}, value MSE sum {mse}")
    return {"holdout_policy_ce": ce / n, "holdout_value_mse": mse / n,
            "holdout_top1_vs_pi": hits / n,
            "holdout_value_mse_const0": float((data.z[rows] ** 2).mean())}


def drift_vs_start(model, start, device):
    """Human-probe drift of the trained policy from the start net (sanity only)."""
    X, masks = (t.to(device) for t in build_probe())
    model.eval()
    start.eval()
    logp = masked_log_probs(lambda x: model(x)[0], X, masks)
    logp_start = masked_log_probs(lambda x: start(x)[0], X, masks)
    d = policy_drift(logp, logp_start, masks)
    d0 = policy_drift(logp_start, logp_start, masks)
    return {"kl_start": d["kl_sl"], "entropy": d["entropy"],
            "entropy_start": d0["entropy"], "top1_agree_start": d["top1_agree"],
            "n_probe": int(X.shape[0])}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def output_paths(out):
    stem = os.path.splitext(out)[0]
    return {"model": out, "meta": stem + ".meta.json",
            "report": os.path.join(os.path.dirname(os.path.abspath(out)), "train.report.json"),
            "error": stem + ".error.pth"}


def validate(args, paths):
    if _under_saved_models(args.out):
        return f"refusing to write under a saved_models directory: {args.out}"
    for key in ("model", "meta", "report", "error"):
        if os.path.lexists(paths[key]):
            return f"refusing to overwrite {paths[key]}"
    if not os.path.isfile(args.model):
        return f"--model not found: {args.model}"
    if len({os.path.realpath(d) for d in args.data}) != len(args.data):
        return "a --data dir is listed twice"
    if not 0 < args.holdout_frac < 1 or args.epochs < 1 or args.batch < 1 or args.patience < 1:
        return "need 0 < --holdout-frac < 1 and --epochs, --batch, --patience >= 1"
    return None


def _fmt(row):
    return (f"{row['epoch']:5d}  {row.get('train_policy_loss', float('nan')):9.4f}  "
            f"{row.get('train_value_loss', float('nan')):9.4f}  {row['holdout_policy_ce']:9.4f}  "
            f"{row['holdout_value_mse']:9.4f}  {row['holdout_top1_vs_pi']:7.4f}  "
            f"{row['holdout_value_mse_const0']:7.4f}  {row['seconds']:7.1f}")


def fit(model, opt, data, train_rows, hold_rows, args, device, gen):
    """Epoch 0 evaluation, then up to args.epochs epochs with early stopping.
    -> (per-epoch rows, best state_dict on CPU, best epoch). Raises NonFinite."""
    t0 = time.perf_counter()
    row = {"epoch": 0, **evaluate(model, data, hold_rows, args.batch, device)}
    row["seconds"] = time.perf_counter() - t0
    rows = [row]
    print(_fmt(row), flush=True)
    best_metric = row["holdout_policy_ce"] + row["holdout_value_mse"]
    best_state, best_epoch, bad = cpu_state_dict(model), 0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        row = {"epoch": epoch,
               **train_epoch(model, opt, data, train_rows, args.batch, device, gen)}
        row.update(evaluate(model, data, hold_rows, args.batch, device))
        row["seconds"] = time.perf_counter() - t0
        rows.append(row)
        print(_fmt(row), flush=True)
        metric = row["holdout_policy_ce"] + row["holdout_value_mse"]
        if metric < best_metric:
            best_metric, best_state, best_epoch, bad = metric, cpu_state_dict(model), epoch, 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no holdout improvement for {bad} epoch(s)", flush=True)
                break
    return rows, best_state, best_epoch


def train(args):
    paths = output_paths(args.out)
    if (msg := validate(args, paths)) is not None:
        return fail(msg)
    if is_policy_only(torch.load(args.model, map_location="cpu", weights_only=True)):
        return fail(f"{args.model} is policy-only; expert iteration trains both heads")
    try:
        data = load_data(args.data, args.holdout_frac)
    except ValueError as e:
        return fail(str(e))
    hold_rows = torch.nonzero(data.holdout).squeeze(1)
    train_rows = torch.nonzero(~data.holdout).squeeze(1)
    if len(hold_rows) == 0 or len(train_rows) == 0:
        return fail(f"empty split: {len(train_rows)} train / {len(hold_rows)} holdout positions")
    split_games = {"train": int(len(np.unique(data.game_key[train_rows.numpy()]))),
                   "holdout": int(len(np.unique(data.game_key[hold_rows.numpy()])))}
    print(f"data: {len(data.z)} positions from {len(args.data)} dir(s) | train "
          f"{len(train_rows)} pos / {split_games['train']} games | holdout "
          f"{len(hold_rows)} pos / {split_games['holdout']} games", flush=True)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = play.load_model(args.model, device)
    start = play.load_model(args.model, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    gen = torch.Generator().manual_seed(args.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t_start = time.perf_counter()
    print("epoch  tr_pol_ce  tr_val_mse  ho_pol_ce  ho_val_mse  ho_top1  ho_mse0  seconds",
          flush=True)
    try:
        rows, best_state, best_epoch = fit(model, opt, data, train_rows, hold_rows, args,
                                           device, gen)
    except NonFinite as e:
        publish_exclusive(_torch_writer(cpu_state_dict(model)), paths["error"])
        print(f"expert_train: {e}; weights saved to {paths['error']}", file=sys.stderr)
        return 2
    train_seconds = time.perf_counter() - t_start

    model.load_state_dict(best_state)
    drift = drift_vs_start(model, start, device)
    print(f"best epoch {best_epoch} | drift vs start on human probe: "
          f"kl {drift['kl_start']:.4f}  entropy {drift['entropy']:.3f} "
          f"(start {drift['entropy_start']:.3f})  top1_agree {drift['top1_agree_start']:.3f}",
          flush=True)

    best_row = next(r for r in rows if r["epoch"] == best_epoch)
    meta = {
        "start_model": os.path.abspath(args.model),
        "start_sha256": sha256_file(args.model),
        "data": data.sources,
        "positions": {"train": int(len(train_rows)), "holdout": int(len(hold_rows))},
        "games": split_games,
        "epochs_run": len(rows) - 1, "best_epoch": best_epoch,
        "args": vars(args), "git_head": git_head(), "finished_utc": _utc_now(),
    }
    report = {
        "args": vars(args), "epochs": rows, "best_epoch": best_epoch,
        "holdout_policy_ce": {"start": rows[0]["holdout_policy_ce"],
                              "best": best_row["holdout_policy_ce"]},
        "holdout_value_mse": {"start": rows[0]["holdout_value_mse"],
                              "best": best_row["holdout_value_mse"]},
        "holdout_top1_vs_pi": {"start": rows[0]["holdout_top1_vs_pi"],
                               "best": best_row["holdout_top1_vs_pi"]},
        "drift": drift, "train_seconds": round(train_seconds, 1),
        "positions": meta["positions"], "games": split_games,
    }
    published = []
    try:
        for key, write in (("report", _json_writer(report)), ("meta", _json_writer(meta)),
                           ("model", _torch_writer(best_state))):  # model last: means complete
            publish_exclusive(write, paths[key])
            published.append(paths[key])
    except FileExistsError as e:
        for path in published:  # ours only; the file that appeared is left alone
            os.unlink(path)
        return fail(f"an output appeared during training; not overwriting: {e.filename2}")
    print(f"wrote {paths['model']} (+ {os.path.basename(paths['meta'])}, "
          f"{os.path.basename(paths['report'])}) in {train_seconds:.0f}s", flush=True)
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="start net: full ChessModel .pth (current best)")
    p.add_argument("--data", required=True, nargs="+", help="selfplay_gen output dir(s)")
    p.add_argument("--out", required=True, help="candidate .pth to write")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--holdout-frac", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    return p.parse_args(argv)


def main(argv=None):
    return train(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
