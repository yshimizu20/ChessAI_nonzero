"""Train a SEPARATE value network on self-play (fen, z) data — AlphaGo 2016's
split architecture, adapted.

Every value experiment so far kept ONE net with a shared trunk and fine-tuned
only the value head, so the trunk's features stayed exactly as policy
supervision left them. Four sweeps (lr, data 110K->1.32M, head capacity
33K->527K, early-stopping patience) all plateaued at holdout MSE ~0.502, which
says the head is not the constraint. This module tests the remaining
hypothesis: that the TRUNK's features are.

It forks the model in two:

  * the POLICY net stays the untouched base checkpoint. It is never loaded or
    written here — MCTS keeps taking priors from it, so policy strength is
    unchanged by construction rather than by a freeze check.
  * the VALUE net is a second full ChessModel warm-started from the same
    checkpoint, whose TRUNK is trainable. Its own policy head is frozen and
    unused (dead weight kept only so the checkpoint round-trips through the
    ordinary loader; MCTS reads just the value).

At search time `match.py --value-model-*` / `run_search(value_model=...)` pairs
them, at the cost of a second forward pass per leaf expansion.

Differences from AlphaGo, deliberate: they trained the value net's body from
random init on 30M positions, one per game. This warm-starts from the policy
trunk because 1.32M samples cannot support 342K parameters from scratch —
which is also why the holdout matters more here than in any previous run.
Trainable parameters go from 33K (head only) to 342K while the data stays at
1.26M train samples: 3.7 samples per parameter, against 38 for the head-only
runs and 748 for the supervised run. Overfitting has been measured and ruled
out at every earlier step; this is the first configuration where it is
plausible, so train and holdout curves are both reported every epoch.

Usage:
    python -m chess_engine.value_net_train --run 10m \
        --model runs/10m/checkpoint/saved_models/model_225000.pth
    python -m chess_engine.value_net_train --run 10m --model ... --freeze-blocks 2
"""

import argparse
import json
import os
import re
import time

import numpy as np
import torch
from torch.optim import AdamW

from chess_engine.model.model import ChessModel, value_head_shape
from chess_engine.utils import run_config
from chess_engine.value_data_gen import load_samples
from chess_engine.value_finetune import (
    PLY_BUCKETS,
    _assert_absent,
    _assert_safe_out_path,
    _file_sha256,
    _write_atomic,
    bucket_mse,
    default_model_path,
    gather_batch,
    open_states,
    ply_from_fen,
    split_indices,
    squared_errors,
)

# The value net's own policy head is dead weight: it rides along so the
# checkpoint loads through the ordinary loader, but nothing reads it and
# training it would only waste gradient on an output MCTS never sees.
POLICY_HEAD_MODULES = ("conv_policy", "bn_policy", "conv_policy_out")

LR = 1e-3
BATCH = 1024
MAX_EPOCHS = 100
PATIENCE = 3
MIN_DELTA = 1e-4
_STEP_RE = re.compile(r"model_(\d+)\.pth$")


def trainable_modules(model, freeze_blocks=0):
    """Modules that receive gradient: the trunk (minus any frozen leading
    residual blocks) and the value head.

    freeze_blocks > 0 keeps the first N residual blocks — and the input
    convolution feeding them — exactly as the policy trunk left them, on the
    hypothesis that early features (piece/square structure) transfer while
    later ones are policy-specific.
    """
    mods = []
    if freeze_blocks <= 0:
        mods += [model.conv_input, model.bn_input]
    mods += list(model.res_layers)[freeze_blocks:]
    mods += [model.conv_value, model.bn_value, model.fc_value1, model.fc_value2]
    return mods


def configure_grads(model, freeze_blocks=0):
    """Freeze everything, then re-enable the trainable modules. Returns the
    parameter list for the optimizer."""
    for p in model.parameters():
        p.requires_grad = False
    params = []
    for mod in trainable_modules(model, freeze_blocks):
        for p in mod.parameters():
            p.requires_grad = True
            params.append(p)
    return params


def set_train_mode(model, freeze_blocks=0):
    """Eval mode everywhere, then train mode on the trainable modules only.

    Frozen BatchNorm must stay in eval mode or its running stats would drift
    even though its weights cannot — the same trap the head-only fine-tune
    guarded against.
    """
    model.eval()
    for mod in trainable_modules(model, freeze_blocks):
        mod.train()


def policy_head_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if k.split(".")[0] in POLICY_HEAD_MODULES}


def frozen_prefix_state(model, freeze_blocks):
    """CPU clone of the leading blocks that must not move (empty when none)."""
    if freeze_blocks <= 0:
        return {}
    frozen = {"conv_input", "bn_input"}
    keep = {}
    for k, v in model.state_dict().items():
        head = k.split(".")[0]
        if head in frozen:
            keep[k] = v.detach().cpu().clone()
        elif head == "res_layers" and int(k.split(".")[1]) < freeze_blocks:
            keep[k] = v.detach().cpu().clone()
    return keep


def verify_unchanged(model, before, label):
    for k, v in before.items():
        if not torch.equal(model.state_dict()[k].cpu(), v):
            raise RuntimeError(f"{label} tensor {k!r} changed during training")


def train(run_name=None, csv_path=None, model_path=None, out_path=None,
          device=None, lr=LR, batch=BATCH, max_epochs=MAX_EPOCHS,
          patience=PATIENCE, seed=0, limit=None, freeze_blocks=0,
          overwrite=False):
    """Train the value net; save the best-held-out checkpoint; return a report."""
    run_name = run_config.resolve_run_name(run_name)
    if csv_path is None:
        csv_path = os.path.join(run_config.run_dir(run_name), "value_data.csv")
    if model_path is None:
        model_path = default_model_path(run_name, csv_path)
    else:
        model_path = os.path.abspath(model_path)
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device)

    torch.manual_seed(seed)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    channels, hidden = value_head_shape(state_dict)
    model = ChessModel(verbose=False, value_channels=channels, value_hidden=hidden)
    model.load_state_dict(state_dict)   # strict: the whole net must warm-start
    model.to(device)

    if not 0 <= freeze_blocks <= model.num_blocks:
        raise ValueError(f"--freeze-blocks must be in [0, {model.num_blocks}]")
    params = configure_grads(model, freeze_blocks)
    n_train_params = sum(p.numel() for p in params)
    policy_before = policy_head_state(model)
    prefix_before = frozen_prefix_state(model, freeze_blocks)
    print(f"value net from {model_path}: {n_train_params} trainable of "
          f"{sum(p.numel() for p in model.parameters())} "
          f"(freeze_blocks={freeze_blocks} of {model.num_blocks})", flush=True)

    match = _STEP_RE.search(os.path.basename(model_path))
    step_tag = match.group(1) if match else "base"
    if out_path is None:
        tag = f"_fb{freeze_blocks}" if freeze_blocks else ""
        out_path = os.path.join(run_config.run_dir(run_name), "value_net",
                                f"model_{step_tag}_vnet{tag}.pth")
    _assert_safe_out_path(out_path)
    report_path = os.path.splitext(out_path)[0] + ".report.json"
    if not overwrite:
        _assert_absent(out_path, report_path)

    t0 = time.time()
    fens, zs = load_samples(csv_path)
    if limit is not None:
        fens, zs = fens[:limit], zs[:limit]
    if not fens:
        raise ValueError(f"no samples in {csv_path!r}")
    states = open_states(fens, csv_path)
    z = torch.tensor(zs, dtype=torch.float32).unsqueeze(1)
    if not torch.isfinite(z).all() or z.abs().max() > 1:
        raise ValueError(f"labels in {csv_path!r} must be finite and in [-1, 1]")
    plies = torch.tensor([ply_from_fen(f) for f in fens])
    train_list, hold_list = split_indices(fens)
    if not train_list or not hold_list:
        raise ValueError(f"degenerate split: {len(train_list)}/{len(hold_list)}")
    train_idx = np.asarray(train_list)
    hold_idx = np.asarray(hold_list)
    hold_z = z[hold_idx]
    hold_plies = plies[hold_idx]
    print(f"{len(fens)} samples: {len(train_idx)} train / {len(hold_idx)} "
          f"holdout ({len(train_idx) / n_train_params:.2f} samples per "
          f"trainable parameter)", flush=True)

    errs_before = squared_errors(model, states, hold_idx, z, device)
    mse_before = errs_before.mean().item()
    constant0 = (hold_z ** 2).mean().item()
    print(f"holdout MSE before: {mse_before:.4f} (constant-0 {constant0:.4f})",
          flush=True)

    optimizer = AdamW(params, lr=lr)
    gen = torch.Generator().manual_seed(seed)
    best_mse, patience_ref = mse_before, mse_before
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch, bad_epochs = 0, 0
    train_curve, hold_curve = [], []

    for epoch in range(1, max_epochs + 1):
        set_train_mode(model, freeze_blocks)
        perm = torch.randperm(len(train_idx), generator=gen).numpy()
        epoch_loss, n_batches = 0.0, 0
        for i in range(0, len(perm), batch):
            x, order = gather_batch(states, train_idx[perm[i:i + batch]])
            target = z[order].to(device)
            _, v = model(x.to(device))
            loss = torch.mean((v - target) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        train_mse = epoch_loss / n_batches
        hold_mse = squared_errors(model, states, hold_idx, z, device).mean().item()
        train_curve.append(round(train_mse, 4))
        hold_curve.append(round(hold_mse, 4))
        # Both curves are printed because this is the first configuration with
        # enough trainable parameters to overfit; a falling train MSE beside a
        # rising holdout is the signature to watch for.
        print(f"epoch {epoch}: train {train_mse:.4f}  holdout {hold_mse:.4f}"
              f"  gap {hold_mse - train_mse:+.4f}", flush=True)
        if not (np.isfinite(train_mse) and np.isfinite(hold_mse)):
            raise RuntimeError(
                f"epoch {epoch} produced a non-finite loss (train {train_mse}, "
                f"holdout {hold_mse}); refusing to save a diverged run")

        if hold_mse < best_mse:
            best_mse, best_epoch = hold_mse, epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        # Patience tracks a separate reference so a run of sub-MIN_DELTA gains
        # cannot exhaust the budget while the cumulative gain is still real.
        if hold_mse < patience_ref - MIN_DELTA:
            patience_ref, bad_epochs = hold_mse, 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stop: no improvement for {patience} epochs",
                      flush=True)
                break

    if best_epoch == 0:
        raise RuntimeError(
            "no epoch beat the warm-started value net, so the best checkpoint "
            "is the base net unchanged; refusing to save it as a result")

    model.load_state_dict(best_state)
    verify_unchanged(model, policy_before, "policy-head")
    verify_unchanged(model, prefix_before, "frozen-trunk-prefix")

    errs_after = squared_errors(model, states, hold_idx, z, device)
    mse_after = errs_after.mean().item()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    _write_atomic(out_path,
                  lambda p: torch.save(
                      {k: v.cpu() for k, v in model.state_dict().items()}, p))
    report = {
        "run": run_name,
        "csv_path": os.path.abspath(csv_path),
        "model_path": model_path,
        "out_path": os.path.abspath(out_path),
        "samples": len(fens),
        "train": len(train_idx),
        "holdout": len(hold_idx),
        "trainable_params": n_train_params,
        "freeze_blocks": freeze_blocks,
        "samples_per_param": round(len(train_idx) / n_train_params, 4),
        "constant0_mse": round(constant0, 4),
        "holdout_mse_before": round(mse_before, 4),
        "holdout_mse_after": round(mse_after, 4),
        "best_epoch": best_epoch,
        "train_mse_per_epoch": train_curve,
        "holdout_mse_per_epoch": hold_curve,
        "buckets_before": bucket_mse(errs_before, hold_plies),
        "buckets_after": bucket_mse(errs_after, hold_plies),
        "lr": lr, "batch": batch, "patience": patience, "seed": seed,
        "max_epochs": max_epochs, "limit": limit, "min_delta": MIN_DELTA,
        "weight_decay": optimizer.defaults["weight_decay"],
        "torch_version": torch.__version__,
        "csv_size": os.stat(csv_path).st_size,
        "csv_mtime_ns": os.stat(csv_path).st_mtime_ns,
        "base_model_sha256": _file_sha256(model_path),
        "device": str(device),
        "wall_seconds": round(time.time() - t0, 1),
    }
    _write_atomic(report_path,
                  lambda p: open(p, "w").write(json.dumps(report, indent=2)))
    print(f"saved {out_path}\nholdout MSE {mse_before:.4f} -> {mse_after:.4f} "
          f"(constant-0 {constant0:.4f}, best epoch {best_epoch}, "
          f"{time.time() - t0:.0f}s)", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default=None)
    parser.add_argument("--csv", default=None,
                        help="samples CSV (default: runs/<run>/value_data.csv)")
    parser.add_argument("--model", default=None,
                        help="base .pth to fork (default: the dataset meta's)")
    parser.add_argument("--out", default=None,
                        help="output .pth (default: runs/<run>/value_net/"
                             "model_<step>_vnet[_fb<n>].pth)")
    parser.add_argument("--device", default=None, help="mps or cpu (default: auto)")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None,
                        help="cap sample count (smoke runs)")
    parser.add_argument("--freeze-blocks", type=int, default=0,
                        help="keep the first N residual blocks (and the input "
                             "conv) frozen; 0 trains the whole trunk")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing an existing checkpoint/report")
    args = parser.parse_args()
    train(run_name=args.run, csv_path=args.csv, model_path=args.model,
          out_path=args.out, device=args.device, lr=args.lr, batch=args.batch,
          max_epochs=args.epochs, patience=args.patience, seed=args.seed,
          limit=args.limit, freeze_blocks=args.freeze_blocks,
          overwrite=args.overwrite)
