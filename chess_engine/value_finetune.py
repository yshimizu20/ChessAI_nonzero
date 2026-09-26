"""Fine-tune ONLY the value head on self-play (fen, z) data (AlphaGo stage 4).

The trunk and policy head are frozen; only the four value-head modules
(conv_value, bn_value, fc_value1, fc_value2 — ~33K params at the default
geometry) receive gradients. --value-channels/--value-hidden rebuild that head
at a different width with random weights before training, which is how the
"is the head too small?" question is tested without touching the trunk. A
same-size rebuild is the random-init control for that test, not a no-op.
Trunk BatchNorm stays in eval mode so its running stats cannot drift; the
value head's own BN trains normally. The result is a checkpoint whose policy
behaves bit-identically to the base checkpoint while the value head answers
the self-play question ("who wins from here if the generating policy plays
both sides") instead of the human-blitz one.

The base model defaults to the checkpoint recorded in the dataset's
.meta.json sidecar — the value target v^p is defined relative to the policy
that PLAYED the games, so pairing the data with a later checkpoint would be a
semantic mismatch even when that checkpoint is "better". Without a sidecar it
falls back to the run's latest model_*.pth (same resolve as the generator).

The fine-tuned checkpoint is written to runs/<run>/value_finetune/, NEVER to
runs/<run>/checkpoint/saved_models/: run.py resumes supervised training from
the highest-numbered model_*.pth there, and a foreign checkpoint would hijack
the run's resume. A guard refuses any output path inside a saved_models
directory.

Held-out split is by position (first four FEN fields), not by file order or
full FEN: createStateObj ignores the move counters, so two FENs differing
only in counters are the SAME input tensor and must land on the same side of
the split.

Usage:
    python -m chess_engine.value_finetune --run 10m
"""

import argparse
import hashlib
import json
import os
import re
import time

import chess
import numpy as np
import torch
from torch.optim import AdamW

from chess_engine.model.model import ChessModel, value_head_shape
from chess_engine.utils import run_config
from chess_engine.utils.state import STATE_CHANNELS, createStateObj
from chess_engine.value_data_gen import load_samples, resolve_latest_model

VALUE_HEAD_MODULES = ("conv_value", "bn_value", "fc_value1", "fc_value2")
HOLDOUT_PERMILLE = 45   # position-hash split, ~4.5% (~20K of 440K)
LR = 1e-3
BATCH = 1024
MAX_EPOCHS = 100
PATIENCE = 3            # epochs without held-out improvement before stopping
MIN_DELTA = 1e-4        # improvement below this does not reset patience
PLY_BUCKETS = ((1, 20), (21, 40), (41, 60), (61, 80), (81, 100))

_STEP_RE = re.compile(r"model_(\d+)\.pth$")


def _is_value_head_key(key):
    return any(key.startswith(name + ".") for name in VALUE_HEAD_MODULES)


def is_holdout(fen):
    """Deterministic position-hash split (stable across processes and runs).

    Hashes only the position fields (board, turn, castling, ep) so FENs that
    differ only in move counters — identical model inputs — never straddle
    the split.
    """
    position = " ".join(fen.split()[:4])
    digest = hashlib.blake2b(position.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % 1000 < HOLDOUT_PERMILLE


def split_indices(fens):
    """Return (train_indices, holdout_indices) by position hash."""
    train, hold = [], []
    for i, fen in enumerate(fens):
        (hold if is_holdout(fen) else train).append(i)
    return train, hold


def ply_from_fen(fen):
    fields = fen.split()
    return 2 * (int(fields[5]) - 1) + (1 if fields[1] == "b" else 0)


def encode_states(fens):
    """Encode FENs into a (N, 21, 8, 8) float32 tensor, entirely in RAM.

    Only used for small sets (tests, comparisons). The training path uses
    open_states, which is disk-backed and batches."""
    out = torch.empty((len(fens), STATE_CHANNELS, 8, 8), dtype=torch.float32)
    for i, fen in enumerate(fens):
        out[i] = createStateObj(chess.Board(fen))
    return out


# ---- disk-backed encoded-state cache ----
# A FEN is ~56 bytes of text but 21x8x8 = 1344 numbers once encoded, so the
# training format is ~96x the source. Held as float32 in RAM that is 5.4 KB
# per position (7.1 GB at 1.3M samples, 16 GB at 3M) — the thing that stops
# this scaling. Two facts make it cheap instead: every plane value is exactly
# -1, 0 or 1 (so int8 is lossless and 4x smaller), and batches are read in
# small random slices (so the array can live in a memory-mapped file and the
# OS pages in only what each batch touches). Peak RAM becomes batch-sized
# rather than dataset-sized, and the cache is reused across runs — a rerun
# skips re-encoding entirely.

STATE_CACHE_SUFFIX = ".states_i8.npy"
_ROUNDTRIP_CHECK = 256  # positions verified exact during a cache build


def _cache_fingerprint(csv_path, n_samples):
    """Identity of the data a cache was built from; any change forces rebuild."""
    st = os.stat(csv_path)
    return {
        "csv": os.path.abspath(csv_path),
        "csv_size": st.st_size,
        "csv_mtime_ns": st.st_mtime_ns,
        "n_samples": n_samples,
        "planes": STATE_CHANNELS,
        "format": 1,
    }


def _build_state_cache(fens, cache_path, meta_path, fingerprint):
    """Encode every FEN into an int8 memmap, then stamp it valid.

    The meta stamp is removed first and written last, so a build killed
    partway leaves an unstamped file that the next run rejects rather than a
    half-written cache that looks complete."""
    if os.path.exists(meta_path):
        os.remove(meta_path)
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)) or ".", exist_ok=True)
    arr = np.lib.format.open_memmap(
        cache_path, mode="w+", dtype=np.int8,
        shape=(len(fens), STATE_CHANNELS, 8, 8),
    )
    try:
        for i, fen in enumerate(fens):
            state = createStateObj(chess.Board(fen)).numpy()
            if i < _ROUNDTRIP_CHECK and not np.array_equal(state,
                                                           state.astype(np.int8)):
                raise ValueError(
                    "state encoding is no longer integer-valued, so the int8 "
                    "cache would silently round it; widen the cache dtype"
                )
            arr[i] = state.astype(np.int8)
        arr.flush()
    finally:
        del arr
    with open(meta_path, "w") as fp:
        json.dump(fingerprint, fp)


def open_states(fens, csv_path, cache_path=None, rebuild=False):
    """Memory-mapped int8 states for `fens`, building the cache if stale."""
    if cache_path is None:
        cache_path = os.path.splitext(csv_path)[0] + STATE_CACHE_SUFFIX
    meta_path = cache_path + ".json"
    want = _cache_fingerprint(csv_path, len(fens))
    have = None
    if os.path.exists(cache_path) and os.path.exists(meta_path):
        try:
            with open(meta_path) as fp:
                have = json.load(fp)
        except json.JSONDecodeError:
            have = None
    if rebuild or have != want:
        print(f"encoding {len(fens)} positions -> {cache_path} "
              f"({len(fens) * STATE_CHANNELS * 64 / 1e9:.1f} GB int8)", flush=True)
        _build_state_cache(fens, cache_path, meta_path, want)
    else:
        print(f"reusing encoded cache {cache_path}", flush=True)
    return np.load(cache_path, mmap_mode="r")


def gather_batch(states, idx):
    """One batch as float32, read from the memmap in ascending order.

    Returns (x, order): `order` is `idx` sorted, which turns scattered reads
    into a forward scan over the file. Order within a batch is irrelevant to
    the loss, but the caller must index its labels with `order`, not `idx`."""
    order = np.sort(np.asarray(idx))
    x = torch.from_numpy(np.ascontiguousarray(states[order])).float()
    return x, order


def freeze_all_but_value_head(model):
    """Freeze every parameter outside VALUE_HEAD_MODULES; return head params."""
    for p in model.parameters():
        p.requires_grad = False
    head_params = []
    for name in VALUE_HEAD_MODULES:
        for p in getattr(model, name).parameters():
            p.requires_grad = True
            head_params.append(p)
    return head_params


def set_finetune_mode(model):
    """Eval mode everywhere (trunk BN running stats frozen), head trains."""
    model.eval()
    for name in VALUE_HEAD_MODULES:
        getattr(model, name).train()


def frozen_state(model):
    """CPU clone of every non-value-head entry (params AND buffers, so trunk
    BN running stats are covered). CPU so the comparison in
    verify_frozen_unchanged is device-independent."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if not _is_value_head_key(k)}


def value_head_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if _is_value_head_key(k)}


def verify_frozen_unchanged(model, before):
    """Raise if any frozen tensor moved — the whole experiment's precondition."""
    for k, v in model.state_dict().items():
        if not _is_value_head_key(k) and not torch.equal(v.cpu(), before[k]):
            raise RuntimeError(f"frozen tensor {k!r} changed during fine-tune")


def load_base_model(model_path, value_channels=None, value_hidden=None):
    """Build the model and load `model_path`; optionally re-init the value head.

    With neither size given the head keeps the checkpoint's geometry AND its
    trained weights (warm start — the original behaviour). Giving either size
    means the head is rebuilt at that geometry with FRESH random weights, so a
    same-size request is still a random-init control rather than a no-op: it is
    the only way to compare a wider head against the current one without
    confounding size with initialisation.

    Returns (model, reinit, value_channels, value_hidden).
    """
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    base_channels, base_hidden = value_head_shape(state_dict)
    reinit = value_channels is not None or value_hidden is not None
    channels = base_channels if value_channels is None else value_channels
    hidden = base_hidden if value_hidden is None else value_hidden

    model = ChessModel(verbose=False, value_channels=channels,
                       value_hidden=hidden)
    if not reinit:
        model.load_state_dict(state_dict)
        return model, False, channels, hidden

    # Drop the checkpoint's head so the freshly initialised one survives; the
    # trunk and policy head must still load completely. strict=False would
    # silently tolerate a renamed trunk key (leaving it random and wrecking the
    # frozen-trunk premise), so check what it skipped.
    trunk_only = {k: v for k, v in state_dict.items() if not _is_value_head_key(k)}
    missing, unexpected = model.load_state_dict(trunk_only, strict=False)
    stray = [k for k in missing if not _is_value_head_key(k)]
    if stray or unexpected:
        raise RuntimeError(
            f"loading {model_path!r} left non-value-head weights uninitialised "
            f"(missing={stray}, unexpected={list(unexpected)})"
        )
    return model, True, channels, hidden


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_atomic(path, write):
    """Write via a temporary sibling and rename, so an interrupted run leaves
    the previous file intact rather than a truncated one."""
    tmp = path + ".tmp"
    write(tmp)
    os.replace(tmp, path)


def _assert_absent(*paths):
    """Refuse to clobber a previous result.

    The default output name encodes the base step and head geometry but not
    the seed or dataset, so a second run of the same geometry would otherwise
    silently destroy the first one's checkpoint AND its report."""
    existing = [p for p in paths if os.path.exists(p)]
    if existing:
        raise FileExistsError(
            f"{existing} already exist(s); refusing to overwrite a previous "
            "result. Pass --out to name this run something else, or delete "
            "the old files if they are genuinely superseded."
        )


def _assert_safe_out_path(path):
    # realpath: a symlinked parent must not smuggle the write into
    # saved_models. casefold: macOS volumes are usually case-insensitive.
    parts = os.path.realpath(os.path.abspath(path)).split(os.sep)
    if any(p.casefold() == "saved_models" for p in parts):
        raise ValueError(
            f"refusing to write {path!r}: run.py resumes from the highest "
            "model_*.pth in saved_models/, so a fine-tuned checkpoint there "
            "would hijack the training run"
        )


def default_model_path(run_name, csv_path):
    """The checkpoint the dataset was generated with (meta sidecar), else the
    run's latest.

    The generator APPENDS to the CSV but OVERWRITES the sidecar, so a CSV
    built across invocations with different checkpoints has mixed-policy
    labels the sidecar cannot describe. samples_merged == total lines only
    when the whole file came from the sidecar's invocation; anything else
    fails closed."""
    meta_path = os.path.splitext(csv_path)[0] + ".meta.json"
    if os.path.exists(meta_path):
        with open(meta_path) as fp:
            meta = json.load(fp)
        merged, total = meta.get("samples_merged"), meta.get("total_lines_in_csv")
        if merged is not None and total is not None and merged != total:
            raise ValueError(
                f"{csv_path} holds {total} lines but the meta sidecar only "
                f"describes the last {merged}: the file mixes data from "
                "several generator invocations, possibly with different "
                "checkpoints. Regenerate into a fresh CSV, or pass --model "
                "if you know every invocation used the same checkpoint."
            )
        recorded = meta.get("model_path")
        if recorded:
            if not os.path.exists(recorded):
                raise FileNotFoundError(
                    f"{meta_path} records model_path {recorded!r} which no "
                    "longer exists; pass --model explicitly"
                )
            return os.path.abspath(recorded)
    return resolve_latest_model(run_name)


@torch.no_grad()
def squared_errors(model, states, idx, z, device, batch=4096):
    """Per-sample squared error of tanh(value) vs z, model fully in eval mode.

    Streams `idx` through the state cache a batch at a time, so peak memory
    is one batch regardless of dataset size. Errors come back in `idx` order
    (gather_batch reorders internally; this undoes it) so the caller can
    bucket them against per-sample metadata."""
    was_training = {n: getattr(model, n).training for n in VALUE_HEAD_MODULES}
    model.eval()
    idx = np.asarray(idx)
    errs = torch.empty(len(idx))
    position = {int(v): i for i, v in enumerate(idx)}
    for i in range(0, len(idx), batch):
        x, order = gather_batch(states, idx[i:i + batch])
        _, v = model(x.to(device))
        e = ((v.cpu() - z[order]) ** 2).squeeze(1)
        errs[[position[int(v)] for v in order]] = e
    for n, training in was_training.items():
        getattr(model, n).train(training)
    return errs


def bucket_mse(errs, plies):
    out = {}
    for lo, hi in PLY_BUCKETS:
        mask = (plies >= lo) & (plies <= hi)
        n = int(mask.sum())
        out[f"ply_{lo}-{hi}"] = {
            "n": n, "mse": round(errs[mask].mean().item(), 4) if n else None,
        }
    return out


def finetune(run_name=None, csv_path=None, model_path=None, out_path=None,
             device=None, lr=LR, batch=BATCH, max_epochs=MAX_EPOCHS,
             patience=PATIENCE, seed=0, limit=None, value_channels=None,
             value_hidden=None, overwrite=False):
    """Run the fine-tune; save the best-held-out checkpoint; return a report."""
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

    # Built before the data so a bad checkpoint fails in a second rather than
    # after the encode. Seeded first: a re-initialised head must be
    # reproducible from --seed like everything else in the run.
    torch.manual_seed(seed)
    model, head_reinit, value_channels, value_hidden = load_base_model(
        model_path, value_channels, value_hidden)
    model.to(device)
    head_params = freeze_all_but_value_head(model)
    frozen_before = frozen_state(model)
    n_head = sum(p.numel() for p in head_params)
    print(f"model {model_path}: value head {value_channels}ch/{value_hidden}h, "
          f"{n_head} trainable of {sum(p.numel() for p in model.parameters())}"
          f"{' (re-initialised)' if head_reinit else ''}", flush=True)

    match = _STEP_RE.search(os.path.basename(model_path))
    step_tag = match.group(1) if match else "base"
    if out_path is None:
        # A re-initialised head is a different experiment from the warm-started
        # one, so it gets its own filename instead of overwriting it.
        head_tag = f"_c{value_channels}h{value_hidden}" if head_reinit else ""
        out_path = os.path.join(run_config.run_dir(run_name), "value_finetune",
                                f"model_{step_tag}_vft{head_tag}.pth")
    _assert_safe_out_path(out_path)
    if not overwrite:
        _assert_absent(out_path, os.path.splitext(out_path)[0] + ".report.json")

    t0 = time.time()
    fens, zs = load_samples(csv_path)
    if limit is not None:
        fens, zs = fens[:limit], zs[:limit]
    if not fens:
        raise ValueError(f"no samples in {csv_path!r}")
    print(f"{len(fens)} samples from {csv_path}", flush=True)

    states = open_states(fens, csv_path)
    z = torch.tensor(zs, dtype=torch.float32).unsqueeze(1)
    if not torch.isfinite(z).all() or z.abs().max() > 1:
        raise ValueError(f"labels in {csv_path!r} must be finite and within "
                         "[-1, 1]; a nan would silently poison every batch")
    plies = torch.tensor([ply_from_fen(f) for f in fens])
    train_list, hold_list = split_indices(fens)
    if not train_list or not hold_list:
        raise ValueError(f"degenerate split: {len(train_list)} train / "
                         f"{len(hold_list)} holdout")
    # Index arrays into the cache; no sample data is copied out of it.
    train_idx = np.asarray(train_list)
    hold_idx = np.asarray(hold_list)
    hold_z = z[hold_idx]
    hold_plies = plies[hold_idx]
    print(f"split: {len(train_idx)} train / {len(hold_idx)} holdout "
          f"(encode+split {time.time()-t0:.0f}s)", flush=True)

    errs_before = squared_errors(model, states, hold_idx, z, device)
    mse_before = errs_before.mean().item()
    constant0 = (hold_z ** 2).mean().item()
    print(f"holdout MSE before: {mse_before:.4f} (constant-0 baseline "
          f"{constant0:.4f})", flush=True)

    optimizer = AdamW(head_params, lr=lr)
    gen = torch.Generator().manual_seed(seed)
    best_mse = mse_before
    patience_ref = mse_before
    best_head = value_head_state(model)
    best_epoch = 0
    bad_epochs = 0
    train_curve = []

    for epoch in range(1, max_epochs + 1):
        set_finetune_mode(model)
        # numpy array: it indexes the numpy index-array below (torch tensors
        # index numpy arrays too, but the seeded torch generator is what
        # makes the epoch order reproducible, so keep it and convert).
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
        train_curve.append(round(train_mse, 4))

        hold_mse = squared_errors(model, states, hold_idx, z, device).mean().item()
        print(f"epoch {epoch}: train {train_mse:.4f}  holdout {hold_mse:.4f}",
              flush=True)
        # Fail closed on non-finite losses. A nan holdout never compares less
        # than best_mse, so without this the loop would quietly run out its
        # patience and save the pre-training head as if it had been chosen.
        if not (np.isfinite(train_mse) and np.isfinite(hold_mse)):
            raise RuntimeError(
                f"epoch {epoch} produced non-finite loss (train {train_mse}, "
                f"holdout {hold_mse}); refusing to save a checkpoint whose "
                "training diverged"
            )
        # Any strict improvement updates the checkpoint (so the saved head is
        # literally the holdout-best). Patience is measured against a SEPARATE
        # reference that only moves on a big enough gain: sharing one baseline
        # lets a run of sub-MIN_DELTA improvements exhaust the patience budget
        # while the cumulative gain is still real, which penalises exactly the
        # slower-converging heads a capacity test needs to see converge.
        if hold_mse < best_mse:
            best_mse, best_epoch = hold_mse, epoch
            best_head = value_head_state(model)
        if hold_mse < patience_ref - MIN_DELTA:
            patience_ref = hold_mse
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stop: no improvement for {patience} epochs",
                      flush=True)
                break

    if head_reinit and best_epoch == 0:
        raise RuntimeError(
            "no epoch beat the randomly initialised head, so the best "
            "checkpoint IS that random head; refusing to save it as a "
            "fine-tune result (raise --epochs or check the data)"
        )

    model.load_state_dict(best_head, strict=False)
    verify_frozen_unchanged(model, frozen_before)

    errs_after = squared_errors(model, states, hold_idx, z, device)
    mse_after = errs_after.mean().item()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    report_path = os.path.splitext(out_path)[0] + ".report.json"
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
        "constant0_mse": round(constant0, 4),
        # With head_reinit the "before" number is a RANDOM head, not the
        # checkpoint's trained one, so it is not comparable across the two modes.
        "holdout_mse_before": round(mse_before, 4),
        "holdout_mse_after": round(mse_after, 4),
        "value_channels": value_channels,
        "value_hidden": value_hidden,
        "head_reinit": head_reinit,
        "head_params": n_head,
        "best_epoch": best_epoch,
        "train_mse_per_epoch": train_curve,
        "buckets_before": bucket_mse(errs_before, hold_plies),
        "buckets_after": bucket_mse(errs_after, hold_plies),
        "lr": lr, "batch": batch, "patience": patience, "seed": seed,
        "device": str(device),
        # Provenance: enough to tell whether a rerun used the same inputs and
        # the same knobs. Paths alone are mutable, so the CSV and checkpoint
        # are pinned by content-independent identity (size+mtime) and digest.
        "max_epochs": max_epochs,
        "limit": limit,
        "min_delta": MIN_DELTA,
        "weight_decay": optimizer.defaults["weight_decay"],
        "torch_version": torch.__version__,
        "csv_size": os.stat(csv_path).st_size,
        "csv_mtime_ns": os.stat(csv_path).st_mtime_ns,
        "base_model_sha256": _file_sha256(model_path),
        "wall_seconds": round(time.time() - t0, 1),
    }
    _write_atomic(report_path,
                  lambda p: open(p, "w").write(json.dumps(report, indent=2)))
    print(f"saved {out_path}\nholdout MSE {mse_before:.4f} -> {mse_after:.4f} "
          f"(constant-0 {constant0:.4f}, best epoch {best_epoch}, "
          f"{time.time()-t0:.0f}s)", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default=None,
                        help="run name (default: CHESS_RUN, then the default run)")
    parser.add_argument("--csv", default=None,
                        help="samples CSV (default: runs/<run>/value_data.csv)")
    parser.add_argument("--model", default=None,
                        help="base .pth (default: the dataset meta's model_path)")
    parser.add_argument("--out", default=None,
                        help="output .pth (default: runs/<run>/value_finetune/"
                             "model_<step>_vft.pth, or model_<step>_vft_"
                             "c<ch>h<hid>.pth when the head is re-initialised)")
    parser.add_argument("--device", default=None, help="mps or cpu (default: auto)")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None,
                        help="cap sample count (smoke runs)")
    parser.add_argument("--value-channels", type=int, default=None,
                        help="rebuild the value head with this 1x1 conv width "
                             "and RANDOM weights (default: keep the "
                             "checkpoint's head and its trained weights)")
    parser.add_argument("--value-hidden", type=int, default=None,
                        help="rebuild the value head with this FC width and "
                             "RANDOM weights (see --value-channels)")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing an existing checkpoint/report")
    args = parser.parse_args()
    finetune(run_name=args.run, csv_path=args.csv, model_path=args.model,
             out_path=args.out, device=args.device, lr=args.lr,
             batch=args.batch, max_epochs=args.epochs, patience=args.patience,
             seed=args.seed, limit=args.limit,
             value_channels=args.value_channels, value_hidden=args.value_hidden,
             overwrite=args.overwrite)
