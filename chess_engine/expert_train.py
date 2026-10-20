"""Expert-iteration trainer: fit the net to self-play search targets.

Plan: tasks/todo_expert_iteration.md §5 in the main checkout. Starting from
the current best full ChessModel, train the policy head toward the recorded
MCTS visit distribution pi and the value head toward the game outcome z
(side-to-move), on the parts written by chess_engine/selfplay_gen.py. This is
ordinary supervised training (BatchNorm in train mode), not on-policy RL.

    loss = -sum(pi * log softmax_legal(policy)) + (tanh(value) - z)^2

--train picks what trains (tasks/todo_value_only_round1.md §2):
    both        trunk + policy head + value head, the loss above (default)
    value       trunk + value head on z alone; policy head locked, its CE not in
                the loss. The policy head then no longer matches the trunk
                (meta: policy_head_stale), so <out> is only a separate value net.
    value-head  value head alone on z; trunk + policy head locked (prior and
                trunk features bit-identical to the start net)
A locked module has requires_grad False, is not in the optimizer and is put
back in eval mode after every model.train(), so its BatchNorm buffers stay put.
Before anything is written, every state_dict entry (params and buffers) of a
locked module is checked torch.equal against the start net (exit 3 if not).

Usage:
    python -m chess_engine.expert_train --model <best.pth> \\
        --data <gen_N/selfplay> [<gen_N-1/selfplay> ...] --out <gen_N/model.pth> \\
        [--train both|value|value-head] [--epochs 8] [--batch 1024] [--lr 1e-4] \\
        [--wd 1e-4] [--holdout-frac 0.05] [--patience 2] [--seed 0] [--device mps]

Holdout is split by GAME, keyed by (recorder seed, game index), so a game is
on the same side of the split in every generation whose window contains it.
Each epoch ends with a holdout evaluation (eval mode); the best epoch by
holdout_policy_ce + holdout_value_mse (--train both) or holdout_value_mse
alone (value, value-head) is kept (epoch 0 = the start net, so a run that
never improves writes the start weights back, best_epoch 0). Holdout policy
CE and top1 are reported in every mode.

Writes <out> (state_dict, loadable by play.load_model), <out stem>.meta.json
and train.report.json beside <out>. Refuses if any of them exists.

Exit codes: 0 done, 1 refused, 2 non-finite loss (<out stem>.error.pth saved),
3 a locked state_dict entry differs from the start net (nothing written).

Continuous loop (tasks/todo_continuous_loop.md §1.3; all off by default):
    --sample-positions N --sample-seed S
                two-stage position-uniform sample of N positions from the --data
                parts (continuous_loop.two_stage_sample) instead of loading them
                all; the realised mix per --data dir goes to sample_mix.json
                beside <out>. Needs --holdout-dir: every sampled row trains.
    --exclude-parts FILE [FILE ...]
                JSON lists of part paths never sampled (holdouts). Needs
                --sample-positions.
    --holdout-dir DIR [DIR ...]
                dirs of part files (symlinks are fine) evaluated every epoch
                instead of the per-run split; the first one selects the best
                epoch, the others are reported (extra_holdouts). Refused when a
                holdout part could be sampled.
    --export {best,final}
                best (default): the best holdout epoch, epoch 0 included.
                final: the weights after the last of --epochs, no early stop.

    python -m chess_engine.expert_train diag --model <generator.pth> --data <selfplay dir>
        [--n 10000] [--seed 0] [--out m5.json] [--device mps]
writes the generator's prior on n of the dir's stored states (mean entropy over
legal moves; share of positions where the prior's top-1 is not among pi's
most-visited moves) and the dir's meta totals (mean plies, W-D-L, capped share).
Refused when the model is not the one that generated the dir (sha256).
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
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

import play
from chess_engine.continuous_loop import two_stage_sample
from chess_engine.model.model import VALUE_HEAD_MODULES, is_policy_only
from chess_engine.policy_metrics import build_probe, masked_log_probs, policy_drift
from chess_engine.utils.fileio import (_fsync_dir, _under_saved_models, cpu_state_dict, save_json,
                                       git_head, sha256_file)
from chess_engine.utils.moves import N_MOVES, flatten_logits

HOLDOUT_BUCKETS = 10_000

# ChessModel's parameter/buffer-holding top-level modules (model/model.py).
# lock() refuses a model with any other such module, so a new one cannot
# silently escape the locked-entry check.
TRUNK_MODULES = ("conv_input", "bn_input", "res_layers")
POLICY_HEAD_MODULES = ("conv_policy", "bn_policy", "conv_policy_out")
ALL_MODULES = TRUNK_MODULES + POLICY_HEAD_MODULES + VALUE_HEAD_MODULES
TRAINED_MODULES = {"both": ALL_MODULES,
                   "value": TRUNK_MODULES + VALUE_HEAD_MODULES,
                   "value-head": VALUE_HEAD_MODULES}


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


def onehot_pi(pi_off, pi_idx, pi_prob):
    """Replace each row's visit distribution with a one-hot on its most-visited
    move (ties -> the first stored entry). Every entry is kept, with probability
    0, because the entries also define the legal-move mask (dense_targets).
    -> (pi_off, pi_idx, pi_prob) tensors."""
    off = pi_off.numpy()
    prob = pi_prob.numpy()
    lens = np.diff(off)
    if len(lens) == 0:
        return pi_off.clone(), pi_idx.clone(), pi_prob.clone()
    if (lens <= 0).any():
        raise ValueError(f"{int((lens <= 0).sum())} row(s) with an empty pi")
    seg_max = np.maximum.reduceat(prob, off[:-1])
    row_of = np.repeat(np.arange(len(lens)), lens)
    hit = np.flatnonzero(prob == seg_max[row_of])
    _, first = np.unique(row_of[hit], return_index=True)
    pick = hit[first]
    out = torch.zeros_like(pi_prob)
    out[torch.from_numpy(pick)] = 1.0
    return pi_off.clone(), pi_idx.clone(), out


def onehot_data(data):
    """`data` with its policy target replaced by onehot_pi (states, z unchanged)."""
    off, idx, prob = onehot_pi(data.pi_off, data.pi_idx, data.pi_prob)
    return replace(data, pi_off=off, pi_idx=idx, pi_prob=prob)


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


def take_rows(part, rows):
    """Rows `rows` (sorted int64) of one part's arrays, pi re-based to start at 0.
    -> dict(states, z, pi_off (len(rows)+1), pi_idx, pi_prob, game)."""
    off = part["pi_off"]
    starts, lens = off[rows], off[rows + 1] - off[rows]
    first = np.repeat(np.cumsum(lens) - lens, lens)
    src = np.repeat(starts, lens) + (np.arange(int(lens.sum())) - first)
    return {"states": part["states"][rows], "z": part["z"][rows].astype(np.float32),
            "pi_off": np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
            "pi_idx": part["pi_idx"][src], "pi_prob": part["pi_prob"][src],
            "game": part["game"][rows].astype(np.int64)}


def assemble(chunks, sources):
    """Data from take_rows chunks [(key prefix, chunk)], every row a train row
    (holdout all False); game_key = prefix * 2**32 + game."""
    if not chunks or sum(len(c["z"]) for _, c in chunks) == 0:
        raise ValueError("no positions selected")
    offs, m_total = [], 0
    for _, c in chunks:
        offs.append(c["pi_off"][1:] + m_total)
        m_total += int(c["pi_off"][-1])
    n = sum(len(c["z"]) for _, c in chunks)
    return Data(
        states=torch.from_numpy(np.concatenate([c["states"] for _, c in chunks])),
        z=torch.from_numpy(np.concatenate([c["z"] for _, c in chunks])),
        pi_off=torch.from_numpy(np.concatenate([[0]] + offs).astype(np.int64)),
        pi_idx=torch.from_numpy(np.concatenate([c["pi_idx"] for _, c in chunks])),
        pi_prob=torch.from_numpy(np.concatenate([c["pi_prob"] for _, c in chunks])),
        holdout=torch.zeros(n, dtype=torch.bool),
        game_key=np.concatenate([key * 2**32 + c["game"] for key, c in chunks]),
        sources=sources,
    )


def read_excluded(paths):
    """Realpaths listed in the --exclude-parts JSON files (each a list of paths)."""
    out = set()
    for path in paths or ():
        with open(path) as f:
            listed = json.load(f)
        if not isinstance(listed, list):
            raise ValueError(f"{path}: expected a JSON list of part paths")
        out.update(os.path.realpath(p) for p in listed)
    return out


def list_parts(data_dirs, excluded):
    """Every part of every --data dir, validated as load_data does (finished meta,
    distinct recorder seeds, part count, total positions). -> (parts, counts,
    sources): parts [(dir index, path)] and counts with the excluded ones left
    out; sources one dict per dir, with parts/positions excluded added."""
    parts, counts, sources, seeds = [], [], [], set()
    for d_i, data_dir in enumerate(data_dirs):
        meta = read_data_meta(data_dir)
        seed = meta["args"]["seed"]
        if seed in seeds:
            raise ValueError(f"two --data dirs share recorder seed {seed}: same games twice?")
        seeds.add(seed)
        paths = sorted(glob.glob(os.path.join(data_dir, "part_*.npz")))
        n_expected = meta["args"]["games"] // meta["args"]["chunk"]
        if len(paths) != n_expected:
            raise ValueError(f"{data_dir}: {len(paths)} parts, meta expects {n_expected}")
        n_dir = n_out = k_out = 0
        for path in paths:
            with np.load(path) as part:
                n = len(part["z"])
            n_dir += n
            if os.path.realpath(path) in excluded:
                n_out += n
                k_out += 1
                continue
            parts.append((d_i, path))
            counts.append(n)
        if n_dir != meta["positions"]:
            raise ValueError(f"{data_dir}: {n_dir} positions in parts, meta says {meta['positions']}")
        sources.append({"dir": os.path.abspath(data_dir), "recorder_seed": seed,
                        "model_sha256": meta["model_sha256"],
                        "parts_excluded": k_out, "positions_excluded": n_out,
                        **{k: meta.get(k) for k in ("games_kept", "capped", "positions",
                                                "W", "D", "L", "mean_plies")}})
    return parts, counts, sources


def load_sample(data_dirs, excluded, n, seed):
    """two_stage_sample of n positions over the non-excluded parts of data_dirs.
    -> (Data, mix dict, realpaths of the candidate parts)."""
    parts, counts, sources = list_parts(data_dirs, excluded)
    if not parts:
        raise ValueError("no part left to sample after --exclude-parts")
    picks = two_stage_sample(parts, counts, n, np.random.default_rng(seed))
    chunks = []
    for (d_i, path), rows in picks:
        with np.load(path) as part:
            chunks.append((d_i, take_rows(part, rows)))
    data = assemble(chunks, sources)
    total = sum(counts)
    n_got = len(data.z)
    dirs = []
    for d_i, src in enumerate(sources):
        avail = sum(c for (d, _), c in zip(parts, counts) if d == d_i)
        got = sum(len(r) for (d, _), r in picks if d == d_i)
        dirs.append({"dir": src["dir"], "parts_available": sum(d == d_i for d, _ in parts),
                     "parts_drawn": sum(d == d_i for (d, _), _ in picks),
                     "positions_available": avail, "share_buffer": avail / total,
                     "positions_sampled": got, "share_sample": got / n_got,
                     "parts_excluded": src["parts_excluded"]})
    mix = {"n_requested": n, "n_sampled": n_got, "seed": seed, "positions_available": total,
           "parts_drawn": len(picks), "dirs": dirs}
    return data, mix, {os.path.realpath(p) for _, p in parts}


def holdout_parts(holdout_dir):
    paths = sorted(glob.glob(os.path.join(holdout_dir, "part_*.npz")))
    if not paths:
        raise ValueError(f"--holdout-dir {holdout_dir} has no part_*.npz")
    return paths


def load_holdout_dir(holdout_dir):
    """Every row of every part in the dir; game_key prefix = part order."""
    chunks = []
    for i, path in enumerate(holdout_parts(holdout_dir)):
        with np.load(path) as part:
            chunks.append((i, take_rows(part, np.arange(len(part["z"]), dtype=np.int64))))
    return assemble(chunks, [{"dir": os.path.abspath(holdout_dir)}])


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
# What trains (--train)
# ---------------------------------------------------------------------------

@dataclass
class Locked:
    mode: str           # --train
    trained: tuple      # top-level module names that train
    frozen: tuple       # the other modules (nn.Module): no grad, kept in eval mode
    params: list        # trainable parameters, in model.parameters() order
    names: list         # their state_dict names

    @property
    def policy_loss(self):
        """The policy CE is part of the training loss (else a diagnostic only)."""
        return self.mode == "both"


def lock(model, mode):
    """requires_grad_(False) on every module outside TRAINED_MODULES[mode].
    Raises ValueError if the model's parameter/buffer-holding top-level modules
    are not exactly ALL_MODULES."""
    holders = {n for n, m in model.named_children()
               if next(m.parameters(), None) is not None or next(m.buffers(), None) is not None}
    if holders != set(ALL_MODULES):
        raise ValueError(f"model modules {sorted(holders)} != expected {sorted(ALL_MODULES)}")
    trained = TRAINED_MODULES[mode]
    frozen = tuple(getattr(model, n) for n in ALL_MODULES if n not in trained)
    for m in frozen:
        m.requires_grad_(False)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    return Locked(mode=mode, trained=trained, frozen=frozen,
                  params=[p for _, p in named], names=[n for n, _ in named])


def train_mode(model, locked):
    """model.train(), then every locked module back to eval. ChessModel.forward
    runs every branch, so a locked BatchNorm left in train mode would move its
    running_mean / running_var / num_batches_tracked."""
    model.train()
    for m in locked.frozen:
        m.eval()


def selection_metric(row, mode):
    """Best-epoch metric: CE + MSE when the policy trains, value MSE alone otherwise."""
    if mode == "both":
        return row["holdout_policy_ce"] + row["holdout_value_mse"]
    return row["holdout_value_mse"]


def locked_entries(state, trained):
    """state_dict keys outside the trained modules (params AND buffers)."""
    return [k for k in state if k.split(".")[0] not in trained]


def first_locked_change(best_state, start_state, trained):
    """First locked key whose tensor is not torch.equal to the start net's, or None.
    A key present in only one of the two state_dicts counts as a change."""
    if best_state.keys() != start_state.keys():
        return sorted(best_state.keys() ^ start_state.keys())[0]
    for k in locked_entries(start_state, trained):
        if not torch.equal(best_state[k], start_state[k]):
            return k
    return None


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


def train_epoch(model, opt, data, rows, batch_size, device, gen, locked):
    train_mode(model, locked)
    perm = rows[torch.randperm(len(rows), generator=gen)]
    sums, n = np.zeros(2), 0
    for lo in range(0, len(perm), batch_size):
        b = perm[lo:lo + batch_size]
        x, T, M, z = batch(data, b, device)
        policy, value = model(x, apply_tanh=True)
        if not locked.policy_loss:
            policy = policy.detach()  # CE is a diagnostic: no graph, no grads
        policy_loss, value_loss, _ = expert_loss(policy, value, T, M, z)
        # The policy CE is dropped, not 0-weighted: a 0-weighted loss would
        # still give the policy head zero grads, and AdamW would decay it.
        loss = policy_loss + value_loss if locked.policy_loss else value_loss
        losses = torch.stack([policy_loss, value_loss]).detach().cpu().numpy()
        if not np.isfinite(losses).all():
            raise NonFinite(f"non-finite loss {losses.tolist()} at batch offset {lo}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(locked.params, 1.0)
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
    out_dir = os.path.dirname(os.path.abspath(out))
    return {"model": out, "meta": stem + ".meta.json",
            "report": os.path.join(out_dir, "train.report.json"),
            "error": stem + ".error.pth",
            "sample_mix": os.path.join(out_dir, "sample_mix.json")}


def validate(args, paths):
    if _under_saved_models(args.out):
        return f"refusing to write under a saved_models directory: {args.out}"
    sampling = args.sample_positions is not None
    for key in ("model", "meta", "report", "error") + (("sample_mix",) if sampling else ()):
        if os.path.lexists(paths[key]):
            return f"refusing to overwrite {paths[key]}"
    if not sampling and (args.exclude_parts or args.holdout_dir):
        return "--exclude-parts and --holdout-dir need --sample-positions"
    if sampling and (args.sample_positions < 1 or not args.holdout_dir):
        return "--sample-positions needs N >= 1 and --holdout-dir"
    for path in args.exclude_parts or ():
        if not os.path.isfile(path):
            return f"--exclude-parts file not found: {path}"
    for d in args.holdout_dir or ():
        if not os.path.isdir(d):
            return f"--holdout-dir not found: {d}"
    if args.holdout_dir and len({os.path.realpath(d) for d in args.holdout_dir}) != len(args.holdout_dir):
        return "a --holdout-dir is listed twice"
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


def _eval_extra(model, extra, batch_size, device, row):
    """Evaluate the extra holdouts [(name, Data)] into row["extra_holdouts"]."""
    if not extra:
        return
    row["extra_holdouts"] = {}
    for name, d in extra:
        m = evaluate(model, d, torch.arange(len(d.z)), batch_size, device)
        row["extra_holdouts"][name] = m
        print(f"       holdout {name}: ce {m['holdout_policy_ce']:.4f}  "
              f"vmse {m['holdout_value_mse']:.4f}  top1 {m['holdout_top1_vs_pi']:.4f}",
              flush=True)


def fit(model, opt, data, train_rows, hold_rows, args, device, gen, locked,
        hold_data=None, extra=()):
    """Epoch 0 evaluation, then up to args.epochs epochs with early stopping on
    selection_metric. -> (per-epoch rows, best state_dict on CPU, best epoch).
    hold_rows index hold_data (default: data); extra [(name, Data)] holdouts are
    evaluated each epoch and reported only. With args.export "final" every epoch
    runs (no early stop) and the last epoch's weights are returned.
    Raises NonFinite."""
    hold_data = data if hold_data is None else hold_data
    final = getattr(args, "export", "best") == "final"
    t0 = time.perf_counter()
    row = {"epoch": 0, **evaluate(model, hold_data, hold_rows, args.batch, device)}
    row["seconds"] = time.perf_counter() - t0
    rows = [row]
    print(_fmt(row), flush=True)
    _eval_extra(model, extra, args.batch, device, row)
    best_metric = selection_metric(row, args.train)
    best_state, best_epoch, bad = cpu_state_dict(model), 0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        row = {"epoch": epoch,
               **train_epoch(model, opt, data, train_rows, args.batch, device, gen, locked)}
        row.update(evaluate(model, hold_data, hold_rows, args.batch, device))
        row["seconds"] = time.perf_counter() - t0
        rows.append(row)
        print(_fmt(row), flush=True)
        _eval_extra(model, extra, args.batch, device, row)
        if final:
            continue
        metric = selection_metric(row, args.train)
        if metric < best_metric:
            best_metric, best_state, best_epoch, bad = metric, cpu_state_dict(model), epoch, 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no holdout improvement for {bad} epoch(s)", flush=True)
                break
    if final:
        best_state, best_epoch = cpu_state_dict(model), rows[-1]["epoch"]
    return rows, best_state, best_epoch


def train(args):
    paths = output_paths(args.out)
    if (msg := validate(args, paths)) is not None:
        return fail(msg)
    start_state = torch.load(args.model, map_location="cpu", weights_only=True)
    if is_policy_only(start_state):
        return fail(f"{args.model} is policy-only; expert iteration needs a value head")
    mix, hold_data, extra = None, None, []
    try:
        if args.sample_positions is None:
            data = load_data(args.data, args.holdout_frac)
        else:
            excluded = read_excluded(args.exclude_parts)
            data, mix, candidates = load_sample(args.data, excluded, args.sample_positions,
                                                args.sample_seed)
            held = {os.path.realpath(p) for d in args.holdout_dir for p in holdout_parts(d)}
            if held & candidates:
                return fail(f"{len(held & candidates)} holdout part(s) could be sampled for "
                            f"training, e.g. {sorted(held & candidates)[0]}: list them in "
                            f"--exclude-parts")
            hold_data = load_holdout_dir(args.holdout_dir[0])
            extra = [(os.path.basename(os.path.normpath(d)), load_holdout_dir(d))
                     for d in args.holdout_dir[1:]]
    except (ValueError, OSError) as e:
        return fail(str(e))
    if args.policy_target == "onehot":
        data = onehot_data(data)
        if hold_data is not None:
            hold_data = onehot_data(hold_data)
        extra = [(name, onehot_data(d)) for name, d in extra]
        print("policy target: one-hot on the most-visited move", flush=True)
    if hold_data is None:
        hold_rows = torch.nonzero(data.holdout).squeeze(1)
        train_rows = torch.nonzero(~data.holdout).squeeze(1)
        hold_keys = data.game_key[hold_rows.numpy()]
    else:
        hold_rows = torch.arange(len(hold_data.z))
        train_rows = torch.arange(len(data.z))
        hold_keys = hold_data.game_key
    if len(hold_rows) == 0 or len(train_rows) == 0:
        return fail(f"empty split: {len(train_rows)} train / {len(hold_rows)} holdout positions")
    split_games = {"train": int(len(np.unique(data.game_key[train_rows.numpy()]))),
                   "holdout": int(len(np.unique(hold_keys)))}
    print(f"data: {len(data.z)} positions from {len(args.data)} dir(s) | train "
          f"{len(train_rows)} pos / {split_games['train']} games | holdout "
          f"{len(hold_rows)} pos / {split_games['holdout']} games", flush=True)
    if mix is not None:
        print(f"sample: {mix['n_sampled']} of {mix['positions_available']} positions "
              f"(asked {mix['n_requested']}, seed {mix['seed']}) from {mix['parts_drawn']} parts",
              flush=True)
        for d in mix["dirs"]:
            print(f"  {d['dir']}: buffer share {d['share_buffer']:.4f}  sample share "
                  f"{d['share_sample']:.4f}  ({d['positions_sampled']} pos, "
                  f"{d['parts_drawn']}/{d['parts_available']} parts drawn, "
                  f"{d['parts_excluded']} excluded)", flush=True)
        for name, d in extra:
            print(f"extra holdout {name}: {len(d.z)} positions", flush=True)

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = play.load_model(args.model, device)
    start = play.load_model(args.model, device)
    try:
        locked = lock(model, args.train)
    except ValueError as e:
        return fail(str(e))
    trainable_numel = sum(p.numel() for p in locked.params)
    print(f"train {args.train}: {len(locked.names)} trainable tensors / {trainable_numel} "
          f"params; locked modules: {[n for n in ALL_MODULES if n not in locked.trained]}",
          flush=True)
    opt = torch.optim.AdamW(locked.params, lr=args.lr, weight_decay=args.wd)
    gen = torch.Generator().manual_seed(args.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t_start = time.perf_counter()
    print("epoch  tr_pol_ce  tr_val_mse  ho_pol_ce  ho_val_mse  ho_top1  ho_mse0  seconds",
          flush=True)
    try:
        rows, best_state, best_epoch = fit(model, opt, data, train_rows, hold_rows, args,
                                           device, gen, locked, hold_data=hold_data,
                                           extra=extra)
    except NonFinite as e:
        publish_exclusive(_torch_writer(cpu_state_dict(model)), paths["error"])
        print(f"expert_train: {e}; weights saved to {paths['error']}", file=sys.stderr)
        return 2
    train_seconds = time.perf_counter() - t_start

    # The start file's own entries, plus any the loader filled in: a checkpoint
    # saved without BatchNorm num_batches_tracked loads with the default counter.
    reference = {**cpu_state_dict(start), **start_state}
    n_locked = len(locked_entries(reference, locked.trained))
    if (key := first_locked_change(best_state, reference, locked.trained)) is not None:
        print(f"expert_train: locked entry {key} of the best-epoch ({best_epoch}) state "
              f"differs from the start net; nothing written", file=sys.stderr)
        return 3
    print(f"locked check: {n_locked} state_dict entries outside the trained modules "
          f"equal the start net", flush=True)

    model.load_state_dict(best_state)
    drift = drift_vs_start(model, start, device)
    by = "" if args.train == "both" else " (by holdout_value_mse)"
    by = " (--export final: the last epoch, not selected)" if args.export == "final" else by
    print(f"best epoch {best_epoch}{by} | drift vs start on human probe: "
          f"kl {drift['kl_start']:.4f}  entropy {drift['entropy']:.3f} "
          f"(start {drift['entropy_start']:.3f})  top1_agree {drift['top1_agree_start']:.3f}",
          flush=True)

    best_row = next(r for r in rows if r["epoch"] == best_epoch)
    trainable = {"train": args.train, "trainable_params": locked.names,
                 "trainable_tensors": len(locked.names), "trainable_numel": trainable_numel,
                 "policy_head_stale": args.train == "value",
                 "locked_check": {"entries": n_locked, "passed": True}}
    meta = {
        "start_model": os.path.abspath(args.model),
        "start_sha256": sha256_file(args.model),
        "data": data.sources,
        "positions": {"train": int(len(train_rows)), "holdout": int(len(hold_rows))},
        "games": split_games,
        "epochs_run": len(rows) - 1, "best_epoch": best_epoch, **trainable,
        "args": vars(args), "git_head": git_head(), "finished_utc": _utc_now(),
    }
    if mix is not None:
        meta["sample"] = mix
        meta["holdout_dirs"] = [os.path.abspath(d) for d in args.holdout_dir]
    report = {
        "args": vars(args), "epochs": rows, "best_epoch": best_epoch, "export": args.export,
        "holdout_policy_ce": {"start": rows[0]["holdout_policy_ce"],
                              "best": best_row["holdout_policy_ce"]},
        "holdout_value_mse": {"start": rows[0]["holdout_value_mse"],
                              "best": best_row["holdout_value_mse"]},
        "holdout_top1_vs_pi": {"start": rows[0]["holdout_top1_vs_pi"],
                               "best": best_row["holdout_top1_vs_pi"]},
        "drift": drift, "train_seconds": round(train_seconds, 1),
        "positions": meta["positions"], "games": split_games, **trainable,
    }
    published = []
    writes = [("report", _json_writer(report)), ("meta", _json_writer(meta))]
    if mix is not None:
        writes.append(("sample_mix", _json_writer(mix)))
    writes.append(("model", _torch_writer(best_state)))  # model last: means complete
    try:
        for key, write in writes:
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
    p.add_argument("--train", default="both", choices=sorted(TRAINED_MODULES),
                   help="what trains: both (default), value (trunk + value head, z only; "
                        "policy head locked and stale), value-head (value head only)")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--holdout-frac", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    p.add_argument("--sample-positions", type=int, default=None,
                   help="train on a two-stage position-uniform sample of N positions "
                        "(needs --holdout-dir)")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--exclude-parts", nargs="+", default=None,
                   help="JSON files, each a list of part paths never sampled")
    p.add_argument("--holdout-dir", nargs="+", default=None,
                   help="dirs of part files to evaluate on; the first selects the best epoch")
    p.add_argument("--policy-target", default="visits", choices=["visits", "onehot"],
                   help="visits: train toward the stored visit distribution pi (default); "
                        "onehot: toward its most-visited move only")
    p.add_argument("--export", default="best", choices=["best", "final"],
                   help="best (default): best holdout epoch, epoch 0 included; "
                        "final: the last epoch's weights, no early stop")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# diag (continuous loop M5)
# ---------------------------------------------------------------------------

def prior_stats(model, data, batch_size, device):
    """Mean entropy of the model's prior over the stored legal moves, and the
    share of rows whose prior top-1 is not among pi's most-visited moves."""
    model.eval()
    ent = miss = 0.0
    rows = torch.arange(len(data.z))
    with torch.no_grad():
        for lo in range(0, len(rows), batch_size):
            b = rows[lo:lo + batch_size]
            x, T, M, _ = batch(data, b, device)
            policy, _ = model(x)
            flat = flatten_logits(policy).masked_fill(~M, float("-inf"))
            logp = torch.log_softmax(flat, 1)
            p = logp.exp()
            ent += float(-(p * logp.masked_fill(~M, 0.0)).sum())
            pick = T.gather(1, flat.argmax(1, keepdim=True)).squeeze(1)
            miss += float((pick != T.max(1).values).sum())
    return {"prior_entropy_mean": ent / len(rows), "pi_argmax_ne_prior_top1": miss / len(rows)}


def diag(args):
    try:
        meta = read_data_meta(args.data)
    except ValueError as e:
        return fail(str(e))
    sha = sha256_file(args.model)
    if sha != meta["model_sha256"]:
        return fail(f"{args.model} (sha {sha[:12]}) did not generate {args.data} "
                    f"(meta sha {meta['model_sha256'][:12]})")
    try:
        parts, counts, _ = list_parts([args.data], set())
    except ValueError as e:
        return fail(str(e))
    picks = two_stage_sample(parts, counts, args.n, np.random.default_rng(args.seed))
    chunks = []
    for (_, path), rows in picks:
        with np.load(path) as part:
            chunks.append((0, take_rows(part, rows)))
    data = assemble(chunks, [])
    device = torch.device(args.device)
    model = play.load_model(args.model, device)
    capped, kept = meta.get("capped", 0), meta["games_kept"]
    res = {"model": os.path.abspath(args.model), "model_sha256": sha,
           "data": os.path.abspath(args.data), "n": int(len(data.z)), "seed": args.seed,
           **prior_stats(model, data, 1024, device),
           "mean_plies": meta["mean_plies"], "W": meta["W"], "D": meta["D"], "L": meta["L"],
           "games_kept": kept, "capped": capped, "capped_share": capped / (kept + capped),
           "finished_utc": _utc_now()}
    print(json.dumps(res, indent=2), flush=True)
    if args.out:
        save_json(res, args.out)
    return 0


def parse_diag_args(argv):
    p = argparse.ArgumentParser(prog="expert_train diag",
                                description="M5: the generator's prior on its own data")
    p.add_argument("--model", required=True, help="the net that generated --data")
    p.add_argument("--data", required=True, help="one selfplay_gen output dir")
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="JSON file to write")
    p.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    return p.parse_args(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "diag":
        return diag(parse_diag_args(argv[1:]))
    return train(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
