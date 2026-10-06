"""Train a standalone value network on HUMAN game outcomes (experiment HV).

Every value experiment so far read features from a trunk that policy
supervision shaped: the policy head gets a 4,672-way target at every position
and the value head gets one scalar, so the shared features are policy features
and the value head is stuck reading them. Unfreezing that trunk was the only
intervention that ever moved the plateau, which is the direct evidence that
the trunk — not the head, its width, its data volume or its optimisation — is
what is left to test.

HV tests it the AlphaGo-2016 way, which this project has never actually run: a
SEPARATE value network with its OWN body, random init, sharing no weights with
the policy net, regressed on (state, outcome) pairs. Random init is affordable
here only because human data is abundant (~288M reachable positions against
the 1.32M self-play samples that forced warm-starting before).

WHAT THIS COMPARES AGAINST, and why it is not the number in the plan
-------------------------------------------------------------------
The plan gives R^2 0.122 / 0.152 / 0.257 for model_225000 on the three slices
below. Re-measured with this module's eval code the same checkpoint lands
somewhere else, and not by a constant offset — two slices come out lower and
one higher — so the published figures describe a different eval sample. Worse,
`runs/10m/log_training.txt` shows the 10m run exhausted every month in the
corpus before step 225,000, 2025-06 included: the reference checkpoint had
ALREADY TRAINED on the month HV holds out, so its number there is an
in-training score and HV's is a held-out one.

So this module compares against no constant at all. It loads the reference
checkpoint read-only and scores it on the EXACT SAME position tensors HV is
scored on, every run, and reports the paired difference with a game-clustered
bootstrap CI. The live numbers are `report.baseline.r2` and the per-slice
`delta_r2`; TARGET_R2 is kept only as the historical figure. Nothing here
quotes an R^2, deliberately: the absolute level depends on how the eval slice
is sampled (see below), so any constant in a docstring goes stale the moment
that changes.

WHAT AN R^2 ON THESE SLICES CAN AND CANNOT RESOLVE
--------------------------------------------------
Positions inside one game share one outcome, one opening and one clock, so the
independent unit is the GAME. Reading 20,000 consecutive positions off the head
of a file gives ~222 games, and a game-clustered bootstrap on that puts the 95%
CI half-width near +-0.066 — six times the effect the plan wants to resolve. The
eval sets therefore take at most EVAL_POSITIONS_PER_GAME positions per game, so
20,000 positions span ~5,000 games and the same bootstrap gives a half-width
near +-0.009 (SD 0.005 against 0.036 before). Compare like with like: the
bootstrap SD is roughly a fifth of the CI width and the two are easy to mix up.

Which plies those are matters as much as how many games. Ply 0 is the standard
starting position, byte-identical across every standard game: 1,000 of 1,000
sampled were identical, and any model can only emit one constant there (the
reference net's prediction SD on that block is exactly 0.0000) — a quarter of the slice, and a
guaranteed tie in the paired delta.

The last ply fails for the opposite reason: it is near-label-CONSTANT. The
side to move at ply n-1 is the side that plays the game's last move, so the
winner delivers mate or the loser resigns after the winner's move — measured on
5,000 real tc>=300s games, 96% of the decisive ones carry z = +1 there (label
variance 0.283 against 0.699 in the interior). A model that has learned only
"if I am to move and the game is about to end, I won" scores on that block, and
including it lifted the slice from R^2 0.206 to 0.284. That is a side-to-move
parity artifact, not evaluation skill.

So the sampler takes INTERIOR plies, evenly spread. Because that choice moves
the absolute level by more than the effect being measured, the verdict is the
paired in-run delta and never a comparison of levels across runs or against the
plan.

One asymmetry this creates, deliberately: training streams every ply of
consecutive games while the eval slices are 4 spread interior plies per game.
R^2 is a property of the eval distribution, and the baseline is scored on the
identical tensors, so the comparison is unaffected.

WHAT THIS MODULE NEVER TOUCHES
------------------------------
It never writes the policy net, and it never touches the supervised run's
state. It owns its own DataLoaders rather than a DataLoaderCluster, for three
reasons that are not stylistic:
  1. The cluster CREATES runs/<run>/checkpoint at import-time construction,
     reads pgn_checkpoint.log (plus optimizer/scheduler/scaler .pth), and
     REWRITES that cursor at every file boundary — HV crosses ~17 of them in a
     50,000-step run, so it would clobber the live run's resume point 17 times.
     It also appends to runs/<run>/log_training.txt.
  2. It seeks to the checkpointed byte offset, so HV would start mid-file at
     whatever position the supervised run happens to have reached, and from a
     different place on every rerun — the curve would not be reproducible.
  3. Its file list is the whole data/training directory with no exclusion hook,
     so it cannot hold out a month.
Corpus order here is `sorted(os.listdir)` on the lichess_elite_*.pgn names,
which is identical to the cluster's hardcoded 2020-2025 year/month loop on the
real directory; the two would diverge only for a file outside that range or
with a non-YYYY-MM suffix.

Usage:
    python -m chess_engine.value_net_human --run 10m --steps 50000
    python -m chess_engine.value_net_human --run 10m --steps 200 \
        --eval-positions 2000 --eval-every 100 --checkpoint-every 200
"""

import argparse
import collections
import json
import math
import os
import re
import subprocess
import time

import numpy as np
import torch
from torch.optim import AdamW

from chess_engine.model.model import ChessModel, value_head_shape
from chess_engine.utils import run_config
from chess_engine.utils.dataloader import (
    MAX_EMPTY_REFILLS,
    MAX_GAMES_PER_READ,
    DataLoader,
)
from chess_engine.value_finetune import (
    _assert_absent,
    _assert_safe_out_path,
    _file_sha256,
    _write_atomic,
)

EXPERIMENT = "HV"

# Geometry: 128,089 parameters on the value path (62,016 trunk + 66,073 head),
# 33% of the policy net's 383,830. Smaller than the policy net per the plan,
# but with a wider value head than the 4-channel squeeze that earlier
# experiments showed to be the bottleneck once the trunk was frozen.
NUM_BLOCKS = 3
NUM_CHANNELS = 32
VALUE_CHANNELS = 8
VALUE_HIDDEN = 128

# The model's own policy head is dead weight. It rides along unused so the
# checkpoint stays an ordinary ChessModel state_dict that existing tooling can
# load; nothing reads its output and no gradient reaches it (measured: every
# policy parameter's .grad stays None, so AdamW's weight decay never moves it).
POLICY_HEAD_MODULES = ("conv_policy", "bn_policy", "conv_policy_out")

# Optimisation mirrors supervised_learning so a difference in the curve is a
# difference in architecture, not in hyperparameters.
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH = 1280
LR_DECAY_EVERY_STEPS = 5000
# supervised_learning.batch_size. The equal-compute control pairs HV's step N with
# the supervised run's step N, which is only equal DATA when the batch matches.
SUPERVISED_BATCH = 1280
LR_DECAY_GAMMA = 0.99

STEPS = 50000
EVAL_EVERY = 2500
CHECKPOINT_EVERY = 5000
LOG_EVERY = 100
EVAL_POSITIONS = 20000
EVAL_POSITIONS_PER_GAME = 4   # see "what an R^2 can resolve" above
EVAL_BATCH = 1024
BOOTSTRAP_RESAMPLES = 300
# Checkpoints averaged into the late-window summary. A single checkpoint's
# bootstrap CI covers slice sampling only; measured, checkpoint-to-checkpoint
# scatter is ~3x wider, so the headline carries the window as well.
LATE_WINDOW = 4
# Consecutive games an eval slice may consume without yielding a position
# before it gives up. Mirrors dataloader.MAX_EMPTY_REFILLS' job for the
# one-game-at-a-time read.
MAX_EMPTY_GAMES = 5000

TRAINING_DIR = "data/training"
VALIDATION_PGN = "data/validation/lichess_elite_2020-06.pgn"
# The standard supervised eval set is the first 100 games of this file; skip
# well past them so HV's 2020-06 number is not scored on positions any run has
# used for model selection.
VALIDATION_SKIP_GAMES = 300
HOLDOUT_MONTH = "2025-06"
# Fixed at 300s regardless of the run's own training filter: the reference
# figure was measured on a >= 300s slice, and the comparison is only meaningful
# against the same population.
EVAL_MIN_TC_SECONDS = 300
# Historical only. The live comparison is BASELINE_MODEL scored in-run; see the
# module docstring for why this constant is not reproducible from this code.
TARGET_R2 = 0.257
BASELINE_MODEL = "runs/10m/checkpoint/saved_models/model_225000.pth"

OUT_SUBDIR = "value_net_hv"
# Trailing step in a checkpoint name: model_225000.pth, hv_b3c32_50000.pth.
_CKPT_STEP_RE = re.compile(r"_(\d+)\.pth$")
# Directories that belong to the self-play value work. The plan is explicit
# that nothing HV produces may land in either.
FORBIDDEN_OUT_DIRS = ("value_net", "value_finetune")


def month_pgn(month, directory=TRAINING_DIR):
    return os.path.join(directory, f"lichess_elite_{month}.pgn")


def adjacent_months(month):
    """The month either side, as YYYY-MM. Temporal neighbours of the held-out
    month are the ones whose presence in training most flatters HV."""
    year, mon = (int(p) for p in month.split("-"))
    out = []
    for delta in (-1, 1):
        m = mon + delta
        y = year + (m - 1) // 12
        out.append(f"{y:04d}-{(m - 1) % 12 + 1:02d}")
    return out


def training_files(holdout_month, directory=TRAINING_DIR):
    """Corpus order (sorted == chronological, names are zero-padded), minus the
    held-out month.

    Missing held-out file is an error rather than a no-op exclusion: the same
    month is one of the eval slices, so a typo would otherwise train on the
    month it then claims to be held out on.
    """
    held = os.path.basename(month_pgn(holdout_month))
    names = sorted(n for n in os.listdir(directory)
                   if n.startswith("lichess_elite_") and n.endswith(".pgn"))
    if held not in names:
        raise FileNotFoundError(
            f"held-out month {holdout_month!r} ({held}) is not in {directory}; "
            "it must exist there to be excluded from training and scored on"
        )
    files = [os.path.join(directory, n) for n in names if n != held]
    if not files:
        raise ValueError(f"no training PGNs left in {directory} after excluding {held}")
    return files


def assert_holdout_excluded(files, holdout_month):
    """The one invariant that makes the headline number mean anything."""
    held = os.path.basename(month_pgn(holdout_month))
    leaked = [f for f in files if os.path.basename(f) == held]
    if leaked:
        raise ValueError(
            f"held-out month {holdout_month!r} appears in the training stream "
            f"({leaked}); its R^2 would be a training score, not a held-out one"
        )


def default_eval_slices(holdout_month, training_dir=TRAINING_DIR):
    """The three slices the plan's three reference figures were measured on.

    The two `holdout_month` slices overlap: the tc-filtered one reads further
    into the same file, so it contains every rapid game the unfiltered one
    holds — measured at ~8% of the tc300 slice. They answer different questions
    (how much of the ceiling is the clock?) and neither is in training.
    """
    return [
        {"name": "2020-06_all_tc", "path": VALIDATION_PGN,
         "min_tc_seconds": None, "skip_games": VALIDATION_SKIP_GAMES},
        {"name": f"{holdout_month}_all_tc",
         "path": month_pgn(holdout_month, training_dir),
         "min_tc_seconds": None, "skip_games": 0},
        {"name": f"{holdout_month}_tc{EVAL_MIN_TC_SECONDS}",
         "path": month_pgn(holdout_month, training_dir),
         "min_tc_seconds": EVAL_MIN_TC_SECONDS, "skip_games": 0},
    ]


class PositionStream:
    """Fixed-size position batches from the training PGNs, one file at a time.

    Mirrors DataLoaderCluster's read pattern — corpus order, buffer the
    overshoot so every batch has the same shape (an MPS allocator requirement,
    not a preference) — but owns its loaders so it writes nothing: no PGN
    cursor, no optimizer state, no corpus-progress log line, and no seek to
    another run's byte offset.
    """

    def __init__(self, files, min_tc_seconds=None, start_file_index=0):
        if not files:
            raise ValueError("PositionStream needs at least one PGN file")
        if not 0 <= start_file_index < len(files):
            raise ValueError(
                f"start_file_index {start_file_index} outside [0, {len(files)})")
        self.files = list(files)
        self.min_tc_seconds = min_tc_seconds
        self.loaders = []
        try:
            for path in self.files:
                self.loaders.append(DataLoader(path, training_mode=True,
                                               min_tc_seconds=min_tc_seconds))
        except Exception:
            # Close what was opened; 64 handles would otherwise sit until GC.
            self.close()
            raise
        # A resumed run starts where its predecessor stopped reading, so the
        # continuation sees NEW months rather than re-reading the same ones.
        # Month granularity, not byte granularity: the predecessor's exact
        # offset is not in its checkpoint, so part of one month is re-read.
        self.idx = start_file_index
        self.start_file_index = start_file_index
        self._X, self._z = [], []
        self._empty_refills = 0
        self.files_exhausted = 0
        # Ordered record of every file actually read from, so the report can
        # state which months HV trained on instead of which it was offered.
        self.files_seen = [os.path.basename(self.files[self.idx])]

    @property
    def current_file(self):
        return self.loaders[self.idx].filename

    def _refill(self, n_positions):
        loader = self.loaders[self.idx]
        X, _, z = loader.get_data(MAX_GAMES_PER_READ,
                                  min_positions=n_positions - len(self._z))
        self._X.extend(X)
        self._z.extend(z)
        if loader.reached_eof:
            # The loader has already reopened its own file at the top; advance
            # so the corpus is read in order rather than looping one month.
            self.files_exhausted += 1
            self.idx = (self.idx + 1) % len(self.loaders)
            name = os.path.basename(self.current_file)
            if name not in self.files_seen:
                self.files_seen.append(name)

    def get_batch(self, n_positions):
        """Exactly n_positions as (X float32 (n,21,8,8), z float32 (n,1))."""
        while len(self._z) < n_positions:
            before = len(self._z)
            self._refill(n_positions)
            if len(self._z) == before:
                self._empty_refills += 1
                if self._empty_refills >= MAX_EMPTY_REFILLS:
                    raise RuntimeError(
                        f"{MAX_EMPTY_REFILLS} consecutive reads produced no "
                        f"positions (currently {self.current_file}); the time-"
                        f"control filter (>= {self.min_tc_seconds}s) may reject "
                        "every game, or the PGN files are unreadable."
                    )
            else:
                self._empty_refills = 0
        X = torch.stack(self._X[:n_positions], dim=0)
        z = torch.stack(self._z[:n_positions]).unsqueeze(1)
        del self._X[:n_positions]
        del self._z[:n_positions]
        return X, z

    def close(self):
        for loader in self.loaders:
            loader.fp.close()


def spread_indices(n, k):
    """`k` INTERIOR indices spread evenly over a game of `n` positions.

    Never ply 0 and never ply n-1. Ply 0 is the standard starting position,
    identical in every standard game, so a model can only emit a constant there
    and the block explains nothing while carrying a quarter of the variance.
    Ply n-1 is the opposite: the game is decided and both nets are confidently
    right. Neither ply asks the question HV exists to answer, and including
    them moved the measured level by more than the effect being measured.

    Returns fewer than k indices for a game with less interior than that, and
    NOTHING for a game of 2 plies or fewer, which has no interior at all.
    """
    if n <= 2:
        # No interior exists. Dropping the game keeps "never ply 0" absolute:
        # 0.08% of real games are this short, and admitting them would put a
        # handful of copies of the shared starting position back in the slice.
        return []
    lo, hi = 1, n - 2                       # the interior, inclusive
    span = hi - lo + 1
    if span <= k:
        return list(range(lo, hi + 1))
    # Quantile midpoints of the interior: evenly spread, both ends excluded.
    return [lo + int((i + 0.5) * span / k) for i in range(k)]


def build_eval_set(path, n_positions, min_tc_seconds=None, skip_games=0,
                   positions_per_game=EVAL_POSITIONS_PER_GAME):
    """Encode ~n_positions of `path`, at most `positions_per_game` per game.

    Returns (X, z, game_id). Games are read one at a time so the game boundary
    is known exactly — that boundary is what the bootstrap resamples, and
    without it a 20,000-position slice would carry the statistical weight of
    ~222 games while looking like 20,000 samples.

    Held in RAM as float32 (5.4 KB/position: 20,000 positions is ~108 MB per
    slice) because it is read at every eval and never grows.
    """
    if positions_per_game < 1:
        raise ValueError("positions_per_game must be >= 1")
    loader = DataLoader(path, training_mode=True, min_tc_seconds=min_tc_seconds)
    try:
        while loader.game_count < skip_games:
            loader.get_data(min(MAX_GAMES_PER_READ, skip_games - loader.game_count))
            if loader.reached_eof:
                raise ValueError(
                    f"{path} holds fewer than {skip_games} games to skip")
        Xs, zs, gids = [], [], []
        game = 0
        empty = 0
        while len(zs) < n_positions:
            X, _, z = loader.get_data(1)
            if not z:      # rejected by the filter, or unencodable
                # A whole file can be rejected game by game (2023-02 carries no
                # TimeControl header, so a 300s floor drops all 267k of its
                # games). Bound that the way PositionStream bounds its refills.
                empty += 1
                if empty >= MAX_EMPTY_GAMES:
                    raise RuntimeError(
                        f"{MAX_EMPTY_GAMES} consecutive games in {path} yielded "
                        f"no positions; the time-control filter "
                        f"(>= {min_tc_seconds}s) may reject every game")
            else:
                empty = 0
            if loader.reached_eof:
                # Wrapping would score the same positions twice and silently
                # shrink the slice's game count. Fail instead.
                raise ValueError(
                    f"{path} yielded only {len(zs)} of {n_positions} requested "
                    f"positions (min_tc_seconds={min_tc_seconds})")
            picks = spread_indices(len(z), positions_per_game)
            if not picks:
                continue    # too short to have an interior
            for i in picks:
                Xs.append(X[i])
                zs.append(z[i])
                gids.append(game)
            # Incremented only for a game that contributed, so ids stay
            # contiguous and every id names a real cluster.
            game += 1
    finally:
        loader.fp.close()
    X = torch.stack(Xs[:n_positions], dim=0)
    z = torch.stack(zs[:n_positions]).unsqueeze(1)
    return X, z, np.asarray(gids[:n_positions])


def r2_score(pred, target):
    """Variance of the outcome explained, against the slice's OWN mean.

    Not against constant-0: a slice whose mean is off zero (more decisive games
    for one colour) would otherwise be credited to the model. Measured, the two
    definitions differ by <0.0001 on these slices, so this is hygiene rather
    than a correction.
    """
    if pred.shape != target.shape:
        # (n,) against (n,1) broadcasts to (n,n) and returns a number that
        # looks like an R^2 and is not one.
        raise ValueError(f"shape mismatch: pred {tuple(pred.shape)} vs "
                         f"target {tuple(target.shape)}")
    sse = float(((pred - target) ** 2).sum())
    sst = float(((target - target.mean()) ** 2).sum())
    if sst == 0.0:
        raise ValueError("degenerate eval slice: every outcome is identical")
    return 1.0 - sse / sst


def _r2_np(pred, target):
    sst = ((target - target.mean()) ** 2).sum()
    if sst == 0.0:
        return None
    return 1.0 - ((pred - target) ** 2).sum() / sst


def game_groups(game_id):
    """Index arrays, one per DISTINCT game id.

    Built from np.unique rather than bincount boundaries so a non-contiguous id
    cannot silently contribute an empty cluster — a bootstrap resampling an
    empty cluster would quietly lower the effective cluster count.
    """
    game_id = np.asarray(game_id)
    if game_id.size == 0:
        return []
    order = np.argsort(game_id, kind="stable")
    _, starts = np.unique(game_id[order], return_index=True)
    return np.split(order, starts[1:])


def bootstrap_r2(pred, target, groups, baseline=None,
                 resamples=BOOTSTRAP_RESAMPLES, seed=0):
    """Game-clustered bootstrap CI for R^2, and for HV-minus-baseline.

    Resamples GAMES with replacement, because positions within a game are not
    independent draws — they share one outcome, one opening and one clock. The
    delta is computed on the SAME resample as both R^2s, which is what makes it
    a paired comparison rather than two overlapping intervals.
    """
    rng = np.random.default_rng(seed)
    n_games = len(groups)
    r2s, deltas = [], []
    for _ in range(resamples):
        pick = rng.integers(0, n_games, n_games)
        idx = np.concatenate([groups[g] for g in pick])
        t = target[idx]
        r2 = _r2_np(pred[idx], t)
        if r2 is None:
            continue
        r2s.append(r2)
        if baseline is not None:
            b = _r2_np(baseline[idx], t)
            if b is not None:
                deltas.append(r2 - b)
    out = {}
    if r2s:
        lo, hi = np.percentile(r2s, [2.5, 97.5])
        # resamples_used < resamples means some draws held only drawn games and
        # had no variance to explain; a CI built from fewer draws should say so.
        out.update(r2_ci=[round(float(lo), 4), round(float(hi), 4)],
                   r2_bootstrap_sd=round(float(np.std(r2s)), 4),
                   resamples_used=len(r2s))
    if deltas:
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        out.update(delta_ci=[round(float(lo), 4), round(float(hi), 4)],
                   delta_bootstrap_sd=round(float(np.std(deltas)), 4))
    return out


@torch.no_grad()
def predict(model, X, device, batch=EVAL_BATCH):
    """tanh(v) for every position, model in eval mode, mode restored after."""
    was_training = model.training
    model.eval()
    preds = []
    for i in range(0, len(X), batch):
        _, v = model(X[i:i + batch].to(device), apply_tanh=True)
        preds.append(v.detach().float().cpu())
    model.train(was_training)
    return torch.cat(preds)


def evaluate(model, X, z, device, game_id=None, baseline_pred=None,
             batch=EVAL_BATCH, resamples=BOOTSTRAP_RESAMPLES, baseline_r2=None,
             step_matched_pred=None):
    """R^2 and MSE of tanh(v) against z over one slice, with a bootstrap CI.

    Two comparisons, both paired on the same resampled games:
      * `baseline_pred` — the run's best checkpoint ("vs best available")
      * `step_matched_pred` — the same run at HV's step ("vs equal compute")
    """
    pred = predict(model, X, device, batch)
    exact_r2 = r2_score(pred, z)
    out = {
        "n": len(X),
        "r2": round(exact_r2, 4),
        "mse": round(float(((pred - z) ** 2).mean()), 4),
        "pred_mean": round(float(pred.mean()), 4),
        "pred_std": round(float(pred.std()), 4),
        "target_mean": round(float(z.mean()), 4),
    }
    if game_id is not None:
        # The game count is a property of the slice, not of the bootstrap, and
        # after the per-game cap it is the report's key provenance number.
        out["n_games"] = int(len(np.unique(game_id)))
        if resamples:
            groups = game_groups(game_id)
            base = None if baseline_pred is None else baseline_pred.numpy().ravel()
            out.update(bootstrap_r2(pred.numpy().ravel(), z.numpy().ravel(),
                                    groups, base, resamples))
            if step_matched_pred is not None:
                paired = bootstrap_r2(pred.numpy().ravel(), z.numpy().ravel(),
                                      groups, step_matched_pred.numpy().ravel(),
                                      resamples)
                if "delta_ci" in paired:
                    out["delta_vs_step_matched_ci"] = paired["delta_ci"]
    if baseline_pred is not None:
        # baseline_r2 is passed in when the caller already computed it once at
        # startup; recomputing per eval gives two places that can disagree.
        base_r2 = baseline_r2 if baseline_r2 is not None \
            else r2_score(baseline_pred, z)
        out["baseline_r2"] = round(base_r2, 4)
        # The comparator's own centring, because a badly-centred comparator
        # depresses its R^2 and inflates the delta — measured, that accounted
        # for 61% of HV's apparent lead at one checkpoint.
        out["baseline_pred_mean"] = round(float(baseline_pred.mean()), 4)
        # Subtract before rounding, and from the SAME unrounded r2 the other
        # delta uses: differencing rounded numbers disagrees with the bootstrap
        # delta, and made the two deltas differ by 1e-4 for identical inputs.
        out["delta_r2"] = round(exact_r2 - base_r2, 4)
    if step_matched_pred is not None:
        sm = r2_score(step_matched_pred, z)
        out["step_matched_r2"] = round(sm, 4)
        out["step_matched_pred_mean"] = round(float(step_matched_pred.mean()), 4)
        out["delta_vs_step_matched"] = round(exact_r2 - sm, 4)
    return out


def build_model(num_blocks=NUM_BLOCKS, num_channels=NUM_CHANNELS,
                value_channels=VALUE_CHANNELS, value_hidden=VALUE_HIDDEN):
    return ChessModel(verbose=False, num_blocks=num_blocks,
                      num_channels=num_channels, value_channels=value_channels,
                      value_hidden=value_hidden)


def load_any_geometry(path, device):
    """Rebuild whatever geometry a checkpoint actually has, and load it.

    The reference checkpoint is 4x64 and HV is 3x32, so nothing may assume the
    constructor defaults.
    """
    sd = torch.load(path, map_location="cpu", weights_only=True)
    channels, hidden = value_head_shape(sd)
    model = ChessModel(
        verbose=False,
        num_channels=int(sd["conv_input.weight"].shape[0]),
        num_blocks=1 + max(int(k.split(".")[1]) for k in sd
                           if k.startswith("res_layers.")),
        value_channels=channels, value_hidden=hidden,
    )
    model.load_state_dict(sd)
    return model.to(device).eval()


def param_counts(model):
    """Total, and the split that makes the plan's table comparable.

    The plan's "HV total" counts only the value path; the checkpoint also
    carries the unused policy head, so both numbers are reported rather than
    leaving a reader to wonder which one a file of a given size is.
    """
    total = sum(p.numel() for p in model.parameters())
    policy = sum(p.numel() for n, p in model.named_parameters()
                 if n.split(".")[0] in POLICY_HEAD_MODULES)
    return total, total - policy, policy


def geometry_tag(num_blocks, num_channels):
    return f"hv_b{num_blocks}c{num_channels}"


def checkpoint_steps(steps, checkpoint_every):
    """Every checkpoint this run will write, known up front so a collision
    fails now rather than three hours in."""
    if steps < 1:
        raise ValueError(f"--steps must be >= 1, got {steps}")
    if checkpoint_every < 1:
        raise ValueError(f"--checkpoint-every must be >= 1, got {checkpoint_every}")
    marks = list(range(checkpoint_every, steps + 1, checkpoint_every))
    if steps not in marks:
        marks.append(steps)
    return marks


def assert_out_dir_allowed(out_dir):
    """The plan reserves runs/*/value_net and value_finetune for the self-play
    work; an HV checkpoint landing there would be read as one of theirs."""
    parts = os.path.realpath(os.path.abspath(out_dir)).split(os.sep)
    clash = [p for p in parts if p.casefold() in FORBIDDEN_OUT_DIRS]
    if clash:
        raise ValueError(
            f"refusing to write HV artifacts into {out_dir!r}: {clash[0]!r} "
            f"belongs to the self-play value work. Use {OUT_SUBDIR}/.")


def memory_preflight():
    """Free RAM and swap before a multi-hour run (the plan's gotcha; this
    machine has OOM-killed three jobs).

    Reports rather than refuses: on this machine `vm.swapusage` reads
    `total = 0.00M` because macOS has not created a swap file yet, which the
    plan's "free swap under 1 GB" rule would misread as exhaustion.
    """
    info = {}
    try:
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10)
        page, pages = 4096, {}
        for line in vm.stdout.splitlines():
            if "page size of" in line:
                page = int(line.split("page size of")[1].split()[0])
            elif ":" in line:
                key, _, val = line.partition(":")
                val = val.strip().rstrip(".")
                if val.isdigit():
                    pages[key.strip()] = int(val)
        # macOS keeps "Pages free" near zero on purpose and holds reclaimable
        # memory in the inactive/purgeable/speculative buckets, so reporting
        # free alone prints a permanent false emergency.
        reclaimable = sum(pages.get(k, 0) for k in (
            "Pages free", "Pages inactive", "Pages purgeable",
            "Pages speculative"))
        info["free_gb"] = round(pages.get("Pages free", 0) * page / 1e9, 2)
        info["available_gb"] = round(reclaimable * page / 1e9, 2)
        swap = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True,
                              text=True, timeout=10)
        info["swap"] = swap.stdout.strip().split(":", 1)[-1].strip()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        info["error"] = str(exc)
    return info


def step_matched_checkpoint(step_matched_dir, step, batch):
    """The supervised checkpoint at HV's OWN step, from `step_matched_dir`.

    `batch` is required and has no default: the guard below is the whole point
    of the function, and a default that passes it would let a forgetful call
    site produce a mislabelled control.

    The default baseline is the run's best checkpoint, which saw 288M positions
    against HV's 64M over a 50,000-step run. That comparison answers "does HV beat a
    model trained many times longer" — 4.5x at HV's 50,000-step budget, and a
    different multiple at every checkpoint, which is why nothing here hardcodes
    it. The plan's question is whether the SHARED TRUNK
    limits the value head, and the control for that is the same supervised run
    at the same step, on the same data, with the same optimizer — which the run
    saves every 5,000 steps anyway.
    """
    if not step_matched_dir:
        return None
    if batch != SUPERVISED_BATCH:
        # Step N of a --batch 640 run has seen half the positions step N of the
        # supervised run has, so pairing them and calling it "equal compute"
        # would be false. No control is better than a mislabelled one.
        return None
    path = os.path.join(step_matched_dir, f"model_{step}.pth")
    return path if os.path.exists(path) else None


def baseline_run_dir(baseline_path):
    """The runs/<run> directory a checkpoint belongs to, or None.

    Derived from the CHECKPOINT's own path, never from --run: the two are
    independent flags, and asking HV's run whether the baseline's run consumed
    a month gives a confident wrong answer whenever they differ.
    """
    parts = os.path.abspath(baseline_path).split(os.sep)
    for i in range(len(parts) - 2, 0, -1):
        if parts[i - 1] == "runs":
            return os.sep.join(parts[:i + 1])
    return None


def baseline_trained_on(month, baseline_path):
    """Did the run that produced this checkpoint already consume `month`?

    Read-only, from that run's own corpus-progress log. True/False, or None
    when the run directory or its log cannot be found. If it is True the
    baseline's number on that month is an in-training score while HV's is held
    out, which is the asymmetry the report has to carry.
    """
    run_dir = baseline_run_dir(baseline_path)
    if run_dir is None:
        return None
    log = os.path.join(run_dir, "log_training.txt")
    if not os.path.exists(log):
        return None
    needle = os.path.basename(month_pgn(month))
    with open(log) as fp:
        return any(needle in line for line in fp)


def train(run_name=None, out_dir=None, steps=STEPS, batch=BATCH, lr=LR,
          weight_decay=WEIGHT_DECAY, eval_every=EVAL_EVERY,
          checkpoint_every=CHECKPOINT_EVERY, eval_positions=EVAL_POSITIONS,
          positions_per_game=EVAL_POSITIONS_PER_GAME,
          holdout_month=HOLDOUT_MONTH, num_blocks=NUM_BLOCKS,
          num_channels=NUM_CHANNELS, value_channels=VALUE_CHANNELS,
          value_hidden=VALUE_HIDDEN, device=None, seed=0, train_files=None,
          eval_slices=None, training_dir=TRAINING_DIR, baseline_model=BASELINE_MODEL,
          step_matched_dir=None, resamples=BOOTSTRAP_RESAMPLES, overwrite=False,
          log_every=LOG_EVERY, init_from=None, start_file_index=0,
          step_offset=0):
    """Train the HV value net from scratch; checkpoint and score periodically.

    Returns the last report dict (also written next to the last checkpoint).
    """
    run_name = run_config.resolve_run_name(run_name)
    min_tc = run_config.min_tc_seconds(run_name)
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device)
    tag = geometry_tag(num_blocks, num_channels)
    if out_dir is None:
        out_dir = os.path.join(run_config.run_dir(run_name), OUT_SUBDIR)
    assert_out_dir_allowed(out_dir)

    marks = [step_offset + m for m in checkpoint_steps(steps, checkpoint_every)]
    planned = []
    for mark in marks:
        path = os.path.join(out_dir, f"{tag}_{mark}.pth")
        _assert_safe_out_path(path)
        planned += [path, os.path.splitext(path)[0] + ".report.json",
                    os.path.splitext(path)[0] + ".svg"]
    if not overwrite:
        _assert_absent(*planned)

    if train_files is None:
        train_files = training_files(holdout_month, training_dir)
    assert_holdout_excluded(train_files, holdout_month)
    if eval_slices is None:
        eval_slices = default_eval_slices(holdout_month, training_dir)
    target_slice = f"{holdout_month}_tc{EVAL_MIN_TC_SECONDS}"
    near_holdout = set(adjacent_months(holdout_month))
    # Defaults to the baseline's own directory, but is independent of it: the
    # equal-compute control is the more important of the two comparisons.
    if step_matched_dir is None and baseline_model:
        step_matched_dir = os.path.dirname(os.path.abspath(baseline_model))


    present = sorted({os.path.basename(f)[len("lichess_elite_"):-len(".pgn")]
                      for f in train_files} & near_holdout)
    if present:
        print(f"[{EXPERIMENT}] NOTE: the training corpus contains "
              f"{', '.join(present)}, adjacent to the held-out {holdout_month}. "
              "At the default budget the stream never reaches them (a warning "
              "fires if it does), but a longer --steps would flatter the "
              "held-out R^2 by temporal adjacency.", flush=True)

    memory = memory_preflight()
    print(f"[{EXPERIMENT}] memory before start: {memory}", flush=True)

    torch.manual_seed(seed)
    model = build_model(num_blocks, num_channels, value_channels, value_hidden)
    if init_from:
        # Weights only: the optimizer moments and the LR schedule are NOT
        # checkpointed, so a continuation restarts both. Small transient,
        # recorded in the report rather than hidden.
        model.load_state_dict(torch.load(init_from, map_location="cpu",
                                         weights_only=True))
        print(f"[{EXPERIMENT}] continuing from {init_from} at step "
              f"{step_offset} (optimizer state and LR schedule restart)",
              flush=True)
    model = model.to(device)
    total_params, value_path_params, policy_params = param_counts(model)
    print(f"[{EXPERIMENT}] {tag}: {value_path_params} value-path params "
          f"({total_params} total, {policy_params} in the unused policy head), "
          f"random init, device {device}", flush=True)
    print(f"[{EXPERIMENT}] training on {len(train_files)} PGN files "
          f"(min_tc_seconds={min_tc}), holding out {holdout_month}", flush=True)

    t0 = time.time()
    sets = []
    for spec in eval_slices:
        X, z, gid = build_eval_set(
            spec["path"], eval_positions, spec.get("min_tc_seconds"),
            spec.get("skip_games", 0), positions_per_game)
        sets.append({"spec": spec, "X": X, "z": z, "game_id": gid,
                     "baseline_pred": None})
        print(f"[{EXPERIMENT}] eval slice {spec['name']}: {len(X)} positions "
              f"from {len(np.unique(gid))} games ({spec['path']}, mean z "
              f"{float(z.mean()):+.4f})", flush=True)

    # The baseline is scored on these exact tensors, not quoted from the plan.
    baseline_info = {"path": None, "note": "no baseline scored"}
    if baseline_model and os.path.exists(baseline_model):
        ref = load_any_geometry(baseline_model, device)
        for s in sets:
            s["baseline_pred"] = predict(ref, s["X"], device)
            s["baseline_r2_exact"] = r2_score(s["baseline_pred"], s["z"])
            s["baseline_r2"] = round(s["baseline_r2_exact"], 4)
        del ref
        seen = baseline_trained_on(holdout_month, baseline_model)
        baseline_info = {
            "path": os.path.abspath(baseline_model),
            "sha256": _file_sha256(baseline_model),
            "r2": {s["spec"]["name"]: s["baseline_r2"] for s in sets},
            "trained_on_holdout_month": seen,
            "run_dir": baseline_run_dir(baseline_model),
            "note": "scored in-run on the same tensors as HV; the plan's "
                    "figures are not reproducible from this code (see "
                    "historical_target_r2)",
        }
        print(f"[{EXPERIMENT}] baseline {os.path.basename(baseline_model)} on the "
              f"same tensors: " + "  ".join(
                  f"{n} R^2 {v:+.4f}" for n, v in baseline_info["r2"].items()),
              flush=True)
        if seen:
            print(f"[{EXPERIMENT}] NOTE: the run that produced this baseline "
                  f"({baseline_info['run_dir']}) had already trained on "
                  f"{holdout_month}, so the baseline's number on that month is "
                  "an in-training score and HV's is held out", flush=True)
    elif baseline_model:
        print(f"[{EXPERIMENT}] WARNING: baseline {baseline_model} not found; "
              "no like-for-like comparison will be reported", flush=True)

    stream = PositionStream(train_files, min_tc_seconds=min_tc,
                            start_file_index=start_file_index)
    if start_file_index:
        print(f"[{EXPERIMENT}] stream starts at file {start_file_index} "
              f"({os.path.basename(stream.current_file)}), so the continuation "
              "reads new months", flush=True)
    # Separate from t0: t0 covers the ~90 s of eval-set building, so dividing
    # by it reports a rate that rises all run and is never the real one.
    t_train = time.time()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=LR_DECAY_EVERY_STEPS, gamma=LR_DECAY_GAMMA)

    history = []
    report = None
    # Only the trailing window is ever read, so cap it rather than keeping one
    # float per step for the whole run.
    recent = collections.deque(maxlen=max(log_every, eval_every))
    warned = set()
    last_exhausted = stream.files_exhausted
    try:
        for local_step in range(1, steps + 1):
            step = step_offset + local_step
            X, z = stream.get_batch(batch)
            X, z = X.to(device), z.to(device)
            model.train()
            _, v = model(X, apply_tanh=True)
            loss = torch.mean((v - z) ** 2)
            loss_value = loss.item()
            # Checked BEFORE the step, so a NaN batch cannot move the weights.
            if not math.isfinite(loss_value):
                raise RuntimeError(
                    f"step {step} produced a non-finite loss ({loss_value}); "
                    "refusing to update the weights of a diverged run")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            recent.append(loss_value)
            del X, z, v, loss, _

            # Only when the stream actually crossed into a new file: months
            # next to the holdout flatter HV's held-out number, and at the
            # default budget the stream never gets there — but --steps can.
            if stream.files_exhausted != last_exhausted:
                last_exhausted = stream.files_exhausted
                months = {m[len("lichess_elite_"):-len(".pgn")]
                          for m in stream.files_seen}
                for month in sorted((months & near_holdout) - warned):
                    warned.add(month)
                    print(f"[{EXPERIMENT}] WARNING: the training stream has "
                          f"reached {month}, a month adjacent to the held-out "
                          f"{holdout_month}; held-out R^2 is now flattered by "
                          "temporal adjacency", flush=True)

            if local_step % log_every == 0:
                window = list(recent)[-log_every:]
                # max(): a sub-microsecond first step (tiny smoke runs) would
                # otherwise divide by zero in the throughput figure.
                elapsed = max(time.time() - t_train, 1e-9)
                print(f"[{EXPERIMENT}] step {step}/{step_offset + steps}  "
                      f"train MSE {sum(window) / len(window):.4f}  "
                      f"{local_step * batch / elapsed:.0f} pos/s  "
                      f"{os.path.basename(stream.current_file)}", flush=True)

            due_eval = local_step % eval_every == 0
            due_ckpt = step in marks
            if not (due_eval or due_ckpt):
                continue

            # The equal-compute control: the same supervised run at this
            # very step. Loaded per eval and dropped again — one 384K model.
            sm_path = step_matched_checkpoint(step_matched_dir, step, batch)
            sm_preds = {}
            if sm_path:
                sm_model = load_any_geometry(sm_path, device)
                for s_ in sets:
                    sm_preds[s_["spec"]["name"]] = predict(sm_model, s_["X"], device)
                del sm_model

            window = list(recent)[-eval_every:]
            entry = {
                "step": step,
                "positions_seen": step * batch,
                "train_mse": round(sum(window) / len(window), 4),
                "lr": scheduler.get_last_lr()[0],
                "wall_seconds": round(time.time() - t0, 1),
                "train_seconds": round(time.time() - t_train, 1),
                "seconds_per_step": round((time.time() - t_train) / local_step, 4),
                "step_matched_model": sm_path,
                "slices": {
                    s["spec"]["name"]: evaluate(
                        model, s["X"], s["z"], device, s["game_id"],
                        s["baseline_pred"], resamples=resamples,
                        baseline_r2=s.get("baseline_r2_exact"),
                        step_matched_pred=sm_preds.get(s["spec"]["name"]))
                    for s in sets},
            }
            history.append(entry)
            print(f"[{EXPERIMENT}] step {step}: train MSE {entry['train_mse']:.4f}",
                  flush=True)
            for name, s in entry["slices"].items():
                ci = s.get("r2_ci", ["?", "?"])
                line = f"[{EXPERIMENT}]   {name}: R^2 {s['r2']:+.4f} 95% CI [{ci[0]}, {ci[1]}]"
                if "delta_r2" in s:
                    dci = s.get("delta_ci", ["?", "?"])
                    line += (f"  vs best {s['baseline_r2']:+.4f} "
                             f"delta {s['delta_r2']:+.4f} CI [{dci[0]}, {dci[1]}]")
                if "delta_vs_step_matched" in s:
                    sci = s.get("delta_vs_step_matched_ci", ["?", "?"])
                    line += (f"  vs equal-compute {s['step_matched_r2']:+.4f} "
                             f"delta {s['delta_vs_step_matched']:+.4f} "
                             f"CI [{sci[0]}, {sci[1]}]")
                print(line, flush=True)

            if due_ckpt:
                report = _save(model, out_dir, tag, step, history, {
                    "run_name": run_name, "steps": steps, "batch": batch,
                    "lr": lr, "weight_decay": weight_decay, "seed": seed,
                    "device": device, "holdout_month": holdout_month,
                    "min_tc": min_tc, "train_files": train_files,
                    "eval_slices": eval_slices, "eval_positions": eval_positions,
                    "positions_per_game": positions_per_game,
                    "num_blocks": num_blocks, "num_channels": num_channels,
                    "value_channels": value_channels, "value_hidden": value_hidden,
                    "total_params": total_params,
                    "value_path_params": value_path_params,
                    "policy_params": policy_params, "t0": t0, "stream": stream,
                    "target_slice": target_slice, "baseline": baseline_info,
                    "step_matched_dir": step_matched_dir,
                    "init_from": init_from, "step_offset": step_offset,
                    "start_file_index": start_file_index,
                    "resamples": resamples,
                })
    finally:
        stream.close()

    _print_verdict(history, target_slice)
    return report


def _headline(history, target_slice):
    """The score at THIS report's step, plus the best one labelled for what
    it is. ("latest", not "final": every checkpoint writes a report, so only
    the last run's report holds an end-of-run number.)

    The latest score is the headline because the best-of-N over a single fixed
    eval slice is model selection on the test set: checkpoint-to-checkpoint
    scatter alone is of the same order as the gap the decision turns on (see
    each slice's own r2_bootstrap_sd), so a max would manufacture a win.
    """
    scored = [h for h in history if target_slice in h["slices"]]
    if not scored:
        return None
    final = scored[-1]["slices"][target_slice]
    best = max(scored, key=lambda h: h["slices"][target_slice]["r2"])
    head = {
        "slice": target_slice,
        "latest_step": scored[-1]["step"],
        "latest_r2": final["r2"],
        "latest_r2_ci": final.get("r2_ci"),
        "latest_delta_vs_baseline": final.get("delta_r2"),
        "latest_delta_ci": final.get("delta_ci"),
        "latest_delta_vs_step_matched": final.get("delta_vs_step_matched"),
        "latest_delta_vs_step_matched_ci": final.get("delta_vs_step_matched_ci"),
        "latest_step_matched_r2": final.get("step_matched_r2"),
        "best_r2_selection_biased": best["slices"][target_slice]["r2"],
        "best_step_selection_biased": best["step"],
    }
    # A single checkpoint's bootstrap CI answers "if I had drawn other games",
    # not "where is this net" — measured, checkpoint-to-checkpoint scatter is
    # ~3x the bootstrap SD. So the artifact carries the window too.
    # Fixed key names with the count in its own field: a dynamic
    # f"last{n}_..." spelling cannot be looked up by a write-up script or a
    # claim checker, which is the point of putting it in the artifact.
    head["late_window_max"] = LATE_WINDOW
    for key, field in (("r2", "r2"), ("delta_vs_baseline", "delta_r2"),
                       ("delta_vs_step_matched", "delta_vs_step_matched")):
        window = [h["slices"][target_slice].get(field) for h in scored[-LATE_WINDOW:]]
        window = [v for v in window if v is not None]
        # Per key: one shared count would overstate a mean taken over fewer
        # checkpoints, and the field exists so a reader need not check.
        head[f"late_window_{key}_n"] = len(window)
        head[f"late_window_{key}_mean"] = (
            round(sum(window) / len(window), 4) if window else None)
        mean = sum(window) / len(window) if window else 0.0
        head[f"late_window_{key}_sd"] = (
            round((sum((v - mean) ** 2 for v in window)
                   / (len(window) - 1)) ** 0.5, 4) if len(window) > 1 else None)
    return head


def _print_verdict(history, target_slice):
    head = _headline(history, target_slice)
    if head is None:
        return      # a custom --eval-slices run makes no claim on the target
    ci = head["latest_r2_ci"] or ["?", "?"]
    print(f"[{EXPERIMENT}] LATEST on {target_slice} @ step {head['latest_step']}: "
          f"R^2 {head['latest_r2']:+.4f} 95% CI [{ci[0]}, {ci[1]}]", flush=True)
    if head["latest_delta_vs_baseline"] is not None:
        dci = head["latest_delta_ci"]
        if dci is None:
            tail = "(no bootstrap CI: resamples disabled)"
        elif dci[0] > 0:
            tail = "-> BEATS the baseline, 95% CI excludes 0"
        elif dci[1] < 0:
            tail = "-> LOSES to the baseline, 95% CI excludes 0"
        else:
            tail = "-> not distinguishable from the baseline, 95% CI includes 0"
        span = "[?, ?]" if dci is None else f"[{dci[0]}, {dci[1]}]"
        print(f"[{EXPERIMENT}] vs baseline: delta "
              f"{head['latest_delta_vs_baseline']:+.4f} 95% CI {span} {tail}",
              flush=True)
    if head["latest_delta_vs_step_matched"] is not None:
        sci = head["latest_delta_vs_step_matched_ci"]
        if sci is None:
            tail = "(no bootstrap CI)"
        elif sci[0] > 0:
            tail = "-> HV's own trunk WINS at equal compute, 95% CI excludes 0"
        elif sci[1] < 0:
            tail = "-> HV's own trunk LOSES at equal compute, 95% CI excludes 0"
        else:
            tail = "-> not resolvable at equal compute, 95% CI includes 0"
        span = "[?, ?]" if sci is None else f"[{sci[0]}, {sci[1]}]"
        print(f"[{EXPERIMENT}] vs the SAME supervised run at the SAME step "
              f"({head['latest_step_matched_r2']:+.4f}): delta "
              f"{head['latest_delta_vs_step_matched']:+.4f} 95% CI {span} {tail}",
              flush=True)
    print(f"[{EXPERIMENT}] best checkpoint was {head['best_r2_selection_biased']:+.4f} "
          f"@ step {head['best_step_selection_biased']} — SELECTION-BIASED "
          "(max over evals on one fixed slice), do not quote it as the result",
          flush=True)


# ---- the run's chart ---------------------------------------------------
# Emitted as hand-written SVG rather than through a plotting library: the
# `chess` env has no matplotlib, and the plan allows exactly two new files, so
# the figure has to come out of this module with no new dependency. It lands
# next to the checkpoint it describes.

_SVG_COLORS = ("#2c6fbb", "#d1691e", "#3f9160", "#a63c50")


def _svg_text(x, y, text, size=12, anchor="start", weight="normal", fill="#222",
              cls=None):
    body = (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))
    # `cls` marks series labels so a reader (or a test) can tell them from the
    # panel title, which shares font-weight and differs only in size.
    klass = f' class="{cls}"' if cls else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}" fill="{fill}"'
            f'{klass} font-family="Helvetica,Arial,sans-serif">{body}</text>')


def _svg_panel(x0, y0, w, h, xs, series, hlines, xlabel, ylabel, title, note,
               include_zero=False, zero_label="0"):
    """One axes box: polylines with shaded CI bands, plus dashed references.

    include_zero forces 0 into the y-range. The delta panel needs it: its
    caption reads "above the red line HV wins", and a range that excludes zero
    would draw no red line while still making that claim.
    """
    ys = [v for s in series for v in s["y"]]
    ys += [b for s in series for b in (s.get("lo") or [])]
    ys += [b for s in series for b in (s.get("hi") or [])]
    ys += [v for _, v, _ in hlines]
    if include_zero:
        ys.append(0.0)
    # A nan would sail through min/max and land in a coordinate attribute,
    # producing a silently invalid SVG with no error anywhere.
    ys = [v for v in ys if math.isfinite(v)]
    lo, hi = (min(ys), max(ys)) if ys else (0.0, 1.0)
    if hi - lo < 1e-6:
        lo, hi = lo - 0.05, hi + 0.05
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    xlo, xhi = (min(xs), max(xs)) if xs else (0, 1)
    if xhi == xlo:
        xhi = xlo + 1

    def px(v):
        return x0 + (v - xlo) / (xhi - xlo) * w

    def py(v):
        return y0 + h - (v - lo) / (hi - lo) * h

    out = [_svg_text(x0, y0 - 22, title, 13, weight="bold")]
    if note:
        out.append(_svg_text(x0, y0 - 7, note, 10, fill="#555"))
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#fff" '
               f'stroke="#bbb"/>')
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):          # y grid + labels
        v = lo + frac * (hi - lo)
        y = py(v)
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + w}" y2="{y:.1f}" '
                   f'stroke="#eee"/>')
        out.append(_svg_text(x0 - 6, y + 4, f"{v:+.3f}", 10, anchor="end"))
    ticks = (0.0, 0.5, 1.0) if len(set(xs)) > 1 else (0.0,)
    for frac in ticks:                                 # x labels
        v = xlo + frac * (xhi - xlo)
        out.append(_svg_text(px(v), y0 + h + 15, f"{int(v):,}", 10,
                             anchor="middle"))
    if lo <= 0 <= hi:
        out.append(f'<line x1="{x0}" y1="{py(0):.1f}" x2="{x0 + w}" '
                   f'y2="{py(0):.1f}" stroke="#c0392b" stroke-width="1.2"/>')
        if include_zero:
            out.append(_svg_text(x0 + 4, py(0) - 4, zero_label, 9,
                                 fill="#c0392b"))
    for color, value, label in hlines:
        out.append(f'<line x1="{x0}" y1="{py(value):.1f}" x2="{x0 + w}" '
                   f'y2="{py(value):.1f}" stroke="{color}" stroke-width="1.1" '
                   f'stroke-dasharray="5,4" opacity="0.85"/>')
        # Left edge: the series labels are pinned to the right edge at the
        # same x, and as HV converges on its baseline the two collide.
        out.append(_svg_text(x0 + 4, py(value) - 4, label, 9, fill=color))
    label_ys = []
    for s in series:
        c = s["color"]
        sx = s["x"] if s.get("x") is not None else xs
        if s.get("lo") is not None and len(sx) > 1:
            up = " ".join(f"{px(x):.1f},{py(v):.1f}" for x, v in zip(sx, s["hi"]))
            down = " ".join(f"{px(x):.1f},{py(v):.1f}"
                            for x, v in zip(reversed(sx), reversed(s["lo"])))
            out.append(f'<polygon points="{up} {down}" fill="{c}" '
                       f'opacity="0.15"/>')
        if len(sx) > 1:
            pts = " ".join(f"{px(x):.1f},{py(v):.1f}"
                           for x, v in zip(sx, s["y"]))
            dash = (f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else "")
            out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" '
                       f'stroke-width="{s.get("width", 2)}"{dash}/>')
        for x, v in zip(sx, s["y"]):
            out.append(f'<circle cx="{px(x):.1f}" cy="{py(v):.1f}" r="2.4" '
                       f'fill="{c}"/>')
        # Nudge only away from a label already placed within 12 px; an
        # unconditional stagger floated well-separated labels off their lines.
        # Smallest displacement that clears every placed label, tried both
        # ways from the label's NATURAL position (walking up first and then
        # continuing downward from the top left labels far from their lines).
        natural = py(s["y"][-1]) - 8
        ly = natural
        for offset in range(0, int(h // 12) + 2):
            candidates = [natural - 12 * offset, natural + 12 * offset]
            found = next((c for c in candidates
                          if y0 + 10 <= c <= y0 + h - 2
                          and not any(abs(c - t) < 12 for t in label_ys)), None)
            if found is not None:
                ly = found
                break
        ly = min(max(ly, y0 + 10), y0 + h - 2)   # never leave the panel
        label_ys.append(ly)
        out.append(_svg_text(px(sx[-1]) - 4, ly, s["label"], 10, anchor="end",
                             weight="bold", fill=c, cls="series-label"))
    out.append(_svg_text(x0 + w / 2, y0 + h + 32, xlabel, 11, anchor="middle"))
    out.append(f'<g transform="translate({x0 - 52},{y0 + h / 2}) rotate(-90)">'
               + _svg_text(0, 0, ylabel, 11, anchor="middle") + '</g>')
    return out


def write_svg(report, path):
    """Chart the run: held-out R^2 per slice, and the paired delta that decides
    it. Returns the path, or None when there is nothing to plot yet."""
    history = report["eval_history"]
    if not history:
        return None
    steps = [h["step"] for h in history]
    names = list(history[-1]["slices"])
    target = report["target_slice"]
    base_r2 = (report.get("baseline") or {}).get("r2") or {}
    geo = report["geometry"]

    # A missing CI means the bootstrap was disabled. Drawing the point estimate
    # as a zero-width "interval" would let the chart assert a resolved result
    # from no evidence at all, so the band is omitted instead.
    have_ci = all("r2_ci" in h["slices"][n] for h in history for n in names)
    series, hlines = [], []
    for i, name in enumerate(names):
        color = _SVG_COLORS[i % len(_SVG_COLORS)]
        ys = [h["slices"][name]["r2"] for h in history]
        series.append({
            "y": ys, "color": color, "width": 2.8 if name == target else 1.6,
            "label": f"{name} {ys[-1]:+.3f}",
            "lo": [h["slices"][name]["r2_ci"][0] for h in history]
                  if have_ci else None,
            "hi": [h["slices"][name]["r2_ci"][1] for h in history]
                  if have_ci else None,
        })
        if name in base_r2:
            hlines.append((color, base_r2[name],
                           f"best-available baseline {name} {base_r2[name]:+.3f}"))
    # The equal-compute control moves with the step, so it is a curve, not a
    # reference line. Only for the target slice: three more would be clutter.
    sm_hist = [h for h in history
               if target in h["slices"]
               and h["slices"][target].get("step_matched_r2") is not None]
    sm = [h["slices"][target]["step_matched_r2"] for h in sm_hist]
    if sm:
        # Plotted against its OWN steps rather than dropped when it is shorter
        # than the others: showing the data beats hiding it, and zip against a
        # longer `steps` would silently shift the curve left.
        series.append({
            "y": sm, "x": [h["step"] for h in sm_hist], "color": "#7a7a7a",
            "width": 1.8, "dash": "6,4", "lo": None, "hi": None,
            "label": f"supervised at the SAME step {sm[-1]:+.3f}",
        })

    body = _svg_panel(
        80, 92, 800, 300, steps, series, hlines,
        f"training step  ({report['batch']} positions per step)",
        "held-out R²   " + ("(band: 95% CI, games resampled)"
                            if have_ci else "(bootstrap disabled: no CI)"),
        "Does a value net with its OWN trunk explain more of the outcome "
        "than the shared-trunk head?",
        f"{geo['num_blocks']}x{geo['num_channels']} trunk, value head "
        f"{geo['value_channels']}ch/{geo['value_hidden']}h, "
        f"{report['params_value_path']:,} params, random init  |  held out "
        f"{report['holdout_month']}  |  dashed horizontal = the run's BEST "
        f"checkpoint; dashed grey curve = the same run at the SAME step "
        f"(equal compute)",
        include_zero=True, zero_label="R² = 0: explains nothing beyond the "
                                      "slice mean")

    # Either comparison earns the panel: with --baseline-model unset and only
    # the equal-compute control configured, gating on delta_r2 silently
    # dropped the whole panel — the exact configuration decoupling enabled.
    # Derived, never hardcoded: the multiple changes with every checkpoint, and
    # a stale one in a chart contradicts the prose beside it. It is also not one
    # number — the purple series spans the whole run, so both ends are stated.
    # The baseline's own batch is unknowable from its path; SUPERVISED_BATCH is
    # assumed for it, the same assumption step_matched_checkpoint enforces for
    # HV's side.
    ratio = ""
    base_step = _CKPT_STEP_RE.search((report.get("baseline") or {}).get("path") or "")
    seen = [h.get("positions_seen") for h in history]
    if base_step and all(seen):
        base_positions = int(base_step.group(1)) * SUPERVISED_BATCH
        first, last = base_positions / seen[0], base_positions / seen[-1]
        ratio = (f" ({first:.1f}x more data falling to {last:.1f}x across the "
                 "run)" if abs(first - last) > 0.05
                 else f" ({last:.1f}x more data)")

    tgt = [h for h in history if target in h["slices"]
           and ("delta_r2" in h["slices"][target]
                or "delta_vs_step_matched" in h["slices"][target])]
    if tgt:
        panel_series = []
        has_best = all("delta_r2" in h["slices"][target] for h in tgt)
        d = [h["slices"][target]["delta_r2"] for h in tgt] if has_best else []
        has_dci = has_best and all("delta_ci" in h["slices"][target] for h in tgt)
        dlo = [h["slices"][target]["delta_ci"][0] for h in tgt] if has_dci else None
        dhi = [h["slices"][target]["delta_ci"][1] for h in tgt] if has_dci else None
        d_last = d[-1] if has_best else None
        if not has_best:
            label = None
        elif not has_dci:
            label = f"{d[-1]:+.3f}  (bootstrap disabled: no CI, no verdict)"
        elif dlo[-1] > 0:
            label = (f"{d[-1]:+.3f}  CI [{dlo[-1]:+.3f}, {dhi[-1]:+.3f}]  "
                     "HV wins: CI excludes 0")
        elif dhi[-1] < 0:
            label = (f"{d[-1]:+.3f}  CI [{dlo[-1]:+.3f}, {dhi[-1]:+.3f}]  "
                     "HV loses: CI excludes 0")
        else:
            label = (f"{d[-1]:+.3f}  CI [{dlo[-1]:+.3f}, {dhi[-1]:+.3f}]  "
                     "not resolvable: CI includes 0")
        if has_best:
            panel_series.append({"y": d, "lo": dlo, "hi": dhi,
                                 "color": "#6f5b9e", "width": 2.8,
                                 "label": "vs best available: " + label})
        smd = [h["slices"][target].get("delta_vs_step_matched") for h in tgt]
        if smd and all(v is not None for v in smd):
            has_sci = all("delta_vs_step_matched_ci" in h["slices"][target]
                          for h in tgt)
            smlo = ([h["slices"][target]["delta_vs_step_matched_ci"][0]
                     for h in tgt] if has_sci else None)
            smhi = ([h["slices"][target]["delta_vs_step_matched_ci"][1]
                     for h in tgt] if has_sci else None)
            sm_verdict = ("HV wins at equal compute" if has_sci and smlo[-1] > 0
                          else "HV loses at equal compute" if has_sci and smhi[-1] < 0
                          else "not resolvable" if has_sci
                          else "bootstrap disabled: no CI, no verdict")
            panel_series.append({
                "y": smd, "lo": smlo, "hi": smhi, "color": "#2e8b57",
                "width": 2.8,
                "label": f"vs EQUAL COMPUTE: {smd[-1]:+.3f}  {sm_verdict}"})
        body += _svg_panel(
            80, 500, 800, 190, [h["step"] for h in tgt], panel_series,
            [], "training step",
            "HV minus the shared-trunk head, R²",
            f"The decision: HV minus the shared-trunk value head on {target}",
            "Above the red zero line HV's own trunk wins. Purple compares "
            f"against the run's BEST checkpoint{ratio}; green against the SAME "
            "run at the SAME step, which is the control for the question 'is "
            "the shared trunk the constraint?'. Bands are paired CIs over the "
            "same resampled games.",
            include_zero=True,
            zero_label="0 = HV ties the checkpoint it is compared against")

    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="960" height="740" '
           'viewBox="0 0 960 740"><rect width="960" height="740" fill="#fff"/>'
           + "".join(body) + '</svg>')
    def write(target):
        with open(target, "w") as fp:
            fp.write(svg)

    _write_atomic(path, write)
    return path


def _save(model, out_dir, tag, step, history, cfg):
    """Checkpoint + report for one step, both written atomically."""
    out_path = os.path.join(out_dir, f"{tag}_{step}.pth")
    report_path = os.path.splitext(out_path)[0] + ".report.json"
    os.makedirs(out_dir, exist_ok=True)
    _write_atomic(out_path, lambda p: torch.save(
        {k: v.cpu() for k, v in model.state_dict().items()}, p))
    report = {
        "experiment": EXPERIMENT,
        "run": cfg["run_name"],
        "step": step,
        "steps_planned": cfg["step_offset"] + cfg["steps"],
        "init_from": cfg["init_from"],
        "step_offset": cfg["step_offset"],
        "start_file_index": cfg["start_file_index"],
        "optimizer_state_restarted": bool(cfg["init_from"]),
        "positions_seen": step * cfg["batch"],
        "geometry": {
            "num_blocks": cfg["num_blocks"], "num_channels": cfg["num_channels"],
            "value_channels": cfg["value_channels"],
            "value_hidden": cfg["value_hidden"],
        },
        "params_total": cfg["total_params"],
        "params_value_path": cfg["value_path_params"],
        "params_unused_policy_head": cfg["policy_params"],
        "init": "random",
        "batch": cfg["batch"],
        "lr": cfg["lr"],
        "weight_decay": cfg["weight_decay"],
        "lr_decay_every_steps": LR_DECAY_EVERY_STEPS,
        "lr_decay_gamma": LR_DECAY_GAMMA,
        "optimizer": "AdamW",
        "loss": "MSE on tanh(v) vs z",
        "seed": cfg["seed"],
        "device": str(cfg["device"]),
        "holdout_month": cfg["holdout_month"],
        "train_min_tc_seconds": cfg["min_tc"],
        "train_files": [os.path.basename(f) for f in cfg["train_files"]],
        "train_files_read": list(cfg["stream"].files_seen),
        "train_files_exhausted": cfg["stream"].files_exhausted,
        "eval_positions_per_slice": cfg["eval_positions"],
        "eval_positions_per_game": cfg["positions_per_game"],
        "bootstrap_resamples": cfg["resamples"],
        "eval_slices": cfg["eval_slices"],
        "baseline": cfg["baseline"],
        "step_matched_dir": cfg["step_matched_dir"],
        "target_slice": cfg["target_slice"],
        "target_slice_scored": bool(history)
                               and cfg["target_slice"] in history[-1]["slices"],
        "historical_target_r2": TARGET_R2,
        "headline": _headline(history, cfg["target_slice"]),
        "eval_history": list(history),
        "latest": history[-1] if history else None,
        "out_path": os.path.abspath(out_path),
        "torch_version": torch.__version__,
        "wall_seconds": round(time.time() - cfg["t0"], 1),
    }

    def write_report(path):
        with open(path, "w") as fp:
            json.dump(report, fp, indent=2)

    _write_atomic(report_path, write_report)
    try:
        svg_path = write_svg(report, os.path.splitext(out_path)[0] + ".svg")
    except Exception as exc:            # a chart must never kill a 3-hour run
        svg_path = None
        print(f"[{EXPERIMENT}] WARNING: chart not written ({exc})", flush=True)
    print(f"[{EXPERIMENT}] saved {out_path}"
          + (f" and {os.path.basename(svg_path)}" if svg_path else ""), flush=True)
    return report





def score(checkpoints, run_name=None, out_path=None, device=None,
          eval_positions=EVAL_POSITIONS,
          positions_per_game=EVAL_POSITIONS_PER_GAME,
          holdout_month=HOLDOUT_MONTH, eval_slices=None,
          training_dir=TRAINING_DIR, baseline_model=BASELINE_MODEL,
          step_matched_dir=None, resamples=BOOTSTRAP_RESAMPLES, batch=BATCH,
          overwrite=False):
    """Re-score saved checkpoints on freshly built slices, with CURRENT code.

    A training run holds its module in memory for hours, so a later fix to the
    eval layer cannot reach the artifacts it already wrote. This scores the
    checkpoints again — same slices for every net, the best-available baseline
    and each checkpoint's equal-compute twin — and writes one report and one
    chart. It trains nothing and touches no checkpoint.
    """
    run_name = run_config.resolve_run_name(run_name)
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device)
    if not checkpoints:
        raise ValueError("no checkpoints to score")
    steps = {}
    for path in checkpoints:
        match = _CKPT_STEP_RE.search(path)
        if not match:
            # Step 0 would plot at the origin and silently lose its
            # equal-compute twin, which is the comparison that matters.
            raise ValueError(
                f"cannot read a step from {path!r}: --score expects names "
                "ending in _<step>.pth")
        steps[path] = int(match.group(1))
    paths = sorted(checkpoints, key=steps.get)
    if out_path is None:
        out_path = os.path.join(os.path.dirname(paths[-1]) or ".",
                                "rescore.report.json")
    # Strip only a trailing ".report.json": splitext twice turned a.v1.json and
    # a.v2.json into the same a.svg, one silently overwriting the other.
    svg_path = (out_path[:-len(".report.json")] if out_path.endswith(".report.json")
                else os.path.splitext(out_path)[0]) + ".svg"
    # The same guards train() enforces: a new entry point that writes files is
    # not exempt from the directories the plan reserves.
    assert_out_dir_allowed(os.path.dirname(os.path.abspath(out_path)))
    _assert_safe_out_path(out_path)
    if not overwrite:
        _assert_absent(out_path, svg_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    print(f"[{EXPERIMENT}] memory before start: {memory_preflight()}", flush=True)
    if eval_slices is None:
        eval_slices = default_eval_slices(holdout_month, training_dir)
    target_slice = f"{holdout_month}_tc{EVAL_MIN_TC_SECONDS}"
    # Defaults to the baseline's own directory, but is independent of it: the
    # equal-compute control is the more important of the two comparisons.
    if step_matched_dir is None and baseline_model:
        step_matched_dir = os.path.dirname(os.path.abspath(baseline_model))

    t0 = time.time()
    sets = []
    for spec in eval_slices:
        X, z, gid = build_eval_set(spec["path"], eval_positions,
                                   spec.get("min_tc_seconds"),
                                   spec.get("skip_games", 0), positions_per_game)
        sets.append({"spec": spec, "X": X, "z": z, "game_id": gid,
                     "baseline_pred": None})
        print(f"[{EXPERIMENT}] eval slice {spec['name']}: {len(X)} positions "
              f"from {len(np.unique(gid))} games", flush=True)

    baseline_info = {"path": None, "note": "no baseline scored"}
    if baseline_model and os.path.exists(baseline_model):
        ref = load_any_geometry(baseline_model, device)
        for s_ in sets:
            s_["baseline_pred"] = predict(ref, s_["X"], device)
            s_["baseline_r2_exact"] = r2_score(s_["baseline_pred"], s_["z"])
        del ref
        baseline_info = {
            "path": os.path.abspath(baseline_model),
            "sha256": _file_sha256(baseline_model),
            "r2": {s_["spec"]["name"]: round(s_["baseline_r2_exact"], 4)
                   for s_ in sets},
            "trained_on_holdout_month": baseline_trained_on(holdout_month,
                                                            baseline_model),
            "run_dir": baseline_run_dir(baseline_model),
            "note": "scored on the same tensors as every checkpoint below",
        }
        print(f"[{EXPERIMENT}] baseline: " + "  ".join(
            f"{n} {v:+.4f}" for n, v in baseline_info["r2"].items()), flush=True)

    history, geometry, params = [], None, (0, 0, 0)
    for path in paths:
        step = steps[path]
        model = load_any_geometry(path, device)
        geometry = {"num_blocks": model.num_blocks,
                    "num_channels": model.num_channels,
                    "value_channels": model.value_channels,
                    "value_hidden": model.value_hidden}
        params = param_counts(model)
        sm_path = step_matched_checkpoint(step_matched_dir, step, batch)
        sm_preds = {}
        if sm_path:
            sm_model = load_any_geometry(sm_path, device)
            for s_ in sets:
                sm_preds[s_["spec"]["name"]] = predict(sm_model, s_["X"], device)
            del sm_model
        entry = {
            "step": step,
            "checkpoint": os.path.abspath(path),
            "checkpoint_sha256": _file_sha256(path),
            "positions_seen": step * batch,
            "step_matched_model": sm_path,
            "slices": {
                s_["spec"]["name"]: evaluate(
                    model, s_["X"], s_["z"], device, s_["game_id"],
                    s_["baseline_pred"], resamples=resamples,
                    baseline_r2=s_.get("baseline_r2_exact"),
                    step_matched_pred=sm_preds.get(s_["spec"]["name"]))
                for s_ in sets},
        }
        history.append(entry)
        del model
        for name, sl in entry["slices"].items():
            extra = ""
            if "delta_vs_step_matched" in sl:
                sci = sl.get("delta_vs_step_matched_ci", ["?", "?"])
                extra = (f"  vs equal-compute {sl['step_matched_r2']:+.4f} "
                         f"delta {sl['delta_vs_step_matched']:+.4f} "
                         f"CI [{sci[0]}, {sci[1]}]")
            ci = sl.get("r2_ci", ["?", "?"])
            print(f"[{EXPERIMENT}] step {step} {name}: R^2 {sl['r2']:+.4f} "
                  f"CI [{ci[0]}, {ci[1]}]{extra}", flush=True)

    report = {
        "experiment": EXPERIMENT,
        "mode": "score",
        "run": run_name,
        "geometry": geometry,
        "params_total": params[0],
        "params_value_path": params[1],
        "params_unused_policy_head": params[2],
        "batch": batch,
        "step": history[-1]["step"],
        "positions_seen": history[-1]["positions_seen"],
        "holdout_month": holdout_month,
        "eval_slices": eval_slices,
        "eval_positions_per_slice": eval_positions,
        "eval_positions_per_game": positions_per_game,
        "bootstrap_resamples": resamples,
        "baseline": baseline_info,
        "step_matched_dir": step_matched_dir,
        "target_slice": target_slice,
        "target_slice_scored": target_slice in history[-1]["slices"],
        "historical_target_r2": TARGET_R2,
        "headline": _headline(history, target_slice),
        "eval_history": history,
        "device": str(device),
        "torch_version": torch.__version__,
        # Round 4's finding was that an artifact could not say which code made
        # it. This one can.
        "scorer_sha256": _file_sha256(__file__),
        "wall_seconds": round(time.time() - t0, 1),
    }
    def write_report(target):
        with open(target, "w") as fp:
            json.dump(report, fp, indent=2)

    _write_atomic(out_path, write_report)
    written = None
    try:
        written = write_svg(report, svg_path)
    except Exception as exc:
        print(f"[{EXPERIMENT}] WARNING: chart not written ({exc})", flush=True)
    print(f"[{EXPERIMENT}] wrote {out_path}"
          + (f" and {written}" if written else ""), flush=True)
    _print_verdict(history, target_slice)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default=None)
    parser.add_argument("--out-dir", default=None,
                        help="default: runs/<run>/value_net_hv")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY)
    parser.add_argument("--eval-positions", type=int, default=EVAL_POSITIONS)
    parser.add_argument("--positions-per-game", type=int,
                        default=EVAL_POSITIONS_PER_GAME,
                        help="cap per game in the eval slices; the game is the "
                             "independent unit, so this sets the effective n")
    parser.add_argument("--bootstrap-resamples", type=int,
                        default=BOOTSTRAP_RESAMPLES,
                        help="0 disables the game-clustered CI")
    parser.add_argument("--baseline-model", default=BASELINE_MODEL,
                        help="scored in-run on the same tensors as HV; "
                             "empty string disables")
    parser.add_argument("--init-from", default=None, metavar="CKPT",
                        help="continue from this checkpoint's WEIGHTS (the "
                             "optimizer state and LR schedule restart)")
    parser.add_argument("--start-file-index", type=int, default=0,
                        help="index into the corpus file list to start reading "
                             "at, so a continuation sees new months")
    parser.add_argument("--step-offset", type=int, default=0,
                        help="step number the continuation starts from; "
                             "checkpoints and the equal-compute twin use it")
    parser.add_argument("--eval-slice", action="append", default=None,
                        metavar="NAME:PATH[:MIN_TC[:SKIP_GAMES]]",
                        help="replace the default eval slices; repeatable. "
                             "Makes a robustness pass (e.g. a month both nets "
                             "trained on) reproducible from the command line")
    parser.add_argument("--step-matched-dir", default=None,
                        help="directory of the supervised run's model_<step>."
                             "pth checkpoints for the equal-compute control "
                             "(default: the baseline's own directory)")
    parser.add_argument("--holdout-month", default=HOLDOUT_MONTH,
                        help="excluded from training AND scored on (one flag, "
                             "so the two cannot disagree)")
    parser.add_argument("--training-dir", default=TRAINING_DIR)
    parser.add_argument("--num-blocks", type=int, default=NUM_BLOCKS)
    parser.add_argument("--num-channels", type=int, default=NUM_CHANNELS)
    parser.add_argument("--value-channels", type=int, default=VALUE_CHANNELS)
    parser.add_argument("--value-hidden", type=int, default=VALUE_HIDDEN)
    parser.add_argument("--device", default=None, help="mps or cpu (default: auto)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=LOG_EVERY)
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing existing HV checkpoints/reports")
    parser.add_argument("--score", nargs="+", default=None, metavar="CKPT",
                        help="score these checkpoints on fresh slices with the "
                             "current code instead of training (a run holds its "
                             "module in memory, so a later eval fix cannot "
                             "reach the artifacts it already wrote)")
    parser.add_argument("--score-out", default=None,
                        help="report path for --score (default: rescore.report."
                             "json beside the last checkpoint)")
    args = parser.parse_args()
    cli_slices = None
    if args.eval_slice:
        cli_slices = []
        for spec in args.eval_slice:
            parts = spec.split(":")
            if not 2 <= len(parts) <= 4:
                parser.error(
                    f"--eval-slice {spec!r}: expected "
                    "NAME:PATH[:MIN_TC[:SKIP_GAMES]], got "
                    f"{len(parts)} colon-separated fields")
            cli_slices.append({
                "name": parts[0], "path": parts[1],
                "min_tc_seconds": int(parts[2]) if len(parts) > 2 and parts[2] else None,
                "skip_games": int(parts[3]) if len(parts) > 3 and parts[3] else 0,
            })
    if args.score:
        score(args.score, run_name=args.run, out_path=args.score_out,
              eval_slices=cli_slices,
              device=args.device, eval_positions=args.eval_positions,
              positions_per_game=args.positions_per_game,
              holdout_month=args.holdout_month, training_dir=args.training_dir,
              baseline_model=args.baseline_model or None,
              step_matched_dir=args.step_matched_dir,
              resamples=args.bootstrap_resamples, batch=args.batch,
              overwrite=args.overwrite)
        raise SystemExit(0)
    train(run_name=args.run, out_dir=args.out_dir, steps=args.steps,
          batch=args.batch, lr=args.lr, weight_decay=args.weight_decay,
          eval_every=args.eval_every, checkpoint_every=args.checkpoint_every,
          eval_positions=args.eval_positions, eval_slices=cli_slices,
          positions_per_game=args.positions_per_game,
          resamples=args.bootstrap_resamples,
          baseline_model=args.baseline_model or None,
          step_matched_dir=args.step_matched_dir,
          holdout_month=args.holdout_month, training_dir=args.training_dir,
          num_blocks=args.num_blocks, num_channels=args.num_channels,
          value_channels=args.value_channels, value_hidden=args.value_hidden,
          device=args.device, seed=args.seed, log_every=args.log_every,
          init_from=args.init_from, start_file_index=args.start_file_index,
          step_offset=args.step_offset, overwrite=args.overwrite)
