"""Per-run directory and data-filter resolution.

A "run" is one training variant. The model, hyperparameters, PGN corpus and
validation set are identical across runs; only the slice of the corpus differs.
Each run owns a directory under runs/ holding everything that would otherwise
collide: the PGN cursor, optimizer/scheduler state, periodic model saves, logs
and error dumps. Two runs reach the same step numbers, so they write
model_5000.pth at the same moment and sharing any of those paths silently
destroys one of them.

The trainer takes its run as an argument: run.py resolves --run (else
CHESS_RUN, else the default) once and passes the name to
supervised_learning.build_data, whose DataLoaderCluster keeps it. Helpers here
still accept name=None and read CHESS_RUN, for scripts that have no --run flag.

There is deliberately no environment variable holding a checkpoint *path*. An
earlier design had one, and an inherited or stale value silently redirected a
run's writes into another run's directory -- the exact failure this module
exists to prevent. Runs are selected by name only, and every path is derived.
"""
import os

DEFAULT_RUN = "default"

# Base-clock floor in seconds for each known run; None keeps every game. Adding
# an entry here is all that is needed to make --run accept a new run.
# 300s keeps ~8.8% of the corpus (measured on 2022-06: 29,338 of 335,231 games).
# The 2023-02 to 2024-01 files carry no TimeControl header, so those months are
# filtered by Event category instead (~6% kept). That slice is close but not
# identical: it excludes 5+0, which is 41% of the games this floor keeps in a
# month that does record clocks. See state.event_is_rapid_or_slower.
RUN_MIN_TC_SECONDS = {
    "default": None,
    "10m": 300,  # named for the original 10-minute idea, relaxed to 5 minutes
}

# Set by run.py for --err-checkpoint: resume this run from its own error dump
# rather than its normal checkpoint. A flag, not a path, so it can only ever
# select a directory belonging to the current run.
ERR_CHECKPOINT_ENV = "CHESS_ERR_CHECKPOINT"


def resolve_run_name(name=None):
    """Validate a run name, defaulting to CHESS_RUN and then to 'default'."""
    if name is None:
        name = os.environ.get("CHESS_RUN") or DEFAULT_RUN
    if name not in RUN_MIN_TC_SECONDS:
        raise ValueError(
            f"unknown run {name!r}; known runs: {', '.join(sorted(RUN_MIN_TC_SECONDS))}"
        )
    return name


def run_dir(name=None):
    return os.path.join("runs", resolve_run_name(name))


def checkpoint_dir(name=None):
    """PGN cursor and optimizer/scheduler/scaler state for this run.

    Under --err-checkpoint this is the run's error dump, so a resumed run reads
    its cursor, weights and optimizer state from one directory as usual.
    """
    if os.environ.get(ERR_CHECKPOINT_ENV):
        return error_checkpoint_dir(name)
    return os.path.join(run_dir(name), "checkpoint")


def error_checkpoint_dir(name=None):
    """Where a NaN/Inf snapshot is dumped.

    During an --err-checkpoint resume this is also checkpoint_dir, so crashing
    again at the same step overwrites the snapshot being resumed from. That is
    accepted: the replacement describes the same step of the same run.
    """
    return os.path.join(run_dir(name), "error_checkpoint")


def saved_models_dir(name=None):
    """Periodic model saves, alongside the cursor they correspond to."""
    return os.path.join(checkpoint_dir(name), "saved_models")


def log_path(filename, name=None):
    """Path to a log file inside this run's directory, creating the directory."""
    directory = run_dir(name)
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, filename)


def min_tc_seconds(name=None):
    """Base-clock floor in seconds for this run's games, or None for no filter."""
    return RUN_MIN_TC_SECONDS[resolve_run_name(name)]
