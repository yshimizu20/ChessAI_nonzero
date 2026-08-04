import os
import sys

# Resolve the run BEFORE importing supervised_learning, because DataLoaderCluster
# is instantiated at module import time and reads CHESS_RUN to decide which
# runs/<name>/ directory owns its checkpoint, logs and PGN cursor. run_config is
# a leaf module (it imports only os), so importing it here is safe.
from chess_engine.utils import run_config


def parse_run_name(argv):
    """Resolve the run from --run, else CHESS_RUN, else the default.

    An unknown name is an error rather than a fallback: silently training the
    default run would append to a checkpoint the user did not mean to touch.
    """
    known = ", ".join(sorted(run_config.RUN_MIN_TC_SECONDS))
    if "--run" not in argv:
        # No flag: let run_config read CHESS_RUN, so an exported run name is
        # honoured instead of being silently overwritten with the default.
        try:
            return run_config.resolve_run_name()
        except ValueError as exc:
            raise SystemExit(str(exc))

    idx = argv.index("--run") + 1
    if idx >= len(argv) or argv[idx].startswith("--"):
        raise SystemExit(f"--run needs a run name. Known runs: {known}")
    name = argv[idx]
    if name not in run_config.RUN_MIN_TC_SECONDS:
        raise SystemExit(f"Unknown run {name!r}. Known runs: {known}")
    return name


run_name = parse_run_name(sys.argv)
os.environ["CHESS_RUN"] = run_name

use_error_checkpoint = "--err-checkpoint" in sys.argv
if use_error_checkpoint:
    # Resume from this run's own error dump. A flag rather than a path, so it
    # cannot select a directory belonging to the other run.
    os.environ[run_config.ERR_CHECKPOINT_ENV] = "1"
else:
    # Clear an inherited value rather than letting it stand: without this an
    # exported flag left over from an earlier command silently resumes from the
    # error dump while the banner below reports a normal run.
    os.environ.pop(run_config.ERR_CHECKPOINT_ENV, None)

from chess_engine.supervised_learning import RUN_NAME, train, cluster, saved_models_dir

# The training module froze its run when it imported; if anything imported it
# before this file resolved --run, the flag is a lie and the cluster is already
# reading the other run's data. Fail rather than train the wrong run.
if RUN_NAME != run_name:
    raise SystemExit(
        f"--run says {run_name!r} but the training modules were already imported "
        f"for {RUN_NAME!r}. Run run.py as the entry point, not as a late import."
    )

if __name__ == "__main__":
    # Read the weights back from the directory the training module will save them
    # to, rather than re-deriving it here. Re-deriving is how the resume model and
    # the periodic save drift into different directories.
    model_dir = saved_models_dir

    if os.path.isdir(model_dir):
        model_files = [f for f in os.listdir(model_dir) if f.endswith(".pth") and f.startswith("model_")]
    else:
        # A run that has never saved: start from a fresh model at step 0.
        model_files = []

    if len(model_files) == 0:
        latest_model = None
        start_step = 0
    else:
        model_files.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))
        latest_model = model_files[-1]
        latest_model = os.path.join(model_dir, latest_model)
        # Extract step number from model checkpoint filename (model_{step}.pth)
        start_step = int(latest_model.split("_")[-1].split(".")[0])

    end_step = start_step + 100000

    # Check for debug flag
    debug_mode = "--debug" in sys.argv

    min_tc = run_config.min_tc_seconds(run_name)
    print(f"Run: {run_name} (dir {run_config.run_dir(run_name)})")
    print(
        f"Data filter: TimeControl base >= {min_tc}s"
        if min_tc is not None
        else "Data filter: none (all games)"
    )

    # Log which PGN file we'll resume from
    if len(cluster.loaders) > 0:
        current_pgn = cluster.loaders[cluster.idx].filename
        if use_error_checkpoint:
            print(f"Resuming from error checkpoint ({run_config.error_checkpoint_dir(run_name)}/)")
        if latest_model is None:
            print("No saved model for this run: starting from scratch at step 0")
        else:
            print(f"Resuming training from step {start_step}")
        print(f"Current PGN file: {current_pgn} (index {cluster.idx} of {len(cluster.loaders)})")
        if debug_mode:
            print("Debug mode enabled: printing detailed board visualizations")

    train(
        start_step=start_step,
        end_step=end_step,
        model_path=latest_model,
        debug_print=debug_mode,
    )
