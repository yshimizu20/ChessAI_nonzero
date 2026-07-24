import os
import sys

# Must be set BEFORE importing supervised_learning, because DataLoaderCluster
# is instantiated at module import time and reads this env var to determine
# which checkpoint directory to use.
use_error_checkpoint = "--err-checkpoint" in sys.argv
if use_error_checkpoint:
    os.environ["CHESS_CHECKPOINT_DIR"] = "error_checkpoint"

from chess_engine.supervised_learning import train, cluster

if __name__ == "__main__":
    # Choose model directory based on flag
    model_dir = "error_checkpoint/saved_models" if use_error_checkpoint else "checkpoint/saved_models"

    model_files = [f for f in os.listdir(model_dir) if f.endswith(".pth") and f.startswith("model_")]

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

    # Log which PGN file we'll resume from
    if len(cluster.loaders) > 0:
        current_pgn = cluster.loaders[cluster.idx].filename
        if use_error_checkpoint:
            print("Resuming from error checkpoint (error_checkpoint/)")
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
