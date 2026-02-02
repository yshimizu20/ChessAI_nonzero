from chess_engine.supervised_learning import train, cluster
import os
import sys

if __name__ == "__main__":
    # find the latest model
    model_path = "checkpoint/saved_models"
    model_files = [f for f in os.listdir(model_path) if f.endswith(".pth") and f.startswith("model_")]

    if len(model_files) == 0:
        latest_model = None
        start_step = 0
    else:
        model_files.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))
        latest_model = model_files[-1]
        latest_model = os.path.join(model_path, latest_model)
        # Extract step number from model checkpoint filename (model_{step}.pth)
        start_step = int(latest_model.split("_")[-1].split(".")[0])

    end_step = start_step + 20000

    # Check for debug flag
    debug_mode = "--debug" in sys.argv

    # Log which PGN file we'll resume from
    if len(cluster.loaders) > 0:
        current_pgn = cluster.loaders[cluster.idx].filename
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
