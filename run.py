from chess_engine.supervised_learning import train
import os

if __name__ == "__main__":
    # find the latest model
    model_path = "saved_models"
    model_files = os.listdir(model_path)

    if len(model_files) == 0:
        latest_model = None
        start_step = 0
    else:
        model_files.sort()
        latest_model = model_files[-1]
        latest_model = os.path.join(model_path, latest_model)
        # Extract step number from model checkpoint filename (model_{step}.pth)
        start_step = int(latest_model.split("_")[-1].split(".")[0])

    end_step = start_step + 5000

    train(
        start_step=start_step,
        end_step=end_step,
        model_path=latest_model,
    )
