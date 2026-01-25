import torch
import torch.nn as nn

from chess_engine.model.model import ChessModel
from chess_engine.utils.dataloader import DataLoaderCluster, TestLoader

# Hyperparameters
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device: ", device)

lr = 0.01
# batch_size = 200
# num_games = 200

cluster = DataLoaderCluster()
testing_iterator = TestLoader(
    "chess_engine/datasets/validation/lichess_elite_2023-07.pgn"
)


def train(
    start_epoch=0,
    end_epoch=500000,
    model_path=None,
):
    model = ChessModel()
    if model_path is not None:
        model.load_state_dict(torch.load(model_path))
    model.to(device)

    log_path = f"log_{start_epoch}.txt"

    policy_criterion = nn.CrossEntropyLoss()
    value_criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=200, gamma=0.9)

    for epoch in range(start_epoch, end_epoch):
        X, y, win, legal_masks = cluster.get_data(30)

        X = torch.stack(X, dim=0).to(device)
        y = torch.stack(y, dim=0).to(device)
        win = torch.stack(win).unsqueeze(1).to(device)
        legal_masks = torch.stack(legal_masks, dim=0).to(device)

        model.train()
        optimizer.zero_grad()

        policy, value = model(X)

        # Apply illegal move masking: set logits for illegal moves to -1e9
        # This prevents the model from wasting capacity learning about illegal moves
        policy = policy.masked_fill(~legal_masks, -1e9)

        policy_loss = policy_criterion(policy, y)
        value_loss = value_criterion(value, win)

        del X, y, win, legal_masks, policy, value

        total_loss = policy_loss + 0.75 * value_loss
        total_loss.backward()
        optimizer.step()

        scheduler.step()

        print(f"Epoch {epoch + 1} of {end_epoch}")
        print(f"Policy Loss: {policy_loss}, Value Loss: {value_loss}")
        with open(log_path, "a") as fp:
            fp.write(f"Epoch {epoch + 1} of {end_epoch}\n")
            fp.write(f"Policy Loss: {policy_loss}, Value Loss: {value_loss}\n")

        if epoch % 10 == 0:
            # evaluate
            X, y, win, legal_masks_test = (
                testing_iterator.X.to(device),
                testing_iterator.y.to(device),
                testing_iterator.win.to(device),
                testing_iterator.legal_masks.to(device),
            )

            model.eval()
            with torch.no_grad():
                policy, value = model(X)
                # Apply illegal move masking during evaluation too
                policy = policy.masked_fill(~legal_masks_test, -1e9)
                policy_loss = policy_criterion(policy, y)
                value_loss = value_criterion(value, win)

            print(f"Test Policy Loss: {policy_loss}, Test Value Loss: {value_loss}")
            with open(log_path, "a") as fp:
                fp.write(
                    f"Test Policy Loss: {policy_loss}, Test Value Loss: {value_loss}\n"
                )

            del X, y, win, legal_masks_test, policy, value

        # save model
        if epoch % 1000 == 0:
            torch.save(model.state_dict(), f"saved_models/model_{epoch + 1}.pth")


if __name__ == "__main__":
    train()
