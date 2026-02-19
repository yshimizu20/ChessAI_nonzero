import torch
import torch.nn as nn
from torch.amp import autocast
import chess
import random

from chess_engine.model.model import ChessModel
from chess_engine.utils.state import createStateObj
from chess_engine.utils.dataloader import DataLoader, TestLoader
from chess_engine.utils.utils import uci_dict, uci_table
from chess_engine.supervised_learning import masked_label_smoothing_loss

# Hyperparameters
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")
lr = 0.001
batch_size = 200
num_games = 200

training_iterators = [
    DataLoader(f"filtered/output-{year}_{month:02d}.pgn")
    for year in range(2015, 2018)
    for month in range(1, 13)
]
testing_iterator = TestLoader("filtered/db2023.pgn")


def train(
    start_epoch=0,
    end_epoch=5000,
    data_source="dataset",
    model_path=None,
):
    model = ChessModel()
    if model_path is not None:
        model.load_state_dict(torch.load(model_path, weights_only=True))
    model.to(device)

    num_epochs = end_epoch - start_epoch
    log_path = f"log_{start_epoch}.txt"

    value_criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    training_idx = 0

    for epoch in range(start_epoch, end_epoch):
        if data_source == "self-play":
            X, y, win = self_play(model)
        elif data_source == "dataset":
            try:
                X, y, win = training_iterators[training_idx].get_data(200)
            except StopIteration:
                training_idx += 1
                if training_idx == len(training_iterators):
                    training_idx = 0
                continue

        X = torch.stack(X, dim=0).to(device)
        y = torch.tensor(y, dtype=torch.long).to(device)  # y is list of (from_square, plane) tuples
        win = torch.stack(win).unsqueeze(1).to(device)

        model.train()
        policy, value = model(X)

        # Note: We skip illegal move masking during training for performance.
        # Target moves from PGN are legal by construction, so masking is unnecessary.
        # Masking is still applied during evaluation to compute accurate metrics.

        # train both networks
        optimizer.zero_grad()
        policy_loss = masked_label_smoothing_loss(policy, y, legal_masks=None, smoothing=0.0)
        value_loss = value_criterion(value, win)

        alpha = 0.5
        beta = 0.5
        loss = alpha * policy_loss + beta * value_loss
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch + 1} of {num_epochs}")
        print(f"Policy Loss: {policy_loss}, Value Loss: {value_loss}")
        with open(log_path, "a") as fp:
            fp.write(f"Epoch {epoch + 1} of {num_epochs}\n")
            fp.write(f"Policy Loss: {policy_loss}, Value Loss: {value_loss}\n")

        del X, y, win, policy, value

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
                # Apply illegal move masking during evaluation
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
        if epoch % 100 == 99:
            torch.save(model.state_dict(), f"saved_models/model_{epoch + 1}.pt")


def self_play(model):
    data = []

    for i in range(num_games):
        board = chess.Board()
        states, moves = [], []

        while not board.is_game_over():
            state = createStateObj(board)
            states.append(state)

            legal_moves = list(board.legal_moves)

            # Get policy predictions (8×8×73 format)
            model.eval()
            with torch.no_grad():
                with autocast(device_type=str(device).split(':')[0], dtype=torch.float16):
                    policy, _ = model(state.unsqueeze(0).to(device))  # (1, 73, 8, 8)

            # Permute to (8, 8, 73) and squeeze batch dimension
            policy = policy.permute(0, 2, 3, 1).squeeze(0)  # (8, 8, 73)

            # Score all legal moves
            from chess_engine.utils.utils import get_73_plane_move_encoding
            from chess_engine.utils.state import canonicalize_move

            move_scores = []
            for move in legal_moves:
                canonical_move = canonicalize_move(move, board.turn == chess.BLACK)
                try:
                    from_sq, plane = get_73_plane_move_encoding(canonical_move)
                    rank, file = from_sq // 8, from_sq % 8
                    score = policy[rank, file, plane].item()
                    move_scores.append((move, score, from_sq, plane))
                except ValueError:
                    # Skip moves that can't be encoded (shouldn't happen)
                    continue

            # Sort by score and select top 10
            move_scores.sort(key=lambda x: x[1], reverse=True)
            top_moves = move_scores[:min(10, len(move_scores))]

            # Select best move based on value network
            best_move = None
            best_move_label = None
            best_value = float('inf')
            model.eval()
            with torch.no_grad():
                with autocast(device_type=str(device).split(':')[0], dtype=torch.float16):
                    for move, score, from_sq, plane in top_moves:
                        board.push(move)
                        state_next = createStateObj(board).unsqueeze(0).to(device)
                        _, value = model(state_next)
                        if value.item() < best_value:
                            best_move = move
                            best_move_label = (from_sq, plane)
                            best_value = value.item()
                        board.pop()

            moves.append(best_move_label)  # Store (from_square, plane) tuple
            board.push(best_move)

        # get winner
        winner = 0.0
        if board.result() == "1-0":
            winner = 1.0
        elif board.result() == "0-1":
            winner = -1.0

        # add to data
        winner_tensor = torch.tensor(winner, dtype=torch.float32)
        for i in range(len(states)):
            data.append((states[i], moves[i], winner_tensor))

    random.shuffle(data)
    X, y, win = zip(*data)
    return X, y, win
