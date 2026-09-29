"""AlphaZero-style self-play: generate (state, pi, z) training data with MCTS.

Each self-play position yields:
  * state: the canonical 21x8x8 board tensor (side-to-move perspective).
  * pi:    the MCTS root visit-count policy, a distribution over legal moves,
           laid out as a (73, 8, 8) canonical target matching the policy head.
  * z:     the game outcome from that position's side-to-move perspective
           (+1 win / 0 draw / -1 loss) -- the same raw-outcome convention as
           supervised targets (state.createData / T3), NOT White-absolute.
  * mask:  a (73, 8, 8) legal-move mask, used to restrict the policy loss.

This reuses the shared search in `chess_engine.search` (run_search +
root_visit_policy); the SAME MCTS drives play.py, match.py and this loop.

NOTE: run.py currently trains via supervised_learning.py; this module is the
reinforcement-learning path intended to be wired in later. Dataset loaders are
constructed lazily inside train() so importing this module is side-effect free.
"""

import random

import torch
import torch.nn as nn
import chess

from chess_engine.model.model import ChessModel
from chess_engine.utils.state import createStateObj, canonicalize_move
from chess_engine.utils.utils import get_73_plane_move_encoding
from chess_engine.utils.dataloader import DataLoader, TestLoader
from chess_engine import rules
from chess_engine.search import run_search, root_visit_policy
# masked_label_smoothing_loss is imported lazily inside train()'s dataset branch:
# importing supervised_learning at module load builds a DataLoaderCluster that
# reads data/training (H15), which would break importing this module.

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

lr = 0.001
num_games = 25
batch_size = 256          # optimizer mini-batch (positions), not games

# Self-play / MCTS defaults.
NUM_SIMULATIONS = 100
DIRICHLET_EPS = 0.25      # root exploration noise (AlphaZero uses ~0.25)
DIRICHLET_ALPHA = 0.3
TEMP_MOVES = 15           # sample moves in proportion to visits for this many
                          # plies, then play the argmax (visit) move
MAX_PLIES = 512

_RESULT_Z = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}


def _z_from_result(result, stm_white):
    """Value target for one position: game outcome from its side-to-move view.

    _RESULT_Z is White-absolute; flip it for Black to move. Unknown/unfinished
    results count as a draw (0). Matches the supervised convention (T3).
    """
    w = _RESULT_Z.get(result, 0.0)
    return w if stm_white else -w


def mcts_policy_loss(policy_logits, pi_target, legal_mask):
    """Soft cross-entropy of the policy head against the MCTS policy pi.

    All args are (B, 73, 8, 8). Illegal moves are masked out of the softmax;
    pi has mass only on legal moves, so -sum(pi * log_softmax) is a proper
    cross-entropy to the search distribution.
    """
    batch = policy_logits.shape[0]
    logits = policy_logits.reshape(batch, -1)
    pi = pi_target.reshape(batch, -1)
    mask = legal_mask.reshape(batch, -1)

    logits = logits.masked_fill(~mask, float("-inf"))
    log_probs = torch.log_softmax(logits, dim=1)
    # Guard the illegal cells (log_prob = -inf, pi = 0 -> 0 * -inf = nan).
    terms = torch.where(pi > 0, -pi * log_probs, torch.zeros_like(pi))
    return terms.sum(dim=1).mean()


def _encode_policy_and_mask(board, pi_dict):
    """Build the (73, 8, 8) canonical pi target and legal mask for one board."""
    rotate = board.turn == chess.BLACK
    pi_target = torch.zeros(73, 8, 8)
    legal_mask = torch.zeros(73, 8, 8, dtype=torch.bool)
    for move in board.legal_moves:
        canonical = canonicalize_move(move, rotate)
        try:
            from_sq, plane = get_73_plane_move_encoding(canonical)
        except ValueError:
            continue
        rank, file = from_sq // 8, from_sq % 8
        legal_mask[plane, rank, file] = True
        if move in pi_dict:
            pi_target[plane, rank, file] = pi_dict[move]
    return pi_target, legal_mask


def self_play(model, device, num_games=num_games, num_simulations=NUM_SIMULATIONS,
              dirichlet_eps=DIRICHLET_EPS, dirichlet_alpha=DIRICHLET_ALPHA,
              temp_moves=TEMP_MOVES, max_plies=MAX_PLIES):
    """Play `num_games` self-play games with MCTS.

    Returns (X, P, Z, M): lists of state (21,8,8), pi target (73,8,8), value
    target z (scalar), and legal mask (73,8,8), one entry per position.
    """
    model.eval()  # data generation is inference: use running BN stats, don't
                  # update them (batch size is 1 per MCTS leaf evaluation)
    X, P, Z, M = [], [], [], []

    for _ in range(num_games):
        board = chess.Board()
        records = []  # (state, pi_target, mask, side_to_move_is_white)
        ply = 0

        while rules.outcome(board) is None and ply < max_plies:
            state = createStateObj(board)
            tree, root_key = run_search(
                model, board, device, num_simulations=num_simulations,
                dirichlet_eps=dirichlet_eps, dirichlet_alpha=dirichlet_alpha,
            )
            pi_dict = root_visit_policy(tree, root_key)
            pi_target, legal_mask = _encode_policy_and_mask(board, pi_dict)
            records.append((state, pi_target, legal_mask, board.turn == chess.WHITE))

            moves = list(pi_dict.keys())
            probs = torch.tensor([pi_dict[m] for m in moves])
            if ply < temp_moves:
                idx = torch.multinomial(probs, 1).item()
            else:
                idx = int(torch.argmax(probs).item())
            board.push(moves[idx])
            ply += 1

        o = rules.outcome(board)  # threefold repetition is a draw
        result = o.result() if o is not None else "1/2-1/2"
        for state, pi_target, legal_mask, stm_white in records:
            X.append(state)
            P.append(pi_target)
            Z.append(torch.tensor(_z_from_result(result, stm_white), dtype=torch.float32))
            M.append(legal_mask)

    combined = list(zip(X, P, Z, M))
    random.shuffle(combined)
    X, P, Z, M = zip(*combined) if combined else ([], [], [], [])
    return list(X), list(P), list(Z), list(M)


def train(start_epoch=0, end_epoch=5000, data_source="self-play", model_path=None):
    model = ChessModel()
    if model_path is not None:
        model.load_state_dict(torch.load(model_path, weights_only=True))
    model.to(device)

    num_epochs = end_epoch - start_epoch
    log_path = f"log_{start_epoch}.txt"

    value_criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Lazy dataset loaders: only touch disk when the dataset path is used.
    training_iterators, testing_iterator, training_idx = None, None, 0
    if data_source == "dataset":
        from chess_engine.supervised_learning import masked_label_smoothing_loss
        training_iterators = [
            DataLoader(f"filtered/output-{year}_{month:02d}.pgn")
            for year in range(2015, 2018)
            for month in range(1, 13)
        ]
        testing_iterator = TestLoader("filtered/db2023.pgn")

    for epoch in range(start_epoch, end_epoch):
        if data_source == "self-play":
            # self_play returns already-shuffled positions on CPU; optimize in
            # bounded mini-batches so a whole generation's positions (thousands)
            # are never forwarded with autograd at once.
            X, P, Z, M = self_play(model, device)
            X = torch.stack(X, dim=0)
            P = torch.stack(P, dim=0)
            Z = torch.stack(Z).unsqueeze(1)
            M = torch.stack(M, dim=0)

            model.train()
            p_sum, v_sum, steps = 0.0, 0.0, 0
            for i in range(0, X.shape[0], batch_size):
                xb = X[i:i + batch_size].to(device)
                if xb.shape[0] < 2:  # BatchNorm needs >1 sample in train mode
                    continue
                pb = P[i:i + batch_size].to(device)
                zb = Z[i:i + batch_size].to(device)
                mb = M[i:i + batch_size].to(device)
                policy, value = model(xb)
                optimizer.zero_grad()
                policy_loss = mcts_policy_loss(policy, pb, mb)
                value_loss = value_criterion(value, zb)
                (policy_loss + value_loss).backward()
                optimizer.step()
                p_sum += policy_loss.item()
                v_sum += value_loss.item()
                steps += 1
            policy_loss = p_sum / max(steps, 1)  # mean over mini-batches, for logging
            value_loss = v_sum / max(steps, 1)
        else:  # data_source == "dataset"
            try:
                X, y, win = training_iterators[training_idx].get_data(200)
            except StopIteration:
                training_idx = (training_idx + 1) % len(training_iterators)
                continue
            X = torch.stack(X, dim=0).to(device)
            y = torch.tensor(y, dtype=torch.long).to(device)
            win = torch.stack(win).unsqueeze(1).to(device)

            model.train()
            policy, value = model(X)
            optimizer.zero_grad()
            policy_loss = masked_label_smoothing_loss(policy, y, legal_masks=None, smoothing=0.0)
            value_loss = value_criterion(value, win)
            loss = 0.5 * policy_loss + 0.5 * value_loss
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch + 1} of {num_epochs}")
        print(f"Policy Loss: {policy_loss}, Value Loss: {value_loss}")
        with open(log_path, "a") as fp:
            fp.write(f"Epoch {epoch + 1} of {num_epochs}\n")
            fp.write(f"Policy Loss: {policy_loss}, Value Loss: {value_loss}\n")

        if data_source == "dataset" and epoch % 10 == 0:
            Xt = testing_iterator.X.to(device)
            yt = testing_iterator.y.to(device)
            wint = testing_iterator.win.to(device)
            masks_t = testing_iterator.legal_masks.to(device)
            model.eval()
            with torch.no_grad():
                policy, value = model(Xt)
                policy = policy.masked_fill(~masks_t, -1e9)
                policy_loss = masked_label_smoothing_loss(policy, yt, legal_masks=None, smoothing=0.0)
                value_loss = value_criterion(value, wint)
            print(f"Test Policy Loss: {policy_loss}, Test Value Loss: {value_loss}")

        if epoch % 100 == 99:
            torch.save(model.state_dict(), f"saved_models/model_{epoch + 1}.pt")
