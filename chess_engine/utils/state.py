import logging
from collections import defaultdict

import chess
import chess.pgn
import torch

from chess_engine.utils.utils import uci_dict, uci_table

# Set up logging for data processing statistics
logger = logging.getLogger(__name__)


# Number of input channels for the state representation
# This should match the model's input channels
STATE_CHANNELS = 18


def createStateObj(board):
    """
    Convert board state into an 18 x 8 x 8 tensor.

    Simplified state representation (18 planes):
    - Planes 0-5: White pieces (pawn, knight, bishop, rook, queen, king)
    - Planes 6-11: Black pieces (pawn, knight, bishop, rook, queen, king)
    - Plane 12: White can castle queenside
    - Plane 13: White can castle kingside
    - Plane 14: Black can castle queenside
    - Plane 15: Black can castle kingside
    - Plane 16: Side to move (1 = white, 0 = black)
    - Plane 17: En passant square

    Note: Attack/mobility planes and net piece value were removed to simplify
    the representation and let the convolutional network learn these patterns
    from piece positions directly.
    """
    state = torch.zeros((STATE_CHANNELS, 8, 8), dtype=torch.float32)

    piece_map = board.piece_map()
    piece_types = [
        piece.piece_type - 1 if piece.color == chess.WHITE else piece.piece_type + 5
        for piece in board.piece_map().values()
    ]
    squares = [square for square in piece_map.keys()]
    state[
        piece_types,
        [square // 8 for square in squares],
        [square % 8 for square in squares],
    ] = 1.0

    # Castling rights and side to move
    state[12, :, :] = float(board.has_queenside_castling_rights(chess.WHITE))
    state[13, :, :] = float(board.has_kingside_castling_rights(chess.WHITE))
    state[14, :, :] = float(board.has_queenside_castling_rights(chess.BLACK))
    state[15, :, :] = float(board.has_kingside_castling_rights(chess.BLACK))
    state[16, :, :] = float(board.turn)

    # En passant square
    if board.ep_square is not None:
        state[17, board.ep_square // 8, board.ep_square % 8] = 1.0

    return state


tag = {"1/2-1/2": 0.0, "1-0": 1.0, "0-1": -1.0}


def create_legal_mask(board):
    """
    Create a boolean mask indicating which moves are legal for the given position.

    Args:
        board: A chess.Board object representing the current position

    Returns:
        A tensor of shape (1968,) with True for legal moves, False otherwise
    """
    mask = torch.zeros(1968, dtype=torch.bool)
    for move in board.legal_moves:
        move_str = str(move)
        if move_str in uci_dict:
            mask[uci_dict[move_str]] = True
    return mask


def createData(fp, n_data=200, gamma=0.99, training_mode=True):
    """
    Create training data from PGN games.

    Args:
        fp: File pointer to the PGN file
        n_data: Number of games to process
        gamma: Discount factor for value targets (0.99-0.999 recommended).
               Positions closer to the game's end get higher weight.
        training_mode: If True, skip legal mask generation for faster training.
                      If False, generate legal masks for evaluation.

    Returns:
        X: List of state tensors (18 x 8 x 8)
        y: List of move class indices (scalars as LongTensor)
        win: List of value targets
        legal_masks: List of boolean masks (only when training_mode=False), empty list otherwise
    """
    X, y, win, legal_masks = [], [], [], []

    # Statistics for logging
    total_games_processed = 0
    games_with_invalid_result = 0
    positions_dropped_keyerror = 0
    games_with_keyerror = 0
    moves_not_in_dict = defaultdict(int)  # Track which moves cause KeyErrors

    for i in range(n_data):
        game = chess.pgn.read_game(fp)
        if game is None:
            break

        try:
            w = tag[game.headers["Result"]]
        except KeyError:
            games_with_invalid_result += 1
            continue

        total_games_processed += 1
        board = game.board()

        lst = list(game.mainline_moves())
        len_lst = len(lst)

        # Track starting index to allow dropping entire game on error
        game_start_idx = len(X)
        game_had_keyerror = False

        for idx, move in enumerate(lst[:-1]):
            # Create legal move mask BEFORE pushing the move (only when not in training mode)
            if not training_mode:
                legal_mask = create_legal_mask(board)

                # Ensure at least one legal move is representable
                if not legal_mask.any():
                    game_had_keyerror = True
                    break

            # Store the side to move BEFORE pushing (for value target calculation)
            side_to_move = board.turn

            X.append(createStateObj(board))
            board.push(move)
            move_str = str(move)
            try:
                target_idx = uci_dict[move_str]
            except KeyError:
                moves_not_in_dict[move_str] += 1
                game_had_keyerror = True
                # Stop processing - we'll drop the entire game below
                break

            # Ensure the played move is marked legal (only when not in training mode)
            if not training_mode:
                if not legal_mask[target_idx]:
                    game_had_keyerror = True
                    moves_not_in_dict[move_str] += 1  # Track this specific failure mode
                    break

            y.append(torch.tensor(target_idx, dtype=torch.long))  # Index, not one-hot
            if not training_mode:
                legal_masks.append(legal_mask)

            # Gamma-based discounting: positions closer to end get higher weight
            # plies_to_end counts how many moves remain after this position
            plies_to_end = len_lst - 1 - idx
            # Adjust value from White's perspective to side-to-move's perspective
            # If it's White's turn, keep the sign; if Black's turn, flip it
            side = 1.0 if side_to_move == chess.WHITE else -1.0
            value_target = side * w * (gamma**plies_to_end)
            win.append(torch.tensor(value_target, dtype=torch.float32))

        if game_had_keyerror:
            # Drop ALL positions from this game - we don't have complete move sequence
            positions_to_drop = len(X) - game_start_idx
            positions_dropped_keyerror += positions_to_drop
            del X[game_start_idx:]
            del y[game_start_idx:]
            del win[game_start_idx:]
            if not training_mode:
                del legal_masks[game_start_idx:]
            games_with_keyerror += 1

    # Log statistics
    total_positions = len(X) + positions_dropped_keyerror
    if total_games_processed > 0 or games_with_invalid_result > 0:
        logger.info(
            f"Data loading stats: processed {total_games_processed} games, "
            f"skipped {games_with_invalid_result} games with invalid result"
        )

    if positions_dropped_keyerror > 0:
        drop_rate = (positions_dropped_keyerror / total_positions * 100) if total_positions > 0 else 0
        logger.warning(
            f"Dropped {positions_dropped_keyerror} positions ({drop_rate:.2f}%) due to KeyError in move encoding. "
            f"Affected {games_with_keyerror} games."
        )
        # Log the top problematic moves (up to 10)
        top_missing = sorted(moves_not_in_dict.items(), key=lambda x: -x[1])[:10]
        if top_missing:
            logger.warning(f"Top moves not in uci_dict: {dict(top_missing)}")

    if len(X) == 0:
        return [], [], [], []

    return X, y, win, legal_masks
