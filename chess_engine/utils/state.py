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
STATE_CHANNELS = 21


def rot(sq):
    """
    180-degree rotation for board coordinates.
    Maps square index to its 180-degree rotated counterpart.

    Args:
        sq: Square index (0-63)

    Returns:
        Rotated square index (0-63)

    Example:
        rot(0) = 63 (a1 -> h8)
        rot(63) = 0 (h8 -> a1)
    """
    return 63 - sq


def canonicalize_move(move, rotate):
    """
    Canonicalize a move for Black-to-move positions.

    When rotate=True, applies 180-degree rotation to the move
    so that Black's perspective is represented as if playing from
    the bottom of the board (like White).

    Args:
        move: chess.Move object
        rotate: Boolean, True if board.turn == chess.BLACK

    Returns:
        chess.Move object in canonical coordinates
    """
    if not rotate:
        return move
    from_sq = rot(move.from_square)
    to_sq = rot(move.to_square)
    return chess.Move(from_sq, to_sq, promotion=move.promotion)


def createStateObj(board):
    """
    Convert board state into a 21 x 8 x 8 tensor with canonical orientation.

    The board is always represented from the side-to-move's perspective
    (as if they are playing from the bottom of the board, like White).
    For Black-to-move positions, pieces and coordinates are rotated 180 degrees.

    Canonical state representation (21 planes):
    - Planes 0-5: Side-to-move pieces (pawn, knight, bishop, rook, queen, king)
    - Planes 6-11: Opponent pieces (pawn, knight, bishop, rook, queen, king)
    - Plane 12: My Left Availability (1.0 fill if can castle left)
    - Plane 13: My Left Trajectory (king & rook: -1.0 at start, +1.0 at destination)
    - Plane 14: My Right Availability (1.0 fill if can castle right)
    - Plane 15: My Right Trajectory (king & rook: -1.0 at start, +1.0 at destination)
    - Plane 16: Opponent Left Availability (1.0 fill)
    - Plane 17: Opponent Left Trajectory (king & rook: -1.0 at start, +1.0 at destination)
    - Plane 18: Opponent Right Availability (1.0 fill)
    - Plane 19: Opponent Right Trajectory (king & rook: -1.0 at start, +1.0 at destination)
    - Plane 20: En passant square (in canonical coordinates)

    Left/Right is relative to the canonical board:
    - White's turn: Left = Queenside (a-file), Right = Kingside (h-file)
    - Black's turn: Left = Kingside, Right = Queenside (board is flipped 180°)
    """
    state = torch.zeros((STATE_CHANNELS, 8, 8), dtype=torch.float32)
    rotate = board.turn == chess.BLACK
    stm = board.turn
    opp = not stm

    # Place pieces on the board (planes 0-11)
    for sq, piece in board.piece_map().items():
        # Apply rotation for Black-to-move positions
        canonical_sq = rot(sq) if rotate else sq

        # Side-to-move pieces -> planes 0-5, opponent pieces -> planes 6-11
        if piece.color == stm:
            plane = piece.piece_type - 1  # planes 0-5
        else:
            plane = piece.piece_type + 5  # planes 6-11

        state[plane, canonical_sq // 8, canonical_sq % 8] = 1.0

    # Castling rights with Left/Right semantics (planes 12-19)
    # Left/Right is relative to canonical board orientation
    # Trajectory planes include both king AND rook movements
    if stm == chess.WHITE:
        # White's turn (no rotation): Left = Queenside, Right = Kingside
        my_left = board.has_queenside_castling_rights(stm)
        my_right = board.has_kingside_castling_rights(stm)
        opp_left = board.has_queenside_castling_rights(opp)
        opp_right = board.has_kingside_castling_rights(opp)
        # Castle squares for White (king_start, king_dest, rook_start, rook_dest)
        my_left_castle = (chess.E1, chess.C1, chess.A1, chess.D1)  # Queenside
        my_right_castle = (chess.E1, chess.G1, chess.H1, chess.F1)  # Kingside
        opp_left_castle = (chess.E8, chess.C8, chess.A8, chess.D8)  # Black Queenside
        opp_right_castle = (chess.E8, chess.G8, chess.H8, chess.F8)  # Black Kingside
    else:
        # Black's turn (180° rotation): Left = Kingside, Right = Queenside
        my_left = board.has_kingside_castling_rights(stm)
        my_right = board.has_queenside_castling_rights(stm)
        opp_left = board.has_kingside_castling_rights(opp)
        opp_right = board.has_queenside_castling_rights(opp)
        # Castle squares for Black (will be rotated)
        my_left_castle = (chess.E8, chess.G8, chess.H8, chess.F8)  # Kingside
        my_right_castle = (chess.E8, chess.C8, chess.A8, chess.D8)  # Queenside
        opp_left_castle = (chess.E1, chess.G1, chess.H1, chess.F1)  # White Kingside
        opp_right_castle = (chess.E1, chess.C1, chess.A1, chess.D1)  # White Queenside

    # Helper to set trajectory plane with both king and rook movements
    def set_trajectory(plane_idx, castle_squares, should_rotate):
        king_start, king_dest, rook_start, rook_dest = castle_squares
        # Apply rotation if needed
        if should_rotate:
            king_start = rot(king_start)
            king_dest = rot(king_dest)
            rook_start = rot(rook_start)
            rook_dest = rot(rook_dest)
        # Mark king movement
        state[plane_idx, king_start // 8, king_start % 8] = -1.0
        state[plane_idx, king_dest // 8, king_dest % 8] = 1.0
        # Mark rook movement
        state[plane_idx, rook_start // 8, rook_start % 8] = -1.0
        state[plane_idx, rook_dest // 8, rook_dest % 8] = 1.0

    # Plane 12: My Left Availability
    state[12, :, :] = float(my_left)

    # Plane 13: My Left Trajectory
    if my_left:
        set_trajectory(13, my_left_castle, rotate)

    # Plane 14: My Right Availability
    state[14, :, :] = float(my_right)

    # Plane 15: My Right Trajectory
    if my_right:
        set_trajectory(15, my_right_castle, rotate)

    # Plane 16: Opponent Left Availability
    state[16, :, :] = float(opp_left)

    # Plane 17: Opponent Left Trajectory
    if opp_left:
        set_trajectory(17, opp_left_castle, rotate)

    # Plane 18: Opponent Right Availability
    state[18, :, :] = float(opp_right)

    # Plane 19: Opponent Right Trajectory
    if opp_right:
        set_trajectory(19, opp_right_castle, rotate)

    # Plane 20: En passant square (in canonical coordinates)
    if board.ep_square is not None:
        ep = rot(board.ep_square) if rotate else board.ep_square
        state[20, ep // 8, ep % 8] = 1.0

    return state


tag = {"1/2-1/2": 0.0, "1-0": 1.0, "0-1": -1.0}


def create_legal_mask(board):
    """
    Create a boolean mask indicating which moves are legal for the given position.

    Moves are canonicalized so that Black-to-move positions are treated as if
    Black is playing from the bottom of the board (like White).

    Args:
        board: A chess.Board object representing the current position

    Returns:
        A tensor of shape (1968,) with True for legal moves, False otherwise
    """
    mask = torch.zeros(1968, dtype=torch.bool)
    rotate = board.turn == chess.BLACK

    for move in board.legal_moves:
        canonical_move = canonicalize_move(move, rotate)
        move_str = str(canonical_move)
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
        X: List of state tensors (21 x 8 x 8)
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
            # Determine if we need to rotate (canonicalize) for Black
            rotate = board.turn == chess.BLACK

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

            # Canonicalize the move for encoding
            canonical_move = canonicalize_move(move, rotate)
            move_str = str(canonical_move)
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
