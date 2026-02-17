"""
Debug visualization utilities for chess model training.

Provides functions to:
- Decode move indices to UCI notation
- Reconstruct board states from model tensors
- Create ASCII visualizations of board positions
- Handle canonical representation and rotation
"""

import torch
import chess
import numpy as np

from chess_engine.utils.utils import uci_table, decode_73_plane_move
from chess_engine.utils.state import rot  # Reuse existing function


def decode_uci_move(move_idx):
    """
    Convert move index (0-1967) to UCI string using uci_table.

    Note: This function is deprecated for the new 8×8×73 policy head format.
    Use decode_policy_move() instead for the new format.
    """
    if 0 <= move_idx < len(uci_table):
        return uci_table[move_idx]
    return f"INVALID_IDX_{move_idx}"


def decode_policy_move(from_square, plane_index):
    """
    Convert (from_square, plane_index) to UCI string for 8×8×73 policy format.

    Args:
        from_square: 0-63 (square index)
        plane_index: 0-72 (which of the 73 move types)

    Returns:
        UCI move string (e.g., "e2e4")
    """
    try:
        move = decode_73_plane_move(from_square, plane_index)
        return str(move)
    except ValueError as e:
        return f"INVALID_{from_square}_{plane_index}"


def decanon_move(move_uci):
    """
    De-canonicalize a move (reverse the 180-degree rotation for Black moves).

    Args:
        move_uci: UCI move string (e.g., "e2e4" or "e7e8q")

    Returns:
        UCI move string with coordinates rotated 180 degrees
    """
    if len(move_uci) < 4:
        return move_uci

    # Parse from and to squares
    from_file = ord(move_uci[0]) - ord('a')
    from_rank = int(move_uci[1]) - 1
    to_file = ord(move_uci[2]) - ord('a')
    to_rank = int(move_uci[3]) - 1

    # Convert to square indices (0-63)
    from_sq = from_rank * 8 + from_file
    to_sq = to_rank * 8 + to_file

    # Rotate 180 degrees using imported rot() function
    from_sq_rot = rot(from_sq)
    to_sq_rot = rot(to_sq)

    # Convert back to file/rank
    from_file_rot = from_sq_rot % 8
    from_rank_rot = from_sq_rot // 8
    to_file_rot = to_sq_rot % 8
    to_rank_rot = to_sq_rot // 8

    # Build new UCI string
    result = chr(ord('a') + from_file_rot) + str(from_rank_rot + 1) + chr(ord('a') + to_file_rot) + str(to_rank_rot + 1)

    # Add promotion piece if present
    if len(move_uci) == 5:
        result += move_uci[4]

    return result


def reconstruct_board_from_state(state_tensor):
    """
    Reconstruct chess.Board from 21-channel state tensor.

    Args:
        state_tensor: Shape (21, 8, 8) canonical state representation

    Returns:
        (board, was_rotated):
            - board: chess.Board object
            - was_rotated: True if this was a Black-to-move position (rotated 180°)
    """
    state = state_tensor.cpu().numpy() if torch.is_tensor(state_tensor) else state_tensor

    # Create empty board
    board = chess.Board(fen=None)
    board.clear()

    # Improved rotation detection: check piece placement patterns
    # In canonical form:
    # - Side-to-move pieces should be concentrated on ranks 0-1 (bottom)
    # - Opponent pieces should be on ranks 6-7 (top)
    # If we see the opposite pattern, the board was rotated

    # Count piece density in bottom vs top ranks for side-to-move
    stm_bottom_density = state[0:6, 0:2, :].sum()  # Ranks 0-1
    stm_top_density = state[0:6, 6:8, :].sum()  # Ranks 6-7

    # If side-to-move has more pieces on top ranks, it was rotated (Black's turn)
    was_rotated = stm_top_density > stm_bottom_density

    # Piece type mapping (same for both colors)
    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

    # For canonical representation:
    # - Channels 0-5: Side-to-move pieces
    # - Channels 6-11: Opponent pieces
    # If was_rotated (Black's turn), we need to un-rotate when placing pieces

    if was_rotated:
        # This was Black's turn - state is rotated 180°
        # Side-to-move = Black, Opponent = White
        # Need to rotate back to standard orientation
        for i, piece_type in enumerate(piece_types):
            # Black pieces (side-to-move in canonical)
            channel = state[i]
            positions = np.argwhere(channel > 0.5)
            for pos in positions:
                rank, file = pos
                # Rotate back to standard view using imported rot() function
                sq = rank * 8 + file
                sq_rot = rot(sq)
                board.set_piece_at(sq_rot, chess.Piece(piece_type, chess.BLACK))

            # White pieces (opponent in canonical)
            channel = state[6 + i]
            positions = np.argwhere(channel > 0.5)
            for pos in positions:
                rank, file = pos
                sq = rank * 8 + file
                sq_rot = rot(sq)
                board.set_piece_at(sq_rot, chess.Piece(piece_type, chess.WHITE))

        board.turn = chess.BLACK
    else:
        # This was White's turn - state is not rotated
        # Side-to-move = White, Opponent = Black
        for i, piece_type in enumerate(piece_types):
            # White pieces (side-to-move)
            channel = state[i]
            positions = np.argwhere(channel > 0.5)
            for pos in positions:
                rank, file = pos
                sq = rank * 8 + file
                board.set_piece_at(sq, chess.Piece(piece_type, chess.WHITE))

            # Black pieces (opponent)
            channel = state[6 + i]
            positions = np.argwhere(channel > 0.5)
            for pos in positions:
                rank, file = pos
                sq = rank * 8 + file
                board.set_piece_at(sq, chess.Piece(piece_type, chess.BLACK))

        board.turn = chess.WHITE

    return board, was_rotated


def visualize_board_ascii(board, top_moves_with_logits, target_move_uci, loss_value):
    """
    Create ASCII board visualization.

    Args:
        board: chess.Board object
        top_moves_with_logits: List of (move_uci, logit) tuples for top predictions
        target_move_uci: UCI string of the ground truth move
        loss_value: The policy loss value for this sample

    Returns:
        Formatted string with board and move information
    """
    lines = []

    # Board visualization with simple ASCII pieces
    # P/p=pawn, N/n=knight, B/b=bishop, R/r=rook, Q/q=queen, K/k=king
    # Uppercase = White, Lowercase = Black, . = empty
    for rank in range(7, -1, -1):  # 8 to 1
        line = f"{rank + 1} "
        for file in range(8):  # a to h
            sq = rank * 8 + file
            piece = board.piece_at(sq)
            if piece:
                line += piece.symbol() + " "
            else:
                line += ". "
        lines.append(line)

    lines.append("  a b c d e f g h")
    lines.append("")
    lines.append(f"FEN: {board.fen()}")
    lines.append("")

    # Turn information
    turn = "White" if board.turn == chess.WHITE else "Black"
    lines.append(f"Turn: {turn}")

    # Top predictions
    lines.append("Top predictions:")
    for i, (move_uci, logit) in enumerate(top_moves_with_logits, 1):
        lines.append(f"  {i}. {move_uci} (logit: {logit:.2f})")

    # Target move and loss
    lines.append(f"Target: {target_move_uci} (Loss: {loss_value:.4f})")

    return "\n".join(lines)
