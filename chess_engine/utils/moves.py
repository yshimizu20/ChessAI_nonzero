"""Move / state / result encodings in the flat 4672-move policy layout.

Moved verbatim from rl_policy.py and value_data_gen.py so the live
expert-iteration loop does not import finished experiments.
"""

import chess
import numpy as np
import torch

from chess_engine.utils.state import createStateObj
from chess_engine.utils.utils import _MOVE_ENCODING_TABLE


N_MOVES = 64 * 73  # flat index = from_sq * 73 + plane
_RESULT_W = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}


def legal_flat_indices(board):
    """(legal moves, int64 array of their flat policy indices), same order.

    Canonicalizes Black-to-move moves exactly like create_legal_mask. A legal
    move that does not encode is impossible in the 73-plane space: raise.
    """
    rotate = board.turn == chess.BLACK
    moves = list(board.legal_moves)
    idx = np.empty(len(moves), dtype=np.int64)
    for i, move in enumerate(moves):
        from_sq = 63 - move.from_square if rotate else move.from_square
        to_sq = 63 - move.to_square if rotate else move.to_square
        encoding = _MOVE_ENCODING_TABLE.get((from_sq, to_sq, move.promotion))
        if encoding is None:
            raise ValueError(f"legal move {move.uci()} has no 73-plane encoding "
                             f"in {board.fen()}")
        idx[i] = encoding[0] * 73 + encoding[1]
    return moves, idx


def state_int8(board):
    """createStateObj(board) as int8 (lossless: every entry is -1, 0 or 1)."""
    return createStateObj(board).to(torch.int8).numpy()


def flatten_logits(logits):
    """(B, 73, 8, 8) -> (B, 4672) in the from_sq * 73 + plane layout."""
    return logits.permute(0, 2, 3, 1).reshape(logits.shape[0], N_MOVES)


def z_from_result(result, stm_white):
    """Value label for the recorded position: result from its side-to-move view."""
    w = _RESULT_W.get(result)
    if w is None:
        return None
    if w == 0.0:
        return 0.0  # not -0.0 for Black draws: keep one textual encoding
    return w if stm_white else -w
