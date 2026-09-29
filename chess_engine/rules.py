"""Game-over rules shared by every game loop (self-play, arenas, human play).

python-chess's automatic endings (claim_draw=False: checkmate, stalemate,
insufficient material, 75-move rule, fivefold repetition) plus THREEFOLD
repetition as an automatic draw, like Lichess. The 50-move rule stays
claim-only (not automatic); 75-move remains the automatic limit.

Plan: tasks/todo_repetition_draws.md §4.1 in the main checkout. The value-label
generators (value_data_gen*.py) deliberately keep fivefold labeling and do not
use this module.
"""

import chess


def outcome(board):
    """chess.Outcome or None. python-chess automatic endings (mate, stalemate,
    insufficient material, 75-move, fivefold) plus THREEFOLD repetition as an
    automatic draw.

    `is_repetition(3)` (the current position has occurred >= 3 times), not
    `can_claim_threefold_repetition()`, which also counts a repetition the
    NEXT move could reach and is slower.
    """
    o = board.outcome(claim_draw=False)
    if o is not None:
        return o
    if board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    return None
