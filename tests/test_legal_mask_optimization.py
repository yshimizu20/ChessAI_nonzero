import chess
import torch
from chess_engine.utils.state import create_legal_mask


def test_legal_mask_correctness():
    """Verify optimized create_legal_mask produces correct results."""
    # Test various positions
    test_positions = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  # Starting position
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",  # Castling available
        "8/2P5/8/8/8/8/8/8 w - - 0 1",  # Pawn promotion
        "rnbqkb1r/pppppppp/5n2/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  # Mid-game
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",  # Black to move
    ]

    for fen in test_positions:
        board = chess.Board(fen)
        mask = create_legal_mask(board)

        # Verify shape
        assert mask.shape == (8, 8, 73), f"Wrong shape: {mask.shape}"

        # Verify dtype
        assert mask.dtype == torch.bool, f"Wrong dtype: {mask.dtype}"

        # Verify at least some moves are legal
        assert mask.any(), "Mask should have at least one legal move"

        # Count legal moves in mask should match board.legal_moves count
        num_legal = len(list(board.legal_moves))
        num_mask_true = mask.sum().item()
        assert num_mask_true == num_legal, \
            f"FEN: {fen}\nMask has {num_mask_true} legal moves, expected {num_legal}"

    print("✓ Legal mask correctness tests passed!")


def test_lookup_table_coverage():
    """Verify the precomputed lookup table covers all legal chess moves."""
    from chess_engine.utils.utils import _MOVE_ENCODING_TABLE

    # Should have thousands of entries
    assert len(_MOVE_ENCODING_TABLE) > 3000, \
        f"Lookup table too small: {len(_MOVE_ENCODING_TABLE)} entries"

    # Spot check: e2e4 should be in the table (pawn forward 2)
    # from_sq=12 (e2), to_sq=28 (e4)
    assert (12, 28, None) in _MOVE_ENCODING_TABLE, "Missing basic pawn move e2e4"

    # Spot check: promotion moves should exist
    # from_sq=55 (h7), to_sq=63 (h8), promotion to queen
    assert (55, 63, chess.QUEEN) in _MOVE_ENCODING_TABLE, "Missing queen promotion"
    assert (55, 63, chess.KNIGHT) in _MOVE_ENCODING_TABLE, "Missing knight promotion"

    print(f"✓ Lookup table has {len(_MOVE_ENCODING_TABLE)} entries")


def test_specific_positions():
    """Test specific challenging positions."""
    # Position with many legal moves (open position)
    fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1"
    board = chess.Board(fen)
    mask = create_legal_mask(board)

    num_legal = len(list(board.legal_moves))
    num_mask_true = mask.sum().item()
    assert num_mask_true == num_legal, \
        f"Open position: Mask has {num_mask_true} legal moves, expected {num_legal}"

    # Position with few legal moves (endgame with checks)
    fen = "8/8/8/8/8/3k4/3q4/3K4 w - - 0 1"
    board = chess.Board(fen)
    mask = create_legal_mask(board)

    num_legal = len(list(board.legal_moves))
    num_mask_true = mask.sum().item()
    assert num_mask_true == num_legal, \
        f"Endgame position: Mask has {num_mask_true} legal moves, expected {num_legal}"

    print("✓ Specific position tests passed!")


if __name__ == "__main__":
    test_lookup_table_coverage()
    test_legal_mask_correctness()
    test_specific_positions()
    print("\n✅ All tests passed!")
