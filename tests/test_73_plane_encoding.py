"""
Unit tests for 73-plane move encoding system.

Tests the AlphaZero-style encoding where moves are represented as:
- from_square (0-63)
- plane_index (0-72) representing move type
"""

import chess
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chess_engine.utils.utils import get_73_plane_move_encoding, decode_73_plane_move


def test_queen_moves():
    """Test queen-style moves map to planes 0-55."""
    print("Testing queen-style moves...")

    # North moves (planes 0-6)
    move = chess.Move.from_uci("e2e4")  # North 2 squares
    from_sq, plane = get_73_plane_move_encoding(move)
    assert from_sq == chess.E2, f"Expected from_sq={chess.E2}, got {from_sq}"
    assert plane == 1, f"Expected plane=1 (North 2), got {plane}"

    # Reverse decode
    decoded = decode_73_plane_move(from_sq, plane)
    assert decoded == move, f"Round-trip failed: {move} -> {decoded}"

    # East moves (planes 14-20)
    move = chess.Move.from_uci("a1h1")  # East 7 squares
    from_sq, plane = get_73_plane_move_encoding(move)
    assert plane == 20, f"Expected plane=20 (East 7), got {plane}"

    # Diagonal NorthEast (planes 7-13)
    move = chess.Move.from_uci("a1b2")  # NorthEast 1 square
    from_sq, plane = get_73_plane_move_encoding(move)
    assert plane == 7, f"Expected plane=7 (NorthEast 1), got {plane}"

    print("✓ Queen moves test passed")


def test_knight_moves():
    """Test knight moves map to planes 56-63."""
    print("Testing knight moves...")

    # NNE knight move (2 up, 1 right)
    move = chess.Move.from_uci("g1f3")  # Common opening knight move
    from_sq, plane = get_73_plane_move_encoding(move)
    assert 56 <= plane <= 63, f"Knight move should be in planes 56-63, got {plane}"

    # Reverse decode
    decoded = decode_73_plane_move(from_sq, plane)
    assert decoded == move, f"Round-trip failed: {move} -> {decoded}"

    # Test all 8 knight moves from e4
    knight_moves = [
        "e4f6", "e4g5", "e4g3", "e4f2",
        "e4d2", "e4c3", "e4c5", "e4d6"
    ]
    for move_uci in knight_moves:
        move = chess.Move.from_uci(move_uci)
        from_sq, plane = get_73_plane_move_encoding(move)
        assert 56 <= plane <= 63, f"Knight move {move_uci} should be in planes 56-63, got {plane}"
        decoded = decode_73_plane_move(from_sq, plane)
        assert decoded == move, f"Round-trip failed: {move} -> {decoded}"

    print("✓ Knight moves test passed")


def test_promotions():
    """Test underpromotions map to planes 64-72, queen promotions to planes 0-6."""
    print("Testing pawn promotions...")

    # Knight promotion (forward)
    move = chess.Move.from_uci("e7e8n")
    from_sq, plane = get_73_plane_move_encoding(move)
    assert 64 <= plane <= 72, f"Underpromotion should be in planes 64-72, got {plane}"
    assert plane == 64, f"Forward knight promotion should be plane 64, got {plane}"

    decoded = decode_73_plane_move(from_sq, plane)
    assert decoded == move, f"Round-trip failed: {move} -> {decoded}"

    # Bishop promotion (capture right)
    move = chess.Move.from_uci("e7f8b")
    from_sq, plane = get_73_plane_move_encoding(move)
    assert plane == 68, f"Capture-right bishop promotion should be plane 68, got {plane}"

    # Rook promotion (capture left)
    move = chess.Move.from_uci("e7d8r")
    from_sq, plane = get_73_plane_move_encoding(move)
    assert plane == 72, f"Capture-left rook promotion should be plane 72, got {plane}"

    # Queen promotion (encoded as North move, not underpromotion)
    move = chess.Move.from_uci("e7e8q")
    from_sq, plane = get_73_plane_move_encoding(move)
    assert 0 <= plane <= 6, f"Queen promotion should be in planes 0-6 (North), got {plane}"

    print("✓ Promotion moves test passed")


def test_round_trip():
    """Test all legal moves can round-trip through encoding."""
    print("Testing round-trip encoding for all moves in starting position...")

    board = chess.Board()
    errors = []

    for move in board.legal_moves:
        try:
            from_sq, plane = get_73_plane_move_encoding(move)
            decoded = decode_73_plane_move(from_sq, plane)
            if str(decoded) != str(move):
                errors.append(f"Round-trip mismatch: {move} -> ({from_sq}, {plane}) -> {decoded}")
        except ValueError as e:
            errors.append(f"Failed to encode {move}: {e}")

    if errors:
        print("✗ Round-trip test failed:")
        for error in errors:
            print(f"  {error}")
        assert False, "Round-trip test failed"
    else:
        print(f"✓ Round-trip test passed ({len(list(board.legal_moves))} moves tested)")


def test_boundary_cases():
    """Test edge cases and boundary conditions."""
    print("Testing boundary cases...")

    # Corner to corner moves
    move = chess.Move.from_uci("a1h8")  # Diagonal across entire board
    from_sq, plane = get_73_plane_move_encoding(move)
    assert plane == 13, f"NorthEast 7 should be plane 13, got {plane}"
    decoded = decode_73_plane_move(from_sq, plane)
    assert decoded == move

    # Minimum distance moves
    move = chess.Move.from_uci("e4e5")  # North 1
    from_sq, plane = get_73_plane_move_encoding(move)
    assert plane == 0, f"North 1 should be plane 0, got {plane}"

    # Maximum distance moves
    move = chess.Move.from_uci("a1a8")  # North 7
    from_sq, plane = get_73_plane_move_encoding(move)
    assert plane == 6, f"North 7 should be plane 6, got {plane}"

    print("✓ Boundary cases test passed")


def test_comprehensive_game():
    """Test encoding/decoding for moves in a real game."""
    print("Testing moves from a real game (Scholar's Mate)...")

    board = chess.Board()
    game_moves = [
        "e2e4", "e7e5", "f1c4", "b8c6",
        "d1h5", "g8f6", "h5f7"  # Checkmate
    ]

    for move_uci in game_moves:
        move = chess.Move.from_uci(move_uci)
        assert move in board.legal_moves, f"{move} is not legal"

        from_sq, plane = get_73_plane_move_encoding(move)
        decoded = decode_73_plane_move(from_sq, plane)

        assert decoded == move, f"Mismatch: {move} -> {decoded}"

        board.push(move)

    print(f"✓ Comprehensive game test passed ({len(game_moves)} moves)")


def test_all_plane_ranges():
    """Test that we can decode moves from all 73 planes."""
    print("Testing all 73 plane indices...")

    # Test at least one move from each plane range
    test_cases = [
        # Queen moves (0-55)
        ("e2e3", 0),   # North 1
        ("e2e9", None),  # Invalid - off board, should fail
        ("a1b2", 7),   # NorthEast 1
        ("a1d1", 16),  # East 3 (2*7 + 2 = 16)
        ("h8g7", 35),  # SouthWest 1 (from h8)

        # Knight moves (56-63)
        ("e4f6", 56),  # NNE
        ("e4g5", 57),  # ENE

        # Underpromotions (64-72)
        ("e7e8n", 64), # Forward knight
        ("e7f8b", 68), # Right bishop
        ("e7d8r", 72), # Left rook
    ]

    errors = []
    for move_uci, expected_plane in test_cases:
        try:
            move = chess.Move.from_uci(move_uci)
            from_sq, plane = get_73_plane_move_encoding(move)

            if expected_plane is not None:
                if plane != expected_plane:
                    errors.append(f"{move_uci}: expected plane {expected_plane}, got {plane}")

            # Test decode
            decoded = decode_73_plane_move(from_sq, plane)
            if decoded != move:
                errors.append(f"{move_uci}: decode mismatch")

        except ValueError as e:
            if expected_plane is not None:
                errors.append(f"{move_uci}: unexpected error - {e}")

    if errors:
        print("✗ Plane range test failed:")
        for error in errors:
            print(f"  {error}")
        assert False
    else:
        print("✓ All plane ranges test passed")


if __name__ == "__main__":
    print("=" * 70)
    print("73-PLANE MOVE ENCODING TESTS")
    print("=" * 70)
    print()

    try:
        test_queen_moves()
        test_knight_moves()
        test_promotions()
        test_round_trip()
        test_boundary_cases()
        test_comprehensive_game()
        test_all_plane_ranges()

        print()
        print("=" * 70)
        print("ALL TESTS PASSED ✓")
        print("=" * 70)

    except AssertionError as e:
        print()
        print("=" * 70)
        print(f"TEST FAILED: {e}")
        print("=" * 70)
        sys.exit(1)
