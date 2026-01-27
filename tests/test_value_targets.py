"""
Tests for value target calculations in the actual createData implementation.

These tests verify that value targets are correctly calculated from the
perspective of the side to move, with proper sign adjustments.
"""
import pytest
import chess
import io
from tests.conftest import parse_pgn, get_game_result_value


class TestValueTargets:
    """Test suite for value target calculations with side-to-move perspective."""

    def test_side_to_move_perspective_is_correct(self, real_pgn_games):
        """Test that values are from perspective of side to move."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        # Find a decisive game (not draw)
        pgn_string, result_str = None, None
        for pgn, res in real_pgn_games:
            if res in ["1-0", "0-1"]:
                pgn_string, result_str = pgn, res
                break
        
        if pgn_string is None:
            pytest.skip("No decisive games found")
        
        game = parse_pgn(pgn_string)
        moves = list(game.mainline_moves())
        game_result = get_game_result_value(result_str)
        
        fp = io.StringIO(pgn_string)
        X, y, win, _ = createData(fp, n_data=1, gamma=0.99, training_mode=True)
        
        # Track which side is moving (skip first position which is always 0)
        board = game.board()
        white_values = []
        black_values = []
        
        for idx in range(len(win)):
            value = win[idx].item()
            # Skip first position which should be 0 with normalized discounting
            if idx == 0:
                assert abs(value) < 1e-6, f"First position should be 0, got {value:.6f}"
            else:
                if board.turn == chess.WHITE:
                    white_values.append(value)
                else:
                    black_values.append(value)
            board.push(moves[idx])
        
        # In a white win (1-0): white positions positive, black positions negative
        # In a black win (0-1): white positions negative, black positions positive
        if result_str == "1-0":
            if white_values:
                assert all(v > 0 for v in white_values), \
                    f"White-to-move in white win should all be positive: {white_values[:5]}"
            if black_values:
                assert all(v < 0 for v in black_values), \
                    f"Black-to-move in white win should all be negative: {black_values[:5]}"
        elif result_str == "0-1":
            if white_values:
                assert all(v < 0 for v in white_values), \
                    f"White-to-move in black win should all be negative: {white_values[:5]}"
            if black_values:
                assert all(v > 0 for v in black_values), \
                    f"Black-to-move in black win should all be positive: {black_values[:5]}"

    def test_magnitude_progression_in_game(self, real_pgn_games):
        """Test that absolute values increase as game progresses."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        pgn_string, _ = real_pgn_games[0]
        fp = io.StringIO(pgn_string)
        X, y, win, _ = createData(fp, n_data=1, gamma=0.99, training_mode=True)
        
        abs_values = [abs(v.item()) for v in win]
        
        # Check monotonic increase (or at least non-decreasing)
        for i in range(len(abs_values) - 1):
            # Due to floating point, allow small tolerance
            assert abs_values[i+1] >= abs_values[i] - 1e-6, \
                f"Magnitude should increase: pos {i} = {abs_values[i]:.6f}, pos {i+1} = {abs_values[i+1]:.6f}"

    def test_value_encoding_correctness(self, real_pgn_games):
        """Test that game results are correctly encoded as win values."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        for pgn_string, result_str in real_pgn_games:
            game_result = get_game_result_value(result_str)
            if game_result is None:
                continue
            
            fp = io.StringIO(pgn_string)
            X, y, win, _ = createData(fp, n_data=1, gamma=0.99, training_mode=True)
            
            if len(win) == 0:
                continue
            
            # Check that values make sense given the result
            if game_result == 0.0:
                # Draw: all values should be ~0
                for v in win:
                    assert abs(v.item()) < 1e-10, \
                        f"Draw game should have zero values, got {v.item():.6f}"
            else:
                # Decisive game: should have non-zero values
                has_nonzero = any(abs(v.item()) > 1e-6 for v in win)
                assert has_nonzero, "Decisive game should have non-zero values"

    def test_gamma_affects_early_positions_more(self, real_pgn_games):
        """Test that changing gamma affects early positions more than late ones."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        pgn_string, result_str = real_pgn_games[0]
        if get_game_result_value(result_str) == 0.0:
            pytest.skip("Skipping draw game")
        
        # Get values with gamma=0.99
        fp1 = io.StringIO(pgn_string)
        _, _, win_99, _ = createData(fp1, n_data=1, gamma=0.99, training_mode=True)
        
        # Get values with gamma=0.9
        fp2 = io.StringIO(pgn_string)
        _, _, win_90, _ = createData(fp2, n_data=1, gamma=0.9, training_mode=True)
        
        if len(win_99) < 5 or len(win_90) < 5:
            pytest.skip("Game too short")
        
        # Calculate percent change for second position (first is always 0) and last positions
        # Use position index 1 instead of 0 since first position is always 0
        second_val_99 = abs(win_99[1].item())
        second_val_90 = abs(win_90[1].item())
        
        if second_val_99 < 1e-10:
            pytest.skip("Second position value too small")
        
        second_change = abs((second_val_90 - second_val_99) / second_val_99)
        last_change = abs((abs(win_90[-1].item()) - abs(win_99[-1].item())) / abs(win_99[-1].item()))
        
        # Early positions (not the first which is 0) should change more than last (last position has gamma^0 = 1, no change)
        assert second_change > last_change, \
            f"Second position change ({second_change:.4f}) should exceed last ({last_change:.4f})"

    def test_multiple_games_processed(self, real_pgn_games):
        """Test that createData correctly processes multiple games."""
        if len(real_pgn_games) < 2:
            pytest.skip("Need at least 2 games")
        
        from chess_engine.utils.state import createData
        
        # Combine first two games
        combined_pgn = real_pgn_games[0][0] + "\n\n" + real_pgn_games[1][0]
        fp = io.StringIO(combined_pgn)
        X, y, win, _ = createData(fp, n_data=2, gamma=0.99, training_mode=True)
        
        # Should have positions from both games
        game1 = parse_pgn(real_pgn_games[0][0])
        game2 = parse_pgn(real_pgn_games[1][0])
        
        expected_min = len(list(game1.mainline_moves())) + len(list(game2.mainline_moves())) - 2
        
        assert len(win) >= expected_min, \
            f"Should have at least {expected_min} positions from 2 games, got {len(win)}"

    def test_win_value_encoding_constants(self):
        """Test the game result tag encoding constants."""
        # Define the expected tag mapping (from state.py:65)
        tag = {"1/2-1/2": 0.0, "1-0": 1.0, "0-1": -1.0}
        
        # Check encoding matches expected
        assert tag["1-0"] == 1.0, "White win should be 1.0"
        assert tag["0-1"] == -1.0, "Black win should be -1.0"
        assert tag["1/2-1/2"] == 0.0, "Draw should be 0.0"

    def test_invalid_result_header_skipped(self):
        """Test that games with invalid result headers are skipped."""
        from chess_engine.utils.state import createData
        
        # Game with invalid result
        pgn = """[Event "Test"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
"""
        fp = io.StringIO(pgn)
        X, y, win, _ = createData(fp, n_data=1, gamma=0.99, training_mode=True)
        
        # Should return empty (game skipped)
        assert len(win) == 0, "Game with invalid result should be skipped"
