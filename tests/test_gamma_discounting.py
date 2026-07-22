"""
Tests for gamma discounting logic in the actual createData implementation.

These tests verify that the gamma-based discounting mechanism works correctly
in the real code by calling createData() with real PGN games.
"""
import pytest
import chess
import io
from tests.conftest import parse_pgn, calculate_expected_value, get_game_result_value


class TestGammaDiscounting:
    """Test suite for gamma discounting in createData function."""

    def test_createData_with_real_game(self, real_pgn_games):
        """Test that createData applies gamma discounting correctly on real games."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        # Import here to delay torch loading
        from chess_engine.utils.state import createData
        
        pgn_string, result_str = real_pgn_games[0]
        game_result = get_game_result_value(result_str)
        
        if game_result is None:
            pytest.skip(f"Invalid game result: {result_str}")
        
        game = parse_pgn(pgn_string)
        moves = list(game.mainline_moves())
        num_moves = len(moves)
        
        # Create PGN file object
        fp = io.StringIO(pgn_string)
        
        # Call createData with gamma=0.99
        gamma = 0.99
        X, y, win, legal_masks = createData(fp, n_data=1, gamma=gamma, training_mode=False)
        
        # Should have num_moves positions (every move, including the last)
        assert len(win) == num_moves, f"Expected {num_moves} positions, got {len(win)}"
        
        # Verify each position's value target
        board = game.board()
        game_length = num_moves - 1  # First-position/max-plies exponent (same as len_lst - 1)
        for idx in range(len(win)):
            side_to_move = board.turn
            plies_to_end = num_moves - 1 - idx
            
            # Calculate expected value
            expected = calculate_expected_value(game_result, side_to_move, plies_to_end, gamma, game_length)
            actual = win[idx].item()
            
            assert abs(actual - expected) < 1e-6, \
                f"Position {idx}: expected {expected:.6f}, got {actual:.6f}"
            
            board.push(moves[idx])

    def test_first_position_has_lowest_magnitude(self, real_pgn_games):
        """Test that first position has lowest absolute value (most discounted)."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        pgn_string, result_str = real_pgn_games[0]
        if get_game_result_value(result_str) is None:
            pytest.skip(f"Invalid game result: {result_str}")
        
        fp = io.StringIO(pgn_string)
        gamma = 0.99
        X, y, win, _ = createData(fp, n_data=1, gamma=gamma, training_mode=False)
        
        abs_values = [abs(v.item()) for v in win]
        
        # First position should have minimum magnitude
        assert abs_values[0] == min(abs_values), \
            f"First position magnitude {abs_values[0]:.6f} should be minimum, but min is {min(abs_values):.6f}"

    def test_last_position_has_highest_magnitude(self, real_pgn_games):
        """Test that last position has highest absolute value (least discounted)."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        pgn_string, result_str = real_pgn_games[0]
        if get_game_result_value(result_str) is None:
            pytest.skip(f"Invalid game result: {result_str}")
        
        fp = io.StringIO(pgn_string)
        gamma = 0.99
        X, y, win, _ = createData(fp, n_data=1, gamma=gamma, training_mode=False)
        
        abs_values = [abs(v.item()) for v in win]
        
        # Last position should have maximum magnitude
        assert abs_values[-1] == max(abs_values), \
            f"Last position magnitude {abs_values[-1]:.6f} should be maximum, but max is {max(abs_values):.6f}"

    def test_consecutive_positions_alternate_sign(self, real_pgn_games):
        """Test that consecutive positions have opposite signs (alternating turns)."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        pgn_string, result_str = real_pgn_games[0]
        game_result = get_game_result_value(result_str)
        if game_result is None or game_result == 0.0:
            pytest.skip("Skipping draw or invalid game")
        
        fp = io.StringIO(pgn_string)
        X, y, win, _ = createData(fp, n_data=1, gamma=0.99, training_mode=False)
        
        values = [v.item() for v in win]
        
        # Check consecutive positions have opposite signs (for non-draw games)
        sign_flips = 0
        for i in range(len(values) - 1):
            if values[i] != 0 and values[i+1] != 0:
                if (values[i] > 0) != (values[i+1] > 0):
                    sign_flips += 1
        
        # Most consecutive positions should alternate
        assert sign_flips >= len(values) - 2, \
            f"Expected mostly alternating signs, got {sign_flips} flips out of {len(values)-1} transitions"

    @pytest.mark.parametrize("gamma", [0.99, 0.95, 0.9])
    def test_different_gamma_values(self, real_pgn_games, gamma):
        """Test that different gamma values produce different discounting patterns."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        pgn_string, result_str = real_pgn_games[0]
        if get_game_result_value(result_str) is None:
            pytest.skip(f"Invalid game result: {result_str}")
        
        fp = io.StringIO(pgn_string)
        X, y, win, _ = createData(fp, n_data=1, gamma=gamma, training_mode=False)
        
        # Verify values are reasonable
        assert len(win) > 0, "Should produce some positions"
        
        # Verify monotonic increase in magnitude
        abs_values = [abs(v.item()) for v in win]
        for i in range(len(abs_values) - 1):
            assert abs_values[i+1] >= abs_values[i] - 1e-6, \
                f"Magnitude should increase: pos {i}={abs_values[i]:.6f}, pos {i+1}={abs_values[i+1]:.6f}"

    def test_gamma_one_produces_equal_magnitudes(self, real_pgn_games):
        """Test that gamma=1.0 produces equal absolute values (no discounting)."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        pgn_string, result_str = real_pgn_games[0]
        if get_game_result_value(result_str) is None:
            pytest.skip(f"Invalid game result: {result_str}")
        
        fp = io.StringIO(pgn_string)
        gamma = 1.0
        X, y, win, _ = createData(fp, n_data=1, gamma=gamma, training_mode=False)
        
        abs_values = [abs(v.item()) for v in win]
        
        # All should be equal when gamma=1
        expected_magnitude = abs_values[0]
        for idx, mag in enumerate(abs_values):
            assert abs(mag - expected_magnitude) < 1e-6, \
                f"Position {idx} magnitude {mag:.6f} should equal {expected_magnitude:.6f} when gamma=1.0"

    def test_state_and_legal_masks_created(self, real_pgn_games):
        """Test that createData produces state tensors and legal masks."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        pgn_string, _ = real_pgn_games[0]
        fp = io.StringIO(pgn_string)
        X, y, win, legal_masks = createData(fp, n_data=1, gamma=0.99, training_mode=False)
        
        # Should have states
        assert len(X) > 0, "Should produce state tensors"
        
        # Should have move indices
        assert len(y) > 0, "Should produce move targets"
        
        # Should have legal masks when training_mode=False
        assert len(legal_masks) > 0, "Should produce legal masks in eval mode"
        
        # All should have same length
        assert len(X) == len(y) == len(win) == len(legal_masks), \
            f"All outputs should have same length: X={len(X)}, y={len(y)}, win={len(win)}, masks={len(legal_masks)}"

    def test_training_mode_skips_legal_masks(self, real_pgn_games):
        """Test that training_mode=True skips legal mask generation."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        pgn_string, _ = real_pgn_games[0]
        fp = io.StringIO(pgn_string)
        X, y, win, legal_masks = createData(fp, n_data=1, gamma=0.99, training_mode=True)
        
        # Legal masks should be empty in training mode
        assert len(legal_masks) == 0, "Training mode should not generate legal masks"
        
        # But other outputs should still be present
        assert len(X) > 0 and len(y) > 0 and len(win) > 0, \
            "Should still produce X, y, win in training mode"

    def test_first_position_is_zero(self, real_pgn_games):
        """Test that first position has value 0 with normalized discounting."""
        if not real_pgn_games:
            pytest.skip("Validation data not available")
        
        from chess_engine.utils.state import createData
        
        # Test on non-draw game
        for pgn_string, result_str in real_pgn_games:
            if result_str in ["1-0", "0-1"]:
                fp = io.StringIO(pgn_string)
                X, y, win, _ = createData(fp, n_data=1, gamma=0.99, training_mode=False)
                
                if len(win) > 0:
                    assert abs(win[0].item()) < 1e-6, \
                        f"First position should be 0, got {win[0].item():.6f}"
                    break

