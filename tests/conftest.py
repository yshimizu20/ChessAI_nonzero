"""
Shared fixtures and utilities for ChessAI tests.
"""
import pytest
import chess
import chess.pgn
import io


@pytest.fixture(params=[0.99, 0.95, 1.0])
def gamma_values(request):
    """Parameterized fixture with different gamma values for testing."""
    return request.param


@pytest.fixture
def real_pgn_games():
    """
    Load real games from test fixtures.
    Returns a list of (PGN string, result) tuples.
    """
    pgn_path = "tests/test_games.pgn"
    games = []
    
    try:
        with open(pgn_path, 'r') as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                # Convert game back to PGN string
                exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
                pgn_string = game.accept(exporter)
                games.append((pgn_string, game.headers.get("Result", "*")))
    except FileNotFoundError:
        # If file not found, return empty - tests will skip
        pass
    
    return games


@pytest.fixture
def game_results():
    """Fixture providing game result encodings."""
    return {
        "white_win": ("1-0", 1.0),
        "black_win": ("0-1", -1.0),
        "draw": ("1/2-1/2", 0.0),
    }


def parse_pgn(pgn_string):
    """Helper function to parse PGN string into a chess.pgn.Game object."""
    return chess.pgn.read_game(io.StringIO(pgn_string))


def calculate_expected_value(game_result, side_to_move, plies_to_end, gamma, game_length):
    """
    Calculate expected value target for a position.
    
    Args:
        game_result: 1.0 (white wins), -1.0 (black wins), 0.0 (draw)
        side_to_move: chess.WHITE or chess.BLACK
        plies_to_end: number of plies remaining after this position
        gamma: discount factor
        game_length: total number of positions in game (len_lst - 1)
    
    Returns:
        Expected value target
    """
    side = 1.0 if side_to_move == chess.WHITE else -1.0
    
    if gamma == 1.0:
        return side * game_result
    
    gamma_first = gamma ** game_length
    gamma_current = gamma ** plies_to_end
    return side * game_result * (gamma_current - gamma_first) / (1 - gamma_first)


def get_game_result_value(result_string):
    """Convert PGN result string to numeric value."""
    tag = {"1/2-1/2": 0.0, "1-0": 1.0, "0-1": -1.0}
    return tag.get(result_string, None)
