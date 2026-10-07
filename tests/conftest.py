"""
Shared fixtures and utilities for ChessAI tests.
"""
import os

# One intra-op thread for the whole session, set before anything imports torch.
# The test nets are tiny: on a 14-core Mac, OpenMP's default pool spends more
# time spinning (sys time) than computing, and test_lockstep/test_tree_reuse
# ran ~1.4-1.7x slower. It also makes every test run at the same count: before,
# test_tree_reuse's gen_03 test set 1 thread for every file after it, locally
# only. An env var (not torch.set_num_threads) reaches subprocess tests too.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import pytest
import chess
import chess.pgn
import io


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_run_logs: test asserts on run_config.log_path itself; do not redirect it",
    )


@pytest.fixture(autouse=True)
def isolate_run_logs(request, tmp_path, monkeypatch):
    """Keep every test's log writes out of the repo's runs/ directory.

    Tests that drive a DataLoaderCluster over temporary PGNs hit EOF, which
    appends a corpus-progress marker to the active run's log. Unredirected, the
    real run's runs/default/log_training.txt collects a line of pytest tmpdir
    noise per test per run, interleaved with its genuine markers.
    """
    if "real_run_logs" in request.keywords:
        return

    from chess_engine.utils import run_config

    def _tmp_log_path(filename, name=None):
        directory = tmp_path / "runs" / (name or "default")
        directory.mkdir(parents=True, exist_ok=True)
        return str(directory / filename)

    monkeypatch.setattr(run_config, "log_path", _tmp_log_path)


TINY_GAME = (
    '[Result "1-0"]\n[TimeControl "600+0"]\n\n'
    "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 1-0\n\n"
)


@pytest.fixture
def tiny_corpus(tmp_path, monkeypatch):
    """A cwd laid out like the repo root, with a few games instead of the corpus.

    chdir's into tmp_path and writes data/training and data/validation PGNs at
    the paths the trainer reads, so build_data and run.main can run for real.
    Every relative write (runs/, checkpoint/) lands under tmp_path, never in the
    repo. The games carry a 600+0 clock, so both runs (default, and 10m with its
    300s floor) keep all of them.
    """
    monkeypatch.chdir(tmp_path)
    training = tmp_path / "data" / "training"
    validation = tmp_path / "data" / "validation"
    training.mkdir(parents=True)
    validation.mkdir(parents=True)
    (training / "lichess_elite_2020-01.pgn").write_text(TINY_GAME * 4)
    (validation / "lichess_elite_2020-06.pgn").write_text(TINY_GAME * 2)
    return tmp_path


def close_training_data(data):
    """Close the PGN handles a build_data() result holds open."""
    for loader in data.cluster.loaders:
        loader.fp.close()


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
