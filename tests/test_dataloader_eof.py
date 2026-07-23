"""
Tests for EOF / wrap detection in the data loader (issue H12).

Regression guard for the positions-vs-games unit confusion: EOF must be
detected from read_game() returning None, not from a short position count,
and game_count must reflect the exact number of games consumed.
"""
import pytest

from chess_engine.utils.state import createData
from chess_engine.utils.dataloader import DataLoader, DataLoaderCluster


def _game(result):
    """One-move PGN game -> exactly one training position when result is valid."""
    return f'[Result "{result}"]\n\n1. e4 {result}\n\n'


def _write_pgn(path, results):
    """Write a PGN file whose games have the given result strings, in order."""
    path.write_text("".join(_game(r) for r in results))
    return str(path)


# --- createData: exact games_read + true EOF flag -------------------------

def test_createData_reports_exact_games_read_and_eof(tmp_path):
    pgn = _write_pgn(tmp_path / "five.pgn", ["1-0"] * 5)
    fp = open(pgn, "r")

    # First read of 3 games: mid-file, no EOF.
    _, _, win, _, games_read, eof = createData(fp, n_data=3, return_stats=True)
    assert games_read == 3
    assert eof is False
    assert len(win) == 3

    # Second read of 3: only 2 games left, then read_game() -> None.
    _, _, win, _, games_read, eof = createData(fp, n_data=3, return_stats=True)
    assert games_read == 2          # exact, NOT the requested 3
    assert eof is True
    assert len(win) == 2

    # Third read: nothing left.
    X, _, _, _, games_read, eof = createData(fp, n_data=3, return_stats=True)
    assert games_read == 0
    assert eof is True
    assert len(X) == 0
    fp.close()


def test_dropped_games_do_not_signal_eof(tmp_path):
    # 3 invalid-result games (dropped) followed by 2 valid games.
    pgn = _write_pgn(tmp_path / "drops.pgn", ["*", "*", "*", "1-0", "0-1"])
    fp = open(pgn, "r")

    # Read 4 games: 3 dropped + 1 valid. Few positions, but NOT end-of-file.
    _, _, win, _, games_read, eof = createData(fp, n_data=4, return_stats=True)
    assert games_read == 4          # dropped games are still counted as read
    assert eof is False             # crux: short position count != EOF
    assert len(win) == 1            # only the single valid game produced a position

    # The remaining valid game must NOT have been skipped.
    _, _, win, _, games_read, eof = createData(fp, n_data=4, return_stats=True)
    assert games_read == 1
    assert eof is True
    assert len(win) == 1
    fp.close()


# --- DataLoader: wrap fires only at EOF, never on dropped games -----------

def test_dataloader_wraps_only_at_eof_not_on_drops(tmp_path):
    # 1 valid, then 4 dropped, then 4 valid  (9 games; each valid = 1 position).
    results = ["1-0"] + ["*"] * 4 + ["1-0"] * 4
    pgn = _write_pgn(tmp_path / "mixed.pgn", results)
    loader = DataLoader(pgn, training_mode=True)

    # Read 5 games: 1 valid + 4 dropped -> len(win)==1 (< step). The old
    # `len(win) < step` heuristic would FALSELY wrap here and skip the tail.
    _, _, win1 = loader.get_data(5)
    assert loader.reached_eof is False
    assert loader.game_count == 5          # exact count of games consumed
    assert len(win1) == 1

    # Read the next 5: only 4 games remain, so read_game() hits None -> EOF.
    _, _, win2 = loader.get_data(5)
    assert loader.reached_eof is True
    assert len(win2) == 4

    # All 5 valid games were seen exactly once -> the tail was not skipped.
    assert len(win1) + len(win2) == 5
    loader.fp.close()


# --- DataLoaderCluster: advance to next file only at EOF ------------------

def _bare_cluster(loaders, monkeypatch):
    """Build a cluster without touching disk / data/training in __init__."""
    cluster = DataLoaderCluster.__new__(DataLoaderCluster)
    cluster.training_mode = True
    cluster.loaders = loaders
    cluster.idx = 0
    monkeypatch.setattr(cluster, "save_checkpoint", lambda *a, **k: None)
    return cluster


def test_cluster_advances_file_on_eof(tmp_path, monkeypatch):
    file_a = _write_pgn(tmp_path / "a.pgn", ["1-0", "0-1"])       # 2 games
    file_b = _write_pgn(tmp_path / "b.pgn", ["1-0", "0-1", "1-0"])  # 3 games
    cluster = _bare_cluster(
        [DataLoader(file_a, training_mode=True), DataLoader(file_b, training_mode=True)],
        monkeypatch,
    )

    # File A exhausts on this read -> advance to file B.
    _, _, win = cluster.get_data(5)
    assert cluster.idx == 1
    assert len(win) == 2

    # File B exhausts -> wrap back to file A.
    _, _, win = cluster.get_data(5)
    assert cluster.idx == 0
    assert len(win) == 3

    for loader in cluster.loaders:
        loader.fp.close()


def test_cluster_tops_up_empty_tail_read(tmp_path, monkeypatch):
    file_empty = _write_pgn(tmp_path / "empty.pgn", [])            # 0 games
    file_b = _write_pgn(tmp_path / "b.pgn", ["1-0", "0-1", "1-0"])  # 3 games
    cluster = _bare_cluster(
        [DataLoader(file_empty, training_mode=True), DataLoader(file_b, training_mode=True)],
        monkeypatch,
    )

    # Empty file yields nothing -> advance and top up from file B so the
    # trainer never receives an empty batch.
    _, _, win = cluster.get_data(5)
    assert cluster.idx == 1
    assert len(win) == 3

    for loader in cluster.loaders:
        loader.fp.close()
