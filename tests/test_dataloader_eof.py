"""
Tests for EOF / wrap detection in the data loader (issue H12).

Regression guard for the positions-vs-games unit confusion: EOF must be
detected from read_game() returning None, not from a short position count,
and game_count must reflect the exact number of games consumed.

Note the split in units: DataLoader.get_data takes a game count (a cap when
min_positions is passed), while DataLoaderCluster.get_data takes a position count
and buffers whatever the last game overshoots by.
"""
import pytest

from chess_engine.utils.state import createData
from chess_engine.utils import dataloader as dataloader_module
from chess_engine.utils.dataloader import DataLoader, DataLoaderCluster


def _game(result):
    """One-move PGN game -> exactly one training position when result is valid."""
    return f'[Result "{result}"]\n\n1. e4 {result}\n\n'


def _write_pgn(path, results):
    """Write a PGN file whose games have the given result strings, in order."""
    path.write_text("".join(_game(r) for r in results))
    return str(path)


_OPENING = ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "b5"]


def _long_game(result, plies):
    """A game of `plies` half-moves -> `plies` training positions."""
    moves = _OPENING[:plies]
    text = " ".join(
        f"{i // 2 + 1}. {m}" if i % 2 == 0 else m for i, m in enumerate(moves)
    )
    return f'[Result "{result}"]\n\n{text} {result}\n\n'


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


def test_min_positions_ignores_positions_from_a_dropped_game(tmp_path, monkeypatch):
    """
    A game dropped for an unencodable move must not count toward min_positions.

    createData appends positions as it walks a game, then deletes them all if any
    move fails to encode. The early-stop check therefore has to run after that
    deletion; if it ran before, a partial game's soon-to-be-deleted positions could
    satisfy the request and be handed to the trainer.
    """
    import chess_engine.utils.utils as utils_module

    real_encode = utils_module.get_73_plane_move_encoding

    def encode_but_fail_on_knight(move):
        # "Nf3" is the third ply of _long_game, so game 1 dies mid-encode after
        # already having appended two positions.
        if move.uci() == "g1f3":
            raise ValueError("synthetic encoding failure")
        return real_encode(move)

    monkeypatch.setattr(utils_module, "get_73_plane_move_encoding", encode_but_fail_on_knight)

    path = tmp_path / "drop.pgn"
    path.write_text(_long_game("1-0", 4) + _long_game("0-1", 2))
    fp = open(str(path), "r")

    # Ask for 2 positions. Game 1 would reach 2 before failing on ply 3, but it is
    # dropped whole, so the request must be satisfied from game 2 instead.
    X, y, win, _, games_read, eof = createData(
        fp, n_data=10, return_stats=True, min_positions=2
    )
    assert games_read == 2          # game 1 consumed and discarded, game 2 read
    assert len(X) == len(y) == len(win) == 2
    assert eof is False             # stopping early is not end-of-file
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

def _bare_cluster(loaders, monkeypatch, training_mode=True):
    """
    Build a cluster without touching disk / data/training in __init__.

    Mirrors the state __init__ sets up, minus the checkpoint file: the position
    buffer and the empty-refill counter must exist for get_data to run.
    """
    cluster = DataLoaderCluster.__new__(DataLoaderCluster)
    cluster.run_name = "default"
    cluster.training_mode = training_mode
    cluster.loaders = loaders
    cluster.idx = 0
    cluster._buf = ([], [], [], [])
    cluster._empty_refills = 0
    monkeypatch.setattr(cluster, "save_checkpoint", lambda *a, **k: None)
    return cluster


def test_cluster_advances_file_on_eof(tmp_path, monkeypatch):
    file_a = _write_pgn(tmp_path / "a.pgn", ["1-0", "0-1"])          # 2 games, 2 positions
    file_b = _write_pgn(tmp_path / "b.pgn", ["1-0", "0-1", "1-0"])   # 3 games, 3 positions
    cluster = _bare_cluster(
        [DataLoader(file_a, training_mode=True), DataLoader(file_b, training_mode=True)],
        monkeypatch,
    )

    # Asking for more positions than file A holds forces a read past its last game,
    # so read_game() returns None -> advance to B and finish the batch there.
    _, _, win = cluster.get_data(3)
    assert cluster.idx == 1
    assert len(win) == 3

    # A request satisfied exactly never probes past the last game read, so there is
    # no EOF to react to and the cluster stays on file B.
    _, _, win = cluster.get_data(2)
    assert cluster.idx == 1
    assert len(win) == 2

    # B is drained now; the next read does probe past its end -> wrap to file A.
    _, _, win = cluster.get_data(1)
    assert cluster.idx == 0
    assert len(win) == 1

    for loader in cluster.loaders:
        loader.fp.close()


def test_cluster_does_not_advance_on_dropped_games(tmp_path, monkeypatch):
    # Two games dropped for an invalid result, then two valid ones.
    file_a = _write_pgn(tmp_path / "a.pgn", ["*", "*", "1-0", "0-1"])
    file_b = _write_pgn(tmp_path / "b.pgn", ["1-0"])
    cluster = _bare_cluster(
        [DataLoader(file_a, training_mode=True), DataLoader(file_b, training_mode=True)],
        monkeypatch,
    )

    # Crux: three games consumed to produce one position is NOT end of file, so the
    # cluster must stay on file A rather than skip its tail.
    _, _, win = cluster.get_data(1)
    assert cluster.idx == 0
    assert len(win) == 1
    assert cluster.loaders[0].reached_eof is False

    # The remaining valid game on file A is still reachable.
    _, _, win = cluster.get_data(1)
    assert cluster.idx == 0
    assert len(win) == 1

    for loader in cluster.loaders:
        loader.fp.close()


def test_cluster_tops_up_past_empty_file(tmp_path, monkeypatch):
    file_empty = _write_pgn(tmp_path / "empty.pgn", [])                       # 0 games
    file_b = _write_pgn(tmp_path / "b.pgn", ["1-0", "0-1", "1-0", "1-0", "0-1"])  # 5 games
    cluster = _bare_cluster(
        [DataLoader(file_empty, training_mode=True), DataLoader(file_b, training_mode=True)],
        monkeypatch,
    )

    # Empty file yields nothing -> advance and keep refilling from file B, so the
    # trainer never receives a short batch.
    _, _, win = cluster.get_data(3)
    assert cluster.idx == 1
    assert len(win) == 3

    for loader in cluster.loaders:
        loader.fp.close()


def test_cluster_returns_exact_count_with_no_overshoot(tmp_path, monkeypatch):
    # One-move games divide evenly into the request, so nothing carries over.
    file_a = _write_pgn(tmp_path / "a.pgn", ["1-0"] * 6)
    cluster = _bare_cluster([DataLoader(file_a, training_mode=True)], monkeypatch)

    X, y, win = cluster.get_data(2)
    assert len(X) == len(y) == len(win) == 2
    assert len(cluster._buf[2]) == 0

    _, _, win = cluster.get_data(3)
    assert len(win) == 3
    assert len(cluster._buf[2]) == 0

    cluster.loaders[0].fp.close()


def test_cluster_overshoot_is_bounded_by_one_game(tmp_path, monkeypatch):
    # 4-ply games: a request for 3 positions cannot be met on a game boundary, so
    # one game overshoots. The carry-over must never exceed a single game, which is
    # what keeps the resume gap small.
    path = tmp_path / "long.pgn"
    path.write_text("".join(_long_game("1-0", 4) for _ in range(4)))
    cluster = _bare_cluster([DataLoader(str(path), training_mode=True)], monkeypatch)

    X, _, win = cluster.get_data(3)
    assert len(X) == len(win) == 3
    assert len(cluster._buf[2]) == 1          # 4 read, 3 emitted

    # The buffered position is served first rather than re-read or dropped.
    _, _, win = cluster.get_data(3)
    assert len(win) == 3
    assert len(cluster._buf[2]) == 2          # 1 carried + 4 read - 3 emitted

    cluster.loaders[0].fp.close()


def test_cluster_carry_over_does_not_accumulate(tmp_path, monkeypatch):
    """
    Each refill must ask only for the shortfall, not for the whole batch again.

    Requesting the full n_positions while the buffer is already partly full would
    make the carry-over climb by roughly the overshoot on every call. That is the
    unbounded-buffer behaviour this design exists to avoid, and it also widens the
    resume gap, since buffered positions sit past the checkpointed byte offset.
    """
    # 2-ply games against a 5-position request: 3 games (6 positions) cover the
    # first call, so the shortfall differs from n_positions from the second call on.
    path = tmp_path / "two_ply.pgn"
    path.write_text("".join(_long_game("1-0", 2) for _ in range(60)))
    cluster = _bare_cluster([DataLoader(str(path), training_mode=True)], monkeypatch)

    carries = []
    for _ in range(8):
        _, _, win = cluster.get_data(5)
        assert len(win) == 5
        carries.append(len(cluster._buf[2]))

    # The provable bound is one game's length minus 1, i.e. 1 here. A refill that
    # ignored the buffer climbs like [1, 2, 3, 4, ...]; an off-by-one in the
    # shortfall oscillates [1, 2, 1, 2] and would slip under a looser bound.
    assert max(carries) <= 1, f"carry-over is accumulating: {carries}"

    cluster.loaders[0].fp.close()


def test_cluster_raises_when_every_file_yields_nothing(tmp_path, monkeypatch):
    """
    The empty-refill guard must fire rather than spin forever on unreadable data.

    Counts refills rather than only asserting that RuntimeError arrives: with two
    empty files every round is another empty refill, so the raise happens
    eventually no matter where the threshold sits, and `pytest.raises` alone would
    pass for a guard that trips arbitrarily late. Asserting the exact refill count
    pins the boundary, which matters because the guard is the only thing bounding
    get_data's loop -- removing it hangs rather than fails.
    """
    monkeypatch.setattr(dataloader_module, "MAX_EMPTY_REFILLS", 2)
    empty_a = _write_pgn(tmp_path / "a.pgn", [])
    empty_b = _write_pgn(tmp_path / "b.pgn", [])
    cluster = _bare_cluster(
        [DataLoader(empty_a, training_mode=True), DataLoader(empty_b, training_mode=True)],
        monkeypatch,
    )

    refills = []
    real_refill = DataLoaderCluster._refill

    def counting_refill(self, n_positions):
        refills.append(n_positions)
        return real_refill(self, n_positions)

    monkeypatch.setattr(DataLoaderCluster, "_refill", counting_refill)

    with pytest.raises(RuntimeError, match="produced no positions"):
        cluster.get_data(1)

    # Fires as the counter reaches MAX_EMPTY_REFILLS, not a refill later.
    assert len(refills) == 2, f"guard tripped after {len(refills)} refills, expected 2"

    for loader in cluster.loaders:
        loader.fp.close()


def test_cluster_keeps_masks_aligned_when_buffering(tmp_path, monkeypatch):
    # training_mode=False adds legal_masks as a fourth buffered list. It must stay
    # the same length as X through an overshoot, or labels and masks would drift
    # apart across batches.
    path = tmp_path / "long.pgn"
    path.write_text("".join(_long_game("1-0", 4) for _ in range(4)))
    cluster = _bare_cluster(
        [DataLoader(str(path), training_mode=False)], monkeypatch, training_mode=False
    )

    X, y, win, legal_masks = cluster.get_data(3)
    assert len(X) == len(y) == len(win) == len(legal_masks) == 3
    assert len(cluster._buf[0]) == len(cluster._buf[3]) == 1   # X and masks carry over together

    # Every emitted label must be legal under its own mask, including after the
    # buffer boundary.
    for _ in range(2):
        X, y, win, legal_masks = cluster.get_data(3)
        assert len(X) == len(legal_masks) == 3
        for target, mask in zip(y, legal_masks):
            from_sq, plane = target[0].item(), target[1].item()
            assert mask[from_sq // 8, from_sq % 8, plane]

    cluster.loaders[0].fp.close()
