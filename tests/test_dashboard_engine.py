"""dashboard.engine: the recorded game is the game match.py plays, and every
ply record is consistent (tasks/todo_dashboard.md §6). Tiny random nets, CPU,
nothing on disk."""

import builtins
import io
import json
import os

import chess
import pytest
import torch

import match
from chess_engine.model.model import ChessModel
from dashboard import engine

CPU = torch.device("cpu")
SIMS, PLIES, SEED = 20, 12, 7


def _model(seed):
    torch.manual_seed(seed)
    return ChessModel(verbose=False).eval()


@pytest.fixture(scope="module")
def nets():
    return _model(0), _model(1)


def _mcts_opts(tree_reuse):
    return dict(sims=SIMS, c_puct=1.5, prior_temp=1.0, dirichlet_eps=0.0,
                dirichlet_alpha=0.3, repetition_draws=True, tree_reuse=tree_reuse)


def _side(model, eng, tree_reuse):
    return engine.side(model, engine=eng, sims=SIMS, tree_reuse=tree_reuse, model_label="t")


@pytest.mark.parametrize("eng,tree_reuse", [("policy", False), ("mcts", False), ("mcts", True)])
def test_identity_with_match(nets, eng, tree_reuse):
    a, b = nets
    opening = match.random_opening(SEED, 4)
    *_, want = match.play_game_moves(a, b, CPU, opening, PLIES, eng, eng, 0.0,
                                     _mcts_opts(tree_reuse))
    rec = engine.play_recorded_game(_side(a, eng, tree_reuse), _side(b, eng, tree_reuse),
                                    CPU, opening, PLIES, seed=SEED)
    assert [p["uci"] for p in rec["plies"]] == want
    assert [p["source"] for p in rec["plies"][:4]] == ["opening"] * 4
    assert rec["ending"] == "UNFINISHED" and rec["result"] == "*"
    assert len(rec["plies"]) == PLIES


def test_ply_records_consistent(nets):
    a, b = nets
    rec = engine.play_recorded_game(_side(a, "mcts", True), _side(b, "policy", False),
                                    CPU, [], 8, seed=SEED)
    prev = chess.Board().fen()
    for k, p in enumerate(rec["plies"]):
        assert p["ply"] == k and p["source"] == "engine"
        assert p["fen_before"] == prev
        board = chess.Board(p["fen_before"])
        board.push_uci(p["uci"])
        assert p["fen_after"] == board.fen()
        assert p["check"] == board.is_check()
        prev = p["fen_after"]
        assert abs(sum(c["pi"] for c in p["cands"]) - 1.0) < 1e-6
        assert p["cands"] == sorted(p["cands"], key=lambda c: (-c["pi"], c["uci"]))
        assert not p["sampled"] and p["uci"] == p["cands"][0]["uci"]  # T=0: argmax
        assert {c["uci"] for c in p["cands"]} == {m.uci() for m in chess.Board(p["fen_before"]).legal_moves}
        for c in p["cands"]:
            assert chess.Board(p["fen_before"]).parse_san(c["san"]).uci() == c["uci"]
        assert p["root_value_model"] == "t" and -1.0 <= p["root_value"] <= 1.0
        sign = 1.0 if p["side"] == "w" else -1.0
        assert p["root_value_white"] == pytest.approx(sign * p["root_value"])
        if p["side"] == "w":  # the mcts side
            assert p["sims"] == SIMS and p["played_q"] is not None
            assert sum(c["n"] for c in p["cands"]) == SIMS
        else:
            assert p["sims"] is None and p["played_q"] is None
    json.dumps(rec)


def test_on_ply_and_stop(nets):
    a, _ = nets
    seen = []

    def on_ply(p):
        assert p["fen_after"] is not None
        seen.append(p["ply"])

    rec = engine.play_recorded_game(_side(a, "policy", False), _side(a, "policy", False), CPU,
                                    [], 50, seed=SEED, on_ply=on_ply,
                                    should_stop=lambda: len(seen) >= 3)
    assert rec["ending"] == "STOPPED" and rec["result"] == "*"
    assert seen == [0, 1, 2] and len(rec["plies"]) == 3


def test_opening_that_ends_the_game(nets):
    a, _ = nets
    fools_mate = [chess.Move.from_uci(u) for u in ("f2f3", "e7e5", "g2g4", "d8h4")]
    rec = engine.play_recorded_game(_side(a, "mcts", True), _side(a, "mcts", True), CPU,
                                    fools_mate, 50, seed=SEED)
    assert rec["result"] == "0-1" and rec["ending"] == "CHECKMATE"
    assert [p["source"] for p in rec["plies"]] == ["opening"] * 4
    assert rec["plies"][-1]["check"] and rec["plies"][-1]["san"] == "Qh4#"


_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def _no_writes(monkeypatch):
    """Make every file write raise: open()/io.open() in a writing mode,
    os.open() with a writing flag, torch.save. Reads stay allowed."""
    real_open, real_os_open = builtins.open, os.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if any(c in mode for c in "wax+"):
            raise AssertionError(f"write attempted: open({file!r}, {mode!r})")
        return real_open(file, mode, *args, **kwargs)

    def guarded_os_open(path, flags, *args, **kwargs):
        if flags & _WRITE_FLAGS:
            raise AssertionError(f"write attempted: os.open({path!r}, {flags:#x})")
        return real_os_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(os, "open", guarded_os_open)
    monkeypatch.setattr(torch, "save", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("write attempted: torch.save")))


def test_nothing_written(nets, tmp_path, monkeypatch):
    """Neither loading a checkpoint the server's way nor playing a game
    writes anything: every write primitive is trapped for the whole path."""
    from play import load_model
    a, _ = nets
    path = tmp_path / "net.pth"
    torch.save(a.state_dict(), path)  # the one write, before the guard
    _no_writes(monkeypatch)
    with pytest.raises(AssertionError, match="write attempted"):  # the guard works
        open(tmp_path / "x", "w")
    frozen = load_model(str(path), CPU, inference=True)
    rec = engine.play_recorded_game(_side(frozen, "mcts", True), _side(a, "policy", False),
                                    CPU, match.random_opening(SEED, 2), 6, seed=SEED)
    assert len(rec["plies"]) == 6
    json.dumps(rec)
