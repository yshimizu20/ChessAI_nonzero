"""The repetition_draws option reaches the search from every caller, and the
old self_play loop adjudicates threefold (tasks/todo_repetition_draws.md §4.4).

Spies replace the search entry point each caller uses, so these pin the
forwarding itself, for both values, without playing real games.
"""

import sys

import chess
import pytest
import torch

import match
import play
from chess_engine import self_play, selfplay_gen
from chess_engine.model.model import ChessModel
from chess_engine.search import mcts

CPU = torch.device("cpu")
SHUFFLE = ("Nf3", "Nf6", "Ng1", "Ng8")


def _shuffle_move(board):
    return board.parse_san(SHUFFLE[len(board.move_stack) % 4])


@pytest.mark.parametrize("rep", [True, False])
def test_select_mcts_move_forwards_the_flag(monkeypatch, rep):
    seen = []
    real = mcts.run_search

    def spy(*a, **kw):
        seen.append(kw["repetition_draws"])
        return real(*a, **kw)

    monkeypatch.setattr(mcts, "run_search", spy)
    torch.manual_seed(0)
    model = ChessModel(verbose=False).eval()
    mcts.select_mcts_move(model, chess.Board(), CPU, num_simulations=4, repetition_draws=rep)
    assert seen == [rep]


def _capture_mcts(monkeypatch, module):
    seen = []

    def spy(model, board, device, **kw):
        seen.append(kw["repetition_draws"])
        return next(iter(board.legal_moves))

    monkeypatch.setattr(module, "select_mcts_move", spy)
    return seen


_OPTS = dict(sims=1, c_puct=1.5, prior_temp=1.0, dirichlet_eps=0.0, dirichlet_alpha=0.3)


@pytest.mark.parametrize("rep", [True, False])
def test_match_select_move_forwards_the_flag(monkeypatch, rep):
    seen = _capture_mcts(monkeypatch, match)
    match.select_move(None, chess.Board(), CPU, "mcts", 0.0, dict(_OPTS, repetition_draws=rep))
    assert seen == [rep]


def test_match_select_move_requires_the_flag(monkeypatch):
    """No silent default: options built without the key fail loudly, so no
    arena can run under an unstated search rule."""
    _capture_mcts(monkeypatch, match)
    with pytest.raises(KeyError, match="repetition_draws"):
        match.select_move(None, chess.Board(), CPU, "mcts", 0.0, dict(_OPTS))


@pytest.mark.parametrize("argv, want", [([], True), (["--repetition-draws", "off"], False)])
def test_arena_ensemble_passes_and_prints_the_flag(monkeypatch, capsys, argv, want):
    import arena_ensemble
    got = {}

    def fake_init(*args):
        got["opts"] = args[-1]

    monkeypatch.setattr(arena_ensemble, "_init_worker", fake_init)
    monkeypatch.setattr(match, "_play_job",
                        lambda job: (job[0], job[1], "1/2-1/2", 8, "THREEFOLD_REPETITION", []))
    monkeypatch.setattr(sys, "argv", ["arena_ensemble.py", "--games", "2",
                                      "--workers", "1"] + argv)
    arena_ensemble.main()
    assert got["opts"]["repetition_draws"] is want
    assert f"repetition_draws={'on' if want else 'off'}" in capsys.readouterr().out


@pytest.mark.parametrize("a_is_white", [True, False])
def test_match_options_follow_the_model_across_colours(monkeypatch, a_is_white):
    opts_a, opts_b = dict(_OPTS, repetition_draws=True), dict(_OPTS, repetition_draws=False)
    monkeypatch.setattr(match, "_CFG", dict(
        device=CPU, model_a="A", model_b="B", value_a=None, value_b=None, max_plies=300,
        engine_a="mcts", engine_b="mcts", temperature=0.0, open_plies=0,
        mcts_opts_a=opts_a, mcts_opts_b=opts_b))
    calls = []

    def fake_select(model, board, device, engine, temperature, opts, value_model=None):
        calls.append((model, opts["repetition_draws"]))
        return _shuffle_move(board)

    monkeypatch.setattr(match, "select_move", fake_select)
    _, _, result, plies, ending, _ = match._play_job((0, a_is_white, 0))
    assert (result, plies, ending) == ("1/2-1/2", 8, "THREEFOLD_REPETITION")
    assert set(calls) == {("A", True), ("B", False)}
    white = calls[0][0]
    assert white == ("A" if a_is_white else "B")


@pytest.mark.parametrize("argv, want", [
    ([], (True, True)),
    (["--repetition-draws", "off"], (False, False)),
    (["--repetition-draws-a", "on", "--repetition-draws-b", "off"], (True, False)),
    (["--repetition-draws", "off", "--repetition-draws-a", "on"], (True, False)),
])
def test_match_cli_builds_per_side_options(monkeypatch, capsys, argv, want):
    got = {}

    def fake_init(*args):
        got["a"], got["b"] = args[8]["repetition_draws"], args[11]["repetition_draws"]

    monkeypatch.setattr(match, "_init_worker", fake_init)
    monkeypatch.setattr(match, "_play_job",
                        lambda job: (job[0], job[1], "1/2-1/2", 8, "THREEFOLD_REPETITION", []))
    monkeypatch.setattr(sys, "argv", ["match.py", "--model-a", "x", "--model-b", "y",
                                      "--engine", "mcts", "--games", "2"] + argv)
    match.main()
    assert (got["a"], got["b"]) == want
    assert "endings: THREEFOLD_REPETITION 2" in capsys.readouterr().out


@pytest.mark.parametrize("rep", [True, False])
def test_play_model_player_forwards_the_flag(monkeypatch, rep):
    seen = _capture_mcts(monkeypatch, play)
    opts = dict(_OPTS, generator=None, repetition_draws=rep)
    play.make_model_player(None, CPU, "mcts", 0.0, opts)(chess.Board())
    assert seen == [rep]


@pytest.mark.parametrize("flag, want", [("on", True), ("off", False)])
def test_selfplay_gen_cli_forwards_the_flag(monkeypatch, tmp_path, flag, want):
    torch.manual_seed(0)
    path = tmp_path / "model.pth"
    torch.save(ChessModel(verbose=False).state_dict(), path)
    seen = set()
    real = selfplay_gen.run_search

    def spy(*a, **kw):
        seen.add(kw["repetition_draws"])
        return real(*a, **kw)

    monkeypatch.setattr(selfplay_gen, "run_search", spy)
    argv = ["--model", str(path), "--out-dir", str(tmp_path / "sp"), "--games", "1",
            "--chunk", "1", "--sims", "2", "--workers", "1", "--max-plies", "4",
            "--repetition-draws", flag]
    assert selfplay_gen.main(argv) == 0
    assert seen == {want}


def test_old_self_play_loop_stops_at_threefold(monkeypatch):
    chosen = {}

    def fake_search(model, board, device, **kw):
        chosen["move"] = _shuffle_move(board)

    monkeypatch.setattr(self_play, "run_search", fake_search)
    monkeypatch.setattr(self_play, "root_visit_policy", lambda _root: {chosen["move"]: 1.0})
    torch.manual_seed(0)
    X, P, Z, M = self_play.self_play(ChessModel(verbose=False), CPU, num_games=1,
                                     temp_moves=0, max_plies=512)
    assert len(Z) == 8 and all(float(z) == 0.0 for z in Z)
