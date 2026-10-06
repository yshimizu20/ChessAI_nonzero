"""Tests for the lockstep arena (match.py --lockstep on, play_jobs_lockstep).

Random-init nets on CPU, few simulations. With the identity stub (the batched
evaluator calls the per-board one, bench/batched_mcts/gate_arena_identity.py)
lockstep games must equal the sequential ones move for move, at any number
of games in flight, with tree reuse, and when a search ends without a
request. The CLI refuses what lockstep cannot reproduce, and the results file
does not depend on --lockstep-games or --workers order.
"""

import json
import sys
from collections import Counter

import chess
import pytest
import torch

import match
from chess_engine.inference import policy_value_eval
from chess_engine.model.model import ChessModel
from chess_engine.search import mcts

CPU = torch.device("cpu")
OPTS = dict(sims=8, c_puct=1.5, prior_temp=1.0, dirichlet_eps=0.0, dirichlet_alpha=0.3,
            repetition_draws=True, tree_reuse=False)


def _stub(model, boards, device, prior_temp):
    return [policy_value_eval(model, b, device, prior_temp) for b in boards]


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    d = tmp_path_factory.mktemp("lockstep")
    out = []
    for seed in (1, 2):  # two different nets, so the per-model grouping matters
        torch.manual_seed(seed)
        p = d / f"m{seed}.pth"
        torch.save(ChessModel(verbose=False).state_dict(), p)
        out.append(str(p))
    return out


def _init(paths, reuse_a=False, reuse_b=False, max_plies=24, open_plies=2):
    match._init_worker(paths[0], paths[1], "cpu", max_plies, "mcts", "mcts", 0.0,
                       open_plies, dict(OPTS, tree_reuse=reuse_a),
                       mcts_opts_b=dict(OPTS, tree_reuse=reuse_b), cpu_freeze=True)


@pytest.mark.parametrize("batch_games", [1, 3, 16])
@pytest.mark.parametrize("reuse", [(False, False), (True, False), (True, True)],
                         ids=["off", "a", "both"])
def test_lockstep_equals_sequential(monkeypatch, paths, batch_games, reuse):
    monkeypatch.setattr(match, "policy_value_eval_batch", _stub)
    _init(paths, *reuse)
    jobs = match.build_jobs(6, seed=3)
    want = [match._play_job(j) for j in jobs]
    hist = Counter()
    got = match.play_jobs_lockstep(jobs, batch_games, hist)
    assert got == want
    assert all(len(r) == 6 and r[5][:2] == [m.uci() for m in match.random_opening(
        jobs[i][2], 2)] for i, r in enumerate(got))
    assert max(hist) <= batch_games and sum(b * k for b, k in hist.items()) > 0


def test_lockstep_search_without_request(monkeypatch, paths):
    """A search that finishes without yielding (every simulation at a
    terminal) hands its move straight back to the game: forced here on
    every even ply by running the real search to completion inside."""
    monkeypatch.setattr(match, "policy_value_eval_batch", _stub)
    _init(paths, reuse_a=True)
    jobs = match.build_jobs(4, seed=5)
    want = [match._play_job(j) for j in jobs]
    real = mcts.search_coroutine
    model_of = {}

    def search(board, **kw):
        if len(board.move_stack) % 2 == 0:
            model = model_of[board.turn]
            return mcts.drive(real(board, **kw), mcts._single_evaluator(model, CPU))
        return (yield from real(board, **kw))

    def play(jobs, b):
        out = []
        for job in jobs:  # one job at a time, so the colour -> model map is known
            a_white = job[1]
            model_of[chess.WHITE] = match._CFG["model_a" if a_white else "model_b"]
            model_of[chess.BLACK] = match._CFG["model_b" if a_white else "model_a"]
            out += match.play_jobs_lockstep([job], b)
        return out

    monkeypatch.setattr(match, "search_coroutine", search)
    assert play(jobs, 2) == want


@pytest.mark.parametrize("extra", [
    ["--temperature", "0.5"], ["--dirichlet-eps", "0.25"], ["--value-model-a", "v"],
    ["--engine-b", "policy"], ["--lockstep-games", "0"]])
def test_lockstep_cli_refusals(monkeypatch, extra):
    monkeypatch.setattr(match, "_init_worker", lambda *a: pytest.fail("ran"))
    monkeypatch.setattr(sys, "argv", ["match.py", "--model-a", "x", "--model-b", "y",
                                      "--engine", "mcts", "--lockstep", "on"] + extra)
    with pytest.raises(SystemExit) as e:
        match.main()
    assert e.value.code == 2


def _main(monkeypatch, paths, tmp_path, name, *extra):
    out, summ = tmp_path / f"{name}.json", tmp_path / f"{name}.summary.json"
    monkeypatch.setattr(sys, "argv", [
        "match.py", "--model-a", paths[0], "--model-b", paths[1], "--engine", "mcts",
        "--games", "5", "--sims", "6", "--max-plies", "16", "--seed", "4",
        "--results-json", str(out), "--summary-json", str(summ), *extra])
    match.main()
    return out.read_bytes(), json.loads(summ.read_text())


def test_lockstep_cli_results_independent_of_batch(monkeypatch, paths, tmp_path):
    monkeypatch.setattr(match, "policy_value_eval_batch", _stub)
    seq, s_seq = _main(monkeypatch, paths, tmp_path, "seq")
    for b in ("1", "2", "8"):
        lock, s_lock = _main(monkeypatch, paths, tmp_path, f"lock{b}",
                             "--lockstep", "on", "--lockstep-games", b)
        assert lock == seq
        assert s_lock["args"]["lockstep_games"] == int(b) and s_lock["batch_hist"]
        assert {k: s_lock[k] for k in ("W", "L", "D", "unfinished", "elo")} == \
            {k: s_seq[k] for k in ("W", "L", "D", "unfinished", "elo")}
    assert s_seq["batch_hist"] == {} and s_seq["args"]["cpu_freeze"] == "on"


def test_lockstep_workers_keep_game_order(monkeypatch, paths, tmp_path):
    """Real batched forwards in 2 spawned workers: rounding may change moves,
    but the file lists every game once, in game order, with its colour."""
    data, summary = _main(monkeypatch, paths, tmp_path, "w2", "--lockstep", "on",
                          "--lockstep-games", "2", "--workers", "2")
    rows = json.loads(data)
    jobs = match.build_jobs(5, 4)
    assert [r[:2] for r in rows] == [[j[0], j[1]] for j in jobs]
    assert all(len(r) == 6 and len(r[5]) == r[3] for r in rows)
    assert summary["games"] == 5
