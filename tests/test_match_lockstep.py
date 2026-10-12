"""Tests for the lockstep arena (match.py --lockstep on, play_jobs_lockstep).

Random-init nets on CPU, few simulations. With identical evaluator outputs
(both paths call one per-board function) lockstep games must equal the
sequential ones move for move, at any number of games in flight, with each
side's own search options, and when a search ends without a request. The
identity test uses a cheap fake evaluator with peaked priors, so searches go
deep enough for tree reuse to start from kept subtrees: it asserts reused
searches > 0 and equal evaluation counts, since at Dirichlet eps 0 a lockstep
that never reused could still pick the same moves. The CLI and
play_jobs_lockstep refuse what lockstep cannot reproduce, and the results
file does not depend on --lockstep-games or --workers order. --lockstep auto
/ --device auto (resolve_auto): every configuration lockstep cannot play
resolves to today's sequential CPU (real gen_03 vs gen_00 runs: the same
results.json), the supported one to MPS lockstep, explicit flags win.
"""

import json
import os
import sys
import zlib
from collections import Counter

import chess
import pytest
import torch

import match
from chess_engine.inference import policy_value_eval, reshape_priors
from chess_engine.model.model import ChessModel
from chess_engine.search import lockstep, mcts

CPU = torch.device("cpu")
OPTS = dict(sims=8, c_puct=1.5, prior_temp=1.0, dirichlet_eps=0.0, dirichlet_alpha=0.3,
            repetition_draws=True, tree_reuse=False)


def _stub(model, boards, device, prior_temp):
    return [policy_value_eval(model, b, device, prior_temp) for b in boards]


@pytest.fixture
def fake_eval(monkeypatch):
    """Patch both paths with one deterministic per-board evaluator (priors
    halving move by move in a hashed order, the same for both models so each side's tree
    holds the reply it gets; a value hashed per model) and count its calls
    and the searches that start from a kept subtree."""
    count = Counter()

    def evaluate(model, board, device, prior_temp=1.0, prior_reshape=None):
        count["evaluations"] += 1
        tag = "a" if model is match._CFG["model_a"] else "b"
        fen = board.fen()
        moves = sorted(board.legal_moves, key=lambda m: zlib.crc32(f"{fen}{m}".encode()))
        weights = [0.5 ** i for i in range(len(moves))]
        priors = {m: w / sum(weights) for m, w in zip(moves, weights)}
        return priors, (zlib.crc32(f"{tag}{fen}".encode()) % 2001 - 1000) / 2000

    real_reuse = match._reuse_root

    def reuse_root(tree, board):
        root = real_reuse(tree, board)
        count["reused"] += root is not None
        return root

    monkeypatch.setattr(mcts, "policy_value_eval", evaluate)
    monkeypatch.setattr(match, "policy_value_eval_batch",
                        lambda model, boards, device, prior_temp:
                        [evaluate(model, b, device, prior_temp) for b in boards])
    monkeypatch.setattr(match, "_reuse_root", reuse_root)
    return count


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


def _init(paths, reuse_a=False, reuse_b=False, max_plies=24, open_plies=2, sims=8, **side_b):
    match._init_worker(paths[0], paths[1], "cpu", max_plies, "mcts", "mcts", 0.0,
                       open_plies, {**OPTS, "tree_reuse": reuse_a, "sims": sims},
                       mcts_opts_b={**OPTS, "tree_reuse": reuse_b, "sims": sims, **side_b},
                       cpu_freeze=True)


SPLIT = dict(c_puct=4.0, repetition_draws=False)  # B's own options


@pytest.mark.parametrize("batch_games", [1, 3, 16])
@pytest.mark.parametrize("reuse", [(False, False), (True, False), (True, True)],
                         ids=["off", "a", "both"])
def test_lockstep_equals_sequential(paths, fake_eval, batch_games, reuse):
    # options must follow the model across the colour swap
    _init(paths, *reuse, max_plies=40, sims=24, **SPLIT)
    jobs = match.build_jobs(6, seed=3)
    want = [match._play_job(j) for j in jobs]
    seq = Counter(fake_eval)
    fake_eval.clear()
    hist = Counter()
    got = match.play_jobs_lockstep(jobs, batch_games, hist)
    assert got == want
    assert all(len(r) == 6 and r[5][:2] == [m.uci() for m in match.random_opening(
        jobs[i][2], 2)] for i, r in enumerate(got))
    assert max(hist) <= batch_games
    assert sum(b * k for b, k in hist.items()) == fake_eval["evaluations"] == seq["evaluations"]
    assert fake_eval["reused"] == seq["reused"]
    assert (seq["reused"] > 0) == any(reuse)


def test_lockstep_split_options_are_visible(paths, fake_eval):
    """The test above can see crossed options: B's own options change the
    games, and a lockstep that gave each side the other's options would
    play the swapped games, which differ from the right ones."""
    _init(paths, max_plies=40, sims=24)
    jobs = match.build_jobs(6, seed=3)
    same = [match._play_job(j) for j in jobs]
    _init(paths, max_plies=40, sims=24, **SPLIT)
    right = [match._play_job(j) for j in jobs]
    assert right != same
    match._CFG["mcts_opts_a"], match._CFG["mcts_opts_b"] = \
        match._CFG["mcts_opts_b"], match._CFG["mcts_opts_a"]
    assert [match._play_job(j) for j in jobs] != right


@pytest.mark.parametrize("cfg", [dict(engine_b="policy"), dict(value_a="v"),
                                 dict(temperature=0.5)])
def test_play_jobs_lockstep_refusals(paths, cfg):
    _init(paths)
    match._CFG.update(cfg)
    with pytest.raises(ValueError):
        match.play_jobs_lockstep(match.build_jobs(2, 0), 2)


def test_play_jobs_lockstep_refuses_no_games_in_flight(paths):
    _init(paths)
    with pytest.raises(ValueError):
        match.play_jobs_lockstep(match.build_jobs(2, 0), 0)


def test_play_jobs_lockstep_refuses_dirichlet(paths):
    _init(paths)
    match._CFG["mcts_opts_b"] = dict(match._CFG["mcts_opts_b"], dirichlet_eps=0.25)
    with pytest.raises(ValueError):
        match.play_jobs_lockstep(match.build_jobs(2, 0), 2)


def test_lockstep_search_without_request(monkeypatch, paths):
    """A search that finishes without yielding (every simulation at a
    terminal) hands its move straight back to the game: forced here on
    every even ply by running the real search to completion inside."""
    monkeypatch.setattr(match, "policy_value_eval_batch", _stub)
    _init(paths, reuse_a=True)
    jobs = match.build_jobs(4, seed=5)
    want = [match._play_job(j) for j in jobs]
    real = mcts.search_coroutine
    model_of, forced = {}, []

    def search(board, **kw):
        if len(board.move_stack) % 2 == 0:
            forced.append(1)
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

    monkeypatch.setattr(lockstep, "search_coroutine", search)
    assert play(jobs, 2) == want
    assert forced  # the no-request path ran


@pytest.mark.parametrize("extra", [
    ["--temperature", "0.5"], ["--dirichlet-eps", "0.25"], ["--value-model-a", "v"],
    ["--engine-b", "policy"], ["--lockstep-games", "0"], ["--workers", "0"],
    ["--prior-boost-a", "0.016"], ["--prior-boost-b", "-0.016"]])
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


@pytest.mark.parametrize("extra", [
    ["--prior-boost-a", "0.016"],  # the default engine is policy
    ["--engine", "mcts", "--engine-b", "value", "--prior-boost-b", "0.016"],
    ["--engine", "mcts", "--prior-boost-a", "nan"],
    ["--engine", "mcts", "--prior-boost-b", "inf"]])
def test_prior_boost_cli_refusals(monkeypatch, extra):
    monkeypatch.setattr(match, "_init_worker", lambda *a: pytest.fail("ran"))
    monkeypatch.setattr(sys, "argv", ["match.py", "--model-a", "x", "--model-b", "y"] + extra)
    with pytest.raises(SystemExit) as e:
        match.main()
    assert e.value.code == 2


@pytest.mark.parametrize("side", ["a", "b"])
def test_lockstep_refuses_prior_reshape(paths, side):
    """play_jobs_lockstep itself refuses it: its batched driver never applies it."""
    _init(paths, reuse_a=True)
    match._CFG[f"mcts_opts_{side}"] = {**match._CFG[f"mcts_opts_{side}"], "prior_reshape": 0.016}
    with pytest.raises(ValueError, match="prior_reshape"):
        match.play_jobs_lockstep(match.build_jobs(2, seed=1), 2)


@pytest.mark.parametrize("reuse", ["on", "off"])
def test_prior_boost_reaches_each_sides_evaluator(monkeypatch, paths, tmp_path, capsys, reuse):
    """Each side's --prior-boost reaches every evaluation of that side's
    searches and none of the other's, on the tree-reuse path (run_search,
    kept subtrees asserted) and the fresh one (select_mcts_move)."""
    seen = {"a": set(), "b": set()}
    kept = Counter()

    def evaluate(model, board, device, prior_temp=1.0, prior_reshape=None):
        # peaked priors (as fake_eval), so searches keep subtrees for reuse
        seen["a" if model is match._CFG["model_a"] else "b"].add(prior_reshape)
        fen = board.fen()
        moves = sorted(board.legal_moves, key=lambda m: zlib.crc32(f"{fen}{m}".encode()))
        weights = [0.5 ** i for i in range(len(moves))]
        priors = {m: w / sum(weights) for m, w in zip(moves, weights)}
        return reshape_priors(priors, prior_reshape), 0.0

    real_reuse = match._reuse_root

    def reuse_root(tree, board):
        root = real_reuse(tree, board)
        kept["reused"] += root is not None
        return root

    monkeypatch.setattr(mcts, "policy_value_eval", evaluate)
    monkeypatch.setattr(match, "_reuse_root", reuse_root)
    _, summary = _main(monkeypatch, paths, tmp_path, f"boost_{reuse}", "--sims", "24",
                       "--prior-boost-a", "0.016", "--prior-boost-b", "-0.008",
                       "--tree-reuse", reuse)
    assert seen == {"a": {0.016}, "b": {-0.008}}
    assert (kept["reused"] > 0) == (reuse == "on")
    assert summary["args"]["prior_boost_a"] == 0.016 and summary["args"]["prior_boost_b"] == -0.008
    head = capsys.readouterr().out.splitlines()
    assert "prior_boost=+0.016" in head[0] and "prior_boost=-0.008" in head[1]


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
    assert s_seq["batch_hist"] == {} and s_seq["args"]["cpu_freeze"] == "on"  # the default since §12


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


# --lockstep auto / --device auto (match.resolve_auto) -------------------------

AUTO = ["--engine", "mcts", "--lockstep", "auto", "--device", "auto"]
SEQ_CPU = (False, "cpu", match.LOCKSTEP_GAMES, "off")  # today's defaults
MPS_LOCKSTEP = (True, "mps", match.AUTO_LOCKSTEP_GAMES, match.AUTO_MPS_FREEZE)


def _resolve(argv, mps=True):
    args = match.build_parser().parse_args(["--model-a", "x", "--model-b", "y"] + argv)
    return match.resolve_auto(args, args.engine_a or args.engine,
                              args.engine_b or args.engine, mps)


@pytest.mark.parametrize("argv, mps", [
    (AUTO + ["--value-model-a", "v"], True), (AUTO + ["--value-model-b", "v"], True),
    (AUTO + ["--prior-boost-a", "0.1"], True), (AUTO + ["--prior-boost-b", "-0.1"], True),
    (AUTO + ["--engine", "policy"], True), (AUTO + ["--engine", "value"], True),
    (AUTO + ["--engine", "topk-value"], True), (AUTO + ["--engine-b", "policy"], True),
    (AUTO + ["--temperature", "0.5"], True), (AUTO + ["--dirichlet-eps", "0.25"], True),
    (AUTO + ["--temperature", "-1"], True), (AUTO + ["--temperature", "nan"], True),
    (AUTO + ["--dirichlet-eps", "-0.1"], True), (AUTO + ["--dirichlet-eps", "nan"], True),
    (AUTO, False)],
    ids=["value-a", "value-b", "boost-a", "boost-b", "policy", "value", "topk-value",
         "policy-b", "temperature", "dirichlet", "temperature-neg", "temperature-nan",
         "dirichlet-neg", "dirichlet-nan", "no-mps"])
def test_auto_unsupported_is_sequential_cpu(argv, mps):
    assert _resolve(argv, mps) == SEQ_CPU


@pytest.mark.parametrize("argv, mps, want", [
    (AUTO, True, MPS_LOCKSTEP),
    # explicit flags win
    (AUTO + ["--lockstep-games", "8"], True, (True, "mps", 8, match.AUTO_MPS_FREEZE)),
    (AUTO + ["--mps-freeze", "on_cl"], True, (True, "mps", 64, "on_cl")),
    (["--engine", "mcts", "--lockstep", "auto", "--device", "mps"], True, MPS_LOCKSTEP),
    (["--engine", "mcts", "--lockstep", "auto", "--device", "mps"], False, MPS_LOCKSTEP),
    (["--engine", "mcts", "--lockstep", "auto", "--device", "mps", "--temperature", "0.5"],
     True, (False, "mps", 16, "off")),  # sequential MPS
    (["--engine", "mcts", "--lockstep", "auto", "--device", "cpu"], True, SEQ_CPU),
    (["--engine", "mcts", "--lockstep", "auto", "--device", "cuda"], True,
     (False, "cuda", 16, "off")),
    (["--engine", "mcts", "--lockstep", "off", "--device", "auto"], True, SEQ_CPU),
    (["--engine", "mcts", "--lockstep", "on", "--device", "auto"], True, (True, "mps", 16, "off")),
    (["--engine", "mcts", "--lockstep", "on", "--device", "auto"], False, (True, "cpu", 16, "off")),
    (["--engine", "mcts", "--lockstep", "on", "--mps-freeze", "on"], True, (True, "cpu", 16, "on")),
    # today's defaults and today's explicit lockstep
    (["--engine", "mcts"], True, SEQ_CPU),
    (["--engine", "mcts", "--lockstep", "on", "--device", "mps"], True, (True, "mps", 16, "off"))])
def test_auto_supported_and_explicit(argv, mps, want):
    assert _resolve(argv, mps) == want


def test_lockstep_refusal_is_every_unsupported_reason():
    for extra in (["--value-model-a", "v"], ["--prior-boost-b", "0.1"], ["--engine", "policy"],
                  ["--temperature", "0.5"], ["--dirichlet-eps", "0.25"]):
        args = match.build_parser().parse_args(["--model-a", "x", "--model-b", "y"] + AUTO + extra)
        assert match.lockstep_refusal(args, args.engine_a or args.engine,
                                      args.engine_b or args.engine).startswith("--lockstep on ")


@pytest.mark.parametrize("extra", [
    ["--mps-freeze", "on", "--value-model-a", "v", "--device", "mps"],
    ["--mps-freeze", "on_cl", "--value-model-b", "v"],
    AUTO[2:] + ["--mps-freeze", "on", "--value-model-a", "v"],
    ["--lockstep", "on", "--device", "auto", "--value-model-a", "v"],  # explicit on: error
    AUTO[2:] + ["--lockstep-games", "0"]])
def test_auto_cli_refusals(monkeypatch, extra):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(match, "_init_worker", lambda *a: pytest.fail("ran"))
    monkeypatch.setattr(sys, "argv", ["match.py", "--model-a", "x", "--model-b", "y",
                                      "--engine", "mcts"] + extra)
    with pytest.raises(SystemExit) as e:
        match.main()
    assert e.value.code == 2


def _fake_run(monkeypatch, tmp_path, argv, mps):
    """main with stub workers: -> (init args, summary, header line)."""
    got = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(match, "_init_worker", lambda *a: got.append(a))
    row = lambda j: (j[0], j[1], "1/2-1/2", 8, "THREEFOLD_REPETITION", [])  # noqa: E731
    monkeypatch.setattr(match, "_play_job", row)
    monkeypatch.setattr(match, "_play_lockstep_chunk",
                        lambda task: ([row(j) for j in task[0]], Counter({len(task[0]): 1})))
    summ = tmp_path / "s.json"
    monkeypatch.setattr(sys, "argv", ["match.py", "--model-a", "x", "--model-b", "y",
                                      "--games", "2", "--summary-json", str(summ)] + argv)
    match.main()
    return got, json.loads(summ.read_text())


def test_auto_main_records_resolved_and_cli_args(monkeypatch, tmp_path, capsys):
    got, s = _fake_run(monkeypatch, tmp_path, AUTO, mps=True)
    assert len(got) == 1 and got[0][2] == "mps" and got[0][13] == match.AUTO_MPS_FREEZE
    assert {k: s["args"][k] for k in ("lockstep", "device", "lockstep_games", "mps_freeze")} == \
        {"lockstep": "on", "device": "mps", "lockstep_games": 64,
         "mps_freeze": match.AUTO_MPS_FREEZE}
    assert {k: s["args_cli"][k] for k in ("lockstep", "device", "lockstep_games", "mps_freeze")} == \
        {"lockstep": "auto", "device": "auto", "lockstep_games": None, "mps_freeze": None}
    assert s["batch_hist"] == {"2": 1}  # the stub: one forward per chunk
    head = capsys.readouterr().out.splitlines()[2]
    assert head == (f"2 games | device=mps (auto) | mps_freeze={match.AUTO_MPS_FREEZE} | "
                    "workers=1 | lockstep=on (auto) | lockstep_games=64 | "
                    "repetition_draws=on | tree_reuse=on")


def test_default_main_args_are_todays(monkeypatch, tmp_path, capsys):
    got, s = _fake_run(monkeypatch, tmp_path, ["--engine", "mcts"], mps=True)
    assert got[0][2] == "cpu" and got[0][12] is True and got[0][13] == "off"
    assert s["args"] == {**s["args_cli"], "lockstep_games": 16, "mps_freeze": "off"}
    assert s["args"]["lockstep"] == "off" and s["args"]["device"] == "cpu"
    head = capsys.readouterr().out.splitlines()[2]
    assert head == ("2 games | device=cpu | cpu_freeze=on | workers=1 | "
                    "repetition_draws=on | tree_reuse=on")


G3 = "runs/default/expert_iter/gen_03/model.pth"
G0 = "runs/default/expert_iter/gen_00/model.pth"


@pytest.mark.skipif(not (os.path.exists(G3) and os.path.exists(G0)), reason="needs gen_03, gen_00")
@pytest.mark.parametrize("extra", [["--value-model-a", G0], ["--prior-boost-a", "0.1"],
                                   ["--engine", "policy"], ["--engine", "value"],
                                   ["--temperature", "0.5"]],
                         ids=["value-model-a", "prior-boost-a", "policy", "value", "temperature"])
def test_auto_keeps_todays_results(monkeypatch, tmp_path, extra):
    """Real 4-game gen_03 vs gen_00 runs: every configuration today's callers
    use resolves to sequential frozen CPU under auto, with MPS present or not,
    and writes the results.json of today's defaults byte for byte."""
    n = torch.get_num_threads()
    runs = {}
    try:
        for name, flags in (("today", ["--lockstep", "off", "--device", "cpu"]),
                            ("auto", ["--lockstep", "auto", "--device", "auto"])):
            out, summ = tmp_path / f"{name}.json", tmp_path / f"{name}.summary.json"
            monkeypatch.setattr(sys, "argv", [
                "match.py", "--model-a", G3, "--model-b", G0, "--engine", "mcts",
                "--games", "4", "--sims", "10", *extra, *flags,
                "--results-json", str(out), "--summary-json", str(summ)])
            torch.manual_seed(0)  # --temperature draws from the global RNG
            match.main()
            runs[name] = out.read_bytes(), json.loads(summ.read_text())["args"]
    finally:
        torch.set_num_threads(n)
    paths = ("results_json", "summary_json")
    assert runs["auto"][0] == runs["today"][0]
    assert {k: v for k, v in runs["auto"][1].items() if k not in paths} == \
        {k: v for k, v in runs["today"][1].items() if k not in paths}
    assert len(json.loads(runs["auto"][0])) == 4
