"""Tests for the frozen MPS net (play.freeze_for_device, load_model(mps_freeze=...),
selfplay_gen.py and match.py --mps-freeze).

freeze_for_device on CPU with channels_last is freeze_for_cpu, output for
output. On MPS (skipped without it) both layouts trace, freeze and agree with
the eager MPS net to 1e-4 at batch 1 and 64, and the nets are frozen only when
asked for on an MPS device: CPU ignores mps_freeze, and match's value nets stay
eager. Speed is measured by the overnight queue, not here.
"""

import copy
import json
import random

import chess
import pytest
import torch

import match
import play
from chess_engine import selfplay_gen
from chess_engine.inference import policy_value_eval_batch
from chess_engine.model.model import ChessModel, PolicyModel, policy_state_dict
from chess_engine.utils.state import createStateObj

CPU = torch.device("cpu")
TOL = 1e-4  # tasks/todo_overnight_speed.md §5, item 1 G1
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
KQK = "7k/8/6K1/8/8/8/8/Q7 w - - 0 1"  # random-net self-play ends in a few dozen plies
OPTS = {"sims": 4, "c_puct": 1.5, "prior_temp": 1.0, "dirichlet_eps": 0.0,
        "dirichlet_alpha": 0.3, "repetition_draws": True, "tree_reuse": False}


@pytest.fixture(scope="module")
def chess_model():
    torch.manual_seed(0)
    m = ChessModel(verbose=False)
    for mod in m.modules():  # non-trivial BatchNorm stats, so folding them is exercised
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
    return m.eval()


@pytest.fixture(scope="module")
def model_path(tmp_path_factory, chess_model):
    path = tmp_path_factory.mktemp("mps_freeze") / "m.pth"
    torch.save(chess_model.state_dict(), path)
    return str(path)


@pytest.fixture
def threads():
    """_worker_init / _init_worker set one thread; give the count back."""
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)
    selfplay_gen._W.clear()


def _states(n, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        board = chess.Board()
        for _ in range(rng.randrange(40)):
            board.push(rng.choice(list(board.legal_moves)))
        out.append(createStateObj(board))
    return torch.stack(out)


# 1. freeze_for_device on CPU --------------------------------------------------

def _freeze_for_cpu_3ce862f(model):
    """freeze_for_cpu's body before freeze_for_device (git show 3ce862f:play.py)."""
    net = copy.deepcopy(model).to(memory_format=torch.channels_last)
    net = play._ChannelsLastInput(net).eval()
    example = createStateObj(chess.Board()).unsqueeze(0)
    with torch.no_grad():
        return torch.jit.freeze(torch.jit.trace(net, example))


@pytest.mark.parametrize("batch", [1, 5])
def test_freeze_for_cpu_is_the_old_freeze_for_cpu(chess_model, batch):
    frozen = play.freeze_for_cpu(chess_model)
    assert "memory_format" in frozen.code  # the channels_last input conversion is traced in
    x = _states(batch)
    with torch.no_grad():
        want = _freeze_for_cpu_3ce862f(chess_model)(x)
        got = frozen(x)
    assert len(got) == len(want) == 2
    assert all(torch.equal(g, w) for g, w in zip(got, want))


def test_cpu_contiguous_matches_eager(chess_model):
    frozen = play.freeze_for_device(chess_model, "cpu", channels_last=False)
    assert isinstance(frozen, torch.jit.ScriptModule)
    x = _states(5)
    with torch.no_grad():
        (p, v), (pf, vf) = chess_model(x), frozen(x)
    assert float((p - pf).abs().max()) <= TOL and float((v - vf).abs().max()) <= TOL


def test_load_model_cpu_ignores_mps_freeze(model_path, chess_model):
    for flag in play.MPS_FREEZE:
        assert type(play.load_model(model_path, CPU, mps_freeze=flag)) is ChessModel
        frozen = play.load_model(model_path, CPU, inference=True, mps_freeze=flag)
        x = _states(3)
        with torch.no_grad():
            assert all(torch.equal(g, w) for g, w in
                       zip(frozen(x), play.freeze_for_cpu(chess_model)(x)))
    with pytest.raises(ValueError, match="mps_freeze"):
        play.load_model(model_path, CPU, mps_freeze="yes")


def test_selfplay_worker_cpu_ignores_mps_freeze(model_path, threads):
    for cpu_freeze, kind in ((False, ChessModel), (True, torch.jit.ScriptModule)):
        selfplay_gen._worker_init(model_path, "cpu", cpu_freeze, "on_cl")
        assert isinstance(selfplay_gen._W["model"], kind)


def _sp_argv(model_path, out_dir, **kw):
    opts = dict(games=4, chunk=2, sims=2, workers=1, seed=0, start_fen=KQK)
    opts.update(kw)
    argv = ["--model", model_path, "--out-dir", str(out_dir)]
    for key, value in opts.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return argv


def test_selfplay_mps_freeze_is_locked_in_meta(model_path, tmp_path, monkeypatch, threads):
    got, real_init = [], selfplay_gen._worker_init
    monkeypatch.setattr(selfplay_gen, "_worker_init",
                        lambda *a: (got.append(a[3]), real_init(*a)))
    out = tmp_path / "sp"
    assert selfplay_gen.main(_sp_argv(model_path, out, mps_freeze="on")) == 0
    assert got == ["on"]
    assert json.loads((out / "meta.json").read_text())["args"]["mps_freeze"] == "on"
    assert selfplay_gen.main(_sp_argv(model_path, out, mps_freeze="off")) == 1
    default = tmp_path / "sp_default"
    assert selfplay_gen.main(_sp_argv(model_path, default)) == 0
    assert json.loads((default / "meta.json").read_text())["args"]["mps_freeze"] == "off"


# 2. MPS ----------------------------------------------------------------------

@needs_mps
@pytest.mark.parametrize("channels_last", [False, True], ids=["on", "on_cl"])
@pytest.mark.parametrize("batch", [1, 64])
def test_mps_frozen_matches_eager(chess_model, channels_last, batch):
    mps = torch.device("mps")
    eager = copy.deepcopy(chess_model).to(mps)
    frozen = play.freeze_for_device(eager, mps, channels_last)
    xs = _states(128, seed=1).to(mps)
    with torch.no_grad():
        for i in range(0, len(xs), batch):
            x = xs[i:i + batch]
            out = frozen(x)
            assert isinstance(out, tuple) and len(out) == 2
            (p, v), (pf, vf) = eager(x), out
            assert pf.device.type == "mps" and pf.shape == p.shape and vf.shape == v.shape
            assert float((p - pf).abs().max()) <= TOL
            assert float((v - vf).abs().max()) <= TOL


@needs_mps
def test_mps_frozen_policy_model_returns_logits_only(chess_model):
    mps = torch.device("mps")
    pm = PolicyModel()
    pm.load_state_dict(policy_state_dict(chess_model.state_dict()))
    pm = pm.to(mps).eval()
    x = _states(3).to(mps)
    with torch.no_grad():
        out = play.freeze_for_device(pm, mps, channels_last=False)(x)
        assert isinstance(out, torch.Tensor)
        assert float((out - pm(x)).abs().max()) <= TOL


@needs_mps
@pytest.mark.parametrize("flag", play.MPS_FREEZE)
def test_load_model_mps_freeze(model_path, flag):
    want = ChessModel if flag == "off" else torch.jit.ScriptModule
    for device in (torch.device("mps"), "mps"):
        for inference in (False, True):  # inference is a CPU-only switch
            assert isinstance(play.load_model(model_path, device, inference, flag), want)
    frozen = play.load_model(model_path, "mps", mps_freeze=flag)
    eager = play.load_model(model_path, "mps")
    boards = [chess.Board(), chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")]
    for (pr, v), (pr_e, v_e) in zip(policy_value_eval_batch(frozen, boards, "mps"),
                                    policy_value_eval_batch(eager, boards, "mps")):
        assert list(pr) == list(pr_e) and abs(v - v_e) <= TOL
        assert max(abs(pr[m] - pr_e[m]) for m in pr) <= TOL


@needs_mps
@pytest.mark.parametrize("flag", play.MPS_FREEZE)
def test_selfplay_worker_mps_freeze(model_path, threads, flag):
    selfplay_gen._worker_init(model_path, "mps", True, flag)  # cpu_freeze: MPS ignores it
    want = ChessModel if flag == "off" else torch.jit.ScriptModule
    assert isinstance(selfplay_gen._W["model"], want)


@needs_mps
def test_selfplay_mps_lockstep_runs_frozen(model_path, tmp_path, capsys, threads):
    out = tmp_path / "sp"
    argv = _sp_argv(model_path, out, device="mps", lockstep="on", lockstep_games=2,
                    mps_freeze="on_cl")
    assert selfplay_gen.main(argv) == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["args"]["mps_freeze"] == "on_cl" and meta["games_kept"] + meta["capped"] == 4
    assert meta["batch_hist"]
    assert "mps_freeze on_cl" in capsys.readouterr().out


@needs_mps
def test_match_worker_freezes_only_the_two_nets_on_mps(model_path, threads):
    match._init_worker(model_path, model_path, "mps", 4, "mcts", "mcts", 0.0, 2, OPTS,
                       value_path_a=model_path, value_path_b=model_path,
                       cpu_freeze=True, mps_freeze="on")
    for key in ("model_a", "model_b"):
        assert isinstance(match._CFG[key], torch.jit.ScriptModule)
    for key in ("value_a", "value_b"):
        assert type(match._CFG[key]) is ChessModel
    assert match._play_job((0, True, 0))[3] <= 4


@needs_mps
@pytest.mark.parametrize("flag", ["on", "on_cl"])
def test_match_mps_lockstep_runs_frozen(monkeypatch, model_path, tmp_path, threads, flag):
    out, summ = tmp_path / "r.json", tmp_path / "s.json"
    monkeypatch.setattr("sys.argv", [
        "match.py", "--model-a", model_path, "--model-b", model_path, "--engine", "mcts",
        "--games", "4", "--sims", "4", "--max-plies", "12", "--lockstep", "auto",
        "--device", "auto", "--mps-freeze", flag, "--lockstep-games", "2",
        "--results-json", str(out), "--summary-json", str(summ)])
    match.main()
    assert isinstance(match._CFG["model_a"], torch.jit.ScriptModule)
    rows, summary = json.loads(out.read_text()), json.loads(summ.read_text())
    assert [r[:2] for r in rows] == [[j[0], j[1]] for j in match.build_jobs(4, 0)]
    assert {k: summary["args"][k] for k in ("lockstep", "device", "lockstep_games", "mps_freeze")} \
        == {"lockstep": "on", "device": "mps", "lockstep_games": 2, "mps_freeze": flag}
    assert summary["batch_hist"]
