"""Tests for the frozen CPU inference net (play.freeze_for_cpu,
play.load_model(inference=True), match.py --cpu-freeze).

Random-init nets on CPU: the frozen net agrees with eager to rounding at any
batch size, keeps the output structure the inference helpers dispatch on,
leaves the source model alone, and is only returned when asked for on a CPU
device. Speed is gated by bench/batched_mcts/gate_freeze.py, not here.
"""

import random

import chess
import pytest
import torch

import match
import play
from chess_engine.inference import policy_value_eval
from chess_engine.model.model import ChessModel, PolicyModel, policy_state_dict
from chess_engine.utils.state import createStateObj

CPU = torch.device("cpu")
TOL = 1e-4  # the gate's bound (gate_freeze.py MAX_ABS_DIFF)


@pytest.fixture(scope="module")
def chess_model():
    torch.manual_seed(0)
    m = ChessModel(verbose=False)
    for mod in m.modules():  # non-trivial BatchNorm stats, so folding them is exercised
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
    return m.eval()


def _states(n, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        board = chess.Board()
        for _ in range(rng.randrange(40)):
            board.push(rng.choice(list(board.legal_moves)))
        out.append(createStateObj(board))
    return torch.stack(out)


@pytest.mark.parametrize("batch", [1, 5])
def test_frozen_matches_eager(chess_model, batch):
    frozen = play.freeze_for_cpu(chess_model)
    x = _states(batch)
    with torch.no_grad():
        p, v = chess_model(x)
        out = frozen(x)
    assert isinstance(out, tuple) and len(out) == 2  # inference.py dispatches on tuple
    pf, vf = out
    assert pf.shape == p.shape and vf.shape == v.shape
    assert float((p - pf).abs().max()) <= TOL
    assert float((v - vf).abs().max()) <= TOL
    with torch.no_grad():
        assert torch.equal(frozen(x)[0], pf)  # deterministic


def test_frozen_policy_model_returns_logits_only(chess_model):
    pm = PolicyModel()
    pm.load_state_dict(policy_state_dict(chess_model.state_dict()))
    pm.eval()
    x = _states(3)
    with torch.no_grad():
        out = play.freeze_for_cpu(pm)(x)
        assert isinstance(out, torch.Tensor)
        assert float((out - pm(x)).abs().max()) <= TOL


def test_source_model_unchanged(chess_model):
    before = {k: v.clone() for k, v in chess_model.state_dict().items()}
    play.freeze_for_cpu(chess_model)
    for k, v in chess_model.state_dict().items():
        assert torch.equal(v, before[k]), k
        assert v.is_contiguous(), k  # still the default memory format


def test_load_model_inference_only_on_request(chess_model, tmp_path):
    path = tmp_path / "m.pth"
    torch.save(chess_model.state_dict(), path)
    assert type(play.load_model(str(path), CPU)) is ChessModel  # training callers
    frozen = play.load_model(str(path), CPU, inference=True)
    assert isinstance(frozen, torch.jit.ScriptModule)
    board = chess.Board()
    priors, value = policy_value_eval(frozen, board, CPU)
    priors_e, value_e = policy_value_eval(chess_model, board, CPU)
    assert list(priors) == list(priors_e)
    assert max(abs(priors[m] - priors_e[m]) for m in priors) <= TOL
    assert abs(value - value_e) <= TOL


def test_match_worker_cpu_freeze_flag(chess_model, tmp_path):
    path = str(tmp_path / "m.pth")
    torch.save(chess_model.state_dict(), path)
    opts = {"sims": 4, "c_puct": 1.5, "prior_temp": 1.0, "dirichlet_eps": 0.0,
            "dirichlet_alpha": 0.3, "repetition_draws": True, "tree_reuse": False}
    for flag, kind in ((False, ChessModel), (True, torch.jit.ScriptModule)):
        match._init_worker(path, path, "cpu", 6, "mcts", "mcts", 0.0, 2, opts,
                           cpu_freeze=flag)
        assert isinstance(match._CFG["model_a"], kind)
        assert isinstance(match._CFG["model_b"], kind)
        idx, a_white, result, plies, ending = match._play_job((0, True, 0))[:5]
        assert plies <= 6
