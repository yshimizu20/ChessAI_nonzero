import json
import os

import chess
import numpy as np
import pytest
import torch

from chess_engine import cq_target, selfplay_gen
from chess_engine.inference import policy_value_eval_batch
from chess_engine.model.model import ChessModel
from chess_engine.utils.state import canonicalize_move

KQK = "7k/8/6K1/8/8/8/8/Q7 w - - 0 1"
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return ChessModel(verbose=False).eval()


def test_worked_example():
    """The example given to the user: A refuted (most visits, low Q) falls, B rises."""
    off = np.array([0, 4])
    logp = np.log([0.50, 0.30, 0.15, 0.05])
    n = np.array([65, 25, 10, 0])
    q = np.array([0.05, 0.20, 0.10, np.nan])
    t = cq_target.completed_q_target(off, logp, n, q, np.array([0.10]))
    assert t.sum() == pytest.approx(1.0)
    assert t == pytest.approx([0.34, 0.48, 0.14, 0.05], abs=0.01)


def test_rows_independent_and_normalized():
    off = np.array([0, 2, 5])
    logp = np.log([0.5, 0.5, 0.2, 0.3, 0.5])
    n = np.array([1, 0, 3, 3, 0])
    q = np.array([0.0, np.nan, 0.5, -0.5, np.nan])
    t = cq_target.completed_q_target(off, logp, n, q, np.array([0.0, 0.0]))
    assert t[:2].sum() == pytest.approx(1.0) and t[2:].sum() == pytest.approx(1.0)
    assert t[2] > t[3]  # equal visits, higher Q wins
    one = cq_target.completed_q_target(off[:2], logp[:2], n[:2], q[:2], np.array([0.0]))
    assert t[:2] == pytest.approx(one)


def test_no_visits_returns_prior():
    off = np.array([0, 3])
    logp = np.log([0.6, 0.3, 0.1])
    t = cq_target.completed_q_target(off, logp, np.zeros(3), np.full(3, np.nan), np.array([0.4]))
    assert t == pytest.approx([0.6, 0.3, 0.1])


def test_rejects_bad_q():
    off = np.array([0, 2])
    with pytest.raises(ValueError):
        cq_target.completed_q_target(off, np.log([0.5, 0.5]), np.array([1, 0]),
                                     np.array([np.nan, np.nan]), np.array([0.0]))
    with pytest.raises(ValueError):
        cq_target.completed_q_target(np.array([0, 0]), np.zeros(0), np.zeros(0), np.zeros(0),
                                     np.array([0.0]))


def _cfg(**kw):
    cfg = dict(sims=8, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3,
               temp_plies=30, max_plies=300, start_fen=KQK, repetition_draws=True)
    cfg.update(kw)
    return cfg


def test_selfplay_stores_root_n_q(net):
    records, result, _ = selfplay_gen.play_one_game(net, CPU, 3, _cfg(store_q=True))
    assert result != "*" and records
    for state, idx, prob, stm, ply, nq in records:
        n, q = nq
        assert len(n) == len(q) == len(idx)
        assert n.sum() >= 8  # topped up to sims (more with tree reuse off? never fewer)
        assert prob == pytest.approx(n / n.sum())
        assert np.isnan(q[n == 0]).all() and np.isfinite(q[n > 0]).all()
        assert (np.abs(q[n > 0]) <= 1.0 + 1e-6).all()
    arrays = selfplay_gen._assemble([0], {0: (records, result)})
    assert len(arrays["pi_n"]) == len(arrays["pi_q"]) == len(arrays["pi_idx"])
    off = selfplay_gen._assemble([0], {0: ([r[:5] for r in records], result)})
    assert "pi_n" not in off and "pi_q" not in off


def test_store_q_off_by_default(net):
    records, _, _ = selfplay_gen.play_one_game(net, CPU, 3, _cfg())
    assert all(len(r) == 5 for r in records)


def test_prior_matches_search_prior(net):
    """The converter's prior (stored int8 state) equals the search's prior (board)."""
    board = chess.Board()
    for u in ["e2e4", "e7e5", "g1f3", "b8c6"]:
        board.push_uci(u)
    priors, value = policy_value_eval_batch(net, [board], CPU)[0]
    moves, idx = selfplay_gen.legal_flat_indices(board)
    state = selfplay_gen.state_int8(board)[None]
    logp, v = cq_target.prior_and_value(net, state, np.array([0, len(idx)]), idx.astype(np.int16), CPU)
    assert np.exp(logp) == pytest.approx([priors[m] for m in moves], abs=1e-5)
    assert v[0] == pytest.approx(value, abs=1e-5)


def test_convert_end_to_end(net, tmp_path):
    src = tmp_path / "src"
    model_path = tmp_path / "model.pth"
    torch.save(net.state_dict(), model_path)
    argv = ["--model", str(model_path), "--out-dir", str(src), "--games", "2", "--chunk", "2",
            "--sims", "4", "--workers", "1", "--seed", "0", "--start-fen", KQK, "--store-q", "on"]
    assert selfplay_gen.main(argv) == 0
    out = tmp_path / "cq"
    assert cq_target.main(["--model", str(model_path), "--src", str(src), "--out", str(out),
                           "--device", "cpu"]) == 0
    with np.load(src / "part_00000.npz") as a, np.load(out / "part_00000.npz") as b:
        for k in a.files:
            if k != "pi_prob":
                assert np.array_equal(a[k], b[k], equal_nan=True), k
        off = b["pi_off"]
        sums = np.add.reduceat(b["pi_prob"].astype(np.float64), off[:-1])
        assert sums == pytest.approx(np.ones(len(off) - 1), abs=1e-5)
    meta = json.load(open(out / "meta.json"))
    assert meta["cq_target"]["c_visit"] == 50.0 and meta["finished_utc"]


def _recorded(net, tmp_path):
    src = tmp_path / "src"
    model_path = tmp_path / "model.pth"
    torch.save(net.state_dict(), model_path)
    argv = ["--model", str(model_path), "--out-dir", str(src), "--games", "2", "--chunk", "2",
            "--sims", "4", "--workers", "1", "--seed", "0", "--start-fen", KQK, "--store-q", "on"]
    assert selfplay_gen.main(argv) == 0
    return src, model_path


def _convert(model_path, src, out):
    return cq_target.main(["--model", str(model_path), "--src", str(src), "--out", str(out),
                           "--device", "cpu"])


def test_convert_keeps_all_capped_part(net, tmp_path):
    """A part whose games were all capped has no pi_n; it is kept, not refused."""
    src, model_path = _recorded(net, tmp_path)
    selfplay_gen.write_part(selfplay_gen._assemble([0], {0: ([], "*")}), str(src / "part_00000.npz"))
    meta = json.load(open(src / "meta.json"))
    meta["positions"] = 0
    json.dump(meta, open(src / "meta.json", "w"))
    assert _convert(model_path, src, tmp_path / "cq") == 0
    with np.load(tmp_path / "cq" / "part_00000.npz") as b:
        assert len(b["z"]) == 0 and len(b["pi_n"]) == 0


def test_convert_refuses_wrong_model_and_missing_part(net, tmp_path):
    src, model_path = _recorded(net, tmp_path)
    other = tmp_path / "other.pth"
    torch.manual_seed(1)
    torch.save(ChessModel(verbose=False).state_dict(), other)
    with pytest.raises(SystemExit, match="generator"):
        _convert(other, src, tmp_path / "cq")
    os.remove(src / "part_00000.npz")
    with pytest.raises(SystemExit, match="parts"):
        _convert(model_path, src, tmp_path / "cq")
    assert not (tmp_path / "cq").exists()
