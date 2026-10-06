"""Tests for the expert-iteration trainer (chess_engine/expert_train.py).

CPU, random-init ChessModels, synthetic part files written with the recorder's
own writer: these pin the dense target / mask construction, the loss value,
the game-level split, a short end-to-end run and the refusals -- never
chess strength.
"""

import glob
import json
import os

import chess
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import play
from chess_engine import expert_train, selfplay_gen
from chess_engine.model.model import ChessModel
from chess_engine.utils.moves import (N_MOVES, flatten_logits, legal_flat_indices,
                                      state_int8)

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("model") / "start.pth"
    torch.save(ChessModel(verbose=False).state_dict(), path)
    return str(path)


def _game_rows(g, plies, rng):
    """Random-play positions of one game; pi puts 0.8 on the lowest flat index
    and spreads 0.2 over the rest (a learnable, position-dependent target)."""
    board = chess.Board()
    rows = []
    for ply in range(plies):
        if board.is_game_over():
            break
        moves, idx = legal_flat_indices(board)
        prob = np.full(len(idx), 0.2 / max(len(idx) - 1, 1), dtype=np.float32)
        prob[np.argmin(idx)] = 0.8 if len(idx) > 1 else 1.0
        prob /= prob.sum()
        rows.append((state_int8(board), idx.astype(np.int16), prob,
                     1 if ply % 2 == 0 else -1, g, ply))
        board.push(moves[rng.integers(len(moves))])
    return rows


def _write_dir(path, games, plies=10, seed=0, chunk=None, finished=True):
    """A recorder-shaped dir: meta.json + part files from synthetic games."""
    path.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    chunk = chunk or len(games)
    positions = 0
    for j in range(len(games) // chunk):
        rows = [r for g in games[j * chunk:(j + 1) * chunk] for r in _game_rows(g, plies, rng)]
        lens = np.array([len(r[1]) for r in rows])
        arrays = {
            "states": np.stack([r[0] for r in rows]),
            "pi_off": np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
            "pi_idx": np.concatenate([r[1] for r in rows]).astype(np.int16),
            "pi_prob": np.concatenate([r[2] for r in rows]).astype(np.float32),
            "z": np.array([r[3] for r in rows], dtype=np.int8),
            "game": np.array([r[4] for r in rows], dtype=np.int32),
            "ply": np.array([r[5] for r in rows], dtype=np.int16),
            "stats": np.array([chunk, 0, chunk, 0, 0], dtype=np.int64),
        }
        selfplay_gen.write_part(arrays, str(path / f"part_{j:05d}.npz"))
        positions += len(rows)
    meta = {"args": {"seed": seed, "games": len(games), "chunk": chunk},
            "model_sha256": "synthetic", "games_kept": len(games), "capped": 0,
            "positions": positions, "W": len(games), "D": 0, "L": 0, "mean_plies": plies}
    if finished:
        meta["finished_utc"] = "2026-09-27T00:00:00+00:00"
    (path / "meta.json").write_text(json.dumps(meta))
    return str(path)


@pytest.fixture
def small_probe(monkeypatch):
    boards = [chess.Board()]
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        boards.append(boards[-1].copy())
        boards[-1].push_uci(uci)
    X = torch.stack([torch.from_numpy(state_int8(b)).float() for b in boards])
    masks = torch.zeros(len(boards), N_MOVES, dtype=torch.bool)
    for i, b in enumerate(boards):
        masks[i, torch.from_numpy(legal_flat_indices(b)[1])] = True
    monkeypatch.setattr(expert_train, "build_probe", lambda: (X, masks))


# 7. dense target + mask ----------------------------------------------------

def test_dense_targets_from_ragged_rows():
    pi_off = torch.tensor([0, 2, 3, 6])
    pi_idx = torch.tensor([5, 4671, 100, 7, 8, 9], dtype=torch.int16)
    pi_prob = torch.tensor([0.25, 0.75, 1.0, 0.5, 0.0, 0.5])
    rows = torch.tensor([2, 0, 1])
    T, M = expert_train.dense_targets(rows, pi_off, pi_idx, pi_prob, CPU)
    assert T.shape == M.shape == (3, N_MOVES)
    expect = {0: {7: 0.5, 8: 0.0, 9: 0.5}, 1: {5: 0.25, 4671: 0.75}, 2: {100: 1.0}}
    for b, entries in expect.items():
        assert set(M[b].nonzero().squeeze(1).tolist()) == set(entries)
        assert {i: float(T[b, i]) for i in entries} == entries
        assert float(T[b].sum()) == pytest.approx(1.0)
        assert float(T[b][~M[b]].abs().sum()) == 0.0


def test_load_data_shifts_offsets_across_parts_and_dirs(tmp_path):
    a = _write_dir(tmp_path / "a", list(range(6)), chunk=2, seed=1)
    b = _write_dir(tmp_path / "b", list(range(4)), chunk=2, seed=2)
    data = expert_train.load_data([a, b], 0.3)
    parts = [np.load(p) for d in (a, b) for p in sorted(glob.glob(f"{d}/part_*.npz"))]
    k = 0
    for part in parts:
        for i in range(len(part["z"])):
            lo, hi = part["pi_off"][i], part["pi_off"][i + 1]
            T, M = expert_train.dense_targets(torch.tensor([k]), data.pi_off, data.pi_idx,
                                              data.pi_prob, CPU)
            idx = part["pi_idx"][lo:hi].astype(np.int64)
            assert set(M[0].nonzero().squeeze(1).tolist()) == set(idx.tolist())
            assert np.allclose(T[0, idx].numpy(), part["pi_prob"][lo:hi])
            assert torch.equal(data.states[k], torch.from_numpy(part["states"][i]))
            assert float(data.z[k]) == float(part["z"][i])
            k += 1
    assert k == len(data.z) and data.states.dtype == torch.int8


# 8. loss -------------------------------------------------------------------

def test_policy_loss_is_cross_entropy_for_one_hot_pi_and_value_is_mse():
    torch.manual_seed(1)
    B = 5
    policy = torch.randn(B, 73, 8, 8)
    value = torch.tanh(torch.randn(B, 1))
    z = torch.tensor([1.0, -1.0, 0.0, 1.0, -1.0])
    M = torch.rand(B, N_MOVES) < 0.01
    target = torch.stack([row.nonzero()[0, 0] for row in M])
    T = torch.zeros(B, N_MOVES)
    T[torch.arange(B), target] = 1.0
    policy_loss, value_loss, flat = expert_train.expert_loss(policy, value, T, M, z)
    logits = flatten_logits(policy).masked_fill(~M, float("-inf"))
    assert float(policy_loss) == pytest.approx(float(F.cross_entropy(logits, target)), rel=1e-5)
    assert float(value_loss) == pytest.approx(float(F.mse_loss(value.squeeze(1), z)), rel=1e-6)
    # soft pi: -sum(pi log p) over legal moves
    T2 = M.float() / M.float().sum(1, keepdim=True)
    policy_loss2, _, _ = expert_train.expert_loss(policy, value, T2, M, z)
    logp = torch.log_softmax(logits, 1)
    expected = -(T2 * logp.masked_fill(~M, 0.0)).sum(1).mean()
    assert float(policy_loss2) == pytest.approx(float(expected), rel=1e-6)


def test_loss_gradient_matches_cross_entropy_and_is_zero_off_mask():
    torch.manual_seed(2)
    B = 4
    M = torch.rand(B, N_MOVES) < 0.01
    target = torch.stack([row.nonzero()[0, 0] for row in M])
    T = torch.zeros(B, N_MOVES)
    T[torch.arange(B), target] = 1.0
    z = torch.tensor([1.0, -1.0, 0.0, 1.0])
    base = torch.randn(B, 73, 8, 8)
    v0 = torch.randn(B, 1)
    p1, v1 = base.clone().requires_grad_(), v0.clone().requires_grad_()
    policy_loss, value_loss, _ = expert_train.expert_loss(p1, torch.tanh(v1), T, M, z)
    (policy_loss + value_loss).backward()
    p2, v2 = base.clone().requires_grad_(), v0.clone().requires_grad_()
    logits = flatten_logits(p2).masked_fill(~M, float("-inf"))
    (F.cross_entropy(logits, target) + F.mse_loss(torch.tanh(v2).squeeze(1), z)).backward()
    assert torch.allclose(p1.grad, p2.grad, atol=1e-7)
    assert torch.allclose(v1.grad, v2.grad, atol=1e-7)
    g = flatten_logits(p1.grad)
    assert float(g[~M].abs().max()) == 0.0 and float(g[M].abs().max()) > 0.0


class _FixedNet(torch.nn.Module):
    """Returns the preset (policy, value) of the first len(x) rows: one batch only."""

    def __init__(self, policy, value):
        super().__init__()
        self.policy, self.value = policy, value

    def forward(self, x, apply_tanh=True):
        return self.policy[: len(x)], self.value[: len(x)]


def test_evaluate_metrics_on_hand_built_batch():
    """3 rows: net's argmax is pi's unique max / one of pi's tied maxima / not
    a max. Expected top1 = 2/3; CE and MSE match hand computation."""
    idx = [[10, 20, 30], [10, 20, 30], [10, 20, 30]]
    prob = [[0.8, 0.1, 0.1], [0.4, 0.4, 0.2], [0.6, 0.3, 0.1]]
    pick = [10, 20, 30]  # the net's argmax per row
    data = expert_train.Data(
        states=torch.zeros(3, 21, 8, 8, dtype=torch.int8),
        z=torch.tensor([1.0, -1.0, 0.0]),
        pi_off=torch.tensor([0, 3, 6, 9]),
        pi_idx=torch.tensor(sum(idx, []), dtype=torch.int16),
        pi_prob=torch.tensor(sum(prob, [])),
        holdout=torch.ones(3, dtype=torch.bool), game_key=np.arange(3), sources=[])
    flat = torch.zeros(3, N_MOVES)
    for b in range(3):
        flat[b, pick[b]] = 2.0
    policy = flat.reshape(3, 8, 8, 73).permute(0, 3, 1, 2).contiguous()
    assert torch.equal(flatten_logits(policy), flat)
    value = torch.tensor([[0.5], [0.0], [-0.5]])
    m = expert_train.evaluate(_FixedNet(policy, value), data, torch.arange(3), 3, CPU)
    assert m["holdout_top1_vs_pi"] == pytest.approx(2 / 3)
    assert m["holdout_value_mse"] == pytest.approx((0.25 + 1.0 + 0.25) / 3)
    assert m["holdout_value_mse_const0"] == pytest.approx(2 / 3)
    ce = 0.0
    for b in range(3):
        logit = np.array([2.0 if i == pick[b] else 0.0 for i in idx[b]])
        logp = logit - np.log(np.exp(logit).sum())
        ce += -(np.array(prob[b]) * logp).sum()
    assert m["holdout_policy_ce"] == pytest.approx(ce / 3, rel=1e-5)


# 9. end-to-end -------------------------------------------------------------

def test_three_epoch_run(model_path, tmp_path, small_probe, capsys):
    data_dir = _write_dir(tmp_path / "sp", list(range(30)), plies=10, chunk=10)
    out = tmp_path / "gen" / "model.pth"
    out.parent.mkdir()
    rc = expert_train.main(["--model", model_path, "--data", data_dir, "--out", str(out),
                            "--epochs", "3", "--batch", "32", "--lr", "1e-3",
                            "--patience", "3", "--holdout-frac", "0.2", "--device", "cpu"])
    assert rc == 0
    report = json.loads((tmp_path / "gen" / "train.report.json").read_text())
    epochs = report["epochs"]
    assert [r["epoch"] for r in epochs] == [0, 1, 2, 3]
    assert epochs[-1]["holdout_policy_ce"] < epochs[0]["holdout_policy_ce"]
    assert report["best_epoch"] > 0
    assert set(report["drift"]) >= {"kl_start", "entropy", "top1_agree_start"}
    meta = json.loads((tmp_path / "gen" / "model.meta.json").read_text())
    assert meta["positions"]["train"] + meta["positions"]["holdout"] == 300
    assert meta["best_epoch"] == report["best_epoch"]
    model = play.load_model(str(out), CPU)
    assert isinstance(model, ChessModel)
    start = torch.load(model_path, weights_only=True)
    trained = torch.load(out, weights_only=True)
    params = [n for n, _ in ChessModel(verbose=False).named_parameters()]  # no BN buffers
    moved = {n for n in params if not torch.equal(start[n], trained[n])}
    groups = {"trunk": ("conv_input", "bn_input", "res_layers"),
              "policy": ("conv_policy", "bn_policy", "conv_policy_out"),
              "value": ("conv_value", "bn_value", "fc_value1", "fc_value2")}
    for name, prefixes in groups.items():
        group = [n for n in params if n.split(".")[0] in prefixes]
        assert group and set(group) <= moved, f"{name} params frozen: {set(group) - moved}"
    assert "epoch" in capsys.readouterr().out


def test_best_epoch_weights_are_written(model_path, tmp_path, small_probe, monkeypatch):
    """With every epoch worse than epoch 0, the start weights come back (best_epoch 0)."""
    data_dir = _write_dir(tmp_path / "sp", list(range(20)), chunk=10)
    calls = {"n": 0}
    real = expert_train.evaluate

    def rigged(*a, **kw):
        row = real(*a, **kw)
        if calls["n"] > 0:
            row["holdout_policy_ce"] += 100.0
        calls["n"] += 1
        return row

    monkeypatch.setattr(expert_train, "evaluate", rigged)
    out = tmp_path / "model.pth"
    assert expert_train.main(["--model", model_path, "--data", data_dir, "--out", str(out),
                              "--epochs", "4", "--batch", "32", "--lr", "1e-2",
                              "--patience", "2", "--holdout-frac", "0.2",
                              "--device", "cpu"]) == 0
    report = json.loads((tmp_path / "train.report.json").read_text())
    assert report["best_epoch"] == 0 and len(report["epochs"]) == 3  # early stop after 2
    start, trained = (torch.load(p, weights_only=True) for p in (model_path, out))
    assert all(torch.equal(start[k], trained[k]) for k in start)


def _rig_evaluate(monkeypatch, best_epoch):
    """Holdout CE is made worse by 100 for every evaluation except epoch
    `best_epoch`'s (calls are numbered 0, 1, ... = epochs)."""
    calls = {"n": 0}
    real = expert_train.evaluate

    def rigged(*a, **kw):
        row = real(*a, **kw)
        if calls["n"] != best_epoch:
            row["holdout_policy_ce"] += 100.0
        calls["n"] += 1
        return row

    monkeypatch.setattr(expert_train, "evaluate", rigged)


def test_intermediate_best_epoch_weights_are_written(model_path, tmp_path, small_probe,
                                                     monkeypatch):
    """Best at epoch 1 of 4: the file equals a 1-epoch run's weights, not epoch 3's."""
    data_dir = _write_dir(tmp_path / "sp", list(range(20)), chunk=10)
    common = ["--model", model_path, "--data", data_dir, "--batch", "32", "--lr", "1e-2",
              "--holdout-frac", "0.2", "--device", "cpu"]
    _rig_evaluate(monkeypatch, best_epoch=1)
    assert expert_train.main(common + ["--out", str(tmp_path / "a" / "m.pth"),
                                       "--epochs", "3", "--patience", "5"]) == 0
    _rig_evaluate(monkeypatch, best_epoch=1)
    assert expert_train.main(common + ["--out", str(tmp_path / "b" / "m.pth"),
                                       "--epochs", "1"]) == 0
    _rig_evaluate(monkeypatch, best_epoch=3)
    assert expert_train.main(common + ["--out", str(tmp_path / "c" / "m.pth"),
                                       "--epochs", "3", "--patience", "5"]) == 0
    a, b, c = (torch.load(tmp_path / d / "m.pth", weights_only=True) for d in "abc")
    assert json.loads((tmp_path / "a" / "train.report.json").read_text())["best_epoch"] == 1
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not all(torch.equal(a[k], c[k]) for k in a)


def test_non_finite_holdout_exits_2(model_path, tmp_path, small_probe, monkeypatch):
    data_dir = _write_dir(tmp_path / "sp", list(range(20)), chunk=10)
    real = expert_train.expert_loss

    def nan_in_eval(policy, *a, **kw):
        policy_loss, value_loss, flat = real(policy, *a, **kw)
        if not torch.is_grad_enabled():
            value_loss = value_loss * float("nan")
        return policy_loss, value_loss, flat

    monkeypatch.setattr(expert_train, "expert_loss", nan_in_eval)
    out = tmp_path / "model.pth"
    assert expert_train.main(["--model", model_path, "--data", data_dir, "--out", str(out),
                              "--epochs", "1", "--batch", "32", "--holdout-frac", "0.2",
                              "--device", "cpu"]) == 2
    assert (tmp_path / "model.error.pth").exists() and not out.exists()
    assert not (tmp_path / "train.report.json").exists()


def test_output_appearing_during_training_is_not_overwritten(model_path, tmp_path,
                                                             small_probe, monkeypatch):
    data_dir = _write_dir(tmp_path / "sp", list(range(20)), chunk=10)
    out = tmp_path / "model.pth"
    real = expert_train.drift_vs_start

    def sneaky(*a, **kw):
        out.write_bytes(b"other")
        return real(*a, **kw)

    monkeypatch.setattr(expert_train, "drift_vs_start", sneaky)
    assert expert_train.main(["--model", model_path, "--data", data_dir, "--out", str(out),
                              "--epochs", "1", "--batch", "32", "--holdout-frac", "0.2",
                              "--device", "cpu"]) == 1
    assert out.read_bytes() == b"other"
    assert not (tmp_path / "model.meta.json").exists()
    assert not (tmp_path / "train.report.json").exists()


def test_non_finite_training_loss_exits_2_and_saves_error(model_path, tmp_path, small_probe,
                                                          monkeypatch, capsys):
    """NaN only in the training forward (grad enabled): epoch 0 evaluates fine,
    then train_epoch's guard trips."""
    data_dir = _write_dir(tmp_path / "sp", list(range(20)), chunk=10)
    real = expert_train.expert_loss

    def nan_in_training(*a, **kw):
        policy_loss, value_loss, flat = real(*a, **kw)
        if torch.is_grad_enabled():
            policy_loss = policy_loss * float("nan")
        return policy_loss, value_loss, flat

    monkeypatch.setattr(expert_train, "expert_loss", nan_in_training)
    out = tmp_path / "model.pth"
    assert expert_train.main(["--model", model_path, "--data", data_dir, "--out", str(out),
                              "--epochs", "1", "--batch", "32", "--holdout-frac", "0.2",
                              "--device", "cpu"]) == 2
    captured = capsys.readouterr()
    assert "\n    0 " in captured.out and "non-finite loss" in captured.err
    assert (tmp_path / "model.error.pth").exists() and not out.exists()


def test_non_finite_holdout_after_training_exits_2(model_path, tmp_path, small_probe,
                                                   monkeypatch):
    data_dir = _write_dir(tmp_path / "sp", list(range(20)), chunk=10)
    real = expert_train.expert_loss
    evals = {"n": 0}
    real_evaluate = expert_train.evaluate

    def counting_evaluate(*a, **kw):
        evals["n"] += 1
        return real_evaluate(*a, **kw)

    def nan_in_later_eval(*a, **kw):
        policy_loss, value_loss, flat = real(*a, **kw)
        if not torch.is_grad_enabled() and evals["n"] >= 2:
            value_loss = value_loss * float("nan")
        return policy_loss, value_loss, flat

    monkeypatch.setattr(expert_train, "evaluate", counting_evaluate)
    monkeypatch.setattr(expert_train, "expert_loss", nan_in_later_eval)
    out = tmp_path / "model.pth"
    assert expert_train.main(["--model", model_path, "--data", data_dir, "--out", str(out),
                              "--epochs", "2", "--batch", "32", "--holdout-frac", "0.2",
                              "--device", "cpu"]) == 2
    assert evals["n"] == 2
    assert (tmp_path / "model.error.pth").exists() and not out.exists()


# 10. split by game ---------------------------------------------------------

def test_split_is_by_game_and_stable_across_windows(tmp_path):
    a = _write_dir(tmp_path / "a", list(range(40)), chunk=10, seed=100)
    b = _write_dir(tmp_path / "b", list(range(40)), chunk=10, seed=200)
    data = expert_train.load_data([a, b], 0.25)
    hold = data.holdout.numpy()
    assert set(data.game_key[hold]).isdisjoint(set(data.game_key[~hold]))
    assert 0 < hold.sum() < len(hold)
    # the same games keep their side when the window order changes
    swapped = expert_train.load_data([b, a], 0.25)
    n_a = int((data.game_key < 2**32).sum())
    assert np.array_equal(swapped.holdout.numpy()[-n_a:], hold[:n_a])


def test_holdout_fraction_roughly_respected():
    games = np.arange(20_000)
    frac = expert_train.holdout_games(300, games, 0.05).mean()
    assert 0.04 < frac < 0.06


# 11. refusals --------------------------------------------------------------

def _run(model_path, data, out):
    return expert_train.main(["--model", model_path, "--data", *data, "--out", str(out),
                              "--epochs", "1", "--batch", "32", "--holdout-frac", "0.2",
                              "--device", "cpu"])


def _refusal_case(case, tmp_path):
    """-> (data dirs, out) for one refusal; each case trips exactly one guard."""
    good = _write_dir(tmp_path / "good", list(range(10)), chunk=5)
    out = tmp_path / "gen" / "model.pth"
    out.parent.mkdir()
    if case == "out_exists":
        out.write_bytes(b"x")
    elif case == "meta_exists":
        (tmp_path / "gen" / "model.meta.json").write_text("{}")
    elif case == "report_exists":
        (tmp_path / "gen" / "train.report.json").write_text("{}")
    elif case == "error_exists":
        (tmp_path / "gen" / "model.error.pth").write_bytes(b"x")
    elif case == "dangling_symlink":
        out.symlink_to(tmp_path / "nowhere.pth")
    elif case == "unfinished":
        good = _write_dir(tmp_path / "u", list(range(10)), chunk=5, seed=7, finished=False)
    elif case == "saved_models":
        out = tmp_path / "saved_models" / "model.pth"
    elif case == "listed_twice":
        return [good, good], out
    elif case == "duplicate_seed":
        return [good, _write_dir(tmp_path / "copy", list(range(10)), chunk=5)], out
    elif case == "missing_part":
        os.unlink(os.path.join(good, "part_00001.npz"))
        meta = json.loads((tmp_path / "good" / "meta.json").read_text())
        meta["positions"] = len(np.load(os.path.join(good, "part_00000.npz"))["z"])
        (tmp_path / "good" / "meta.json").write_text(json.dumps(meta))
    elif case == "positions_mismatch":
        meta = json.loads((tmp_path / "good" / "meta.json").read_text())
        meta["positions"] += 1
        (tmp_path / "good" / "meta.json").write_text(json.dumps(meta))
    elif case == "no_positions":
        empty = tmp_path / "empty"
        empty.mkdir()
        (empty / "meta.json").write_text(json.dumps({
            "finished_utc": "x", "positions": 0, "model_sha256": "s",
            "args": {"seed": 9, "games": 0, "chunk": 5}}))
        return [str(empty)], out
    return [good], out


REFUSALS = ["out_exists", "meta_exists", "report_exists", "error_exists", "dangling_symlink",
            "unfinished", "saved_models", "listed_twice", "duplicate_seed", "missing_part",
            "positions_mismatch", "no_positions"]


@pytest.mark.parametrize("case", REFUSALS)
def test_refusals(case, model_path, tmp_path, capsys):
    data, out = _refusal_case(case, tmp_path)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    assert _run(model_path, data, out) == 1
    assert "expert_train:" in capsys.readouterr().err
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before  # nothing written


def test_refusal_cases_are_valid_runs_without_the_defect(model_path, tmp_path, small_probe):
    """Control: the untouched fixture trains fine, so each refusal is the guard's doing."""
    data, out = _refusal_case("control", tmp_path)
    assert _run(model_path, data, out) == 0
