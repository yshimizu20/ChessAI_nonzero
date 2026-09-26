"""Tests for the policy-only network (model.PolicyModel) and the SL-policy
detach (chess_engine/detach_policy.py).

Random-init nets on CPU: these pin the key layout, the bit-exact equality of
the shared trunk + policy head, the loaders and the detach CLI's refusals --
never chess strength.
"""

import hashlib
import json
import os

import chess
import pytest
import torch

import play
from chess_engine import detach_policy
from chess_engine.inference import (
    _forward_policy_value,
    policy_value_eval,
    select_policy_move,
    select_policy_topk_value_move,
)
from chess_engine.model.model import (
    ChessModel,
    PolicyModel,
    is_policy_only,
    policy_state_dict,
)
from chess_engine.utils.state import createStateObj

DEVICE = torch.device("cpu")

VALUE_KEYS = [
    "conv_value.weight", "conv_value.bias",
    "bn_value.weight", "bn_value.bias", "bn_value.running_mean",
    "bn_value.running_var", "bn_value.num_batches_tracked",
    "fc_value1.weight", "fc_value1.bias",
    "fc_value2.weight", "fc_value2.bias",
]


def _bn(prefix):
    return [f"{prefix}.{s}" for s in
            ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")]


def _conv(prefix):
    return [f"{prefix}.weight", f"{prefix}.bias"]


POLICY_KEYS = (
    _conv("conv_input") + _bn("bn_input")
    + [k for i in range(4) for k in (
        _conv(f"res_layers.{i}.0") + _bn(f"res_layers.{i}.1")
        + _conv(f"res_layers.{i}.3") + _bn(f"res_layers.{i}.4"))]
    + _conv("conv_policy") + _bn("bn_policy") + _conv("conv_policy_out")
)
CHESS_MODEL_KEYS = POLICY_KEYS + VALUE_KEYS


@pytest.fixture(scope="module")
def chess_model():
    torch.manual_seed(0)
    return ChessModel(verbose=False).eval()


def test_chess_model_keys_pinned(chess_model):
    assert len(CHESS_MODEL_KEYS) == 83
    assert list(chess_model.state_dict().keys()) == CHESS_MODEL_KEYS
    assert sum(p.numel() for p in chess_model.parameters()) == 383_830


def test_policy_state_dict_drops_exactly_value_head(chess_model):
    sd = chess_model.state_dict()
    kept = policy_state_dict(sd)
    assert [k for k in sd if k not in kept] == VALUE_KEYS
    assert list(kept.keys()) == POLICY_KEYS  # order preserved
    assert all(kept[k] is sd[k] for k in kept)


def test_policy_model_matches_chess_model_bit_exact(chess_model):
    pm = PolicyModel()
    pm.load_state_dict(policy_state_dict(chess_model.state_dict()), strict=True)
    pm.eval()
    assert list(pm.state_dict().keys()) == POLICY_KEYS
    assert sum(p.numel() for p in pm.parameters()) == 350_537

    boards = detach_policy.random_positions(32, seed=1)
    assert {b.turn for b in boards} == {chess.WHITE, chess.BLACK}
    x = torch.stack([createStateObj(b) for b in boards])
    with torch.no_grad():
        out = pm(x)
        assert out.shape == (32, 73, 8, 8)
        assert torch.equal(out, chess_model(x)[0])


def test_is_policy_only(chess_model):
    sd = chess_model.state_dict()
    assert not is_policy_only(sd)
    assert is_policy_only(policy_state_dict(sd))
    assert is_policy_only(PolicyModel().state_dict())


def test_load_model_picks_class(chess_model, tmp_path):
    full, pol = tmp_path / "full.pth", tmp_path / "policy_only.pth"
    sd = chess_model.state_dict()
    torch.save(sd, full)
    torch.save(policy_state_dict(sd), pol)

    loaded_full = play.load_model(str(full), DEVICE)
    loaded_pol = play.load_model(str(pol), DEVICE)
    assert type(loaded_full) is ChessModel
    assert type(loaded_pol) is PolicyModel
    assert not loaded_pol.training
    for k, v in loaded_pol.state_dict().items():
        assert torch.equal(v, sd[k])


@pytest.fixture(scope="module")
def policy_model(chess_model):
    pm = PolicyModel()
    pm.load_state_dict(policy_state_dict(chess_model.state_dict()), strict=True)
    return pm.eval()


@pytest.mark.parametrize("opening", [[], ["e2e4"]], ids=["white", "black"])
def test_policy_model_inference(policy_model, chess_model, opening):
    board = chess.Board()
    for uci in opening:
        board.push_uci(uci)
    move = select_policy_move(policy_model, board, DEVICE)
    assert move in board.legal_moves
    assert move == select_policy_move(chess_model, board, DEVICE)

    policy, value = _forward_policy_value(policy_model, board, DEVICE)
    assert policy.shape == (8, 8, 73) and value is None
    with pytest.raises(ValueError, match="policy-only"):
        policy_value_eval(policy_model, board, DEVICE)
    with pytest.raises(ValueError, match="policy-only"):
        select_policy_topk_value_move(policy_model, board, DEVICE)


@pytest.fixture
def run_tree(tmp_path, monkeypatch):
    """A tmp cwd holding runs/default/checkpoint/saved_models/model_7.pth."""
    monkeypatch.chdir(tmp_path)
    models = tmp_path / "runs" / "default" / "checkpoint" / "saved_models"
    models.mkdir(parents=True)
    torch.manual_seed(7)
    sd = ChessModel(verbose=False).state_dict()
    source = models / "model_7.pth"
    torch.save(sd, source)
    return tmp_path, source, sd


def test_detach_end_to_end(run_tree, capsys):
    root, source, sd = run_tree
    assert detach_policy.main(["--run", "default"]) == 0  # latest step = 7

    out = root / "runs" / "default" / "policy" / "policy_sl_7.pth"
    meta_path = root / "runs" / "default" / "policy" / "policy_sl_7.meta.json"
    assert out.exists() and meta_path.exists()
    assert not list(out.parent.glob("*.tmp"))

    meta = json.loads(meta_path.read_text())
    assert os.path.isabs(meta["source"]) and os.path.samefile(meta["source"], source)
    assert f"wrote {os.path.join('runs', 'default', 'policy', 'policy_sl_7.pth')} " \
           f"(350,537 params) from {meta['source']}" in capsys.readouterr().out
    assert meta["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert meta["run"] == "default" and meta["step"] == 7
    assert meta["params"] == 350_537
    assert meta["keys_dropped"] == VALUE_KEYS
    assert "created_utc" in meta

    written = torch.load(out, map_location="cpu", weights_only=True)
    assert list(written.keys()) == POLICY_KEYS
    assert all(torch.equal(written[k], sd[k]) for k in POLICY_KEYS)

    # refusals: existing output, anything under saved_models
    assert detach_policy.main(["--run", "default", "--step", "7"]) == 1
    bad = root / "runs" / "default" / "checkpoint" / "saved_models" / "x.pth"
    assert detach_policy.main(["--run", "default", "--out", str(bad)]) == 1
    assert not bad.exists()
    link = root / "innocent"
    link.symlink_to(bad.parent, target_is_directory=True)
    assert detach_policy.main(["--run", "default", "--out", str(link / "y.pth")]) == 1
    assert sorted(p.name for p in bad.parent.iterdir()) == ["model_7.pth"]


def test_detach_refusals_write_nothing(run_tree, monkeypatch):
    root, _, _ = run_tree
    policy_dir = root / "runs" / "default" / "policy"
    assert detach_policy.main(["--run", "default", "--step", "8"]) == 1  # missing

    monkeypatch.setattr(detach_policy, "policies_identical", lambda *a, **k: False)
    assert detach_policy.main(["--run", "default"]) == 1
    assert not policy_dir.exists() or not any(policy_dir.iterdir())


def test_detach_refuses_policy_only_source(run_tree):
    root, source, sd = run_tree
    torch.save(policy_state_dict(sd), source)
    assert detach_policy.main(["--run", "default"]) == 1


def test_detach_ignores_stale_tmp_symlink(run_tree):
    """A pre-planted <out>.tmp symlink into saved_models is never written through."""
    root, source, _ = run_tree
    policy_dir = root / "runs" / "default" / "policy"
    policy_dir.mkdir(parents=True)
    trap = policy_dir / "policy_sl_7.pth.tmp"
    trap.symlink_to(source)
    before = source.read_bytes()
    assert detach_policy.main(["--run", "default"]) == 0
    assert source.read_bytes() == before
    assert trap.is_symlink()  # untouched, not replaced or followed


def test_detach_refuses_dangling_symlink_output(run_tree):
    root, _, _ = run_tree
    policy_dir = root / "runs" / "default" / "policy"
    policy_dir.mkdir(parents=True)
    (policy_dir / "policy_sl_7.pth").symlink_to(root / "nowhere.pth")
    assert detach_policy.main(["--run", "default"]) == 1
    assert not (root / "nowhere.pth").exists()


def test_detach_never_clobbers_output_created_mid_run(run_tree, monkeypatch):
    """Output appearing after the existence check: refuse, keep the winner's
    bytes, withdraw our sidecar, leave no temp files."""
    root, _, _ = run_tree
    policy_dir = root / "runs" / "default" / "policy"
    out = policy_dir / "policy_sl_7.pth"
    real = detach_policy.policies_identical

    def racing(*a, **k):
        policy_dir.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"winner")
        return real(*a, **k)

    monkeypatch.setattr(detach_policy, "policies_identical", racing)
    assert detach_policy.main(["--run", "default"]) == 1
    assert out.read_bytes() == b"winner"
    assert sorted(p.name for p in policy_dir.iterdir()) == ["policy_sl_7.pth"]


def test_publish_failure_while_staging_leaves_nothing(tmp_path, monkeypatch):
    real = detach_policy._stage
    calls = []

    def flaky(write, directory):
        calls.append(directory)
        if len(calls) == 2:  # the sidecar
            raise OSError("disk full")
        return real(write, directory)

    monkeypatch.setattr(detach_policy, "_stage", flaky)
    out = tmp_path / "p" / "x.pth"
    with pytest.raises(OSError, match="disk full"):
        detach_policy.publish(PolicyModel().state_dict(), {"a": 1}, str(out),
                              detach_policy.sidecar_path(str(out)))
    assert list(out.parent.iterdir()) == []
