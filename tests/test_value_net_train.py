"""Tests for chess_engine/value_net_train.py (separate value network).

The load-bearing invariants here differ from the head-only fine-tune: the trunk
is SUPPOSED to move, so what must be protected is (a) the policy head never
does, (b) a --freeze-blocks prefix never does, and (c) MCTS actually reads the
second net's value while still taking priors from the first.
"""

import chess
import pytest
import torch

from chess_engine.model.model import ChessModel
from chess_engine.search import run_search
from chess_engine.search.mcts import _expand_with, _Node, _single_evaluator
from chess_engine.value_net_train import (
    POLICY_HEAD_MODULES,
    configure_grads,
    frozen_prefix_state,
    policy_head_state,
    set_train_mode,
    train,
    trainable_modules,
)
from tests.test_value_finetune import (  # reuse the sample builders
    material_z,
    random_fens,
    write_learnable_csv,
)

DEVICE = torch.device("cpu")


@pytest.fixture()
def model():
    torch.manual_seed(0)
    return ChessModel(verbose=False)


class TestTrainableSurface:
    def test_full_trunk_plus_value_head_trainable(self, model):
        params = configure_grads(model, freeze_blocks=0)
        assert sum(p.numel() for p in params) == 342029  # 308,736 trunk + 33,293 head
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        assert not any(n.split(".")[0] in POLICY_HEAD_MODULES for n in trainable)
        assert any(n.startswith("conv_input") for n in trainable)
        assert any(n.startswith("res_layers.0") for n in trainable)
        assert any(n.startswith("fc_value1") for n in trainable)

    @pytest.mark.parametrize("freeze,expect_block0", [(0, True), (2, False), (4, False)])
    def test_freeze_blocks_excludes_the_prefix(self, model, freeze, expect_block0):
        configure_grads(model, freeze_blocks=freeze)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        assert any(n.startswith("res_layers.0") for n in trainable) is expect_block0
        # Whatever is frozen, the value head always trains.
        assert any(n.startswith("fc_value2") for n in trainable)
        for i in range(freeze):
            assert not any(n.startswith(f"res_layers.{i}.") for n in trainable)

    def test_freeze_blocks_shrinks_the_trainable_count_monotonically(self, model):
        counts = [sum(p.numel() for p in configure_grads(model, freeze_blocks=f))
                  for f in range(5)]
        assert counts == sorted(counts, reverse=True)
        assert counts[4] == 33293  # all blocks frozen -> value head only

    def test_frozen_batchnorm_stays_in_eval_mode(self, model):
        set_train_mode(model, freeze_blocks=2)
        assert not model.res_layers[0][1].training   # frozen block BN
        assert model.res_layers[2][1].training       # trainable block BN
        assert not model.bn_policy.training          # policy head never trains
        assert model.bn_value.training

    def test_trainable_modules_never_include_the_policy_head(self, model):
        for freeze in range(5):
            mods = trainable_modules(model, freeze)
            for name in POLICY_HEAD_MODULES:
                assert getattr(model, name) not in mods


class TestTwoNetSearch:
    """MCTS must take priors from one net and the value from the other."""

    def test_expand_uses_the_value_model_for_the_leaf_value(self, model):
        torch.manual_seed(1)
        other = ChessModel(verbose=False)
        board = chess.Board()
        model.eval(), other.eval()

        priors, v_single = _single_evaluator(model, DEVICE, 1.0)(board, True)
        node_single = _Node()
        _expand_with(node_single, priors)
        priors, v_split = _single_evaluator(model, DEVICE, 1.0, value_model=other)(board, True)
        node_split = _Node()
        _expand_with(node_split, priors)

        assert v_single != v_split                     # value came from `other`
        assert node_single.children.keys() == node_split.children.keys()
        for move in node_single.children:              # priors still from `model`
            assert node_single.children[move].p == node_split.children[move].p

    def test_value_model_none_is_unchanged_behaviour(self, model):
        board = chess.Board()
        model.eval()
        a = _single_evaluator(model, DEVICE, 1.0)(board, True)[1]
        b = _single_evaluator(model, DEVICE, 1.0, value_model=None)(board, True)[1]
        assert a == b

    def test_run_search_threads_the_value_model_through(self, model):
        torch.manual_seed(2)
        other = ChessModel(verbose=False)
        model.eval(), other.eval()
        board = chess.Board()
        root_a = run_search(model, board, DEVICE, num_simulations=8)
        root_b = run_search(model, board, DEVICE, num_simulations=8,
                            value_model=other)
        qs_a = {m: e.q for m, e in root_a.children.items()}
        qs_b = {m: e.q for m, e in root_b.children.items()}
        assert qs_a != qs_b  # different leaf values reach the root


class TestTrainEndToEnd:
    def _run(self, tmp_path, model, **kw):
        csv = tmp_path / "value_data.csv"
        write_learnable_csv(csv, random_fens(600, seed=21))
        ckpt = tmp_path / "model_5.pth"
        torch.save(model.state_dict(), ckpt)
        params = dict(run_name="default", csv_path=str(csv), model_path=str(ckpt),
                      out_path=str(tmp_path / "vnet" / "model_5_vnet.pth"),
                      device="cpu", batch=64, max_epochs=6, patience=100, seed=0)
        params.update(kw)
        return train(**params), ckpt

    def test_policy_head_survives_trunk_training(self, tmp_path, model):
        report, ckpt = self._run(tmp_path, model)
        assert report["best_epoch"] > 0
        assert report["trainable_params"] == 342029

        base = torch.load(ckpt, weights_only=True)
        tuned = torch.load(report["out_path"], weights_only=True)
        # The policy head is bit-identical...
        policy_keys = [k for k in base if k.split(".")[0] in POLICY_HEAD_MODULES]
        assert policy_keys
        for key in policy_keys:
            assert torch.equal(base[key], tuned[key]), f"policy {key} moved"
        # ...while the trunk genuinely moved (that is the whole point).
        assert not torch.equal(base["res_layers.0.0.weight"],
                               tuned["res_layers.0.0.weight"])
        assert not torch.equal(base["conv_input.weight"], tuned["conv_input.weight"])

    def test_freeze_blocks_prefix_is_bit_identical(self, tmp_path, model):
        report, ckpt = self._run(tmp_path, model, freeze_blocks=2,
                                 out_path=str(tmp_path / "vnet" / "fb2.pth"))
        base = torch.load(ckpt, weights_only=True)
        tuned = torch.load(report["out_path"], weights_only=True)
        for key in base:
            head = key.split(".")[0]
            frozen = (head in ("conv_input", "bn_input")
                      or (head == "res_layers" and int(key.split(".")[1]) < 2))
            if frozen:
                assert torch.equal(base[key], tuned[key]), f"frozen {key} moved"
        assert not torch.equal(base["res_layers.3.0.weight"],
                               tuned["res_layers.3.0.weight"])
        assert report["freeze_blocks"] == 2
        assert report["trainable_params"] < 342029

    def test_holdout_improves_and_report_records_the_overfit_signal(self, tmp_path, model):
        report, _ = self._run(tmp_path, model)
        assert report["holdout_mse_after"] < report["holdout_mse_before"]
        # Both curves are recorded so a rising holdout beside a falling train
        # MSE is visible after the fact, not only in the console.
        assert len(report["train_mse_per_epoch"]) == len(report["holdout_mse_per_epoch"])
        assert report["samples_per_param"] > 0

    def test_refuses_to_overwrite(self, tmp_path, model):
        self._run(tmp_path, model)
        with pytest.raises(FileExistsError):
            self._run(tmp_path, model)

    def test_refuses_to_write_into_saved_models(self, tmp_path, model):
        with pytest.raises(ValueError, match="saved_models"):
            self._run(tmp_path, model,
                      out_path=str(tmp_path / "saved_models" / "model_9.pth"))
