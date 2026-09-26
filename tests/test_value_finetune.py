"""Tests for chess_engine/value_finetune.py (value-head-only fine-tune)."""

import random

import chess
import pytest
import torch

import numpy as np

from chess_engine.model.model import ChessModel, value_head_shape
from chess_engine.value_finetune import (
    STATE_CACHE_SUFFIX,
    VALUE_HEAD_MODULES,
    _assert_safe_out_path,
    encode_states,
    finetune,
    freeze_all_but_value_head,
    frozen_state,
    gather_batch,
    is_holdout,
    load_base_model,
    open_states,
    ply_from_fen,
    set_finetune_mode,
    split_indices,
    verify_frozen_unchanged,
)

from play import load_model

DEVICE = torch.device("cpu")


def random_fens(n, seed=0, max_plies=60):
    """Distinct positions from random legal play (valid, varied plies)."""
    rng = random.Random(seed)
    fens, board = [], chess.Board()
    while len(fens) < n:
        if board.is_game_over() or board.ply() >= max_plies:
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        fens.append(board.fen())
    return fens


def write_csv(path, fens, seed=0):
    rng = random.Random(seed)
    with open(path, "w") as fp:
        for fen in fens:
            fp.write(f"{fen},{rng.choice([-1.0, 0.0, 1.0])}\n")


def material_z(fen):
    """Learnable label: +1 when side-to-move has at least as many pieces.

    Random z can't beat the untouched base head on holdout, so best-checkpoint
    selection would (correctly) keep the base head; a signal the net can read
    off the piece planes makes the fine-tune visibly improve and the head move.
    """
    board = chess.Board(fen)
    n_stm = sum(1 for p in board.piece_map().values() if p.color == board.turn)
    n_opp = len(board.piece_map()) - n_stm
    return 1.0 if n_stm >= n_opp else -1.0


def write_learnable_csv(path, fens):
    with open(path, "w") as fp:
        for fen in fens:
            fp.write(f"{fen},{material_z(fen)}\n")


@pytest.fixture()
def model():
    torch.manual_seed(0)
    return ChessModel(verbose=False)


class TestFreeze:
    def test_only_value_head_trainable(self, model):
        head_params = freeze_all_but_value_head(model)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        assert trainable  # something must train
        for name in trainable:
            assert any(name.startswith(m + ".") for m in VALUE_HEAD_MODULES)
        expected = sum(p.numel() for m in VALUE_HEAD_MODULES
                       for p in getattr(model, m).parameters())
        assert sum(p.numel() for p in head_params) == expected

    def test_finetune_mode_bn_states(self, model):
        freeze_all_but_value_head(model)
        set_finetune_mode(model)
        assert model.bn_value.training          # head BN adapts
        assert not model.bn_input.training      # trunk BN stats frozen
        assert not model.res_layers[0].training
        assert not model.bn_policy.training

    def test_verify_frozen_detects_drift(self, model):
        freeze_all_but_value_head(model)
        before = frozen_state(model)
        verify_frozen_unchanged(model, before)  # clean pass
        with torch.no_grad():
            model.conv_input.weight[0, 0, 0, 0] += 1.0
        with pytest.raises(RuntimeError, match="conv_input"):
            verify_frozen_unchanged(model, before)


class TestSplit:
    def test_deterministic(self):
        fens = random_fens(300, seed=1)
        assert split_indices(fens) == split_indices(fens)

    def test_counter_variants_land_together(self):
        # Same position, different move counters == same model input.
        base = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
        assert is_holdout(f"{base} 0 1") == is_holdout(f"{base} 7 42")

    def test_split_is_roughly_the_target_fraction(self):
        fens = random_fens(4000, seed=2)
        train, hold = split_indices(fens)
        assert len(train) + len(hold) == len(fens)
        assert 0.01 < len(hold) / len(fens) < 0.10


class TestStateCache:
    def test_cache_is_lossless_vs_direct_encoding(self, tmp_path):
        fens = random_fens(50, seed=11)
        csv = tmp_path / "values.csv"
        write_csv(csv, fens)
        states = open_states(fens, str(csv))
        direct = encode_states(fens)
        assert states.dtype == np.int8
        assert torch.equal(torch.from_numpy(np.asarray(states)).float(), direct)

    def test_gather_batch_matches_direct_rows(self, tmp_path):
        fens = random_fens(40, seed=12)
        csv = tmp_path / "values.csv"
        write_csv(csv, fens)
        states = open_states(fens, str(csv))
        direct = encode_states(fens)
        idx = np.array([7, 3, 31, 12])
        x, order = gather_batch(states, idx)
        # order is idx sorted; rows must correspond to order, not idx.
        assert list(order) == sorted(idx)
        assert torch.equal(x, direct[torch.tensor(order)])

    def test_cache_reused_when_data_unchanged(self, tmp_path):
        fens = random_fens(30, seed=13)
        csv = tmp_path / "values.csv"
        write_csv(csv, fens)
        cache = tmp_path / ("values" + STATE_CACHE_SUFFIX)
        open_states(fens, str(csv))
        first_mtime = cache.stat().st_mtime_ns
        open_states(fens, str(csv))
        assert cache.stat().st_mtime_ns == first_mtime  # not rebuilt

    def test_cache_rebuilt_when_csv_changes(self, tmp_path):
        fens = random_fens(30, seed=14)
        csv = tmp_path / "values.csv"
        write_csv(csv, fens)
        states = open_states(fens, str(csv))
        assert states.shape[0] == 30
        more = random_fens(45, seed=15)
        write_csv(csv, more)
        rebuilt = open_states(more, str(csv))
        assert rebuilt.shape[0] == 45
        assert torch.equal(torch.from_numpy(np.asarray(rebuilt)).float(),
                           encode_states(more))

    def test_unstamped_cache_is_rebuilt(self, tmp_path):
        # A build killed partway leaves data with no meta stamp; it must not
        # be trusted.
        fens = random_fens(20, seed=16)
        csv = tmp_path / "values.csv"
        write_csv(csv, fens)
        open_states(fens, str(csv))
        meta = tmp_path / ("values" + STATE_CACHE_SUFFIX + ".json")
        meta.unlink()
        states = open_states(fens, str(csv))
        assert meta.exists()
        assert torch.equal(torch.from_numpy(np.asarray(states)).float(),
                           encode_states(fens))


class TestPlyFromFen:
    def test_known_positions(self):
        assert ply_from_fen(chess.Board().fen()) == 0
        board = chess.Board()
        for uci in ("e2e4", "e7e5", "g1f3"):
            board.push_uci(uci)
        assert ply_from_fen(board.fen()) == 3


class TestSavePathSafety:
    def test_rejects_saved_models_dir(self, tmp_path):
        bad = tmp_path / "checkpoint" / "saved_models" / "model_1_vft.pth"
        with pytest.raises(ValueError, match="saved_models"):
            _assert_safe_out_path(str(bad))

    def test_accepts_value_finetune_dir(self, tmp_path):
        _assert_safe_out_path(str(tmp_path / "value_finetune" / "m.pth"))

    def test_rejects_symlink_into_saved_models(self, tmp_path):
        target = tmp_path / "checkpoint" / "saved_models"
        target.mkdir(parents=True)
        link = tmp_path / "innocent_dir"
        link.symlink_to(target)
        with pytest.raises(ValueError, match="saved_models"):
            _assert_safe_out_path(str(link / "model_1_vft.pth"))

    def test_rejects_case_variant(self, tmp_path):
        bad = tmp_path / "SAVED_MODELS" / "model_1_vft.pth"
        with pytest.raises(ValueError, match="saved_models"):
            _assert_safe_out_path(str(bad))

    def test_finetune_refuses_before_any_work(self, tmp_path, model):
        csv = tmp_path / "values.csv"
        write_csv(csv, random_fens(10))
        ckpt = tmp_path / "model_1.pth"
        torch.save(model.state_dict(), ckpt)
        bad = tmp_path / "saved_models" / "model_1_vft.pth"
        with pytest.raises(ValueError, match="saved_models"):
            finetune(run_name="default", csv_path=str(csv),
                     model_path=str(ckpt), out_path=str(bad), device="cpu")


class TestMetaGuard:
    def test_missing_recorded_model_raises(self, tmp_path, model):
        csv = tmp_path / "values.csv"
        write_csv(csv, random_fens(10))
        (tmp_path / "values.meta.json").write_text(
            '{"model_path": "/nonexistent/model_1.pth"}')
        with pytest.raises(FileNotFoundError, match="nonexistent"):
            finetune(run_name="default", csv_path=str(csv), device="cpu",
                     out_path=str(tmp_path / "out.pth"))

    def test_mixed_provenance_csv_rejected(self, tmp_path, model):
        # Sidecar describes fewer lines than the CSV holds: appended data
        # from another generator invocation (possibly another checkpoint).
        csv = tmp_path / "values.csv"
        write_csv(csv, random_fens(10))
        ckpt = tmp_path / "model_1.pth"
        torch.save(model.state_dict(), ckpt)
        import json
        (tmp_path / "values.meta.json").write_text(json.dumps({
            "model_path": str(ckpt),
            "samples_merged": 4,
            "total_lines_in_csv": 10,
        }))
        with pytest.raises(ValueError, match="several generator invocations"):
            finetune(run_name="default", csv_path=str(csv), device="cpu",
                     out_path=str(tmp_path / "out.pth"))
        # An explicit --model bypasses the sidecar entirely.
        finetune(run_name="default", csv_path=str(csv), model_path=str(ckpt),
                 device="cpu", out_path=str(tmp_path / "out.pth"),
                 max_epochs=1, batch=4)


class TestFinetuneEndToEnd:
    def test_smoke_trains_head_only_and_loss_decreases(self, tmp_path, model):
        torch.manual_seed(0)
        csv = tmp_path / "values.csv"
        write_learnable_csv(csv, random_fens(600, seed=3))
        ckpt = tmp_path / "model_7.pth"
        torch.save(model.state_dict(), ckpt)
        out = tmp_path / "value_finetune" / "model_7_vft.pth"

        report = finetune(run_name="default", csv_path=str(csv),
                          model_path=str(ckpt), out_path=str(out),
                          device="cpu", batch=64, max_epochs=6,
                          patience=100, seed=0)

        # Train loss decreases: the head is actually learning.
        curve = report["train_mse_per_epoch"]
        assert curve[-1] < curve[0]
        # Learnable labels: the fine-tuned head must beat the base head.
        assert report["holdout_mse_after"] < report["holdout_mse_before"]
        assert report["best_epoch"] >= 1

        # Saved checkpoint: frozen tensors bit-identical to the base, value
        # head actually changed, and it loads into a fresh model.
        base = torch.load(ckpt, weights_only=True)
        tuned = torch.load(out, weights_only=True)
        assert set(base) == set(tuned)
        head_changed = False
        for k in base:
            if any(k.startswith(m + ".") for m in VALUE_HEAD_MODULES):
                head_changed |= not torch.equal(base[k], tuned[k])
            else:
                assert torch.equal(base[k], tuned[k]), f"frozen {k} changed"
        assert head_changed
        ChessModel(verbose=False).load_state_dict(tuned)

        # Report sidecar exists next to the checkpoint.
        assert (tmp_path / "value_finetune" / "model_7_vft.report.json").exists()

    def test_policy_output_unchanged_after_finetune(self, tmp_path, model):
        torch.manual_seed(0)
        csv = tmp_path / "values.csv"
        write_learnable_csv(csv, random_fens(300, seed=4))
        ckpt = tmp_path / "model_3.pth"
        torch.save(model.state_dict(), ckpt)
        out = tmp_path / "value_finetune" / "model_3_vft.pth"
        finetune(run_name="default", csv_path=str(csv), model_path=str(ckpt),
                 out_path=str(out), device="cpu", batch=32, max_epochs=4,
                 patience=100, seed=0)

        from chess_engine.utils.state import createStateObj
        x = createStateObj(chess.Board()).unsqueeze(0)
        base_model = ChessModel(verbose=False)
        base_model.load_state_dict(torch.load(ckpt, weights_only=True))
        tuned_model = ChessModel(verbose=False)
        tuned_model.load_state_dict(torch.load(out, weights_only=True))
        base_model.eval(), tuned_model.eval()
        with torch.no_grad():
            p_base, v_base = base_model(x)
            p_tuned, v_tuned = tuned_model(x)
        assert torch.equal(p_base, p_tuned)      # policy bit-identical
        assert not torch.equal(v_base, v_tuned)  # value head retrained


class TestValueHeadGeometry:
    """--value-channels/--value-hidden rebuild the head without touching the trunk."""

    def test_shape_read_back_from_checkpoint(self):
        wide = ChessModel(verbose=False, value_channels=32, value_hidden=256)
        assert value_head_shape(wide.state_dict()) == (32, 256)
        assert value_head_shape(ChessModel(verbose=False).state_dict()) == (4, 128)

    def test_default_geometry_matches_legacy_head(self):
        default = ChessModel(verbose=False)
        assert default.conv_value.out_channels == 4
        assert default.fc_value1.in_features == 8 * 8 * 4
        assert default.fc_value1.out_features == 128
        assert sum(p.numel() for p in default.parameters()) == 383830

    def test_load_base_model_warm_start_keeps_head(self, tmp_path, model):
        ckpt = tmp_path / "model_3.pth"
        torch.save(model.state_dict(), ckpt)
        loaded, reinit, channels, hidden = load_base_model(str(ckpt))
        assert (reinit, channels, hidden) == (False, 4, 128)
        for key, tensor in model.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], tensor)

    def test_load_base_model_reinit_keeps_trunk_replaces_head(self, tmp_path, model):
        ckpt = tmp_path / "model_3.pth"
        torch.save(model.state_dict(), ckpt)
        loaded, reinit, channels, hidden = load_base_model(
            str(ckpt), value_channels=32, value_hidden=256)
        assert (reinit, channels, hidden) == (True, 32, 256)
        # Trunk and policy head loaded verbatim...
        for key, tensor in model.state_dict().items():
            if key.split(".")[0] not in VALUE_HEAD_MODULES:
                assert torch.equal(loaded.state_dict()[key], tensor)
        # ...and the head is the new, wider, randomly initialised one.
        assert loaded.conv_value.out_channels == 32
        assert loaded.fc_value1.in_features == 8 * 8 * 32
        assert loaded.fc_value1.out_features == 256

    def test_same_size_reinit_replaces_every_head_tensor(self, tmp_path, model):
        """The 4/128 control must get FRESH weights for the WHOLE head, else it
        re-measures the warm-started head and size is confounded with init.

        Checking one tensor would pass even if the rest were inherited, so
        compare every value-head entry against both the checkpoint's head (must
        differ) and a same-seed fresh constructor (must match exactly)."""
        ckpt = tmp_path / "model_3.pth"
        torch.save(model.state_dict(), ckpt)
        torch.manual_seed(123)
        loaded, reinit, _, _ = load_base_model(
            str(ckpt), value_channels=4, value_hidden=128)
        assert reinit
        torch.manual_seed(123)
        fresh = ChessModel(verbose=False, value_channels=4, value_hidden=128)
        head_keys = [k for k in loaded.state_dict() if k.split(".")[0] in VALUE_HEAD_MODULES]
        assert head_keys
        base_sd, loaded_sd, fresh_sd = model.state_dict(), loaded.state_dict(), fresh.state_dict()
        # Every head tensor must equal the same-seed fresh init...
        for key in head_keys:
            assert torch.equal(loaded_sd[key], fresh_sd[key]), f"{key} not the seeded init"
        # ...and every RANDOMLY initialised one must differ from the checkpoint.
        # BN affine params (weight=1, bias=0) and running stats are constants at
        # init, so they legitimately match and are excluded.
        random_keys = [k for k in head_keys if k.endswith(".weight")
                       and not k.startswith("bn_")]
        assert len(random_keys) == 3  # conv_value, fc_value1, fc_value2
        for key in random_keys:
            assert not torch.equal(loaded_sd[key], base_sd[key]), f"{key} inherited"

    def test_reinit_is_reproducible_across_rebuilds(self, tmp_path, model):
        ckpt = tmp_path / "model_3.pth"
        torch.save(model.state_dict(), ckpt)
        torch.manual_seed(7)
        a, _, _, _ = load_base_model(str(ckpt), value_channels=32, value_hidden=256)
        torch.manual_seed(7)
        b, _, _, _ = load_base_model(str(ckpt), value_channels=32, value_hidden=256)
        for key, tensor in a.state_dict().items():
            assert torch.equal(tensor, b.state_dict()[key]), key

    def test_missing_trunk_key_fails_closed(self, tmp_path, model):
        """A trunk key that fails to load must raise, not leave it random —
        strict=False would otherwise silently break the frozen-trunk premise."""
        sd = model.state_dict()
        del sd["bn_input.running_mean"]
        ckpt = tmp_path / "model_3.pth"
        torch.save(sd, ckpt)
        with pytest.raises(RuntimeError, match="uninitialised"):
            load_base_model(str(ckpt), value_channels=32, value_hidden=256)

    def test_wide_head_finetune_saves_loadable_checkpoint(self, tmp_path, model):
        """End to end: wider head trains, saves, and round-trips through the
        loader match.py uses — otherwise the arena cannot score it."""
        csv = tmp_path / "values.csv"
        write_learnable_csv(csv, random_fens(1200, seed=7))
        ckpt = tmp_path / "model_3.pth"
        torch.save(model.state_dict(), ckpt)
        report = finetune(run_name="default", csv_path=str(csv),
                          model_path=str(ckpt),
                          out_path=str(tmp_path / "vft" / "model_3_wide.pth"),
                          device="cpu", batch=32, max_epochs=30, patience=100,
                          seed=0, value_channels=32, value_hidden=256)
        assert report["head_reinit"] is True
        assert (report["value_channels"], report["value_hidden"]) == (32, 256)
        assert report["head_params"] == 32 * 64 + 32 + 2 * 32 + (2048 * 256 + 256) + 257

        # The saved head must be a TRAINED one, not the random starting point.
        assert report["best_epoch"] > 0

        tuned = load_model(report["out_path"], torch.device("cpu"))
        assert tuned.conv_value.out_channels == 32

        # Invariant 1, checked over every frozen tensor including BN buffers,
        # not just one board's policy output.
        base_sd, tuned_sd = model.state_dict(), tuned.state_dict()
        frozen = [k for k in base_sd if k.split(".")[0] not in VALUE_HEAD_MODULES]
        assert len(frozen) > 50
        for key in frozen:
            assert torch.equal(base_sd[key], tuned_sd[key]), f"frozen {key} moved"

        from chess_engine.utils.state import createStateObj
        x = createStateObj(chess.Board()).unsqueeze(0)
        model.eval()
        with torch.no_grad():
            p_base, _ = model(x)
            p_tuned, _ = tuned(x)
        assert torch.equal(p_base, p_tuned)  # trunk+policy still untouched

    def test_refuses_to_overwrite_existing_result(self, tmp_path, model):
        csv = tmp_path / "values.csv"
        write_learnable_csv(csv, random_fens(400, seed=11))
        ckpt = tmp_path / "model_3.pth"
        torch.save(model.state_dict(), ckpt)
        out = tmp_path / "vft" / "model_3_wide.pth"
        kwargs = dict(run_name="default", csv_path=str(csv), model_path=str(ckpt),
                      out_path=str(out), device="cpu", batch=32, max_epochs=3,
                      patience=100, seed=0, value_channels=32, value_hidden=256)
        finetune(**kwargs)
        with pytest.raises(FileExistsError):
            finetune(**kwargs)
        finetune(**kwargs, overwrite=True)  # explicit opt-in still works

    def test_default_out_path_tags_head_geometry(self, tmp_path, model, monkeypatch):
        """A re-initialised head must not overwrite the warm-started run's file."""
        import chess_engine.utils.run_config as rc
        monkeypatch.setattr(rc, "run_dir", lambda name=None: str(tmp_path))
        csv = tmp_path / "value_data.csv"
        write_learnable_csv(csv, random_fens(120, seed=8))
        ckpt = tmp_path / "model_9.pth"
        torch.save(model.state_dict(), ckpt)
        report = finetune(run_name="default", csv_path=str(csv),
                          model_path=str(ckpt), device="cpu", batch=32,
                          max_epochs=1, patience=100, seed=0,
                          value_channels=32, value_hidden=256)
        assert report["out_path"].endswith("model_9_vft_c32h256.pth")

    def test_refuses_to_save_an_untrained_random_head(self, tmp_path, model):
        """If no epoch beats the random init, the "best" head IS that random
        head; saving it as a fine-tune result would be a silent null run.

        Driven by max_epochs=0 rather than bad labels: a random head improves
        on its first epoch just by regressing toward the label mean, so no
        choice of data reliably reproduces the condition."""
        csv = tmp_path / "values.csv"
        write_learnable_csv(csv, random_fens(200, seed=13))
        ckpt = tmp_path / "model_3.pth"
        torch.save(model.state_dict(), ckpt)
        with pytest.raises(RuntimeError, match="randomly initialised head"):
            finetune(run_name="default", csv_path=str(csv), model_path=str(ckpt),
                     out_path=str(tmp_path / "vft" / "m.pth"), device="cpu",
                     batch=32, max_epochs=0, patience=100, seed=0,
                     value_channels=32, value_hidden=256)
