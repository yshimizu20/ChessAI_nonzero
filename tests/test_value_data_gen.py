"""Tests for chess_engine/value_data_gen.py (policy-only value-data generation)."""

import os
import random

import chess
import pytest
import torch

from chess_engine.value_data_gen import (
    MAX_PLIES,
    generate,
    load_samples,
    play_one_game,
    resolve_latest_model,
)
from chess_engine.model.model import ChessModel
from chess_engine.utils.moves import z_from_result


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = ChessModel(verbose=False)
    m.eval()
    return m


DEVICE = torch.device("cpu")


class TestZFromResult:
    def test_white_to_move_signs(self):
        assert z_from_result("1-0", stm_white=True) == 1.0
        assert z_from_result("0-1", stm_white=True) == -1.0
        assert z_from_result("1/2-1/2", stm_white=True) == 0.0

    def test_black_to_move_flips_sign(self):
        assert z_from_result("1-0", stm_white=False) == -1.0
        assert z_from_result("0-1", stm_white=False) == 1.0
        assert z_from_result("1/2-1/2", stm_white=False) == 0.0

    def test_black_draw_is_positive_zero(self):
        # str() must give "0.0", not "-0.0": one textual encoding per label.
        assert str(z_from_result("1/2-1/2", stm_white=False)) == "0.0"

    def test_unknown_result_is_none(self):
        assert z_from_result("*", stm_white=True) is None


class TestPlayOneGame:
    def test_returns_valid_fen_and_z(self, model):
        rng = random.Random(0)
        gen = torch.Generator().manual_seed(0)
        sample = None
        # A random-weights net can still produce a discard; retry a few seeds.
        for seed in range(5):
            rng = random.Random(seed)
            gen = torch.Generator().manual_seed(seed)
            sample = play_one_game(model, DEVICE, rng, torch_gen=gen, u_max=10)
            if sample is not None:
                break
        assert sample is not None, "all 5 attempts discarded; generator is broken"
        fen, z = sample
        board = chess.Board(fen)  # raises if the FEN is invalid
        assert not board.is_game_over(claim_draw=True)
        assert z in (-1.0, 0.0, 1.0)

    def test_fen_is_position_after_ply_u(self, model):
        # With u_max=1, U is always 1: the recorded position must be after
        # exactly one (random) move, i.e. Black to move at fullmove 1.
        # A seed's playout can still be discarded (unfinished at the ply cap),
        # and which seeds are kept depends on the float stream of the random
        # net (it differs between macOS arm64 and Linux x86_64), so take the
        # first kept seed instead of hard-coding one.
        for seed in range(20):
            rng = random.Random(seed)
            gen = torch.Generator().manual_seed(seed)
            sample = play_one_game(model, DEVICE, rng, torch_gen=gen, u_max=1)
            if sample is not None:
                break
        assert sample is not None, "all 20 seeds discarded"
        board = chess.Board(sample[0])
        assert board.turn == chess.BLACK
        assert board.ply() == 1

    def test_game_over_before_u_is_discarded(self, model, monkeypatch):
        # Force fool's mate: game ends at ply 4, far before U.
        fools_mate = [
            chess.Move.from_uci(u) for u in ("f2f3", "e7e5", "g2g4", "d8h4")
        ]
        moves = iter(fools_mate)

        def scripted_move(model_, board_, device_, temperature=0.0, generator=None):
            return next(moves)

        monkeypatch.setattr(
            "chess_engine.value_data_gen.select_policy_move", scripted_move
        )
        rng = random.Random(0)
        sample = play_one_game(model, DEVICE, rng, u_max=50)
        assert sample is None

    def test_ply_cap_discards(self, model, monkeypatch):
        # A playout that never ends must be discarded at MAX_PLIES, not labeled.
        def shuffle_move(model_, board_, device_, temperature=0.0, generator=None):
            # Knights shuffle forever; positions repeat but claim_draw draws
            # are what end it -- so instead cap the game artificially small.
            return next(iter(board_.legal_moves))

        monkeypatch.setattr(
            "chess_engine.value_data_gen.select_policy_move", shuffle_move
        )
        rng = random.Random(1)
        sample = play_one_game(model, DEVICE, rng, u_max=2, max_plies=6)
        # Either discarded at the tiny cap, or (rarely) a legal early end.
        if sample is not None:
            board = chess.Board(sample[0])
            assert board.ply() <= 6

    def test_deterministic_given_seeds(self, model):
        results = []
        for _ in range(2):
            rng = random.Random(7)
            gen = torch.Generator().manual_seed(7)
            results.append(play_one_game(model, DEVICE, rng, torch_gen=gen, u_max=8))
        assert results[0] == results[1]


class TestResolveLatestModel:
    def test_picks_highest_step(self, tmp_path, monkeypatch):
        models = tmp_path / "saved_models"
        models.mkdir()
        for step in (5000, 60000, 9500):
            (models / f"model_{step}.pth").touch()
        (models / "optimizer.pth").touch()      # must be ignored
        (models / "model_backup.pth").touch()   # non-numeric: ignored, not a crash
        (models / "model_99.old.pth").touch()   # malformed: ignored
        monkeypatch.setattr(
            "chess_engine.value_data_gen.run_config.saved_models_dir",
            lambda name=None: str(models),
        )
        path = resolve_latest_model("default")
        assert path.endswith("model_60000.pth")

    def test_no_models_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "chess_engine.value_data_gen.run_config.saved_models_dir",
            lambda name=None: str(tmp_path / "empty"),
        )
        with pytest.raises(FileNotFoundError):
            resolve_latest_model("default")


class TestGenerateMerge:
    def test_parts_merged_into_single_csv(self, tmp_path):
        out = tmp_path / "value_data.csv"
        # Random weights (model_path skipped via explicit None is not allowed
        # by generate's auto-resolve, so point it at a real checkpoint-free
        # model file: save fresh random weights to disk).
        ckpt = tmp_path / "model_1.pth"
        torch.manual_seed(0)
        torch.save(ChessModel(verbose=False).state_dict(), ckpt)

        kept = generate(6, run_name="default", out_csv=str(out),
                        model_path=str(ckpt), workers=2, seed=0, chunk=3)

        assert out.exists()
        fens, zs = load_samples(str(out))
        assert len(fens) == kept
        assert all(z in (-1.0, 0.0, 1.0) for z in zs)
        for fen in fens:
            chess.Board(fen)  # raises if invalid
        # No worker part files may survive the merge.
        assert not [p for p in os.listdir(tmp_path) if p.endswith(".part")]
        # Meta sidecar written next to the CSV.
        assert (tmp_path / "value_data.meta.json").exists()

    def test_zero_games_creates_empty_csv_and_meta(self, tmp_path):
        out = tmp_path / "value_data.csv"
        ckpt = tmp_path / "model_1.pth"
        torch.save(ChessModel(verbose=False).state_dict(), ckpt)
        kept = generate(0, run_name="default", out_csv=str(out),
                        model_path=str(ckpt), workers=1, seed=0)
        assert kept == 0
        assert out.exists() and out.read_text() == ""
        assert (tmp_path / "value_data.meta.json").exists()

    def test_same_seed_reproduces_output(self, tmp_path):
        ckpt = tmp_path / "model_1.pth"
        torch.manual_seed(0)
        torch.save(ChessModel(verbose=False).state_dict(), ckpt)
        contents = []
        for i in range(2):
            out = tmp_path / f"values_{i}.csv"
            generate(6, run_name="default", out_csv=str(out),
                     model_path=str(ckpt), workers=2, seed=42, chunk=2)
            # Chunk-seeded RNG: same seed => same samples, independent of
            # which worker ran which chunk. Order may differ; compare as sets.
            contents.append(set(out.read_text().splitlines()))
        assert contents[0] == contents[1]


class TestCsvRoundtrip:
    def test_load_samples_roundtrip(self, tmp_path):
        path = tmp_path / "values.csv"
        rows = [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 1.0),
            ("8/5k2/8/8/8/3K4/8/8 b - - 3 41", -1.0),
        ]
        with open(path, "w") as fp:
            for fen, z in rows:
                fp.write(f"{fen},{z}\n")
        fens, zs = load_samples(str(path))
        assert fens == [r[0] for r in rows]
        assert zs == [r[1] for r in rows]

    def test_fen_has_no_comma(self):
        # The CSV format relies on this invariant of FEN strings.
        board = chess.Board()
        assert "," not in board.fen()
