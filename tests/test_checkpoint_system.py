"""
Checkpoint system: save/load of training state alongside the PGN position.
"""
import inspect
import os

import torch

from chess_engine.utils.dataloader import DataLoaderCluster


def test_save_checkpoint_accepts_the_training_state():
    params = list(inspect.signature(DataLoaderCluster.save_checkpoint).parameters)
    assert params == ["self", "optimizer", "scheduler", "scaler", "step"]


def test_cluster_keeps_the_loaded_training_checkpoint():
    assert "self.training_checkpoint" in inspect.getsource(DataLoaderCluster.__init__)


def test_checkpoint_round_trip_restores_the_learning_rate(tmp_path):
    """A checkpoint shaped like DataLoaderCluster's restores the decayed LR."""
    model = torch.nn.Linear(10, 10)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5000, gamma=0.5)
    for _ in range(7000):                       # one decay, at step 5000
        scheduler.step()
    path = tmp_path / "checkpoint.log"
    torch.save({
        "pgn_idx": 0,
        "pgn_file": "test_file.pgn",
        "pgn_position": 12345,
        "game_count": 100,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": None,
        "step": 7000,
    }, path)

    loaded = torch.load(path, weights_only=False)
    required = ["pgn_idx", "pgn_file", "pgn_position", "game_count",
                "optimizer_state_dict", "scheduler_state_dict", "step"]
    assert [k for k in required if k not in loaded] == []

    new_optimizer = torch.optim.Adam(torch.nn.Linear(10, 10).parameters(), lr=1e-3)
    new_scheduler = torch.optim.lr_scheduler.StepLR(new_optimizer, step_size=5000, gamma=0.5)
    new_optimizer.load_state_dict(loaded["optimizer_state_dict"])
    new_scheduler.load_state_dict(loaded["scheduler_state_dict"])
    assert abs(new_scheduler.get_last_lr()[0] - 1e-3 * 0.5) < 1e-10


# --- H6: every checkpoint artifact must land in one resolved directory --------
#
# DataLoaderCluster.__init__ globs data/training, which does not exist on CI, so
# the cluster is built without __init__ exactly as tests/test_dataloader_eof.py
# does.

from pathlib import Path

import pytest

from chess_engine.utils.dataloader import DataLoader


def _cluster_writing_to(directory, pgn_path):
    cluster = DataLoaderCluster.__new__(DataLoaderCluster)
    cluster.run_name = "default"
    cluster.training_mode = True
    cluster.loaders = [DataLoader(str(pgn_path), training_mode=True)]
    cluster.idx = 0
    cluster._buf = ([], [], [], [])
    cluster._empty_refills = 0
    cluster.checkpoint_file = os.path.join(str(directory), "pgn_checkpoint.log")
    return cluster


def test_save_checkpoint_writes_every_artifact_to_the_resolved_dir(tmp_path, monkeypatch):
    """
    H6: optimizer/scheduler/scaler state must follow pgn_checkpoint.log's directory.

    Previously these were hardcoded to 'checkpoint/', so an --err-checkpoint run
    read its state from error_checkpoint/ but wrote it back to checkpoint/,
    silently overwriting the main run's optimizer.

    chdir into tmp_path first. The regression this guards against writes to a
    cwd-relative 'checkpoint/optimizer.pth', so running from the repo root would
    make the test destroy the real training checkpoint before failing. The decoy
    directory below also gives the leak assertion something to detect on a fresh
    clone, where the real checkpoint/ (gitignored) does not exist at all.
    """
    monkeypatch.chdir(tmp_path)
    decoy = tmp_path / "checkpoint"
    decoy.mkdir()

    pgn = tmp_path / "tiny.pgn"
    pgn.write_text('[Result "1-0"]\n\n1. e4 1-0\n\n')
    target = tmp_path / "error_checkpoint"
    target.mkdir()

    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10)

    cluster = _cluster_writing_to(target, pgn)
    cluster.save_checkpoint(optimizer=optimizer, scheduler=scheduler, step=42)
    cluster.loaders[0].fp.close()

    landed = set(os.listdir(target))
    assert {"pgn_checkpoint.log", "optimizer.pth", "scheduler.pth"} <= landed, landed

    # Nothing may leak into the default directory.
    leaked = sorted(os.listdir(decoy))
    assert leaked == [], f"leaked into checkpoint/: {leaked}"


def test_save_checkpoint_creates_a_missing_target_dir(tmp_path):
    """The resolved directory is created rather than assumed to exist."""
    pgn = tmp_path / "tiny.pgn"
    pgn.write_text('[Result "1-0"]\n\n1. e4 1-0\n\n')
    target = tmp_path / "not_created_yet"          # deliberately absent

    cluster = _cluster_writing_to(target, pgn)
    cluster.save_checkpoint(step=1)
    cluster.loaders[0].fp.close()

    assert (target / "pgn_checkpoint.log").exists()


def test_model_save_follows_the_cursor_into_the_error_checkpoint(tiny_corpus, monkeypatch):
    """
    H6, train-loop half: under --err-checkpoint the periodic model save must land
    beside the cursor and optimizer state in error_checkpoint/, not in
    checkpoint/. Otherwise a later plain run pairs new weights with a stale
    optimizer. One real training step, saving at its end.
    """
    from chess_engine import supervised_learning as sl
    from chess_engine.utils import run_config
    from tests.conftest import close_training_data

    monkeypatch.setenv(run_config.ERR_CHECKPOINT_ENV, "1")
    monkeypatch.setattr(sl, "batch_size", 8)
    monkeypatch.setattr(sl, "SAVE_EVERY_STEPS", 1)
    data = sl.build_data("default")
    try:
        sl.train(data, start_step=0, end_step=1, device=torch.device("cpu"))
    finally:
        close_training_data(data)

    err = tiny_corpus / "runs" / "default" / "error_checkpoint"
    assert data.saved_models_dir == os.path.join("runs", "default", "error_checkpoint", "saved_models")
    assert (err / "saved_models" / "model_1.pth").exists()
    assert {"pgn_checkpoint.log", "optimizer.pth", "scheduler.pth"} <= set(os.listdir(err))
    for stray in (tiny_corpus / "runs" / "default" / "checkpoint", tiny_corpus / "checkpoint",
                  tiny_corpus / "saved_models"):
        assert not stray.exists(), f"model save leaked into {stray}"
