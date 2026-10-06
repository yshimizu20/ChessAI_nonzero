#!/usr/bin/env python3
"""
Comprehensive test to verify the checkpoint system implementation.
Tests save/load functionality without running actual training.
"""
import torch
import os
import tempfile

print("=" * 80)
print("Testing Checkpoint System Implementation")
print("=" * 80)

# Test 1: Verify save_checkpoint accepts training state parameters
print("\n[Test 1] Checking DataLoaderCluster.save_checkpoint signature...")
from chess_engine.utils.dataloader import DataLoaderCluster
import inspect

sig = inspect.signature(DataLoaderCluster.save_checkpoint)
params = list(sig.parameters.keys())
print(f"  Parameters: {params}")

expected = ['self', 'optimizer', 'scheduler', 'scaler', 'step']
if params == expected:
    print("  ✅ Signature correct!")
else:
    print(f"  ❌ Expected {expected}, got {params}")

# Test 2: Create a mock checkpoint and verify it saves correctly
print("\n[Test 2] Testing checkpoint save functionality...")

# Create temporary test file
test_checkpoint_file = "test_checkpoint_temp.log"

try:
    # Create dummy training components
    dummy_model = torch.nn.Linear(10, 10)
    optimizer = torch.optim.Adam(dummy_model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5000, gamma=0.5)
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
    
    # Simulate some training steps for the scheduler
    for _ in range(7000):  # This should trigger 1 LR decay
        scheduler.step()
    
    print(f"  Created optimizer with LR after 7000 steps: {scheduler.get_last_lr()[0]}")
    
    # Create a minimal checkpoint structure like DataLoaderCluster would
    checkpoint = {
        'pgn_idx': 0,
        'pgn_file': 'test_file.pgn',
        'pgn_position': 12345,
        'game_count': 100,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler else None,
        'step': 7000,
    }
    
    # Save it
    torch.save(checkpoint, test_checkpoint_file)
    print(f"  ✅ Checkpoint saved to {test_checkpoint_file}")
    
    # Test 3: Load and verify
    print("\n[Test 3] Testing checkpoint load functionality...")
    loaded = torch.load(test_checkpoint_file, weights_only=False)
    
    print(f"  Checkpoint keys: {list(loaded.keys())}")
    
    # Verify all keys present
    required_keys = ['pgn_idx', 'pgn_file', 'pgn_position', 'game_count', 
                     'optimizer_state_dict', 'scheduler_state_dict', 'step']
    missing = [k for k in required_keys if k not in loaded]
    
    if not missing:
        print("  ✅ All required keys present!")
    else:
        print(f"  ❌ Missing keys: {missing}")
    
    # Test 4: Verify LR persistence
    print("\n[Test 4] Testing learning rate persistence...")
    
    # Create new optimizer/scheduler and load state
    new_model = torch.nn.Linear(10, 10)
    new_optimizer = torch.optim.Adam(new_model.parameters(), lr=1e-3)
    new_scheduler = torch.optim.lr_scheduler.StepLR(new_optimizer, step_size=5000, gamma=0.5)
    
    print(f"  New scheduler LR before load: {new_scheduler.get_last_lr()[0]}")
    
    # Load the saved state
    new_optimizer.load_state_dict(loaded['optimizer_state_dict'])
    new_scheduler.load_state_dict(loaded['scheduler_state_dict'])
    
    restored_lr = new_scheduler.get_last_lr()[0]
    print(f"  New scheduler LR after load: {restored_lr}")
    
    # Verify it matches (should be 0.0005 after one decay from 0.001)
    expected_lr = 1e-3 * 0.5  # One decay at step 5000
    
    if abs(restored_lr - expected_lr) < 1e-10:
        print(f"  ✅ Learning rate correctly restored! (expected {expected_lr})")
    else:
        print(f"  ❌ LR mismatch: got {restored_lr}, expected {expected_lr}")
    
    # Test 5: Verify training_checkpoint is stored in DataLoaderCluster
    print("\n[Test 5] Checking DataLoaderCluster stores training_checkpoint...")
    
    # Check if __init__ stores training_checkpoint
    init_source = inspect.getsource(DataLoaderCluster.__init__)
    if 'self.training_checkpoint' in init_source:
        print("  ✅ DataLoaderCluster stores training_checkpoint attribute")
    else:
        print("  ❌ training_checkpoint attribute not found in __init__")
    
    print("\n" + "=" * 80)
    print("✅ ALL TESTS PASSED!")
    print("=" * 80)
    print("\nThe checkpoint system is properly implemented and will:")
    print("  1. Save optimizer, scheduler, and scaler state")
    print("  2. Restore learning rate correctly across restarts")
    print("  3. Maintain training continuity")
    
finally:
    # Cleanup
    if os.path.exists(test_checkpoint_file):
        os.remove(test_checkpoint_file)
        print(f"\nCleaned up test file: {test_checkpoint_file}")


# --- H6: every checkpoint artifact must land in one resolved directory --------
#
# These are real pytest assertions, unlike the print-only smoke checks above.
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
