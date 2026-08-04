import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
import cProfile
import pstats
import io
from pstats import SortKey
import sys
from collections import deque

from chess_engine.model.model import ChessModel
from chess_engine.utils import run_config
from chess_engine.utils.dataloader import RUN_NAME, DataLoaderCluster, TestLoader
from chess_engine.utils.debug_visualization import (
    decode_uci_move,
    decanon_move,
    reconstruct_board_from_state,
    visualize_board_ascii,
)

# Hyperparameters
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

# GradScaler for mixed precision training stability (CUDA only)
use_scaler = device.type == "cuda"
scaler = GradScaler() if use_scaler else None

lr = 1e-3

# Positions per optimizer step. This value used to reach DataLoaderCluster as a
# *game* count, which made the batch a different size almost every step and forced
# the MPS caching allocator to reserve new blocks instead of reusing them. 2560 is
# roughly the mean of the old variable batch (measured 2552 over 120 steps, range
# 2008-2925), so dynamics carry over from existing checkpoints; lowering it is a
# separate training decision.
#
# Halved from 2560 to trade gradient precision for optimizer updates: GPU
# throughput is flat at ~27-30k positions/sec regardless of batch, so a smaller
# batch buys proportionally more updates per hour at the same positions/hour.
# Provisional -- revert to 2560 if the loss curve degrades. NOTE: lr below has
# not been rescaled for the smaller batch.
batch_size = 1280

max_positions = 25
max_elements = max_positions * 73 * 8 * 8  # 116,800

# # Logit L2 regularization to prevent logit drift
# LOGIT_REG_SCALE = 0.05

# Toggle: whether to mask illegal moves during training
# When True, illegal moves are masked before loss computation (more expensive)
# When False, skip masking for performance (target moves are legal by construction)
MASK_ILLEGAL_MOVES_TRAINING = False

# Step-based scheduling constants
EVAL_EVERY_STEPS = 100
SAVE_EVERY_STEPS = 5000
LR_DECAY_EVERY_STEPS = 5000
WARMUP_STEPS = 1000

PRINT_MAX_LOGITS = False

LABEL_SMOOTHING = 0.1

# When MASK_ILLEGAL_MOVES_TRAINING=True, we need training_mode=False to generate legal masks
# RUN_NAME is imported, not re-resolved: dataloader froze it at its own import,
# and the cluster below is built from that same frozen value. Re-reading CHESS_RUN
# here would let a process that changed the variable between the two imports write
# its logs and error dumps to one run while the cluster feeds it another run's data.
cluster = DataLoaderCluster(training_mode=not MASK_ILLEGAL_MOVES_TRAINING)
testing_iterator = TestLoader("data/validation/lichess_elite_2020-06.pgn")

# Where periodic model saves go. Derived from the cluster's checkpoint file so an
# --err-checkpoint run keeps weights, optimizer state and the PGN cursor in one
# directory; run.py reads the weights back from the same place. Without this the
# weights land in checkpoint/ while the optimizer state goes to error_checkpoint/,
# and a later plain run pairs new weights with a stale optimizer.
saved_models_dir = os.path.join(os.path.dirname(cluster.checkpoint_file) or ".", "saved_models")


def quantile_subsample(flat):
    """
    Return ~max_elements values spread across `flat`, for torch.quantile.

    quantile() sorts its input and rejects tensors above 2**24 elements, so the
    percentiles run on a subsample. A prefix slice would have sampled only the
    first max_positions positions, and positions arrive in game order, so that
    was consecutive plies of a single game rather than the batch. Striding
    instead spans the whole tensor at the same cost (the slice is a view).

    The stride is kept coprime with 4672 (73 planes x 64 squares, one position's
    worth of logits) so successive positions contribute different (plane, square)
    slots; a stride sharing a factor with 4672 would sample the same slots from
    every position and miss the rest entirely.

    Args:
        flat: 1-D float tensor of logits

    Returns:
        flat itself when it is already small enough, else a strided subsample
    """
    if flat.numel() <= max_elements:
        return flat

    stride = max(1, flat.numel() // max_elements)
    while math.gcd(stride, 73 * 64) != 1:
        stride += 1
    return flat[::stride].contiguous()


def masked_label_smoothing_loss(logits, targets, legal_masks=None, smoothing=LABEL_SMOOTHING):
    """
    Cross-entropy loss with label smoothing over the full 8×8×73 policy output.

    Flattens the spatial policy to (batch, 4672) and treats it as a single
    distribution over all possible (square, plane) combinations. This ensures
    gradients flow for both "which square to move from" and "which move type",
    matching the behavior of the original flat-1968 loss.

    Args:
        logits: Raw policy logits, shape (batch, 73, 8, 8)
        targets: Move labels, shape (batch, 2) where each row is [from_square, plane_index]
                 - from_square: 0-63 (square index)
                 - plane_index: 0-72 (which of the 73 move types)
        legal_masks: Boolean mask, shape (batch, 8, 8, 73). True = legal move.
                     If None, no masking is applied.
        smoothing: Label smoothing factor (0.0 = no smoothing)

    Returns:
        Scalar loss (mean over batch)
    """
    batch_size = logits.size(0)
    device = logits.device

    # Workaround for a PyTorch 2.5.1 MPS bug: the permute below makes `logits`
    # non-contiguous, so in the backward pass the gradient reaching the final
    # policy Conv2d(C, 73, 1) is non-contiguous and MPS conv-backward calls
    # .view() on it -> "view size is not compatible ..." crash. Forcing the
    # gradient contiguous here fixes it. Only needed on MPS; CPU/CUDA handle the
    # non-contiguous grad fine. (Exposed by T14 removing the trailing BatchNorm,
    # whose backward previously re-contiguified this gradient.)
    if logits.requires_grad and logits.device.type == "mps":
        logits.register_hook(lambda grad: grad.contiguous())

    # Permute to (batch, 8, 8, 73) then flatten to (batch, 4672)
    # Layout after permute: (batch, rank, file, plane)
    # Layout after reshape: [rank0_file0_plane0, ..., rank0_file0_plane72, rank0_file1_plane0, ...]
    logits_flat = logits.permute(0, 2, 3, 1).reshape(batch_size, -1)  # (batch, 4672)

    # Extract from_square and plane_index from targets
    from_squares = targets[:, 0]  # (batch,)
    plane_indices = targets[:, 1]  # (batch,)

    # Compute flat target index: from_square * 73 + plane_index
    # This matches the reshape layout above: square s occupies indices [s*73, s*73+73)
    flat_targets = from_squares * 73 + plane_indices  # (batch,)

    if legal_masks is not None:
        # Flatten legal mask to (batch, 4672) - same layout as logits_flat
        legal_masks_flat = legal_masks.reshape(batch_size, -1)  # (batch, 4672)

        # Mask illegal moves to -inf
        logits_flat = logits_flat.masked_fill(~legal_masks_flat, float('-inf'))

        if smoothing > 0.0:
            # Count legal moves per sample (across entire board)
            num_legal = legal_masks_flat.sum(dim=1, keepdim=True).float()  # (batch, 1)

            # Build soft target distribution: uniform smoothing over ALL legal moves on the board
            smooth_targets = torch.zeros_like(logits_flat)  # (batch, 4672)
            smooth_targets[legal_masks_flat] = 1.0
            smooth_targets = smooth_targets / num_legal * smoothing

            # Add (1 - smoothing) weight to the true target
            smooth_targets.scatter_add_(
                1, flat_targets.unsqueeze(1),
                torch.full_like(flat_targets.unsqueeze(1), 1.0 - smoothing, dtype=logits_flat.dtype)
            )

            # Compute log_softmax over all 4672 options
            log_probs = F.log_softmax(logits_flat, dim=1)

            # Zero out -inf entries to avoid NaN
            log_probs = log_probs.masked_fill(~legal_masks_flat, 0.0)

            # Cross-entropy with soft targets
            policy_loss = -(smooth_targets * log_probs).sum(dim=1).mean()
            return policy_loss

    # No masking or no smoothing: use standard cross-entropy
    return F.cross_entropy(logits_flat, flat_targets, label_smoothing=smoothing)


def print_profile_stats(profiler, output_file="profile_results.txt"):
    """
    Format and display profiling results sorted by cumulative time.

    Args:
        profiler: cProfile.Profile object with collected stats
        output_file: Path to save detailed profiling results
    """
    # Create a string buffer to capture stats
    s = io.StringIO()

    # Sort by cumulative time
    stats = pstats.Stats(profiler, stream=s)
    stats.strip_dirs()  # Remove path prefixes for readability
    stats.sort_stats(SortKey.CUMULATIVE)

    print("\n" + "=" * 80)
    print("PROFILING RESULTS - Top 30 functions by cumulative time")
    print("=" * 80)

    # Print to console
    stats.print_stats(30)

    # Get the string output
    output = s.getvalue()
    print(output)

    # Save to file with more details
    with open(output_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PROFILING RESULTS - Detailed Statistics\n")
        f.write("=" * 80 + "\n\n")

        # Reset the StringIO and get full stats
        s = io.StringIO()
        stats = pstats.Stats(profiler, stream=s)
        stats.strip_dirs()
        stats.sort_stats(SortKey.CUMULATIVE)
        stats.print_stats()  # Print all functions
        f.write(s.getvalue())

        # Also add stats sorted by total time
        f.write("\n" + "=" * 80 + "\n")
        f.write("SORTED BY TOTAL TIME (time spent in function itself)\n")
        f.write("=" * 80 + "\n\n")
        s = io.StringIO()
        stats = pstats.Stats(profiler, stream=s)
        stats.strip_dirs()
        stats.sort_stats(SortKey.TIME)
        stats.print_stats(50)
        f.write(s.getvalue())

    print(f"\nDetailed profiling results saved to: {output_file}")
    print("=" * 80 + "\n")


def profile_training(start_step=0, profile_steps=20, model_path=None, output_file=None):
    """
    Run training with cProfile enabled for performance analysis.

    Args:
        start_step: Starting step number
        profile_steps: Number of steps to profile
        model_path: Path to pre-trained model (optional)
        output_file: Where to save profiling results. Defaults to this run's
                     directory, so profiling both runs does not overwrite one result.
    """
    if output_file is None:
        output_file = run_config.log_path("profile_results.txt", RUN_NAME)

    print(f"Starting profiling for {profile_steps} steps...")
    print("This will help identify performance bottlenecks.\n")

    # Create profiler
    profiler = cProfile.Profile()

    # Profile the training function
    profiler.enable()
    train(
        start_step=start_step,
        end_step=start_step + profile_steps,
        model_path=model_path,
        profile_mode=True,
        profile_steps=profile_steps,
    )
    profiler.disable()

    # Display and save results
    print_profile_stats(profiler, output_file)


def _save_error_checkpoint(model, optimizer, scheduler, scaler, cluster, step):
    """
    Save a full training snapshot to this run's error_checkpoint/ when a numerical
    error occurs. Mirrors the structure of the run's checkpoint/ exactly so training
    can be resumed from here. Directory is created if it does not exist.
    """
    error_dir = run_config.error_checkpoint_dir(RUN_NAME)
    error_models_dir = os.path.join(error_dir, "saved_models")
    os.makedirs(error_models_dir, exist_ok=True)

    # Model weights — step matches the step number printed in the training log
    torch.save(model.state_dict(), os.path.join(error_models_dir, f"model_{step}.pth"))

    # Optimizer / scheduler / scaler — same filenames as checkpoint/
    torch.save(optimizer.state_dict(), os.path.join(error_dir, "optimizer.pth"))
    torch.save(scheduler.state_dict(), os.path.join(error_dir, "scheduler.pth"))
    if scaler is not None:
        torch.save(scaler.state_dict(), os.path.join(error_dir, "scaler.pth"))

    # PGN position metadata — same structure as checkpoint/pgn_checkpoint.log
    loader = cluster.loaders[cluster.idx]
    checkpoint_metadata = {
        'pgn_idx': cluster.idx,
        'pgn_file': loader.filename,
        'pgn_position': loader.get_position(),
        'game_count': loader.game_count,
        'step': step,
        'learning_rate': scheduler.get_last_lr()[0],
    }
    with open(os.path.join(error_dir, "pgn_checkpoint.log"), 'w') as f:
        json.dump(checkpoint_metadata, f, indent=2)

    print(f"Error checkpoint saved to {error_dir}/ at step {step}")


def train(
    start_step=0,
    end_step=1000,
    model_path=None,
    profile_mode=False,
    profile_steps=20,
    debug_print=False,
):
    model = ChessModel()
    if model_path is not None:
        model.load_state_dict(torch.load(model_path, weights_only=True))
    model.to(device)

    # Per-run log. Two runs forked from the same checkpoint share a start_step,
    # so at the repo root they would interleave into one unparseable file.
    log_path = run_config.log_path(f"log_{start_step}.txt", RUN_NAME)

    policy_criterion = nn.CrossEntropyLoss()
    value_criterion = nn.MSELoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=LR_DECAY_EVERY_STEPS, gamma=0.99)

    # Restore training state from checkpoint if it exists
    if cluster.training_checkpoint:
        if 'optimizer_state_dict' in cluster.training_checkpoint:
            optimizer.load_state_dict(cluster.training_checkpoint['optimizer_state_dict'])
            print(f"Restored optimizer state")
        if 'scheduler_state_dict' in cluster.training_checkpoint:
            scheduler.load_state_dict(cluster.training_checkpoint['scheduler_state_dict'])
            current_lr = scheduler.get_last_lr()[0]
            print(f"Restored scheduler state, current LR: {current_lr}")
        if scaler and 'scaler_state_dict' in cluster.training_checkpoint:
            scaler.load_state_dict(cluster.training_checkpoint['scaler_state_dict'])
            print(f"Restored scaler state")

    # In profile mode, limit steps for faster profiling
    if profile_mode:
        end_step = start_step + profile_steps
        print(f"Profile mode enabled: running {profile_steps} steps")

    # Track loss delta for divergence detection
    prev_policy_loss = None

    # Track 100-step moving average
    loss_history = deque(maxlen=100)

    for step in range(start_step, end_step):
        # Unpack data - legal_masks only returned when MASK_ILLEGAL_MOVES_TRAINING is enabled
        if MASK_ILLEGAL_MOVES_TRAINING:
            X, y, win, legal_masks = cluster.get_data(batch_size)
            legal_masks = torch.stack(legal_masks).to(device)
        else:
            X, y, win = cluster.get_data(batch_size)
            legal_masks = None

        X = torch.stack(X, dim=0).to(device)
        y = torch.stack(y).to(device)  # y is now list of 0-d tensors
        win = torch.stack(win).unsqueeze(1).to(device)

        model.train()
        optimizer.zero_grad()

        # Enable mixed precision for forward pass and loss
        # Temporarily disable autocast to test float16 precision issues on MPS
        # with autocast(device_type=str(device).split(':')[0], dtype=torch.float16):
        if True:  # Keep indentation, run without autocast
            # Train with tanh enabled (apply_tanh=True) to allow model to learn high confidence
            # If we train on raw logits (apply_tanh=False) with MSELoss against [-1, 1] targets,
            # the raw logits are forced to be in [-1, 1]. During inference, tanh(1.0) ~= 0.76,
            # which caps the model's maximum confidence at 76%.
            policy, value = model(X, apply_tanh=True)

            # Illegal move masking during training is controlled by MASK_ILLEGAL_MOVES_TRAINING.
            # When enabled, illegal moves are masked to -1e9 before loss computation.
            # This is expensive (requires legal mask generation) but may improve learning.
            # Masking is always applied during evaluation for accurate metrics.

            # Capture output statistics before computing loss (on raw unmasked logits)
            policy_min = policy.min().item()
            policy_max = policy.max().item()
            policy_mean = policy.mean().item()

            # Subsample before quantile, same as the test path below. quantile()
            # sorts its input, so running it on the full (batch, 73, 8, 8) tensor
            # cost 79 ms of a 174 ms step (measured, batch=2460) -- more than the
            # forward+backward pass, for three numbers that only reach the log.
            # 116,800 samples pin the percentiles to ~2 decimals. Also keeps us
            # under quantile()'s 2**24-element input limit, which a larger batch
            # would otherwise cross.
            policy_flat = quantile_subsample(policy.detach().float().reshape(-1))
            policy_p10 = torch.quantile(policy_flat, 0.1).item()
            policy_median = torch.quantile(policy_flat, 0.50).item()
            policy_p90 = torch.quantile(policy_flat, 0.90).item()
            value_min = value.min().item()
            value_max = value.max().item()
            value_mean = value.mean().item()

            # Calculate Logit L2 Penalty on RAW logits (before masking) to prevent logit drift
            # Must be computed before masking since masked values are -inf
            # logit_reg = torch.mean(policy**2) * LOGIT_REG_SCALE

            # Apply illegal move masking if enabled
            # Mask is applied after stats but before loss so we monitor raw outputs
            # but train only on legal move probabilities
            # Note: masking is now handled inside the loss function for the 8×8×73 format
            # (masking is applied per from-square after indexing)

            # Label smoothing restricted to legal moves only (avoids smoothing onto -inf illegal logits)
            policy_loss = masked_label_smoothing_loss(policy, y, legal_masks)
            value_loss = value_criterion(value, win)

            # Debug: Extract sample with highest confidence prediction BEFORE deleting tensors
            # Only compute when PRINT_MAX_LOGITS is enabled (expensive: board reconstruction, etc.)
            if PRINT_MAX_LOGITS:
                # Find the sample with the maximum logit value (most confident prediction)
                # Policy shape: (batch, 73, 8, 8) - flatten to find global max
                policy_flat = policy.view(policy.size(0), -1)  # (batch, 73*8*8)
                max_logits_per_sample = policy_flat.max(dim=1).values
                most_confident_idx = max_logits_per_sample.argmax().item()

                # Calculate the loss for this specific sample for reporting purposes
                sample_mask = legal_masks[most_confident_idx].unsqueeze(0) if legal_masks is not None else None
                most_confident_loss = masked_label_smoothing_loss(
                    policy[most_confident_idx].unsqueeze(0), y[most_confident_idx].unsqueeze(0), sample_mask
                ).item()

                # Extract data for most confident sample (move to CPU to avoid device issues)
                most_confident_state = X[most_confident_idx].cpu()  # Shape: (21, 8, 8)
                most_confident_target = y[most_confident_idx].cpu()  # Shape: (2,) - [from_square, plane_idx]
                most_confident_logits = policy[most_confident_idx].cpu()  # Shape: (73, 8, 8)

                # Flatten policy for this sample: (73, 8, 8) → (4672,)
                logits_flat = most_confident_logits.permute(1, 2, 0).reshape(-1)

                # Get top 3 predictions across the full board
                top3_values, top3_flat_indices = logits_flat.topk(3)

                from chess_engine.utils.utils import decode_73_plane_move
                top3_moves = []
                for flat_idx, logit in zip(top3_flat_indices, top3_values):
                    sq = flat_idx.item() // 73
                    plane = flat_idx.item() % 73
                    try:
                        move_str = str(decode_73_plane_move(sq, plane))
                    except ValueError:
                        move_str = f"INVALID_{sq}_{plane}"
                    top3_moves.append((move_str, logit.item()))

                # Reconstruct board and get moves
                board, was_rotated = reconstruct_board_from_state(most_confident_state)

                # Decode target move from (from_square, plane_idx)
                target_from_sq = most_confident_target[0].item()
                target_plane = most_confident_target[1].item()
                target_move_uci = str(decode_73_plane_move(target_from_sq, target_plane))

                # If state was rotated (Black's turn), de-canonicalize moves
                if was_rotated:
                    top3_moves = [(decanon_move(m), l) for m, l in top3_moves]
                    target_move_uci = decanon_move(target_move_uci)

                # Store debug info for printing later
                debug_visualization = visualize_board_ascii(board, top3_moves, target_move_uci, most_confident_loss)
            else:
                debug_visualization = None

            del X, y, win, policy, value, legal_masks

            total_loss = policy_loss + value_loss  # + logit_reg

        # Calculate loss delta for divergence detection
        if prev_policy_loss is not None:
            policy_loss_delta = policy_loss.item() - prev_policy_loss
        else:
            policy_loss_delta = 0.0
        prev_policy_loss = policy_loss.item()

        # Update moving average
        loss_history.append(policy_loss.item())
        moving_avg = sum(loss_history) / len(loss_history) if loss_history else 0.0

        # Safeguard against numerical instabilities (device-independent, float32)
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            _save_error_checkpoint(model, optimizer, scheduler, scaler, cluster, step)
            raise RuntimeError(
                f"NaN or Inf detected in total_loss at step {step + 1} "
                f"(policy_loss={policy_loss.item()}, value_loss={value_loss.item()})"
            )

        # Backward pass with optional GradScaler for CUDA
        if scaler:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)

            # Compute per-head gradient norms before clipping
            policy_head_params = (
                list(model.conv_policy.parameters())
                + list(model.bn_policy.parameters())
                + list(model.conv_policy_out.parameters())
                # No FC layers in 8×8×73 policy head
            )
            value_head_params = (
                list(model.conv_value.parameters())
                + list(model.bn_value.parameters())
                + list(model.fc_value1.parameters())
                + list(model.fc_value2.parameters())
            )

            # Compute norms without clipping (use inf as max_norm to just measure)
            policy_grad_norm = torch.nn.utils.clip_grad_norm_(policy_head_params, max_norm=float('inf'))
            value_grad_norm = torch.nn.utils.clip_grad_norm_(value_head_params, max_norm=float('inf'))

            # Then clip total gradients as before
            total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Check if gradient norm is near clipping threshold
            grad_warning = " WARNING: Near clip threshold!" if total_grad_norm >= 0.95 else ""

            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()

            # Compute per-head gradient norms before clipping
            policy_head_params = (
                list(model.conv_policy.parameters())
                + list(model.bn_policy.parameters())
                + list(model.conv_policy_out.parameters())
                # No FC layers in 8×8×73 policy head
            )
            value_head_params = (
                list(model.conv_value.parameters())
                + list(model.bn_value.parameters())
                + list(model.fc_value1.parameters())
                + list(model.fc_value2.parameters())
            )

            # Compute norms without clipping (use inf as max_norm to just measure)
            policy_grad_norm = torch.nn.utils.clip_grad_norm_(policy_head_params, max_norm=float('inf'))
            value_grad_norm = torch.nn.utils.clip_grad_norm_(value_head_params, max_norm=float('inf'))

            # Then clip total gradients as before
            total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Check if gradient norm is near clipping threshold
            grad_warning = " WARNING: Near clip threshold!" if total_grad_norm >= 0.95 else ""

            optimizer.step()

        scheduler.step()

        # Apply LR warmup for first WARMUP_STEPS
        if step < WARMUP_STEPS:
            warmup_factor = (step + 1) / WARMUP_STEPS
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr * warmup_factor

        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']  # Get actual LR from optimizer

        # Get current file information for logging
        current_loader = cluster.loaders[cluster.idx]
        current_file = current_loader.filename
        current_game_count = current_loader.game_count

        # Format delta with sign
        delta_str = f"{policy_loss_delta:+.4f}" if policy_loss_delta != 0.0 else "+0.0000"

        # Structured diagnostic logging
        print(f"Step {step + 1} of {end_step}")
        print(f"File: {current_file}, Game ~{current_game_count}")
        # print(
        #     f"Policy Loss: {policy_loss.item():.4f} (delta: {delta_str}, MA: {moving_avg:.4f}), Value Loss: {value_loss.item():.4f}, Logit Reg: {logit_reg.item():.4f}, Total Loss: {total_loss.item():.4f}"
        # )
        print(
            f"Policy Loss: {policy_loss.item():.4f} (delta: {delta_str}, MA: {moving_avg:.4f}), Value Loss: {value_loss.item():.4f}, Total Loss: {total_loss.item():.4f}"
        )
        print(
            f"Gradient Norm: {total_grad_norm:.4f} (Policy: {policy_grad_norm:.4f}, Value: {value_grad_norm:.4f}), Learning Rate: {current_lr:.2e}{grad_warning}"
        )
        print(
            f"Policy logits (min/p10/med/p90/max): {policy_min:.2f}/{policy_p10:.2f}/{policy_median:.2f}/{policy_p90:.2f}/{policy_max:.2f}"
        )
        print(f"Value preds (min/mean/max): {value_min:.2f}/{value_mean:.2f}/{value_max:.2f}")

        with open(log_path, "a") as fp:
            fp.write(f"Step {step + 1} of {end_step}\n")
            fp.write(f"File: {current_file}, Game ~{current_game_count}\n")
            # fp.write(
            #     f"Policy Loss: {policy_loss.item():.4f} (delta: {delta_str}, MA: {moving_avg:.4f}), Value Loss: {value_loss.item():.4f}, Logit Reg: {logit_reg.item():.4f}, Total Loss: {total_loss.item():.4f}\n"
            # )
            fp.write(
                f"Policy Loss: {policy_loss.item():.4f} (delta: {delta_str}, MA: {moving_avg:.4f}), Value Loss: {value_loss.item():.4f}, Total Loss: {total_loss.item():.4f}\n"
            )
            fp.write(
                f"Gradient Norm: {total_grad_norm:.4f} (Policy: {policy_grad_norm:.4f}, Value: {value_grad_norm:.4f}), Learning Rate: {current_lr:.2e}{grad_warning}\n"
            )
            fp.write(
                f"Policy logits (min/p10/med/p90/max): {policy_min:.2f}/{policy_p10:.2f}/{policy_median:.2f}/{policy_p90:.2f}/{policy_max:.2f}\n"
            )
            fp.write(f"Value preds (min/mean/max): {value_min:.2f}/{value_mean:.2f}/{value_max:.2f}\n")

        if step % EVAL_EVERY_STEPS == 0:
            # evaluate
            X_test, y_test, win_test, legal_masks_test = (
                testing_iterator.X.to(device),
                testing_iterator.y.to(device),
                testing_iterator.win.to(device),
                testing_iterator.legal_masks.to(device),
            )

            model.eval()
            with torch.no_grad():
                # Temporarily disable autocast to test float16 precision issues on MPS
                # with autocast(device_type=str(device).split(':')[0], dtype=torch.float16):
                if True:  # Keep indentation, run without autocast
                    policy_test, value_test = model(X_test)

                    # Capture test output statistics (on unmasked logits, same as training)
                    test_policy_min = policy_test.min().item()
                    test_policy_max = policy_test.max().item()

                    # Flatten 4D policy tensor and sample for quantile computation (tensor may be too large)
                    policy_sample = quantile_subsample(policy_test.reshape(-1))
                    test_policy_p10 = torch.quantile(policy_sample.float(), 0.10).item()
                    test_policy_median = torch.quantile(policy_sample.float(), 0.50).item()
                    test_policy_p90 = torch.quantile(policy_sample.float(), 0.90).item()
                    test_value_min = value_test.min().item()
                    test_value_max = value_test.max().item()
                    test_value_mean = value_test.mean().item()

                    # Calculate loss (masking handled inside loss function for 8×8×73 format)
                    test_policy_loss = masked_label_smoothing_loss(policy_test, y_test, legal_masks_test)
                    test_value_loss = value_criterion(value_test, win_test)

                    # Calculate top-k accuracy metrics over the full board
                    # Extract from-squares and plane indices from targets
                    test_batch_size = policy_test.size(0)
                    from_squares_test = y_test[:, 0]
                    plane_indices_test = y_test[:, 1]

                    # Flatten policy to (batch, 4672) for full-board accuracy
                    policy_flat = policy_test.permute(0, 2, 3, 1).reshape(test_batch_size, -1)
                    legal_masks_flat = legal_masks_test.reshape(test_batch_size, -1)
                    policy_flat = policy_flat.masked_fill(~legal_masks_flat, float('-inf'))

                    # Compute flat target indices
                    flat_targets_test = from_squares_test * 73 + plane_indices_test

                    # Top-1 accuracy: does argmax match the target move across the entire board?
                    top1_acc = (policy_flat.argmax(dim=1) == flat_targets_test).float().mean()

                    # Top-5 accuracy: is target move in top 5 predictions across the entire board?
                    top5_preds = policy_flat.topk(5, dim=1).indices  # (batch, 5)
                    top5_acc = (top5_preds == flat_targets_test.unsqueeze(1)).any(dim=1).float().mean()

            print(f"Test Policy Loss: {test_policy_loss:.4f}, Test Value Loss: {test_value_loss:.4f}")
            print(
                f"Test Policy logits (min/p10/med/p90/max): {test_policy_min:.2f}/{test_policy_p10:.2f}/{test_policy_median:.2f}/{test_policy_p90:.2f}/{test_policy_max:.2f}"
            )
            print(f"Test Value preds (min/mean/max): {test_value_min:.2f}/{test_value_mean:.2f}/{test_value_max:.2f}")
            print(f"Top-1 Acc: {top1_acc:.4f}, Top-5 Acc: {top5_acc:.4f}")
            with open(log_path, "a") as fp:
                fp.write(f"Test Policy Loss: {test_policy_loss:.4f}, Test Value Loss: {test_value_loss:.4f}\n")
                fp.write(
                    f"Test Policy logits (min/p10/med/p90/max): {test_policy_min:.2f}/{test_policy_p10:.2f}/{test_policy_median:.2f}/{test_policy_p90:.2f}/{test_policy_max:.2f}\n"
                )
                fp.write(
                    f"Test Value preds (min/mean/max): {test_value_min:.2f}/{test_value_mean:.2f}/{test_value_max:.2f}\n"
                )
                fp.write(f"Top-1 Acc: {top1_acc:.4f}, Top-5 Acc: {top5_acc:.4f}\n")

            del X_test, y_test, win_test, legal_masks_test, policy_test, value_test

        # save model
        if (step + 1) % SAVE_EVERY_STEPS == 0:
            os.makedirs(saved_models_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(saved_models_dir, f"model_{step + 1}.pth"))
            # Save checkpoint with full training state
            cluster.save_checkpoint(optimizer=optimizer, scheduler=scheduler, scaler=scaler, step=step + 1)


if __name__ == "__main__":
    # Check for command-line arguments
    if len(sys.argv) > 1 and sys.argv[1] == "--profile":
        # Profiling mode: run limited steps and analyze performance
        profile_steps = 20
        if len(sys.argv) > 2:
            try:
                profile_steps = int(sys.argv[2])
            except ValueError:
                print(f"Invalid step count: {sys.argv[2]}, using default 20")

        profile_training(profile_steps=profile_steps)
    else:
        # Normal training mode
        train()
