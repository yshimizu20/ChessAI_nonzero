"""Policy loss shared by the supervised trainer, self-play and debug scripts.

Kept apart from supervised_learning so a caller that only needs the loss does
not import the trainer. It needs torch alone.
"""
import torch
import torch.nn.functional as F

LABEL_SMOOTHING = 0.1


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
