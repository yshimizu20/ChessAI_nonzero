"""
Script 2: Load games from debug.pgn and isolate which loss (policy or value) produces NaN.

Run debug_find_game.py first to produce debug.pgn.

This script:
  - Pass 1: reads all 30 games at once via createData(n_data=30), exactly mirroring
             how the training loop batches positions. Checks total_loss for NaN.
  - Pass 2: if NaN found, re-runs game-by-game (n_data=1) to pinpoint the offending game,
             then per-position to pinpoint the exact position.

All inference is on CPU to avoid MPS float16 masking the NaN.

Usage:
    python debug_nan_loss.py
"""

import io
import os
import torch
import torch.nn as nn
import chess.pgn

from chess_engine.model.model import ChessModel
from chess_engine.utils.state import createData
from chess_engine.supervised_learning import masked_label_smoothing_loss
from chess_engine.utils.debug_visualization import reconstruct_board_from_state
from chess_engine.utils import run_config

DEBUG_PGN = "debug.pgn"
MODEL_DIR = run_config.saved_models_dir()
device = torch.device("cpu")  # CPU: avoids MPS float16 masking the NaN


def load_model():
    model_files = sorted(
        [f for f in os.listdir(MODEL_DIR) if f.startswith("model_") and f.endswith(".pth")],
        key=lambda x: int(x.split("_")[1].split(".")[0])
    )
    if not model_files:
        raise FileNotFoundError(f"No model checkpoints found in {MODEL_DIR}")
    latest = os.path.join(MODEL_DIR, model_files[-1])
    print(f"Loading model: {latest}")
    m = ChessModel().to(device)
    m.load_state_dict(torch.load(latest, map_location=device))
    m.eval()
    return m


def run_batch(model, X, y, win, legal_masks):
    """Stack lists into tensors, run forward + losses, return (policy_loss, value_loss, policy, value)."""
    X_t = torch.stack(X).to(device)
    y_t = torch.stack(y).to(device)
    win_t = torch.stack(win).unsqueeze(1).to(device)
    lm_t = torch.stack(legal_masks).to(device)

    with torch.no_grad():
        policy, value = model(X_t, apply_tanh=True)

    policy_loss = masked_label_smoothing_loss(policy, y_t, lm_t)
    value_loss = nn.MSELoss()(value, win_t)

    return policy_loss, value_loss, policy, value, X_t, y_t, win_t, lm_t


def print_position_diagnostics(model, X_t, y_t, win_t, lm_t, policy, value):
    """Print per-position breakdown to find the exact NaN position."""
    legal_counts = lm_t.reshape(lm_t.size(0), -1).sum(dim=1)
    print(f"  Positions in batch: {X_t.shape[0]}")
    print(f"  Value targets:      {[round(v, 4) for v in win_t.squeeze(1).tolist()]}")
    print(f"  Legal moves/pos:    {legal_counts.tolist()}")
    print(f"  Policy logits: min={policy.min():.3f}, mean={policy.mean():.3f}, max={policy.max():.3f}")
    print(f"  Value preds:   min={value.min():.3f}, mean={value.mean():.3f}, max={value.max():.3f}")
    print()

    for i in range(X_t.shape[0]):
        single_policy = masked_label_smoothing_loss(
            policy[i].unsqueeze(0), y_t[i].unsqueeze(0), lm_t[i].unsqueeze(0)
        )
        single_value = nn.MSELoss()(value[i].unsqueeze(0), win_t[i].unsqueeze(0))

        p_nan = torch.isnan(single_policy).item()
        v_nan = torch.isnan(single_value).item()
        status = ""
        if p_nan or v_nan:
            parts = []
            if p_nan:
                parts.append("policy_loss NaN")
            if v_nan:
                parts.append("value_loss NaN")
            status = f"  <-- {', '.join(parts)}"

        board, _ = reconstruct_board_from_state(X_t[i].cpu())
        from_sq = y_t[i, 0].item()
        plane_idx = y_t[i, 1].item()
        n_legal = legal_counts[i].item()
        val_target = win_t[i, 0].item()
        val_pred = value[i, 0].item()

        print(f"  pos {i:3d}: FEN={board.fen()}")
        print(f"           move=(from_sq={from_sq}, plane={plane_idx}), "
              f"n_legal={n_legal}, val_target={val_target:.4f}, val_pred={val_pred:.4f}")
        print(f"           policy_loss={single_policy.item():.6f}, "
              f"value_loss={single_value.item():.6f}{status}")


# ---------------------------------------------------------------------------
# Pass 1: read all 30 games at once, exactly like the training loop
# ---------------------------------------------------------------------------
model = load_model()
value_criterion = nn.MSELoss()

print(f"\n{'='*60}")
print(f"PASS 1: loading all games from {DEBUG_PGN} at once (n_data=30)")
print(f"{'='*60}")

with open(DEBUG_PGN) as fp:
    X, y, win, legal_masks = createData(fp, n_data=30, training_mode=False)

if not X:
    print("ERROR: createData returned empty — check that debug.pgn exists and is non-empty.")
    exit(1)

print(f"Loaded {len(X)} positions from {DEBUG_PGN}")

policy_loss, value_loss, policy, value, X_t, y_t, win_t, lm_t = run_batch(
    model, X, y, win, legal_masks
)
total_loss = policy_loss + value_loss

p_nan = torch.isnan(policy_loss).item()
v_nan = torch.isnan(value_loss).item()

print(f"policy_loss = {policy_loss.item():.6f}  {'<-- NaN!' if p_nan else 'OK'}")
print(f"value_loss  = {value_loss.item():.6f}  {'<-- NaN!' if v_nan else 'OK'}")
print(f"total_loss  = {total_loss.item():.6f}")

if not (p_nan or v_nan):
    print("\nNo NaN detected in the 30-game batch. The crash may have involved positions")
    print("from outside this game range. Consider widening TARGET_START/END in debug_find_game.py.")
    exit(0)

# ---------------------------------------------------------------------------
# Pass 2: NaN confirmed — re-run game by game to find the offending game(s)
# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print("PASS 2: re-running game-by-game to find the offending game")
print(f"{'='*60}\n")

nan_found = False

with open(DEBUG_PGN) as fp:
    game_num = 0
    while True:
        game = chess.pgn.read_game(fp)
        if game is None:
            break
        game_num += 1

        moves = list(game.mainline_moves())
        header_str = (f"game {game_num}: {game.headers.get('White','?')} vs "
                      f"{game.headers.get('Black','?')}, "
                      f"result={game.headers.get('Result','?')}, moves={len(moves)}")

        pgn_str = str(game)
        game_fp = io.StringIO(pgn_str)
        X_g, y_g, win_g, lm_g = createData(game_fp, n_data=1, training_mode=False)

        if not X_g:
            print(f"  {header_str}: SKIPPED by createData (encoding error or 0 positions)")
            continue

        pl, vl, pol, val, X_t, y_t, win_t, lm_t = run_batch(model, X_g, y_g, win_g, lm_g)

        if torch.isnan(pl).item() or torch.isnan(vl).item():
            nan_found = True
            p_nan = torch.isnan(pl).item()
            v_nan = torch.isnan(vl).item()
            print(f"NaN in {header_str}")
            print(f"  policy_loss={'NaN' if p_nan else f'{pl.item():.6f}'}  {'<-- NaN!' if p_nan else ''}")
            print(f"  value_loss ={'NaN' if v_nan else f'{vl.item():.6f}'}  {'<-- NaN!' if v_nan else ''}")
            print()
            print_position_diagnostics(model, X_t, y_t, win_t, lm_t, pol, val)
            print()
        else:
            print(f"  OK  {header_str} | "
                  f"policy={pl.item():.4f}, value={vl.item():.4f}, "
                  f"positions={len(X_g)}")

if not nan_found:
    print("\nNaN appeared in the combined batch but not in any individual game.")
    print("This can happen when label smoothing interacts across positions from different games.")
    print("The combined batch loss is the authoritative check — review the Pass 1 diagnostics above.")
    # Print diagnostics on the full combined batch anyway
    print()
    print("Full batch diagnostics:")
    with open(DEBUG_PGN) as fp:
        X, y, win, legal_masks = createData(fp, n_data=30, training_mode=False)
    pl, vl, pol, val, X_t, y_t, win_t, lm_t = run_batch(model, X, y, win, legal_masks)
    print_position_diagnostics(model, X_t, y_t, win_t, lm_t, pol, val)
else:
    print("\nDone. NaN source identified above.")
