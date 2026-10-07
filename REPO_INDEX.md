# ChessAI_nonzero — Repo Index

Navigation index for this repo. Use it to jump straight to the file you need instead of re-reading everything. Line-count and spec numbers reflect the state at the time this was written; treat them as a map, not a contract.

## What this is

A chess engine trained with an AlphaZero-style approach. A CNN with a shared ResNet trunk and two heads (policy + value) is trained by **supervised learning** on Lichess Elite PGN games. A self-play reinforcement-learning loop also exists but is secondary / partly stale (see notes). Written in Python + PyTorch, wrapping `python-chess` for board logic.

- Entry point: `run.py`
- Core package: `chess_engine/`
- Training data: `data/training/*.pgn` (65 monthly Lichess Elite files, 2020-07 → 2025-11), validation: `data/validation/lichess_elite_2020-06.pgn`
- Checkpoints: `checkpoint/` (weights + optimizer/scheduler/data-position state)

---

## Directory map

```
run.py                          # entry: resume SL training for +100k steps from latest checkpoint
chess_engine/
  supervised_learning.py        # MAIN training loop, eval, profiling, error-checkpoint; build_data(run_name)
  losses.py                     # masked_label_smoothing_loss, LABEL_SMOOTHING
  self_play.py                  # RL self-play loop (secondary; has stale refs — see notes)
  model/model.py                # ChessModel: ResNet trunk + 8x8x73 policy head + value head
  utils/
    state.py                    # board -> 21x8x8 tensor, canonicalization, legal mask, createData
    utils.py                    # 73-plane move encoding/decoding + precomputed lookup table
    dataloader.py               # DataLoader / DataLoaderCluster / TestLoader + checkpoint I/O
    debug_visualization.py      # decode moves, reconstruct board from tensor, ASCII board dump
debug_scripts/
    debug_find_game.py          # extract specific games to debug.pgn (NaN-crash repro, step 32357)
    debug_nan_loss.py           # isolate which loss (policy/value) goes NaN, game/position level
tests/                          # pytest suite (see Tests section)
data/training/*.pgn             # 65 monthly Lichess Elite PGN files
data/validation/*.pgn          # held-out validation PGN
checkpoint/
    saved_models/model_*.pth    # weights every 2000 steps (50 snapshots, up to model_100000)
    optimizer.pth / scheduler.pth   # optimizer + LR scheduler state
    pgn_checkpoint.log          # JSON: which PGN file + byte position + step + LR
notebooks/                      # exploratory notebooks (chess, dnn, policy, value, test_model, ...)
log_*.txt                       # per-run training logs (log_{start_step}.txt), gitignored
profile_results.txt             # cProfile dump from --profile mode
conda_env.yml / requirements.txt
.github/workflows/tests.yml     # CI: pytest on py3.9/3.10/3.11
```

---

## Model spec — `chess_engine/model/model.py`

`ChessModel(num_blocks=4, num_channels=64)` — AlphaZero-style dual-head CNN.

- **Input:** `21 x 8 x 8` tensor (`STATE_CHANNELS = 21`, defined in `state.py`). Board is **canonicalized**: always from side-to-move's perspective (Black positions rotated 180°).
- **Trunk:** `Conv2d(21,64,3) + BN + ReLU`, then **4 residual blocks**. Each block = `Conv→BN→ReLU→Conv→BN`, ReLU applied *after* the skip add in `forward()` (standard ResNet).
- **Policy head** (`conv_policy`, `bn_policy`): `Conv2d(64,73,3,pad=1) + BN`. Output shape **`(batch, 73, 8, 8)`** — raw logits, no ReLU/flatten/FC. This is the AlphaZero 8×8×73 move representation (64 from-squares × 73 move types).
- **Value head** (`conv_value`,`bn_value`,`fc_value1`,`fc_value2`): `Conv2d(64,4,1)+BN+ReLU → Flatten(256) → Linear(256,128)+ReLU → Linear(128,1)`. `tanh` applied **only at inference** (`apply_tanh=True`); training runs raw so MSE targets in [-1,1] don't saturate gradients / cap confidence at tanh(1)≈0.76.
- `forward(x, apply_tanh=True) -> (policy_logits (B,73,8,8), value (B,1))`
- **Parameter count (default 4×64):** ~**384K** (input 12,288 + res blocks 296,448 + policy 42,267 + value 33,293).
  - ⚠️ The docstring in `model.py` says "~611K" — **stale**, from before the policy head switched from FC-1968 to the 8×8×73 CNN format. `print_model_summary()` prints the true count at init.

### 73-plane move encoding — `chess_engine/utils/utils.py`
The policy target space. `get_73_plane_move_encoding(move) -> (from_square 0-63, plane 0-72)`:
- Planes **0-55**: queen-style moves = 8 directions × 7 distances (N, NE, E, SE, S, SW, W, NW).
- Planes **56-63**: 8 knight moves (clockwise from NNE).
- Planes **64-72**: underpromotions = 3 dirs (fwd / capture-right / capture-left) × 3 pieces (N,B,R). Queen promotions encode as plain North moves.
- `decode_73_plane_move(from_sq, plane) -> chess.Move` is the inverse.
- `_MOVE_ENCODING_TABLE` is a precomputed `(from,to,promo) -> (from_sq,plane)` dict built at import for O(1) lookup (used by `create_legal_mask`).
- Also present: legacy `create_uci_labels()` / `uci_table` / `uci_dict` (the old flat-1968 UCI label space; still imported in places, superseded by the 73-plane format).

---

## State representation — `chess_engine/utils/state.py`

- `createStateObj(board) -> torch.Tensor (21,8,8)`. **Canonical / side-to-move perspective**; Black positions rotated 180° (`rot(sq) = 63 - sq`). Piece planes built via batched bitboard unpacking.
  - Planes **0-5**: side-to-move pieces (P,N,B,R,Q,K)
  - Planes **6-11**: opponent pieces
  - Planes **12-19**: castling — for each of {my-left, my-right, opp-left, opp-right}: an availability plane (filled 1.0) + a trajectory plane (king & rook start=-1, dest=+1). Left/Right are relative to the canonical board.
  - Plane **20**: en-passant square.
- `canonicalize_move(move, rotate)` — rotate a move into canonical coords for Black.
- `create_legal_mask(board) -> Bool (8,8,73)` — legal-move mask in the 73-plane space (uses the precomputed table).
- `createData(fp, n_data, gamma=0.99, training_mode=True)` — parse PGN → `(X, y, win, legal_masks)`.
  - `y` = `LongTensor([from_square, plane_index])` per position.
  - `win` = **gamma-discounted, normalized value target** from side-to-move's perspective: first position 0, last ±1; sign flips per side to move. `gamma=1.0` = undiscounted.
  - `training_mode=True` skips legal-mask generation (faster). A game is **dropped entirely** if any move fails to encode (KeyError) — stats logged.
  - `tag = {"1-0":1.0, "0-1":-1.0, "1/2-1/2":0.0}`.

---

## Training — `chess_engine/supervised_learning.py` (main)

`train(start_step, end_step, model_path=None, profile_mode=False, debug_print=False)`

- **Device:** CUDA → MPS → CPU auto-select. `GradScaler` (mixed precision) only on CUDA.
- **Optimizer:** `AdamW(lr=1e-3, weight_decay=1e-4)`. **Scheduler:** `StepLR(step_size=5000, gamma=0.99)`. Manual **LR warmup** over first `WARMUP_STEPS=1000`.
- **Batch size:** 1280 **positions** (`batch_size`), pulled from `DataLoaderCluster.get_data`, which buffers the overshoot so every batch has the same shape. Was 30 *games* (~2,000-2,900 positions, a different shape almost every step), which made the MPS caching allocator reserve unboundedly. Positions are still emitted in file order — no shuffle (see T5 in `ISSUES.md`).
- **Losses:**
  - Policy: `masked_label_smoothing_loss` — flattens `(B,73,8,8)` → `(B,4672)`, cross-entropy on flat target `from_square*73 + plane`, label smoothing `0.1` spread over **legal moves only**, illegal moves masked to `-inf`.
  - Value: `MSELoss` vs `win`. Trained with `apply_tanh=True`.
  - `total_loss = policy_loss + value_loss` (no explicit weighting; logit-L2 reg is commented out).
- **Toggle `MASK_ILLEGAL_MOVES_TRAINING=True`** → cluster runs `training_mode=False` so legal masks are generated and passed to the loss.
- **Schedule constants:** eval every 100 steps, save every 2000, LR decay every 5000.
- **Eval** (`step % 100`): on `TestLoader` (100 positions from validation PGN) — test policy/value loss, logit quantiles, **Top-1 / Top-5 accuracy** over the full 4672-way board.
- **NaN/Inf guard:** on non-finite `total_loss`, dumps a full **error checkpoint** (`_save_error_checkpoint` → `error_checkpoint/`) and raises. `run.py --err-checkpoint` resumes from there.
- **Logging:** prints + appends to `log_{start_step}.txt` — loss (+delta, 100-step MA), grad norms (total + per-head), LR, logit min/p10/med/p90/max, value min/mean/max.
- **Profiling:** `profile_training()` / `python -m chess_engine.supervised_learning --profile [N]` → `profile_results.txt`.
- `PRINT_MAX_LOGITS` flag → per-step ASCII board dump of the most-confident sample (uses `debug_visualization`).

### `run.py` — entry point
Finds latest `checkpoint/saved_models/model_{step}.pth`, resumes training for **+100000 steps**. Flags: `--run <name>`, `--debug` (board viz), `--err-checkpoint` (resume from the run's own `error_checkpoint/`). `main(argv)` resolves the run once and passes it to `supervised_learning.build_data(run_name)`; importing the trainer does no work.

### Data loading — `chess_engine/utils/dataloader.py`
- `DataLoader` — one PGN file; tracks byte position (`get_position`/`seek_to_position`) + `game_count`; wraps to start on EOF.
- `DataLoaderCluster` — iterates all `data/training/lichess_elite_{2020..2023}-{mm}.pgn` present. **Resumes** exact PGN file + byte position from `checkpoint/pgn_checkpoint.log`. `save_checkpoint()` writes JSON metadata + `optimizer.pth`/`scheduler.pth`/`scaler.pth`. Env `CHESS_CHECKPOINT_DIR` redirects the dir.
  - ⚠️ Cluster only scans years **2020-2023** even though `data/training` has files through 2025-11.
- `TestLoader` — loads 100 validation positions once, `training_mode=False` (with legal masks), for eval.

### Self-play RL — `chess_engine/self_play.py` (secondary / stale)
`self_play(model)` plays `num_games` games: score legal moves with the policy head, take top-10, pick the move minimizing the opponent's value. `train(data_source="self-play"|"dataset")`. **Stale bits:** references nonexistent `filtered/` PGN paths and an undefined `policy_criterion` in its eval branch — not wired into `run.py`. Treat as prototype.

---

## Checkpoints — `checkpoint/`
- `saved_models/model_{step}.pth` — weights only (`state_dict`), every 2000 steps. Present: `model_2000` … `model_100000` (50 files).
- `optimizer.pth`, `scheduler.pth` — training state.
- `pgn_checkpoint.log` — JSON pointer: current run at **step 100000**, PGN idx 6 (`lichess_elite_2021-01.pgn`), byte 476182173, game ~517350, LR ≈ 8.18e-4.
- Load latest weights + resume: just run `python run.py`.

---

## Tests — `tests/` (CI: `.github/workflows/tests.yml`, py3.9/3.10/3.11, `pytest -v`)
- **Local loop** (CI still runs the full suite serially on every push):
  - `python tests/affected.py -- -n 4` — only the test files whose import closure (or conftest's) contains a file changed since the last push; `--explain` says why each was picked, `--list` only lists. Docs/notebooks select nothing; conftest/requirements/unplaceable files run everything.
  - `pytest -n 4` — whole suite on 4 xdist workers (~2 min vs ~8 serial). `pytest --lf -x` reruns last failures.
  - `conftest.py` pins `OMP_NUM_THREADS=1`: tiny nets run faster single-threaded, and workers don't oversubscribe.
- `test_73_plane_encoding.py` — 73-plane encode/decode round-trips.
- `test_canonicalization.py` — `rot`, `canonicalize_move`, canonical state symmetry White vs Black.
- `test_gamma_discounting.py` — gamma value-target decay (real games; params 0.99/0.95/1.0).
- `test_value_targets.py` — side-to-move sign flipping, result encoding, magnitude progression.
- `test_legal_mask_optimization.py` — optimized `create_legal_mask` correctness vs known positions.
- `test_checkpoint_system.py` — checkpoint save/load without running training.
- `conftest.py` — fixtures (`gamma_values`, `real_pgn_games`, `game_results`) + `calculate_expected_value` helper. `test_games.pgn` = 2 real Lichess Elite games.

---

## Environment
- `requirements.txt`: `python-chess==1.999`, `torch==2.0.1`, `numpy==1.25.1`, `pytest`.
- `conda_env.yml`: env name **`chess`** (pytorch + numpy + jupyter + python-chess via pip).
- `.gitignore` excludes `*.pgn`, `*.txt`, `*.log`, `saved_models`, `checkpoint/`, `__pycache__` — so data + checkpoints + logs are local-only.
- ⚠️ A `.conda/` env is checked into the working tree but has **no torch installed** (can't run the model there); use the `chess` conda env.

---

## Gotchas / stale spots (verify before trusting)
1. `model.py` docstring "~611K params" is stale → actual default ≈ **384K** (CNN policy head).
2. `DataLoaderCluster` scans only **2020-2023** PGNs; newer 2024-2025 files are ignored.
3. `self_play.py` has broken paths (`filtered/`) + undefined `policy_criterion` — not production.
4. `Readme.md` describes the intended SL→RL→play pipeline; only the SL stage is fully wired.
5. `debug_visualization.decode_uci_move` is deprecated (old 1968-UCI format); use `decode_73_plane_move`.
