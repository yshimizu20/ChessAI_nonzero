# ISSUES.md, parallel work board

Verified issue backlog for ChessAI_nonzero, written so multiple agents can work concurrently without stepping on each other. Every issue below was verified against the code (file:line evidence included); do not re-verify unless the code has changed since 2026-07-22.

## Coordination rules

1. **Claim before working.** Set `Status` to `CLAIMED (<agent-name>)` in the board below, in a commit of its own or via the orchestrator. Never start an issue whose status is not `OPEN`.
2. **Lanes are the unit of parallelism.** Issues in the same lane touch the same files: one agent per lane at a time. Issues in different lanes are safe to run concurrently.
3. **One branch per issue** (or per lane if the agent takes a whole lane). Branch name: `fix/<issue-id>-short-slug`.
4. **Retrain-coupled issues (marked RT)** invalidate existing checkpoints. They should be merged to a shared `retrain` integration branch and a single retrain run started only when all claimed RT issues have landed. Do not retrain per-issue.
5. **Done means verified.** Each issue lists acceptance criteria. Check them, then record completion the way the four finished issues below already do: drop the row from the status board and replace the issue section with a one-line parenthetical in its lane, naming what landed and how it was verified. (This describes existing practice; earlier wording said to set `Status` to `DONE`, which no completed issue actually used.) A partially landed issue stays `OPEN` with a note scoping the remainder, so rule 1 still permits an agent to pick up the rest.
6. Existing tests must stay green: `pytest -v` (CI runs py3.9/3.10/3.11). New behavior needs new tests where a test is listed in the acceptance criteria.

## Status board

| ID  | Title                                   | Sev      | Lane | RT  | Status | Owner |
|-----|-----------------------------------------|----------|------|-----|--------|-------|
| E1  | Strength evaluation harness (arena)     | Critical | A    |     | OPEN   |       |
| T11 | Add halfmove/repetition state planes    | Med      | B    | RT  | OPEN   |       |
| T4  | Scale up model capacity                 | High     | C    | RT  | OPEN   |       |
| T5  | Shuffle buffer + true position batches  | High     | D    | RT  | OPEN   |       |
| T9  | Real LR decay schedule                  | Med      | E    | RT  | OPEN   |       |
| H13 | Eval metrics: CE-comparable loss, better set | Low | E    |     | OPEN   |       |
| H10 | Fix or quarantine self_play.py          | Med      | F    |     | OPEN   |       |
| H15 | Fresh-clone guard for run.py            | Med      | F    |     | OPEN   |       |
| H16 | Doc fixes (params, tanh, Readme status) | Low      | G    |     | OPEN   |       |

Lane file ownership (an agent claiming a lane owns writes to these files for the duration):

| Lane | Files owned |
|------|-------------|
| A | new files only: `chess_engine/evaluation/`, `chess_engine/search/`, plus a small read-only import of `model.py`, `state.py`, `utils.py` |
| B | `chess_engine/utils/state.py` (createData, createStateObj), related tests |
| C | `chess_engine/model/model.py`, related tests |
| D | `chess_engine/utils/dataloader.py`, the data-loading half of `chess_engine/supervised_learning.py` (lines up to ~62 and get_data call sites) |
| E | training-loop half of `chess_engine/supervised_learning.py` (optimizer, scheduler, eval block) |
| F | `chess_engine/self_play.py`, `run.py` |
| G | `Readme.md`, `REPO_INDEX.md`, docstrings only |

Note: lanes D and E both touch `supervised_learning.py`. If both are active simultaneously, agents must coordinate through the orchestrator on that one file, or serialize D before E.

Verified NON-issues (do not "fix" these): tanh+MSE value training (standard AlphaZero, no saturation observed), policy/value loss weighting (per-head grad norms healthy, value head often gets the larger gradient), the 73-plane move encoding (correct, round-trip tested), train/test leakage (none: validation month 2020-06 precedes the training range).

---

## Lane A: evaluation and search (new code, fully parallel-safe)

### E1. Strength evaluation harness
- **Problem:** No way to measure playing strength. No arena, no Elo estimate, no interface for a human to play the model. Only signal is Top-1/Top-5 accuracy (`supervised_learning.py:601-613`), which is inflated by forced moves and says nothing about play.
- **Build:**
  1. `chess_engine/evaluation/arena.py`: play N games between two agents (model checkpoint vs model checkpoint, and model vs Stockfish at a capped Elo/skill level via `chess.engine.SimpleEngine`). Alternate colors, small opening randomization (sample from first 4 plies of book lines or temperature on the policy) so games are not identical. Output: W/D/L, Elo diff with confidence interval, PGN dump of all games.
  2. `chess_engine/evaluation/play.py`: human vs model. Minimal is fine: terminal loop taking UCI/SAN input rendering the board each ply (`debug_visualization.visualize_board_ascii` exists at `chess_engine/utils/debug_visualization.py:181`), or a tiny web board if quick. Must show the model's top-3 candidate moves and value estimate each ply so the human can inspect what it is thinking.
  3. A model-agent wrapper both of the above share: `load checkpoint -> board -> move`, using canonical state (`createStateObj`), legal-mask over the 8x8x73 policy, and selection = argmax or temperature sample. Note: much of this already exists untracked — `chess_engine/inference.py` (shared wrapper), `play.py` (human play), `match.py` (arena), with the MCTS agent (`chess_engine/search/mcts.py`) already dropping in behind the wrapper; review/extend those instead of building from scratch.
- **Existing pieces to reuse:** move-selection logic in `self_play.py:145-182` (read it, do not import the module, it crashes at import, see H10); `debug_visualization.py` ASCII board; checkpoints in `checkpoint/saved_models/model_{2000..100000}.pth`.
- **Acceptance:** arena runs model_100000 vs model_2000 and reports a large positive score for the later checkpoint (sanity check); arena runs vs Stockfish skill-capped and reports a result; a human can complete a full legal game against the model in the play interface; no illegal move is ever emitted (legal mask enforced).

(E2, port MCTS to the current model format, was completed and verified 2026-07-22: `chess_engine/search/mcts.py` + `chess_engine/inference.py`, PUCT/Dirichlet/temperature, sign chain verified, tests 14/14; the arena-superiority half of its acceptance is deferred to the retrain gate, step 4.)

---

## Lane B: data semantics in state.py (retrain-coupled)

### T11. Add halfmove-clock and repetition planes (optional, decide before retrain)
- **Problem:** The 21-plane state (`state.py:92-103`) has no halfmove clock, no repetition count, no history. The net cannot see 50-move-rule progress or threefold repetition, so it cannot learn to avoid shuffling draws when ahead.
- **Fix if taken:** add planes: halfmove_clock/100 (constant-fill), repetition count (constant fill 0/0.5/1 for 0/1/2 prior occurrences via `board.is_repetition`). Bump `STATE_CHANNELS`, update `model.py` input (coordinate with Lane C), update `reconstruct_board_from_state` in debug_visualization and canonicalization tests.
- **Note:** structural change, biggest blast radius of the RT set. If time-constrained, defer.
- **Acceptance:** canonicalization tests green with new channel count; round-trip reconstruct still works; model forward pass accepts the new shape.

---

## Lane C: model architecture (retrain-coupled)

### T4. Scale up model capacity
- **Problem:** 4 blocks x 64 channels = 384,296 params. Training shows textbook underfitting: train policy loss MA and test policy loss both flat at ~1.92 from step 20k to 100k, Top-1 stuck at 47-48%. Capacity is the primary ceiling for the current engine. (Reference nets that hit 55-60% Top-1 are millions of params; AlphaZero tower is 20x256.)
- **Fix:** make the default meaningfully larger within local-hardware budget (MPS/CPU): suggest 10 blocks x 128 channels (~3.7M params) as the new default, keep `num_blocks`/`num_channels` args. Fix the stale "~611K" docstring while in the file (coordinate with H16 so it is done once).
- **Acceptance:** `print_model_summary` reports the new count; forward pass shape test green; a 200-step smoke train run on the new architecture shows decreasing loss and no NaN.

(T14, remove BatchNorm from the final policy logits, was completed and verified 2026-07-22: policy head is now Conv3x3->BN->ReLU->Conv1x1 (raw logits, params 383,830); an MPS backward crash it exposed — non-contiguous gradient into the final 1x1 conv, torch-2.5.1 MPS conv-backward — was fixed with a contiguous grad hook in `masked_label_smoothing_loss` (`supervised_learning.py:96-97`, MPS-gated); 4-step MPS smoke train loss-decreasing, both loss paths OK, full suite 90 green. Old checkpoints are unloadable in the new architecture — see retrain gate step 4.)

---

## Lane D: data loading (dataloader.py + loader half of supervised_learning.py)

### T5. Shuffle buffer and true position batches (retrain-coupled)
- **Problem (as filed):** `batch_size` was 30 GAMES, not positions: one optimizer step stacked all ~2,100-2,700 positions from 30 consecutive games in file order. No shuffle/sampler exists anywhere in the SL path, and wraparound repeats the identical order every epoch. Highly correlated gradients. The batching half is now fixed; see the partial-landing note below for what is left.
- **Fix:** decouple ingestion from batching. Maintain a position-level shuffle buffer (e.g. 50k-100k positions): refill by reading games, `random.shuffle`, then emit fixed-size position batches (e.g. 1024) per optimizer step. Keep byte-position checkpointing semantics (buffer contents may be lost on resume; that is acceptable, note it in the checkpoint log).
- **Acceptance:** unit test: two consecutive emitted batches contain positions from many distinct games (not one contiguous game block); training step count semantics documented (positions/step now fixed); 200-step smoke run trains stably.
- **PARTIAL, batching half landed 2026-07-24; the shuffle is still outstanding.** `batch_size` is now a position count (`supervised_learning.py:51`) and `DataLoaderCluster.get_data` returns exactly that many, buffering the overshoot; the position target is pushed down into `createData` via `min_positions`, so a refill asks for the shortfall instead of a fixed game count and the carry-over stays under one game (measured 0-176 positions, was 7-2872). This was forced by an OOM kill, not by T5: variable batch shapes (2008-2925 positions, 107 distinct in 120 steps) stopped the MPS caching allocator reusing blocks, so it reserved 8.2 GB to serve 370 MB of live tensors and grew until the process died. After the fix, 400 steps hold one shape with RSS peak 681 MB and the reserved high-water flat at 3157 MB. Throughput, measured end-to-end in wall clock (PGN parsing and tensor construction included, not GPU-kernel time), at a matched batch (~2560 both sides): 4,164 -> 9,165 positions/s, a 2.2x gain attributable to the fixed shape. The current 1280-position config measures ~11,500 positions/s end-to-end, but that also includes the effect of the smaller batch and is not like-for-like. Note this is a different quantity from the ~27-30k positions/sec in the `batch_size` comment block, which is not labelled as to measurement boundary; all figures here are MPS, resumed from step 25000. **Still missing:** the shuffle buffer. Positions are emitted in file order, so the acceptance criterion above (consecutive batches drawing from many distinct games) still fails and gradients remain correlated. Note when resuming: buffered-but-unemitted positions sit past the checkpointed byte offset and are skipped, which the fix section already deems acceptable — now bounded by one game rather than one whole read.

(H6, checkpoint dir split-brain on error resume, was completed and verified 2026-07-24: every artifact now resolves through one directory — `save_checkpoint` derives `ckpt_dir` from `self.checkpoint_file` for `optimizer/scheduler/scaler.pth` and for `os.makedirs`, and the periodic model save uses `saved_models_dir` derived the same way (`supervised_learning.py:83`, applied at the periodic save in the train loop); with `CHESS_CHECKPOINT_DIR` unset both resolve to `checkpoint/` exactly as before, and `run.py` reads weights back from the same place it wrote them. Acceptance added to `tests/test_checkpoint_system.py` as three real assertions — artifacts land together, a missing target dir is created, and the model-save path is not hardcoded — verified to fail against the pre-fix hardcoding; full suite 100 green.)

(H12, fix EOF/wrap detection heuristic, was completed and verified 2026-07-22: `createData` gained `return_stats=True` returning `(games_read, eof)` with the default 4-tuple path unchanged (backward compatible, all existing callers untouched); `DataLoader`/`DataLoaderCluster` now wrap and advance files on true EOF (`read_game()==None`) with exact `game_count`, never on short position counts from dropped games; `tests/test_dataloader_eof.py` 5/5, full suite 90 green.)

---

## Lane E: training loop config (training half of supervised_learning.py)

### T9. Real LR decay schedule (retrain-coupled)
- **Problem:** `StepLR(step_size=5000, gamma=0.99)` decays 1% per 5k steps: LR is still 0.82x initial after 100k steps, effectively constant. Secondary to capacity but leaves ~1-2% Top-1 on the table.
- **Fix:** cosine decay over the planned run length (or StepLR gamma 0.3-0.5 every 30-50k steps), keep the existing 1k-step warmup, keep scheduler state in checkpoints.
- **Acceptance:** log shows LR following the intended curve over a smoke run; resume restores the schedule position.

### H13. Eval metrics cleanup
- **Problem:** Reported test policy loss uses the label-smoothing loss (floor ~0.61 with ~29 legal moves), so 1.92 reported is ~1.31 CE-equivalent and not comparable across smoothing settings (`supervised_learning.py:584`). Eval set is 8,486 positions from 100 games of a single month (`max_positions = 100` at line 39 reflects a wrong belief, though Top-1/loss do use the full set; only the logit-quantile line slices the first 100 positions non-randomly). Top-1 is inflated by forced moves/recaptures.
- **Fix:** additionally report plain CE (smoothing=0) at eval; sample the quantile positions randomly; optionally add a second eval slice filtered to non-forced positions (>5 legal moves, say) and report Top-1 on both.
- **Acceptance:** eval log lines show both smoothed and plain CE; numbers self-consistent on a smoke run.

---

## Lane F: dead code and entry-point hygiene

### H10. Fix or quarantine self_play.py
- **Problem:** Three confirmed defects: (1) import-time crash, module-level `DataLoader("filtered/output-2015_01.pgn")` on files that do not exist (`self_play.py:26`, so `import chess_engine.self_play` raises FileNotFoundError); (2) `policy_criterion` used at line 109 but never defined (NameError if reached); (3) self-play winner label is White-absolute (`self_play.py:188-197`) while the SL value convention is side-to-move perspective (`state.py:364`): mixing the two would corrupt value training. Currently dead code (nothing imports it), but it hard-fails the moment the RL stage is attempted.
- **Fix (minimum):** move the module-level loader construction into `train()` behind lazy init so import is safe; define or import the criterion; convert winner labels to side-to-move perspective to match SL. Alternatively, if E1/E2 supersede this module, delete it and note that in REPO_INDEX.md (deletion needs user sign-off first).
- **Acceptance:** `import chess_engine.self_play` succeeds in a test; perspective convention documented in the module docstring.

### H15. Fresh-clone guard for run.py
- **Problem:** On a fresh clone `python run.py` dies at import: `supervised_learning.py:61` instantiates `DataLoaderCluster` at module import, which hits `os.listdir("data/training")` (`dataloader.py:74`), FileNotFoundError before run.py's own checkpoint listing (line 17) is even reached. CI stays green because no test imports the training module, so green CI is not evidence the entry point works.
- **Fix:** friendly startup checks: if `data/training/` missing or empty, print what to download and where to put it, exit cleanly; same for `checkpoint/saved_models/` (missing dir = start from step 0, create it). Consider making cluster construction lazy (inside `train()`) so importing the module is side-effect free; coordinate with Lane D if active.
- **Acceptance:** in a scratch clone without data: `python run.py` exits with a clear message, no traceback; with data present, behavior unchanged.

---

## Lane G: documentation

### H16. Doc fixes
- **Problem:** (1) `model.py:25` docstring says "~611K parameters", actual default is 384,296 (becomes stale again after T4, fix to describe the formula or the new default). (2) `REPO_INDEX.md` contradicts itself on tanh: line ~55 claims training runs raw without tanh, line ~97 correctly says trained with `apply_tanh=True`; the code truth is tanh applied in BOTH training and eval (`supervised_learning.py:329`, `model.py:67`). (3) `Readme.md` advertises an SL -> RL -> play pipeline with an empty "Current Status"; only SL is wired.
- **Fix:** correct all three; add a short "current status" section to Readme (SL wired and trained to step 100k, eval harness/search per E1/E2, self-play status per H10). Update REPO_INDEX.md gotchas as other issues in this file land.
- **Acceptance:** no remaining claim in the three docs contradicts the code on: param count, tanh, pipeline status, data-year coverage.

---

## Retrain gate (applies to all RT issues)

T4, T5, T9 (and T11 if taken) all invalidate `checkpoint/saved_models/*` because they change data semantics, architecture, or optimization. T3, T7, T8, T14 (value targets, 2024/25 data, last-move drop, policy-head BN) are already fixed in code — verified 2026-07-22 — but existing checkpoints were trained before those fixes, so they take effect in the same retrain run. T14 additionally makes old checkpoints strictly unloadable (state_dict key/shape mismatch). Process:
1. Land all claimed RT issues on the `retrain` integration branch, tests green.
2. Archive the old `checkpoint/` (rename `checkpoint_100k_baseline/`), keep it: it is the E1 arena baseline opponent.
3. Single fresh training run from step 0. Watch: policy loss decreasing past the old 1.92 floor, Top-1 exceeding 48% on the (H13-updated) eval, no NaN (error-checkpoint machinery is in place).
4. Arena (E1): new checkpoint vs old model_100000 as the decisive strength check; also MCTS agent vs raw-policy agent of the same new checkpoint (>65% score over 50+ games — this is the deferred E2 acceptance). Note: old model_100000 cannot load into the new architecture (T14), so the baseline agent needs the pre-T14 model class from git history — and the old checkpoints currently sit in ~/.Trash, restore them to `checkpoint_100k_baseline/` first.
