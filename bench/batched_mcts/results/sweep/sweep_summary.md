# Lockstep (workers x batch) sweep, 2026-10-04

Plan: `tasks/todo_lockstep_defaults.md` §4.3. Every cell: `--games 4096 --seed 11 --device mps --lockstep on`, gen_03, 100 simulations, `--chunk = 4096 / --workers` (one chunk per worker), run from `research/lockstep-defaults` at 7f5db05 through `run_6d.sh`.

## summarize_6d.py table

| run | positions | wall s | pos/s | mean plies | draw rate | capped | peak rss MB (meta) | sampler max rss MB (top 3) | mean batch | b<32 | b<8 | GPU util mean/max | load1 | sample coverage | flagged share | max consecutive | contaminated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sweep_P8_B64 | 320440 | 2746.0 | 116.7 | 78.35 | 0.050 | 6 | 1164.6 | 1164, 1150, 1147 | 51.4 | 20.8% | 13.1% | 54/64 | 1.9-9.6 | 99% | 0.4% | 1 | no |
| sweep_P4_B64 | 320440 | 4347.6 | 73.7 | 78.35 | 0.050 | 6 | 1305.0 | 1305, 1303, 1301 | 57.0 | 11.4% | 7.1% | 42/60 | 2.5-8.6 | 99% | 8.5% | 24 | YES |
| sweep_P4_B128 | 320440 | 4897.9 | 65.4 | 78.35 | 0.050 | 6 | 1745.5 | 1736, 1617, 1525 | 101.6 | 17.7% | 10.3% | 38/54 | 3.5-7.2 | 99% | 2.4% | 8 | no |
| sweep_P4_B256 | 320440 | 4878.0 | 65.7 | 78.35 | 0.050 | 6 | 2165.5 | 1929, 1891, 1832 | 166.0 | 25.8% | 15.3% | 37/64 | 1.9-6.4 | 98% | 0.2% | 1 | no |

sweep_P8_B64 flags (within tolerance): 0.4% of 543 samples with a foreign process > 100% CPU (max 1 in a row; top: PerfPowerServices x1, duetexpertd x1); GPU > 20% in a CPU run []

sweep_P4_B64 contamination: 8.5% of 860 samples with a foreign process > 100% CPU (max 24 in a row; top: mediaanalysisd x62, corespotlightd x6, spotlightknowledged.updater x3, PerfPowerServices x2, WindowServer x1); GPU > 20% in a CPU run []

sweep_P4_B128 flags (within tolerance): 2.4% of 967 samples with a foreign process > 100% CPU (max 8 in a row; top: corespotlightd x11, mediaanalysisd x8, suggestd x3, PerfPowerServices x1); GPU > 20% in a CPU run []

sweep_P4_B256 flags (within tolerance): 0.2% of 958 samples with a foreign process > 100% CPU (max 1 in a row; top: corespotlightd x1, duetexpertd x1); GPU > 20% in a CPU run []

## Ranking and decision (§4.4)

| rank | cell | workers x B | pos/s | vs winner | cores busy (mid-run) | CPU ms per evaluation | net calls/s | peak RSS MB per worker |
|---|---|---|---|---|---|---|---|---|
| 1 | S1 `sweep_P8_B64` | 8 x 64 | 116.7 | +0.0% | 7.20 | 0.649 | 216 | 1165 |
| 2 | S2 `sweep_P4_B64` | 4 x 64 | 73.7 | -36.8% | 3.51 | 0.501 | 123 | 1305 |
| 3 | S4 `sweep_P4_B256` | 4 x 256 | 65.7 | -43.7% | 3.80 | 0.608 | 38 | 2166 |
| 4 | S3 `sweep_P4_B128` | 4 x 128 | 65.4 | -43.9% | 3.69 | 0.593 | 61 | 1746 |

- Noise margin m = 2% (floor; no repeat cell, see deviations). Runner-up is -36.8% from the winner, far outside m: no tie.
- **Winner: S1 (8 workers x B 64), 116.7 pos/s** = 2.04x the CPU comparator (BASE 57.2 pos/s from 6d, `--games 1024`, 8 CPU workers; a different game set, so approximate). This is today's default, so no default changes.

## Why fewer processes with bigger batches lost (the §2.3 hypothesis is falsified)

- Throughput follows the number of cores in use. This Mac is an M4 Pro (10 performance + 4 efficiency cores); 8 workers fit on the performance cores. 4 workers cut CPU per evaluation (less contention) but use half the cores.
- The per-call MPS cost (`profile_summary.md`: 2.3-4.2 ms without the sync, 3.8-5.7 ms with it) is about a tenth of the run's CPU at B 64 (net calls/s x per-call cost / cores busy). §2.3 sized it from a profile at mean batch 6, where it dominates; at B 64 it is already amortized, so a bigger B can save little.
- At 4 workers, B 128 and B 256 cost more CPU per evaluation than B 64. `profile_batch.md` (1 worker, short runs) shows the direction: per evaluation, `copy._reconstruct` (the `board.copy()` move stack) and `_legal_move_indices` grow by 37% and 20% from B 64 to B 128 (more live games, more memory touched per step), while the per-call costs fall. Those short runs do not reach the sweep's batch sizes and have no cross-process cache sharing, so they show the direction, not the size of the effect.

## Production recommendation (§4.4)

- `--workers 8 --lockstep-games 64` (today's defaults), `--chunk >= 256`, `--games` a multiple of 8 x chunk.
- Memory: peak RSS per worker grows with the chunk (finished games' records stay in memory until the chunk ends): 455 MB at chunk 128 (6d GPU runs, mean) and 1165 MB at chunk 512 (S1), about 1.85 MB per game of chunk. Linear estimate: 1373 MB at chunk 625, 2528 MB at chunk 1250 (x 8 workers = 19.8 GB on a 24 GB Mac).
- **Recommended for ~10,000 games: `--workers 8 --lockstep-games 64 --chunk 625 --games 10000`** (2 chunks per worker, one drain between them; est. 10.7 GB in total).
- No-drain upper bound (what the sweep measured): one chunk per worker, `--chunk 1250 --games 10000`; check memory first.

## Deviations from the plan (user decisions, 2026-10-04)

- S2 is flagged contaminated (`mediaanalysisd` at up to 345% CPU, 24 samples in a row). The rule says rerun once; the user decided not to rerun: the gap to S1 (-37%) is far larger than the load could explain.
- S5 (2 x 256) and S6 (repeat) were not run, at the user's decision, after S2-S4 lost to S1 by 37-44%. So `m` is the 2% floor, not a measured spread; the ranking does not depend on it.
- The B 64 vs B 128 profiles (`profile_batch.md`) are an addition, with 50 simulations and games = B, to keep each under 1/10 of a sweep cell.

