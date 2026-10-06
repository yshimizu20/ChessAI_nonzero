# Gate 1, step 0 prior (no new run)

Sweep cells: sweep_P8_B64 (first = winner). W 8, B 64, 4096 games, chunk 512 (one chunk per worker).

| run | positions | wall s | pos/s | mean batch | extra calls | tail share (pos) | tail share (steps) | job s min/mean/max | idle | slowest worker rank | flagged share | top foreign | contaminated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sweep_P8_B64 | 320440 | 2746.0 | 116.7 | 51.4 | 116320 | 3.04% | 20.79% | 2504 / 2620 / 2744 | 4.55% | 2 | 0.37% | PerfPowerServices x1, duetexpertd x1 | no |

Symbols: {'W': 8, 'B': 64, 'C_min': 256, 'G_gate': 4096, 'C_big': 1250, 'G_big': 10000, 'G_min': 10240, 'n': 4}

- c_call band: 2.29 .. 5.67 ms per batched call (from bench/batched_mcts/results/sweep/profile_summary.md)
- extra calls (mean over runs) 116320; drain_s per worker per drain 33.3 .. 82.4 s; mean wall 2746.0 s
- prior drain gain at C_min (4 drains per worker at G_min 10240) = U_prod(C_min): **1.94% .. 4.80%**
- idle per run: 4.55%; idle_B 4.55%, s_idle 0.00%; slowest worker spawn ranks [2] (one run: rank check needs two)
- idle_prod band (scale 0.64 to C_big 1250): 2.91% .. 4.55%; U_prod(C_big): **3.00% .. 4.76%** (biased high: an early finisher frees the GPU for the rest; the plan's late-jobs check is vacuous for one chunk per worker, see the JSON)
- comparator C_big: prior U* = **3.00% .. 4.76%**; m 2.00% (pos/s spread of 1 runs, floor 2%), m_U 2.00%
- idle_B needed for gate 1 to pass (U band lower end >= 5% + m_U = 7.00%): 10.22% if the imbalance is statistical (2.25x the measured idle_B), 6.54% if systematic (1.44x the measured idle_B)

**Decision: RUN gate 1 (measure): upper end 4.76% >= 5% - m = 3.00%**

## Decision recorded (user, 2026-10-04): stop, do not build rolling chunks

- §1 answer: big parts accepted, so the comparator is `--chunk C_big` and rolling chunks can only win load balance (`U_prod(C_big)` above).
- The prior does not meet the plan's stop rule (the decision line above), so the plan calls for the gate-1 runs: A1, A2 and B2, three more runs of S1's length (S1 reused as B1). The user stopped here instead. Gate 1 passes only if the band's lower end reaches 5% + m_U; the "idle_B needed" line above gives the idle that takes, for a statistical and for a systematic imbalance, against the one S1 measured. Fail or inconclusive, the likely outcomes, both mean "do not build".
- The step-3a sweep winner is 8 x 64 (`results/sweep/sweep_summary.md`), so the symbols above are at 8 x 64.
- Chunk recommendation: `sweep_summary.md` estimates that `C_big` (one chunk per worker at 10,000 games) needs most of this 24 GB Mac's memory, and recommends `--chunk 625 --games 10000`: two chunks per worker, so one drain per worker where the `U_prod(C_min)` line prices `n` of them.
