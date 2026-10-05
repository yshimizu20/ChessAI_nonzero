# bench/batched_mcts/results: what each directory answered

Evidence of stage 3 of the MCTS speed-up (`tasks/todo_batched_mcts.md`,
`tasks/todo_lockstep_defaults.md`, `tasks/todo_rolling_chunks.md`). Every
number below is quoted from a file in the named directory; the generator
script is named where one exists. Model: gen_03 throughout.

| directory | question | verdict |
|---|---|---|
| `2026-10-03_plan/` | Before the batched-MCTS plan: what does one net call cost on MPS vs CPU, how do 1/4/8 processes contend, how do B 16/64/256 batches scale? | Sizing input for the plan (`tasks/todo_batched_mcts.md` §2). Raw `.jsonl`/`.json` from `measure.py`; the same measurement set as `baseline_2026-10-03/`, taken at planning time. |
| `baseline_2026-10-03/` + `baseline_2026-10-03_summary.md` | Same-day repeat of the above, as the pre-implementation baseline (plan §6.0). | Both sanity checks pass: 8-process CPU 5,698 sims/s; 4 × 64 GPU 37,012 pos/s. `summarize.py` output. |
| `gates/` | The plan's validation gates. **6a**: NEW code with `--lockstep off` equals BASE byte for byte. **6b**: lockstep equals sequential byte for byte, tree reuse off and on (`gate_6b.py`). **6c**: MPS batched numerics agree with CPU, and the search picks the same moves (`gate_6c.py`). **6d**: throughput, 8 workers, 1,024 games, lockstep on MPS vs CPU (`run_6d.sh`, `sampler.py`, `summarize_6d.py`). | 6a, 6b, 6c pass. 6d: **1.953× (set 1), 1.972× (set 2)** against a 2.0× gate and a predicted 2.8–3.2×; the user accepted and merged (PR #5). `6d_summary.md` is the historical read; `6d_summary_tolerance.md` re-reads the same runs under the later contamination tolerance (FAIL / INCONCLUSIVE, one GPU sample in a CPU run). Peak RSS per GPU worker 414–493 MB at chunk 128. |
| `sweep/` | Step 3a: which `--workers` × `--lockstep-games` is fastest, and why did "fewer processes, bigger batches" lose? (`sweep_md.py` → `sweep_summary.md`; `profile_md.py` → `profile_*.md`.) | **8 × 64 (today's defaults) stays: 116.8 pos/s** (mean of S1 and its overnight repeat R2, 0.18% apart); 8 × 32 (R1) ties at −1.25% inside the 2% margin (`decide_b.py`), and 4 workers at B 64/128/256 are 37–44% slower. Throughput follows cores in use; at B 64 an estimated 10–15% of a worker's time is inside net calls, so a bigger B cannot amortize much, and at 4 workers a bigger B cost *more* CPU per evaluation (cause not established). Profiles correct two plan numbers (2 `.cpu()` syncs per call; input `.to` 367 µs). Memory ~1.85 MB per game of chunk → recommended `--chunk 625 --games 10000`. Overnight 2026-10-05 (`run_overnight.sh`, log `overnight_2026-10-05.log`): `profile_load.md` = one cProfiled worker under a 7-worker load at B 64 and B 32; at B 64 the top CPU cost is `board.copy()` copying the move stack (32.1% of the profiled worker's cProfile time; 28.1% under the uniform per-call overhead model), then `_legal_move_indices` (23.6% / 22.6%). Hypotheses, untested: `tasks/todo_cpu_bottlenecks.md`. |
| `rolling/` | Step 3b, gate 1 step 0: is the end-of-chunk drain worth removing with rolling chunks? Estimate from the S1 sweep run, no new code (`summarize_rolling.py` → `gate1_summary.md`, `gate1.json`). | **Not built.** Drain idle 4.55% of the run; estimated gain 3.0–4.8% (biased high) against a 5% bar; a pass would need 6.5–10.2% idle. The plan's rule asked for three confirming runs (~2.3 h); the user stopped at the estimate (2026-10-04). Record kept so the question does not come back. |

Conventions shared by every directory: `6d_<run>.meta.json` is a copy of the
run's `meta.json` (`batch_hist`, `peak_rss_mb`, `wall_seconds`, args);
`6d_<run>.samples.jsonl` is the 5-second load sampler (`sampler.py`): load
averages, GPU utilization, RSS and %CPU of the run's processes, top foreign
processes. A run is contaminated when a foreign process is above 100% CPU in
more than 10% of samples or in 12 consecutive samples (`summarize_6d.py`).
