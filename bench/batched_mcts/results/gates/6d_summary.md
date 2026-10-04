# Gate 6d, 2026-10-03

Runs: --games 1024 --chunk 128 --workers 8 --seed 11, gen_03; BASE = 02b66f3 --device cpu;
GPU = NEW --device mps --lockstep on --lockstep-games 64; NEWCPU = NEW --device cpu --lockstep off.
Order: set 1 = BASE, GPU, GPU, BASE, NEWCPU; set 2 = BASE, GPU, GPU, BASE.
Set-1 and set-2 samples were taken by the earlier sampler (every process whose
command line contains `selfplay_gen`, plus descendants); no other self-play job ran.

## summarize_6d.py output

```
| run | positions | wall s | pos/s | mean plies | draw rate | capped | peak rss MB (meta) | sampler max rss MB (top 3) | mean batch | b<32 | b<8 | GPU util mean/max | load1 | sample coverage | contaminated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| set1_1_BASE | 79176 | 1381.3 | 57.3 | 77.47 | 0.052 | 2 | None | 205, 203, 203 | - | - | - | 0/20 | 3.8-10.4 | 98% | YES |
| set1_2_GPU | 79176 | 712.6 | 111.1 | 77.47 | 0.052 | 2 | 413.9 | 411, 406, 397 | 33.1 | 51.2% | 31.9% | 56/67 | 5.7-10.5 | 99% | YES |
| set1_3_GPU | 79176 | 706.1 | 112.1 | 77.47 | 0.052 | 2 | 466.2 | 463, 433, 432 | 33.1 | 51.2% | 31.9% | 57/67 | 5.4-13.0 | 99% | YES |
| set1_4_BASE | 79176 | 1388.8 | 57.0 | 77.47 | 0.052 | 2 | None | 206, 205, 205 | - | - | - | 0/1 | 5.3-10.8 | 99% | YES |
| set1_5_NEWCPU | 79176 | 1384.3 | 57.2 | 77.47 | 0.052 | 2 | 215.6 | 216, 216, 214 | - | - | - | 0/1 | 5.2-13.1 | 99% | YES |
| set2_1_BASE | 79176 | 1390.8 | 56.9 | 77.47 | 0.052 | 2 | None | 208, 206, 206 | - | - | - | 0/1 | 5.6-12.0 | 99% | YES |
| set2_2_GPU | 79176 | 703.6 | 112.5 | 77.47 | 0.052 | 2 | 447.2 | 447, 426, 413 | 33.1 | 51.2% | 31.9% | 57/71 | 6.4-9.9 | 99% | YES |
| set2_3_GPU | 79176 | 703.7 | 112.5 | 77.47 | 0.052 | 2 | 493.1 | 493, 465, 456 | 33.1 | 51.2% | 31.9% | 57/67 | 7.3-9.3 | 99% | YES |
| set2_4_BASE | 79176 | 1384.6 | 57.2 | 77.47 | 0.052 | 2 | None | 204, 204, 204 | - | - | - | 0/30 | 7.4-13.1 | 99% | YES |

set1_1_BASE contamination: 6 of 272 samples with a foreign process > 100% CPU [('2026-10-03T17:21:08Z', 'Google', 110.2), ('2026-10-03T17:22:14Z', 'Google', 120.3), ('2026-10-03T17:27:14Z', 'Google', 134.8), ('2026-10-03T17:32:08Z', 'Google', 128.3), ('2026-10-03T17:34:16Z', 'Google', 101.1), ('2026-10-03T17:42:13Z', 'Google', 115.4)]; GPU > 20% in a CPU run []

set1_2_GPU contamination: 9 of 141 samples with a foreign process > 100% CPU [('2026-10-03T17:44:05Z', 'NordVPN', 112.6), ('2026-10-03T17:47:59Z', 'Google', 117.4), ('2026-10-03T17:48:14Z', 'Google', 132.3), ('2026-10-03T17:50:06Z', 'NordVPN', 117.6), ('2026-10-03T17:50:11Z', 'NordVPN', 111.3), ('2026-10-03T17:50:16Z', 'NordVPN', 111.5), ('2026-10-03T17:50:21Z', 'NordVPN', 110.9), ('2026-10-03T17:50:26Z', 'NordVPN', 108.9), ('2026-10-03T17:50:31Z', 'NordVPN', 125.7)]; GPU > 20% in a CPU run []

set1_3_GPU contamination: 7 of 140 samples with a foreign process > 100% CPU [('2026-10-03T17:54:53Z', 'Google', 135.9), ('2026-10-03T17:56:14Z', 'Google', 102.4), ('2026-10-03T18:00:13Z', 'Google', 102.2), ('2026-10-03T18:02:10Z', 'Google', 123.4), ('2026-10-03T18:03:11Z', 'Visual', 100.3), ('2026-10-03T18:04:58Z', 'Google', 124.8), ('2026-10-03T18:06:04Z', 'Google', 125.0), ('2026-10-03T18:06:04Z', 'com.apple.geod', 124.7)]; GPU > 20% in a CPU run []

set1_4_BASE contamination: 6 of 274 samples with a foreign process > 100% CPU [('2026-10-03T18:08:53Z', 'Google', 132.9), ('2026-10-03T18:13:02Z', 'Google', 129.5), ('2026-10-03T18:17:05Z', 'NordVPN', 119.5), ('2026-10-03T18:17:51Z', 'Google', 130.0), ('2026-10-03T18:25:08Z', 'Google', 119.1), ('2026-10-03T18:28:57Z', 'Google', 130.4)]; GPU > 20% in a CPU run []

set1_5_NEWCPU contamination: 8 of 273 samples with a foreign process > 100% CPU [('2026-10-03T18:30:11Z', 'PerfPowerServices', 127.4), ('2026-10-03T18:37:48Z', 'Google', 108.0), ('2026-10-03T18:38:14Z', 'Google', 127.4), ('2026-10-03T18:43:14Z', 'Google', 128.9), ('2026-10-03T18:47:23Z', 'PerfPowerServices', 117.6), ('2026-10-03T18:48:14Z', 'Google', 120.1), ('2026-10-03T18:49:50Z', 'Google', 116.1), ('2026-10-03T18:50:51Z', 'Google', 122.7)]; GPU > 20% in a CPU run []

set2_1_BASE contamination: 7 of 275 samples with a foreign process > 100% CPU [('2026-10-03T18:53:12Z', 'NordVPN', 136.9), ('2026-10-03T18:53:17Z', 'NordVPN', 112.9), ('2026-10-03T18:53:27Z', 'NordVPN', 112.7), ('2026-10-03T18:53:32Z', 'NordVPN', 175.4), ('2026-10-03T18:53:38Z', 'NordVPN', 101.5), ('2026-10-03T19:05:13Z', 'Google', 129.6), ('2026-10-03T19:11:14Z', 'Google', 119.1)]; GPU > 20% in a CPU run []

set2_2_GPU contamination: 4 of 139 samples with a foreign process > 100% CPU [('2026-10-03T19:16:50Z', 'Google', 130.1), ('2026-10-03T19:19:07Z', 'Google', 122.4), ('2026-10-03T19:25:03Z', 'intelligenceflowd', 115.7), ('2026-10-03T19:26:14Z', 'Google', 105.6)]; GPU > 20% in a CPU run []

set2_3_GPU contamination: 3 of 139 samples with a foreign process > 100% CPU [('2026-10-03T19:32:14Z', 'Google', 103.0), ('2026-10-03T19:37:13Z', 'Google', 114.6), ('2026-10-03T19:39:10Z', 'Google', 116.6)]; GPU > 20% in a CPU run []

set2_4_BASE contamination: 9 of 273 samples with a foreign process > 100% CPU [('2026-10-03T19:41:26Z', 'Google', 100.8), ('2026-10-03T19:49:49Z', 'Google', 122.1), ('2026-10-03T19:51:16Z', 'Google', 102.3), ('2026-10-03T19:56:06Z', 'NordVPN', 119.4), ('2026-10-03T19:56:11Z', 'NordVPN', 101.5), ('2026-10-03T19:56:16Z', 'NordVPN', 112.6), ('2026-10-03T19:56:21Z', 'NordVPN', 112.9), ('2026-10-03T19:56:26Z', 'NordVPN', 112.6), ('2026-10-03T19:56:31Z', 'NordVPN', 210.5)]; GPU > 20% in a CPU run [('2026-10-03T19:39:55Z', 30)]

set1: BASE 57.2 pos/s (2 runs), GPU 111.6 pos/s (2 runs), NEWCPU 57.2 pos/s (1 runs)
set1: GPU / BASE = 1.953, below the 2.0 threshold; GPU runs 0.9% apart; gate verdict: INCONCLUSIVE (contaminated)
set1: NEWCPU / BASE = 1.001 (below 0.9 -> profile the sequential path)

set2: BASE 57.1 pos/s (2 runs), GPU 112.5 pos/s (2 runs)
set2: GPU / BASE = 1.972, below the 2.0 threshold; GPU runs 0.0% apart; gate verdict: INCONCLUSIVE (contaminated)
all sets: BASE wall 1381.3-1390.8 s (0.69% spread)
all sets: GPU wall 703.6-712.6 s (1.28% spread)
```

## compare_parts.py output (6d_parts.md)

```
6d_set1_2_GPU vs 6d_set1_1_BASE: 2/8 parts byte-identical; arrays differing ['pi_prob']; positions with different pi 9 of 79176; max |d pi| 0.0200
6d_set1_3_GPU vs 6d_set1_1_BASE: 2/8 parts byte-identical; arrays differing ['pi_prob']; positions with different pi 9 of 79176; max |d pi| 0.0200
6d_set1_4_BASE vs 6d_set1_1_BASE: 8/8 parts byte-identical; arrays differing -; positions with different pi 0 of 79176; max |d pi| 0.0000
6d_set1_5_NEWCPU vs 6d_set1_1_BASE: 8/8 parts byte-identical; arrays differing -; positions with different pi 0 of 79176; max |d pi| 0.0000
6d_set2_1_BASE vs 6d_set1_1_BASE: 8/8 parts byte-identical; arrays differing -; positions with different pi 0 of 79176; max |d pi| 0.0000
6d_set2_2_GPU vs 6d_set1_1_BASE: 2/8 parts byte-identical; arrays differing ['pi_prob']; positions with different pi 9 of 79176; max |d pi| 0.0200
6d_set2_3_GPU vs 6d_set1_1_BASE: 2/8 parts byte-identical; arrays differing ['pi_prob']; positions with different pi 9 of 79176; max |d pi| 0.0200
6d_set2_4_BASE vs 6d_set1_1_BASE: 8/8 parts byte-identical; arrays differing -; positions with different pi 0 of 79176; max |d pi| 0.0000
6d_set1_3_GPU vs 6d_set1_2_GPU: 8/8 parts byte-identical; arrays differing -; positions with different pi 0 of 79176; max |d pi| 0.0000
6d_set2_2_GPU vs 6d_set1_2_GPU: 8/8 parts byte-identical; arrays differing -; positions with different pi 0 of 79176; max |d pi| 0.0000
6d_set2_3_GPU vs 6d_set1_2_GPU: 8/8 parts byte-identical; arrays differing -; positions with different pi 0 of 79176; max |d pi| 0.0000
```

## Verdict

- Threshold: GPU / BASE is 1.953 (set 1) and 1.972 (set 2), both below 2.0.
- Gate verdict by the §6d rule: INCONCLUSIVE. Every run has 3-9 samples (of
  139-275) with a foreign process above 100% CPU, mostly Google Chrome and
  NordVPN, in all arms alike. set2_4_BASE also has one GPU 30% sample, its
  first sample, taken as the preceding GPU run ended.
- The user accepted this background load as equal across the interleaved arms
  (2026-10-03). Read that way, 6d fails at 1.95-1.97x. Evidence for the equal
  load: GPU runs 0.9% apart in set 1 and 0.0% apart in set 2; across both sets
  BASE wall spread is 0.69% and GPU wall spread is 1.28%.
- Blind spot: during a GPU run, the GPU signal cannot separate this run from a
  foreign GPU user.
- NEWCPU / BASE = 1.001: the coroutine sequential path has no regression.
- Output: every run kept 79,176 positions. BASE, NEWCPU and set2 BASE parts are
  byte-identical to set1_1_BASE (8/8 parts). The four GPU runs are
  byte-identical to each other. Against BASE, 2/8 GPU parts are
  byte-identical; in the other 6, only pi_prob differs, at 9 of 79,176
  positions, max |d pi| 0.02 (two visits at 100 sims). States, moves and z
  are identical, so no played move changed.
- Tail: mean batch 33.1 of 64; 51.2% of steps at b < 32 and 31.9% at b < 8.
  With 8 chunks of 128 games on 8 workers, each worker plays exactly one
  chunk, so half of every worker's games finish in a shrinking batch.
- Memory: peak_rss_mb (ru_maxrss in the worker) is 413.9-493.1 MB on GPU runs
  and 215.6 MB on NEWCPU. BASE (02b66f3 code) writes no peak_rss_mb; its
  sampler max is 204-208 MB per worker. Sampler and meta agree within 3 MB.
