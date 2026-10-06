| run | positions | wall s | pos/s | mean plies | draw rate | capped | peak rss MB (meta) | sampler max rss MB (top 3) | mean batch | b<32 | b<8 | GPU util mean/max | load1 | sample coverage | flagged share | max consecutive | contaminated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| set1_1_BASE | 79176 | 1381.3 | 57.3 | 77.47 | 0.052 | 2 | None | 205, 203, 203 | - | - | - | 0/20 | 3.8-10.4 | 98% | 2.2% | 1 | no |
| set1_2_GPU | 79176 | 712.6 | 111.1 | 77.47 | 0.052 | 2 | 413.9 | 411, 406, 397 | 33.1 | 51.2% | 31.9% | 56/67 | 5.7-10.5 | 99% | 6.4% | 6 | no |
| set1_3_GPU | 79176 | 706.1 | 112.1 | 77.47 | 0.052 | 2 | 466.2 | 463, 433, 432 | 33.1 | 51.2% | 31.9% | 57/67 | 5.4-13.0 | 99% | 5.0% | 1 | no |
| set1_4_BASE | 79176 | 1388.8 | 57.0 | 77.47 | 0.052 | 2 | None | 206, 205, 205 | - | - | - | 0/1 | 5.3-10.8 | 99% | 2.2% | 1 | no |
| set1_5_NEWCPU | 79176 | 1384.3 | 57.2 | 77.47 | 0.052 | 2 | 215.6 | 216, 216, 214 | - | - | - | 0/1 | 5.2-13.1 | 99% | 2.9% | 1 | no |
| set2_1_BASE | 79176 | 1390.8 | 56.9 | 77.47 | 0.052 | 2 | None | 208, 206, 206 | - | - | - | 0/1 | 5.6-12.0 | 99% | 2.5% | 3 | no |
| set2_2_GPU | 79176 | 703.6 | 112.5 | 77.47 | 0.052 | 2 | 447.2 | 447, 426, 413 | 33.1 | 51.2% | 31.9% | 57/71 | 6.4-9.9 | 99% | 2.9% | 1 | no |
| set2_3_GPU | 79176 | 703.7 | 112.5 | 77.47 | 0.052 | 2 | 493.1 | 493, 465, 456 | 33.1 | 51.2% | 31.9% | 57/67 | 7.3-9.3 | 99% | 2.2% | 1 | no |
| set2_4_BASE | 79176 | 1384.6 | 57.2 | 77.47 | 0.052 | 2 | None | 204, 204, 204 | - | - | - | 0/30 | 7.4-13.1 | 99% | 3.3% | 6 | YES |

set1_1_BASE flags (within tolerance): 2.2% of 272 samples with a foreign process > 100% CPU (max 1 in a row; top: Google x6); GPU > 20% in a CPU run []

set1_2_GPU flags (within tolerance): 6.4% of 141 samples with a foreign process > 100% CPU (max 6 in a row; top: NordVPN x7, Google x2); GPU > 20% in a CPU run []

set1_3_GPU flags (within tolerance): 5.0% of 140 samples with a foreign process > 100% CPU (max 1 in a row; top: Google x6, Visual x1, com.apple.geod x1); GPU > 20% in a CPU run []

set1_4_BASE flags (within tolerance): 2.2% of 274 samples with a foreign process > 100% CPU (max 1 in a row; top: Google x5, NordVPN x1); GPU > 20% in a CPU run []

set1_5_NEWCPU flags (within tolerance): 2.9% of 273 samples with a foreign process > 100% CPU (max 1 in a row; top: Google x6, PerfPowerServices x2); GPU > 20% in a CPU run []

set2_1_BASE flags (within tolerance): 2.5% of 275 samples with a foreign process > 100% CPU (max 3 in a row; top: NordVPN x5, Google x2); GPU > 20% in a CPU run []

set2_2_GPU flags (within tolerance): 2.9% of 139 samples with a foreign process > 100% CPU (max 1 in a row; top: Google x3, intelligenceflowd x1); GPU > 20% in a CPU run []

set2_3_GPU flags (within tolerance): 2.2% of 139 samples with a foreign process > 100% CPU (max 1 in a row; top: Google x3); GPU > 20% in a CPU run []

set2_4_BASE contamination: 3.3% of 273 samples with a foreign process > 100% CPU (max 6 in a row; top: NordVPN x6, Google x3); GPU > 20% in a CPU run [('2026-10-03T19:39:55Z', 30)]

set1: BASE 57.2 pos/s (2 runs), GPU 111.6 pos/s (2 runs), NEWCPU 57.2 pos/s (1 runs)
set1: GPU / BASE = 1.953, below the 2.0 threshold; GPU runs 0.9% apart; gate verdict: FAIL
set1: NEWCPU / BASE = 1.001 (no regression)

set2: BASE 57.1 pos/s (2 runs), GPU 112.5 pos/s (2 runs)
set2: GPU / BASE = 1.972, below the 2.0 threshold; GPU runs 0.0% apart; gate verdict: INCONCLUSIVE (contaminated)
all sets: BASE wall 1381.3-1390.8 s (0.69% spread)
all sets: GPU wall 703.6-712.6 s (1.28% spread)
