# 6.0 same-day baseline, 2026-10-03 (summarize.py output)

Checks: 8-process CPU total 5,698 sims/s in 4,882 ± 25% (3,662-6,103): pass. 4 x 64 GPU 37,012 pos/s in 36,000 ± 25% (27,000-45,000): pass.

```
split (ms/sim: total | net | python; sims/s)
  solo : 0.90 | 0.75 | 0.151; 1115 total (per process 1115-1115)
  x4   : 1.06 | 0.86 | 0.201; 3759 total (per process 934-944)
  x8   : 1.40 | 1.14 | 0.265; 5698 total (per process 698-734)
gpu grid: P x B | total pos/s | mean service ms | max p99 ms
  P1_B16   |    4287 |   3.7 |   5.2
  P1_B64   |   12597 |   5.1 |   8.9
  P1_B256  |   30511 |   8.4 |  14.2
  P4_B16   |   15709 |   4.1 |   6.2
  P4_B64   |   37012 |   6.9 |  10.9
  P4_B256  |   60940 |  16.8 |  33.2
  P8_B16   |   20716 |   6.2 |  11.3
  P8_B64   |   48805 |  10.5 |  14.1
  P8_B256  |   60117 |  34.1 |  51.5
micro: {
 "create_state_us": 9.915915987221524,
 "params": 383830,
 "weights_mb": 1.4641952514648438,
 "mps_alloc_1_model_mb": 1.473388671875,
 "mps_alloc_2_models_mb": 2.94677734375,
 "mps_b1_ms": 3.2940068750758655,
 "mps_b64_vs_cpu_b1": {
  "max_abs_dlogit": 1.3828277587890625e-05,
  "max_abs_dvalue": 2.086162567138672e-06
 },
 "mps_b256_vs_cpu_b1": {
  "max_abs_dlogit": 1.3828277587890625e-05,
  "max_abs_dvalue": 2.086162567138672e-06
 },
 "cpu_b64_vs_cpu_b1": {
  "max_abs_dlogit": 0.00015556812286376953,
  "max_abs_dvalue": 1.3113021850585938e-05
 },
 "mps_driver_mb_batch64": 55.171875,
 "model_switch": {
  "A_only_ms": [
   5.451809166600772,
   4.83264472335577,
   5.164413056627382
  ],
  "A_B_alternating_ms": [
   4.214543473305336,
   4.368683890012714,
   4.052144723342887
  ]
 },
 "model_sha256": "1ab412b3cbaed2ed",
 "load_avg": [
  4.8427734375,
  3.4892578125,
  3.78759765625
 ]
}
```
