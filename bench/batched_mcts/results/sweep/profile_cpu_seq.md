# cProfile: cpu_seq

```
PYTHONPATH=. $PY -m cProfile -o $OUT/prof_cpu_seq.prof -m chess_engine.selfplay_gen --model $MODEL --out-dir $OUT/prof_cpu_seq --games 16 --chunk 16 --workers 1 --seed 11 --device cpu --lockstep off
```

git_head `ae2e137aeb91c21bc62a86307297c53834c7e94f`; positions 1167; wall_seconds 147.6 (7.91 pos/s under the profiler)

`pstats.Stats(prof).sort_stats("tottime").print_stats(20)`:

```
Sun Oct  4 13:48:01 2026    $OUT/prof_cpu_seq.prof

         228723797 function calls (220153632 primitive calls) in 148.139 seconds

   Ordered by: internal time
   List reduced from 5179 to 20 due to restriction <20>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
  1325724   52.699    0.000   52.699    0.000 {built-in method torch.conv2d}
  5341890    6.496    0.000   18.347    0.000 /opt/anaconda3/envs/chess/lib/python3.12/copy.py:61(copy)
  1325724    5.960    0.000    5.960    0.000 {built-in method torch.relu}
  1215247    5.723    0.000    5.723    0.000 {built-in method torch.batch_norm}
  5341890    3.986    0.000    7.517    0.000 /opt/anaconda3/envs/chess/lib/python3.12/copy.py:247(_reconstruct)
4308603/110477    3.641    0.000   87.433    0.001 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/torch/nn/modules/module.py:1740(_call_impl)
 10826964    3.153    0.000    3.153    0.000 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/torch/nn/modules/module.py:1918(__getattr__)
   110477    3.150    0.000   15.275    0.000 chess_engine/inference.py:56(_legal_move_indices)
  4143795    2.736    0.000    6.070    0.000 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/chess/__init__.py:1819(generate_pseudo_legal_moves)
4308603/110477    2.435    0.000   87.520    0.001 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/torch/nn/modules/module.py:1732(_wrapped_call_impl)
  1215247    2.214    0.000   12.067    0.000 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/torch/nn/modules/batchnorm.py:159(forward)
   374787    2.159    0.000    2.819    0.000 chess_engine/search/mcts.py:217(_select)
   110477    2.124    0.000   81.400    0.001 chess_engine/model/model.py:88(_trunk_policy_forward)
  4102211    1.688    0.000   11.309    0.000 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/chess/__init__.py:3702(generate_legal_moves)
 16850810    1.652    0.000    1.652    0.000 {method 'append' of 'list' objects}
  5341890    1.606    0.000    1.606    0.000 {method '__reduce_ex__' of 'object' objects}
 14509938    1.529    0.000    1.545    0.000 {method 'get' of 'dict' objects}
  7914200    1.484    0.000    1.996    0.000 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/chess/__init__.py:414(scan_reversed)
  7970227    1.447    0.000    2.087    0.000 <string>:2(__hash__)
   441908    1.381    0.000   61.482    0.000 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/torch/nn/modules/container.py:248(forward)
```
