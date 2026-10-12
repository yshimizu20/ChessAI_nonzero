# cProfile: mps_lock

```
PYTHONPATH=. $PY -m cProfile -o $OUT/prof_mps_lock.prof -m chess_engine.selfplay_gen --model $MODEL --out-dir $OUT/prof_mps_lock --games 16 --chunk 16 --workers 1 --seed 11 --device mps --lockstep on --lockstep-games 16
```

git_head `ae2e137aeb91c21bc62a86307297c53834c7e94f`; positions 1167; wall_seconds 136.7 (8.54 pos/s under the profiler)

`pstats.Stats(prof).sort_stats("tottime").print_stats(20)`:

```
Sun Oct  4 13:45:32 2026    $OUT/prof_mps_lock.prof

         188606265 function calls (187086624 primitive calls) in 137.180 seconds

   Ordered by: internal time
   List reduced from 5123 to 20 due to restriction <20>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
    35414   25.995    0.001   25.995    0.001 {method 'cpu' of 'torch._C.TensorBase' objects}
   194777   17.201    0.000   17.201    0.000 {built-in method torch.batch_norm}
   212484   10.920    0.000   10.920    0.000 {built-in method torch.conv2d}
   129434    6.575    0.000    6.575    0.000 {method 'to' of 'torch._C.TensorBase' objects}
  5341890    6.526    0.000   18.737    0.000 /opt/anaconda3/envs/chess/lib/python3.12/copy.py:61(copy)
   212484    5.800    0.000    5.800    0.000 {built-in method torch.relu}
   110477    4.920    0.000   17.246    0.000 chess_engine/inference.py:56(_legal_move_indices)
  5341890    4.112    0.000    7.684    0.000 /opt/anaconda3/envs/chess/lib/python3.12/copy.py:247(_reconstruct)
    17707    3.111    0.000   36.462    0.002 chess_engine/model/model.py:88(_trunk_policy_forward)
  4143795    2.695    0.000    6.401    0.000 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/chess/__init__.py:1819(generate_pseudo_legal_moves)
   374787    2.398    0.000    3.068    0.000 chess_engine/search/mcts.py:217(_select)
 14509940    1.668    0.000    1.684    0.000 {method 'get' of 'dict' objects}
  5341890    1.634    0.000    1.634    0.000 {method '__reduce_ex__' of 'object' objects}
    35414    1.633    0.000    1.633    0.000 {built-in method torch._C._nn.linear}
 16850807    1.617    0.000    1.617    0.000 {method 'append' of 'list' objects}
  4102211    1.594    0.000   11.549    0.000 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/chess/__init__.py:3702(generate_legal_moves)
  7914200    1.571    0.000    2.075    0.000 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/chess/__init__.py:414(scan_reversed)
  7970227    1.506    0.000    2.152    0.000 <string>:2(__hash__)
   375954    1.369    0.000    3.092    0.000 /opt/anaconda3/envs/chess/lib/python3.12/site-packages/chess/__init__.py:2310(push)
   109310    1.360    0.000    2.971    0.000 chess_engine/search/mcts.py:255(_expand_with)
```
