#!/bin/sh
# G1 + G2 of tasks/todo_lockstep_driver.md §4, every run at once (one thread each).
# Usage: sh run_lockstep_driver_gates.sh <model_a> <model_b> <base checkout> <cand checkout> <work dir> <out dir>
# Checkouts: git checkouts or git-archive snapshots with .source_rev. <work dir> must not exist.
#   G1 (from <cand>): gate_6b.py tree reuse off and on; gate_arena_identity.py run seq + lock
#      and compare for reuse_off, reuse_a_on, split_opts (the pairs of
#      results/mcts_speed/step2_gate1/: 32 games, B 8, seed 0, cpu, 1 worker).
#   G2: gate_driver_refactor.py run <base> vs <cand> (this directory's copy; it imports
#      nothing from the checkouts).
# Writes <out dir>/g1_6b_reuse_{off,on}.json, g1_arena/*, g1_arena_identity.json,
# g2_driver_refactor.json and gates.log (each gate's exit). Exit 0 only if every gate passes.
set -u
PY=/opt/anaconda3/envs/chess/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -eq 6 ] || { sed -n 2,4p "$0" >&2; exit 2; }
abs() { case $1 in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }  # children cd into a checkout
A=$(abs "$1"); B=$(abs "$2"); BASE=$(abs "$3"); CAND=$(abs "$4"); WORK=$(abs "$5"); OUT=$(abs "$6")
[ ! -e "$WORK" ] || { echo "run_lockstep_driver_gates: $WORK exists" >&2; exit 1; }
mkdir -p "$WORK/g1" "$OUT/g1_arena"
G1A=$(cd "$OUT/g1_arena" && pwd)
LOG="$OUT/gates.log"
rev() { cat "$1/.source_rev" 2>/dev/null || git -C "$1" rev-parse --short HEAD; }
echo "lockstep driver gates: base $(rev "$BASE"), cand $(rev "$CAND"), start $(date -u +%FT%TZ)" > "$LOG"

bg() {  # bg <name> <dir> <cmd...>: run in <dir> with PYTHONPATH=<dir>, exit code to $WORK/<name>.exit
  name=$1; dir=$2; shift 2
  (cd "$dir" && PYTHONPATH=. "$@" > "$WORK/$name.log" 2>&1; echo $? > "$WORK/$name.exit") &
}

for r in off on; do
  bg "g1_6b_$r" "$CAND" $PY bench/batched_mcts/gate_6b.py "$A" $r "$WORK/g1/6b" \
     "$(cd "$OUT" && pwd)/g1_6b_reuse_$r.json"
done
for arm in seq lock; do
  bg "g1_reuse_off_$arm" "$CAND" $PY bench/batched_mcts/gate_arena_identity.py run "$A" "$B" \
     $arm "$G1A/reuse_off_$arm.json" 32 8 --tree-reuse off
  bg "g1_reuse_a_on_$arm" "$CAND" $PY bench/batched_mcts/gate_arena_identity.py run "$A" "$B" \
     $arm "$G1A/reuse_a_on_$arm.json" 32 8 --tree-reuse-a on
  bg "g1_split_opts_$arm" "$CAND" $PY bench/batched_mcts/gate_arena_identity.py run "$A" "$B" \
     $arm "$G1A/split_opts_$arm.json" 32 8 --tree-reuse on --c-puct-b 2.5 --repetition-draws-b off
done
$PY "$HERE/gate_driver_refactor.py" run "$A" "$B" "$BASE" "$CAND" "$WORK/g2" \
   "$(cd "$OUT" && pwd)/g2_driver_refactor.json" > "$WORK/g2.log" 2>&1
echo $? > "$WORK/g2.exit"
wait

(cd "$CAND" && PYTHONPATH=. $PY bench/batched_mcts/gate_arena_identity.py compare \
   "$(cd "$OUT" && pwd)/g1_arena_identity.json" \
   reuse_off="$G1A/reuse_off_seq.json,$G1A/reuse_off_lock.json" \
   reuse_a_on="$G1A/reuse_a_on_seq.json,$G1A/reuse_a_on_lock.json" \
   split_opts="$G1A/split_opts_seq.json,$G1A/split_opts_lock.json" > "$WORK/g1_compare.log" 2>&1
 echo $? > "$WORK/g1_compare.exit")

RC=0
for f in "$WORK"/*.exit; do
  n=$(basename "$f" .exit); x=$(cat "$f")
  [ "$x" = 0 ] || RC=1
  echo "$n exit $x: $(tail -1 "$WORK/$n.log" | cut -c1-300)" >> "$LOG"
done
echo "end $(date -u +%FT%TZ); verdict: $([ $RC -eq 0 ] && echo PASS || echo FAIL)" >> "$LOG"
cat "$LOG"
exit $RC
