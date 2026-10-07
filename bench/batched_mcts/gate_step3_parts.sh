#!/bin/sh
# Step 3 gate 1 of tasks/todo_cpu_analysis.md §5: self-play parts before vs after push/pop,
# byte for byte, with tree reuse off (the production default) and on (the reuse_root path).
# Usage: sh gate_step3_parts.sh <model.pth> <base checkout> <cand checkout> <out root> <log>
# Each checkout is a git checkout or a git-archive snapshot with .source_rev. Per arm (off, on):
#   selfplay_gen --games 64 --chunk 16 --workers 4 --seed 7 --device cpu --lockstep off
#   --tree-reuse <arm> (Dirichlet 0.25, the default) from both checkouts at once, then
#   compare_parts.py <out root>/<arm> base cand. Writes <log>: commands, model sha256,
#   each run's last line, every part's sha256, compare_parts output and exit.
# Exit 0 only if both arms are byte-identical.
set -u
PY=/opt/anaconda3/envs/chess/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -eq 5 ] || { sed -n 2,4p "$0" >&2; exit 2; }
MODEL=$1; BASE=$2; CAND=$3; OUT=$4; LOG=$5
[ ! -e "$OUT" ] || { echo "gate_step3_parts: $OUT exists" >&2; exit 1; }
rev() { cat "$1/.source_rev" 2>/dev/null || git -C "$1" rev-parse --short HEAD; }
RB=$(rev "$BASE"); RC=$(rev "$CAND")
{
  echo "step 3 gate 1: self-play parts before ($RB) vs after ($RC), $(date -u +%FT%TZ)"
  echo "model $MODEL sha256 $(shasum -a 256 "$MODEL" | cut -c1-16)"
} > "$LOG"
RC_ALL=0
for arm in off on; do
  mkdir -p "$OUT/$arm"
  ARGS="--games 64 --chunk 16 --workers 4 --seed 7 --device cpu --lockstep off --tree-reuse $arm"
  echo "arm tree-reuse $arm: python -m chess_engine.selfplay_gen --model <model> --out-dir <out>/$arm/<rev> $ARGS" >> "$LOG"
  for c in "$BASE:$RB" "$CAND:$RC"; do
    (cd "${c%%:*}" && PYTHONPATH=. $PY -m chess_engine.selfplay_gen --model "$MODEL" \
       --out-dir "$OUT/$arm/${c##*:}" $ARGS > "$OUT/$arm/${c##*:}.log" 2>&1
     echo $? > "$OUT/$arm/${c##*:}.exit") &
  done
  wait
  for r in "$RB" "$RC"; do
    x=$(cat "$OUT/$arm/$r.exit"); [ "$x" = 0 ] || RC_ALL=1
    echo "  $r (exit $x): $(tail -1 "$OUT/$arm/$r.log")" >> "$LOG"
    for f in "$OUT/$arm/$r"/part_*; do echo "    $(basename "$f") sha256 $(shasum -a 256 "$f" | cut -c1-16)"; done >> "$LOG"
  done
  $PY "$HERE/compare_parts.py" "$OUT/$arm" "$RB" "$RC" >> "$LOG" 2>&1; rc=$?
  echo "  compare_parts.py exit $rc" >> "$LOG"
  [ $rc -eq 0 ] || RC_ALL=1
done
echo "verdict: $([ $RC_ALL -eq 0 ] && echo IDENTICAL || echo DIFFERENT)" >> "$LOG"
cat "$LOG"
exit $RC_ALL
