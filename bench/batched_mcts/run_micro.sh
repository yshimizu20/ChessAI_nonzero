#!/bin/sh
# Clean reruns of the §2b micro-benchmarks and step 1 gate 1 (tasks/todo_cpu_analysis.md), for
# the overnight pre-flight on AC power (the 2026-10-05 runs were on battery at 11-12%).
# Usage: sh run_micro.sh <checkout> <model.pth> <results dir> <tag>
# Runs from <checkout> with PYTHONPATH=., one after the other, and writes in <results dir>:
#   micro_<tag>_freeze.json        gate_freeze.py (step 1 gate 1; its verdict is in the JSON)
#   micro_<tag>_single.log         micro_cpu.py <model>
#   micro_<tag>_concurrent1.log    micro_cpu.py <model> --concurrent 1 (the alone reference)
#   micro_<tag>_concurrent8.log    micro_cpu.py <model> --concurrent 8
# Each log has a header (source revision, load averages, power) and '# exit <n>'. Refuses a tag
# whose files exist. Exit 0 if every tool ran (gate_freeze exit 0 pass / 1 fail with its JSON
# written, micro_cpu exit 0); 1 otherwise. About 2-3 minutes.
set -u
PY=/opt/anaconda3/envs/chess/bin/python
[ $# -eq 4 ] || { sed -n 4p "$0" >&2; exit 2; }
CHECKOUT=$1; MODEL=$2; RES=$3; TAG=$4
P=$RES/micro_$TAG
for f in "$P"_freeze.json "$P"_single.log "$P"_concurrent1.log "$P"_concurrent8.log; do
  [ ! -e "$f" ] || { echo "run_micro: $f exists" >&2; exit 1; }
done
cd "$CHECKOUT" || exit 1
REV=$(cat .source_rev 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo unknown)
SHA=$(shasum -a 256 "$MODEL" | cut -c1-16)
RC_ALL=0
PYTHONPATH=. $PY bench/batched_mcts/gate_freeze.py "$MODEL" "$P"_freeze.json; rc=$?
echo "run_micro: gate_freeze exit $rc (0 pass, 1 fail)"
[ -s "$P"_freeze.json ] && [ $rc -le 1 ] || RC_ALL=1
for arm in single concurrent1 concurrent8; do
  case $arm in single) extra= ;; concurrent1) extra="--concurrent 1" ;; concurrent8) extra="--concurrent 8" ;; esac
  L="$P"_$arm.log
  { echo "# micro_cpu.py $extra, $REV, $(date '+%F %T'), model sha $SHA"
    echo "# before: load averages: $(sysctl -n vm.loadavg); power: $(pmset -g batt | sed -n 2p)"; } > "$L"
  PYTHONPATH=. $PY bench/batched_mcts/micro_cpu.py "$MODEL" $extra >> "$L" 2>&1; rc=$?
  { echo "# exit $rc"; echo "# after: load averages: $(sysctl -n vm.loadavg)"; } >> "$L"
  echo "run_micro: micro_cpu $arm exit $rc"
  [ $rc -eq 0 ] || RC_ALL=1
done
exit $RC_ALL
