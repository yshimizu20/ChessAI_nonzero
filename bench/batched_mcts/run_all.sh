#!/bin/sh
# Usage: cd <worktree under test> && sh <this>/run_all.sh <model.pth> <results dir>
# Runs every measurement behind todo_batched_mcts.md §2.3; ~4 minutes.
# Every background child is waited on by PID; a non-zero exit aborts the run,
# so a dead worker can never shrink a total silently (summarize.py also
# refuses a results dir with missing rows).
set -e
PY=/opt/anaconda3/envs/chess/bin/python
HERE=$(cd "$(dirname "$0")" && pwd); M=$1; R=$2; mkdir -p "$R"; export PYTHONPATH=.
waitall() { for p in "$@"; do wait "$p" || { echo "run_all: child $p failed" >&2; exit 1; }; done; }
echo "{\"start_utc\": \"$(date -u +%FT%TZ)\", \"uptime\": \"$(uptime)\", \"cwd\": \"$(pwd)\", \"git_head\": \"$(git rev-parse HEAD)\"}" > "$R/manifest_start.json"
$PY $HERE/measure.py split "$M" 1 > "$R/split_solo.jsonl"
for N in 8 4; do
  pids=""; for i in $(seq 1 $N); do $PY $HERE/measure.py split "$M" $i > "$R/split_x${N}_$i.jsonl" & pids="$pids $!"; done; waitall $pids
  cat "$R"/split_x${N}_*.jsonl > "$R/split_x${N}.jsonl"; rm "$R"/split_x${N}_*.jsonl
done
: > "$R/gpu_grid.jsonl"
for P in 1 4 8; do for B in 16 64 256; do
  pids=""; for i in $(seq 1 $P); do $PY $HERE/measure.py gpu "$M" "P${P}_B${B}" $i $B 8 mps > "$R/g_${P}_${B}_$i.json" & pids="$pids $!"; done; waitall $pids
  cat "$R"/g_${P}_${B}_*.json >> "$R/gpu_grid.jsonl"; rm "$R"/g_${P}_${B}_*.json
done; done
$PY $HERE/measure.py micro "$M" > "$R/micro.json"
echo "{\"end_utc\": \"$(date -u +%FT%TZ)\", \"uptime\": \"$(uptime)\"}" > "$R/manifest_end.json"
$PY $HERE/summarize.py "$R"
