#!/bin/sh
# One arm of the H5 matched control (tasks/todo_cpu_analysis.md §5 step 4): one unprofiled
# self-play worker, alone or beside a 7-process load, both under the sampler.
# Usage: sh run_h5.sh <checkout> <model.pth> <out root> <results dir> <tag> <alone|selfplay|forward> <games>
# Env (dry runs only): LOAD_GAMES (10752 = 7 workers x 3 chunks x 512), LOAD_CHUNK (512), SETTLE_S (60).
#
# measured run: selfplay_gen --workers 1 --games G --chunk G --seed 11 --device mps --lockstep on
#   --lockstep-games 64 (in-process worker), sampler root = this script (sees the load too):
#   <results dir>/6d_h5_<tag>.samples.jsonl; meta.json -> <results dir>/6d_h5_<tag>.meta.json
#   with source_rev (<checkout>/.source_rev) and load added.
# load selfplay: `pgroup.py run --grace 10 -- selfplay_gen --workers 7` at B 64, seed 12, output
#   discarded (run_profile_load.sh's load, no cProfile anywhere).
# load forward: `pgroup.py run --grace 10 --` seven forward_load.py processes (B 64 MPS forwards, no MCTS).
# After SETTLE_S the load group must hold exactly 7 load processes. Exit 1 on any failure
# (load not up, run failed, jobs_skipped != 0, load ended before the measured run, leftovers).
set -u
PY=/opt/anaconda3/envs/chess/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -eq 7 ] || { sed -n 2,4p "$0" >&2; exit 2; }
CHECKOUT=$1; MODEL=$2; OUT=$3; RES=$4; TAG=$5; LOAD=$6; GAMES=$7
LOAD_GAMES=${LOAD_GAMES:-10752}; LOAD_CHUNK=${LOAD_CHUNK:-512}; SETTLE_S=${SETTLE_S:-60}; NLOAD=7
RUN_DIR=$OUT/h5_$TAG; LOAD_DIR=$OUT/h5_load_$TAG
SAMPLES=$RES/6d_h5_$TAG.samples.jsonl
LPID=; SPID=
log() { echo "run_h5: $TAG: $*"; }
die() { log "FAIL: $*" >&2; exit 1; }
LRC=0
cleanup() {  # LRC: the load supervisor's exit (143 = torn down on purpose)
  [ -n "$SPID" ] && kill "$SPID" 2>/dev/null
  if [ -n "$LPID" ]; then kill -TERM "$LPID" 2>/dev/null; wait "$LPID"; LRC=$?; fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

case $LOAD in alone|selfplay|forward) ;; *) die "load must be alone, selfplay or forward, not $LOAD" ;; esac
for d in "$RUN_DIR" "$LOAD_DIR" "$SAMPLES" "$RES/6d_h5_$TAG.meta.json"; do
  [ ! -e "$d" ] || die "$d exists; every run needs a fresh name"
done
mkdir -p "$OUT" "$RES"
cd "$CHECKOUT" || die "no checkout $CHECKOUT"
REV=$(cat .source_rev 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo unknown)
log "source $REV; load $LOAD; --games $GAMES; $(date -u +%FT%TZ)"

if [ "$LOAD" = selfplay ]; then
  $PY "$HERE/pgroup.py" run --grace 10 -- env PYTHONPATH=. $PY -m chess_engine.selfplay_gen \
    --model "$MODEL" --out-dir "$LOAD_DIR" --workers $NLOAD --games "$LOAD_GAMES" --chunk "$LOAD_CHUNK" \
    --lockstep-games 64 --seed 12 --device mps --lockstep on > "$LOAD_DIR.log" 2>&1 & LPID=$!
  PAT='multiprocessing\.spawn'
elif [ "$LOAD" = forward ]; then
  # the command goes in through FL, so the group leader's own command line does not
  # match the count pattern below (env execs sh; only the 7 pythons carry the name)
  $PY "$HERE/pgroup.py" run --grace 10 -- env PYTHONPATH=. FL="$PY $HERE/forward_load.py $MODEL" \
    sh -c 'i=0; while [ $i -lt '$NLOAD' ]; do $FL & i=$((i + 1)); done; wait' \
    > "$LOAD_DIR.log" 2>&1 & LPID=$!
  PAT='forward_load\.py'
fi
if [ -n "$LPID" ]; then
  sleep "$SETTLE_S"
  LGRP=$(pgrep -P "$LPID")
  [ -n "$LGRP" ] || die "load not running after $SETTLE_S s: $(tail -5 "$LOAD_DIR.log")"
  N=$(pgrep -g "$LGRP" -f "$PAT" | wc -l | tr -d ' ')
  [ "$N" -eq $NLOAD ] || die "load group $LGRP has $N load processes ($PAT), want $NLOAD"
  log "load is up: group $LGRP, $N processes"
fi

: > "$SAMPLES"
$PY "$HERE/sampler.py" "$SAMPLES" 5 $$ & SPID=$!
PYTHONPATH=. $PY -m chess_engine.selfplay_gen --model "$MODEL" --out-dir "$RUN_DIR" \
  --games "$GAMES" --chunk "$GAMES" --workers 1 --seed 11 --device mps --lockstep on \
  --lockstep-games 64 > "$RUN_DIR.log" 2>&1; PRC=$?
kill "$SPID"; wait "$SPID"; SPID=
[ $PRC -eq 0 ] || die "measured run exit $PRC: $(tail -5 "$RUN_DIR.log")"
if [ -n "$LPID" ]; then
  cleanup; LPID=
  [ $LRC -eq 143 ] || die "load supervisor exit $LRC (0 = it ended before the measured run): $(tail -5 "$LOAD_DIR.log")"
fi
$PY "$HERE/pgroup.py" leftovers --wait 30 \
  --pattern 'chess_engine\.selfplay_gen|multiprocessing\.|forward_load\.py' || die "leftover processes after the load teardown"
$PY -c "
import json, sys
m = json.load(open(sys.argv[1]))
assert m['jobs_skipped'] == 0, m['jobs_skipped']
m.update(source_rev=sys.argv[3], h5_load=sys.argv[4])
json.dump(m, open(sys.argv[2], 'w'), indent=1)
print('run_h5: %s: %d positions, %.1f s, %.2f pos/s, %.1f ms per position' % (
    sys.argv[5], m['positions'], m['wall_seconds'], m['positions'] / m['wall_seconds'],
    1e3 * m['wall_seconds'] / m['positions']))
" "$RUN_DIR/meta.json" "$RES/6d_h5_$TAG.meta.json" "$REV" "$LOAD" "$TAG" || die "meta check failed"
