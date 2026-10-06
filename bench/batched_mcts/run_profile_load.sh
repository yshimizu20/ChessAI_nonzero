#!/bin/sh
# cProfile of one self-play worker while 7 unprofiled load workers share the machine
# (tasks/todo_overnight_2026-10-05.md §4, P_win / P_other).
# Usage: sh run_profile_load.sh <checkout> <model.pth> <out root> <results dir> <B> <tag> <games> <chunk>
# Env (dry runs only): LOAD_GAMES (10752 = 7 workers x 3 chunks x 512), LOAD_CHUNK (512), SETTLE_S (60).
#
# 1. load: `pgroup.py run --grace 10 -- selfplay_gen --workers 7` at the same B, seed 12, output
#    discarded; pgroup.py puts it in its own process group and tears it down on SIGTERM.
# 2. after SETTLE_S: assert exactly 7 multiprocessing.spawn processes in the load's group.
# 3. sampler (root = this script, so it sees the load and the profiled run) runs exactly
#    while the profiled run runs: <results dir>/6d_prof_<tag>.samples.jsonl.
# 4. profiled run: one in-process worker (--workers 1, one job), seed 11, cProfile to
#    <out root>/prof_<tag>.prof; meta.json copied to <results dir>/6d_prof_<tag>.meta.json.
# 5. load torn down, then the §3 leftover check (pgroup.py leftovers --wait 30).
# Exit 1 on any failure (load not up, profiled run failed, jobs_skipped != 0, leftovers).
set -u
PY=/opt/anaconda3/envs/chess/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -eq 8 ] || { sed -n 2,5p "$0" >&2; exit 2; }
CHECKOUT=$1; MODEL=$2; OUT=$3; RES=$4; B=$5; TAG=$6; GAMES=$7; CHUNK=$8
LOAD_GAMES=${LOAD_GAMES:-10752}; LOAD_CHUNK=${LOAD_CHUNK:-512}; SETTLE_S=${SETTLE_S:-60}; LOAD_WORKERS=7
PROF_DIR=$OUT/prof_$TAG; LOAD_DIR=$OUT/load_$TAG
SAMPLES=$RES/6d_prof_$TAG.samples.jsonl
LPID=; SPID=
log() { echo "run_profile_load: $TAG: $*"; }
die() { log "FAIL: $*" >&2; exit 1; }
LRC=0
cleanup() {  # sets LRC: the load supervisor's exit (143 = torn down on purpose, 0 = it had finished)
  [ -n "$SPID" ] && kill "$SPID" 2>/dev/null
  if [ -n "$LPID" ]; then kill -TERM "$LPID" 2>/dev/null; wait "$LPID"; LRC=$?; fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

for d in "$PROF_DIR" "$LOAD_DIR"; do [ ! -e "$d" ] || die "$d exists; every run needs a fresh out dir"; done
mkdir -p "$OUT" "$RES"
cd "$CHECKOUT" || die "no checkout $CHECKOUT"
log "HEAD $(git rev-parse HEAD); B $B, profile --games $GAMES --chunk $CHUNK; load $LOAD_WORKERS workers --games $LOAD_GAMES --chunk $LOAD_CHUNK; $(date -u +%FT%TZ)"

$PY "$HERE/pgroup.py" run --grace 10 -- env PYTHONPATH=. $PY -m chess_engine.selfplay_gen \
  --model "$MODEL" --out-dir "$LOAD_DIR" --workers $LOAD_WORKERS --games "$LOAD_GAMES" --chunk "$LOAD_CHUNK" \
  --lockstep-games "$B" --seed 12 --device mps --lockstep on > "$LOAD_DIR.log" 2>&1 & LPID=$!
sleep "$SETTLE_S"
LGRP=$(pgrep -P "$LPID")
[ -n "$LGRP" ] || die "load not running after $SETTLE_S s: $(tail -5 "$LOAD_DIR.log")"
NSPAWN=$(pgrep -g "$LGRP" -f 'multiprocessing\.spawn' | wc -l | tr -d ' ')
[ "$NSPAWN" -eq $LOAD_WORKERS ] || die "load group $LGRP has $NSPAWN spawn workers, want $LOAD_WORKERS"
log "load is up: group $LGRP, $NSPAWN spawn workers"

: > "$SAMPLES"
$PY "$HERE/sampler.py" "$SAMPLES" 5 $$ & SPID=$!
PYTHONPATH=. $PY -m cProfile -o "$OUT/prof_$TAG.prof" -m chess_engine.selfplay_gen \
  --model "$MODEL" --out-dir "$PROF_DIR" --games "$GAMES" --chunk "$CHUNK" --workers 1 --seed 11 \
  --device mps --lockstep on --lockstep-games "$B" > "$PROF_DIR.log" 2>&1; PRC=$?
kill "$SPID"; wait "$SPID"; SPID=
[ $PRC -eq 0 ] || die "profiled run exit $PRC: $(tail -5 "$PROF_DIR.log")"
cleanup; LPID=
case $LRC in
  143) ;;                                       # torn down on purpose, still running at the end
  0) log "WARNING: load finished before the profile did (variable load; see profile_load.md)" ;;
  *) die "load supervisor exit $LRC (crash, or leftovers = 125): $(tail -5 "$LOAD_DIR.log")" ;;
esac
$PY "$HERE/pgroup.py" leftovers --wait 30 || die "leftover processes after the load teardown"
cp "$PROF_DIR/meta.json" "$RES/6d_prof_$TAG.meta.json"
$PY -c "import json,sys; m=json.load(open(sys.argv[1])); assert m['jobs_skipped']==0, m['jobs_skipped']; print('run_profile_load: %s: %d positions, %.1f s, %.1f pos/s (profiled)' % (sys.argv[2], m['positions'], m['wall_seconds'], m['positions']/m['wall_seconds']))" "$RES/6d_prof_$TAG.meta.json" "$TAG" \
  || die "jobs_skipped != 0"
