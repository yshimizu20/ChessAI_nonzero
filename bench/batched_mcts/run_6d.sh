#!/bin/sh
# One gate-6d self-play run under the load sampler.
# Usage: sh run_6d.sh <checkout> <model.pth> <out dir> <results dir> <run name> [selfplay_gen flags...]
# Runs from <checkout> with PYTHONPATH=.; writes <results dir>/6d_<run name>.samples.jsonl
# and copies the run's meta.json, plus source_rev, to <results dir>/6d_<run name>.meta.json. Fails if the
# run fails or meta.json reports jobs_skipped != 0 (every run gets a fresh out dir).
set -e
PY=/opt/anaconda3/envs/chess/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
CHECKOUT=$1; MODEL=$2; OUTDIR=$3; RES=$4; NAME=$5; shift 5
[ ! -e "$OUTDIR" ] || { echo "run_6d: $OUTDIR exists; every run needs a fresh out dir" >&2; exit 1; }
mkdir -p "$RES"
SAMPLES="$RES/6d_$NAME.samples.jsonl"; : > "$SAMPLES"
cd "$CHECKOUT"
REV=$(cat .source_rev 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo unknown)  # a git-archive snapshot has .source_rev
echo "run_6d: $NAME: $REV $* ($(date -u +%FT%TZ))"
PYTHONPATH=. $PY -m chess_engine.selfplay_gen --model "$MODEL" --out-dir "$OUTDIR" "$@" > "$OUTDIR.log" 2>&1 & RPID=$!
$PY "$HERE/sampler.py" "$SAMPLES" 5 $RPID & SPID=$!  # this run's parent and its descendants
trap 'kill $SPID 2>/dev/null || true' EXIT
wait $RPID || { tail -20 "$OUTDIR.log" >&2; exit 1; }
tail -1 "$OUTDIR.log"
kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true  # a dead sampler shows as unmonitored
$PY -c "import json,sys; m=json.load(open(sys.argv[1])); m['source_rev']=sys.argv[3]; json.dump(m, open(sys.argv[2], 'w'), indent=1)" "$OUTDIR/meta.json" "$RES/6d_$NAME.meta.json" "$REV"
$PY -c "import json,sys; m=json.load(open(sys.argv[1])); assert m['jobs_skipped']==0, m['jobs_skipped']; print('run_6d: %s: %d positions, %.1f s, %.0f pos/s' % (sys.argv[2], m['positions'], m['wall_seconds'], m['positions']/m['wall_seconds']))" "$OUTDIR/meta.json" "$NAME"
