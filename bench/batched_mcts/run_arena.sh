#!/bin/sh
# One match.py arena under the load sampler (tasks/todo_cpu_analysis.md §5 arena gates).
# Usage: sh run_arena.sh <checkout> <results dir> <run name> <match.py args...>
# Runs `match.py <args>` from <checkout> with PYTHONPATH=. and writes, in <results dir>:
#   arena_<name>.log           header (source revision, args, UTC) + match.py stdout/stderr
#   arena_<name>.results.json  --results-json (per game, with the UCI move list)
#   arena_<name>.summary.json  --summary-json (W-L-D, Elo, seconds per game, args, batch_hist)
#   arena_<name>.samples.jsonl sampler.py every 5 s, root = the match.py process
# <checkout> is a git checkout or a `git archive` snapshot with a .source_rev file.
# Refuses a name whose files exist. Exit = match.py's exit status.
set -u
PY=/opt/anaconda3/envs/chess/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 3 ] || { sed -n 2,9p "$0" >&2; exit 2; }
CHECKOUT=$1; RES=$2; NAME=$3; shift 3
mkdir -p "$RES" && RES=$(cd "$RES" && pwd) || exit 1  # absolute: match.py runs in <checkout>
P=$RES/arena_$NAME
for f in "$P.log" "$P.results.json" "$P.summary.json" "$P.samples.jsonl"; do
  [ ! -e "$f" ] || { echo "run_arena: $f exists; every run needs a fresh name" >&2; exit 1; }
done
cd "$CHECKOUT" || exit 1
REV=$(cat .source_rev 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo unknown)
echo "run_arena: $NAME: source $REV: match.py $* ($(date -u +%FT%TZ))" > "$P.log"
: > "$P.samples.jsonl"
PYTHONPATH=. $PY match.py "$@" --results-json "$P.results.json" --summary-json "$P.summary.json" \
  >> "$P.log" 2>&1 & RPID=$!
$PY "$HERE/sampler.py" "$P.samples.jsonl" 5 $RPID & SPID=$!  # match.py and its pool workers
trap 'kill $SPID 2>/dev/null || true' EXIT
wait $RPID; RC=$?
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
grep -E "W-L-D|Elo|s/game|lockstep:" "$P.log" | sed "s/^/run_arena: $NAME:/"
[ $RC -eq 0 ] || tail -20 "$P.log" >&2
exit $RC
