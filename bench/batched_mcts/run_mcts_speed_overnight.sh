#!/bin/sh
# Overnight queue for the timing gates of tasks/todo_cpu_analysis.md §5 (written by agent 1, §10;
# launched by agent 2). Style and safety of run_overnight.sh: pre-flight, one pgroup.py supervisor
# per item with a hard deadline, caffeinate, AC check, source identity before and after every item.
#
# Usage (from the checkout root, tree clean, HEAD == origin/research/mcts-speed):
#   ITEM_END_AT='<YYYY-mm-dd> 07:40' DRIVER_END_AT='<YYYY-mm-dd> 07:50' \
#     nohup sh bench/batched_mcts/run_mcts_speed_overnight.sh > /dev/null 2> ~/Desktop/mcts_speed_launch.err &
# then, after 2 min: the PID is alive and $OUT/overnight.log says 'pre-flight passed'; an error
# before the log opens (bad env, OUT exists, pre-flight) is in mcts_speed_launch.err
# (the morning after the launch; the pre-flight refuses an ITEM_END more than MAX_LEAD_S away)
#
# Items (ITEMS, default all, in this order; each name is also its evidence prefix):
#   s1g2  step 1 gate 2: CPU arena --workers 5, --cpu-freeze off / on / on / off (A B B A);
#         ratio >= 1.3 with clean samples (exit 0) and elo_band (eager_1 vs frozen_1) inside ->
#         later sequential CPU arms keep --cpu-freeze on, else --cpu-freeze off (§5 step 1
#         fallback: step 2 vs eager); not run or incomplete -> CPU_FREEZE (env, default on)
#   s2g2  step 2 gate 2: lockstep MPS arena --workers 8 at B 8 / 16 / 32; B = summarize_arena pick_b
#   s2g4  step 2 gates 4 + 3: sequential CPU --workers 8 / lockstep MPS B / B / sequential (A B B A);
#         ratio >= 1.5 with clean samples (exit 0) and elo_band inside -> the arena path for s3g3
#         is lockstep, else sequential
#   s3g2  step 3 gate 2: run_6d.sh 8 x 64 cells, 4096 games, chunk 512, seed 11: base then cand;
#         pos/s ratio in [1.02, 1.05) -> at once one more pair in reversed order (s3g2r: cand, base)
#   s3g3  step 3 gate 3: one arena on that path, base then cand (report only); the sequential
#         path is --workers 8 (as s2g4), not the 5 of tasks/run_arenas.sh
#   s4    step 4: run_h5.sh 512 games alone, then under the 7-worker self-play load; if the loaded
#         arm's seconds per position are >= 1.3x the alone arm's, a third arm under 7 forward_load.py
# Every arena: 500 games, seed 0, gen_03 vs gen_00, mcts, defaults otherwise (run_arena.sh).
# base = HEAD with chess_engine/search/mcts.py from STEP3_BASE (no step 3), cand = HEAD; both are
# git-archive snapshots under $OUT with .source_rev, so no item reads the checkout. The driver
# itself (sh reads it as it goes) and the decision tools do: never edit the checkout while it runs.
# s1g2, s2g2, s2g4 run from cand (they change flags, not code).
#
# Every item runs under `pgroup.py run --deadline ITEM_END --grace 60`; exit 124 = KILLED (budget):
# its RES files are deleted and the queue stops. Budget is checked per gate, before its first arm:
# a gate whose arms' upper estimates do not all fit before ITEM_END is SKIPPED whole (no half
# pair), and so is a gate whose input (B, arena path) is missing; later gates still try. If an
# arm inside a gate still does not fit (the earlier arms ran long), the rest of that gate is
# skipped and its decision is not made (a decision needs every arm's evidence). Any other failure quarantines its RES files to
# $OUT/failed_<name>/ and stops the queue. Exit 0 = finished or budget stop, 1 = hard failure, 143 = signal.
#
# Env: ITEM_END_AT / DRIVER_END_AT ('YYYY-mm-dd HH:MM', required; DRIVER_END bounds the teardown);
#   ITEMS; TAG (evidence suffix, default the ITEM_END date, e.g. 20261006); B (needed when s2g2 is
#   not in ITEMS but s2g4/s3g3 are); ARENA_PATH lockstep|sequential (needed when s2g4 is not in
#   ITEMS but s3g3 is); CPU_FREEZE on|off (sequential CPU arms when s1g2 is not in ITEMS; default
#   on); OUT, RES; dry runs only: STUB=1 (16-game arenas, 64-game cells, 8-game H5 arms with a
#   small load), COOL_S (120), MIN_LEAD_S (3600), MAX_LEAD_S (43200), DRY=1 (dirty tree,
#   HEAD != origin, battery: warnings only).
# The teardown kills leftover processes (LEFT_RE, machine-wide) only if an item was still
# running when the driver stopped; otherwise it only checks and reports them.
set -u
NEW=$(cd "$(dirname "$0")/../.." && pwd)
HERE=$NEW/bench/batched_mcts
PY=/opt/anaconda3/envs/chess/bin/python
EI=$HOME/Desktop/ChessAI_nonzero_main/runs/default/expert_iter
MODEL_A=$EI/gen_03/model.pth; MODEL_A_SHA=1ab412b3cbaed2ed
MODEL_B=$EI/gen_00/model.pth; MODEL_B_SHA=8ab599c0fc96071c
STEP3_BASE=f6394fb  # the commit before step 3; HEAD may differ from it in chess_engine only by mcts.py
BRANCH=research/mcts-speed
LEFT_RE='chess_engine\.selfplay_gen|multiprocessing\.|match\.py|forward_load\.py'
OUT=${OUT:-$HOME/Desktop/mcts_speed_overnight_out}
RES=${RES:-$NEW/bench/batched_mcts/results/mcts_speed}
LOG=$OUT/overnight.log
[ -n "${ITEM_END_AT:-}" ] && [ -n "${DRIVER_END_AT:-}" ] || { sed -n 6,8p "$0" >&2; exit 2; }
# ':00' matters: with no seconds field, `date -j -f` takes the seconds from the current time.
ITEM_END=$(date -j -f '%Y-%m-%d %H:%M:%S' "$ITEM_END_AT:00" +%s) || exit 2
DRIVER_END=$(date -j -f '%Y-%m-%d %H:%M:%S' "$DRIVER_END_AT:00" +%s) || exit 2
[ "$DRIVER_END" -gt "$ITEM_END" ] || { echo "DRIVER_END_AT must be after ITEM_END_AT" >&2; exit 2; }
TAG=${TAG:-$(date -j -f %s "$ITEM_END" +%Y%m%d)}
ITEMS=${ITEMS:-s1g2 s2g2 s2g4 s3g2 s3g3 s4}
STUB=${STUB:-0}; COOL_S=${COOL_S:-120}; MIN_LEAD_S=${MIN_LEAD_S:-3600}; MAX_LEAD_S=${MAX_LEAD_S:-43200}; DRY=${DRY:-0}
B=${B:-}; ARENA_PATH=${ARENA_PATH:-}; CPU_FREEZE=${CPU_FREEZE:-on}
case $CPU_FREEZE in on|off) ;; *) echo "CPU_FREEZE must be on or off" >&2; exit 2 ;; esac
case $ARENA_PATH in ''|lockstep|sequential) ;; *) echo "ARENA_PATH must be lockstep or sequential" >&2; exit 2 ;; esac
case $B in '') ;; *[!0-9]*|0*) echo "B must be a positive integer" >&2; exit 2 ;; esac
RUNNING=0  # 1 while an item's supervisor runs: the teardown kills leftovers only then
GATE_SKIP=0  # 1 once an arm of the current gate did not fit: its later arms are skipped too
TEARDOWN_S=120
T0=$(date +%s)
PREFLIGHT_OK=0; IPID=; STOP=; STATUS=; CODE=0; FIRST=1
case "$RES" in "$NEW"/*) RES_REL=${RES#"$NEW"/} ;; *) echo "RES must be inside $NEW" >&2; exit 2 ;; esac
for it in $ITEMS; do case $it in s1g2|s2g2|s2g4|s3g2|s3g3|s4) ;; *) echo "unknown item $it" >&2; exit 2 ;; esac; done
has() { case " $ITEMS " in *" $1 "*) return 0 ;; esac; return 1; }
if has s2g4 || has s3g3; then has s2g2 || [ -n "$B" ] || { echo "set B: s2g2 is not in ITEMS" >&2; exit 2; }; fi
if has s3g3; then has s2g4 || [ -n "$ARENA_PATH" ] || { echo "set ARENA_PATH: s2g4 is not in ITEMS" >&2; exit 2; }; fi
if [ "$STUB" = 1 ]; then
  GAMES=16; CELL="--games 64 --chunk 8"; H5_GAMES=8; H5_ENV="LOAD_GAMES=56 LOAD_CHUNK=8 SETTLE_S=20"
else
  GAMES=500; CELL="--games 4096 --chunk 512"; H5_GAMES=512; H5_ENV=
fi
ARENA="--model-a $MODEL_A --model-b $MODEL_B --engine mcts --games $GAMES --seed 0"
# upper estimates in minutes (day runs under heavy load: lockstep B 8 34 min; see §11)
EST_EAGER=40; EST_FROZEN=30; EST_LOCK=45; EST_SEQ8=30; EST_CELL=60; EST_H5=70
[ "$STUB" = 1 ] && { EST_EAGER=5; EST_FROZEN=5; EST_LOCK=5; EST_SEQ8=5; EST_CELL=10; EST_H5=10; }

exec 3>&2
log() { echo "[$(date '+%F %T')] $*"; }
fail_preflight() { STOP="pre-flight failed"; CODE=1; log "PRE-FLIGHT FAIL: $*"; echo "run_mcts_speed_overnight: PRE-FLIGHT FAIL: $*" >&3; exit 1; }
status() { STATUS="$STATUS
  $*"; log "ITEM $*"; }
bad() { [ "$CODE" -eq 0 ] && CODE=1; }

# ---- teardown (always) ----
teardown() {
  rc=$?; [ "$CODE" -eq 0 ] && [ "$rc" -ne 0 ] && CODE=$rc
  trap '' INT TERM HUP
  log "teardown: start (${STOP:-queue finished})"
  if [ -n "$IPID" ] && kill -0 "$IPID" 2>/dev/null; then
    log "teardown: stopping the running item (supervisor $IPID)"; kill -TERM "$IPID"; wait "$IPID"
  fi
  if [ $PREFLIGHT_OK -eq 1 ]; then
    left=$(( DRIVER_END - $(date +%s) )); [ $left -gt 30 ] || left=30
    if [ $RUNNING -eq 1 ]; then  # an item was cut off: its stragglers are ours
      $PY "$HERE/pgroup.py" run --deadline $(( $(date +%s) + left )) --grace 5 -- \
        $PY "$HERE/pgroup.py" leftovers --kill --pattern "$LEFT_RE" || log "teardown: leftover kill failed or ran past DRIVER_END"
    fi
    $PY "$HERE/pgroup.py" leftovers --pattern "$LEFT_RE" || { log "teardown: LEFTOVERS REMAIN (killed only if an item was cut off)"; bad; }
  fi
  log "summary:$STATUS"
  log "DONE: ${STOP:-queue finished}; exit $CODE; wall $(( ($(date +%s) - T0) / 60 )) min; $(date '+%F %T')"
  if [ $PREFLIGHT_OK -eq 1 ]; then
    cp "$LOG" "$RES/overnight_$TAG.log" || { bad; log "teardown: LOG COPY FAILED; exit is now $CODE"; }
  fi
  exit $CODE
}
trap teardown EXIT
trap 'STOP="driver got a signal"; CODE=143; exit' INT TERM HUP

# ---- pre-flight ----
[ ! -e "$OUT" ] || { STOP="pre-flight failed"; CODE=1; echo "run_mcts_speed_overnight: PRE-FLIGHT FAIL: $OUT exists" >&3; exit 1; }
mkdir -p "$OUT" || { CODE=1; exit; }
exec >> "$LOG" 2>&1 || { CODE=1; exit; }
caffeinate -i -w $$ &
cd "$NEW" || fail_preflight "no checkout $NEW"
log "launch: ITEM_END $ITEM_END_AT ($ITEM_END), DRIVER_END $DRIVER_END_AT ($DRIVER_END); ITEMS '$ITEMS'; TAG $TAG; STUB=$STUB COOL_S=$COOL_S DRY=$DRY B=${B:-auto} ARENA_PATH=${ARENA_PATH:-auto} CPU_FREEZE=$CPU_FREEZE"
log "OUT $OUT; RES $RES"
snapshot() { git status --porcelain --untracked-files=all | grep -v "^?? $RES_REL/" ; git diff HEAD | shasum; }
if [ -n "$(git status --porcelain --untracked-files=all)" ]; then
  [ "$DRY" = 1 ] && log "DRY: tree not clean (allowed)" || fail_preflight "tree not clean: $(git status --short | head -5)"
fi
perl -e 'alarm 60; exec @ARGV' git fetch -q origin "$BRANCH" || fail_preflight "git fetch failed or took > 60 s"
HEAD0=$(git rev-parse HEAD); H=$(git rev-parse --short HEAD)
if [ "$HEAD0" != "$(git rev-parse "origin/$BRANCH")" ]; then
  [ "$DRY" = 1 ] && log "DRY: HEAD != origin (allowed)" || fail_preflight "HEAD $HEAD0 != origin/$BRANCH"
fi
SNAP0=$(snapshot)
CHANGED=$(git diff --name-only "$STEP3_BASE" HEAD -- chess_engine)
[ "$CHANGED" = "chess_engine/search/mcts.py" ] || fail_preflight "chess_engine diff $STEP3_BASE..HEAD is not mcts.py alone: $CHANGED"
for m in "$MODEL_A:$MODEL_A_SHA" "$MODEL_B:$MODEL_B_SHA"; do
  sha=$(shasum -a 256 "${m%%:*}" | cut -c1-16)
  [ "$sha" = "${m##*:}" ] || fail_preflight "model ${m%%:*} sha256 $sha != ${m##*:}"
done
$PY "$HERE/pgroup.py" leftovers --pattern "$LEFT_RE" || fail_preflight "leftover processes"
JUP=$(pgrep -fl 'envs/chess/.*(ipykernel|jupyter)' || true)
[ -z "$JUP" ] || fail_preflight "Jupyter kernel of this project running: $JUP"
if ! pmset -g batt | grep -q "AC Power"; then
  [ "$DRY" = 1 ] && log "DRY: not on AC power (allowed)" || fail_preflight "not on AC power: $(pmset -g batt | head -1)"
fi
for f in "$RES"/*_"$TAG"[._]* "$RES/overnight_$TAG.log"; do  # tonight's names must be fresh
  [ -e "$f" ] && fail_preflight "evidence name already in RES: $f"
done
[ $((ITEM_END - $(date +%s))) -ge "$MIN_LEAD_S" ] || fail_preflight "ITEM_END - now < $MIN_LEAD_S s; the user decides"
[ $((ITEM_END - $(date +%s))) -le "$MAX_LEAD_S" ] || fail_preflight "ITEM_END - now > $MAX_LEAD_S s: wrong date in ITEM_END_AT?"
for t in summarize_arena.py compare_parts.py pgroup.py; do  # the decision and kill tools work
  $PY "$HERE/$t" --test > /dev/null 2>&1 || fail_preflight "$t --test failed"
done
# snapshots: cand = HEAD, base = HEAD with mcts.py from STEP3_BASE; they differ in that one file
CAND=$OUT/src_cand; BASE=$OUT/src_base
mkdir -p "$CAND" "$BASE" && git archive HEAD | tar -x -C "$CAND" && git archive HEAD | tar -x -C "$BASE" \
  && git show "$STEP3_BASE:chess_engine/search/mcts.py" > "$BASE/chess_engine/search/mcts.py" \
  || fail_preflight "snapshot failed"
echo "$H" > "$CAND/.source_rev"; echo "$H-mcts@$STEP3_BASE" > "$BASE/.source_rev"
NDIFF=$(diff -rq "$CAND" "$BASE" | wc -l | tr -d ' ')
[ "$NDIFF" = 2 ] || fail_preflight "snapshots differ in $NDIFF files, want 2 (mcts.py, .source_rev): $(diff -rq "$CAND" "$BASE" | head -5)"
log "HEAD $HEAD0; models $MODEL_A_SHA / $MODEL_B_SHA; cand $(cat "$CAND/.source_rev"), base $(cat "$BASE/.source_rev"); top processes:"
ps -Ao pid,%cpu,comm -r | head -8
PREFLIGHT_OK=1
log "pre-flight passed"

# ---- per item ----
check_source() {  # HEAD unchanged, no tracked edit, untracked only under $RES
  [ "$(git rev-parse HEAD)" = "$HEAD0" ] || { STOP="HEAD moved: $(git rev-parse HEAD)"; return 1; }
  [ "$(snapshot)" = "$SNAP0" ] || { STOP="source identity: tree changed outside $RES_REL: $(git status --short | grep -v "^?? $RES_REL/" | head -5)"; return 1; }
}
fits() { [ $(( $(date +%s) + COOL_S + $1 * 60 + TEARDOWN_S )) -le "$ITEM_END" ]; }
gate() {  # gate <name> <total upper est. min, all arms + cool-downs>: 0 = run it, 1 = skip whole
  GATE_SKIP=0
  fits "$2" && return 0
  status "$1 SKIPPED (budget): its arms need $2 min + teardown before ITEM_END"; return 1
}
need() {  # need <gate> <value> <what>: 0 = present, 1 = gate skipped (later gates still try)
  [ -n "$2" ] && return 0
  status "$1 SKIPPED: no $3"; return 1
}
files_of() { ls "$RES/arena_$1".* "$RES/6d_$1".* "$RES/6d_h5_$1".* 2>/dev/null; }
quarantine() {  # a failed item is not evidence: its RES files move to $OUT/failed_<name>/
  status "$name FAILED ($1): queue stops"
  mkdir -p "$OUT/failed_$name" && for f in $(files_of "$name"); do mv "$f" "$OUT/failed_$name/"; done
  for f in $(files_of "$name"); do log "quarantine: cannot move $f; deleting"; rm -f "$f"; done
  for f in $(files_of "$name"); do log "QUARANTINE FAILED: $f still in RES"; done
  STOP="hard failure: $name: $1"
}
validate() {  # validate <kind> <name> <snapshot>: the item's evidence names its source and is complete
  case $1 in
    arena) $PY -c "
import json, sys
s = json.load(open(sys.argv[1] + '.summary.json'))
assert s['games'] == int(sys.argv[2]), ('games', s['games'])
head = open(sys.argv[1] + '.log').readline()
assert ': source ' + sys.argv[3] + ':' in head, ('source', head)
print('  %s: %.3f s/game, W-L-D %d-%d-%d, Elo %s +/- %s' % (sys.argv[1].rsplit('/', 1)[1], s['s_per_game'], s['W'], s['L'], s['D'], s['elo'], s['elo_se']))
" "$RES/arena_$2" "$GAMES" "$(cat "$3/.source_rev")" ;;
    6d|h5) p=6d; [ "$1" = h5 ] && p=6d_h5; $PY -c "
import json, sys
m = json.load(open(sys.argv[1]))
assert m['jobs_skipped'] == 0, m['jobs_skipped']
assert m['source_rev'] == sys.argv[2], ('source', m['source_rev'])
assert m['model_sha256'].startswith(sys.argv[3]), 'model differs'
print('  %s: %d positions, %.1f s, %.2f pos/s' % (sys.argv[1].rsplit('/', 1)[1], m['positions'], m['wall_seconds'], m['positions'] / m['wall_seconds']))
" "$RES/${p}_$2.meta.json" "$(cat "$3/.source_rev")" "$MODEL_A_SHA" ;;
  esac
}
# run_item <kind> <name> <snapshot> <est min> -- <cmd ...>
# returns 0 ok, 1 killed at ITEM_END (budget stop), 2 hard failure, 3 skipped (budget)
run_item() {
  kind=$1; name=$2; src=$3; e=$4; shift 5
  log "---- $name ($kind, $(cat "$src/.source_rev"))"; pmset -g therm | sed 's/^/  therm: /'
  check_source || return 2
  $PY "$HERE/pgroup.py" leftovers --wait 30 --pattern "$LEFT_RE" || { STOP="leftover processes before $name"; return 2; }
  [ $GATE_SKIP = 0 ] || { status "$name SKIPPED: an earlier arm of its gate was skipped"; return 3; }
  fits "$e" || { GATE_SKIP=1; status "$name SKIPPED (budget): needs $e min + cool-down + teardown; the rest of its gate too"; return 3; }
  if [ $FIRST = 0 ]; then log "cool-down $COOL_S s"; sleep "$COOL_S"; check_source || return 2; fi
  FIRST=0
  status "$name START (upper est. $e min)"
  RUNNING=1
  $PY "$HERE/pgroup.py" run --deadline "$ITEM_END" --grace 60 -- "$@" & IPID=$!
  wait "$IPID"; RC=$?; IPID=; RUNNING=0
  case $RC in
    0) check_source || { quarantine "source changed while it ran: $STOP"; return 2; }
       validate "$kind" "$name" "$src" || { quarantine "evidence check failed"; return 2; }
       case $kind in  # load verdict of self-play items in the log (arenas: summarize_arena later)
         6d) $PY "$HERE/summarize_6d.py" "$RES" "$name" || log "summarize_6d failed (informational)" ;;
         h5) $PY "$HERE/summarize_6d.py" "$RES" "h5_$name" || log "summarize_6d failed (informational)" ;;
       esac
       status "$name OK"; return 0 ;;
    124) status "$name KILLED (budget) at ITEM_END: its files deleted"
         for f in $(files_of "$name"); do rm -f "$f"; done
         for f in $(files_of "$name"); do log "DELETE FAILED: $f"; CODE=1; done
         # ${...:?}: an empty OUT or name aborts instead of expanding to a top-level path
         rm -rf "${OUT:?}/${name:?}" "${OUT:?}/${name:?}.log" "${OUT:?}/h5_${name:?}" \
           "${OUT:?}/h5_${name:?}.log" "${OUT:?}/h5_load_${name:?}" "${OUT:?}/h5_load_${name:?}.log"
         STOP="budget: item killed at ITEM_END"; return 1 ;;
    *) quarantine "exit $RC"; return 2 ;;
  esac
}
# after <rc>: true = stop the queue (killed or hard failure); a skip continues
after() { [ "$1" -eq 2 ] && CODE=1; [ "$1" -eq 1 ] || [ "$1" -eq 2 ]; }
arena() {  # arena <name> <snapshot> <est> <match.py args...>
  n=$1; s=$2; e=$3; shift 3
  run_item arena "$n" "$s" "$e" -- sh "$s/bench/batched_mcts/run_arena.sh" "$s" "$RES" "$n" $ARENA "$@"
}
cell() {  # cell <name> <snapshot>
  run_item 6d "$1" "$2" "$EST_CELL" -- sh "$2/bench/batched_mcts/run_6d.sh" "$2" "$MODEL_A" "$OUT/$1" "$RES" "$1" \
    $CELL --seed 11 --device mps --lockstep on --workers 8 --lockstep-games 64
}
h5() {  # h5 <name> <load>
  run_item h5 "$1" "$CAND" "$EST_H5" -- env $H5_ENV sh "$CAND/bench/batched_mcts/run_h5.sh" "$CAND" "$MODEL_A" "$OUT" "$RES" "$1" "$2" "$H5_GAMES"
}
pos_ratio() {  # pos_ratio <num name> <den name> <prefix>: pos/s of num / pos/s of den, 4 decimals
  $PY -c "
import json, sys
f = lambda n: (lambda m: m['positions'] / m['wall_seconds'])(json.load(open('%s/%s_%s.meta.json' % (sys.argv[1], sys.argv[4], n))))
print('%.4f' % (f(sys.argv[2]) / f(sys.argv[3])))" "$RES" "$1" "$2" "$3"
}
have() {  # have <file> ...: every one exists (a decision needs all its arms)
  for f in "$@"; do [ -e "$f" ] || return 1; done
}
verdict_rc() {  # verdict_rc <what> <rc>: 0-3 are verdicts; anything else is a tool crash (bad)
  case $2 in 0|1|2|3) return 0 ;; esac
  log "$1: TOOL ERROR (exit $2), no verdict"; bad; return 1
}
in_range() { $PY -c "import sys; sys.exit(0 if float(sys.argv[2]) <= float(sys.argv[1]) < float(sys.argv[3]) else 1)" "$@"; }
SA="$PY $HERE/summarize_arena.py"

CM=$(( (COOL_S + 59) / 60 ))  # one cool-down in whole minutes, for the gate budgets

if has s1g2 && gate s1g2 $(( 2 * (EST_EAGER + EST_FROZEN) + 4 * CM )); then
  arena "s1g2_eager_1_$TAG" "$CAND" $EST_EAGER --device cpu --workers 5 --cpu-freeze off; after $? && exit
  arena "s1g2_frozen_1_$TAG" "$CAND" $EST_FROZEN --device cpu --workers 5 --cpu-freeze on; after $? && exit
  arena "s1g2_frozen_2_$TAG" "$CAND" $EST_FROZEN --device cpu --workers 5 --cpu-freeze on; after $? && exit
  arena "s1g2_eager_2_$TAG" "$CAND" $EST_EAGER --device cpu --workers 5 --cpu-freeze off; after $? && exit
  if have "$RES"/arena_s1g2_eager_1_$TAG.summary.json "$RES"/arena_s1g2_frozen_1_$TAG.summary.json \
      "$RES"/arena_s1g2_frozen_2_$TAG.summary.json "$RES"/arena_s1g2_eager_2_$TAG.summary.json; then
    $SA ratio "$RES" "s1g2_eager_1_$TAG,s1g2_eager_2_$TAG" "s1g2_frozen_1_$TAG,s1g2_frozen_2_$TAG" 1.3; rrc=$?
    $SA elo_band "$RES" "s1g2_eager_1_$TAG" "s1g2_frozen_1_$TAG"; erc=$?
    verdict_rc "s1g2 ratio" $rrc; verdict_rc "s1g2 elo_band" $erc
    # frozen only on a clean pass (§5 step 1 gate 2: clean samples); exit 3 = pass, not clean
    if [ $rrc -eq 0 ] && [ $erc -eq 0 ]; then CPU_FREEZE=on; else CPU_FREEZE=off; fi
    log "s1g2 ratio exit $rrc (0 pass clean, 3 pass not clean, 1 fail, 2 not comparable), elo_band exit $erc -> sequential CPU arms --cpu-freeze $CPU_FREEZE"
  else
    log "s1g2 incomplete: sequential CPU arms keep --cpu-freeze $CPU_FREEZE (env)"
  fi
else
  log "s1g2 not run: sequential CPU arms use --cpu-freeze $CPU_FREEZE (env)"
fi
SEQ="--device cpu --workers 8 --cpu-freeze $CPU_FREEZE"

if has s2g2 && gate s2g2 $(( 3 * (EST_LOCK + CM) )); then
  for b in 8 16 32; do arena "s2g2_B${b}_$TAG" "$CAND" $EST_LOCK --device mps --workers 8 --lockstep on --lockstep-games $b; after $? && exit; done
  if have "$RES"/arena_s2g2_B8_$TAG.summary.json "$RES"/arena_s2g2_B16_$TAG.summary.json \
      "$RES"/arena_s2g2_B32_$TAG.summary.json; then
    PICK=$($SA pick_b "$RES" "s2g2_B8_$TAG" "s2g2_B16_$TAG" "s2g2_B32_$TAG"); prc=$?
    [ $prc -le 1 ] || { STOP="pick_b TOOL ERROR (exit $prc)"; CODE=1; exit; }
    echo "$PICK"; line=$(echo "$PICK" | tail -1)
    case $line in *INVALID*) STOP="pick_b: $line"; CODE=1; exit ;; esac
    B=$(echo "$line" | sed -n 's/^B=\([0-9]*\) .*/\1/p')
    [ -n "$B" ] || { STOP="cannot parse pick_b output: $line"; CODE=1; exit; }
    log "B $B from pick_b (exit $prc; 1 = PROVISIONAL, a run not clean)"
  else
    log "s2g2 incomplete: B stays '${B:-}'"
  fi
fi

if has s2g4 && need s2g4 "$B" "B (s2g2 did not finish and B is not set)" \
    && gate s2g4 $(( 2 * (EST_SEQ8 + EST_LOCK) + 4 * CM )); then
  arena "s2g4_seq_1_$TAG" "$CAND" $EST_SEQ8 $SEQ; after $? && exit
  arena "s2g4_lock_1_$TAG" "$CAND" $EST_LOCK --device mps --workers 8 --lockstep on --lockstep-games "$B"; after $? && exit
  arena "s2g4_lock_2_$TAG" "$CAND" $EST_LOCK --device mps --workers 8 --lockstep on --lockstep-games "$B"; after $? && exit
  arena "s2g4_seq_2_$TAG" "$CAND" $EST_SEQ8 $SEQ; after $? && exit
  if have "$RES"/arena_s2g4_seq_1_$TAG.summary.json "$RES"/arena_s2g4_lock_1_$TAG.summary.json \
      "$RES"/arena_s2g4_lock_2_$TAG.summary.json "$RES"/arena_s2g4_seq_2_$TAG.summary.json; then
    $SA ratio "$RES" "s2g4_seq_1_$TAG,s2g4_seq_2_$TAG" "s2g4_lock_1_$TAG,s2g4_lock_2_$TAG" 1.5; rrc=$?
    $SA elo_band "$RES" "s2g4_seq_1_$TAG" "s2g4_lock_1_$TAG"; erc=$?
    verdict_rc "s2g4 ratio" $rrc; verdict_rc "s2g4 elo_band" $erc
    # lockstep only on a clean pass: a ratio from contaminated samples (exit 3) is rerun, not used
    if [ $rrc -eq 0 ] && [ $erc -eq 0 ]; then ARENA_PATH=lockstep; else ARENA_PATH=sequential; fi
    log "s2g4 ratio exit $rrc, elo_band exit $erc -> arena path $ARENA_PATH"
  else
    log "s2g4 incomplete: arena path stays '${ARENA_PATH:-}'"
  fi
fi

if has s3g2 && gate s3g2 $(( 2 * (EST_CELL + CM) )); then
  cell "s3g2_base_$TAG" "$BASE"; after $? && exit
  cell "s3g2_cand_$TAG" "$CAND"; after $? && exit
  R3=
  if have "$RES/6d_s3g2_base_$TAG.meta.json" "$RES/6d_s3g2_cand_$TAG.meta.json"; then
    R3=$(pos_ratio "s3g2_cand_$TAG" "s3g2_base_$TAG" 6d) || { log "s3g2 pos_ratio FAILED"; R3=; bad; }
    log "s3g2 pos/s cand / base = ${R3:-?} (pass >= 1.05; 1.02-1.05 -> reversed pair now)"
  fi
  if [ -n "$R3" ] && in_range "$R3" 1.02 1.05 && gate s3g2r $(( 2 * (EST_CELL + CM) )); then
    cell "s3g2r_cand_$TAG" "$CAND"; after $? && exit
    cell "s3g2r_base_$TAG" "$BASE"; after $? && exit
    if have "$RES/6d_s3g2r_cand_$TAG.meta.json" "$RES/6d_s3g2r_base_$TAG.meta.json"; then
      R3R=$(pos_ratio "s3g2r_cand_$TAG" "s3g2r_base_$TAG" 6d) || { log "s3g2r pos_ratio FAILED"; R3R=; bad; }
      log "s3g2r pos/s cand / base = ${R3R:-?}"
    fi
  fi
fi

if has s3g3 && need s3g3 "$ARENA_PATH" "arena path (s2g4 did not finish and ARENA_PATH is not set)"; then
  if [ "$ARENA_PATH" = lockstep ]; then
    P="--device mps --workers 8 --lockstep on --lockstep-games $B"; e=$EST_LOCK
    ok=0; need s3g3 "$B" "B for the lockstep path" && ok=1
  else
    P=$SEQ; e=$EST_SEQ8; ok=1
  fi
  if [ $ok = 1 ] && gate s3g3 $(( 2 * (e + CM) )); then
    arena "s3g3_base_$TAG" "$BASE" $e $P; after $? && exit
    arena "s3g3_cand_$TAG" "$CAND" $e $P; after $? && exit
    have "$RES/arena_s3g3_base_$TAG.summary.json" "$RES/arena_s3g3_cand_$TAG.summary.json" && $SA table "$RES" "s3g3_base_$TAG" "s3g3_cand_$TAG"
  fi
fi

if has s4 && gate s4 $(( 2 * (EST_H5 + CM) )); then
  h5 "s4_alone_$TAG" alone; after $? && exit
  h5 "s4_loaded_$TAG" selfplay; after $? && exit
  if have "$RES/6d_h5_s4_alone_$TAG.meta.json" "$RES/6d_h5_s4_loaded_$TAG.meta.json"; then
    R4=$(pos_ratio "s4_alone_$TAG" "s4_loaded_$TAG" 6d_h5) || { log "s4 pos_ratio FAILED"; R4=; bad; }
    log "s4 loaded / alone seconds per position = ${R4:-?} (>= 1.3 -> forward-load arm)"  # = alone pos/s / loaded pos/s
    if [ -n "$R4" ] && in_range "$R4" 1.3 1000000 && gate s4_fwdload $(( EST_H5 + CM )); then
      h5 "s4_fwdload_$TAG" forward; after $? && exit
    fi
  fi
fi
exit 0  # CODE (set by after / quarantine / bad) decides the final status in teardown
