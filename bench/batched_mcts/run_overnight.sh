#!/bin/sh
# Overnight driver for tasks/todo_overnight_2026-10-05.md (§0 budget, §3 driver, §4 items, §5 pre-flight).
# Usage: sh bench/batched_mcts/run_overnight.sh          (launch in the background; it keeps the Mac awake)
#
# Items, in run order: R1 sweep_P8_B32 (no budget test), R2 sweep_P8_B64_r2, then the load profiles
# P_win / P_other at the B that decide_b.py picks (ladder: full 512 games, else short 256).
# Every item runs under `pgroup.py run --deadline ITEM_END --grace 60`; exit 124 = KILLED (budget):
# its $RES/6d_<name>.* files are deleted. Any other failure stops the queue (no retries).
# Exit status: 0 = queue finished or budget stop, 1 = hard failure anywhere, 143 = signal.
# Teardown always runs (EXIT trap): kill by the leftover pattern, recheck, profile_md.py load,
# DONE line, copy of the log to $RES/overnight_<ITEM_END date>.log (only if the pre-flight passed).
#
# Env, for dry runs only (the real launch sets none of them but the two clocks if asked):
#   ITEM_END_AT / DRIVER_END_AT  'YYYY-mm-dd HH:MM' (defaults: the plan's constants below);
#   ITEM_END_EPOCH / DRIVER_END_EPOCH override them in epoch seconds (watchdog tests)
#   OUT, RES                     bulk output / evidence dir (RES must be inside the checkout)
#   STUB=1                       tiny items (--games 64 --chunk 8; profiles 8 games, load 56)
#   EST_SCALE                    multiply every upper estimate (stub budget tests), default 1
#   COOL_S (300), MIN_LEAD_S (7200), DRY=1 (pre-flight: dirty tree, HEAD != origin, battery only warn)
set -u
NEW=$(cd "$(dirname "$0")/../.." && pwd)
HERE=$NEW/bench/batched_mcts
PY=/opt/anaconda3/envs/chess/bin/python
MODEL=$HOME/Desktop/ChessAI_nonzero_main/runs/default/expert_iter/gen_03/model.pth
MODEL_SHA=1ab412b3cbaed2ed
S1_HEAD=7f5db05
BRANCH=research/lockstep-defaults
OUT=${OUT:-$HOME/Desktop/lockstep_overnight_out}
RES=${RES:-$NEW/bench/batched_mcts/results/sweep}
LOG=$OUT/overnight.log
# The plan's draft said 2026-10-06; the user fixed the night as 2026-10-05 (prep started 01:00 that day).
ITEM_END_AT=${ITEM_END_AT:-2026-10-05 07:40}
DRIVER_END_AT=${DRIVER_END_AT:-2026-10-05 07:45}
# ':00' matters: with no seconds field, `date -j -f` takes the seconds from the current time.
ITEM_END=${ITEM_END_EPOCH:-$(date -j -f '%Y-%m-%d %H:%M:%S' "$ITEM_END_AT:00" +%s)} || exit 2
DRIVER_END=${DRIVER_END_EPOCH:-$(date -j -f '%Y-%m-%d %H:%M:%S' "$DRIVER_END_AT:00" +%s)} || exit 2
NIGHT=$(date -j -f %s "$ITEM_END" +%F)
STUB=${STUB:-0}; EST_SCALE=${EST_SCALE:-1}; COOL_S=${COOL_S:-300}; MIN_LEAD_S=${MIN_LEAD_S:-7200}; DRY=${DRY:-0}
TEARDOWN_S=300
T0=$(date +%s)
PREFLIGHT_OK=0; IPID=; STOP=; PROFILED=; STATUS=; CODE=0
case "$RES" in "$NEW"/*) RES_REL=${RES#"$NEW"/} ;; *) echo "RES must be inside $NEW" >&2; exit 2 ;; esac

exec 3>&2
log() { echo "[$(date '+%F %T')] $*"; }
fail_preflight() { STOP="pre-flight failed"; CODE=1; log "PRE-FLIGHT FAIL: $*"; echo "run_overnight: PRE-FLIGHT FAIL: $*" >&3; exit 1; }
est() { echo $(( $1 * 60 * EST_SCALE )); }  # upper estimate, minutes -> seconds
status() { STATUS="$STATUS
  $*"; log "ITEM $*"; }

# ---- teardown (always) ----
bad() { [ "$CODE" -eq 0 ] && CODE=1; }  # a failure; a signal's 143 keeps precedence
teardown() {
  rc=$?; [ "$CODE" -eq 0 ] && [ "$rc" -ne 0 ] && CODE=$rc  # a fatal shell error (e.g. the log redirect)
  trap '' INT TERM HUP
  log "teardown: start (${STOP:-queue finished})"
  if [ -n "$IPID" ] && kill -0 "$IPID" 2>/dev/null; then
    log "teardown: stopping the running item (supervisor $IPID)"; kill -TERM "$IPID"; wait "$IPID"
  fi
  if [ $PREFLIGHT_OK -eq 1 ]; then
    $PY "$HERE/pgroup.py" leftovers --kill
    $PY "$HERE/pgroup.py" leftovers || { log "teardown: LEFTOVERS REMAIN after the kill"; bad; }
    got=$(cd "$RES" && ls 6d_prof_load_*.meta.json 2>/dev/null | sed 's/^6d_prof_//; s/\.meta\.json$//' | sort | tr '\n' ' ')
    want=$(echo $PROFILED | tr ' ' '\n' | sed '/^$/d' | sort | tr '\n' ' ')
    [ "$got" = "$want" ] || { log "teardown: profiles in RES ($got) != accepted ($want): export skipped"; PROFILED=; bad; }
    if [ -n "$PROFILED" ]; then
      log "teardown: profile_md.py load"
      $PY "$HERE/pgroup.py" run --deadline $((DRIVER_END - 30)) --grace 10 -- \
        $PY "$HERE/profile_md.py" load "$OUT" "$RES" > "$OUT/profile_load.stdout" 2>&1 \
        || { log "teardown: profile_md.py load failed (see $OUT/profile_load.stdout)"; bad; }
    fi
  fi
  log "summary:$STATUS"
  if [ $PREFLIGHT_OK -eq 1 ]; then
    log "DONE: ${STOP:-queue finished}; exit $CODE; wall $(( ($(date +%s) - T0) / 60 )) min; $(date '+%F %T')"
    cp "$LOG" "$RES/overnight_$NIGHT.log" || { bad; log "teardown: LOG COPY FAILED; exit is now $CODE"; }
  else
    log "DONE: ${STOP:-queue finished}; exit $CODE; wall $(( ($(date +%s) - T0) / 60 )) min; $(date '+%F %T')"
  fi
  exit $CODE
}
trap teardown EXIT
trap 'STOP="driver got a signal"; CODE=143; exit' INT TERM HUP

# ---- pre-flight (§5) ----
[ ! -e "$OUT" ] || { STOP="pre-flight failed"; CODE=1; echo "run_overnight: PRE-FLIGHT FAIL: $OUT exists" >&3; exit 1; }
mkdir -p "$OUT" || { CODE=1; exit; }
exec >> "$LOG" 2>&1 || { CODE=1; exit; }
caffeinate -i -w $$ &
cd "$NEW" || fail_preflight "no checkout $NEW"
log "launch: ITEM_END $ITEM_END_AT ($ITEM_END), DRIVER_END $DRIVER_END_AT ($DRIVER_END), now $(date +%s); STUB=$STUB EST_SCALE=$EST_SCALE COOL_S=$COOL_S DRY=$DRY"
log "OUT $OUT; RES $RES"
snapshot() { git status --porcelain --untracked-files=all | grep -v "^?? $RES_REL/" ; git diff HEAD | shasum; }
if [ -n "$(git status --porcelain --untracked-files=all)" ]; then
  [ "$DRY" = 1 ] && log "DRY: tree not clean (allowed)" || fail_preflight "tree not clean: $(git status --short | head -5)"
fi
perl -e 'alarm 60; exec @ARGV' git fetch -q origin "$BRANCH" || fail_preflight "git fetch failed or took > 60 s"
HEAD0=$(git rev-parse HEAD)
if [ "$HEAD0" != "$(git rev-parse "origin/$BRANCH")" ]; then
  [ "$DRY" = 1 ] && log "DRY: HEAD != origin (allowed)" || fail_preflight "HEAD $HEAD0 != origin/$BRANCH"
fi
SNAP0=$(snapshot)
NUMSTAT=$(git diff --numstat $S1_HEAD HEAD -- chess_engine)
[ "$NUMSTAT" = "$(printf '9\t0\tchess_engine/selfplay_gen.py')" ] || fail_preflight "chess_engine diff vs $S1_HEAD is not the known docstring edit: $NUMSTAT"
log "code identity: chess_engine diff vs $S1_HEAD = $NUMSTAT (selfplay_gen.py docstring only: +9 lines, read by the agent 2026-10-05)"
SHA=$(shasum -a 256 "$MODEL" | cut -c1-16)
[ "$SHA" = "$MODEL_SHA" ] || fail_preflight "model sha256 $SHA != $MODEL_SHA"
$PY "$HERE/pgroup.py" leftovers || fail_preflight "leftover processes"
JUP=$(pgrep -fl 'envs/chess/.*(ipykernel|jupyter)' || true)  # a kernel of this project (env chess)
[ -z "$JUP" ] || fail_preflight "Jupyter kernel of this project running: $JUP"
log "other Jupyter processes (other projects; informational): $(pgrep -f 'ipykernel|jupyter' | wc -l | tr -d ' ')"
if ! pmset -g batt | grep -q "AC Power"; then
  [ "$DRY" = 1 ] && log "DRY: not on AC power (allowed)" || fail_preflight "not on AC power: $(pmset -g batt | head -1)"
fi
for f in "$RES"/6d_sweep_P8_B32.* "$RES"/6d_sweep_P8_B64_r2.* "$RES"/6d_prof_load_* "$RES"/profile_load* \
         "$RES/overnight_$NIGHT.log"; do  # tonight's names must be fresh: no overwrite, no stale evidence
  [ -e "$f" ] && fail_preflight "evidence name already in RES: $f"
done
[ $((ITEM_END - $(date +%s))) -ge "$MIN_LEAD_S" ] || fail_preflight "ITEM_END - now < $MIN_LEAD_S s; the user decides"
log "HEAD $HEAD0; model sha $SHA; top processes:"; ps -Ao pid,%cpu,comm -r | head -8
PREFLIGHT_OK=1
log "pre-flight passed"

# ---- per item ----
check_source() {  # §3 source identity: HEAD unchanged, no tracked edit, untracked only under $RES
  [ "$(git rev-parse HEAD)" = "$HEAD0" ] || { STOP="HEAD moved: $(git rev-parse HEAD)"; return 1; }
  [ "$(snapshot)" = "$SNAP0" ] || { STOP="source identity: tree changed outside $RES_REL: $(git status --short | grep -v "^?? $RES_REL/" | head -5)"; return 1; }
}
fits() { [ $(( $(date +%s) + COOL_S + $1 + TEARDOWN_S )) -le "$ITEM_END" ]; }
summarize_all() {
  names=
  for m in "$RES"/6d_*.meta.json; do
    [ -e "$m" ] || continue
    n=$(basename "$m" .meta.json); n=${n#6d_}
    [ -e "$RES/6d_$n.samples.jsonl" ] && names="$names $n"
  done
  [ -n "$names" ] && $PY "$HERE/summarize_6d.py" "$RES" $names
}
validate_meta() {  # the item's meta.json: same git_head and model as the pre-flight, no skipped job
  $PY -c "import json,sys; m=json.load(open(sys.argv[1])); print('  peak_rss_mb', m.get('peak_rss_mb'), 'git_head', m['git_head'][:7], 'model', m['model_sha256'][:16]); assert m['git_head']==sys.argv[2], 'git_head differs'; assert m['model_sha256'].startswith(sys.argv[3]), 'model differs'; assert m['jobs_skipped']==0, 'jobs skipped'" \
    "$RES/6d_$1.meta.json" "$HEAD0" "$MODEL_SHA"
}
quarantine() {  # a failed item is not evidence: its RES files move to $OUT/failed_<name>/
  status "$name FAILED ($1): queue stops"
  mkdir -p "$OUT/failed_$name" && for f in "$RES/6d_$name".*; do [ -e "$f" ] && mv "$f" "$OUT/failed_$name/"; done
  for f in "$RES/6d_$name".*; do [ -e "$f" ] && { log "quarantine: cannot move $f; deleting"; rm -f "$f"; }; done
  for f in "$RES/6d_$name".*; do [ -e "$f" ] && log "QUARANTINE FAILED: $f still in RES"; done
  STOP="hard failure: $name: $1"
}
# run_item <name> <rung> <first: 1|0> <est seconds> -- <cmd ...>
# returns 0 ok, 1 killed at ITEM_END (budget stop), 2 hard failure, 3 skipped (budget)
run_item() {
  name=$1; rung=$2; first=$3; e=$4; shift 5
  log "---- $name ($rung): HEAD $(git rev-parse --short HEAD)"; pmset -g therm | sed 's/^/  therm: /'
  check_source || return 2
  $PY "$HERE/pgroup.py" leftovers --wait 30 || { STOP="leftover processes before $name"; return 2; }
  if [ "$first" = 0 ]; then
    fits "$e" || { status "$name SKIPPED (budget): $rung needs $((e / 60)) min + cool-down + teardown"; return 3; }
    log "cool-down $COOL_S s"; sleep "$COOL_S"
    check_source || return 2  # again: an edit during the cool-down
  fi
  status "$name START ($rung, upper est. $((e / 60)) min)"
  $PY "$HERE/pgroup.py" run --deadline "$ITEM_END" --grace 60 -- "$@" & IPID=$!
  wait "$IPID"; RC=$?; IPID=
  case $RC in
    0) check_source || { quarantine "source changed while it ran: $STOP"; return 2; }
       validate_meta "$name" || { quarantine "meta.json check failed"; return 2; }
       status "$name OK ($rung)"
       log "summarize_6d on every meta with samples:"; summarize_all || log "summarize_6d failed (informational)"
       return 0 ;;
    124) status "$name KILLED (budget) at ITEM_END: its files deleted"
         rm -f "$RES/6d_$name".*; rm -rf "$OUT/$name" "$OUT/$name.log"
         for f in "$RES/6d_$name".*; do [ -e "$f" ] && { log "DELETE FAILED: $f"; CODE=1; }; done
         case $name in prof_*) t=${name#prof_}; rm -rf "$OUT/prof_$t" "$OUT/prof_$t".* "$OUT/load_$t" "$OUT/load_$t.log" ;; esac
         summarize_all; STOP="budget: item killed at ITEM_END"; return 1 ;;
    *) quarantine "exit $RC"; return 2 ;;
  esac
}

if [ "$STUB" = 1 ]; then R_ARGS="--games 64 --chunk 8"; else R_ARGS="--games 4096 --chunk 512"; fi
sweep() {  # sweep <name> <B> <first>
  run_item "$1" cell "$3" "$(est 60)" -- sh "$HERE/run_6d.sh" "$NEW" "$MODEL" "$OUT/$1" "$RES" "$1" \
    $R_ARGS --seed 11 --device mps --lockstep on --workers 8 --lockstep-games "$2"
}
profile() {  # profile <B>: full rung, else short rung
  for rung in full short; do
    if [ $rung = full ]; then g=512; e=$(est 92); t=load_b$1; else g=256; e=$(est 60); t=load_b${1}_short; fi
    if [ "$STUB" = 1 ]; then set_env="LOAD_GAMES=56 LOAD_CHUNK=8 SETTLE_S=20"; g=8; else set_env=; fi
    run_item "prof_$t" "$rung" 0 "$e" -- env $set_env sh "$HERE/run_profile_load.sh" "$NEW" "$MODEL" "$OUT" "$RES" "$1" "$t" "$g" "$g"
    r=$?
    [ $r -eq 0 ] && PROFILED="$PROFILED $t"
    [ $r -eq 3 ] && [ $rung = full ] && continue  # full does not fit: try short
    [ $r -eq 3 ] && return 0
    return $r
  done
}

# exit status: 0 = queue finished or budget stop; 1 = hard failure (pre-flight, item, teardown); 143 = signal
after() { [ "$1" -eq 2 ] && CODE=1; [ "$1" -eq 1 ] || [ "$1" -eq 2 ]; }  # true = stop the queue
sweep sweep_P8_B32 32 1; after $? && exit
sweep sweep_P8_B64_r2 64 0; after $? && exit
DEC=$($PY "$HERE/decide_b.py" "$RES") || { echo "$DEC"; STOP="decide_b.py failed"; CODE=1; exit; }
echo "$DEC"
B_WIN=$(echo "$DEC" | tail -1 | sed -n 's/^B_win=\([0-9]*\) B_other=\([0-9]*\) .*/\1/p')
B_OTHER=$(echo "$DEC" | tail -1 | sed -n 's/^B_win=\([0-9]*\) B_other=\([0-9]*\) .*/\2/p')
[ -n "$B_WIN" ] && [ -n "$B_OTHER" ] || { STOP="cannot parse decide_b.py output"; CODE=1; exit; }
log "profile order: B_win $B_WIN, then B_other $B_OTHER"
profile "$B_WIN"; after $? && exit
profile "$B_OTHER"; after $?
exit 0  # CODE (set by after / quarantine) decides the final status in teardown
