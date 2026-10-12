#!/bin/sh
# Overnight speed queue: tasks/todo_overnight_speed.md §6 (gates §5; decisions by overnight_speed_lib.py).
#
# Usage (from the checkout root: branch research/overnight-speed, tree clean, HEAD ==
# origin/research/overnight-speed, PRE an ancestor of TIP, TIP of HEAD):
#   PRE=<sha> TIP=<sha> nohup sh bench/batched_mcts/run_overnight_speed.sh > /dev/null 2> ~/Desktop/overnight_speed_launch.err &
# then, after 2 min: the PID is alive and $OUT/overnight.log says 'pre-flight passed'; an error
# before the log opens (bad env, OUT exists) is in overnight_speed_launch.err.
# Dry run (§6, from a scratch clone): STUB=1 DRY=1 COOL_S=5 PRE=.. TIP=.. OUT=.. RES=.. sh bench/batched_mcts/run_overnight_speed.sh
# Self-test (quoting: quarantine and lib with spaces in the paths): sh bench/batched_mcts/run_overnight_speed.sh --self-test <dir>
#
# Snapshots (git archive, each with .source_rev): $OUT/src_pre (PRE), $OUT/src_tip (TIP) and
# $OUT/src_tools (HEAD: these tools; PRE and TIP may predate them). Every engine run has cwd and
# PYTHONPATH = its snapshot; every tool (run_6d.sh, run_arena.sh, sampler.py, pgroup.py,
# micro_*.py, overnight_speed_lib.py) runs from src_tools. After the pre-flight nothing reads the
# checkout but this script (sh reads it as it goes): do not edit the checkout while it runs.
#
# Items (ITEMS, default 'sp vl py ar', a subset in that order; micro always runs first):
#   micro  micro_mps.py on PRE (item 1 G2: eager / on / on_cl, B 16 and B 64, 8 processes)
#          -> F_sp, F_ar (lib freeze); micro_bundle.py on PRE and on TIP (bundle G2)
#   sp     PRE, the slots of `lib sp-slots`: E0 F0 E2 F2 F2 E2 F0 E0; F_sp failed G2 -> E0 E2 E2 E0;
#          NO_PIPELINE=1 (item 2 out) -> E0 F0 F0 E0; both -> skipped. Then PROD = `lib prod`
#          (--mps-freeze F_sp if D1 passed else off; --pipeline on if D3 passed else off).
#   vl     PRE under PROD: K1 V4 V46 V46 V4 K1 (--vl-k 1 / --vl-k 4 --vl-frac 1.0 / --vl-k 4 --vl-frac 0.6)
#   py     under PROD: PRE TIP TIP PRE. It runs whatever bundle G2 says, but decide's D4 is
#          NOT PASSED whenever a bundle G2 (C9 / C7b / C8) did not pass (the py ratio is reported)
#   ar     PRE: blocks 1-6 of (cpu, cand) in the manifest's pre-drawn order; then the spare blocks
#          7, 8 (orders pre-drawn), in order, while fewer than 6 blocks are clean: a spare counts
#          only if it is clean, so a dirty spare 7 is followed by spare 8
# Cells (run_6d.sh): 8 workers, --games 4096 --chunk 512 --seed 11 --device mps --lockstep on
#   --lockstep-games 64, tree reuse on (the default); one rerun (<slot>r) per unclean cell, at the
#   end of its item. Names <item>_<slot>[r]_$TAG, e.g. sp_E0_1_$TAG (overnight_speed_lib's).
# Arenas (run_arena.sh): gen_03 vs gen_00, mcts, --games 500 --seed 0; cpu arm --device cpu
#   --workers 8 --lockstep off --cpu-freeze on; cand arm --device mps --workers 8 --lockstep on
#   --lockstep-games 64 --mps-freeze <F_ar, or off if F_ar failed G2>. Names ar_b<k>_<cpu|cand>_$TAG.
# Every run: pgroup.py run with a hang watchdog (micro 30, cell 70, arena 60 min; exit 124 = hung,
# a failure). After each run: lib validate-* (source revision, model, every game, flags). A failed
# run or check quarantines its RES files to $OUT/failed_<name>/ and stops the queue; with STUB=1
# the queue goes on with the next run, so a dry run shows every item. A run cut off by a signal
# or a stop is quarantined the same way in the teardown, before decide. The teardown runs
# `lib decide` (also after a stop; an unreadable file -> that gate INCONCLUSIVE, decisions always
# written) -> $RES/decisions_$TAG.json and copies the log to
# $RES/overnight_speed_$TAG.log. Exit 0 = every run passed and decide wrote; 1 = any failure;
# 143 = signal.
#
# Env: PRE, TIP (required; PRE = the commit before the bundle, TIP = C8); TAG (default today,
#   YYYYmmdd); OUT (default ~/Desktop/overnight_speed_$TAG.noindex; must not exist); RES (default
#   bench/batched_mcts/results/overnight_speed); ITEMS; NO_PIPELINE (0; 1 = item 2 out); AR_SEED
#   (0: the arena order draw); PY (this script's python, default /opt/anaconda3/envs/chess/bin/python;
#   CI has no conda; run_6d.sh and run_arena.sh keep their own); a CPU arena arm right after an MPS
#   run waits max(COOL_S, 90 s);
#   dry runs only: STUB=1 (needs DRY=1; cells --games 64 --chunk 8, 16-game arenas, micro_mps
#   --seconds 1 --repeats 1, micro_bundle --quick), COOL_S (120), DRY=1 (dirty tree, another
#   branch, HEAD != origin, no fetch, battery, Jupyter, vl without --vl-k: warnings; leftovers
#   neither checked nor killed, since other sessions may run).
set -u
NEW=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-/opt/anaconda3/envs/chess/bin/python}
EI=$HOME/Desktop/ChessAI_nonzero_main/runs/default/expert_iter
MODEL_A=$EI/gen_03/model.pth; MODEL_A_SHA=1ab412b3cbaed2ed
MODEL_B=$EI/gen_00/model.pth; MODEL_B_SHA=8ab599c0fc96071c
POS_REL=bench/batched_mcts/results/mcts_speed/arena_s2rec_B64_20261006.results.json  # micro_bundle positions
LEFT_RE='chess_engine\.selfplay_gen|multiprocessing\.|match\.py|micro_mps\.py|micro_bundle\.py'
MIN_FREE_GB=20
BRANCH_WANT=research/overnight-speed

log() { echo "[$(date '+%F %T')] $*"; }
lib() { "$PY" "$T/overnight_speed_lib.py" "$@"; }  # T: the tools snapshot (set in the pre-flight)
quarantine() {  # quarantine <name> <dir>: move the run's RES files (6d_<name>.*, arena_<name>.*, <name>.*) to dir
  mkdir -p "$2" || log "quarantine: cannot make $2"
  for q_f in "$RES/6d_$1".* "$RES/arena_$1".* "$RES/$1".*; do
    [ -e "$q_f" ] || continue  # an unmatched glob stays literal
    mv "$q_f" "$2/" 2>/dev/null || { log "quarantine: cannot move $q_f; deleting"; rm -f "$q_f"; }
    [ -e "$q_f" ] && log "QUARANTINE FAILED: $q_f still in RES"
  done
}
if [ "${1:-}" = --self-test ]; then  # quarantine and lib with spaces in RES, the target and T
  [ -n "${2:-}" ] || { echo "usage: $0 --self-test <dir>" >&2; exit 2; }
  st=$2/"self test"; RES=$st/"r e s"; T=$st/"tools dir"; n=sp_E0_1_T
  mkdir -p "$RES" && ln -s "$(cd "$(dirname "$0")" && pwd)" "$T" || exit 1
  for f in "6d_$n.meta.json" "6d_$n.samples.jsonl" "arena_$n.log" "$n.json" "6d_sp_E0_1r_T.meta.json"; do
    echo x > "$RES/$f" || exit 1
  done
  quarantine "$n" "$st/failed $n" > /dev/null
  q_n=0; for f in "$st/failed $n"/*; do [ -e "$f" ] && q_n=$((q_n + 1)); done
  [ "$q_n" = 4 ] && [ -e "$RES/6d_sp_E0_1r_T.meta.json" ] && [ ! -e "$RES/6d_$n.meta.json" ] \
    || { echo "run_overnight_speed self-test: quarantine moved $q_n of 4 files" >&2; exit 1; }
  lib manifest "$RES/manifest_T.json" 0 items=ar > /dev/null && o=$(lib orders "$RES/manifest_T.json") \
    && set -- $o && [ $# = 8 ] || { echo "run_overnight_speed self-test: lib failed with spaces" >&2; exit 1; }
  echo "run_overnight_speed self-test: quarantine (4 files moved, the rerun's kept) and lib with spaces in RES, the target and the tools path"
  exit 0
fi
[ -n "${PRE:-}" ] && [ -n "${TIP:-}" ] || { sed -n 4,9p "$0" >&2; exit 2; }
TAG=${TAG:-$(date +%Y%m%d)}
OUT=${OUT:-$HOME/Desktop/overnight_speed_$TAG.noindex}
RES=${RES:-$NEW/bench/batched_mcts/results/overnight_speed}
ITEMS=${ITEMS:-sp vl py ar}
STUB=${STUB:-0}; DRY=${DRY:-0}; COOL_S=${COOL_S:-120}; NO_PIPELINE=${NO_PIPELINE:-0}; AR_SEED=${AR_SEED:-0}
for v in "STUB=$STUB" "DRY=$DRY" "NO_PIPELINE=$NO_PIPELINE"; do
  case ${v#*=} in 0|1) ;; *) echo "${v%%=*} must be 0 or 1" >&2; exit 2 ;; esac
done
[ "$STUB" = 1 ] && [ "$DRY" = 0 ] && { echo "STUB=1 needs DRY=1 (stub sizes are a dry run, never evidence)" >&2; exit 2; }
LAST=0
for it in $ITEMS; do  # a subset of 'sp vl py ar', in that order, each once
  case $it in sp) i=1 ;; vl) i=2 ;; py) i=3 ;; ar) i=4 ;; *) echo "unknown item $it" >&2; exit 2 ;; esac
  [ $i -gt $LAST ] || { echo "ITEMS must be a subset of 'sp vl py ar' in that order: '$ITEMS'" >&2; exit 2; }
  LAST=$i
done
has() { case " $ITEMS " in *" $1 "*) return 0 ;; esac; return 1; }
if [ "$STUB" = 1 ]; then
  GAMES=16; CELL="--games 64 --chunk 8"; MICRO_MPS="--seconds 1 --repeats 1"; MICRO_BUNDLE=--quick
else
  GAMES=500; CELL="--games 4096 --chunk 512"; MICRO_MPS=; MICRO_BUNDLE=
fi
CELL="$CELL --seed 11 --device mps --lockstep on --lockstep-games 64 --workers 8"
ARENA="--model-a $MODEL_A --model-b $MODEL_B --engine mcts --games $GAMES --seed 0"
CPU_ARM="--device cpu --workers 8 --lockstep off --cpu-freeze on"
WD_MICRO=30; WD_CELL=70; WD_ARENA=60  # hang watchdogs, minutes
# The GPU reading lingers after an MPS run (dry runs 2026-10-12: 31-46% at a CPU arm's start;
# other sessions' MPS jobs added to it). The lib's CPU-arm GPU rule skips a run's first 60 s and
# needs 3 hot samples in a row (overnight_speed_lib.arm_verdict); on top, a CPU arena arm right
# after an MPS run (RUN_MPS / PREV_MPS) waits max(COOL_S, CPU_AFTER_MPS_S).
CPU_AFTER_MPS_S=90; MIN_GAP_S=0; RUN_MPS=0; PREV_MPS=0
VL_SLOTS="K1_1 V4_1 V46_1 V46_2 V4_2 K1_2"; PY_SLOTS="PRE_1 TIP_1 TIP_2 PRE_2"  # = lib slots(VL_ARMS / PY_ARMS)
if [ "$DRY" = 1 ]; then PG_RE='(?!)'; else PG_RE=$LEFT_RE; fi  # pgroup's post-run check: DRY never matches
T0=$(date +%s)
PREFLIGHT_OK=0; IPID=; STOP=; STATUS=; CODE=0; FIRST=1; RUNNING=0; LOG=$OUT/overnight.log
F_SP=none; F_AR=none; NET=off; PIPE=off

exec 3>&2
status() { STATUS="$STATUS
  $*"; log "ITEM $*"; }
bad() { [ "$CODE" -eq 0 ] && CODE=1; }
fail_preflight() { STOP="pre-flight failed"; CODE=1; log "PRE-FLIGHT FAIL: $*"; echo "run_overnight_speed: PRE-FLIGHT FAIL: $*" >&3; exit 1; }
warn_or_fail() { if [ "$DRY" = 1 ]; then log "DRY: $* (allowed)"; else fail_preflight "$*"; fi; }

# ---- teardown (always) ----
teardown() {
  rc=$?; [ "$CODE" -eq 0 ] && [ "$rc" -ne 0 ] && CODE=$rc
  trap '' INT TERM HUP
  log "teardown: start (${STOP:-queue finished})"
  if [ -n "$IPID" ] && kill -0 "$IPID" 2>/dev/null; then
    log "teardown: stopping the running run (supervisor $IPID)"; kill -TERM "$IPID"; wait "$IPID"
  fi
  if [ $PREFLIGHT_OK -eq 1 ]; then
    if [ $RUNNING -eq 1 ]; then  # cut off: its RES files may be partial; keep them out of decide
      status "$r_name CUT OFF (quarantined to $OUT/failed_$r_name)"; bad
      quarantine "$r_name" "$OUT/failed_$r_name"
    fi
    if [ "$DRY" = 0 ]; then
      if [ $RUNNING -eq 1 ]; then  # a run was cut off: its stragglers are ours
        $PY "$T/pgroup.py" leftovers --kill --pattern "$LEFT_RE" || log "teardown: leftover kill failed"
      fi
      $PY "$T/pgroup.py" leftovers --pattern "$LEFT_RE" || { log "teardown: LEFTOVERS REMAIN"; bad; }
    fi
    if lib decide "$RES" "$TAG"; then
      $PY -c "import json, sys; [print('  ' + g['line']) for g in json.load(open(sys.argv[1]))['gates']]" \
        "$RES/decisions_$TAG.json" || bad
    else
      log "teardown: DECIDE FAILED"; bad
    fi
  fi
  log "summary:$STATUS"
  log "DONE: ${STOP:-queue finished}; exit $CODE; wall $(( ($(date +%s) - T0) / 60 )) min; $(date '+%F %T')"
  if [ $PREFLIGHT_OK -eq 1 ]; then
    cp "$LOG" "$RES/overnight_speed_$TAG.log" || { bad; log "teardown: LOG COPY FAILED; exit is now $CODE"; }
  fi
  exit $CODE
}
trap teardown EXIT
trap 'STOP="driver got a signal"; CODE=143; exit' INT TERM HUP

# ---- pre-flight ----
[ ! -e "$OUT" ] || { STOP="pre-flight failed"; CODE=1; echo "run_overnight_speed: PRE-FLIGHT FAIL: $OUT exists" >&3; exit 1; }
mkdir -p "$OUT" "$RES" || { CODE=1; exit; }
OUT=$(cd "$OUT" && pwd); RES=$(cd "$RES" && pwd); LOG=$OUT/overnight.log
exec >> "$LOG" 2>&1 || { CODE=1; exit; }
caffeinate -i -w $$ &
cd "$NEW" || fail_preflight "no checkout $NEW"
log "launch: PRE $PRE TIP $TIP; ITEMS '$ITEMS'; TAG $TAG; STUB=$STUB DRY=$DRY COOL_S=$COOL_S NO_PIPELINE=$NO_PIPELINE AR_SEED=$AR_SEED"
log "OUT $OUT; RES $RES"
case "$RES" in "$NEW"/*) RES_REL=${RES#"$NEW"/} ;; *) RES_REL= ;; esac
snapshot() {  # tracked edits and untracked files outside RES, and the diff's hash
  git status --porcelain --untracked-files=all | if [ -n "$RES_REL" ]; then grep -v "^?? $RES_REL/"; else cat; fi
  git diff HEAD | shasum
}
[ -z "$(git status --porcelain --untracked-files=all)" ] || warn_or_fail "tree not clean: $(git status --short | head -5)"
BRANCH=$(git rev-parse --abbrev-ref HEAD)
[ "$BRANCH" = "$BRANCH_WANT" ] || warn_or_fail "branch $BRANCH != $BRANCH_WANT"
if perl -e 'alarm 60; exec @ARGV' git fetch -q origin "$BRANCH_WANT" 2>/dev/null; then
  [ "$(git rev-parse HEAD)" = "$(git rev-parse "origin/$BRANCH_WANT" 2>/dev/null)" ] \
    || warn_or_fail "HEAD $(git rev-parse --short HEAD) != origin/$BRANCH_WANT $(git rev-parse --short "origin/$BRANCH_WANT" 2>/dev/null)"
else
  warn_or_fail "git fetch origin $BRANCH_WANT failed or took > 60 s"
fi
HEAD0=$(git rev-parse HEAD); H=$(git rev-parse --short HEAD)
PRE_C=$(git rev-parse --verify -q "$PRE^{commit}") || fail_preflight "PRE $PRE is not a commit"
TIP_C=$(git rev-parse --verify -q "$TIP^{commit}") || fail_preflight "TIP $TIP is not a commit"
git merge-base --is-ancestor "$PRE_C" "$TIP_C" || fail_preflight "PRE $PRE is not an ancestor of TIP $TIP"
git merge-base --is-ancestor "$TIP_C" HEAD || fail_preflight "TIP $TIP is not an ancestor of HEAD $H"
SNAP0=$(snapshot)
for m in "$MODEL_A:$MODEL_A_SHA" "$MODEL_B:$MODEL_B_SHA"; do
  sha=$(shasum -a 256 "${m%%:*}" | cut -c1-16)
  [ "$sha" = "${m##*:}" ] || fail_preflight "model ${m%%:*} sha256 $sha != ${m##*:}"
done
JUP=$(pgrep -fl 'envs/chess/.*(ipykernel|jupyter)' || true)
[ -z "$JUP" ] || warn_or_fail "Jupyter kernel of this project running: $JUP"
pmset -g batt | grep -q "AC Power" || warn_or_fail "not on AC power: $(pmset -g batt | head -1)"
FREE_GB=$(( $(df -k "$OUT" | tail -1 | awk '{print $4}') / 1048576 ))
[ "$FREE_GB" -ge $MIN_FREE_GB ] || fail_preflight "free disk at $OUT: $FREE_GB GB < $MIN_FREE_GB GB"
for f in "$RES"/*_"$TAG"[._]*; do  # tonight's names must be fresh (cells, reruns, arenas, micro, manifest, decisions, log)
  [ -e "$f" ] && fail_preflight "evidence name already in RES: $f"
done
PRE_SNAP=$OUT/src_pre; TIP_SNAP=$OUT/src_tip; TOOLS=$OUT/src_tools; T=$TOOLS/bench/batched_mcts
for s in "$PRE_SNAP:$PRE_C" "$TIP_SNAP:$TIP_C" "$TOOLS:$HEAD0"; do
  d=${s%%:*}; c=${s##*:}
  mkdir -p "$d" && git archive "$c" | tar -x -C "$d" && git rev-parse --short "$c" > "$d/.source_rev" \
    || fail_preflight "snapshot $d of $c failed"
done
PRE_REV=$(cat "$PRE_SNAP/.source_rev"); TIP_REV=$(cat "$TIP_SNAP/.source_rev")
POS_JSON=$TOOLS/$POS_REL
[ -s "$POS_JSON" ] || fail_preflight "no micro_bundle positions file $POS_REL in HEAD"
if has vl && ! grep -q -- "--vl-k" "$PRE_SNAP/chess_engine/selfplay_gen.py"; then
  warn_or_fail "vl in ITEMS but PRE's selfplay_gen.py has no --vl-k (C4)"
fi
for t in overnight_speed_lib.py summarize_arena.py compare_parts.py pgroup.py micro_mps.py micro_bundle.py; do
  (cd "$TOOLS" && PYTHONPATH=. $PY "bench/batched_mcts/$t" --test > "$OUT/test_$t.log" 2>&1) \
    || fail_preflight "$t --test failed (see $OUT/test_$t.log)"
done
sh "$T/run_overnight_speed.sh" --self-test "$OUT" > "$OUT/test_run_overnight_speed.sh.log" 2>&1 \
  || fail_preflight "run_overnight_speed.sh --self-test failed (see $OUT/test_run_overnight_speed.sh.log)"
if [ "$DRY" = 1 ]; then
  log "DRY: leftover processes not checked (other sessions may run): $($PY "$T/pgroup.py" leftovers --pattern "$LEFT_RE|pytest" 2>&1 | tail -3 | tr '\n' ' ')"
else
  $PY "$T/pgroup.py" leftovers --pattern "$LEFT_RE|pytest" || fail_preflight "leftover processes"
fi
MAN=$RES/manifest_$TAG.json
lib manifest "$MAN" "$AR_SEED" "pre=$PRE_REV" "tip=$TIP_REV" "head=$H" "items=$ITEMS" \
  "no_pipeline=$NO_PIPELINE" "arena_games=$GAMES" "stub=$STUB" "dry=$DRY" || fail_preflight "manifest failed"
log "HEAD $H; PRE $PRE_REV; TIP $TIP_REV; models $MODEL_A_SHA / $MODEL_B_SHA; free disk $FREE_GB GB; top processes:"
ps -Ao pid,%cpu,comm -r | head -8
PREFLIGHT_OK=1
log "pre-flight passed"

# ---- runs ----
check_source() {  # HEAD unchanged, no tracked edit, untracked only under RES
  [ "$(git rev-parse HEAD)" = "$HEAD0" ] || { STOP="HEAD moved: $(git rev-parse HEAD)"; return 1; }
  [ "$(snapshot)" = "$SNAP0" ] || { STOP="source identity: the checkout changed: $(git status --short | head -5)"; return 1; }
}
failed() {  # failed <name> <why>: quarantine its evidence; stop the queue unless STUB
  status "$1 FAILED ($2)"; bad
  quarantine "$1" "$OUT/failed_$1"
  if [ "$STUB" = 0 ]; then STOP="hard failure: $1: $2"; exit 1; fi
}
run_one() {  # run_one <name> <watchdog min> -- <cmd ...>: 0 ran and exited 0; 1 failed (quarantined)
  r_name=$1; r_wd=$2; shift 3
  log "---- $r_name"; pmset -g therm | grep -v '^$' | sed 's/^/  therm: /'
  check_source || exit 1
  if [ "$DRY" = 0 ]; then
    $PY "$T/pgroup.py" leftovers --wait 30 --pattern "$LEFT_RE" || { STOP="leftover processes before $r_name"; CODE=1; exit 1; }
  fi
  r_cool=$COOL_S; [ "$r_cool" -lt "$MIN_GAP_S" ] && r_cool=$MIN_GAP_S
  if [ $FIRST = 0 ]; then log "cool-down $r_cool s"; sleep "$r_cool"; fi
  FIRST=0
  status "$r_name START (watchdog $r_wd min)"
  RUNNING=1
  $PY "$T/pgroup.py" run --deadline $(( $(date +%s) + r_wd * 60 )) --grace 60 --pattern "$PG_RE" -- "$@" & IPID=$!
  wait "$IPID"; r_rc=$?; IPID=; RUNNING=0; PREV_MPS=$RUN_MPS
  check_source || { failed "$r_name" "the checkout changed while it ran"; exit 1; }
  case $r_rc in
    0) return 0 ;;
    124) failed "$r_name" "exit 124: hung past the $r_wd-min watchdog"; return 1 ;;
    *) failed "$r_name" "exit $r_rc"; return 1 ;;
  esac
}
in_snap() { echo 'cd "$1" && shift && PYTHONPATH=. exec "$@"'; }  # sh -c "$(in_snap)" sh <snapshot> <cmd ...>
cell() {  # cell <item> <slot> <snapshot> <rerun 0|1> <arm flags ...>
  c_item=$1; c_slot=$2; c_snap=$3; c_r=; [ "$4" = 1 ] && c_r=r; shift 4
  c_name=${c_item}_${c_slot}${c_r}_$TAG
  RUN_MPS=1; run_one "$c_name" $WD_CELL -- sh "$T/run_6d.sh" "$c_snap" "$MODEL_A" "$OUT/$c_name" "$RES" "$c_name" $CELL "$@" || return 1
  lib validate-cell "$RES" "$c_name" "$(cat "$c_snap/.source_rev")" "$MODEL_A_SHA" -- $CELL "$@" \
    || { failed "$c_name" "evidence check"; return 1; }
  $PY "$T/summarize_6d.py" "$RES" "$c_name" || log "summarize_6d failed (informational)"  # header + one row
  status "$c_name OK"
}
block() {  # block <item> <flags fn> <snapshot fn> <slot ...>: each slot, then one rerun per unclean cell
  b_item=$1; b_ff=$2; b_sf=$3; shift 3
  for b_slot in "$@"; do
    b_arm=${b_slot%_*}; cell "$b_item" "$b_slot" "$($b_sf "$b_arm")" 0 $($b_ff "$b_arm")
  done
  for b_slot in "$@"; do
    b_arm=${b_slot%_*}; b_n=${b_item}_${b_slot}_$TAG
    [ -e "$RES/6d_$b_n.meta.json" ] || continue  # failed and quarantined: nothing to rerun
    lib clean 6d "$RES" "$b_n" && continue
    log "$b_n not clean: one rerun"
    cell "$b_item" "$b_slot" "$($b_sf "$b_arm")" 1 $($b_ff "$b_arm")
  done
}
sp_flags() {
  case $1 in
    E0) echo "--mps-freeze off --pipeline off" ;; F0) echo "--mps-freeze $F_SP --pipeline off" ;;
    E2) echo "--mps-freeze off --pipeline on" ;; F2) echo "--mps-freeze $F_SP --pipeline on" ;;
  esac
}
vl_flags() {
  case $1 in
    K1) echo "--mps-freeze $NET --pipeline $PIPE --vl-k 1" ;;
    V4) echo "--mps-freeze $NET --pipeline $PIPE --vl-k 4 --vl-frac 1.0" ;;
    V46) echo "--mps-freeze $NET --pipeline $PIPE --vl-k 4 --vl-frac 0.6" ;;
  esac
}
prod_flags() { echo "--mps-freeze $NET --pipeline $PIPE"; }
pre_snap() { echo "$PRE_SNAP"; }
py_snap() { case $1 in PRE) echo "$PRE_SNAP" ;; TIP) echo "$TIP_SNAP" ;; esac; }
micro() {  # micro <name> <kind> <snapshot> <tool args ...>: one micro tool in a snapshot + validation
  m_name=$1; m_kind=$2; m_snap=$3; shift 3
  RUN_MPS=0; [ "$m_kind" = micro_mps ] && RUN_MPS=1
  run_one "$m_name" $WD_MICRO -- sh -c "$(in_snap)" sh "$m_snap" $PY "$@" || return 1
  lib validate-micro "$RES/$m_name.json" "$m_kind" "$(cat "$m_snap/.source_rev")" "$MODEL_A_SHA" \
    || { failed "$m_name" "evidence check"; return 1; }
  status "$m_name OK"
}
arena_arm() {  # arena_arm <block> <cpu|cand>
  a_name=ar_b$1_$2_$TAG
  MIN_GAP_S=0; RUN_MPS=1
  if [ "$2" = cpu ]; then a_flags=$CPU_ARM; RUN_MPS=0; [ "$PREV_MPS" = 1 ] && MIN_GAP_S=$CPU_AFTER_MPS_S
  else a_flags="--device mps --workers 8 --lockstep on --lockstep-games 64 --mps-freeze $CAND_FREEZE"; fi
  run_one "$a_name" $WD_ARENA -- sh "$T/run_arena.sh" "$PRE_SNAP" "$RES" "$a_name" $ARENA $a_flags
  a_rc=$?; MIN_GAP_S=0; [ $a_rc = 0 ] || return 1
  lib validate-arena "$RES" "$a_name" "$GAMES" "$PRE_REV" "$MODEL_A_SHA" "$MODEL_B_SHA" -- $ARENA $a_flags \
    || { failed "$a_name" "evidence check"; return 1; }
  status "$a_name OK"
}
block_clean() {  # block_clean <k>: both arms have evidence and are clean
  for bc_a in cpu cand; do
    [ -e "$RES/arena_ar_b$1_${bc_a}_$TAG.summary.json" ] || return 1
    lib clean arena "$RES" "ar_b$1_${bc_a}_$TAG" || return 1
  done
}

item_micro() {
  status "item micro"
  micro "micro_mps_$TAG" micro_mps "$PRE_SNAP" "$T/micro_mps.py" "$MODEL_A" "$RES/micro_mps_$TAG.json" $MICRO_MPS
  micro "micro_bundle_pre_$TAG" micro_bundle "$PRE_SNAP" "$T/micro_bundle.py" "$MODEL_A" "$POS_JSON" "$RES/micro_bundle_pre_$TAG.json" $MICRO_BUNDLE
  micro "micro_bundle_tip_$TAG" micro_bundle "$TIP_SNAP" "$T/micro_bundle.py" "$MODEL_A" "$POS_JSON" "$RES/micro_bundle_tip_$TAG.json" $MICRO_BUNDLE
  FZ=$(lib freeze "$RES/micro_mps_$TAG.json") || { log "lib freeze failed: F_sp and F_ar none"; FZ="none none"; }
  set -- $FZ; F_SP=$1; F_AR=$2
  log "item 1 G2: F_sp $F_SP, F_ar $F_AR"
}
item_sp() {
  status "item sp"
  sp_slots=$(lib sp-slots "$F_SP" "$NO_PIPELINE") || { log "lib sp-slots failed: sp not run"; bad; return; }
  [ -n "$sp_slots" ] || { status "sp SKIPPED: F_sp failed G2 and item 2 is out"; return; }
  log "sp slots: $sp_slots (F_sp $F_SP, NO_PIPELINE $NO_PIPELINE)"
  block sp sp_flags pre_snap $sp_slots
}
set_prod() {
  P=$(lib prod "$RES" "$TAG") || { log "lib prod failed: PROD falls back to E0"; P="off off"; bad; }
  set -- $P; NET=$1; PIPE=$2
  log "PROD: --mps-freeze $NET --pipeline $PIPE"
}
item_vl() { status "item vl"; block vl vl_flags pre_snap $VL_SLOTS; }
item_py() { status "item py"; block py prod_flags py_snap $PY_SLOTS; }
item_ar() {
  status "item ar"
  CAND_FREEZE=$F_AR; [ "$CAND_FREEZE" = none ] && CAND_FREEZE=off
  orders=$(lib orders "$MAN") || { log "lib orders failed: ar not run"; bad; return; }
  log "ar orders (blocks 1-6, spares 7-8): $orders; cand --mps-freeze $CAND_FREEZE"
  k=0; need=0  # need: clean blocks short of 6; only a clean spare reduces it
  for o in $orders; do
    k=$((k + 1))
    if [ $k -gt 6 ]; then [ $need -gt 0 ] || break; log "spare block $k ($need clean block(s) short)"; fi
    for a in $(echo "$o" | tr , ' '); do arena_arm "$k" "$a"; done
    if block_clean "$k"; then
      [ $k -gt 6 ] && need=$((need - 1))
    else
      [ $k -le 6 ] && need=$((need + 1)); log "block $k not clean or incomplete"
    fi
  done
}

item_micro
has sp || set_prod  # D1 / D3 skipped: PROD = E0
for it in $ITEMS; do
  "item_$it"
  if [ "$it" = sp ]; then set_prod; fi
done
exit 0  # CODE (set by failed / bad) decides the exit status in teardown
