#!/usr/bin/env bash
# The scaling benchmarks, one system at a time, on one cluster per system
# (scripts/akd-cluster.sh: up and deploy once, then for each run start, run,
# watch, collect; down at the end):
#
#   1. Size: 8 shards at 2^24, 2^25 and 2^26 labels (fill 1,30,60,90%).
#      Each shard has 4x as many slots as labels (2^21..2^23 labels per
#      shard in 2^23..2^25 slots).
#   2. Scale-out: 2^23 labels per shard (2^25 slots) with 4 and then 2
#      shards, one fill level (30%), throughput-focused (no audit epochs,
#      history depth 1). The 8-shard point is run 1 at 2^26, 30% fill.
#      Shard VMs the run does not use are stopped.
#
# Usage: scaling-runs.sh [dict ...]   (default: aegon akd irondict)
# Env: SIZES="24 25 26"  SCALE_OUT_SHARDS="4 2"  STAMP=<now>  DRY_RUN=1
#   (DRY_RUN prints the cluster commands instead of running them)
# On any failure: collect what exists, tear down, exit 1.
set -uo pipefail
cd ~/aegon || exit 1
S=scripts/akd-cluster.sh
STAMP=${STAMP:-$(date +%Y%m%d-%H%M)}
SIZES=${SIZES:-"24 25 26"}
SCALE_OUT_SHARDS=${SCALE_OUT_SHARDS:-"4 2"}
DRY_RUN=${DRY_RUN:-}
export PROJECT=${PROJECT:-aegon-507615}
export ZONE=${ZONE:-us-central1-a}
export CLIENT_ZONE=${CLIENT_ZONE:-us-east1-b}
export N_LOAD=${N_LOAD:-4}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
cluster() {
  if [[ -n "$DRY_RUN" ]]; then echo "  + N_SHARDS=$N_SHARDS SHARD_LOG_CAPACITY=${SHARD_LOG_CAPACITY:-} RUN=${RUN:-} HISTORY_DEPTHS=${HISTORY_DEPTHS:-default} $S $*"; return 0; fi
  "$S" "$@"
}

fail() {
  log "FAILED ($DICT ${RUN:-}): $*"
  cluster collect || true
  cluster down || true
  exit 1
}

# Stops (or, with "start", starts) shard VMs $2.. of the 8.
shard_vms() {
  local action=$1; shift
  local vms=()
  for i in "$@"; do vms+=("kd-shard-$i"); done
  [[ ${#vms[@]} -gt 0 ]] || return 0
  if [[ -n "$DRY_RUN" ]]; then echo "  + gcloud compute instances $action ${vms[*]}"; return 0; fi
  gcloud compute instances "$action" "${vms[@]}" --project="$PROJECT" --zone="$ZONE" --quiet >/dev/null
}

# Waits until the bench on the client VM ends; fails after 90 min without
# new log output.
watch_run() {
  [[ -z "$DRY_RUN" ]] || return 0
  local last_lines=-1 last_change ssh_fail=0 out lines
  last_change=$(date +%s)
  while sleep 300; do
    out=$($S progress 2>&1) || { ssh_fail=$((ssh_fail + 1)); [[ $ssh_fail -lt 6 ]] && continue; fail "progress unreachable"; }
    ssh_fail=0
    lines=$(gcloud compute ssh kd-client --project="$PROJECT" --zone="$CLIENT_ZONE" --tunnel-through-iap --quiet \
      --command="wc -l < $RUN/bench.log" 2>/dev/null || echo "$last_lines")
    log "$RUN: $(echo "$out" | tr '\n' ' ' | cut -c1-300) [log lines $lines]"
    if [[ "$lines" != "$last_lines" ]]; then last_lines=$lines; last_change=$(date +%s); fi
    if echo "$out" | grep -q '^not running'; then break; fi
    (( $(date +%s) - last_change > 5400 )) && fail "no new log output for 90 min"
  done
}

# One benchmark on the running cluster: fresh servers, run, collect, check.
# Args after the first are passed to kd_bench.
one_run() {
  log "--- $DICT: RUN=$RUN N_SHARDS=$N_SHARDS SHARD_LOG_CAPACITY=$SHARD_LOG_CAPACITY"
  cluster start || fail "start"
  cluster run "$@" || fail "run"
  watch_run
  cluster collect || fail "collect"
  [[ -n "$DRY_RUN" ]] && return 0
  local dest="bench-results/$DICT-sharded/$RUN"
  [[ -s "$dest/result.json" ]] || fail "no result.json (see $dest/bench.log)"
  if grep -E "panicked" "$dest/bench.log"; then fail "panic in bench.log"; fi
  log "--- $DICT: $RUN collected"
}

run_system() {
  export DICT=$1
  export N_SHARDS=8
  # Disk sizes follow the largest shard.
  export SHARD_LOG_CAPACITY=25
  log "=== $DICT: up + deploy (8 shards)"
  cluster up || fail "up"
  cluster deploy || fail "deploy"

  # 1. Size, 8 shards.
  for L in $SIZES; do
    export SHARD_LOG_CAPACITY=$((L - 1))   # 2^(L-3) labels per shard, 4x slots
    export RUN="size-$DICT-8shard-L$L-$STAMP"
    unset HISTORY_DEPTHS
    one_run --true-log-capacity "$L" --fill-percents 1,30,60,90 --publish-batch-size 131072
  done

  # 2. Scale-out: 2^23 labels per shard, fewer shards.
  local prev=8
  for n in $SCALE_OUT_SHARDS; do
    # shellcheck disable=SC2046
    shard_vms stop $(seq "$n" $((prev - 1))) || fail "stop shard VMs"
    prev=$n
    export N_SHARDS=$n SHARD_LOG_CAPACITY=25
    local log_n=0; while (( (1 << log_n) < n )); do log_n=$((log_n + 1)); done
    local L=$((23 + log_n))
    export RUN="scaleout-$DICT-${n}shard-L$L-$STAMP"
    export HISTORY_DEPTHS=1
    one_run --true-log-capacity "$L" --fill-percents 30 --publish-batch-size 131072 --audit-epoch-sizes 0
  done
  unset HISTORY_DEPTHS

  export N_SHARDS=8
  cluster down || fail "down"
  log "=== $DICT done"
}

for d in ${@:-aegon akd irondict}; do run_system "$d"; done
log "ALL DONE"
