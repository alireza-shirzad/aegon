#!/usr/bin/env bash
# A functional check of the whole benchmark pipeline on one machine, no
# cloud: for each system, two kd_shard_servers, a kd_coordinator and the
# kd_bench client on localhost, with tiny shards (2^12 slots) and few
# samples. Aegon runs as in the paper (zero knowledge, a masking server, a
# fast-forward server). Every phase the cluster benchmarks measure runs:
# preload, publish sweep, lookups and monitoring with client verification,
# audits, fast-forward proofs, throughput sweeps, storage growth.
#
# The numbers are meaningless at this size; the check is that every phase
# completes, every proof verifies, and each result.json has what
# bench-results/plots/paper_numbers.py reads. A few minutes in all.
#
# AKD keeps its tree in MySQL: it needs Docker (a MySQL 8.4 container on
# port 3308, removed afterwards) and is skipped without it.
#
# Usage: scripts/local-cluster-check.sh [aegon irondict akd]   (default: all)
# Output: bench-results/local-check/<system>/{result.json,*.log}
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
REPO=$PWD
B=$REPO/target/release
OUT=$REPO/bench-results/local-check
LOG_CAP=12
log() { echo "[$(date '+%H:%M:%S')] $*"; }

PIDS=()
# Stops this system's servers: TERM, then KILL whatever is left.
cleanup() {
  local p
  for p in "${PIDS[@]:-}"; do [[ -n "$p" ]] && kill "$p" 2>/dev/null; done
  sleep 2
  for p in "${PIDS[@]:-}"; do [[ -n "$p" ]] && kill -9 "$p" 2>/dev/null; done
  wait 2>/dev/null
  PIDS=()
  docker rm -f kd-check-mysql >/dev/null 2>&1 || true
}

bg() { local logf=$1; shift; "$@" > "$logf" 2>&1 < /dev/null & PIDS+=($!); }
wait_for() { # file pattern count seconds
  local i
  for ((i = 0; i < $4; i++)); do
    [[ $(grep -c -E "$2" "$1" 2>/dev/null || true) -ge $3 ]] && return 0
    sleep 1
  done
  echo "timed out waiting for '$2' in $1:" >&2; tail -5 "$1" >&2; return 1
}

log "building"
cargo build --release -q -p kd_bench --bins && cargo build --release -q -p aegon --bin aegon_masking_server || exit 1

BENCH_ARGS=(--mode sharded --client-threads 1 --shard-log-capacity $LOG_CAP --n-shards 2
  --coordinator 127.0.0.1:17500 --true-log-capacity $((LOG_CAP + 1)) --fill-percents 10,30
  --publish-batch-size 1024 --publish-batch-sizes 64,256 --publish-samples-per-batch 2
  --samples-per-level 5 --audit-samples 3 --audit-epoch-sizes 100 --growth-epochs 2
  --growth-labels 100 --throughput-concurrencies 1,4 --throughput-window-secs 2
  --throughput-warmup-secs 1 --throughput-kinds value,history)

check_system() {
  local dict=$1 dir="$OUT/$1" extra=() ff=()
  rm -rf "$dir"; mkdir -p "$dir"
  trap cleanup EXIT   # this runs in a subshell per system (below)
  log "$dict: starting 2 shards and a coordinator on localhost"
  case "$dict" in
    aegon)
      export AEGON_SRS_CACHE="$dir/srs" RUST_MIN_STACK=67108864
      AEGON_VRF_SEED=$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n'); export AEGON_VRF_SEED
      # As in the runs: the shards set up first, then the masking server
      # starts and the shards attach it once it answers.
      for i in 0 1; do
        bg "$dir/shard$i.log" "$B/kd_shard_server" --listen 127.0.0.1:$((17000 + i)) --dict aegon \
          --log-capacity $LOG_CAP --ivc false --history-store memory \
          --masking-control 127.0.0.1:$((17200 + i)) --masking-servers http://127.0.0.1:17100 \
          --verifier-key-out "$dir/verifier-key-$i.bin"
      done
      for i in 0 1; do wait_for "$dir/shard$i.log" listening 1 300 || return 1; done
      bg "$dir/masking.log" "$B/aegon_masking_server" --bind 127.0.0.1:17100 --num-vars $LOG_CAP --insecure-test-srs
      wait_for "$dir/masking.log" '^aegon_masking_server on' 1 300 || return 1
      for i in 0 1; do wait_for "$dir/shard$i.log" 'masking server .* attached' 1 300 || return 1; done
      ff=(--fast-forward-server 127.0.0.1:17600)
      local pk; pk=$(grep -o 'slot VRF key [0-9a-f]*' "$dir/shard0.log" | awk '{print $4}')
      extra=(--ivc true --slot-vrf-pk "$pk" --masking-controls http://127.0.0.1:17200,http://127.0.0.1:17201
        --verifier-key "$dir/verifier-key-0.bin")
      ;;
    irondict)
      for i in 0 1; do
        bg "$dir/shard$i.log" "$B/kd_shard_server" --listen 127.0.0.1:$((17000 + i)) --dict irondict \
          --log-capacity $LOG_CAP --seed 1 --verifier-key-out "$dir/verifier-key-$i.bin"
      done
      for i in 0 1; do wait_for "$dir/shard$i.log" listening 1 300 || return 1; done
      extra=(--iron-seed 1 --verifier-key "$dir/verifier-key-0.bin")
      ;;
    akd)
      command -v docker >/dev/null && docker ps >/dev/null 2>&1 \
        || { log "akd: skipped (needs Docker for MySQL)"; return 2; }
      docker rm -f kd-check-mysql >/dev/null 2>&1 || true
      docker run -d --name kd-check-mysql -p 3308:3306 -e MYSQL_ROOT_PASSWORD=example mysql:8.4 \
        --mysql-native-password=ON >/dev/null || return 1
      until docker exec kd-check-mysql mysqladmin -h127.0.0.1 --protocol=tcp -uroot -pexample ping 2>/dev/null | grep -q alive; do sleep 2; done
      for i in 0 1; do
        bg "$dir/shard$i.log" "$B/kd_shard_server" --listen 127.0.0.1:$((17000 + i)) --dict akd \
          --mysql-port 3308 --mysql-db "akd_check$i" --reset
      done
      for i in 0 1; do wait_for "$dir/shard$i.log" listening 1 300 || return 1; done
      extra=(--mysql-port 3308)
      ;;
  esac
  bg "$dir/coordinator.log" "$B/kd_coordinator" --dict "$dict" --listen 127.0.0.1:17500 \
    --shards 127.0.0.1:17000,127.0.0.1:17001 "${ff[@]}"
  wait_for "$dir/coordinator.log" serving 1 60 || return 1
  if [[ "$dict" == aegon ]]; then
    bg "$dir/ff.log" "$B/kd_ff_server" --listen 127.0.0.1:17600 --coordinator 127.0.0.1:17500 --log-capacity $LOG_CAP
    wait_for "$dir/ff.log" serving 1 300 || return 1
  fi
  log "$dict: running kd_bench (every phase, small)"
  "$B/kd_bench" --dict "$dict" "${BENCH_ARGS[@]}" "${extra[@]}" --output "$dir/result.json" > "$dir/bench.log" 2>&1
  local rc=$?
  cleanup
  [[ $rc -eq 0 && -s "$dir/result.json" ]] || { log "$dict: kd_bench failed (exit $rc), see $dir/bench.log"; tail -5 "$dir/bench.log"; return 1; }
  # Every proof verified and every request succeeded.
  local bad
  bad=$(grep -E '[1-9][0-9]* failed verification|errors=[1-9]' "$dir/bench.log" | head -3)
  [[ -z "$bad" ]] || { log "$dict: FAILED: $bad"; return 1; }
  python3 - "$dir/result.json" "$dict" <<'EOF' || return 1
import json, sys
r = json.load(open(sys.argv[1])); dict_ = sys.argv[2]
need = ["lookup", "audit", "publish_bench", "concurrency_sweep", "history_concurrency_sweep",
        "memory", "preload_batches", "preload_publish_ms_total", "audit_epochs",
        "history_updates_publish_ms_total"]
if dict_ == "aegon":
    need.append("fast_forward")
missing = [k for lv in r["levels"] for k in need if not lv.get(k)]
# The storage-growth phase runs once, after the last occupancy.
if not r["levels"][-1].get("storage_growth"):
    missing.append("storage_growth")
if missing:
    sys.exit(f"{dict_}: result.json lacks {sorted(set(missing))}")
print(f"{dict_}: {len(r['levels'])} occupancies, all phases present")
EOF
  [[ "$dict" != aegon ]] || grep -q 'folded on all 2 shards' "$dir/ff.log" || { log "aegon: the fast-forward server folded nothing"; return 1; }
  # The setup lines paper_numbers.py reads.
  if [[ "$dict" != akd ]]; then
    grep -q 'setup [0-9.]* s, prover key [0-9]* B, verifier key [0-9]* B' "$dir/shard0.log" \
      || { log "$dict: no setup line in shard0.log"; return 1; }
  fi
  [[ "$dict" != aegon ]] || grep -q 'fast-forward (IVC) [0-9.]* s' "$dir/ff.log" \
    || { log "aegon: no setup line in ff.log"; return 1; }
  log "$dict: OK ($(grep -m1 -o 'lookup: median total [0-9.]* ms' "$dir/bench.log"))"
}

failed=() skipped=()
for d in ${@:-aegon irondict akd}; do
  ( check_system "$d" ); rc=$?
  case $rc in 0) ;; 2) skipped+=("$d") ;; *) failed+=("$d") ;; esac
done
[[ ${#skipped[@]} -eq 0 ]] || log "skipped: ${skipped[*]}"
if [[ ${#failed[@]} -gt 0 ]]; then log "FAILED: ${failed[*]}"; exit 1; fi
log "local cluster check passed"
