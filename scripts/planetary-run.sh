#!/usr/bin/env bash
# The paper's planetary-scale run (Section 6.2, Table 2): Aegon with a true
# capacity of 2^32 labels on 128 shards of 2^27 slots (alpha = 4), one
# coordinator, one fast-forward server and a pool of 17 masking servers that
# every shard draws from: 147 n2-standard-16 instances in ZONE, plus a
# latency client and 4 load clients (n2-standard-2) in CLIENT_ZONE.
#
# One run of scripts/akd-cluster.sh (up, deploy, start, run, watch,
# collect, down) measures, at every occupancy in FILLS:
#   - setup: every shard builds its SRS on first start and logs the time and
#     the key sizes (shard*.log, "setup ... s, prover key ... B")
#   - migration: the first preload batch registers 2^20 labels into the
#     empty dictionary (levels[0].preload_batches[0])
#   - publish: batches of 4,096 to 131,072 updates (publish_bench), with the
#     slowest shard's share (max_shard_ms)
#   - lookups and monitoring (history window 1), audits and fast-forward
#     proofs: server, client and end-to-end time, and proof size (Table 2)
#   - throughput: contact lookups and history queries from the load clients
#   - fast-forward: the server's fold of every shard per epoch (ff.log)
# Results land in bench-results/aegon-sharded/$RUN/;
# bench-results/plots/paper_numbers.py planetary prints the paper's numbers.
#
# Usage: CONFIRM=yes scripts/planetary-run.sh
#        DRY_RUN=1 scripts/planetary-run.sh   (prints the steps, creates nothing)
# Env: PROJECT (default: gcloud's)  FILLS=1,2,...,10  STAMP=<now>
#      KEEP=1 (leave the cluster up at the end or on failure)  plus anything
#      scripts/akd-cluster.sh reads. `up` checks the project's quota first
#      and creates nothing if it is short.
# Needs about 2,350 N2 vCPUs (147 x 16) of quota in ZONE's region and 10 in
# CLIENT_ZONE's. At on-demand prices the servers cost about $129 per hour;
# the run takes several hours (preloading 10% of 2^32 labels dominates).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
S=scripts/akd-cluster.sh
DRY_RUN=${DRY_RUN:-}
export PROJECT=${PROJECT:-$(gcloud config get-value project 2>/dev/null)}
STAMP=${STAMP:-$(date +%Y%m%d-%H%M)}
FILLS=${FILLS:-1,2,3,4,5,6,7,8,9,10}
export DICT=aegon N_SHARDS=${N_SHARDS:-128} SHARD_LOG_CAPACITY=${SHARD_LOG_CAPACITY:-27}
export MASKING=pool N_MASKING=${N_MASKING:-17} IVC=true FF_SERVER=true
export HISTORY=${HISTORY:-mysql} SHARD_DISK_GB=${SHARD_DISK_GB:-500} N_LOAD=${N_LOAD:-4}
export ZONE=${ZONE:-us-central1-a} CLIENT_ZONE=${CLIENT_ZONE:-us-east1-b}
export RUN=${RUN:-planetary-aegon-${N_SHARDS}shard-L32-$STAMP}

log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
servers=$((N_SHARDS + N_MASKING + 2))
log "planetary run $RUN: $N_SHARDS shards of 2^$SHARD_LOG_CAPACITY slots + $N_MASKING masking servers + coordinator + fast-forward server = $servers n2-standard-16 in $ZONE; client + $N_LOAD load clients in $CLIENT_ZONE; occupancies $FILLS%"
if [[ -n "$DRY_RUN" ]]; then
  S="echo + scripts/akd-cluster.sh"
elif [[ "${CONFIRM:-}" != yes ]]; then
  echo "This creates $servers n2-standard-16 VMs (about \$129/h) and runs for hours. Set CONFIRM=yes to proceed." >&2
  exit 1
fi

finish() {
  $S collect || true
  if [[ -n "${KEEP:-}" ]]; then log "KEEP set: cluster left up (scripts/akd-cluster.sh down when done)"
  else $S down || log "down failed: check scripts/akd-cluster.sh status"; fi
}
fail() { log "FAILED: $*"; finish; exit 1; }

[[ -n "$PROJECT" || -n "$DRY_RUN" ]] || { echo "set PROJECT (or gcloud config set project ...)" >&2; exit 1; }
$S up || fail "up"
$S deploy || fail "deploy"
$S start || fail "start"
$S run --true-log-capacity 32 --fill-percents "$FILLS" \
  --publish-batch-size 1048576 --publish-batch-sizes 4096,8192,16384,32768,65536,131072 \
  --publish-samples-per-batch 10 --samples-per-level 100 --audit-samples 100 \
  --audit-epoch-sizes 0 --growth-epochs 0 --throughput-kinds value,history || fail "run"

if [[ -n "$DRY_RUN" ]]; then $S collect; $S down; exit 0; fi

# Wait for the bench to end; fail after 90 min without new log output.
last=-1; changed=$(date +%s)
while sleep 300; do
  out=$($S progress 2>&1) || continue
  lines=$(gcloud compute ssh kd-client --project="$PROJECT" --zone="$CLIENT_ZONE" \
    --tunnel-through-iap --quiet --command="wc -l < $RUN/bench.log" 2>/dev/null || echo "$last")
  log "$(echo "$out" | tr '\n' ' ' | cut -c1-250)"
  [[ "$lines" != "$last" ]] && { last=$lines; changed=$(date +%s); }
  echo "$out" | grep -q '^not running' && break
  (( $(date +%s) - changed > 5400 )) && fail "no new log output for 90 min"
done

finish
dest="bench-results/aegon-sharded/$RUN"
[[ -s "$dest/result.json" ]] || { log "no result.json (see $dest/bench.log)"; exit 1; }
python3 bench-results/plots/paper_numbers.py planetary
