#!/usr/bin/env bash
# Sharded key-directory benchmark cluster on GCE (kd_shard_server shards,
# a kd_coordinator, and kd_bench as the client), for AKD (DICT=akd, MySQL on each shard), IronDict (DICT=irondict, in
# memory) or Aegon (DICT=aegon, in memory, each shard with a local masking
# server).
#
# Commands:
#   up       VPC + Cloud NAT + firewall + N shard VMs + a coordinator VM + a
#            client VM (+ N_LOAD load-client VMs), clients in CLIENT_ZONE
#            (+ Aegon with FF_SERVER=true: a fast-forward VM, kd-ff)
#   deploy   Build kd_shard_server, kd_coordinator, kd_bench (and
#            aegon_masking_server) locally, copy them (and, for AKD, install
#            Docker)
#   start    On every shard: start a fresh kd_shard_server (AKD: on a fresh
#            MySQL 8.4 in Docker, host network; Aegon: with a masking server
#            on the same VM, at http://127.0.0.1:50061, unless MASKING=none).
#            Then start a fresh kd_coordinator over them (and, Aegon with
#            FF_SERVER=true, a fresh kd_ff_server following it).
#   run      Start fresh load clients (kd_bench --mode load) on the load VMs,
#            then kd_bench on the client VM in the background (args after
#            `run` are passed to kd_bench; --coordinator and --load-clients
#            are filled in)
#   tail     Follow the bench log
#   progress Print the bench's latest progress line and whether it is running
#   stop     Stop kd_bench, the coordinator and the shard servers (VMs keep
#            running)
#   collect  Copy results and logs to ./bench-results/$DICT-sharded/$RUN/
#   status   Show VMs and regional quota usage
#   down     Delete VMs, firewall rules, NAT, router and VPC
#
# Servers are n2-standard-16 (MACHINE_TYPE), the machine type of the Aegon
# runs: one VM per shard (AKD with MySQL on the same machine, IronDict or
# Aegon in memory) and one for the coordinator. The client, which drives the
# workload and verifies every proof as clients and auditors would, runs on
# a small n2-standard-2 (CLIENT_MACHINE_TYPE): 2 vCPUs of the same CPU
# family, dedicated cores (not shared-core), so its verification times are
# stable and representative of a modest client machine. For Aegon and
# IronDict it loads the verifier key that shard 0 writes at startup
# (kd_shard_server --verifier-key-out), as a real client would download it,
# rather than generating the SRS itself. It decodes and verifies on one thread
# (kd_bench --client-threads 1). The clients run in another region
# (CLIENT_ZONE, default us-east1-b, about 1,000 km from us-central1), so
# client latency includes a realistic wide-area round trip.
#
# The throughput sweep runs on N_LOAD load-client VMs (LOAD_MACHINE_TYPE,
# kd-load-1..., in CLIENT_ZONE; they load no parameters and do not verify):
# it splits each level's concurrency over them and merges the results; each
# reports its CPU use, and a level where one is above 85% is flagged
# client-bound. With N_LOAD=0 the client runs the sweep itself.
# Client -> coordinator -> shards is gRPC. VMs have no external IPs; SSH goes through IAP and
# outbound traffic through Cloud NAT (server region only; the clients need
# no internet access).
#
# Environment (defaults):
#   PROJECT=<gcloud config get-value project>  ZONE=us-central1-a  N_SHARDS=8  DICT=akd
#   MACHINE_TYPE=n2-standard-16  SHARD_DISK_GB=500 (akd) / 100 (irondict) /
#     Aegon: by HISTORY, see aegon_disk_gb (mysql: 500 up to 2^25 slots, as AKD;
#     rocksdb: 250 up to 2^23, 400 at 2^24, 750 at 2^25)
#   CLIENT_ZONE=us-east1-b  CLIENT_MACHINE_TYPE=n2-standard-2  N_LOAD=4
#   LOAD_MACHINE_TYPE=n2-standard-2  COORD_DISK_GB=50
#   CLIENT_DISK_GB=20
#   MYSQL_BUFFER_POOL=36G (akd) / 4G (aegon)  RUN=run-<timestamp>
#   IronDict, Aegon: SHARD_LOG_CAPACITY=23 (log2 slots per shard)
#   IronDict: IRON_SEED=1
#             IRON_STORE_ALL=false: true also writes every epoch's randomized
#             polynomial to a MySQL on the shard (kd_shard_server
#             --iron-store-all), so history can start at any epoch; the
#             shard disk is then 500 GB and the MySQL pool 4G by default
#   Aegon: IVC=true (one IVC per shard)  KZH_K=<preset>
#          FF_SERVER=true: the IVCs (fold every epoch, compress on request)
#          run on a VM of their own (kd-ff, MACHINE_TYPE, in ZONE) running
#          kd_ff_server, which follows the coordinator's published
#          commitments; the shards run without IVC, so fast-forward work
#          never competes with their publishes and lookups. FF_SERVER=false:
#          each shard runs its own IVC (kd_shard_server --ivc).
#          MASKING=local|pool|none  MASKING_PRODUCERS=4
#            local: a masking server on each shard's own VM (127.0.0.1)
#            pool: N_MASKING=17 dedicated masking VMs (kd-mask-1..N,
#              MACHINE_TYPE, in ZONE) that every shard draws from, each
#              with MASKING_POOL_PRODUCERS (default: all its vCPUs)
#            none: shards build masking packages themselves
#          HISTORY=mysql|rocksdb|file|memory (the one database each shard
#          keeps history records in; mysql: a MySQL on the shard, as AKD's;
#          rocksdb: ~/aegon-history on the shard's disk; file:
#          ~/aegon-history). Default mysql, the same database and disk as AKD
#          for the comparison (kd_shard_server's own default is rocksdb)
#          HISTORY_CHANGES=5 (changes each shard keeps per label: the
#          deepest Aegon history query)
#   History workload (all three): HISTORY_UPDATES=9 value changes per sampled
#   label (10 changes with registration); HISTORY_WINDOW=1 (the main history
#   query); HISTORY_DEPTHS: depths swept per level, default 1..HISTORY_CHANGES
#   for Aegon, 1..10 for AKD (it keeps every version); IronDict skips it.
#
# Aegon shards are hiding. With MASKING=local each shard draws masking
# packages from a masking server on its own VM (MASKING_PRODUCERS threads);
# with MASKING=none it builds them itself. `start` gives all Aegon shards one
# fresh slot-VRF key (AEGON_VRF_SEED); `run` reads its public key from shard 0
# and passes it to kd_bench.

set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
ZONE="${ZONE:-us-central1-a}"
REGION="${ZONE%-*}"
N_SHARDS="${N_SHARDS:-8}"
DICT="${DICT:-akd}"
MACHINE_TYPE="${MACHINE_TYPE:-n2-standard-16}"
CLIENT_MACHINE_TYPE="${CLIENT_MACHINE_TYPE:-n2-standard-2}"
LOAD_MACHINE_TYPE="${LOAD_MACHINE_TYPE:-n2-standard-2}"
CLIENT_ZONE="${CLIENT_ZONE:-us-east1-b}"
N_LOAD="${N_LOAD:-4}"
SHARD_LOG_CAPACITY="${SHARD_LOG_CAPACITY:-23}"
IRON_SEED="${IRON_SEED:-1}"
IRON_STORE_ALL="${IRON_STORE_ALL:-false}"
IVC="${IVC:-true}"
FF_SERVER="${FF_SERVER:-true}"
KZH_K="${KZH_K:-}"
MASKING="${MASKING:-local}"
MASKING_PRODUCERS="${MASKING_PRODUCERS:-4}"
N_MASKING="${N_MASKING:-17}"
MASKING_POOL_PRODUCERS="${MASKING_POOL_PRODUCERS:-}"
HISTORY="${HISTORY:-mysql}"
HISTORY_CHANGES="${HISTORY_CHANGES:-5}"
HISTORY_UPDATES="${HISTORY_UPDATES:-9}"
HISTORY_WINDOW="${HISTORY_WINDOW:-1}"
case "$DICT" in
  aegon) default_depths=$(seq -s, 1 "$HISTORY_CHANGES") ;;
  *) default_depths=$(seq -s, 1 10) ;;
esac
HISTORY_DEPTHS="${HISTORY_DEPTHS:-$default_depths}"
# Aegon keeps every label's history record on the shard's disk: measured
# 82 GiB per shard in RocksDB at 90% of 2^25 slots (about 11.4 KiB per label,
# 2026-12-05). On disk a record takes about 1.0x its size in a file,
# 1.15-1.3x in RocksDB (blob files, plus write-ahead log and replaced records
# awaiting garbage collection) and 1.65-1.9x in MySQL (a record spans 16 KB
# pages), so about 160 GB in MySQL at 2^25. MySQL gets AKD's 500 GB: pd-ssd
# IOPS grow with size, so both databases get the same disk. Sizes in GB up
# to 2^23 / at 2^24 / at 2^25, doubling per bit beyond.
aegon_disk_gb() {
  local l=$SHARD_LOG_CAPACITY sizes
  case "$HISTORY" in
    memory) echo 100; return ;;
    file) sizes=(200 350 600) ;;
    rocksdb) sizes=(250 400 750) ;;
    mysql) sizes=(500 500 500) ;;
    *) die "HISTORY must be rocksdb, mysql, file or memory" ;;
  esac
  if (( l <= 23 )); then echo "${sizes[0]}"
  elif (( l == 24 )); then echo "${sizes[1]}"
  else echo $(( ${sizes[2]} << (l - 25) )); fi
}
case "$DICT" in
  akd) SHARD_DISK_GB="${SHARD_DISK_GB:-500}" ;;
  aegon) SHARD_DISK_GB="${SHARD_DISK_GB:-$(aegon_disk_gb)}" ;;
  *) if [[ "$IRON_STORE_ALL" == true ]]; then SHARD_DISK_GB="${SHARD_DISK_GB:-500}"
     else SHARD_DISK_GB="${SHARD_DISK_GB:-100}"; fi ;;
esac
COORD_DISK_GB="${COORD_DISK_GB:-50}"
CLIENT_DISK_GB="${CLIENT_DISK_GB:-20}"
# AKD's tree lives in MySQL; Aegon's tables live in the shard's own memory
# and MySQL holds only history records, so it gets a small pool.
if [[ "$DICT" == aegon || "$DICT" == irondict ]]; then MYSQL_BUFFER_POOL="${MYSQL_BUFFER_POOL:-4G}"
else MYSQL_BUFFER_POOL="${MYSQL_BUFFER_POOL:-36G}"; fi
IMAGE_FAMILY="ubuntu-2604-lts-amd64"
RUN="${RUN:-run-$(date +%Y%m%d-%H%M%S)}"

PREFIX="kd"
NETWORK="${PREFIX}-vpc"
ROUTER="${PREFIX}-router"
NAT="${PREFIX}-nat"
FW_SSH="${PREFIX}-ssh"
FW_SHARD="${PREFIX}-shard"
FW_CONTROL="${PREFIX}-control"
FW_COORD="${PREFIX}-coordinator"
FW_LOAD="${PREFIX}-load"
FW_FF="${PREFIX}-ff"
FW_MASK="${PREFIX}-mask"
SHARD_TAG="${PREFIX}-shard"
COORD_TAG="${PREFIX}-coordinator"
CLIENT_TAG="${PREFIX}-client"
LOAD_TAG="${PREFIX}-load"
FF_TAG="${PREFIX}-ff"
MASK_TAG="${PREFIX}-mask"
SHARD_PORT=7000
CONTROL_PORT=7100
COORD_PORT=7500
LOAD_PORT=7600
MASK_PORT=50061
FF_PORT=7700
REPO="$(cd "$(dirname "$0")/.." && pwd)"

gc() { gcloud --project="$PROJECT" "$@"; }
log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "error: $*" >&2; exit 1; }
shard_name() { echo "${SHARD_TAG}-$1"; }
coord_name() { echo "${COORD_TAG}"; }
client_name() { echo "${CLIENT_TAG}"; }
load_names() { local i; for ((i = 1; i <= N_LOAD; i++)); do echo "${LOAD_TAG}-$i"; done; }
# Aegon fast-forward on its own VM (FF_SERVER=true)?
uses_ff() { [[ "$DICT" == aegon && "$IVC" == true && "$FF_SERVER" == true ]]; }
ff_names() { if uses_ff; then echo "$FF_TAG"; fi; }
uses_pool() { [[ "$DICT" == aegon && "$MASKING" == pool ]]; }
mask_names() { local i; if uses_pool; then for ((i = 1; i <= N_MASKING; i++)); do echo "${MASK_TAG}-$i"; done; fi; }
# The shards run IVC only when no fast-forward VM does.
shard_ivc() { if uses_ff; then echo false; else echo "$IVC"; fi; }
# Clients run in CLIENT_ZONE, servers in ZONE.
vm_zone() { case "$1" in "$CLIENT_TAG"|"$LOAD_TAG"-*) echo "$CLIENT_ZONE" ;; *) echo "$ZONE" ;; esac; }
history_store_args() {
  echo "--history-store $HISTORY --history-path \$HOME/aegon-history"
}
all_names() { for i in $(seq 0 $((N_SHARDS - 1))); do shard_name "$i"; done; coord_name; ff_names; mask_names; client_name; load_names; }

remote() { local vm="$1"; shift; gc compute ssh "$vm" --zone="$(vm_zone "$vm")" --tunnel-through-iap --quiet --command="$*"; }
copy_to() { local vm="$1"; shift; gc compute scp --zone="$(vm_zone "$vm")" --tunnel-through-iap --quiet "$@" "$vm:"; }
# Copies remote files of VM $1 (paths $2) to $3.
copy_from() { gc compute scp --zone="$(vm_zone "$1")" --tunnel-through-iap --quiet "$1:$2" "$3"; }
internal_ip() { gc compute instances describe "$1" --zone="$(vm_zone "$1")" --format='value(networkInterfaces[0].networkIP)'; }
shard_addrs() {
  local out=()
  for i in $(seq 0 $((N_SHARDS - 1))); do out+=("$(internal_ip "$(shard_name "$i")"):${SHARD_PORT}"); done
  (IFS=,; echo "${out[*]}")
}
# The shards' masking-control endpoints.
control_addrs() {
  local out=()
  for i in $(seq 0 $((N_SHARDS - 1))); do out+=("http://$(internal_ip "$(shard_name "$i")"):${CONTROL_PORT}"); done
  (IFS=,; echo "${out[*]}")
}
kzh_k_arg() { [[ -z "$KZH_K" ]] || echo "--kzh-k $KZH_K"; }
masking_servers_arg() {
  case "$MASKING" in
    local) echo "--masking-servers http://127.0.0.1:$MASK_PORT" ;;
    pool) local out=() vm
          for vm in $(mask_names); do out+=("http://$(internal_ip "$vm"):$MASK_PORT"); done
          echo "--masking-servers $(IFS=,; echo "${out[*]}")" ;;
  esac
}
# Starts the shard's own masking server in the background (MASKING=local);
# the shard attaches it once it answers.
local_masking_cmd() {
  [[ "$MASKING" == local ]] || return 0
  echo "rm -f masking.log
          setsid nohup ./aegon_masking_server --bind 127.0.0.1:$MASK_PORT --num-vars $SHARD_LOG_CAPACITY \
            $(kzh_k_arg) --insecure-test-srs --producers $MASKING_PRODUCERS > masking.log 2>&1 < /dev/null &"
}

[[ -n "$PROJECT" ]] || die "set PROJECT (or gcloud config set project ...)"
[[ $((N_SHARDS & (N_SHARDS - 1))) -eq 0 && $N_SHARDS -gt 0 ]] || die "N_SHARDS must be a power of two"
[[ "$DICT" == akd || "$DICT" == irondict || "$DICT" == aegon ]] || die "DICT must be akd, irondict or aegon"
[[ "$N_LOAD" =~ ^[0-9]+$ ]] || die "N_LOAD must be a number"
[[ "$MASKING" == local || "$MASKING" == pool || "$MASKING" == none ]] || die "MASKING must be local, pool or none"

# Waits for the given background PIDs; fails if any of them failed.
wait_all() {
  local failed=0 pid
  for pid in "$@"; do wait "$pid" || failed=$((failed + 1)); done
  [[ $failed -eq 0 ]] || die "$failed of $# parallel steps failed (see output above)"
}

create_vm() {
  local name="$1" tag="$2" disk="$3" type="$4"
  local zone; zone="$(vm_zone "$name")"
  if gc compute instances describe "$name" --zone="$zone" >/dev/null 2>&1; then
    log "$name exists"; return
  fi
  log "creating $name ($type, ${disk}GB pd-ssd, $zone)"
  gc compute instances create "$name" --zone="$zone" --machine-type="$type" \
    --network="$NETWORK" --no-address --tags="$tag" \
    --image-family="$IMAGE_FAMILY" --image-project=ubuntu-os-cloud \
    --boot-disk-size="${disk}GB" --boot-disk-type=pd-ssd >/dev/null
}

# vCPUs of a machine type such as n2-standard-16.
vcpus() { echo "${1##*-}"; }

# Fails, before anything is created, if a region's quota cannot hold the
# VMs `up` would create there: $1 region, $2 instances, $3 vCPUs, $4 GB of
# pd-ssd. Quota is per project and region; raise it in the console
# (IAM & Admin > Quotas: CPUS, N2_CPUS, INSTANCES, SSD_TOTAL_GB).
check_quota() {
  local region=$1 inst=$2 cpus=$3 ssd=$4 bad=0 metric need limit usage
  while IFS=, read -r metric limit usage; do
    case "$metric" in
      INSTANCES) need=$inst ;; CPUS|N2_CPUS) need=$cpus ;; SSD_TOTAL_GB) need=$ssd ;; *) continue ;;
    esac
    if (( ${limit%.*} - ${usage%.*} < need )); then
      echo "quota: $region $metric needs $need, has ${limit%.*} - ${usage%.*} in use" >&2; bad=1
    fi
  done < <(gc compute regions describe "$region" --flatten=quotas \
             --format="csv[no-heading](quotas.metric,quotas.limit,quotas.usage)")
  return $bad
}

cmd_up() {
  local servers=$((N_SHARDS + 1 + $(ff_names | wc -l) + $(mask_names | wc -l))) clients=$((1 + N_LOAD))
  local server_ssd=$((N_SHARDS * SHARD_DISK_GB + (servers - N_SHARDS) * COORD_DISK_GB))
  local client_cpus=$(( $(vcpus "$CLIENT_MACHINE_TYPE") + N_LOAD * $(vcpus "$LOAD_MACHINE_TYPE") ))
  local server_cpus=$((servers * $(vcpus "$MACHINE_TYPE"))) ok=0
  # Only for a fresh cluster: VMs that already exist count as usage.
  if [[ -z "$(leftover_vms)" ]]; then
    if [[ "${CLIENT_ZONE%-*}" == "$REGION" ]]; then
      check_quota "$REGION" $((servers + clients)) $((server_cpus + client_cpus)) \
        $((server_ssd + clients * CLIENT_DISK_GB)) || ok=1
    else
      check_quota "$REGION" "$servers" "$server_cpus" "$server_ssd" || ok=1
      check_quota "${CLIENT_ZONE%-*}" "$clients" "$client_cpus" $((clients * CLIENT_DISK_GB)) || ok=1
    fi
    [[ $ok -eq 0 ]] || die "not enough quota in project $PROJECT (see above); nothing created"
  fi
  gc compute networks describe "$NETWORK" >/dev/null 2>&1 || {
    log "creating VPC $NETWORK"; gc compute networks create "$NETWORK" --subnet-mode=auto >/dev/null; }
  gc compute routers describe "$ROUTER" --region="$REGION" >/dev/null 2>&1 || {
    log "creating router $ROUTER"; gc compute routers create "$ROUTER" --network="$NETWORK" --region="$REGION" >/dev/null; }
  gc compute routers nats describe "$NAT" --router="$ROUTER" --region="$REGION" >/dev/null 2>&1 || {
    log "creating Cloud NAT $NAT"
    gc compute routers nats create "$NAT" --router="$ROUTER" --region="$REGION" \
      --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges >/dev/null; }
  gc compute firewall-rules describe "$FW_SSH" >/dev/null 2>&1 || {
    log "firewall: SSH from IAP only"
    gc compute firewall-rules create "$FW_SSH" --network="$NETWORK" --allow=tcp:22 \
      --source-ranges=35.235.240.0/20 >/dev/null; }
  gc compute firewall-rules describe "$FW_SHARD" >/dev/null 2>&1 || {
    log "firewall: coordinator -> shards on $SHARD_PORT (Shard service)"
    gc compute firewall-rules create "$FW_SHARD" --network="$NETWORK" --allow="tcp:${SHARD_PORT}" \
      --source-tags="$COORD_TAG" --target-tags="$SHARD_TAG" >/dev/null; }
  gc compute firewall-rules describe "$FW_CONTROL" >/dev/null 2>&1 || {
    # Benchmark instrumentation only: kd_bench records where each shard's
    # masking packages came from.
    log "firewall: client -> shards on $CONTROL_PORT (masking control)"
    gc compute firewall-rules create "$FW_CONTROL" --network="$NETWORK" --allow="tcp:${CONTROL_PORT}" \
      --source-tags="$CLIENT_TAG" --target-tags="$SHARD_TAG" >/dev/null; }
  gc compute firewall-rules describe "$FW_COORD" >/dev/null 2>&1 || {
    log "firewall: client, load clients -> coordinator on $COORD_PORT (Coordinator service)"
    gc compute firewall-rules create "$FW_COORD" --network="$NETWORK" --allow="tcp:${COORD_PORT}" \
      --source-tags="$CLIENT_TAG,$LOAD_TAG" --target-tags="$COORD_TAG" >/dev/null; }
  if uses_ff; then
    gc compute firewall-rules describe "$FW_FF" >/dev/null 2>&1 || {
      log "firewall: coordinator <-> fast-forward server on $FF_PORT, $COORD_PORT"
      gc compute firewall-rules create "$FW_FF" --network="$NETWORK" --allow="tcp:${FF_PORT},tcp:${COORD_PORT}" \
        --source-tags="$COORD_TAG,$FF_TAG" --target-tags="$COORD_TAG,$FF_TAG" >/dev/null; }
  fi
  if uses_pool; then
    gc compute firewall-rules describe "$FW_MASK" >/dev/null 2>&1 || {
      log "firewall: shards -> masking pool on $MASK_PORT"
      gc compute firewall-rules create "$FW_MASK" --network="$NETWORK" --allow="tcp:${MASK_PORT}" \
        --source-tags="$SHARD_TAG" --target-tags="$MASK_TAG" >/dev/null; }
  fi
  gc compute firewall-rules describe "$FW_LOAD" >/dev/null 2>&1 || {
    log "firewall: client -> load clients on $LOAD_PORT (load control)"
    gc compute firewall-rules create "$FW_LOAD" --network="$NETWORK" --allow="tcp:${LOAD_PORT}" \
      --source-tags="$CLIENT_TAG" --target-tags="$LOAD_TAG" >/dev/null; }
  local pids=()
  for i in $(seq 0 $((N_SHARDS - 1))); do
    create_vm "$(shard_name "$i")" "$SHARD_TAG" "$SHARD_DISK_GB" "$MACHINE_TYPE" & pids+=($!)
  done
  create_vm "$(coord_name)" "$COORD_TAG" "$COORD_DISK_GB" "$MACHINE_TYPE" & pids+=($!)
  for vm in $(ff_names); do
    create_vm "$vm" "$FF_TAG" "$COORD_DISK_GB" "$MACHINE_TYPE" & pids+=($!)
  done
  for vm in $(mask_names); do
    create_vm "$vm" "$MASK_TAG" "$COORD_DISK_GB" "$MACHINE_TYPE" & pids+=($!)
  done
  create_vm "$(client_name)" "$CLIENT_TAG" "$CLIENT_DISK_GB" "$CLIENT_MACHINE_TYPE" & pids+=($!)
  for vm in $(load_names); do
    create_vm "$vm" "$LOAD_TAG" "$CLIENT_DISK_GB" "$LOAD_MACHINE_TYPE" & pids+=($!)
  done
  wait_all "${pids[@]}"
  log "waiting for SSH"
  for vm in $(all_names); do
    until remote "$vm" true >/dev/null 2>&1; do sleep 5; done
  done
  log "up: $N_SHARDS shards + coordinator$(uses_ff && echo ' + fast-forward server')$(uses_pool && echo " + $N_MASKING masking servers") in $ZONE, client + $N_LOAD load client(s) in $CLIENT_ZONE"
}

cmd_deploy() {
  log "building release binaries"
  (cd "$REPO" && cargo build --release -p kd_bench --bins)
  local bin="$REPO/target/release" pids=()
  for i in $(seq 0 $((N_SHARDS - 1))); do
    (
      set -e
      vm="$(shard_name "$i")"
      copy_to "$vm" "$bin/kd_shard_server"
      if [[ "$DICT" == akd || ( "$DICT" == aegon && "$HISTORY" == mysql ) || ( "$DICT" == irondict && "$IRON_STORE_ALL" == true ) ]]; then
        remote "$vm" "command -v docker >/dev/null || (sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io >/dev/null); sudo docker pull -q mysql:8.4 >/dev/null"
      fi
      log "$vm deployed"
    ) & pids+=($!)
  done
  ( set -e; copy_to "$(coord_name)" "$bin/kd_coordinator"; log "$(coord_name) deployed" ) & pids+=($!)
  for vm in $(ff_names); do
    ( set -e; copy_to "$vm" "$bin/kd_ff_server"; log "$vm deployed" ) & pids+=($!)
  done
  for vm in $(client_name) $(load_names); do
    ( set -e; copy_to "$vm" "$bin/kd_bench"; log "$vm deployed" ) & pids+=($!)
  done
  if [[ "$DICT" == aegon ]]; then
    (cd "$REPO" && cargo build --release -p aegon --bin aegon_masking_server)
    if [[ "$MASKING" == local ]]; then
      for i in $(seq 0 $((N_SHARDS - 1))); do
        ( set -e; copy_to "$(shard_name "$i")" "$bin/aegon_masking_server" ) & pids+=($!)
      done
    fi
    for vm in $(mask_names); do
      ( set -e; copy_to "$vm" "$bin/aegon_masking_server"; log "$vm deployed" ) & pids+=($!)
    done
  fi
  wait_all "${pids[@]}"
}

# Starts kd_shard_server with these arguments on $1 and waits until it
# listens (IronDict and Aegon first build their SRS, which takes a while).
start_server_cmd() {
  echo "
        rm -f shard.log
        # Headroom for connections and the history database's files.
        ulimit -n \$(ulimit -Hn)
        setsid nohup ./kd_shard_server --listen 0.0.0.0:$SHARD_PORT $* > shard.log 2>&1 < /dev/null &
        for _ in \$(seq 1 1800); do grep -q listening shard.log && exit 0; sleep 1; done
        cat shard.log; exit 1"
}

# A fresh MySQL on the shard (AKD's tree; Aegon's history records). Same
# settings for both.
start_mysql_cmd() {
  cat <<EOS
sudo docker rm -f kd-mysql >/dev/null 2>&1 || true
          sudo rm -rf /var/lib/kd-mysql && sudo mkdir -p /var/lib/kd-mysql
          sudo docker run -d --name kd-mysql --network host -v /var/lib/kd-mysql:/var/lib/mysql \\
            -e MYSQL_ROOT_PASSWORD=example mysql:8.4 --mysql-native-password=ON \\
            --innodb-buffer-pool-size=$MYSQL_BUFFER_POOL --innodb-flush-log-at-trx-commit=2 --sync-binlog=0 \\
            --innodb-redo-log-capacity=8G --innodb-io-capacity=4000 --innodb-io-capacity-max=8000 \\
            --innodb-flush-method=O_DIRECT --skip-log-bin --max-connections=2000 >/dev/null
          # Ping over TCP: during first-time init the image runs a temporary
          # socket-only server, which a socket ping would report as alive.
          until sudo docker exec kd-mysql mysqladmin -h127.0.0.1 --protocol=tcp -uroot -pexample ping 2>/dev/null | grep -q alive; do sleep 2; done
EOS
}

# The masking pool (MASKING=pool): a fresh aegon_masking_server on every
# masking VM; waits until each serves (it first builds the test SRS).
start_masking_pool() {
  local pids=() vm
  for vm in $(mask_names); do
    # shellcheck disable=SC2046 # kzh_k_arg is empty or two words
    remote "$vm" "
      set -e
      pkill -x aegon_masking_s || true
      sleep 1
      rm -f masking.log
      ulimit -n \$(ulimit -Hn)
      setsid nohup ./aegon_masking_server --bind 0.0.0.0:$MASK_PORT --num-vars $SHARD_LOG_CAPACITY \
        $(kzh_k_arg) --insecure-test-srs ${MASKING_POOL_PRODUCERS:+--producers $MASKING_POOL_PRODUCERS} \
        > masking.log 2>&1 < /dev/null &
      for _ in \$(seq 1 1800); do grep -q '^aegon_masking_server on' masking.log && exit 0; sleep 1; done
      cat masking.log; exit 1" & pids+=($!)
  done
  [[ ${#pids[@]} -eq 0 ]] || wait_all "${pids[@]}"
  uses_pool && log "masking pool: $N_MASKING servers up"
  return 0
}

cmd_start() {
  local pids=()
  start_masking_pool
  # One slot-VRF key for every Aegon shard of the deployment.
  local slot_vrf_seed
  slot_vrf_seed="$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')"
  for i in $(seq 0 $((N_SHARDS - 1))); do
    (
      set -e
      vm="$(shard_name "$i")"
      if [[ "$DICT" == akd ]]; then
        remote "$vm" "
          set -e
          pkill -x kd_shard_server || true
          while pgrep -x kd_shard_server >/dev/null; do sleep 1; done
          $(start_mysql_cmd)
          $(start_server_cmd --dict akd --mysql-db akd --reset)"
        log "$vm: MySQL + kd_shard_server (AKD) up"
      elif [[ "$DICT" == aegon ]]; then
        # shellcheck disable=SC2046 # kzh_k_arg is empty or two words
        remote "$vm" "
          set -e
          pkill -x kd_shard_server || true
          while pgrep -x kd_shard_server >/dev/null; do sleep 1; done
          sleep 1
          export AEGON_SRS_CACHE=\$HOME/srs RUST_MIN_STACK=67108864 AEGON_VRF_SEED=$slot_vrf_seed
          pkill -x aegon_masking_s || true
          $([[ "$HISTORY" == mysql ]] && start_mysql_cmd)
          $(start_server_cmd --dict aegon --log-capacity "$SHARD_LOG_CAPACITY" $(kzh_k_arg) --ivc "$(shard_ivc)" --history-changes "$HISTORY_CHANGES" $(history_store_args) --mysql-db aegon --masking-control "0.0.0.0:$CONTROL_PORT" $(masking_servers_arg) --verifier-key-out verifier-key.bin)"
        # The shard is listening, so its setup (timed in shard.log) is done:
        # only now start its local masking server, which builds an SRS of
        # its own and would otherwise compete with the shard's setup for
        # the machine. The shard attaches it as soon as it answers.
        if [[ "$MASKING" != none ]]; then
          remote "$vm" "
            set -e
            export AEGON_SRS_CACHE=\$HOME/srs RUST_MIN_STACK=67108864
            $(local_masking_cmd)
            want=$([[ "$MASKING" == pool ]] && echo "$N_MASKING" || echo 1)
            for _ in \$(seq 1 900); do [ \$(grep -c 'masking server .* attached' shard.log) -ge \$want ] && exit 0; sleep 2; done
            cat masking.log shard.log 2>/dev/null; exit 1"
        fi
        log "$vm: kd_shard_server (Aegon 2^$SHARD_LOG_CAPACITY, ivc=$(shard_ivc), masking=$MASKING, history=$HISTORY) up"
      else
        remote "$vm" "
          set -e
          pkill -x kd_shard_server || true
          while pgrep -x kd_shard_server >/dev/null; do sleep 1; done
          sleep 1
          $([[ "$IRON_STORE_ALL" == true ]] && start_mysql_cmd)
          $(start_server_cmd --dict irondict --log-capacity "$SHARD_LOG_CAPACITY" --seed "$IRON_SEED" --iron-store-all "$IRON_STORE_ALL" --mysql-db irondict --verifier-key-out verifier-key.bin)"
        log "$vm: kd_shard_server (IronDict 2^$SHARD_LOG_CAPACITY, store-all=$IRON_STORE_ALL) up"
      fi
    ) & pids+=($!)
  done
  wait_all "${pids[@]}"
  start_coordinator
  if uses_ff; then start_ff_server; fi
}

# A fresh kd_coordinator over the (freshly started) shards; waits until it
# serves.
start_coordinator() {
  local shards ff=""
  shards="$(shard_addrs)"
  if uses_ff; then ff="--fast-forward-server $(internal_ip "$FF_TAG"):$FF_PORT"; fi
  remote "$(coord_name)" "
    set -e
    pkill -x kd_coordinator || true
    sleep 1
    rm -f coordinator.log
    ulimit -n \$(ulimit -Hn)
    setsid nohup ./kd_coordinator --dict $DICT --listen 0.0.0.0:$COORD_PORT --shards $shards $ff \
      > coordinator.log 2>&1 < /dev/null &
    for _ in \$(seq 1 120); do grep -q serving coordinator.log && exit 0; sleep 1; done
    cat coordinator.log; exit 1"
  log "$(coord_name): kd_coordinator over $N_SHARDS shards up"
}

# A fresh kd_ff_server (every shard's IVC) following the fresh coordinator;
# waits until it serves (it first builds the SRS and the Nova parameters).
start_ff_server() {
  local coord
  coord="$(internal_ip "$(coord_name)"):$COORD_PORT"
  # shellcheck disable=SC2046 # kzh_k_arg is empty or two words
  remote "$FF_TAG" "
    set -e
    pkill -x kd_ff_server || true
    sleep 1
    rm -f ff.log
    export AEGON_SRS_CACHE=\$HOME/srs RUST_MIN_STACK=67108864
    setsid nohup ./kd_ff_server --listen 0.0.0.0:$FF_PORT --coordinator $coord \
      --log-capacity $SHARD_LOG_CAPACITY $(kzh_k_arg) > ff.log 2>&1 < /dev/null &
    for _ in \$(seq 1 1800); do grep -q serving ff.log && exit 0; sleep 1; done
    cat ff.log; exit 1"
  log "$FF_TAG: kd_ff_server (IVC for $N_SHARDS shards) up"
}

cmd_run() {
  local coord args
  local extra=""
  coord="$(internal_ip "$(coord_name)"):$COORD_PORT"
  args="$(printf '%q ' "$@")"
  if [[ "$DICT" == aegon ]]; then
    local pk
    pk="$(remote "$(shard_name 0)" "grep -o 'slot VRF key [0-9a-f]*' shard.log" | awk '{print $4}')"
    [[ -n "$pk" ]] || { echo "no slot VRF key in shard 0's log; run start first" >&2; exit 1; }
    extra="--ivc $IVC --slot-vrf-pk $pk --masking-controls $(control_addrs) $(kzh_k_arg)"
  fi
  if [[ "$DICT" == aegon || "$DICT" == irondict ]]; then
    # The verifier key, as a client would download it: written by shard 0
    # at startup (every shard has the same), relayed to the client.
    local key
    key="$(mktemp -d)/verifier-key.bin"
    copy_from "$(shard_name 0)" verifier-key.bin "$key"
    copy_to "$(client_name)" "$key"
    log "verifier key ($(stat -c%s "$key") B) copied to the client"
    rm -rf "$(dirname "$key")"
    extra="$extra --verifier-key verifier-key.bin"
  fi
  local loads=() pids=() vm
  for vm in $(load_names); do
    loads+=("$(internal_ip "$vm"):$LOAD_PORT")
    remote "$vm" "
      set -e
      pkill -x kd_bench || true
      sleep 1
      rm -f load.log
      ulimit -n \$(ulimit -Hn)
      setsid nohup ./kd_bench --mode load --dict $DICT --coordinator $coord \
        --load-listen 0.0.0.0:$LOAD_PORT > load.log 2>&1 < /dev/null &
      for _ in \$(seq 1 60); do grep -q serving load.log && exit 0; sleep 1; done
      cat load.log; exit 1" & pids+=($!)
  done
  [[ ${#pids[@]} -eq 0 ]] || wait_all "${pids[@]}"
  if [[ ${#loads[@]} -gt 0 ]]; then
    extra="$extra --load-clients $(IFS=,; echo "${loads[*]}")"
    log "${#loads[@]} load client(s) up"
  fi
  log "starting kd_bench ($RUN) against the coordinator of $N_SHARDS shards"
  # Only kd_bench itself goes to the background (a backgrounded `a && b`
  # list would keep this SSH session open until the benchmark ends).
  remote "$(client_name)" "
    set -e
    if pgrep -x kd_bench >/dev/null; then echo 'kd_bench is already running' >&2; exit 1; fi
    mkdir -p $RUN
    ulimit -n \$(ulimit -Hn)
    setsid nohup ./kd_bench --mode sharded --client-threads 1 --dict $DICT --iron-seed $IRON_SEED \
      --shard-log-capacity $SHARD_LOG_CAPACITY --coordinator $coord --n-shards $N_SHARDS $extra \
      --history-window $HISTORY_WINDOW --history-updates $HISTORY_UPDATES \
      --history-depths $HISTORY_DEPTHS \
      --output $RUN/result.json $args \
      > $RUN/bench.log 2>&1 < /dev/null &
    echo started"
  echo "RUN=$RUN  (use: RUN=$RUN $0 tail | collect)"
}

cmd_tail() { remote "$(client_name)" "tail -n 40 -f $RUN/bench.log"; }

cmd_progress() {
  remote "$(client_name)" "
    if pgrep -x kd_bench >/dev/null; then echo running; else echo 'not running'; fi
    grep -E '^--- level|preload [0-9]|wrote|panicked|error' $RUN/bench.log | tail -n 3"
}

cmd_stop() {
  for vm in $(client_name) $(load_names); do remote "$vm" "pkill -x kd_bench || true"; done
  remote "$(coord_name)" "pkill -x kd_coordinator || true"
  for vm in $(ff_names); do remote "$vm" "pkill -x kd_ff_server || true"; done
  for vm in $(mask_names); do remote "$vm" "pkill -x aegon_masking_s || true" & done
  for i in $(seq 0 $((N_SHARDS - 1))); do remote "$(shard_name "$i")" "pkill -x kd_shard_server || true; pkill -x aegon_masking_s || true" & done
  wait; log "stopped"
}

# Lists any of this script's VMs that still exist.
leftover_vms() { gc compute instances list --filter="name~^${PREFIX}-" --format="value(name)"; }

cmd_collect() {
  local dest="$REPO/bench-results/$DICT-sharded/$RUN"
  mkdir -p "$dest"
  copy_from "$(client_name)" "$RUN/*" "$dest/"
  copy_from "$(coord_name)" coordinator.log "$dest/coordinator.log" || true
  for vm in $(ff_names); do copy_from "$vm" ff.log "$dest/ff.log" || true; done
  for vm in $(load_names); do
    copy_from "$vm" load.log "$dest/$vm.log" || true
  done
  for i in $(seq 0 $((N_SHARDS - 1))); do
    copy_from "$(shard_name "$i")" shard.log "$dest/shard$i.log" || true
    if [[ "$DICT" == akd || ( "$DICT" == aegon && "$HISTORY" == mysql ) ]]; then
      remote "$(shard_name "$i")" "sudo du -sb /var/lib/kd-mysql | cut -f1" > "$dest/shard$i.mysql_bytes" || true
    fi
  done
  if [[ "$DICT" == aegon && "$MASKING" == local ]]; then
    for i in $(seq 0 $((N_SHARDS - 1))); do
      copy_from "$(shard_name "$i")" masking.log "$dest/masking$i.log" || true
    done
  fi
  for vm in $(mask_names); do copy_from "$vm" masking.log "$dest/$vm.log" || true; done
  log "collected into $dest"
}

cmd_status() {
  gc compute instances list --filter="name~^${PREFIX}-" --format="table(name,zone.basename(),machineType.basename(),status,networkInterfaces[0].networkIP)"
  gc compute regions describe "$REGION" --flatten=quotas --format="csv[no-heading](quotas.metric,quotas.limit,quotas.usage)" \
    | grep -E "^(CPUS|N2_CPUS|SSD_TOTAL_GB)," || true
}

cmd_down() {
  log "deleting VMs"
  local z vms
  for z in "$ZONE" "$CLIENT_ZONE"; do
    vms="$(gc compute instances list --filter="name~^${PREFIX}- AND zone:$z" --format="value(name)")"
    # shellcheck disable=SC2086
    [[ -z "$vms" ]] || gc compute instances delete $vms --zone="$z" --quiet
  done
  for fw in "$FW_SSH" "$FW_SHARD" "$FW_CONTROL" "$FW_COORD" "$FW_LOAD" "$FW_FF" "$FW_MASK"; do
    gc compute firewall-rules delete "$fw" --quiet 2>/dev/null || true
  done
  gc compute routers nats delete "$NAT" --router="$ROUTER" --region="$REGION" --quiet 2>/dev/null || true
  gc compute routers delete "$ROUTER" --region="$REGION" --quiet 2>/dev/null || true
  gc compute networks delete "$NETWORK" --quiet 2>/dev/null || true
  vms="$(leftover_vms)"
  [[ -z "$vms" ]] || die "VMs still exist (and are billing): $vms"
  gc compute networks describe "$NETWORK" >/dev/null 2>&1 && die "network $NETWORK still exists"
  log "down: no VMs, network, router or NAT left"
}

case "${1:-}" in
  up) cmd_up ;;
  deploy) cmd_deploy ;;
  start) cmd_start ;;
  run) shift; cmd_run "$@" ;;
  tail) cmd_tail ;;
  progress) cmd_progress ;;
  stop) cmd_stop ;;
  collect) cmd_collect ;;
  status) cmd_status ;;
  down) cmd_down ;;
  *) sed -n '2,89p' "$0"; exit 1 ;;
esac
