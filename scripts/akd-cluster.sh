#!/usr/bin/env bash
# Sharded key-directory benchmark cluster on GCE (kd_bench + kd_shard_server),
# for AKD (DICT=akd, MySQL on each shard), IronDict (DICT=irondict, in
# memory) or Aegon (DICT=aegon, in memory, with on-demand masking servers).
#
# Commands:
#   up       VPC + Cloud NAT + firewall + N shard VMs + 1 bench VM
#            (+ N_MASKING masking VMs for Aegon)
#   deploy   Build kd_bench/kd_shard_server (and aegon_masking_server) locally,
#            copy them (and, for AKD, install Docker)
#   start    On every shard: start a fresh kd_shard_server (AKD: on a fresh
#            MySQL 8.4 in Docker, host network); then start the masking
#            servers, each attaching itself to every shard
#   masking-add N     Aegon: create, deploy and start N more masking VMs; they
#                     attach to every shard while the benchmark runs
#   masking-remove N  Aegon: stop N masking servers (they detach from every
#                     shard first) and delete their VMs
#   run      Start kd_bench on the bench VM in the background (args after `run`
#            are passed to kd_bench; --shards is filled in)
#   tail     Follow the bench log
#   progress Print the bench's latest progress line and whether it is running
#   stop     Stop kd_bench and the shard servers (VMs keep running)
#   collect  Copy results and logs to ./bench-results/$DICT-sharded/$RUN/
#   status   Show VMs and regional quota usage
#   down     Delete VMs, firewall rules, NAT, router and VPC
#
# Every VM is an n2-standard-16, the machine type of the Aegon runs. Shard
# VMs hold one shard each (AKD with MySQL on the same machine, or IronDict
# in memory). The bench VM is the coordinator and the client. VMs have no external IPs; SSH goes
# through IAP and outbound traffic through Cloud NAT.
#
# Environment (defaults):
#   PROJECT=aegon-507615  ZONE=us-central1-a  N_SHARDS=8  DICT=akd
#   MACHINE_TYPE=n2-standard-16  SHARD_DISK_GB=500 (akd) / 100 (irondict)
#   BENCH_DISK_GB=100  MYSQL_BUFFER_POOL=36G  RUN=run-<timestamp>
#   IronDict, Aegon: SHARD_LOG_CAPACITY=23 (log2 slots per shard)
#   IronDict: IRON_SEED=1
#   Aegon: IVC=true (one IVC per shard)  KZH_K=<preset>  N_MASKING=0
#
# Aegon shards are hiding; with no masking server attached they build their
# masking packages themselves. A masking server serves any number of shards.

set -euo pipefail

PROJECT="${PROJECT:-aegon-507615}"
ZONE="${ZONE:-us-central1-a}"
REGION="${ZONE%-*}"
N_SHARDS="${N_SHARDS:-8}"
DICT="${DICT:-akd}"
MACHINE_TYPE="${MACHINE_TYPE:-n2-standard-16}"
if [[ "$DICT" == akd ]]; then SHARD_DISK_GB="${SHARD_DISK_GB:-500}"; else SHARD_DISK_GB="${SHARD_DISK_GB:-100}"; fi
SHARD_LOG_CAPACITY="${SHARD_LOG_CAPACITY:-23}"
IRON_SEED="${IRON_SEED:-1}"
IVC="${IVC:-true}"
KZH_K="${KZH_K:-}"
N_MASKING="${N_MASKING:-0}"
BENCH_DISK_GB="${BENCH_DISK_GB:-100}"
MYSQL_BUFFER_POOL="${MYSQL_BUFFER_POOL:-36G}"
IMAGE_FAMILY="ubuntu-2604-lts-amd64"
RUN="${RUN:-run-$(date +%Y%m%d-%H%M%S)}"

PREFIX="kd"
NETWORK="${PREFIX}-vpc"
ROUTER="${PREFIX}-router"
NAT="${PREFIX}-nat"
FW_SSH="${PREFIX}-ssh"
FW_SHARD="${PREFIX}-shard"
FW_MASK="${PREFIX}-mask"
FW_CONTROL="${PREFIX}-mask-control"
SHARD_TAG="${PREFIX}-shard"
BENCH_TAG="${PREFIX}-bench"
MASK_TAG="${PREFIX}-mask"
SHARD_PORT=7000
CONTROL_PORT=7100
MASK_PORT=50061
REPO="$(cd "$(dirname "$0")/.." && pwd)"

gc() { gcloud --project="$PROJECT" "$@"; }
log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "error: $*" >&2; exit 1; }
shard_name() { echo "${SHARD_TAG}-$1"; }
bench_name() { echo "${BENCH_TAG}"; }
mask_name() { echo "${MASK_TAG}-$1"; }
all_names() { for i in $(seq 0 $((N_SHARDS - 1))); do shard_name "$i"; done; bench_name; }
# Masking VMs that exist, in name order.
mask_vms() { gc compute instances list --filter="name~^${MASK_TAG}-" --format="value(name)" | sort -V; }
remote() { local vm="$1"; shift; gc compute ssh "$vm" --zone="$ZONE" --tunnel-through-iap --quiet --command="$*"; }
copy_to() { local vm="$1"; shift; gc compute scp --zone="$ZONE" --tunnel-through-iap --quiet "$@" "$vm:"; }
internal_ip() { gc compute instances describe "$1" --zone="$ZONE" --format='value(networkInterfaces[0].networkIP)'; }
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

[[ $((N_SHARDS & (N_SHARDS - 1))) -eq 0 && $N_SHARDS -gt 0 ]] || die "N_SHARDS must be a power of two"
[[ "$DICT" == akd || "$DICT" == irondict || "$DICT" == aegon ]] || die "DICT must be akd, irondict or aegon"

# Waits for the given background PIDs; fails if any of them failed.
wait_all() {
  local failed=0 pid
  for pid in "$@"; do wait "$pid" || failed=$((failed + 1)); done
  [[ $failed -eq 0 ]] || die "$failed of $# parallel steps failed (see output above)"
}

create_vm() {
  local name="$1" tag="$2" disk="$3"
  if gc compute instances describe "$name" --zone="$ZONE" >/dev/null 2>&1; then
    log "$name exists"; return
  fi
  log "creating $name ($MACHINE_TYPE, ${disk}GB pd-ssd)"
  gc compute instances create "$name" --zone="$ZONE" --machine-type="$MACHINE_TYPE" \
    --network="$NETWORK" --no-address --tags="$tag" \
    --image-family="$IMAGE_FAMILY" --image-project=ubuntu-os-cloud \
    --boot-disk-size="${disk}GB" --boot-disk-type=pd-ssd >/dev/null
}

cmd_up() {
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
    log "firewall: bench -> shards on $SHARD_PORT, $CONTROL_PORT"
    gc compute firewall-rules create "$FW_SHARD" --network="$NETWORK" --allow="tcp:${SHARD_PORT},tcp:${CONTROL_PORT}" \
      --source-tags="$BENCH_TAG" --target-tags="$SHARD_TAG" >/dev/null; }
  if [[ "$DICT" == aegon ]]; then
    gc compute firewall-rules describe "$FW_MASK" >/dev/null 2>&1 || {
      log "firewall: shards -> masking servers on $MASK_PORT"
      gc compute firewall-rules create "$FW_MASK" --network="$NETWORK" --allow="tcp:${MASK_PORT}" \
        --source-tags="$SHARD_TAG" --target-tags="$MASK_TAG" >/dev/null; }
    gc compute firewall-rules describe "$FW_CONTROL" >/dev/null 2>&1 || {
      log "firewall: masking servers -> shards' masking control on $CONTROL_PORT"
      gc compute firewall-rules create "$FW_CONTROL" --network="$NETWORK" --allow="tcp:${CONTROL_PORT}" \
        --source-tags="$MASK_TAG" --target-tags="$SHARD_TAG" >/dev/null; }
  fi
  local pids=()
  for i in $(seq 0 $((N_SHARDS - 1))); do create_vm "$(shard_name "$i")" "$SHARD_TAG" "$SHARD_DISK_GB" & pids+=($!); done
  create_vm "$(bench_name)" "$BENCH_TAG" "$BENCH_DISK_GB" & pids+=($!)
  if [[ "$DICT" == aegon ]]; then
    for i in $(seq 0 $((N_MASKING - 1))); do create_vm "$(mask_name "$i")" "$MASK_TAG" 50 & pids+=($!); done
  fi
  wait_all "${pids[@]}"
  log "waiting for SSH"
  for vm in $(all_names) $( [[ "$DICT" == aegon ]] && mask_vms ); do
    until remote "$vm" true >/dev/null 2>&1; do sleep 5; done
  done
  log "up: $N_SHARDS shards + bench$( [[ "$DICT" == aegon ]] && echo " + $N_MASKING masking") in $ZONE"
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
      if [[ "$DICT" == akd ]]; then
        remote "$vm" "command -v docker >/dev/null || (sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io >/dev/null); sudo docker pull -q mysql:8.4 >/dev/null"
      fi
      log "$vm deployed"
    ) & pids+=($!)
  done
  ( set -e; copy_to "$(bench_name)" "$bin/kd_bench"; log "$(bench_name) deployed" ) & pids+=($!)
  if [[ "$DICT" == aegon ]]; then
    (cd "$REPO" && cargo build --release -p aegon --bin aegon_masking_server)
    for vm in $(mask_vms); do
      ( set -e; copy_to "$vm" "$bin/aegon_masking_server"; log "$vm deployed" ) & pids+=($!)
    done
  fi
  wait_all "${pids[@]}"
}

# Starts aegon_masking_server on masking VM $1, attaching to every shard.
start_masking() {
  local vm="$1" controls ip
  controls="$(control_addrs)"
  ip="$(internal_ip "$vm")"
  remote "$vm" "
    set -e
    pkill -x aegon_masking_s || true
    sleep 1
    rm -f masking.log
    setsid nohup ./aegon_masking_server --bind 0.0.0.0:$MASK_PORT --advertise http://$ip:$MASK_PORT \
      --num-vars $SHARD_LOG_CAPACITY $(kzh_k_arg) --insecure-test-srs --attach $controls \
      > masking.log 2>&1 < /dev/null &
    # Attached once every shard has accepted it.
    for _ in \$(seq 1 900); do [ \$(grep -c '^attached to' masking.log) -ge $N_SHARDS ] && exit 0; sleep 2; done
    cat masking.log; exit 1"
  log "$vm: masking server attached to $N_SHARDS shards"
}

cmd_masking_add() {
  [[ "$DICT" == aegon ]] || die "masking servers are for DICT=aegon"
  local n="${1:?usage: masking-add N}" existing next pids=() vms=()
  existing="$(mask_vms | wc -l)"
  for j in $(seq 0 $((n - 1))); do
    next=$((existing + j)); vms+=("$(mask_name "$next")")
    create_vm "$(mask_name "$next")" "$MASK_TAG" 50 & pids+=($!)
  done
  wait_all "${pids[@]}"
  local bin="$REPO/target/release"
  (cd "$REPO" && cargo build --release -p aegon --bin aegon_masking_server)
  pids=()
  for vm in "${vms[@]}"; do
    (
      set -e
      until remote "$vm" true >/dev/null 2>&1; do sleep 5; done
      copy_to "$vm" "$bin/aegon_masking_server"
      start_masking "$vm"
    ) & pids+=($!)
  done
  wait_all "${pids[@]}"
}

cmd_masking_remove() {
  [[ "$DICT" == aegon ]] || die "masking servers are for DICT=aegon"
  local n="${1:?usage: masking-remove N}" vms
  vms="$(mask_vms | tail -n "$n")"
  [[ -n "$vms" ]] || { log "no masking VMs"; return; }
  for vm in $vms; do
    # SIGTERM: the server detaches from every shard before exiting.
    remote "$vm" "pkill -TERM -x aegon_masking_s || true; for _ in \$(seq 1 30); do pgrep -x aegon_masking_s >/dev/null || exit 0; sleep 1; done" &
  done
  wait
  # shellcheck disable=SC2086
  gc compute instances delete $vms --zone="$ZONE" --quiet
  log "removed: $(echo $vms)"
}

# Starts kd_shard_server with these arguments on $1 and waits until it
# listens (IronDict first samples its SRS, which takes a while).
start_server_cmd() {
  echo "
        rm -f shard.log
        # One connection per in-flight request from the coordinator: the
        # default limit of 1024 open files is too low for the throughput sweep.
        ulimit -n \$(ulimit -Hn)
        setsid nohup ./kd_shard_server --listen 0.0.0.0:$SHARD_PORT $* > shard.log 2>&1 < /dev/null &
        for _ in \$(seq 1 600); do grep -q listening shard.log && exit 0; sleep 1; done
        cat shard.log; exit 1"
}

cmd_start() {
  local pids=()
  for i in $(seq 0 $((N_SHARDS - 1))); do
    (
      set -e
      vm="$(shard_name "$i")"
      if [[ "$DICT" == akd ]]; then
        remote "$vm" "
          set -e
          pkill -x kd_shard_server || true
          sudo docker rm -f kd-mysql >/dev/null 2>&1 || true
          sudo rm -rf /var/lib/kd-mysql && sudo mkdir -p /var/lib/kd-mysql
          sudo docker run -d --name kd-mysql --network host -v /var/lib/kd-mysql:/var/lib/mysql \
            -e MYSQL_ROOT_PASSWORD=example mysql:8.4 --mysql-native-password=ON \
            --innodb-buffer-pool-size=$MYSQL_BUFFER_POOL --innodb-flush-log-at-trx-commit=2 --sync-binlog=0 \
            --innodb-redo-log-capacity=8G --innodb-io-capacity=4000 --innodb-io-capacity-max=8000 \
            --innodb-flush-method=O_DIRECT --skip-log-bin --max-connections=2000 >/dev/null
          # Ping over TCP: during first-time init the image runs a temporary
          # socket-only server, which a socket ping would report as alive.
          until sudo docker exec kd-mysql mysqladmin -h127.0.0.1 --protocol=tcp -uroot -pexample ping 2>/dev/null | grep -q alive; do sleep 2; done
          $(start_server_cmd --dict akd --mysql-db akd --reset)"
        log "$vm: MySQL + kd_shard_server (AKD) up"
      elif [[ "$DICT" == aegon ]]; then
        # shellcheck disable=SC2046 # kzh_k_arg is empty or two words
        remote "$vm" "
          set -e
          pkill -x kd_shard_server || true
          sleep 1
          export AEGON_SRS_CACHE=\$HOME/srs RUST_MIN_STACK=67108864
          $(start_server_cmd --dict aegon --log-capacity "$SHARD_LOG_CAPACITY" $(kzh_k_arg) --ivc "$IVC" --masking-control "0.0.0.0:$CONTROL_PORT")"
        log "$vm: kd_shard_server (Aegon 2^$SHARD_LOG_CAPACITY, ivc=$IVC) up"
      else
        remote "$vm" "
          set -e
          pkill -x kd_shard_server || true
          sleep 1
          $(start_server_cmd --dict irondict --log-capacity "$SHARD_LOG_CAPACITY" --seed "$IRON_SEED")"
        log "$vm: kd_shard_server (IronDict 2^$SHARD_LOG_CAPACITY) up"
      fi
    ) & pids+=($!)
  done
  wait_all "${pids[@]}"
  if [[ "$DICT" == aegon ]]; then
    pids=()
    for vm in $(mask_vms); do start_masking "$vm" & pids+=($!); done
    [[ ${#pids[@]} -eq 0 ]] || wait_all "${pids[@]}"
  fi
}

cmd_run() {
  local shards args
  local extra=""
  shards="$(shard_addrs)"
  args="$(printf '%q ' "$@")"
  if [[ "$DICT" == aegon ]]; then
    extra="--ivc $IVC --masking-controls $(control_addrs) $(kzh_k_arg)"
  fi
  log "starting kd_bench ($RUN) against $N_SHARDS shards"
  # Only kd_bench itself goes to the background (a backgrounded `a && b`
  # list would keep this SSH session open until the benchmark ends).
  remote "$(bench_name)" "
    set -e
    if pgrep -x kd_bench >/dev/null; then echo 'kd_bench is already running' >&2; exit 1; fi
    mkdir -p $RUN
    ulimit -n \$(ulimit -Hn)
    setsid nohup ./kd_bench --mode sharded --dict $DICT --iron-seed $IRON_SEED \
      --shard-log-capacity $SHARD_LOG_CAPACITY --shards $shards $extra \
      --output $RUN/result.json $args \
      > $RUN/bench.log 2>&1 < /dev/null &
    echo started"
  echo "RUN=$RUN  (use: RUN=$RUN $0 tail | collect)"
}

cmd_tail() { remote "$(bench_name)" "tail -n 40 -f $RUN/bench.log"; }

cmd_progress() {
  remote "$(bench_name)" "
    if pgrep -x kd_bench >/dev/null; then echo running; else echo 'not running'; fi
    grep -E '^--- level|preload [0-9]|wrote|panicked|error' $RUN/bench.log | tail -n 3"
}

cmd_stop() {
  remote "$(bench_name)" "pkill -x kd_bench || true"
  for i in $(seq 0 $((N_SHARDS - 1))); do remote "$(shard_name "$i")" "pkill -x kd_shard_server || true" & done
  for vm in $(mask_vms); do remote "$vm" "pkill -TERM -x aegon_masking_s || true" & done
  wait; log "stopped"
}

# Lists any of this script's VMs that still exist.
leftover_vms() { gc compute instances list --filter="name~^${PREFIX}-" --format="value(name)"; }

cmd_collect() {
  local dest="$REPO/bench-results/$DICT-sharded/$RUN"
  mkdir -p "$dest"
  gc compute scp --zone="$ZONE" --tunnel-through-iap --quiet "$(bench_name):$RUN/*" "$dest/"
  for i in $(seq 0 $((N_SHARDS - 1))); do
    gc compute scp --zone="$ZONE" --tunnel-through-iap --quiet "$(shard_name "$i"):shard.log" "$dest/shard$i.log" || true
    if [[ "$DICT" == akd ]]; then
      remote "$(shard_name "$i")" "sudo du -sb /var/lib/kd-mysql | cut -f1" > "$dest/shard$i.mysql_bytes" || true
    fi
  done
  for vm in $(mask_vms); do
    gc compute scp --zone="$ZONE" --tunnel-through-iap --quiet "$vm:masking.log" "$dest/$vm.log" || true
  done
  log "collected into $dest"
}

cmd_status() {
  gc compute instances list --filter="name~^${PREFIX}-" --format="table(name,zone.basename(),machineType.basename(),status,networkInterfaces[0].networkIP)"
  gc compute regions describe "$REGION" --flatten=quotas --format="csv[no-heading](quotas.metric,quotas.limit,quotas.usage)" \
    | grep -E "^(CPUS|N2_CPUS|SSD_TOTAL_GB)," || true
}

cmd_down() {
  log "deleting VMs"
  local vms; vms="$(leftover_vms)"
  # shellcheck disable=SC2086
  [[ -z "$vms" ]] || gc compute instances delete $vms --zone="$ZONE" --quiet
  for fw in "$FW_SSH" "$FW_SHARD" "$FW_MASK" "$FW_CONTROL"; do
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
  masking-add) shift; cmd_masking_add "$@" ;;
  masking-remove) shift; cmd_masking_remove "$@" ;;
  status) cmd_status ;;
  down) cmd_down ;;
  *) sed -n '2,40p' "$0"; exit 1 ;;
esac
