#!/usr/bin/env bash
# The paper's single-machine measurements, each written to
# bench-results/local/<name>.txt (bench-results/plots/paper_numbers.py local
# prints the paper's numbers from them):
#
#   ff-cost.txt          Fast-forwarding (Section 6.3): fold one shard's epoch
#                        with 8 chains folding at once, compress, proof size,
#                        client verification, native per-epoch audit
#                        (aegon/examples/ff_cost.rs; independent of the shard
#                        size, so 2^16 slots measure it)
#   setup-aegon.txt      Setup (Section 6.3): one 2^25-slot shard's setup (twice), its
#   setup-irondict.txt   verifier key, IronDict's prover key, and Aegon's
#                        fast-forward setup, each system in its own process
#                        (kd_bench/examples/setup_compare.rs)
#   iron-retain-mysql.txt  IronDict keeping every epoch's randomized
#                        polynomial in MySQL at 90% of 2^25 slots: bytes per
#                        label per epoch (kd_bench/examples/iron_retain.rs),
#                        the per-epoch cost behind Figure 5(i)'s IronDict line
#
# Run on the paper's server machine type (n2-standard-16, 64 GB): the 2^25
# setups need most of its memory. iron-retain needs Docker (it starts a
# MySQL 8.4 container on port 3307 and removes it afterwards).
#
# Usage: scripts/local-benchmarks.sh [ff setup iron]   (default: all)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=bench-results/local
mkdir -p "$OUT"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

run_ff() {
  log "fast-forward costs (ff_cost 16 12)"
  cargo run --release -q -p aegon --features ivc_audit --example ff_cost -- 16 12 | tee "$OUT/ff-cost.txt"
}

# Twice each, alternating; paper_numbers.py averages them.
run_setup() {
  : > "$OUT/setup-aegon.txt"; : > "$OUT/setup-irondict.txt"
  for rep in 1 2; do
    log "setup at 2^25 slots ($rep/2): Aegon (SRS computed, not cached)"
    AEGON_SRS_CACHE=/proc/no-cache cargo run --release -q -p kd_bench --example setup_compare -- aegon 25 \
      | tee -a "$OUT/setup-aegon.txt"
    log "setup at 2^25 slots ($rep/2): IronDict"
    cargo run --release -q -p kd_bench --example setup_compare -- irondict 25 | tee -a "$OUT/setup-irondict.txt"
  done
}

run_iron() {
  command -v docker >/dev/null || { echo "iron: needs docker" >&2; return 1; }
  log "IronDict epochs in MySQL (iron_retain 25 0.9 8 10000 mysql)"
  docker rm -f kd-iron-mysql >/dev/null 2>&1 || true
  docker run -d --name kd-iron-mysql -p 3307:3306 -e MYSQL_ROOT_PASSWORD=example mysql:8.4 \
    --mysql-native-password=ON --max-allowed-packet=64M >/dev/null
  until docker exec kd-iron-mysql mysqladmin -h127.0.0.1 --protocol=tcp -uroot -pexample ping 2>/dev/null | grep -q alive; do sleep 2; done
  cargo run --release -q -p kd_bench --example iron_retain -- 25 0.9 8 10000 mysql \
    --mysql-port 3307 --mysql-db iron_retain | tee "$OUT/iron-retain-mysql.txt"
  docker rm -f kd-iron-mysql >/dev/null
}

for b in ${@:-ff setup iron}; do
  case "$b" in
    ff) run_ff ;;
    setup) run_setup ;;
    iron) run_iron ;;
    *) echo "unknown benchmark $b (ff, setup, iron)" >&2; exit 1 ;;
  esac
done
python3 bench-results/plots/paper_numbers.py local
