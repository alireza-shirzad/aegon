# Reproducing the paper's measurements

Every number in the paper's evaluation (and the abstract and introduction,
which quote it) comes from one of four benchmarks. Each has one script, and
one more script prints the paper's numbers from their results:

| Benchmark | Script | Where | Results |
|---|---|---|---|
| Planetary scale (§6.2, Table 2) | `scripts/planetary-run.sh` | 147 + 5 GCE VMs | `bench-results/aegon-sharded/planetary-*/` |
| Comparison on eight shards (§6.3, Figure 5, Table 3) | `scripts/scaling-runs.sh` | 10 + 5 GCE VMs per system | `bench-results/{aegon,akd,irondict}-sharded/{size,scaleout,storage}-*/` |
| Single-machine costs (setup, fast-forwarding, IronDict epochs) | `scripts/local-benchmarks.sh` | one 16-vCPU, 64 GB machine | `bench-results/local/*.txt` |
| WhatsApp's workload (epoch length, updates/s) | `scripts/whatsapp-audit-log.py` | any machine with internet access | `bench-results/whatsapp/audit-log.json` |

Then:

```bash
python3 bench-results/plots/paper_numbers.py          # every number, by section
python3 bench-results/plots/eval_data.py \
    --out <paper>/figures/eval                        # Figure 5's data and Table 3
```

`paper_numbers.py` prints one line per quantity, with the value the paper
reports in its label and the measured value after it. A quantity whose run
is missing prints `missing` and what it needs.

## Prerequisites

**Workspace.** Linux on x86_64 with Rust (`rustup`; the toolchain is pinned
in `rust-toolchain.toml`), Python 3 and git. This repository builds against
three others checked out next to it; one script clones them at the commits
the paper used and builds every binary:

```bash
git clone https://github.com/alireza-shirzad/aegon.git && cd aegon
git checkout aegon-standalone
scripts/setup-workspace.sh      # ../vkd, ../akd, ../irondict, then cargo build
```

**Single-machine benchmarks.** A 16-vCPU machine with 64 GB of memory (the
2^25 setups need most of it); Docker for `local-benchmarks.sh iron`.

**Cluster benchmarks.** `gcloud`, logged in (`gcloud auth login`), and a
Google Cloud project with billing enabled (`PROJECT=...`, or the project
`gcloud config get-value project` prints). Quota is per project and region,
and new projects get far less than the planetary run needs, so request it
first (console: IAM & Admin > Quotas):

| Run | Region | INSTANCES | CPUS and N2_CPUS | SSD_TOTAL_GB |
|---|---|---|---|---|
| `planetary-run.sh` | servers (`us-central1`) | 147 | 2,352 | 65,000 |
| `scaling-runs.sh` | servers (`us-central1`) | 10 | 160 | 4,100 |
| either | clients (`us-east1`) | 5 | 10 | 100 |

`scripts/akd-cluster.sh up` checks these before creating anything and stops
if the project is short. Both cluster scripts can be rehearsed without
creating anything: `DRY_RUN=1 scripts/planetary-run.sh`,
`DRY_RUN=1 scripts/scaling-runs.sh`.

## The deployments

All servers are `n2-standard-16` (16 vCPU, 64 GB, 500 GB pd-ssd) in
`us-central1-a`. The latency client is an `n2-standard-2` in `us-east1-b`
(about 35 ms away) that verifies every proof on one thread, and four
`n2-standard-2` load clients there drive the throughput sweeps.

**Planetary** (`planetary-run.sh`): Aegon with a true capacity of 2^32
labels at alpha = 4, on 128 shards of 2^27 slots; one coordinator; one
fast-forward server that keeps every shard's IVC; and 17 masking servers
that every shard draws masking packages from (`MASKING=pool`), 147
instances in all. Occupancies 1% to 10% of the label capacity (`FILLS`).

**Comparison** (`scaling-runs.sh`): each system behind the same sharding
layer (`kd_coordinator` over `kd_shard_server`s): eight shards and one
coordinator, plus Aegon's fast-forward server. Aegon's masking server runs
on each shard's own machine (`MASKING=local`). AKD's tree and Aegon's
history records are in MySQL 8.4 on the shard's machine; IronDict keeps its
state in memory. Runs:

1. `size-<dict>-8shard-L{24,25,26}`: 2^24, 2^25, 2^26 labels at 1, 30, 60,
   90% occupancy.
2. `scaleout-<dict>-{2,4}shard-L{24,25}`: 2^23 labels per shard at 30%, on
   fewer shards (the 8-shard point is run 1 at 2^26).
3. `storage-irondict-8shard-L26`: IronDict keeping every epoch's randomized
   polynomial in MySQL (`IRON_STORE_ALL=true`) at 90%.

Every run ends with a storage-growth phase: 60 epochs of 10,000 key changes
each, reading every shard's memory and database after each epoch.

## Where each number comes from

### §6.2 Planetary scale

| Paper | Measured by | `paper_numbers.py planetary` line |
|---|---|---|
| 147 instances: 128 shards, 17 masking servers, coordinator, fast-forward server | the deployment (`planetary-run.sh`) | Deployment |
| Setup: median 3.3 min (max 3.6) per shard in parallel; 9.8 GB prover key; 1.2 MB verifier key | each shard's first start: `kd_shard_server` logs `setup ... s, prover key ... B, verifier key ... B` | Setup |
| 65,536 updates in 3.9 s (16,800/s); under 10% change across occupancies; each shard's 512 updates in about 0.5 s, the remaining 3.4 s at the coordinator | `kd_bench` publish sweep (`publish_bench`, with the slowest shard's time, `max_shard_ms`) at every occupancy | Publish |
| Migration at 18k labels/s over 2^20 labels; about 66 h for 2^32 at that rate | the first preload batch, 2^20 labels into the empty dictionary (`preload_batches`) | Migration |
| Table 2: server processing, client processing, client-facing delay (p50, p99) and proof size of a lookup, monitoring (history window 1), audit and fast-forward, at 1% and 10% | `kd_bench` lookup, history, audit and fast-forward samples | Table 2 at 1%, at 10% |
| 2,200 contact lookups/s with 17 masking servers, at every occupancy | `kd_bench` throughput sweep of value lookups from the load clients | Contact lookups/s |
| The fast-forward server folds every shard's epoch in about 5 s | `kd_ff_server` logs `global epoch ... folded on all N shards in ... ms` | Fast-forward server |

The deployment's price ($129/h, about $22 per million users per month) is
GCE's on-demand price of the 147 instances and their disks, not a measurement.

### §6.3 Comparison on eight shards

| Paper | Measured by | `paper_numbers.py comparison` line |
|---|---|---|
| Figure 5(a, b): lookup and monitoring latency and proof size by occupancy | run 1, 2^26 | (figure data: `eval_data.py`); Lookup latency, Proof sizes |
| Figure 5(c): peak throughput on 2, 4, 8 shards | runs 2 and 1 | Shard scaling |
| Figure 5(d): latency at 2^24, 2^25, 2^26 | run 1 | (figure data) |
| Figure 5(e, f): audit time and download of a 100,000-update epoch | run 1, `audit_epochs` | Audit of a 100k-update epoch, Audit ratios |
| Figure 5(g): publish time by batch size at 90% | run 1, `publish_bench`, `audit_epochs`, preload | (figure data); IronDict / Aegon, AKD / Aegon |
| Figure 5(h): latency against throughput at 30% | run 1, `concurrency_sweep` | Peak throughput |
| Figure 5(i): storage per shard over a year of WhatsApp's 42,000 key changes per minute in 30 s epochs | the storage-growth phase of run 1 (Aegon, AKD) and run 3 (IronDict): the database's growth per key change (AKD), per retained change (Aegon, which keeps 5) and per epoch (IronDict), applied over days by `eval_data.py` (`storage_table`) | Storage-growth phase |
| Table 3: publish, latency, audit and peak throughput at 2^24 to 2^26, 90% | run 1 | Table 3 publish |
| Publish: 3–7x faster than IronDict, 1.7x than AKD at 90% (2.5x on small batches), Aegon +16% and IronDict 2.6x from 2^24 to 2^26 | run 1 | IronDict / Aegon, AKD / Aegon, Publish growth |
| Migration 1.4x faster than AKD and 4.7x than IronDict | run 1, all preloads | Migration rate |
| An epoch of 100 key changes: 70 ms (Aegon), 111 ms (AKD), 1.8 s (IronDict) | run 1: 100 sampled labels change value in each of 9 epochs before the last preload batch (`history_updates_publish_ms_total`) | Epoch of 100 key changes |
| Monitoring: AKD 40x and IronDict 1.5x Aegon's throughput; a monitor costs about 3x a lookup | run 1, `history_concurrency_sweep` | Peak throughput |
| Audit: 8.7 ms and 2.1 KB; 9–11x faster than IronDict with a 25–27x smaller download; 340–1,100x faster than AKD with a 25,000–69,000x smaller download | run 1 | Audit ratios |
| Memory at 90%: Aegon 10.6 GB, AKD 1.8x, IronDict 1.6x (peak 26 GB) | run 1, shard memory readings | Shard memory |
| Aegon's database at 90% of 2^26: 126 GB per shard, about 17 KB per label | run 1, MySQL size per shard | Aegon database |
| Fast-forwarding: fold 0.32 s on the fast-forward server with the 8 shards folding at once, compress 2.4 s, 10.8 KB, client verification 0.37 s | run 1, 2^26, 90% (`fast_forward`) | Fast-forward on eight shards |
| A native audit of one shard's epoch: 1.3 ms (so a fast-forward verification costs about 290 of them; a month of 30 s epochs, about 1.9 min) | `local-benchmarks.sh ff` (`ff_cost`) | `local`: Fast-forward, single machine |
| Setup: 2.3 GB prover key and 1.2 MB verifier key at 2^25 slots; Aegon 2.5x faster than IronDict; 1.7 s for fast-forwarding | `local-benchmarks.sh setup` (`setup_compare`) | `local`: Setup |
| IronDict's epoch: 40 B per label | `local-benchmarks.sh iron` (`iron_retain`) | `local`: IronDict epoch |

### WhatsApp's workload

| Paper | Measured by | `paper_numbers.py whatsapp` line |
|---|---|---|
| 30 s epochs | publication times of consecutive epochs in WhatsApp's public audit-proof log | Epoch interval |
| About 700 updates/s on average, under 1,000 in the busiest hour | one epoch's audit proof per hour over a day, its inserted leaves less stale markers | Updates/s |

### Derived from the measurements

These are arithmetic on measured values, stated as such in the paper:

- 66 hours to migrate 2^32 labels: 2^32 / the migration rate.
- IronDict needs about 1,024 shards for 30 s epochs at 2^32 labels: Table 3's
  publish time by shard size.
- 170 GB per IronDict epoch at 2^32 labels: 40 B per label (`iron`) x 2^32.
- Weekly monitoring by 2^32 clients, about 7,100 requests/s; a label
  changes about every 70 days at WhatsApp's rate: 2^32 and the WhatsApp
  workload.

## Running

```bash
# Single machine (minutes to an hour; the 2^25 setups need ~60 GB):
scripts/local-benchmarks.sh                  # or: ff | setup | iron

# WhatsApp's public log (downloads one proof per sampled hour):
python3 scripts/whatsapp-audit-log.py

# Comparison on eight shards, one system after the other (creates and
# deletes its VMs; DRY_RUN=1 prints the steps):
PROJECT=<project> scripts/scaling-runs.sh    # or: aegon | akd | irondict

# Planetary scale (147 n2-standard-16 for several hours, about $129/h):
PROJECT=<project> CONFIRM=yes scripts/planetary-run.sh

# The paper's numbers:
python3 bench-results/plots/paper_numbers.py
```

Both cluster scripts collect results and tear their VMs down at the end and
on failure (`KEEP=1` leaves the planetary cluster up). If a script is
interrupted, `scripts/akd-cluster.sh status` lists anything still running
and `scripts/akd-cluster.sh down` deletes it.
