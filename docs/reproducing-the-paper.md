# Reproducing the paper's measurements

Every number in the paper's evaluation (and the abstract and introduction,
which quote it) comes from one of four runs:

| Run | Paper | Script | Where | Results |
|---|---|---|---|---|
| Aegon large | §6.2, Table 2 | `scripts/large-run.sh` | 147 + 5 GCE VMs | `bench-results/aegon-sharded/planetary-*/` |
| Aegon medium | §6.3, Figure 5, Table 3 | `scripts/medium-run.sh aegon` | 10 + 5 GCE VMs | `bench-results/aegon-sharded/{size,scaleout}-*/` |
| AKD medium | §6.3, Figure 5, Table 3 | `scripts/medium-run.sh akd` | 10 + 5 GCE VMs | `bench-results/akd-sharded/{size,scaleout}-*/` |
| IronDict medium | §6.3, Figure 5, Table 3 | `scripts/medium-run.sh irondict` | 10 + 5 GCE VMs | `bench-results/irondict-sharded/{size,scaleout,storage}-*/` |

The paper also uses two facts about WhatsApp's workload (30 s epochs, about
700 key changes per second). These come from WhatsApp's public audit log,
not from a run of ours; `scripts/whatsapp-audit-log.py` recomputes them.

One script runs everything and prints the paper's numbers:

```bash
./reproduce.sh                                   # build, tests, the local check, WhatsApp's log
PROJECT=<gcp project> CONFIRM=yes ./reproduce.sh # ... and the four runs
./reproduce.sh numbers                           # the paper's numbers from the results there are
```

`./reproduce.sh numbers` runs `bench-results/plots/paper_numbers.py`, which
prints one line per quantity: the value the paper reports in its label and
the measured value after it, or `missing` and what it needs. It also writes
Figure 5's data and Table 3 (`eval_data.py`) to `bench-results/figures/`.

`./reproduce.sh check` (`scripts/local-cluster-check.sh`) runs each system
as a small sharded deployment on localhost and every phase of the runs end
to end, with the client verifying every proof. It takes a few minutes and
checks that everything works before spending money on the cloud.

## Prerequisites

**Workspace.** Linux on x86_64 with Rust (`rustup`; the toolchain is pinned
in `rust-toolchain.toml`), Python 3, `protoc` and git. This repository
builds against three others checked out next to it; one script clones them
at the commits the paper used and builds every binary:

```bash
git clone https://github.com/alireza-shirzad/aegon.git && cd aegon
git checkout aegon-standalone
scripts/setup-workspace.sh      # ../vkd, ../akd, ../irondict, then cargo build
```

Docker, for the local check's AKD (MySQL).

**The runs.** `gcloud`, logged in (`gcloud auth login`), and a Google Cloud
project with billing enabled (`PROJECT=...`, or the project `gcloud config
get-value project` prints). Quota is per project and region, and new
projects get far less than the large run needs, so request it first
(console: IAM & Admin > Quotas):

| Run | Region | INSTANCES | CPUS and N2_CPUS | SSD_TOTAL_GB |
|---|---|---|---|---|
| large | servers (`us-central1`) | 147 | 2,352 | 65,000 |
| medium | servers (`us-central1`) | 10 | 160 | 4,100 |
| either | clients (`us-east1`) | 5 | 10 | 100 |

`scripts/akd-cluster.sh up` checks these before creating anything and stops
if the project is short. Both run scripts can be rehearsed without creating
anything: `DRY_RUN=1 scripts/large-run.sh`, `DRY_RUN=1 scripts/medium-run.sh`.

## The deployments

All servers are `n2-standard-16` (16 vCPU, 64 GB, 500 GB pd-ssd) in
`us-central1-a`. The latency client is an `n2-standard-2` in `us-east1-b`
(about 35 ms away) that verifies every proof on one thread, and four
`n2-standard-2` load clients there drive the throughput sweeps.

**Large** (`large-run.sh`): Aegon with a true capacity of 2^32 labels at
alpha = 4, on 128 shards of 2^27 slots; one coordinator; one fast-forward
server that keeps every shard's IVC; and 17 masking servers that every
shard draws masking packages from (`MASKING=pool`), 147 instances in all.
Occupancies 1% to 10% of the label capacity (`FILLS`).

**Medium** (`medium-run.sh <system>`): the system behind the same sharding
layer (`kd_coordinator` over `kd_shard_server`s): eight shards and one
coordinator, plus Aegon's fast-forward server. Aegon's masking server runs
on each shard's own machine (`MASKING=local`), started once the shard's
setup is done. AKD's tree and Aegon's history records are in MySQL 8.4 on
the shard's machine; IronDict keeps its state in memory. Each medium run
has these parts, on one cluster:

1. `size-<system>-8shard-L{24,25,26}`: 2^24, 2^25, 2^26 labels at 1, 30, 60,
   90% occupancy. At 2^26 each shard has 2^25 slots, the size §6.3 quotes
   setup and key sizes at.
2. `scaleout-<system>-{2,4}shard-L{24,25}`: 2^23 labels per shard at 30%, on
   fewer shards (the 8-shard point is part 1 at 2^26).
3. IronDict only, `storage-irondict-8shard-L26`: IronDict keeping every
   epoch's randomized polynomial in MySQL (`IRON_STORE_ALL=true`) at 90%.

Every part ends with a storage-growth phase: 60 epochs of 10,000 key changes
each, reading every shard's memory and database after each epoch.

## Where each number comes from

### §6.2 Planetary scale: the large run

| Paper | Measured by | `paper_numbers.py large` line |
|---|---|---|
| 147 instances: 128 shards, 17 masking servers, coordinator, fast-forward server | the deployment | Deployment |
| Setup: median 3.3 min (max 3.6) per shard in parallel; 9.8 GB prover key; 1.2 MB verifier key | each shard's first start: `kd_shard_server` logs `setup ... s, prover key ... B, verifier key ... B` | Setup |
| 65,536 updates in 3.9 s (16,800/s); under 10% change across occupancies; each shard's 512 updates in about 0.5 s, the remaining 3.4 s at the coordinator | `kd_bench` publish sweep (`publish_bench`, with the slowest shard's time, `max_shard_ms`) at every occupancy | Publish |
| Migration at 18k labels/s over 2^20 labels | the first preload batch, 2^20 labels into the empty dictionary (`preload_batches`) | Migration |
| Table 2: server processing, client processing, client-facing delay (p50, p99) and proof size of a lookup, monitoring (history window 1), audit and fast-forward, at 1% and 10% | `kd_bench` lookup, history, audit and fast-forward samples | Table 2 at 1%, at 10% |
| 2,200 contact lookups/s with 17 masking servers, at every occupancy | `kd_bench` throughput sweep of value lookups from the load clients | Contact lookups/s |
| The fast-forward server folds every shard's epoch in about 5 s | `kd_ff_server` logs `global epoch ... folded on all N shards in ... ms` | Fast-forward server |

The deployment's price ($129/h, about $22 per million users per month) is
GCE's on-demand price of the 147 instances and their disks, not a measurement.

### §6.3 Comparison on eight shards: the three medium runs

"Part 1" is `size-*`, at 2^26 unless the row says otherwise.

| Paper | Measured by | `paper_numbers.py medium` line |
|---|---|---|
| Setup: 2.3 GB prover key and 1.2 MB verifier key per 2^25-slot shard; Aegon 2.5x faster than IronDict; 1.7 s for fast-forwarding | part 1: each shard's first start at 2^25 slots logs its setup and key sizes (`shard*.log`, only shards that computed their SRS count); the fast-forward server logs its own setup (`ff.log`) | Setup |
| Figure 5(a, b): lookup and monitoring latency and proof size by occupancy | part 1 | (figure data: `eval_data.py`); Lookup latency, Proof sizes |
| Figure 5(c): peak throughput on 2, 4, 8 shards | parts 2 and 1 | Shard scaling |
| Figure 5(d): latency at 2^24, 2^25, 2^26 | part 1 | (figure data) |
| Figure 5(e, f): audit time and download of a 100,000-update epoch | part 1, `audit_epochs` | Audit of a 100k-update epoch, Audit ratios |
| Figure 5(g): publish time by batch size at 90% | part 1, `publish_bench`, `audit_epochs`, preload | (figure data); IronDict / Aegon, AKD / Aegon |
| Figure 5(h): latency against throughput at 30% | part 1, `concurrency_sweep` | Peak throughput |
| Figure 5(i): storage per shard over a year of WhatsApp's 42,000 key changes per minute in 30 s epochs | the storage-growth phase of part 1 (Aegon, AKD) and part 3 (IronDict): the database's growth per key change (AKD), per retained change (Aegon, which keeps 5) and per epoch (IronDict), applied over days by `eval_data.py` (`storage_table`) | Storage-growth phase |
| Table 3: publish, latency, audit and peak throughput at 2^24 to 2^26, 90% | part 1 | Table 3 publish |
| Publish: 3–7x faster than IronDict, 1.7x than AKD at 90% (2.5x on small batches), Aegon +16% and IronDict 2.6x from 2^24 to 2^26 | part 1 | IronDict / Aegon, AKD / Aegon, Publish growth |
| Migration 1.4x faster than AKD and 4.7x than IronDict | part 1, all preloads | Migration rate |
| An epoch of 100 key changes: 70 ms (Aegon), 111 ms (AKD), 1.8 s (IronDict) | part 1: 100 sampled labels change value in each of 9 epochs before the last preload batch (`history_updates_publish_ms_total`) | Epoch of 100 key changes |
| Monitoring: AKD 40x and IronDict 1.5x Aegon's throughput; a monitor costs about 3x a lookup | part 1, `history_concurrency_sweep` | Peak throughput |
| Audit: 8.7 ms and 2.1 KB; 9–11x faster than IronDict with a 25–27x smaller download; 340–1,100x faster than AKD with a 25,000–69,000x smaller download | part 1 | Audit ratios |
| Memory at 90%: Aegon 10.6 GB, AKD 1.8x, IronDict 1.6x (peak 26 GB) | part 1, shard memory readings | Shard memory |
| Aegon's database at 90% of 2^26: 126 GB per shard, about 17 KB per label | part 1, MySQL size per shard | Aegon database |
| Fast-forwarding: fold 0.32 s on the fast-forward server with the 8 shards folding at once, compress 2.4 s, 10.8 KB, client verification 0.37 s | part 1, 90% (`fast_forward`) | Fast-forward on eight shards |
| The audit of one shard's epoch, about 1.0 ms (so a fast-forward verification costs about 370 of them; a month of 30 s epochs, about 1.5 min, 240x) | part 1, 90%: the client's audit of all eight shards' epochs on one thread (`audit` samples), per shard | Audit of one shard's epoch |
| IronDict's kept epoch: 40 B per label, 170 GB per epoch at 2^32 labels | part 3: the database's growth per epoch over the storage-growth phase, per label on the shard | IronDict's kept epoch |

### WhatsApp's workload (public data)

| Paper | Measured by | `paper_numbers.py whatsapp` line |
|---|---|---|
| 30 s epochs | publication times of consecutive epochs in WhatsApp's public audit-proof log | Epoch interval |
| About 700 updates/s on average, under 1,000 in the busiest hour | one epoch's audit proof per hour over a day, its inserted leaves less stale markers | Updates/s |

### Derived from the measurements

These are arithmetic on measured values, stated as such in the paper:

- 66 hours to migrate 2^32 labels: 2^32 / the large run's migration rate.
- IronDict needs about 1,024 shards for 30 s epochs at 2^32 labels: Table 3's
  publish time by shard size.
- Weekly monitoring by 2^32 clients, about 7,100 requests/s; a label
  changes about every 70 days at WhatsApp's rate: 2^32 and the WhatsApp
  workload.

## Running

```bash
./reproduce.sh check                         # everything works, on localhost (minutes)
python3 scripts/whatsapp-audit-log.py        # WhatsApp's public log (one proof per sampled hour)

# The medium runs, one system after the other (each creates and deletes its
# VMs; DRY_RUN=1 prints the steps):
PROJECT=<project> CONFIRM=yes scripts/medium-run.sh       # or: aegon | akd | irondict

# The large run (147 n2-standard-16 for several hours, about $129/h):
PROJECT=<project> CONFIRM=yes scripts/large-run.sh

# The paper's numbers:
./reproduce.sh numbers
```

Both run scripts collect results and tear their VMs down at the end and on
failure (`KEEP=1` leaves the large cluster up). If a script is interrupted,
`scripts/akd-cluster.sh status` lists anything still running and
`scripts/akd-cluster.sh down` deletes it.
