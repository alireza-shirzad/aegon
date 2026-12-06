# kd_bench

Benchmarks WhatsApp's AKD unsharded and sharded (through `sharded_kd`), with
MySQL storage as in WhatsApp's deployment, and IronDict sharded the same way.

- `kd_shard_server`: one shard served over gRPC (optional TLS, see
  `docs/deployment.md`): `--dict akd`, an
  `akd::Directory` over a MySQL on the same machine; `--dict irondict`, an
  in-memory IronDict dictionary (`--log-capacity`, SRS `--seed`); or
  `--dict aegon`, an Aegon dictionary in memory whose history records go to
  one database on the same machine (`--history-store rocksdb`, the default;
  `mysql`, `file` or `memory` otherwise; see `docs/deployment.md`).
- `kd_bench`: the workload of the original `akd_compat_bench`. Per fill
  level: preload, 100 lookup + key-history samples, 100 audit samples of the
  last epoch, publish latency at several batch sizes, and throughput sweeps
  over concurrency: lookups, then history queries (`--throughput-kinds`,
  default `value,history`).
  - `--mode unsharded`: one AKD in this process over MySQL (the original baseline).
  - `--mode sharded --dict akd|irondict|aegon --coordinator host:port
    --n-shards N`: the client. It drives a `kd_coordinator` over gRPC and
    verifies every proof, as clients and auditors would. It builds its
    verification parameters from public information: AKD's VRF key,
    IronDict's SRS from the same `--iron-seed`, and Aegon's SRS and slot-VRF
    key (`--slot-vrf-pk`). It decodes and verifies on `--client-threads`
    threads (default 1: the size of its global rayon pool, which also caps
    the pools multi-scalar multiplications build). With `--load-clients
    host:port,...` the load clients alone run the throughput sweep.
  - `--mode load --dict D --coordinator host:port`: a load client on its
    own machine. It serves a load-control gRPC service
    (`proto/load.proto`, `--load-listen`, default 0.0.0.0:7600) and runs
    its share of each throughput level when the main client asks. It
    decodes replies but does not verify, so it loads no parameters.
- `kd_coordinator`: the coordinator on its own machine, a
  `sharded_kd::ShardedDirectory` over the shards (`--shards host:port,...`)
  served over gRPC (`sharded_kd::coordinator`). It routes labels, fans
  publishes out, keeps the vector commitment and assembles sharded proofs.
  It never verifies, so it loads no SRS.
  With `--fast-forward-server host:port` (Aegon) it gets fast-forward
  proofs from a `kd_ff_server` instead of from the shards.
- `kd_ff_server`: Aegon fast-forward on its own machine. It follows the
  coordinator's published commitments (`--coordinator`), keeps one IVC per
  shard (a fold worker thread each) and serves the `FastForwardProver`
  gRPC service (`--listen`, default 0.0.0.0:7600). An epoch's fold reads
  only public data, so it holds no secrets. The shards then run with
  `--ivc false`. `--log-capacity`, `--kzh-k` and `--zk` must match the
  shards'. Start it on a fresh deployment (it folds from each shard's
  genesis).

Labels are immutable: a label is never renamed, deleted or re-registered;
only its value changes. Every directory gets the same workload. Before each
level's last preload batch, the labels to be sampled get `--history-updates`
(default 1) value updates, one publish each
(`history_updates_publish_ms_total`): by default a label's value changes
once after registration, and never again. The audited epoch is still the
last preload batch. Labels are sampled from those registered before a
level's last batch, so a level preloaded in one batch is split in two.

History queries use a window of `--history-window` (default 1) changes:

- AKD: the last `--history-window` versions (`HistoryParams::MostRecent`).
- Aegon: the last `--history-window` value changes. The shards must keep at
  least that many (`kd_shard_server --history-changes`, default 1 for the
  benchmark; `scripts/akd-cluster.sh` passes `HISTORY_CHANGES` to both).
- IronDict has no per-label change history; its query is the self-audit
  "unchanged since the shard's previous epoch" (two openings whatever the
  start epoch).

The window of 1 is for comparison with IronDict, whose history covers only
the last epoch. Aegon's library default is 5 (the paper's window); to
measure it, run the shards with `--history-changes 5` and the benchmark
with `--history-window 5 --history-updates 4`.

## Output

The JSON schema of `bench-results/akd-mysql/*.json` (nothing removed), plus:

| Field | Meaning |
| :--- | :--- |
| `verify_lookup_{value,history}_ns` | client verification only |
| `client_e2e_lookup_{value,history}_ns` | total time the client waits: from building the request to a verified proof; equals `rtt_*` + `client_processing_*` |
| `rtt_lookup_{value,history}_ns` | round trip: from sending the request to having the reply (network, gRPC framing, and the coordinator's time); the network's share is `rtt` − `coordinator` |
| `client_processing_lookup_{value,history}_ns` | the client's own work: encoding the request, decoding the proof and verifying it |
| `audit_verify_ns` | auditor verification of one epoch, on one thread (AKD's verifier would otherwise use every core) |
| `shard_server_{value,history}_ns` | sharded: the shard's own proving time |
| `shard_overhead_bytes`, `akd_*_proof_bytes` | sharded: bytes added by sharding, and the directory's own proofs (named for AKD; IronDict's for IronDict) |
| `audit_epoch_updates`, `audit_shards` | size of the audited epoch. The `audit` phase audits the level's last preload epoch, whose size is whatever the preload leaves over |
| `audit_epochs[]` | fixed-size audit epochs (`--audit-epoch-sizes`, default `10000,100000`; `--audit-epoch-samples`, default 10): at the end of the level, after every other measurement, one epoch of that many new labels per size, then its audits. Each has `updates`, `publish_ms`, `publish_slowest_shard_parts`, and `samples` (as `audit.samples`). Later levels preload up to their fill, so they are unaffected; a size that would fill the directory past 95% is skipped |
| `verify_ok`, `audit_verify_ok` | every proof is checked |
| spreads | every repeated measurement reports a spread for error bars from a single run: `n`, `min`, `p25`, `p50`, `p75`, `p90`, `p99`, `max`, `mean`, `stdev` (population). Besides `lookup.summary` and `history_depths.summary`: `audit.summary` (`server_fetch_ms`, `invariance_ms`, `rtt_ms`, `verify_ms`, `client_processing_ms`, `proof_bytes`), `audit_epochs[].summary` (the same), `publish_bench.summary[]` (per batch size, `ms` and `max_shard_ms`; `--publish-samples-per-batch`, default 10), `fast_forward.compress.ms`, `fast_forward.cached.ms`, `fast_forward.verify_ms`, `fast_forward.client_e2e_ms` |
| `lookup.summary` | the level's sampled lookups (`value`) and history queries (`history`): the spread (below), in ms, of `total_ms`, `rtt_ms`, `client_processing_ms`, `verify_ms`, `coordinator_ms`, `shard_server_ms`. With the default 100 samples per level, p99 is the second-largest sample |
| `concurrency_sweep`, `history_concurrency_sweep` | throughput over concurrency for lookups and for history queries (`--history-window` most recent changes): per concurrency `qps`, `latency_ms_p50`/`p90`/`p99`, `latency_ms` (spread), `qps_per_second` (spread of the requests finished in each whole second of the window, all clients together), `server_cpu` (sharded: each shard machine's CPU use over the measurement window, percent of all its cores, the whole machine (`machine_pct`, MySQL and masking servers included) and the shard server alone (`process_pct`), with the mean and max over shards, and the coordinator's; read from cumulative counters when the window opens and closes, one small RPC each, which resets nothing), `errors`, and each client's share. Server throughput: the load clients decode replies but do not verify them |

### Network, bulletin board and resources

None of these is measured inside a timed operation: byte counters are read
before and after a publish, commitment sizes after it returns, and shard
statistics once per level after every timed phase.

| Field | Meaning |
| :--- | :--- |
| `publish_bench.batches[].samples_bytes_to_shards`, `samples_bytes_from_shards` | coordinator-shard traffic of each sample publish (frames included) |
| `publish_bench.batches[].board_top_bytes`, `samples_board_shard_commitments_bytes` | what the epoch posts to the bulletin board: the top commitment (epoch and digest, 40 B) and every shard's commitment; `total_commit_bytes` is their sum (unsharded: AKD's root commitment) |
| `preload_traffic`, `history_updates_traffic` | the same totals over a level's preload publishes and history-update publishes: `epochs`, `to_shards_bytes`, `from_shards_bytes`, `board_bytes`, and `slowest_shard_parts_ns` (each epoch's slowest shard's publish time by part, summed) |
| `publish_bench.batches[].samples_slowest_shard_parts` | per sample, the slowest shard's publish time by part, as the shard reports it. Aegon: `publish.commit_ns` (data commitments), `publish.rand_update_ns` (audit chains: Fiat-Shamir scalars and `rand += r·Δ`), `publish.audit_proof_ns` (re-randomising `rand_value` and its Schnorr proof), `publish.history_open_ns`, `publish.history_record_ns`. IronDict: `publish.commit_ns`, `publish.rand_update_ns`, `publish.audit_proof_ns` (the registration zerocheck and its opening), `publish.history_snapshot_ns`. AKD reports none: it builds its audit proof when asked (the audit's `audit_invariance_ns`). Aegon's IVC fold runs off the publish path and is not included |
| `memory[]`, `setup_memory` | memory per phase of the level (`preload`, `lookup`, `audit`, `fast_forward`, `publish_bench`, `throughput`, `throughput_history`, `audit_epochs`; each throughput sweep is its own phase, so per-shard counters such as `masking.servers_packages_waited` can be told apart by kind), read between phases; `setup_memory` covers start-up to the first level. Each has `shards[]` (every shard's statistics, as `shard_stats`; for a shard with a MySQL (AKD, and Aegon with `--history-store mysql`) also `mysql_bytes` and MySQL's buffer-pool activity since the previous reading: `mysql.window_bp_read_requests`, `mysql.window_bp_disk_reads`, `mysql.window_data_read_bytes` and `mysql.window_hit_pct`, the share of page reads served from memory, from cumulative counters `mysql.bp_*` read with one `SHOW GLOBAL STATUS` between phases) and `coordinator` (this process), and with fast-forward on its own server (`kd_ff_server`) `fast_forward_server` (that process and its machine, the same memory fields). The memory fields cover the window since the previous reading: `window_peak_rss_kb` (the process's exact peak, from the kernel's counter, reset each reading), `window_peak_machine_used_kb` and `window_min_machine_available_kb` (the machine as a whole, MySQL and masking servers included, sampled once a second); plus `rss_kb`, `peak_rss_kb` (over the run), `machine_total_kb`, `machine_used_kb`, `peak_machine_used_kb`, `min_machine_available_kb`. Unsharded, the directory's memory is the coordinator's. The sampler reads one small file a second (about 7 µs) and a reading costs microseconds, between timed phases |
| `shard_stats[]` | per shard, at the end of the level (the last throughput reading): the memory fields above; AKD: `mysql_bytes` (data and indexes, from `information_schema`, which InnoDB refreshes periodically); Aegon: `history_bytes` (the history database's size: RocksDB's directory, MySQL's table after `ANALYZE TABLE`, or the file), `labels`, `epoch`, and `masking.*` |
| `masking.remote_packages`, `remote_fetch_ns`, `remote_bytes` | packages from masking servers: count, total wait, total size |
| `masking.inline_packages`, `inline_ns` | packages the shard built itself: count, total build time |
| `masking.servers_packages_built`, `servers_build_ns` | what the attached masking servers built in total (a server shared by several shards is reported by each) |
| `masking.servers_packages_served`, `servers_packages_waited`, `servers_wait_ns` | packages the attached masking servers handed out, how many of those requests found the queue empty, and the total time they waited for one to be built (cumulative; difference consecutive phases for one phase) |

### History depths (AKD and Aegon, sharded)

`history_depths.samples[]` has one query per sampled label per depth in
`--history-depths` (default `1`): `entries`, `complete`,
`total_ns` (= `rtt_ns` + `client_processing_ns`, as for lookups),
`coordinator_ns`, `shard_server_ns`, `verify_ns`, `bytes`, and the
breakdown below. `history_depths.summary` gives per depth the number
verified, the medians, and p50/p90/p99/max (ms) of `total_ms`, `rtt_ms`,
`client_processing_ms`, `verify_ms`, `coordinator_ms` and
`shard_server_ms`. AKD's `full` is `HistoryParams::Complete`, and
its `complete` is null. For Aegon, a depth beyond what the shards keep fails
with "not retained" unless the label's history is shorter; to measure, e.g.,
depth 10, start the shards with `--history-changes 10` and run with
`--history-updates 9`.

### Aegon fast-forward

A shard compresses its IVC proof once per epoch, on the first request, and
serves later requests at that epoch from cache. Each sample records
`cached` and `compress_ns` (the shard's compression time, 0 on a cache hit);
`fast_forward.compress` and `fast_forward.cached` give the count and median
time of each kind. A level has at most one uncached sample per shard.

Where the IVC runs: in each shard (`kd_shard_server --ivc true`), or on a
separate `kd_ff_server` (`scripts/akd-cluster.sh` with `FF_SERVER=true`,
the default), which leaves the shards' CPUs to publishes and lookups.
Either way, a sample's `shard_server_ns` and `compress_ns` are the time on
whichever machine proved it.

Folding each epoch into a shard's IVC runs on a background worker, fed by
publishes (or, on `kd_ff_server`, by the commitments it follows), so
publish times exclude it. Each sample also records the shard's
fold time for that epoch (`fold_ns`), how long the request waited for that
fold (`wait_fold_ns`), the backlog of unfolded epochs (`fold_backlog`), and
the median and max fold time over the shard's recent epochs
(`folds`, `fold_median_ns`, `fold_max_ns`).

### Aegon cost breakdowns

Each Aegon lookup sample also has `lookup_breakdown` and `history_breakdown`,
maps from part to number. `server_*` times are the shard's own proving time
for that part; `verify_ns` is the client's verification of that part alone;
`bytes` is that part's share of the proof.

`lookup_breakdown`:

| Key | Meaning |
| :--- | :--- |
| `label.server_vrf_ns`, `label.server_open_ns` | label part: slot-VRF proof and `index` opening at each probe |
| `label.verify_ns`, `label.bytes`, `label.probes` | client check of the probe walk; its size; number of probes |
| `value.server_open_ns` | value part: the hiding `value` opening (masking included) |
| `value.verify_ns`, `value.bytes`, `value.data_bytes` | client check of the value opening; its size; the value itself |

`history_breakdown` (the last 5 value changes and the label's one change,
its registration):

| Key | Meaning |
| :--- | :--- |
| `lookup.*` | the lookup at the current epoch the history embeds, keys as above |
| `server_record_read_ns` | reading the label's history record |
| `label.server_open_ns` | label history: `rand_index` opened now at each probe (the registration openings are stored) |
| `label.verify_ns`, `label.bytes`, `label.openings` | client check of the registration proof; its size; number of openings |
| `value.server_mask_open_ns` | value history: masking the stored openings of each change, and opening `rand_value` now |
| `value.verify_ns`, `value.bytes`, `value.changes` | client check of the changes; their size; number of changes |

The parts' verify times add up to about the whole proof's (`verify_*_ns`,
which also covers the sharding layer); the parts are verified a second time,
separately, to time them.

Legacy fields keep their original meaning: `client_lookup_*_ns` is the
server call only, and `audit_invariance_ns` is audit-proof *generation*.

In sharded mode, `server_lookup_*_ns` is what the client observes (the
client-coordinator round trip included). `coordinator_*_ns` is the
coordinator's time to answer (routing, the VC opening, and the
coordinator-shard round trip), and `shard_server_*_ns` is the shard's
proving alone. Each comes back with its own reply, so the split is exact
under concurrency. `audit_invariance_ns` is the slowest shard's proving
time (shards prove in parallel); `server_fetch_ns` adds collecting the
proofs over the network. Audit and fast-forward samples also carry
`rtt_ns`, `client_processing_ns` (decoding and verification) and
`client_e2e_ns`; for audits these leave out building the auditor from the
board between the two. Throughput latencies are round trips plus decoding,
with no verification (the client machine would bound them otherwise).
The memory entries per phase are `shards`,
`coordinator` and `client`.
`*_lookup_*_bytes` are what the client receives (sharded: including the
sharding overhead and framing); `akd_*_proof_bytes` are the bare AKD proofs
(bincode), comparable across modes.

Throughput: a request counts only if it starts after the warmup and finishes
inside the measurement window. (The original harness included warmup
requests in its latency percentiles.) With `--load-clients`, each level's
concurrency is split evenly over the load clients (this client runs none), which
start together with the same warmup and window. `qps` is the sum of each
client's requests over its own window, and the percentiles are over every
client's requests. `clients[]` gives each client's share (`client`,
`concurrency`, `n_requests`, `errors`, `window_s`, `qps`, `cpu_pct`: its
machine's CPU use over the window, percent of all cores), and
`client_bound` is true if any client was above 85%: the level may then
measure the clients rather than the servers.

## Running

Locally:

```bash
docker run -d --name kdb-mysql -p 127.0.0.1:3307:3306 -e MYSQL_ROOT_PASSWORD=example mysql:8.4 --mysql-native-password=ON
cargo build --release -p kd_bench
target/release/kd_shard_server --listen 127.0.0.1:7001 --mysql-port 3307 --mysql-db akd_s1 --reset &
target/release/kd_shard_server --listen 127.0.0.1:7002 --mysql-port 3307 --mysql-db akd_s2 --reset &
target/release/kd_coordinator --listen 127.0.0.1:7500 --shards 127.0.0.1:7001,127.0.0.1:7002 &
target/release/kd_bench --mode sharded --coordinator 127.0.0.1:7500 --n-shards 2 \
  --true-log-capacity 14 --fill-percents 1,10 --publish-batch-size 512 --output out.json
```

On GCE, see `scripts/akd-cluster.sh` (`up`, `deploy`, `start`, `run`, `progress`, `collect`, `down`;
`DICT=irondict` for IronDict).

The MySQL backend in `src/mysql/` is vendored from facebook/akd's examples
(v0.13.0, MIT/Apache-2.0).
