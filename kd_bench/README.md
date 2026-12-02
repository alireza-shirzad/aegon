# kd_bench

Benchmarks WhatsApp's AKD unsharded and sharded (through `sharded_kd`), with
MySQL storage as in WhatsApp's deployment, and IronDict sharded the same way.

- `kd_shard_server`: one shard served over TCP: `--dict akd`, an
  `akd::Directory` over a MySQL on the same machine; or `--dict irondict`, an
  in-memory IronDict dictionary (`--log-capacity`, SRS `--seed`).
- `kd_bench`: the workload of the original `akd_compat_bench`. Per fill
  level: preload, 100 lookup + key-history samples, 100 audit samples of the
  last epoch, publish latency at several batch sizes, and a lookup throughput
  sweep over concurrency.
  - `--mode unsharded`: one AKD in this process over MySQL (the original baseline).
  - `--mode sharded --dict akd|irondict --shards host:port,...`: `sharded_kd`
    over remote shards; this process is the coordinator and the client.
    IronDict's client derives the shards' SRS from the same `--iron-seed`.

History queries: AKD's complete key history. IronDict's self-audit,
"unchanged since the shard's previous epoch" (two openings whatever the
start epoch), on labels registered before the last preload batch.

## Output

The JSON schema of `bench-results/akd-mysql/*.json` (nothing removed), plus:

| Field | Meaning |
| :--- | :--- |
| `verify_lookup_{value,history}_ns` | client verification only |
| `client_e2e_lookup_{value,history}_ns` | server call + client verification |
| `audit_verify_ns` | auditor verification of one epoch, on one thread (AKD's verifier would otherwise use every core) |
| `shard_server_{value,history}_ns` | sharded: the shard's own proving time |
| `shard_overhead_bytes`, `akd_*_proof_bytes` | sharded: bytes added by sharding, and the directory's own proofs (named for AKD; IronDict's for IronDict) |
| `audit_epoch_updates`, `audit_shards_changed` | size of the audited epoch |
| `verify_ok`, `audit_verify_ok` | every proof is checked |

Legacy fields keep their original meaning: `client_lookup_*_ns` is the
server call only, and `audit_invariance_ns` is audit-proof *generation*.

In sharded mode, `server_lookup_*_ns` is what the coordinator observes
(routing, the shard's proving, and the coordinator-shard round trip), and
`audit_invariance_ns` is the slowest shard's proving time (shards prove in
parallel); `server_fetch_ns` adds collecting the proofs over the network.
`*_lookup_*_bytes` are what the client receives (sharded: including the
sharding overhead and framing); `akd_*_proof_bytes` are the bare AKD proofs
(bincode), comparable across modes.

Throughput: a request counts only if it starts after the warmup and finishes
inside the measurement window. (The original harness included warmup
requests in its latency percentiles.)

## Running

Locally:

```bash
docker run -d --name kdb-mysql -p 127.0.0.1:3307:3306 -e MYSQL_ROOT_PASSWORD=example mysql:8.4 --mysql-native-password=ON
cargo build --release -p kd_bench
target/release/kd_shard_server --listen 127.0.0.1:7001 --mysql-port 3307 --mysql-db akd_s1 --reset &
target/release/kd_shard_server --listen 127.0.0.1:7002 --mysql-port 3307 --mysql-db akd_s2 --reset &
target/release/kd_bench --mode sharded --shards 127.0.0.1:7001,127.0.0.1:7002 \
  --true-log-capacity 14 --fill-percents 1,10 --publish-batch-size 512 --output out.json
```

On GCE, see `scripts/akd-cluster.sh` (`up`, `deploy`, `start`, `run`, `progress`, `collect`, `down`;
`DICT=irondict` for IronDict).

The MySQL backend in `src/mysql/` is vendored from facebook/akd's examples
(v0.13.0, MIT/Apache-2.0).
