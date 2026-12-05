# Sharded Aegon

Aegon itself is one dictionary on one machine. Sharding is done by the
generic `sharded_kd` layer, which works over any dictionary implementing the
[`vkd`](https://github.com/alireza-shirzad/vkd) traits; Aegon implements
them in `aegon::vkd` (feature `vkd`).

## Roles

- **Shards.** Each runs one Aegon dictionary: `kd_shard_server --dict aegon`.
  A shard serves `sharded_kd`'s shard protocol on `--listen` and, in private
  mode, masking control on `--masking-control`.
- **Coordinator / client.** Holds a `ShardedDirectory` over `RemoteShard`s:
  a VRF routes each label to a shard, and each epoch's shard commitments are
  combined in a vector commitment that clients and auditors check proofs
  against. In the benchmark, `kd_bench` plays this role.

## Two VRFs

A label's shard and its slot within the shard are both VRF outputs, so
neither can be computed without the server's keys:

- **Shard.** The coordinator's routing VRF (`EcVrfRouter`) picks the shard;
  every sharded lookup carries its proof. This layer is shared by all
  sharded dictionaries (AKD, IronDict, Aegon).
- **Slot.** Inside a shard, Aegon's slot VRF gives the open-addressing probe
  positions `H_bits(ctr, label)`; a lookup carries one proof per probed slot
  (80 bytes; about 0.16 ms to prove and 0.19 ms to verify). All shards of a
  deployment share one slot key, which must differ from the routing key.
  `kd_shard_server` reads it from `AEGON_VRF_SEED` (64 hex characters) or
  `AEGON_VRF_KEY_PATH` (a 32-byte seed file, created if missing) and prints
  the public key; clients pass that to `kd_bench --slot-vrf-pk`.

The value stored in a slot, `H_F(label)`, is a plain hash into the field.
- **Masking servers (private mode, optional).** Each value-side opening
  consumes a masking package. A shard draws them from the masking servers it
  is configured with, round-robin, and builds them itself when it has none.
  A masking server is just an address, on the shard's own machine or another
  one:

  ```bash
  aegon_masking_server --bind 127.0.0.1:50061 --num-vars 25 --insecure-test-srs --producers 4 &
  kd_shard_server --dict aegon --log-capacity 25 --ivc true \
      --masking-servers http://127.0.0.1:50061          # or remote addresses, comma-separated
  ```

  The shard attaches each address once it answers (so the masking server may
  start later). Servers can also be added and removed while the shard runs,
  through its masking-control port:

  ```bash
  aegon_masking_ctl attach --masking http://10.0.0.9:50061 http://10.0.0.7:7100
  aegon_masking_ctl detach --masking http://10.0.0.9:50061 http://10.0.0.7:7100
  aegon_masking_ctl list http://10.0.0.7:7100
  ```

  (`aegon_masking_server --attach <control endpoints>` does the attaching
  itself and detaches on shutdown.) A shard refuses a masking server built
  for a different SRS or size and drops one that fails three times in a
  row. One masking server can serve any number of shards that share its SRS.

## Audits and fast-forward: one chain per shard

Each shard is an independent Aegon dictionary: its own epochs, its own
Fiat-Shamir chain, and (with `kd_shard_server --ivc true`) its own IVC.

- **Audit.** The audit of an epoch is the per-epoch check on each shard
  that changed. It follows each shard's Fiat-Shamir chain, so the auditor
  must have followed every epoch since genesis.
- **Fast-forward.** Each shard folds every epoch into a Nova proof (about
  80 ms per epoch). `ShardedDirectory::fast_forward_prove(label)` returns
  the label's shard's proof compressed (about 10 KB; compressing takes a
  couple of seconds and is cached), with the routing proof and the shard's
  leaf in the current top commitment. `ShardedParams::fast_forward_verify`
  checks the three, about 60 ms. A client checks only its own shard, and
  can do so at any epoch: every shard's genesis commitment is canonical
  (the identity), so the IVC's initial state follows from the public
  parameters.

Fast-forward is an optional part of the `vkd` interface
(`FastForwardScheme` / `FastForwardServer`); Aegon implements it, AKD and
IronDict do not. Shard servers answer it over gRPC when served with
`sharded_kd::remote::serve_fast_forward`, as `kd_shard_server` does for
Aegon.

## History

A history query returns a label's most recent value changes (paper §7.2).
Labels are immutable, so a label changes once, at registration; the proof
shows that change (the slot was empty just before) and that nothing on the
label's probe walk changed since.
A shard does not keep past polynomials: when it publishes a change it
computes the openings a history proof needs and stores them with the label,
keeping the last `--history-changes` changes (default 5, as in the paper).
A query for more changes than are kept fails, unless the label never
changed more often.

Records take 10–21 KB per label (more as the table fills, since new labels
probe more slots). Each shard keeps them in one database, chosen with
`kd_shard_server --history-store` and emptied at start:

| `--history-store` | where | on disk |
| :-- | :-- | :-- |
| `rocksdb` (default) | embedded RocksDB in `--history-path`, records in blob files | 1.15–1.3x |
| `mysql` | table `aegon_history` in a MySQL server (`--mysql-*`), as AKD's | 1.65–1.9x |
| `file` | append-only file at `--history-path` (each change appends a copy) | 1.0x plus old copies |
| `memory` | the shard's memory; small shards only | — |

Any other database can be added by implementing `aegon::HistoryStore`
(get, batched get, batched put, clear, size). A publish reads the records it
extends in one batched get and writes its records in one batched put.
Measured on one VM with 2 GB of 20 KB records: RocksDB writes 210–230 MB/s
and reads one record in 19 µs; MySQL (the cluster's settings) writes 50–60
MB/s and reads one in 190 µs.

## Communication

Every connection between machines is gRPC (HTTP/2):

| Link | Service |
| :-- | :-- |
| client / auditor → coordinator | `Coordinator` (`sharded_kd/proto/coordinator.proto`): top commitments, shard commitments, route, publish, lookup, history, fast-forward, audit, stats |
| coordinator → shard | `Shard` (`sharded_kd/proto/shard.proto`): commitment, publish, lookup, history, audit, fast-forward, stats |
| shard → masking server | `MaskingService` (`aegon/proto/masking.proto`) |
| masking server / operator → shard | `MaskingControl`: attach, detach, list |
| benchmark client → load clients | `Load` (`kd_bench/proto/load.proto`): run a share of a throughput level (benchmark only) |

The only other protocol is MySQL's, between an AKD shard (or an Aegon shard
with `--history-store mysql`) and its local database.

Shard messages carry each directory's own `Wire` encodings as bytes, so the
proof sizes reported are the payloads. All links use the same settings,
for shards in one rack or in different data centers:

- 64 MiB connection and 16 MiB stream HTTP/2 windows. With tonic's 64 KB
  defaults a connection holds only a dozen lookup replies in flight, which
  capped the old Aegon cluster at about 960 lookups/s per connection.
- HTTP/2 keepalives every 30 s, so idle connections survive NATs and load
  balancers; a 10 s connect timeout; messages up to 4 GiB.
- Optional TLS on every server (`--tls-cert`, `--tls-key` on
  `kd_shard_server`, `kd_coordinator` and `aegon_masking_server`; the
  shard's masking-control service uses the same certificate). Clients trust
  a CA with `kd_bench --coordinator-tls-ca` (and
  `--coordinator-tls-domain`), `kd_coordinator --shard-tls-ca` (and
  `--shard-tls-domain`), and
  `--tls-ca` on `kd_shard_server`, `aegon_masking_server` and
  `aegon_masking_ctl` for `https://` masking endpoints; without a CA,
  `https://` endpoints are checked against the system's roots.

Cost on one machine (`cargo run --release -p sharded_kd --example
rpc_overhead`, a toy directory whose answers cost almost nothing): gRPC adds
about 170 µs per call over the plain TCP framing it replaced (p50 417 vs 243
µs at one call in flight), and peaks at about 6,100 vs 7,700 calls/s. A
real lookup takes milliseconds of proving, and in the Aegon benchmark the
two were indistinguishable (6.5–6.7 ms per lookup, 147–153 lookups/s at
concurrency 1, 16–17 ms per 64-update publish).

## Benchmark cluster on GCE

[`scripts/akd-cluster.sh`](../scripts/akd-cluster.sh) runs the sharded
benchmark for AKD, IronDict or Aegon. For Aegon, each shard VM also runs a
masking server on localhost (`MASKING=local`, the default; `MASKING=none`
for none):

```bash
export DICT=aegon N_SHARDS=8 SHARD_LOG_CAPACITY=25
scripts/akd-cluster.sh up && scripts/akd-cluster.sh deploy && scripts/akd-cluster.sh start
scripts/akd-cluster.sh run --true-log-capacity 26 --publish-batch-size 131072
scripts/akd-cluster.sh collect && scripts/akd-cluster.sh down
```

See [`scripts/README.md`](../scripts/README.md).
