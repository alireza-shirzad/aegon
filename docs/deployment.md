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
- **Masking servers (private mode, optional, on demand).** Each value-side
  opening consumes a masking package. A shard draws them from whichever
  masking servers are attached to it, round-robin, and builds them itself
  when none is. Masking servers can be started and stopped at any time:

  ```bash
  # attaches itself to every listed shard, detaches on SIGINT/SIGTERM
  aegon_masking_server --bind 0.0.0.0:50061 --advertise http://10.0.0.9:50061 \
      --num-vars 25 --insecure-test-srs \
      --attach http://10.0.0.7:7100,http://10.0.0.8:7100
  # or by hand
  aegon_masking_ctl attach --masking http://10.0.0.9:50061 http://10.0.0.7:7100
  aegon_masking_ctl list http://10.0.0.7:7100 http://10.0.0.8:7100
  ```

  A shard refuses a masking server built for a different SRS or size, and
  drops one that stops answering (three failures in a row). A masking server
  can serve any number of shards that share its SRS.

## Audits: one IVC per shard

With `kd_shard_server --ivc true`, each shard folds every epoch into its own
Nova proof (about 80 ms per epoch), and its audit proof for epoch `e` is that
proof compressed (about 10 KB; compressing takes a couple of seconds and is
cached). The auditor verifies one proof per shard, about 60 ms each, and can
start at any epoch: every shard's genesis commitment is canonical (the
identity), so the IVC's initial state follows from the public parameters.

Without IVC, the audit of an epoch is the per-epoch check, which needs the
auditor to have followed every epoch since genesis.

## History window

A consistency proof from epoch `s0` opens the chain polynomials as they were
at `s0`, so a shard keeps them for the last `--retain` epochs (default 2).

## Benchmark cluster on GCE

[`scripts/akd-cluster.sh`](../scripts/akd-cluster.sh) runs the sharded
benchmark for AKD, IronDict or Aegon:

```bash
export DICT=aegon N_SHARDS=8 SHARD_LOG_CAPACITY=25 N_MASKING=0
scripts/akd-cluster.sh up && scripts/akd-cluster.sh deploy && scripts/akd-cluster.sh start
scripts/akd-cluster.sh run --true-log-capacity 26 --publish-batch-size 131072
scripts/akd-cluster.sh masking-add 2      # while it runs: two masking servers join
scripts/akd-cluster.sh masking-remove 1   # one leaves (detaching first)
scripts/akd-cluster.sh collect && scripts/akd-cluster.sh down
```

See [`scripts/README.md`](../scripts/README.md).
