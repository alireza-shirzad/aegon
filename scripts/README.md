# scripts/

`akd-cluster.sh` runs the sharded key-directory benchmark on GCE: `kd_bench`
on one VM driving `kd_shard_server` shards on others, for AKD (`DICT=akd`,
MySQL on each shard), IronDict (`DICT=irondict`) or Aegon (`DICT=aegon`,
each shard with a masking server on its own VM). Run it without arguments for the full
command and environment list.

## Prerequisites

- `gcloud` installed and authenticated (`gcloud auth login`), and a project
  you can create instances in (`PROJECT=...`).
- The repository builds locally (`cargo build --release -p kd_bench`), with
  the `vkd`, `akd` and `irondict` repositories checked out next to it. The
  VMs are x86_64 Ubuntu, and the binaries are built on the local machine, so
  run it from an x86_64 Linux host.

## A run

```bash
export DICT=aegon N_SHARDS=8 SHARD_LOG_CAPACITY=25 ZONE=us-central1-a
scripts/akd-cluster.sh up        # VPC, NAT, firewall, 8 shards + bench VM
scripts/akd-cluster.sh deploy    # build and copy the binaries
scripts/akd-cluster.sh start     # fresh shard servers (Aegon: each with its local masking server)
RUN=medium scripts/akd-cluster.sh run --true-log-capacity 26 --publish-batch-size 131072
RUN=medium scripts/akd-cluster.sh progress
RUN=medium scripts/akd-cluster.sh collect   # -> bench-results/$DICT-sharded/$RUN/
scripts/akd-cluster.sh down      # deletes every kd-* VM, firewall rule, NAT, router and the VPC
```

Every VM is an `n2-standard-16`. `down` fails loudly if any VM is left.

## Aegon specifics

- `IVC=true` (default): each shard folds its epochs into its own IVC, and
  audits are compressed IVC proofs.
- `MASKING=local` (default): each shard VM runs `aegon_masking_server` on
  127.0.0.1:50061 with `MASKING_PRODUCERS` (4) threads, and the shard uses
  it (`kd_shard_server --masking-servers`). `MASKING=none`: shards build
  masking packages themselves. More masking servers, local or remote, can
  be attached to a running shard with `aegon_masking_ctl`. `kd_bench`
  records, per fill level, how many packages each shard got from masking
  servers and how many it built itself.

## Network

VMs have no external IPs: SSH goes through IAP and outbound traffic through
Cloud NAT. Firewall rules allow only: SSH from IAP, and bench → shards on
7000 (shard protocol) and 7100 (masking control). Local masking servers
listen on 127.0.0.1 only. All of this traffic is plaintext
and unauthenticated (see `SECURITY.md`).
