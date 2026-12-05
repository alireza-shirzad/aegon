# scripts/

`akd-cluster.sh` runs the sharded key-directory benchmark on GCE:
`kd_shard_server` shards on one VM each, a `kd_coordinator` on its own VM,
and `kd_bench` as the client on a small VM, for AKD (`DICT=akd`,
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
scripts/akd-cluster.sh up        # VPC, NAT, firewall, 8 shards + coordinator + client VMs (+ load clients)
scripts/akd-cluster.sh deploy    # build and copy the binaries
scripts/akd-cluster.sh start     # fresh shard servers (Aegon: each with its local masking server), then a fresh coordinator
RUN=medium scripts/akd-cluster.sh run --true-log-capacity 26 --publish-batch-size 131072
RUN=medium scripts/akd-cluster.sh progress
RUN=medium scripts/akd-cluster.sh collect   # -> bench-results/$DICT-sharded/$RUN/
scripts/akd-cluster.sh down      # deletes every kd-* VM, firewall rule, NAT, router and the VPC
```

Shards and the coordinator are `n2-standard-16`s (`MACHINE_TYPE`). The
client is an `n2-highmem-2` (`CLIENT_MACHINE_TYPE`): a small machine with
2 dedicated cores (not shared-core) of the same CPU family, so the
verification times it records are stable and representative of a modest
client. It has 16 GB because the benchmark derives Aegon's and IronDict's
verifier keys from a test SRS it generates itself (7.5 GB peak at 2^25
slots; a real client would download the key). With 8 shards that is 8 x 16 + 16 + 2 = 146 N2 vCPUs.

For more throughput than one small client can drive, `N_CLIENTS=4` (say)
adds load-client VMs `kd-load-1..3`, `n2-standard-2`s (`LOAD_MACHINE_TYPE`,
2 vCPUs each; they load no parameters).
`run` starts `kd_bench --mode load` on each; the throughput sweep then
splits every concurrency level evenly over the client and the load clients
and merges their requests. Each client reports its CPU use over the window,
and a level where any client is above 85% is marked `client_bound` (and
printed as CLIENT-BOUND): add load clients and rerun the sweep. Latency and
verification are still measured on the client alone, with no other load.
`down` fails loudly if any VM is left.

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
Cloud NAT. Firewall rules allow only: SSH from IAP, client and load
clients → coordinator on 7500 (`Coordinator` service), client → load
clients on 7600 (load control), coordinator → shards on 7000 (`Shard`
service), and client → shards on 7100 (masking control, read by `kd_bench`
to record where masking packages came from). Local masking servers
listen on 127.0.0.1 only. All of this traffic is plaintext
and unauthenticated (see `SECURITY.md`).
