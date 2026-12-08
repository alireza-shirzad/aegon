# scripts/

The paper's four runs (see `docs/reproducing-the-paper.md` for what each
measures and where every number in the paper comes from); `../reproduce.sh`
runs everything:

| Script | Runs |
|---|---|
| `large-run.sh` | Aegon large: 2^32 labels on 128 shards with a 17-server masking pool (§6.2) |
| `medium-run.sh <system>` | Aegon, AKD or IronDict medium: eight shards, 2^24 to 2^26 labels, and 2 and 4 shards (§6.3) |
| `whatsapp-audit-log.py` | WhatsApp's epoch length and update rate from its public audit log (not a run) |
| `local-cluster-check.sh` | every phase of the runs on localhost at a tiny size, for all three systems: a functional check, no cloud |
| `setup-workspace.sh` | clones `../vkd`, `../akd`, `../irondict` at the paper's commits and builds the binaries |

The two run scripts drive the cluster script below.


`akd-cluster.sh` runs the sharded key-directory benchmark on GCE:
`kd_shard_server` shards on one VM each, a `kd_coordinator` on its own VM,
and `kd_bench` as the client on a small VM, for AKD (`DICT=akd`,
MySQL on each shard), IronDict (`DICT=irondict`) or Aegon (`DICT=aegon`,
each shard with a masking server on its own VM). Run it without arguments for the full
command and environment list.

## Prerequisites

- `gcloud` installed and authenticated (`gcloud auth login`), and a project
  you can create instances in (`PROJECT=...`, default: gcloud's configured
  project), with enough quota: `up` checks it first and creates nothing if
  it is short.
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
client is an `n2-standard-2` (`CLIENT_MACHINE_TYPE`): a small machine with
2 dedicated cores (not shared-core) of the same CPU family, so the
verification times it records are stable and representative of a modest
client. For Aegon and IronDict, shard 0 writes the verifier key at startup
(`kd_shard_server --verifier-key-out`) and `run` copies it to the client
(`kd_bench --verifier-key`), as a real client would download it; without
the flag, `kd_bench` derives the key from a test SRS it generates itself
(7.5 GB peak at 2^25 slots). With 8 shards and 4 load clients that is 8 x 16 + 16 = 144 N2 vCPUs in
us-central1 and 2 + 4 x 2 = 10 in us-east1.

The clients run in another region: `CLIENT_ZONE` (default `us-east1-b`,
South Carolina, about 1,000 km from the servers in `us-central1-a`, Iowa),
so the latency the client records includes a wide-area round trip, as a
messaging user's would. The client decodes and verifies on one thread
(`kd_bench --client-threads 1`).

The throughput sweep runs on `N_LOAD` (default 4) load-client VMs
`kd-load-1..N`, `n2-standard-2`s (`LOAD_MACHINE_TYPE`) in `CLIENT_ZONE`;
they load no parameters and do not verify. `run` starts `kd_bench --mode
load` on each, and the sweep splits every concurrency level over them and
merges their requests. Each reports its CPU use over the window, and a
level where any is above 85% is marked `client_bound` (printed as
CLIENT-BOUND): add load clients. With `N_LOAD=0` the client runs the sweep
itself.

## Aegon specifics

- `IVC=true` (default): each shard folds its epochs into its own IVC, and
  audits are compressed IVC proofs.
- `MASKING=local` (default): each shard VM runs `aegon_masking_server` on
  127.0.0.1:50061 with `MASKING_PRODUCERS` (4) threads, and the shard uses
  it (`kd_shard_server --masking-servers`). `MASKING=pool`: `N_MASKING`
  (17) dedicated `n2-standard-16` masking VMs, `kd-mask-1..N`, that every
  shard draws from (each shard attaches all of them before the run starts).
  `MASKING=none`: shards build masking packages themselves. More masking servers, local or remote, can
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
