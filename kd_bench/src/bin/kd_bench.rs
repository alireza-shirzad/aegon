//! Workload driver: AKD unsharded (in-process over MySQL), or sharded_kd
//! over remote shards of AKD, IronDict or Aegon (`--dict`). Sharded, this is
//! the client machine: it drives the coordinator (`kd_coordinator`, on its
//! own machine) over gRPC, as clients and auditors would. Same flow and JSON schema as
//! the original `akd_compat_bench`, plus real client and auditor
//! verification.
//!
//! Per fill level: preload to the level, sample lookups and key histories,
//! sample audits of the last epoch, time publishes at several batch sizes,
//! then sweep lookup throughput over concurrency.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aegon::vkd::{AegonHistoryQuery, AegonIvc, AegonParams, AegonVkd};
use akd::vkd::{AkdCommitment, AkdHistoryParams};
use akd::HistoryParams;
use clap::{ArgAction, Parser, ValueEnum};
use iron_key::vkd::{IronScheme, IronVkd};
use kd_bench::records::{
    cpu_pct, cpu_ticks, pct, rss_kb, AuditSample, ClientShare, ConcSample, FastForwardSample,
    LookupSample, PublishBatchSample, CLIENT_BOUND_PCT,
};
use kd_bench::{akd_vrf_public_key, open_mysql_shard, MySqlAkdShard, MySqlArgs};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::json;
use sharded_kd::coordinator::RemoteCoordinator;
use sharded_kd::{
    EcVrfRouter, FastForwardScheme, MerkleVc, ShardRouter, ShardedAuditor, ShardedParams,
    TopCommitment, VkdScheme, VkdServer, Wire,
};

/// Aegon's verifiers (SHA-256 slot hashing, as the shards use).
type AegonScheme = aegon::vkd::AegonScheme<aegon::Sha256Hash>;
/// AKD's verifiers for WhatsApp's configuration.
type AkdScheme = akd::vkd::AkdScheme<akd::WhatsAppV1Configuration>;
/// The history window (`--history-window`): AKD and Aegon's history query
/// is the label's `history_window()` most recent value changes. Labels are
/// immutable, so a label's history is its registration and its value
/// changes. Set once in `main`.
static HISTORY_WINDOW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

fn history_window() -> usize {
    *HISTORY_WINDOW.get().expect("history window set in main")
}

/// AKD's form of the history query.
fn akd_history() -> AkdHistoryParams {
    AkdHistoryParams(HistoryParams::MostRecent(history_window()))
}

/// The coordinator, on another machine.
type Sharded<S> = RemoteCoordinator<S, EcVrfRouter, MerkleVc>;

/// What the workload needs to know about a directory beyond the `vkd`
/// traits.
trait BenchScheme: VkdScheme {
    /// The history query measured for a label whose shard is at
    /// `shard_epoch`.
    fn history_query(shard_epoch: u64) -> Self::HistoryParams;
    /// Length of the value a lookup proof carries.
    fn value_len(p: &Self::LookupProof) -> u64;
    /// Size of the directory's own history proof.
    fn history_bytes(p: &Self::HistoryProof) -> u64;
    /// Versions a history proof covers.
    fn history_entries(p: &Self::HistoryProof) -> u64;
    /// The query for the `n` most recent changes (`None`: the whole
    /// history), for directories that answer it (`--history-depths`).
    fn depth_query(_n: Option<u64>) -> Option<Self::HistoryParams> {
        None
    }
    /// Whether a history proof says it is the label's whole history, for
    /// directories whose proofs say so.
    fn history_complete(_p: &Self::HistoryProof) -> Option<bool> {
        None
    }
    /// Whether an audit depends on every earlier epoch (Aegon's
    /// Fiat-Shamir chain). If so, the benchmark keeps an auditor that
    /// follows every epoch from genesis, and audit samples check the last
    /// epoch from its state; otherwise each sample starts a fresh auditor
    /// at the previous epoch.
    const CHAINED_AUDIT: bool = false;
    /// The client side of a lookup's cost by part (verify time, bytes),
    /// for directories whose proofs split into a label and a value part.
    fn lookup_client_breakdown(
        _pp: &Self::PublicParams,
        _c: &Self::Commitment,
        _label: &[u8],
        _p: &Self::LookupProof,
    ) -> Vec<(String, u64)> {
        Vec::new()
    }
    /// The same for a history proof; `cs` as for `verify_history`.
    fn history_client_breakdown(
        _pp: &Self::PublicParams,
        _cs: &[Self::Commitment],
        _label: &[u8],
        _p: &Self::HistoryProof,
    ) -> Vec<(String, u64)> {
        Vec::new()
    }
}

impl BenchScheme for AkdScheme {
    /// The `--history-window` most recent versions, as for Aegon.
    fn history_query(_: u64) -> AkdHistoryParams {
        akd_history()
    }
    fn depth_query(n: Option<u64>) -> Option<AkdHistoryParams> {
        Some(AkdHistoryParams(match n {
            None => HistoryParams::Complete,
            Some(n) => HistoryParams::MostRecent(n as usize),
        }))
    }
    fn value_len(p: &akd::vkd::AkdLookupProof) -> u64 {
        p.0.value.0.len() as u64
    }
    fn history_bytes(p: &akd::vkd::AkdHistoryProof) -> u64 {
        bincode_len(&p.proof)
    }
    fn history_entries(p: &akd::vkd::AkdHistoryProof) -> u64 {
        p.proof.update_proofs.len() as u64
    }
}

impl BenchScheme for IronScheme {
    /// A self-audit: "unchanged since the shard's previous epoch". Its cost
    /// does not depend on how far back the start epoch is (two openings).
    fn history_query(shard_epoch: u64) -> u64 {
        shard_epoch.saturating_sub(1)
    }
    fn value_len(p: &iron_key::vkd::IronLookup) -> u64 {
        p.value.len() as u64
    }
    fn history_bytes(p: &iron_key::vkd::IronHistoryProof) -> u64 {
        p.to_wire().len() as u64
    }
    fn history_entries(_: &iron_key::vkd::IronHistoryProof) -> u64 {
        1
    }
}

impl BenchScheme for AegonScheme {
    /// The `--history-window` most recent value changes (the whole history
    /// if the label changed less often), in unchanged mode: the value did
    /// not change in between or since, without the changes' own openings
    /// (the question AKD's and IronDict's history answer). The shards must
    /// keep at least that many (`kd_shard_server --history-changes`).
    fn history_query(_: u64) -> AegonHistoryQuery {
        AegonHistoryQuery::unchanged(history_window() as u64)
    }
    fn depth_query(n: Option<u64>) -> Option<AegonHistoryQuery> {
        Some(AegonHistoryQuery::unchanged(n.unwrap_or(u64::MAX)))
    }
    fn history_complete(p: &aegon::vkd::AegonHistoryProof) -> Option<bool> {
        Some(p.0.complete)
    }
    fn value_len(p: &aegon::vkd::AegonLookupProof) -> u64 {
        p.value.len() as u64
    }
    fn history_bytes(p: &aegon::vkd::AegonHistoryProof) -> u64 {
        p.to_wire().len() as u64
    }
    fn history_entries(p: &aegon::vkd::AegonHistoryProof) -> u64 {
        p.0.changes.len() as u64
    }
    const CHAINED_AUDIT: bool = true;
    fn lookup_client_breakdown(
        pp: &aegon::vkd::AegonParams,
        c: &aegon::vkd::AegonCommitment,
        label: &[u8],
        p: &aegon::vkd::AegonLookupProof,
    ) -> Vec<(String, u64)> {
        aegon::vkd::lookup_client_breakdown::<aegon::Sha256Hash>(pp, c, label, p)
            .expect("lookup breakdown")
    }
    fn history_client_breakdown(
        pp: &aegon::vkd::AegonParams,
        cs: &[aegon::vkd::AegonCommitment],
        label: &[u8],
        p: &aegon::vkd::AegonHistoryProof,
    ) -> Vec<(String, u64)> {
        aegon::vkd::history_client_breakdown::<aegon::Sha256Hash>(pp, cs, label, p)
            .expect("history breakdown")
    }
}

/// Count and median coordinator-observed time (ms) of the fast-forward
/// samples that were (or were not) cache hits.
fn ff_summary(samples: &[FastForwardSample], cached: bool) -> serde_json::Value {
    let ms: Vec<f64> = samples
        .iter()
        .filter(|f| f.cached == cached)
        .map(|f| f.server_fetch_ns as f64 / 1e6)
        .collect();
    let spread = kd_bench::records::spread(&ms);
    serde_json::json!({ "count": ms.len(), "median_ms": pct(ms, 50.0), "ms": spread })
}

/// Merges a shard's server-time parts (`label.open_ns` becomes
/// `label.server_open_ns`) and the client's parts into one map.
fn breakdown(server: Vec<(String, u64)>, client: Vec<(String, u64)>) -> BTreeMap<String, u64> {
    let server = server.into_iter().map(|(k, v)| match k.rsplit_once('.') {
        Some((path, leaf)) => (format!("{path}.server_{leaf}"), v),
        None => (format!("server_{k}"), v),
    });
    server.chain(client).collect()
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Mode {
    /// One AKD directory in this process over MySQL (the original baseline).
    Unsharded,
    /// sharded_kd: a coordinator (`--coordinator`) over remote shards of
    /// `--dict`.
    Sharded,
    /// A load client: serves the load-control service on `--load-listen`
    /// and, when the main client (`--load-clients`) asks, runs its share of
    /// the throughput sweep against `--coordinator`. It decodes replies but
    /// does not verify, so it loads no parameters.
    Load,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Dict {
    Akd,
    Irondict,
    Aegon,
}

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, value_enum)]
    mode: Mode,
    /// The directory the shards run (sharded mode).
    #[arg(long, value_enum, default_value = "akd")]
    dict: Dict,
    /// IronDict and Aegon: load the shards' verifier key from this file
    /// (`kd_shard_server --verifier-key-out`), as a real client would
    /// download it. Without it the client derives the key from the test
    /// SRS itself, which needs several GB of memory at 2^25 slots.
    #[arg(long)]
    verifier_key: Option<std::path::PathBuf>,
    /// IronDict: the shards' SRS seed (the client derives the same SRS
    /// unless `--verifier-key` is given).
    #[arg(long, default_value_t = 1)]
    iron_seed: u64,
    /// IronDict and Aegon: log2 of each shard's slots. Default: the true
    /// capacity split over the shards; the papers' runs use 4x that
    /// (alpha = 4).
    #[arg(long, alias = "iron-log-capacity")]
    shard_log_capacity: Option<usize>,
    /// IronDict and Aegon: whether the shards are zk (hiding).
    #[arg(long, alias = "iron-zk", default_value_t = true, action = ArgAction::Set)]
    zk: bool,
    /// Aegon: KZH-k's k (default: the preset for the shard size).
    #[arg(long)]
    kzh_k: Option<usize>,
    /// Aegon: measure fast-forward, one IVC per shard (the shards run
    /// `--ivc`).
    #[arg(long, default_value_t = false, action = ArgAction::Set)]
    ivc: bool,
    /// Aegon: the shards' slot-VRF public key, hex (as `kd_shard_server`
    /// prints it; default: the published test key).
    #[arg(long)]
    slot_vrf_pk: Option<String>,
    /// Aegon: the shards' masking-control endpoints, to record where their
    /// masking packages came from at each level.
    #[arg(long, value_delimiter = ',')]
    masking_controls: Vec<String>,
    /// log2 of the keyspace (small=20, medium=26, large=32). Not used in
    /// load mode.
    #[arg(long, default_value_t = 0, required_if_eq_any([("mode", "sharded"), ("mode", "unsharded")]))]
    true_log_capacity: u32,
    #[arg(long, value_delimiter = ',', default_value = "1,30,60,90")]
    fill_percents: Vec<u32>,
    /// Batch size used to preload each level.
    #[arg(long, default_value_t = 1_048_576)]
    publish_batch_size: usize,
    #[arg(long, value_delimiter = ',', default_value = "2,4,8,16,32,64")]
    publish_batch_sizes: Vec<usize>,
    #[arg(long, default_value_t = 10)]
    publish_samples_per_batch: usize,
    #[arg(long, default_value_t = 100)]
    samples_per_level: usize,
    #[arg(long, default_value_t = 100)]
    audit_samples: usize,
    /// Fixed-size audit epochs: at the end of each level, after every other
    /// measurement of the level, one epoch of this many new labels per size,
    /// each audited `--audit-epoch-samples` times. The `audit` phase audits
    /// the level's last preload epoch, whose size is whatever the preload
    /// leaves over; these give audit cost at chosen epoch sizes. Later
    /// levels preload up to their fill, so they are unaffected. `0` skips;
    /// a size that would fill the directory past 95% is skipped.
    #[arg(long, value_delimiter = ',', default_value = "10000,100000")]
    audit_epoch_sizes: Vec<u64>,
    /// Storage growth: at the end of the run, after every other
    /// measurement of the last level, publish this many epochs that each
    /// change the value of the same `--growth-labels` existing labels, and
    /// read every shard's memory and storage after each. Epoch `e` leaves
    /// each of those labels with `e` changes, so the readings show what a
    /// key change costs and whether it is ever released: AKD's tree keeps
    /// every version, Aegon keeps a label's last `--history-changes`
    /// changes, and IronDict keeps its retained epochs. The default reaches
    /// past where AKD's storage per label is expected to overtake Aegon's
    /// with five retained changes (about 45 changes). `0` skips.
    #[arg(long, default_value_t = 60)]
    growth_epochs: u32,
    /// Labels changed in every storage-growth epoch (spread evenly over
    /// the registered labels).
    #[arg(long, default_value_t = 10_000)]
    growth_labels: u64,
    #[arg(long, default_value_t = 10)]
    audit_epoch_samples: usize,
    #[arg(long, value_delimiter = ',', default_value = "1,4,16,64,256,512,1024")]
    throughput_concurrencies: Vec<usize>,
    #[arg(long, default_value_t = 20)]
    throughput_window_secs: u64,
    #[arg(long, default_value_t = 3)]
    throughput_warmup_secs: u64,
    /// The throughput sweeps to run, in order, each over every
    /// concurrency: `value` (lookups) and `history` (history queries,
    /// `--history-window` most recent changes). Server throughput: the
    /// replies are not verified.
    #[arg(long, value_delimiter = ',', default_value = "value,history")]
    throughput_kinds: Vec<String>,
    #[arg(long, default_value_t = 1)]
    prefill_seed: u64,
    /// Value updates given to each sampled label before its level's last
    /// preload batch (one publish each), for every directory. The default 1:
    /// a label's value changes once after registration, and never again.
    #[arg(long, default_value_t = 1)]
    history_updates: u32,
    /// AKD and Aegon: the history query is the label's this many most
    /// recent value changes (AKD: `HistoryParams::MostRecent`). Default 1,
    /// for comparison with IronDict, whose history covers only the last
    /// epoch. Aegon shards must keep at least this many changes
    /// (`kd_shard_server --history-changes`, default 1).
    #[arg(long, default_value_t = 1)]
    history_window: usize,
    /// AKD and Aegon: history queries measured per level, as numbers of
    /// most recent changes, or `full` for the whole history. For Aegon, a
    /// depth beyond what the shards keep (`kd_shard_server
    /// --history-changes`) is answered only if the label's history is
    /// shorter; otherwise it is recorded as not retained. AKD keeps every
    /// version. IronDict has no per-label change history, so it skips this.
    #[arg(long, value_delimiter = ',', default_value = "1")]
    history_depths: Vec<String>,
    /// Where to write the JSON results. Not used in load mode.
    #[arg(long, default_value = "", required_if_eq_any([("mode", "sharded"), ("mode", "unsharded")]))]
    output: String,
    /// Unsharded mode: the MySQL to use.
    #[command(flatten)]
    mysql: MySqlArgs,
    /// Sharded mode: the coordinator's address (`kd_coordinator`).
    #[arg(long)]
    coordinator: Option<String>,
    /// Sharded mode: the number of shards (a power of two; checked against
    /// the coordinator). Sets the default `--shard-log-capacity`.
    #[arg(long, default_value_t = 1)]
    n_shards: usize,
    /// Requests in flight to the coordinator at once (over a few gRPC
    /// connections); the default is high enough not to throttle the
    /// throughput sweep.
    #[arg(long, default_value_t = 1024)]
    max_conns: usize,
    /// Sharded mode: load clients (`kd_bench --mode load`, `host:port`)
    /// that share the throughput sweep's concurrency with this client.
    #[arg(long, value_delimiter = ',')]
    load_clients: Vec<String>,
    /// Threads for the client's own work (decoding and verifying proofs):
    /// the size of this process's global rayon pool, which also caps the
    /// pools multi-scalar multiplications build. 1 measures a client on one
    /// core. The throughput sweep is unaffected when load clients run it.
    #[arg(long, default_value_t = 1)]
    client_threads: usize,
    /// Load mode: the address to serve the load-control service on.
    #[arg(long, default_value = "0.0.0.0:7600")]
    load_listen: String,
    /// Sharded mode: connect to the coordinator over TLS, trusting this PEM
    /// CA certificate (plaintext gRPC without it).
    #[arg(long)]
    coordinator_tls_ca: Option<std::path::PathBuf>,
    /// With `--coordinator-tls-ca`: the name to check in the coordinator's
    /// certificate (default: the host in its address).
    #[arg(long, requires = "coordinator_tls_ca")]
    coordinator_tls_domain: Option<String>,
}

/// Log2 of each shard's slots for IronDict and Aegon.
fn shard_log_capacity(args: &Args) -> usize {
    args.shard_log_capacity
        .unwrap_or(args.true_log_capacity as usize - args.n_shards.trailing_zeros() as usize)
}

/// Aegon's KZH-k `k`: `--kzh-k`, else the preset for the shard size.
fn aegon_kzh_k(args: &Args) -> usize {
    args.kzh_k
        .unwrap_or_else(|| aegon::optimal_kzh_k(shard_log_capacity(args)))
}

/// Each listed shard's masking servers and package counters, as JSON.
async fn masking_state(controls: &[String]) -> serde_json::Value {
    let mut out = Vec::new();
    for c in controls {
        out.push(match aegon::masking::list(c).await {
            Ok(s) => json!({
                "control": c,
                "servers": s.endpoints,
                "remote_packages": s.stats.remote,
                "inline_packages": s.stats.inline,
            }),
            Err(e) => json!({ "control": c, "error": e.to_string() }),
        });
    }
    serde_json::Value::Array(out)
}

/// Median over the shards of a `phase_memory` reading's counter `key`
/// (0 when no shard reports it).
fn shard_median(reading: &serde_json::Value, key: &str) -> f64 {
    let mut v: Vec<f64> = reading["shards"]
        .as_array()
        .map(|a| a.iter().filter_map(|s| s[key].as_f64()).collect())
        .unwrap_or_default();
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn label_of(idx: u64) -> Vec<u8> {
    format!("user-{idx:020}").into_bytes()
}

fn value_of(idx: u64, version: u32) -> Vec<u8> {
    format!("val-{idx}-v{version}").into_bytes()
}

fn ns(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

/// Median of a lookup field, in ms.
fn med_ms(v: &[LookupSample], f: impl Fn(&LookupSample) -> u64) -> f64 {
    pct(v.iter().map(|s| f(s) as f64 / 1e6).collect(), 50.0)
}

/// Spread of `ns` values, in ms (see [`kd_bench::records::spread`]).
fn tails_ms(ns: Vec<f64>) -> serde_json::Value {
    let ms: Vec<f64> = ns.into_iter().map(|x| x / 1e6).collect();
    kd_bench::records::spread(&ms)
}

/// Spread of the audit samples' times (ms) and proof sizes.
fn audit_summary(v: &[AuditSample]) -> serde_json::Value {
    let t = |f: fn(&AuditSample) -> u64| tails_ms(v.iter().map(|a| f(a) as f64).collect());
    json!({
        "server_fetch_ms": t(|a| a.server_fetch_ns),
        "invariance_ms": t(|a| a.audit_invariance_ns),
        "rtt_ms": t(|a| a.rtt_ns),
        "verify_ms": t(|a| a.audit_verify_ns),
        "client_processing_ms": t(|a| a.client_processing_ns),
        "proof_bytes": kd_bench::records::spread(
            &v.iter().map(|a| a.audit_proof_bytes as f64).collect::<Vec<_>>()
        ),
    })
}

/// Spread of each publish batch size's samples (ms), by batch size.
fn publish_summary(v: &[PublishBatchSample]) -> serde_json::Value {
    v.iter()
        .map(|b| {
            json!({
                "batch_size": b.batch_size,
                "ms": kd_bench::records::spread(&b.samples_ms),
                "max_shard_ms": kd_bench::records::spread(&b.samples_max_shard_ms),
            })
        })
        .collect()
}

/// Latency distribution of the level's sampled lookups and history
/// queries (`--history-window`), by part.
fn lookup_tails(v: &[LookupSample]) -> serde_json::Value {
    let t = |f: fn(&LookupSample) -> u64| tails_ms(v.iter().map(|s| f(s) as f64).collect());
    json!({
        "samples": v.len(),
        "value": {
            "total_ms": t(|s| s.client_e2e_lookup_value_ns),
            "rtt_ms": t(|s| s.rtt_lookup_value_ns),
            "client_processing_ms": t(|s| s.client_processing_lookup_value_ns),
            "verify_ms": t(|s| s.verify_lookup_value_ns),
            "coordinator_ms": t(|s| s.coordinator_value_ns),
            "shard_server_ms": t(|s| s.shard_server_value_ns),
        },
        "history": {
            "total_ms": t(|s| s.client_e2e_lookup_history_ns),
            "rtt_ms": t(|s| s.rtt_lookup_history_ns),
            "client_processing_ms": t(|s| s.client_processing_lookup_history_ns),
            "verify_ms": t(|s| s.verify_lookup_history_ns),
            "coordinator_ms": t(|s| s.coordinator_history_ns),
            "shard_server_ms": t(|s| s.shard_server_history_ns),
        },
    })
}

fn bincode_len<T: serde::Serialize>(t: &T) -> u64 {
    bincode::serialize(t).map(|v| v.len() as u64).unwrap_or(0)
}

/// Runs `f` to completion on a fresh single-threaded runtime, on its own OS
/// thread, and returns its output with the time it took.
///
/// AKD's audit verifier spawns tasks sized to the machine's cores. Auditors
/// are reported single-threaded (as Aegon's are), so verification is timed
/// here, where every spawned task shares one thread.
async fn on_one_thread<T: Send + 'static>(
    f: impl std::future::Future<Output = T> + Send + 'static,
) -> (T, u64) {
    tokio::task::spawn_blocking(move || {
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("single-threaded runtime");
            let t = Instant::now();
            let out = rt.block_on(f);
            (out, ns(t))
        })
        .join()
        .expect("verification thread panicked")
    })
    .await
    .expect("verification task failed")
}

struct PublishTiming {
    total_ms: f64,
    route_ms: f64,
    max_shard_ms: f64,
    /// Coordinator-shard traffic of the publish (gRPC messages).
    to_shards_bytes: u64,
    from_shards_bytes: u64,
    /// What the epoch posts to the bulletin board: the top commitment
    /// (epoch and digest, 40 bytes) and every shard's commitment.
    board_top_bytes: u64,
    board_shard_commitments_bytes: u64,
    /// The slowest shard's publish time by part, as it reports it.
    slowest_shard_parts: BTreeMap<String, u64>,
}

impl PublishTiming {
    fn board_bytes(&self) -> u64 {
        self.board_top_bytes + self.board_shard_commitments_bytes
    }
}

/// The slowest shard's median time per part over `samples`, as
/// "; slowest shard: commit 1.2 ms, ..." (empty if the shards report no
/// parts).
fn publish_parts_line(samples: &[BTreeMap<String, u64>]) -> String {
    let mut keys: Vec<&String> = samples.iter().flat_map(|p| p.keys()).collect();
    keys.sort();
    keys.dedup();
    if keys.is_empty() {
        return String::new();
    }
    let parts: Vec<String> = keys
        .iter()
        .map(|k| {
            let v = samples
                .iter()
                .map(|p| p.get(*k).copied().unwrap_or(0) as f64)
                .collect();
            let name = k.trim_start_matches("publish.").trim_end_matches("_ns");
            format!("{name} {:.1} ms", pct(v, 50.0) / 1e6)
        })
        .collect();
    format!("; slowest shard: {}", parts.join(", "))
}

/// Totals over a level's preload publishes.
#[derive(Default, serde::Serialize)]
struct PublishTotals {
    epochs: u64,
    to_shards_bytes: u64,
    from_shards_bytes: u64,
    board_bytes: u64,
    /// Each epoch's slowest shard's publish time by part, summed.
    slowest_shard_parts_ns: BTreeMap<String, u64>,
}

impl PublishTotals {
    fn add(&mut self, t: &PublishTiming) {
        self.epochs += 1;
        self.to_shards_bytes += t.to_shards_bytes;
        self.from_shards_bytes += t.from_shards_bytes;
        self.board_bytes += t.board_bytes();
        for (k, v) in &t.slowest_shard_parts {
            *self.slowest_shard_parts_ns.entry(k.clone()).or_default() += v;
        }
    }
}

/// The coordinator of remote shards of one directory, and the posted top
/// commitments (the bulletin board a client reads past epochs from).
struct ShardedTarget<S: BenchScheme> {
    dir: Arc<Sharded<S>>,
    params: ShardedParams<S, EcVrfRouter, MerkleVc>,
    board: Vec<TopCommitment>,
    /// Every shard's epoch at the latest top commitment (for history
    /// queries that depend on it).
    epochs: Arc<Vec<u64>>,
    /// For chained audits: an auditor that has verified every epoch
    /// published so far, and its state one epoch earlier (where audit
    /// samples start). `None` if the chain broke (reported when it did).
    follower: Option<Auditor<S>>,
    before_last: Option<Auditor<S>>,
}

type Auditor<S> = ShardedAuditor<S, EcVrfRouter, MerkleVc>;

/// One lookup sample's measurements, before they are spread over the
/// (legacy and new) record fields.
#[derive(Default)]
struct Measured {
    value_ns: u64,
    value_verify_ns: u64,
    /// Round trip, client processing (codec and verification), total.
    value_rtt_ns: u64,
    value_processing_ns: u64,
    value_total_ns: u64,
    value_bytes: u64,
    inner_value_bytes: u64,
    data_bytes: u64,
    ok_v: bool,
    hist_ns: u64,
    hist_verify_ns: u64,
    hist_rtt_ns: u64,
    hist_processing_ns: u64,
    hist_total_ns: u64,
    hist_bytes: u64,
    inner_hist_bytes: u64,
    entries: u64,
    ok_h: bool,
}

impl<S: BenchScheme> ShardedTarget<S> {
    /// Connects to the coordinator at `addr`; its shards must be `n`.
    /// The verification parameters are built from public information: the
    /// directory's `pp`, and the routing key (the published test key).
    async fn connect(
        addr: &str,
        n: usize,
        pp: S::PublicParams,
        max_conns: usize,
        tls: Option<sharded_kd::remote::ClientTlsConfig>,
    ) -> Self {
        let dir = Sharded::<S>::connect(
            addr,
            pp,
            EcVrfRouter::insecure_fixed().public_key(),
            MerkleVc,
            max_conns,
            tls,
        )
        .await
        .expect("connect to the coordinator");
        assert_eq!(
            dir.n_shards(),
            n,
            "the coordinator has {} shards, --n-shards says {n}",
            dir.n_shards()
        );
        let params = dir.params();
        let board = vec![dir.top().await.expect("top commitment")];
        let genesis = dir
            .commitments_at(0)
            .await
            .expect("genesis commitments")
            .expect("genesis commitments");
        let epochs = Arc::new(genesis.iter().map(S::commitment_epoch).collect());
        let follower = S::CHAINED_AUDIT
            .then(|| Auditor::new(params.clone(), &board[0], genesis).expect("auditor at genesis"));
        Self {
            dir: Arc::new(dir),
            params,
            board,
            epochs,
            follower,
            before_last: None,
        }
    }

    /// Advances the follower over the epoch just published.
    async fn follow(&mut self, top: TopCommitment) {
        let Some(follower) = self.follower.as_mut() else {
            return;
        };
        let before = follower.clone();
        let result = match self.dir.audit(top.epoch - 1).await {
            Ok(a) => follower.verify_next(&top, &a.proof).await,
            Err(e) => Err(e),
        };
        match result {
            Ok(()) => self.before_last = Some(before),
            Err(e) => {
                eprintln!(
                    "  WARNING: audit of epoch {} failed: {e}; later audit samples start fresh",
                    top.epoch
                );
                self.follower = None;
                self.before_last = None;
            }
        }
    }

    async fn shard_epochs(&self) -> Vec<u64> {
        self.epochs.to_vec()
    }

    async fn publish(&mut self, batch: Vec<(Vec<u8>, Vec<u8>)>) -> PublishTiming {
        let p = self.dir.publish(batch).await.expect("publish");
        let (top, r) = (p.top, &p.report);
        // Read after the publish returns, so it adds nothing to its time.
        let commitments = self
            .dir
            .commitments_at(top.epoch)
            .await
            .expect("commitments")
            .expect("commitments of the new epoch");
        let board_shard_commitments_bytes =
            commitments.iter().map(|c| c.to_wire().len() as u64).sum();
        self.epochs = Arc::new(commitments.iter().map(S::commitment_epoch).collect());
        self.board.push(top);
        self.follow(top).await;
        let (slowest, max_shard) = r
            .shard_ns
            .iter()
            .copied()
            .enumerate()
            .max_by_key(|&(_, ns)| ns)
            .unwrap_or((0, 0));
        let slowest_shard_parts = r
            .shard_breakdown
            .get(slowest)
            .map(|v| v.iter().cloned().collect())
            .unwrap_or_default();
        PublishTiming {
            total_ms: r.total_ns as f64 / 1e6,
            route_ms: r.route_ns as f64 / 1e6,
            max_shard_ms: max_shard as f64 / 1e6,
            to_shards_bytes: p.to_shards_bytes,
            from_shards_bytes: p.from_shards_bytes,
            board_top_bytes: 8 + top.digest.len() as u64,
            board_shard_commitments_bytes,
            slowest_shard_parts,
        }
    }

    /// The coordinator's statistics (memory) and every shard's (process
    /// memory, storage, masking).
    async fn stats(&self) -> sharded_kd::coordinator::Stats {
        self.dir.stats().await.expect("stats")
    }

    /// The history query for `label`: it depends on the label's shard's
    /// current epoch (IronDict). Shards advance in lockstep, so when they
    /// started together the label's shard need not be asked for.
    async fn history_query(dir: &Sharded<S>, epochs: &[u64], label: &[u8]) -> S::HistoryParams {
        let e = if epochs.iter().all(|&e| e == epochs[0]) {
            epochs[0]
        } else {
            epochs[dir.shard_of(label).await.expect("route") as usize]
        };
        S::history_query(e)
    }

    async fn run(
        dir: &Sharded<S>,
        epochs: &[u64],
        label: &[u8],
        history: bool,
    ) -> sharded_kd::Result<()> {
        if history {
            let q = Self::history_query(dir, epochs, label).await;
            dir.history(label, &q).await.map(drop)
        } else {
            dir.lookup(label).await.map(drop)
        }
    }

    async fn lookup_sample(&self, s: &mut LookupSample, label: &[u8]) -> Measured {
        let (dir, params) = (&self.dir, &self.params);
        let mut m = Measured::default();
        let top = dir.top().await.expect("top");
        let start = Instant::now();
        let served = dir.lookup(label).await.expect("lookup");
        m.value_ns = ns(start);
        let p = served.proof;
        s.shard_idx = p.shard;
        s.shard_server_value_ns = served.shard_server_ns;
        s.coordinator_value_ns = served.coordinator_ns;
        let server_parts = served.breakdown;
        let t = Instant::now();
        m.ok_v = params.verify_lookup(&top, label, &p).is_ok();
        m.value_verify_ns = ns(t);
        m.value_total_ns = ns(start);
        m.value_rtt_ns = served.rtt_ns;
        m.value_processing_ns = served.codec_ns + m.value_verify_ns;
        if m.ok_v {
            let client =
                S::lookup_client_breakdown(&params.inner, &p.at.commitment, label, &p.inner);
            if !client.is_empty() {
                s.lookup_breakdown = breakdown(server_parts, client);
            }
        }
        m.value_bytes = p.to_wire().len() as u64;
        m.inner_value_bytes = p.inner.to_wire().len() as u64;
        m.data_bytes = S::value_len(&p.inner);
        s.shard_overhead_bytes = p.overhead_bytes() as u64;

        let q = Self::history_query(dir, &self.epochs, label).await;
        let start = Instant::now();
        let served = dir.history(label, &q).await.expect("history");
        m.hist_ns = ns(start);
        let h = served.proof;
        s.shard_server_history_ns = served.shard_server_ns;
        s.coordinator_history_ns = served.coordinator_ns;
        let server_parts = served.breakdown;
        let board = |e: u64| self.board.get(e as usize).cloned();
        let t = Instant::now();
        m.ok_h = params.verify_history(&top, board, label, &q, &h).is_ok();
        m.hist_verify_ns = ns(t);
        m.hist_total_ns = ns(start);
        m.hist_rtt_ns = served.rtt_ns;
        m.hist_processing_ns = served.codec_ns + m.hist_verify_ns;
        if m.ok_h {
            let cs: Vec<_> = h.at.iter().map(|o| o.commitment.clone()).collect();
            let client = S::history_client_breakdown(&params.inner, &cs, label, &h.inner);
            if !client.is_empty() {
                s.history_breakdown = breakdown(server_parts, client);
            }
        }
        m.hist_bytes = h.to_wire().len() as u64;
        m.inner_hist_bytes = S::history_bytes(&h.inner);
        m.entries = S::history_entries(&h.inner);
        m
    }

    async fn audit_sample(&self, s: &mut AuditSample) -> bool {
        let dir = &self.dir;
        let g = dir.top().await.expect("top").epoch;
        if g == 0 {
            return false;
        }
        let start = Instant::now();
        let a = dir.audit(g - 1).await.expect("audit");
        s.server_fetch_ns = ns(start);
        s.rtt_ns = a.rtt_ns;
        let codec_ns = a.codec_ns;
        // Shards prove in parallel; generation time is the slowest one.
        s.audit_invariance_ns = a.shard_server_ns.iter().copied().max().unwrap_or(0);
        let p = a.proof;
        s.audit_proof_bytes = p.to_wire().len() as u64;
        s.audit_shards = p.inner.len() as u32;
        let mut auditor = match &self.before_last {
            Some(a) if a.epoch() == g - 1 => a.clone(),
            _ => ShardedAuditor::new(
                self.params.clone(),
                &self.board[g as usize - 1],
                dir.commitments_at(g - 1).await.unwrap().unwrap(),
            )
            .expect("auditor"),
        };
        let next = self.board[g as usize];
        (s.audit_verify_ok, s.audit_verify_ns) =
            on_one_thread(async move { auditor.verify_next(&next, &p).await.is_ok() }).await;
        // Not timed as one span: the auditor's set-up (from the board and
        // past commitments) between fetch and verification is not counted.
        s.client_processing_ns = codec_ns + s.audit_verify_ns;
        s.client_e2e_ns = s.rtt_ns + s.client_processing_ns;
        (s.prev_epoch, s.next_epoch) = (g - 1, g);
        true
    }
}

impl<S: BenchScheme> ShardedTarget<S> {
    /// One history query of `depth` (a number of most recent changes, or
    /// `full`) for `label_idx`: coordinator and shard time, client
    /// verification, bytes, and the cost breakdown.
    async fn history_depth_sample(&self, label_idx: u64, depth: &str) -> serde_json::Value {
        let (dir, params) = (&self.dir, &self.params);
        let label = label_of(label_idx);
        let n = S::depth_query(match depth {
            "full" => None,
            d => Some(d.parse().expect("--history-depths: a number or `full`")),
        })
        .expect("this directory answers history depths");
        let top = dir.top().await.expect("top");
        let start = Instant::now();
        let served = match dir.history(&label, &n).await {
            Ok(h) => h,
            Err(e) => {
                return json!({ "depth": depth, "label_idx": label_idx, "ok": false,
                               "error": e.to_string() })
            }
        };
        let client_ns = ns(start);
        let (coordinator_ns, shard_server_ns) = (served.coordinator_ns, served.shard_server_ns);
        let (rtt_ns, codec_ns) = (served.rtt_ns, served.codec_ns);
        let server_parts = served.breakdown;
        let h = served.proof;
        let board = |e: u64| self.board.get(e as usize).cloned();
        let t = Instant::now();
        let ok = params.verify_history(&top, board, &label, &n, &h).is_ok();
        let verify_ns = ns(t);
        let total_ns = ns(start);
        let breakdown_map = if ok {
            let cs: Vec<_> = h.at.iter().map(|o| o.commitment.clone()).collect();
            breakdown(
                server_parts,
                S::history_client_breakdown(&params.inner, &cs, &label, &h.inner),
            )
        } else {
            BTreeMap::new()
        };
        json!({
            "depth": depth,
            "label_idx": label_idx,
            "ok": ok,
            "entries": S::history_entries(&h.inner),
            "complete": S::history_complete(&h.inner),
            "client_ns": client_ns,
            "rtt_ns": rtt_ns,
            "client_processing_ns": codec_ns + verify_ns,
            "total_ns": total_ns,
            "coordinator_ns": coordinator_ns,
            "shard_server_ns": shard_server_ns,
            "verify_ns": verify_ns,
            "bytes": h.to_wire().len(),
            "inner_bytes": h.inner.to_wire().len(),
            "breakdown": breakdown_map,
        })
    }
}

/// Per depth: how many queries were answered and verified, their median
/// shard time, verify time, bytes and entries, and the latency
/// distribution (p50/p90/p99/max) of each part.
fn history_depth_summary(depths: &[String], samples: &[serde_json::Value]) -> serde_json::Value {
    let per_depth: Vec<serde_json::Value> = depths
        .iter()
        .map(|d| {
            let of: Vec<&serde_json::Value> = samples
                .iter()
                .filter(|s| s["depth"] == d.as_str())
                .collect();
            let ok: Vec<&&serde_json::Value> = of.iter().filter(|s| s["ok"] == true).collect();
            let med = |k: &str| pct(ok.iter().filter_map(|s| s[k].as_f64()).collect(), 50.0);
            let tails = |k: &str| tails_ms(ok.iter().filter_map(|s| s[k].as_f64()).collect());
            json!({
                "total_ms": tails("total_ns"),
                "rtt_ms": tails("rtt_ns"),
                "client_processing_ms": tails("client_processing_ns"),
                "verify_ms": tails("verify_ns"),
                "coordinator_ms": tails("coordinator_ns"),
                "shard_server_ms": tails("shard_server_ns"),
                "depth": d,
                "queries": of.len(),
                "verified": ok.len(),
                "median_shard_server_ms": med("shard_server_ns") / 1e6,
                "median_verify_ms": med("verify_ns") / 1e6,
                "median_rtt_ms": med("rtt_ns") / 1e6,
                "median_client_processing_ms": med("client_processing_ns") / 1e6,
                "median_total_ms": med("total_ns") / 1e6,
                "median_bytes": med("bytes"),
                "median_entries": med("entries"),
            })
        })
        .collect();
    json!(per_depth)
}

impl<S: BenchScheme + FastForwardScheme> ShardedTarget<S> {
    /// A client fast-forwards its label's shard to the current epoch.
    async fn fast_forward_sample(&self, sample_idx: usize, label: &[u8]) -> FastForwardSample {
        let dir = &self.dir;
        let top = dir.top().await.expect("top");
        let t = Instant::now();
        let served = dir.fast_forward_prove(label).await.expect("fast-forward");
        let fetch_ns = ns(t);
        let (rtt_ns, codec_ns) = (served.rtt_ns, served.codec_ns);
        let p = served.proof;
        let mut s = FastForwardSample {
            sample_idx,
            shard_idx: p.shard,
            global_epoch: top.epoch,
            shard_epoch: S::commitment_epoch(&p.at.commitment),
            server_fetch_ns: fetch_ns,
            rtt_ns,
            shard_server_ns: served.shard_server_ns,
            proof_bytes: p.to_wire().len() as u64,
            inner_proof_bytes: p.inner.to_wire().len() as u64,
            ..Default::default()
        };
        let parts = served.breakdown;
        let part = |k: &str| parts.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
        s.cached = part("cached") == Some(1);
        s.compress_ns = part("compress_ns").unwrap_or(0);
        s.wait_fold_ns = part("wait_fold_ns").unwrap_or(0);
        s.fold_ns = part("fold_ns").unwrap_or(0);
        s.fold_backlog = part("fold_backlog").unwrap_or(0);
        s.folds = part("folds").unwrap_or(0);
        s.fold_median_ns = part("fold_median_ns").unwrap_or(0);
        s.fold_max_ns = part("fold_max_ns").unwrap_or(0);
        let (params, label) = (self.params.clone(), label.to_vec());
        (s.verify_ok, s.verify_ns) =
            on_one_thread(
                async move { params.fast_forward_verify(&top, &label, &p).await.is_ok() },
            )
            .await;
        s.client_processing_ns = codec_ns + s.verify_ns;
        s.client_e2e_ns = fetch_ns + s.verify_ns;
        s
    }
}

/// `phase_memory`'s reading, named for its phase.
fn phase_entry(phase: &str, mut reading: serde_json::Value) -> serde_json::Value {
    reading["phase"] = json!(phase);
    mysql_window(&mut reading);
    reading
}

/// Adds each shard's MySQL buffer-pool activity since the previous reading
/// (`mysql.window_*`, from the cumulative `mysql.*` counters): page reads
/// asked for, those from disk, and the share served from memory.
fn mysql_window(reading: &mut serde_json::Value) {
    static PREV: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
    let Some(shards) = reading["shards"].as_array_mut() else {
        return;
    };
    let mut prev = PREV.lock().unwrap();
    prev.resize(shards.len(), (0, 0, 0));
    for (s, p) in shards.iter_mut().zip(prev.iter_mut()) {
        let get = |k: &str| s[k].as_u64();
        let (Some(req), Some(disk), Some(bytes)) = (
            get("mysql.bp_read_requests"),
            get("mysql.bp_disk_reads"),
            get("mysql.data_read_bytes"),
        ) else {
            continue;
        };
        // A restarted MySQL starts its counters over.
        let since = if req >= p.0 { *p } else { (0, 0, 0) };
        let (dreq, ddisk) = (req - since.0, disk.saturating_sub(since.1));
        s["mysql.window_bp_read_requests"] = json!(dreq);
        s["mysql.window_bp_disk_reads"] = json!(ddisk);
        s["mysql.window_data_read_bytes"] = json!(bytes.saturating_sub(since.2));
        if dreq > 0 {
            s["mysql.window_hit_pct"] = json!(100.0 * (1.0 - ddisk as f64 / dreq as f64));
        }
        *p = (req, disk, bytes);
    }
}

/// One line per level: per phase, the largest shard-server peak and the
/// coordinator's peak (MiB), and the least memory available on any shard
/// machine (GiB; unsharded: this machine).
fn print_memory(memory: &[serde_json::Value]) {
    let mib = |kb: u64| kb as f64 / 1024.0;
    let gib = |kb: u64| kb as f64 / (1u64 << 20) as f64;
    let parts: Vec<String> = memory
        .iter()
        .map(|p| {
            let shards = || p["shards"].as_array().into_iter().flatten();
            let coord = |k: &str| p["coordinator"][k].as_u64().unwrap_or(0);
            let shard_peak = shards()
                .filter_map(|s| s["window_peak_rss_kb"].as_u64())
                .max()
                .unwrap_or(0);
            let min_avail = shards()
                .filter_map(|s| s["window_min_machine_available_kb"].as_u64())
                .min()
                .unwrap_or_else(|| coord("window_min_machine_available_kb"));
            let hits: Vec<f64> = shards()
                .filter_map(|s| s["mysql.window_hit_pct"].as_f64())
                .collect();
            let hit = if hits.is_empty() {
                String::new()
            } else {
                format!(
                    " (MySQL buffer-pool hits min {:.1}%)",
                    hits.iter().copied().fold(f64::INFINITY, f64::min)
                )
            };
            let ff = match p["fast_forward_server"]["window_peak_rss_kb"].as_u64() {
                Some(kb) => format!(" (fast-forward server {:.0} MiB)", mib(kb)),
                None => String::new(),
            };
            format!(
                "{} {:.0}/{:.0} MiB {:.1} GiB{hit}{ff}",
                p["phase"].as_str().unwrap_or("?"),
                mib(shard_peak),
                mib(coord("window_peak_rss_kb")),
                gib(min_avail)
            )
        })
        .collect();
    eprintln!(
        "  memory (shard peak/coordinator peak, least available on a shard): {}",
        parts.join(", ")
    );
}

/// The system under test.
enum Target {
    /// One AKD directory over MySQL, in process.
    Unsharded {
        shard: Arc<MySqlAkdShard>,
        pp: Vec<u8>,
        prev: AkdCommitment,
        cur: AkdCommitment,
    },
    ShardedAkd(Box<ShardedTarget<AkdScheme>>),
    ShardedIron(Box<ShardedTarget<IronScheme>>),
    ShardedAegon(Box<ShardedTarget<AegonScheme>>),
}

/// What the throughput sweep hammers.
#[derive(Clone)]
enum LookupHandle {
    Unsharded(Arc<MySqlAkdShard>),
    ShardedAkd(Arc<Sharded<AkdScheme>>, Arc<Vec<u64>>),
    ShardedIron(Arc<Sharded<IronScheme>>, Arc<Vec<u64>>),
    ShardedAegon(Arc<Sharded<AegonScheme>>, Arc<Vec<u64>>),
}

impl LookupHandle {
    /// Every shard's epoch, as the client last saw them (sharded).
    fn epochs(&self) -> Vec<u64> {
        match self {
            Self::Unsharded(_) => Vec::new(),
            Self::ShardedAkd(_, e) | Self::ShardedIron(_, e) | Self::ShardedAegon(_, e) => {
                e.to_vec()
            }
        }
    }

    /// Cumulative CPU counters of the coordinator and every shard machine
    /// (sharded; `None` unsharded or if they cannot be read).
    async fn cpu(&self) -> Option<sharded_kd::coordinator::Stats> {
        match self {
            Self::Unsharded(_) => None,
            Self::ShardedAkd(d, _) => d.cpu().await.ok(),
            Self::ShardedIron(d, _) => d.cpu().await.ok(),
            Self::ShardedAegon(d, _) => d.cpu().await.ok(),
        }
    }

    async fn run(&self, label: &[u8], history: bool) -> sharded_kd::Result<()> {
        match (self, history) {
            (Self::Unsharded(s), false) => s.lookup(label).await.map(drop),
            (Self::Unsharded(s), true) => s.history(label, &akd_history()).await.map(drop),
            (Self::ShardedAkd(d, e), h) => ShardedTarget::run(d, e, label, h).await,
            (Self::ShardedIron(d, e), h) => ShardedTarget::run(d, e, label, h).await,
            (Self::ShardedAegon(d, e), h) => ShardedTarget::run(d, e, label, h).await,
        }
    }
}

impl Target {
    /// Memory over the phase that just ended, read between timed phases
    /// (`memwatch` windows: each process's exact peak resident set, its
    /// machine's peak use; each read starts the next phase's window):
    ///
    /// * sharded: every shard's statistics (memory, storage, masking), the
    ///   coordinator's, and this process's (the client's);
    /// * unsharded: the directory runs in this process, so its memory is
    ///   the coordinator's; the shard entry is the MySQL database size.
    async fn phase_memory(&self, mysql: &MySqlArgs) -> serde_json::Value {
        fn map(v: Vec<(String, u64)>) -> BTreeMap<String, u64> {
            v.into_iter().collect()
        }
        let remote = match self {
            Self::Unsharded { .. } => None,
            Self::ShardedAkd(t) => Some(t.stats().await),
            Self::ShardedIron(t) => Some(t.stats().await),
            Self::ShardedAegon(t) => Some(t.stats().await),
        };
        let local = map(sharded_kd::memwatch::take());
        match remote {
            Some(r) => {
                let mut v = json!({
                    "shards": r.shards.into_iter().map(map).collect::<Vec<_>>(),
                    "coordinator": map(r.coordinator),
                    "client": local,
                });
                // Aegon with fast-forward on its own server (kd_ff_server).
                if !r.fast_forward_server.is_empty() {
                    v["fast_forward_server"] = json!(map(r.fast_forward_server));
                }
                v
            }
            None => {
                let mut m = BTreeMap::new();
                if let Some(b) = kd_bench::mysql_db_bytes(mysql).await {
                    m.insert("mysql_bytes".to_string(), b);
                }
                json!({ "shards": [m], "coordinator": local })
            }
        }
    }

    fn handle(&self) -> LookupHandle {
        match self {
            Self::Unsharded { shard, .. } => LookupHandle::Unsharded(Arc::clone(shard)),
            Self::ShardedAkd(t) => LookupHandle::ShardedAkd(t.dir.clone(), t.epochs.clone()),
            Self::ShardedIron(t) => LookupHandle::ShardedIron(t.dir.clone(), t.epochs.clone()),
            Self::ShardedAegon(t) => LookupHandle::ShardedAegon(t.dir.clone(), t.epochs.clone()),
        }
    }

    async fn shard_epochs(&self) -> Vec<u64> {
        match self {
            Self::Unsharded { cur, .. } => vec![cur.epoch],
            Self::ShardedAkd(t) => t.shard_epochs().await,
            Self::ShardedIron(t) => t.shard_epochs().await,
            Self::ShardedAegon(t) => t.shard_epochs().await,
        }
    }

    async fn publish(&mut self, batch: Vec<(Vec<u8>, Vec<u8>)>) -> PublishTiming {
        match self {
            Self::Unsharded {
                shard, prev, cur, ..
            } => {
                let t = Instant::now();
                let c = shard.publish(batch).await.expect("publish");
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let board = c.to_wire().len() as u64;
                *prev = std::mem::replace(cur, c);
                PublishTiming {
                    total_ms: ms,
                    route_ms: 0.0,
                    max_shard_ms: 0.0, // sharded-only column
                    to_shards_bytes: 0,
                    from_shards_bytes: 0,
                    board_top_bytes: board,
                    board_shard_commitments_bytes: 0,
                    slowest_shard_parts: BTreeMap::new(),
                }
            }
            Self::ShardedAkd(t) => t.publish(batch).await,
            Self::ShardedIron(t) => t.publish(batch).await,
            Self::ShardedAegon(t) => t.publish(batch).await,
        }
    }

    async fn lookup_sample(&self, sample_idx: usize, label_idx: u64) -> LookupSample {
        let label = label_of(label_idx);
        let mut s = LookupSample {
            sample_idx,
            label_idx,
            ..Default::default()
        };
        let m = match self {
            Self::Unsharded { shard, pp, cur, .. } => {
                let mut m = Measured::default();
                let t = Instant::now();
                let p = shard.lookup(&label).await.expect("lookup");
                m.value_ns = ns(t);
                let t = Instant::now();
                m.ok_v = AkdScheme::verify_lookup(pp, cur, &label, &p).is_ok();
                m.value_verify_ns = ns(t);
                (m.value_rtt_ns, m.value_processing_ns) = (m.value_ns, m.value_verify_ns);
                m.value_total_ns = m.value_ns + m.value_verify_ns;
                m.value_bytes = p.to_wire().len() as u64;
                m.inner_value_bytes = m.value_bytes;
                m.data_bytes = AkdScheme::value_len(&p);

                let t = Instant::now();
                let h = shard
                    .history(&label, &akd_history())
                    .await
                    .expect("history");
                m.hist_ns = ns(t);
                let t = Instant::now();
                m.ok_h = AkdScheme::verify_history(
                    pp,
                    std::slice::from_ref(cur),
                    &label,
                    &akd_history(),
                    &h,
                )
                .is_ok();
                m.hist_verify_ns = ns(t);
                (m.hist_rtt_ns, m.hist_processing_ns) = (m.hist_ns, m.hist_verify_ns);
                m.hist_total_ns = m.hist_ns + m.hist_verify_ns;
                m.inner_hist_bytes = AkdScheme::history_bytes(&h);
                m.hist_bytes = m.inner_hist_bytes;
                m.entries = AkdScheme::history_entries(&h);
                s.shard_server_value_ns = m.value_ns;
                s.shard_server_history_ns = m.hist_ns;
                m
            }
            Self::ShardedAkd(t) => t.lookup_sample(&mut s, &label).await,
            Self::ShardedIron(t) => t.lookup_sample(&mut s, &label).await,
            Self::ShardedAegon(t) => t.lookup_sample(&mut s, &label).await,
        };
        // Legacy fields (see records.rs): client_* = server call time.
        s.server_lookup_label_ns = m.value_ns;
        s.server_lookup_value_ns = m.value_ns;
        s.client_lookup_label_ns = m.value_ns;
        s.client_lookup_value_ns = m.value_ns;
        s.server_lookup_history_ns = m.hist_ns;
        s.server_lookup_label_history_ns = m.hist_ns;
        s.client_lookup_history_ns = m.hist_ns;
        s.client_lookup_label_history_ns = m.hist_ns;
        s.history_entries = m.entries;
        s.label_lookup_proof_bytes = m.value_bytes;
        s.label_lookup_total_bytes = m.value_bytes;
        s.value_lookup_data_bytes = m.data_bytes;
        s.value_lookup_proof_bytes = m.value_bytes;
        s.value_lookup_total_bytes = m.value_bytes + m.data_bytes;
        s.value_history_lookup_proof_bytes = m.hist_bytes;
        s.value_history_lookup_total_bytes = m.hist_bytes;
        s.label_history_lookup_proof_bytes = m.hist_bytes;
        s.label_history_lookup_total_bytes = m.hist_bytes;
        s.label_response_wire_bytes = m.value_bytes;
        s.value_response_wire_bytes = m.value_bytes + m.data_bytes;
        s.history_response_wire_bytes = m.hist_bytes;
        s.label_history_response_wire_bytes = m.hist_bytes;
        // Real verification.
        s.verify_lookup_value_ns = m.value_verify_ns;
        s.verify_lookup_history_ns = m.hist_verify_ns;
        s.client_e2e_lookup_value_ns = m.value_total_ns;
        s.client_e2e_lookup_history_ns = m.hist_total_ns;
        s.rtt_lookup_value_ns = m.value_rtt_ns;
        s.rtt_lookup_history_ns = m.hist_rtt_ns;
        s.client_processing_lookup_value_ns = m.value_processing_ns;
        s.client_processing_lookup_history_ns = m.hist_processing_ns;
        s.verify_ok = m.ok_v && m.ok_h;
        s.akd_value_proof_bytes = m.inner_value_bytes;
        s.akd_history_proof_bytes = m.inner_hist_bytes;
        s
    }

    async fn audit_sample(&self, sample_idx: usize, epoch_updates: u64) -> Option<AuditSample> {
        let mut s = AuditSample {
            sample_idx,
            audit_epoch_updates: epoch_updates,
            ..Default::default()
        };
        let ok = match self {
            Self::Unsharded {
                shard,
                pp,
                prev,
                cur,
            } => {
                if cur.epoch == 0 {
                    return None;
                }
                let t = Instant::now();
                let p = shard.audit(prev.epoch).await.expect("audit");
                s.audit_invariance_ns = ns(t);
                s.server_fetch_ns = s.audit_invariance_ns;
                s.audit_proof_bytes = p.to_wire().len() as u64;
                let (pp, prev2, cur2) = (pp.clone(), prev.clone(), cur.clone());
                (s.audit_verify_ok, s.audit_verify_ns) = on_one_thread(async move {
                    AkdScheme::verify_audit(&pp, &mut (), &prev2, &cur2, &p)
                        .await
                        .is_ok()
                })
                .await;
                (s.prev_epoch, s.next_epoch, s.audit_shards) = (prev.epoch, cur.epoch, 1);
                true
            }
            Self::ShardedAkd(t) => t.audit_sample(&mut s).await,
            Self::ShardedIron(t) => t.audit_sample(&mut s).await,
            Self::ShardedAegon(t) => t.audit_sample(&mut s).await,
        };
        ok.then_some(s)
    }
}

/// One client's part of a closed-loop throughput step.
struct LoopResult {
    /// Latency of each counted request, in microseconds.
    lat_us: Vec<u64>,
    /// When each counted request finished, ms since the window opened.
    finish_ms: Vec<u32>,
    errors: u64,
    first_error: Option<String>,
    window_s: f64,
    /// This machine's CPU use over the window, percent of all cores.
    cpu_pct: f64,
}

/// Closed loop: `c` tasks issue requests back to back. After the warmup,
/// a measurement window opens; a request is counted (in qps and in the
/// latency percentiles) only if it starts after the window opens and
/// finishes before it closes. Requests draining after the window are not
/// counted, and `window_s` is the window alone.
///
/// (The original harness counted warmup latencies in its percentiles and
/// drained requests in its qps; this one does not.)
async fn closed_loop(
    h: LookupHandle,
    c: usize,
    warmup: Duration,
    window: Duration,
    history: bool,
    labels: u64,
    seed: u64,
) -> LoopResult {
    let measuring = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let errors = Arc::new(AtomicU64::new(0));
    let first_error = Arc::new(Mutex::new(None::<String>));
    let lat = Arc::new(Mutex::new(Vec::<(u64, Instant)>::new()));
    let tasks: Vec<_> = (0..c)
        .map(|tid| {
            let (h, measuring, stop, errors, first_error, lat) = (
                h.clone(),
                measuring.clone(),
                stop.clone(),
                errors.clone(),
                first_error.clone(),
                lat.clone(),
            );
            tokio::spawn(async move {
                let mut rng = StdRng::seed_from_u64(seed.wrapping_add(tid as u64));
                let mut local = Vec::new();
                while !stop.load(Ordering::Acquire) {
                    let label = label_of(rng.random_range(0..labels));
                    let in_window = measuring.load(Ordering::Acquire);
                    let t = Instant::now();
                    let r = h.run(&label, history).await;
                    let us = t.elapsed().as_micros() as u64;
                    if !in_window || stop.load(Ordering::Acquire) {
                        continue; // warmup, or finished after the window closed
                    }
                    if let Err(e) = r {
                        if errors.fetch_add(1, Ordering::Relaxed) == 0 {
                            *first_error.lock().unwrap() = Some(e.to_string());
                        }
                    } else {
                        local.push((us, Instant::now()));
                    }
                }
                lat.lock().unwrap().extend(local);
            })
        })
        .collect();
    tokio::time::sleep(warmup).await;
    measuring.store(true, Ordering::Release);
    let cpu0 = cpu_ticks();
    let t0 = Instant::now();
    tokio::time::sleep(window).await;
    stop.store(true, Ordering::Release);
    let window_s = t0.elapsed().as_secs_f64();
    let cpu = cpu_pct(cpu0, cpu_ticks());
    for t in tasks {
        let _ = t.await;
    }
    let done = std::mem::take(&mut *lat.lock().unwrap());
    let finish_ms = done
        .iter()
        .map(|(_, at)| at.saturating_duration_since(t0).as_millis() as u32)
        .collect();
    let lat_us = done.into_iter().map(|(us, _)| us).collect();
    let first_error = first_error.lock().unwrap().take();
    LoopResult {
        lat_us,
        finish_ms,
        errors: errors.load(Ordering::Relaxed),
        first_error,
        window_s,
        cpu_pct: cpu,
    }
}

type LoadClient = kd_bench::load::load_client::LoadClient<tonic::transport::Channel>;

/// Connects to the load clients (`--load-clients`).
async fn connect_load_clients(addrs: &[String]) -> Vec<(String, LoadClient)> {
    let mut out = Vec::new();
    for a in addrs {
        let url = if a.contains("://") {
            a.clone()
        } else {
            format!("http://{a}")
        };
        let c = LoadClient::connect(url)
            .await
            .unwrap_or_else(|e| panic!("connect to load client {a}: {e}"))
            .max_decoding_message_size(256 << 20);
        out.push((a.clone(), c));
    }
    out
}

/// Throughput over concurrency. Each step's concurrency is split evenly
/// between this client and the load clients, which start together and run
/// the same warmup and window; their counted requests are merged.
async fn throughput_sweep(
    h: LookupHandle,
    total: u64,
    args: &Args,
    loaders: &[(String, LoadClient)],
    history: bool,
) -> Vec<ConcSample> {
    let kind = if history { "history" } else { "lookup" };
    let warmup = Duration::from_secs(args.throughput_warmup_secs);
    let window = Duration::from_secs(args.throughput_window_secs);
    let epochs = h.epochs();
    // With load clients, they alone generate the load: this client stays a
    // one-thread measuring client (`--client-threads`).
    let k = loaders.len().max(1);
    let main_share = |c: usize| if loaders.is_empty() { c } else { 0 };
    let mut out = Vec::new();
    for &c in &args.throughput_concurrencies {
        let share = |i: usize| c / k + usize::from(i < c % k);
        let remote = loaders.iter().enumerate().map(|(i, (addr, client))| {
            let (mut client, addr, n) = (client.clone(), addr.clone(), share(i));
            let req = kd_bench::load::RunRequest {
                concurrency: n as u32,
                warmup_ms: warmup.as_millis() as u64,
                window_ms: window.as_millis() as u64,
                history,
                labels: total,
                epochs: epochs.clone(),
                history_window: history_window() as u64,
                seed: 0x42 + ((i as u64 + 1) << 32),
            };
            async move {
                if n == 0 {
                    return None;
                }
                let r = client
                    .run(req)
                    .await
                    .unwrap_or_else(|e| panic!("load client {addr}: {}", e.message()))
                    .into_inner();
                Some((addr, n, r))
            }
        });
        let local = closed_loop(
            h.clone(),
            main_share(c),
            warmup,
            window,
            history,
            total,
            0x42,
        );
        // Server CPU over the measurement window: counters read when it
        // opens and when it closes (the clients start together).
        let probe = {
            let h = h.clone();
            async move {
                tokio::time::sleep(warmup).await;
                let a = h.cpu().await;
                tokio::time::sleep(window).await;
                let b = h.cpu().await;
                a.zip(b)
            }
        };
        let (local, remote, cpu) =
            tokio::join!(local, futures_util::future::join_all(remote), probe);
        let server_cpu = cpu.map(|(a, b)| server_cpu(&a, &b));

        let mut lat_us = Vec::new();
        let mut finishes = Vec::new();
        let mut clients = Vec::new();
        let mut first_error = local.first_error.clone();
        let mut add =
            |client: String, n: usize, lat: Vec<u64>, errors: u64, window_s: f64, cpu_pct: f64| {
                clients.push(ClientShare {
                    client,
                    concurrency: n,
                    n_requests: lat.len() as u64,
                    errors,
                    window_s,
                    qps: lat.len() as f64 / window_s,
                    cpu_pct,
                });
                lat_us.extend(lat);
            };
        if main_share(c) > 0 {
            add(
                "main".into(),
                main_share(c),
                local.lat_us,
                local.errors,
                local.window_s,
                local.cpu_pct,
            );
            finishes.push(local.finish_ms);
        }
        for (addr, n, r) in remote.into_iter().flatten() {
            if first_error.is_none() && !r.first_error.is_empty() {
                first_error = Some(format!("{addr}: {}", r.first_error));
            }
            add(addr, n, r.latencies_us, r.errors, r.window_s, r.cpu_pct);
            finishes.push(r.finish_ms);
        }
        if let Some(e) = first_error {
            eprintln!("  {kind} throughput c={c}: first error: {e}");
        }
        let ms: Vec<f64> = lat_us.into_iter().map(|u| u as f64 / 1e3).collect();
        let latency_ms = kd_bench::records::spread(&ms);
        let qps_per_second = kd_bench::records::spread(&kd_bench::records::per_second_counts(
            &finishes,
            local.window_s,
        ));
        let max_cpu = clients.iter().map(|s| s.cpu_pct).fold(0.0, f64::max);
        let sample = ConcSample {
            concurrency: c,
            n_requests: ms.len() as u64,
            errors: clients.iter().map(|s| s.errors).sum(),
            window_s: local.window_s,
            qps: clients.iter().map(|s| s.qps).sum(),
            latency_ms_p50: pct(ms.clone(), 50.0),
            latency_ms_p90: pct(ms.clone(), 90.0),
            latency_ms_p99: pct(ms, 99.0),
            latency_ms,
            qps_per_second,
            client_bound: max_cpu > CLIENT_BOUND_PCT,
            clients,
            server_cpu,
        };
        let servers = match &sample.server_cpu {
            Some(s) => format!(
                ", shard machines CPU mean {:.0}% max {:.0}% (process mean {:.0}%), coordinator {:.0}%",
                s.shard_machine_pct_mean,
                s.shard_machine_pct_max,
                s.shard_process_pct_mean,
                s.coordinator_machine_pct
            ),
            None => String::new(),
        };
        eprintln!(
            "  {kind} throughput c={c}: {:.0} qps p50={:.1}ms p90={:.1}ms p99={:.1}ms errors={} ({k} clients, busiest CPU {max_cpu:.0}%{servers}){}",
            sample.qps,
            sample.latency_ms_p50,
            sample.latency_ms_p90,
            sample.latency_ms_p99,
            sample.errors,
            if sample.client_bound { " CLIENT-BOUND: add load clients" } else { "" }
        );
        out.push(sample);
    }
    out
}

/// Server CPU use between two readings of the cumulative counters.
fn server_cpu(
    a: &sharded_kd::coordinator::Stats,
    b: &sharded_kd::coordinator::Stats,
) -> kd_bench::records::ServerCpu {
    let get = |s: &[(String, u64)], k: &str| s.iter().find(|(n, _)| n == k).map_or(0, |(_, v)| *v);
    // (machine busy %, process %) between the readings.
    let pcts = |x: &[(String, u64)], y: &[(String, u64)]| {
        let total =
            get(y, "machine_cpu_total_ticks").saturating_sub(get(x, "machine_cpu_total_ticks"));
        if total == 0 {
            return (0.0, 0.0);
        }
        let d = |k| get(y, k).saturating_sub(get(x, k)) as f64 * 100.0 / total as f64;
        (d("machine_cpu_busy_ticks"), d("process_cpu_ticks"))
    };
    let shards: Vec<kd_bench::records::ShardCpu> = a
        .shards
        .iter()
        .zip(&b.shards)
        .map(|(x, y)| {
            let (machine_pct, process_pct) = pcts(x, y);
            kd_bench::records::ShardCpu {
                machine_pct,
                process_pct,
            }
        })
        .collect();
    let n = shards.len().max(1) as f64;
    let (coordinator_machine_pct, coordinator_process_pct) = pcts(&a.coordinator, &b.coordinator);
    kd_bench::records::ServerCpu {
        shard_machine_pct_mean: shards.iter().map(|s| s.machine_pct).sum::<f64>() / n,
        shard_machine_pct_max: shards.iter().map(|s| s.machine_pct).fold(0.0, f64::max),
        shard_process_pct_mean: shards.iter().map(|s| s.process_pct).sum::<f64>() / n,
        coordinator_machine_pct,
        coordinator_process_pct,
        shards,
    }
}

/// A load client's connection to the coordinator, by directory.
enum LoadDir {
    Akd(Arc<Sharded<AkdScheme>>),
    Iron(Arc<Sharded<IronScheme>>),
    Aegon(Arc<Sharded<AegonScheme>>),
}

impl LoadDir {
    fn handle(&self, epochs: Vec<u64>) -> LookupHandle {
        let e = Arc::new(epochs);
        match self {
            Self::Akd(d) => LookupHandle::ShardedAkd(d.clone(), e),
            Self::Iron(d) => LookupHandle::ShardedIron(d.clone(), e),
            Self::Aegon(d) => LookupHandle::ShardedAegon(d.clone(), e),
        }
    }
}

struct LoadService {
    dir: LoadDir,
}

#[tonic::async_trait]
impl kd_bench::load::load_server::Load for LoadService {
    async fn run(
        &self,
        req: tonic::Request<kd_bench::load::RunRequest>,
    ) -> Result<tonic::Response<kd_bench::load::RunReply>, tonic::Status> {
        let r = req.into_inner();
        let w = *HISTORY_WINDOW.get_or_init(|| r.history_window as usize);
        if w as u64 != r.history_window {
            return Err(tonic::Status::invalid_argument(format!(
                "history window {} after {w}",
                r.history_window
            )));
        }
        let out = closed_loop(
            self.dir.handle(r.epochs),
            r.concurrency as usize,
            Duration::from_millis(r.warmup_ms),
            Duration::from_millis(r.window_ms),
            r.history,
            r.labels.max(1),
            r.seed,
        )
        .await;
        Ok(tonic::Response::new(kd_bench::load::RunReply {
            latencies_us: out.lat_us,
            finish_ms: out.finish_ms,
            errors: out.errors,
            first_error: out.first_error.unwrap_or_default(),
            window_s: out.window_s,
            cpu_pct: out.cpu_pct,
        }))
    }
}

/// `--mode load`: connects to the coordinator without parameters and
/// serves the load-control service until killed.
async fn serve_load(args: &Args) {
    let addr = args
        .coordinator
        .as_deref()
        .expect("load mode needs --coordinator");
    let tls = args.coordinator_tls_ca.as_ref().map(|ca| {
        sharded_kd::remote::client_tls(ca, args.coordinator_tls_domain.as_deref())
            .expect("--coordinator-tls-ca")
    });
    async fn connect<S: VkdScheme>(
        addr: &str,
        max_conns: usize,
        tls: Option<sharded_kd::remote::ClientTlsConfig>,
    ) -> Arc<Sharded<S>> {
        Arc::new(
            Sharded::<S>::connect_unverified(addr, max_conns, tls)
                .await
                .expect("connect to the coordinator"),
        )
    }
    let dir = match args.dict {
        Dict::Akd => LoadDir::Akd(connect(addr, args.max_conns, tls).await),
        Dict::Irondict => LoadDir::Iron(connect(addr, args.max_conns, tls).await),
        Dict::Aegon => LoadDir::Aegon(connect(addr, args.max_conns, tls).await),
    };
    let listen: std::net::SocketAddr = args.load_listen.parse().expect("--load-listen");
    // Scripts wait for this line.
    eprintln!(
        "kd_bench load client: {:?} via {addr}, serving on {listen}",
        args.dict
    );
    tonic::transport::Server::builder()
        .add_service(
            kd_bench::load::load_server::LoadServer::new(LoadService { dir })
                .max_encoding_message_size(256 << 20),
        )
        .serve(listen)
        .await
        .expect("load-control service");
}

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    // Memory monitoring for this process (see `phase_memory`).
    sharded_kd::memwatch::start();
    let args = Args::parse();
    if let Mode::Load = args.mode {
        return serve_load(&args).await;
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.client_threads.max(1))
        .build_global()
        .expect("the global rayon pool is configured once, at start-up");
    assert!(
        args.history_window > 0,
        "--history-window must be at least 1"
    );
    HISTORY_WINDOW.set(args.history_window).unwrap();
    let setup = Instant::now();
    let mut kzh_k = 0;
    let tls = args.coordinator_tls_ca.as_ref().map(|ca| {
        sharded_kd::remote::client_tls(ca, args.coordinator_tls_domain.as_deref())
            .expect("--coordinator-tls-ca")
    });
    let coordinator = || {
        args.coordinator
            .as_deref()
            .expect("sharded mode needs --coordinator")
    };
    let mut target = match (args.mode, args.dict) {
        (Mode::Unsharded, Dict::Akd) => {
            let shard = open_mysql_shard(&args.mysql).await;
            let cur = shard.commitment().await.expect("commitment");
            Target::Unsharded {
                shard: Arc::new(shard),
                pp: akd_vrf_public_key().await,
                prev: cur.clone(),
                cur,
            }
        }
        (Mode::Unsharded, Dict::Irondict | Dict::Aegon) => {
            panic!("unsharded mode runs AKD over MySQL only")
        }
        (Mode::Load, _) => unreachable!("handled above"),
        (Mode::Sharded, Dict::Akd) => Target::ShardedAkd(Box::new(
            ShardedTarget::connect(
                coordinator(),
                args.n_shards,
                akd_vrf_public_key().await,
                args.max_conns,
                tls,
            )
            .await,
        )),
        (Mode::Sharded, Dict::Irondict) => {
            // The verifier key of the shards' SRS (same seed, same SRS).
            let log_shard = shard_log_capacity(&args);
            let vk: iron_key::params::IronVerifierKey<ark_bn254::Bn254> = match &args.verifier_key {
                Some(path) => kd_bench::read_verifier_key(path).expect("load the verifier key"),
                None => IronVkd::insecure_params(log_shard, args.zk, args.iron_seed)
                    .expect("IronDict setup")
                    .verifier_key(),
            };
            assert_eq!(
                vk.log_capacity, log_shard,
                "verifier key is for another shard size"
            );
            kzh_k = vk.vk.get_dimensions().len();
            Target::ShardedIron(Box::new(
                ShardedTarget::connect(coordinator(), args.n_shards, vk, args.max_conns, tls).await,
            ))
        }
        (Mode::Sharded, Dict::Aegon) => {
            // The shards' verifier context (same shape, same test SRS) and,
            // for fast-forward, the Nova parameters for it.
            let log_shard = shard_log_capacity(&args);
            kzh_k = aegon_kzh_k(&args);
            let slot_vrf = match &args.slot_vrf_pk {
                Some(h) => aegon::VrfVerifier::from_public_key_bytes(
                    &hex::decode(h).expect("--slot-vrf-pk is hex"),
                )
                .expect("--slot-vrf-pk is an Ed25519 public key"),
                None => aegon::VrfVerifier::insecure_fixed(),
            };
            let ctx = match &args.verifier_key {
                Some(path) => aegon::vkd::context(
                    log_shard,
                    kd_bench::read_verifier_key::<aegon::vkd::VerifierKey>(path)
                        .expect("load the verifier key"),
                    slot_vrf,
                ),
                None => AegonVkd::<aegon::Sha256Hash>::insecure_context(
                    log_shard, kzh_k, args.zk, slot_vrf,
                )
                .expect("Aegon setup"),
            };
            let ivc = args.ivc.then(|| AegonIvc::setup(&ctx).expect("IVC setup"));
            Target::ShardedAegon(Box::new(
                ShardedTarget::connect(
                    coordinator(),
                    args.n_shards,
                    AegonParams { ctx, ivc },
                    args.max_conns,
                    tls,
                )
                .await,
            ))
        }
    };
    let setup_ms = setup.elapsed().as_millis() as u64;
    assert!(
        args.load_clients.is_empty() || matches!(args.mode, Mode::Sharded),
        "--load-clients needs sharded mode"
    );
    let loaders = connect_load_clients(&args.load_clients).await;
    let n_shards = match args.mode {
        Mode::Unsharded => 1,
        Mode::Sharded => args.n_shards,
        Mode::Load => unreachable!(),
    };
    let log_n = n_shards.trailing_zeros();
    eprintln!(
        "kd_bench: mode={:?} dict={:?} shards={n_shards} true_log_capacity={} fills={:?}",
        args.mode, args.dict, args.true_log_capacity, args.fill_percents
    );
    // The workload publishes labels 0, 1, 2, ... as new registrations. On a
    // directory that already holds them they would be updates, a different
    // workload, so refuse to start unless every shard is empty.
    let shard_epochs = target.shard_epochs().await;
    if shard_epochs.iter().any(|&e| e != 0) {
        eprintln!(
            "error: directory is not empty (shard epochs {shard_epochs:?}). Reset it first: \
             --reset (unsharded), or `akd-cluster.sh start` (sharded)."
        );
        std::process::exit(2);
    }

    let cap = 1u64 << args.true_log_capacity;
    let preload_counts: Vec<u64> = args
        .fill_percents
        .iter()
        .map(|p| *p as u64 * cap / 100)
        .collect();
    let mut current = 0u64;
    let mut last_batch = 0u64;
    let mut levels = Vec::new();
    // Value versions of the history-change publishes (0 is the preload).
    let mut version = 0u32;
    let history_updates = args.history_updates;

    // Memory from start-up (shard setup included) to the first level.
    let setup_memory = target.phase_memory(&args.mysql).await;

    for (level, &target_count) in preload_counts.iter().enumerate() {
        // Memory per phase of the level, in order, read between phases.
        let mut memory: Vec<serde_json::Value> = Vec::new();
        eprintln!(
            "--- level {}/{}: target={target_count} current={current}",
            level + 1,
            preload_counts.len()
        );
        let t_pre = Instant::now();
        let mut preload_ms = 0f64;
        // Every preload publish: registrations from `start` on, the
        // migration rate (labels/s) as the dictionary is built.
        let mut preload_batches: Vec<serde_json::Value> = Vec::new();
        let mut rng = StdRng::seed_from_u64(args.prefill_seed + level as u64);
        let mut sampled: Option<Vec<u64>> = None;
        let mut history_ms = 0f64;
        let (mut preload_totals, mut history_totals) =
            (PublishTotals::default(), PublishTotals::default());
        while current < target_count {
            let mut n = (args.publish_batch_size as u64).min(target_count - current);
            // Labels are sampled from those registered before the last
            // batch (see `pool` below), so a level loaded in one batch is
            // split in two to have such labels.
            if current == 0 && n == target_count && n > 1 {
                n /= 2;
            }
            if history_updates > 0 && current + n == target_count {
                // The last batch. Change the sampled labels' values first
                // (labels are immutable; values change), so their history
                // has changes and the audited epoch is still this batch.
                if current > 0 {
                    let ids: Vec<u64> = (0..args.samples_per_level)
                        .map(|_| rng.random_range(0..current))
                        .collect();
                    let mut unique = ids.clone();
                    unique.sort_unstable();
                    unique.dedup();
                    for _ in 0..history_updates {
                        version += 1;
                        let batch = unique.iter().map(|&i| (label_of(i), value_of(i, version)));
                        let t = target.publish(batch.collect()).await;
                        history_ms += t.total_ms;
                        history_totals.add(&t);
                    }
                    eprintln!(
                        "  history: {} labels x {history_updates} value changes in {history_ms:.0} ms",
                        unique.len()
                    );
                    sampled = Some(ids);
                }
            }
            let batch = (current..current + n)
                .map(|i| (label_of(i), value_of(i, 0)))
                .collect();
            let t = target.publish(batch).await;
            preload_ms += t.total_ms;
            preload_totals.add(&t);
            preload_batches.push(json!({
                "start": current,
                "labels": n,
                "ms": t.total_ms,
                "route_ms": t.route_ms,
                "max_shard_ms": t.max_shard_ms,
            }));
            current += n;
            last_batch = n;
            eprintln!(
                "  preload {current}/{target_count}: {n} in {:.0} ms ({:.0}/s, route {:.0} ms, slowest shard {:.0} ms)",
                t.total_ms,
                n as f64 / t.total_ms * 1e3,
                t.route_ms,
                t.max_shard_ms
            );
        }
        eprintln!("  preload wall {:.1}s", t_pre.elapsed().as_secs_f64());
        if !preload_totals.slowest_shard_parts_ns.is_empty() {
            let parts: Vec<String> = preload_totals
                .slowest_shard_parts_ns
                .iter()
                .map(|(k, v)| {
                    let name = k.trim_start_matches("publish.").trim_end_matches("_ns");
                    format!("{name} {:.1} s", *v as f64 / 1e9)
                })
                .collect();
            eprintln!(
                "  preload, slowest shard per epoch, summed over {} epochs: {}",
                preload_totals.epochs,
                parts.join(", ")
            );
        }
        memory.push(phase_entry(
            "preload",
            target.phase_memory(&args.mysql).await,
        ));

        // Sample labels registered before the last preload batch (the
        // ones given value updates; IronDict's history query is "unchanged
        // since the shard's previous epoch", so they must exist then).
        let pool = if current > last_batch {
            current - last_batch
        } else {
            current.max(1)
        };
        let mut lookups = Vec::with_capacity(args.samples_per_level);
        for i in 0..args.samples_per_level {
            let idx = match &sampled {
                Some(ids) => ids[i],
                None => rng.random_range(0..pool),
            };
            lookups.push(target.lookup_sample(i, idx).await);
        }
        let bad = lookups.iter().filter(|s| !s.verify_ok).count();
        eprintln!(
            "  lookup: median total {:.2} ms = round trip {:.2} + client {:.2} (verify {:.2}), {} B; \
             history total {:.2} ms = round trip {:.2} + client {:.2}; {bad} failed verification",
            med_ms(&lookups, |s| s.client_e2e_lookup_value_ns),
            med_ms(&lookups, |s| s.rtt_lookup_value_ns),
            med_ms(&lookups, |s| s.client_processing_lookup_value_ns),
            med_ms(&lookups, |s| s.verify_lookup_value_ns),
            pct(lookups.iter().map(|s| s.value_lookup_total_bytes as f64).collect(), 50.0) as u64,
            med_ms(&lookups, |s| s.client_e2e_lookup_history_ns),
            med_ms(&lookups, |s| s.rtt_lookup_history_ns),
            med_ms(&lookups, |s| s.client_processing_lookup_history_ns),
        );
        let lookup_summary = lookup_tails(&lookups);
        eprintln!(
            "  lookup tails (p90/p99 of {}): total {:.2}/{:.2} ms, shard {:.2}/{:.2} ms, verify {:.2}/{:.2} ms; \
             history total {:.2}/{:.2} ms, shard {:.2}/{:.2} ms, verify {:.2}/{:.2} ms",
            lookups.len(),
            lookup_summary["value"]["total_ms"]["p90"].as_f64().unwrap_or(0.0),
            lookup_summary["value"]["total_ms"]["p99"].as_f64().unwrap_or(0.0),
            lookup_summary["value"]["shard_server_ms"]["p90"].as_f64().unwrap_or(0.0),
            lookup_summary["value"]["shard_server_ms"]["p99"].as_f64().unwrap_or(0.0),
            lookup_summary["value"]["verify_ms"]["p90"].as_f64().unwrap_or(0.0),
            lookup_summary["value"]["verify_ms"]["p99"].as_f64().unwrap_or(0.0),
            lookup_summary["history"]["total_ms"]["p90"].as_f64().unwrap_or(0.0),
            lookup_summary["history"]["total_ms"]["p99"].as_f64().unwrap_or(0.0),
            lookup_summary["history"]["shard_server_ms"]["p90"].as_f64().unwrap_or(0.0),
            lookup_summary["history"]["shard_server_ms"]["p99"].as_f64().unwrap_or(0.0),
            lookup_summary["history"]["verify_ms"]["p90"].as_f64().unwrap_or(0.0),
            lookup_summary["history"]["verify_ms"]["p99"].as_f64().unwrap_or(0.0),
        );

        // AKD and Aegon: history at several depths, on the same labels.
        let mut samples = Vec::new();
        for d in &args.history_depths {
            for s in &lookups {
                samples.push(match &target {
                    Target::ShardedAegon(t) => t.history_depth_sample(s.label_idx, d).await,
                    Target::ShardedAkd(t) => t.history_depth_sample(s.label_idx, d).await,
                    _ => continue,
                });
            }
        }
        let history_depths = match samples.is_empty() {
            false => {
                let summary = history_depth_summary(&args.history_depths, &samples);
                for d in summary.as_array().into_iter().flatten() {
                    eprintln!(
                        "  history depth {}: {}/{} verified, total {:.1} ms = round trip {:.1} + client {:.1}; shard {:.1} ms, verify {:.1} ms, {} B, {} entries",
                        d["depth"].as_str().unwrap_or("?"),
                        d["verified"],
                        d["queries"],
                        d["median_total_ms"].as_f64().unwrap_or(0.0),
                        d["median_rtt_ms"].as_f64().unwrap_or(0.0),
                        d["median_client_processing_ms"].as_f64().unwrap_or(0.0),
                        d["median_shard_server_ms"].as_f64().unwrap_or(0.0),
                        d["median_verify_ms"].as_f64().unwrap_or(0.0),
                        d["median_bytes"],
                        d["median_entries"],
                    );
                    eprintln!(
                        "    p90/p99: total {:.1}/{:.1} ms, shard {:.1}/{:.1} ms, verify {:.1}/{:.1} ms",
                        d["total_ms"]["p90"].as_f64().unwrap_or(0.0),
                        d["total_ms"]["p99"].as_f64().unwrap_or(0.0),
                        d["shard_server_ms"]["p90"].as_f64().unwrap_or(0.0),
                        d["shard_server_ms"]["p99"].as_f64().unwrap_or(0.0),
                        d["verify_ms"]["p90"].as_f64().unwrap_or(0.0),
                        d["verify_ms"]["p99"].as_f64().unwrap_or(0.0),
                    );
                }
                json!({ "summary": summary, "samples": samples })
            }
            true => serde_json::Value::Null,
        };

        memory.push(phase_entry(
            "lookup",
            target.phase_memory(&args.mysql).await,
        ));

        let mut audits = Vec::new();
        for i in 0..args.audit_samples {
            if let Some(a) = target.audit_sample(i, last_batch).await {
                audits.push(a);
            }
        }
        if let Some(a) = audits.first() {
            eprintln!(
                "  audit ({} updates, {} shards): gen {:.1} ms, verify {:.1} ms, {} B, ok={}",
                a.audit_epoch_updates,
                a.audit_shards,
                a.audit_invariance_ns as f64 / 1e6,
                a.audit_verify_ns as f64 / 1e6,
                a.audit_proof_bytes,
                a.audit_verify_ok
            );
        }

        memory.push(phase_entry("audit", target.phase_memory(&args.mysql).await));

        let mut fast_forwards = Vec::new();
        if let (Target::ShardedAegon(t), true) = (&target, args.ivc) {
            for i in 0..args.audit_samples {
                let label = label_of(rng.random_range(0..current.max(1)));
                fast_forwards.push(t.fast_forward_sample(i, &label).await);
            }
            if let Some(f) = fast_forwards.first() {
                let ms = |cached: bool| {
                    let v: Vec<f64> = fast_forwards
                        .iter()
                        .filter(|f| f.cached == cached)
                        .map(|f| f.server_fetch_ns as f64 / 1e6)
                        .collect();
                    (v.len(), pct(v, 50.0))
                };
                let ((nc, compress), (nh, hit)) = (ms(false), ms(true));
                eprintln!(
                    "  fast-forward: compress median {compress:.1} ms ({nc} samples), \
                     cached median {hit:.1} ms ({nh}); verify {:.1} ms, {} B, ok={}; \
                     fold median {:.1} ms, max {:.1} ms over {} epochs",
                    f.verify_ns as f64 / 1e6,
                    f.proof_bytes,
                    fast_forwards.iter().all(|f| f.verify_ok),
                    f.fold_median_ns as f64 / 1e6,
                    f.fold_max_ns as f64 / 1e6,
                    f.folds,
                );
            }
        }

        if !fast_forwards.is_empty() {
            memory.push(phase_entry(
                "fast_forward",
                target.phase_memory(&args.mysql).await,
            ));
        }

        let mut publish_batches = Vec::new();
        for &bs in &args.publish_batch_sizes {
            let (mut total, mut route, mut shard) = (vec![], vec![], vec![]);
            let (mut to_shards, mut from_shards, mut board) = (vec![], vec![], vec![]);
            let mut parts = vec![];
            for _ in 0..args.publish_samples_per_batch {
                let batch = (current..current + bs as u64)
                    .map(|i| (label_of(i), value_of(i, 0)))
                    .collect();
                let t = target.publish(batch).await;
                current += bs as u64;
                last_batch = bs as u64;
                total.push(t.total_ms);
                route.push(t.route_ms);
                shard.push(t.max_shard_ms);
                to_shards.push(t.to_shards_bytes);
                from_shards.push(t.from_shards_bytes);
                board.push((t.board_top_bytes, t.board_shard_commitments_bytes));
                parts.push(t.slowest_shard_parts);
            }
            let mut b = PublishBatchSample::new(bs, total, board.first().map_or(0, |b| b.0 + b.1));
            b.samples_route_ms = route;
            b.samples_max_shard_ms = shard;
            b.samples_bytes_to_shards = to_shards;
            b.samples_bytes_from_shards = from_shards;
            b.board_top_bytes = board.first().map_or(0, |b| b.0);
            b.samples_board_shard_commitments_bytes = board.iter().map(|b| b.1).collect();
            eprintln!(
                "  publish batch={bs}: median {:.1} ms, {} B to shards, {} B from shards, {} B to the board{}",
                b.median_ms,
                b.samples_bytes_to_shards.first().copied().unwrap_or(0),
                b.samples_bytes_from_shards.first().copied().unwrap_or(0),
                b.total_commit_bytes,
                publish_parts_line(&parts),
            );
            if parts.iter().any(|p| !p.is_empty()) {
                b.samples_slowest_shard_parts = parts;
            }
            publish_batches.push(b);
        }

        memory.push(phase_entry(
            "publish_bench",
            target.phase_memory(&args.mysql).await,
        ));

        // Labels registered before the last publish: IronDict's history
        // query ("unchanged since the previous epoch") fails for a label
        // registered in the last epoch.
        // Each sweep is its own memory phase, so the shards' counters
        // (masking packages served and waited for, among others) can be
        // told apart per kind. Read between sweeps, so they cost them
        // nothing.
        let mut conc = serde_json::Value::Null;
        let mut history_conc = serde_json::Value::Null;
        let mut shard_stats = serde_json::Value::Null;
        for kind in &args.throughput_kinds {
            let history = match kind.as_str() {
                "value" => false,
                "history" => true,
                k => panic!("--throughput-kinds: `value` or `history`, not `{k}`"),
            };
            let samples = throughput_sweep(
                target.handle(),
                (current - last_batch).max(1),
                &args,
                &loaders,
                history,
            )
            .await;
            let sweep = json!({ "lookup_kind": kind, "samples": samples });
            if history {
                history_conc = sweep;
            } else {
                conc = sweep;
            }
            let m = target.phase_memory(&args.mysql).await;
            shard_stats = m["shards"].clone();
            let phase = if history {
                "throughput_history"
            } else {
                "throughput"
            };
            memory.push(phase_entry(phase, m));
        }
        let masking = masking_state(&args.masking_controls).await;

        // Fixed-size audit epochs, last: every other measurement of the
        // level ran before these labels were added.
        let mut audit_epochs = Vec::new();
        for &n in args.audit_epoch_sizes.iter().filter(|&&n| n > 0) {
            if (current + n) * 100 > cap * 95 {
                eprintln!("  audit epoch of {n}: skipped, it would fill the directory past 95%");
                continue;
            }
            let batch = (current..current + n)
                .map(|i| (label_of(i), value_of(i, 0)))
                .collect();
            let t = target.publish(batch).await;
            current += n;
            last_batch = n;
            let mut samples = Vec::new();
            for i in 0..args.audit_epoch_samples {
                if let Some(a) = target.audit_sample(i, n).await {
                    samples.push(a);
                }
            }
            let med = |f: fn(&AuditSample) -> u64| {
                pct(samples.iter().map(|a| f(a) as f64).collect(), 50.0)
            };
            eprintln!(
                "  audit epoch of {n} updates: publish {:.0} ms; audit median gen {:.1} ms, \
                 round trip {:.1} ms, verify {:.1} ms, {} B, {}/{} ok",
                t.total_ms,
                med(|a| a.audit_invariance_ns) / 1e6,
                med(|a| a.rtt_ns) / 1e6,
                med(|a| a.audit_verify_ns) / 1e6,
                med(|a| a.audit_proof_bytes) as u64,
                samples.iter().filter(|a| a.audit_verify_ok).count(),
                samples.len(),
            );
            audit_epochs.push(json!({
                "updates": n,
                "publish_ms": t.total_ms,
                "publish_slowest_shard_parts": t.slowest_shard_parts,
                "summary": audit_summary(&samples),
                "samples": samples,
            }));
        }
        if !audit_epochs.is_empty() {
            memory.push(phase_entry(
                "audit_epochs",
                target.phase_memory(&args.mysql).await,
            ));
        }
        print_memory(&memory);

        // Storage growth, last: changes values only, so it adds no labels,
        // and nothing is measured after it.
        let mut storage_growth = Vec::new();
        let last_level = level + 1 == preload_counts.len();
        if last_level && args.growth_epochs > 0 && args.growth_labels > 0 && current > 0 {
            let n = args.growth_labels.min(current);
            let ids: Vec<u64> = (0..n).map(|i| i * current / n).collect();
            let reading = |epoch: u32, publish_ms: f64, m: serde_json::Value| {
                eprintln!(
                    "  storage growth: {epoch} change(s) on {n} labels: shard median disk {:.2} GB, \
                     resident {:.2} GB",
                    shard_median(&m, "mysql_bytes") / 1e9,
                    shard_median(&m, "rss_kb") / 1e6,
                );
                json!({
                    "changes_per_label": epoch,
                    "labels_changed": n,
                    "publish_ms": publish_ms,
                    "memory": m,
                })
            };
            storage_growth.push(reading(0, 0.0, target.phase_memory(&args.mysql).await));
            for e in 1..=args.growth_epochs {
                version += 1;
                let batch = ids.iter().map(|&i| (label_of(i), value_of(i, version)));
                let t = target.publish(batch.collect()).await;
                storage_growth.push(reading(
                    e,
                    t.total_ms,
                    target.phase_memory(&args.mysql).await,
                ));
            }
        }

        levels.push(json!({
            "preload_count": target_count,
            "current_count_after_topup": current,
            "preload_publish_ms_total": preload_ms as u64,
            "preload_batches": preload_batches,
            "history_updates_publish_ms_total": history_ms as u64,
            "preload_traffic": preload_totals,
            "history_updates_traffic": history_totals,
            "history_depths": history_depths,
            "rss_kb": rss_kb(),
            "shard_stats": shard_stats,
            "memory": memory,
            "lookup": { "sample_count": lookups.len(), "summary": lookup_summary, "samples": lookups },
            "publish_bench": {
                "batches": publish_batches,
                "summary": publish_summary(&publish_batches),
            },
            "audit": { "summary": audit_summary(&audits), "samples": audits },
            "fast_forward": {
                // Each shard compresses once per epoch, on its first request;
                // later requests at that epoch are cache fetches.
                "compress": ff_summary(&fast_forwards, false),
                "cached": ff_summary(&fast_forwards, true),
                "verify_ms": tails_ms(fast_forwards.iter().map(|f| f.verify_ns as f64).collect()),
                "client_e2e_ms": tails_ms(fast_forwards.iter().map(|f| f.client_e2e_ns as f64).collect()),
                "samples": fast_forwards,
            },
            // Lookups (`value`) and history queries (`history`).
            "concurrency_sweep": conc,
            "history_concurrency_sweep": history_conc,
            "masking": masking,
            // Fixed-size epochs, audited at the end of the level.
            "audit_epochs": audit_epochs,
            // Key changes on a fixed set of labels, last level only.
            "storage_growth": storage_growth,
        }));
        // Write after every level so a long run that dies keeps what it has.
        write_output(
            &args,
            n_shards,
            log_n,
            kzh_k,
            &preload_counts,
            setup_ms,
            &setup_memory,
            &levels,
        );
    }
    eprintln!("wrote {}", args.output);
}

#[allow(clippy::too_many_arguments)]
fn write_output(
    args: &Args,
    n_shards: usize,
    log_n: u32,
    kzh_k: usize,
    preload_counts: &[u64],
    setup_ms: u64,
    setup_memory: &serde_json::Value,
    levels: &[serde_json::Value],
) {
    let mode = match (args.mode, args.dict) {
        (Mode::Unsharded, _) => "akd-mysql",
        (Mode::Sharded, Dict::Akd) => "akd-mysql-sharded",
        (Mode::Sharded, Dict::Irondict) => "irondict-sharded",
        (Mode::Sharded, Dict::Aegon) => "aegon-sharded",
        (Mode::Load, _) => unreachable!(),
    };
    let private = args.dict == Dict::Akd || args.zk;
    let out = json!({
        "params": {
            "mode": mode,
            "harness": "kd_bench (aegon/kd_bench, real verification timings)",
            "n_shards": n_shards,
            "client_threads": args.client_threads,
            "load_clients": args.load_clients.len(),
            "log_n_shards": log_n,
            // Log2 of each shard's slots (IronDict, Aegon: the polynomial's
            // size).
            "shard_log_capacity": match args.dict {
                Dict::Akd => args.true_log_capacity - log_n,
                _ => shard_log_capacity(args) as u32,
            },
            "fast_forward": args.dict == Dict::Aegon && args.ivc,
            "true_log_capacity": args.true_log_capacity,
            "kzh_k": kzh_k,
            "private": private,
            "samples_per_level": args.samples_per_level,
            "publish_batch_size": args.publish_batch_size,
            "publish_batch_sizes": args.publish_batch_sizes,
            "growth_epochs": args.growth_epochs,
            "growth_labels": args.growth_labels,
            "publish_samples_per_batch": args.publish_samples_per_batch,
            "audit_samples": args.audit_samples,
            // Aegon: audit samples check the last epoch from an auditor that
            // followed every epoch since genesis (its Fiat-Shamir chain).
            "audit_follows_chain": args.dict == Dict::Aegon,
            "initial_prefill_count": 0,
            "prefill_seed": args.prefill_seed,
            "endpoints": Vec::<String>::new(),
            "preload_counts": preload_counts,
            "fill_percents": args.fill_percents,
            "dict": format!("{:?}", args.dict).to_lowercase(),
            // Labels are immutable (a label is never renamed, deleted or
            // re-registered); values change. Every directory gets the same
            // workload: labels sampled from before the last preload batch,
            // each given history_updates value updates before it.
            "labels_immutable": true,
            "history_query": match args.dict {
                Dict::Akd => "the last history_window value changes (fewer if that is \
                              the whole history)",
                Dict::Aegon => "the last history_window value changes, unchanged mode: the \
                                value did not change in between or since (no openings of \
                                the changes themselves)",
                Dict::Irondict => "self-audit: unchanged since the shard's previous epoch \
                                   (IronDict has no per-label change history)",
            },
            "history_updates": args.history_updates,
            "history_window": args.history_window,
            "history_depths": match (args.mode, args.dict) {
                (Mode::Sharded, Dict::Akd | Dict::Aegon) => args.history_depths.clone(),
                _ => vec![],
            },
        },
        "setup_ms": setup_ms,
        // Memory from start-up to the first level; per level, `memory`.
        "setup_memory": setup_memory,
        "initial_prefill_ms": 0,
        "levels": levels,
    });
    let tmp = format!("{}.tmp", args.output);
    std::fs::write(&tmp, serde_json::to_vec_pretty(&out).unwrap()).expect("write output");
    std::fs::rename(&tmp, &args.output).expect("rename output");
}
