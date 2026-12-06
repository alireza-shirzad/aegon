//! JSON records, in the schema of the original AKD benchmark
//! (`bench-results/akd-mysql/*.json`), so aegon's plot scripts read them.
//!
//! Legacy fields keep their original meaning, which is NOT what their names
//! suggest: `client_lookup_*_ns` is the time of the server call only (no
//! verification), and `audit_invariance_ns` is audit-proof *generation*.
//! Real client cost is in the `verify_*` and `client_e2e_*` fields.
//!
//! In sharded mode, "server" time is what the coordinator observes: routing,
//! the shard's proving, and the coordinator-shard round trip. The shard's
//! own proving time is in `shard_server_*_ns`.

#![allow(missing_docs)]

use serde::{Deserialize, Serialize};

pub fn pct(mut v: Vec<f64>, p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let i = ((p / 100.0) * (v.len() as f64 - 1.0)).round() as usize;
    v[i.min(v.len() - 1)]
}

/// Spread of `v`: count, min, p25, p50, p75, p90, p99, max, mean and
/// (population) standard deviation, for error bars from one run.
pub fn spread(v: &[f64]) -> serde_json::Value {
    let n = v.len();
    if n == 0 {
        return serde_json::json!({ "n": 0 });
    }
    let mean = v.iter().sum::<f64>() / n as f64;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
    let p = |q: f64| pct(v.to_vec(), q);
    serde_json::json!({
        "n": n,
        "min": v.iter().copied().fold(f64::INFINITY, f64::min),
        "p25": p(25.0),
        "p50": p(50.0),
        "p75": p(75.0),
        "p90": p(90.0),
        "p99": p(99.0),
        "max": v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        "mean": mean,
        "stdev": var.sqrt(),
    })
}

/// Requests finished in each whole second of a window of `window_s`
/// seconds, summed over clients (`finish_ms` per client, ms since its
/// window opened). The last, partial second is dropped.
pub fn per_second_counts(clients: &[Vec<u32>], window_s: f64) -> Vec<f64> {
    let secs = window_s.floor() as usize;
    let mut counts = vec![0.0; secs];
    for c in clients {
        for &ms in c {
            if let Some(x) = counts.get_mut(ms as usize / 1000) {
                *x += 1.0;
            }
        }
    }
    counts
}

pub fn rss_kb() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|r| r.split_whitespace().next())
        .and_then(|kb| kb.parse().ok())
        .unwrap_or(0)
}

// Real client cost is in the `verify_*` and `client_e2e_*` fields.

#[derive(Serialize, Deserialize, Default)]
pub struct LookupSample {
    pub sample_idx: usize,
    pub label_idx: u64,
    pub server_lookup_label_ns: u64,
    pub server_lookup_value_ns: u64,
    pub server_lookup_history_ns: u64,
    pub server_lookup_label_history_ns: u64,
    pub client_lookup_label_ns: u64,
    pub client_lookup_value_ns: u64,
    pub client_lookup_history_ns: u64,
    pub client_lookup_label_history_ns: u64,
    pub history_entries: u64,
    pub label_lookup_data_bytes: u64,
    pub label_lookup_proof_bytes: u64,
    pub label_lookup_total_bytes: u64,
    pub value_lookup_data_bytes: u64,
    pub value_lookup_proof_bytes: u64,
    pub value_lookup_total_bytes: u64,
    pub value_history_lookup_data_bytes: u64,
    pub value_history_lookup_proof_bytes: u64,
    pub value_history_lookup_total_bytes: u64,
    pub label_history_lookup_data_bytes: u64,
    pub label_history_lookup_proof_bytes: u64,
    pub label_history_lookup_total_bytes: u64,
    pub label_slot_bytes: u64,
    pub label_response_wire_bytes: u64,
    pub value_response_wire_bytes: u64,
    pub history_response_wire_bytes: u64,
    pub label_history_response_wire_bytes: u64,
    // --- added: real client-side verification ---
    /// Client verification time only (sharded: routing VRF + Merkle path + AKD verify).
    pub verify_lookup_value_ns: u64,
    pub verify_lookup_history_ns: u64,
    /// Total time the client waits: from building the request to having
    /// verified the proof (the round trip and the client's processing).
    pub client_e2e_lookup_value_ns: u64,
    pub client_e2e_lookup_history_ns: u64,
    /// Round trip: from sending the request to having the reply (network,
    /// gRPC framing and the coordinator's time). Unsharded: the shard call,
    /// decoding included.
    #[serde(default)]
    pub rtt_lookup_value_ns: u64,
    #[serde(default)]
    pub rtt_lookup_history_ns: u64,
    /// The client's processing: encoding the request, decoding the proof
    /// and verifying it (`client_e2e` minus the round trip).
    #[serde(default)]
    pub client_processing_lookup_value_ns: u64,
    #[serde(default)]
    pub client_processing_lookup_history_ns: u64,
    pub verify_ok: bool,
    // --- added: sharding ---
    pub shard_idx: u32,
    /// Bytes added on top of AKD's own proof: routing VRF proof, shard
    /// (epoch, root) leaf data, and the Merkle path. 0 when unsharded.
    pub shard_overhead_bytes: u64,
    /// The bare AKD proofs, for comparison with the unsharded sizes.
    pub akd_value_proof_bytes: u64,
    pub akd_history_proof_bytes: u64,
    /// Sharded: the shard's own proving time (no routing, no network).
    pub shard_server_value_ns: u64,
    pub shard_server_history_ns: u64,
    /// Sharded: the coordinator's time to answer (routing, VC opening and
    /// the shard's call; no client-coordinator network).
    #[serde(default)]
    pub coordinator_value_ns: u64,
    #[serde(default)]
    pub coordinator_history_ns: u64,
    /// Aegon: the lookup's cost by part (see the README).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub lookup_breakdown: std::collections::BTreeMap<String, u64>,
    /// Aegon: the history query's cost by part (see the README).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub history_breakdown: std::collections::BTreeMap<String, u64>,
}

#[derive(Serialize, Deserialize, Default)]
pub struct AuditSample {
    pub sample_idx: usize,
    pub prev_epoch: u64,
    pub next_epoch: u64,
    pub server_fetch_ns: u64,
    /// Legacy: proof *generation* time (sharded: slowest shard, as shards prove in parallel).
    pub audit_invariance_ns: u64,
    pub audit_proof_bytes: u64,
    // --- added ---
    /// Auditor verification time, single-threaded (sharded: all changed shards, sequentially).
    pub audit_verify_ns: u64,
    pub audit_verify_ok: bool,
    /// Sharded: the round trip of fetching the proof (see `LookupSample`).
    #[serde(default)]
    pub rtt_ns: u64,
    /// Sharded: the auditor's processing (decoding and verification).
    #[serde(default)]
    pub client_processing_ns: u64,
    /// Sharded: total, from the request to the verified proof.
    #[serde(default)]
    pub client_e2e_ns: u64,
    /// Updates published in the audited epoch.
    pub audit_epoch_updates: u64,
    /// Shards audited (every shard, once sharded).
    pub audit_shards: u32,
}

/// One fast-forward check: a client verifies that its label's shard
/// reached its current commitment from genesis (Aegon with IVC).
#[derive(Serialize, Deserialize, Default)]
pub struct FastForwardSample {
    pub sample_idx: usize,
    pub shard_idx: u32,
    pub global_epoch: u64,
    /// The shard's own epoch (its IVC's step count).
    pub shard_epoch: u64,
    /// Round trip as the coordinator sees it.
    pub server_fetch_ns: u64,
    /// The shard's time to answer: compression if `cached` is false, else
    /// a cache fetch.
    pub shard_server_ns: u64,
    /// Whether the shard served a proof it had already compressed for this
    /// epoch (it compresses once per shard epoch, on the first request).
    pub cached: bool,
    /// The shard's compression time; 0 when `cached`.
    pub compress_ns: u64,
    /// IVC folding runs on a background worker per shard, fed by
    /// publishes. How long this request waited for its epoch's fold.
    pub wait_fold_ns: u64,
    /// How long the shard took to fold this epoch.
    pub fold_ns: u64,
    /// Epochs published but not yet folded when the request arrived.
    pub fold_backlog: u64,
    /// The shard's recent folds (up to 4096 epochs): count, median, max.
    pub folds: u64,
    pub fold_median_ns: u64,
    pub fold_max_ns: u64,
    /// Client verification time, single-threaded.
    pub verify_ns: u64,
    pub verify_ok: bool,
    /// The round trip of fetching the proof (see `LookupSample`).
    #[serde(default)]
    pub rtt_ns: u64,
    /// The client's processing: encoding, decoding and verification.
    #[serde(default)]
    pub client_processing_ns: u64,
    /// Total, from the request to the verified proof.
    #[serde(default)]
    pub client_e2e_ns: u64,
    /// Sharded proof (routing, VC opening, shard commitment, IVC proof).
    pub proof_bytes: u64,
    /// The shard's IVC proof alone.
    pub inner_proof_bytes: u64,
}

#[derive(Serialize, Deserialize)]
pub struct ConcSample {
    pub concurrency: usize,
    pub n_requests: u64,
    pub errors: u64,
    /// The main client's window (each client measures its own; they start
    /// together and last as long).
    pub window_s: f64,
    /// Sum over the clients of their requests over their window.
    pub qps: f64,
    pub latency_ms_p50: f64,
    pub latency_ms_p90: f64,
    pub latency_ms_p99: f64,
    /// Spread of the latencies (ms): see [`spread`].
    #[serde(default)]
    pub latency_ms: serde_json::Value,
    /// Spread of the qps over each whole second of the window (all clients
    /// together): see [`spread`].
    #[serde(default)]
    pub qps_per_second: serde_json::Value,
    /// Each client's share: the main client first, then the load clients.
    #[serde(default)]
    pub clients: Vec<ClientShare>,
    /// Whether some client's CPU was busy above `CLIENT_BOUND_PCT`: the
    /// sweep may then measure the clients rather than the servers.
    #[serde(default)]
    pub client_bound: bool,
    /// Server CPU over the measurement window (sharded runs).
    #[serde(default)]
    pub server_cpu: Option<ServerCpu>,
}

/// Server machines' CPU use over a throughput window, percent of all
/// their cores. A machine's figure counts every process on it (MySQL, a
/// masking server); `process` is the shard or coordinator server alone.
#[derive(Serialize, Deserialize, Clone, Default)]
pub struct ServerCpu {
    pub shard_machine_pct_mean: f64,
    pub shard_machine_pct_max: f64,
    pub shard_process_pct_mean: f64,
    pub coordinator_machine_pct: f64,
    pub coordinator_process_pct: f64,
    /// By shard.
    pub shards: Vec<ShardCpu>,
}

/// One shard machine's CPU use over a throughput window.
#[derive(Serialize, Deserialize, Clone, Default)]
pub struct ShardCpu {
    pub machine_pct: f64,
    pub process_pct: f64,
}

/// A client's CPU use (percent of all its cores) above which a throughput
/// step is flagged client-bound.
pub const CLIENT_BOUND_PCT: f64 = 85.0;

/// One client's part of a throughput step.
#[derive(Serialize, Deserialize, Clone, Default)]
pub struct ClientShare {
    /// `main` or the load client's address.
    pub client: String,
    pub concurrency: usize,
    pub n_requests: u64,
    pub errors: u64,
    pub window_s: f64,
    pub qps: f64,
    /// The client machine's CPU use over the window, percent of all cores.
    pub cpu_pct: f64,
}

/// The machine's CPU time so far (from `/proc/stat`), in clock ticks:
/// (busy, total). Busy excludes idle and I/O wait.
pub fn cpu_ticks() -> (u64, u64) {
    let stat = std::fs::read_to_string("/proc/stat").unwrap_or_default();
    let v: Vec<u64> = stat
        .lines()
        .next()
        .unwrap_or("")
        .split_whitespace()
        .skip(1)
        .filter_map(|x| x.parse().ok())
        .collect();
    let total: u64 = v.iter().take(8).sum();
    let idle = v.get(3).copied().unwrap_or(0) + v.get(4).copied().unwrap_or(0);
    (total - idle, total)
}

/// CPU use in percent between two `cpu_ticks` readings.
pub fn cpu_pct(before: (u64, u64), after: (u64, u64)) -> f64 {
    let total = after.1.saturating_sub(before.1);
    if total == 0 {
        return 0.0;
    }
    after.0.saturating_sub(before.0) as f64 * 100.0 / total as f64
}

#[derive(Serialize, Deserialize)]
pub struct PublishBatchSample {
    pub batch_size: usize,
    pub samples_ms: Vec<f64>,
    pub fastest_ms: f64,
    pub slowest_ms: f64,
    pub median_ms: f64,
    pub mean_ms: f64,
    pub index_commitment_bytes: u64,
    pub value_commitment_bytes: u64,
    pub rand_index_commitment_bytes: u64,
    pub rand_value_commitment_bytes: u64,
    pub total_commit_bytes: u64,
    // --- added (sharded; zeros when unsharded) ---
    /// Per-sample time to route the batch (VRF per label, parallel).
    pub samples_route_ms: Vec<f64>,
    /// Per-sample slowest shard's server-side publish time.
    pub samples_max_shard_ms: Vec<f64>,
    /// Coordinator-shard traffic of each sample publish, frames included.
    #[serde(default)]
    pub samples_bytes_to_shards: Vec<u64>,
    #[serde(default)]
    pub samples_bytes_from_shards: Vec<u64>,
    /// Posted to the bulletin board per epoch: the top commitment (epoch
    /// and digest), and every shard's commitment (per sample).
    /// `total_commit_bytes` is their sum for the first sample.
    #[serde(default)]
    pub board_top_bytes: u64,
    #[serde(default)]
    pub samples_board_shard_commitments_bytes: Vec<u64>,
    /// Per sample, the slowest shard's publish time by part, as the shard
    /// reports it (Aegon, IronDict: `publish.commit_ns`,
    /// `publish.rand_update_ns`, `publish.audit_proof_ns`, and history
    /// parts; AKD reports none).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub samples_slowest_shard_parts: Vec<std::collections::BTreeMap<String, u64>>,
}

impl PublishBatchSample {
    pub fn new(batch_size: usize, samples_ms: Vec<f64>, total_commit_bytes: u64) -> Self {
        let fastest = samples_ms.iter().cloned().fold(f64::INFINITY, f64::min);
        let slowest = samples_ms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mean = samples_ms.iter().sum::<f64>() / (samples_ms.len().max(1) as f64);
        Self {
            batch_size,
            median_ms: pct(samples_ms.clone(), 50.0),
            samples_ms,
            fastest_ms: fastest,
            slowest_ms: slowest,
            mean_ms: mean,
            index_commitment_bytes: 0,
            value_commitment_bytes: 0,
            rand_index_commitment_bytes: 0,
            rand_value_commitment_bytes: 0,
            total_commit_bytes,
            samples_route_ms: vec![],
            samples_max_shard_ms: vec![],
            samples_bytes_to_shards: vec![],
            samples_bytes_from_shards: vec![],
            board_top_bytes: 0,
            samples_board_shard_commitments_bytes: vec![],
            samples_slowest_shard_parts: vec![],
        }
    }
}
