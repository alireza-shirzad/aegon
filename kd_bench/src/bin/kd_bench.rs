//! Workload driver: AKD unsharded (in-process over MySQL) or sharded
//! (sharded_kd over remote AKD shards). Same flow and JSON schema as the
//! original `akd_compat_bench`, plus real client and auditor verification.
//!
//! Per fill level: preload to the level, sample lookups and key histories,
//! sample audits of the last epoch, time publishes at several batch sizes,
//! then sweep lookup throughput over concurrency.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use akd::HistoryParams;
use clap::{Parser, ValueEnum};
use kd_bench::records::{pct, rss_kb, AuditSample, ConcSample, LookupSample, PublishBatchSample};
use kd_bench::{akd_vrf_public_key, open_mysql_shard, MySqlAkdShard, MySqlArgs};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::json;
use sharded_kd::adapters::akd::{AkdCommitment, AkdScheme};
use sharded_kd::remote::RemoteShard;
use sharded_kd::{
    EcVrfRouter, KdScheme, KeyDirectory, MerkleVc, ShardedAuditor, ShardedDirectory, ShardedParams,
    Wire,
};

type Sharded = ShardedDirectory<RemoteShard<AkdScheme>, EcVrfRouter, MerkleVc>;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Mode {
    /// One AKD directory in this process over MySQL (the original baseline).
    Unsharded,
    /// sharded_kd over remote AKD shards (`--shards`).
    Sharded,
}

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, value_enum)]
    mode: Mode,
    /// log2 of the keyspace (small=20, medium=26, large=32).
    #[arg(long)]
    true_log_capacity: u32,
    #[arg(long, value_delimiter = ',', default_value = "1,30,60,90")]
    fill_percents: Vec<u32>,
    /// Batch size used to preload each level.
    #[arg(long, default_value_t = 1_048_576)]
    publish_batch_size: usize,
    #[arg(long, value_delimiter = ',', default_value = "2,4,8,16,32,64")]
    publish_batch_sizes: Vec<usize>,
    #[arg(long, default_value_t = 3)]
    publish_samples_per_batch: usize,
    #[arg(long, default_value_t = 100)]
    samples_per_level: usize,
    #[arg(long, default_value_t = 100)]
    audit_samples: usize,
    #[arg(long, value_delimiter = ',', default_value = "1,4,16,64,256,512,1024")]
    throughput_concurrencies: Vec<usize>,
    #[arg(long, default_value_t = 20)]
    throughput_window_secs: u64,
    #[arg(long, default_value_t = 3)]
    throughput_warmup_secs: u64,
    /// "value" or "history".
    #[arg(long, default_value = "value")]
    throughput_lookup_kind: String,
    #[arg(long, default_value_t = 1)]
    prefill_seed: u64,
    #[arg(long)]
    output: String,
    /// Unsharded mode: the MySQL to use.
    #[command(flatten)]
    mysql: MySqlArgs,
    /// Sharded mode: shard server addresses (a power of two of them).
    #[arg(long, value_delimiter = ',')]
    shards: Vec<String>,
    /// Connections from the coordinator to each shard. Each connection
    /// carries one request at a time, so this caps in-flight requests per
    /// shard; the default is high enough not to throttle the throughput sweep.
    #[arg(long, default_value_t = 1024)]
    max_conns_per_shard: usize,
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
}

/// The system under test.
enum Target {
    Unsharded {
        shard: Arc<MySqlAkdShard>,
        pp: Vec<u8>,
        prev: AkdCommitment,
        cur: AkdCommitment,
    },
    Sharded {
        dir: Arc<Sharded>,
        params: ShardedParams<AkdScheme, EcVrfRouter, MerkleVc>,
    },
}

/// What the throughput sweep hammers.
#[derive(Clone)]
enum LookupHandle {
    Unsharded(Arc<MySqlAkdShard>),
    Sharded(Arc<Sharded>),
}

impl LookupHandle {
    async fn run(&self, label: &[u8], history: bool) -> bool {
        match (self, history) {
            (Self::Unsharded(s), false) => s.lookup(label).await.is_ok(),
            (Self::Unsharded(s), true) => s.history(label, &HistoryParams::Complete).await.is_ok(),
            (Self::Sharded(d), false) => d.lookup(label).await.is_ok(),
            (Self::Sharded(d), true) => d.history(label, &HistoryParams::Complete).await.is_ok(),
        }
    }
}

impl Target {
    fn handle(&self) -> LookupHandle {
        match self {
            Self::Unsharded { shard, .. } => LookupHandle::Unsharded(Arc::clone(shard)),
            Self::Sharded { dir, .. } => LookupHandle::Sharded(Arc::clone(dir)),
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
                *prev = std::mem::replace(cur, c);
                PublishTiming {
                    total_ms: ms,
                    route_ms: 0.0,
                    max_shard_ms: 0.0, // sharded-only column
                }
            }
            Self::Sharded { dir, .. } => {
                let (_, r) = dir.publish_with_report(batch).await.expect("publish");
                let max_shard = r.shard_ns.iter().flatten().max().copied().unwrap_or(0);
                PublishTiming {
                    total_ms: r.total_ns as f64 / 1e6,
                    route_ms: r.route_ns as f64 / 1e6,
                    max_shard_ms: max_shard as f64 / 1e6,
                }
            }
        }
    }


    async fn lookup_sample(&self, sample_idx: usize, label_idx: u64) -> LookupSample {
        let label = label_of(label_idx);
        let mut s = LookupSample {
            sample_idx,
            label_idx,
            ..Default::default()
        };
        let (value_ns, value_verify_ns, value_bytes, akd_value_bytes, data_bytes, ok_v);
        let (hist_ns, hist_verify_ns, hist_bytes, akd_hist_bytes, entries, ok_h);
        match self {
            Self::Unsharded { shard, pp, cur, .. } => {
                let t = Instant::now();
                let p = shard.lookup(&label).await.expect("lookup");
                value_ns = ns(t);
                let t = Instant::now();
                ok_v = AkdScheme::verify_lookup(pp, cur, &label, &p).is_ok();
                value_verify_ns = ns(t);
                value_bytes = p.to_wire().len() as u64;
                akd_value_bytes = value_bytes;
                data_bytes = p.0.value.0.len() as u64;

                let t = Instant::now();
                let h = shard
                    .history(&label, &HistoryParams::Complete)
                    .await
                    .expect("history");
                hist_ns = ns(t);
                let t = Instant::now();
                ok_h = AkdScheme::verify_history(
                    pp,
                    std::slice::from_ref(cur),
                    &label,
                    &HistoryParams::Complete,
                    &h,
                )
                .is_ok();
                hist_verify_ns = ns(t);
                akd_hist_bytes = bincode_len(&h.proof);
                hist_bytes = akd_hist_bytes;
                entries = h.proof.update_proofs.len() as u64;
                s.shard_server_value_ns = value_ns;
                s.shard_server_history_ns = hist_ns;
            }
            Self::Sharded { dir, params } => {
                let top = dir.top().await;
                let t = Instant::now();
                let p = dir.lookup(&label).await.expect("lookup");
                value_ns = ns(t);
                s.shard_idx = p.shard;
                s.shard_server_value_ns = dir.shard(p.shard as usize).last_server_ns().unwrap_or(0);
                let t = Instant::now();
                ok_v = params.verify_lookup(&top, &label, &p).is_ok();
                value_verify_ns = ns(t);
                value_bytes = p.to_wire().len() as u64;
                akd_value_bytes = p.inner.to_wire().len() as u64;
                data_bytes = p.inner.0.value.0.len() as u64;
                s.shard_overhead_bytes = p.overhead_bytes() as u64;

                let t = Instant::now();
                let h = dir
                    .history(&label, &HistoryParams::Complete)
                    .await
                    .expect("history");
                hist_ns = ns(t);
                s.shard_server_history_ns =
                    dir.shard(h.shard as usize).last_server_ns().unwrap_or(0);
                let t = Instant::now();
                ok_h = params
                    .verify_history(&top, |_| None, &label, &HistoryParams::Complete, &h)
                    .is_ok();
                hist_verify_ns = ns(t);
                hist_bytes = h.to_wire().len() as u64;
                akd_hist_bytes = bincode_len(&h.inner.proof);
                entries = h.inner.proof.update_proofs.len() as u64;
            }
        }
        // Legacy fields (see records.rs): client_* = server call time.
        s.server_lookup_label_ns = value_ns;
        s.server_lookup_value_ns = value_ns;
        s.client_lookup_label_ns = value_ns;
        s.client_lookup_value_ns = value_ns;
        s.server_lookup_history_ns = hist_ns;
        s.server_lookup_label_history_ns = hist_ns;
        s.client_lookup_history_ns = hist_ns;
        s.client_lookup_label_history_ns = hist_ns;
        s.history_entries = entries;
        s.label_lookup_proof_bytes = value_bytes;
        s.label_lookup_total_bytes = value_bytes;
        s.value_lookup_data_bytes = data_bytes;
        s.value_lookup_proof_bytes = value_bytes;
        s.value_lookup_total_bytes = value_bytes + data_bytes;
        s.value_history_lookup_proof_bytes = hist_bytes;
        s.value_history_lookup_total_bytes = hist_bytes;
        s.label_history_lookup_proof_bytes = hist_bytes;
        s.label_history_lookup_total_bytes = hist_bytes;
        s.label_response_wire_bytes = value_bytes;
        s.value_response_wire_bytes = value_bytes + data_bytes;
        s.history_response_wire_bytes = hist_bytes;
        s.label_history_response_wire_bytes = hist_bytes;
        // Real verification.
        s.verify_lookup_value_ns = value_verify_ns;
        s.verify_lookup_history_ns = hist_verify_ns;
        s.client_e2e_lookup_value_ns = value_ns + value_verify_ns;
        s.client_e2e_lookup_history_ns = hist_ns + hist_verify_ns;
        s.verify_ok = ok_v && ok_h;
        s.akd_value_proof_bytes = akd_value_bytes;
        s.akd_history_proof_bytes = akd_hist_bytes;
        s
    }

    async fn audit_sample(&self, sample_idx: usize, epoch_updates: u64) -> Option<AuditSample> {
        let mut s = AuditSample {
            sample_idx,
            audit_epoch_updates: epoch_updates,
            ..Default::default()
        };
        match self {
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
                (s.prev_epoch, s.next_epoch, s.audit_shards_changed) = (prev.epoch, cur.epoch, 1);
            }
            Self::Sharded { dir, params } => {
                let g = dir.top().await.epoch;
                if g == 0 {
                    return None;
                }
                let t = Instant::now();
                let p = dir.audit(g - 1).await.expect("audit");
                s.server_fetch_ns = ns(t);
                // Shards prove in parallel; generation time is the slowest one.
                s.audit_invariance_ns = p
                    .inner
                    .iter()
                    .filter_map(|(j, _)| dir.shard(*j as usize).last_server_ns())
                    .max()
                    .unwrap_or(0);
                s.audit_proof_bytes = p.to_wire().len() as u64;
                s.audit_shards_changed = p.inner.len() as u32;
                let start = dir.top_at(g - 1).await.unwrap();
                let mut auditor = ShardedAuditor::new(
                    params.clone(),
                    &start,
                    dir.commitments_at(g - 1).await.unwrap(),
                )
                .expect("auditor");
                let next = dir.top_at(g).await.unwrap();
                (s.audit_verify_ok, s.audit_verify_ns) =
                    on_one_thread(async move { auditor.verify_next(&next, &p).await.is_ok() })
                        .await;
                (s.prev_epoch, s.next_epoch) = (g - 1, g);
            }
        }
        Some(s)
    }
}

/// Closed-loop throughput: `c` tasks issue lookups back to back. After the
/// warmup, a measurement window opens; a request is counted (in qps and in
/// the latency percentiles) only if it starts after the window opens and
/// finishes before it closes. Requests draining after the window are not
/// counted, and `window_s` is the window alone.
///
/// (The original harness counted warmup latencies in its percentiles and
/// drained requests in its qps; this one does not.)
async fn throughput_sweep(h: LookupHandle, total: u64, args: &Args) -> Vec<ConcSample> {
    let history = args.throughput_lookup_kind == "history";
    let mut out = Vec::new();
    for &c in &args.throughput_concurrencies {
        let measuring = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let errors = Arc::new(AtomicU64::new(0));
        let lat = Arc::new(Mutex::new(Vec::<u64>::new()));
        let tasks: Vec<_> = (0..c)
            .map(|tid| {
                let (h, measuring, stop, errors, lat) = (
                    h.clone(),
                    measuring.clone(),
                    stop.clone(),
                    errors.clone(),
                    lat.clone(),
                );
                tokio::spawn(async move {
                    let mut rng = StdRng::seed_from_u64(tid as u64 + 0x42);
                    let mut local = Vec::new();
                    while !stop.load(Ordering::Acquire) {
                        let label = label_of(rng.random_range(0..total));
                        let in_window = measuring.load(Ordering::Acquire);
                        let t = Instant::now();
                        let ok = h.run(&label, history).await;
                        let us = t.elapsed().as_micros() as u64;
                        if !in_window || stop.load(Ordering::Acquire) {
                            continue; // warmup, or finished after the window closed
                        }
                        if ok {
                            local.push(us);
                        } else {
                            errors.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    lat.lock().unwrap().extend(local);
                })
            })
            .collect();
        tokio::time::sleep(Duration::from_secs(args.throughput_warmup_secs)).await;
        measuring.store(true, Ordering::Release);
        let t0 = Instant::now();
        tokio::time::sleep(Duration::from_secs(args.throughput_window_secs)).await;
        stop.store(true, Ordering::Release);
        let window = t0.elapsed().as_secs_f64();
        for t in tasks {
            let _ = t.await;
        }
        let ms: Vec<f64> = std::mem::take(&mut *lat.lock().unwrap())
            .into_iter()
            .map(|u| u as f64 / 1e3)
            .collect();
        let n = ms.len() as u64;
        let sample = ConcSample {
            concurrency: c,
            n_requests: n,
            errors: errors.load(Ordering::Relaxed),
            window_s: window,
            qps: n as f64 / window,
            latency_ms_p50: pct(ms.clone(), 50.0),
            latency_ms_p90: pct(ms.clone(), 90.0),
            latency_ms_p99: pct(ms, 99.0),
        };
        eprintln!(
            "  throughput c={c}: {:.0} qps p50={:.1}ms p99={:.1}ms errors={}",
            sample.qps, sample.latency_ms_p50, sample.latency_ms_p99, sample.errors
        );
        out.push(sample);
    }
    out
}

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    let args = Args::parse();
    let pp = akd_vrf_public_key().await;

    let setup = Instant::now();
    let mut target = match args.mode {
        Mode::Unsharded => {
            let shard = open_mysql_shard(&args.mysql).await;
            let cur = shard.commitment().await.expect("commitment");
            Target::Unsharded {
                shard: Arc::new(shard),
                pp,
                prev: cur.clone(),
                cur,
            }
        }
        Mode::Sharded => {
            assert!(
                args.shards.len().is_power_of_two(),
                "--shards must list a power of two of addresses"
            );
            let mut shards = Vec::new();
            for a in &args.shards {
                shards.push(
                    RemoteShard::<AkdScheme>::connect(
                        a.clone(),
                        pp.clone(),
                        args.max_conns_per_shard,
                    )
                    .await
                    .expect("connect to shard"),
                );
            }
            let dir = ShardedDirectory::new(shards, EcVrfRouter::insecure_fixed(), MerkleVc)
                .await
                .expect("sharded directory");
            let params = dir.params();
            Target::Sharded {
                dir: Arc::new(dir),
                params,
            }
        }
    };
    let setup_ms = setup.elapsed().as_millis() as u64;
    let n_shards = match args.mode {
        Mode::Unsharded => 1,
        Mode::Sharded => args.shards.len(),
    };
    let log_n = n_shards.trailing_zeros();
    eprintln!(
        "kd_bench: mode={:?} shards={n_shards} true_log_capacity={} fills={:?}",
        args.mode, args.true_log_capacity, args.fill_percents
    );
    // The workload publishes labels 0, 1, 2, ... as new registrations. On a
    // directory that already holds them they would be updates, a different
    // workload, so refuse to start unless every shard is empty.
    let shard_epochs: Vec<u64> = match &target {
        Target::Unsharded { cur, .. } => vec![cur.epoch],
        Target::Sharded { dir, .. } => dir
            .commitments_at(0)
            .await
            .expect("genesis commitments")
            .iter()
            .map(AkdScheme::commitment_epoch)
            .collect(),
    };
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

    for (level, &target_count) in preload_counts.iter().enumerate() {
        eprintln!(
            "--- level {}/{}: target={target_count} current={current}",
            level + 1,
            preload_counts.len()
        );
        let t_pre = Instant::now();
        let mut preload_ms = 0f64;
        while current < target_count {
            let n = (args.publish_batch_size as u64).min(target_count - current);
            let batch = (current..current + n)
                .map(|i| (label_of(i), value_of(i, 0)))
                .collect();
            let t = target.publish(batch).await;
            preload_ms += t.total_ms;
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

        let mut rng = StdRng::seed_from_u64(args.prefill_seed + level as u64);
        let mut lookups = Vec::with_capacity(args.samples_per_level);
        for i in 0..args.samples_per_level {
            lookups.push(
                target
                    .lookup_sample(i, rng.random_range(0..current.max(1)))
                    .await,
            );
        }
        let bad = lookups.iter().filter(|s| !s.verify_ok).count();
        eprintln!(
            "  lookup: median server {:.2} ms, verify {:.2} ms, {} B; history verify {:.2} ms; {bad} failed verification",
            pct(lookups.iter().map(|s| s.server_lookup_value_ns as f64 / 1e6).collect(), 50.0),
            pct(lookups.iter().map(|s| s.verify_lookup_value_ns as f64 / 1e6).collect(), 50.0),
            pct(lookups.iter().map(|s| s.value_lookup_total_bytes as f64).collect(), 50.0) as u64,
            pct(lookups.iter().map(|s| s.verify_lookup_history_ns as f64 / 1e6).collect(), 50.0),
        );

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
                a.audit_shards_changed,
                a.audit_invariance_ns as f64 / 1e6,
                a.audit_verify_ns as f64 / 1e6,
                a.audit_proof_bytes,
                a.audit_verify_ok
            );
        }

        let mut publish_batches = Vec::new();
        for &bs in &args.publish_batch_sizes {
            let (mut total, mut route, mut shard) = (vec![], vec![], vec![]);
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
            }
            let mut b = PublishBatchSample::new(bs, total, 32);
            b.samples_route_ms = route;
            b.samples_max_shard_ms = shard;
            eprintln!("  publish batch={bs}: median {:.1} ms", b.median_ms);
            publish_batches.push(b);
        }

        let conc = throughput_sweep(target.handle(), current.max(1), &args).await;

        levels.push(json!({
            "preload_count": target_count,
            "current_count_after_topup": current,
            "preload_publish_ms_total": preload_ms as u64,
            "rss_kb": rss_kb(),
            "lookup": { "sample_count": lookups.len(), "samples": lookups },
            "publish_bench": { "batches": publish_batches },
            "audit": { "samples": audits },
            "concurrency_sweep": { "lookup_kind": args.throughput_lookup_kind, "samples": conc },
        }));
        // Write after every level so a long run that dies keeps what it has.
        write_output(&args, n_shards, log_n, &preload_counts, setup_ms, &levels);
    }
    eprintln!("wrote {}", args.output);
}

fn write_output(
    args: &Args,
    n_shards: usize,
    log_n: u32,
    preload_counts: &[u64],
    setup_ms: u64,
    levels: &[serde_json::Value],
) {
    let mode = match args.mode {
        Mode::Unsharded => "akd-mysql",
        Mode::Sharded => "akd-mysql-sharded",
    };
    let out = json!({
        "params": {
            "mode": mode,
            "harness": "kd_bench (aegon/kd_bench, real verification timings)",
            "n_shards": n_shards,
            "log_n_shards": log_n,
            "shard_log_capacity": args.true_log_capacity - log_n,
            "true_log_capacity": args.true_log_capacity,
            "kzh_k": 0,
            "private": true,
            "samples_per_level": args.samples_per_level,
            "publish_batch_size": args.publish_batch_size,
            "publish_batch_sizes": args.publish_batch_sizes,
            "publish_samples_per_batch": args.publish_samples_per_batch,
            "audit_samples": args.audit_samples,
            "initial_prefill_count": 0,
            "prefill_seed": args.prefill_seed,
            "endpoints": Vec::<String>::new(),
            "preload_counts": preload_counts,
            "fill_percents": args.fill_percents,
        },
        "setup_ms": setup_ms,
        "initial_prefill_ms": 0,
        "levels": levels,
    });
    let tmp = format!("{}.tmp", args.output);
    std::fs::write(&tmp, serde_json::to_vec_pretty(&out).unwrap()).expect("write output");
    std::fs::rename(&tmp, &args.output).expect("rename output");
}
