//! One shard, served over gRPC (optionally TLS): AKD over a local MySQL (`--dict akd`), an
//! in-memory IronDict (`--dict irondict`), or Aegon (`--dict aegon`), which
//! keeps its tables in memory and its history records in one database of
//! its choice (`--history-store`: an embedded RocksDB by default).
//!
//! A hiding Aegon shard also serves masking control (`--masking-control`):
//! masking servers attach to and detach from it at runtime, and without
//! any it builds masking packages itself.

use std::sync::Arc;
use std::time::Instant;

use ark_serialize::CanonicalSerialize;

use aegon::vkd::{AegonIvc, AegonVkd};
use clap::{ArgAction, Parser, ValueEnum};
use iron_key::vkd::IronVkd;
use kd_bench::{open_mysql_shard, MySqlArgs};
use sharded_kd::VkdServer;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Dict {
    Akd,
    Irondict,
    Aegon,
}

/// The one database an Aegon shard keeps its history records in. Any
/// `aegon::HistoryStore` can be added here.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum HistoryStoreKind {
    /// An embedded RocksDB in directory `--history-path`.
    Rocksdb,
    /// A MySQL server (`--mysql-*`), table `aegon_history`.
    Mysql,
    /// An append-only file at `--history-path`.
    File,
    /// Memory: only for small dictionaries (records are 10–21 KB per label).
    Memory,
}

#[derive(Parser)]
struct Args {
    /// Address to serve gRPC on.
    #[arg(long, default_value = "0.0.0.0:7000")]
    listen: String,
    /// Serve over TLS with this PEM certificate chain (needs `--tls-key`);
    /// plaintext without it. Applies to the masking-control service too.
    #[arg(long, requires = "tls_key")]
    tls_cert: Option<std::path::PathBuf>,
    /// The PEM private key for `--tls-cert`.
    #[arg(long, requires = "tls_cert")]
    tls_key: Option<std::path::PathBuf>,
    /// Aegon: trust this PEM CA for `https://` masking servers (default:
    /// the system's roots).
    #[arg(long)]
    tls_ca: Option<std::path::PathBuf>,
    #[arg(long, value_enum, default_value = "akd")]
    dict: Dict,
    /// AKD, and Aegon's history records: the MySQL to use.
    #[command(flatten)]
    mysql: MySqlArgs,
    /// IronDict, Aegon: log2 of this shard's slots.
    #[arg(long, default_value_t = 23)]
    log_capacity: usize,
    /// IronDict, Aegon: before serving, write the verifier key clients need
    /// (compressed) to this file, so they can load it instead of deriving
    /// it from the SRS.
    #[arg(long)]
    verifier_key_out: Option<std::path::PathBuf>,
    /// IronDict: SRS seed. Every shard and the client must use the same one.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// IronDict, Aegon: hiding value commitments and openings.
    #[arg(long, default_value_t = true, action = ArgAction::Set)]
    zk: bool,
    /// IronDict: epochs whose randomized polynomials are kept in memory
    /// for history proofs.
    #[arg(long, default_value_t = 2)]
    retain: usize,
    /// IronDict: also write every epoch's randomized polynomial to the
    /// MySQL database (`--mysql-*`, table `iron_rand`), so history proofs
    /// can start from any epoch. Off by default, as in the IronDict paper,
    /// which keeps only the last `--retain`.
    #[arg(long, default_value_t = false, action = ArgAction::Set)]
    iron_store_all: bool,
    /// Aegon: value changes kept per label for history proofs.
    /// The benchmark's default is 1 (`kd_bench --history-window`), not the
    /// library's `aegon::vkd::DEFAULT_HISTORY_RETENTION`.
    #[arg(long, default_value_t = 1)]
    history_changes: usize,
    /// Aegon: where to keep history records (emptied at start).
    #[arg(long, value_enum, default_value = "rocksdb")]
    history_store: HistoryStoreKind,
    /// Aegon with `--history-store rocksdb` or `file`: the database
    /// directory or file (deleted and recreated at start).
    #[arg(long, default_value = "aegon-history")]
    history_path: std::path::PathBuf,
    /// Aegon: KZH-k's k (default: the preset for `--log-capacity`).
    #[arg(long)]
    kzh_k: Option<usize>,
    /// Aegon: fold every epoch into an IVC proof and answer fast-forward
    /// requests with it.
    #[arg(long, default_value_t = false, action = ArgAction::Set)]
    ivc: bool,
    /// Aegon (hiding): where to serve masking control.
    #[arg(long, default_value = "0.0.0.0:7100")]
    masking_control: std::net::SocketAddr,
    /// Aegon (hiding): masking servers to use, on this machine or others,
    /// e.g. `http://127.0.0.1:50061`. Each is attached as soon as it answers
    /// (retried for up to 30 minutes, so it may start after the shard).
    /// With none, the shard builds masking packages itself.
    #[arg(long, value_delimiter = ',')]
    masking_servers: Vec<String>,
}

/// Attaches `endpoint` to `set`, retrying until it answers.
async fn attach_when_up(
    set: Arc<aegon::masking::MaskingSet<ark_bn254::Bn254, aegon::vkd::Pcs>>,
    endpoint: String,
) {
    let start = std::time::Instant::now();
    loop {
        let (s, e) = (Arc::clone(&set), endpoint.clone());
        match tokio::task::spawn_blocking(move || s.attach(&e)).await {
            Ok(Ok(())) => {
                eprintln!("kd_shard_server: masking server {endpoint} attached");
                return;
            }
            Ok(Err(e)) if start.elapsed() < std::time::Duration::from_secs(1800) => {
                if !e.to_string().contains("connect") {
                    eprintln!("kd_shard_server: masking server {endpoint} refused: {e}");
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            }
            r => {
                eprintln!("kd_shard_server: giving up on masking server {endpoint}: {r:?}");
                return;
            }
        }
    }
}

/// The shard's setup, for `scripts/paper_numbers.py`: wall-clock of
/// building (or, with `AEGON_SRS_CACHE` holding it, loading) the SRS and
/// tables, the prover key (uncompressed) and the verifier key (compressed).
fn log_setup(t: Instant, prover_key_bytes: usize, verifier_key_bytes: usize) {
    eprintln!(
        "kd_shard_server: setup {:.1} s, prover key {prover_key_bytes} B, verifier key {verifier_key_bytes} B",
        t.elapsed().as_secs_f64()
    );
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> std::io::Result<()> {
    // From start-up, so the first memory window covers setup (SRS, tables).
    sharded_kd::memwatch::start();
    let args = Args::parse();
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    let tls = match (&args.tls_cert, &args.tls_key) {
        (Some(cert), Some(key)) => Some(sharded_kd::remote::server_tls(cert, key)?),
        _ => None,
    };
    match args.dict {
        Dict::Akd => {
            let shard = open_mysql_shard(&args.mysql).await;
            eprintln!(
                "kd_shard_server: AKD over MySQL `{}` listening on {}",
                args.mysql.mysql_db, args.listen
            );
            let shard = kd_bench::WithMySqlStats {
                inner: shard,
                mysql: args.mysql.clone(),
            };
            sharded_kd::remote::serve(Arc::new(shard), listener, tls).await
        }
        Dict::Irondict => {
            let t = Instant::now();
            let pp = IronVkd::insecure_params(args.log_capacity, args.zk, args.seed)
                .expect("IronDict setup");
            log_setup(
                t,
                pp.ck.uncompressed_size(),
                pp.verifier_key().compressed_size(),
            );
            if let Some(path) = &args.verifier_key_out {
                kd_bench::write_verifier_key(path, &pp.verifier_key())
                    .expect("write the verifier key");
            }
            let shard = IronVkd::new(pp, args.retain).expect("IronDict directory");
            if !args.iron_store_all {
                eprintln!(
                    "kd_shard_server: IronDict 2^{} slots (zk={}, retain={}) listening on {}",
                    args.log_capacity, args.zk, args.retain, args.listen
                );
                return sharded_kd::remote::serve(Arc::new(shard), listener, tls).await;
            }
            let store = kd_bench::MySqlSnapshotStore::create(&args.mysql)
                .expect("IronDict snapshot store (MySQL)");
            let shard = shard
                .with_snapshot_store(Arc::new(store))
                .expect("store the first snapshot");
            eprintln!(
                "kd_shard_server: IronDict 2^{} slots (zk={}, retain={}, every epoch in MySQL `{}`.iron_rand) listening on {}",
                args.log_capacity, args.zk, args.retain, args.mysql.mysql_db, args.listen
            );
            // Reports the database's size with the shard's stats.
            let shard = kd_bench::WithMySqlStats {
                inner: shard,
                mysql: args.mysql.clone(),
            };
            sharded_kd::remote::serve(Arc::new(shard), listener, tls).await
        }
        Dict::Aegon => {
            let k = args
                .kzh_k
                .unwrap_or_else(|| aegon::optimal_kzh_k(args.log_capacity));
            // The slot-VRF key, shared by every shard of the deployment.
            let slot_vrf = aegon::VrfProver::from_env().unwrap_or_else(|| {
                eprintln!(
                    "kd_shard_server: WARNING: no {} or {}; placing labels with the published test VRF key",
                    aegon::vrf_key_source::SEED_HEX_ENV,
                    aegon::vrf_key_source::KEY_PATH_ENV
                );
                aegon::VrfProver::insecure_fixed()
            });
            let vrf_pk = hex::encode(slot_vrf.verifier().public_key_bytes());
            let t = Instant::now();
            let mut shard: AegonVkd =
                AegonVkd::insecure_setup(args.log_capacity, k, args.zk, slot_vrf)
                    .expect("Aegon dictionary")
                    .with_history_retention(args.history_changes);
            log_setup(
                t,
                shard.prover_param().uncompressed_size(),
                shard.public_params().ctx.verifier_param.compressed_size(),
            );
            let store: Box<dyn aegon::HistoryStore> = match args.history_store {
                HistoryStoreKind::Rocksdb => Box::new(
                    kd_bench::RocksDbHistoryStore::create(&args.history_path)
                        .expect("history store in RocksDB"),
                ),
                HistoryStoreKind::Mysql => Box::new(
                    kd_bench::MySqlHistoryStore::create(&args.mysql)
                        .expect("history store in MySQL"),
                ),
                HistoryStoreKind::File => Box::new(
                    aegon::FileHistoryStore::create(&args.history_path).expect("history file"),
                ),
                HistoryStoreKind::Memory => Box::new(aegon::MemoryHistoryStore::default()),
            };
            shard = shard.with_history_store(store);
            if let Some(path) = &args.verifier_key_out {
                kd_bench::write_verifier_key(path, &shard.public_params().ctx.verifier_param)
                    .expect("write the verifier key");
            }
            if args.ivc {
                let ivc = AegonIvc::setup(&shard.public_params().ctx).expect("IVC setup");
                shard = shard.with_ivc(ivc).expect("IVC");
            }
            if let Some(set) = shard.masking() {
                if let Some(ca) = &args.tls_ca {
                    aegon::masking::set_client_tls(aegon::masking::client_tls_from_pem(ca)?)
                        .expect("set once");
                }
                for ep in &args.masking_servers {
                    tokio::spawn(attach_when_up(Arc::clone(&set), ep.clone()));
                }
                let addr = args.masking_control;
                let control_tls = tls.clone();
                tokio::spawn(async move {
                    if let Err(e) = aegon::masking::serve_control(set, addr, control_tls).await {
                        eprintln!("kd_shard_server: masking control on {addr} failed: {e}");
                    }
                });
            }
            eprintln!(
                "kd_shard_server: Aegon 2^{} slots (k={k}, zk={}, ivc={}, history changes={}, history store={}, slot VRF key {vrf_pk}, masking control {}, masking servers {:?}) listening on {}",
                args.log_capacity,
                args.zk,
                args.ivc,
                args.history_changes,
                match args.history_store {
                    HistoryStoreKind::Mysql => format!("MySQL `{}`.aegon_history", args.mysql.mysql_db),
                    HistoryStoreKind::Rocksdb => format!("RocksDB {:?}", args.history_path),
                    HistoryStoreKind::File => format!("file {:?}", args.history_path),
                    HistoryStoreKind::Memory => "memory".into(),
                },
                if args.zk { args.masking_control.to_string() } else { "off".into() },
                args.masking_servers,
                args.listen
            );
            if matches!(args.history_store, HistoryStoreKind::Mysql) {
                // Also report the history database's size and MySQL's
                // buffer-pool counters (read between phases).
                let shard = kd_bench::WithMySqlStats {
                    inner: shard,
                    mysql: args.mysql.clone(),
                };
                sharded_kd::remote::serve_fast_forward(Arc::new(shard), listener, tls).await
            } else {
                sharded_kd::remote::serve_fast_forward(Arc::new(shard), listener, tls).await
            }
        }
    }
}
