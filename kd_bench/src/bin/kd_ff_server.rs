//! Aegon fast-forward on a server of its own, apart from the shards.
//!
//! It follows the coordinator's published commitments (the `Commitments`
//! RPC, public data), keeps one IVC per shard, folds each shard's epochs
//! on a worker thread per shard as they appear, and serves the
//! `FastForwardProver` gRPC service that `kd_coordinator
//! --fast-forward-server` forwards fast-forward requests to. The shards
//! then run without `--ivc`: no folding or compressing competes with their
//! publishes and lookups.
//!
//! An epoch's fold reads only its public commitment, so this server holds
//! no secrets. Its parameters (`--log-capacity`, `--kzh-k`, `--zk`) must
//! be the shards', as `kd_bench` builds the verifier's from the same
//! arguments. Start it on a fresh deployment: it folds from every shard's
//! genesis, which the coordinator keeps as global epoch 0.

use std::sync::Arc;
use std::time::{Duration, Instant};

use aegon::vkd::{AegonFastForwardProof, AegonIvc, AegonVkd, FastForwardProver};
use async_trait::async_trait;
use clap::{ArgAction, Parser};
use sharded_kd::coordinator::RemoteCoordinator;
use sharded_kd::remote::{client_tls, serve_fast_forward_prover, server_tls, FastForwardBackend};
use sharded_kd::{EcVrfRouter, MerkleVc, Result, VkdError};
use tokio::sync::watch;

type AegonScheme = aegon::vkd::AegonScheme<aegon::Sha256Hash>;

#[derive(Parser)]
struct Args {
    /// Address to serve gRPC on.
    #[arg(long, default_value = "0.0.0.0:7600")]
    listen: String,
    /// Serve over TLS with this PEM certificate chain (needs `--tls-key`).
    #[arg(long, requires = "tls_key")]
    tls_cert: Option<std::path::PathBuf>,
    /// The PEM private key for `--tls-cert`.
    #[arg(long, requires = "tls_cert")]
    tls_key: Option<std::path::PathBuf>,
    /// The coordinator whose commitments to follow.
    #[arg(long)]
    coordinator: String,
    /// Reach the coordinator over TLS, trusting this PEM CA certificate.
    #[arg(long)]
    coordinator_tls_ca: Option<std::path::PathBuf>,
    /// log2 of each shard's slots (the shards' `--log-capacity`).
    #[arg(long, default_value_t = 23)]
    log_capacity: usize,
    /// KZH-k's k (default: the preset for `--log-capacity`).
    #[arg(long)]
    kzh_k: Option<usize>,
    /// Hiding commitments (the shards' `--zk`; IVC needs it).
    #[arg(long, default_value_t = true, action = ArgAction::Set)]
    zk: bool,
    /// How often to ask the coordinator for a new epoch, in milliseconds.
    #[arg(long, default_value_t = 50)]
    poll_ms: u64,
    /// How long a request for an epoch not seen yet waits for it.
    #[arg(long, default_value_t = 120)]
    wait_secs: u64,
}

/// One IVC per shard, and the last global epoch fed to them.
struct Provers {
    shards: Vec<FastForwardProver>,
    fed: watch::Receiver<u64>,
    wait: Duration,
}

#[async_trait]
impl FastForwardBackend<AegonScheme> for Provers {
    async fn fast_forward_prove(
        &self,
        shard: u32,
        epoch: u64,
    ) -> Result<(AegonFastForwardProof, Vec<(String, u64)>)> {
        let p = self
            .shards
            .get(shard as usize)
            .ok_or_else(|| VkdError::Invalid(format!("no shard {shard}")))?;
        // The coordinator may answer the request before this server has
        // polled the epoch: wait for it.
        let t = Instant::now();
        if p.queued() < epoch {
            let mut fed = self.fed.clone();
            tokio::time::timeout(self.wait, fed.wait_for(|_| p.queued() >= epoch))
                .await
                .map_err(|_| {
                    VkdError::NotFound(format!("shard {shard} epoch {epoch} not published"))
                })?
                .map_err(|_| VkdError::Directory("commitment follower stopped".into()))?;
        }
        let wait_publish_ns = t.elapsed().as_nanos() as u64;
        let (proof, mut parts) = p.prove(epoch).await?;
        parts.push(("wait_publish_ns".into(), wait_publish_ns));
        Ok((proof, parts))
    }
}

/// Feeds every shard's commitments, global epoch by global epoch, to its
/// prover. Every shard publishes once per global epoch, so each shard's
/// epoch is either unchanged or one more.
async fn follow(
    coord: RemoteCoordinator<AegonScheme, EcVrfRouter, MerkleVc>,
    provers: Arc<Provers>,
    fed: watch::Sender<u64>,
    poll: Duration,
) {
    let mut g = 0u64;
    loop {
        let cs = match coord.commitments_at(g).await {
            Ok(Some(cs)) => cs,
            Ok(None) => {
                tokio::time::sleep(poll).await;
                continue;
            }
            Err(e) => {
                eprintln!("kd_ff_server: commitments of epoch {g}: {e}; retrying");
                tokio::time::sleep(Duration::from_secs(1)).await;
                continue;
            }
        };
        assert_eq!(cs.len(), provers.shards.len(), "shard count changed");
        for (j, (c, p)) in cs.iter().zip(&provers.shards).enumerate() {
            if g == 0 {
                FastForwardProver::check_genesis(c).unwrap_or_else(|e| {
                    panic!("shard {j} at global epoch 0: {e} (start on a fresh deployment)")
                });
            } else if c.epoch == p.queued() + 1 {
                p.push(c)
                    .unwrap_or_else(|e| panic!("shard {j} epoch {}: {e}", c.epoch));
            } else if c.epoch != p.queued() {
                panic!(
                    "shard {j} moved from epoch {} to {} in one global epoch",
                    p.queued(),
                    c.epoch
                );
            }
        }
        let _ = fed.send(g);
        if g > 0 {
            tokio::spawn(time_fold(Arc::clone(&provers), g, Instant::now()));
        }
        g += 1;
    }
}

/// Logs how long global epoch `g`, fed at `fed_at`, took to fold on every
/// shard (for `scripts/paper_numbers.py`): the server's whole per-epoch
/// fast-forward work, all shards' chains folding at once.
async fn time_fold(provers: Arc<Provers>, g: u64, fed_at: Instant) {
    let targets: Vec<u64> = provers.shards.iter().map(|p| p.queued()).collect();
    loop {
        if provers
            .shards
            .iter()
            .zip(&targets)
            .all(|(p, &t)| p.folded() >= t)
        {
            eprintln!(
                "kd_ff_server: global epoch {g} folded on all {} shards in {:.0} ms",
                provers.shards.len(),
                fed_at.elapsed().as_secs_f64() * 1e3
            );
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> std::io::Result<()> {
    sharded_kd::memwatch::start();
    let args = Args::parse();
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    let tls = match (&args.tls_cert, &args.tls_key) {
        (Some(cert), Some(key)) => Some(server_tls(cert, key)?),
        _ => None,
    };
    let coord_tls = match &args.coordinator_tls_ca {
        Some(ca) => Some(client_tls(ca, None)?),
        None => None,
    };
    let k = args
        .kzh_k
        .unwrap_or_else(|| aegon::optimal_kzh_k(args.log_capacity));
    // The shards' verifier context (same test SRS) and its Nova parameters,
    // built as `kd_bench` builds the verifier's.
    let t = std::time::Instant::now();
    let ctx = AegonVkd::<aegon::Sha256Hash>::insecure_context(
        args.log_capacity,
        k,
        args.zk,
        aegon::VrfVerifier::insecure_fixed(),
    )
    .expect("Aegon setup");
    let ctx_s = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let ivc = AegonIvc::setup(&ctx).expect("IVC setup");
    // For paper_numbers.py: what fast-forwarding adds to setup (the Nova
    // parameters), apart from the dictionary's own SRS and verifier context.
    eprintln!(
        "kd_ff_server: setup: verifier context {ctx_s:.1} s, fast-forward (IVC) {:.1} s",
        t.elapsed().as_secs_f64()
    );

    let coord = loop {
        match RemoteCoordinator::<AegonScheme, EcVrfRouter, MerkleVc>::connect_unverified(
            &args.coordinator,
            2,
            coord_tls.clone(),
        )
        .await
        {
            Ok(c) => break c,
            Err(e) => {
                eprintln!("kd_ff_server: coordinator not up yet ({e}); retrying");
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        }
    };
    let n = coord.n_shards();
    let shards = (0..n)
        .map(|_| FastForwardProver::new(Arc::clone(&ivc)).expect("IVC prover"))
        .collect();
    let (tx, rx) = watch::channel(0);
    let provers = Arc::new(Provers {
        shards,
        fed: rx,
        wait: Duration::from_secs(args.wait_secs),
    });
    tokio::spawn(follow(
        coord,
        Arc::clone(&provers),
        tx,
        Duration::from_millis(args.poll_ms),
    ));
    // Scripts wait for "serving".
    eprintln!(
        "kd_ff_server: IVC for {n} Aegon shards of 2^{} slots (k={k}), following {}, serving on {}",
        args.log_capacity, args.coordinator, args.listen
    );
    serve_fast_forward_prover::<AegonScheme, _>(provers, listener, tls).await
}
