//! The coordinator of a sharded directory, on its own machine: connects to
//! the shards (`kd_shard_server`) and serves the `Coordinator` gRPC service
//! (optionally TLS) that `kd_bench` drives from a client machine.
//!
//! It routes labels, fans publishes out to the shards, keeps the vector
//! commitment over their commitments, and assembles sharded proofs. It
//! never verifies, so it needs no public parameters of the directory.

use std::sync::Arc;

use clap::{Parser, ValueEnum};
use sharded_kd::coordinator::{serve, serve_fast_forward, serve_remote_fast_forward, Coord};
use sharded_kd::remote::{client_tls, server_tls, ClientTlsConfig, RemoteFastForward, RemoteShard};
use sharded_kd::{EcVrfRouter, MerkleVc, ShardedDirectory, VkdScheme};

type AegonScheme = aegon::vkd::AegonScheme<aegon::Sha256Hash>;
type AkdScheme = akd::vkd::AkdScheme<akd::WhatsAppV1Configuration>;
type IronScheme = iron_key::vkd::IronScheme;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Dict {
    Akd,
    Irondict,
    Aegon,
}

#[derive(Parser)]
struct Args {
    /// Address to serve gRPC on.
    #[arg(long, default_value = "0.0.0.0:7500")]
    listen: String,
    /// Serve over TLS with this PEM certificate chain (needs `--tls-key`);
    /// plaintext without it.
    #[arg(long, requires = "tls_key")]
    tls_cert: Option<std::path::PathBuf>,
    /// The PEM private key for `--tls-cert`.
    #[arg(long, requires = "tls_cert")]
    tls_key: Option<std::path::PathBuf>,
    /// The directory the shards run.
    #[arg(long, value_enum, default_value = "akd")]
    dict: Dict,
    /// Shard server addresses (a power of two of them), in shard order.
    #[arg(long, value_delimiter = ',', required = true)]
    shards: Vec<String>,
    /// Requests in flight to each shard at once (over a few gRPC
    /// connections); the default is high enough not to throttle the
    /// throughput sweep.
    #[arg(long, default_value_t = 1024)]
    max_conns_per_shard: usize,
    /// Connect to the shards over TLS, trusting this PEM CA certificate
    /// (plaintext without it).
    #[arg(long)]
    shard_tls_ca: Option<std::path::PathBuf>,
    /// With `--shard-tls-ca`: the name to check in the shards' certificates
    /// (default: the host in each shard's address).
    #[arg(long, requires = "shard_tls_ca")]
    shard_tls_domain: Option<String>,
    /// Aegon: get fast-forward proofs from this `kd_ff_server` (which
    /// keeps every shard's IVC) instead of from the shards. Over TLS with
    /// `--shard-tls-ca`.
    #[arg(long)]
    fast_forward_server: Option<String>,
}

async fn connect<S: VkdScheme>(
    args: &Args,
    tls: Option<ClientTlsConfig>,
) -> Arc<Coord<S, EcVrfRouter, MerkleVc>> {
    assert!(
        args.shards.len().is_power_of_two(),
        "--shards must list a power of two of addresses"
    );
    let mut shards = Vec::new();
    for a in &args.shards {
        shards.push(
            RemoteShard::<S>::connect_unverified(a.clone(), args.max_conns_per_shard, tls.clone())
                .await
                .unwrap_or_else(|e| panic!("connect to shard {a}: {e}")),
        );
    }
    let dir = ShardedDirectory::new(shards, EcVrfRouter::insecure_fixed(), MerkleVc)
        .await
        .expect("sharded directory");
    // Scripts wait for this line.
    eprintln!(
        "kd_coordinator: {:?} over {} shards, serving on {}{}",
        args.dict,
        args.shards.len(),
        args.listen,
        if args.tls_cert.is_some() {
            " (TLS)"
        } else {
            ""
        }
    );
    Arc::new(dir)
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> std::io::Result<()> {
    // From start-up, so the first memory window covers setup.
    sharded_kd::memwatch::start();
    let args = Args::parse();
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    let tls = match (&args.tls_cert, &args.tls_key) {
        (Some(cert), Some(key)) => Some(server_tls(cert, key)?),
        _ => None,
    };
    let shard_tls = match &args.shard_tls_ca {
        Some(ca) => Some(client_tls(ca, args.shard_tls_domain.as_deref())?),
        None => None,
    };
    match args.dict {
        Dict::Akd => serve(connect::<AkdScheme>(&args, shard_tls).await, listener, tls).await,
        Dict::Irondict => serve(connect::<IronScheme>(&args, shard_tls).await, listener, tls).await,
        Dict::Aegon => match &args.fast_forward_server {
            Some(addr) => {
                let ff = RemoteFastForward::connect_lazy(addr, shard_tls.clone())
                    .unwrap_or_else(|e| panic!("fast-forward server {addr}: {e}"));
                eprintln!("kd_coordinator: fast-forward proofs from {addr}");
                serve_remote_fast_forward(
                    connect::<AegonScheme>(&args, shard_tls).await,
                    ff,
                    listener,
                    tls,
                )
                .await
            }
            // Fast-forward requests fail at the shards unless they run `--ivc`.
            None => {
                serve_fast_forward(
                    connect::<AegonScheme>(&args, shard_tls).await,
                    listener,
                    tls,
                )
                .await
            }
        },
    }
}
