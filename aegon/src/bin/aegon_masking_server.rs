// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! `aegon_masking_server` — pre-builds opening-point-agnostic masking
//! packages and serves them over gRPC to any number of Aegon dictionaries
//! built from the same SRS.
//!
//! Masking servers are on demand. Start one with `--attach` naming the
//! dictionaries' masking-control endpoints and it attaches itself to each
//! (retrying until they are up); on SIGINT/SIGTERM it detaches before
//! exiting. Dictionaries also drop a masking server that stops answering,
//! and fall back to building packages themselves when none is attached.
//! `aegon_masking_ctl` attaches and detaches servers by hand.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aegon::masking::{self, MaskingServer};
use aegon::srs::{read_srs_from_file, srs_id};
use aegon_crypto::pcs::kzhk::structs::KZHKConfig;
use aegon_crypto::pcs::kzhk::KZHK;
use aegon_crypto::pcs::PolynomialCommitmentScheme;
use ark_bn254::Bn254;
use ark_std::rand::SeedableRng;
use clap::Parser;
use rand_chacha::ChaCha20Rng;

type Pcs = KZHK<Bn254>;

/// Aegon ZK masking server.
#[derive(Debug, Parser)]
#[command(
    name = "aegon_masking_server",
    about = "Serves pre-built ZK masking packages to Aegon dictionaries."
)]
struct Args {
    /// Socket address to bind on (e.g. `0.0.0.0:50061`).
    #[arg(long)]
    bind: SocketAddr,

    /// log_2 of the dictionaries' slot count.
    #[arg(long)]
    num_vars: usize,

    /// KZH-k block parameter. Must match the dictionaries.
    #[arg(long)]
    kzh_k: usize,

    /// Path to the serialized (hiding) SRS.
    #[arg(long, conflicts_with = "setup_seed")]
    srs_path: Option<PathBuf>,

    /// Derive the hiding SRS from a seed, as `Aegon::setup` does with
    /// `ChaCha20Rng::seed_from_u64(seed)`. Test mode only.
    #[arg(long)]
    setup_seed: Option<u64>,

    /// Bounded queue of pre-built packages.
    #[arg(long, default_value_t = 256)]
    queue_size: usize,

    /// Concurrent producers (default: logical CPUs).
    #[arg(long)]
    producers: Option<usize>,

    /// Masking-control endpoints of dictionaries to attach to, e.g.
    /// `http://10.0.0.7:7100,http://10.0.0.8:7100`.
    #[arg(long, value_delimiter = ',')]
    attach: Vec<String>,

    /// The endpoint dictionaries use to reach this server (default:
    /// `http://<bind>`; set it when binding to 0.0.0.0).
    #[arg(long)]
    advertise: Option<String>,

    /// Give up attaching to a dictionary after this many seconds.
    #[arg(long, default_value_t = 1800)]
    attach_timeout_secs: u64,
}

fn load_params(
    args: &Args,
) -> Result<
    (
        Arc<<Pcs as PolynomialCommitmentScheme<Bn254>>::ProverParam>,
        String,
    ),
    String,
> {
    let (pk, vk) = match (&args.srs_path, args.setup_seed) {
        (Some(path), _) => {
            eprintln!("loading SRS from {}", path.display());
            read_srs_from_file::<Bn254, Pcs>(path).map_err(|e| e.to_string())?
        }
        (None, Some(seed)) => {
            eprintln!("WARNING: deriving the hiding SRS from seed {seed} (test mode only)");
            let mut rng = ChaCha20Rng::seed_from_u64(seed);
            let srs = Pcs::gen_srs_for_testing(
                KZHKConfig::new(args.kzh_k, true),
                &mut rng,
                args.num_vars,
            )
            .map_err(|e| format!("{e:?}"))?;
            Pcs::trim(&srs, None, Some(args.num_vars)).map_err(|e| format!("{e:?}"))?
        }
        (None, None) => return Err("provide --srs-path or --setup-seed".into()),
    };
    Ok((Arc::new(pk), srs_id(&vk)))
}

async fn attach_with_retry(control: String, me: String, timeout: Duration) {
    let start = Instant::now();
    loop {
        match masking::attach(&control, &me).await {
            Ok(state) => {
                eprintln!(
                    "attached to {control} ({} masking servers there)",
                    state.endpoints.len()
                );
                return;
            }
            Err(e) if start.elapsed() < timeout => {
                eprintln!("attach to {control} failed ({e}); retrying");
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
            Err(e) => {
                eprintln!("giving up attaching to {control}: {e}");
                return;
            }
        }
    }
}

async fn shutdown_signal() {
    use tokio::signal::unix::{signal, SignalKind};
    let mut term = signal(SignalKind::terminate()).expect("SIGTERM handler");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = Args::parse();
    let (prover_param, srs_id) = match load_params(&args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let producers = args.producers.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    });
    let me = args
        .advertise
        .clone()
        .unwrap_or_else(|| format!("http://{}", args.bind));
    eprintln!(
        "aegon_masking_server on {} as {me} (num_vars={}, kzh_k={}, srs={srs_id}, queue={}, producers={producers})",
        args.bind, args.num_vars, args.kzh_k, args.queue_size,
    );

    let server = MaskingServer::<Bn254, Pcs>::new(
        prover_param,
        args.num_vars,
        srs_id,
        args.queue_size,
        producers,
    );
    let serving = tokio::spawn(server.serve(args.bind));

    let timeout = Duration::from_secs(args.attach_timeout_secs);
    for control in &args.attach {
        tokio::spawn(attach_with_retry(control.clone(), me.clone(), timeout));
    }

    tokio::select! {
        r = serving => {
            eprintln!("masking server stopped: {r:?}");
            return ExitCode::from(1);
        }
        _ = shutdown_signal() => {}
    }
    for control in &args.attach {
        match masking::detach(control, &me).await {
            Ok(_) => eprintln!("detached from {control}"),
            Err(e) => eprintln!("detach from {control} failed: {e}"),
        }
    }
    ExitCode::SUCCESS
}
