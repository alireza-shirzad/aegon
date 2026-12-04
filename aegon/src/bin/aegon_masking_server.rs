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

    /// KZH-k block parameter. Must match the dictionaries (default: the
    /// preset for `--num-vars`, as the dictionaries use by default).
    #[arg(long)]
    kzh_k: Option<usize>,

    /// Path to the serialized (hiding) SRS.
    #[arg(long)]
    srs_path: Option<PathBuf>,

    /// Use the fixed test SRS for this shape (what `Aegon::setup` and
    /// `AegonVkd::insecure_setup` use). Not a trusted setup.
    #[arg(long, conflicts_with = "srs_path")]
    insecure_test_srs: bool,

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

    /// Serve over TLS with this PEM certificate chain (needs `--tls-key`);
    /// the default advertised endpoint becomes `https://<bind>`.
    #[arg(long, requires = "tls_key")]
    tls_cert: Option<PathBuf>,

    /// The PEM private key for `--tls-cert`.
    #[arg(long, requires = "tls_cert")]
    tls_key: Option<PathBuf>,

    /// Trust this PEM CA for `https://` masking-control endpoints
    /// (default: the system's roots).
    #[arg(long)]
    tls_ca: Option<PathBuf>,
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
    let (pk, vk) = match (&args.srs_path, args.insecure_test_srs) {
        (Some(path), _) => {
            eprintln!("loading SRS from {}", path.display());
            read_srs_from_file::<Bn254, Pcs>(path).map_err(|e| e.to_string())?
        }
        (None, true) => {
            eprintln!("WARNING: using the insecure test SRS");
            let mut rng = ChaCha20Rng::from_entropy();
            let srs = Pcs::gen_srs_for_testing(
                KZHKConfig::new(kzh_k(args), true),
                &mut rng,
                args.num_vars,
            )
            .map_err(|e| format!("{e:?}"))?;
            Pcs::trim(&srs, None, Some(args.num_vars)).map_err(|e| format!("{e:?}"))?
        }
        (None, false) => return Err("provide --srs-path or --insecure-test-srs".into()),
    };
    Ok((Arc::new(pk), srs_id(&vk)))
}

fn kzh_k(args: &Args) -> usize {
    args.kzh_k
        .unwrap_or_else(|| aegon::optimal_kzh_k(args.num_vars))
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
    let tls = match (&args.tls_cert, &args.tls_key) {
        (Some(cert), Some(key)) => match masking::server_tls_from_pem(cert, key) {
            Ok(t) => Some(t),
            Err(e) => {
                eprintln!("error: TLS certificate: {e}");
                return ExitCode::from(2);
            }
        },
        _ => None,
    };
    if let Some(ca) = &args.tls_ca {
        if let Err(e) = masking::client_tls_from_pem(ca)
            .map_err(|e| e.to_string())
            .and_then(|t| masking::set_client_tls(t).map_err(|e| e.to_string()))
        {
            eprintln!("error: --tls-ca: {e}");
            return ExitCode::from(2);
        }
    }
    let scheme = if tls.is_some() { "https" } else { "http" };
    let me = args
        .advertise
        .clone()
        .unwrap_or_else(|| format!("{scheme}://{}", args.bind));
    eprintln!(
        "aegon_masking_server on {} as {me} (num_vars={}, kzh_k={}, srs={srs_id}, queue={}, producers={producers})",
        args.bind, args.num_vars, kzh_k(&args), args.queue_size,
    );

    let server = MaskingServer::<Bn254, Pcs>::new(
        prover_param,
        args.num_vars,
        srs_id,
        args.queue_size,
        producers,
    );
    let serving = tokio::spawn(server.serve(args.bind, tls));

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
