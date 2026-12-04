// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! `aegon_masking_ctl` — attach, detach and list the masking servers of
//! running Aegon dictionaries through their masking-control endpoints.
//!
//! ```text
//! aegon_masking_ctl attach --masking http://10.0.0.9:50061 http://10.0.0.7:7100 http://10.0.0.8:7100
//! aegon_masking_ctl detach --masking http://10.0.0.9:50061 http://10.0.0.7:7100
//! aegon_masking_ctl list http://10.0.0.7:7100
//! ```

use std::process::ExitCode;

use aegon::masking;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "aegon_masking_ctl",
    about = "Manage dictionaries' masking servers."
)]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
    /// Trust this PEM CA for `https://` endpoints (default: the system's
    /// roots).
    #[arg(long, global = true)]
    tls_ca: Option<std::path::PathBuf>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Attach a masking server to each dictionary.
    Attach {
        /// The masking server's endpoint.
        #[arg(long)]
        masking: String,
        /// Dictionaries' masking-control endpoints.
        #[arg(required = true)]
        controls: Vec<String>,
    },
    /// Detach a masking server from each dictionary.
    Detach {
        #[arg(long)]
        masking: String,
        #[arg(required = true)]
        controls: Vec<String>,
    },
    /// Show each dictionary's masking servers and package counters.
    List {
        #[arg(required = true)]
        controls: Vec<String>,
    },
}

#[tokio::main]
async fn main() -> ExitCode {
    let mut failed = false;
    let args = Args::parse();
    if let Some(ca) = &args.tls_ca {
        let set = masking::client_tls_from_pem(ca)
            .map_err(|e| e.to_string())
            .and_then(|t| masking::set_client_tls(t).map_err(|e| e.to_string()));
        if let Err(e) = set {
            eprintln!("error: --tls-ca: {e}");
            return ExitCode::from(2);
        }
    }
    let (controls, op) = match args.cmd {
        Cmd::Attach { masking, controls } => (controls, Some((true, masking))),
        Cmd::Detach { masking, controls } => (controls, Some((false, masking))),
        Cmd::List { controls } => (controls, None),
    };
    for control in &controls {
        let r = match &op {
            Some((true, m)) => masking::attach(control, m).await,
            Some((false, m)) => masking::detach(control, m).await,
            None => masking::list(control).await,
        };
        match r {
            Ok(s) => println!(
                "{control}: [{}] remote={} inline={}",
                s.endpoints.join(", "),
                s.stats.remote,
                s.stats.inline
            ),
            Err(e) => {
                failed = true;
                eprintln!("{control}: {e}");
            }
        }
    }
    if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
