// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Microbench for the slot-VRF prove/verify path (`H_bits`).
//!
//! What this measures: per-call cost of
//!
//!   * `VrfProver::prove_h_bits(ctr, label, num_vars)`
//!   * `VrfVerifier::verify_h_bits(ctr, label, &proof, num_vars)`
//!
//! across a few representative `num_vars` (== `shard_log_capacity`):
//! 10 (toy), 16 (publish-sweep default), 22 (rss_probe), 27 (large
//! cluster). The bits output is `num_vars` long; everything else
//! about the call is independent of `num_vars` so the curve should
//! be flat for prove/verify and ~linear in `num_vars` only via the
//! tail bit-extract.
//!
//! Every lookup pays one prove (server) and one verify (client) per
//! probed slot, and every new label one evaluation at publish time.
//!
//! ## Running
//!
//! ```text
//! cargo bench --bench ecvrf_microbench
//! ```
//!
//! Override the `num_vars` sweep at runtime:
//!
//! ```text
//! AEGON_BENCH_VRF_NUM_VARS=16,22 cargo bench --bench ecvrf_microbench
//! ```

use std::sync::OnceLock;

use aegon::{VrfProver, VrfVerifier, BENCH_VRF_SEED};

const DEFAULT_NUM_VARS: &[usize] = &[10, 16, 22, 27];
const LABEL: &[u8] = b"aegon-microbench-label-fixed";
const CTR: u64 = 42;

fn num_vars() -> &'static [usize] {
    static V: OnceLock<Vec<usize>> = OnceLock::new();
    V.get_or_init(|| {
        std::env::var("AEGON_BENCH_VRF_NUM_VARS")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|t| t.trim().parse::<usize>().ok())
                    .collect::<Vec<_>>()
            })
            .filter(|v: &Vec<usize>| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_NUM_VARS.to_vec())
    })
    .as_slice()
}

fn prover() -> &'static VrfProver {
    static P: OnceLock<VrfProver> = OnceLock::new();
    P.get_or_init(|| VrfProver::from_seed(&BENCH_VRF_SEED))
}

fn verifier() -> &'static VrfVerifier {
    static V: OnceLock<VrfVerifier> = OnceLock::new();
    V.get_or_init(|| VrfVerifier::new(prover().public_key().clone()))
}

#[divan::bench(args = num_vars().to_vec(), sample_count = 50)]
fn vrf_prove(bencher: divan::Bencher, nv: usize) {
    let p = prover();
    bencher.bench_local(|| {
        let (bits, proof) = p.prove_h_bits(CTR, LABEL, nv);
        divan::black_box((bits, proof))
    });
}

#[divan::bench(args = num_vars().to_vec(), sample_count = 50)]
fn vrf_verify(bencher: divan::Bencher, nv: usize) {
    let p = prover();
    let v = verifier();
    let (_bits, proof) = p.prove_h_bits(CTR, LABEL, nv);
    bencher.bench_local(|| {
        let bits = v
            .verify_h_bits(CTR, LABEL, &proof, nv)
            .expect("proof verifies");
        divan::black_box(bits)
    });
}

fn main() {
    eprintln!(
        "ecvrf_microbench: num_vars={:?} label={:?} ctr={}",
        num_vars(),
        std::str::from_utf8(LABEL).unwrap_or("<binary>"),
        CTR,
    );
    divan::main();
}
