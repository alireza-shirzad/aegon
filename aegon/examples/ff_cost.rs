// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Fast-forward costs of one shard, measured the way the deployment pays
//! them: `SHARDS` chains fold concurrently, one thread each, as on the
//! fast-forward server; a chain compresses with the whole machine; a
//! client verifies on one thread. Also reports the step circuit's size,
//! the compressed proof's size, and the per-epoch native audit.
//!
//! ```bash
//! cargo run --release -p aegon --features ivc_audit --example ff_cost -- 16 12
//! ```
//! (arguments: log2 of the slots, epochs). A shard's fast-forward cost
//! does not depend on its size (the step circuit binds the size only as
//! a constant), so a small dictionary measures it.

use std::sync::Arc;
use std::time::Instant;

use aegon::ivc::adapter::{
    epoch_commitments, epoch_sigma_witnesses, fs_params_from_epoch, hiding_generator,
    poseidon_audit_fs,
};
use aegon::ivc::prover::{compress, compressed_proof_size_bytes, IvcAuditParams, IvcAuditProver};
use aegon::ivc::verifier::{initial_state, verify_compressed_ivc_audit};
use aegon::{presets, verify_invariance, Aegon, AuditState, Sha256Hash};
use aegon_crypto::pcs::kzhk::KZHK;
use ark_bn254::Bn254;
use ark_std::rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

type Pcs = KZHK<Bn254>;

/// Chains folding at once, as on the 8-shard deployment's server.
const SHARDS: usize = 8;
/// Repetitions of compress and verify.
const REPS: usize = 7;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let mut args = std::env::args().skip(1);
    let log: usize = args.next().map_or(16, |a| a.parse().expect("log2 slots"));
    let epochs: usize = args.next().map_or(12, |a| a.parse().expect("epochs"));

    let mut rng = ChaCha20Rng::seed_from_u64(7);
    let k = aegon::optimal_kzh_k(log);
    let config = presets::kzh::<Bn254>(log, k, true, aegon::VrfProver::insecure_fixed())
        .with_audit_fs(poseidon_audit_fs());
    let mut dict: Aegon<Bn254, Pcs, Sha256Hash> = Aegon::setup(&mut rng, &config).unwrap();
    let ctx = dict.verifier_context();

    // Epochs of new labels and key changes, each audited natively.
    let genesis = dict.current_commitment();
    let mut chain = vec![genesis.clone()];
    let mut audit = AuditState::default();
    let mut audit_ms = Vec::new();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for e in 0..epochs as u32 {
        let batch: Vec<_> = (0..200u32)
            .map(|i| {
                let label = format!("u{}", (e * 150 + i) % 2000);
                (label.into_bytes(), format!("v{e}").into_bytes())
            })
            .collect();
        let next = dict.publish(&batch).unwrap();
        let ms = one.install(|| {
            let t = Instant::now();
            assert!(verify_invariance(&ctx, &mut audit, chain.last().unwrap(), &next).unwrap());
            t.elapsed().as_secs_f64() * 1e3
        });
        audit_ms.push(ms);
        chain.push(next);
    }

    let h = hiding_generator(&ctx.verifier_param).expect("hiding SRS");
    let t = Instant::now();
    let ivc = Arc::new(IvcAuditParams::setup(fs_params_from_epoch(&genesis), h).unwrap());
    let (pk, vk) = ivc.compression_keys().unwrap();
    let setup_s = t.elapsed().as_secs_f64();

    // The folding witnesses, shared by every chain.
    let steps: Arc<Vec<_>> = Arc::new(
        chain[1..]
            .iter()
            .map(|c| (epoch_commitments(c), epoch_sigma_witnesses(c).unwrap()))
            .collect(),
    );
    let genesis_points = epoch_commitments(&genesis);
    let handles: Vec<_> = (0..SHARDS)
        .map(|_| {
            let (ivc, steps, g) = (ivc.clone(), steps.clone(), genesis_points.clone());
            std::thread::spawn(move || {
                let mut prover = IvcAuditProver::new(ivc, &g).unwrap();
                let mut ms = Vec::new();
                for (points, sigma) in steps.iter() {
                    let t = Instant::now();
                    prover.fold_epoch(points, sigma).unwrap();
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
                (prover, ms)
            })
        })
        .collect();
    let mut fold_ms = Vec::new();
    let mut provers = Vec::new();
    for h in handles {
        let (p, ms) = h.join().unwrap();
        // The first step of a chain is Nova's base case; skip it.
        fold_ms.extend_from_slice(&ms[1..]);
        provers.push(p);
    }
    let prover = &provers[0];

    let mut compress_ms = Vec::new();
    let mut snark = None;
    for _ in 0..REPS {
        let t = Instant::now();
        snark = Some(compress(&ivc, &pk, prover.proof().unwrap()).unwrap());
        compress_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let snark = snark.unwrap();

    let z0 = initial_state(&ivc, &genesis_points).unwrap();
    let last = epoch_commitments(chain.last().unwrap());
    let verify_ms: Vec<f64> = (0..REPS)
        .map(|_| {
            one.install(|| {
                let t = Instant::now();
                verify_compressed_ivc_audit(&ivc, &vk, &snark, prover.num_steps(), &z0, &last)
                    .unwrap();
                t.elapsed().as_secs_f64() * 1e3
            })
        })
        .collect();

    println!(
        "2^{log} slots, k={k}, {epochs} epochs, {SHARDS} concurrent chains\n\
         constraints per step: primary {}, secondary {}\n\
         IVC setup + compression keys: {setup_s:.1} s\n\
         fold (median of {}): {:.0} ms\n\
         compress (median of {REPS}): {:.0} ms\n\
         proof: {} B\n\
         verify, one thread (median of {REPS}): {:.0} ms\n\
         native audit per epoch (median of {epochs}): {:.2} ms",
        ivc.constraints_per_step(),
        ivc.secondary_constraints_per_step(),
        fold_ms.len(),
        median(fold_ms),
        median(compress_ms),
        compressed_proof_size_bytes(&snark),
        median(verify_ms),
        median(audit_ms),
    );
}
