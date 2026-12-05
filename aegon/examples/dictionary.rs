// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! One Aegon dictionary on one machine, in private (hiding) mode, across
//! three epochs: lookups, a value history, the per-epoch audit, and a
//! fast-forward (IVC) proof that verifies every epoch at once.
//!
//! ```bash
//! cargo run --release -p aegon --features ivc_audit --example dictionary
//! ```

use std::sync::Arc;
use std::time::Instant;

use aegon::ivc::adapter::{
    epoch_commitments, epoch_sigma_witnesses, fs_params_from_epoch, hiding_generator,
    poseidon_audit_fs,
};
use aegon::ivc::prover::{IvcAuditParams, IvcAuditProver};
use aegon::ivc::verifier::{initial_state, verify_ivc_audit};
use aegon::{
    presets, verify_history, verify_invariance, verify_lookup, Aegon, AuditState, HistoryMode,
    Sha256Hash, VrfProver,
};
use aegon_crypto::pcs::kzhk::KZHK;
use ark_bn254::Bn254;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;

type Pcs = KZHK<Bn254>;

fn main() {
    // 2^12 slots, KZH-k with k = 3, hiding. Labels are placed by the slot
    // VRF (here the published test key). The Poseidon audit transcript is
    // what lets the IVC circuit recompute the audit's challenges.
    let config = presets::kzh::<Bn254>(12, 3, true, VrfProver::insecure_fixed())
        .with_audit_fs(poseidon_audit_fs());
    let mut rng = ChaCha20Rng::from_entropy();
    let mut server: Aegon<Bn254, Pcs, Sha256Hash> = Aegon::setup(&mut rng, &config).expect("setup");
    let ctx = server.verifier_context();
    println!("dictionary: 2^{} slots", ctx.log_capacity);

    // Three epochs: two batches of registrations, then a key update.
    let alice = b"alice".to_vec();
    let bob = b"bob".to_vec();
    let epochs = [
        vec![(alice.clone(), b"alice-key-1".to_vec())],
        vec![(bob.clone(), b"bob-key-1".to_vec())],
        vec![(alice.clone(), b"alice-key-2".to_vec())],
    ];
    let mut chain = vec![server.current_commitment()];
    let mut auditor = AuditState::default();
    for batch in &epochs {
        let next = server.publish(batch).expect("publish");
        // The per-epoch auditor: two group equations and a Schnorr proof.
        assert!(verify_invariance(&ctx, &mut auditor, chain.last().unwrap(), &next).unwrap());
        chain.push(next);
    }
    let now = chain.last().unwrap();
    println!(
        "published epochs 1..={}; each passed the per-epoch audit",
        now.epoch
    );

    // Lookups prove the current value against the current commitment.
    for (label, value) in [(&alice, &b"alice-key-2"[..]), (&bob, &b"bob-key-1"[..])] {
        let proof = server.lookup(label).expect("lookup");
        let ok = verify_lookup::<Bn254, Pcs, Sha256Hash>(&ctx, now, label, &value.to_vec(), &proof)
            .expect("verify");
        println!(
            "lookup {}: {} ({} probes)",
            String::from_utf8_lossy(label),
            if ok { "verified" } else { "REJECTED" },
            proof.num_probes()
        );
    }

    // History: alice's value changes, proven from openings the server
    // stored when each was published.
    let proof = server
        .history(&alice, 5, HistoryMode::Full)
        .expect("history");
    let commitments: Vec<_> = proof
        .epochs(now.epoch)
        .into_iter()
        .map(|e| chain[e as usize].clone())
        .collect();
    let changes = verify_history::<Bn254, Pcs, Sha256Hash>(
        &ctx,
        &commitments,
        &alice,
        5,
        HistoryMode::Full,
        &proof,
    )
    .expect("verify history");
    for (epoch, value) in changes {
        println!(
            "alice's value from epoch {epoch}: {}",
            String::from_utf8_lossy(&value.expect("full mode shows every value"))
        );
    }

    // Fast-forward: fold every epoch into one Nova proof. A client
    // that was offline throughout verifies it once, from the public genesis.
    let t = Instant::now();
    let h = hiding_generator(&ctx.verifier_param).expect("hiding SRS");
    let ivc = Arc::new(IvcAuditParams::setup(fs_params_from_epoch(&chain[0]), h).unwrap());
    let mut prover = IvcAuditProver::new(ivc.clone(), &epoch_commitments(&chain[0])).unwrap();
    for next in &chain[1..] {
        prover
            .fold_epoch(
                &epoch_commitments(next),
                &epoch_sigma_witnesses(next).unwrap(),
            )
            .unwrap();
    }
    let z0 = initial_state(&ivc, &epoch_commitments(&chain[0])).unwrap();
    let verified = verify_ivc_audit(
        &ivc,
        prover.proof().unwrap(),
        prover.num_steps(),
        &z0,
        &epoch_commitments(now),
    )
    .expect("fast-forward");
    println!(
        "fast-forward: epochs 0..={} verified with one proof ({:.1?} including setup)",
        verified.epochs,
        t.elapsed()
    );
}
