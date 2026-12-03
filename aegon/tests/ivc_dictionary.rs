// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! One IVC over a real Aegon dictionary: publish a few epochs with the
//! Poseidon audit transcript and a hiding SRS, check each with the
//! per-epoch auditor, fold them, and verify the single recursive proof.

use std::sync::Arc;

use aegon::ivc::adapter::{
    epoch_commitments, epoch_sigma_witnesses, fs_params_from_epoch, hiding_generator,
    poseidon_audit_fs,
};
use aegon::ivc::prover::{IvcAuditParams, IvcAuditProver};
use aegon::ivc::verifier::{initial_state, verify_ivc_audit};
use aegon::{presets, verify_invariance, Aegon, AuditState, Sha256Hash};
use aegon_crypto::pcs::kzhk::KZHK;
use ark_bn254::Bn254;
use ark_std::rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

type Pcs = KZHK<Bn254>;

#[test]
fn one_ivc_folds_a_real_dictionary_chain() {
    let mut rng = ChaCha20Rng::seed_from_u64(7);
    let config = presets::kzh::<Bn254>(8, 2, true, aegon::VrfProver::insecure_fixed())
        .with_audit_fs(poseidon_audit_fs());
    let mut aegon: Aegon<Bn254, Pcs, Sha256Hash> = Aegon::setup(&mut rng, &config).unwrap();
    let ctx = aegon.verifier_context();

    let genesis = aegon.current_commitment();
    let batches: Vec<Vec<(Vec<u8>, Vec<u8>)>> = vec![
        (0..10u32)
            .map(|i| (format!("u{i}").into_bytes(), b"v0".to_vec()))
            .collect(),
        (10..14u32)
            .map(|i| (format!("u{i}").into_bytes(), b"v0".to_vec()))
            .collect(),
        (0..3u32)
            .map(|i| (format!("u{i}").into_bytes(), b"v1".to_vec()))
            .collect(),
    ];
    let mut chain = vec![genesis.clone()];
    let mut audit = AuditState::default();
    for batch in &batches {
        let next = aegon.publish(batch).unwrap();
        assert!(verify_invariance(&ctx, &mut audit, chain.last().unwrap(), &next).unwrap());
        chain.push(next);
    }

    let h = hiding_generator(&ctx.verifier_param).expect("hiding SRS");
    let ivc = Arc::new(IvcAuditParams::setup(fs_params_from_epoch(&genesis), h).unwrap());
    let mut prover = IvcAuditProver::new(ivc.clone(), &epoch_commitments(&genesis)).unwrap();
    for next in &chain[1..] {
        prover
            .fold_epoch(
                &epoch_commitments(next),
                &epoch_sigma_witnesses(next).unwrap(),
            )
            .unwrap();
    }

    // The auditor rebuilds z0 from the public genesis commitment.
    let z0 = initial_state(&ivc, &epoch_commitments(&genesis)).unwrap();
    let last = chain.last().unwrap();
    let verified = verify_ivc_audit(
        &ivc,
        prover.proof().unwrap(),
        prover.num_steps(),
        &z0,
        &epoch_commitments(last),
    )
    .unwrap();
    assert_eq!(verified.epochs, last.epoch);

    // Bound to the epoch it describes.
    assert!(verify_ivc_audit(
        &ivc,
        prover.proof().unwrap(),
        prover.num_steps(),
        &z0,
        &epoch_commitments(&chain[1]),
    )
    .is_err());
}
