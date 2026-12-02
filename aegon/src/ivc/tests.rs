// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! End-to-end IVC audit tests: fold a real chain of epochs, then
//! verify it as an auditor would.

use ark_bn254::Fr as ArkFr;
use std::sync::Arc;

use super::circuit::SigmaWitness;
use super::fs_poseidon::{poseidon_state_digest, EpochPoints};
use super::prover::{IvcAuditParams, IvcAuditProver};
use super::synthetic::{genesis, honest_chain, params, rand_point, rng, test_h};
use super::verifier::{initial_state, verify_ivc_audit};

/// Build parameters for a circuit `n` commitment tuples wide. Aegon
/// folds one dictionary per IVC (`n = 1`); a few tests use a wider
/// circuit to check the shape checks.
fn small_setup(width: usize) -> Arc<IvcAuditParams> {
    Arc::new(IvcAuditParams::setup(params(width), test_h()).expect("IVC parameter setup"))
}

/// Fold three honest epochs and verify the single resulting proof.
///
/// This is the property the whole change exists for: the auditor does
/// `verify` **once**, not once per epoch, and its cost does not grow
/// with the length of the chain.
#[test]
fn folds_and_verifies_a_three_epoch_chain() {
    let mut r = rng(0xE2E_1);
    let p = params(1);
    let ivc = small_setup(p.width);
    let (epochs, sigmas) = honest_chain(p, test_h(), 3, &mut r);

    let mut prover = IvcAuditProver::new(ivc.clone(), &epochs[0]).expect("prover init");
    for (next, sigma) in epochs[1..].iter().zip(&sigmas) {
        prover.fold_epoch(next, sigma).expect("fold epoch");
    }

    assert_eq!(prover.num_steps(), 3);
    let proof = prover.proof().expect("a proof exists after folding");
    let verified = verify_ivc_audit(
        &ivc,
        proof,
        prover.num_steps(),
        prover.z0(),
        epochs.last().expect("non-empty"),
    )
    .expect("audit verifies");
    assert_eq!(verified.epochs, 3);
}

/// A verifier that reconstructs `z0` independently — from nothing but
/// the public genesis commitments — must accept the same proof. The
/// auditor must not have to trust the prover's `z0`.
#[test]
fn verifier_reconstructs_initial_state_independently() {
    let mut r = rng(0xE2E_2);
    let p = params(1);
    let ivc = small_setup(p.width);
    let (epochs, sigmas) = honest_chain(p, test_h(), 2, &mut r);

    let mut prover = IvcAuditProver::new(ivc.clone(), &epochs[0]).expect("prover init");
    for (next, sigma) in epochs[1..].iter().zip(&sigmas) {
        prover.fold_epoch(next, sigma).expect("fold epoch");
    }

    let z0 = initial_state(&ivc, &genesis(p.width)).expect("independent z0");
    assert_eq!(z0, prover.z0());
    verify_ivc_audit(
        &ivc,
        prover.proof().expect("proof"),
        2,
        &z0,
        epochs.last().expect("non-empty"),
    )
    .expect("audit verifies against independently derived z0");
}

/// The proof must be bound to the epoch it describes. Verifying
/// against a *different* epoch's commitments has to fail, otherwise
/// a server could serve a stale proof alongside fresh commitments.
#[test]
fn rejects_mismatched_epoch_commitments() {
    let mut r = rng(0xE2E_3);
    let p = params(1);
    let ivc = small_setup(p.width);
    let (epochs, sigmas) = honest_chain(p, test_h(), 3, &mut r);

    let mut prover = IvcAuditProver::new(ivc.clone(), &epochs[0]).expect("prover init");
    for (next, sigma) in epochs[1..].iter().zip(&sigmas) {
        prover.fold_epoch(next, sigma).expect("fold epoch");
    }
    let proof = prover.proof().expect("proof");

    // An earlier epoch in the same chain.
    assert!(
        verify_ivc_audit(&ivc, proof, 3, prover.z0(), &epochs[2]).is_err(),
        "proof must not verify against the wrong epoch's commitments"
    );

    // A single perturbed commitment in the correct epoch.
    let mut tweaked = epochs.last().expect("non-empty").clone();
    tweaked[0].value = rand_point(&mut r);
    assert!(
        verify_ivc_audit(&ivc, proof, 3, prover.z0(), &tweaked).is_err(),
        "proof must not verify against tampered commitments"
    );
}

/// Claiming a different number of steps than were folded must fail.
#[test]
fn rejects_wrong_step_count() {
    let mut r = rng(0xE2E_4);
    let p = params(1);
    let ivc = small_setup(p.width);
    let (epochs, sigmas) = honest_chain(p, test_h(), 2, &mut r);

    let mut prover = IvcAuditProver::new(ivc.clone(), &epochs[0]).expect("prover init");
    for (next, sigma) in epochs[1..].iter().zip(&sigmas) {
        prover.fold_epoch(next, sigma).expect("fold epoch");
    }
    let proof = prover.proof().expect("proof");
    let last = epochs.last().expect("non-empty");

    for claimed in [1usize, 3, 4] {
        assert!(
            verify_ivc_audit(&ivc, proof, claimed, prover.z0(), last).is_err(),
            "verification accepted a claim of {claimed} steps for a 2-step proof"
        );
    }
    assert!(verify_ivc_audit(&ivc, proof, 2, prover.z0(), last).is_ok());
}

/// A dishonest transition must not yield a verifying proof.
///
/// Note *where* the check lands. Nova's `prove_step` is a folding
/// operation, not a checker: it will happily absorb an unsatisfying
/// witness into the running relaxed instance. Unsatisfiability
/// surfaces at `verify`, which runs `is_sat_relaxed` over the folded
/// instance. So a malicious server can *produce* bytes; what it
/// cannot do is produce bytes that an auditor accepts. The chain is
/// also poisoned permanently — every later epoch folded on top
/// inherits the bad instance — so one dishonest epoch invalidates the
/// whole recursive proof rather than just its own step.
#[test]
fn dishonest_transition_does_not_yield_a_verifying_proof() {
    let mut r = rng(0xE2E_5);
    let p = params(1);
    let ivc = small_setup(p.width);
    let (epochs, sigmas) = honest_chain(p, test_h(), 2, &mut r);

    let mut prover = IvcAuditProver::new(ivc.clone(), &epochs[0]).expect("prover init");
    prover.fold_epoch(&epochs[1], &sigmas[0]).expect("epoch 1");

    // Corrupt epoch 2: rand_value no longer satisfies the chain
    // relation, so its Schnorr proof no longer certifies the residue.
    let mut bad = epochs[2].clone();
    bad[0].rand_value = rand_point(&mut r);
    let _ = prover.fold_epoch(&bad, &sigmas[1]);

    if let Some(proof) = prover.proof() {
        assert!(
            verify_ivc_audit(&ivc, proof, prover.num_steps(), prover.z0(), &bad).is_err(),
            "a chain containing a dishonest transition must not verify"
        );
    }
}

/// Once a bad epoch is folded in, even rewinding to claim only the
/// honest prefix must not verify: the running instance is already
/// contaminated.
#[test]
fn poisoned_chain_cannot_be_rewound_to_a_valid_prefix() {
    let mut r = rng(0xE2E_8);
    let p = params(1);
    let ivc = small_setup(p.width);
    let (epochs, sigmas) = honest_chain(p, test_h(), 2, &mut r);

    let mut prover = IvcAuditProver::new(ivc.clone(), &epochs[0]).expect("prover init");
    prover.fold_epoch(&epochs[1], &sigmas[0]).expect("epoch 1");
    let mut bad = epochs[2].clone();
    bad[0].rand_index = rand_point(&mut r);
    let _ = prover.fold_epoch(&bad, &sigmas[1]);

    if let Some(proof) = prover.proof() {
        // Claiming the honest 1-epoch prefix must also fail.
        assert!(verify_ivc_audit(&ivc, proof, 1, prover.z0(), &epochs[1]).is_err());
    }
}

/// Width mismatches between the parameters and the supplied
/// commitments must be caught rather than producing a nonsense
/// digest.
#[test]
fn rejects_width_mismatch() {
    let ivc = small_setup(2);
    let wrong: Vec<EpochPoints> = genesis(3);
    assert!(initial_state(&ivc, &wrong).is_err());

    let mut prover = IvcAuditProver::new(ivc.clone(), &genesis(2)).expect("prover init");
    let bad_sigma = vec![SigmaWitness::default(); 3];
    assert!(prover.fold_epoch(&genesis(3), &bad_sigma).is_err());
}

/// Sanity: the folded state digest is exactly the native digest of
/// the epoch, which is what makes the verifier's binding check
/// meaningful.
#[test]
fn state_digest_matches_native_after_folding() {
    let mut r = rng(0xE2E_7);
    let p = params(1);
    let ivc = small_setup(p.width);
    let (epochs, sigmas) = honest_chain(p, test_h(), 1, &mut r);

    let mut prover = IvcAuditProver::new(ivc.clone(), &epochs[0]).expect("prover init");
    prover.fold_epoch(&epochs[1], &sigmas[0]).expect("fold");

    let z = prover
        .proof()
        .expect("proof")
        .verify(ivc.public_params(), 1, prover.z0())
        .expect("verify");
    assert_eq!(z[0], super::bridge::CircuitField::from(1u64));
    assert_eq!(z[3], poseidon_state_digest(ivc.ro_consts(), p, &epochs[1]));
    let _ = ArkFr::from(0u64);
}

/// The compressed proof — what a deployment actually publishes —
/// verifies the same statement, and stays bound to the same epoch.
#[test]
fn compressed_proof_verifies_and_stays_bound() {
    use super::prover::{compress, compressed_proof_size_bytes};
    use super::verifier::verify_compressed_ivc_audit;

    let mut r = rng(0xC0FFEE);
    let p = params(1);
    let ivc = small_setup(p.width);
    let (epochs, sigmas) = honest_chain(p, test_h(), 2, &mut r);

    let mut prover = IvcAuditProver::new(ivc.clone(), &epochs[0]).expect("prover init");
    for (next, sigma) in epochs[1..].iter().zip(&sigmas) {
        prover.fold_epoch(next, sigma).expect("fold epoch");
    }

    let (pk, vk) = ivc.compression_keys().expect("compression keys");
    let compressed = compress(&ivc, &pk, prover.proof().expect("proof")).expect("compress");
    let last = epochs.last().expect("non-empty");

    let verified = verify_compressed_ivc_audit(&ivc, &vk, &compressed, 2, prover.z0(), last)
        .expect("compressed audit verifies");
    assert_eq!(verified.epochs, 2);

    // Still bound to its epoch.
    assert!(
        verify_compressed_ivc_audit(&ivc, &vk, &compressed, 2, prover.z0(), &epochs[1]).is_err(),
        "compressed proof must be bound to the epoch it describes"
    );
    // And to its step count.
    assert!(
        verify_compressed_ivc_audit(&ivc, &vk, &compressed, 1, prover.z0(), last).is_err(),
        "compressed proof must be bound to its step count"
    );

    // Compression must actually be a compression.
    let recursive = super::prover::proof_size_bytes(prover.proof().expect("proof"));
    let published = compressed_proof_size_bytes(&compressed);
    assert!(
        published * 20 < recursive,
        "compressed proof ({published} B) is not meaningfully smaller than the \
         folding state ({recursive} B)"
    );
}
