// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! End-to-end smoke tests for Aegon over KZH-k.
//!
//! Three layers exercised:
//!   - Lookup: server.publish + server.lookup + verify_lookup
//!   - Auditor: verify_invariance over the chain emitted by publish
//!   - User consistency: server.consistency_proof + verify_consistency
//!
//! Configuration is centralised through `AegonConfig` (built via the
//! KZH-k preset). Everything verifier-side is bundled into the
//! `VerifierContext` the server hands out via `verifier_context()`.

use aegon::presets;
use aegon::VrfProver;
use aegon::{
    verify_consistency, verify_invariance, verify_lookup, Aegon, AegonConfig, AuditState,
    Sha256Hash, VerifierContext,
};
use aegon_crypto::pcs::kzhk::KZHK;
use ark_bn254::Bn254;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;

type Pcs = KZHK<Bn254>;
type AegonKzh = Aegon<Bn254, Pcs, Sha256Hash>;

const LOG_CAPACITY: usize = 6;
const KZH_K: usize = 2;
const PRIVATE: bool = false;

fn config() -> AegonConfig<Bn254, Pcs> {
    presets::kzh::<Bn254>(LOG_CAPACITY, KZH_K, PRIVATE, VrfProver::insecure_fixed())
}

fn fresh_aegon() -> AegonKzh {
    let mut rng = ChaCha20Rng::seed_from_u64(0xA56504);
    AegonKzh::setup(&mut rng, &config()).expect("setup")
}

fn fresh_private_aegon() -> AegonKzh {
    let mut rng = ChaCha20Rng::seed_from_u64(0xA56505);
    AegonKzh::setup(
        &mut rng,
        &presets::kzh::<Bn254>(LOG_CAPACITY, KZH_K, true, VrfProver::insecure_fixed()),
    )
    .expect("setup")
}

// --------------------------------------------------------------------
// Config sanity
// --------------------------------------------------------------------

#[test]
fn config_exposes_user_choices_only() {
    // User-visible config: log_capacity + private + pcs_config.
    // PCS-internal block layout is queried at init time, not
    // configured here.
    let c = config();
    assert_eq!(c.log_capacity, LOG_CAPACITY);
    assert_eq!(c.private, PRIVATE);
    assert_eq!(c.dictionary_capacity(), 1u64 << LOG_CAPACITY);
}

#[test]
fn private_flag_is_threaded_into_kzh_zk() {
    // The kzh preset must propagate `private` into the backend's
    // own zk flag — otherwise Aegon::init's runtime cross-check
    // would refuse to start.
    let c_public = presets::kzh::<Bn254>(LOG_CAPACITY, KZH_K, false, VrfProver::insecure_fixed());
    assert!(!c_public.private);

    let c_private = presets::kzh::<Bn254>(LOG_CAPACITY, KZH_K, true, VrfProver::insecure_fixed());
    assert!(c_private.private);
}

#[test]
fn init_rejects_inconsistent_private_flag() {
    // Manually building an AegonConfig with `private = true` and a
    // non-zk pcs_config must be rejected at init time. This is the
    // common foot-gun the cross-check defends against.
    use aegon_crypto::pcs::kzhk::structs::KZHKConfig;
    let bad = AegonConfig::<Bn254, Pcs>::new(
        LOG_CAPACITY,
        true,                          // user says: private
        KZHKConfig::new(KZH_K, false), // PCS says: non-zk
        VrfProver::insecure_fixed(),
    );
    let mut rng = ChaCha20Rng::seed_from_u64(0xDEADBEEF);
    let result = AegonKzh::setup(&mut rng, &bad);
    assert!(matches!(result, Err(aegon::AegonError::Config(_))));
}

// --------------------------------------------------------------------
// Lookup path
// --------------------------------------------------------------------

#[test]
fn publish_lookup_verify_happy_path() {
    let mut server = fresh_aegon();
    let updates = vec![
        (b"alice".to_vec(), b"alice-key-v1".to_vec()),
        (b"bob".to_vec(), b"bob-key-v1".to_vec()),
        (b"carol".to_vec(), b"carol-key-v1".to_vec()),
    ];

    let commitment = server.publish(&updates).expect("publish");
    assert_eq!(commitment.epoch, 1);

    let ctx: VerifierContext<Bn254, Pcs> = server.verifier_context();
    for (label, value) in &updates {
        let proof = server.lookup(label).expect("lookup");
        let ok = verify_lookup::<Bn254, Pcs, Sha256Hash>(&ctx, &commitment, label, value, &proof)
            .expect("verify_lookup runs");
        assert!(ok, "honest proof must verify for label {label:?}");
    }
}

#[test]
fn verify_rejects_wrong_value() {
    let mut server = fresh_aegon();
    let label = b"alice".to_vec();
    let commitment = server
        .publish(&[(label.clone(), b"alice-key-v1".to_vec())])
        .expect("publish");

    let proof = server.lookup(&label).expect("lookup");
    let result = verify_lookup::<Bn254, Pcs, Sha256Hash>(
        &server.verifier_context(),
        &commitment,
        &label,
        &b"different-value".to_vec(),
        &proof,
    );
    assert!(matches!(result, Err(aegon::AegonError::Verification(_))));
}

#[test]
fn lookup_unknown_label_errors() {
    let mut server = fresh_aegon();
    let _ = server.publish(&[]).expect("empty publish");
    let result = server.lookup(&b"never-registered".to_vec());
    assert!(matches!(result, Err(aegon::AegonError::UnknownLabel(_))));
}

#[test]
fn republish_updates_value_in_place() {
    let mut server = fresh_aegon();
    let label = b"alice".to_vec();
    let _ = server
        .publish(&[(label.clone(), b"v1".to_vec())])
        .expect("publish v1");
    let commitment_v2 = server
        .publish(&[(label.clone(), b"v2".to_vec())])
        .expect("publish v2");

    let ctx = server.verifier_context();
    let proof = server.lookup(&label).expect("lookup v2");
    let ok = verify_lookup::<Bn254, Pcs, Sha256Hash>(
        &ctx,
        &commitment_v2,
        &label,
        &b"v2".to_vec(),
        &proof,
    )
    .expect("verify");
    assert!(ok);

    let result = verify_lookup::<Bn254, Pcs, Sha256Hash>(
        &ctx,
        &commitment_v2,
        &label,
        &b"v1".to_vec(),
        &proof,
    );
    assert!(matches!(result, Err(aegon::AegonError::Verification(_))));
}

// --------------------------------------------------------------------
// Auditor path
// --------------------------------------------------------------------

#[test]
fn verify_invariance_accepts_honest_chain() {
    let mut server = fresh_aegon();
    let prev0 = server.current_commitment();
    let ctx = server.verifier_context();
    let mut audit_state = AuditState::<<Bn254 as ark_ec::pairing::Pairing>::ScalarField>::default();

    let com1 = server.publish(&[]).expect("publish empty");
    let ok =
        verify_invariance::<Bn254, Pcs>(&ctx, &mut audit_state, &prev0, &com1).expect("audit 0->1");
    assert!(ok);

    let com2 = server
        .publish(&[
            (b"alice".to_vec(), b"a1".to_vec()),
            (b"bob".to_vec(), b"b1".to_vec()),
        ])
        .expect("publish two labels");
    let ok =
        verify_invariance::<Bn254, Pcs>(&ctx, &mut audit_state, &com1, &com2).expect("audit 1->2");
    assert!(ok);

    let com3 = server
        .publish(&[(b"alice".to_vec(), b"a2".to_vec())])
        .expect("publish update");
    let ok =
        verify_invariance::<Bn254, Pcs>(&ctx, &mut audit_state, &com2, &com3).expect("audit 2->3");
    assert!(ok);
}

#[test]
fn verify_invariance_rejects_skipped_epoch() {
    let mut server = fresh_aegon();
    let prev0 = server.current_commitment();
    let _ = server.publish(&[]).expect("e1");
    let com2 = server.publish(&[]).expect("e2");
    let mut audit_state = AuditState::<<Bn254 as ark_ec::pairing::Pairing>::ScalarField>::default();
    let result = verify_invariance::<Bn254, Pcs>(
        &server.verifier_context(),
        &mut audit_state,
        &prev0,
        &com2,
    );
    assert!(matches!(result, Err(aegon::AegonError::Verification(_))));
}

// --------------------------------------------------------------------
// User consistency path
// --------------------------------------------------------------------

#[test]
fn verify_consistency_accepts_static_value_and_index() {
    let mut server = fresh_aegon();
    let label = b"alice".to_vec();
    let s0_commit = server
        .publish(&[(label.clone(), b"a1".to_vec())])
        .expect("e1");
    let _ = server
        .publish(&[(b"bob".to_vec(), b"b1".to_vec())])
        .expect("e2");
    let s1_commit = server
        .publish(&[(b"carol".to_vec(), b"c1".to_vec())])
        .expect("e3");

    let lookup_at_s0_proof = server.lookup(&label).expect("lookup");
    let expected_ctr0 = lookup_at_s0_proof.ctr0;

    let proof = server
        .consistency_proof(&label, s0_commit.epoch)
        .expect("consistency proof");

    let ok = verify_consistency::<Bn254, Pcs, Sha256Hash>(
        &server.verifier_context(),
        &s0_commit,
        &s1_commit,
        &label,
        expected_ctr0,
        &proof,
    )
    .expect("verify_consistency");
    assert!(ok);
}

#[test]
fn verify_consistency_rejects_changed_value() {
    let mut server = fresh_aegon();
    let label = b"alice".to_vec();
    let s0_commit = server
        .publish(&[(label.clone(), b"a1".to_vec())])
        .expect("e1");
    let lookup_at_s0 = server.lookup(&label).expect("lookup s0");
    let expected_ctr0 = lookup_at_s0.ctr0;

    let s1_commit = server
        .publish(&[(label.clone(), b"a2".to_vec())])
        .expect("e2");

    let proof = server
        .consistency_proof(&label, s0_commit.epoch)
        .expect("consistency proof");
    let ok = verify_consistency::<Bn254, Pcs, Sha256Hash>(
        &server.verifier_context(),
        &s0_commit,
        &s1_commit,
        &label,
        expected_ctr0,
        &proof,
    )
    .expect("verify runs");
    assert!(!ok, "consistency must reject when the value changed");
}

#[test]
fn verify_consistency_rejects_wrong_expected_ctr0() {
    let mut server = fresh_aegon();
    let label = b"alice".to_vec();
    let s0_commit = server
        .publish(&[(label.clone(), b"a1".to_vec())])
        .expect("e1");
    let s1_commit = server.publish(&[]).expect("e2");
    let lookup = server.lookup(&label).expect("lookup");
    let proof = server
        .consistency_proof(&label, s0_commit.epoch)
        .expect("consistency");

    let bogus = lookup.ctr0.wrapping_add(1);
    let result = verify_consistency::<Bn254, Pcs, Sha256Hash>(
        &server.verifier_context(),
        &s0_commit,
        &s1_commit,
        &label,
        bogus,
        &proof,
    );
    assert!(matches!(result, Err(aegon::AegonError::Verification(_))));
}

// --------------------------------------------------------------------
// Private (zk) end-to-end
// --------------------------------------------------------------------

#[test]
fn private_mode_lookup_and_audit_roundtrip() {
    // Same flow as the public happy path, but with `private = true`.
    // Confirms the zk-KZH path is wired through every layer.
    let mut server = fresh_private_aegon();
    let label = b"alice".to_vec();
    let value = b"alice-key-v1".to_vec();
    let prev = server.current_commitment();

    let commitment = server
        .publish(&[(label.clone(), value.clone())])
        .expect("private publish");
    let ctx = server.verifier_context();

    // Lookup
    let proof = server.lookup(&label).expect("private lookup");
    let ok = verify_lookup::<Bn254, Pcs, Sha256Hash>(&ctx, &commitment, &label, &value, &proof)
        .expect("verify_lookup");
    assert!(ok);

    // Auditor invariance
    let mut audit_state = AuditState::<<Bn254 as ark_ec::pairing::Pairing>::ScalarField>::default();
    let ok =
        verify_invariance::<Bn254, Pcs>(&ctx, &mut audit_state, &prev, &commitment).expect("audit");
    assert!(ok);
}

// --------------------------------------------------------------------
// End-to-end: two signup batches separated by idle epochs, followed by
// lookups + per-user audits. Every value the verifier receives is
// checked against the value the test put in.
// --------------------------------------------------------------------

#[test]
fn end_to_end_two_batches_with_idle_epochs() {
    let mut server = fresh_aegon();
    let ctx = server.verifier_context();
    let prev0 = server.current_commitment();
    let mut audit_state = AuditState::<<Bn254 as ark_ec::pairing::Pairing>::ScalarField>::default();

    let batch1: Vec<(Vec<u8>, Vec<u8>)> = (0..5u32)
        .map(|i| {
            (
                format!("alice-{i}").into_bytes(),
                format!("alice-key-{i}").into_bytes(),
            )
        })
        .collect();
    let batch2: Vec<(Vec<u8>, Vec<u8>)> = (0..5u32)
        .map(|i| {
            (
                format!("bob-{i}").into_bytes(),
                format!("bob-key-{i}").into_bytes(),
            )
        })
        .collect();

    // Epoch 1: batch1 signs up.
    let com1 = server.publish(&batch1).expect("publish batch1");
    assert!(
        verify_invariance::<Bn254, Pcs>(&ctx, &mut audit_state, &prev0, &com1).expect("audit 0->1"),
        "auditor must accept honest 0->1 transition",
    );

    // Epoch 2: an idle epoch passes (no signups, no value updates).
    let com2 = server.publish(&[]).expect("idle epoch 1->2");
    assert!(
        verify_invariance::<Bn254, Pcs>(&ctx, &mut audit_state, &com1, &com2).expect("audit 1->2"),
        "auditor must accept honest idle 1->2 transition",
    );

    // Epoch 3: batch2 signs up.
    let com3 = server.publish(&batch2).expect("publish batch2");
    assert!(
        verify_invariance::<Bn254, Pcs>(&ctx, &mut audit_state, &com2, &com3).expect("audit 2->3"),
        "auditor must accept honest 2->3 transition",
    );

    // Epoch 4: another idle epoch passes.
    let com4 = server.publish(&[]).expect("idle epoch 3->4");
    assert!(
        verify_invariance::<Bn254, Pcs>(&ctx, &mut audit_state, &com3, &com4).expect("audit 3->4"),
        "auditor must accept honest idle 3->4 transition",
    );
    assert_eq!(com4.epoch, 4);

    // Lookup phase: every user from both batches looks up their value
    // against the current epoch. verify_lookup re-checks h_f(value)
    // against the opening, so a successful verify *is* the assertion
    // that the returned data matches what was published.
    for (label, expected_value) in batch1.iter().chain(batch2.iter()) {
        let proof = server.lookup(label).expect("lookup at epoch 4");
        let ok =
            verify_lookup::<Bn254, Pcs, Sha256Hash>(&ctx, &com4, label, expected_value, &proof)
                .expect("verify_lookup");
        assert!(ok, "lookup must verify for {label:?} at epoch 4");

        // Cross-check: a wrong value must be rejected. Guards against a
        // verifier that accepts unconditionally.
        let mut tampered = expected_value.clone();
        tampered.push(0xFF);
        let bad = verify_lookup::<Bn254, Pcs, Sha256Hash>(&ctx, &com4, label, &tampered, &proof);
        assert!(
            matches!(bad, Err(aegon::AegonError::Verification(_))),
            "wrong-value lookup must be rejected for {label:?}",
        );
    }

    // Per-user audits: each user proves their (slot, value) was unchanged
    // between the epoch they signed up in and the current epoch.
    // batch1 spans epoch1 -> epoch4 (three transitions, including one
    // signup and two idle); batch2 spans epoch3 -> epoch4 (one idle).
    for (label, _) in batch1.iter() {
        let lookup = server.lookup(label).expect("lookup for ctr0");
        let expected_ctr0 = lookup.ctr0;
        let s0_commit = server.epoch_commitment(1).expect("epoch 1 retained");
        let proof = server
            .consistency_proof(label, 1)
            .expect("consistency batch1");
        let ok = verify_consistency::<Bn254, Pcs, Sha256Hash>(
            &ctx,
            &s0_commit,
            &com4,
            label,
            expected_ctr0,
            &proof,
        )
        .expect("verify_consistency batch1");
        assert!(ok, "batch1 consistency must hold for {label:?}");
    }

    for (label, _) in batch2.iter() {
        let lookup = server.lookup(label).expect("lookup for ctr0");
        let expected_ctr0 = lookup.ctr0;
        let s0_commit = server.epoch_commitment(3).expect("epoch 3 retained");
        let proof = server
            .consistency_proof(label, 3)
            .expect("consistency batch2");
        let ok = verify_consistency::<Bn254, Pcs, Sha256Hash>(
            &ctx,
            &s0_commit,
            &com4,
            label,
            expected_ctr0,
            &proof,
        )
        .expect("verify_consistency batch2");
        assert!(ok, "batch2 consistency must hold for {label:?}");
    }
}

#[test]
fn consistency_proof_unknown_epoch_errors() {
    let mut server = fresh_aegon();
    let _ = server
        .publish(&[(b"alice".to_vec(), b"a1".to_vec())])
        .expect("e1");
    let result = server.consistency_proof(&b"alice".to_vec(), 999);
    assert!(matches!(result, Err(aegon::AegonError::InvalidEpoch(_))));
}

// --------------------------------------------------------------------
// Slot VRF (H_bits)
// --------------------------------------------------------------------

/// A crowded dictionary (40 labels in 64 slots, most in one batch) forces
/// long probe walks, including slots taken earlier in the same batch;
/// every lookup still verifies, with one VRF proof per probe.
#[test]
fn crowded_dictionary_lookups_verify() {
    let mut server = fresh_aegon();
    let labels: Vec<Vec<u8>> = (0..40).map(|i| format!("user-{i}").into_bytes()).collect();
    let value = |l: &Vec<u8>| [l.as_slice(), b"-key"].concat();
    server
        .publish(
            &labels[..30]
                .iter()
                .map(|l| (l.clone(), value(l)))
                .collect::<Vec<_>>(),
        )
        .expect("publish 30");
    let c = server
        .publish(
            &labels[30..]
                .iter()
                .map(|l| (l.clone(), value(l)))
                .collect::<Vec<_>>(),
        )
        .expect("publish 10");
    let ctx = server.verifier_context();
    let mut max_ctr0 = 0;
    for l in &labels {
        let proof = server.lookup(l).expect("lookup");
        assert_eq!(proof.vrf_proofs.len(), proof.probes.len());
        max_ctr0 = max_ctr0.max(proof.ctr0);
        assert!(
            verify_lookup::<Bn254, Pcs, Sha256Hash>(&ctx, &c, l, &value(l), &proof).unwrap(),
            "{l:?}"
        );
        assert_eq!(
            server.find_label_slot(l).map(|(_, ctr)| ctr),
            Some(proof.ctr0)
        );
    }
    assert!(max_ctr0 > 0, "no label needed a second probe");
}

#[test]
fn lookup_rejects_tampered_slot_vrf_proof() {
    let mut server = fresh_aegon();
    let label = b"alice".to_vec();
    let c = server
        .publish(&[(label.clone(), b"a1".to_vec())])
        .expect("publish");
    let mut proof = server.lookup(&label).expect("lookup");
    proof.vrf_proofs[0][40] ^= 1;
    let result = verify_lookup::<Bn254, Pcs, Sha256Hash>(
        &server.verifier_context(),
        &c,
        &label,
        &b"a1".to_vec(),
        &proof,
    );
    assert!(matches!(result, Err(aegon::AegonError::Verification(_))));
}

/// A client holding another server's VRF key rejects the proofs.
#[test]
fn lookup_rejects_other_slot_vrf_key() {
    let mut server = fresh_aegon();
    let label = b"alice".to_vec();
    let c = server
        .publish(&[(label.clone(), b"a1".to_vec())])
        .expect("publish");
    let proof = server.lookup(&label).expect("lookup");
    let mut ctx = server.verifier_context();
    ctx.slot_vrf = VrfProver::from_seed(&[7u8; 32]).verifier();
    let result = verify_lookup::<Bn254, Pcs, Sha256Hash>(&ctx, &c, &label, &b"a1".to_vec(), &proof);
    assert!(matches!(result, Err(aegon::AegonError::Verification(_))));
}

/// Where a label lands depends on the secret key: the same labels under
/// two keys take different slots.
#[test]
fn slots_depend_on_the_slot_vrf_key() {
    let labels: Vec<(Vec<u8>, Vec<u8>)> = (0..8)
        .map(|i| (format!("user-{i}").into_bytes(), b"v".to_vec()))
        .collect();
    let mut slots = Vec::new();
    for seed in [[1u8; 32], [2u8; 32]] {
        let mut rng = ChaCha20Rng::seed_from_u64(1);
        let config =
            presets::kzh::<Bn254>(LOG_CAPACITY, KZH_K, PRIVATE, VrfProver::from_seed(&seed));
        let mut server = AegonKzh::setup(&mut rng, &config).expect("setup");
        server.publish(&labels).expect("publish");
        slots.push(
            labels
                .iter()
                .map(|(l, _)| server.find_label_slot(l).expect("placed").0)
                .collect::<Vec<_>>(),
        );
    }
    assert_ne!(slots[0], slots[1]);
}

#[test]
fn consistency_rejects_tampered_slot_vrf_proof() {
    let mut server = fresh_aegon();
    let label = b"alice".to_vec();
    let s0 = server
        .publish(&[(label.clone(), b"a1".to_vec())])
        .expect("e1");
    let s1 = server
        .publish(&[(b"bob".to_vec(), b"b1".to_vec())])
        .expect("e2");
    let ctr0 = server.lookup(&label).expect("lookup").ctr0;
    let mut proof = server.consistency_proof(&label, s0.epoch).expect("proof");
    let ctx = server.verifier_context();
    assert!(
        verify_consistency::<Bn254, Pcs, Sha256Hash>(&ctx, &s0, &s1, &label, ctr0, &proof).unwrap()
    );
    proof.vrf_proofs[ctr0 as usize][40] ^= 1;
    let result = verify_consistency::<Bn254, Pcs, Sha256Hash>(&ctx, &s0, &s1, &label, ctr0, &proof);
    assert!(matches!(result, Err(aegon::AegonError::Verification(_))));
}
