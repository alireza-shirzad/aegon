// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! End-to-end smoke tests for Aegon over KZH-k.
//!
//! Three layers exercised:
//!   - Lookup: server.publish + server.lookup + verify_lookup
//!   - Auditor: verify_invariance over the chain emitted by publish
//!   - History: server.history + verify_history (paper §7.2)
//!
//! Configuration is centralised through `AegonConfig` (built via the
//! KZH-k preset). Everything verifier-side is bundled into the
//! `VerifierContext` the server hands out via `verifier_context()`.

use aegon::presets;
use aegon::HistoryMode::{self, Full, Unchanged};
use aegon::VrfProver;
use aegon::{
    verify_history, verify_invariance, verify_lookup, Aegon, AegonConfig, AegonError, AuditState,
    EpochCommitment, HistoryProof, Sha256Hash, VerifierContext,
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

/// Verifies `proof` against the commitments it names.
fn check_history(
    server: &AegonKzh,
    mode: HistoryMode,
    label: &[u8],
    n: usize,
    proof: &HistoryProof<Bn254, Pcs>,
) -> Result<Vec<(u64, Option<Vec<u8>>)>, AegonError> {
    let commitments: Vec<EpochCommitment<Bn254, Pcs>> = proof
        .epochs(server.epoch())
        .into_iter()
        .map(|e| server.epoch_commitment(e).expect("epoch kept"))
        .collect();
    verify_history::<Bn254, Pcs, Sha256Hash>(
        &server.verifier_context(),
        &commitments,
        &label.to_vec(),
        n,
        mode,
        proof,
    )
}

fn changes(v: &[(u64, &[u8])]) -> Vec<(u64, Option<Vec<u8>>)> {
    v.iter().map(|(e, b)| (*e, Some(b.to_vec()))).collect()
}

/// alice: a1 at epoch 1, a2 at 3, a3 at 5; other labels and an idle
/// epoch in between; now is epoch 6.
fn alice_history(server: &mut AegonKzh) {
    let a = |v: &[u8]| vec![(b"alice".to_vec(), v.to_vec())];
    server.publish(&a(b"a1")).expect("e1");
    server
        .publish(&[(b"bob".to_vec(), b"b1".to_vec())])
        .expect("e2");
    server
        .publish(&[a(b"a2"), vec![(b"carol".to_vec(), b"c1".to_vec())]].concat())
        .expect("e3");
    server.publish(&[]).expect("e4");
    server.publish(&a(b"a3")).expect("e5");
    // Rewriting the same value is not a change.
    server.publish(&a(b"a3")).expect("e6");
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
// History (paper §7.2)
// --------------------------------------------------------------------

#[test]
fn history_complete() {
    let mut server = fresh_aegon();
    alice_history(&mut server);
    let label = b"alice".to_vec();
    let proof = server.history(&label, 10, Full).expect("history");
    assert!(proof.complete);
    assert!(proof.value_now.is_some());
    let got = check_history(&server, Full, &label, 10, &proof).expect("verifies");
    assert_eq!(got, changes(&[(1, b"a1"), (3, b"a2"), (5, b"a3")]));
    // Asking for exactly all of them is complete too.
    let proof = server.history(&label, 3, Full).expect("history");
    assert!(proof.complete);
    check_history(&server, Full, &label, 3, &proof).expect("verifies");
}

#[test]
fn history_most_recent() {
    let mut server = fresh_aegon();
    alice_history(&mut server);
    let label = b"alice".to_vec();
    let proof = server.history(&label, 2, Full).expect("history");
    assert!(!proof.complete);
    let got = check_history(&server, Full, &label, 2, &proof).expect("verifies");
    assert_eq!(got, changes(&[(3, b"a2"), (5, b"a3")]));
    // Two changes do not answer a request for three.
    assert!(check_history(&server, Full, &label, 3, &proof).is_err());
    let one = server.history(&label, 1, Full).expect("history");
    assert_eq!(
        check_history(&server, Full, &label, 1, &one).expect("verifies"),
        changes(&[(5, b"a3")])
    );
}

#[test]
fn history_registered_now() {
    let mut server = fresh_aegon();
    alice_history(&mut server);
    let label = b"dave".to_vec();
    server
        .publish(&[(label.clone(), b"d1".to_vec())])
        .expect("e7");
    let proof = server.history(&label, 5, Full).expect("history");
    assert!(proof.index_now.is_empty() && proof.value_now.is_none());
    let got = check_history(&server, Full, &label, 5, &proof).expect("verifies");
    assert_eq!(got, changes(&[(7, b"d1")]));
}

#[test]
fn history_retention() {
    let mut server = fresh_aegon();
    server.set_history_retention(2);
    alice_history(&mut server);
    let label = b"alice".to_vec();
    let proof = server.history(&label, 2, Full).expect("last two are kept");
    assert_eq!(
        check_history(&server, Full, &label, 2, &proof).expect("verifies"),
        changes(&[(3, b"a2"), (5, b"a3")])
    );
    assert!(matches!(
        server.history(&label, 3, Full),
        Err(AegonError::HistoryNotRetained {
            requested: 3,
            kept: 2
        })
    ));
    // bob changed once: still complete.
    let bob = b"bob".to_vec();
    let proof = server.history(&bob, 2, Full).expect("history");
    assert!(proof.complete);
    check_history(&server, Full, &bob, 2, &proof).expect("verifies");
}

/// Private mode: stored value-side openings are masked when served.
#[test]
fn history_private() {
    let mut server = fresh_private_aegon();
    alice_history(&mut server);
    let label = b"alice".to_vec();
    let proof = server.history(&label, 10, Full).expect("history");
    let got = check_history(&server, Full, &label, 10, &proof).expect("verifies");
    assert_eq!(got, changes(&[(1, b"a1"), (3, b"a2"), (5, b"a3")]));
    let mut p = proof.clone();
    p.changes[1].value = Some(b"evil".to_vec());
    assert!(check_history(&server, Full, &label, 10, &p).is_err());
}

#[test]
fn history_unknown_label() {
    let mut server = fresh_aegon();
    alice_history(&mut server);
    assert!(matches!(
        server.history(&b"zed".to_vec(), 1, Full),
        Err(AegonError::UnknownLabel(_))
    ));
}

#[test]
fn history_rejects_tampering() {
    let mut server = fresh_aegon();
    alice_history(&mut server);
    let label = b"alice".to_vec();
    let full = server.history(&label, 10, Full).expect("history");
    let rejects = |p: &HistoryProof<Bn254, Pcs>, n: usize| {
        assert!(check_history(&server, Full, &label, n, p).is_err());
    };

    // Hide the middle change.
    let mut p = full.clone();
    p.changes.remove(1);
    rejects(&p, 10);
    // Hide the first change, still claiming completeness.
    let mut p = full.clone();
    p.changes.remove(0);
    rejects(&p, 10);
    // Report a different value.
    let mut p = full.clone();
    p.changes[1].value = Some(b"evil".to_vec());
    rejects(&p, 10);
    // Move a change to another epoch.
    let mut p = full.clone();
    p.changes[1].epoch = 2;
    rejects(&p, 10);
    // Claim two changes are the whole history.
    let mut p = server.history(&label, 2, Full).expect("history");
    p.complete = true;
    rejects(&p, 2);
    rejects(&p, 3);
    // A different registration epoch (alice registered at 1). With
    // only the last two changes, nothing else pins it down.
    for registered in [2, 3] {
        let mut p = server.history(&label, 2, Full).expect("history");
        p.registered = registered;
        rejects(&p, 2);
    }
    // Registration openings from another label (bob, registered at 2).
    let mut p = server.history(&label, 2, Full).expect("history");
    let bob = server.history(&b"bob".to_vec(), 10, Full).expect("history");
    p.registered = bob.registered;
    p.index_before_registration = bob.index_before_registration.clone();
    rejects(&p, 2);
    // Another label's history.
    let bob = server.history(&b"bob".to_vec(), 10, Full).expect("history");
    rejects(&bob, 10);
    // A tampered slot-VRF proof.
    let mut p = full.clone();
    let ctr0 = p.lookup.ctr0 as usize;
    p.lookup.vrf_proofs[ctr0][40] ^= 1;
    rejects(&p, 10);
}

/// Unchanged mode: the value did not change since the last change (and
/// between the listed ones); only the current value is shown, with none of
/// the changes' own openings.
#[test]
fn history_unchanged() {
    for private in [false, true] {
        let mut server = if private {
            fresh_private_aegon()
        } else {
            fresh_aegon()
        };
        alice_history(&mut server);
        let label = b"alice".to_vec();

        // Window 1: unchanged since epoch 5.
        let proof = server.history(&label, 1, Unchanged).expect("history");
        let c = &proof.changes[0];
        assert!(c.before.is_none() && c.value_opening.is_none());
        assert!(proof.index_before_registration.is_none() && !proof.complete);
        assert!(proof.value_now.is_some());
        let got = check_history(&server, Unchanged, &label, 1, &proof).expect("verifies");
        assert_eq!(got, vec![(5, Some(b"a3".to_vec()))]);
        // It does not answer a full-mode query, nor a full proof this one.
        assert!(check_history(&server, Full, &label, 1, &proof).is_err());
        let full = server.history(&label, 1, Full).expect("history");
        assert!(check_history(&server, Unchanged, &label, 1, &full).is_err());

        // Every change: stable intervals from 1, 3 and 5; values hidden but
        // the current one.
        let proof = server.history(&label, 10, Unchanged).expect("history");
        let got = check_history(&server, Unchanged, &label, 10, &proof).expect("verifies");
        assert_eq!(got, vec![(1, None), (3, None), (5, Some(b"a3".to_vec()))]);
    }
}

#[test]
fn history_unchanged_rejects_tampering() {
    let mut server = fresh_aegon();
    alice_history(&mut server);
    let label = b"alice".to_vec();
    let one = server.history(&label, 1, Unchanged).expect("history");
    let all = server.history(&label, 10, Unchanged).expect("history");
    let rejects = |p: &HistoryProof<Bn254, Pcs>, n: usize| {
        assert!(check_history(&server, Unchanged, &label, n, p).is_err());
    };

    // Claim the value has been the same since before its last change.
    let mut p = one.clone();
    p.changes[0].epoch = 4;
    rejects(&p, 1);
    // Report a different current value.
    let mut p = one.clone();
    p.changes[0].value = Some(b"evil".to_vec());
    rejects(&p, 1);
    // Hide the middle change (the intervals no longer chain).
    let mut p = all.clone();
    p.changes.remove(1);
    rejects(&p, 10);
    // Show an earlier value: unchanged mode never proves one.
    let mut p = all.clone();
    p.changes[0].value = Some(b"a1".to_vec());
    rejects(&p, 10);
    // Claim completeness, which only full mode can prove.
    let mut p = all.clone();
    p.complete = true;
    rejects(&p, 10);
    // Registered after the last change shown.
    let mut p = one.clone();
    p.registered = 6;
    rejects(&p, 1);
    // Another label's proof.
    let bob = server
        .history(&b"bob".to_vec(), 1, Unchanged)
        .expect("history");
    rejects(&bob, 1);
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

    // History: every label has one change, at the epoch it registered.
    for (batch, epoch) in [(&batch1, 1), (&batch2, 3)] {
        for (label, value) in batch.iter() {
            let proof = server.history(label, 1, Full).expect("history");
            let got = check_history(&server, Full, label, 1, &proof).expect("verifies");
            assert_eq!(got, vec![(epoch, Some(value.clone()))]);
        }
    }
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
