// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Auditor side: verify one recursive proof instead of one proof per
//! epoch.
//!
//! ## What a successful verification means
//!
//! That *every* epoch transition from genesis to the epoch described
//! by `current` satisfied Aegon's invariance relation — the index
//! chain exactly, and the value chain up to a blinding shift
//! certified by each tuple's Schnorr proof — with Fiat–Shamir
//! challenges the server could not have chosen after the fact.
//!
//! The cost is independent of how many epochs elapsed. That is the
//! point: an auditor can be offline for a week, fetch one proof, and
//! be current. It is the "fast-forwarding via recursive proofs"
//! scenario of the paper's §3, and it removes the standing
//! requirement to be online every epoch that
//! [`verify_invariance`](crate::verify_invariance) imposes.
//!
//! ## What anchors the proof to an epoch
//!
//! The recursive proof on its own is about a *digest*, not about any
//! particular epoch. Step 3 below is what anchors it: the auditor holds
//! the epoch's published commitments, recomputes the Poseidon state
//! digest over them, and checks that against the proof's output.

use nova_snark::traits::Engine;

use super::bridge::CircuitField;
use super::circuit::ARITY;
use super::fs_poseidon::{poseidon_state_digest, EpochPoints};
use super::prover::{AuditProof, CompressedAuditProof, CompressedVerifierKey, IvcAuditParams, E1};
use crate::error::AegonError;

/// The initial folded state for a chain anchored at `genesis`:
/// `[epoch = 0, r_index = 0, r_value = 0, Poseidon(genesis)]`.
///
/// Both prover and verifier derive this from the same public genesis
/// commitments, so neither has to be trusted about it.
pub fn initial_state(
    params: &IvcAuditParams,
    genesis: &[EpochPoints],
) -> Result<Vec<CircuitField>, AegonError> {
    let n = params.fs_params().width;
    if genesis.len() != n {
        return Err(AegonError::Ivc(format!(
            "genesis commitments cover {} tuples, parameters expect {n}",
            genesis.len()
        )));
    }
    Ok(vec![
        CircuitField::from(0u64),
        CircuitField::from(0u64),
        CircuitField::from(0u64),
        poseidon_state_digest(params.ro_consts(), params.fs_params(), genesis),
    ])
}

/// Outcome of a successful audit verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedAudit {
    /// Number of epoch transitions covered, i.e. the epoch number the
    /// chain has reached.
    pub epochs: u64,
}

/// Verify a recursive audit proof and bind it to a concrete epoch.
///
/// Steps:
///
/// 1. Verify the Nova proof for `num_steps` steps from `z0`.
/// 2. Check the folded epoch counter equals `num_steps` — so the
///    proof cannot claim more history than it folded.
/// 3. Check the folded state digest equals the Poseidon digest of the
///    `current` per-tuple commitments the auditor holds. Without this
///    the proof would be about an unspecified state.
///
/// The caller is responsible for step 4: confirming `current` is
/// genuinely what was published for that epoch.
pub fn verify_ivc_audit(
    params: &IvcAuditParams,
    proof: &AuditProof,
    num_steps: usize,
    z0: &[CircuitField],
    current: &[EpochPoints],
) -> Result<VerifiedAudit, AegonError> {
    if z0.len() != ARITY {
        return Err(AegonError::Ivc(format!(
            "initial state must have arity {ARITY}, got {}",
            z0.len()
        )));
    }
    if num_steps == 0 {
        return Err(AegonError::Ivc(
            "a recursive audit proof must cover at least one epoch transition".into(),
        ));
    }
    let n = params.fs_params().width;
    if current.len() != n {
        return Err(AegonError::Ivc(format!(
            "current commitments cover {} tuples, parameters expect {n}",
            current.len()
        )));
    }

    let z_final = proof
        .verify(params.public_params(), num_steps, z0)
        .map_err(|e| AegonError::Ivc(format!("recursive proof rejected: {e}")))?;

    let expected_epoch = <E1 as Engine>::Scalar::from(num_steps as u64);
    if z_final[0] != expected_epoch {
        return Err(AegonError::Verification(
            "IVC audit: folded epoch counter does not match the claimed number of steps",
        ));
    }

    let expected_digest = poseidon_state_digest(params.ro_consts(), params.fs_params(), current);
    if z_final[3] != expected_digest {
        return Err(AegonError::Verification(
            "IVC audit: proof does not describe the supplied epoch commitments",
        ));
    }

    Ok(VerifiedAudit {
        epochs: num_steps as u64,
    })
}

/// [`verify_ivc_audit`] for a **compressed** proof.
///
/// Same statement, same three checks; only the proof encoding
/// differs. This is the form a deployment publishes, since the
/// uncompressed `RecursiveSNARK` carries the prover's folding state.
pub fn verify_compressed_ivc_audit(
    params: &IvcAuditParams,
    vk: &CompressedVerifierKey,
    proof: &CompressedAuditProof,
    num_steps: usize,
    z0: &[CircuitField],
    current: &[EpochPoints],
) -> Result<VerifiedAudit, AegonError> {
    if num_steps == 0 {
        return Err(AegonError::Ivc(
            "a recursive audit proof must cover at least one epoch transition".into(),
        ));
    }
    let z_final = proof
        .verify(vk, num_steps, z0)
        .map_err(|e| AegonError::Ivc(format!("compressed proof rejected: {e}")))?;

    if z_final[0] != <E1 as Engine>::Scalar::from(num_steps as u64) {
        return Err(AegonError::Verification(
            "IVC audit: folded epoch counter does not match the claimed number of steps",
        ));
    }
    if z_final[3] != poseidon_state_digest(params.ro_consts(), params.fs_params(), current) {
        return Err(AegonError::Verification(
            "IVC audit: proof does not describe the supplied epoch commitments",
        ));
    }
    Ok(VerifiedAudit {
        epochs: num_steps as u64,
    })
}
