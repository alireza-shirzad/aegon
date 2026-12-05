// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Client-side verification of an Aegon lookup proof.
//!
//! Recovers the open-addressing trace from the slot-VRF proofs (one per
//! probe, checked against the server's VRF public key), verifies the PCS
//! opening at each probe against the published `index_commitment`, and
//! checks the canonical-slot constraints from Fig. 4 of the paper:
//!
//!   - For each `ctr ∈ [0, ctr0)` : `index_n(x_ctr) ∉ {0, H_F(label)}`.
//!     If a probed slot were empty, open-addressing would have stopped
//!     there, contradicting the claim that the canonical index is `x_ctr0`.
//!     If a probed slot held `H_F(label)`, the label would already be
//!     registered at a smaller `ctr`, again contradicting `ctr0`.
//!   - At `ctr = ctr0` : `index_n(x_ctr0) == H_F(label)`.
//!   - The value opening verifies and equals `H_F(value)`.

use aegon_crypto::transcript::FsTranscript;
use ark_ec::pairing::Pairing;
use ark_ff::Zero;

use super::config::VerifierContext;
use super::error::AegonError;
use super::hash::{bool_index_to_point, HashSuite};
use super::types::{AegonPcs, EpochCommitment, Label, LookupProof, Value};

/// PCS openings collected while checking a proof, verified together at
/// the end with one [`aegon_crypto::PolynomialCommitmentScheme::verify_many`]
/// call (for KZH-k, one randomized multi-pairing instead of one per
/// opening). Each opening keeps its own Fiat-Shamir transcript label.
pub(crate) struct Openings<'a, E: Pairing, P: AegonPcs<E>> {
    items: Vec<(
        &'a P::Commitment,
        Vec<E::ScalarField>,
        E::ScalarField,
        &'a P::Proof,
        &'static [u8],
    )>,
}

impl<'a, E: Pairing, P: AegonPcs<E>> Openings<'a, E, P> {
    pub(crate) fn new() -> Self {
        Self { items: Vec::new() }
    }

    /// Adds the claim that `proof` opens `commitment` to `value` at
    /// `point`, under transcript label `transcript`.
    pub(crate) fn push(
        &mut self,
        commitment: &'a P::Commitment,
        point: Vec<E::ScalarField>,
        value: E::ScalarField,
        proof: &'a P::Proof,
        transcript: &'static [u8],
    ) {
        self.items
            .push((commitment, point, value, proof, transcript));
    }

    /// True iff every collected opening verifies.
    pub(crate) fn verify(self, ctx: &VerifierContext<E, P>) -> Result<bool, AegonError> {
        Ok(P::verify_many(
            &ctx.verifier_param,
            self.items
                .iter()
                .map(|(c, x, v, p, t)| (*c, x, v, *p, P::Transcript::new(t)))
                .collect(),
        )?)
    }
}

/// Verify a lookup proof. Returns `Ok(true)` iff every probe opening
/// verifies and the open-addressing constraints hold.
///
/// The verifier needs the same `log_capacity` and the same `HashSuite`
/// instantiation that the server used. Mismatch on either is detected at
/// the open-addressing check (the probed evaluations won't agree with
/// `H_F(label)`) but is treated here as a hard error rather than a silent
/// rejection.
///
/// All openings (label and value parts) are verified together.
pub fn verify_lookup<E, P, H>(
    ctx: &VerifierContext<E, P>,
    commitment: &EpochCommitment<E, P>,
    label: &Label,
    value: &Value,
    proof: &LookupProof<E, P>,
) -> Result<bool, AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    H: HashSuite<E::ScalarField>,
{
    let mut openings = Openings::new();
    let probe_bits = lookup_label_checks::<E, P, H>(ctx, commitment, label, proof, &mut openings)?;
    lookup_value_checks::<E, P, H>(
        commitment,
        &probe_bits[proof.ctr0 as usize],
        value,
        proof,
        &mut openings,
    )?;
    openings.verify(ctx)
}

/// The label part of [`verify_lookup`]: recovers the probe positions from
/// the slot-VRF proofs and checks the `index` opening and open-addressing
/// constraint at each. Returns the probe positions (the label's slot is
/// the last), or `None` if an opening does not verify.
pub fn verify_lookup_label<E, P, H>(
    ctx: &VerifierContext<E, P>,
    commitment: &EpochCommitment<E, P>,
    label: &Label,
    proof: &LookupProof<E, P>,
) -> Result<Option<Vec<Vec<bool>>>, AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    H: HashSuite<E::ScalarField>,
{
    let mut openings = Openings::new();
    let probe_bits = lookup_label_checks::<E, P, H>(ctx, commitment, label, proof, &mut openings)?;
    Ok(openings.verify(ctx)?.then_some(probe_bits))
}

/// The checks of [`verify_lookup_label`] other than the openings, which
/// are added to `openings`. Returns the probe positions.
pub(crate) fn lookup_label_checks<'a, E, P, H>(
    ctx: &VerifierContext<E, P>,
    commitment: &'a EpochCommitment<E, P>,
    label: &Label,
    proof: &'a LookupProof<E, P>,
    openings: &mut Openings<'a, E, P>,
) -> Result<Vec<Vec<bool>>, AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    H: HashSuite<E::ScalarField>,
{
    let expected_probe_count = proof.ctr0 as usize + 1;
    if proof.probes.len() != expected_probe_count || proof.vrf_proofs.len() != expected_probe_count
    {
        return Err(AegonError::Verification(
            "probe vector length does not match ctr0",
        ));
    }
    let probe_bits = probe_positions(ctx, label, &proof.vrf_proofs)?;

    let h_label = H::h_f(label);

    for (ctr, (evaluation, opening)) in proof.probes.iter().enumerate() {
        let probe_point = bool_index_to_point::<E::ScalarField>(&probe_bits[ctr]);
        openings.push(
            &commitment.index_commitment,
            probe_point,
            *evaluation,
            opening,
            b"aegon.index.open",
        );

        if (ctr as u64) < proof.ctr0 {
            if evaluation.is_zero() {
                return Err(AegonError::Verification(
                    "earlier probe slot is empty: server picked a non-canonical index",
                ));
            }
            if *evaluation == h_label {
                return Err(AegonError::Verification(
                    "earlier probe slot holds H_F(label): label was already assigned at a smaller counter",
                ));
            }
        } else if *evaluation != h_label {
            return Err(AegonError::Verification(
                "final probe slot does not hold H_F(label)",
            ));
        }
    }
    Ok(probe_bits)
}

/// The value part of [`verify_lookup`]: the `value` opening at `slot` (the
/// label's slot, from [`verify_lookup_label`]) verifies and equals
/// `H_F(value)`.
pub fn verify_lookup_value<E, P, H>(
    ctx: &VerifierContext<E, P>,
    commitment: &EpochCommitment<E, P>,
    slot: &[bool],
    value: &Value,
    proof: &LookupProof<E, P>,
) -> Result<bool, AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    H: HashSuite<E::ScalarField>,
{
    let mut openings = Openings::new();
    lookup_value_checks::<E, P, H>(commitment, slot, value, proof, &mut openings)?;
    openings.verify(ctx)
}

/// The checks of [`verify_lookup_value`] other than the opening, which is
/// added to `openings`.
pub(crate) fn lookup_value_checks<'a, E, P, H>(
    commitment: &'a EpochCommitment<E, P>,
    slot: &[bool],
    value: &Value,
    proof: &'a LookupProof<E, P>,
    openings: &mut Openings<'a, E, P>,
) -> Result<(), AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    H: HashSuite<E::ScalarField>,
{
    if proof.value_evaluation != H::h_f(value) {
        return Err(AegonError::Verification(
            "value opening does not match H_F(value)",
        ));
    }
    openings.push(
        &commitment.value_commitment,
        bool_index_to_point::<E::ScalarField>(slot),
        proof.value_evaluation,
        &proof.value_proof,
        b"aegon.value.open",
    );
    Ok(())
}

/// The probe positions `H_bits(ctr, label)` for `ctr = 0, 1, ...`, each
/// recovered from its slot-VRF proof under the server's public key.
pub(crate) fn probe_positions<E, P>(
    ctx: &VerifierContext<E, P>,
    label: &[u8],
    vrf_proofs: &[[u8; crate::hash::VRF_PROOF_BYTES]],
) -> Result<Vec<Vec<bool>>, AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    vrf_proofs
        .iter()
        .enumerate()
        .map(|(ctr, p)| {
            ctx.slot_vrf
                .verify_h_bits(ctr as u64, label, p, ctx.log_capacity)
                .map_err(|_| AegonError::Verification("invalid slot VRF proof"))
        })
        .collect()
}
