// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

use std::marker::PhantomData;

use aegon_crypto::pcs::PolynomialCommitmentScheme;
use aegon_crypto::poly::DenseOrSparseMLE;
use ark_ec::pairing::Pairing;
use ark_ff::Zero;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};

use super::hash::VRF_PROOF_BYTES;
use super::sigma::BlindingEqProof;

/// A dictionary key, as opaque bytes.
pub type Label = Vec<u8>;
/// A dictionary value, as opaque bytes.
pub type Value = Vec<u8>;

/// Trait alias for the PCS shape Aegon needs everywhere. Avoids
/// repeating the where clause on every type.
///
/// Note: where Aegon also needs the prover/verifier params to expose
/// `PCSGlobalParam::is_zk()` (e.g. the runtime `private` cross-check
/// in `Aegon::init`), call sites add that bound explicitly. Rust does
/// not yet auto-propagate supertrait where-clauses, so making it a
/// supertrait bound here would force every downstream impl to repeat
/// the bound anyway.
pub trait AegonPcs<E: Pairing>:
    PolynomialCommitmentScheme<
    E,
    Polynomial = DenseOrSparseMLE<E::ScalarField>,
    Point = Vec<E::ScalarField>,
    Evaluation = E::ScalarField,
>
{
}

impl<E, T> AegonPcs<E> for T
where
    E: Pairing,
    T: PolynomialCommitmentScheme<
        E,
        Polynomial = DenseOrSparseMLE<E::ScalarField>,
        Point = Vec<E::ScalarField>,
        Evaluation = E::ScalarField,
    >,
{
}

/// Per-epoch state published on the bulletin board (paper §6.2).
///
/// Four commitments per epoch: the `index` and `value` polynomials Aegon
/// uses for lookups, plus the two `rand` polynomials that anchor the
/// per-user consistency / per-epoch invariance machinery (paper §5.2,
/// §6.1). All four are needed by the auditor; users fetch the rand
/// commitments to verify their slot did not change between two epochs.
#[derive(Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct EpochCommitment<E: Pairing, P: AegonPcs<E>> {
    /// Epoch number this commitment describes.
    pub epoch: u64,
    /// Commitment to the `index` polynomial (label -> slot).
    pub index_commitment: P::Commitment,
    /// Commitment to the `value` polynomial (slot -> H_F(value)).
    pub value_commitment: P::Commitment,
    /// Commitment to the randomized index polynomial, which carries the
    /// index chain across epochs.
    pub rand_index_commitment: P::Commitment,
    /// Commitment to the randomized value polynomial, which carries the
    /// value chain across epochs.
    pub rand_value_commitment: P::Commitment,
    /// Sigma proof tying the published `rand_value_commitment` back to
    /// the chain rule. `Some` whenever the SRS is hiding (paper §7
    /// "Checking Homomorphic Relations Over zk-KZH"); `None` under a
    /// non-hiding SRS, in which case the audit checks the chain
    /// equation exactly. See [`super::sigma`] for the protocol.
    pub audit_value_blinding_proof: Option<BlindingEqProof<E, P>>,
    /// Ties the commitment to its pairing without storing one.
    pub _e: PhantomData<E>,
}

impl<E: Pairing, P: AegonPcs<E>> Clone for EpochCommitment<E, P> {
    fn clone(&self) -> Self {
        Self {
            epoch: self.epoch,
            index_commitment: self.index_commitment.clone(),
            value_commitment: self.value_commitment.clone(),
            rand_index_commitment: self.rand_index_commitment.clone(),
            rand_value_commitment: self.rand_value_commitment.clone(),
            audit_value_blinding_proof: self.audit_value_blinding_proof.clone(),
            _e: PhantomData,
        }
    }
}

/// Lookup proof returned by `Aegon::lookup` (paper §5.1, Fig. 2). See
/// `verify::verify_lookup` for the post-conditions enforced by the
/// verifier.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct LookupProof<E: Pairing, P: AegonPcs<E>> {
    /// Probe counter at which the label's slot was found, so the
    /// verifier can replay the same open-addressing walk.
    pub ctr0: u64,
    /// One `(evaluation, proof)` per probed slot along that walk: the
    /// occupied slots skipped over, then the label's own.
    pub probes: Vec<(E::ScalarField, P::Proof)>,
    /// One slot-VRF proof per probe: the verifier recovers the `ctr`-th
    /// probe position `H_bits(ctr, label)` from `vrf_proofs[ctr]`.
    pub vrf_proofs: Vec<[u8; VRF_PROOF_BYTES]>,
    /// `value(slot) = H_F(value)` at the resolved slot.
    pub value_evaluation: E::ScalarField,
    /// Opening proof for `value_evaluation`.
    pub value_proof: P::Proof,
}

impl<E: Pairing, P: AegonPcs<E>> LookupProof<E, P> {
    /// How many slots the open-addressing walk had to probe.
    pub fn num_probes(&self) -> usize {
        self.probes.len()
    }
}

// ---------- auditor-facing types --------------------------------------

/// The auditor's locally-tracked Fiat-Shamir state. Threaded across calls
/// to `verify_invariance` because each transition's chain randomness is
/// `O(prev_r, new_commitment)` and the auditor must recompute it. The
/// initial state (before the first transition) is `(0, 0)`.
#[derive(Clone, Copy, Debug)]
pub struct AuditState<F: Zero> {
    /// Running Fiat-Shamir scalar for the index chain.
    pub r_index: F,
    /// Running Fiat-Shamir scalar for the value chain.
    pub r_value: F,
}

impl<F: Zero> Default for AuditState<F> {
    fn default() -> Self {
        Self {
            r_index: F::zero(),
            r_value: F::zero(),
        }
    }
}

// ---------- user-facing consistency types ------------------------------

/// A pair of openings of the same polynomial at the same point in two
/// different epochs. The verifier checks both openings and then the
/// equality `eval_s0 == eval_s1`.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct RandPair<E: Pairing, P: AegonPcs<E>> {
    /// Evaluation at the earlier epoch `s0`.
    pub eval_s0: E::ScalarField,
    /// Opening proof for `eval_s0` against the `s0` commitment.
    pub proof_s0: P::Proof,
    /// Evaluation at the later epoch `s1`.
    pub eval_s1: E::ScalarField,
    /// Opening proof for `eval_s1` against the `s1` commitment.
    pub proof_s1: P::Proof,
}

/// Per-user proof that nothing in the user's slot changed between two
/// epochs `s0 < s1`.
///
/// * Index half: openings of `rand_index` at every probe point
///   `H_bits(ctr, label)` for `ctr ∈ [0, ctr0]`, each with its VRF proof. If two of these
///   evaluations agree across `s0` and `s1`, then with overwhelming
///   probability `index_n(x_ctr)` was identical at every intermediate
///   epoch (paper Lemma 1 / §5.2). `ctr0` openings establish that the
///   user's canonical slot did not shift; the final opening at `x_ctr0`
///   establishes that the slot still belongs to the same label.
/// * Value half: a single opening pair of `rand_value` at the user's
///   slot `x_ctr0`.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct ConsistencyProof<E: Pairing, P: AegonPcs<E>> {
    /// Probe counter at which the user's slot was resolved; fixes the
    /// probe walk the verifier replays.
    pub ctr0: u64,
    /// One `rand_index` opening pair per probe point along that walk,
    /// establishing the slot still belongs to the same label.
    pub index_witnesses: Vec<RandPair<E, P>>,
    /// One slot-VRF proof per probe point, as in [`LookupProof`].
    pub vrf_proofs: Vec<[u8; VRF_PROOF_BYTES]>,
    /// The `rand_value` opening pair at the user's own slot.
    pub value_witness: RandPair<E, P>,
}
