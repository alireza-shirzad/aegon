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
/// per-label history / per-epoch invariance machinery (paper §5.2,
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

// ---------- cost breakdowns (benchmarks) -------------------------------

/// Server time of one lookup, by part, in nanoseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct LookupCost {
    /// Label part: proving the slot VRF at each probe.
    pub label_vrf_ns: u64,
    /// Label part: opening `index` at each probe.
    pub label_open_ns: u64,
    /// Value part: the hiding opening of `value` at the label's slot.
    pub value_open_ns: u64,
}

/// Server time of one history query, by part, in nanoseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct HistoryCost {
    /// The lookup at the current epoch that the history proof embeds.
    pub lookup: LookupCost,
    /// Reading and decoding the label's history record.
    pub record_read_ns: u64,
    /// Label history: opening `rand_index` now at each probe (the
    /// registration openings are stored).
    pub label_ns: u64,
    /// Value history: masking the stored openings of each change, and
    /// opening `rand_value` now.
    pub value_ns: u64,
}

// ---------- user-facing history types ----------------------------------

/// An evaluation and its opening proof.
pub type Opening<E, P> = (
    <E as Pairing>::ScalarField,
    <P as PolynomialCommitmentScheme<E>>::Proof,
);

/// One change of a label's value (paper §7.2): at epoch `epoch` the value
/// at the label's slot `x` became `value`.
///
/// * `value_opening` opens `value_epoch(x) = H_F(value)`;
/// * `before` opens `rand_value_{epoch-1}(x)`, `after` opens
///   `rand_value_epoch(x)`. They differ exactly when the value changed at
///   `epoch`, and `after` equals the next change's `before` exactly when the
///   value did not change in between.
///
/// The server stores these as plain openings, computed when it publishes
/// `epoch`, and masks the value-side ones (all three) when serving them in
/// private mode.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct ValueChange<E: Pairing, P: AegonPcs<E>> {
    /// First epoch with the new value.
    pub epoch: u64,
    /// The new value.
    pub value: Value,
    /// Opening of `value_epoch(x)`.
    pub value_opening: P::Proof,
    /// `rand_value_{epoch-1}(x)`.
    pub before: Opening<E, P>,
    /// `rand_value_epoch(x)`.
    pub after: Opening<E, P>,
}

/// A label's most recent value changes, with proof that nothing else
/// changed in between or since (paper §7.2).
///
/// * Label: labels are immutable, so a label has exactly one change, its
///   registration. `rand_index` at the label's slot `x = x_ctr0` is 0 just
///   before the registration epoch (the slot was empty) and non-zero at it;
///   and `rand_index` at every probe point `x_0..=x_ctr0` (positions from
///   the lookup's VRF proofs) opens equally at registration and now, so
///   nothing on the label's probe walk changed since.
/// * Values: consecutive changes chain (`after == next.before`), the last
///   one chains to `value_now`, and `lookup` proves the current value.
/// * `complete`: the changes start at registration, shown by `before = 0`
///   at the first one (the slot was empty). Otherwise exactly the requested
///   number of changes is returned.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct HistoryProof<E: Pairing, P: AegonPcs<E>> {
    /// Lookup at the current epoch: the probe walk (with VRF proofs) and
    /// the current value.
    pub lookup: LookupProof<E, P>,
    /// Epoch the label was registered (its slot assigned).
    pub registered: u64,
    /// `rand_index_{registered-1}(x_ctr0)`, which is 0.
    pub index_before_registration: Opening<E, P>,
    /// `rand_index_registered(x_ctr)` for `ctr = 0..=ctr0`.
    pub index_at_registration: Vec<Opening<E, P>>,
    /// `rand_index_now(x_ctr)`; empty when `registered` is now.
    pub index_now: Vec<Opening<E, P>>,
    /// Whether `changes` is the label's whole history.
    pub complete: bool,
    /// The changes, oldest first.
    pub changes: Vec<ValueChange<E, P>>,
    /// `rand_value_now(x)`; `None` when the last change is now.
    pub value_now: Option<Opening<E, P>>,
}

impl<E: Pairing, P: AegonPcs<E>> HistoryProof<E, P> {
    /// The epochs whose commitments verification needs, ascending: the
    /// registration epoch and the one before it, every change's epoch and
    /// the one before it, and `now`.
    pub fn epochs(&self, now: u64) -> Vec<u64> {
        let mut e: Vec<u64> = [self.registered.saturating_sub(1), self.registered]
            .into_iter()
            .chain(
                self.changes
                    .iter()
                    .flat_map(|c| [c.epoch.saturating_sub(1), c.epoch]),
            )
            .chain(std::iter::once(now))
            .collect();
        e.sort_unstable();
        e.dedup();
        e
    }
}
