// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Server-side Aegon dictionary.
//!
//! Maintains four polynomials per epoch:
//!
//! * `index_n`, `value_n` — populated by `publish` and queried by
//!   `lookup`.
//! * `rand_index_n`, `rand_value_n` — randomized chain polynomials
//!   (paper §5.2 / §6.1) updated as
//!   `rand_{n+1} = rand_n + r_n · (poly_{n+1} - poly_n)` with `r_n`
//!   sampled via Fiat-Shamir from the previous chain randomness and the
//!   new commitment. These power both the per-epoch invariance proof
//!   the auditor verifies and the per-label history a client verifies
//!   for their own slot.
//!
//! Labels are placed by open addressing over the slot VRF
//! (`H_bits`, [`VrfProver`]): only the server can compute where a label
//! lands, and lookup and history proofs carry a VRF proof for every
//! probed slot.
//!
//! History (paper §7.2): past polynomials are not kept. Labels are
//! immutable, so a label changes once, when registered; its value changes
//! any number of times. When a publish registers a label or changes its
//! value, the server computes the openings a history proof needs at that
//! moment (`rand_index` at the label's slot before, and at its probe
//! points after, the registration; `value`, and `rand_value` before and
//! after, when the value changes) and stores them per label in a
//! [`HistoryStore`], keeping the label's last `history_retention`
//! changes. Value-side openings are stored plain and masked when
//! served. Per epoch the server keeps only the commitments and the two
//! value-side hiding scalars.

use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;
use std::time::Instant;

use aegon_crypto::pcs::PCSGlobalParam;
use aegon_crypto::poly::{DenseOrSparseMLE, DenseOrSparseMLERef};
use aegon_crypto::transcript::FsTranscript;
use ark_ec::pairing::Pairing;
use ark_ff::{One, Zero};
use ark_poly::SparseMultilinearExtension;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::rand::Rng;

use super::config::{AegonConfig, VerifierContext};
use super::error::AegonError;
use super::hash::{
    bool_index_to_point, bool_index_to_usize, HashSuite, Sha256Hash, VrfProver, VRF_PROOF_BYTES,
};
use super::history_store::{HistoryStore, MemoryHistoryStore};
use super::instrument::log_rss_ctx;
use super::types::{
    AegonPcs, EpochCommitment, HistoryCost, HistoryMode, HistoryProof, Label, LookupCost,
    LookupProof, Opening, Value, ValueChange,
};

/// Value changes kept per label by default (the paper's window).
pub const DEFAULT_HISTORY_RETENTION: usize = 5;

/// One slot write in a publish: the label hash for a new placement
/// (`None` for a value update of an existing label) and the value hash.
struct SlotWrite<F> {
    slot_bits: Vec<bool>,
    h_label: Option<F>,
    h_value: F,
}

/// What the server keeps of each published epoch: its commitments, the
/// sigma proof, and the value-side hiding scalars (needed to mask stored
/// history openings made at that epoch).
struct EpochSnapshot<E: Pairing, P: AegonPcs<E>> {
    index_commitment: P::Commitment,
    value_commitment: P::Commitment,
    rand_index_commitment: P::Commitment,
    rand_value_commitment: P::Commitment,

    /// Hiding scalars `tau_f` of `value` and `rand_value` at the end of
    /// this publish. `None` when the SRS is non-hiding.
    value_tau: Option<P::HidingScalar>,
    rand_value_tau: Option<P::HidingScalar>,

    /// Sigma proof tying the new `rand_value_commitment` back to the
    /// chain rule under the fresh-tau re-randomisation (paper §7).
    /// `Some` whenever the SRS is hiding; `None` under a non-hiding
    /// SRS, where the audit verifies the chain equation exactly. See
    /// [`super::sigma`] for the protocol details.
    audit_value_blinding_proof: Option<crate::sigma::BlindingEqProof<E, P>>,
}

/// A label's stored history (paper §7.2), as kept in the
/// [`HistoryStore`]. Value-side openings are plain.
#[derive(CanonicalSerialize, CanonicalDeserialize)]
struct LabelRecord<E: Pairing, P: AegonPcs<E>> {
    registered: u64,
    /// `rand_index_{registered-1}` at the label's slot (0).
    index_before_registration: Opening<E, P>,
    /// `rand_index_registered` at each probe point `x_0..=x_ctr0`.
    index_at_registration: Vec<Opening<E, P>>,
    /// The last `history_retention` value changes, oldest first.
    changes: Vec<StoredChange<E, P>>,
    /// Whether older changes were dropped.
    truncated: bool,
}

/// One value change as stored: plain openings of `value` at `epoch` and
/// of `rand_value` at `epoch - 1` and `epoch` (see [`ValueChange`]).
#[derive(CanonicalSerialize, CanonicalDeserialize)]
struct StoredChange<E: Pairing, P: AegonPcs<E>> {
    epoch: u64,
    value: Value,
    value_opening: P::Proof,
    before: Opening<E, P>,
    after: Opening<E, P>,
}

/// Openings taken before a publish's rand update, per written label:
/// `rand_value` at its slot (if the value changed) and `rand_index` there
/// (if the label is new).
type Before<E, P> = (Option<Opening<E, P>>, Option<Opening<E, P>>);

/// One label written by a publish, for its history record.
struct LabelWrite {
    label: Label,
    value: Value,
    slot_bits: Vec<bool>,
    /// Probe counter, if the label is new in this publish.
    registered_ctr: Option<u64>,
    /// Whether the value at the slot changed.
    changed: bool,
}

/// One Aegon dictionary: the polynomials, their commitments, and the
/// per-epoch state needed to publish and to serve lookups.
pub struct Aegon<E, P, H = Sha256Hash>
where
    E: Pairing,
    P: AegonPcs<E>,
    H: HashSuite<E::ScalarField>,
{
    log_capacity: usize,
    /// Block layout used by the underlying PCS to map Boolean points to
    /// BTreeMap keys. Sums to `log_capacity`. For PCSs that follow
    /// ark_poly's default ("variable i in bit i"), this is `vec![log_capacity]`.
    /// For KZH-k with `k` blocks and even split, this is
    /// `vec![log_capacity / k; k]`.
    dims: Vec<usize>,

    prover_param: std::sync::Arc<P::ProverParam>,
    verifier_param: P::VerifierParam,
    /// Audit-path Fiat-Shamir derivations, inherited from
    /// [`AegonConfig`]. Used when proving the value-chain
    /// blinding equality; must match what auditors verify with.
    audit_fs: super::audit_fs::AuditFsHooks<E, P>,
    /// Slot VRF (`H_bits`): places labels and proves probe positions.
    slot_vrf: VrfProver,

    /// Source of pre-built [`P::MaskingPackage`]s. In hiding mode
    /// (private = true) this is always populated: by default an
    /// in-process [`super::masking::MaskingPool`], or whatever
    /// [`Self::set_masking_source`] installed (for example a
    /// [`super::masking::MaskingSet`] of remote masking servers). In
    /// non-hiding mode it stays `None`.
    masking_client: Option<std::sync::Arc<dyn super::masking::MaskingSource<E, P>>>,

    epoch: u64,

    // Live polynomials.
    index_poly: SparseMultilinearExtension<E::ScalarField>,
    value_poly: SparseMultilinearExtension<E::ScalarField>,
    rand_index_poly: SparseMultilinearExtension<E::ScalarField>,
    rand_value_poly: SparseMultilinearExtension<E::ScalarField>,

    // Live PCS state.
    index_commitment: P::Commitment,
    index_state: P::State,
    value_commitment: P::Commitment,
    value_state: P::State,
    rand_index_commitment: P::Commitment,
    rand_index_state: P::State,
    rand_value_commitment: P::Commitment,
    rand_value_state: P::State,

    // Fiat-Shamir state for the chain randomness. Initialised to zero;
    // each `publish` derives the next scalars from these and the new
    // commitments, then overwrites them.
    r_index: E::ScalarField,
    r_value: E::ScalarField,

    // Server bookkeeping for fast lookups.
    label_table: HashMap<Label, (Vec<bool>, u64)>,

    // Commitments and hiding scalars of every published epoch; epoch 0
    // is the empty initial state.
    epoch_history: BTreeMap<u64, EpochSnapshot<E, P>>,

    // Per-label history records (paper §7.2) and how many value changes
    // each keeps.
    history: Box<dyn HistoryStore>,
    history_retention: usize,

    // Set by `commit_data`, consumed by `advance_epoch`, both within
    // one `publish`. `None` when no publish is in flight.
    pending: Option<PendingPublish<E, P>>,

    // The last publish's time by part.
    publish_cost: PublishCost,

    _phantom: PhantomData<H>,
}

/// A publish's time by part, in ns (see [`Aegon::last_publish_cost`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct PublishCost {
    /// The data commitments: walks for new labels, the `index` and
    /// `value` deltas and their commitments.
    pub commit_ns: u64,
    /// The audit chains: Fiat-Shamir scalars, and `rand += r · Δ` on the
    /// polynomials, commitments and opening states.
    pub rand_update_ns: u64,
    /// The audit proof: re-randomising `rand_value`'s hiding scalar and
    /// the Schnorr proof of the residue (hiding SRS only).
    pub audit_proof_ns: u64,
    /// History: the plain openings of `rand_value` and `rand_index` taken
    /// before the update, at each changed or registered slot.
    pub history_open_ns: u64,
    /// History: the openings after the update and writing the records.
    pub history_record_ns: u64,
}

/// Self-contained snapshot of an [`Aegon`]'s live state — everything
/// needed to reconstruct the dictionary after a restart, given the same
/// `(prover_param, verifier_param)` (which come from the SRS file).
///
/// What's intentionally **not** in the checkpoint:
/// - `prover_param` / `verifier_param` — deterministic from the SRS.
/// - `epoch_history` and the history store — needed only to serve
///   history. A restored dictionary serves lookups and audits, and
///   history for changes made after the restart.
/// - `pending` — never non-`None` between publishes.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct AegonCheckpoint<E: Pairing, P: AegonPcs<E>> {
    /// Epoch this checkpoint was taken at.
    pub epoch: u64,
    /// Sparse `index` polynomial, as `(slot, value)` pairs.
    pub index_poly_evals: Vec<(u64, E::ScalarField)>,
    /// Sparse `value` polynomial, as `(slot, value)` pairs.
    pub value_poly_evals: Vec<(u64, E::ScalarField)>,
    /// Sparse randomized `index` polynomial.
    pub rand_index_poly_evals: Vec<(u64, E::ScalarField)>,
    /// Sparse randomized `value` polynomial.
    pub rand_value_poly_evals: Vec<(u64, E::ScalarField)>,
    /// Commitment to `index_poly_evals`.
    pub index_commitment: P::Commitment,
    /// PCS prover state for the `index` commitment.
    pub index_state: P::State,
    /// Commitment to `value_poly_evals`.
    pub value_commitment: P::Commitment,
    /// PCS prover state for the `value` commitment.
    pub value_state: P::State,
    /// Commitment to `rand_index_poly_evals`.
    pub rand_index_commitment: P::Commitment,
    /// PCS prover state for the `rand_index` commitment.
    pub rand_index_state: P::State,
    /// Commitment to `rand_value_poly_evals`.
    pub rand_value_commitment: P::Commitment,
    /// PCS prover state for the `rand_value` commitment.
    pub rand_value_state: P::State,
    /// Chain scalar for the index chain at this epoch.
    pub r_index: E::ScalarField,
    /// Chain scalar for the value chain at this epoch.
    pub r_value: E::ScalarField,
    /// Label table as `(label, slot_bits, probe_ctr)` triples.
    pub label_table_entries: Vec<(Vec<u8>, Vec<bool>, u64)>,
}

/// State carried across the two halves of a publish. The first half
/// (`commit_data`) commits to the new data polynomials and stashes the
/// deltas; the second (`advance_epoch`) applies the chain scalars to
/// the rand polynomials.
struct PendingPublish<E: Pairing, P: AegonPcs<E>> {
    /// Delta polynomial on the index side — sparse with support exactly
    /// equal to the new-placement slots this batch touched. Stashed for
    /// phase_2's `update_rand_with_delta` which adds `r_index · delta`
    /// into `self.rand_index_poly` in place.
    delta_index_poly: SparseMultilinearExtension<E::ScalarField>,
    /// Same for value side. Support equals every slot whose value
    /// actually moved (new placements + value-only updates).
    delta_value_poly: SparseMultilinearExtension<E::ScalarField>,
    /// Commitment of `delta_index_poly` from phase 1. Reused in phase 2
    /// to derive the new rand_index commitment via the homomorphism
    /// `new_rand_index_com = rand_index_com + r_index · delta_index_com`,
    /// so phase 2 never has to run another MSM over the rand
    /// polynomial.
    delta_index_com: P::Commitment,
    delta_value_com: P::Commitment,
    /// Prover `State` for the same delta polynomials. The KZH-k aux
    /// table over a batch-sized support is built in phase 1 (cost
    /// `O(k · batch)`); phase 2 then uses the State homomorphism
    /// `new_rand_state = rand_state + r_X · delta_state` via in-place
    /// `P::fma_state` to avoid recomputing aux from scratch and to
    /// avoid cloning the (full-cap) prev state.
    delta_index_state: P::State,
    delta_value_state: P::State,
    /// The labels written, for their history records.
    writes: Vec<LabelWrite>,
}

impl<E, P, H> Aegon<E, P, H>
where
    E: Pairing,
    P: AegonPcs<E>,
    P::ProverParam: PCSGlobalParam,
    P::VerifierParam: PCSGlobalParam,
    // Incremental publish needs the commitment-side homomorphism:
    // `prev + delta` for phase 1 data polys and `prev + r · delta` for
    // phase 2 rand polys. KZH-k's KZHKCommitment satisfies all three
    // (impls live in aegon_crypto's structs.rs). `Sub` is additionally
    // needed by the audit-path re-randomisation (§7), which has to
    // recover the prev-epoch value commitment from `self` and the
    // delta after phase 1 has already overwritten `self`.
    P::Commitment: Clone
        + std::ops::Add<Output = P::Commitment>
        + std::ops::Sub<Output = P::Commitment>
        + std::ops::Mul<E::ScalarField, Output = P::Commitment>,
    H: HashSuite<E::ScalarField>,
{
    /// Generate an SRS, trim it, and initialise an empty Aegon. The
    /// PCS-specific configuration (e.g. `k` and `zk` for KZH-k) is
    /// read off the `AegonConfig`.
    pub fn setup<R: Rng>(rng: &mut R, config: &AegonConfig<E, P>) -> Result<Self, AegonError>
    where
        E: Send + Sync + 'static,
        P: Send + Sync + 'static,
        P::ProverParam: Send + Sync + 'static,
        P::MaskingPackage: Send + 'static,
        E::ScalarField: Send + Sync + 'static,
    {
        // For multilinear PCSs, `supported_size` is the number of
        // variables (paper / trait docs), not the hypercube size.
        let srs = P::gen_srs_for_testing(config.pcs_config.clone(), rng, config.log_capacity)?;
        let (prover_param, verifier_param) = P::trim(&srs, None, Some(config.log_capacity))?;
        Self::init(prover_param, verifier_param, config)
    }

    /// Initialise from already-trimmed PCS parameters (e.g. when the
    /// SRS came from a multi-party ceremony rather than `setup`).
    ///
    /// Cross-checks `config.private` against the PCS's actual zk-ness
    /// (`PCSGlobalParam::is_zk()`) and refuses to start if they
    /// disagree. This catches a common mis-configuration: building an
    /// AegonConfig with `private = true` but a non-zk SRS, which
    /// would silently leak data the user expected to stay hidden.
    pub fn init(
        prover_param: P::ProverParam,
        verifier_param: P::VerifierParam,
        config: &AegonConfig<E, P>,
    ) -> Result<Self, AegonError>
    where
        E: Send + Sync + 'static,
        P: Send + Sync + 'static,
        P::ProverParam: Send + Sync + 'static,
        P::MaskingPackage: Send + 'static,
        E::ScalarField: Send + Sync + 'static,
    {
        Self::init_with_arc(std::sync::Arc::new(prover_param), verifier_param, config)
    }

    /// Same as [`Self::init`] but takes an already-wrapped
    /// `Arc<P::ProverParam>` so the caller can share the param with
    /// other consumers (e.g. an external [`super::masking::MaskingPool`]
    /// or a sibling Aegon instance) without paying a deep clone.
    ///
    /// In hiding mode (`config.private = true`) this constructor
    /// builds a default in-process [`super::masking::MaskingPool`]
    /// (2 producer threads, queue=16) so that every value-side opening
    /// can fetch a pre-built masking package. Replace it with
    /// [`Self::set_masking_source`] (for example with remote masking
    /// servers).
    pub fn init_with_arc(
        prover_param: std::sync::Arc<P::ProverParam>,
        verifier_param: P::VerifierParam,
        config: &AegonConfig<E, P>,
    ) -> Result<Self, AegonError>
    where
        E: Send + Sync + 'static,
        P: Send + Sync + 'static,
        P::ProverParam: Send + Sync + 'static,
        P::MaskingPackage: Send + 'static,
        E::ScalarField: Send + Sync + 'static,
    {
        if prover_param.is_zk() != config.private {
            return Err(AegonError::Config(format!(
                "config.private = {} but PCS prover param is_zk() = {} — check that pcs_config matches the privacy flag",
                config.private,
                prover_param.is_zk(),
            )));
        }
        if verifier_param.is_zk() != config.private {
            return Err(AegonError::Config(format!(
                "config.private = {} but PCS verifier param is_zk() = {}",
                config.private,
                verifier_param.is_zk(),
            )));
        }

        let log_capacity = config.log_capacity;
        // Pull the PCS's own block layout out of the prover param.
        // KZH-k returns its SRS-time dims; PCSs that follow the
        // ark_poly default convention return `vec![log_capacity]`.
        let dims = P::block_dims(&prover_param, log_capacity);
        assert_eq!(
            dims.iter().sum::<usize>(),
            log_capacity,
            "PCS-reported block dims must sum to log_capacity"
        );
        let zero_poly = || SparseMultilinearExtension::from_evaluations(log_capacity, &[]);
        let index_poly = zero_poly();
        let value_poly = zero_poly();
        let rand_index_poly = zero_poly();
        let rand_value_poly = zero_poly();

        // Per-polynomial commit dispatch:
        //   * label side (index, rand_index) — always plain
        //     `C = <f, H_1>`, no hiding overhead, regardless of SRS.
        //   * value side (value, rand_value) — hiding
        //     `C = <f, H_1> + tau*h` whenever the SRS supports it,
        //     so the masking-server protocol has the polynomial's
        //     `tau_f` to plug into `rho_prime = alpha*tau_f + rho`.
        let (index_commitment, index_state) =
            commit_with_aux_non_zk::<E, P>(&prover_param, &index_poly)?;
        let (value_commitment, value_state) =
            commit_genesis_value_side::<E, P>(&prover_param, log_capacity)?;
        let (rand_index_commitment, rand_index_state) =
            commit_with_aux_non_zk::<E, P>(&prover_param, &rand_index_poly)?;
        let (rand_value_commitment, rand_value_state) =
            commit_genesis_value_side::<E, P>(&prover_param, log_capacity)?;

        let mut epoch_history = BTreeMap::new();
        let (init_value_tau, init_rand_value_tau) =
            extract_value_taus::<E, P>(&prover_param, &value_state, &rand_value_state);
        epoch_history.insert(
            0,
            EpochSnapshot {
                index_commitment: index_commitment.clone(),
                value_commitment: value_commitment.clone(),
                rand_index_commitment: rand_index_commitment.clone(),
                rand_value_commitment: rand_value_commitment.clone(),
                value_tau: init_value_tau,
                rand_value_tau: init_rand_value_tau,
                // Epoch 0 is the empty initial state — there is no
                // previous epoch to chain against, so no sigma proof
                // exists. The audit path verifies transitions
                // n → n+1 starting at n=0, so this slot is read only
                // through `epoch_commitment(0)` to seed `prev`.
                audit_value_blinding_proof: None,
            },
        );

        // Default-on in-process masking pool for hiding mode, so
        // value-side openings dequeue a pre-built package rather than
        // generating it inline. `set_masking_source` replaces it.
        let masking_client: Option<std::sync::Arc<dyn super::masking::MaskingSource<E, P>>> =
            if config.private {
                let pool = super::masking::MaskingPool::<E, P>::new(
                    std::sync::Arc::clone(&prover_param),
                    log_capacity,
                    /* queue_size */ 16,
                    /* producer_count */ 2,
                );
                Some(std::sync::Arc::new(pool))
            } else {
                None
            };

        Ok(Self {
            log_capacity,
            dims,
            prover_param,
            verifier_param,
            audit_fs: config.audit_fs,
            slot_vrf: config.slot_vrf.clone(),
            masking_client,
            epoch: 0,
            index_poly,
            value_poly,
            rand_index_poly,
            rand_value_poly,
            index_commitment,
            index_state,
            value_commitment,
            value_state,
            rand_index_commitment,
            rand_index_state,
            rand_value_commitment,
            rand_value_state,
            r_index: E::ScalarField::zero(),
            r_value: E::ScalarField::zero(),
            label_table: HashMap::new(),
            epoch_history,
            history: Box::new(MemoryHistoryStore::default()),
            history_retention: DEFAULT_HISTORY_RETENTION,
            pending: None,
            publish_cost: PublishCost::default(),
            _phantom: PhantomData,
        })
    }

    /// Replace the masking source used for value-side openings.
    ///
    /// In hiding mode Aegon constructs a default in-process
    /// [`super::masking::MaskingPool`] automatically, so callers only
    /// need this when they want a different source, typically remote
    /// masking servers ([`super::masking::MaskingSet`]). Consulted on
    /// every value-side opening.
    pub fn set_masking_source(
        &mut self,
        source: std::sync::Arc<dyn super::masking::MaskingSource<E, P>>,
    ) {
        self.masking_client = Some(source);
    }

    /// Keep each label's last `changes` value changes (default
    /// [`DEFAULT_HISTORY_RETENTION`]); at least 1. Applies as labels are
    /// next written.
    pub fn set_history_retention(&mut self, changes: usize) {
        self.history_retention = changes.max(1);
    }

    /// Store history records in `store` instead of memory. Records
    /// already kept are not moved, so call this before the first publish.
    pub fn set_history_store(&mut self, store: Box<dyn HistoryStore>) {
        self.history = store;
    }

    /// Bytes the history store holds.
    pub fn history_bytes(&self) -> u64 {
        self.history.size_bytes()
    }

    /// The PCS prover parameters (shared, not copied).
    pub fn prover_param(&self) -> std::sync::Arc<P::ProverParam> {
        std::sync::Arc::clone(&self.prover_param)
    }

    /// Clone of the PCS verifier key.
    pub fn verifier_param(&self) -> P::VerifierParam {
        self.verifier_param.clone()
    }

    /// Snapshot every field in `[AegonCheckpoint]` for durable storage.
    /// Safe to call between epochs (i.e. with `self.pending == None`);
    /// at checkpoint time we never serialize an in-flight publish.
    pub fn capture_checkpoint(&self) -> AegonCheckpoint<E, P>
    where
        P::Commitment: Clone,
        P::State: Clone,
    {
        let extract =
            |poly: &SparseMultilinearExtension<E::ScalarField>| -> Vec<(u64, E::ScalarField)> {
                poly.evaluations
                    .iter()
                    .map(|(idx, v)| (*idx as u64, *v))
                    .collect()
            };
        AegonCheckpoint {
            epoch: self.epoch,
            index_poly_evals: extract(&self.index_poly),
            value_poly_evals: extract(&self.value_poly),
            rand_index_poly_evals: extract(&self.rand_index_poly),
            rand_value_poly_evals: extract(&self.rand_value_poly),
            index_commitment: self.index_commitment.clone(),
            index_state: self.index_state.clone(),
            value_commitment: self.value_commitment.clone(),
            value_state: self.value_state.clone(),
            rand_index_commitment: self.rand_index_commitment.clone(),
            rand_index_state: self.rand_index_state.clone(),
            rand_value_commitment: self.rand_value_commitment.clone(),
            rand_value_state: self.rand_value_state.clone(),
            r_index: self.r_index,
            r_value: self.r_value,
            label_table_entries: self
                .label_table
                .iter()
                .map(|(k, (bits, ctr))| (k.clone(), bits.clone(), *ctr))
                .collect(),
        }
    }

    /// Rebuild an `Aegon` from a previously-captured checkpoint plus
    /// the deterministic `(prover_param, verifier_param)` from the SRS.
    /// `epoch_history` holds only the current epoch and the history
    /// store starts empty, so history covers changes made after the
    /// restart (and the store set before the first publish).
    pub fn restore_from_checkpoint(
        prover_param: P::ProverParam,
        verifier_param: P::VerifierParam,
        config: &AegonConfig<E, P>,
        ckpt: AegonCheckpoint<E, P>,
    ) -> Result<Self, AegonError>
    where
        P::Commitment: Clone,
        P::State: Clone,
        E: Send + Sync + 'static,
        P: Send + Sync + 'static,
        P::ProverParam: Send + Sync + 'static,
        P::MaskingPackage: Send + 'static,
        E::ScalarField: Send + Sync + 'static,
    {
        let prover_param = std::sync::Arc::new(prover_param);
        if prover_param.is_zk() != config.private {
            return Err(AegonError::Config(format!(
                "config.private = {} but PCS prover param is_zk() = {}",
                config.private,
                prover_param.is_zk(),
            )));
        }
        let log_capacity = config.log_capacity;
        let dims = P::block_dims(&prover_param, log_capacity);
        let to_sparse =
            |evals: Vec<(u64, E::ScalarField)>| -> SparseMultilinearExtension<E::ScalarField> {
                let pairs: Vec<(usize, E::ScalarField)> = evals
                    .into_iter()
                    .map(|(idx, v)| (idx as usize, v))
                    .collect();
                SparseMultilinearExtension::from_evaluations(log_capacity, &pairs)
            };
        let index_poly = to_sparse(ckpt.index_poly_evals);
        let value_poly = to_sparse(ckpt.value_poly_evals);
        let rand_index_poly = to_sparse(ckpt.rand_index_poly_evals);
        let rand_value_poly = to_sparse(ckpt.rand_value_poly_evals);

        // Single epoch-history entry for the current epoch; history
        // records start empty.
        let mut epoch_history = BTreeMap::new();
        let (rest_value_tau, rest_rand_value_tau) =
            extract_value_taus::<E, P>(&prover_param, &ckpt.value_state, &ckpt.rand_value_state);
        epoch_history.insert(
            ckpt.epoch,
            EpochSnapshot {
                index_commitment: ckpt.index_commitment.clone(),
                value_commitment: ckpt.value_commitment.clone(),
                rand_index_commitment: ckpt.rand_index_commitment.clone(),
                rand_value_commitment: ckpt.rand_value_commitment.clone(),
                value_tau: rest_value_tau,
                rand_value_tau: rest_rand_value_tau,
                // Restored from a server checkpoint — the original
                // sigma proof for the restored epoch's transition is
                // not stored in the checkpoint (a non-load-bearing
                // op: the auditor pinned it at the time it was
                // produced). New transitions from this point on
                // will produce fresh proofs.
                audit_value_blinding_proof: None,
            },
        );

        let mut label_table: HashMap<Label, (Vec<bool>, u64)> =
            HashMap::with_capacity(ckpt.label_table_entries.len());
        for (label, bits, ctr) in ckpt.label_table_entries {
            label_table.insert(label, (bits, ctr));
        }

        // Same default-pool wiring as `init_with_arc` — restored
        // Aegon instances exercise the masking-server architecture
        // identically to fresh ones.
        let masking_client: Option<std::sync::Arc<dyn super::masking::MaskingSource<E, P>>> =
            if config.private {
                let pool = super::masking::MaskingPool::<E, P>::new(
                    std::sync::Arc::clone(&prover_param),
                    log_capacity,
                    /* queue_size */ 16,
                    /* producer_count */ 2,
                );
                Some(std::sync::Arc::new(pool))
            } else {
                None
            };

        Ok(Self {
            log_capacity,
            dims,
            prover_param,
            verifier_param,
            audit_fs: config.audit_fs,
            slot_vrf: config.slot_vrf.clone(),
            masking_client,
            epoch: ckpt.epoch,
            index_poly,
            value_poly,
            rand_index_poly,
            rand_value_poly,
            index_commitment: ckpt.index_commitment,
            index_state: ckpt.index_state,
            value_commitment: ckpt.value_commitment,
            value_state: ckpt.value_state,
            rand_index_commitment: ckpt.rand_index_commitment,
            rand_index_state: ckpt.rand_index_state,
            rand_value_commitment: ckpt.rand_value_commitment,
            rand_value_state: ckpt.rand_value_state,
            r_index: ckpt.r_index,
            r_value: ckpt.r_value,
            label_table,
            epoch_history,
            history: Box::new(MemoryHistoryStore::default()),
            history_retention: DEFAULT_HISTORY_RETENTION,
            pending: None,
            publish_cost: PublishCost::default(),
            _phantom: PhantomData,
        })
    }

    /// Empty the dictionary: back to epoch 0 with zero polynomials,
    /// keeping the SRS-derived parameters and the masking source.
    /// Errors if a publish is in flight.
    pub fn clear_dictionary(&mut self) -> Result<(), AegonError> {
        if self.pending.is_some() {
            return Err(AegonError::Config(
                "clear_dictionary called with a pending publish".into(),
            ));
        }
        let zero_poly = || SparseMultilinearExtension::from_evaluations(self.log_capacity, &[]);
        self.epoch = 0;
        self.index_poly = zero_poly();
        self.value_poly = zero_poly();
        self.rand_index_poly = zero_poly();
        self.rand_value_poly = zero_poly();
        let (index_commitment, index_state) =
            commit_with_aux_non_zk::<E, P>(self.prover_param.as_ref(), &self.index_poly)?;
        let (value_commitment, value_state) =
            commit_genesis_value_side::<E, P>(self.prover_param.as_ref(), self.log_capacity)?;
        let (rand_index_commitment, rand_index_state) =
            commit_with_aux_non_zk::<E, P>(self.prover_param.as_ref(), &self.rand_index_poly)?;
        let (rand_value_commitment, rand_value_state) =
            commit_genesis_value_side::<E, P>(self.prover_param.as_ref(), self.log_capacity)?;
        self.index_commitment = index_commitment.clone();
        self.index_state = index_state;
        self.value_commitment = value_commitment.clone();
        self.value_state = value_state;
        self.rand_index_commitment = rand_index_commitment.clone();
        self.rand_index_state = rand_index_state;
        self.rand_value_commitment = rand_value_commitment.clone();
        self.rand_value_state = rand_value_state;
        self.r_index = E::ScalarField::zero();
        self.r_value = E::ScalarField::zero();
        self.label_table.clear();
        self.history.clear()?;
        self.epoch_history.clear();
        let (reset_value_tau, reset_rand_value_tau) = self.snapshot_value_taus();
        self.epoch_history.insert(
            0,
            EpochSnapshot {
                index_commitment,
                value_commitment,
                rand_index_commitment,
                rand_value_commitment,
                value_tau: reset_value_tau,
                rand_value_tau: reset_rand_value_tau,
                // Reset state — no chain transition exists yet for
                // this epoch, so no sigma proof.
                audit_value_blinding_proof: None,
            },
        );
        Ok(())
    }

    /// Log2 of the dictionary's slot count.
    pub fn log_capacity(&self) -> usize {
        self.log_capacity
    }
    /// KZH-k block dimensions `[d_1, ..., d_k]`.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }
    /// The current epoch.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns a fresh `VerifierContext` that clients and auditors
    /// can use to call the `verify_*` functions. The bundle is
    /// `Clone`, so the server can hand out copies cheaply.
    pub fn verifier_context(&self) -> VerifierContext<E, P> {
        VerifierContext::new(
            self.log_capacity,
            self.verifier_param.clone(),
            self.slot_vrf.verifier(),
        )
        .with_audit_fs(self.audit_fs)
    }

    /// The commitment at the current epoch.
    ///
    /// Reads the live commitment fields, so during a publish -- after
    /// phase 1 has mutated them but before the epoch counter is
    /// incremented -- it returns the *new* commitments under the old
    /// epoch number. Use [`Aegon::epoch_commitment`] when you need the
    /// commitment a specific past epoch actually published.
    pub fn current_commitment(&self) -> EpochCommitment<E, P> {
        EpochCommitment {
            epoch: self.epoch,
            index_commitment: self.index_commitment.clone(),
            value_commitment: self.value_commitment.clone(),
            rand_index_commitment: self.rand_index_commitment.clone(),
            rand_value_commitment: self.rand_value_commitment.clone(),
            audit_value_blinding_proof: self
                .epoch_history
                .get(&self.epoch)
                .and_then(|snap| snap.audit_value_blinding_proof.clone()),
            _e: PhantomData,
        }
    }

    /// Whether the SRS this server was built against is hiding
    /// (`commit_zk` adds `tau*h` to value-side commitments). Cheap
    /// wrapper around the private `prover_param.is_zk()`.
    pub fn is_zk_srs(&self) -> bool {
        self.prover_param.is_zk()
    }

    /// Snapshot the current value-side hiding scalars (`tau_f` for
    /// `value_poly` and `rand_value_poly`). Returns `(None, None)`
    /// on a non-hiding SRS so callers always get a uniform tuple.
    ///
    /// Kept per epoch: masking a stored history opening needs the
    /// `tau_f` of the polynomial it opened.
    fn snapshot_value_taus(&self) -> (Option<P::HidingScalar>, Option<P::HidingScalar>) {
        if self.prover_param.is_zk() {
            (
                Some(P::get_hiding_scalar(&self.value_state)),
                Some(P::get_hiding_scalar(&self.rand_value_state)),
            )
        } else {
            (None, None)
        }
    }

    /// Look up `tau_f` for `value_poly` at a past (or current) epoch.
    /// Returns `None` for an unknown epoch or a non-hiding SRS.
    pub fn value_tau_at_epoch(&self, epoch: u64) -> Option<P::HidingScalar> {
        self.epoch_history.get(&epoch)?.value_tau.clone()
    }

    /// Look up `tau_f` for `rand_value_poly` at a past (or current)
    /// epoch. See [`Self::value_tau_at_epoch`] for semantics.
    pub fn rand_value_tau_at_epoch(&self, epoch: u64) -> Option<P::HidingScalar> {
        self.epoch_history.get(&epoch)?.rand_value_tau.clone()
    }

    /// The commitment published at `epoch` (past or current), if any;
    /// e.g. the commitments [`crate::verify_history`] needs.
    pub fn epoch_commitment(&self, epoch: u64) -> Option<EpochCommitment<E, P>> {
        let snap = self.epoch_history.get(&epoch)?;
        Some(EpochCommitment {
            epoch,
            index_commitment: snap.index_commitment.clone(),
            value_commitment: snap.value_commitment.clone(),
            rand_index_commitment: snap.rand_index_commitment.clone(),
            rand_value_commitment: snap.rand_value_commitment.clone(),
            audit_value_blinding_proof: snap.audit_value_blinding_proof.clone(),
            _e: PhantomData,
        })
    }

    /// Apply a batch of `(label, value)` updates and produce a new epoch.
    /// Returns the new `EpochCommitment` — auditors verify the transition
    /// straight off the commitment fields (commitment-homomorphism path),
    /// no per-epoch proof bytes flow.
    ///
    /// The Fiat-Shamir chain scalars are `r' = H(prev_r, new data
    /// commitment)` under the configured audit transcript
    /// ([`AegonConfig::audit_fs`]), which is what auditors (and the IVC
    /// circuit, under Poseidon) recompute.
    pub fn publish(
        &mut self,
        updates: &[(Label, Value)],
    ) -> Result<EpochCommitment<E, P>, AegonError>
    where
        P::Proof: Clone,
    {
        let t = std::time::Instant::now();
        let (new_index_com, new_value_com) = self.commit_data(updates)?;
        let commit_ns = t.elapsed().as_nanos() as u64;
        let t = std::time::Instant::now();
        let new_r_index = self.audit_fs.chain_scalar(
            super::audit_fs::CHAIN_INDEX,
            self.r_index,
            &[new_index_com],
        );
        let new_r_value = self.audit_fs.chain_scalar(
            super::audit_fs::CHAIN_VALUE,
            self.r_value,
            &[new_value_com],
        );
        let chain_ns = t.elapsed().as_nanos() as u64;
        let c = self.advance_epoch(new_r_index, new_r_value)?;
        self.publish_cost.commit_ns = commit_ns;
        self.publish_cost.rand_update_ns += chain_ns;
        Ok(c)
    }

    /// The last [`Self::publish`]'s time by part.
    pub fn last_publish_cost(&self) -> PublishCost {
        self.publish_cost
    }

    /// First half of a publish: assign slots, apply the writes to the
    /// data polynomials, and commit them. Returns the new data
    /// commitments, from which the chain scalars are derived.
    fn commit_data(
        &mut self,
        updates: &[(Label, Value)],
    ) -> Result<(P::Commitment, P::Commitment), AegonError> {
        let mut seen: HashMap<&[u8], ()> = HashMap::with_capacity(updates.len());
        for (label, _) in updates {
            if seen.insert(label.as_slice(), ()).is_some() {
                return Err(AegonError::DuplicateLabel(label.clone()));
            }
        }

        // Slots for new labels. Each probe is a VRF evaluation (a scalar
        // multiplication), so walk every new label's probes against the
        // current table in parallel; then, in batch order, move any label
        // whose slot an earlier label of this batch took to its next free
        // slot. The polynomials are only mutated after the whole batch is
        // planned.
        let walks: Vec<Option<(Vec<bool>, u64)>> = {
            use rayon::prelude::*;
            let (vrf, index, dims, log_capacity, table) = (
                &self.slot_vrf,
                &self.index_poly,
                &self.dims,
                self.log_capacity,
                &self.label_table,
            );
            let none = std::collections::HashSet::new();
            updates
                .par_iter()
                .map(|(label, _)| {
                    if table.contains_key(label) {
                        return Ok(None);
                    }
                    free_slot(vrf, index, dims, log_capacity, label, 0, &none).map(Some)
                })
                .collect::<Result<_, AegonError>>()?
        };
        let mut claimed: std::collections::HashSet<usize> =
            std::collections::HashSet::with_capacity(updates.len());
        let mut batch: Vec<SlotWrite<E::ScalarField>> = Vec::with_capacity(updates.len());
        let mut writes: Vec<LabelWrite> = Vec::with_capacity(updates.len());
        for ((label, value), walk) in updates.iter().zip(walks) {
            let new = walk.is_some();
            let (slot_bits, h_label_write) = match walk {
                // Existing label — slot is fixed, no need to re-write h_label.
                None => (self.label_table[label].0.clone(), None),
                Some((mut slot_bits, mut ctr0)) => {
                    if claimed.contains(&bool_index_to_usize(&slot_bits, &self.dims)) {
                        (slot_bits, ctr0) = free_slot(
                            &self.slot_vrf,
                            &self.index_poly,
                            &self.dims,
                            self.log_capacity,
                            label,
                            ctr0 + 1,
                            &claimed,
                        )?;
                    }
                    self.label_table
                        .insert(label.clone(), (slot_bits.clone(), ctr0));
                    (slot_bits, Some(H::h_f(label)))
                }
            };
            let idx = bool_index_to_usize(&slot_bits, &self.dims);
            claimed.insert(idx);
            let h_value = H::h_f(value);
            writes.push(LabelWrite {
                label: label.clone(),
                value: value.clone(),
                slot_bits: slot_bits.clone(),
                registered_ctr: new.then(|| self.label_table[label].1),
                changed: self.value_poly.evaluations.get(&idx) != Some(&h_value),
            });
            batch.push(SlotWrite {
                slot_bits,
                h_label: h_label_write,
                h_value,
            });
        }

        let coms = self.commit_writes(&batch)?;
        self.pending.as_mut().expect("just set").writes = writes;
        Ok(coms)
    }

    #[cfg_attr(
        feature = "tracing_instrument",
        tracing::instrument(
            level = "debug",
            skip_all,
            name = "Aegon::CommitData",
            fields(batch_size = batch.len())
        )
    )]
    fn commit_writes(
        &mut self,
        batch: &[SlotWrite<E::ScalarField>],
    ) -> Result<(P::Commitment, P::Commitment), AegonError> {
        if self.pending.is_some() {
            return Err(AegonError::Config("a publish is already pending".into()));
        }
        let _phase1_total_t = std::time::Instant::now();
        let _rss_epoch = self.epoch;
        let _rss_batch = batch.len();
        let _rss_nnz_idx = self.index_poly.evaluations.len();
        log_rss_ctx(
            "phase1.enter",
            &format!(
                "epoch={} batch={} nnz_idx={}",
                _rss_epoch, _rss_batch, _rss_nnz_idx
            ),
        );

        // No prev_* snapshot needed. The data polynomials (index, value)
        // get mutated in place by the apply-writes loop below, and the
        // data commitments / states are combined in place at the end of
        // phase 1. The rand polynomials and their commitments / states
        // are NOT touched in phase 1; they remain at their prior-epoch
        // values until phase 2's pre-update opening pass captures any
        // openings against them, then phase 2 mutates them in place too.
        // This eliminates the 4 × (poly + state + commitment) clones the
        // previous version paid per publish, which at log_capacity = 27
        // dominated RSS (~10 GB peak per call).

        // Apply writes AND build delta polys in one pass. The deltas
        // are sparse polynomials with support exactly equal to the
        // touched slots — used below to commit + aux only the changes
        // (cost `O(k · batch)`) instead of recomputing the commitment
        // and aux over the full dictionary support (cost
        // `O(k · current_nnz)`). Also collect new-placement slot bits
        // for §6.4 history witnesses.
        #[cfg(feature = "tracing_instrument")]
        let _apply_writes_span =
            tracing::debug_span!("Aegon::Phase1::ApplyWritesBuildDeltas").entered();
        let _apply_writes_t = std::time::Instant::now();
        let mut delta_index_poly: SparseMultilinearExtension<E::ScalarField> =
            SparseMultilinearExtension::from_evaluations(self.index_poly.num_vars, &[]);
        let mut delta_value_poly: SparseMultilinearExtension<E::ScalarField> =
            SparseMultilinearExtension::from_evaluations(self.value_poly.num_vars, &[]);
        for SlotWrite {
            slot_bits,
            h_label,
            h_value,
        } in batch
        {
            let usize_idx = bool_index_to_usize(slot_bits, &self.dims);
            // Value side: every batch entry updates value_poly. Compute
            // the per-slot delta from the pre-update polynomial state,
            // then commit the new value.
            let old_value = self
                .value_poly
                .evaluations
                .get(&usize_idx)
                .copied()
                .unwrap_or_else(<E::ScalarField as Zero>::zero);
            let value_delta = *h_value - old_value;
            if !value_delta.is_zero() {
                delta_value_poly.evaluations.insert(usize_idx, value_delta);
            }
            self.set_value(usize_idx, *h_value);
            // Index side: only brand-new placements write h_label. The
            // old value at a brand-new slot is zero by construction
            // (open-addressing picks empty slots), so the delta is just
            // `h_label`.
            if let Some(h_label) = h_label {
                let old_index = self
                    .index_poly
                    .evaluations
                    .get(&usize_idx)
                    .copied()
                    .unwrap_or_else(<E::ScalarField as Zero>::zero);
                let index_delta = *h_label - old_index;
                if !index_delta.is_zero() {
                    delta_index_poly.evaluations.insert(usize_idx, index_delta);
                }
                self.index_poly.evaluations.insert(usize_idx, *h_label);
            }
        }
        #[cfg(feature = "tracing_instrument")]
        drop(_apply_writes_span);
        log_rss_ctx("phase1.post_delta_build", &format!("epoch={}", _rss_epoch));
        if super::instrument::publish_profile_enabled() {
            eprintln!(
                "[pub-profile] phase1.apply_writes_and_build_deltas: {:.3} ms (batch={})",
                _apply_writes_t.elapsed().as_secs_f64() * 1000.0,
                _rss_batch,
            );
        }

        // Commit + aux the delta polynomials (size `batch`). Cost is
        // `O(batch)` for `P::commit` and `O(k · batch)` for the
        // per-row aux fill inside `commit_with_aux`.
        // Same per-polynomial dispatch as init: delta_index is
        // label-side (plain), delta_value is value-side (hiding when
        // SRS supports it). Both feed the homomorphic combine
        // `new_com = prev_com + delta_com` and `new_state = prev_state +
        // delta_state` — for the hiding case, this carries
        // `tau_new = tau_prev + tau_delta` through `iadd_scaled`.
        // Index- and value-side delta commits are independent — they
        // touch disjoint SRS bases and produce independent (com, state)
        // pairs. Run them on two rayon threads via `join` so the bigger
        // of the two sets the wall time instead of the sum.
        let _delta_commit_t = std::time::Instant::now();
        // Borrow the inner `&P::ProverParam` once so the closures capture
        // the bare reference (Send iff `P::ProverParam: Sync`) rather
        // than the surrounding `&Arc<>` (which would need `P::ProverParam: Send`).
        let pp = self.prover_param.as_ref();
        let (idx_res, val_res) = rayon::join(
            || commit_with_aux_non_zk::<E, P>(pp, &delta_index_poly),
            || commit_with_aux_value_side::<E, P>(pp, &delta_value_poly),
        );
        let (delta_index_com, delta_index_state) = idx_res?;
        let (delta_value_com, delta_value_state) = val_res?;
        log_rss_ctx(
            "phase1.post_delta_commits",
            &format!("epoch={}", _rss_epoch),
        );
        if super::instrument::publish_profile_enabled() {
            eprintln!(
                "[pub-profile] phase1.delta_commits_parallel: {:.3} ms (delta_index_nnz={} delta_value_nnz={})",
                _delta_commit_t.elapsed().as_secs_f64() * 1000.0,
                delta_index_poly.evaluations.len(),
                delta_value_poly.evaluations.len(),
            );
        }

        // Homomorphism on commitments and on the prover state — done IN
        // PLACE on `self.*`:
        //   self.X_commitment += delta_X_com
        //   self.X_state      += delta_X_state    (sparse-walk FMA)
        // Both ops cost `O(|support(delta)|)` group ops, independent of
        // how big the prior epoch's support is. See
        // `KZHKState::iadd_scaled` for the per-row primitive.
        //
        // After this block `self.index_commitment`, `self.value_commitment`,
        // `self.index_state`, `self.value_state` are all the NEW
        // (post-publish) data-side values. `self.index_poly` and
        // `self.value_poly` were already updated in the apply-writes
        // loop. The rand_* fields remain at their prior epoch — phase 2
        // updates them.
        #[cfg(feature = "tracing_instrument")]
        let _combine_span = tracing::debug_span!("Aegon::Phase1::CombineHomomorphic").entered();
        let _combine_t = std::time::Instant::now();
        let new_index_com = self.index_commitment.clone() + delta_index_com.clone();
        let new_value_com = self.value_commitment.clone() + delta_value_com.clone();
        self.index_commitment = new_index_com.clone();
        self.value_commitment = new_value_com.clone();
        let _com_combine_ms = _combine_t.elapsed().as_secs_f64() * 1000.0;
        // Split-borrow `index_state` and `value_state` so the two
        // `fma_state` calls (each O(|support(delta)|·k) group ops) run
        // on disjoint state vectors in parallel via `rayon::join`.
        // `prover_param` and the delta states are `&` shared by both
        // closures, which is fine because they're read-only.
        let one = E::ScalarField::one();
        let _fma_t = std::time::Instant::now();
        {
            let pp = self.prover_param.as_ref();
            let is: &mut P::State = &mut self.index_state;
            let vs: &mut P::State = &mut self.value_state;
            let (idx_fma, val_fma) = rayon::join(
                || P::fma_state(pp, is, one, &delta_index_state),
                || P::fma_state(pp, vs, one, &delta_value_state),
            );
            idx_fma?;
            val_fma?;
        }
        #[cfg(feature = "tracing_instrument")]
        drop(_combine_span);
        log_rss_ctx("phase1.post_combine", &format!("epoch={}", _rss_epoch));
        if super::instrument::publish_profile_enabled() {
            eprintln!(
                "[pub-profile] phase1.commit_combine: {:.3} ms",
                _com_combine_ms,
            );
            eprintln!(
                "[pub-profile] phase1.fma_state_parallel: {:.3} ms",
                _fma_t.elapsed().as_secs_f64() * 1000.0,
            );
        }

        self.pending = Some(PendingPublish {
            delta_index_poly,
            delta_value_poly,
            delta_index_com,
            delta_value_com,
            delta_index_state,
            delta_value_state,
            writes: Vec::new(),
        });
        log_rss_ctx("phase1.exit", &format!("epoch={}", _rss_epoch));
        if super::instrument::publish_profile_enabled() {
            eprintln!(
                "[pub-profile] PHASE1_TOTAL: {:.3} ms",
                _phase1_total_t.elapsed().as_secs_f64() * 1000.0,
            );
        }

        Ok((new_index_com, new_value_com))
    }

    /// Second half of a publish: apply the chain scalars to the rand
    /// polynomials (homomorphically on commitments and prover state),
    /// re-randomise the value chain's hiding term with its Schnorr
    /// proof (paper §7), and record the new epoch.
    #[cfg_attr(
        feature = "tracing_instrument",
        tracing::instrument(level = "debug", skip_all, name = "Aegon::AdvanceEpoch")
    )]
    fn advance_epoch(
        &mut self,
        new_r_index: E::ScalarField,
        new_r_value: E::ScalarField,
    ) -> Result<EpochCommitment<E, P>, AegonError>
    where
        P::Proof: Clone,
    {
        let _phase2_total_t = std::time::Instant::now();
        let _rss_epoch = self.epoch;
        log_rss_ctx("phase2.enter", &format!("epoch={}", _rss_epoch));
        let PendingPublish {
            delta_index_poly,
            delta_value_poly,
            delta_index_com,
            delta_value_com,
            delta_index_state,
            delta_value_state,
            writes,
        } = self
            .pending
            .take()
            .ok_or_else(|| AegonError::Config("no pending publish".into()))?;

        // History (paper §7.2): before this publish, while the live rand
        // polynomials still hold it, `rand_value` at each changed slot and
        // `rand_index` at each newly registered label's slot.
        let _history_t = std::time::Instant::now();
        let before: Vec<Before<E, P>> = {
            use rayon::prelude::*;
            let (pp, dims) = (self.prover_param.as_ref(), &self.dims);
            let (rv, rv_com, rv_state) = (
                &self.rand_value_poly,
                &self.rand_value_commitment,
                &self.rand_value_state,
            );
            let (ri, ri_com, ri_state) = (
                &self.rand_index_poly,
                &self.rand_index_commitment,
                &self.rand_index_state,
            );
            writes
                .par_iter()
                .map(|w| {
                    let value = w
                        .changed
                        .then(|| {
                            open_at_point_non_zk::<E, P>(
                                pp,
                                rv,
                                rv_com,
                                rv_state,
                                &w.slot_bits,
                                dims,
                            )
                        })
                        .transpose()?;
                    let index = w
                        .registered_ctr
                        .is_some()
                        .then(|| {
                            open_at_point_non_zk::<E, P>(
                                pp,
                                ri,
                                ri_com,
                                ri_state,
                                &w.slot_bits,
                                dims,
                            )
                        })
                        .transpose()?;
                    Ok((value, index))
                })
                .collect::<Result<_, AegonError>>()?
        };
        let _history_before_ms = _history_t.elapsed().as_secs_f64() * 1000.0;
        let history_open_ns = _history_t.elapsed().as_nanos() as u64;

        // Update rand polynomials in place: `rand_{n+1} = rand_n + r · ∆`,
        // using the explicit delta polynomials stashed by phase 1 (we
        // don't need prev/new pairs because the delta IS poly_{n+1} −
        // poly_n by construction in phase 1). Cost is
        // `O(|support(∆)|)`. The index and value updates touch disjoint
        // fields of `self` and can run on two rayon threads.
        let _rand_update_t = std::time::Instant::now();
        {
            let rip: &mut SparseMultilinearExtension<E::ScalarField> = &mut self.rand_index_poly;
            let rvp: &mut SparseMultilinearExtension<E::ScalarField> = &mut self.rand_value_poly;
            rayon::join(
                || update_rand_with_delta(rip, &delta_index_poly, new_r_index),
                || update_rand_with_delta(rvp, &delta_value_poly, new_r_value),
            );
        }
        if super::instrument::publish_profile_enabled() {
            eprintln!(
                "[pub-profile] phase2.update_rand_polys_parallel: {:.3} ms",
                _rand_update_t.elapsed().as_secs_f64() * 1000.0,
            );
        }

        // Homomorphic combine on rand commitments / states — done IN
        // PLACE on `self.rand_*`. After this block, all four rand_*
        // fields on self hold the NEW (post-publish) values.
        //   self.rand_X_commitment = rand_X_commitment + r_X · delta_X_com
        //   self.rand_X_state     += r_X · delta_X_state    (sparse FMA)
        // The `+ r_X ·` part is one scalar-mul on the commitment group
        // element and `O(k · batch)` group ops on the state (only
        // touched cells get updated — see `KZHKState::iadd_scaled`).
        // The two FMAs touch disjoint state fields ⇒ split-borrow +
        // rayon::join.
        #[cfg(feature = "tracing_instrument")]
        let _combine_rand_span =
            tracing::debug_span!("Aegon::Phase2::CombineRandHomomorphic").entered();
        // Capture the PRE-update commitments before the homomorphic
        // shift overwrites them — the sigma proof below has to bind to
        // them in the Fiat-Shamir transcript exactly as the auditor
        // will see them in `prev: EpochCommitment`.
        let prev_value_com_for_audit = self.value_commitment.clone() - delta_value_com.clone();
        let prev_rand_value_com_for_audit = self.rand_value_commitment.clone();

        let _rand_combine_t = std::time::Instant::now();
        let new_rand_index_com =
            self.rand_index_commitment.clone() + delta_index_com.clone() * new_r_index;
        let new_rand_value_com =
            self.rand_value_commitment.clone() + delta_value_com.clone() * new_r_value;
        self.rand_index_commitment = new_rand_index_com.clone();
        self.rand_value_commitment = new_rand_value_com.clone();
        let _rand_com_combine_ms = _rand_combine_t.elapsed().as_secs_f64() * 1000.0;
        let _rand_fma_t = std::time::Instant::now();
        {
            let pp = self.prover_param.as_ref();
            let ris: &mut P::State = &mut self.rand_index_state;
            let rvs: &mut P::State = &mut self.rand_value_state;
            let (rfi, rfv) = rayon::join(
                || P::fma_state(pp, ris, new_r_index, &delta_index_state),
                || P::fma_state(pp, rvs, new_r_value, &delta_value_state),
            );
            rfi?;
            rfv?;
        }

        // ---- Audit-path re-randomisation (zk only) -----------------
        //
        // After the homomorphic update above, `rand_value_commitment`
        // carries `tau_chained = tau_rand_n + r · (tau_val_{n+1} −
        // tau_val_n)`. Republishing that is unsafe: the joint
        // distribution of taus across epochs lives in a strict
        // subspace, and openings on `rand_value` across epochs become
        // linearly correlated — the privacy proof's simulator
        // (paper App. D Fig. 13) can no longer match the real
        // distribution.
        //
        // Fix per paper §7: pick a fresh independent
        // `tau_rand_value_{n+1}`, shift the commitment by
        // `(tau_fresh − tau_chained) · h`, update the state's tau
        // accordingly, and ship a Schnorr proof of knowledge of the
        // residue `c = tau_fresh − tau_chained` to the auditor. The
        // residue lives entirely on the `h`-axis, so the underlying
        // polynomial still satisfies the chain rule — the auditor
        // verifies that by checking the Schnorr proof instead of the
        // bare group equality.
        //
        // Done BEFORE the post-update openings below so the cached
        // non-zk openings later get re-masked against `tau_fresh`,
        // matching what's now in the hiding commitment.
        let rand_update_ns = _rand_update_t.elapsed().as_nanos() as u64;
        let _audit_proof_t = std::time::Instant::now();
        let audit_value_blinding_proof = if self.prover_param.is_zk() {
            let mut audit_rng = audit_path_csprng();
            let pp = self.prover_param.as_ref();
            // Sample fresh tau, derive the shift, apply it to both the
            // commitment and the state. The trait method does the
            // tau swap on the State (KZH stores it inside) and hands
            // back `delta_tau = tau_new - tau_old` as a field
            // element — the rest of the audit path is pure field
            // arithmetic and stays generic.
            let delta_tau =
                P::rerandomise_hiding_scalar(&mut self.rand_value_state, &mut audit_rng)
                    .expect("zk SRS has a hiding state");
            let bump = P::scaled_mask_generator_pp(pp, &self.rand_value_commitment, delta_tau)
                .expect("zk SRS exposes h");
            self.rand_value_commitment = self.rand_value_commitment.clone() + bump;
            // Build the Schnorr proof over the public chain inputs.
            // `next_rand_value` is the re-randomised commitment we
            // just installed on self.
            super::sigma::prove::<E, P, _>(
                pp,
                &self.rand_value_commitment,
                &prev_value_com_for_audit,
                &self.value_commitment,
                &prev_rand_value_com_for_audit,
                &self.rand_value_commitment,
                new_r_value,
                delta_tau,
                &self.audit_fs,
                &mut audit_rng,
            )
        } else {
            // Non-hiding SRS — no blinding term anywhere, audit
            // equation holds exactly with `residue == 0` and no proof
            // is needed.
            None
        };
        let audit_proof_ns = _audit_proof_t.elapsed().as_nanos() as u64;
        #[cfg(feature = "tracing_instrument")]
        drop(_combine_rand_span);
        log_rss_ctx("phase2.post_rand_combine", &format!("epoch={}", _rss_epoch));
        if super::instrument::publish_profile_enabled() {
            eprintln!(
                "[pub-profile] phase2.rand_commit_combine: {:.3} ms",
                _rand_com_combine_ms,
            );
            eprintln!(
                "[pub-profile] phase2.rand_fma_state_parallel: {:.3} ms",
                _rand_fma_t.elapsed().as_secs_f64() * 1000.0,
            );
        }

        // Finalize the new epoch. `self.*` already holds the new
        // commitments / states / polynomials (mutated in place during
        // phase 1 and earlier in this phase), so the only state we
        // still need to update here is the Fiat-Shamir chain randomness
        // and the epoch counter.
        #[cfg(feature = "tracing_instrument")]
        let _finalize_span = tracing::debug_span!("Aegon::Phase2::FinalizeEpoch").entered();
        self.r_index = new_r_index;
        self.r_value = new_r_value;
        self.epoch += 1;

        let (publish_value_tau, publish_rand_value_tau) = self.snapshot_value_taus();
        self.epoch_history.insert(
            self.epoch,
            EpochSnapshot {
                index_commitment: self.index_commitment.clone(),
                value_commitment: self.value_commitment.clone(),
                rand_index_commitment: self.rand_index_commitment.clone(),
                rand_value_commitment: self.rand_value_commitment.clone(),
                value_tau: publish_value_tau,
                rand_value_tau: publish_rand_value_tau,
                audit_value_blinding_proof,
            },
        );
        #[cfg(feature = "tracing_instrument")]
        drop(_finalize_span);

        let _history_after_t = std::time::Instant::now();
        self.record_history(writes, before)?;
        self.publish_cost = PublishCost {
            commit_ns: 0,
            rand_update_ns,
            audit_proof_ns,
            history_open_ns,
            history_record_ns: _history_after_t.elapsed().as_nanos() as u64,
        };
        if super::instrument::publish_profile_enabled() {
            eprintln!(
                "[pub-profile] phase2.history: {:.3} ms (before {:.3} ms)",
                _history_after_t.elapsed().as_secs_f64() * 1000.0 + _history_before_ms,
                _history_before_ms,
            );
        }
        log_rss_ctx("phase2.exit", &format!("epoch={}", self.epoch));
        if super::instrument::publish_profile_enabled() {
            eprintln!(
                "[pub-profile] PHASE2_TOTAL: {:.3} ms",
                _phase2_total_t.elapsed().as_secs_f64() * 1000.0,
            );
        }

        Ok(self.current_commitment())
    }

    /// The slot holding `label` and its probe counter, or `None` if the
    /// label is not in the dictionary. Walks the VRF probe sequence and
    /// stops at the first empty slot: placement takes the first free
    /// slot and labels never move, so the label cannot be further on.
    pub fn find_label_slot(&self, label: &Label) -> Option<(Vec<bool>, u64)> {
        let h_label = H::h_f(label);
        for ctr in 0u64.. {
            let slot_bits = self.slot_vrf.evaluate_h_bits(ctr, label, self.log_capacity);
            let slot_idx = bool_index_to_usize(&slot_bits, &self.dims);
            match self.index_poly.evaluations.get(&slot_idx) {
                Some(stored) if *stored == h_label => return Some((slot_bits, ctr)),
                Some(_) => continue, // collision with a different label
                None => return None, // empty slot reached → label absent
            }
        }
        None
    }

    /// The probe positions `H_bits(0..=ctr0, label)` with their VRF
    /// proofs, for lookup proofs.
    fn prove_probes(&self, label: &[u8], ctr0: u64) -> Vec<(Vec<bool>, [u8; VRF_PROOF_BYTES])> {
        (0..=ctr0)
            .map(|ctr| self.slot_vrf.prove_h_bits(ctr, label, self.log_capacity))
            .collect()
    }

    /// Helper: hiding-open `poly` at `slot_bits` using the masking-
    /// server protocol. Used by every value-side opening that goes to
    /// users (value-poly lookups, and `rand_value` now in history
    /// proofs).
    ///
    /// If `self.masking_client` is set, fetches a one-shot package
    /// from the masking server. Otherwise (typical for tests) it
    /// generates a package inline against `self.prover_param` — only
    /// works when the SRS is hiding, but tests are the only path that
    /// hits the fallback.
    fn open_value_side_at_point(
        &self,
        poly: &SparseMultilinearExtension<E::ScalarField>,
        com: &P::Commitment,
        state: &P::State,
        slot_bits: &[bool],
        transcript_label: &'static [u8],
    ) -> Result<(E::ScalarField, P::Proof), AegonError> {
        // The masking-server protocol requires a hiding SRS: the
        // polynomial's commit-time `tau_f` is needed to compute
        // `rho_prime = alpha * tau_f + rho`. On a non-hiding SRS the
        // commitment has no `tau_f * h` term, so the consumer can't
        // construct a valid ZK opening from a masking package —
        // fall back to a plain non-ZK opening. Keeps tests that run
        // with `private = false` working without a masking server,
        // while production (hiding SRS + masking client) always goes
        // through the ZK path.
        if !self.prover_param.is_zk() {
            return open_at_point_non_zk::<E, P>(
                self.prover_param.as_ref(),
                poly,
                com,
                state,
                slot_bits,
                &self.dims,
            );
        }
        let package = self.fetch_packages(1)?.pop().expect("one package");
        self.open_value_side_with_package(poly, com, state, slot_bits, transcript_label, &package)
    }

    /// [`Self::open_value_side_at_point`] on a hiding SRS, with the
    /// masking package already fetched.
    fn open_value_side_with_package(
        &self,
        poly: &SparseMultilinearExtension<E::ScalarField>,
        com: &P::Commitment,
        state: &P::State,
        slot_bits: &[bool],
        transcript_label: &'static [u8],
        package: &P::MaskingPackage,
    ) -> Result<(E::ScalarField, P::Proof), AegonError> {
        let point = bool_index_to_point::<E::ScalarField>(slot_bits);
        let usize_idx = bool_index_to_usize(slot_bits, &self.dims);
        let evaluation = poly
            .evaluations
            .get(&usize_idx)
            .copied()
            .unwrap_or_else(<E::ScalarField as Zero>::zero);
        let mut tr = P::Transcript::new(transcript_label);
        let (proof, _) = P::open_zk_with_package(
            self.prover_param.as_ref(),
            com,
            DenseOrSparseMLERef::Sparse(poly),
            &point,
            state,
            &mut tr,
            package,
        )?;
        Ok((evaluation, proof))
    }

    /// Fetches `count` masking packages from the masking source in one
    /// request. Hiding mode always has a masking source.
    fn fetch_packages(&self, count: usize) -> Result<Vec<P::MaskingPackage>, AegonError> {
        let source = self.masking_client.as_ref().ok_or_else(|| {
            AegonError::Config(
                "hiding-mode Aegon missing a MaskingSource — this should be impossible".into(),
            )
        })?;
        source
            .fetch_packages(self.log_capacity, count)
            .map_err(|e| AegonError::Config(format!("masking fetch: {e}")))
    }

    /// Open the current `index_poly` commitment at `slot_bits`.
    /// Label-side opening: auto-dispatch on SRS hiding-ness. Under a
    /// hiding SRS this is still ZK (via the PCS's inline sampling) —
    /// the masking-server protocol is intentionally value-side only,
    /// so labels skip the round-trip and pay the inline cost instead.
    pub fn open_index_at_slot(
        &self,
        slot_bits: &[bool],
    ) -> Result<(E::ScalarField, P::Proof), AegonError> {
        // Label commitments are plain (no `tau*h`), so the opening
        // must be plain too — match `commit_with_aux_non_zk` in
        // `init`/`restore`.
        open_at_point_non_zk::<E, P>(
            self.prover_param.as_ref(),
            &self.index_poly,
            &self.index_commitment,
            &self.index_state,
            slot_bits,
            &self.dims,
        )
    }

    /// Open the current `value_poly` commitment at `slot_bits`.
    /// Value-side opening — hiding (ZK) via the masking-server
    /// protocol.
    pub fn open_value_at_slot(
        &self,
        slot_bits: &[bool],
    ) -> Result<(E::ScalarField, P::Proof), AegonError> {
        self.open_value_side_at_point(
            &self.value_poly,
            &self.value_commitment,
            &self.value_state,
            slot_bits,
            b"aegon.value.open",
        )
    }

    /// Open the live `rand_value_poly` at `slot_bits`. Value-side
    /// opening — hiding (ZK) via the masking-server protocol.
    pub fn open_rand_value_at_slot_current(
        &self,
        slot_bits: &[bool],
    ) -> Result<(E::ScalarField, P::Proof), AegonError> {
        self.open_value_side_at_point(
            &self.rand_value_poly,
            &self.rand_value_commitment,
            &self.rand_value_state,
            slot_bits,
            b"aegon.rand_value.open",
        )
    }

    /// Open the live `rand_index_poly` at `slot_bits` (plain, like
    /// every label-side opening).
    pub fn open_rand_index_at_slot_current(
        &self,
        slot_bits: &[bool],
    ) -> Result<(E::ScalarField, P::Proof), AegonError> {
        // Label-side: plain commit ⇒ plain opening.
        open_at_point_non_zk::<E, P>(
            self.prover_param.as_ref(),
            &self.rand_index_poly,
            &self.rand_index_commitment,
            &self.rand_index_state,
            slot_bits,
            &self.dims,
        )
    }

    fn set_value(&mut self, usize_index: usize, value: E::ScalarField) {
        if value.is_zero() {
            self.value_poly.evaluations.remove(&usize_index);
        } else {
            self.value_poly.evaluations.insert(usize_index, value);
        }
    }

    /// Prove the current value of `label`: the
    /// open-addressing probe walk plus the opening at the resolved slot.
    pub fn lookup(&self, label: &Label) -> Result<LookupProof<E, P>, AegonError> {
        self.lookup_with_cost(label).map(|(p, _)| p)
    }

    /// [`Self::lookup`], also returning its server time by part.
    pub fn lookup_with_cost(
        &self,
        label: &Label,
    ) -> Result<(LookupProof<E, P>, LookupCost), AegonError> {
        let (bool_index, ctr0) = self
            .label_table
            .get(label)
            .ok_or_else(|| AegonError::UnknownLabel(label.clone()))?;
        let mut cost = LookupCost::default();

        // Label-side: plain commit ⇒ plain index-probe openings.
        let t = Instant::now();
        let vrf = self.prove_probes(label, *ctr0);
        cost.label_vrf_ns = ns(t);
        debug_assert_eq!(&vrf[*ctr0 as usize].0, bool_index);
        let t = Instant::now();
        let mut probes = Vec::with_capacity(vrf.len());
        for (probe_bits, _) in &vrf {
            let (evaluation, proof) = open_at_point_non_zk::<E, P>(
                self.prover_param.as_ref(),
                &self.index_poly,
                &self.index_commitment,
                &self.index_state,
                probe_bits,
                &self.dims,
            )?;
            probes.push((evaluation, proof));
        }
        cost.label_open_ns = ns(t);

        // Value-side: the value-poly opening goes to the user, so
        // it's hiding (ZK) via the masking-server protocol.
        let t = Instant::now();
        let (value_evaluation, value_proof) = self.open_value_side_at_point(
            &self.value_poly,
            &self.value_commitment,
            &self.value_state,
            bool_index,
            b"aegon.value.open",
        )?;
        cost.value_open_ns = ns(t);

        let proof = LookupProof {
            ctr0: *ctr0,
            probes,
            vrf_proofs: vrf.into_iter().map(|(_, p)| p).collect(),
            value_evaluation,
            value_proof,
        };
        Ok((proof, cost))
    }

    /// Writes the history records of one publish (paper §7.2), at the
    /// new epoch. `before[i]` holds, from before the publish, `rand_value`
    /// at `writes[i]`'s slot (iff its value changed) and `rand_index` there
    /// (iff the label is new).
    fn record_history(
        &self,
        writes: Vec<LabelWrite>,
        before: Vec<Before<E, P>>,
    ) -> Result<(), AegonError> {
        use rayon::prelude::*;
        let (pp, dims, vrf, history) = (
            self.prover_param.as_ref(),
            &self.dims,
            &self.slot_vrf,
            self.history.as_ref(),
        );
        let (epoch, log_capacity, retention) =
            (self.epoch, self.log_capacity, self.history_retention);
        let rand_index = (
            &self.rand_index_poly,
            &self.rand_index_commitment,
            &self.rand_index_state,
        );
        let value = (&self.value_poly, &self.value_commitment, &self.value_state);
        let rand_value = (
            &self.rand_value_poly,
            &self.rand_value_commitment,
            &self.rand_value_state,
        );
        // The stored records this publish extends (labels already
        // registered whose value changed), read in one batch: a store may
        // be a database, where one read per label would dominate.
        let extends: Vec<bool> = writes
            .iter()
            .zip(&before)
            .map(|(w, (_, index_before))| {
                w.changed && !(w.registered_ctr.is_some() && index_before.is_some())
            })
            .collect();
        let wanted: Vec<&[u8]> = writes
            .iter()
            .zip(&extends)
            .filter(|(_, &e)| e)
            .map(|(w, _)| w.label.as_slice())
            .collect();
        let mut found = history.get_many(&wanted)?.into_iter();
        let stored: Vec<Option<Vec<u8>>> = extends
            .iter()
            .map(|&e| if e { found.next().flatten() } else { None })
            .collect();
        let records = writes
            .into_par_iter()
            .zip(before)
            .zip(stored)
            .filter(|((w, _), _)| w.changed || w.registered_ctr.is_some())
            .map(|((w, (before, index_before)), stored)| {
                let mut record = match (w.registered_ctr, index_before) {
                    (Some(ctr0), Some(index_before_registration)) => LabelRecord::<E, P> {
                        registered: epoch,
                        index_before_registration,
                        index_at_registration: (0..=ctr0)
                            .map(|ctr| {
                                let bits = vrf.evaluate_h_bits(ctr, &w.label, log_capacity);
                                let (poly, com, state) = rand_index;
                                open_at_point_non_zk::<E, P>(pp, poly, com, state, &bits, dims)
                            })
                            .collect::<Result<_, _>>()?,
                        changes: Vec::new(),
                        truncated: false,
                    },
                    _ => decode_record(stored, &w.label)?,
                };
                if let Some(before) = before {
                    let (poly, com, state) = value;
                    let (_, value_opening) =
                        open_at_point_non_zk::<E, P>(pp, poly, com, state, &w.slot_bits, dims)?;
                    let (poly, com, state) = rand_value;
                    let after =
                        open_at_point_non_zk::<E, P>(pp, poly, com, state, &w.slot_bits, dims)?;
                    record.changes.push(StoredChange {
                        epoch,
                        value: w.value,
                        value_opening,
                        before,
                        after,
                    });
                    if record.changes.len() > retention {
                        let drop = record.changes.len() - retention;
                        record.changes.drain(..drop);
                        record.truncated = true;
                    }
                }
                let mut bytes = Vec::with_capacity(record.compressed_size());
                record
                    .serialize_compressed(&mut bytes)
                    .map_err(|e| AegonError::Config(format!("history record: {e}")))?;
                Ok((w.label, bytes))
            })
            .collect::<Result<Vec<_>, AegonError>>()?;
        history.put(records)
    }

    /// The `n` most recent value changes of `label`, with proof (paper
    /// §7.2; verify with [`crate::verify_history`]) of what `mode`
    /// covers. Fewer come back only if they are the label's whole
    /// history (proven complete in [`HistoryMode::Full`]). Errors with
    /// [`AegonError::HistoryNotRetained`] if `n` reaches past the
    /// changes kept.
    pub fn history(
        &self,
        label: &Label,
        n: usize,
        mode: HistoryMode,
    ) -> Result<HistoryProof<E, P>, AegonError>
    where
        Self: Sync,
    {
        self.history_with_cost(label, n, mode).map(|(p, _)| p)
    }

    /// [`Self::history`], also returning its server time by part.
    pub fn history_with_cost(
        &self,
        label: &Label,
        n: usize,
        mode: HistoryMode,
    ) -> Result<(HistoryProof<E, P>, HistoryCost), AegonError>
    where
        // The value-side openings run on scoped threads.
        Self: Sync,
    {
        if n == 0 {
            return Err(AegonError::Config("history of 0 changes".into()));
        }
        let mut cost = HistoryCost::default();
        let (lookup, lookup_cost) = self.lookup_with_cost(label)?;
        cost.lookup = lookup_cost;
        let (slot_bits, ctr0) = self.label_table[label].clone();
        let t = Instant::now();
        let record = decode_record::<E, P>(self.history.get(label)?, label)?;
        cost.record_read_ns = ns(t);
        let kept = record.changes.len();
        if n > kept && record.truncated {
            return Err(AegonError::HistoryNotRetained { requested: n, kept });
        }
        let full = mode == HistoryMode::Full;
        let complete = full && n >= kept && !record.truncated;

        // Keep what the mode shows (see `ValueChange`): in unchanged mode
        // no `value` openings, no `before` on the first change, and only
        // the last (current) value.
        let mut stored = record.changes;
        stored.drain(..kept.saturating_sub(n));
        let shown = stored.len();
        let mut changes: Vec<ValueChange<E, P>> = stored
            .into_iter()
            .enumerate()
            .map(|(i, c)| ValueChange {
                epoch: c.epoch,
                value: (full || i + 1 == shown).then_some(c.value),
                value_opening: full.then_some(c.value_opening),
                before: (full || i > 0).then_some(c.before),
                after: c.after,
            })
            .collect();

        let t = Instant::now();
        let index_now = if record.registered < self.epoch {
            (0..=ctr0)
                .map(|ctr| {
                    let bits = self.slot_vrf.evaluate_h_bits(ctr, label, self.log_capacity);
                    self.open_rand_index_at_slot_current(&bits)
                })
                .collect::<Result<_, _>>()?
        } else {
            Vec::new()
        };
        cost.label_ns = ns(t);

        // Value side: 3 re-masks per change shown, plus a fresh hiding
        // opening of the live `rand_value` when the last change is
        // older than now. All their masking packages come in one
        // request, and the openings run concurrently.
        let t = Instant::now();
        let last = changes
            .last()
            .expect("a registered label has a change")
            .epoch;
        let want_now = last < self.epoch;
        let value_now = if self.prover_param.is_zk() {
            // One masking package per value-side opening shown.
            enum Part {
                Value,
                Before,
                After,
            }
            let mut jobs = Vec::new();
            for (i, c) in changes.iter().enumerate() {
                if let (Some(v), Some(p)) = (&c.value, &c.value_opening) {
                    jobs.push((i, Part::Value, c.epoch, false, (H::h_f(v), p.clone())));
                }
                if let Some(b) = &c.before {
                    jobs.push((i, Part::Before, c.epoch - 1, true, b.clone()));
                }
                jobs.push((i, Part::After, c.epoch, true, c.after.clone()));
            }
            let mut packages = self.fetch_packages(jobs.len() + usize::from(want_now))?;
            let now_package = if want_now { packages.pop() } else { None };
            let slot_bits = &slot_bits;
            std::thread::scope(|scope| {
                // Scoped OS threads, not rayon: the MSMs inside build
                // their own per-chunk pools, which overflow rayon
                // worker stacks.
                let now = now_package.map(|pkg| {
                    scope.spawn(move || {
                        self.open_value_side_with_package(
                            &self.rand_value_poly,
                            &self.rand_value_commitment,
                            &self.rand_value_state,
                            slot_bits,
                            b"aegon.rand_value.open",
                            &pkg,
                        )
                    })
                });
                let handles: Vec<_> = jobs
                    .into_iter()
                    .zip(&packages)
                    .map(|((i, part, epoch, rand, opening), pkg)| {
                        let h =
                            scope.spawn(move || self.mask(epoch, rand, slot_bits, opening, pkg));
                        (i, part, h)
                    })
                    .collect();
                for (i, part, h) in handles {
                    let masked = join(h)?;
                    let c = &mut changes[i];
                    match part {
                        Part::Value => c.value_opening = Some(masked.1),
                        Part::Before => c.before = Some(masked),
                        Part::After => c.after = masked,
                    }
                }
                now.map(join).transpose()
            })?
        } else if want_now {
            Some(self.open_rand_value_at_slot_current(&slot_bits)?)
        } else {
            None
        };
        cost.value_ns = ns(t);
        let proof = HistoryProof {
            lookup,
            registered: record.registered,
            index_before_registration: full.then_some(record.index_before_registration),
            index_at_registration: record.index_at_registration,
            index_now,
            complete,
            changes,
            value_now,
        };
        Ok((proof, cost))
    }

    /// Masks a stored plain value-side opening at `slot_bits`, made at
    /// `epoch` against `rand_value` (`rand`) or `value`, into a hiding
    /// one with `package`. Hiding SRS only.
    fn mask(
        &self,
        epoch: u64,
        rand: bool,
        slot_bits: &[bool],
        (evaluation, proof): Opening<E, P>,
        package: &P::MaskingPackage,
    ) -> Result<Opening<E, P>, AegonError> {
        let snap = self
            .epoch_history
            .get(&epoch)
            .ok_or(AegonError::InvalidEpoch(epoch))?;
        let (com, tau, transcript) = if rand {
            (
                &snap.rand_value_commitment,
                &snap.rand_value_tau,
                &b"aegon.rand_value.open"[..],
            )
        } else {
            (
                &snap.value_commitment,
                &snap.value_tau,
                &b"aegon.value.open"[..],
            )
        };
        let tau = tau
            .as_ref()
            .ok_or_else(|| AegonError::Config("hiding SRS without tau".into()))?;
        let mut tr = P::Transcript::new(transcript);
        let proof = P::remask_with_package(
            self.prover_param.as_ref(),
            com,
            &bool_index_to_point::<E::ScalarField>(slot_bits),
            &evaluation,
            proof,
            tau,
            &mut tr,
            package,
        )?;
        Ok((evaluation, proof))
    }
}

fn ns(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

/// Decodes a stored history record (written by this process, so not
/// re-validated).
fn decode_record<E: Pairing, P: AegonPcs<E>>(
    bytes: Option<Vec<u8>>,
    label: &[u8],
) -> Result<LabelRecord<E, P>, AegonError> {
    let bytes = bytes.ok_or_else(|| AegonError::UnknownLabel(label.to_vec()))?;
    LabelRecord::deserialize_compressed_unchecked(&bytes[..])
        .map_err(|e| AegonError::Config(format!("history record: {e}")))
}

// ---------- helpers --------------------------------------------------

/// The first free slot on `label`'s probe sequence from probe `start`
/// on: free means empty in `index` and not in `claimed` (slots taken
/// earlier in the same batch). Returns the slot and its probe counter.
fn free_slot<F: ark_ff::Field>(
    vrf: &VrfProver,
    index: &SparseMultilinearExtension<F>,
    dims: &[usize],
    log_capacity: usize,
    label: &[u8],
    start: u64,
    claimed: &std::collections::HashSet<usize>,
) -> Result<(Vec<bool>, u64), AegonError> {
    let capacity = 1usize << log_capacity;
    for ctr in start..(capacity as u64) {
        let bits = vrf.evaluate_h_bits(ctr, label, log_capacity);
        let idx = bool_index_to_usize(&bits, dims);
        let occupied =
            index.evaluations.get(&idx).is_some_and(|v| !v.is_zero()) || claimed.contains(&idx);
        if !occupied {
            return Ok((bits, ctr));
        }
    }
    Err(AegonError::DictionaryFull { capacity })
}

/// Explicit non-ZK opener — always produces a plain
/// `({D_j}, f_tail)` proof regardless of whether the SRS is hiding.
/// Used for:
/// * label-side openings (the masking-server protocol is value-side
///   only, so the label-side stays cheap and non-hiding by design),
/// * publish-time stored openings (the user-facing
///   "the masking server is not called in the publish path" rule —
///   stored value-side openings get re-masked at history-lookup time
///   via [`P::remask_with_package`]).
fn open_at_point_non_zk<E, P>(
    pp: &P::ProverParam,
    poly: &SparseMultilinearExtension<E::ScalarField>,
    com: &P::Commitment,
    state: &P::State,
    slot_bits: &[bool],
    dims: &[usize],
) -> Result<(E::ScalarField, P::Proof), AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    let point = bool_index_to_point::<E::ScalarField>(slot_bits);
    let usize_idx = bool_index_to_usize(slot_bits, dims);
    let evaluation = poly
        .evaluations
        .get(&usize_idx)
        .copied()
        .unwrap_or_else(<E::ScalarField as Zero>::zero);
    let (proof, _) = P::open_non_zk(pp, com, DenseOrSparseMLERef::Sparse(poly), &point, state)?;
    Ok((evaluation, proof))
}

/// `commit` followed by `update_state`. KZH-k splits commitment from
/// per-row aux precomputation; PCSs that don't need aux state can
/// override `update_state` to a no-op. We always call it so every
/// backend gets a consistent commit→open contract.
/// Plain (non-hiding) variant of [`commit_with_aux`] used for the
/// **label-side** polynomials (`index_poly`, `rand_index_poly`).
/// Label polys carry no hiding overhead — no `tau*h` blinding in the
/// commitment, no `tau` in the state — regardless of whether the SRS
/// would otherwise support hiding. The masking-server protocol is
/// value-side only.
fn commit_with_aux_non_zk<E, P>(
    pp: &P::ProverParam,
    poly: &SparseMultilinearExtension<E::ScalarField>,
) -> Result<(P::Commitment, P::State), AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    let wrapped = DenseOrSparseMLE::Sparse(poly.clone());
    let (com, mut state) = P::commit_non_zk(pp, &wrapped)?;
    P::update_state(pp, &wrapped, &com, &mut state)?;
    Ok((com, state))
}

/// Hiding variant of [`commit_with_aux`] used for the **value-side**
/// polynomials (`value_poly`, `rand_value_poly`) when the SRS
/// supports hiding. Produces `C = <f, H_1> + tau*h` and stores the
/// polynomial's `tau` in the state — the masking-server protocol
/// reads it back as `tau_f` to compute `rho_prime = alpha*tau_f + rho`
/// at open time. Falls back to plain commit when the SRS is
/// non-hiding so test code using a plain SRS still works (value
/// openings just become non-ZK in that case).
fn commit_with_aux_value_side<E, P>(
    pp: &P::ProverParam,
    poly: &SparseMultilinearExtension<E::ScalarField>,
) -> Result<(P::Commitment, P::State), AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    P::ProverParam: aegon_crypto::pcs::PCSGlobalParam,
{
    let wrapped = DenseOrSparseMLE::Sparse(poly.clone());
    let (com, mut state) = if pp.is_zk() {
        P::commit_zk(pp, &wrapped)?
    } else {
        P::commit_non_zk(pp, &wrapped)?
    };
    P::update_state(pp, &wrapped, &com, &mut state)?;
    Ok((com, state))
}

/// Commit the empty value-side polynomial for the genesis epoch with
/// hiding scalar `tau = 0`, so the commitment is the identity.
///
/// The empty dictionary is public, so there is nothing to hide; and a
/// canonical genesis lets anyone, given only the public parameters,
/// derive the starting point of the dictionary's audit chain (which an
/// IVC auditor that comes online late needs). Later commitments stay
/// hiding: each publish adds a fresh delta commitment's `tau`, and
/// `rand_value`'s `tau` is re-randomised every epoch.
fn commit_genesis_value_side<E, P>(
    pp: &P::ProverParam,
    log_capacity: usize,
) -> Result<(P::Commitment, P::State), AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    P::ProverParam: aegon_crypto::pcs::PCSGlobalParam,
    P::Commitment: Clone + std::ops::Add<Output = P::Commitment>,
{
    let zero = SparseMultilinearExtension::from_evaluations(log_capacity, &[]);
    let (com, mut state) = commit_with_aux_value_side::<E, P>(pp, &zero)?;
    match P::set_hiding_scalar(&mut state, E::ScalarField::zero()) {
        Some(delta) => {
            let shift = P::scaled_mask_generator_pp(pp, &com, delta)
                .ok_or_else(|| AegonError::Config("hiding SRS without h".into()))?;
            Ok((com + shift, state))
        }
        None => Ok((com, state)),
    }
}

/// Free-fn analogue of [`Aegon::snapshot_value_taus`] for code paths
/// (init / restore / prefill) where `self` isn't yet built. Same
/// rule: under a hiding SRS, capture each value-side poly's `tau_f`
/// via `P::get_hiding_scalar`; under a non-hiding SRS, return
/// `(None, None)`.
fn extract_value_taus<E, P>(
    pp: &P::ProverParam,
    value_state: &P::State,
    rand_value_state: &P::State,
) -> (Option<P::HidingScalar>, Option<P::HidingScalar>)
where
    E: Pairing,
    P: AegonPcs<E>,
    P::ProverParam: aegon_crypto::pcs::PCSGlobalParam,
{
    if pp.is_zk() {
        (
            Some(P::get_hiding_scalar(value_state)),
            Some(P::get_hiding_scalar(rand_value_state)),
        )
    } else {
        (None, None)
    }
}

/// Build a fresh CSPRNG seeded from `/dev/urandom` for the publish-
/// path audit randomness (fresh `tau_rand_value` + Schnorr `k`).
/// Used once per publish in zk mode, where two field elements need
/// to be sampled independently of the chain randomness already
/// derived via Fiat-Shamir. Reading from `/dev/urandom` avoids
/// pulling in the `rand` crate's `OsRng` (gated behind an optional
/// feature here) while still giving us OS-provided entropy.
fn audit_path_csprng() -> rand_chacha::ChaCha20Rng {
    use ark_std::rand::SeedableRng;
    use std::io::Read;
    let mut seed = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .expect("/dev/urandom open")
        .read_exact(&mut seed)
        .expect("/dev/urandom read");
    rand_chacha::ChaCha20Rng::from_seed(seed)
}

/// `rand += r · (next - prev)` on sparse evaluation tables. The support
/// of the result is the union of the supports of `rand`, `prev`, and
/// `next`; we walk each non-zero entry of `(next - prev)` exactly once.
/// `rand += r · delta`, in place, touching only `delta`'s support.
///
/// Computes `rand += r · delta` slot by slot, dropping any slot whose
/// updated value becomes zero.
fn update_rand_with_delta<F: ark_ff::Field>(
    rand: &mut SparseMultilinearExtension<F>,
    delta: &SparseMultilinearExtension<F>,
    r: F,
) {
    for (idx, d) in &delta.evaluations {
        if d.is_zero() {
            continue;
        }
        let contribution = r * *d;
        let cur = rand.evaluations.get(idx).copied().unwrap_or(F::ZERO);
        let updated = cur + contribution;
        if updated.is_zero() {
            rand.evaluations.remove(idx);
        } else {
            rand.evaluations.insert(*idx, updated);
        }
    }
}

// `build_invariance_proof` + `build_chain_witness` used to live here.
// Both became dead code when the auditor switched to a commitment-
// homomorphism check: the prover no longer opens the four polynomials
// at a Fiat-Shamir random point, because every group element the
// auditor needs is already in the published `EpochCommitment`. See
// `audit::verify_invariance` for the verifier side.

/// Joins a scoped thread, re-raising its panic.
fn join<T>(h: std::thread::ScopedJoinHandle<'_, T>) -> T {
    h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
}
