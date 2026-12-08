//! One Aegon dictionary ([`Aegon`]) behind the [`vkd`] traits (feature
//! `vkd`), over BN254 and KZH-k as in the paper.
//!
//! - Lookup: Aegon's lookup proof. Aegon proofs do not carry the value, so
//!   [`AegonVkd`] keeps label→value alongside.
//! - History: the label's `n` most recent value changes (paper §7.2),
//!   from openings the dictionary stored when each change was published.
//!   It keeps the last [`DEFAULT_HISTORY_RETENTION`] changes per label
//!   ([`AegonVkd::with_history_retention`]), in memory, a database or a file
//!   ([`AegonVkd::with_history_store`]).
//! - Audit: `verify_invariance` on the two commitments (the audit proof is
//!   empty; the auditor carries the dictionary's Fiat-Shamir chain).
//! - Fast-forward ([`FastForwardScheme`], with [`AegonVkd::with_ivc`]):
//!   the dictionary folds every epoch into a Nova proof, and the
//!   fast-forward proof for epoch `e` is that proof, compressed. It shows
//!   every transition from genesis to `e` is valid, so a client that was
//!   offline checks one proof. The chain, its Fiat-Shamir challenges and
//!   its IVC belong to this dictionary alone: sharded, each shard has its
//!   own, and a client checks only its own shard's.
//! - Masking: in hiding mode the dictionary draws masking packages from a
//!   [`MaskingSet`] (see [`AegonVkd::masking`]); masking servers attach
//!   and detach at runtime, and without any the dictionary builds
//!   packages itself.
//!
//! The audit transcript is Poseidon ([`poseidon_audit_fs`]), which IVC
//! needs and the per-epoch auditor accepts equally.

use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, RwLock};

use crate::hash::VRF_PROOF_BYTES;
use crate::ivc::adapter::{
    epoch_commitments, epoch_sigma_witnesses, fs_params, hiding_generator, poseidon_audit_fs,
};
use crate::ivc::prover::{
    compress, AuditProof, CompressedAuditProof, CompressedProverKey, CompressedVerifierKey,
    IvcAuditParams, IvcAuditProver,
};
use crate::ivc::verifier::{initial_state, verify_compressed_ivc_audit};
use crate::masking::MaskingSet;
pub use crate::server::DEFAULT_HISTORY_RETENTION;
use crate::{
    presets, verify_history, verify_history_label, verify_history_value, verify_invariance,
    verify_lookup, verify_lookup_label, verify_lookup_value, Aegon, AuditState, EpochCommitment,
    HashSuite, HistoryMode, HistoryProof, HistoryStore, LookupCost, LookupProof, Sha256Hash,
    VerifierContext, VrfProver, VrfVerifier,
};
use aegon_crypto::pcs::kzhk::KZHK;
use aegon_crypto::pcs::{PCSGlobalParam, PolynomialCommitmentScheme};
use ark_bn254::{Bn254, Fr};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use async_trait::async_trait;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;

use vkd::wire::{Reader, Writer};
use vkd::{
    FastForwardScheme, FastForwardServer, Label, Result, Value, VkdError, VkdScheme, VkdServer,
    Wire,
};

/// The polynomial commitment scheme (KZH-k over BN254).
pub type Pcs = KZHK<Bn254>;
/// The PCS verifier key: what a client needs besides the slot-VRF key to
/// build its [`context`]. Small, and serializable, so clients can load it
/// from a file instead of deriving it from the SRS.
pub type VerifierKey = <Pcs as PolynomialCommitmentScheme<Bn254>>::VerifierParam;
/// Aegon's per-epoch commitment.
pub type AegonCommitment = EpochCommitment<Bn254, Pcs>;

/// Epochs whose folded IVC state a dictionary keeps for fast-forward proofs.
const IVC_RETAIN: usize = 4;

fn ark_wire<T: CanonicalSerialize>(t: &T) -> Vec<u8> {
    let mut v = Vec::with_capacity(t.compressed_size());
    t.serialize_compressed(&mut v)
        .expect("serialization into a Vec");
    v
}

fn ark_read<T: CanonicalDeserialize>(b: &[u8]) -> Result<T> {
    T::deserialize_compressed(b).map_err(|e| VkdError::Decode(e.to_string()))
}

fn dir_err(e: impl std::fmt::Display) -> VkdError {
    VkdError::Directory(e.to_string())
}

impl Wire for AegonCommitment {
    fn to_wire(&self) -> Vec<u8> {
        ark_wire(self)
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        ark_read(b)
    }
}

// ---------- IVC parameters ---------------------------------------------

/// Nova parameters and compression keys for one dictionary shape (slot
/// count and SRS). Deterministic in that shape, so every dictionary built
/// from the same SRS, and every auditor, can share one.
pub struct AegonIvc {
    params: Arc<IvcAuditParams>,
    pk: CompressedProverKey,
    vk: CompressedVerifierKey,
}

impl AegonIvc {
    /// Set up IVC for dictionaries with verifier context `ctx`, which must
    /// be hiding (the value chain's Schnorr proofs are part of the
    /// statement). Takes a couple of seconds.
    pub fn setup(ctx: &VerifierContext<Bn254, Pcs>) -> Result<Arc<Self>> {
        let h = hiding_generator(&ctx.verifier_param)
            .ok_or_else(|| VkdError::Invalid("fast-forward (IVC) needs a hiding SRS".into()))?;
        let params =
            Arc::new(IvcAuditParams::setup(fs_params(ctx.log_capacity), h).map_err(dir_err)?);
        let (pk, vk) = params.compression_keys().map_err(dir_err)?;
        Ok(Arc::new(Self { params, pk, vk }))
    }
}

/// Public parameters: the verifier context and, for fast-forward, the IVC
/// parameters.
#[derive(Clone)]
pub struct AegonParams {
    /// Lookup, history and per-epoch audit verification.
    pub ctx: VerifierContext<Bn254, Pcs>,
    /// Present iff fast-forward proofs are verified (the dictionary runs IVC).
    pub ivc: Option<Arc<AegonIvc>>,
}

// ---------- proofs -----------------------------------------------------

/// A value and Aegon's lookup proof for it.
#[derive(Clone)]
pub struct AegonLookupProof {
    /// The value.
    pub value: Value,
    /// The proof.
    pub proof: LookupProof<Bn254, Pcs>,
}

impl Wire for AegonLookupProof {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.bytes(&self.value).bytes(&ark_wire(&self.proof));
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let value = r.bytes()?.to_vec();
        let proof = ark_read(r.bytes()?)?;
        r.finish()?;
        Ok(Self { value, proof })
    }
}

/// A history query: the label's `changes` most recent value changes,
/// proving what `mode` covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AegonHistoryQuery {
    /// How many of the most recent changes to show.
    pub changes: u64,
    /// What to prove about them.
    pub mode: HistoryMode,
}

impl AegonHistoryQuery {
    /// Only that the value did not change in between (and since).
    pub fn unchanged(changes: u64) -> Self {
        Self {
            changes,
            mode: HistoryMode::Unchanged,
        }
    }
    /// Also each change itself, and completeness.
    pub fn full(changes: u64) -> Self {
        Self {
            changes,
            mode: HistoryMode::Full,
        }
    }
}

impl Wire for AegonHistoryQuery {
    fn to_wire(&self) -> Vec<u8> {
        let mode = match self.mode {
            HistoryMode::Unchanged => 0,
            HistoryMode::Full => 1,
        };
        let mut w = Writer::new();
        w.u64(self.changes).u32(mode);
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let changes = r.u64()?;
        let mode = match r.u32()? {
            0 => HistoryMode::Unchanged,
            1 => HistoryMode::Full,
            m => return Err(VkdError::Decode(format!("unknown history mode {m}"))),
        };
        r.finish()?;
        Ok(Self { changes, mode })
    }
}

/// A label's most recent value changes, with proof.
#[derive(Clone)]
pub struct AegonHistoryProof(pub HistoryProof<Bn254, Pcs>);

impl Wire for AegonHistoryProof {
    fn to_wire(&self) -> Vec<u8> {
        ark_wire(&self.0)
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        ark_read(b).map(Self)
    }
}

/// An audit proof: empty, since the per-epoch audit checks the two
/// commitments themselves.
#[derive(Clone, Debug, Default)]
pub struct AegonAuditProof;

impl Wire for AegonAuditProof {
    fn to_wire(&self) -> Vec<u8> {
        Vec::new()
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        Reader(b).finish()?;
        Ok(Self)
    }
}

/// A fast-forward proof: the compressed IVC proof (bincode-encoded Nova
/// `CompressedSNARK`) of every epoch from genesis to the commitment's.
#[derive(Clone, Debug)]
pub struct AegonFastForwardProof(pub Arc<Vec<u8>>);

impl Wire for AegonFastForwardProof {
    fn to_wire(&self) -> Vec<u8> {
        self.0.to_vec()
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        Ok(Self(Arc::new(b.to_vec())))
    }
}

// ---------- scheme ------------------------------------------------------

/// Aegon's verifiers, parameterised by its `H_F` hash.
pub struct AegonScheme<H = Sha256Hash>(PhantomData<fn() -> H>);

#[async_trait]
impl<H: HashSuite<Fr> + Send + Sync + 'static> VkdScheme for AegonScheme<H> {
    type Commitment = AegonCommitment;
    type PublicParams = AegonParams;
    type LookupProof = AegonLookupProof;
    type HistoryParams = AegonHistoryQuery;
    type HistoryProof = AegonHistoryProof;
    type AuditProof = AegonAuditProof;
    type AuditorState = AuditState<Fr>;

    fn commitment_epoch(c: &AegonCommitment) -> u64 {
        c.epoch
    }

    /// The audit follows the dictionary's Fiat-Shamir chain, which starts
    /// at epoch 0, so an auditor must start there.
    fn new_auditor_state(_: &AegonParams, _start: &AegonCommitment) -> AuditState<Fr> {
        AuditState::default()
    }

    fn verify_lookup(
        pp: &AegonParams,
        c: &AegonCommitment,
        label: &[u8],
        p: &AegonLookupProof,
    ) -> Result<Value> {
        let label = label.to_vec();
        if verify_lookup::<Bn254, Pcs, H>(&pp.ctx, c, &label, &p.value, &p.proof)
            .map_err(dir_err)?
        {
            Ok(p.value.clone())
        } else {
            Err(VkdError::verify("Aegon lookup"))
        }
    }

    fn history_epochs(p: &AegonHistoryProof, current: u64) -> Vec<u64> {
        p.0.epochs(current)
    }

    fn verify_history(
        pp: &AegonParams,
        cs: &[AegonCommitment],
        label: &[u8],
        q: &AegonHistoryQuery,
        p: &AegonHistoryProof,
    ) -> Result<()> {
        let n = q.changes as usize;
        verify_history::<Bn254, Pcs, H>(&pp.ctx, cs, &label.to_vec(), n, q.mode, &p.0)
            .map(|_| ())
            .map_err(|e| VkdError::verify(format!("Aegon history: {e}")))
    }

    async fn verify_audit(
        pp: &AegonParams,
        state: &mut AuditState<Fr>,
        prev: &AegonCommitment,
        next: &AegonCommitment,
        _: &AegonAuditProof,
    ) -> Result<()> {
        if next.epoch != prev.epoch + 1 {
            return Err(VkdError::verify("audit must cover one epoch transition"));
        }
        if verify_invariance::<Bn254, Pcs>(&pp.ctx, state, prev, next).map_err(dir_err)? {
            Ok(())
        } else {
            Err(VkdError::verify("Aegon invariance"))
        }
    }
}

#[async_trait]
impl<H: HashSuite<Fr> + Send + Sync + 'static> FastForwardScheme for AegonScheme<H> {
    type FastForwardProof = AegonFastForwardProof;

    /// Needs IVC parameters ([`AegonParams::ivc`]). The IVC starts at the
    /// canonical genesis, which every dictionary shares.
    async fn fast_forward_verify(
        pp: &AegonParams,
        c: &AegonCommitment,
        proof: &AegonFastForwardProof,
    ) -> Result<()> {
        let ivc = pp
            .ivc
            .as_ref()
            .ok_or_else(|| VkdError::Invalid("fast-forward needs IVC parameters".into()))?;
        let z0 = initial_state(&ivc.params, &canonical_genesis()).map_err(dir_err)?;
        let (snark, _): (CompressedAuditProof, usize) =
            bincode::serde::decode_from_slice(&proof.0, bincode::config::standard())
                .map_err(|e| VkdError::Decode(format!("IVC proof: {e}")))?;
        verify_compressed_ivc_audit(
            &ivc.params,
            &ivc.vk,
            &snark,
            c.epoch as usize,
            &z0,
            &epoch_commitments(c),
        )
        .map_err(|e| VkdError::verify(format!("fast-forward: {e}")))?;
        Ok(())
    }
}

/// The genesis commitment tuple of every Aegon dictionary: it commits the
/// empty polynomials with no hiding term, so all four points are the
/// identity.
pub fn canonical_genesis() -> Vec<crate::ivc::fs_poseidon::EpochPoints> {
    use ark_ec::AffineRepr;
    let o = ark_bn254::G1Affine::zero();
    vec![crate::ivc::fs_poseidon::EpochPoints {
        index: o,
        value: o,
        rand_index: o,
        rand_value: o,
    }]
}

// ---------- cost breakdowns (benchmarks) -------------------------------

fn lookup_cost_parts(prefix: &str, c: &LookupCost) -> Vec<(String, u64)> {
    vec![
        (format!("{prefix}label.vrf_ns"), c.label_vrf_ns),
        (format!("{prefix}label.open_ns"), c.label_open_ns),
        (format!("{prefix}value.open_ns"), c.value_open_ns),
    ]
}

fn size<T: CanonicalSerialize>(t: &T) -> u64 {
    t.compressed_size() as u64
}

fn timed<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let t = std::time::Instant::now();
    let r = f();
    (r, t.elapsed().as_nanos() as u64)
}

/// The client side of a lookup's cost, by part: verification time and
/// proof bytes of the label part (the probe walk: slot-VRF proofs and
/// `index` openings) and of the value part (the `value` opening).
/// Verifies the proof again, part by part; errors if it does not verify.
pub fn lookup_client_breakdown<H: HashSuite<Fr>>(
    pp: &AegonParams,
    c: &AegonCommitment,
    label: &[u8],
    p: &AegonLookupProof,
) -> Result<Vec<(String, u64)>> {
    let mut out = Vec::new();
    lookup_client_parts::<H>(pp, c, label, &p.value, &p.proof, "", &mut out)?;
    out.push(("value.data_bytes".into(), p.value.len() as u64));
    Ok(out)
}

fn lookup_client_parts<H: HashSuite<Fr>>(
    pp: &AegonParams,
    c: &AegonCommitment,
    label: &[u8],
    value: &Value,
    p: &LookupProof<Bn254, Pcs>,
    prefix: &str,
    out: &mut Vec<(String, u64)>,
) -> Result<Vec<Vec<bool>>> {
    let label = label.to_vec();
    let (probes, label_ns) = timed(|| verify_lookup_label::<Bn254, Pcs, H>(&pp.ctx, c, &label, p));
    let probes = probes
        .map_err(dir_err)?
        .ok_or_else(|| VkdError::verify("Aegon lookup: index opening"))?;
    let slot = &probes[p.ctr0 as usize];
    let (ok, value_ns) = timed(|| verify_lookup_value::<Bn254, Pcs, H>(&pp.ctx, c, slot, value, p));
    if !ok.map_err(dir_err)? {
        return Err(VkdError::verify("Aegon lookup: value opening"));
    }
    let label_bytes = 8 + size(&p.probes) + p.vrf_proofs.len() as u64 * VRF_PROOF_BYTES as u64;
    let value_bytes = size(&p.value_evaluation) + size(&p.value_proof);
    out.extend([
        (format!("{prefix}label.verify_ns"), label_ns),
        (format!("{prefix}label.bytes"), label_bytes),
        (format!("{prefix}label.probes"), p.probes.len() as u64),
        (format!("{prefix}value.verify_ns"), value_ns),
        (format!("{prefix}value.bytes"), value_bytes),
    ]);
    Ok(probes)
}

/// The client side of a history query's cost, by part: the embedded
/// lookup (`lookup.*`), the label history (`label.*`: the registration
/// openings) and the value history (`value.*`: the listed changes and the
/// current `rand_value` opening). `cs` are as for
/// [`VkdScheme::verify_history`]. Verifies the proof again, part by part;
/// errors if it does not verify.
pub fn history_client_breakdown<H: HashSuite<Fr>>(
    pp: &AegonParams,
    cs: &[AegonCommitment],
    label: &[u8],
    p: &AegonHistoryProof,
) -> Result<Vec<(String, u64)>> {
    let h = &p.0;
    let now = cs
        .last()
        .ok_or_else(|| VkdError::verify("no commitments"))?;
    let last = h
        .changes
        .last()
        .ok_or_else(|| VkdError::verify("no value changes"))?;
    let mut out = Vec::new();
    let value = last
        .value
        .as_ref()
        .ok_or_else(|| VkdError::verify("no current value"))?;
    let probes = lookup_client_parts::<H>(pp, now, label, value, &h.lookup, "lookup.", &mut out)?;
    let (r, label_ns) = timed(|| verify_history_label(&pp.ctx, cs, &probes, h));
    r.map_err(dir_err)?;
    let slot = &probes[h.lookup.ctr0 as usize];
    let (r, value_ns) = timed(|| verify_history_value::<Bn254, Pcs, H>(&pp.ctx, cs, slot, h));
    r.map_err(dir_err)?;
    let label_bytes = 8
        + size(&h.index_before_registration)
        + size(&h.index_at_registration)
        + size(&h.index_now);
    let value_bytes = 1 + size(&h.changes) + size(&h.value_now);
    out.extend([
        ("label.verify_ns".to_string(), label_ns),
        ("label.bytes".to_string(), label_bytes),
        (
            "label.openings".to_string(),
            (usize::from(h.index_before_registration.is_some())
                + h.index_at_registration.len()
                + h.index_now.len()) as u64,
        ),
        ("value.verify_ns".to_string(), value_ns),
        ("value.bytes".to_string(), value_bytes),
        ("value.changes".to_string(), h.changes.len() as u64),
    ]);
    Ok(out)
}

// ---------- server ------------------------------------------------------

/// Epochs whose fold time is kept, for statistics.
const FOLD_TIMES_KEPT: usize = 4096;

/// The dictionary's IVC: publishes queue each epoch to a worker thread that
/// folds them in order, off the publish path; fast-forward proofs compress
/// a folded state, waiting for its fold if need be.
struct Ivc {
    ivc: Arc<AegonIvc>,
    /// Epochs to fold, in publish order.
    queue: Mutex<std::sync::mpsc::Sender<FoldJob>>,
    state: Mutex<IvcState>,
    /// Signalled after every fold.
    folded_cv: std::sync::Condvar,
}

/// One epoch for the fold worker.
struct FoldJob {
    epoch: u64,
    points: Vec<crate::ivc::fs_poseidon::EpochPoints>,
    sigma: Vec<crate::ivc::fs_poseidon::SigmaWitness>,
}

struct IvcState {
    /// Last epoch published (queued for folding).
    queued: u64,
    /// Last epoch folded.
    folded_to: u64,
    /// Set if a fold failed; the IVC cannot continue past it.
    failed: Option<String>,
    /// Folded (uncompressed) proof after each recent epoch.
    folded: BTreeMap<u64, AuditProof>,
    /// Compressed proofs already produced, by epoch.
    compressed: BTreeMap<u64, Arc<Vec<u8>>>,
    /// Time each recent epoch took to fold.
    fold_ns: BTreeMap<u64, u64>,
}

impl Ivc {
    /// Starts the fold worker for a prover at `epoch`.
    fn start(ivc: Arc<AegonIvc>, mut prover: IvcAuditProver, epoch: u64) -> Arc<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<FoldJob>();
        let this = Arc::new(Self {
            ivc,
            queue: Mutex::new(tx),
            state: Mutex::new(IvcState {
                queued: epoch,
                folded_to: epoch,
                failed: None,
                folded: BTreeMap::new(),
                compressed: BTreeMap::new(),
                fold_ns: BTreeMap::new(),
            }),
            folded_cv: std::sync::Condvar::new(),
        });
        // The worker holds a weak reference, so dropping the dictionary
        // closes the queue and ends it.
        let weak = Arc::downgrade(&this);
        std::thread::Builder::new()
            .name("aegon-ivc-fold".into())
            .spawn(move || {
                for job in rx {
                    let t = std::time::Instant::now();
                    let r = prover
                        .fold_epoch(&job.points, &job.sigma)
                        .map(|()| prover.proof().expect("folded").clone());
                    let ns = t.elapsed().as_nanos() as u64;
                    let Some(this) = weak.upgrade() else { return };
                    let mut st = this.state.lock().unwrap();
                    match r {
                        Ok(proof) => {
                            st.folded.insert(job.epoch, proof);
                            keep_last(&mut st.folded, IVC_RETAIN);
                            st.fold_ns.insert(job.epoch, ns);
                            keep_last(&mut st.fold_ns, FOLD_TIMES_KEPT);
                            st.folded_to = job.epoch;
                        }
                        Err(e) => {
                            st.failed = Some(format!("IVC fold of epoch {}: {e}", job.epoch));
                        }
                    }
                    drop(st);
                    this.folded_cv.notify_all();
                    if this.state.lock().unwrap().failed.is_some() {
                        return;
                    }
                }
            })
            .expect("spawn IVC fold worker");
        this
    }

    /// Queues epoch `c` for folding. Called in publish order.
    fn enqueue(&self, c: &EpochCommitment<Bn254, Pcs>) -> Result<()> {
        let job = FoldJob {
            epoch: c.epoch,
            points: epoch_commitments(c),
            sigma: epoch_sigma_witnesses(c).map_err(dir_err)?,
        };
        self.state.lock().unwrap().queued = c.epoch;
        self.queue
            .lock()
            .unwrap()
            .send(job)
            .map_err(|_| VkdError::Directory("IVC fold worker stopped".into()))
    }

    /// Waits until `epoch` is folded; returns its folded proof.
    fn wait_folded(&self, epoch: u64) -> Result<AuditProof> {
        let mut st = self.state.lock().unwrap();
        loop {
            if let Some(e) = &st.failed {
                return Err(VkdError::Directory(e.clone()));
            }
            if epoch > st.queued {
                return Err(VkdError::NotFound(format!(
                    "epoch {epoch} is not published"
                )));
            }
            if st.folded_to >= epoch {
                return st.folded.get(&epoch).cloned().ok_or_else(|| {
                    VkdError::NotFound(format!("IVC state for epoch {epoch} is not kept"))
                });
            }
            st = self.folded_cv.wait(st).unwrap();
        }
    }

    /// The fast-forward proof of `epoch`: its folded proof, compressed (or
    /// from the cache), with the server time by part.
    async fn prove(
        self: &Arc<Self>,
        epoch: u64,
    ) -> Result<(AegonFastForwardProof, Vec<(String, u64)>)> {
        // Wait (off the async runtime) for the epoch's fold.
        let t = std::time::Instant::now();
        let waiter = Arc::clone(self);
        let folded = tokio::task::spawn_blocking(move || waiter.wait_folded(epoch))
            .await
            .map_err(|e| VkdError::Directory(format!("IVC wait failed: {e}")))??;
        let wait_ns = t.elapsed().as_nanos() as u64;
        let (params, mut parts) = {
            let state = self.state.lock().unwrap();
            let mut times: Vec<u64> = state.fold_ns.values().copied().collect();
            times.sort_unstable();
            let parts = vec![
                ("wait_fold_ns".to_string(), wait_ns),
                (
                    "fold_ns".into(),
                    state.fold_ns.get(&epoch).copied().unwrap_or(0),
                ),
                ("fold_backlog".into(), state.queued - state.folded_to),
                ("folds".into(), times.len() as u64),
                (
                    "fold_median_ns".into(),
                    times.get(times.len() / 2).copied().unwrap_or(0),
                ),
                ("fold_max_ns".into(), times.last().copied().unwrap_or(0)),
            ];
            if let Some(p) = state.compressed.get(&epoch) {
                let mut all = vec![("cached".to_string(), 1), ("compress_ns".into(), 0)];
                all.extend(parts);
                return Ok((AegonFastForwardProof(Arc::clone(p)), all));
            }
            (Arc::clone(&self.ivc), parts)
        };
        let t = std::time::Instant::now();
        let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
            let snark = compress(&params.params, &params.pk, &folded).map_err(dir_err)?;
            bincode::serde::encode_to_vec(&snark, bincode::config::standard())
                .map_err(|e| VkdError::Directory(format!("encode IVC proof: {e}")))
        })
        .await
        .map_err(|e| VkdError::Directory(format!("IVC compression failed: {e}")))??;
        let mut all = vec![
            ("cached".to_string(), 0),
            ("compress_ns".into(), t.elapsed().as_nanos() as u64),
        ];
        all.append(&mut parts);
        let bytes = Arc::new(bytes);
        let mut state = self.state.lock().unwrap();
        state.compressed.insert(epoch, Arc::clone(&bytes));
        keep_last(&mut state.compressed, IVC_RETAIN);
        Ok((AegonFastForwardProof(bytes), all))
    }
}

/// A dictionary's IVC run apart from the dictionary, e.g. on a server of
/// its own: fed the dictionary's commitments in publish order, it folds
/// them on a worker thread and answers fast-forward requests, as
/// [`AegonVkd::with_ivc`] does in process. It needs nothing secret: an
/// epoch's fold reads only its public commitment (the commitments and the
/// value chain's blinding proof), so anyone holding the published
/// commitments can run it. The dictionary must start at the canonical
/// genesis ([`canonical_genesis`]).
pub struct FastForwardProver(Arc<Ivc>);

impl FastForwardProver {
    /// Starts at the genesis epoch, with IVC parameters `ivc`
    /// ([`AegonIvc::setup`] for the dictionary's context).
    pub fn new(ivc: Arc<AegonIvc>) -> Result<Self> {
        let prover =
            IvcAuditProver::new(Arc::clone(&ivc.params), &canonical_genesis()).map_err(dir_err)?;
        Ok(Self(Ivc::start(ivc, prover, 0)))
    }

    /// Checks that `genesis` is the canonical genesis commitment (the
    /// dictionary's epoch 0, which this prover assumes).
    pub fn check_genesis(genesis: &AegonCommitment) -> Result<()> {
        if genesis.epoch != 0 || epoch_commitments(genesis) != canonical_genesis() {
            return Err(VkdError::Invalid(
                "the dictionary's genesis commitment is not canonical".into(),
            ));
        }
        Ok(())
    }

    /// Queues the dictionary's next epoch, `c` (epoch [`Self::queued`] + 1),
    /// for folding.
    pub fn push(&self, c: &AegonCommitment) -> Result<()> {
        let next = self.queued() + 1;
        if c.epoch != next {
            return Err(VkdError::Invalid(format!(
                "IVC expects epoch {next}, got {}",
                c.epoch
            )));
        }
        self.0.enqueue(c)
    }

    /// The last epoch queued (0 before any).
    pub fn queued(&self) -> u64 {
        self.0.state.lock().unwrap().queued
    }

    /// The last epoch folded (0 before any).
    pub fn folded(&self) -> u64 {
        self.0.state.lock().unwrap().folded_to
    }

    /// The fast-forward proof of `epoch` (queued, and one of the last few
    /// folded), with the time by part: waits for its fold, then compresses
    /// it or returns the cached proof.
    pub async fn prove(&self, epoch: u64) -> Result<(AegonFastForwardProof, Vec<(String, u64)>)> {
        self.0.prove(epoch).await
    }
}

fn keep_last<V>(m: &mut BTreeMap<u64, V>, n: usize) {
    while m.len() > n {
        m.pop_first();
    }
}

/// One Aegon dictionary behind [`VkdServer`].
pub struct AegonVkd<H: HashSuite<Fr> = Sha256Hash> {
    aegon: Arc<RwLock<Aegon<Bn254, Pcs, H>>>,
    values: Arc<RwLock<HashMap<Label, Value>>>,
    params: AegonParams,
    masking: Option<Arc<MaskingSet<Bn254, Pcs>>>,
    ivc: Option<Arc<Ivc>>,
    /// Server time by part of the most recent lookup or history call.
    last_breakdown: Arc<Mutex<Vec<(String, u64)>>>,
}

/// The verifier context for `log_capacity` slots, verifier key `vk` and
/// slot-VRF key `slot_vrf`, with the Poseidon audit transcript
/// [`AegonVkd`] uses.
pub fn context(
    log_capacity: usize,
    vk: VerifierKey,
    slot_vrf: VrfVerifier,
) -> VerifierContext<Bn254, Pcs> {
    VerifierContext::new(log_capacity, vk, slot_vrf).with_audit_fs(poseidon_audit_fs())
}

impl<H: HashSuite<Fr> + Send + Sync + 'static> AegonVkd<H> {
    /// Wraps a fresh (epoch 0) dictionary, which must use the Poseidon
    /// audit transcript ([`poseidon_audit_fs`]). In hiding mode its
    /// masking source becomes an (initially empty) [`MaskingSet`].
    pub fn from_aegon(mut aegon: Aegon<Bn254, Pcs, H>) -> Result<Self> {
        if aegon.epoch() != 0 {
            return Err(VkdError::Invalid(
                "AegonVkd needs a fresh dictionary".into(),
            ));
        }
        let ctx = aegon.verifier_context();
        let vk = ctx.verifier_param.clone();
        let masking = if vk.is_zk() {
            let set = Arc::new(MaskingSet::new(
                aegon.prover_param(),
                aegon.log_capacity(),
                crate::srs::srs_id(&vk),
            ));
            aegon.set_masking_source(set.clone());
            Some(set)
        } else {
            None
        };
        Ok(Self {
            params: AegonParams {
                ctx: context(ctx.log_capacity, vk, ctx.slot_vrf),
                ivc: None,
            },
            aegon: Arc::new(RwLock::new(aegon)),
            values: Default::default(),
            last_breakdown: Default::default(),
            masking,
            ivc: None,
        })
    }

    /// Test setup with `2^log_capacity` slots and KZH-k with `kzh_k`
    /// blocks, over `aegon_crypto`'s fixed test SRS for that shape: every
    /// dictionary (and [`Self::insecure_context`]) with the same arguments
    /// shares it. Not a trusted setup. `slot_vrf` places labels in slots.
    pub fn insecure_setup(
        log_capacity: usize,
        kzh_k: usize,
        private: bool,
        slot_vrf: VrfProver,
    ) -> Result<Self> {
        let mut rng = ChaCha20Rng::from_entropy();
        let config = presets::kzh::<Bn254>(log_capacity, kzh_k, private, slot_vrf)
            .with_audit_fs(poseidon_audit_fs());
        Self::from_aegon(Aegon::setup(&mut rng, &config).map_err(dir_err)?)
    }

    /// The verifier context of [`Self::insecure_setup`] with the same
    /// arguments (`slot_vrf` being the verifier of its key), without
    /// building a dictionary.
    pub fn insecure_context(
        log_capacity: usize,
        kzh_k: usize,
        private: bool,
        slot_vrf: VrfVerifier,
    ) -> Result<VerifierContext<Bn254, Pcs>> {
        let mut rng = ChaCha20Rng::from_entropy();
        let config =
            presets::kzh::<Bn254>(log_capacity, kzh_k, private, VrfProver::insecure_fixed());
        let srs = Pcs::gen_srs_for_testing(config.pcs_config, &mut rng, log_capacity)
            .map_err(|e| dir_err(format!("{e:?}")))?;
        let (_, vk) =
            Pcs::trim(&srs, None, Some(log_capacity)).map_err(|e| dir_err(format!("{e:?}")))?;
        Ok(context(log_capacity, vk, slot_vrf))
    }

    /// Keep each label's last `changes` value changes (see
    /// [`Aegon::set_history_retention`]).
    pub fn with_history_retention(self, changes: usize) -> Self {
        self.aegon.write().unwrap().set_history_retention(changes);
        self
    }

    /// Keep history records in `store` (e.g. a database, or a
    /// [`crate::FileHistoryStore`]) instead of memory.
    pub fn with_history_store(self, store: Box<dyn HistoryStore>) -> Self {
        self.aegon.write().unwrap().set_history_store(store);
        self
    }

    /// Run IVC: fold every epoch from now on (the dictionary must still be
    /// at epoch 0) and answer fast-forward queries with compressed IVC
    /// proofs.
    /// `ivc` must be [`AegonIvc::setup`] for this dictionary's context.
    pub fn with_ivc(mut self, ivc: Arc<AegonIvc>) -> Result<Self> {
        let genesis = {
            let a = self.aegon.read().unwrap();
            if a.epoch() != 0 {
                return Err(VkdError::Invalid(
                    "IVC must start at the genesis epoch".into(),
                ));
            }
            a.current_commitment()
        };
        let genesis = epoch_commitments(&genesis);
        if genesis != canonical_genesis() {
            return Err(VkdError::Invalid(
                "the dictionary's genesis commitment is not canonical".into(),
            ));
        }
        let prover = IvcAuditProver::new(Arc::clone(&ivc.params), &genesis).map_err(dir_err)?;
        self.params.ivc = Some(Arc::clone(&ivc));
        self.ivc = Some(Ivc::start(ivc, prover, 0));
        Ok(self)
    }

    /// The PCS prover parameters, e.g. to run a masking server for this
    /// dictionary's SRS in the same process.
    pub fn prover_param(&self) -> Arc<<Pcs as PolynomialCommitmentScheme<Bn254>>::ProverParam> {
        self.aegon.read().unwrap().prover_param()
    }

    /// This dictionary's masking servers (hiding mode only). Serve
    /// [`crate::masking::serve_control`] on it to let masking servers
    /// attach and detach at runtime.
    pub fn masking(&self) -> Option<Arc<MaskingSet<Bn254, Pcs>>> {
        self.masking.clone()
    }

    async fn blocking<T: Send + 'static>(
        &self,
        f: impl FnOnce(&RwLock<Aegon<Bn254, Pcs, H>>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let aegon = Arc::clone(&self.aegon);
        tokio::task::spawn_blocking(move || f(&aegon))
            .await
            .map_err(|e| VkdError::Directory(format!("Aegon task failed: {e}")))?
    }

    fn value_of(&self, label: &[u8]) -> Result<Value> {
        self.values
            .read()
            .unwrap()
            .get(label)
            .cloned()
            .ok_or_else(|| VkdError::NotFound("label".into()))
    }

    async fn lookup_inner(&self, label: &[u8]) -> Result<AegonLookupProof> {
        let value = self.value_of(label)?;
        let l = label.to_vec();
        let (proof, cost) = self
            .blocking(move |a| a.read().unwrap().lookup_with_cost(&l).map_err(dir_err))
            .await?;
        *self.last_breakdown.lock().unwrap() = lookup_cost_parts("", &cost);
        Ok(AegonLookupProof { value, proof })
    }
}

#[async_trait]
impl<H: HashSuite<Fr> + Send + Sync + 'static> VkdServer for AegonVkd<H>
where
    Aegon<Bn254, Pcs, H>: Send + Sync,
{
    type Scheme = AegonScheme<H>;

    fn public_params(&self) -> AegonParams {
        self.params.clone()
    }

    async fn publish(&self, updates: Vec<(Label, Value)>) -> Result<AegonCommitment> {
        let for_table = updates.clone();
        let ivc = self.ivc.clone();
        let (c, cost) = self
            .blocking(move |a| {
                let mut a = a.write().unwrap();
                let c = a.publish(&updates).map_err(dir_err)?;
                // Queued under the write lock, so in publish order. The
                // fold runs on the IVC worker, not here.
                if let Some(ivc) = &ivc {
                    ivc.enqueue(&c)?;
                }
                Ok((c, a.last_publish_cost()))
            })
            .await?;
        self.values.write().unwrap().extend(for_table);
        *self.last_breakdown.lock().unwrap() = vec![
            ("publish.commit_ns".to_string(), cost.commit_ns),
            ("publish.rand_update_ns".to_string(), cost.rand_update_ns),
            ("publish.audit_proof_ns".to_string(), cost.audit_proof_ns),
            ("publish.history_open_ns".to_string(), cost.history_open_ns),
            (
                "publish.history_record_ns".to_string(),
                cost.history_record_ns,
            ),
        ];
        Ok(c)
    }

    async fn commitment(&self) -> Result<AegonCommitment> {
        self.blocking(|a| Ok(a.read().unwrap().current_commitment()))
            .await
    }

    async fn lookup(&self, label: &[u8]) -> Result<AegonLookupProof> {
        self.lookup_inner(label).await
    }

    async fn history(&self, label: &[u8], q: &AegonHistoryQuery) -> Result<AegonHistoryProof> {
        let (l, n, mode) = (label.to_vec(), q.changes as usize, q.mode);
        let (proof, cost) = self
            .blocking(move |a| {
                a.read()
                    .unwrap()
                    .history_with_cost(&l, n, mode)
                    .map_err(|e| match e {
                        crate::AegonError::UnknownLabel(_) => VkdError::NotFound("label".into()),
                        e => dir_err(e),
                    })
            })
            .await?;
        let mut parts = lookup_cost_parts("lookup.", &cost.lookup);
        parts.extend([
            ("record_read_ns".to_string(), cost.record_read_ns),
            ("label.open_ns".to_string(), cost.label_ns),
            ("value.mask_open_ns".to_string(), cost.value_ns),
        ]);
        *self.last_breakdown.lock().unwrap() = parts;
        Ok(AegonHistoryProof(proof))
    }

    fn last_server_breakdown(&self) -> Vec<(String, u64)> {
        self.last_breakdown.lock().unwrap().clone()
    }

    /// History store size, label count, and where masking packages came
    /// from and what they cost (including the attached masking servers'
    /// build time, one request each).
    async fn server_stats(&self) -> Vec<(String, u64)> {
        let (history_bytes, epoch) = {
            let a = self.aegon.read().unwrap();
            (a.history_bytes(), a.epoch())
        };
        let mut out = vec![
            ("history_bytes".to_string(), history_bytes),
            ("labels".into(), self.values.read().unwrap().len() as u64),
            ("epoch".into(), epoch),
        ];
        if let Some(set) = self.masking.clone() {
            let m = set.stats();
            let s = tokio::task::spawn_blocking(move || set.member_stats())
                .await
                .unwrap_or_default();
            out.extend([
                ("masking.remote_packages".to_string(), m.remote),
                ("masking.remote_fetch_ns".into(), m.remote_fetch_ns),
                ("masking.remote_bytes".into(), m.remote_bytes),
                ("masking.inline_packages".into(), m.inline),
                ("masking.inline_ns".into(), m.inline_ns),
                ("masking.servers_packages_built".into(), s.packages_built),
                ("masking.servers_build_ns".into(), s.build_ns),
                // Packages that were not ready when asked for: the
                // servers' producers did not keep up.
                ("masking.servers_packages_served".into(), s.packages_served),
                ("masking.servers_packages_waited".into(), s.packages_waited),
                ("masking.servers_wait_ns".into(), s.wait_ns),
            ]);
        }
        out
    }

    async fn audit(&self, prev_epoch: u64) -> Result<AegonAuditProof> {
        let have = self.blocking(|a| Ok(a.read().unwrap().epoch())).await?;
        if prev_epoch + 1 > have {
            return Err(VkdError::NotFound(format!("epoch {}", prev_epoch + 1)));
        }
        Ok(AegonAuditProof)
    }
}

#[async_trait]
impl<H: HashSuite<Fr> + Send + Sync + 'static> FastForwardServer for AegonVkd<H>
where
    Aegon<Bn254, Pcs, H>: Send + Sync,
{
    /// Compresses the folded IVC proof of `epoch` (one of the last few;
    /// cached). Needs [`AegonVkd::with_ivc`].
    async fn fast_forward_prove(&self, epoch: u64) -> Result<AegonFastForwardProof> {
        let ivc = self
            .ivc
            .clone()
            .ok_or_else(|| VkdError::Invalid("this dictionary does not run IVC".into()))?;
        let (proof, parts) = ivc.prove(epoch).await?;
        *self.last_breakdown.lock().unwrap() = parts;
        Ok(proof)
    }
}
