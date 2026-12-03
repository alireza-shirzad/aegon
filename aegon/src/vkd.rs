//! One Aegon dictionary ([`Aegon`]) behind the [`vkd`] traits (feature
//! `vkd`), over BN254 and KZH-k as in the paper.
//!
//! - Lookup: Aegon's lookup proof. Aegon proofs do not carry the value, so
//!   [`AegonVkd`] keeps label→value alongside.
//! - History: Aegon's consistency proof ("unchanged since epoch `s0`"),
//!   together with a current lookup proof. The verifier takes the probe
//!   counter `ctr0` from the verified lookup instead of trusting the
//!   server. Only epochs inside the history window
//!   ([`AegonVkd::with_history_window`]) can serve as `s0`.
//! - Audit: without IVC, `verify_invariance` on the two commitments (the
//!   audit proof is empty; the auditor carries Aegon's Fiat-Shamir chain).
//!   With IVC ([`AegonVkd::with_ivc`]), the dictionary folds every epoch
//!   into a Nova proof and the audit proof for epoch `e` is that proof,
//!   compressed: it shows every transition from genesis to `e` is valid,
//!   so an auditor verifies one proof per epoch it checks and need not
//!   have seen the epochs in between.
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

use crate::ivc::adapter::{
    epoch_commitments, epoch_sigma_witnesses, fs_params, hiding_generator, poseidon_audit_fs,
};
use crate::ivc::bridge::CircuitField;
use crate::ivc::prover::{
    compress, AuditProof, CompressedAuditProof, CompressedProverKey, CompressedVerifierKey,
    IvcAuditParams, IvcAuditProver,
};
use crate::ivc::verifier::{initial_state, verify_compressed_ivc_audit};
use crate::masking::MaskingSet;
use crate::{
    presets, verify_consistency, verify_invariance, verify_lookup, Aegon, AuditState,
    ConsistencyProof, EpochCommitment, HashSuite, LookupProof, Sha256Hash, VerifierContext,
    VrfProver, VrfVerifier,
};
use aegon_crypto::pcs::kzhk::KZHK;
use aegon_crypto::pcs::{PCSGlobalParam, PolynomialCommitmentScheme};
use ark_bn254::{Bn254, Fr};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use async_trait::async_trait;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;

use vkd::wire::{Reader, Writer};
use vkd::{Label, Result, Value, VkdError, VkdScheme, VkdServer, Wire};

/// The polynomial commitment scheme (KZH-k over BN254).
pub type Pcs = KZHK<Bn254>;
/// Aegon's per-epoch commitment.
pub type AegonCommitment = EpochCommitment<Bn254, Pcs>;

/// Epochs whose folded IVC state a dictionary keeps for audits.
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
            .ok_or_else(|| VkdError::Invalid("IVC auditing needs a hiding SRS".into()))?;
        let params =
            Arc::new(IvcAuditParams::setup(fs_params(ctx.log_capacity), h).map_err(dir_err)?);
        let (pk, vk) = params.compression_keys().map_err(dir_err)?;
        Ok(Arc::new(Self { params, pk, vk }))
    }
}

/// Public parameters: the verifier context and, when audits are IVC
/// proofs, the IVC parameters.
#[derive(Clone)]
pub struct AegonParams {
    /// Lookup, history and per-epoch audit verification.
    pub ctx: VerifierContext<Bn254, Pcs>,
    /// Present iff audit proofs are IVC proofs.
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

/// "The label's value has not changed since epoch `s0`".
#[derive(Clone)]
pub struct AegonHistoryProof {
    /// Start epoch.
    pub s0: u64,
    /// Current lookup (fixes the value and the probe counter).
    pub lookup: AegonLookupProof,
    /// Consistency proof from `s0` to now; `None` if `s0` is the current epoch.
    pub consistency: Option<ConsistencyProof<Bn254, Pcs>>,
}

impl Wire for AegonHistoryProof {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.u64(self.s0).bytes(&self.lookup.to_wire());
        match &self.consistency {
            Some(c) => w.u32(1).bytes(&ark_wire(c)),
            None => w.u32(0),
        };
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let s0 = r.u64()?;
        let lookup = AegonLookupProof::from_wire(r.bytes()?)?;
        let consistency = match r.u32()? {
            1 => Some(ark_read(r.bytes()?)?),
            _ => None,
        };
        r.finish()?;
        Ok(Self {
            s0,
            lookup,
            consistency,
        })
    }
}

/// An audit proof: empty for per-epoch auditing, or a compressed IVC proof
/// (bincode-encoded Nova `CompressedSNARK`) covering genesis to the epoch.
#[derive(Clone, Debug, Default)]
pub struct AegonAuditProof {
    /// The compressed IVC proof, if the dictionary runs IVC.
    pub ivc: Option<Arc<Vec<u8>>>,
}

impl Wire for AegonAuditProof {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        match &self.ivc {
            Some(p) => w.u32(1).bytes(p),
            None => w.u32(0),
        };
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let ivc = match r.u32()? {
            0 => None,
            1 => Some(Arc::new(r.bytes()?.to_vec())),
            t => return Err(VkdError::Decode(format!("audit proof tag {t}"))),
        };
        r.finish()?;
        Ok(Self { ivc })
    }
}

/// An auditor's state: Aegon's Fiat-Shamir chain for per-epoch audits, or
/// the IVC initial state (from the genesis commitment) for IVC audits.
#[derive(Clone, Debug)]
pub struct AegonAuditorState {
    /// Per-epoch chain scalars.
    pub chain: AuditState<Fr>,
    /// IVC initial state; `None` unless auditing with IVC from genesis.
    pub z0: Option<Vec<CircuitField>>,
}

// ---------- scheme ------------------------------------------------------

/// Aegon's verifiers, parameterised by its `H_F` hash.
pub struct AegonScheme<H = Sha256Hash>(PhantomData<fn() -> H>);

#[async_trait]
impl<H: HashSuite<Fr> + Send + Sync + 'static> VkdScheme for AegonScheme<H> {
    type Commitment = AegonCommitment;
    type PublicParams = AegonParams;
    type LookupProof = AegonLookupProof;
    type HistoryParams = u64;
    type HistoryProof = AegonHistoryProof;
    type AuditProof = AegonAuditProof;
    type AuditorState = AegonAuditorState;

    fn commitment_epoch(c: &AegonCommitment) -> u64 {
        c.epoch
    }

    /// Per-epoch audits follow Aegon's Fiat-Shamir chain, which starts at
    /// epoch 0, so such an auditor must start there. An IVC auditor can
    /// start anywhere: every dictionary's genesis commitment is canonical
    /// (the identity, see [`canonical_genesis`]), so the IVC's initial
    /// state follows from the public parameters alone.
    fn new_auditor_state(pp: &AegonParams, _start: &AegonCommitment) -> AegonAuditorState {
        AegonAuditorState {
            chain: AuditState::default(),
            z0: pp
                .ivc
                .as_ref()
                .and_then(|ivc| initial_state(&ivc.params, &canonical_genesis()).ok()),
        }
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
        if p.consistency.is_some() {
            vec![p.s0, current]
        } else {
            vec![current]
        }
    }

    fn verify_history(
        pp: &AegonParams,
        cs: &[AegonCommitment],
        label: &[u8],
        s0: &u64,
        p: &AegonHistoryProof,
    ) -> Result<()> {
        let now = cs.last().ok_or_else(|| VkdError::verify("no commitment"))?;
        // The proof must cover the requested start epoch; omitting the
        // consistency proof is only allowed when that start is now.
        if p.s0 != *s0 || (p.consistency.is_none() && *s0 != now.epoch) {
            return Err(VkdError::verify(
                "history proof does not answer the requested query",
            ));
        }
        Self::verify_lookup(pp, now, label, &p.lookup)?;
        let Some(cons) = &p.consistency else {
            return Ok(());
        };
        if cs.len() != 2 || cs[0].epoch != p.s0 {
            return Err(VkdError::verify(
                "consistency proof needs the commitment at s0",
            ));
        }
        let ok = verify_consistency::<Bn254, Pcs, H>(
            &pp.ctx,
            &cs[0],
            now,
            &label.to_vec(),
            p.lookup.proof.ctr0,
            cons,
        )
        .map_err(dir_err)?;
        if ok {
            Ok(())
        } else {
            Err(VkdError::verify("value changed since s0"))
        }
    }

    async fn verify_audit(
        pp: &AegonParams,
        state: &mut AegonAuditorState,
        prev: &AegonCommitment,
        next: &AegonCommitment,
        proof: &AegonAuditProof,
    ) -> Result<()> {
        if next.epoch != prev.epoch + 1 {
            return Err(VkdError::verify("audit must cover one epoch transition"));
        }
        let Some(ivc) = &pp.ivc else {
            return if verify_invariance::<Bn254, Pcs>(&pp.ctx, &mut state.chain, prev, next)
                .map_err(dir_err)?
            {
                Ok(())
            } else {
                Err(VkdError::verify("Aegon invariance"))
            };
        };
        let bytes = proof
            .ivc
            .as_ref()
            .ok_or_else(|| VkdError::verify("missing IVC audit proof"))?;
        let z0 = state
            .z0
            .as_ref()
            .ok_or_else(|| VkdError::verify("no IVC initial state"))?;
        let (snark, _): (CompressedAuditProof, usize) =
            bincode::serde::decode_from_slice(bytes, bincode::config::standard())
                .map_err(|e| VkdError::Decode(format!("IVC proof: {e}")))?;
        verify_compressed_ivc_audit(
            &ivc.params,
            &ivc.vk,
            &snark,
            next.epoch as usize,
            z0,
            &epoch_commitments(next),
        )
        .map_err(|e| VkdError::verify(format!("IVC audit: {e}")))?;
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

// ---------- server ------------------------------------------------------

/// The dictionary's IVC prover and the folded states it keeps.
struct IvcState {
    ivc: Arc<AegonIvc>,
    prover: IvcAuditProver,
    /// Folded (uncompressed) proof after each recent epoch.
    folded: BTreeMap<u64, AuditProof>,
    /// Compressed proofs already produced, by epoch.
    compressed: BTreeMap<u64, Arc<Vec<u8>>>,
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
    ivc: Option<Arc<Mutex<IvcState>>>,
}

/// The verifier context for `log_capacity` slots, verifier key `vk` and
/// slot-VRF key `slot_vrf`, with the Poseidon audit transcript
/// [`AegonVkd`] uses.
pub fn context(
    log_capacity: usize,
    vk: <Pcs as PolynomialCommitmentScheme<Bn254>>::VerifierParam,
    slot_vrf: VrfVerifier,
) -> VerifierContext<Bn254, Pcs> {
    VerifierContext::new(log_capacity, vk, slot_vrf).with_audit_fs(poseidon_audit_fs())
}

impl<H: HashSuite<Fr> + Send + Sync + 'static> AegonVkd<H> {
    /// Wraps a fresh (epoch 0) dictionary, which must use the Poseidon
    /// audit transcript ([`poseidon_audit_fs`]). In hiding mode its
    /// masking source becomes an (initially empty) [`MaskingSet`]. The
    /// history window is 2 epochs.
    pub fn from_aegon(mut aegon: Aegon<Bn254, Pcs, H>) -> Result<Self> {
        if aegon.epoch() != 0 {
            return Err(VkdError::Invalid(
                "AegonVkd needs a fresh dictionary".into(),
            ));
        }
        aegon.set_history_window(Some(2));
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

    /// Keep consistency-proof state for the `window` most recent epochs
    /// (see [`Aegon::set_history_window`]); `None` keeps all.
    pub fn with_history_window(self, window: Option<u64>) -> Self {
        self.aegon.write().unwrap().set_history_window(window);
        self
    }

    /// Audit with IVC: fold every epoch from now on (the dictionary must
    /// still be at epoch 0) and answer audits with compressed IVC proofs.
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
        self.ivc = Some(Arc::new(Mutex::new(IvcState {
            ivc,
            prover,
            folded: BTreeMap::new(),
            compressed: BTreeMap::new(),
        })));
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
        let proof = self
            .blocking(move |a| a.read().unwrap().lookup(&l).map_err(dir_err))
            .await?;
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
        let c = self
            .blocking(move |a| {
                // The IVC lock is taken first and held through the fold,
                // so epochs are folded in publish order.
                let mut ivc = ivc.as_ref().map(|m| m.lock().unwrap());
                let c = a.write().unwrap().publish(&updates).map_err(dir_err)?;
                if let Some(state) = ivc.as_deref_mut() {
                    let sigma = epoch_sigma_witnesses(&c).map_err(dir_err)?;
                    state
                        .prover
                        .fold_epoch(&epoch_commitments(&c), &sigma)
                        .map_err(dir_err)?;
                    let folded = state.prover.proof().expect("folded").clone();
                    state.folded.insert(c.epoch, folded);
                    keep_last(&mut state.folded, IVC_RETAIN);
                }
                Ok(c)
            })
            .await?;
        self.values.write().unwrap().extend(for_table);
        Ok(c)
    }

    async fn commitment(&self) -> Result<AegonCommitment> {
        self.blocking(|a| Ok(a.read().unwrap().current_commitment()))
            .await
    }

    async fn lookup(&self, label: &[u8]) -> Result<AegonLookupProof> {
        self.lookup_inner(label).await
    }

    async fn history(&self, label: &[u8], s0: &u64) -> Result<AegonHistoryProof> {
        let lookup = self.lookup_inner(label).await?;
        let (l, s0) = (label.to_vec(), *s0);
        let consistency = self
            .blocking(move |a| {
                let a = a.read().unwrap();
                if s0 == a.epoch() {
                    Ok(None)
                } else {
                    a.consistency_proof(&l, s0).map(Some).map_err(dir_err)
                }
            })
            .await?;
        Ok(AegonHistoryProof {
            s0,
            lookup,
            consistency,
        })
    }

    async fn audit(&self, prev_epoch: u64) -> Result<AegonAuditProof> {
        let epoch = prev_epoch + 1;
        let have = self.blocking(|a| Ok(a.read().unwrap().epoch())).await?;
        if epoch > have {
            return Err(VkdError::NotFound(format!("epoch {epoch}")));
        }
        let Some(ivc) = self.ivc.clone() else {
            return Ok(AegonAuditProof::default());
        };
        let (params, folded) = {
            let state = ivc.lock().unwrap();
            if let Some(p) = state.compressed.get(&epoch) {
                return Ok(AegonAuditProof {
                    ivc: Some(Arc::clone(p)),
                });
            }
            let folded = state.folded.get(&epoch).cloned().ok_or_else(|| {
                VkdError::NotFound(format!("IVC state for epoch {epoch} is no longer kept"))
            })?;
            (Arc::clone(&state.ivc), folded)
        };
        let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
            let snark = compress(&params.params, &params.pk, &folded).map_err(dir_err)?;
            bincode::serde::encode_to_vec(&snark, bincode::config::standard())
                .map_err(|e| VkdError::Directory(format!("encode IVC proof: {e}")))
        })
        .await
        .map_err(|e| VkdError::Directory(format!("IVC compression failed: {e}")))??;
        let bytes = Arc::new(bytes);
        let mut state = ivc.lock().unwrap();
        state.compressed.insert(epoch, Arc::clone(&bytes));
        keep_last(&mut state.compressed, IVC_RETAIN);
        Ok(AegonAuditProof { ivc: Some(bytes) })
    }
}
