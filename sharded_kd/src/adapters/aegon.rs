//! A single Aegon dictionary (`aegon::server::Aegon`, not `ShardedAegon`)
//! as a shard, over BN254 and KZH-k as in the paper.
//!
//! - Lookup: Aegon's lookup proof. Aegon proofs do not carry the value, so
//!   the shard keeps label→value alongside, as Aegon's data tier does.
//! - History: Aegon's consistency proof ("unchanged since epoch `s0`"),
//!   together with a current lookup proof. The verifier takes the probe
//!   counter `ctr0` from the verified lookup instead of trusting the server.
//! - Audit: `verify_invariance`. It needs only the two commitments, so the
//!   audit proof is empty; the auditor carries Aegon's Fiat-Shamir chain.
//!
//! Generic sharding replaces Aegon's own cross-shard machinery (shared
//! Fiat-Shamir scalar, cross-shard open addressing). Each shard here runs its
//! own chain, so an auditor does η independent invariance checks.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use aegon::{
    presets, verify_consistency, verify_invariance, verify_lookup, Aegon, AuditState,
    ConsistencyProof, EpochCommitment, HashSuite, LookupProof, Sha256Hash, VerifierContext,
};
use aegon_crypto::pcs::kzhk::KZHK;
use ark_bn254::{Bn254, Fr};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use async_trait::async_trait;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;

use crate::wire::{Reader, Writer};
use crate::{KdError, KdScheme, KeyDirectory, Label, Result, Value, Wire};

/// The polynomial commitment scheme (KZH-k over BN254).
pub type Pcs = KZHK<Bn254>;
/// Aegon's per-epoch commitment.
pub type AegonCommitment = EpochCommitment<Bn254, Pcs>;

fn ark_wire<T: CanonicalSerialize>(t: &T) -> Vec<u8> {
    let mut v = Vec::with_capacity(t.compressed_size());
    t.serialize_compressed(&mut v)
        .expect("serialization into a Vec");
    v
}

fn ark_read<T: CanonicalDeserialize>(b: &[u8]) -> Result<T> {
    T::deserialize_compressed(b).map_err(|e| KdError::Decode(e.to_string()))
}

fn dir_err(e: impl std::fmt::Display) -> KdError {
    KdError::Directory(e.to_string())
}

impl Wire for AegonCommitment {
    fn to_wire(&self) -> Vec<u8> {
        ark_wire(self)
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        ark_read(b)
    }
}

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

/// Aegon's verifiers, parameterised by its slot-hash suite.
pub struct AegonScheme<H = Sha256Hash>(PhantomData<fn() -> H>);

#[async_trait]
impl<H: HashSuite<Fr> + Send + Sync + 'static> KdScheme for AegonScheme<H> {
    type Commitment = AegonCommitment;
    type PublicParams = VerifierContext<Bn254, Pcs>;
    type LookupProof = AegonLookupProof;
    type HistoryParams = u64;
    type HistoryProof = AegonHistoryProof;
    type AuditProof = ();
    type AuditorState = AuditState<Fr>;

    fn commitment_epoch(c: &AegonCommitment) -> u64 {
        c.epoch
    }

    /// Aegon's chain starts at epoch 0; an auditor must start there.
    fn new_auditor_state(_: &VerifierContext<Bn254, Pcs>, _: &AegonCommitment) -> AuditState<Fr> {
        AuditState::default()
    }

    fn verify_lookup(
        ctx: &VerifierContext<Bn254, Pcs>,
        c: &AegonCommitment,
        label: &[u8],
        p: &AegonLookupProof,
    ) -> Result<Value> {
        let label = label.to_vec();
        if verify_lookup::<Bn254, Pcs, H>(ctx, c, &label, &p.value, &p.proof).map_err(dir_err)? {
            Ok(p.value.clone())
        } else {
            Err(KdError::verify("Aegon lookup"))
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
        ctx: &VerifierContext<Bn254, Pcs>,
        cs: &[AegonCommitment],
        label: &[u8],
        s0: &u64,
        p: &AegonHistoryProof,
    ) -> Result<()> {
        let now = cs.last().ok_or_else(|| KdError::verify("no commitment"))?;
        // The proof must cover the requested start epoch; omitting the
        // consistency proof is only allowed when that start is now.
        if p.s0 != *s0 || (p.consistency.is_none() && *s0 != now.epoch) {
            return Err(KdError::verify(
                "history proof does not answer the requested query",
            ));
        }
        Self::verify_lookup(ctx, now, label, &p.lookup)?;
        let Some(cons) = &p.consistency else {
            return Ok(());
        };
        if cs.len() != 2 || cs[0].epoch != p.s0 {
            return Err(KdError::verify(
                "consistency proof needs the commitment at s0",
            ));
        }
        let ok = verify_consistency::<Bn254, Pcs, H>(
            ctx,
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
            Err(KdError::verify("value changed since s0"))
        }
    }

    async fn verify_audit(
        ctx: &VerifierContext<Bn254, Pcs>,
        state: &mut AuditState<Fr>,
        prev: &AegonCommitment,
        next: &AegonCommitment,
        _: &(),
    ) -> Result<()> {
        if verify_invariance::<Bn254, Pcs>(ctx, state, prev, next).map_err(dir_err)? {
            Ok(())
        } else {
            Err(KdError::verify("Aegon invariance"))
        }
    }
}

/// One Aegon dictionary.
pub struct AegonShard<H: HashSuite<Fr> = Sha256Hash> {
    aegon: Arc<Mutex<Aegon<Bn254, Pcs, H>>>,
    values: Arc<Mutex<HashMap<Label, Value>>>,
    ctx: VerifierContext<Bn254, Pcs>,
}

impl<H: HashSuite<Fr> + Send + Sync + 'static> AegonShard<H> {
    /// Wraps an existing dictionary. Every shard of a sharded directory must
    /// use the same SRS, so build them from the same setup.
    pub fn from_aegon(mut aegon: Aegon<Bn254, Pcs, H>) -> Self {
        // Consistency proofs open past epochs' polynomials.
        aegon.set_retain_epoch_polys(true);
        let ctx = aegon.verifier_context();
        Self {
            aegon: Arc::new(Mutex::new(aegon)),
            values: Default::default(),
            ctx,
        }
    }

    /// Test setup with `2^log_capacity` slots and the paper's KZH-k preset.
    /// The SRS is derived from `seed`, so shards built with the same seed
    /// share it. Not a trusted setup.
    pub fn insecure_setup(
        log_capacity: usize,
        kzh_k: usize,
        private: bool,
        seed: u64,
    ) -> Result<Self> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let aegon = Aegon::setup(
            &mut rng,
            &presets::kzh::<Bn254>(log_capacity, kzh_k, private),
        )
        .map_err(dir_err)?;
        Ok(Self::from_aegon(aegon))
    }

    async fn blocking<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut Aegon<Bn254, Pcs, H>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let aegon = Arc::clone(&self.aegon);
        tokio::task::spawn_blocking(move || f(&mut aegon.lock().expect("Aegon mutex poisoned")))
            .await
            .map_err(|e| KdError::Directory(format!("Aegon task failed: {e}")))?
    }

    fn value_of(&self, label: &[u8]) -> Result<Value> {
        self.values
            .lock()
            .unwrap()
            .get(label)
            .cloned()
            .ok_or_else(|| KdError::NotFound("label".into()))
    }

    async fn lookup_inner(&self, label: &[u8]) -> Result<AegonLookupProof> {
        let value = self.value_of(label)?;
        let l = label.to_vec();
        let proof = self
            .blocking(move |a| a.lookup(&l).map_err(dir_err))
            .await?;
        Ok(AegonLookupProof { value, proof })
    }
}

#[async_trait]
impl<H: HashSuite<Fr> + Send + Sync + 'static> KeyDirectory for AegonShard<H>
where
    Aegon<Bn254, Pcs, H>: Send,
{
    type Scheme = AegonScheme<H>;

    fn public_params(&self) -> VerifierContext<Bn254, Pcs> {
        self.ctx.clone()
    }

    async fn publish(&self, updates: Vec<(Label, Value)>) -> Result<AegonCommitment> {
        let for_table = updates.clone();
        let c = self
            .blocking(move |a| a.publish(&updates).map_err(dir_err))
            .await?;
        self.values.lock().unwrap().extend(for_table);
        Ok(c)
    }

    async fn commitment(&self) -> Result<AegonCommitment> {
        self.blocking(|a| Ok(a.current_commitment())).await
    }

    async fn lookup(&self, label: &[u8]) -> Result<AegonLookupProof> {
        self.lookup_inner(label).await
    }

    async fn history(&self, label: &[u8], s0: &u64) -> Result<AegonHistoryProof> {
        let lookup = self.lookup_inner(label).await?;
        let (l, s0) = (label.to_vec(), *s0);
        let consistency = self
            .blocking(move |a| {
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

    async fn audit(&self, prev_epoch: u64) -> Result<()> {
        let have = self.blocking(|a| Ok(a.epoch())).await?;
        if prev_epoch < have {
            Ok(())
        } else {
            Err(KdError::NotFound(format!("epoch {}", prev_epoch + 1)))
        }
    }
}
