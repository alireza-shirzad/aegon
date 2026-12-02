//! IronDict (`iron_key`, the `sharded-kd` branch of the irondict repo) as a
//! shard, over BN254 and KZH-k.
//!
//! - Lookup: IronDict's lookup proof (probe, label and value openings). Its
//!   value polynomial holds `HV(v)`, so the shard keeps label→value bytes
//!   alongside and the client hashes the value it receives.
//! - History: IronDict's self-audit ("unchanged since epoch `s0`"),
//!   together with a current lookup proof that fixes the label's slot. `s0`
//!   must be one of the shard's retained `rand` snapshots.
//! - Audit: IronDict's update proof (a registration zerocheck when the epoch
//!   registered labels; nothing else). The auditor is stateless.
//!
//! All shards of a directory share one [`IronParams`] (one SRS).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use ark_bn254::Bn254;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use async_trait::async_trait;
use iron_key::{
    auditor::verify_update,
    client::{verify_lookup, verify_self_audit},
    hash::value_field,
    IronDigest, IronError, IronLookupProof, IronParams, IronSelfAuditProof, IronServer,
    IronUpdateProof, IronVerifierKey,
};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;

use crate::wire::{Reader, Writer};
use crate::{KdError, KdScheme, KeyDirectory, Label, Result, Value, Wire};

/// IronDict's per-epoch digest.
pub type IronCommitment = IronDigest<Bn254>;

fn ark_wire<T: CanonicalSerialize>(t: &T) -> Vec<u8> {
    let mut v = Vec::with_capacity(t.compressed_size());
    t.serialize_compressed(&mut v)
        .expect("serialization into a Vec");
    v
}

fn ark_read<T: CanonicalDeserialize>(b: &[u8]) -> Result<T> {
    T::deserialize_compressed(b).map_err(|e| KdError::Decode(e.to_string()))
}

fn dir_err(e: IronError) -> KdError {
    match e {
        IronError::LabelNotFound => KdError::NotFound("label".into()),
        IronError::EpochUnavailable(n) => KdError::NotFound(format!("epoch {n}")),
        e => KdError::Directory(e.to_string()),
    }
}

fn reject(e: IronError) -> KdError {
    KdError::verify(format!("IronDict: {e}"))
}

impl Wire for IronCommitment {
    fn to_wire(&self) -> Vec<u8> {
        ark_wire(self)
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        ark_read(b)
    }
}

impl Wire for IronUpdateProof<Bn254> {
    fn to_wire(&self) -> Vec<u8> {
        ark_wire(self)
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        ark_read(b)
    }
}

/// A value and IronDict's lookup proof for it.
#[derive(Clone)]
pub struct IronLookup {
    /// The value.
    pub value: Value,
    /// The proof (of `HV(value)`).
    pub proof: IronLookupProof<Bn254>,
}

impl Wire for IronLookup {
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
pub struct IronHistoryProof {
    /// Start epoch.
    pub s0: u64,
    /// Current lookup (fixes the value and the slot).
    pub lookup: IronLookup,
    /// Self-audit from `s0` to now; `None` if `s0` is the current epoch.
    pub self_audit: Option<IronSelfAuditProof<Bn254>>,
}

impl Wire for IronHistoryProof {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.u64(self.s0).bytes(&self.lookup.to_wire());
        match &self.self_audit {
            Some(p) => w.u32(1).bytes(&ark_wire(p)),
            None => w.u32(0),
        };
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let s0 = r.u64()?;
        let lookup = IronLookup::from_wire(r.bytes()?)?;
        let self_audit = match r.u32()? {
            1 => Some(ark_read(r.bytes()?)?),
            _ => None,
        };
        r.finish()?;
        Ok(Self {
            s0,
            lookup,
            self_audit,
        })
    }
}

/// IronDict's verifiers.
pub struct IronScheme;

#[async_trait]
impl KdScheme for IronScheme {
    type Commitment = IronCommitment;
    type PublicParams = IronVerifierKey<Bn254>;
    type LookupProof = IronLookup;
    type HistoryParams = u64;
    type HistoryProof = IronHistoryProof;
    type AuditProof = IronUpdateProof<Bn254>;
    type AuditorState = ();

    fn commitment_epoch(c: &IronCommitment) -> u64 {
        c.epoch
    }

    fn new_auditor_state(_: &IronVerifierKey<Bn254>, _: &IronCommitment) {}

    fn verify_lookup(
        vk: &IronVerifierKey<Bn254>,
        c: &IronCommitment,
        label: &[u8],
        p: &IronLookup,
    ) -> Result<Value> {
        verify_lookup(vk, c, label, &value_field(&p.value), &p.proof).map_err(reject)?;
        Ok(p.value.clone())
    }

    fn history_epochs(p: &IronHistoryProof, current: u64) -> Vec<u64> {
        if p.self_audit.is_some() {
            vec![p.s0, current]
        } else {
            vec![current]
        }
    }

    fn verify_history(
        vk: &IronVerifierKey<Bn254>,
        cs: &[IronCommitment],
        label: &[u8],
        s0: &u64,
        p: &IronHistoryProof,
    ) -> Result<()> {
        let now = cs.last().ok_or_else(|| KdError::verify("no commitment"))?;
        // The proof must cover the requested start epoch; omitting the
        // self-audit is only allowed when that start is now.
        if p.s0 != *s0 || (p.self_audit.is_none() && *s0 != now.epoch) {
            return Err(KdError::verify(
                "history proof does not answer the requested query",
            ));
        }
        Self::verify_lookup(vk, now, label, &p.lookup)?;
        let Some(sa) = &p.self_audit else {
            return Ok(());
        };
        if cs.len() != 2 || cs[0].epoch != p.s0 {
            return Err(KdError::verify("self-audit needs the commitment at s0"));
        }
        verify_self_audit(vk, &cs[0], now, label, &p.lookup.proof, sa).map_err(reject)
    }

    async fn verify_audit(
        vk: &IronVerifierKey<Bn254>,
        _: &mut (),
        prev: &IronCommitment,
        next: &IronCommitment,
        proof: &IronUpdateProof<Bn254>,
    ) -> Result<()> {
        verify_update(vk, prev, next, proof).map_err(reject)
    }
}

/// One IronDict dictionary.
pub struct IronShard {
    server: Arc<RwLock<IronServer<Bn254>>>,
    values: Arc<Mutex<HashMap<Label, Value>>>,
    vk: IronVerifierKey<Bn254>,
    /// IronDict's KZH-k nests rayon parallelism deeply enough to overflow
    /// rayon's default 2 MiB worker stacks, so its work runs in a pool with
    /// larger ones (as many threads as the global pool).
    pool: Arc<rayon::ThreadPool>,
}

/// Stack size of IronDict's worker threads.
const STACK_BYTES: usize = 64 << 20;

fn pool() -> Result<rayon::ThreadPool> {
    rayon::ThreadPoolBuilder::new()
        .stack_size(STACK_BYTES)
        .thread_name(|i| format!("irondict-{i}"))
        .build()
        .map_err(|e| KdError::Directory(format!("thread pool: {e}")))
}

impl IronShard {
    /// Test setup of the shared parameters: `2^log_capacity` slots per shard,
    /// hiding value commitments iff `zk`, SRS trapdoor derived from `seed`.
    /// Not a trusted setup.
    pub fn insecure_params(
        log_capacity: usize,
        zk: bool,
        seed: u64,
    ) -> Result<Arc<IronParams<Bn254>>> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let pp = pool()?
            .install(|| IronParams::setup(log_capacity, zk, &mut rng))
            .map_err(dir_err)?;
        Ok(Arc::new(pp))
    }

    /// An empty shard. History queries can start at any of the last `retain`
    /// epochs; each retained epoch costs a copy of the randomized polynomial
    /// and its aux (see `IronServer::set_retain`).
    pub fn new(pp: Arc<IronParams<Bn254>>, retain: usize) -> Result<Self> {
        let vk = pp.verifier_key();
        let pool = Arc::new(pool()?);
        let mut server = IronServer::new(pp);
        server.set_retain(retain);
        Ok(Self {
            server: Arc::new(RwLock::new(server)),
            values: Default::default(),
            vk,
            pool,
        })
    }

    /// Runs `f` on a blocking thread, inside IronDict's thread pool.
    async fn blocking<T: Send + 'static>(
        &self,
        f: impl FnOnce(&RwLock<IronServer<Bn254>>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (server, pool) = (Arc::clone(&self.server), Arc::clone(&self.pool));
        tokio::task::spawn_blocking(move || pool.install(|| f(&server)))
            .await
            .map_err(|e| KdError::Directory(format!("IronDict task failed: {e}")))?
    }

    fn value_of(&self, label: &[u8]) -> Result<Value> {
        self.values
            .lock()
            .unwrap()
            .get(label)
            .cloned()
            .ok_or_else(|| KdError::NotFound("label".into()))
    }

    async fn lookup_inner(&self, label: &[u8]) -> Result<IronLookup> {
        let value = self.value_of(label)?;
        let l = label.to_vec();
        let (_, proof) = self
            .blocking(move |s| s.read().unwrap().lookup(&l).map_err(dir_err))
            .await?;
        Ok(IronLookup { value, proof })
    }
}

#[async_trait]
impl KeyDirectory for IronShard {
    type Scheme = IronScheme;

    fn public_params(&self) -> IronVerifierKey<Bn254> {
        self.vk.clone()
    }

    async fn publish(&self, updates: Vec<(Label, Value)>) -> Result<IronCommitment> {
        let batch: Vec<_> = updates
            .iter()
            .map(|(l, v)| (l.clone(), value_field(v)))
            .collect();
        let c = self
            .blocking(move |s| s.write().unwrap().update(&batch).map_err(dir_err))
            .await?;
        self.values.lock().unwrap().extend(updates);
        Ok(c)
    }

    async fn commitment(&self) -> Result<IronCommitment> {
        self.blocking(|s| Ok(s.read().unwrap().digest().clone()))
            .await
    }

    async fn lookup(&self, label: &[u8]) -> Result<IronLookup> {
        self.lookup_inner(label).await
    }

    async fn history(&self, label: &[u8], s0: &u64) -> Result<IronHistoryProof> {
        let lookup = self.lookup_inner(label).await?;
        let (l, s0) = (label.to_vec(), *s0);
        let self_audit = self
            .blocking(move |s| {
                let s = s.read().unwrap();
                if s0 == s.epoch() {
                    Ok(None)
                } else {
                    s.self_audit(&l, s0).map(Some).map_err(dir_err)
                }
            })
            .await?;
        Ok(IronHistoryProof {
            s0,
            lookup,
            self_audit,
        })
    }

    async fn audit(&self, prev_epoch: u64) -> Result<IronUpdateProof<Bn254>> {
        self.blocking(move |s| {
            s.read()
                .unwrap()
                .update_proof(prev_epoch)
                .cloned()
                .map_err(dir_err)
        })
        .await
    }
}
