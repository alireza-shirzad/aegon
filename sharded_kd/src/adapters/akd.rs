//! AKD (WhatsApp's auditable key directory) as a shard.
//!
//! Each shard is an unmodified `akd::Directory` over any AKD storage backend.
//! Proofs are encoded with bincode, the encoding the original AKD
//! benchmark used to report sizes.

use std::time::Duration;

use akd::append_only_zks::AzksParallelismConfig;
use akd::ecvrf::{HardCodedAkdVRF, VRFKeyStorage};
use akd::storage::manager::StorageManager;
use akd::storage::memory::AsyncInMemoryDatabase;
use akd::storage::Database;
use akd::{
    AkdLabel, AkdValue, AppendOnlyProof, Digest, Directory, HistoryParams, HistoryProof,
    LookupProof,
};
use async_trait::async_trait;

use crate::wire::{Reader, Writer};
use crate::{KdError, KdScheme, KeyDirectory, Label, Result, Value, Wire};

/// The AKD configuration WhatsApp deploys.
pub type Config = akd::WhatsAppV1Configuration;

fn dir_err(e: impl std::fmt::Display) -> KdError {
    KdError::Directory(e.to_string())
}

fn bincode_wire<T: serde::Serialize>(t: &T) -> Vec<u8> {
    bincode::serialize(t).expect("bincode serialization of an AKD proof")
}

fn bincode_read<T: serde::de::DeserializeOwned>(b: &[u8]) -> Result<T> {
    bincode::deserialize(b).map_err(|e| KdError::Decode(e.to_string()))
}

/// AKD's commitment: the epoch and the root hash of the append-only tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AkdCommitment {
    /// Epoch.
    pub epoch: u64,
    /// Root hash.
    pub root: Digest,
}

impl Wire for AkdCommitment {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.u64(self.epoch).bytes(&self.root);
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let epoch = r.u64()?;
        let root = <[u8; 32]>::from_wire(r.bytes()?)?;
        r.finish()?;
        Ok(Self { epoch, root })
    }
}

/// `Directory::lookup` proof.
#[derive(Clone)]
pub struct AkdLookupProof(pub LookupProof);

impl Wire for AkdLookupProof {
    fn to_wire(&self) -> Vec<u8> {
        bincode_wire(&self.0)
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        Ok(Self(bincode_read(b)?))
    }
}

/// `Directory::key_history` proof, with the parameters it was requested
/// with (the verifier needs them).
#[derive(Clone)]
pub struct AkdHistoryProof {
    /// Requested history.
    pub params: HistoryParams,
    /// The proof.
    pub proof: HistoryProof,
}

impl Wire for AkdHistoryProof {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        match self.params {
            HistoryParams::Complete => w.u64(0),
            HistoryParams::MostRecent(n) => w.u64(n as u64 + 1),
        };
        w.bytes(&bincode_wire(&self.proof));
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let params = match r.u64()? {
            0 => HistoryParams::Complete,
            n => HistoryParams::MostRecent((n - 1) as usize),
        };
        let proof = bincode_read(r.bytes()?)?;
        r.finish()?;
        Ok(Self { params, proof })
    }
}

fn write_history_params(w: &mut Writer, p: HistoryParams) {
    match p {
        HistoryParams::Complete => w.u64(0),
        HistoryParams::MostRecent(n) => w.u64(n as u64 + 1),
    };
}

fn read_history_params(r: &mut Reader<'_>) -> Result<HistoryParams> {
    Ok(match r.u64()? {
        0 => HistoryParams::Complete,
        n => HistoryParams::MostRecent((n - 1) as usize),
    })
}

impl Wire for HistoryParams {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        write_history_params(&mut w, *self);
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let p = read_history_params(&mut r)?;
        r.finish()?;
        Ok(p)
    }
}

/// `Directory::audit` proof for one epoch.
#[derive(Clone)]
pub struct AkdAuditProof(pub AppendOnlyProof);

impl Wire for AkdAuditProof {
    fn to_wire(&self) -> Vec<u8> {
        bincode_wire(&self.0)
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        Ok(Self(bincode_read(b)?))
    }
}

/// AKD's verifiers. Public parameters are the VRF public key bytes.
pub struct AkdScheme;

#[async_trait]
impl KdScheme for AkdScheme {
    type Commitment = AkdCommitment;
    type PublicParams = Vec<u8>;
    type LookupProof = AkdLookupProof;
    type HistoryParams = HistoryParams;
    type HistoryProof = AkdHistoryProof;
    type AuditProof = AkdAuditProof;
    type AuditorState = ();

    fn commitment_epoch(c: &AkdCommitment) -> u64 {
        c.epoch
    }

    fn new_auditor_state(_: &Vec<u8>, _: &AkdCommitment) {}

    fn verify_lookup(
        vrf_pk: &Vec<u8>,
        c: &AkdCommitment,
        label: &[u8],
        p: &AkdLookupProof,
    ) -> Result<Value> {
        let r = akd::client::lookup_verify::<Config>(
            vrf_pk,
            c.root,
            c.epoch,
            AkdLabel(label.to_vec()),
            p.0.clone(),
        )
        .map_err(|e| KdError::verify(e.to_string()))?;
        Ok(r.value.0)
    }

    /// AKD history proofs verify against the current root only.
    fn history_epochs(_: &AkdHistoryProof, current: u64) -> Vec<u64> {
        vec![current]
    }

    fn verify_history(
        vrf_pk: &Vec<u8>,
        cs: &[AkdCommitment],
        label: &[u8],
        requested: &HistoryParams,
        p: &AkdHistoryProof,
    ) -> Result<()> {
        if requested.to_wire() != p.params.to_wire() {
            return Err(KdError::verify(format!(
                "history proof is for {:?}, requested {:?}",
                p.params, requested
            )));
        }
        let c = cs.last().ok_or_else(|| KdError::verify("no commitment"))?;
        akd::client::key_history_verify::<Config>(
            vrf_pk,
            c.root,
            c.epoch,
            AkdLabel(label.to_vec()),
            p.proof.clone(),
            akd::HistoryVerificationParams::Default {
                history_params: p.params,
            },
        )
        .map_err(|e| KdError::verify(e.to_string()))?;
        Ok(())
    }

    async fn verify_audit(
        _: &Vec<u8>,
        _: &mut (),
        prev: &AkdCommitment,
        next: &AkdCommitment,
        p: &AkdAuditProof,
    ) -> Result<()> {
        if p.0.epochs != [prev.epoch] {
            return Err(KdError::verify(format!(
                "audit proof covers epochs {:?}",
                p.0.epochs
            )));
        }
        akd::auditor::audit_verify::<Config>(vec![prev.root, next.root], p.0.clone())
            .await
            .map_err(|e| KdError::verify(e.to_string()))
    }
}

/// One AKD shard: an `akd::Directory` over storage `S` with VRF key `V`.
pub struct AkdShard<S: Database + 'static, V: VRFKeyStorage + 'static> {
    dir: Directory<Config, S, V>,
    vrf_pk: Vec<u8>,
}

impl<S: Database + 'static, V: VRFKeyStorage + 'static> AkdShard<S, V> {
    /// Opens (or creates) a directory over `storage`.
    pub async fn new(storage: StorageManager<S>, vrf: V) -> Result<Self> {
        let dir = Directory::<Config, _, _>::new(storage, vrf, AzksParallelismConfig::default())
            .await
            .map_err(dir_err)?;
        let vrf_pk = dir
            .get_public_key()
            .await
            .map_err(dir_err)?
            .as_bytes()
            .to_vec();
        Ok(Self { dir, vrf_pk })
    }

    /// The underlying directory.
    pub fn directory(&self) -> &Directory<Config, S, V> {
        &self.dir
    }
}

impl AkdShard<AsyncInMemoryDatabase, HardCodedAkdVRF> {
    /// An in-memory shard with AKD's fixed test VRF key and the same cache
    /// settings as the original AKD benchmark.
    pub async fn in_memory() -> Result<Self> {
        let storage = StorageManager::new(
            AsyncInMemoryDatabase::new(),
            Some(Duration::from_secs(10 * 60)),
            None,
            Some(Duration::from_secs(15)),
        );
        Self::new(storage, HardCodedAkdVRF {}).await
    }
}

#[async_trait]
impl<S: Database + 'static, V: VRFKeyStorage + 'static> KeyDirectory for AkdShard<S, V> {
    type Scheme = AkdScheme;

    fn public_params(&self) -> Vec<u8> {
        self.vrf_pk.clone()
    }

    async fn publish(&self, updates: Vec<(Label, Value)>) -> Result<AkdCommitment> {
        let updates = updates
            .into_iter()
            .map(|(l, v)| (AkdLabel(l), AkdValue(v)))
            .collect();
        let h = self.dir.publish(updates).await.map_err(dir_err)?;
        Ok(AkdCommitment {
            epoch: h.epoch(),
            root: h.hash(),
        })
    }

    async fn commitment(&self) -> Result<AkdCommitment> {
        let h = self.dir.get_epoch_hash().await.map_err(dir_err)?;
        Ok(AkdCommitment {
            epoch: h.epoch(),
            root: h.hash(),
        })
    }

    async fn lookup(&self, label: &[u8]) -> Result<AkdLookupProof> {
        let (p, _) = self
            .dir
            .lookup(AkdLabel(label.to_vec()))
            .await
            .map_err(dir_err)?;
        Ok(AkdLookupProof(p))
    }

    async fn history(&self, label: &[u8], params: &HistoryParams) -> Result<AkdHistoryProof> {
        let (p, _) = self
            .dir
            .key_history(&AkdLabel(label.to_vec()), *params)
            .await
            .map_err(dir_err)?;
        Ok(AkdHistoryProof {
            params: *params,
            proof: p,
        })
    }

    async fn audit(&self, prev_epoch: u64) -> Result<AkdAuditProof> {
        Ok(AkdAuditProof(
            self.dir
                .audit(prev_epoch, prev_epoch + 1)
                .await
                .map_err(dir_err)?,
        ))
    }
}
