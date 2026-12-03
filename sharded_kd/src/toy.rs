//! A toy key directory for testing the sharding transform.
//!
//! Sound but deliberately naive: proofs carry whole dictionary snapshots.
//! It is shaped to exercise every path of the transform:
//! - history proofs span several epochs (like Aegon's history proofs),
//! - the auditor is stateful (like Aegon's Fiat-Shamir chain),
//! - audits check append-only growth.

use std::collections::BTreeMap;

use async_trait::async_trait;
use sha2::{Digest, Sha256};
use tokio::sync::Mutex;

use crate::{Label, Result, Value, VkdError, VkdScheme, VkdServer, Wire};
use vkd::wire::{Reader, Writer};

type Map = BTreeMap<Label, Value>;

fn digest(m: &Map) -> [u8; 32] {
    let mut h = Sha256::new();
    for (k, v) in m {
        h.update((k.len() as u64).to_le_bytes());
        h.update(k);
        h.update((v.len() as u64).to_le_bytes());
        h.update(v);
    }
    h.finalize().into()
}

fn write_map(w: &mut Writer, m: &Map) {
    w.u64(m.len() as u64);
    for (k, v) in m {
        w.bytes(k).bytes(v);
    }
}

fn read_map(r: &mut Reader<'_>) -> Result<Map> {
    let n = r.u64()?;
    (0..n)
        .map(|_| Ok((r.bytes()?.to_vec(), r.bytes()?.to_vec())))
        .collect()
}

/// Toy commitment: epoch and a hash of the whole dictionary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToyCommitment {
    /// Epoch.
    pub epoch: u64,
    /// Hash of the dictionary.
    pub digest: [u8; 32],
}

impl Wire for ToyCommitment {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.u64(self.epoch).bytes(&self.digest);
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let epoch = r.u64()?;
        let digest = <[u8; 32]>::from_wire(r.bytes()?)?;
        r.finish()?;
        Ok(Self { epoch, digest })
    }
}

/// A full dictionary snapshot.
#[derive(Clone, Debug)]
pub struct Snapshot(pub Map);

impl Wire for Snapshot {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        write_map(&mut w, &self.0);
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let m = read_map(&mut r)?;
        r.finish()?;
        Ok(Snapshot(m))
    }
}

/// "The label's value has not changed since epoch `since`": snapshots then and now.
#[derive(Clone, Debug)]
pub struct ToyHistoryProof {
    /// Start epoch.
    pub since: u64,
    /// Snapshot at `since` (absent if `since` is the current epoch).
    pub then: Option<Snapshot>,
    /// Current snapshot.
    pub now: Snapshot,
}

impl Wire for ToyHistoryProof {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.u64(self.since)
            .bytes(&self.then.as_ref().map(|s| s.to_wire()).unwrap_or_default());
        w.u32(self.then.is_some() as u32).bytes(&self.now.to_wire());
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let since = r.u64()?;
        let then_bytes = r.bytes()?;
        let has_then = r.u32()? == 1;
        let now = Snapshot::from_wire(r.bytes()?)?;
        r.finish()?;
        let then = if has_then {
            Some(Snapshot::from_wire(then_bytes)?)
        } else {
            None
        };
        Ok(Self { since, then, now })
    }
}

/// Snapshots before and after an epoch.
#[derive(Clone, Debug)]
pub struct ToyAuditProof {
    /// Before.
    pub prev: Snapshot,
    /// After.
    pub next: Snapshot,
}

impl Wire for ToyAuditProof {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.bytes(&self.prev.to_wire()).bytes(&self.next.to_wire());
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let prev = Snapshot::from_wire(r.bytes()?)?;
        let next = Snapshot::from_wire(r.bytes()?)?;
        r.finish()?;
        Ok(Self { prev, next })
    }
}

/// The toy scheme.
pub struct ToyScheme;

fn check(c: &ToyCommitment, s: &Snapshot) -> Result<()> {
    if digest(&s.0) == c.digest {
        Ok(())
    } else {
        Err(VkdError::verify("snapshot does not match commitment"))
    }
}

#[async_trait]
impl VkdScheme for ToyScheme {
    type Commitment = ToyCommitment;
    type PublicParams = ();
    type LookupProof = Snapshot;
    type HistoryParams = u64;
    type HistoryProof = ToyHistoryProof;
    type AuditProof = ToyAuditProof;
    /// The last digest this auditor verified.
    type AuditorState = [u8; 32];

    fn commitment_epoch(c: &ToyCommitment) -> u64 {
        c.epoch
    }

    fn new_auditor_state(_: &(), start: &ToyCommitment) -> [u8; 32] {
        start.digest
    }

    fn verify_lookup(_: &(), c: &ToyCommitment, label: &[u8], p: &Snapshot) -> Result<Value> {
        check(c, p)?;
        p.0.get(label)
            .cloned()
            .ok_or_else(|| VkdError::verify("label absent"))
    }

    fn history_epochs(p: &ToyHistoryProof, current: u64) -> Vec<u64> {
        if p.since == current {
            vec![current]
        } else {
            vec![p.since, current]
        }
    }

    fn verify_history(
        _: &(),
        cs: &[ToyCommitment],
        label: &[u8],
        since: &u64,
        p: &ToyHistoryProof,
    ) -> Result<()> {
        let now = cs.last().unwrap();
        if p.since != *since || (p.then.is_none() && *since != now.epoch) {
            return Err(VkdError::verify(
                "history proof does not answer the requested query",
            ));
        }
        check(now, &p.now)?;
        let v_now = p
            .now
            .0
            .get(label)
            .ok_or_else(|| VkdError::verify("label absent now"))?;
        if let Some(then) = &p.then {
            check(&cs[0], then)?;
            if then.0.get(label) != Some(v_now) {
                return Err(VkdError::verify("value changed since start epoch"));
            }
        }
        Ok(())
    }

    async fn verify_audit(
        _: &(),
        state: &mut [u8; 32],
        prev: &ToyCommitment,
        next: &ToyCommitment,
        p: &ToyAuditProof,
    ) -> Result<()> {
        if *state != prev.digest {
            return Err(VkdError::verify(
                "auditor state does not match previous commitment",
            ));
        }
        check(prev, &p.prev)?;
        check(next, &p.next)?;
        if !p.prev.0.keys().all(|k| p.next.0.contains_key(k)) {
            return Err(VkdError::verify("a label was deleted"));
        }
        *state = next.digest;
        Ok(())
    }
}

/// In-memory toy directory keeping every epoch's snapshot.
#[derive(Default)]
pub struct ToyDirectory {
    epochs: Mutex<Vec<Map>>,
}

impl ToyDirectory {
    /// An empty directory at epoch 0.
    pub fn new() -> Self {
        Self {
            epochs: Mutex::new(vec![Map::new()]),
        }
    }
}

#[async_trait]
impl VkdServer for ToyDirectory {
    type Scheme = ToyScheme;

    fn public_params(&self) {}

    async fn publish(&self, updates: Vec<(Label, Value)>) -> Result<ToyCommitment> {
        let mut e = self.epochs.lock().await;
        let mut m = e.last().unwrap().clone();
        m.extend(updates);
        let c = ToyCommitment {
            epoch: e.len() as u64,
            digest: digest(&m),
        };
        e.push(m);
        Ok(c)
    }

    async fn commitment(&self) -> Result<ToyCommitment> {
        let e = self.epochs.lock().await;
        Ok(ToyCommitment {
            epoch: e.len() as u64 - 1,
            digest: digest(e.last().unwrap()),
        })
    }

    async fn lookup(&self, _label: &[u8]) -> Result<Snapshot> {
        Ok(Snapshot(self.epochs.lock().await.last().unwrap().clone()))
    }

    async fn history(&self, _label: &[u8], since: &u64) -> Result<ToyHistoryProof> {
        let e = self.epochs.lock().await;
        let current = e.len() as u64 - 1;
        let then = if *since == current {
            None
        } else {
            Some(Snapshot(
                e.get(*since as usize)
                    .ok_or_else(|| VkdError::NotFound(format!("epoch {since}")))?
                    .clone(),
            ))
        };
        Ok(ToyHistoryProof {
            since: *since,
            then,
            now: Snapshot(e.last().unwrap().clone()),
        })
    }

    async fn audit(&self, prev_epoch: u64) -> Result<ToyAuditProof> {
        let e = self.epochs.lock().await;
        let get = |i: u64| {
            e.get(i as usize)
                .cloned()
                .ok_or_else(|| VkdError::NotFound(format!("epoch {i}")))
        };
        Ok(ToyAuditProof {
            prev: Snapshot(get(prev_epoch)?),
            next: Snapshot(get(prev_epoch + 1)?),
        })
    }
}
