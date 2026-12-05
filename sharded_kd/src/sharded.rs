//! The sharding transform: η instances of a directory behind one commitment.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use tokio::sync::RwLock;

use crate::remote::RemoteShard;
use crate::{
    FastForwardScheme, FastForwardServer, Label, Result, ShardRouter, Value, VectorCommitment,
    VkdError, VkdScheme, VkdServer, Wire,
};
use vkd::wire::{Reader, Writer};

type Commitment<D> = <<D as VkdServer>::Scheme as VkdScheme>::Commitment;

/// The VC leaf for shard `j`: binds the shard index to its commitment (which
/// carries the shard's epoch), so shards cannot be swapped or replayed.
pub fn leaf_bytes<S: VkdScheme>(shard: u32, c: &S::Commitment) -> Vec<u8> {
    let mut w = Writer::new();
    w.bytes(b"sharded_kd.leaf.v1")
        .u32(shard)
        .bytes(&c.to_wire());
    w.0
}

fn leaves<S: VkdScheme>(cs: &[S::Commitment]) -> Vec<Vec<u8>> {
    cs.iter()
        .enumerate()
        .map(|(j, c)| leaf_bytes::<S>(j as u32, c))
        .collect()
}

// ------------------------------------------------------------------ public types

/// What the sharded directory posts each epoch (the bulletin-board entry).
///
/// `digest = H("sharded_kd.top.v1" ‖ epoch ‖ vc)` binds the global epoch to
/// the vector commitment over the shard leaves, so the posted value is
/// self-describing like an unsharded AKD root. Every shard advances one epoch
/// per global epoch, whether or not it received updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopCommitment {
    /// Global epoch; advances by one per sharded publish.
    pub epoch: u64,
    /// Digest of the epoch and the vector commitment.
    pub digest: [u8; 32],
}

/// The posted digest for global epoch `epoch` with vector commitment `vc`.
pub fn top_digest<V: VectorCommitment>(epoch: u64, vc: &V::Commitment) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut w = Writer::new();
    w.bytes(b"sharded_kd.top.v1")
        .u64(epoch)
        .bytes(&vc.to_wire());
    Sha256::digest(&w.0).into()
}

/// Everything a client or auditor needs to verify sharded proofs.
pub struct ShardedParams<S: VkdScheme, R: ShardRouter, V: VectorCommitment> {
    /// Public parameters of the inner scheme (shared by all shards).
    pub inner: S::PublicParams,
    /// Routing VRF key.
    pub router_pk: R::PublicKey,
    /// Vector commitment parameters.
    pub vc: V,
    /// `log2` of the number of shards.
    pub log_n_shards: u32,
}

impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> Clone for ShardedParams<S, R, V> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            router_pk: self.router_pk.clone(),
            vc: self.vc.clone(),
            log_n_shards: self.log_n_shards,
        }
    }
}

/// A shard's commitment at some global epoch, opened against that epoch's
/// top commitment.
pub struct ShardOpening<S: VkdScheme, V: VectorCommitment> {
    /// The global epoch whose [`TopCommitment`] this opens against.
    pub global_epoch: u64,
    /// That epoch's vector commitment (checked against the posted digest).
    pub vc_root: V::Commitment,
    /// The shard's commitment at that epoch.
    pub commitment: S::Commitment,
    /// VC opening of the shard's leaf.
    pub opening: V::Opening,
}

impl<S: VkdScheme, V: VectorCommitment> Clone for ShardOpening<S, V> {
    fn clone(&self) -> Self {
        Self {
            global_epoch: self.global_epoch,
            vc_root: self.vc_root.clone(),
            commitment: self.commitment.clone(),
            opening: self.opening.clone(),
        }
    }
}

/// Proof of a label's current value in the sharded directory.
pub struct ShardedLookupProof<S: VkdScheme, R: ShardRouter, V: VectorCommitment> {
    /// The label's shard.
    pub shard: u32,
    /// Routing proof.
    pub route: R::Proof,
    /// The shard's commitment at the current epoch.
    pub at: ShardOpening<S, V>,
    /// The shard's own lookup proof.
    pub inner: S::LookupProof,
}

/// Proof of a history query in the sharded directory.
pub struct ShardedHistoryProof<S: VkdScheme, R: ShardRouter, V: VectorCommitment> {
    /// The label's shard.
    pub shard: u32,
    /// Routing proof.
    pub route: R::Proof,
    /// The shard's commitments at each epoch the inner proof needs
    /// ([`VkdScheme::history_epochs`]), oldest first; the last is current.
    pub at: Vec<ShardOpening<S, V>>,
    /// The shard's own history proof.
    pub inner: S::HistoryProof,
}

/// Fast-forward proof for a label's shard: its commitment at the current
/// global epoch follows from the shard's genesis. Only the label's shard is
/// proven; each shard runs its own chain.
pub struct ShardedFastForwardProof<S: FastForwardScheme, R: ShardRouter, V: VectorCommitment> {
    /// The label's shard.
    pub shard: u32,
    /// Routing proof.
    pub route: R::Proof,
    /// The shard's commitment at the current epoch.
    pub at: ShardOpening<S, V>,
    /// The shard's own fast-forward proof.
    pub inner: S::FastForwardProof,
}

/// Proof that global epoch `epoch` validly follows `epoch - 1`.
pub struct ShardedAuditProof<S: VkdScheme> {
    /// The new global epoch.
    pub epoch: u64,
    /// Every shard's commitment at the new epoch.
    pub commitments: Vec<S::Commitment>,
    /// Each shard's inner audit proof, by shard index.
    pub inner: Vec<S::AuditProof>,
}

// ------------------------------------------------------------------ server

struct EpochState<S: VkdScheme, V: VectorCommitment> {
    commitments: Vec<S::Commitment>,
    vc: V::Commitment,
    data: V::ProverData,
}

struct State<S: VkdScheme, V: VectorCommitment> {
    /// Indexed by global epoch.
    epochs: Vec<EpochState<S, V>>,
    /// Per shard: shard epoch -> first global epoch at which it is the leaf.
    shard_epoch_at: Vec<BTreeMap<u64, u64>>,
}

/// Timing of one sharded publish, for benchmarks.
#[derive(Clone, Debug, Default)]
pub struct PublishReport {
    /// Time to route the batch (one VRF evaluation per label, in parallel).
    pub route_ns: u64,
    /// Wall time of each shard's publish.
    pub shard_ns: Vec<u64>,
    /// Each shard's publish time by part, as the shard reports it
    /// (`VkdServer::last_server_breakdown`; empty if it does not).
    pub shard_breakdown: Vec<Vec<(String, u64)>>,
    /// Time to recompute the vector commitment.
    pub vc_ns: u64,
    /// End-to-end time.
    pub total_ns: u64,
}

/// `η = 2^ν` shards of a key directory behind one commitment.
///
/// Publishes take a write lock for their whole duration, so lookups never
/// observe a half-published epoch.
pub struct ShardedDirectory<D: VkdServer, R: ShardRouter, V: VectorCommitment> {
    shards: Vec<Arc<D>>,
    router: Arc<R>,
    vc: V,
    log_n: u32,
    state: RwLock<State<D::Scheme, V>>,
}

impl<D: VkdServer, R: ShardRouter, V: VectorCommitment> ShardedDirectory<D, R, V> {
    /// Wraps `shards` (a power of two, sharing public parameters). Global
    /// epoch 0 commits to their current commitments.
    pub async fn new(shards: Vec<D>, router: R, vc: V) -> Result<Self> {
        if shards.is_empty() || !shards.len().is_power_of_two() {
            return Err(VkdError::Invalid(format!(
                "shard count {} is not a power of two",
                shards.len()
            )));
        }
        let log_n = shards.len().trailing_zeros();
        let mut commitments = Vec::with_capacity(shards.len());
        for s in &shards {
            commitments.push(s.commitment().await?);
        }
        let (c, data) = vc.commit(&leaves::<D::Scheme>(&commitments));
        let shard_epoch_at = commitments
            .iter()
            .map(|c| BTreeMap::from([(D::Scheme::commitment_epoch(c), 0u64)]))
            .collect();
        Ok(Self {
            shards: shards.into_iter().map(Arc::new).collect(),
            router: Arc::new(router),
            vc,
            log_n,
            state: RwLock::new(State {
                epochs: vec![EpochState {
                    commitments,
                    vc: c,
                    data,
                }],
                shard_epoch_at,
            }),
        })
    }

    /// Verification parameters for clients and auditors (the inner
    /// scheme's from the first shard).
    pub fn params(&self) -> ShardedParams<D::Scheme, R, V> {
        ShardedParams {
            inner: self.shards[0].public_params(),
            router_pk: self.router.public_key(),
            vc: self.vc.clone(),
            log_n_shards: self.log_n,
        }
    }

    /// Number of shards.
    pub fn n_shards(&self) -> usize {
        self.shards.len()
    }

    /// Direct access to a shard (e.g. to read its storage statistics).
    pub fn shard(&self, j: usize) -> &Arc<D> {
        &self.shards[j]
    }

    /// The shard `label` routes to.
    pub fn shard_of(&self, label: &[u8]) -> u32 {
        self.router.route(label, self.log_n).0
    }

    /// The latest top commitment.
    pub async fn top(&self) -> TopCommitment {
        let st = self.state.read().await;
        let e = st.epochs.len() - 1;
        TopCommitment {
            epoch: e as u64,
            digest: top_digest::<V>(e as u64, &st.epochs[e].vc),
        }
    }

    /// The top commitment of a past global epoch (the bulletin board).
    pub async fn top_at(&self, epoch: u64) -> Option<TopCommitment> {
        let st = self.state.read().await;
        st.epochs.get(epoch as usize).map(|e| TopCommitment {
            epoch,
            digest: top_digest::<V>(epoch, &e.vc),
        })
    }

    /// Every shard's commitment at a global epoch (what an auditor starts from).
    pub async fn commitments_at(&self, epoch: u64) -> Option<Vec<Commitment<D>>> {
        let st = self.state.read().await;
        st.epochs.get(epoch as usize).map(|e| e.commitments.clone())
    }

    /// Publishes one global epoch. See [`Self::publish_with_report`].
    pub async fn publish(&self, updates: Vec<(Label, Value)>) -> Result<TopCommitment> {
        Ok(self.publish_with_report(updates).await?.0)
    }

    /// Routes `updates` to their shards, publishes every shard that received
    /// any in parallel, and commits to the new shard commitments.
    ///
    /// If a shard fails, shards that already published are ahead of the
    /// committed state and the directory must be recovered by the operator.
    pub async fn publish_with_report(
        &self,
        updates: Vec<(Label, Value)>,
    ) -> Result<(TopCommitment, PublishReport)> {
        let t0 = Instant::now();
        let mut st = self.state.write().await;

        {
            let mut seen = std::collections::HashSet::with_capacity(updates.len());
            if !updates.iter().all(|(l, _)| seen.insert(l)) {
                return Err(VkdError::Invalid("duplicate label in batch".into()));
            }
        }

        // Route in parallel off the async runtime.
        let (router, log_n) = (Arc::clone(&self.router), self.log_n);
        let (updates, shard_ids) = tokio::task::spawn_blocking(move || {
            use rayon::prelude::*;
            let ids: Vec<u32> = updates
                .par_iter()
                .map(|(l, _)| router.route(l, log_n).0)
                .collect();
            (updates, ids)
        })
        .await
        .map_err(|e| VkdError::Directory(format!("routing task failed: {e}")))?;
        let route_ns = t0.elapsed().as_nanos() as u64;

        let mut groups: Vec<Vec<(Label, Value)>> = vec![Vec::new(); self.shards.len()];
        for (u, j) in updates.into_iter().zip(shard_ids) {
            groups[j as usize].push(u);
        }

        // Every shard publishes, an empty group included: all shards advance
        // one epoch per global epoch.
        let mut tasks = Vec::new();
        for (j, group) in groups.into_iter().enumerate() {
            let shard = Arc::clone(&self.shards[j]);
            tasks.push(tokio::spawn(async move {
                let t = Instant::now();
                let r = shard.publish(group).await;
                let ns = t.elapsed().as_nanos() as u64;
                // Read right away: publishes hold the write lock, so no
                // other call on this shard overwrites it in between.
                (j, r, ns, shard.last_server_breakdown())
            }));
        }

        let last = st.epochs.last().unwrap();
        let mut commitments = last.commitments.clone();
        let mut shard_ns = vec![0; self.shards.len()];
        let mut shard_breakdown = vec![Vec::new(); self.shards.len()];
        let mut first_err = None;
        for t in tasks {
            let (j, r, ns, parts) = t
                .await
                .map_err(|e| VkdError::Directory(format!("shard task failed: {e}")))?;
            shard_ns[j] = ns;
            shard_breakdown[j] = parts;
            match r {
                Ok(c) => {
                    let (old, new) = (
                        D::Scheme::commitment_epoch(&commitments[j]),
                        D::Scheme::commitment_epoch(&c),
                    );
                    if new != old + 1 {
                        first_err.get_or_insert(VkdError::Directory(format!(
                            "shard {j} moved from epoch {old} to {new}, expected {}",
                            old + 1
                        )));
                    }
                    commitments[j] = c;
                }
                Err(e) => {
                    first_err.get_or_insert(VkdError::Directory(format!("shard {j}: {e}")));
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }

        let tv = Instant::now();
        let (vc, data) = self.vc.commit(&leaves::<D::Scheme>(&commitments));
        let vc_ns = tv.elapsed().as_nanos() as u64;
        let epoch = st.epochs.len() as u64;
        for (j, c) in commitments.iter().enumerate() {
            st.shard_epoch_at[j]
                .entry(D::Scheme::commitment_epoch(c))
                .or_insert(epoch);
        }
        st.epochs.push(EpochState {
            commitments,
            vc: vc.clone(),
            data,
        });

        let report = PublishReport {
            route_ns,
            shard_ns,
            shard_breakdown,
            vc_ns,
            total_ns: t0.elapsed().as_nanos() as u64,
        };
        Ok((
            TopCommitment {
                epoch,
                digest: top_digest::<V>(epoch, &vc),
            },
            report,
        ))
    }

    /// Proves the current value of `label`.
    pub async fn lookup(&self, label: &[u8]) -> Result<ShardedLookupProof<D::Scheme, R, V>> {
        let (shard, route) = self.router.route(label, self.log_n);
        let st = self.state.read().await;
        let g = st.epochs.len() - 1;
        let e = &st.epochs[g];
        let at = ShardOpening {
            global_epoch: g as u64,
            vc_root: e.vc.clone(),
            commitment: e.commitments[shard as usize].clone(),
            opening: self.vc.open(&e.data, shard as usize),
        };
        let inner = self.shards[shard as usize].lookup(label).await?;
        Ok(ShardedLookupProof {
            shard,
            route,
            at,
            inner,
        })
    }

    /// Answers a history query for `label`.
    pub async fn history(
        &self,
        label: &[u8],
        params: &<D::Scheme as VkdScheme>::HistoryParams,
    ) -> Result<ShardedHistoryProof<D::Scheme, R, V>> {
        let (shard, route) = self.router.route(label, self.log_n);
        let j = shard as usize;
        let st = self.state.read().await;
        let current = D::Scheme::commitment_epoch(&st.epochs.last().unwrap().commitments[j]);
        let inner = self.shards[j].history(label, params).await?;
        let at = self.openings(&st, j, &D::Scheme::history_epochs(&inner, current), current)?;
        Ok(ShardedHistoryProof {
            shard,
            route,
            at,
            inner,
        })
    }

    /// Shard `j`'s commitment openings at shard epochs `epochs`, `current`
    /// being its current one: against the latest global epoch for
    /// `current`, and the first global epoch where the shard reached `e`
    /// otherwise.
    fn openings(
        &self,
        st: &State<D::Scheme, V>,
        j: usize,
        epochs: &[u64],
        current: u64,
    ) -> Result<Vec<ShardOpening<D::Scheme, V>>> {
        epochs
            .iter()
            .map(|&e| {
                let g = if e == current {
                    st.epochs.len() as u64 - 1
                } else {
                    *st.shard_epoch_at[j]
                        .get(&e)
                        .ok_or_else(|| VkdError::NotFound(format!("shard {j} epoch {e}")))?
                };
                let es = &st.epochs[g as usize];
                Ok(ShardOpening {
                    global_epoch: g,
                    vc_root: es.vc.clone(),
                    commitment: es.commitments[j].clone(),
                    opening: self.vc.open(&es.data, j),
                })
            })
            .collect()
    }

    /// Proves global epoch `prev_epoch + 1` validly follows `prev_epoch`.
    pub async fn audit(&self, prev_epoch: u64) -> Result<ShardedAuditProof<D::Scheme>> {
        let st = self.state.read().await;
        let (Some(prev), Some(next)) = (
            st.epochs.get(prev_epoch as usize),
            st.epochs.get(prev_epoch as usize + 1),
        ) else {
            return Err(VkdError::NotFound(format!(
                "global epochs {prev_epoch}..={}",
                prev_epoch + 1
            )));
        };
        let tasks: Vec<_> = (0..self.shards.len())
            .map(|j| {
                let shard = Arc::clone(&self.shards[j]);
                let e = D::Scheme::commitment_epoch(&prev.commitments[j]);
                tokio::spawn(async move { shard.audit(e).await })
            })
            .collect();
        let mut inner = Vec::with_capacity(tasks.len());
        for t in tasks {
            inner.push(
                t.await
                    .map_err(|e| VkdError::Directory(format!("audit task failed: {e}")))??,
            );
        }
        Ok(ShardedAuditProof {
            epoch: prev_epoch + 1,
            commitments: next.commitments.clone(),
            inner,
        })
    }
}

impl<D: FastForwardServer, R: ShardRouter, V: VectorCommitment> ShardedDirectory<D, R, V> {
    /// Fast-forward prove: proves that `label`'s shard reached its commitment
    /// at the current global epoch from its genesis through valid epochs.
    pub async fn fast_forward_prove(
        &self,
        label: &[u8],
    ) -> Result<ShardedFastForwardProof<D::Scheme, R, V>> {
        let (shard, route) = self.router.route(label, self.log_n);
        let j = shard as usize;
        // Held across the shard call, so the shard cannot publish meanwhile.
        let st = self.state.read().await;
        let g = st.epochs.len() - 1;
        let e = &st.epochs[g];
        let commitment = e.commitments[j].clone();
        let inner = self.shards[j]
            .fast_forward_prove(D::Scheme::commitment_epoch(&commitment))
            .await?;
        Ok(ShardedFastForwardProof {
            shard,
            route,
            at: ShardOpening {
                global_epoch: g as u64,
                vc_root: e.vc.clone(),
                commitment,
                opening: self.vc.open(&e.data, j),
            },
            inner,
        })
    }
}

impl<D: VkdServer, R: ShardRouter, V: VectorCommitment> ShardedDirectory<D, R, V>
where
    D::Scheme: FastForwardScheme,
{
    /// [`Self::fast_forward_prove`] with the shard's proof from `backend`
    /// (a fast-forward server apart from the shards) instead of the shard.
    /// The state lock is not held while `backend` proves, so publishes go
    /// on meanwhile; the backend proves the shard epoch read here.
    pub async fn fast_forward_prove_via<
        B: crate::remote::FastForwardBackend<D::Scheme> + ?Sized,
    >(
        &self,
        label: &[u8],
        backend: &B,
    ) -> Result<ShardedFastForwardProof<D::Scheme, R, V>> {
        let (shard, route) = self.router.route(label, self.log_n);
        let j = shard as usize;
        let at = {
            let st = self.state.read().await;
            let g = st.epochs.len() - 1;
            let e = &st.epochs[g];
            ShardOpening {
                global_epoch: g as u64,
                vc_root: e.vc.clone(),
                commitment: e.commitments[j].clone(),
                opening: self.vc.open(&e.data, j),
            }
        };
        let (inner, _) = backend
            .fast_forward_prove(shard, D::Scheme::commitment_epoch(&at.commitment))
            .await?;
        Ok(ShardedFastForwardProof {
            shard,
            route,
            at,
            inner,
        })
    }
}

// ------------------------------------------------------------------ verifiers

impl<S: FastForwardScheme, R: ShardRouter, V: VectorCommitment> ShardedParams<S, R, V> {
    /// Fast-forward verify: checks that `label`'s shard commitment in `top`
    /// follows from the shard's genesis. A client checks only its own
    /// shard; the other shards' chains are independent.
    pub async fn fast_forward_verify(
        &self,
        top: &TopCommitment,
        label: &[u8],
        proof: &ShardedFastForwardProof<S, R, V>,
    ) -> Result<()> {
        self.check_route(label, proof.shard, &proof.route)?;
        self.check_opening(top, proof.shard, &proof.at)?;
        S::fast_forward_verify(&self.inner, &proof.at.commitment, &proof.inner).await
    }
}

impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> ShardedParams<S, R, V> {
    fn n(&self) -> usize {
        1usize << self.log_n_shards
    }

    fn check_route(&self, label: &[u8], shard: u32, route: &R::Proof) -> Result<()> {
        if (shard as usize) < self.n()
            && R::verify(&self.router_pk, label, self.log_n_shards, shard, route)
        {
            Ok(())
        } else {
            Err(VkdError::verify("routing proof"))
        }
    }

    fn check_opening(
        &self,
        top: &TopCommitment,
        shard: u32,
        at: &ShardOpening<S, V>,
    ) -> Result<()> {
        if at.global_epoch != top.epoch {
            return Err(VkdError::verify(format!(
                "opening is for global epoch {}, expected {}",
                at.global_epoch, top.epoch
            )));
        }
        if top_digest::<V>(top.epoch, &at.vc_root) != top.digest {
            return Err(VkdError::verify(
                "vector commitment does not match the posted digest",
            ));
        }
        let leaf = leaf_bytes::<S>(shard, &at.commitment);
        if self
            .vc
            .verify(&at.vc_root, self.n(), shard as usize, &leaf, &at.opening)
        {
            Ok(())
        } else {
            Err(VkdError::verify("vector commitment opening"))
        }
    }

    /// Checks a lookup proof against the current top commitment and returns
    /// the proven value.
    pub fn verify_lookup(
        &self,
        top: &TopCommitment,
        label: &[u8],
        proof: &ShardedLookupProof<S, R, V>,
    ) -> Result<Value> {
        self.check_route(label, proof.shard, &proof.route)?;
        self.check_opening(top, proof.shard, &proof.at)?;
        S::verify_lookup(&self.inner, &proof.at.commitment, label, &proof.inner)
    }

    /// Checks a history proof for the query `requested`. `current` is the
    /// latest top commitment; `board` returns past top commitments (the
    /// bulletin board).
    pub fn verify_history(
        &self,
        current: &TopCommitment,
        board: impl Fn(u64) -> Option<TopCommitment>,
        label: &[u8],
        requested: &S::HistoryParams,
        proof: &ShardedHistoryProof<S, R, V>,
    ) -> Result<()> {
        self.check_route(label, proof.shard, &proof.route)?;
        let last = proof
            .at
            .last()
            .ok_or_else(|| VkdError::verify("no shard openings"))?;
        if last.global_epoch != current.epoch {
            return Err(VkdError::verify("last opening is not at the current epoch"));
        }
        let needed = S::history_epochs(&proof.inner, S::commitment_epoch(&last.commitment));
        let got: Vec<u64> = proof
            .at
            .iter()
            .map(|a| S::commitment_epoch(&a.commitment))
            .collect();
        if needed != got {
            return Err(VkdError::verify(format!(
                "history needs shard epochs {needed:?}, proof has {got:?}"
            )));
        }
        for at in &proof.at {
            let top = if at.global_epoch == current.epoch {
                *current
            } else {
                board(at.global_epoch).ok_or_else(|| {
                    VkdError::verify(format!("no top commitment for epoch {}", at.global_epoch))
                })?
            };
            self.check_opening(&top, proof.shard, at)?;
        }
        let commitments: Vec<S::Commitment> =
            proof.at.iter().map(|a| a.commitment.clone()).collect();
        S::verify_history(&self.inner, &commitments, label, requested, &proof.inner)
    }
}

/// An auditor that follows the sharded directory epoch by epoch.
pub struct ShardedAuditor<S: VkdScheme, R: ShardRouter, V: VectorCommitment> {
    params: ShardedParams<S, R, V>,
    epoch: u64,
    commitments: Vec<S::Commitment>,
    states: Vec<S::AuditorState>,
}

impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> Clone for ShardedAuditor<S, R, V> {
    fn clone(&self) -> Self {
        Self {
            params: self.params.clone(),
            epoch: self.epoch,
            commitments: self.commitments.clone(),
            states: self.states.clone(),
        }
    }
}

impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> ShardedAuditor<S, R, V> {
    /// Starts from a top commitment and the shard commitments it commits to.
    ///
    /// Each shard's auditor state comes from [`VkdScheme::new_auditor_state`].
    /// For stateless audits (AKD) any epoch is a valid start. For schemes
    /// whose audit carries a chain (Aegon), start where the chain starts
    /// (global epoch 0), or the first verification will fail.
    pub fn new(
        params: ShardedParams<S, R, V>,
        start: &TopCommitment,
        commitments: Vec<S::Commitment>,
    ) -> Result<Self> {
        if commitments.len() != params.n() {
            return Err(VkdError::verify("wrong number of shard commitments"));
        }
        let vc = params.vc.commit(&leaves::<S>(&commitments)).0;
        if top_digest::<V>(start.epoch, &vc) != start.digest {
            return Err(VkdError::verify(
                "shard commitments do not match the top commitment",
            ));
        }
        let states = commitments
            .iter()
            .map(|c| S::new_auditor_state(&params.inner, c))
            .collect();
        Ok(Self {
            params,
            epoch: start.epoch,
            commitments,
            states,
        })
    }

    /// The last global epoch verified.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Verifies the next epoch and, if valid, advances to it.
    pub async fn verify_next(
        &mut self,
        next: &TopCommitment,
        proof: &ShardedAuditProof<S>,
    ) -> Result<()> {
        if next.epoch != self.epoch + 1 || proof.epoch != next.epoch {
            return Err(VkdError::verify(format!(
                "expected epoch {}, got top {} / proof {}",
                self.epoch + 1,
                next.epoch,
                proof.epoch
            )));
        }
        if proof.commitments.len() != self.params.n() {
            return Err(VkdError::verify("wrong number of shard commitments"));
        }
        let vc = self.params.vc.commit(&leaves::<S>(&proof.commitments)).0;
        if top_digest::<V>(next.epoch, &vc) != next.digest {
            return Err(VkdError::verify(
                "shard commitments do not match the top commitment",
            ));
        }
        if proof.inner.len() != self.params.n() {
            return Err(VkdError::verify("wrong number of inner audit proofs"));
        }
        // Every shard advances exactly one epoch per global epoch.
        for (j, (old, new)) in self.commitments.iter().zip(&proof.commitments).enumerate() {
            if S::commitment_epoch(new) != S::commitment_epoch(old) + 1 {
                return Err(VkdError::verify(format!(
                    "shard {j} did not advance exactly one epoch"
                )));
            }
        }
        // All shards' transitions in one call, so a scheme can check them
        // together (`VkdScheme::verify_audits`; the default goes one by one
        // and names the failing shard as "transition j").
        let mut states = self.states.clone();
        let items = states
            .iter_mut()
            .zip(self.commitments.iter().zip(&proof.commitments))
            .zip(&proof.inner)
            .map(|((st, (old, new)), p)| (st, old, new, p))
            .collect();
        S::verify_audits(&self.params.inner, items)
            .await
            .map_err(|e| VkdError::verify(format!("shards: {e}")))?;
        self.epoch = next.epoch;
        self.commitments = proof.commitments.clone();
        self.states = states;
        Ok(())
    }
}

// ------------------------------------------------------------------ encodings

impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> ShardedLookupProof<S, R, V> {
    /// Bytes added by sharding on top of the inner proof (routing proof,
    /// shard commitment, VC opening, framing).
    pub fn overhead_bytes(&self) -> usize {
        self.to_wire().len() - self.inner.to_wire().len()
    }
}

impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> ShardedHistoryProof<S, R, V> {
    /// Bytes added by sharding on top of the inner proof.
    pub fn overhead_bytes(&self) -> usize {
        self.to_wire().len() - self.inner.to_wire().len()
    }
}

fn write_opening<S: VkdScheme, V: VectorCommitment>(w: &mut Writer, at: &ShardOpening<S, V>) {
    w.u64(at.global_epoch)
        .bytes(&at.vc_root.to_wire())
        .bytes(&at.commitment.to_wire())
        .bytes(&at.opening.to_wire());
}

fn read_opening<S: VkdScheme, V: VectorCommitment>(
    r: &mut Reader<'_>,
) -> Result<ShardOpening<S, V>> {
    Ok(ShardOpening {
        global_epoch: r.u64()?,
        vc_root: V::Commitment::from_wire(r.bytes()?)?,
        commitment: S::Commitment::from_wire(r.bytes()?)?,
        opening: V::Opening::from_wire(r.bytes()?)?,
    })
}

/// Over remote shards (a coordinator), proofs can be assembled from the
/// shards' encoded proofs without decoding them: the same bytes as
/// encoding the decoded proof, without the cost of decoding and
/// re-encoding its group elements.
impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> ShardedDirectory<RemoteShard<S>, R, V> {
    /// [`Self::lookup`], encoded, and the label's shard.
    pub async fn lookup_wire(&self, label: &[u8]) -> Result<(Vec<u8>, u32)> {
        let (shard, route) = self.router.route(label, self.log_n);
        let st = self.state.read().await;
        let g = st.epochs.len() - 1;
        let e = &st.epochs[g];
        let at = ShardOpening {
            global_epoch: g as u64,
            vc_root: e.vc.clone(),
            commitment: e.commitments[shard as usize].clone(),
            opening: self.vc.open(&e.data, shard as usize),
        };
        let inner = self.shards[shard as usize].lookup_bytes(label).await?;
        Ok((encode_lookup::<S, R, V>(shard, &route, &at, &inner), shard))
    }

    /// [`Self::history`], encoded, and the label's shard.
    pub async fn history_wire(
        &self,
        label: &[u8],
        params: &S::HistoryParams,
    ) -> Result<(Vec<u8>, u32)> {
        let (shard, route) = self.router.route(label, self.log_n);
        let j = shard as usize;
        let st = self.state.read().await;
        let current = S::commitment_epoch(&st.epochs.last().unwrap().commitments[j]);
        let (inner, epochs) = self.shards[j].history_bytes(label, params, current).await?;
        let at = self.openings(&st, j, &epochs, current)?;
        Ok((encode_history::<S, R, V>(shard, &route, &at, &inner), shard))
    }
}

/// [`ShardedLookupProof`]'s encoding, from the inner proof's encoding.
fn encode_lookup<S: VkdScheme, R: ShardRouter, V: VectorCommitment>(
    shard: u32,
    route: &R::Proof,
    at: &ShardOpening<S, V>,
    inner: &[u8],
) -> Vec<u8> {
    let mut w = Writer::new();
    w.u32(shard).bytes(&route.to_wire());
    write_opening(&mut w, at);
    w.bytes(inner);
    w.0
}

/// [`ShardedHistoryProof`]'s encoding, from the inner proof's encoding.
fn encode_history<S: VkdScheme, R: ShardRouter, V: VectorCommitment>(
    shard: u32,
    route: &R::Proof,
    at: &[ShardOpening<S, V>],
    inner: &[u8],
) -> Vec<u8> {
    let mut w = Writer::new();
    w.u32(shard).bytes(&route.to_wire()).u32(at.len() as u32);
    for at in at {
        write_opening(&mut w, at);
    }
    w.bytes(inner);
    w.0
}

impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> Wire for ShardedLookupProof<S, R, V> {
    fn to_wire(&self) -> Vec<u8> {
        encode_lookup::<S, R, V>(self.shard, &self.route, &self.at, &self.inner.to_wire())
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let shard = r.u32()?;
        let route = R::Proof::from_wire(r.bytes()?)?;
        let at = read_opening(&mut r)?;
        let inner = S::LookupProof::from_wire(r.bytes()?)?;
        r.finish()?;
        Ok(Self {
            shard,
            route,
            at,
            inner,
        })
    }
}

impl<S: VkdScheme, R: ShardRouter, V: VectorCommitment> Wire for ShardedHistoryProof<S, R, V> {
    fn to_wire(&self) -> Vec<u8> {
        encode_history::<S, R, V>(self.shard, &self.route, &self.at, &self.inner.to_wire())
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let shard = r.u32()?;
        let route = R::Proof::from_wire(r.bytes()?)?;
        let k = r.u32()?;
        let at = (0..k)
            .map(|_| read_opening(&mut r))
            .collect::<Result<_>>()?;
        let inner = S::HistoryProof::from_wire(r.bytes()?)?;
        r.finish()?;
        Ok(Self {
            shard,
            route,
            at,
            inner,
        })
    }
}

impl<S: FastForwardScheme, R: ShardRouter, V: VectorCommitment> ShardedFastForwardProof<S, R, V> {
    /// Bytes added by sharding on top of the inner proof.
    pub fn overhead_bytes(&self) -> usize {
        self.to_wire().len() - self.inner.to_wire().len()
    }
}

impl<S: FastForwardScheme, R: ShardRouter, V: VectorCommitment> Wire
    for ShardedFastForwardProof<S, R, V>
{
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.u32(self.shard).bytes(&self.route.to_wire());
        write_opening(&mut w, &self.at);
        w.bytes(&self.inner.to_wire());
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let shard = r.u32()?;
        let route = R::Proof::from_wire(r.bytes()?)?;
        let at = read_opening(&mut r)?;
        let inner = S::FastForwardProof::from_wire(r.bytes()?)?;
        r.finish()?;
        Ok(Self {
            shard,
            route,
            at,
            inner,
        })
    }
}

impl<S: VkdScheme> Wire for ShardedAuditProof<S> {
    fn to_wire(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.u64(self.epoch).u32(self.commitments.len() as u32);
        for c in &self.commitments {
            w.bytes(&c.to_wire());
        }
        w.u32(self.inner.len() as u32);
        for p in &self.inner {
            w.bytes(&p.to_wire());
        }
        w.0
    }
    fn from_wire(b: &[u8]) -> Result<Self> {
        let mut r = Reader(b);
        let epoch = r.u64()?;
        let n = r.u32()?;
        let commitments = (0..n)
            .map(|_| S::Commitment::from_wire(r.bytes()?))
            .collect::<Result<_>>()?;
        let k = r.u32()?;
        let inner = (0..k)
            .map(|_| S::AuditProof::from_wire(r.bytes()?))
            .collect::<Result<_>>()?;
        r.finish()?;
        Ok(Self {
            epoch,
            commitments,
            inner,
        })
    }
}
