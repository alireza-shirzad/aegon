use async_trait::async_trait;

use crate::{Result, Wire};

/// A dictionary label, as opaque bytes.
pub type Label = Vec<u8>;
/// A dictionary value, as opaque bytes.
pub type Value = Vec<u8>;

/// The verifier side of a key directory: its commitment, proof types, and
/// the checks a client and an auditor run.
///
/// The sharding layer never looks inside these types. It only needs to hash
/// commitments into vector-commitment leaves ([`Wire`]), read a commitment's
/// epoch, and know which of a shard's past commitments a history proof is
/// checked against.
///
/// Audit verification is `async` because some directories (AKD) verify
/// audits with parallel tasks on the async runtime.
#[async_trait]
pub trait KdScheme: Send + Sync + 'static {
    /// What the directory publishes each epoch. It must carry its epoch.
    type Commitment: Clone + Send + Sync + std::fmt::Debug + Wire;
    /// Public verification parameters (VRF key, SRS verifier key, ...),
    /// shared by all shards.
    type PublicParams: Clone + Send + Sync;
    /// Proves the current value of one label.
    type LookupProof: Clone + Send + Sync + Wire;
    /// Parameters of a history query (e.g. AKD's `HistoryParams`, or the
    /// start epoch of an Aegon consistency proof).
    type HistoryParams: Clone + Send + Sync + Wire;
    /// Proves something about one label across epochs.
    type HistoryProof: Clone + Send + Sync + Wire;
    /// Proves one epoch transition is valid.
    type AuditProof: Clone + Send + Sync + Wire;
    /// Whatever an auditor carries from one epoch to the next (Aegon's
    /// Fiat-Shamir chain); `()` for stateless audits such as AKD's.
    type AuditorState: Clone + Send + Sync;

    /// The epoch a commitment is for.
    fn commitment_epoch(c: &Self::Commitment) -> u64;

    /// Initial auditor state, given the commitment the auditor starts from.
    fn new_auditor_state(pp: &Self::PublicParams, start: &Self::Commitment) -> Self::AuditorState;

    /// Checks a lookup proof against `c` and returns the value it proves.
    fn verify_lookup(
        pp: &Self::PublicParams,
        c: &Self::Commitment,
        label: &[u8],
        proof: &Self::LookupProof,
    ) -> Result<Value>;

    /// The epochs whose commitments [`KdScheme::verify_history`] needs, in
    /// ascending order. The last one must be `current_epoch`.
    fn history_epochs(proof: &Self::HistoryProof, current_epoch: u64) -> Vec<u64>;

    /// Checks a history proof against the commitments at
    /// [`KdScheme::history_epochs`], given in the same order.
    ///
    /// `requested` is the query the client asked for. The proof must answer
    /// exactly that query: a server may not substitute a narrower one (e.g.
    /// only the latest version when the complete history was requested).
    fn verify_history(
        pp: &Self::PublicParams,
        commitments: &[Self::Commitment],
        label: &[u8],
        requested: &Self::HistoryParams,
        proof: &Self::HistoryProof,
    ) -> Result<()>;

    /// Checks that `next` (epoch `e + 1`) validly follows `prev` (epoch `e`).
    async fn verify_audit(
        pp: &Self::PublicParams,
        state: &mut Self::AuditorState,
        prev: &Self::Commitment,
        next: &Self::Commitment,
        proof: &Self::AuditProof,
    ) -> Result<()>;
}

/// The server side of a key directory: one shard.
///
/// Methods take `&self` so a shard can serve lookups concurrently and be
/// either in-process or a client for a remote server.
#[async_trait]
pub trait KeyDirectory: Send + Sync + 'static {
    /// The scheme this directory's proofs belong to.
    type Scheme: KdScheme;

    /// Public parameters clients and auditors need.
    fn public_params(&self) -> <Self::Scheme as KdScheme>::PublicParams;

    /// Applies `updates` (new labels or new values) as one epoch and returns
    /// the new commitment, whose epoch is the previous one plus one.
    /// The sharding layer never calls this with an empty batch.
    async fn publish(
        &self,
        updates: Vec<(Label, Value)>,
    ) -> Result<<Self::Scheme as KdScheme>::Commitment>;

    /// The current commitment.
    async fn commitment(&self) -> Result<<Self::Scheme as KdScheme>::Commitment>;

    /// Proves the current value of `label`.
    async fn lookup(&self, label: &[u8]) -> Result<<Self::Scheme as KdScheme>::LookupProof>;

    /// Answers a history query for `label`.
    async fn history(
        &self,
        label: &[u8],
        params: &<Self::Scheme as KdScheme>::HistoryParams,
    ) -> Result<<Self::Scheme as KdScheme>::HistoryProof>;

    /// Proves the transition from epoch `prev_epoch` to `prev_epoch + 1`.
    async fn audit(&self, prev_epoch: u64) -> Result<<Self::Scheme as KdScheme>::AuditProof>;

    /// Server-side compute time of this shard's most recent call, if the
    /// shard measures it (remote shards do). Exact only when calls to this
    /// shard are not concurrent.
    fn last_server_ns(&self) -> Option<u64> {
        None
    }
}
