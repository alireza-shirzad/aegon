// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Generic sharding for key directories.
//!
//! Given any key directory (a [`KeyDirectory`] server plus its [`KdScheme`]
//! verifiers), any VRF ([`ShardRouter`]) and any vector commitment
//! ([`VectorCommitment`]), [`ShardedDirectory`] runs `η = 2^ν` independent
//! instances of the directory and presents them as one:
//!
//! - **Routing.** A label lives in shard `j = top ν bits of VRF(label)`. VRF
//!   *uniqueness* pins every label to exactly one shard, so the server cannot
//!   show different clients the same label in different shards.
//! - **Commitment.** Each epoch the server posts
//!   `VC.Commit(leaf_0, …, leaf_{η-1})` with `leaf_j = H(j, C_j)`, where `C_j`
//!   is shard `j`'s own commitment (which carries its own epoch, since shards
//!   that receive no updates do not advance).
//! - **Queries.** A lookup or history proof is the routing proof, the VC
//!   opening of `leaf_j` at every epoch the inner proof needs, and shard `j`'s
//!   own proof.
//! - **Audit.** The auditor receives every shard commitment of the new epoch,
//!   recomputes the VC, and verifies the inner audit proof of each shard that
//!   changed. Its cost is the sum of the shards' audits plus `O(η)`.
//!
//! Adapters for concrete directories live in [`adapters`], each behind a
//! cargo feature.

#![deny(missing_docs)]

pub mod adapters;
mod error;
pub mod remote;
pub mod router;
pub mod sharded;
pub mod toy;
mod traits;
pub mod vc;
mod wire;

pub use error::KdError;
pub use router::{EcVrfRouter, ShardRouter};
pub use sharded::{
    top_digest, PublishReport, ShardOpening, ShardedAuditProof, ShardedAuditor, ShardedDirectory,
    ShardedHistoryProof, ShardedLookupProof, ShardedParams, TopCommitment,
};
pub use traits::{KdScheme, KeyDirectory, Label, Value};
pub use vc::{MerkleVc, VectorCommitment};
pub use wire::Wire;

/// Result type used throughout the crate.
pub type Result<T> = std::result::Result<T, KdError>;
