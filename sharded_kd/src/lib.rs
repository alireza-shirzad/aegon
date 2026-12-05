// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Generic sharding for key directories.
//!
//! Given any key directory (a [`VkdServer`] server plus its [`VkdScheme`]
//! verifiers), any VRF ([`ShardRouter`]) and any vector commitment
//! ([`VectorCommitment`]), [`ShardedDirectory`] runs `η = 2^ν` independent
//! instances of the directory and presents them as one:
//!
//! - **Routing.** A label lives in shard `j = top ν bits of VRF(label)`. VRF
//!   *uniqueness* pins every label to exactly one shard, so the server cannot
//!   show different clients the same label in different shards.
//! - **Commitment.** Each epoch the server posts
//!   `VC.Commit(leaf_0, …, leaf_{η-1})` with `leaf_j = H(j, C_j)`, where `C_j`
//!   is shard `j`'s own commitment. Every shard advances one epoch per
//!   global epoch, whether or not it received updates.
//! - **Queries.** A lookup or history proof is the routing proof, the VC
//!   opening of `leaf_j` at every epoch the inner proof needs, and shard `j`'s
//!   own proof.
//! - **Audit.** The auditor receives every shard commitment of the new epoch,
//!   recomputes the VC, and verifies every shard's inner audit proof. Its
//!   cost is the sum of the shards' audits plus `O(η)`.
//! - **Fast-forward** (directories implementing
//!   [`FastForwardScheme`], e.g. Aegon): every shard keeps its own chain
//!   (its own Fiat-Shamir challenges and IVC), and a client checks only its
//!   own shard: the routing proof, the shard's leaf in the current top
//!   commitment, and the shard's proof that this commitment follows from
//!   its genesis ([`ShardedDirectory::fast_forward_prove`],
//!   [`ShardedParams::fast_forward_verify`]).
//!
//! Shards and the coordinator can each run on their own machine, over gRPC:
//! [`remote`] serves a shard and is the coordinator's client of it;
//! [`coordinator`] serves the coordinator and is the client's and
//! auditor's client of it.
//!
//! The directory interface is the [`vkd`] crate: a directory implements
//! [`VkdServer`] and [`VkdScheme`] in its own crate, and this crate shards any
//! such directory without knowing which it is.

#![deny(missing_docs)]

pub mod coordinator;
pub mod memwatch;
pub mod remote;
pub mod router;
pub mod sharded;
pub mod toy;
pub mod vc;

pub use router::{EcVrfRouter, ShardRouter};
pub use sharded::{
    top_digest, PublishReport, ShardOpening, ShardedAuditProof, ShardedAuditor, ShardedDirectory,
    ShardedFastForwardProof, ShardedHistoryProof, ShardedLookupProof, ShardedParams, TopCommitment,
};
pub use vc::{MerkleVc, VectorCommitment};
// The directory interface, re-exported for convenience.
pub use vkd::{
    self, FastForwardScheme, FastForwardServer, Label, Result, Value, VkdError, VkdScheme,
    VkdServer, Wire,
};
