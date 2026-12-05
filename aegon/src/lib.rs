// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Aegon — a transparent dictionary built generically on top of any
//! multilinear polynomial commitment scheme. Implements the publish /
//! lookup / verify slice from §6 of the Aegon paper.
//!
//! See [`Aegon`] for the entry point. The crate is generic over:
//!   - the pairing engine `E: ark_ec::pairing::Pairing`,
//!   - the polynomial commitment scheme
//!     `P: PolynomialCommitmentScheme<E, Polynomial = DenseOrSparseMLE<F>, ...>`,
//!   - the hash suite `H: HashSuite<F>` used for index assignment.
//!
//! No KZH-k specific code lives here — the only constraint on `P` is the
//! standard multilinear-PCS interface. Tests (see `tests/`) instantiate it
//! with the workspace's KZH-k implementation as a smoke check.

#![deny(missing_docs)]
#![allow(clippy::multiple_crate_versions)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod audit;
pub mod audit_fs;
pub mod config;
/// The engine's error type.
pub mod error;
pub mod hash;
pub mod history;
pub mod history_store;
pub mod instrument;
/// IVC (Nova) auditing — fold the per-epoch invariance check into a
/// single recursive proof. See the module docs for the curve-cycle
/// argument that makes it cheap.
pub mod ivc;
pub mod masking;
pub mod presets;
pub mod server;
pub mod sigma;
/// Reading and writing a serialized SRS.
pub mod srs;
#[cfg(feature = "tracing_instrument")]
pub mod tracing_init;
/// Shared wire and state types (labels, values, epoch commitments).
pub mod types;
pub mod verify;
#[cfg(feature = "vkd")]
pub mod vkd;

pub use audit::verify_invariance;
pub use audit_fs::{AuditFs, AuditFsHooks};
pub use config::{
    AegonConfig, VerifierContext, LOG2_OVER_PROVISIONING_FACTOR, OVER_PROVISIONING_FACTOR,
};
pub use error::AegonError;
pub use hash::{
    vrf_key_source, HashSuite, Sha256Hash, VrfProver, VrfVerifier, VrfVerifyError, BENCH_VRF_SEED,
    VRF_PROOF_BYTES, VRF_PUBLIC_KEY_BYTES,
};
pub use history::{verify_history, verify_history_label, verify_history_value};
pub use history_store::{FileHistoryStore, HistoryStore, MemoryHistoryStore};
pub use presets::optimal_kzh_k;
pub use server::{Aegon, PublishCost};
pub use sigma::BlindingEqProof;
pub use types::{
    AegonPcs, AuditState, EpochCommitment, HistoryCost, HistoryMode, HistoryProof, Label,
    LookupCost, LookupProof, Opening, Value, ValueChange,
};
pub use verify::{verify_lookup, verify_lookup_label, verify_lookup_value};
