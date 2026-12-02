// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! IVC auditing: fold Aegon's per-epoch invariance check into a Nova
//! recursive proof (paper §3, "fast-forwarding via recursive proofs").
//!
//! ## The problem
//!
//! [`verify_invariance`](crate::verify_invariance)
//! checks exactly one epoch transition and threads an
//! [`AuditState`](crate::AuditState) forward. An auditor that
//! misses epochs cannot resume: the chain scalars
//! `(r_index, r_value)` are defined recursively, so catching up means
//! replaying every intermediate transition. In a deployment with
//! minute-long epochs that is a standing requirement to be online
//! forever, which is precisely what makes third-party auditors
//! necessary today.
//!
//! ## What this module does
//!
//! One Nova folding step per epoch transition. The auditor then
//! verifies a *single* recursive proof, at cost independent of how
//! many epochs elapsed, and binds it to the current epoch with two
//! cheap native checks.
//!
//! One IVC folds one dictionary's chain. A deployment of several
//! dictionaries runs one IVC per dictionary.
//!
//! ## Why the circuit is small
//!
//! A KZH-k commitment is one BN254 G1 point
//! ([`KZHKCommitment`](aegon_crypto::pcs::kzhk::structs::KZHKCommitment)),
//! so the audit of one transition is:
//!
//! ```text
//!   index chain:  rand_idx' == rand_idx + r_i·(idx' − idx)
//!   value chain:  D = rand_val' − (rand_val + r_v·(val' − val))
//!                 s·h == R + e·D                     (Schnorr, §7)
//! ```
//!
//! Four scalar multiplications and a handful of additions. By running
//! the Nova curve cycle so the circuit's native field is BN254's *base*
//! field, all of that is native arithmetic — see [`bridge`].
//!
//! ## The one protocol requirement
//!
//! The Fiat–Shamir derivation of `(r_index, r_value)` and of the
//! Schnorr challenge `e` **must** be recomputed inside the circuit —
//! it is exactly what stops a malicious server choosing `r` after
//! seeing the commitments. SHA256 there would dominate the circuit, so
//! those derivations use Poseidon over the circuit field, selected via
//! [`AuditFs`](crate::audit_fs::AuditFs).

// The Poseidon transcript is the default for every deployment, so the
// pieces that compute it natively -- the field/point bridge, the
// derivations themselves, and the hook bundle that installs them --
// build unconditionally. Only the folding circuit and the prover /
// verifier around it sit behind `ivc_audit`, because only they pull in
// bellpepper and the Nova machinery.
pub mod adapter;
pub mod bridge;
pub mod fs_poseidon;

#[cfg(feature = "ivc_audit")]
pub mod circuit;
#[cfg(feature = "ivc_audit")]
pub mod prover;
#[cfg(all(test, feature = "ivc_audit"))]
mod tests;

/// Synthetic epoch-transition fixtures, shared by the unit tests and
/// the `aegon_ivc_bench` binary. Not part of the audit protocol.
#[cfg(feature = "ivc_audit")]
pub mod synthetic;
#[cfg(feature = "ivc_audit")]
pub mod verifier;
