// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Bridge between one Aegon dictionary's published epoch commitments and
//! the IVC audit path.
//!
//! Two jobs:
//!
//! * extract the group elements the folding circuit consumes out of a
//!   published [`EpochCommitment`], and
//! * supply the Poseidon [`AuditFsHooks`] that the dictionary and its
//!   auditors must both use for IVC auditing to work.
//!
//! An IVC folds one dictionary's epoch chain, so the circuit is built
//! for a single commitment tuple per epoch ([`FsParams::width`]
//! `= 1`). A deployment made of several dictionaries runs one IVC per
//! dictionary.
//!
//! Everything here is concrete at `(Bn254, KZH-k)`, deliberately: the
//! folding circuit's efficiency rests on its native field being BN254's
//! base field (see [`super::bridge`]).

use aegon_crypto::pcs::kzhk::KZHK;
use ark_bn254::{Bn254, Fr as ArkFr, G1Affine as ArkG1Affine};

use super::fs_poseidon::SigmaWitness;
use super::fs_poseidon::{
    domain, poseidon_chain_scalar, poseidon_sigma_challenge, ro_constants_cached, EpochPoints,
    FsParams,
};
use crate::audit_fs::{AuditFs, AuditFsHooks, CHAIN_INDEX, CHAIN_VALUE};
use crate::error::AegonError;
use crate::types::EpochCommitment;

/// The PCS the IVC audit path is defined against.
pub type Pcs = KZHK<Bn254>;
/// One dictionary's published epoch commitment.
pub type Epoch = EpochCommitment<Bn254, Pcs>;

type Commitment = <Pcs as aegon_crypto::pcs::PolynomialCommitmentScheme<Bn254>>::Commitment;

fn point(c: &Commitment) -> ArkG1Affine {
    c.get_commitment()
}

/// The four group elements of an epoch commitment, in the order the
/// state digest absorbs them, as the one-element tuple the circuit
/// folds.
pub fn epoch_commitments(c: &Epoch) -> Vec<EpochPoints> {
    vec![EpochPoints {
        index: point(&c.index_commitment),
        value: point(&c.value_commitment),
        rand_index: point(&c.rand_index_commitment),
        rand_value: point(&c.rand_value_commitment),
    }]
}

/// The epoch's value-chain Schnorr proof, as the circuit consumes it.
///
/// Errors when the proof is missing: IVC auditing needs a hiding SRS,
/// under which every epoch after genesis carries one (paper §7).
pub fn epoch_sigma_witnesses(c: &Epoch) -> Result<Vec<SigmaWitness>, AegonError> {
    let proof = c.audit_value_blinding_proof.as_ref().ok_or_else(|| {
        AegonError::Ivc(format!(
            "epoch {} has no value-chain blinding proof; IVC auditing requires a hiding SRS",
            c.epoch
        ))
    })?;
    Ok(vec![SigmaWitness {
        r_commit: point(&proof.r_commit),
        response: proof.response,
    }])
}

/// The SRS hiding generator `h` the circuit is built for, or `None` for
/// a non-hiding SRS (IVC auditing needs a hiding one).
pub fn hiding_generator(
    vk: &<Pcs as aegon_crypto::pcs::PolynomialCommitmentScheme<Bn254>>::VerifierParam,
) -> Option<ArkG1Affine> {
    aegon_crypto::pcs::PCSGlobalParam::is_zk(vk).then(|| vk.get_h())
}

/// The circuit shape for a dictionary with `2^num_vars` slots.
pub fn fs_params(num_vars: usize) -> FsParams {
    FsParams { num_vars, width: 1 }
}

/// The circuit shape for the dictionary that published `c`.
pub fn fs_params_from_epoch(c: &Epoch) -> FsParams {
    fs_params(c.index_commitment.get_num_vars())
}

// ---------- the Poseidon audit-FS bundle -------------------------------
//
// Plain `fn` items so they can be stored as function pointers in
// `AuditFsHooks`. The polynomial width and tuple length they need are
// recoverable from the commitments they are handed.

fn params_from(commits: &[Commitment]) -> FsParams {
    FsParams {
        num_vars: commits.first().map(|c| c.get_num_vars()).unwrap_or(0),
        width: commits.len(),
    }
}

fn poseidon_chain(label: &'static [u8], prev: ArkFr, commits: &[Commitment]) -> ArkFr {
    // Map the byte tag onto the numeric domain the circuit allocates as a
    // constant. Unknown tags are a programming error: hashing them under
    // either chain's domain would silently cross the two chains.
    let dom = match label {
        CHAIN_INDEX => domain::CHAIN_INDEX,
        CHAIN_VALUE => domain::CHAIN_VALUE,
        other => panic!(
            "unknown audit chain domain {:?}",
            String::from_utf8_lossy(other)
        ),
    };
    let points: Vec<ArkG1Affine> = commits.iter().map(point).collect();
    poseidon_chain_scalar(
        ro_constants_cached(),
        dom,
        params_from(commits),
        prev,
        &points,
    )
}

fn poseidon_sigma(
    prev_poly: &Commitment,
    next_poly: &Commitment,
    prev_rand: &Commitment,
    next_rand: &Commitment,
    r_chain: ArkFr,
    r_commit: &Commitment,
) -> ArkFr {
    poseidon_sigma_challenge(
        ro_constants_cached(),
        prev_poly.get_num_vars(),
        &point(prev_poly),
        &point(next_poly),
        &point(prev_rand),
        &point(next_rand),
        r_chain,
        &point(r_commit),
    )
}

/// The Poseidon audit-path Fiat–Shamir bundle.
///
/// Install it on the dictionary ([`AegonConfig::with_audit_fs`]) **and**
/// on every verifier context ([`VerifierContext::with_audit_fs`]). A
/// deployment that installs it on only one side fails every audit.
///
/// [`AegonConfig::with_audit_fs`]: crate::AegonConfig::with_audit_fs
/// [`VerifierContext::with_audit_fs`]: crate::VerifierContext::with_audit_fs
pub fn poseidon_audit_fs() -> AuditFsHooks<Bn254, Pcs> {
    AuditFsHooks::new(AuditFs::Poseidon, poseidon_chain, poseidon_sigma)
}

/// The hook bundle for a named transcript at `(BN254, KZH-k)`.
///
/// [`AuditFs::default`] is Poseidon, so `hooks_for(Default::default())`
/// installs the transcript IVC auditing needs. The generic
/// [`AuditFsHooks::default`] stays SHA-256, because Poseidon over BN254's
/// base field is undefined for other curves.
pub fn hooks_for(kind: AuditFs) -> AuditFsHooks<Bn254, Pcs> {
    match kind {
        AuditFs::Poseidon => poseidon_audit_fs(),
        AuditFs::Sha256 => AuditFsHooks::sha256(),
    }
}
