// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

use ark_ec::pairing::Pairing;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};

use crate::error::AegonError;
use crate::types::AegonPcs;

/// Write `(prover_param, verifier_param)` uncompressed, the format
/// [`read_srs_from_file`] reads.
pub fn write_srs_to_file<E, P>(
    path: &Path,
    pk: &P::ProverParam,
    vk: &P::VerifierParam,
) -> Result<(), AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    P::ProverParam: CanonicalSerialize,
    P::VerifierParam: CanonicalSerialize,
{
    let file = std::fs::File::create(path)
        .map_err(|e| AegonError::Config(format!("create srs file '{}': {e}", path.display())))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    pk.serialize_uncompressed(&mut w)
        .and_then(|_| vk.serialize_uncompressed(&mut w))
        .map_err(|e| AegonError::Config(format!("serialize srs: {e}")))?;
    w.flush()
        .map_err(|e| AegonError::Config(format!("write srs file: {e}")))
}

/// Read an SRS written by [`write_srs_to_file`].
///
/// Points are read unchecked (no subgroup check, no decompression): the
/// file is trusted, being produced by the operator's own setup. A buffered
/// reader matters at multi-GB sizes, where arkworks issues one small read
/// per field element.
pub fn read_srs_from_file<E, P>(
    path: &Path,
) -> Result<(P::ProverParam, P::VerifierParam), AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    P::ProverParam: CanonicalDeserialize,
    P::VerifierParam: CanonicalDeserialize,
{
    let file = std::fs::File::open(path)
        .map_err(|e| AegonError::Config(format!("open srs file '{}': {e}", path.display())))?;
    let mut r = BufReader::with_capacity(1 << 20, file);
    let pk = P::ProverParam::deserialize_uncompressed_unchecked(&mut r)
        .map_err(|e| AegonError::Config(format!("deserialize prover_param: {e}")))?;
    let vk = P::VerifierParam::deserialize_uncompressed_unchecked(&mut r)
        .map_err(|e| AegonError::Config(format!("deserialize verifier_param: {e}")))?;
    Ok((pk, vk))
}

/// A short identifier of an SRS: hex SHA-256 of the compressed verifier
/// key. Masking servers report it so a dictionary only accepts packages
/// built against its own SRS.
pub fn srs_id<T: CanonicalSerialize>(verifier_param: &T) -> String {
    use sha2::{Digest, Sha256};
    let mut bytes = Vec::new();
    verifier_param
        .serialize_compressed(&mut bytes)
        .expect("serialization into a Vec");
    hex::encode(Sha256::digest(&bytes))
}
