// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Convenience constructors for `AegonConfig` over specific PCS
//! backends. Importing this module pulls in the relevant PCS crate;
//! the rest of the Aegon library does not.

use aegon_crypto::pcs::kzhk::structs::KZHKConfig;
use aegon_crypto::pcs::kzhk::KZHK;
use ark_ec::pairing::Pairing;
use std::marker::PhantomData;

use super::config::AegonConfig;

/// The KZH-k `k` for a dictionary of `log_capacity` variables:
/// [`KZHKConfig::optimal_k`], the `k` with the least prover work per
/// hiding opening (masking package plus opening).
///
/// | µ (log_capacity) | k |
/// |------|----|
/// | 1–8   | 2  |
/// | 9–10  | 3  |
/// | 11–14 | 4  |
/// | 15–17 | 5  |
/// | 18–20 | 6  |
/// | 21–23 | 7  |
/// | 24–26 | 8  |
/// | 27–28 | 9  |
/// | 29–31 | 10 |
/// | 32–34 | 11 |
/// | ≥ 35  | 12 |
///
/// Measured with `aegon_crypto/examples/kzhk_k_sweep.rs` up to µ = 24;
/// beyond, the cost model `k(k − 1)·2^(µ/k)` (minimised over `k ≥ 2`).
///
/// Operators who want a different objective (e.g. minimum proof size
/// rather than minimum prover work) should set `.kzh_k(...)` on the
/// builder explicitly rather than relying on this helper.
pub fn optimal_kzh_k(log_capacity: usize) -> usize {
    KZHKConfig::optimal_k(log_capacity)
}

/// Build an `AegonConfig` for KZH-k. Sets `log_capacity` plus the
/// `KZHKConfig{k, zk = private}`; KZH-k decides its own internal
/// block split at SRS-gen time, and Aegon picks it up via
/// `P::block_dims` inside `init`. The user does not have to touch
/// dims, and the system-level `private` flag is propagated as KZH-k's
/// `zk` parameter so the two cannot drift.
///
/// # Arguments
///
/// * `log_capacity` — `log_2` of the dictionary's hypercube size.
/// * `k` — KZH-k's block count. Must be in `1..=log_capacity`.
///   `k=2` is the classical KZH (`O(√N)` proofs). Larger `k` shrinks
///   proofs at the cost of more server work.
/// * `private` — whether to run in privacy-preserving mode. Wires
///   `zk = private` into `KZHKConfig`.
/// * `slot_vrf` — the secret key of the VRF that places labels in slots.
pub fn kzh<E: Pairing>(
    log_capacity: usize,
    k: usize,
    private: bool,
    slot_vrf: crate::hash::VrfProver,
) -> AegonConfig<E, KZHK<E>> {
    assert!(log_capacity > 0, "log_capacity must be positive");
    assert!(k > 0 && k <= log_capacity, "k must be in 1..=log_capacity");
    AegonConfig {
        log_capacity,
        private,
        pcs_config: KZHKConfig::new(k, private),
        slot_vrf,
        audit_fs: crate::audit_fs::AuditFsHooks::sha256(),
        _e: PhantomData,
    }
}
