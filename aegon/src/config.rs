// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Configuration for an Aegon dictionary.
//!
//! Two bundles, one per role:
//!
//! * [`AegonConfig`] — what the *server* needs at setup time. Holds the
//!   dictionary size, the PCS's own configuration (e.g. `k` and the
//!   zero-knowledge flag for KZH-k) and the slot-VRF key.
//!
//! * [`VerifierContext`] — what *clients* and *auditors* need at
//!   verification time: the dictionary's `log_capacity`, the PCS
//!   verifier key and the slot-VRF public key.
//!   Verifiers do not need `dims`: they never index the BTreeMap
//!   directly, only call `P::verify`.
//!
//! The server creates an `AegonConfig`, hands the resulting Aegon's
//! `verifier_context()` to clients/auditors, and that's all the wiring
//! either side needs.

use std::marker::PhantomData;

use ark_ec::pairing::Pairing;

use super::hash::{VrfProver, VrfVerifier};
use super::types::AegonPcs;

/// Over-provisioning factor `α`: the ratio between the polynomial's
/// hypercube size (`2^log_capacity`) and the dictionary's *true*
/// user-facing capacity. With `α = 4` the polynomial holds 4× as many
/// slots as the dictionary will ever store (load factor ≤ 0.25), so
/// open-addressing probe walks stay short at peak fill.
pub const OVER_PROVISIONING_FACTOR: usize = 4;

/// `log2(OVER_PROVISIONING_FACTOR)`. Defined separately as a
/// compile-time constant so we can do `log_capacity =
/// true_log_capacity + LOG2_OVER_PROVISIONING_FACTOR` without runtime
/// `ilog2` calls. The `const _:` assertion below keeps the two in
/// sync at compile time.
pub const LOG2_OVER_PROVISIONING_FACTOR: usize = 2;

const _: () = {
    assert!(
        1usize << LOG2_OVER_PROVISIONING_FACTOR == OVER_PROVISIONING_FACTOR,
        "LOG2_OVER_PROVISIONING_FACTOR must equal log2(OVER_PROVISIONING_FACTOR)"
    );
};

/// Server-side configuration. Built once, consumed by `Aegon::setup`
/// and `Aegon::init`.
///
/// Four knobs:
///
/// * `log_capacity` — dictionary size.
/// * `private` — whether the system should hide the contents of the
///   dictionary beyond what's necessary for soundness. At setup,
///   `Aegon::init` cross-checks this against the PCS's own
///   `PCSGlobalParam::is_zk()` so the user-level intent and the
///   actual PCS state cannot disagree.
/// * `pcs_config` — backend PCS's own config (e.g. `KZHKConfig{k, zk}`).
/// * `slot_vrf` — the secret VRF key that places labels in slots
///   (`H_bits`, paper §5.2).
///
/// PCS-specific block layout is *not* a user choice; it is queried
/// from the prover param via
/// `PolynomialCommitmentScheme::block_dims` inside `init`.
///
/// Most users should construct configs through the `presets` module,
/// which keeps `private` and the backend-specific zk flag in sync
/// automatically. `AegonConfig::new` is a lower-level escape hatch
/// for backends without a preset.
#[derive(Clone, Debug)]
pub struct AegonConfig<E: Pairing, P: AegonPcs<E>> {
    /// `log_2(N)` where `N` is the maximum number of distinct slots
    /// the dictionary supports. Determines the number of variables of
    /// the underlying multilinear polynomials.
    pub log_capacity: usize,
    /// Whether the system runs in privacy-preserving mode. Translates
    /// to the backend PCS's own zk flag (e.g. `zk=true` for KZH-k).
    pub private: bool,
    /// Backend PCS's own configuration. For KZH-k this is
    /// `KZHKConfig { k, zk }`; for other PCSs it's whatever associated
    /// `Config` type they declare.
    pub pcs_config: P::Config,
    /// The slot VRF (`H_bits`): only its holder can compute where a label
    /// lands, and lookups carry its proofs.
    pub slot_vrf: VrfProver,
    /// Audit-path Fiat-Shamir derivations. Defaults to SHA256; a
    /// deployment audited via IVC installs the Poseidon bundle here
    /// and on the verifier side alike.
    pub audit_fs: super::audit_fs::AuditFsHooks<E, P>,
    /// Ties the config to its pairing without storing one.
    pub _e: PhantomData<E>,
}

impl<E: Pairing, P: AegonPcs<E>> AegonConfig<E, P> {
    /// Lower-level constructor — caller is responsible for ensuring
    /// `pcs_config` matches `private` (e.g. for KZH-k, that
    /// `pcs_config.zk == private`). Prefer `presets::*` constructors
    /// where available; they enforce this invariant by construction.
    pub fn new(
        log_capacity: usize,
        private: bool,
        pcs_config: P::Config,
        slot_vrf: VrfProver,
    ) -> Self {
        assert!(log_capacity > 0, "log_capacity must be positive");
        Self {
            log_capacity,
            private,
            pcs_config,
            slot_vrf,
            audit_fs: super::audit_fs::AuditFsHooks::sha256(),
            _e: PhantomData,
        }
    }

    /// Install a different audit-path Fiat-Shamir bundle.
    pub fn with_audit_fs(mut self, hooks: super::audit_fs::AuditFsHooks<E, P>) -> Self {
        self.audit_fs = hooks;
        self
    }

    /// Hypercube size — the number of slots a fully-loaded dictionary
    /// can hold before open-addressing starts colliding.
    ///
    /// Note: `2^log_capacity` is the *theoretical* capacity. In
    /// practice you want a load factor ≤ `1/OVER_PROVISIONING_FACTOR`,
    /// so plan for `2^log_capacity / OVER_PROVISIONING_FACTOR` actual
    /// entries before probe lengths degrade. See
    /// [`OVER_PROVISIONING_FACTOR`].
    pub fn dictionary_capacity(&self) -> u64 {
        1u64 << self.log_capacity
    }

    /// True (user-facing) capacity = `dictionary_capacity /
    /// OVER_PROVISIONING_FACTOR`. The dictionary is sized to comfortably
    /// hold this many entries before open-addressing trails grow.
    pub fn true_capacity(&self) -> u64 {
        self.dictionary_capacity() >> LOG2_OVER_PROVISIONING_FACTOR
    }
}

/// Verifier-side bundle: everything a client or auditor needs to call
/// the verification functions. Issued by the server via
/// `Aegon::verifier_context()`.
#[derive(Debug)]
pub struct VerifierContext<E: Pairing, P: AegonPcs<E>> {
    /// Log2 of the dictionary's slot count. Must match the server's.
    pub log_capacity: usize,
    /// The PCS verifier key, trimmed to `log_capacity`.
    pub verifier_param: P::VerifierParam,
    /// The slot-VRF public key: lookup and consistency proofs carry a VRF
    /// proof for every probed slot, checked against it.
    pub slot_vrf: VrfVerifier,
    /// Which Fiat-Shamir derivations the audit path uses. Must match
    /// what the server was configured with, or every audit fails.
    /// Defaults to SHA256, i.e. the original behaviour.
    pub audit_fs: super::audit_fs::AuditFsHooks<E, P>,
    /// Ties the context to its pairing without storing one.
    pub _e: PhantomData<E>,
}

// Manual Clone — the `#[derive]` would impose `P: Clone` rather than
// the actually-required `P::VerifierParam: Clone`.
impl<E: Pairing, P: AegonPcs<E>> Clone for VerifierContext<E, P>
where
    P::VerifierParam: Clone,
{
    fn clone(&self) -> Self {
        Self {
            log_capacity: self.log_capacity,
            verifier_param: self.verifier_param.clone(),
            slot_vrf: self.slot_vrf.clone(),
            audit_fs: self.audit_fs,
            _e: PhantomData,
        }
    }
}

impl<E: Pairing, P: AegonPcs<E>> VerifierContext<E, P> {
    /// Build a context with the default (SHA256) audit Fiat-Shamir
    /// bundle. Use the `with_audit_fs` variant for a server configured
    /// with Poseidon.
    pub fn new(
        log_capacity: usize,
        verifier_param: P::VerifierParam,
        slot_vrf: VrfVerifier,
    ) -> Self {
        Self {
            log_capacity,
            verifier_param,
            slot_vrf,
            audit_fs: super::audit_fs::AuditFsHooks::sha256(),
            _e: PhantomData,
        }
    }

    /// Swap in a different audit-path Fiat-Shamir bundle — in
    /// practice the Poseidon one, when the deployment is audited via
    /// the IVC path. Must mirror the server's configuration.
    pub fn with_audit_fs(mut self, hooks: super::audit_fs::AuditFsHooks<E, P>) -> Self {
        self.audit_fs = hooks;
        self
    }
}
