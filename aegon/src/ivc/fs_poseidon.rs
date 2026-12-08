// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Poseidon Fiat–Shamir for the audit path — the *native* side.
//!
//! ## Why the audit FS has to change at all
//!
//! The chain scalars `(r_index, r_value)` and the per-tuple Schnorr
//! challenge `e` are what stop a malicious server from choosing its
//! randomness *after* seeing the commitments. A folding circuit that
//! merely accepted them as witness would prove nothing: the server
//! could pick any `r` that makes the chain equation hold. So the
//! circuit has to recompute them, which means whatever hash produces
//! them must be cheap in R1CS.
//!
//! SHA256 is not: in R1CS it costs several times more than all the
//! elliptic-curve work the audit actually consists of. (This is the
//! same wall the paper cites for Hekaton in §2.1.)
//!
//! So on the [`AuditFs::Poseidon`](crate::audit_fs::AuditFs)
//! path these derivations use Poseidon over the circuit field instead.
//! Lookup and history proofs do not change.
//!
//! ## Why native and in-circuit agree
//!
//! Both sides use Nova's own Poseidon — [`PoseidonRO`] here and
//! `PoseidonROCircuit` in [`super::circuit`]. Nova declares them a
//! matched pair (`ROTrait::CircuitRO`), they share one
//! `PoseidonConstantsCircuit` instance, and both `new()` into
//! `ROMode::Wide`. There is no second set of round constants to keep
//! in sync, and the circuit module pins the agreement with an
//! explicit native-vs-circuit comparison test.
//!
//! ## Absorb discipline
//!
//! Every derivation absorbs, in order:
//!
//! 1. a domain tag (a distinct small constant per derivation),
//! 2. the binding parameters `nv` and `width`,
//! 3. the derivation's own inputs.
//!
//! Absorbing `nv`/`width` matters because a group element is fed
//! in as bare coordinates: unlike the SHA256 path, which hashed
//! `KZHKCommitment`'s `CanonicalSerialize` output (and so covered the
//! `nv` tag incidentally), Poseidon here sees only `(x, y,
//! is_infinity)`. Binding the shape explicitly keeps transcripts
//! from two differently-configured directories from ever colliding.

use std::sync::OnceLock;

use ark_bn254::{Fr as ArkFr, G1Affine as ArkG1Affine};
use nova_snark::{
    constants::NUM_HASH_BITS,
    provider::poseidon::{PoseidonConstantsCircuit, PoseidonRO},
    traits::ROTrait,
};

use super::bridge::{
    ark_fr_to_circuit, ark_g1_to_coords, circuit_to_ark_fr_canonical, CircuitField, PointCoords,
};

/// One tuple's Schnorr blinding-equality proof, as consumed by the
/// circuit. Mirrors [`BlindingEqProof`](crate::BlindingEqProof)
/// with the commitment unwrapped to a bare group element.
#[derive(Clone, Copy, Debug)]
pub struct SigmaWitness {
    /// The prover's Schnorr commitment `R = k·h`.
    pub r_commit: ArkG1Affine,
    /// The response `s = k + e·c`.
    pub response: ArkFr,
}

impl Default for SigmaWitness {
    fn default() -> Self {
        Self {
            r_commit: ArkG1Affine::identity(),
            response: ArkFr::from(0u64),
        }
    }
}

/// Domain tags. Distinct small field constants rather than hashed
/// byte strings, so the circuit can allocate them as constants for
/// free. They mirror the byte tags the SHA256 path uses:
/// `aegon.fs.r_index`, `aegon.fs.r_value`,
/// `aegon.audit.blinding_eq.v1`.
///
/// The high byte is the transcript version ([`TRANSCRIPT_VERSION`]), so
/// transcripts of different versions never share a challenge. Version 1
/// truncated challenges to 128 bits; version 2 samples them uniformly
/// from `Fr` ([`CHALLENGE_BITS`]).
pub mod domain {
    use super::TRANSCRIPT_VERSION;
    const V: u64 = TRANSCRIPT_VERSION << 8;
    /// `aegon.fs.r_index`
    pub const CHAIN_INDEX: u64 = V | 1;
    /// `aegon.fs.r_value`
    pub const CHAIN_VALUE: u64 = V | 2;
    /// `aegon.audit.blinding_eq.v1`
    pub const SIGMA_CHALLENGE: u64 = V | 3;
    /// Running digest of an epoch's per-tuple commitment tuple.
    /// Has no SHA256 counterpart — it exists only to let the IVC
    /// state commit to the epoch it is describing.
    pub const STATE_DIGEST: u64 = V | 4;
    /// Absorbed after a challenge's first candidate to derive its second
    /// (see [`super::squeeze_challenge`]).
    pub const CHALLENGE_RETRY: u64 = V | 5;
}

/// Version of the Poseidon audit transcript, bound into every domain tag.
pub const TRANSCRIPT_VERSION: u64 = 2;

/// Bit width of a Fiat–Shamir challenge candidate: the full width of the
/// circuit field `Fq`, so a candidate is a whole Poseidon output.
///
/// The protocol's challenges (`r_index`, `r_value`, and the Schnorr `e`)
/// must be uniform in BN254's scalar field `Fr`: the consistency-soundness
/// lemma needs `8 n^2 Q^3 <= |Fr|` (about `2^248` for a century of 30 s
/// epochs and `2^64` queries), which a 128-bit challenge space cannot
/// meet. They are therefore set independently of Nova's internal
/// `NUM_CHALLENGE_BITS`, which only governs Nova's own folding.
pub const CHALLENGE_BITS: usize = 254;

/// Bit width of the IVC state digest. Matches Nova's `NUM_HASH_BITS`
/// (the same width Nova uses for its own folded state hashes), for
/// 125-bit collision resistance.
pub const DIGEST_BITS: usize = NUM_HASH_BITS;

/// Shape parameters bound into every transcript. Two directories with
/// different polynomial sizes or tuple counts must never produce
/// colliding challenges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FsParams {
    /// Number of variables of the committed multilinear polynomials,
    /// i.e. `KZHKCommitment::get_num_vars`.
    pub num_vars: usize,
    /// Number of tuples in the directory.
    pub width: usize,
}

/// The Poseidon constants shared by the native and circuit sides.
///
/// Building these generates full round-constant and MDS tables for
/// both sponge widths, which costs on the order of a hundred
/// milliseconds — far more than the derivation it parameterises. They
/// are deterministic, so [`ro_constants_cached`] builds them once per
/// process and every hot path should use that. This owned-value
/// constructor exists for the circuit, whose RO takes the constants
/// by value.
pub fn ro_constants() -> PoseidonConstantsCircuit<CircuitField> {
    ro_constants_cached().clone()
}

/// Process-wide cached Poseidon constants.
///
/// Every native derivation goes through here. Without the cache the
/// server would regenerate the tables on every chain-scalar and every
/// per-tuple Schnorr challenge, which dominates the actual audit
/// arithmetic by two orders of magnitude.
pub fn ro_constants_cached() -> &'static PoseidonConstantsCircuit<CircuitField> {
    static CONSTANTS: OnceLock<PoseidonConstantsCircuit<CircuitField>> = OnceLock::new();
    CONSTANTS.get_or_init(PoseidonConstantsCircuit::<CircuitField>::default)
}

fn new_ro(constants: &PoseidonConstantsCircuit<CircuitField>) -> PoseidonRO<CircuitField> {
    PoseidonRO::new(constants.clone())
}

/// Absorb the fixed transcript prefix: domain tag then shape.
fn absorb_prefix(ro: &mut PoseidonRO<CircuitField>, domain: u64, params: FsParams) {
    ro.absorb(CircuitField::from(domain));
    ro.absorb(CircuitField::from(params.num_vars as u64));
    ro.absorb(CircuitField::from(params.width as u64));
}

/// Prefix for per-tuple transcripts, which bind the polynomial width
/// but not the tuple count.
fn absorb_prefix_one_tuple(ro: &mut PoseidonRO<CircuitField>, domain: u64, num_vars: usize) {
    ro.absorb(CircuitField::from(domain));
    ro.absorb(CircuitField::from(num_vars as u64));
}

/// Absorb one BN254 G1 point as `(x, y, is_infinity)` — the same
/// three field elements, in the same order, that Nova's
/// `AllocatedPoint::absorb_in_ro` feeds the circuit RO.
fn absorb_point(ro: &mut PoseidonRO<CircuitField>, p: &PointCoords) {
    ro.absorb(p.x);
    ro.absorb(p.y);
    ro.absorb(p.infinity_field());
}

/// Squeeze a challenge uniform in `Fr` from a transcript.
///
/// `Fq`'s modulus `q` is slightly larger than `Fr`'s modulus `r`, so a
/// whole Poseidon output (the first candidate) is accepted when its
/// canonical integer is below `r`. Otherwise the second candidate is the
/// Poseidon output of `(first, CHALLENGE_RETRY)`, accepted on the same
/// condition. In the random-oracle model the accepted value is uniform
/// in `Fr`. Both candidates fail with probability about
/// `((q - r) / q)^2 ~ 2^-253.6`, in which case the transition is
/// rejected: this panics rather than return a challenge outside that
/// distribution. The circuit (`super::circuit`) makes the same choice and
/// is unsatisfiable in that case.
fn squeeze_challenge(ro: &mut PoseidonRO<CircuitField>) -> ArkFr {
    if let Some(c) = circuit_to_ark_fr_canonical(ro.squeeze(CHALLENGE_BITS, false)) {
        return c;
    }
    ro.absorb(CircuitField::from(domain::CHALLENGE_RETRY));
    circuit_to_ark_fr_canonical(ro.squeeze(CHALLENGE_BITS, false)).expect(
        "both Fiat-Shamir challenge candidates fall outside Fr (probability ~2^-253.6); \
         the transition is rejected",
    )
}

/// Derive a chain scalar `r' = Poseidon(domain, shape, prev_r, commits…)`.
///
/// `commits` is every tuple's new data commitment, in tuple order, so
/// the challenge binds the whole epoch (for one dictionary, its single
/// new commitment).
///
/// Returns a value uniform in `Fr` (see [`squeeze_challenge`]).
pub fn poseidon_chain_scalar(
    constants: &PoseidonConstantsCircuit<CircuitField>,
    domain: u64,
    params: FsParams,
    prev_r: ArkFr,
    commits: &[ArkG1Affine],
) -> ArkFr {
    let mut ro = new_ro(constants);
    absorb_prefix(&mut ro, domain, params);
    ro.absorb(ark_fr_to_circuit(prev_r));
    for c in commits {
        absorb_point(&mut ro, &ark_g1_to_coords(c));
    }
    squeeze_challenge(&mut ro)
}

/// Derive the Schnorr challenge `e` for one tuple's value-chain
/// blinding-equality proof (paper §7).
///
/// Mirrors the transcript of `sigma::fs_challenge` on the SHA256
/// path: the four chain commitments, the chain scalar, and the
/// prover's Schnorr commitment `R`. Binding all six stops the prover
/// choosing any of them after seeing the others.
///
/// Takes `num_vars` rather than a full [`FsParams`] because this
/// transcript is *per tuple*: the tuple count is neither available at
/// the call site nor meaningful here, since `r_chain` — which is in
/// the transcript — already binds every tuple's commitments.
#[allow(clippy::too_many_arguments)]
pub fn poseidon_sigma_challenge(
    constants: &PoseidonConstantsCircuit<CircuitField>,
    num_vars: usize,
    prev_poly: &ArkG1Affine,
    next_poly: &ArkG1Affine,
    prev_rand: &ArkG1Affine,
    next_rand: &ArkG1Affine,
    r_chain: ArkFr,
    r_commit: &ArkG1Affine,
) -> ArkFr {
    let mut ro = new_ro(constants);
    absorb_prefix_one_tuple(&mut ro, domain::SIGMA_CHALLENGE, num_vars);
    for p in [prev_poly, next_poly, prev_rand, next_rand] {
        absorb_point(&mut ro, &ark_g1_to_coords(p));
    }
    ro.absorb(ark_fr_to_circuit(r_chain));
    absorb_point(&mut ro, &ark_g1_to_coords(r_commit));
    squeeze_challenge(&mut ro)
}

/// One tuple's four published commitments, in the canonical order
/// they are absorbed into the state digest.
///
/// Deliberately mirrors the field order of
/// [`EpochCommitment`](crate::EpochCommitment).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpochPoints {
    /// Commitment to the tuple's index polynomial.
    pub index: ArkG1Affine,
    /// Commitment to the tuple's value polynomial.
    pub value: ArkG1Affine,
    /// Commitment to the index chain's randomised polynomial.
    pub rand_index: ArkG1Affine,
    /// Commitment to the value chain's randomised polynomial.
    pub rand_value: ArkG1Affine,
}

impl EpochPoints {
    /// The four points in absorb order.
    pub fn as_array(&self) -> [ArkG1Affine; 4] {
        [self.index, self.value, self.rand_index, self.rand_value]
    }
}

/// Poseidon digest of a whole epoch's per-tuple commitment tuple.
///
/// This is the IVC state's handle on "which epoch am I describing".
/// The verifier recomputes it over the `per_tuple` tuple it already
/// downloaded and compares against the folded output, which is what
/// ties an otherwise free-floating recursive proof to the concrete
/// commitments on the bulletin board.
///
/// Returns a `DIGEST_BITS`-wide value in the circuit field.
pub fn poseidon_state_digest(
    constants: &PoseidonConstantsCircuit<CircuitField>,
    params: FsParams,
    per_tuple: &[EpochPoints],
) -> CircuitField {
    let mut ro = new_ro(constants);
    absorb_prefix(&mut ro, domain::STATE_DIGEST, params);
    for tuple in per_tuple {
        for p in tuple.as_array() {
            absorb_point(&mut ro, &ark_g1_to_coords(&p));
        }
    }
    ro.squeeze(DIGEST_BITS, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::PrimeGroup;
    use ark_std::rand::SeedableRng;
    use ark_std::UniformRand;
    use rand_chacha::ChaCha20Rng;

    fn pt(i: u64) -> ArkG1Affine {
        (ark_bn254::G1Projective::generator() * ArkFr::from(i + 1)).into()
    }

    fn params() -> FsParams {
        FsParams {
            num_vars: 10,
            width: 4,
        }
    }

    #[test]
    fn chain_scalar_is_deterministic() {
        let c = ro_constants();
        let commits: Vec<_> = (0..4).map(pt).collect();
        let a = poseidon_chain_scalar(
            &c,
            domain::CHAIN_INDEX,
            params(),
            ArkFr::from(7u64),
            &commits,
        );
        let b = poseidon_chain_scalar(
            &c,
            domain::CHAIN_INDEX,
            params(),
            ArkFr::from(7u64),
            &commits,
        );
        assert_eq!(a, b);
    }

    /// A challenge must move if *any* transcript input moves —
    /// otherwise a malicious server gets freedom it should not have.
    #[test]
    fn chain_scalar_binds_every_input() {
        let c = ro_constants();
        let commits: Vec<_> = (0..4).map(pt).collect();
        let base = poseidon_chain_scalar(
            &c,
            domain::CHAIN_INDEX,
            params(),
            ArkFr::from(7u64),
            &commits,
        );

        // different domain (index vs value chain)
        assert_ne!(
            base,
            poseidon_chain_scalar(
                &c,
                domain::CHAIN_VALUE,
                params(),
                ArkFr::from(7u64),
                &commits
            )
        );
        // different previous chain scalar
        assert_ne!(
            base,
            poseidon_chain_scalar(
                &c,
                domain::CHAIN_INDEX,
                params(),
                ArkFr::from(8u64),
                &commits
            )
        );
        // different shape
        let other_params = FsParams {
            num_vars: 11,
            width: 4,
        };
        assert_ne!(
            base,
            poseidon_chain_scalar(
                &c,
                domain::CHAIN_INDEX,
                other_params,
                ArkFr::from(7u64),
                &commits
            )
        );
        // a single perturbed commitment
        let mut tweaked = commits.clone();
        tweaked[2] = pt(99);
        assert_ne!(
            base,
            poseidon_chain_scalar(
                &c,
                domain::CHAIN_INDEX,
                params(),
                ArkFr::from(7u64),
                &tweaked
            )
        );
        // reordered commitments (tuple order is part of the statement)
        let mut swapped = commits.clone();
        swapped.swap(0, 1);
        assert_ne!(
            base,
            poseidon_chain_scalar(
                &c,
                domain::CHAIN_INDEX,
                params(),
                ArkFr::from(7u64),
                &swapped
            )
        );
    }

    /// Challenges use the whole field, not a truncated prefix: over
    /// 64 samples, some must have a bit set above position 128 (each
    /// does with probability about 1 - 2^-125).
    #[test]
    fn chain_scalar_uses_full_width() {
        use ark_ff::{BigInteger, PrimeField};
        let c = ro_constants();
        let mut rng = ChaCha20Rng::seed_from_u64(9);
        let mut wide = 0;
        for _ in 0..64 {
            let commits: Vec<ArkG1Affine> = (0..3)
                .map(|_| (ark_bn254::G1Projective::generator() * ArkFr::rand(&mut rng)).into())
                .collect();
            let r = poseidon_chain_scalar(
                &c,
                domain::CHAIN_INDEX,
                params(),
                ArkFr::rand(&mut rng),
                &commits,
            );
            let bits = r.into_bigint().to_bits_le();
            wide += bits.iter().skip(128).any(|b| *b) as usize;
        }
        assert_eq!(wide, 64);
    }

    #[test]
    fn sigma_challenge_binds_every_input() {
        let c = ro_constants();
        let (a, b, d, e, f) = (pt(1), pt(2), pt(3), pt(4), pt(5));
        let base =
            poseidon_sigma_challenge(&c, params().num_vars, &a, &b, &d, &e, ArkFr::from(3u64), &f);
        assert_ne!(
            base,
            poseidon_sigma_challenge(
                &c,
                params().num_vars,
                &pt(9),
                &b,
                &d,
                &e,
                ArkFr::from(3u64),
                &f
            )
        );
        assert_ne!(
            base,
            poseidon_sigma_challenge(&c, params().num_vars, &a, &b, &d, &e, ArkFr::from(4u64), &f)
        );
        assert_ne!(
            base,
            poseidon_sigma_challenge(
                &c,
                params().num_vars,
                &a,
                &b,
                &d,
                &e,
                ArkFr::from(3u64),
                &pt(9)
            )
        );
        // argument order must matter: swapping prev/next changes the claim
        assert_ne!(
            base,
            poseidon_sigma_challenge(&c, params().num_vars, &b, &a, &d, &e, ArkFr::from(3u64), &f)
        );
    }

    #[test]
    fn state_digest_binds_every_tuple_and_slot() {
        let c = ro_constants();
        let tuple = |i: u64| EpochPoints {
            index: pt(i * 4),
            value: pt(i * 4 + 1),
            rand_index: pt(i * 4 + 2),
            rand_value: pt(i * 4 + 3),
        };
        let base_tuples: Vec<_> = (0..4).map(tuple).collect();
        let base = poseidon_state_digest(&c, params(), &base_tuples);
        assert_eq!(base, poseidon_state_digest(&c, params(), &base_tuples));

        // perturb each of the four slots on one tuple
        for slot in 0..4 {
            let mut s = base_tuples.clone();
            let arr = &mut s[2];
            match slot {
                0 => arr.index = pt(777),
                1 => arr.value = pt(777),
                2 => arr.rand_index = pt(777),
                _ => arr.rand_value = pt(777),
            }
            assert_ne!(base, poseidon_state_digest(&c, params(), &s), "slot {slot}");
        }

        // tuple order is part of the statement
        let mut reordered = base_tuples.clone();
        reordered.swap(0, 3);
        assert_ne!(base, poseidon_state_digest(&c, params(), &reordered));
    }

    /// The identity commitment (a zero polynomial, i.e. the genesis
    /// epoch) must be absorbed distinguishably rather than as a
    /// silent `(0, 0)`.
    #[test]
    fn identity_commitment_is_distinguishable() {
        let c = ro_constants();
        let ident = ArkG1Affine::identity();
        let d0 = poseidon_chain_scalar(
            &c,
            domain::CHAIN_INDEX,
            params(),
            ArkFr::from(0u64),
            &[ident],
        );
        let d1 = poseidon_chain_scalar(
            &c,
            domain::CHAIN_INDEX,
            params(),
            ArkFr::from(0u64),
            &[pt(0)],
        );
        assert_ne!(d0, d1);
    }
}
