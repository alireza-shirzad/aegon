// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Client-side verification of a label's value history (paper §7.2).
//!
//! The server keeps, per label, the openings it computed when the label
//! registered and when its value changed, and no past dictionary states.
//! A [`HistoryProof`] is those openings plus a few at the current epoch;
//! [`verify_history`] checks that they tell one consistent story:
//!
//! * the label changed exactly once, at registration (labels are
//!   immutable): its slot was empty just before and occupied at the
//!   registration epoch, and neither it nor the slots probed before it
//!   changed since, via `rand_index`;
//! * each listed change happened (`rand_value` moved at its epoch) and set
//!   the listed value (`value` opening);
//! * nothing changed between consecutive listed changes, nor since the last
//!   one, via `rand_value` equality;
//! * the current lookup shows the last listed value.
//!
//! This is sound only if every epoch in between
//! passed an audit: the audit is what ties each `rand` polynomial to the
//! data polynomials.

use aegon_crypto::transcript::FsTranscript;
use ark_ec::pairing::Pairing;
use ark_ff::Zero;

use super::config::VerifierContext;
use super::error::AegonError;
use super::hash::{bool_index_to_point, HashSuite};
use super::types::{AegonPcs, EpochCommitment, HistoryProof, Label, Opening, Value};
use super::verify::{verify_lookup_label, verify_lookup_value};

const INDEX: &[u8] = b"aegon.rand_index.open";
const RAND_VALUE: &[u8] = b"aegon.rand_value.open";
const VALUE: &[u8] = b"aegon.value.open";

fn fail<T>(why: &'static str) -> Result<T, AegonError> {
    Err(AegonError::Verification(why))
}

/// Verifies `proof`, the answer to "the `requested` most recent value
/// changes of `label`". `commitments` are the published commitments at
/// [`HistoryProof::epochs`], in that order; the last is the current one.
///
/// Returns the changes as `(epoch, value)`, oldest first: the value was
/// `value` from `epoch` until the next change (or now). If fewer than
/// `requested` come back, they are the label's whole history.
///
/// The work splits into the embedded lookup ([`verify_lookup_label`],
/// [`verify_lookup_value`]), the label history ([`verify_history_label`])
/// and the value history ([`verify_history_value`]).
pub fn verify_history<E, P, H>(
    ctx: &VerifierContext<E, P>,
    commitments: &[EpochCommitment<E, P>],
    label: &Label,
    requested: usize,
    proof: &HistoryProof<E, P>,
) -> Result<Vec<(u64, Value)>, AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    H: HashSuite<E::ScalarField>,
{
    let Some(now) = commitments.last() else {
        return fail("no commitments");
    };
    if !commitments
        .iter()
        .map(|c| c.epoch)
        .eq(proof.epochs(now.epoch))
    {
        return fail("commitments do not match the history's epochs");
    }

    // Shape: exactly the requested number of changes, or fewer if the
    // history is complete.
    let changes = &proof.changes;
    let (Some(first), Some(last)) = (changes.first(), changes.last()) else {
        return fail("no value changes");
    };
    if requested == 0 || changes.len() > requested {
        return fail("more changes than requested");
    }
    if !proof.complete && changes.len() != requested {
        return fail("fewer changes than requested, but history not complete");
    }
    if proof.registered == 0 || first.epoch < proof.registered || last.epoch > now.epoch {
        return fail("change epochs out of range");
    }
    if !changes.windows(2).all(|w| w[0].epoch < w[1].epoch) {
        return fail("change epochs not increasing");
    }
    if proof.complete && (first.epoch != proof.registered || !first.before.0.is_zero()) {
        return fail("history claims to be complete but does not start at registration");
    }

    // The label's slot now, and the last listed value as its current value.
    let Some(probes) = verify_lookup_label::<E, P, H>(ctx, now, label, &proof.lookup)? else {
        return fail("current lookup");
    };
    let slot = &probes[proof.lookup.ctr0 as usize];
    if !verify_lookup_value::<E, P, H>(ctx, now, slot, &last.value, &proof.lookup)? {
        return fail("current lookup");
    }

    verify_history_label(ctx, commitments, &probes, proof)?;
    verify_history_value::<E, P, H>(ctx, commitments, slot, proof)?;
    Ok(changes.iter().map(|c| (c.epoch, c.value.clone())).collect())
}

/// The label history: the label was registered at `proof.registered` (its
/// slot was empty just before and occupied at it), and nothing on its
/// probe walk changed since. `probes` are the walk's positions, from
/// [`verify_lookup_label`] on the embedded lookup.
pub fn verify_history_label<E, P>(
    ctx: &VerifierContext<E, P>,
    commitments: &[EpochCommitment<E, P>],
    probes: &[Vec<bool>],
    proof: &HistoryProof<E, P>,
) -> Result<(), AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    let now = now(commitments)?;
    let points: Vec<Vec<E::ScalarField>> = probes.iter().map(|b| bool_index_to_point(b)).collect();
    if proof.registered == 0 || proof.index_at_registration.len() != points.len() {
        return fail("index openings do not match the probe walk");
    }
    let x = &points[proof.lookup.ctr0 as usize];
    let empty = &proof.index_before_registration;
    check(
        ctx,
        &at(commitments, proof.registered - 1)?.rand_index_commitment,
        x,
        empty,
        INDEX,
    )?;
    if !empty.0.is_zero() {
        return fail("the label's slot was not empty before registration");
    }
    let reg = at(commitments, proof.registered)?;
    for (o, x) in proof.index_at_registration.iter().zip(&points) {
        check(ctx, &reg.rand_index_commitment, x, o, INDEX)?;
    }
    if proof.index_at_registration[proof.lookup.ctr0 as usize]
        .0
        .is_zero()
    {
        return fail("the label was not registered at the claimed epoch");
    }
    if proof.registered < now.epoch {
        if proof.index_now.len() != points.len() {
            return fail("index openings do not match the probe walk");
        }
        for ((then, o), x) in proof
            .index_at_registration
            .iter()
            .zip(&proof.index_now)
            .zip(&points)
        {
            check(ctx, &now.rand_index_commitment, x, o, INDEX)?;
            if then.0 != o.0 {
                return fail("the label's slot changed since registration");
            }
        }
    } else if !proof.index_now.is_empty() {
        return fail("unexpected index openings");
    }
    Ok(())
}

/// The value history: each listed change happened at its epoch and set its
/// value, and nothing changed in between or since. `slot` is the label's
/// slot, from [`verify_lookup_label`] on the embedded lookup.
pub fn verify_history_value<E, P, H>(
    ctx: &VerifierContext<E, P>,
    commitments: &[EpochCommitment<E, P>],
    slot: &[bool],
    proof: &HistoryProof<E, P>,
) -> Result<(), AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
    H: HashSuite<E::ScalarField>,
{
    let now = now(commitments)?;
    let x = bool_index_to_point::<E::ScalarField>(slot);
    let changes = &proof.changes;
    let Some(last) = changes.last() else {
        return fail("no value changes");
    };
    for c in changes {
        if c.epoch == 0 {
            return fail("change epochs out of range");
        }
        let (before, after) = (at(commitments, c.epoch - 1)?, at(commitments, c.epoch)?);
        let v = (H::h_f(&c.value), c.value_opening.clone());
        check(ctx, &after.value_commitment, &x, &v, VALUE)?;
        check(
            ctx,
            &before.rand_value_commitment,
            &x,
            &c.before,
            RAND_VALUE,
        )?;
        check(ctx, &after.rand_value_commitment, &x, &c.after, RAND_VALUE)?;
        if c.before.0 == c.after.0 {
            return fail("a listed change did not change the value");
        }
    }
    if !changes.windows(2).all(|w| w[0].after.0 == w[1].before.0) {
        return fail("the value changed between two listed changes");
    }
    match (&proof.value_now, last.epoch < now.epoch) {
        (Some(o), true) => {
            check(ctx, &now.rand_value_commitment, &x, o, RAND_VALUE)?;
            if o.0 != last.after.0 {
                return fail("the value changed after the last listed change");
            }
        }
        (None, false) => {}
        _ => return fail("current value opening missing or unexpected"),
    }
    Ok(())
}

fn now<E: Pairing, P: AegonPcs<E>>(
    commitments: &[EpochCommitment<E, P>],
) -> Result<&EpochCommitment<E, P>, AegonError> {
    commitments
        .last()
        .ok_or(AegonError::Verification("no commitments"))
}

fn at<E: Pairing, P: AegonPcs<E>>(
    commitments: &[EpochCommitment<E, P>],
    epoch: u64,
) -> Result<&EpochCommitment<E, P>, AegonError> {
    commitments
        .iter()
        .find(|c| c.epoch == epoch)
        .ok_or(AegonError::Verification("missing commitment for an epoch"))
}

/// Verifies one opening.
fn check<E, P>(
    ctx: &VerifierContext<E, P>,
    commitment: &P::Commitment,
    point: &Vec<E::ScalarField>,
    opening: &Opening<E, P>,
    transcript: &'static [u8],
) -> Result<(), AegonError>
where
    E: Pairing,
    P: AegonPcs<E>,
{
    let mut tr = P::Transcript::new(transcript);
    if P::verify(
        &ctx.verifier_param,
        commitment,
        point,
        &opening.0,
        &opening.1,
        &mut tr,
    )? {
        Ok(())
    } else {
        fail("opening does not verify")
    }
}
