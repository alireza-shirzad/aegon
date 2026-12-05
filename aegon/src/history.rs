// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Client-side verification of a label's value history (paper §7.2).
//!
//! The server keeps, per label, the openings it computed when the label
//! registered and when its value changed, and no past dictionary states.
//! A [`HistoryProof`] is those openings plus a few at the current epoch;
//! [`verify_history`] checks that they tell one consistent story. In
//! both modes ([`HistoryMode`]):
//!
//! * the label's slot, and the slots probed before it, have not changed
//!   since the registration epoch, via `rand_index` (labels are
//!   immutable);
//! * nothing changed between consecutive listed changes, nor since the last
//!   one, via `rand_value` equality;
//! * the current lookup shows the last listed value.
//!
//! [`HistoryMode::Full`] also shows each change itself:
//!
//! * the label's slot was empty just before registration;
//! * each listed change happened (`rand_value` moved at its epoch) and set
//!   the listed value (`value` opening).
//!
//! This is sound only if every epoch in between
//! passed an audit: the audit is what ties each `rand` polynomial to the
//! data polynomials.

use ark_ec::pairing::Pairing;
use ark_ff::Zero;

use super::config::VerifierContext;
use super::error::AegonError;
use super::hash::{bool_index_to_point, HashSuite};
use super::types::{AegonPcs, EpochCommitment, HistoryMode, HistoryProof, Label, Opening, Value};
use super::verify::{lookup_label_checks, lookup_value_checks, Openings};

const INDEX: &[u8] = b"aegon.rand_index.open";
const RAND_VALUE: &[u8] = b"aegon.rand_value.open";
const VALUE: &[u8] = b"aegon.value.open";

fn fail<T>(why: &'static str) -> Result<T, AegonError> {
    Err(AegonError::Verification(why))
}

/// Verifies `proof`, the answer to "the `requested` most recent value
/// changes of `label`" in `mode`. `commitments` are the published
/// commitments at [`HistoryProof::epochs`], in that order; the last is the
/// current one.
///
/// Returns the changes as `(epoch, value)`, oldest first: the value stayed
/// the same from `epoch` until the next change (or now). The value is
/// shown for every change in [`HistoryMode::Full`], and only for the last
/// (the current value) in [`HistoryMode::Unchanged`]. In full mode, fewer
/// than `requested` come back only if they are the label's whole history;
/// in unchanged mode fewer may come back (a weaker answer, never a false
/// one).
///
/// The work splits into the embedded lookup ([`verify_lookup_label`](crate::verify_lookup_label),
/// [`verify_lookup_value`](crate::verify_lookup_value)), the label history ([`verify_history_label`])
/// and the value history ([`verify_history_value`]). All their openings
/// are verified together at the end.
pub fn verify_history<E, P, H>(
    ctx: &VerifierContext<E, P>,
    commitments: &[EpochCommitment<E, P>],
    label: &Label,
    requested: usize,
    mode: HistoryMode,
    proof: &HistoryProof<E, P>,
) -> Result<Vec<(u64, Option<Value>)>, AegonError>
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
    check_shape(mode, proof)?;
    if mode == HistoryMode::Full && !proof.complete && changes.len() != requested {
        return fail("fewer changes than requested, but history not complete");
    }
    if proof.registered == 0 || first.epoch < proof.registered || last.epoch > now.epoch {
        return fail("change epochs out of range");
    }
    if !changes.windows(2).all(|w| w[0].epoch < w[1].epoch) {
        return fail("change epochs not increasing");
    }
    if proof.complete
        && (first.epoch != proof.registered
            || !first.before.as_ref().is_some_and(|b| b.0.is_zero()))
    {
        return fail("history claims to be complete but does not start at registration");
    }

    // The label's slot now, and the last listed value as its current value.
    let mut openings = Openings::new();
    let probes = lookup_label_checks::<E, P, H>(ctx, now, label, &proof.lookup, &mut openings)?;
    let slot = &probes[proof.lookup.ctr0 as usize];
    let Some(value) = &last.value else {
        return fail("current value missing");
    };
    lookup_value_checks::<E, P, H>(now, slot, value, &proof.lookup, &mut openings)?;

    history_label_checks(commitments, &probes, proof, &mut openings)?;
    history_value_checks::<E, P, H>(commitments, slot, proof, &mut openings)?;
    if !openings.verify(ctx)? {
        return fail("opening does not verify");
    }
    Ok(changes.iter().map(|c| (c.epoch, c.value.clone())).collect())
}

/// Checks that `proof` shows exactly what `mode` asks for (see
/// [`crate::ValueChange`]).
fn check_shape<E: Pairing, P: AegonPcs<E>>(
    mode: HistoryMode,
    proof: &HistoryProof<E, P>,
) -> Result<(), AegonError> {
    let full = mode == HistoryMode::Full;
    let n = proof.changes.len();
    let ok = proof.index_before_registration.is_some() == full
        && (full || !proof.complete)
        && proof.changes.iter().enumerate().all(|(i, c)| {
            c.value.is_some() == (full || i + 1 == n)
                && c.value_opening.is_some() == full
                && c.before.is_some() == (full || i > 0)
        });
    if ok {
        Ok(())
    } else {
        fail("proof does not match the history mode")
    }
}

/// The label history: the label's slot was occupied at
/// `proof.registered`, and nothing on its probe walk changed since; in
/// full mode also that the slot was empty just before (so `registered` is
/// the registration). `probes` are the walk's positions, from
/// [`verify_lookup_label`](crate::verify_lookup_label) on the embedded lookup.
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
    let mut openings = Openings::new();
    history_label_checks(commitments, probes, proof, &mut openings)?;
    verified(ctx, openings)
}

/// The checks of [`verify_history_label`] other than the openings, which
/// are added to `openings`.
fn history_label_checks<'a, E, P>(
    commitments: &'a [EpochCommitment<E, P>],
    probes: &[Vec<bool>],
    proof: &'a HistoryProof<E, P>,
    openings: &mut Openings<'a, E, P>,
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
    if let Some(empty) = &proof.index_before_registration {
        check(
            openings,
            &at(commitments, proof.registered - 1)?.rand_index_commitment,
            x,
            empty,
            INDEX,
        );
        if !empty.0.is_zero() {
            return fail("the label's slot was not empty before registration");
        }
    }
    let reg = at(commitments, proof.registered)?;
    for (o, x) in proof.index_at_registration.iter().zip(&points) {
        check(openings, &reg.rand_index_commitment, x, o, INDEX);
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
            check(openings, &now.rand_index_commitment, x, o, INDEX);
            if then.0 != o.0 {
                return fail("the label's slot changed since registration");
            }
        }
    } else if !proof.index_now.is_empty() {
        return fail("unexpected index openings");
    }
    Ok(())
}

/// The value history: nothing changed between the listed changes or since
/// the last; where shown (full mode), each change happened at its epoch
/// (`before != after`) and set its value. `slot` is the label's slot, from
/// [`verify_lookup_label`](crate::verify_lookup_label) on the embedded lookup.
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
    let mut openings = Openings::new();
    history_value_checks::<E, P, H>(commitments, slot, proof, &mut openings)?;
    verified(ctx, openings)
}

/// The checks of [`verify_history_value`] other than the openings, which
/// are added to `openings`.
fn history_value_checks<'a, E, P, H>(
    commitments: &'a [EpochCommitment<E, P>],
    slot: &[bool],
    proof: &'a HistoryProof<E, P>,
    openings: &mut Openings<'a, E, P>,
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
        let after = at(commitments, c.epoch)?;
        if let Some(p) = &c.value_opening {
            let Some(value) = &c.value else {
                return fail("value opening without its value");
            };
            openings.push(&after.value_commitment, x.clone(), H::h_f(value), p, VALUE);
        }
        check(
            openings,
            &after.rand_value_commitment,
            &x,
            &c.after,
            RAND_VALUE,
        );
        if let Some(b) = &c.before {
            let before = at(commitments, c.epoch - 1)?;
            check(openings, &before.rand_value_commitment, &x, b, RAND_VALUE);
            if b.0 == c.after.0 {
                return fail("a listed change did not change the value");
            }
        }
    }
    if !changes
        .windows(2)
        .all(|w| w[1].before.as_ref().is_some_and(|b| w[0].after.0 == b.0))
    {
        return fail("the value changed between two listed changes");
    }
    match (&proof.value_now, last.epoch < now.epoch) {
        (Some(o), true) => {
            check(openings, &now.rand_value_commitment, &x, o, RAND_VALUE);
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

/// Adds one opening to `openings`.
fn check<'a, E, P>(
    openings: &mut Openings<'a, E, P>,
    commitment: &'a P::Commitment,
    point: &[E::ScalarField],
    opening: &'a Opening<E, P>,
    transcript: &'static [u8],
) where
    E: Pairing,
    P: AegonPcs<E>,
{
    openings.push(
        commitment,
        point.to_vec(),
        opening.0,
        &opening.1,
        transcript,
    );
}

/// `Ok` iff every opening in `openings` verifies.
fn verified<E: Pairing, P: AegonPcs<E>>(
    ctx: &VerifierContext<E, P>,
    openings: Openings<'_, E, P>,
) -> Result<(), AegonError> {
    if openings.verify(ctx)? {
        Ok(())
    } else {
        fail("opening does not verify")
    }
}
