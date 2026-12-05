//! Measures every cost of KZH-k that depends on its block parameter `k`, to
//! choose `k` per number of variables `µ` (`KZHKConfig::optimal_k`).
//!
//! Per (µ, k), medians over `--reps` runs on one polynomial (half full,
//! like a dictionary table):
//!
//! * `mask_ms`: building one masking package (a masking server's work per
//!   hiding opening; the shard's own work when no masking server is
//!   attached);
//! * `zk_open_ms`: one hiding opening with a ready package (the value side
//!   of a lookup);
//! * `open_ms`: one plain opening at a Boolean point (the label side of a
//!   lookup does one per probe);
//! * `verify_ms`, `proof_bytes`: one hiding opening, on the client;
//! * `publish_ms`: folding a 64-entry update into the commitment state
//!   (`commit` + `update_state` of the delta, then `fma_state`).
//!
//! ```text
//! cd aegon && cargo run --release -p aegon_crypto --example kzhk_k_sweep -- --mu 6..=20
//! ```
//! (run from a crate directory: test SRSs are cached in `../artifacts/srs`).

use std::time::Instant;

use aegon_crypto::pcs::kzhk::structs::KZHKConfig;
use aegon_crypto::pcs::kzhk::KZHK;
use aegon_crypto::pcs::PolynomialCommitmentScheme;
use aegon_crypto::poly::DenseOrSparseMLE;
use aegon_crypto::transcript::{FsTranscript, IOPTranscript};
use ark_bn254::{Bn254 as E, Fr};
use ark_poly::SparseMultilinearExtension;
use ark_serialize::CanonicalSerialize;
use ark_std::{test_rng, UniformRand};
use rand::RngCore;

type Pcs = KZHK<E>;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn ms<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed().as_secs_f64() * 1e3)
}

fn sparse(mu: usize, n: usize, rng: &mut impl rand::RngCore) -> SparseMultilinearExtension<Fr> {
    let evals: Vec<(usize, Fr)> = (0..n)
        .map(|_| ((rng.next_u64() as usize) % (1 << mu), Fr::rand(rng)))
        .collect();
    SparseMultilinearExtension::from_evaluations(mu, &evals)
}

fn parse_range(s: &str) -> Vec<usize> {
    if let Some((a, b)) = s.split_once("..=") {
        (a.parse().unwrap()..=b.parse().unwrap()).collect()
    } else {
        s.split(',').map(|x| x.parse().unwrap()).collect()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let mus = parse_range(&arg("--mu").unwrap_or("6..=20".into()));
    let ks = arg("--k").map(|s| parse_range(&s));
    let reps: usize = arg("--reps").map_or(15, |r| r.parse().unwrap());

    println!("mu,k,optimal_k,mask_ms,zk_open_ms,open_ms,verify_ms,proof_bytes,publish_ms");
    for &mu in &mus {
        let mut rng = test_rng();
        let rng = &mut rng;
        let poly = DenseOrSparseMLE::Sparse(sparse(mu, 1 << (mu - 1), rng));
        let kset: Vec<usize> = ks
            .clone()
            .unwrap_or_else(|| (2..=mu.min(10)).collect())
            .into_iter()
            .filter(|&k| k <= mu)
            .collect();
        for k in kset {
            let srs = Pcs::gen_srs_for_testing(KZHKConfig::new(k, true), rng, mu).unwrap();
            let (ck, vk) = Pcs::trim(&srs, None, Some(mu)).unwrap();
            drop(srs);
            let (com, mut state) = Pcs::commit(&ck, &poly).unwrap();
            Pcs::update_state(&ck, &poly, &com, &mut state).unwrap();

            let (mut mask, mut zk_open, mut open, mut verify, mut publish) =
                (vec![], vec![], vec![], vec![], vec![]);
            let mut proof_bytes = 0;
            for _ in 0..reps {
                let point: Vec<Fr> = (0..mu)
                    .map(|_| Fr::from((rng.next_u64() % 2) as u64))
                    .collect();
                let (package, t) = ms(|| Pcs::generate_masking_package(&ck, mu).unwrap());
                mask.push(t);
                let mut tr = IOPTranscript::new(b"sweep");
                let ((proof, value), t) = ms(|| {
                    Pcs::open_zk_with_package(
                        &ck,
                        &com,
                        poly.as_ref(),
                        &point,
                        &state,
                        &mut tr,
                        &package,
                    )
                    .unwrap()
                });
                zk_open.push(t);
                proof_bytes = proof.compressed_size();
                let (_, t) =
                    ms(|| Pcs::open_non_zk(&ck, &com, poly.as_ref(), &point, &state).unwrap());
                open.push(t);
                let mut tr = IOPTranscript::new(b"sweep");
                let (ok, t) =
                    ms(|| Pcs::verify(&vk, &com, &point, &value, &proof, &mut tr).unwrap());
                assert!(ok, "proof does not verify (mu={mu}, k={k})");
                verify.push(t);

                let delta = DenseOrSparseMLE::Sparse(sparse(mu, 64, rng));
                let mut target = state.clone();
                let (_, t) = ms(|| {
                    let (dc, mut ds) = Pcs::commit(&ck, &delta).unwrap();
                    Pcs::update_state(&ck, &delta, &dc, &mut ds).unwrap();
                    Pcs::fma_state(&ck, &mut target, Fr::from(1u64), &ds).unwrap();
                });
                publish.push(t);
            }
            println!(
                "{mu},{k},{},{:.3},{:.3},{:.3},{:.3},{proof_bytes},{:.3}",
                KZHKConfig::optimal_k(mu),
                median(mask),
                median(zk_open),
                median(open),
                median(verify),
                median(publish),
            );
        }
    }
}
