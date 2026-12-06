//! What a client spends decoding an Aegon lookup proof, by encoding:
//! compressed points (the wire format) with and without validation, and
//! uncompressed points with and without validation. One thread.
//!
//! ```bash
//! RAYON_NUM_THREADS=1 cargo run --release -p aegon --example decode_cost -- 20
//! ```
//! (argument: log2 of the slots; k is the preset for it).

use std::time::Instant;

use aegon::{presets, Aegon, LookupProof, Sha256Hash, VrfProver};
use aegon_crypto::pcs::kzhk::KZHK;
use ark_bn254::Bn254;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, Compress, Validate};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;

type Pcs = KZHK<Bn254>;
type Proof = LookupProof<Bn254, Pcs>;

fn main() {
    let log: usize = std::env::args()
        .nth(1)
        .map_or(16, |a| a.parse().expect("log2 slots"));
    let k = aegon::optimal_kzh_k(log);
    let config = presets::kzh::<Bn254>(log, k, true, VrfProver::insecure_fixed());
    let mut rng = ChaCha20Rng::from_entropy();
    let mut server: Aegon<Bn254, Pcs, Sha256Hash> = Aegon::setup(&mut rng, &config).expect("setup");
    // A few hundred labels, so lookups probe like a filling dictionary.
    let batch: Vec<_> = (0..512u32)
        .map(|i| (format!("label-{i}").into_bytes(), format!("value-{i}").into_bytes()))
        .collect();
    server.publish(&batch).expect("publish");
    let proof = server.lookup(&batch[7].0).expect("lookup");

    let mut comp = Vec::new();
    proof.serialize_compressed(&mut comp).unwrap();
    let mut uncomp = Vec::new();
    proof.serialize_uncompressed(&mut uncomp).unwrap();
    println!(
        "2^{log} slots, k={k}: {} probes; compressed {} B, uncompressed {} B",
        proof.num_probes(),
        comp.len(),
        uncomp.len()
    );
    let n = 300;
    let time = |name: &str, bytes: &[u8], c: Compress, v: Validate| {
        // Warm up, then time.
        let _ = Proof::deserialize_with_mode(bytes, c, v).unwrap();
        let t = Instant::now();
        for _ in 0..n {
            std::hint::black_box(Proof::deserialize_with_mode(bytes, c, v).unwrap());
        }
        println!("  {name:36} {:8.3} ms", t.elapsed().as_secs_f64() * 1e3 / n as f64);
    };
    time("compressed, validated (wire today)", &comp, Compress::Yes, Validate::Yes);
    time("compressed, not validated", &comp, Compress::Yes, Validate::No);
    time("uncompressed, validated", &uncomp, Compress::No, Validate::Yes);
    time("uncompressed, not validated", &uncomp, Compress::No, Validate::No);
}
