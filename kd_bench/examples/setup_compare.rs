//! One shard's setup, as `kd_shard_server` runs it, for Aegon or IronDict:
//! wall-clock of the setup call and the serialized key sizes. AKD has no
//! structured setup.
//!
//! ```bash
//! AEGON_SRS_CACHE=/proc/no-cache cargo run --release -p kd_bench \
//!     --example setup_compare -- aegon 25
//! cargo run --release -p kd_bench --example setup_compare -- irondict 25
//! ```
//! Run each system in its own process, so neither inherits the other's
//! memory. Set `AEGON_SRS_CACHE` to an unwritable path so Aegon computes
//! its SRS (as the benchmark shards did) instead of reading a cached one.

use std::time::Instant;

use aegon::vkd::{AegonIvc, AegonVkd};
use ark_serialize::CanonicalSerialize;
use iron_key::vkd::IronVkd;
use sharded_kd::VkdServer;

fn main() {
    let mut args = std::env::args().skip(1);
    let dict = args.next().expect("aegon | irondict");
    let log: usize = args.next().map_or(25, |a| a.parse().expect("log2 slots"));
    match dict.as_str() {
        "aegon" => {
            let k = aegon::optimal_kzh_k(log);
            let t = Instant::now();
            let shard: AegonVkd =
                AegonVkd::insecure_setup(log, k, true, aegon::VrfProver::insecure_fixed())
                    .expect("Aegon setup");
            let setup = t.elapsed().as_secs_f64();
            let vk = shard.public_params().ctx.verifier_param.compressed_size();
            let t = Instant::now();
            let _ivc = AegonIvc::setup(&shard.public_params().ctx).expect("IVC setup");
            let ivc = t.elapsed().as_secs_f64();
            println!(
                "aegon 2^{log} k={k}: setup {setup:.1} s, verifier key {vk} B (compressed); \
                 fast-forward setup {ivc:.1} s"
            );
        }
        "irondict" => {
            let t = Instant::now();
            let pp = IronVkd::insecure_params(log, true, 0).expect("IronDict setup");
            let setup = t.elapsed().as_secs_f64();
            let pk = pp.ck.uncompressed_size();
            let vk = pp.verifier_key().compressed_size();
            println!(
                "irondict 2^{log}: setup {setup:.1} s, prover key {pk} B (uncompressed), \
                 verifier key {vk} B (compressed)"
            );
        }
        other => panic!("unknown dictionary {other}"),
    }
}
