# Build & test

```bash
cargo build --release -p aegon
cargo test  --release -p aegon --features vkd       # vkd includes ivc_audit
cargo test  --release -p aegon_crypto
cargo test  --release -p sharded_kd --features aegon,irondict,akd
```

`sharded_kd`'s tests over real directories run sharded Aegon end to end:
plain and private, per-epoch audits, value histories, fast-forward (one
IVC per shard, each client checking its own shard, in process and over
gRPC), a masking server shared by two shards and then detached, and a
masking server for another SRS being refused.

The KZH-k test SRS is cached on disk, in `$AEGON_SRS_CACHE` or else
`../artifacts/srs` relative to the working directory. The cache is
best-effort: when it cannot be written, the SRS is recomputed.

## Test status

Test `aegon` and `aegon_crypto` in **separate** invocations: a combined
`-p aegon -p aegon_crypto` unifies features, which switches `aegon_crypto` to
`parallel` and runs its SRS-heavy unit tests under nested rayon pools,
exhausting the thread limit inside arkworks' MSM.

### Known limitation: `aegon_crypto` alone, with `parallel`

`cargo test -p aegon_crypto --features parallel` fails, and the cause is upstream.
The pinned arkworks revision builds a **fresh rayon `ThreadPool` per chunk, on
every MSM call**, and unwraps the result:

```rust
// algebra @ 598a5fb, ec/src/scalar_mul/variable_base/mod.rs:546
let result = rayon::ThreadPoolBuilder::new()
    .num_threads(THREADS_PER_CHUNK.min(rayon::current_num_threads()))
    .build()
    .unwrap()
    .install(|| msm_bigint_wnaf_parallel::<V>(bases, scalars));
```

`msm_unchecked` → `msm_bigint` → `msm_bigint_wnaf` is the path BN254 G1 takes
(`NEGATION_IS_CHEAP`), and `num_chunks` is `current_num_threads() / 2`, so each
MSM spawns and tears down roughly one thread per core.

Two ways that surfaces, both in debug builds:

* At the default stack, `test_dense_boolean_k4` overflows a worker's stack --
  alone, at `--test-threads=1`, so it is depth and not contention.
* Raise `RUST_MIN_STACK` enough to clear that and the four `k5` tests fail
  instead, because spawning those per-chunk pools with large stacks returns
  `EAGAIN`: `ThreadPoolBuildError { IOError(Os { code: 35, WouldBlock }) }`.

`aegon` depends on `aegon_crypto` with `parallel` enabled and exercises the same code
through its own suite, which passes -- its MSMs are smaller, so it does not
reach either edge. That is why the two crates are tested separately.

Worth knowing beyond the test failure: this per-call pool construction is on
the hot path for every commit and opening, release builds included. Whether a
newer arkworks revision avoids it is untested here; the revisions are pinned
deliberately, and changing them moves the published measurements.

## Fast-forward (IVC)

Behind the `ivc_audit` feature (which `vkd` includes). A client that has
been offline verifies one recursive proof instead of replaying every missed
epoch, at a cost independent of how many it missed. One IVC folds one
dictionary's chain; sharded Aegon runs one per shard, and a client checks
only its own shard's.

```bash
cargo test -p aegon --release --features ivc_audit
cargo run  -p aegon --release --features ivc_audit --example dictionary
```

The IVC circuit recomputes the audit's Fiat-Shamir challenges, so the
dictionary must use the Poseidon audit transcript from its first epoch:

```rust
use aegon::ivc::adapter::poseidon_audit_fs;
use aegon::VrfProver;
let config = presets::kzh::<Bn254>(log_capacity, k, true, VrfProver::from_env().expect("slot VRF key"))
    .with_audit_fs(poseidon_audit_fs());
```

The generic `AegonConfig` default is SHA-256 (Poseidon hashes into BN254's
base field and is undefined elsewhere); `AegonVkd` always uses Poseidon.
Servers and auditors must agree: a mismatch rejects every epoch.
