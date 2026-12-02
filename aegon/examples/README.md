# Examples

Runnable programs. Run every command from the repository root.

| Example | What it shows |
| :--- | :--- |
| [`dictionary`](dictionary.rs) | One dictionary in private mode across three epochs: lookups, a consistency proof, per-epoch audits, and a fast-forward (IVC) audit. |
| [`ecvrf_e2e`](ecvrf_e2e.rs), [`ecvrf_smoke`](ecvrf_smoke.rs), [`ecvrf_bench`](ecvrf_bench.rs) | ECVRF key setup, proof checks, and a micro-benchmark. |

## One dictionary on one machine

```bash
cargo run --release -p aegon --features ivc_audit --example dictionary
```

```text
dictionary: 2^12 slots
published epochs 1..=3; each passed the per-epoch audit
lookup alice: verified (1 probes)
lookup bob: verified (1 probes)
bob unchanged since epoch 2: true
alice unchanged since epoch 2: false
IVC audit: epochs 0..=3 verified with one proof (1.7s including setup)
```

What happens:

1. `Aegon::setup` builds a hiding dictionary with 2^12 slots over KZH-k
   (k = 3), with the Poseidon audit transcript, which the IVC circuit needs.
2. Three publishes: alice registers, bob registers, alice updates her key.
   After each, the per-epoch auditor (`verify_invariance`) checks the
   transition from the two published commitments alone.
3. Lookups prove each label's current value against the latest commitment.
4. Consistency proofs: bob's value is unchanged since epoch 2; alice's is
   not, so her proof does not verify.
5. The IVC prover folds every epoch into one Nova proof. An auditor that was
   offline the whole time verifies it once, starting from the public genesis
   commitment, and is current.

For many dictionaries at once (sharded Aegon), see
[`docs/deployment.md`](../../docs/deployment.md).
