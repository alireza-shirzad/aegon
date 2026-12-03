# Examples

Runnable programs. Run every command from the repository root.

| Example | What it shows |
| :--- | :--- |
| [`dictionary`](dictionary.rs) | One dictionary in private mode across three epochs: lookups, a value history, per-epoch audits, and a fast-forward (IVC) proof. |
| [`ecvrf_e2e`](ecvrf_e2e.rs) | The slot VRF on its own: key setup, proofs, and rejection of tampered proofs. |

## One dictionary on one machine

```bash
cargo run --release -p aegon --features ivc_audit --example dictionary
```

```text
dictionary: 2^12 slots
published epochs 1..=3; each passed the per-epoch audit
lookup alice: verified (1 probes)
lookup bob: verified (1 probes)
alice's value from epoch 1: alice-key-1
alice's value from epoch 3: alice-key-2
fast-forward: epochs 0..=3 verified with one proof (1.7s including setup)
```

What happens:

1. `Aegon::setup` builds a hiding dictionary with 2^12 slots over KZH-k
   (k = 3), with the Poseidon audit transcript, which the IVC circuit needs.
2. Three publishes: alice registers, bob registers, alice updates her key.
   After each, the per-epoch auditor (`verify_invariance`) checks the
   transition from the two published commitments alone.
3. Lookups prove each label's current value against the latest commitment.
4. History: alice's value changes (epochs 1 and 3), proven from openings
   the server stored when each was published.
5. Fast-forward: the IVC prover folds every epoch into one Nova proof. A
   client that was offline the whole time verifies it once, starting from
   the public genesis commitment, and is current.

For many dictionaries at once (sharded Aegon), see
[`docs/deployment.md`](../../docs/deployment.md).
