# Choosing KZH-k's `k`

`KZHKConfig::optimal_k(µ)` picks KZH-k's block parameter `k` for a
polynomial of `µ` variables. The objective is the prover's work per hiding
opening: building one masking package (a masking server's work, or the
shard's when none is attached) plus the opening itself. That work sets a
masking server's throughput, since it builds packages on every core at once.

The choice follows the paper's cost model `f(k) = k(k − 1)·2^(µ/k)`,
minimised over `k ≥ 2` (at `k = 1` there is no auxiliary table and the
model does not apply), except where measurement beat the model by more than
5%: µ = 9 (`k = 3`) and µ = 11–12 (`k = 4`).

`aegon_crypto/examples/kzhk_k_sweep.rs` measures every `k` (BN254, a
half-full polynomial): "work" is single-threaded time, mask + hiding
opening; "latency" is the same on all cores. The chosen `k`:

| µ | paper k | chosen k |
|---|---|---|
| 6 | 2 | 2 |
| 7 | 2 | 2 |
| 8 | 2 | 2 |
| 9 | 2 | 3 |
| 10 | 3 | 3 |
| 11 | 3 | 4 |
| 12 | 3 | 4 |
| 13 | 4 | 4 |
| 14 | 4 | 4 |
| 15 | 5 | 5 |
| 16 | 5 | 5 |
| 17 | 5 | 5 |
| 18 | 6 | 6 |
| 19 | 6 | 6 |
| 20 | 6 | 6 |
| 22 | 7 | 7 |
| 24 | 8 | 8 |

Other costs move the other way as `k` grows: client verification and the
per-publish state update grow roughly linearly in `k`, which is why the parallel-latency optimum (larger `k`) is not used. The plain label-side openings at Boolean points are
cheap at every `k`.

Rerun: `cd aegon && cargo run --release -p aegon_crypto [--features parallel] --example kzhk_k_sweep -- --mu 6..=20`.
