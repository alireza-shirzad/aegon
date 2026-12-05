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

Measured with `aegon_crypto/examples/kzhk_k_sweep.rs` on one 16-core VM
(the cluster's shard size), BN254, a half-full polynomial, medians of 9–15
runs. "Work" is single-threaded time, mask + hiding opening; "latency" is
the same with 16 threads. Before this change the code's table was off by
one from the model at µ = 6–9, 13–14 and 18–19.

| µ | paper k | old code k | new k | fastest k | work at paper / old / new / fastest (ms, 1 thread) | latency at new / fastest (ms, 16 threads) |
|---|---|---|---|---|---|---|
| 6 | 2 | 3 | 2 | 2 (1 thread), 3 (16) | 3.2 / 3.8 / 3.2 / 3.2 | 2.7 / 2.3 |
| 7 | 2 | 3 | 2 | 2 (1 thread), 4 (16) | 5.0 / 5.3 / 5.0 / 5.0 | 3.5 / 2.7 |
| 8 | 2 | 3 | 2 | 2 (1 thread), 4 (16) | 6.3 / 6.7 / 6.3 / 6.3 | 3.9 / 2.7 |
| 9 | 2 | 3 | 3 | 3 (1 thread), 6 (16) | 9.7 / 7.7 / 7.7 / 7.7 | 3.3 / 3.0 |
| 10 | 3 | 3 | 3 | 3 (1 thread), 4 (16) | 10.1 / 10.1 / 10.1 / 10.1 | 4.1 / 3.3 |
| 11 | 3 | 3 | 4 | 4 (1 thread), 4 (16) | 12.9 / 12.9 / 11.9 / 11.9 | 3.4 / 3.4 |
| 12 | 3 | 3 | 4 | 4 (1 thread), 6 (16) | 15.0 / 15.0 / 13.9 / 13.9 | 3.7 / 3.7 |
| 13 | 4 | 3 | 4 | 5 (1 thread), 5 (16) | 17.2 / 19.8 / 17.2 / 17.1 | 5.2 / 4.2 |
| 14 | 4 | 3 | 4 | 5 (1 thread), 6 (16) | 20.2 / 25.0 / 20.2 / 19.3 | 5.6 / 4.4 |
| 15 | 5 | 5 | 5 | 5 (1 thread), 7 (16) | 21.6 / 21.6 / 21.6 / 21.6 | 5.6 / 5.0 |
| 16 | 5 | 5 | 5 | 5 (1 thread), 8 (16) | 25.1 / 25.1 / 25.1 / 25.1 | 5.8 / 5.3 |
| 17 | 5 | 5 | 5 | 6 (1 thread), 6 (16) | 28.8 / 28.8 / 28.8 / 28.2 | 6.4 / 5.6 |
| 18 | 6 | 5 | 6 | 6 (1 thread), 7 (16) | 31.2 / 33.5 / 31.2 / 31.2 | 7.5 / 6.2 |
| 19 | 6 | 5 | 6 | 6 (1 thread), 9 (16) | 35.1 / 38.1 / 35.1 / 35.1 | 7.3 / 6.7 |
| 20 | 6 | 6 | 6 | 7 (1 thread), 10 (16) | 39.8 / 39.8 / 39.8 / 38.6 | 7.7 / 7.3 |
| 22 | 7 | 7 | 7 | – (1 thread), 8 (16) | – / – / – / – | 8.4 / 8.0 |
| 24 | 8 | 8 | 8 | – (1 thread), 10 (16) | – / – / – / – | 9.6 / 9.3 |

Other costs move the other way as `k` grows: client verification and the
per-publish state update grow roughly linearly in `k` (at µ = 22: verify
11.0 ms at `k = 7` vs 12.0 at `k = 8`, publish of 64 updates 7.8 vs 9.1 ms),
which is why the parallel-latency optimum (larger `k`, a few percent
faster) is not used. The plain label-side openings at Boolean points cost
microseconds at every `k`.

Rerun: `cd aegon && cargo run --release -p aegon_crypto [--features parallel] --example kzhk_k_sweep -- --mu 6..=20`.
