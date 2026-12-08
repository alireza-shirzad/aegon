<p align="center">
  <img src="icon.png" alt="Aegon" width="160">
</p>

<h1 align="center">Aegon</h1>

<p align="center">
  <em>Self-auditable key transparency</em>
</p>

Polynomial-commitment-backed key transparency. **Aegon** is a verifiable
dictionary built on KZH-k polynomial commitments. Every epoch is auditable in
constant time, and a client that was offline fast-forwards to the current
epoch with a single recursive (IVC) proof.

The repository has these crates:

- `aegon`: one Aegon dictionary on one machine — publish, lookups,
  value histories, per-epoch audits, fast-forward (IVC), and masking
  servers on demand.
- `aegon_crypto`: the polynomial commitment scheme and supporting primitives.
- `sharded_kd`: generic sharding over any dictionary implementing the
  [`vkd`](https://github.com/alireza-shirzad/vkd) interface. Sharded Aegon is
  `sharded_kd` over Aegon dictionaries; Aegon has no sharding of its own.
- `kd_bench`: the benchmark harness for sharded AKD, IronDict and Aegon.

It started as a fork of [facebook/akd](https://github.com/facebook/akd), but
none of AKD's directory, Merkle-tree backend, or API remains — only its ECVRF
implementation (see `NOTICE`).

---

## What it does

- **Publish.** A batch of `(label, value)` pairs becomes one epoch. Each
  label gets a slot by open addressing over a VRF that only the server can
  evaluate; the label and value
  polynomials are updated and committed, and a randomized chain polynomial
  absorbs the change under a Fiat-Shamir scalar.
- **Lookup.** PCS openings along the label's probe walk and at its slot,
  with a VRF proof for each probed position. The value-side opening is
  zero-knowledge in private mode.
- **History.** A label's last value changes (5 kept by default), from
  openings stored when each was published; labels are immutable, so the
  label side proves its one change, the registration.
- **Audit.** Per epoch: two group equations on the published commitments
  (plus a Schnorr proof in private mode).
- **Fast-forward.** One Nova proof that folds every transition from
  genesis, about 10 KB compressed: a client checks it instead of auditing
  every epoch it missed.
- **Masking servers on demand.** Private-mode openings each need a masking
  package. Masking servers pre-build them; they attach to and detach from
  dictionaries at runtime, any server can serve any number of dictionaries
  built from the same SRS, and a dictionary with none builds packages
  itself.

**Sharded Aegon** is `sharded_kd` over Aegon dictionaries: a VRF routes each
label to a shard, the shards' commitments are combined in a vector
commitment. Each shard runs its own chain (its own Fiat-Shamir challenges
and IVC), and a client fast-forwards only its own label's shard.

---

## Prerequisites

One system tool is needed before `cargo build` will work; Cargo does not
pull it in.

| Dependency | Why | Install |
| :--- | :--- | :--- |
| `protoc` | `aegon`'s build script compiles the masking service's `.proto` | `apt install protobuf-compiler` / `brew install protobuf` |

`sharded_kd` and `kd_bench` also expect the
[`vkd`](https://github.com/alireza-shirzad/vkd), AKD (`vkd` branch of
[alireza-shirzad/akd](https://github.com/alireza-shirzad/akd)) and IronDict
(`vkd` branch of [alireza-shirzad/irondict](https://github.com/alireza-shirzad/irondict))
repositories checked out next to this one.

The Rust toolchain is pinned in `rust-toolchain.toml` and installs itself on
first `cargo` invocation. `Cargo.lock` is committed deliberately — this
repository's published results are timing measurements, and a floating
dependency graph moves them.

---

## Using Aegon

Add the crates to your project:

```toml
[dependencies]
aegon        = { git = "https://github.com/alireza-shirzad/aegon" }
aegon_crypto = { git = "https://github.com/alireza-shirzad/aegon" }
ark-bn254    = "0.5"
ark-std      = "0.5"
rand_chacha  = "0.3"

# Also copy the [patch.crates-io] block from this repository's Cargo.toml
# into your workspace root. Cargo only reads it there, and without it the
# arkworks crates resolve to incompatible versions.
```

Then run the walkthrough, [one dictionary on one machine](aegon/examples/README.md):
three epochs in private mode with lookups, a value history, per-epoch
audits and a fast-forward (IVC) proof.

---

## Going further

- [`docs/deployment.md`](docs/deployment.md): sharded Aegon across machines —
  shard servers, masking servers on demand, fast-forward — and the cluster
  script.
- [`docs/development.md`](docs/development.md): building, testing, and known
  test limitations.
- [`docs/reproducing-the-paper.md`](docs/reproducing-the-paper.md): the
  paper's four runs (Aegon large; Aegon, AKD and IronDict medium), and
  where each of its numbers comes from. `./reproduce.sh` runs them all and
  prints the paper's numbers.
- [`SECURITY.md`](SECURITY.md): what this software does not protect against.
  Read it before deploying anything.

---

## Citing

This is the reference implementation for:

> Hossein Hafezi, Alireza Shirzad, Benedikt Bünz, Kevin Lewi, Dillon George,
> and Joseph Bonneau. *Aegon: Self-Auditable Key Transparency.* Cryptology
> ePrint Archive, Paper 2026/1681, 2026. <https://eprint.iacr.org/2026/1681>

```bibtex
@misc{cryptoeprint:2026/1681,
      author = {Hossein Hafezi and Alireza Shirzad and Benedikt Bünz and Kevin Lewi and Dillon George and Joseph Bonneau},
      title = {Aegon: Self-Auditable Key Transparency},
      howpublished = {Cryptology {ePrint} Archive, Paper 2026/1681},
      year = {2026},
      url = {https://eprint.iacr.org/2026/1681}
}
```

---

## License

MIT. See `LICENSE`.

`NOTICE` records what this repository derives from. The ECVRF implementation
in `aegon_crypto::ecvrf` comes from [facebook/akd](https://github.com/facebook/akd)
(Meta Platforms, MIT OR Apache-2.0; this repository exercises the MIT option and
preserves Meta's copyright notice). Parts of the multilinear arithmetic, PCS
traits, and transcript in `aegon_crypto` derive from
[EspressoSystems/hyperplonk](https://github.com/EspressoSystems/hyperplonk),
also MIT. Source files carry the header of whichever copyright applies.

Security caveats — unaudited cryptography, a non-ceremonial trusted setup,
and unauthenticated transports — are in `SECURITY.md`. Read it before
deploying anything.
