# Security

## This is research code

Aegon is a research prototype accompanying an academic paper. It has **not**
been audited, and it is **not** suitable for production key transparency.
Concretely, before anyone relies on it:

* **The trusted setup is not ceremonial.** `Aegon::setup`,
  `AegonVkd::insecure_setup` and `aegon_masking_server --insecure-test-srs`
  use `gen_srs_for_testing`, which samples the KZH-k trapdoors from a fixed
  test RNG. Anyone can recompute the trapdoors and forge openings. A real
  deployment needs a multi-party setup ceremony whose output it loads
  (`aegon::srs::read_srs_from_file`); no ceremony is implemented here.
* **The cryptographic implementation is unreviewed.** The KZH-k commitment
  scheme, the Sigma-protocol blinding-equality proof, the Fiat-Shamir
  derivations, and the IVC step circuit have had no external review.
* **Nothing here is constant-time.** No side-channel hardening has been
  attempted anywhere in the codebase.
* **Test VRF keys are public.** Slots are placed by a VRF, and labels are
  routed to shards by another. `VrfProver::insecure_fixed` and
  `EcVrfRouter::insecure_fixed` use published seeds, and `kd_shard_server`
  falls back to the test slot key (with a warning) when neither
  `AEGON_VRF_SEED` nor `AEGON_VRF_KEY_PATH` is set. Under a public key
  anyone can compute where a label lands and probe the dictionary for
  guessed labels.
* **There is no transport security.** The masking service, the
  masking-control service a dictionary hosts, and `sharded_kd`'s shard
  protocol all run plaintext, with no peer authentication or authorization:
  a server trusts whatever reaches it. In particular, anyone who can reach a
  dictionary's masking-control port can attach a masking server, and a
  masking server knows the masks of the openings it supplies. The benchmark
  topology relies entirely on VPC firewall rules (see `scripts/README.md`).
* **The audit transcript is fixed for the life of a chain.** The audit path's
  Fiat-Shamir derivations are Poseidon or SHA-256, chosen on the config
  (`AegonConfig::with_audit_fs`; the generic default is SHA-256, and
  `AegonVkd` always uses Poseidon). Servers and auditors must agree, and the
  choice is baked into every epoch the server publishes, so it cannot be
  changed on a live chain -- a mismatch rejects every epoch. Poseidon is the
  transcript a fast-forward (IVC) auditor can recompute affordably in circuit,
  so a deployment that might ever want that has to start on it. Lookup and
  consistency proofs are unaffected either way.

## Reporting a vulnerability

Open a GitHub issue. Because this is not deployed software, there is no
embargo process and no security-release channel.

If you believe you have found a flaw in the *protocol* rather than the
implementation, that is a paper correction and we would very much like to
hear about it — please include which claim in the paper you believe fails.

## Upstream

The ECVRF implementation (`aegon_crypto::ecvrf`) is taken from
[facebook/akd](https://github.com/facebook/akd). Vulnerabilities in it that
also affect upstream should be reported to Meta through their process, not
here.
