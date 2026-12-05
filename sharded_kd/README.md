# sharded_kd

Generic sharding for key directories: give it any key directory, any VRF and
any vector commitment, and it runs `η = 2^ν` instances of the directory behind
one commitment.

```text
shard of a label   j = top ν bits of VRF(label)              (ShardRouter)
shard commitment   C_j = the directory's own commitment, carrying its epoch
leaf               leaf_j = "sharded_kd.leaf.v1" ‖ j ‖ C_j
posted per epoch   (g, SHA256("sharded_kd.top.v1" ‖ g ‖ VC(leaf_0..leaf_{η-1})))
lookup proof       VRF proof + C_j + VC root + VC opening of leaf_j + the shard's own proof
audit of g → g+1   all C_j at g+1 + each shard's own audit proof
```

Every shard advances one epoch per global epoch, including shards that
receive no updates (they publish an empty batch), so shard epoch and global
epoch move in lockstep.

**Soundness** reduces to the inner directory's: VRF uniqueness pins each label
to one shard, position binding of the VC pins each shard's commitment, and
each shard is verified with its own verifiers. **Privacy** leaks, per epoch,
at most which shards received updates (not which labels): every shard
publishes every epoch, but an AKD or IronDict shard's commitment shows an
empty epoch, and an Aegon shard's index commitment shows whether labels were
registered (its value commitment is re-randomised every epoch).

## Pieces

The directory interface is the [`vkd`](https://github.com/alireza-shirzad/vkd)
crate (`VkdServer`, `VkdScheme`, `Wire`). Each directory implements it in its
own crate; this crate knows none of them.

| Module | What |
| :--- | :--- |
| `router` | `ShardRouter`; `EcVrfRouter` (ECVRF over edwards25519) |
| `vc` | `VectorCommitment`; `MerkleVc` (SHA-256) |
| `sharded` | `ShardedDirectory`, `ShardedParams` (client verifiers), `ShardedAuditor` |
| `remote` | `serve` any `VkdServer` over gRPC (`proto/shard.proto`, optional TLS); `RemoteShard` client |
| `coordinator` | `serve` a `ShardedDirectory` over `RemoteShard`s over gRPC (`proto/coordinator.proto`); `RemoteCoordinator` client for clients and auditors |
| `toy` | a naive directory for testing the transform |

Directories that implement `vkd`:

| Directory | Where |
| :--- | :--- |
| AKD (WhatsApp) | `akd::vkd::AkdVkd` (feature `vkd` of `akd`, `vkd` branch of the akd fork: v0.13.0 plus the feature) |
| Aegon, one dictionary | `aegon::vkd::AegonVkd` (feature `vkd` of `aegon`) |
| IronDict | `iron_key::vkd::IronVkd` (feature `vkd` of `iron-key`, `vkd` branch of irondict) |

`vkd`, akd and irondict are expected next to this repository (`../vkd`,
`../akd`, `../irondict`).

## Example

```rust
let shards = (0..4).map(|_| ToyDirectory::new()).collect();
let dir = ShardedDirectory::new(shards, EcVrfRouter::insecure_fixed(), MerkleVc).await?;
let top = dir.publish(vec![(b"alice".to_vec(), b"key-1".to_vec())]).await?;
let proof = dir.lookup(b"alice").await?;
assert_eq!(dir.params().verify_lookup(&top, b"alice", &proof)?, b"key-1");
```

## Tests

```bash
cargo test -p sharded_kd --features akd                              # toy, remote, AKD
cargo test -p sharded_kd --features aegon --release --test aegon_sharded
cargo test -p sharded_kd --features irondict --release --test irondict_sharded
```
