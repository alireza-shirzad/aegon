//! Vector commitments over shard leaves.

use sha2::{Digest, Sha256};

use crate::{Result, VkdError, Wire};

/// A position-binding vector commitment.
///
/// Position binding is what the sharded directory needs: nobody can open
/// position `j` to two different leaves.
pub trait VectorCommitment: Clone + std::fmt::Debug + Send + Sync + 'static {
    /// The commitment to a vector.
    type Commitment: Clone + PartialEq + Eq + std::fmt::Debug + Send + Sync + Wire;
    /// Proof that a position holds a leaf.
    type Opening: Clone + Send + Sync + Wire;
    /// Prover-side data kept to produce openings.
    type ProverData: Send + Sync;

    /// Commits to `leaves` (the number of leaves is a power of two).
    fn commit(&self, leaves: &[Vec<u8>]) -> (Self::Commitment, Self::ProverData);
    /// Opens position `i`.
    fn open(&self, data: &Self::ProverData, i: usize) -> Self::Opening;
    /// Checks that position `i` of a vector of length `n` holds `leaf`.
    fn verify(
        &self,
        c: &Self::Commitment,
        n: usize,
        i: usize,
        leaf: &[u8],
        opening: &Self::Opening,
    ) -> bool;
}

/// Binary SHA-256 Merkle tree. Domain-separated leaves and nodes.
#[derive(Clone, Copy, Debug, Default)]
pub struct MerkleVc;

fn leaf_hash(leaf: &[u8]) -> [u8; 32] {
    Sha256::new()
        .chain_update([0u8])
        .chain_update(leaf)
        .finalize()
        .into()
}

fn node_hash(l: &[u8; 32], r: &[u8; 32]) -> [u8; 32] {
    Sha256::new()
        .chain_update([1u8])
        .chain_update(l)
        .chain_update(r)
        .finalize()
        .into()
}

/// Sibling hashes from leaf to root.
#[derive(Clone, Debug)]
pub struct MerklePath(pub Vec<[u8; 32]>);

impl Wire for MerklePath {
    fn to_wire(&self) -> Vec<u8> {
        self.0.concat()
    }
    fn from_wire(bytes: &[u8]) -> Result<Self> {
        if !bytes.len().is_multiple_of(32) {
            return Err(VkdError::Decode(
                "Merkle path length not a multiple of 32".into(),
            ));
        }
        Ok(MerklePath(
            bytes.chunks(32).map(|c| c.try_into().unwrap()).collect(),
        ))
    }
}

impl VectorCommitment for MerkleVc {
    type Commitment = [u8; 32];
    type Opening = MerklePath;
    /// All levels, leaves first.
    type ProverData = Vec<Vec<[u8; 32]>>;

    fn commit(&self, leaves: &[Vec<u8>]) -> ([u8; 32], Self::ProverData) {
        assert!(
            leaves.len().is_power_of_two(),
            "leaf count must be a power of two"
        );
        let mut levels = vec![leaves.iter().map(|l| leaf_hash(l)).collect::<Vec<_>>()];
        while levels.last().unwrap().len() > 1 {
            let next = levels
                .last()
                .unwrap()
                .chunks(2)
                .map(|c| node_hash(&c[0], &c[1]))
                .collect();
            levels.push(next);
        }
        (levels.last().unwrap()[0], levels)
    }

    fn open(&self, levels: &Self::ProverData, mut i: usize) -> MerklePath {
        let mut path = Vec::with_capacity(levels.len() - 1);
        for level in &levels[..levels.len() - 1] {
            path.push(level[i ^ 1]);
            i >>= 1;
        }
        MerklePath(path)
    }

    fn verify(
        &self,
        root: &[u8; 32],
        n: usize,
        mut i: usize,
        leaf: &[u8],
        opening: &MerklePath,
    ) -> bool {
        if !n.is_power_of_two() || i >= n || opening.0.len() != n.trailing_zeros() as usize {
            return false;
        }
        let mut h = leaf_hash(leaf);
        for sib in &opening.0 {
            h = if i & 1 == 0 {
                node_hash(&h, sib)
            } else {
                node_hash(sib, &h)
            };
            i >>= 1;
        }
        &h == root
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merkle_open_verify() {
        for n in [1usize, 2, 4, 16] {
            let leaves: Vec<Vec<u8>> = (0..n).map(|i| vec![i as u8; 5]).collect();
            let (c, data) = MerkleVc.commit(&leaves);
            for i in 0..n {
                let o = MerkleVc.open(&data, i);
                assert!(MerkleVc.verify(&c, n, i, &leaves[i], &o));
                assert!(!MerkleVc.verify(&c, n, i, b"forged", &o));
                if n > 1 {
                    assert!(
                        !MerkleVc.verify(&c, n, (i + 1) % n, &leaves[i], &o),
                        "position not bound"
                    );
                }
                let rt = MerklePath::from_wire(&o.to_wire()).unwrap();
                assert!(MerkleVc.verify(&c, n, i, &leaves[i], &rt));
            }
        }
    }
}
