//! Label-to-shard routing.

use aegon_crypto::ecvrf::{Output, Proof, VRFExpandedPrivateKey, VRFPrivateKey, VRFPublicKey};

use crate::{Result, VkdError, Wire};

/// Decides which shard a label lives in, with a proof a client can check.
///
/// For the sharded directory to be sound the mapping must be *unique*: for a
/// given public key and label, only one shard can verify. A VRF gives that,
/// and also hides which labels share a shard (pseudorandomness).
pub trait ShardRouter: Send + Sync + 'static {
    /// Verification key.
    type PublicKey: Clone + Send + Sync;
    /// Proof that a label routes to a shard.
    type Proof: Clone + Send + Sync + Wire;

    /// The verification key.
    fn public_key(&self) -> Self::PublicKey;

    /// The shard of `label` among `2^log_n_shards`, and its proof.
    fn route(&self, label: &[u8], log_n_shards: u32) -> (u32, Self::Proof);

    /// Checks that `label` routes to `shard`.
    fn verify(
        pk: &Self::PublicKey,
        label: &[u8],
        log_n_shards: u32,
        shard: u32,
        proof: &Self::Proof,
    ) -> bool;
}

/// Top `log_n` bits of the first 4 bytes of a VRF/hash output.
fn shard_from_output(out: &[u8], log_n_shards: u32) -> u32 {
    if log_n_shards == 0 {
        return 0;
    }
    u32::from_be_bytes([out[0], out[1], out[2], out[3]]) >> (32 - log_n_shards)
}

/// Domain separator so routing outputs differ from any other use of the key.
const ROUTE_DST: &[u8] = b"sharded_kd.route.v1:";

fn route_input(label: &[u8]) -> Vec<u8> {
    [ROUTE_DST, label].concat()
}

/// ECVRF (edwards25519, the construction AKD and Aegon use) routing.
pub struct EcVrfRouter {
    esk: VRFExpandedPrivateKey,
    pk: VRFPublicKey,
}

impl EcVrfRouter {
    /// Builds a router from a 32-byte secret key.
    pub fn from_secret(sk: &[u8; 32]) -> Result<Self> {
        let sk =
            VRFPrivateKey::try_from(&sk[..]).map_err(|e| VkdError::Invalid(format!("{e:?}")))?;
        Ok(Self {
            esk: VRFExpandedPrivateKey::from(&sk),
            pk: VRFPublicKey::from(&sk),
        })
    }

    /// A fixed key for benchmarks and tests. Not for production.
    pub fn insecure_fixed() -> Self {
        Self::from_secret(&[7u8; 32]).expect("valid key")
    }
}

/// An 80-byte ECVRF proof.
#[derive(Clone)]
pub struct EcVrfProof(pub [u8; 80]);

impl Wire for EcVrfProof {
    fn to_wire(&self) -> Vec<u8> {
        self.0.to_vec()
    }
    fn from_wire(bytes: &[u8]) -> Result<Self> {
        Ok(EcVrfProof(bytes.try_into().map_err(|_| {
            VkdError::Decode("ECVRF proof must be 80 bytes".into())
        })?))
    }
}

impl ShardRouter for EcVrfRouter {
    type PublicKey = [u8; 32];
    type Proof = EcVrfProof;

    fn public_key(&self) -> [u8; 32] {
        self.pk.to_bytes()
    }

    fn route(&self, label: &[u8], log_n_shards: u32) -> (u32, EcVrfProof) {
        let proof = self.esk.prove(&self.pk, &route_input(label));
        let out = Output::from(&proof).to_bytes();
        (
            shard_from_output(&out, log_n_shards),
            EcVrfProof(proof.to_bytes()),
        )
    }

    fn verify(
        pk: &[u8; 32],
        label: &[u8],
        log_n_shards: u32,
        shard: u32,
        proof: &EcVrfProof,
    ) -> bool {
        let (Ok(pk), Ok(p)) = (
            VRFPublicKey::try_from(&pk[..]),
            Proof::try_from(&proof.0[..]),
        ) else {
            return false;
        };
        pk.verify(&p, &route_input(label)).is_ok()
            && shard_from_output(&Output::from(&p).to_bytes(), log_n_shards) == shard
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ecvrf_route_verifies_and_spreads() {
        let r = EcVrfRouter::insecure_fixed();
        let pk = r.public_key();
        let mut counts = [0u32; 8];
        for i in 0..256u32 {
            let label = format!("user-{i}").into_bytes();
            let (s, p) = r.route(&label, 3);
            assert!(EcVrfRouter::verify(&pk, &label, 3, s, &p));
            assert!(
                !EcVrfRouter::verify(&pk, &label, 3, (s + 1) % 8, &p),
                "wrong shard accepted"
            );
            assert!(
                !EcVrfRouter::verify(&pk, b"someone-else", 3, s, &p),
                "wrong label accepted"
            );
            counts[s as usize] += 1;
        }
        assert!(counts.iter().all(|&c| c > 15), "skewed routing: {counts:?}");
        // One shard: always 0.
        assert_eq!(r.route(b"x", 0).0, 0);
    }
}
