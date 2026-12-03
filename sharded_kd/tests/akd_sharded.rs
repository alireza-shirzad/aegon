//! Sharded AKD end to end, with in-memory AKD shards.
#![cfg(feature = "akd")]

use akd::vkd::{AkdHistoryParams, AkdVkd};
use akd::HistoryParams;
use akd::WhatsAppV1Configuration;
use sharded_kd::{
    EcVrfRouter, MerkleVc, ShardedAuditProof, ShardedAuditor, ShardedDirectory, Wire,
};

type AkdScheme = akd::vkd::AkdScheme<WhatsAppV1Configuration>;

fn label(i: u32) -> Vec<u8> {
    format!("user-{i:020}").into_bytes()
}

fn value(i: u32, v: u32) -> Vec<u8> {
    format!("val-{i}-v{v}").into_bytes()
}

#[tokio::test(flavor = "multi_thread")]
async fn sharded_akd_end_to_end() {
    for n in [1usize, 2, 4] {
        let mut shards = Vec::new();
        for _ in 0..n {
            shards.push(
                AkdVkd::<WhatsAppV1Configuration, _, _>::in_memory()
                    .await
                    .unwrap(),
            );
        }
        let dir = ShardedDirectory::new(shards, EcVrfRouter::insecure_fixed(), MerkleVc)
            .await
            .unwrap();
        let params = dir.params();
        let genesis = dir.top().await;
        let mut auditor = ShardedAuditor::new(
            params.clone(),
            &genesis,
            dir.commitments_at(0).await.unwrap(),
        )
        .unwrap();

        dir.publish((0..64).map(|i| (label(i), value(i, 0))).collect())
            .await
            .unwrap();
        dir.publish((64..96).map(|i| (label(i), value(i, 0))).collect())
            .await
            .unwrap();
        dir.publish(vec![]).await.unwrap(); // every shard still advances
        dir.publish((0..8).map(|i| (label(i), value(i, 1))).collect())
            .await
            .unwrap();
        let top = dir.top().await;

        for i in [0u32, 7, 8, 63, 64, 95] {
            let p = dir.lookup(&label(i)).await.unwrap();
            let v = params.verify_lookup(&top, &label(i), &p).unwrap();
            assert_eq!(v, value(i, if i < 8 { 1 } else { 0 }), "n={n} i={i}");
            // Sharding overhead: VRF proof (80) + shard commitment + Merkle path + framing.
            assert!(
                p.overhead_bytes() < 300 + 32 * n.trailing_zeros() as usize,
                "{}",
                p.overhead_bytes()
            );

            let h = dir
                .history(&label(i), &AkdHistoryParams(HistoryParams::Complete))
                .await
                .unwrap();
            let board = |_| None;
            params
                .verify_history(
                    &top,
                    board,
                    &label(i),
                    &AkdHistoryParams(HistoryParams::Complete),
                    &h,
                )
                .unwrap();
            assert_eq!(h.inner.proof.update_proofs.len(), if i < 8 { 2 } else { 1 });
            // A server answering "latest version only" to a request for the
            // complete history must be caught.
            let narrower = dir
                .history(&label(i), &AkdHistoryParams(HistoryParams::MostRecent(1)))
                .await
                .unwrap();
            assert!(params
                .verify_history(
                    &top,
                    board,
                    &label(i),
                    &AkdHistoryParams(HistoryParams::Complete),
                    &narrower
                )
                .is_err());
        }

        // Proof for one label does not verify for another.
        let p = dir.lookup(&label(1)).await.unwrap();
        assert!(params.verify_lookup(&top, &label(2), &p).is_err());

        for e in 0..top.epoch {
            let proof = dir.audit(e).await.unwrap();
            let proof = ShardedAuditProof::<AkdScheme>::from_wire(&proof.to_wire()).unwrap();
            auditor
                .verify_next(&dir.top_at(e + 1).await.unwrap(), &proof)
                .await
                .unwrap();
        }

        // An audit proof from a different epoch is rejected.
        let mut a2 = ShardedAuditor::new(
            params.clone(),
            &genesis,
            dir.commitments_at(0).await.unwrap(),
        )
        .unwrap();
        let mut bad = dir.audit(0).await.unwrap();
        bad.inner = dir.audit(1).await.unwrap().inner;
        assert!(a2
            .verify_next(&dir.top_at(1).await.unwrap(), &bad)
            .await
            .is_err());
    }
}
