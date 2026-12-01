//! Generic sharding over single Aegon dictionaries (small capacity).
#![cfg(feature = "aegon")]

use sharded_kd::adapters::aegon::{AegonScheme, AegonShard};
use sharded_kd::{
    EcVrfRouter, KdScheme, MerkleVc, ShardedAuditProof, ShardedAuditor, ShardedDirectory, Wire,
};

const LOG_CAPACITY: usize = 6;
const KZH_K: usize = 2;

fn label(i: u32) -> Vec<u8> {
    format!("user-{i:05}").into_bytes()
}

fn value(i: u32, v: u32) -> Vec<u8> {
    format!("key-{i}-v{v}").into_bytes()
}

#[tokio::test(flavor = "multi_thread")]
async fn sharded_aegon_end_to_end() {
    for n in [1usize, 2] {
        // Same seed => same SRS => one set of public parameters.
        let shards = (0..n)
            .map(|_| AegonShard::insecure_setup(LOG_CAPACITY, KZH_K, false, 42).unwrap())
            .collect();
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

        dir.publish((0..8).map(|i| (label(i), value(i, 0))).collect())
            .await
            .unwrap();
        dir.publish((8..12).map(|i| (label(i), value(i, 0))).collect())
            .await
            .unwrap();
        dir.publish((0..2).map(|i| (label(i), value(i, 1))).collect())
            .await
            .unwrap();
        let top = dir.top().await;

        for i in [0u32, 1, 2, 7, 8, 11] {
            let p = dir.lookup(&label(i)).await.unwrap();
            let v = params.verify_lookup(&top, &label(i), &p).unwrap();
            assert_eq!(v, value(i, if i < 2 { 1 } else { 0 }), "n={n} i={i}");
        }
        let p = dir.lookup(&label(3)).await.unwrap();
        assert!(
            params.verify_lookup(&top, &label(4), &p).is_err(),
            "proof reused for another label"
        );

        // History (consistency): label 5 unchanged since registration, label 0 changed.
        let mut tops = Vec::new();
        for e in 0..=top.epoch {
            tops.push(dir.top_at(e).await.unwrap());
        }
        let board = |e: u64| tops.get(e as usize).cloned();
        let cs1 = dir.commitments_at(1).await.unwrap();
        let since = |i: u32| {
            AegonScheme::<aegon::Sha256Hash>::commitment_epoch(
                &cs1[dir.shard_of(&label(i)) as usize],
            )
        };
        let h = dir.history(&label(5), &since(5)).await.unwrap();
        params
            .verify_history(&top, board, &label(5), &since(5), &h)
            .unwrap();
        let h = dir.history(&label(0), &since(0)).await.unwrap();
        assert!(
            params
                .verify_history(&top, board, &label(0), &since(0), &h)
                .is_err(),
            "changed value passed"
        );

        for e in 0..top.epoch {
            let proof = dir.audit(e).await.unwrap();
            let proof = ShardedAuditProof::<AegonScheme>::from_wire(&proof.to_wire()).unwrap();
            auditor
                .verify_next(&tops[e as usize + 1], &proof)
                .await
                .unwrap();
        }
        assert_eq!(auditor.epoch(), top.epoch);
    }
}
