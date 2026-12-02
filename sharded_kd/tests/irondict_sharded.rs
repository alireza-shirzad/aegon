//! Generic sharding over IronDict dictionaries (small capacity), in process
//! and over TCP.
#![cfg(feature = "irondict")]

use std::sync::Arc;

use sharded_kd::adapters::irondict::{IronScheme, IronShard};
use sharded_kd::remote::{serve, RemoteShard};
use sharded_kd::{
    EcVrfRouter, KdScheme, KeyDirectory, MerkleVc, ShardedAuditProof, ShardedAuditor,
    ShardedDirectory, Wire,
};

const LOG_CAPACITY: usize = 8;

fn label(i: u32) -> Vec<u8> {
    format!("user-{i:05}").into_bytes()
}

fn value(i: u32, v: u32) -> Vec<u8> {
    format!("key-{i}-v{v}").into_bytes()
}

/// Registers labels, updates some, and checks lookups, history (unchanged
/// passes, changed fails) and every epoch's audit.
async fn exercise<D: KeyDirectory<Scheme = IronScheme>>(shards: Vec<D>) {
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

    dir.publish((0..40).map(|i| (label(i), value(i, 0))).collect())
        .await
        .unwrap();
    dir.publish((40..48).map(|i| (label(i), value(i, 0))).collect())
        .await
        .unwrap();
    // Key updates only.
    dir.publish((0..2).map(|i| (label(i), value(i, 1))).collect())
        .await
        .unwrap();
    let top = dir.top().await;

    for i in [0u32, 1, 2, 7, 39, 40, 47] {
        let p = dir.lookup(&label(i)).await.unwrap();
        let v = params.verify_lookup(&top, &label(i), &p).unwrap();
        assert_eq!(v, value(i, u32::from(i < 2)), "i={i}");
    }
    let p = dir.lookup(&label(3)).await.unwrap();
    assert!(
        params.verify_lookup(&top, &label(4), &p).is_err(),
        "proof reused for another label"
    );

    // History: label 5 unchanged since registration, label 0 changed.
    let mut tops = Vec::new();
    for e in 0..=top.epoch {
        tops.push(dir.top_at(e).await.unwrap());
    }
    let board = |e: u64| tops.get(e as usize).cloned();
    let cs1 = dir.commitments_at(1).await.unwrap();
    let since = |i: u32| IronScheme::commitment_epoch(&cs1[dir.shard_of(&label(i)) as usize]);
    let h = dir.history(&label(5), &since(5)).await.unwrap();
    params
        .verify_history(&top, board, &label(5), &since(5), &h)
        .unwrap();
    // The honest server refuses to prove an unchanged value for label 0.
    assert!(dir.history(&label(0), &since(0)).await.is_err());

    for e in 0..top.epoch {
        let proof = dir.audit(e).await.unwrap();
        let proof = ShardedAuditProof::<IronScheme>::from_wire(&proof.to_wire()).unwrap();
        auditor
            .verify_next(&tops[e as usize + 1], &proof)
            .await
            .unwrap();
    }
    assert_eq!(auditor.epoch(), top.epoch);
}

#[tokio::test(flavor = "multi_thread")]
async fn sharded_irondict_in_process() {
    for (n, zk) in [(1usize, false), (2, true), (4, true)] {
        let pp = IronShard::insecure_params(LOG_CAPACITY, zk, 42).unwrap();
        let shards = (0..n)
            .map(|_| IronShard::new(Arc::clone(&pp), 8).unwrap())
            .collect();
        exercise(shards).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn sharded_irondict_remote() {
    let pp = IronShard::insecure_params(LOG_CAPACITY, true, 7).unwrap();
    let mut shards = Vec::new();
    for _ in 0..2 {
        let shard = Arc::new(IronShard::new(Arc::clone(&pp), 8).unwrap());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(serve(shard, listener));
        shards.push(
            RemoteShard::<IronScheme>::connect(&addr.to_string(), pp.verifier_key(), 4)
                .await
                .unwrap(),
        );
    }
    exercise(shards).await;
}
