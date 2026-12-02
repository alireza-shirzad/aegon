//! The sharding transform over the toy directory: correctness for several
//! shard counts, and rejection of each kind of tampering.

use sharded_kd::toy::{ToyDirectory, ToyScheme};
use sharded_kd::{
    EcVrfRouter, MerkleVc, ShardedAuditor, ShardedDirectory, ShardedLookupProof, TopCommitment,
    VkdScheme, Wire,
};

type Dir = ShardedDirectory<ToyDirectory, EcVrfRouter, MerkleVc>;

fn label(i: u32) -> Vec<u8> {
    format!("user-{i:05}").into_bytes()
}

fn value(i: u32, v: u32) -> Vec<u8> {
    format!("key-{i}-v{v}").into_bytes()
}

async fn build(n: usize) -> Dir {
    let shards = (0..n).map(|_| ToyDirectory::new()).collect();
    ShardedDirectory::new(shards, EcVrfRouter::insecure_fixed(), MerkleVc)
        .await
        .unwrap()
}

async fn board(dir: &Dir) -> Vec<TopCommitment> {
    let top = dir.top().await;
    let mut out = Vec::new();
    for e in 0..=top.epoch {
        out.push(dir.top_at(e).await.unwrap());
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn end_to_end_for_several_shard_counts() {
    for n in [1usize, 2, 4, 8] {
        let dir = build(n).await;
        let params = dir.params();
        let genesis = dir.top().await;
        let mut auditor = ShardedAuditor::new(
            params.clone(),
            &genesis,
            dir.commitments_at(0).await.unwrap(),
        )
        .unwrap();

        // Epoch 1: register 0..40. Epoch 2: register 40..60. Epoch 3: update 0..10.
        dir.publish((0..40).map(|i| (label(i), value(i, 0))).collect())
            .await
            .unwrap();
        dir.publish((40..60).map(|i| (label(i), value(i, 0))).collect())
            .await
            .unwrap();
        dir.publish((0..10).map(|i| (label(i), value(i, 1))).collect())
            .await
            .unwrap();
        let top = dir.top().await;
        assert_eq!(top.epoch, 3);

        // Lookups return the latest value.
        for i in [0u32, 5, 9, 10, 39, 40, 59] {
            let p = dir.lookup(&label(i)).await.unwrap();
            assert_eq!(p.shard, dir.shard_of(&label(i)));
            let v = params.verify_lookup(&top, &label(i), &p).unwrap();
            assert_eq!(v, value(i, if i < 10 { 1 } else { 0 }), "n={n} i={i}");
            // Wire round trip verifies too.
            let p2 = ShardedLookupProof::from_wire(&p.to_wire()).unwrap();
            params.verify_lookup(&top, &label(i), &p2).unwrap();
        }

        // History: label 20 unchanged since epoch 1; label 5 changed at epoch 3.
        let tops = board(&dir).await;
        let b = |e: u64| tops.get(e as usize).cloned();
        // Labels 0..40 were registered at global epoch 1; history starts at
        // their shard's epoch at that point.
        let cs1 = dir.commitments_at(1).await.unwrap();
        let shard_epoch_of =
            |i: u32| ToyScheme::commitment_epoch(&cs1[dir.shard_of(&label(i)) as usize]);
        let since = shard_epoch_of(20);
        let h = dir.history(&label(20), &since).await.unwrap();
        params
            .verify_history(&top, b, &label(20), &since, &h)
            .unwrap();
        // A proof for a later start epoch does not answer the query for `since`.
        let current = ToyScheme::commitment_epoch(&h.at.last().unwrap().commitment);
        let narrower = dir.history(&label(20), &current).await.unwrap();
        assert!(
            params
                .verify_history(&top, b, &label(20), &since, &narrower)
                .is_err(),
            "substituted history query accepted"
        );
        let since = shard_epoch_of(5);
        let h = dir.history(&label(5), &since).await.unwrap();
        assert!(
            params
                .verify_history(&top, b, &label(5), &since, &h)
                .is_err(),
            "changed value passed history"
        );

        // The auditor follows every epoch.
        for e in 0..top.epoch {
            let proof = dir.audit(e).await.unwrap();
            let proof =
                sharded_kd::ShardedAuditProof::<ToyScheme>::from_wire(&proof.to_wire()).unwrap();
            auditor
                .verify_next(&tops[e as usize + 1], &proof)
                .await
                .unwrap();
        }
        assert_eq!(auditor.epoch(), 3);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn shards_without_updates_do_not_advance() {
    let dir = build(8).await;
    // One label touches exactly one shard.
    dir.publish(vec![(label(1), value(1, 0))]).await.unwrap();
    let cs = dir.commitments_at(1).await.unwrap();
    let j = dir.shard_of(&label(1)) as usize;
    for (k, c) in cs.iter().enumerate() {
        assert_eq!(ToyScheme::commitment_epoch(c), (k == j) as u64);
    }
    // The audit carries exactly one inner proof.
    assert_eq!(dir.audit(0).await.unwrap().inner.len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn duplicate_labels_rejected() {
    let dir = build(2).await;
    assert!(dir
        .publish(vec![(label(1), value(1, 0)), (label(1), value(1, 1))])
        .await
        .is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn tampered_lookups_rejected() {
    let dir = build(4).await;
    let params = dir.params();
    dir.publish((0..40).map(|i| (label(i), value(i, 0))).collect())
        .await
        .unwrap();
    let old_top = dir.top().await;
    dir.publish((40..80).map(|i| (label(i), value(i, 0))).collect())
        .await
        .unwrap();
    let top = dir.top().await;

    let a = label(3);
    let p = dir.lookup(&a).await.unwrap();
    params.verify_lookup(&top, &a, &p).unwrap();

    // A label from a different shard, with A's proof.
    let other = (0..80)
        .map(label)
        .find(|l| dir.shard_of(l) != p.shard)
        .unwrap();
    assert!(
        params.verify_lookup(&top, &other, &p).is_err(),
        "proof reused for another label"
    );

    // Claiming a different shard.
    let mut q = ShardedLookupProof::from_wire(&p.to_wire()).unwrap();
    q.shard = (q.shard + 1) % 4;
    assert!(
        params.verify_lookup(&top, &a, &q).is_err(),
        "wrong shard accepted"
    );

    // Another label's routing proof.
    let mut q = ShardedLookupProof::from_wire(&p.to_wire()).unwrap();
    let b_label = (0..80)
        .map(label)
        .find(|l| *l != a && dir.shard_of(l) == p.shard)
        .unwrap();
    q.route = dir.lookup(&b_label).await.unwrap().route;
    assert!(
        params.verify_lookup(&top, &a, &q).is_err(),
        "foreign routing proof accepted"
    );

    // Another shard's commitment and opening (the VC binds the position).
    let mut q = ShardedLookupProof::from_wire(&p.to_wire()).unwrap();
    q.at = dir.lookup(&other).await.unwrap().at;
    assert!(
        params.verify_lookup(&top, &a, &q).is_err(),
        "other shard's leaf accepted"
    );

    // A proof against an old epoch, checked against the current top.
    let mut q = ShardedLookupProof::from_wire(&p.to_wire()).unwrap();
    q.at.global_epoch = old_top.epoch;
    assert!(
        params.verify_lookup(&top, &a, &q).is_err(),
        "epoch mismatch accepted"
    );
    assert!(
        params.verify_lookup(&old_top, &a, &p).is_err(),
        "current proof accepted for old top"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn tampered_audits_rejected() {
    let dir = build(4).await;
    let params = dir.params();
    let genesis = dir.top().await;
    let start = dir.commitments_at(0).await.unwrap();
    dir.publish((0..40).map(|i| (label(i), value(i, 0))).collect())
        .await
        .unwrap();
    dir.publish((40..80).map(|i| (label(i), value(i, 0))).collect())
        .await
        .unwrap();
    let tops = board(&dir).await;
    let p1 = dir.audit(0).await.unwrap();
    let p2 = dir.audit(1).await.unwrap();
    let fresh = || ShardedAuditor::new(params.clone(), &genesis, start.clone()).unwrap();
    let copy = |p: &sharded_kd::ShardedAuditProof<ToyScheme>| {
        sharded_kd::ShardedAuditProof::<ToyScheme>::from_wire(&p.to_wire()).unwrap()
    };

    // Skipping an epoch.
    assert!(
        fresh().verify_next(&tops[2], &p2).await.is_err(),
        "skipped epoch accepted"
    );

    // Shard commitments that do not match the top commitment.
    let mut q = copy(&p1);
    q.commitments.swap(0, 1);
    assert!(
        fresh().verify_next(&tops[1], &q).await.is_err(),
        "swapped shard commitments accepted"
    );

    // A missing inner proof.
    let mut q = copy(&p1);
    q.inner.pop();
    assert!(
        fresh().verify_next(&tops[1], &q).await.is_err(),
        "missing inner proof accepted"
    );

    // Inner proof of epoch 2 replayed for epoch 1.
    let mut q = copy(&p1);
    q.inner = copy(&p2).inner;
    assert!(
        fresh().verify_next(&tops[1], &q).await.is_err(),
        "replayed inner proof accepted"
    );

    // A rejected epoch leaves the auditor where it was.
    let mut a = fresh();
    let mut q = copy(&p1);
    q.inner.pop();
    assert!(a.verify_next(&tops[1], &q).await.is_err());
    assert_eq!(a.epoch(), 0);
    a.verify_next(&tops[1], &p1).await.unwrap();
    a.verify_next(&tops[2], &p2).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn empty_epochs_keep_the_root_and_change_the_digest() {
    let dir = build(4).await;
    let params = dir.params();
    let genesis = dir.top().await;
    let mut auditor = ShardedAuditor::new(
        params.clone(),
        &genesis,
        dir.commitments_at(0).await.unwrap(),
    )
    .unwrap();

    let t1 = dir
        .publish((0..20).map(|i| (label(i), value(i, 0))).collect())
        .await
        .unwrap();
    let p1 = dir.lookup(&label(3)).await.unwrap();
    let t2 = dir.publish(vec![]).await.unwrap(); // empty epoch
    let t3 = dir.publish(vec![]).await.unwrap(); // and another
    assert_eq!((t2.epoch, t3.epoch), (2, 3));
    assert!(
        t1.digest != t2.digest && t2.digest != t3.digest,
        "digest must bind the epoch"
    );

    // Same shard commitments, same vector commitment underneath.
    let p3 = dir.lookup(&label(3)).await.unwrap();
    assert_eq!(p1.at.vc_root, p3.at.vc_root);
    assert_eq!(
        params.verify_lookup(&t3, &label(3), &p3).unwrap(),
        value(3, 0)
    );

    // The epoch-1 proof, unchanged, is rejected at epoch 3: it names epoch 1.
    assert!(params.verify_lookup(&t3, &label(3), &p1).is_err());
    // Relabelled as epoch 3 it verifies, correctly: nothing changed, so the
    // shard state it proves is the current one.
    let mut q = sharded_kd::ShardedLookupProof::from_wire(&p1.to_wire()).unwrap();
    q.at.global_epoch = 3;
    params.verify_lookup(&t3, &label(3), &q).unwrap();
    // Relabelled as an epoch whose root differs (genesis: empty shards), it fails.
    q.at.global_epoch = 0;
    assert!(params.verify_lookup(&genesis, &label(3), &q).is_err());

    // The auditor accepts empty epochs (no inner proofs, shards unchanged).
    for e in 0..3 {
        let proof = dir.audit(e).await.unwrap();
        if e > 0 {
            assert!(proof.inner.is_empty());
        }
        auditor
            .verify_next(&dir.top_at(e + 1).await.unwrap(), &proof)
            .await
            .unwrap();
    }
    // An audit proof for epoch 2 cannot be passed off as epoch 3.
    let mut a = ShardedAuditor::new(
        params.clone(),
        &genesis,
        dir.commitments_at(0).await.unwrap(),
    )
    .unwrap();
    a.verify_next(&t1, &dir.audit(0).await.unwrap())
        .await
        .unwrap();
    let mut p = dir.audit(1).await.unwrap();
    p.epoch = 2;
    assert!(a.verify_next(&t3, &p).await.is_err());
}
