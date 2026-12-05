//! Toy shards and the coordinator each served over gRPC on localhost; a
//! client and an auditor use the coordinator through RemoteCoordinator.

use std::sync::Arc;

use sharded_kd::coordinator::{self, RemoteCoordinator};
use sharded_kd::remote::{serve, RemoteShard};
use sharded_kd::toy::{ToyDirectory, ToyScheme};
use sharded_kd::{EcVrfRouter, MerkleVc, ShardRouter, ShardedAuditor, ShardedDirectory, Wire};
use tokio::net::TcpListener;

fn label(i: u32) -> Vec<u8> {
    format!("user-{i:05}").into_bytes()
}

#[tokio::test(flavor = "multi_thread")]
async fn remote_coordinator_end_to_end() {
    // Shards.
    let mut shards = Vec::new();
    for _ in 0..4 {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(serve(Arc::new(ToyDirectory::new()), listener, None));
        shards.push(
            RemoteShard::<ToyScheme>::connect_unverified(addr, 8, None)
                .await
                .unwrap(),
        );
    }
    // The coordinator.
    let dir = ShardedDirectory::new(shards, EcVrfRouter::insecure_fixed(), MerkleVc)
        .await
        .unwrap();
    let dir = Arc::new(dir);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    tokio::spawn(coordinator::serve(dir.clone(), listener, None));

    // The client, with parameters from public information.
    let c = Arc::new(
        RemoteCoordinator::<ToyScheme, EcVrfRouter, MerkleVc>::connect(
            addr,
            (),
            EcVrfRouter::insecure_fixed().public_key(),
            MerkleVc,
            16,
            None,
        )
        .await
        .unwrap(),
    );
    assert_eq!(c.n_shards(), 4);
    let params = c.params();
    let genesis = c.top().await.unwrap();
    let mut auditor = ShardedAuditor::new(
        params.clone(),
        &genesis,
        c.commitments_at(0).await.unwrap().unwrap(),
    )
    .unwrap();

    let p = c
        .publish((0..50).map(|i| (label(i), b"v0".to_vec())).collect())
        .await
        .unwrap();
    assert_eq!(p.top.epoch, 1);
    assert_eq!(p.report.shard_ns.len(), 4);
    assert!(p.to_shards_bytes > 0 && p.from_shards_bytes > 0);
    c.publish((0..10).map(|i| (label(i), b"v1".to_vec())).collect())
        .await
        .unwrap();
    let top = c.top().await.unwrap();
    assert_eq!(c.top_at(top.epoch).await.unwrap(), Some(top));
    assert_eq!(c.top_at(top.epoch + 1).await.unwrap(), None);

    // Concurrent lookups; each reply carries its own shard's time.
    let mut tasks = Vec::new();
    for i in 0..50u32 {
        let (c, params) = (Arc::clone(&c), params.clone());
        tasks.push(tokio::spawn(async move {
            let s = c.lookup(&label(i)).await.unwrap();
            assert_eq!(s.proof.shard, c.shard_of(&label(i)).await.unwrap());
            assert!(s.shard_server_ns > 0 && s.coordinator_ns >= s.shard_server_ns);
            let v = params.verify_lookup(&top, &label(i), &s.proof).unwrap();
            assert_eq!(
                v,
                if i < 10 {
                    b"v1".to_vec()
                } else {
                    b"v0".to_vec()
                }
            );
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }

    // History, checked against the board.
    let q = 2u64; // unchanged since its update at epoch 2
    let h = c.history(&label(3), &q).await.unwrap();
    let mut board = Vec::new();
    for e in 0..=top.epoch {
        board.push(c.top_at(e).await.unwrap().unwrap());
    }
    params
        .verify_history(
            &top,
            |e| board.get(e as usize).copied(),
            &label(3),
            &q,
            &h.proof,
        )
        .unwrap();

    // The coordinator forwards the shards' proofs undecoded: the same
    // bytes as encoding the decoded proofs (toy proofs are deterministic).
    for i in 0..20 {
        let (raw, _) = dir.lookup_wire(&label(i)).await.unwrap();
        assert_eq!(raw, dir.lookup(&label(i)).await.unwrap().to_wire());
    }
    let (raw, _) = dir.history_wire(&label(3), &q).await.unwrap();
    assert_eq!(raw, dir.history(&label(3), &q).await.unwrap().to_wire());

    // Audits.
    for e in 0..top.epoch {
        let a = c.audit(e).await.unwrap();
        assert_eq!(a.shard_server_ns.len(), 4);
        auditor
            .verify_next(&board[e as usize + 1], &a.proof)
            .await
            .unwrap();
    }

    // Stats: the coordinator's and every shard's.
    let s = c.stats().await.unwrap();
    assert_eq!(s.shards.len(), 4);

    // Errors come back as errors.
    assert!(c.audit(top.epoch).await.is_err());
}
