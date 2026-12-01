//! Toy shards served over TCP on localhost, driven through RemoteShard.

use std::sync::Arc;

use sharded_kd::remote::{serve, RemoteShard};
use sharded_kd::toy::{ToyDirectory, ToyScheme};
use sharded_kd::{EcVrfRouter, KeyDirectory, MerkleVc, ShardedAuditor, ShardedDirectory};
use tokio::net::TcpListener;

fn label(i: u32) -> Vec<u8> {
    format!("user-{i:05}").into_bytes()
}

#[tokio::test(flavor = "multi_thread")]
async fn remote_shards_end_to_end() {
    let n = 4;
    let mut shards = Vec::new();
    for _ in 0..n {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(serve(Arc::new(ToyDirectory::new()), listener));
        shards.push(
            RemoteShard::<ToyScheme>::connect(addr, (), 8)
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

    dir.publish((0..50).map(|i| (label(i), b"v0".to_vec())).collect())
        .await
        .unwrap();
    dir.publish((0..10).map(|i| (label(i), b"v1".to_vec())).collect())
        .await
        .unwrap();
    let top = dir.top().await;

    // Concurrent lookups over the connection pools.
    let dir = Arc::new(dir);
    let mut tasks = Vec::new();
    for i in 0..50u32 {
        let (dir, params, top) = (Arc::clone(&dir), params.clone(), top.clone());
        tasks.push(tokio::spawn(async move {
            let p = dir.lookup(&label(i)).await.unwrap();
            let v = params.verify_lookup(&top, &label(i), &p).unwrap();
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

    // Server time is reported per shard.
    let j = dir.shard_of(&label(3)) as usize;
    dir.lookup(&label(3)).await.unwrap();
    assert!(dir.shard(j).last_server_ns().unwrap() > 0);

    for e in 0..top.epoch {
        let proof = dir.audit(e).await.unwrap();
        auditor
            .verify_next(&dir.top_at(e + 1).await.unwrap(), &proof)
            .await
            .unwrap();
    }

    // Errors on the server come back as errors, not hangs.
    assert!(dir.history(&label(1), &999).await.is_err());
}
