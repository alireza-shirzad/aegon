//! Toy shards served over gRPC on localhost, driven through RemoteShard.

use std::sync::Arc;

use sharded_kd::remote::{client_tls, serve, server_tls, RemoteShard};
use sharded_kd::toy::{ToyDirectory, ToyScheme};
use sharded_kd::{EcVrfRouter, MerkleVc, ShardedAuditor, ShardedDirectory, VkdServer};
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
        tokio::spawn(serve(Arc::new(ToyDirectory::new()), listener, None));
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
        let (dir, params, top) = (Arc::clone(&dir), params.clone(), top);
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

/// A shard served over TLS: a client trusting its certificate gets
/// answers; a plaintext client and one trusting another CA do not.
#[tokio::test(flavor = "multi_thread")]
async fn remote_shard_over_tls() {
    let dir = std::env::temp_dir().join(format!("sharded-kd-tls-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write_cert = |name: &str| {
        let c = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
        let (cert, key) = (
            dir.join(format!("{name}.pem")),
            dir.join(format!("{name}.key")),
        );
        std::fs::write(&cert, c.cert.pem()).unwrap();
        std::fs::write(&key, c.key_pair.serialize_pem()).unwrap();
        (cert, key)
    };
    let (cert, key) = write_cert("shard");
    let (other, _) = write_cert("other");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let tls = server_tls(&cert, &key).unwrap();
    tokio::spawn(serve(Arc::new(ToyDirectory::new()), listener, Some(tls)));
    let addr = format!("localhost:{port}");

    let shard = RemoteShard::<ToyScheme>::connect_with(
        &addr,
        (),
        2,
        Some(client_tls(&cert, None).unwrap()),
    )
    .await
    .unwrap();
    shard
        .publish(vec![(label(1), b"v".to_vec())])
        .await
        .unwrap();
    shard.lookup(&label(1)).await.unwrap();

    assert!(RemoteShard::<ToyScheme>::connect(&addr, (), 1)
        .await
        .is_err());
    assert!(RemoteShard::<ToyScheme>::connect_with(
        &addr,
        (),
        1,
        Some(client_tls(&other, None).unwrap())
    )
    .await
    .is_err());
    let _ = std::fs::remove_dir_all(dir);
}
