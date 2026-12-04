//! Per-call transport overhead: lookups to a toy shard over localhost gRPC
//! at several concurrencies, and one large publish.
//!
//! `cargo run --release -p sharded_kd --example rpc_overhead`
use sharded_kd::remote::{serve, RemoteShard};
use sharded_kd::toy::{ToyDirectory, ToyScheme};
use sharded_kd::VkdServer;
use std::sync::Arc;
use std::time::Instant;

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let dir = Arc::new(ToyDirectory::new());
    tokio::spawn(serve(dir.clone(), listener, None));
    let shard = Arc::new(
        RemoteShard::<ToyScheme>::connect(addr, (), 256)
            .await
            .unwrap(),
    );
    shard
        .publish(
            (0..1000u32)
                .map(|i| (i.to_be_bytes().to_vec(), vec![1u8; 32]))
                .collect(),
        )
        .await
        .unwrap();
    for c in [1usize, 16, 128] {
        let n = 20_000 / c.max(1) * c;
        let t = Instant::now();
        let tasks: Vec<_> = (0..c)
            .map(|w| {
                let s = shard.clone();
                tokio::spawn(async move {
                    let mut lat = Vec::new();
                    for i in 0..n / c {
                        let t = Instant::now();
                        s.lookup(&(((w * 7 + i) % 1000) as u32).to_be_bytes())
                            .await
                            .unwrap();
                        lat.push(t.elapsed().as_micros() as u64);
                    }
                    lat
                })
            })
            .collect();
        let mut lat: Vec<u64> = Vec::new();
        for t in tasks {
            lat.extend(t.await.unwrap());
        }
        lat.sort();
        println!(
            "c={c}: {:.0} calls/s, p50 {} us, p99 {} us",
            n as f64 / t.elapsed().as_secs_f64(),
            lat[lat.len() / 2],
            lat[lat.len() * 99 / 100]
        );
    }
    // One large publish (like a preload batch): 100k updates of 64 B.
    let big: Vec<_> = (0..100_000u32)
        .map(|i| ((i + 10_000).to_be_bytes().to_vec(), vec![2u8; 64]))
        .collect();
    let t = Instant::now();
    shard.publish(big).await.unwrap();
    println!("publish 100k updates: {:?}", t.elapsed());
}
