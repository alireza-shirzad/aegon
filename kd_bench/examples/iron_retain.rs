//! What it costs an IronDict shard to keep one more epoch's randomized
//! polynomial, which it needs to serve a client that last checked at that
//! epoch. The benchmark shards keep 2 in memory (`kd_shard_server
//! --retain`); serving clients away for any number of epochs means keeping
//! every one, in memory or in a database.
//!
//! ```bash
//! cargo run --release -p kd_bench --example iron_retain -- 25 0.9 8 10000 memory
//! cargo run --release -p kd_bench --example iron_retain -- 25 0.9 8 10000 mysql \
//!     --mysql-port 3307 --mysql-db iron_retain
//! ```
//! (arguments: log2 of the slots, occupancy of the label capacity of a
//! quarter of the slots, epochs, labels changed per epoch, and where to
//! keep every epoch: `memory`, or `mysql` with `kd_bench`'s `--mysql-*`
//! options, as `kd_shard_server --iron-store-all` does). Fills the shard to
//! the occupancy keeping 1 epoch, then keeps every epoch and publishes
//! key-change epochs, reading the resident memory and the database's size
//! after each. A kept epoch is a copy of the sparse randomized polynomial
//! (one entry per occupied slot): its size depends on the occupancy, not on
//! how many labels the epoch changes.

use std::sync::Arc;
use std::time::Instant;

use clap::Parser;
use iron_key::vkd::IronVkd;
use kd_bench::records::rss_kb;
use kd_bench::{mysql_db_bytes, MySqlArgs, MySqlSnapshotStore};
use sharded_kd::VkdServer;

/// Labels registered per preload epoch: few, large epochs, since every
/// registration epoch pays a zerocheck over the whole table.
const PRELOAD_BATCH: u64 = 1 << 22;

#[derive(Parser)]
struct Args {
    #[arg(default_value_t = 25)]
    log: usize,
    #[arg(default_value_t = 0.9)]
    occupancy: f64,
    #[arg(default_value_t = 8)]
    epochs: u32,
    #[arg(default_value_t = 10_000)]
    changed: u64,
    /// `memory` or `mysql`.
    #[arg(default_value = "memory")]
    keep: String,
    #[command(flatten)]
    mysql: MySqlArgs,
}

fn label_of(idx: u64) -> Vec<u8> {
    format!("user-{idx:020}").into_bytes()
}

fn value_of(idx: u64, version: u32) -> Vec<u8> {
    format!("val-{idx}-v{version}").into_bytes()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[tokio::main]
async fn main() {
    let a = Args::parse();
    let mysql = match a.keep.as_str() {
        "memory" => false,
        "mysql" => true,
        other => panic!("keep: memory | mysql, not {other}"),
    };

    let t = Instant::now();
    let pp = IronVkd::insecure_params(a.log, true, 0).expect("IronDict setup");
    let mut shard = IronVkd::new(pp, 1).expect("IronDict directory");
    println!("setup 2^{}: {:.0} s", a.log, t.elapsed().as_secs_f64());

    // Occupancy of the label capacity, a quarter of the slots, as in
    // `kd_bench`'s levels.
    let labels = ((1u64 << (a.log - 2)) as f64 * a.occupancy) as u64;
    let t = Instant::now();
    let mut next = 0;
    while next < labels {
        let end = (next + PRELOAD_BATCH).min(labels);
        let batch = (next..end).map(|i| (label_of(i), value_of(i, 0))).collect();
        shard.publish(batch).await.expect("preload");
        next = end;
    }
    println!(
        "preload {labels} labels ({:.0}%): {:.0} s",
        a.occupancy * 100.0,
        t.elapsed().as_secs_f64()
    );

    // From here on, keep every epoch.
    if mysql {
        let store = MySqlSnapshotStore::create(&a.mysql).expect("snapshot store");
        shard = shard
            .with_snapshot_store(Arc::new(store))
            .expect("store the current epoch");
    } else {
        shard.set_retain(a.epochs as usize + 1);
    }
    let disk = || async { mysql_db_bytes(&a.mysql).await.unwrap_or(0) as f64 / 1e9 };
    let rss = || rss_kb() as f64 / 1e6;
    let (mut prev_rss, mut prev_disk) = (rss(), if mysql { disk().await } else { 0.0 });
    let (base_rss, base_disk) = (prev_rss, prev_disk);
    println!("epoch 0: resident {prev_rss:.2} GB, database {prev_disk:.3} GB");
    let ids: Vec<u64> = (0..a.changed).map(|i| i * labels / a.changed).collect();
    let (mut d_rss, mut d_disk, mut publish_ms) = (Vec::new(), Vec::new(), Vec::new());
    for e in 1..=a.epochs {
        let batch = ids.iter().map(|&i| (label_of(i), value_of(i, e))).collect();
        let t = Instant::now();
        shard.publish(batch).await.expect("key changes");
        publish_ms.push(t.elapsed().as_secs_f64() * 1e3);
        let (r, d) = (rss(), if mysql { disk().await } else { 0.0 });
        println!(
            "epoch {e}: resident {r:.2} GB (+{:.3}), database {d:.3} GB (+{:.3}), publish {:.0} ms",
            r - prev_rss,
            d - prev_disk,
            publish_ms.last().unwrap()
        );
        d_rss.push(r - prev_rss);
        d_disk.push(d - prev_disk);
        (prev_rss, prev_disk) = (r, d);
    }
    let n = a.epochs as f64;
    println!(
        "per kept epoch ({}): resident median {:.3} GB, mean {:.3} GB; \
         database median {:.3} GB, mean {:.3} GB = {:.1} B per label; publish median {:.0} ms",
        a.keep,
        median(d_rss),
        (prev_rss - base_rss) / n,
        median(d_disk),
        (prev_disk - base_disk) / n,
        (prev_disk - base_disk) / n * 1e9 / labels as f64,
        median(publish_ms),
    );
}
