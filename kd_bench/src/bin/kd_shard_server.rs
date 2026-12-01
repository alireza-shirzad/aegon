//! One AKD shard over a local MySQL, served over TCP.

use std::sync::Arc;

use clap::Parser;
use kd_bench::{open_mysql_shard, MySqlArgs};

#[derive(Parser)]
struct Args {
    /// Address to listen on.
    #[arg(long, default_value = "0.0.0.0:7000")]
    listen: String,
    #[command(flatten)]
    mysql: MySqlArgs,
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> std::io::Result<()> {
    let args = Args::parse();
    let shard = open_mysql_shard(&args.mysql).await;
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    eprintln!(
        "kd_shard_server: AKD over MySQL `{}` listening on {}",
        args.mysql.mysql_db, args.listen
    );
    sharded_kd::remote::serve(Arc::new(shard), listener).await
}
