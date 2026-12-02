//! One shard, served over TCP: AKD over a local MySQL (`--dict akd`), or an
//! in-memory IronDict dictionary (`--dict irondict`).

use std::sync::Arc;

use clap::{ArgAction, Parser, ValueEnum};
use iron_key::vkd::IronVkd;
use kd_bench::{open_mysql_shard, MySqlArgs};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Dict {
    Akd,
    Irondict,
}

#[derive(Parser)]
struct Args {
    /// Address to listen on.
    #[arg(long, default_value = "0.0.0.0:7000")]
    listen: String,
    #[arg(long, value_enum, default_value = "akd")]
    dict: Dict,
    /// AKD: the MySQL to use.
    #[command(flatten)]
    mysql: MySqlArgs,
    /// IronDict: log2 of this shard's slots.
    #[arg(long, default_value_t = 23)]
    log_capacity: usize,
    /// IronDict: SRS seed. Every shard and the client must use the same one.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// IronDict: hiding value commitments and openings.
    #[arg(long, default_value_t = true, action = ArgAction::Set)]
    zk: bool,
    /// IronDict: epochs whose randomized polynomial is kept for self-audits.
    #[arg(long, default_value_t = 2)]
    retain: usize,
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> std::io::Result<()> {
    let args = Args::parse();
    let listener = tokio::net::TcpListener::bind(&args.listen).await?;
    match args.dict {
        Dict::Akd => {
            let shard = open_mysql_shard(&args.mysql).await;
            eprintln!(
                "kd_shard_server: AKD over MySQL `{}` listening on {}",
                args.mysql.mysql_db, args.listen
            );
            sharded_kd::remote::serve(Arc::new(shard), listener).await
        }
        Dict::Irondict => {
            let pp = IronVkd::insecure_params(args.log_capacity, args.zk, args.seed)
                .expect("IronDict setup");
            let shard = IronVkd::new(pp, args.retain).expect("IronDict directory");
            eprintln!(
                "kd_shard_server: IronDict 2^{} slots (zk={}, retain={}) listening on {}",
                args.log_capacity, args.zk, args.retain, args.listen
            );
            sharded_kd::remote::serve(Arc::new(shard), listener).await
        }
    }
}
