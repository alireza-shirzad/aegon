//! Benchmark harness for AKD, unsharded and sharded.
//!
//! - `kd_shard_server`: one AKD shard (an `akd::Directory` over a local MySQL)
//!   served with `sharded_kd::remote::serve`.
//! - `kd_bench`: the workload driver. `--mode unsharded` runs one AKD
//!   in-process over MySQL (the original baseline); `--mode sharded` drives a
//!   `sharded_kd::ShardedDirectory` over remote shards. Both write the JSON
//!   schema of the original AKD benchmark, plus real verification timings.

pub mod history_mysql;
/// The load-control service (`proto/load.proto`): load clients run their
/// share of the throughput sweep for the main client.
#[allow(missing_docs, clippy::all)]
pub mod load {
    tonic::include_proto!("kd_bench.load");
}
pub mod history_rocksdb;
pub mod iron_snapshots_mysql;
pub mod mysql;
pub mod records;

use std::time::Duration;

use akd::ecvrf::{HardCodedAkdVRF, VRFKeyStorage};
use akd::storage::manager::StorageManager;
use akd::vkd::AkdVkd;
use akd::WhatsAppV1Configuration;

pub use history_mysql::MySqlHistoryStore;
pub use history_rocksdb::RocksDbHistoryStore;
pub use iron_snapshots_mysql::MySqlSnapshotStore;
pub use mysql::AsyncMySqlDatabase;

/// An AKD shard over MySQL with AKD's fixed test VRF key.
pub type MySqlAkdShard = AkdVkd<WhatsAppV1Configuration, AsyncMySqlDatabase, HardCodedAkdVRF>;

/// MySQL connection settings.
#[derive(clap::Args, Clone, Debug)]
pub struct MySqlArgs {
    #[arg(long, default_value = "127.0.0.1")]
    pub mysql_host: String,
    #[arg(long, default_value_t = 3306)]
    pub mysql_port: u16,
    #[arg(long, default_value = "akd")]
    pub mysql_db: String,
    #[arg(long, default_value = "root")]
    pub mysql_user: String,
    #[arg(long, default_value = "example")]
    pub mysql_password: String,
    /// AKD's multi-row insert depth.
    #[arg(long, default_value_t = 100)]
    pub mysql_insert_depth: usize,
    /// Drop the AKD tables before starting.
    #[arg(long)]
    pub reset: bool,
    /// Most MySQL connections an AKD shard opens (mysql_async's default).
    #[arg(long, default_value_t = 100)]
    pub mysql_pool_max: usize,
    /// How long AKD's in-process cache keeps an item, in seconds.
    #[arg(long, default_value_t = 600)]
    pub akd_cache_lifetime_secs: u64,
    /// AKD's in-process cache size limit, in MiB (default: none).
    #[arg(long)]
    pub akd_cache_limit_mib: Option<usize>,
}

/// Opens an AKD shard over MySQL with the original benchmark's cache settings.
pub async fn open_mysql_shard(m: &MySqlArgs) -> MySqlAkdShard {
    {
        // The backend creates tables, not the database.
        use mysql_async::prelude::Queryable;
        let opts = mysql_async::OptsBuilder::default()
            .ip_or_hostname(m.mysql_host.clone())
            .tcp_port(m.mysql_port)
            .user(Some(m.mysql_user.clone()))
            .pass(Some(m.mysql_password.clone()));
        let mut conn = mysql_async::Conn::new(opts)
            .await
            .expect("connect to MySQL");
        conn.query_drop(format!("CREATE DATABASE IF NOT EXISTS `{}`", m.mysql_db))
            .await
            .expect("CREATE DATABASE");
        conn.disconnect().await.ok();
    }
    let db = AsyncMySqlDatabase::new(
        m.mysql_host.clone(),
        m.mysql_db.clone(),
        Some(m.mysql_user.clone()),
        Some(m.mysql_password.clone()),
        Some(m.mysql_port),
        m.mysql_insert_depth,
        m.mysql_pool_max,
    )
    .await
    .expect("AsyncMySqlDatabase::new");
    if m.reset {
        eprintln!("--reset: dropping AKD tables in `{}`", m.mysql_db);
        db.delete_data().await.expect("delete_data");
    }
    let storage = StorageManager::new(
        db,
        Some(Duration::from_secs(m.akd_cache_lifetime_secs)),
        m.akd_cache_limit_mib.map(|mib| mib << 20),
        Some(Duration::from_secs(15)),
    );
    AkdVkd::new(storage, HardCodedAkdVRF {})
        .await
        .expect("open AKD directory")
}

/// Public key of AKD's fixed test VRF (what every shard uses).
pub async fn akd_vrf_public_key() -> Vec<u8> {
    HardCodedAkdVRF {}
        .get_vrf_public_key()
        .await
        .expect("VRF key")
        .as_bytes()
        .to_vec()
}

/// Bytes the MySQL database `m.mysql_db` occupies (data and indexes), from
/// `information_schema` after refreshing each table's statistics. `None`
/// if MySQL cannot be queried. Call between measured phases only.
pub async fn mysql_db_bytes(m: &MySqlArgs) -> Option<u64> {
    use mysql_async::prelude::Queryable;
    let opts = mysql_async::OptsBuilder::default()
        .ip_or_hostname(m.mysql_host.clone())
        .tcp_port(m.mysql_port)
        .user(Some(m.mysql_user.clone()))
        .pass(Some(m.mysql_password.clone()));
    let mut conn = mysql_async::Conn::new(opts).await.ok()?;
    // InnoDB updates page counts in the background and information_schema
    // caches them (a day by default): refresh every table (ANALYZE samples
    // a few pages) and read uncached, as `MySqlHistoryStore` does.
    let tables: Vec<String> = conn
        .exec(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = ?",
            (m.mysql_db.clone(),),
        )
        .await
        .ok()?;
    for t in &tables {
        conn.query_drop(format!("ANALYZE TABLE `{}`.`{t}`", m.mysql_db))
            .await
            .ok()?;
    }
    conn.query_drop("SET SESSION information_schema_stats_expiry = 0")
        .await
        .ok()?;
    let bytes: Option<u64> = conn
        .exec_first(
            "SELECT CAST(COALESCE(SUM(data_length + index_length), 0) AS UNSIGNED) \
             FROM information_schema.tables WHERE table_schema = ?",
            (m.mysql_db.clone(),),
        )
        .await
        .ok()
        .flatten();
    conn.disconnect().await.ok();
    bytes
}

/// The MySQL server's cumulative InnoDB buffer-pool counters: page reads
/// asked for (`mysql.bp_read_requests`), those that went to disk
/// (`mysql.bp_disk_reads`), and bytes read from disk
/// (`mysql.data_read_bytes`). Server-wide (one MySQL per shard machine).
/// One `SHOW GLOBAL STATUS`; call between measured phases only.
pub async fn mysql_innodb_counters(m: &MySqlArgs) -> Option<Vec<(String, u64)>> {
    use mysql_async::prelude::Queryable;
    let opts = mysql_async::OptsBuilder::default()
        .ip_or_hostname(m.mysql_host.clone())
        .tcp_port(m.mysql_port)
        .user(Some(m.mysql_user.clone()))
        .pass(Some(m.mysql_password.clone()));
    let mut conn = mysql_async::Conn::new(opts).await.ok()?;
    let rows: Vec<(String, String)> = conn
        .query(
            "SHOW GLOBAL STATUS WHERE Variable_name IN \
             ('Innodb_buffer_pool_read_requests', 'Innodb_buffer_pool_reads', 'Innodb_data_read')",
        )
        .await
        .ok()?;
    conn.disconnect().await.ok();
    Some(
        rows.into_iter()
            .filter_map(|(name, v)| {
                let key = match name.as_str() {
                    "Innodb_buffer_pool_read_requests" => "mysql.bp_read_requests",
                    "Innodb_buffer_pool_reads" => "mysql.bp_disk_reads",
                    "Innodb_data_read" => "mysql.data_read_bytes",
                    _ => return None,
                };
                Some((key.to_string(), v.parse().ok()?))
            })
            .collect(),
    )
}

/// A directory served with extra statistics: the size of its MySQL
/// database and the MySQL server's buffer-pool counters (AKD shards, and
/// Aegon shards keeping history in MySQL). Everything else is the inner
/// directory's.
pub struct WithMySqlStats<D> {
    pub inner: D,
    pub mysql: MySqlArgs,
}

#[async_trait::async_trait]
impl<D: vkd::VkdServer> vkd::VkdServer for WithMySqlStats<D> {
    type Scheme = D::Scheme;

    fn public_params(&self) -> <D::Scheme as vkd::VkdScheme>::PublicParams {
        self.inner.public_params()
    }
    async fn publish(
        &self,
        updates: Vec<(vkd::Label, vkd::Value)>,
    ) -> vkd::Result<<D::Scheme as vkd::VkdScheme>::Commitment> {
        self.inner.publish(updates).await
    }
    async fn commitment(&self) -> vkd::Result<<D::Scheme as vkd::VkdScheme>::Commitment> {
        self.inner.commitment().await
    }
    async fn lookup(
        &self,
        label: &[u8],
    ) -> vkd::Result<<D::Scheme as vkd::VkdScheme>::LookupProof> {
        self.inner.lookup(label).await
    }
    async fn history(
        &self,
        label: &[u8],
        params: &<D::Scheme as vkd::VkdScheme>::HistoryParams,
    ) -> vkd::Result<<D::Scheme as vkd::VkdScheme>::HistoryProof> {
        self.inner.history(label, params).await
    }
    async fn audit(
        &self,
        prev_epoch: u64,
    ) -> vkd::Result<<D::Scheme as vkd::VkdScheme>::AuditProof> {
        self.inner.audit(prev_epoch).await
    }
    fn last_server_ns(&self) -> Option<u64> {
        self.inner.last_server_ns()
    }
    fn last_server_breakdown(&self) -> Vec<(String, u64)> {
        self.inner.last_server_breakdown()
    }
    async fn server_stats(&self) -> Vec<(String, u64)> {
        let mut out = self.inner.server_stats().await;
        if let Some(b) = mysql_db_bytes(&self.mysql).await {
            out.push(("mysql_bytes".into(), b));
        }
        if let Some(c) = mysql_innodb_counters(&self.mysql).await {
            out.extend(c);
        }
        out
    }
}

#[async_trait::async_trait]
impl<D: vkd::FastForwardServer> vkd::FastForwardServer for WithMySqlStats<D> {
    async fn fast_forward_prove(
        &self,
        epoch: u64,
    ) -> vkd::Result<<D::Scheme as vkd::FastForwardScheme>::FastForwardProof> {
        self.inner.fast_forward_prove(epoch).await
    }
}

/// Writes `key` (a verifier key) to `path`, compressed, through a temporary
/// file so a reader never sees a partial key.
pub fn write_verifier_key<T: ark_serialize::CanonicalSerialize>(
    path: &std::path::Path,
    key: &T,
) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    let mut bytes = Vec::new();
    key.serialize_compressed(&mut bytes)
        .map_err(|e| std::io::Error::other(format!("serialize verifier key: {e}")))?;
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, path)
}

/// Reads a verifier key written by [`write_verifier_key`], checking that
/// every point is valid.
pub fn read_verifier_key<T: ark_serialize::CanonicalDeserialize>(
    path: &std::path::Path,
) -> std::io::Result<T> {
    let bytes = std::fs::read(path)?;
    T::deserialize_compressed(&bytes[..])
        .map_err(|e| std::io::Error::other(format!("verifier key {}: {e}", path.display())))
}
