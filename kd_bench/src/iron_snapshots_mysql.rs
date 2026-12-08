//! Every past epoch's IronDict randomized polynomial, in the shard's MySQL
//! database, so an IronDict shard can prove history from any epoch rather
//! than only the last few it keeps in memory (`kd_shard_server --retain`).
//!
//! One table, `iron_rand (epoch, chunk, data)`: an epoch's encoded
//! polynomial (`iron_key::SnapshotStore`), split into chunks under MySQL's
//! `max_allowed_packet`, written several at once. Queries run on the
//! store's own small runtime, so it works from any thread.

use std::future::Future;

use iron_key::{IronError, IronResult, SnapshotStore};
use mysql_async::prelude::Queryable;
use mysql_async::{Pool, PoolConstraints, PoolOpts};

use crate::MySqlArgs;

const TABLE: &str = "iron_rand";
/// Bytes per row (MySQL's `max_allowed_packet` is 64 MB).
const CHUNK_BYTES: usize = 8 << 20;
/// Connections, so this many rows are written at once.
const CONNECTIONS: usize = 8;

pub struct MySqlSnapshotStore {
    /// `Some` until dropped (a runtime cannot be dropped inside another).
    rt: Option<tokio::runtime::Runtime>,
    pool: Pool,
}

fn db_err(e: impl std::fmt::Display) -> IronError {
    IronError::Store(format!("MySQL: {e}"))
}

impl MySqlSnapshotStore {
    /// An empty store in database `m.mysql_db` (created if missing; the
    /// table is dropped and recreated).
    pub fn create(m: &MySqlArgs) -> IronResult<Self> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("iron-rand-db")
            .enable_all()
            .build()
            .map_err(db_err)?;
        let server = mysql_async::OptsBuilder::default()
            .ip_or_hostname(m.mysql_host.clone())
            .tcp_port(m.mysql_port)
            .user(Some(m.mysql_user.clone()))
            .pass(Some(m.mysql_password.clone()));
        let db = m.mysql_db.clone();
        // The pool connects lazily, so the database may not exist yet.
        let constraints = PoolConstraints::new(1, CONNECTIONS).expect("1 <= CONNECTIONS");
        let pool = Pool::new(
            server
                .clone()
                .db_name(Some(db.clone()))
                .pool_opts(PoolOpts::default().with_constraints(constraints)),
        );
        let store = Self { rt: Some(rt), pool };
        store.run(|pool| async move {
            let mut conn = mysql_async::Conn::new(server).await?;
            conn.query_drop(format!("CREATE DATABASE IF NOT EXISTS `{db}`"))
                .await?;
            conn.disconnect().await?;
            let mut conn = pool.get_conn().await?;
            conn.query_drop(format!("DROP TABLE IF EXISTS {TABLE}"))
                .await?;
            conn.query_drop(format!(
                "CREATE TABLE {TABLE} (epoch BIGINT UNSIGNED NOT NULL, \
                 chunk INT UNSIGNED NOT NULL, data LONGBLOB NOT NULL, \
                 PRIMARY KEY (epoch, chunk)) ENGINE=InnoDB ROW_FORMAT=DYNAMIC"
            ))
            .await
        })?;
        Ok(store)
    }

    /// Runs `f` on the store's runtime and waits for it.
    fn run<T, F>(&self, f: impl FnOnce(Pool) -> F) -> IronResult<T>
    where
        T: Send + 'static,
        F: Future<Output = Result<T, mysql_async::Error>> + Send + 'static,
    {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let fut = f(self.pool.clone());
        self.rt.as_ref().expect("live").spawn(async move {
            let _ = tx.send(fut.await);
        });
        rx.recv()
            .map_err(|_| db_err("query task failed"))?
            .map_err(db_err)
    }
}

impl Drop for MySqlSnapshotStore {
    fn drop(&mut self) {
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
    }
}

impl SnapshotStore for MySqlSnapshotStore {
    fn put(&self, epoch: u64, bytes: Vec<u8>) -> IronResult<()> {
        let chunks: Vec<Vec<u8>> = bytes.chunks(CHUNK_BYTES).map(<[u8]>::to_vec).collect();
        self.run(|pool| async move {
            let writes = chunks.into_iter().enumerate().map(|(i, data)| {
                let pool = pool.clone();
                async move {
                    let mut conn = pool.get_conn().await?;
                    conn.exec_drop(
                        format!(
                            "INSERT INTO {TABLE} (epoch, chunk, data) VALUES (?, ?, ?) AS new \
                             ON DUPLICATE KEY UPDATE data = new.data"
                        ),
                        (epoch, i as u32, data),
                    )
                    .await
                }
            });
            futures_util::future::try_join_all(writes).await?;
            Ok(())
        })
    }

    fn get_at_or_before(&self, epoch: u64) -> IronResult<Option<(u64, Vec<u8>)>> {
        self.run(|pool| async move {
            let mut conn = pool.get_conn().await?;
            let stored: Option<Option<u64>> = conn
                .exec_first(
                    format!("SELECT MAX(epoch) FROM {TABLE} WHERE epoch <= ?"),
                    (epoch,),
                )
                .await?;
            let Some(Some(stored)) = stored else {
                return Ok(None);
            };
            let chunks: Vec<Vec<u8>> = conn
                .exec(
                    format!("SELECT data FROM {TABLE} WHERE epoch = ? ORDER BY chunk"),
                    (stored,),
                )
                .await?;
            Ok(Some((stored, chunks.concat())))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs a MySQL: set `KD_TEST_MYSQL_PORT` (e.g. 3307) to run.
    #[test]
    fn mysql_snapshot_store() {
        let Some(port) = std::env::var("KD_TEST_MYSQL_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
        else {
            eprintln!("skipped: KD_TEST_MYSQL_PORT not set");
            return;
        };
        let m = MySqlArgs {
            mysql_host: "127.0.0.1".into(),
            mysql_port: port,
            mysql_db: "kd_iron_rand_test".into(),
            mysql_user: "root".into(),
            mysql_password: "example".into(),
            mysql_insert_depth: 100,
            reset: false,
            mysql_pool_max: 100,
            akd_cache_lifetime_secs: 600,
            akd_cache_limit_mib: None,
        };
        let s = MySqlSnapshotStore::create(&m).unwrap();
        assert_eq!(s.get_at_or_before(5).unwrap(), None);
        // Several chunks.
        let big: Vec<u8> = (0..20_000_000u32).map(|i| (i % 251) as u8).collect();
        s.put(2, big.clone()).unwrap();
        s.put(4, b"four".to_vec()).unwrap();
        assert_eq!(s.get_at_or_before(1).unwrap(), None);
        assert_eq!(s.get_at_or_before(3).unwrap(), Some((2, big)));
        assert_eq!(s.get_at_or_before(9).unwrap(), Some((4, b"four".to_vec())));
    }
}
