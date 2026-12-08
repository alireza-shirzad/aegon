//! Aegon history records in the shard's MySQL database, the same database
//! an AKD shard keeps its tree in.
//!
//! One table, `aegon_history (label, record)`. A publish writes its records
//! with multi-row upserts of a few MB each, several at once; it reads the
//! records it extends with batched `IN` queries. The store runs its queries
//! on its own small runtime, so it works from any thread: rayon workers,
//! blocking tasks or async tasks.

use std::collections::HashMap;
use std::future::Future;

use aegon::{AegonError, HistoryStore};
use mysql_async::prelude::Queryable;
use mysql_async::{Params, Pool, PoolConstraints, PoolOpts, Value};

use crate::MySqlArgs;

const TABLE: &str = "aegon_history";
/// Bytes of record data per upsert (MySQL's `max_allowed_packet` is 64 MB).
const PUT_BYTES: usize = 8 << 20;
/// Labels per read.
const GET_LABELS: usize = 1000;
/// Connections, so this many statements run at once.
const CONNECTIONS: usize = 8;

pub struct MySqlHistoryStore {
    /// `Some` until dropped (a runtime cannot be dropped inside another).
    rt: Option<tokio::runtime::Runtime>,
    pool: Pool,
    db: String,
}

fn db_err(e: impl std::fmt::Display) -> AegonError {
    AegonError::Config(format!("history store (MySQL): {e}"))
}

impl MySqlHistoryStore {
    /// An empty store in database `m.mysql_db` (created if missing; the
    /// table is dropped and recreated).
    pub fn create(m: &MySqlArgs) -> Result<Self, AegonError> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("history-db")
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
        let store = Self {
            rt: Some(rt),
            pool,
            db: db.clone(),
        };
        store.run(|pool| async move {
            let mut conn = mysql_async::Conn::new(server).await?;
            conn.query_drop(format!("CREATE DATABASE IF NOT EXISTS `{db}`"))
                .await?;
            conn.disconnect().await?;
            let mut conn = pool.get_conn().await?;
            conn.query_drop(format!("DROP TABLE IF EXISTS {TABLE}"))
                .await?;
            conn.query_drop(format!(
                "CREATE TABLE {TABLE} (label VARBINARY(1024) NOT NULL PRIMARY KEY, \
                 record LONGBLOB NOT NULL) ENGINE=InnoDB ROW_FORMAT=DYNAMIC"
            ))
            .await
        })?;
        Ok(store)
    }

    /// Runs `f` on the store's runtime and waits for it.
    fn run<T, F>(&self, f: impl FnOnce(Pool) -> F) -> Result<T, AegonError>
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

impl Drop for MySqlHistoryStore {
    fn drop(&mut self) {
        if let Some(rt) = self.rt.take() {
            rt.shutdown_background();
        }
    }
}

impl HistoryStore for MySqlHistoryStore {
    fn get(&self, label: &[u8]) -> Result<Option<Vec<u8>>, AegonError> {
        let label = label.to_vec();
        self.run(|pool| async move {
            let mut conn = pool.get_conn().await?;
            conn.exec_first(
                format!("SELECT record FROM {TABLE} WHERE label = ?"),
                (label,),
            )
            .await
        })
    }

    fn get_many(&self, labels: &[&[u8]]) -> Result<Vec<Option<Vec<u8>>>, AegonError> {
        if labels.is_empty() {
            return Ok(Vec::new());
        }
        let chunks: Vec<Vec<Value>> = labels
            .chunks(GET_LABELS)
            .map(|c| c.iter().map(|l| Value::Bytes(l.to_vec())).collect())
            .collect();
        let mut found: HashMap<Vec<u8>, Vec<u8>> = self.run(|pool| async move {
            let reads = chunks.into_iter().map(|chunk| {
                let pool = pool.clone();
                async move {
                    let marks = vec!["?"; chunk.len()].join(",");
                    let mut conn = pool.get_conn().await?;
                    conn.exec::<(Vec<u8>, Vec<u8>), _, _>(
                        format!("SELECT label, record FROM {TABLE} WHERE label IN ({marks})"),
                        Params::Positional(chunk),
                    )
                    .await
                }
            });
            let rows = futures_util::future::try_join_all(reads).await?;
            Ok(rows.into_iter().flatten().collect())
        })?;
        Ok(labels.iter().map(|l| found.remove(*l)).collect())
    }

    fn put(&self, records: Vec<(Vec<u8>, Vec<u8>)>) -> Result<(), AegonError> {
        if records.is_empty() {
            return Ok(());
        }
        // Statements of about PUT_BYTES each.
        let mut chunks: Vec<Vec<Value>> = vec![Vec::new()];
        let mut bytes = 0;
        for (label, record) in records {
            if bytes > 0 && bytes + record.len() > PUT_BYTES {
                chunks.push(Vec::new());
                bytes = 0;
            }
            bytes += label.len() + record.len();
            let chunk = chunks.last_mut().expect("non-empty");
            chunk.push(Value::Bytes(label));
            chunk.push(Value::Bytes(record));
        }
        self.run(|pool| async move {
            let writes = chunks.into_iter().map(|chunk| {
                let pool = pool.clone();
                async move {
                    let rows = vec!["(?,?)"; chunk.len() / 2].join(",");
                    let mut conn = pool.get_conn().await?;
                    conn.exec_drop(
                        format!(
                            "INSERT INTO {TABLE} (label, record) VALUES {rows} AS new \
                             ON DUPLICATE KEY UPDATE record = new.record"
                        ),
                        Params::Positional(chunk),
                    )
                    .await
                }
            });
            futures_util::future::try_join_all(writes).await?;
            Ok(())
        })
    }

    fn clear(&self) -> Result<(), AegonError> {
        self.run(|pool| async move {
            let mut conn = pool.get_conn().await?;
            conn.query_drop(format!("TRUNCATE TABLE {TABLE}")).await
        })
    }

    /// The table's data and index pages (records included), from
    /// `information_schema` after `ANALYZE TABLE`. 0 if MySQL cannot be
    /// queried.
    fn size_bytes(&self) -> u64 {
        let db = self.db.clone();
        self.run(|pool| async move {
            let mut conn = pool.get_conn().await?;
            // InnoDB updates the page counts in the background; ANALYZE
            // (a few sampled pages) makes them current.
            conn.query_drop(format!("ANALYZE TABLE {TABLE}")).await?;
            conn.query_drop("SET SESSION information_schema_stats_expiry = 0")
                .await?;
            let bytes: Option<u64> = conn
                .exec_first(
                    "SELECT CAST(data_length + index_length AS UNSIGNED) \
                     FROM information_schema.tables WHERE table_schema = ? AND table_name = ?",
                    (db, TABLE),
                )
                .await?;
            Ok(bytes.unwrap_or(0))
        })
        .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs a MySQL: set `KD_TEST_MYSQL_PORT` (e.g. 3307) to run.
    #[test]
    fn mysql_store() {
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
            mysql_db: "kd_history_test".into(),
            mysql_user: "root".into(),
            mysql_password: "example".into(),
            mysql_insert_depth: 100,
            reset: false,
            mysql_pool_max: 100,
            akd_cache_lifetime_secs: 600,
            akd_cache_limit_mib: None,
        };
        let s = MySqlHistoryStore::create(&m).unwrap();
        assert_eq!(s.get(b"a").unwrap(), None);
        // Enough data for several upserts.
        let big: Vec<(Vec<u8>, Vec<u8>)> = (0..2000u32)
            .map(|i| (i.to_be_bytes().to_vec(), vec![i as u8; 20_000]))
            .collect();
        s.put(big).unwrap();
        s.put(vec![(b"a".to_vec(), b"one".to_vec())]).unwrap();
        s.put(vec![(b"a".to_vec(), b"two".to_vec())]).unwrap();
        assert_eq!(s.get(b"a").unwrap().as_deref(), Some(&b"two"[..]));
        let labels: Vec<Vec<u8>> = (0..2500u32).map(|i| i.to_be_bytes().to_vec()).collect();
        let refs: Vec<&[u8]> = labels.iter().map(|l| l.as_slice()).collect();
        let got = s.get_many(&refs).unwrap();
        for (i, g) in got.iter().enumerate() {
            if i < 2000 {
                assert_eq!(g.as_deref(), Some(&vec![i as u8; 20_000][..]));
            } else {
                assert!(g.is_none());
            }
        }
        assert!(s.size_bytes() > 2000 * 20_000);
        s.clear().unwrap();
        assert_eq!(s.get(b"a").unwrap(), None);
    }
}
