//! Aegon history records in an embedded RocksDB on the shard's disk.
//!
//! Records (10–21 KB each) go to blob files, so the LSM tree holds only
//! small references and compaction does not rewrite the records. A
//! publish's records go in one write batch; the records a publish extends
//! are read with `multi_get`, a thread per 512. The write-ahead log is written but not
//! synced per batch, as MySQL's `innodb_flush_log_at_trx_commit=2` in the
//! benchmark.

use std::path::{Path, PathBuf};
use std::sync::RwLock;

use aegon::{AegonError, HistoryStore};
use rocksdb::{Options, WriteBatch, DB};

pub struct RocksDbHistoryStore {
    path: PathBuf,
    /// `None` only inside `clear`, between closing and reopening.
    db: RwLock<Option<DB>>,
}

fn db_err(e: impl std::fmt::Display) -> AegonError {
    AegonError::Config(format!("history store (RocksDB): {e}"))
}

fn options() -> Options {
    let mut o = Options::default();
    o.create_if_missing(true);
    o.increase_parallelism(4);
    o.set_max_background_jobs(4);
    o.set_write_buffer_size(256 << 20);
    o.set_enable_blob_files(true);
    o.set_min_blob_size(1024);
    o.set_blob_file_size(256 << 20);
    // A label's record is replaced when its value changes.
    o.set_enable_blob_gc(true);
    o
}

impl RocksDbHistoryStore {
    /// An empty store in directory `path` (anything there is deleted).
    pub fn create(path: impl AsRef<Path>) -> Result<Self, AegonError> {
        let path = path.as_ref().to_path_buf();
        let db = Self::fresh(&path)?;
        Ok(Self {
            path,
            db: RwLock::new(Some(db)),
        })
    }

    fn with_db<T>(&self, f: impl FnOnce(&DB) -> T) -> T {
        f(self.db.read().unwrap().as_ref().expect("open"))
    }

    fn fresh(path: &Path) -> Result<DB, AegonError> {
        if path.exists() {
            std::fs::remove_dir_all(path).map_err(db_err)?;
        }
        DB::open(&options(), path).map_err(db_err)
    }
}

impl HistoryStore for RocksDbHistoryStore {
    fn get(&self, label: &[u8]) -> Result<Option<Vec<u8>>, AegonError> {
        self.with_db(|db| db.get(label)).map_err(db_err)
    }

    fn get_many(&self, labels: &[&[u8]]) -> Result<Vec<Option<Vec<u8>>>, AegonError> {
        // Reads are synchronous, so spread a large batch over threads.
        const PER_THREAD: usize = 512;
        self.with_db(|db| {
            std::thread::scope(|s| {
                let parts: Vec<_> = labels
                    .chunks(PER_THREAD)
                    .map(|c| s.spawn(move || db.multi_get(c)))
                    .collect();
                parts
                    .into_iter()
                    .flat_map(|p| p.join().expect("multi_get thread"))
                    .map(|r| r.map_err(db_err))
                    .collect()
            })
        })
    }

    fn put(&self, records: Vec<(Vec<u8>, Vec<u8>)>) -> Result<(), AegonError> {
        if records.is_empty() {
            return Ok(());
        }
        let mut batch = WriteBatch::default();
        for (label, record) in &records {
            batch.put(label, record);
        }
        self.with_db(|db| db.write(batch)).map_err(db_err)
    }

    fn clear(&self) -> Result<(), AegonError> {
        let mut db = self.db.write().unwrap();
        drop(db.take()); // closes it before its files are deleted
        *db = Some(Self::fresh(&self.path)?);
        Ok(())
    }

    /// Bytes of the database directory on disk (tables, blob files and
    /// write-ahead log).
    fn size_bytes(&self) -> u64 {
        std::fs::read_dir(&self.path)
            .map(|dir| {
                dir.flatten()
                    .filter_map(|e| e.metadata().ok())
                    .filter(|m| m.is_file())
                    .map(|m| m.len())
                    .sum()
            })
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocksdb_store() {
        let path = std::env::temp_dir().join(format!("aegon-history-rocks-{}", std::process::id()));
        let s = RocksDbHistoryStore::create(&path).unwrap();
        assert_eq!(s.get(b"a").unwrap(), None);
        let big: Vec<(Vec<u8>, Vec<u8>)> = (0..2000u32)
            .map(|i| (i.to_be_bytes().to_vec(), vec![i as u8; 20_000]))
            .collect();
        s.put(big).unwrap();
        s.put(vec![(b"a".to_vec(), b"one".to_vec())]).unwrap();
        s.put(vec![(b"a".to_vec(), b"two".to_vec())]).unwrap();
        assert_eq!(s.get(b"a").unwrap().as_deref(), Some(&b"two"[..]));
        let labels: Vec<Vec<u8>> = (0..2500u32).map(|i| i.to_be_bytes().to_vec()).collect();
        let refs: Vec<&[u8]> = labels.iter().map(|l| l.as_slice()).collect();
        for (i, g) in s.get_many(&refs).unwrap().iter().enumerate() {
            if i < 2000 {
                assert_eq!(g.as_deref(), Some(&vec![i as u8; 20_000][..]));
            } else {
                assert!(g.is_none());
            }
        }
        assert!(s.size_bytes() > 2000 * 20_000);
        s.clear().unwrap();
        assert_eq!(s.get(b"a").unwrap(), None);
        drop(s);
        let _ = std::fs::remove_dir_all(path);
    }
}
