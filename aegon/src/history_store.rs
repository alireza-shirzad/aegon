// Copyright (c) The Aegon Authors.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.

//! Where a dictionary keeps each label's history record (paper §7.2): the
//! openings computed when the label registered and when its value changed.
//! A record is opaque bytes here; [`crate::Aegon`] encodes it.
//!
//! Records are about 10–21 KB per label, so a large dictionary keeps them
//! out of memory: in a database (the benchmark's shards use MySQL, see
//! `kd_bench::MySqlHistoryStore`) or a file ([`FileHistoryStore`]).
//! [`MemoryHistoryStore`] is the library's default.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};

use crate::AegonError;

/// A key-value store for history records, keyed by label.
pub trait HistoryStore: Send + Sync {
    /// The record of `label`, if any.
    fn get(&self, label: &[u8]) -> Result<Option<Vec<u8>>, AegonError>;
    /// The records of `labels`, in order. A publish reads every record it
    /// extends with one call, so a remote store can batch them.
    fn get_many(&self, labels: &[&[u8]]) -> Result<Vec<Option<Vec<u8>>>, AegonError> {
        labels.iter().map(|l| self.get(l)).collect()
    }
    /// Writes (or replaces) the records of one publish.
    fn put(&self, records: Vec<(Vec<u8>, Vec<u8>)>) -> Result<(), AegonError>;
    /// Removes every record.
    fn clear(&self) -> Result<(), AegonError>;
    /// Bytes the store holds, live or not (for statistics).
    fn size_bytes(&self) -> u64;
}

/// Records in a `HashMap`.
#[derive(Default)]
pub struct MemoryHistoryStore {
    records: RwLock<HashMap<Vec<u8>, Vec<u8>>>,
}

impl HistoryStore for MemoryHistoryStore {
    fn get(&self, label: &[u8]) -> Result<Option<Vec<u8>>, AegonError> {
        Ok(self.records.read().unwrap().get(label).cloned())
    }
    fn put(&self, records: Vec<(Vec<u8>, Vec<u8>)>) -> Result<(), AegonError> {
        self.records.write().unwrap().extend(records);
        Ok(())
    }
    fn clear(&self) -> Result<(), AegonError> {
        self.records.write().unwrap().clear();
        Ok(())
    }
    fn size_bytes(&self) -> u64 {
        self.records
            .read()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.len() + v.len()) as u64)
            .sum()
    }
}

/// Records appended to one file, with an in-memory index from label to the
/// latest copy's offset. Each publish is one sequential write. A replaced
/// record's old copy stays in the file (there is no compaction), so the
/// file grows with the number of value changes, not just live records.
/// Opening a store starts it empty: the dictionary itself is not persisted.
pub struct FileHistoryStore {
    path: PathBuf,
    /// The append handle and the file's length.
    writer: Mutex<(File, u64)>,
    /// A second handle for positioned reads.
    reader: File,
    index: RwLock<HashMap<Vec<u8>, (u64, u32)>>,
}

impl FileHistoryStore {
    /// An empty store at `path` (truncated if it exists).
    pub fn create(path: impl AsRef<Path>) -> Result<Self, AegonError> {
        let path = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .map_err(|e| io_err(&path, e))?;
        let reader = file.try_clone().map_err(|e| io_err(&path, e))?;
        Ok(Self {
            path,
            writer: Mutex::new((file, 0)),
            reader,
            index: RwLock::default(),
        })
    }
}

fn io_err(path: &Path, e: std::io::Error) -> AegonError {
    AegonError::Config(format!("history store {}: {e}", path.display()))
}

impl HistoryStore for FileHistoryStore {
    fn get(&self, label: &[u8]) -> Result<Option<Vec<u8>>, AegonError> {
        let Some(&(offset, len)) = self.index.read().unwrap().get(label) else {
            return Ok(None);
        };
        let mut buf = vec![0u8; len as usize];
        self.reader
            .read_exact_at(&mut buf, offset)
            .map_err(|e| io_err(&self.path, e))?;
        Ok(Some(buf))
    }

    fn put(&self, records: Vec<(Vec<u8>, Vec<u8>)>) -> Result<(), AegonError> {
        if records.is_empty() {
            return Ok(());
        }
        let mut writer = self.writer.lock().unwrap();
        let start = writer.1;
        let total: usize = records.iter().map(|(_, v)| v.len()).sum();
        let mut buf = Vec::with_capacity(total);
        let mut placed = Vec::with_capacity(records.len());
        for (label, record) in records {
            let len = u32::try_from(record.len())
                .map_err(|_| AegonError::Config("history record over 4 GB".into()))?;
            placed.push((label, (start + buf.len() as u64, len)));
            buf.extend_from_slice(&record);
        }
        writer
            .0
            .write_all_at(&buf, start)
            .map_err(|e| io_err(&self.path, e))?;
        writer.1 += buf.len() as u64;
        // Index under the writer lock, so a later put's copy of a label
        // cannot be overwritten in the index by this one.
        self.index.write().unwrap().extend(placed);
        drop(writer);
        Ok(())
    }

    fn clear(&self) -> Result<(), AegonError> {
        let mut writer = self.writer.lock().unwrap();
        writer.0.set_len(0).map_err(|e| io_err(&self.path, e))?;
        writer.1 = 0;
        self.index.write().unwrap().clear();
        Ok(())
    }

    fn size_bytes(&self) -> u64 {
        self.writer.lock().unwrap().1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exercise(s: &dyn HistoryStore) {
        assert_eq!(s.get(b"a").unwrap(), None);
        s.put(vec![
            (b"a".to_vec(), b"one".to_vec()),
            (b"b".to_vec(), b"two".to_vec()),
        ])
        .unwrap();
        s.put(vec![(b"a".to_vec(), b"three".to_vec())]).unwrap();
        assert_eq!(s.get(b"a").unwrap().as_deref(), Some(&b"three"[..]));
        assert_eq!(s.get(b"b").unwrap().as_deref(), Some(&b"two"[..]));
        assert!(s.size_bytes() > 0);
        s.clear().unwrap();
        assert_eq!(s.get(b"a").unwrap(), None);
    }

    #[test]
    fn memory_store() {
        exercise(&MemoryHistoryStore::default());
    }

    #[test]
    fn file_store() {
        let path = std::env::temp_dir().join(format!("aegon-history-{}", std::process::id()));
        exercise(&FileHistoryStore::create(&path).unwrap());
        let _ = std::fs::remove_file(path);
    }
}
