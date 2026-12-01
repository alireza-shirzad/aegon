//! MySQL storage backend for AKD, vendored from facebook/akd
//! `examples/src/mysql_demo/{mysql,mysql_storables}.rs` (v0.13.0, dual
//! MIT/Apache-2.0; see the headers of each file). Vendored because
//! `examples` is a binary crate, not a library.

#![allow(missing_docs, dead_code, clippy::all)]

pub mod mysql;
pub mod mysql_storables;

pub use mysql::AsyncMySqlDatabase;
