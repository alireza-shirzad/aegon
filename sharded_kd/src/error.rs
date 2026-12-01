/// Errors from sharded and inner directories.
#[derive(Debug, thiserror::Error)]
pub enum KdError {
    /// A proof failed to verify. The message says which check.
    #[error("verification failed: {0}")]
    Verification(String),
    /// The inner directory reported an error.
    #[error("directory error: {0}")]
    Directory(String),
    /// Bytes could not be decoded.
    #[error("decode error: {0}")]
    Decode(String),
    /// The request refers to an epoch or label the server does not have.
    #[error("not found: {0}")]
    NotFound(String),
    /// Misuse of the API (wrong shard count, out-of-order audit, ...).
    #[error("invalid argument: {0}")]
    Invalid(String),
}

impl KdError {
    pub(crate) fn verify(msg: impl Into<String>) -> Self {
        KdError::Verification(msg.into())
    }
}
