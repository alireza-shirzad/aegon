//! Adapters that implement [`crate::KeyDirectory`] and [`crate::KdScheme`]
//! for concrete key directories. Each is behind a cargo feature.

#[cfg(feature = "akd")]
pub mod akd;

#[cfg(feature = "aegon")]
pub mod aegon;

#[cfg(feature = "irondict")]
pub mod irondict;
