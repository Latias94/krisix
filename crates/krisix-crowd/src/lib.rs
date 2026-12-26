//! Deterministic mass-crowd AI extension (`10,000–50,000+` units) for [`krisix`].
//!
//! `krisix-crowd` sits at depth 1 of the Krisix workspace DAG alongside `krisix-spatial` and
//! `krisix-htn`, depending solely on `krisix` and `verim`.
#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

/// Frozen Wire v1 schema version for `SectionKind::CROWD_CONFIG` and `SectionKind::CROWD_STATE`.
pub const CROWD_SCHEMA_VERSION: u16 = 1;
