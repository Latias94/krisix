//! Bounded spatial fields and query contracts for Krisix.
#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

mod buf;

use krisix::{identity::TargetKey, score::UtilityValue, wire::WireError};

/// Logical version of the committed field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FieldRevision(pub u64);

/// A sample at a logical grid or graph location.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldSample {
    /// Source revision.
    pub revision: FieldRevision,
    /// Nonnegative influence.
    pub value: UtilityValue,
}

/// Stable enumeration shared by grid and graph queries.
pub trait CandidateSource {
    /// Borrow targets from a single field revision in canonical order.
    fn candidates(&self) -> (FieldRevision, &[TargetKey]);
}

/// When the field requests an update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdatePolicy {
    /// Advance each simulation step.
    EveryTick,
    /// Advance at a fixed cadence.
    Periodic {
        /// Positive interval in ticks, checked when binding.
        period: u32,
    },
    /// Advance on an explicit dirty event.
    DirtyEvent,
}

/// Physical buffer displacement in bytes, excluded from wire and digests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FieldLayoutSkew(pub u32);

/// Replayable query handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EqsQueryId(pub u64);

/// Lifecycle of a sliced environment query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EqsStatus {
    /// Awaiting more work.
    InProgress = 0,
    /// Results available for revalidation.
    Ready = 1,
    /// Revision or deadline expired.
    Stale = 2,
    /// Query could not produce a result.
    Failed = 3,
}

/// Fallible spatial operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialError {
    /// Query pool or field storage is full.
    CapacityExceeded,
    /// Geometry or cadence failed validation.
    InvalidField,
    /// Section failed validation.
    Wire(WireError),
}

pub mod eqs;
pub mod graph;
pub mod grid;
pub mod reservation;
pub mod wire_section;
