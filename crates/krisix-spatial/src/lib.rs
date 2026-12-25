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

impl From<WireError> for SpatialError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

impl core::fmt::Display for SpatialError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CapacityExceeded => f.write_str("krisix-spatial preallocated capacity exceeded"),
            Self::InvalidField => f.write_str("krisix-spatial invalid field or geometry"),
            Self::Wire(e) => write!(f, "krisix-spatial wire error: {e}"),
        }
    }
}

impl core::error::Error for SpatialError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Wire(e) => Some(e),
            _ => None,
        }
    }
}

pub mod eqs;
pub mod graph;
pub mod grid;
pub mod reservation;
pub mod wire_section;

/// Commonly imported types for integrating `krisix-spatial`.
pub mod prelude {
    pub use crate::{
        CandidateSource, EqsQueryId, EqsStatus, FieldLayoutSkew, FieldRevision, FieldSample,
        SpatialError, UpdatePolicy,
        eqs::{EqsPool, EqsRequest, EqsRestartPolicy, EqsResult, EqsSnapshot},
        graph::{GraphConfig, GraphSnapshot, TacticalGraphField},
        grid::{ChunkedGridField, FloorPortal, GridConfig, GridSnapshot},
        reservation::{build_slot_reservation_proposal, propose_reservation_from_eqs},
    };
}
