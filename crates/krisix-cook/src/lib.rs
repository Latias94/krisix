//! Offline brain cooking for Krisix.
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

use krisix::wire::WireError;

/// Asset validation and output errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CookError {
    /// Invalid action, scope or input binding.
    InvalidBrain,
    /// Asset exceeds a declared bound.
    CapacityExceeded,
    /// Invalid spatial definition.
    #[cfg(feature = "spatial")]
    Spatial(krisix_spatial::SpatialError),
    /// Invalid planner definition.
    #[cfg(feature = "htn")]
    Htn(krisix_htn::HtnError),
    /// Output envelope error.
    Wire(WireError),
}

/// Owned cooked brain bytes. Binding still validates all required sections.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CookedBrain(pub alloc::vec::Vec<u8>);

pub mod builder;
pub mod lower;
pub mod symbols;
pub mod validate;

#[cfg(feature = "serde")]
impl serde::Serialize for CookedBrain {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}
