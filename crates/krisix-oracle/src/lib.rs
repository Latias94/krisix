//! Independent oracles, failure classes and sequence reduction for Krisix.
#![forbid(unsafe_code)]

pub mod adapter;
pub mod crowd_ref;
pub mod ddmin;
pub mod failure;
pub mod flow_ref;
pub mod m1_ref;
pub mod m2_ref;
pub mod m3_ref;
pub mod reference;

use krisix_cook::CookedBrain;
use reference::{RefEntry, RefHeader, RefWireError};

/// Validate a cooked brain asset with the independent wire oracle.
pub fn inspect_cooked(asset: &CookedBrain) -> Result<(RefHeader, Vec<RefEntry<'_>>), RefWireError> {
    let decoded = reference::wire(&asset.0)?;
    if decoded.0.magic != *b"KRISIXBN" {
        return Err(RefWireError::InvalidMagic);
    }
    Ok(decoded)
}
