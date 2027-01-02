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
pub mod reachability_ref;
pub mod reference;
pub mod search_ref;

use krisix_cook::CookedBundle;
use reference::{RefEntry, RefHeader, RefWireError};

/// Inspect a Core-only Wire v1 bundle using the independent directory decoder.
/// Required extension schemas must be opted into via [reference::wire_with_support].
pub fn inspect_cooked(
    asset: &CookedBundle,
) -> Result<(RefHeader, Vec<RefEntry<'_>>), RefWireError> {
    let decoded = reference::wire(&asset.0)?;
    if decoded.0.magic != *b"KRISIXBN" {
        return Err(RefWireError::InvalidMagic);
    }
    Ok(decoded)
}
