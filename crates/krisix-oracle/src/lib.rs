//! Independent scalar references and qualification tests for Krisix.
#![forbid(unsafe_code)]

pub mod ddmin;
pub mod failure;
pub mod reference;

/// Wrap the independent decoder for differential checks of cooked assets.
/// Keep production types in the adapter so the scalar model stays standalone.
pub fn inspect_cooked(
    brain: &krisix_cook::CookedBrain,
) -> Result<(reference::RefHeader, Vec<reference::RefEntry<'_>>), reference::RefWireError> {
    let decoded = reference::wire(&brain.0)?;
    if decoded.0.magic != krisix::wire::KRISIXBN_MAGIC {
        return Err(reference::RefWireError::InvalidMagic);
    }
    Ok(decoded)
}
