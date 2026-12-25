//! Static offline validation helpers before lowering.

use krisix::{error::KrisixError, score::NormalizedScore};

use crate::CookError;

/// Verify a baked lookup table has at least two entries and is monotonic
/// (either non-decreasing or non-increasing across all samples).
pub fn validate_monotonic_lut(samples: &[NormalizedScore]) -> Result<(), CookError> {
    if samples.len() < 2 || samples.len() > usize::from(u16::MAX) {
        return Err(CookError::InvalidBrain);
    }
    let non_decreasing = samples.windows(2).all(|w| w[0] <= w[1]);
    let non_increasing = samples.windows(2).all(|w| w[0] >= w[1]);
    if !non_decreasing && !non_increasing {
        return Err(CookError::InvalidBrain);
    }
    Ok(())
}

/// Map a runtime bind validation error into a [CookError].
pub fn map_bind_error(err: KrisixError) -> CookError {
    match err {
        KrisixError::CapacityExceeded => CookError::CapacityExceeded,
        KrisixError::Wire(w) => CookError::Wire(w),
        _ => CookError::InvalidBrain,
    }
}
