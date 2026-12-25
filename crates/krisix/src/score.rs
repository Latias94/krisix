//! Checked score boundaries for deterministic comparisons.

use crate::error::KrisixError;
use verim::math::canonicalize_zero_f32;

fn validate(value: f32, upper: f32) -> Result<f32, KrisixError> {
    if !(0.0..=upper).contains(&value) {
        return Err(KrisixError::InvalidInput);
    }
    // Preserve every normal value, including those below verim's tiny-value cutoff.
    Ok(if value.is_subnormal() {
        0.0
    } else {
        canonicalize_zero_f32(value)
    })
}

/// A finite score in the closed unit interval.
///
/// ```
/// use krisix::score::NormalizedScore;
/// assert_eq!(NormalizedScore::try_new(-0.0).unwrap().get().to_bits(), 0);
/// assert!(NormalizedScore::try_new(f32::NAN).is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct NormalizedScore(f32);

impl NormalizedScore {
    /// Reject out-of-range inputs before canonicalizing signed zero and subnormals.
    pub fn try_new(value: f32) -> Result<Self, KrisixError> {
        validate(value, 1.0).map(Self)
    }

    /// Return the canonical score.
    pub const fn get(self) -> f32 {
        self.0
    }
}

/// Finite nonnegative utility after weighting.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct UtilityValue(f32);

impl UtilityValue {
    /// Reject negative and nonfinite inputs before canonicalization.
    pub fn try_new(value: f32) -> Result<Self, KrisixError> {
        validate(value, f32::MAX).map(Self)
    }

    /// Return the canonical utility.
    pub const fn get(self) -> f32 {
        self.0
    }
}
