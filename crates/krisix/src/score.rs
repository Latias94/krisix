//! Checked score boundaries for deterministic comparisons.

use core::cmp::Ordering;

use crate::error::KrisixError;
use verim::math::canonicalize_zero_f32;

/// Flush true IEEE-754 binary32 subnormals to `+0.0` and canonicalize `-0.0` to `+0.0`,
/// preserving every normal value bit-for-bit (including values below `1e-20`).
#[inline(always)]
pub(crate) fn canonicalize_nonnegative_f32(value: f32) -> f32 {
    if (value.to_bits() & 0x7F80_0000) == 0 {
        0.0
    } else {
        canonicalize_zero_f32(value)
    }
}

#[inline]
fn validate(value: f32, upper: f32) -> Result<f32, KrisixError> {
    let bits = value.to_bits();
    // Reject negative subnormals at the bit level even if a caller omitted `DeterministicFpGuard`
    // on a DAZ=1 thread, while preserving `-0.0` canonicalization to `+0.0`.
    if ((bits & 0x8000_0000) != 0 && bits != 0x8000_0000) || !(0.0..=upper).contains(&value) {
        return Err(KrisixError::InvalidInput);
    }
    Ok(canonicalize_nonnegative_f32(value))
}

/// A finite score in the closed unit interval.
///
/// ```
/// use krisix::score::NormalizedScore;
/// assert_eq!(NormalizedScore::try_new(-0.0).unwrap().get().to_bits(), 0);
/// assert!(NormalizedScore::try_new(f32::NAN).is_err());
/// ```
#[derive(Debug, Clone, Copy)]
pub struct NormalizedScore(f32);

impl NormalizedScore {
    /// Canonical `+0.0` score.
    pub const ZERO: Self = Self(0.0);
    /// Canonical `1.0` score.
    pub const ONE: Self = Self(1.0);

    /// Reject out-of-range inputs before canonicalizing signed zero and subnormals.
    #[inline]
    pub fn try_new(value: f32) -> Result<Self, KrisixError> {
        validate(value, 1.0).map(Self)
    }

    /// Return the canonical score.
    pub const fn get(self) -> f32 {
        self.0
    }

    /// Return the canonical IEEE-754 binary32 bit representation.
    pub const fn to_bits(self) -> u32 {
        self.0.to_bits()
    }

    /// Clamp a finite value onto `[0.0, 1.0]` with exact subnormal and zero canonicalization.
    #[inline(always)]
    pub fn clamp_finite(value: f32) -> Self {
        if value.is_nan() || value <= 0.0 {
            Self::ZERO
        } else if value >= 1.0 {
            Self::ONE
        } else {
            Self(canonicalize_nonnegative_f32(value))
        }
    }
}

impl PartialEq for NormalizedScore {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for NormalizedScore {}

impl PartialOrd for NormalizedScore {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Default for NormalizedScore {
    #[inline(always)]
    fn default() -> Self {
        Self::ZERO
    }
}

impl core::hash::Hash for NormalizedScore {
    #[inline(always)]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl Ord for NormalizedScore {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.to_bits().cmp(&other.0.to_bits())
    }
}

impl TryFrom<f32> for NormalizedScore {
    type Error = KrisixError;

    #[inline]
    fn try_from(value: f32) -> Result<Self, Self::Error> {
        Self::try_new(value)
    }
}

/// Finite nonnegative utility after weighting.
#[derive(Debug, Clone, Copy)]
pub struct UtilityValue(f32);

impl UtilityValue {
    /// Canonical `+0.0` utility.
    pub const ZERO: Self = Self(0.0);
    /// Canonical `1.0` utility.
    pub const ONE: Self = Self(1.0);
    /// Maximum finite utility (`f32::MAX`).
    pub const MAX: Self = Self(f32::MAX);

    /// Reject negative and nonfinite inputs before canonicalization.
    #[inline]
    pub fn try_new(value: f32) -> Result<Self, KrisixError> {
        validate(value, f32::MAX).map(Self)
    }

    /// Return the canonical utility.
    pub const fn get(self) -> f32 {
        self.0
    }

    /// Return the canonical IEEE-754 binary32 bit representation.
    pub const fn to_bits(self) -> u32 {
        self.0.to_bits()
    }

    /// Saturate a nonnegative value (including `+inf` from finite products) into `[0.0, f32::MAX]`.
    #[inline(always)]
    pub fn saturate_nonnegative(value: f32) -> Self {
        if value.is_nan() || value <= 0.0 {
            Self::ZERO
        } else if value >= f32::MAX || value.is_infinite() {
            Self::MAX
        } else {
            Self(canonicalize_nonnegative_f32(value))
        }
    }
}

impl PartialEq for UtilityValue {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for UtilityValue {}

impl PartialOrd for UtilityValue {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Default for UtilityValue {
    #[inline(always)]
    fn default() -> Self {
        Self::ZERO
    }
}

impl core::hash::Hash for UtilityValue {
    #[inline(always)]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl Ord for UtilityValue {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.to_bits().cmp(&other.0.to_bits())
    }
}

impl From<NormalizedScore> for UtilityValue {
    #[inline(always)]
    fn from(score: NormalizedScore) -> Self {
        Self(score.get())
    }
}

impl TryFrom<f32> for UtilityValue {
    type Error = KrisixError;

    #[inline]
    fn try_from(value: f32) -> Result<Self, Self::Error> {
        Self::try_new(value)
    }
}
