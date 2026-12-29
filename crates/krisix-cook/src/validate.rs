//! Static offline validation helpers before lowering.

use krisix::{error::KrisixError, score::NormalizedScore};

use crate::CookError;

/// Verify a baked lookup table has at least two entries and is monotonic
/// (either non-decreasing or non-increasing across all samples).
pub fn validate_monotonic_lut(samples: &[NormalizedScore]) -> Result<(), CookError> {
    if samples.len() > usize::from(u16::MAX) {
        return Err(CookError::CapacityExceeded);
    }
    if samples.len() < 2 {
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

#[cfg(feature = "alloc")]
mod diagnostics;
#[cfg(feature = "alloc")]
pub use diagnostics::*;
#[cfg(feature = "alloc")]
mod brain;
#[cfg(all(feature = "alloc", feature = "htn"))]
mod htn;
#[cfg(all(feature = "alloc", feature = "htn"))]
pub(crate) use htn::validate_htn_against_brain;

/// Check all attached assets and report every incompatible primitive and effect.
#[cfg(feature = "alloc")]
pub fn diagnose_bundle(
    built: &crate::builder::BuiltBrain,
    extras: &crate::BundleExtras<'_>,
) -> CookDiagnostics {
    let mut report = CookDiagnostics::default();
    #[cfg(feature = "spatial")]
    if let Some(grid) = extras.spatial_grid()
        && let Err(err) = krisix_spatial::wire_section::grid_config_payload_len(grid)
    {
        report.error(
            DiagnosticCode::SpatialInvalidGrid,
            "SPATIAL_GRID",
            alloc::format!("{err}"),
        );
    }
    #[cfg(feature = "htn")]
    if let Some(domain) = extras.htn_domain() {
        htn::diagnose(built, domain, &mut report);
    }
    #[cfg(feature = "crowd")]
    if let Some(crowd) = extras.crowd_config() {
        // Already bound and immutable. Check wire representability without re-binding.
        if let Err(err) = krisix_crowd::wire_section::crowd_config_payload_len(crowd.config()) {
            report.error(
                DiagnosticCode::CrowdInvalidConfig,
                "CROWD_CONFIG",
                alloc::format!("{err}"),
            );
        }
    }
    if extras.include_symbols()
        && let Err(err) = crate::bundle_symbols(built, extras).encode_payload()
    {
        report.error(
            DiagnosticCode::CapacityExceeded,
            "DEBUG_SYMBOLS",
            alloc::format!("{err}"),
        );
    }
    report
}
