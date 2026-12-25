//! Offline brain cooking, Wire v1 `KRISIXBN v1` asset emission, and debug symbol hydration for Krisix.
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

use krisix::wire::WireError;
#[cfg(feature = "alloc")]
use krisix::{
    wire::{EnvelopeView, KRISIXBN_MAGIC, SectionFlags, SectionKind, SectionWriter, WireLimits},
    wire_codec::{CORE_SCHEMA_VERSION, brain_payload_len, encode_brain_payload},
};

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

/// Owned cooked brain bytes (`KRISIXBN v1`). Binding still validates all required sections.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CookedBrain(pub Vec<u8>);

pub mod builder;
#[cfg(all(feature = "alloc", feature = "htn"))]
pub mod htn_builder;
pub mod lower;
pub mod symbols;
pub mod validate;

/// Cook a validated [builder::BuiltBrain] into a frozen `KRISIXBN v1` envelope.
///
/// Always emits `SectionKind::CORE` (`SectionFlags::REQUIRED`, schema 1).
/// When `include_symbols` is `true`, appends `SectionKind::DEBUG_SYMBOLS` (`SectionFlags::OPTIONAL`, schema 1).
#[cfg(feature = "alloc")]
pub fn cook_brain(
    built: &builder::BuiltBrain,
    include_symbols: bool,
) -> Result<CookedBrain, CookError> {
    let core_len = brain_payload_len(&built.brain).map_err(CookError::Wire)?;
    let mut core_payload = vec![0u8; core_len];
    let n = encode_brain_payload(&built.brain, &mut core_payload).map_err(CookError::Wire)?;
    core_payload.truncate(n);

    let sym_payload = if include_symbols {
        Some(built.symbols.encode_payload()?)
    } else {
        None
    };

    let section_count = 1u32 + u32::from(sym_payload.is_some());
    let dir_bytes = (section_count as usize)
        .checked_mul(24)
        .ok_or(CookError::Wire(WireError::Overflow))?;
    let total_len = 16usize
        .checked_add(dir_bytes)
        .and_then(|n| n.checked_add(core_payload.len()))
        .and_then(|n| n.checked_add(sym_payload.as_ref().map_or(0, Vec::len)))
        .ok_or(CookError::Wire(WireError::Overflow))?;
    let mut env = vec![0u8; total_len];
    let mut writer =
        SectionWriter::new(&mut env, KRISIXBN_MAGIC, section_count).map_err(CookError::Wire)?;
    writer
        .push(
            SectionKind::CORE,
            CORE_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            &core_payload,
        )
        .map_err(CookError::Wire)?;
    if let Some(ref sym) = sym_payload {
        writer
            .push(
                SectionKind::DEBUG_SYMBOLS,
                symbols::DEBUG_SYMBOLS_SCHEMA_VERSION,
                SectionFlags::OPTIONAL,
                sym,
            )
            .map_err(CookError::Wire)?;
    }
    let finished_len = writer.finish().map_err(CookError::Wire)?.len();
    env.truncate(finished_len);
    Ok(CookedBrain(env))
}

/// Optional extension sections bundled into a unified `KRISIXBN v1` envelope.
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
pub struct BundleExtras<'a> {
    /// Optional spatial 2.5D grid config (encoded as `REQUIRED` `SectionKind::SPATIAL_GRID`,
    /// strictly excluding physical `FieldLayoutSkew` and page pool sizing).
    #[cfg(feature = "spatial")]
    pub spatial_grid: Option<&'a krisix_spatial::grid::GridConfig>,
    /// Optional compiled HTN domain (encoded as `REQUIRED` `SectionKind::HTN_DOMAIN`).
    #[cfg(feature = "htn")]
    pub htn_domain: Option<&'a htn_builder::BuiltHtnDomain>,
    /// Whether to append optional `SectionKind::DEBUG_SYMBOLS`.
    pub include_symbols: bool,
    /// Marker keeping lifetime `'a` active when neither extension feature is enabled.
    pub _marker: core::marker::PhantomData<&'a ()>,
}

/// Cook a full `KRISIXBN v1` asset bundle containing Core brain plus optional Spatial, HTN, and
/// debug symbol sections in strictly ascending `SectionKind` directory order.
#[cfg(feature = "alloc")]
pub fn cook_bundle(
    built: &builder::BuiltBrain,
    extras: BundleExtras<'_>,
) -> Result<CookedBrain, CookError> {
    let core_len = brain_payload_len(&built.brain).map_err(CookError::Wire)?;
    let mut core_payload = vec![0u8; core_len];
    let n = encode_brain_payload(&built.brain, &mut core_payload).map_err(CookError::Wire)?;
    core_payload.truncate(n);

    #[cfg(feature = "spatial")]
    let spatial_payload = match extras.spatial_grid {
        Some(cfg) => {
            let slen = krisix_spatial::wire_section::grid_config_payload_len(cfg)
                .map_err(CookError::Spatial)?;
            let mut buf = vec![0u8; slen];
            let wn = krisix_spatial::wire_section::encode_grid_config(cfg, &mut buf)
                .map_err(CookError::Spatial)?;
            buf.truncate(wn);
            Some(buf)
        }
        None => None,
    };

    #[cfg(feature = "htn")]
    let htn_payload = match extras.htn_domain {
        Some(dom) => Some(dom.encode_wire_payload()?),
        None => None,
    };

    let sym_payload = if extras.include_symbols {
        Some(built.symbols.encode_payload()?)
    } else {
        None
    };

    let mut sections: Vec<(SectionKind, u16, SectionFlags, Vec<u8>)> = Vec::new();
    sections.push((
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        core_payload,
    ));
    #[cfg(feature = "spatial")]
    if let Some(p) = spatial_payload {
        sections.push((
            SectionKind::SPATIAL_GRID,
            krisix_spatial::wire_section::SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            p,
        ));
    }
    #[cfg(feature = "htn")]
    if let Some(p) = htn_payload {
        sections.push((
            SectionKind::HTN_DOMAIN,
            krisix_htn::wire_section::HTN_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            p,
        ));
    }
    if let Some(p) = sym_payload {
        sections.push((
            SectionKind::DEBUG_SYMBOLS,
            symbols::DEBUG_SYMBOLS_SCHEMA_VERSION,
            SectionFlags::OPTIONAL,
            p,
        ));
    }

    let section_count = u32::try_from(sections.len()).map_err(|_| CookError::CapacityExceeded)?;
    let mut payload_total = 0usize;
    for s in &sections {
        payload_total = payload_total
            .checked_add(s.3.len())
            .ok_or(CookError::Wire(WireError::Overflow))?;
    }
    let dir_bytes = sections
        .len()
        .checked_mul(24)
        .ok_or(CookError::Wire(WireError::Overflow))?;
    let total_len = 16usize
        .checked_add(dir_bytes)
        .and_then(|n| n.checked_add(payload_total))
        .ok_or(CookError::Wire(WireError::Overflow))?;
    let mut env = vec![0u8; total_len];
    let mut writer =
        SectionWriter::new(&mut env, KRISIXBN_MAGIC, section_count).map_err(CookError::Wire)?;
    for (kind, ver, flags, payload) in &sections {
        writer
            .push(*kind, *ver, *flags, payload)
            .map_err(CookError::Wire)?;
    }
    let finished_len = writer.finish().map_err(CookError::Wire)?.len();
    env.truncate(finished_len);
    Ok(CookedBrain(env))
}

/// Extract and decode the optional `SectionKind::DEBUG_SYMBOLS` table from a `KRISIXBN v1` asset.
///
/// Tolerates required extension sections so offline tools can inspect symbols without loading
/// every extension runtime.
#[cfg(feature = "alloc")]
pub fn extract_debug_symbols(
    bytes: &[u8],
    limits: &WireLimits,
) -> Result<Option<symbols::DebugSymbolTable>, CookError> {
    let view =
        EnvelopeView::parse_with_support(bytes, limits, |_, _| true).map_err(CookError::Wire)?;
    if view.header().magic != KRISIXBN_MAGIC {
        return Err(CookError::Wire(WireError::InvalidMagic));
    }
    let Some((entry, payload)) = view.section_entry(SectionKind::DEBUG_SYMBOLS) else {
        return Ok(None);
    };
    if entry.schema_version != symbols::DEBUG_SYMBOLS_SCHEMA_VERSION {
        return Err(CookError::Wire(WireError::UnsupportedVersion));
    }
    symbols::DebugSymbolTable::decode_payload(payload).map(Some)
}

#[cfg(feature = "serde")]
impl serde::Serialize for CookedBrain {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}
