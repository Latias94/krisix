//! Wire v1 section codecs for Spatial configs (`KRISIXBN`) and portable checkpoints
//! (`KRISIXCP`) across `FlowField`, `ChunkedGridField`, `TacticalGraphField`, and `EqsPool`, plus incremental
//! grid checkpoints (`KRISIXDL`).
//!
//! Hosts use version 1 envelope framing and check section schema 1 before decoding.
//! Pure `#![no_std]` and zero-allocation. Strictly excludes `FieldLayoutSkew`, physical Tile-CoW
//! page indices, `pool_id`, and `cow_copy_count` so checkpoints restore bit-exact across arbitrary
//! memory layouts and ISAs.

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

use krisix::{
    identity::{AgentId, CellKey},
    score::{NormalizedScore, UtilityValue},
    snapshot::CanonicalHasher,
    tick::Tick,
    wire::{WireError, WireReader, WireWriter},
};

use crate::{
    EqsQueryId, EqsStatus, FieldLayoutSkew, FieldRevision, FieldSourceId, SpatialError,
    UpdatePolicy,
    eqs::{
        EqsGenerator, EqsQuerySlot, EqsRestartPolicy, EqsResult, EqsSnapshot, validate_finalists,
    },
    flow::{self, FlowCell, FlowField, FlowLink, FlowMeta, FlowStatus, FlowView},
    graph::{GraphSnapshot, canon_nonneg_f64, validate_edge_state},
    grid::{self, ChunkedGridField, FloorPortal, GridConfig, GridMetadata, GridSnapshot},
};

/// Frozen schema version shared by the spatial wire sections.
pub const SPATIAL_SCHEMA_VERSION: u16 = 1;

fn write_cell(w: &mut WireWriter<'_>, c: CellKey) -> Result<(), WireError> {
    w.i32(c.chunk_x)?;
    w.i32(c.chunk_y)?;
    w.u16(c.floor)?;
    w.u16(c.local_x)?;
    w.u16(c.local_y)
}

fn read_cell(r: &mut WireReader<'_>) -> Result<CellKey, WireError> {
    Ok(CellKey {
        chunk_x: r.i32()?,
        chunk_y: r.i32()?,
        floor: r.u16()?,
        local_x: r.u16()?,
        local_y: r.u16()?,
    })
}

fn read_nonnegative(r: &mut WireReader<'_>) -> Result<f32, SpatialError> {
    r.canon_nonneg_f32().map_err(|err| match err {
        WireError::InvalidFlags => SpatialError::InvalidField,
        other => SpatialError::Wire(other),
    })
}

fn read_score(r: &mut WireReader<'_>) -> Result<NormalizedScore, SpatialError> {
    NormalizedScore::try_new(read_nonnegative(r)?).map_err(|_| SpatialError::InvalidField)
}

fn read_utility(r: &mut WireReader<'_>) -> Result<UtilityValue, SpatialError> {
    UtilityValue::try_new(read_nonnegative(r)?).map_err(|_| SpatialError::InvalidField)
}

// =========================================================================
// KRISIXBN — Portable GridConfig (excludes FieldLayoutSkew & tile_pool_pages!)
// =========================================================================

fn write_layers(params: crate::LayerParams, w: &mut WireWriter<'_>) -> Result<(), SpatialError> {
    for entry in crate::canonical_layers(params) {
        w.bool(entry.is_some())?;
        if let Some(p) = entry {
            w.u32(p.diffusion.to_bits())?;
            w.u32(p.decay.to_bits())?;
        }
    }
    Ok(())
}

fn read_layers(r: &mut WireReader<'_>) -> Result<crate::LayerParams, SpatialError> {
    let mut params = [None; crate::MAX_LAYERS];
    for entry in &mut params {
        if r.bool()? {
            *entry = Some(crate::LayerDiffusion {
                diffusion: read_score(r)?.get(),
                decay: read_score(r)?.get(),
            });
        }
    }
    Ok(params)
}

fn write_grid_config(cfg: &GridConfig, w: &mut WireWriter<'_>) -> Result<(), SpatialError> {
    cfg.validate_logical()?;
    w.u16(cfg.chunk_size)?;
    w.u16(cfg.chunks_x)?;
    w.u16(cfg.chunks_y)?;
    w.u16(cfg.floors)?;
    w.u8(cfg.layers)?;
    w.i32(cfg.origin_chunk_x)?;
    w.i32(cfg.origin_chunk_y)?;
    match cfg.update_policy {
        UpdatePolicy::EveryTick => w.u8(0)?,
        UpdatePolicy::Periodic { period } => {
            w.u8(1)?;
            w.u32(period)?;
        }
        UpdatePolicy::DirtyEvent => w.u8(2)?,
    }
    let diff = NormalizedScore::try_new(cfg.diffusion).map_err(|_| SpatialError::InvalidField)?;
    let dec = NormalizedScore::try_new(cfg.decay).map_err(|_| SpatialError::InvalidField)?;
    w.u32(diff.to_bits())?;
    w.u32(dec.to_bits())?;
    w.count(cfg.max_portals)?;
    write_layers(cfg.layer_params, w)?;
    Ok(())
}

/// Exact encoded byte length of a `SectionKind::SPATIAL_GRID` config payload.
pub fn grid_config_payload_len(cfg: &GridConfig) -> Result<usize, SpatialError> {
    let mut w = WireWriter::sizing();
    write_grid_config(cfg, &mut w)?;
    Ok(w.finish())
}

/// Encode logical [GridConfig] into a `KRISIXBN` section payload (excludes `FieldLayoutSkew`).
pub fn encode_grid_config(cfg: &GridConfig, dst: &mut [u8]) -> Result<usize, SpatialError> {
    let mut w = WireWriter::writing(dst);
    write_grid_config(cfg, &mut w)?;
    Ok(w.finish())
}

/// Decode a `KRISIXBN` grid config payload and bind caller's local `layout_skew` & `tile_pool_pages`.
pub fn decode_grid_config(
    payload: &[u8],
    layout_skew: FieldLayoutSkew,
    tile_pool_pages: usize,
) -> Result<GridConfig, SpatialError> {
    let mut r = WireReader::new(payload);
    let chunk_size = r.u16()?;
    let chunks_x = r.u16()?;
    let chunks_y = r.u16()?;
    let floors = r.u16()?;
    let layers = r.u8()?;
    let origin_chunk_x = r.i32()?;
    let origin_chunk_y = r.i32()?;
    let update_policy = match r.u8()? {
        0 => UpdatePolicy::EveryTick,
        1 => UpdatePolicy::Periodic { period: r.u32()? },
        2 => UpdatePolicy::DirtyEvent,
        _ => return Err(SpatialError::Wire(WireError::InvalidFlags)),
    };
    let diffusion = read_score(&mut r)?.get();
    let decay = read_score(&mut r)?.get();
    let max_portals = r.count()?;
    let layer_params = read_layers(&mut r)?;
    r.finish()?;

    let cfg = GridConfig {
        chunk_size,
        chunks_x,
        chunks_y,
        floors,
        layers,
        origin_chunk_x,
        origin_chunk_y,
        update_policy,
        diffusion,
        decay,
        layer_params,
        layout_skew,
        max_portals,
        tile_pool_pages,
    };
    cfg.validate()?;
    Ok(cfg)
}

// =========================================================================
// KRISIXCP — ChunkedGridField portable checkpoint (layout-skew independent!)
// =========================================================================

// In both v1 payloads a full in-progress back prefix uniquely identifies the
// portal pass. Only that state adds two little-endian words after back_count.
fn write_portal_progress(
    w: &mut WireWriter<'_>,
    meta: GridMetadata,
    total: usize,
) -> Result<(), SpatialError> {
    if meta.in_portal_pass(total) {
        w.u64(meta.portal_cursor as u64)?;
        w.f64_bits(meta.portal_net)?;
    }
    Ok(())
}

fn write_grid_checkpoint(
    field: &ChunkedGridField<'_>,
    w: &mut WireWriter<'_>,
) -> Result<(), SpatialError> {
    let cfg = field.config();
    let meta = field.metadata();
    w.hash32(&field.config_hash())?;
    w.hash32(&field.canonical_digest())?;
    w.u64(meta.revision.0)?;
    w.i32(meta.origin.0)?;
    w.i32(meta.origin.1)?;
    w.bool(meta.dirty)?;
    w.bool(meta.slice_in_progress)?;
    w.bool(meta.has_staged_commit)?;
    w.u64(meta.slice_cursor as u64)?;
    w.u64(meta.staged_completed_tick)?;

    let mask = field.open_mask_slice();
    w.count(mask.len())?;
    w.bytes(mask)?;

    let layers = usize::from(cfg.layers);
    let floors = usize::from(cfg.floors);
    let width = cfg.width();
    let height = cfg.height();
    let total_cells = layers * floors * width * height;
    let back_count = meta.back_count(total_cells);
    w.count(total_cells)?;
    w.count(back_count)?;
    write_portal_progress(w, meta, total_cells)?;

    let mut linear = 0usize;
    for l in 0..layers {
        let is_static = cfg.is_layer_static(l as u8);
        for f in 0..floors {
            for gy in 0..height {
                for gx in 0..width {
                    let front = field.read_front_canonical(l, f, gy, gx);
                    w.f32_bits(front)?;
                    if linear < back_count {
                        w.f32_bits(if is_static {
                            front
                        } else {
                            field.read_back_canonical(l, f, gy, gx)
                        })?;
                    }
                    linear += 1;
                }
            }
        }
    }

    write_portals(field.portals_slice(), w)
}

fn write_portals(portals: &[FloorPortal], w: &mut WireWriter<'_>) -> Result<(), SpatialError> {
    w.count(portals.len())?;
    for p in portals {
        write_cell(w, p.from)?;
        write_cell(w, p.to)?;
        w.u32(p.weight.to_bits())?;
    }
    Ok(())
}

/// Exact encoded byte length of a `SectionKind::SPATIAL_GRID` checkpoint payload.
pub fn grid_checkpoint_len(field: &ChunkedGridField<'_>) -> Result<usize, SpatialError> {
    let mut w = WireWriter::sizing();
    write_grid_checkpoint(field, &mut w)?;
    Ok(w.finish())
}

/// Encode logical [ChunkedGridField] state into `dst` (zero-alloc, layout-skew independent).
pub fn encode_grid_checkpoint(
    field: &ChunkedGridField<'_>,
    dst: &mut [u8],
) -> Result<usize, SpatialError> {
    let mut w = WireWriter::writing(dst);
    write_grid_checkpoint(field, &mut w)?;
    Ok(w.finish())
}

/// Validated zero-allocation prepare token for portable `ChunkedGridField` wire restore (ADR-0007).
#[derive(Debug)]
pub struct PreparedGridWireRestore<'a> {
    pool_id: u64,
    pool_epoch: u64,
    config_hash: [u8; 32],
    expected_digest: [u8; 32],
    meta: GridMetadata,
    open_mask: &'a [u8],
    values_bytes: &'a [u8],
    back_count: usize,
    portals: WirePortals<'a>,
}

fn cell_in_restored_grid(
    cfg: &GridConfig,
    origin_chunk_x: i32,
    origin_chunk_y: i32,
    cell: CellKey,
) -> bool {
    if cell.floor >= cfg.floors || cell.local_x >= cfg.chunk_size || cell.local_y >= cfg.chunk_size
    {
        return false;
    }
    let Some(rel_cx) = cell.chunk_x.checked_sub(origin_chunk_x) else {
        return false;
    };
    let Some(rel_cy) = cell.chunk_y.checked_sub(origin_chunk_y) else {
        return false;
    };
    rel_cx >= 0
        && rel_cy >= 0
        && rel_cx < i32::from(cfg.chunks_x)
        && rel_cy < i32::from(cfg.chunks_y)
}

fn read_grid_progress(
    r: &mut WireReader<'_>,
    cfg: &GridConfig,
    meta: &mut GridMetadata,
    back_count: usize,
) -> Result<(), SpatialError> {
    let total = cfg.total_tiles()? * cfg.tile_cells();
    if meta
        .origin
        .0
        .checked_add(i32::from(cfg.chunks_x - 1))
        .is_none()
        || meta
            .origin
            .1
            .checked_add(i32::from(cfg.chunks_y - 1))
            .is_none()
        || back_count > total
        || back_count != meta.back_count(total)
    {
        return Err(SpatialError::InvalidField);
    }
    if meta.in_portal_pass(total) {
        meta.portal_cursor = usize::try_from(r.u64()?).map_err(|_| WireError::Overflow)?;
        meta.portal_net = r.f64_bits()?;
    }
    Ok(())
}

fn read_mask<'a>(r: &mut WireReader<'a>, len: usize) -> Result<&'a [u8], SpatialError> {
    let mask = r.take_slice(len)?;
    if mask.iter().any(|&m| m > 1) {
        return Err(WireError::InvalidFlags.into());
    }
    Ok(mask)
}

#[derive(Debug, Clone, Copy)]
struct WirePortals<'a> {
    count: usize,
    bytes: &'a [u8],
}

impl<'a> WirePortals<'a> {
    fn read(r: &mut WireReader<'a>, cfg: &GridConfig) -> Result<Self, SpatialError> {
        let count = r.count()?;
        if count > cfg.max_portals {
            return Err(SpatialError::CapacityExceeded);
        }
        // Two 14-byte CellKeys and a binary32 weight.
        let bytes = r.take_slice(count.checked_mul(32).ok_or(WireError::Overflow)?)?;
        Ok(Self { count, bytes })
    }

    fn entries(self) -> impl Iterator<Item = Result<FloorPortal, SpatialError>> + 'a {
        self.bytes.as_chunks::<32>().0.iter().map(|bytes| {
            let mut r = WireReader::new(bytes);
            Ok(FloorPortal {
                from: read_cell(&mut r)?,
                to: read_cell(&mut r)?,
                weight: read_score(&mut r)?,
            })
        })
    }

    fn publish(self, field: &mut ChunkedGridField<'_>) {
        for (i, portal) in self.entries().enumerate() {
            field.set_wire_portal(i, portal.expect("pre-validated portal"));
        }
    }
}

fn hash_grid_portals(
    h: &mut CanonicalHasher,
    cfg: &GridConfig,
    meta: GridMetadata,
    mask: &[u8],
    count: usize,
    portals: impl Iterator<Item = Result<FloorPortal, SpatialError>>,
) -> Result<(), SpatialError> {
    h.update(&(count as u64).to_le_bytes());
    let origin = meta.origin;
    let split = meta.portal_cursor.checked_rem(count);
    let mut pending = false;
    let mut previous = None;
    for (index, portal) in portals.enumerate() {
        let p = portal?;
        if p.from == p.to
            || !cell_in_restored_grid(cfg, origin.0, origin.1, p.from)
            || !cell_in_restored_grid(cfg, origin.0, origin.1, p.to)
            || previous.is_some_and(|prev| prev >= (p.to, p.from))
        {
            return Err(SpatialError::InvalidField);
        }
        if split == Some(index) && previous.is_some_and(|(to, _)| to == p.to) {
            let cs = usize::from(cfg.chunk_size);
            let x = (p.to.chunk_x - origin.0) as usize * cs + usize::from(p.to.local_x);
            let y = (p.to.chunk_y - origin.1) as usize * cs + usize::from(p.to.local_y);
            pending = mask[(usize::from(p.to.floor) * cfg.height() + y) * cfg.width() + x] != 0;
        }
        previous = Some((p.to, p.from));
        p.hash_into(h);
    }
    meta.validate_progress(cfg, count, |_| pending)
}

/// Validate phase of portable `ChunkedGridField` restore (ADR-0007): zero mutation on error!
///
/// Validates geometry, slice invariants, wall zeroes, portal bounds/order, CoW page headroom,
/// and exact streaming BLAKE3 `expected_digest` before returning a publish token.
pub fn prepare_grid_wire_restore<'a>(
    field: &ChunkedGridField<'_>,
    payload: &'a [u8],
) -> Result<PreparedGridWireRestore<'a>, SpatialError> {
    let cfg = field.config();
    let mut r = WireReader::new(payload);
    let config_hash = r.hash32()?;
    let expected_digest = r.hash32()?;
    if config_hash != field.config_hash() {
        return Err(SpatialError::InvalidField);
    }
    let mut meta = GridMetadata {
        revision: FieldRevision(r.u64()?),
        origin: (r.i32()?, r.i32()?),
        dirty: r.bool()?,
        slice_in_progress: r.bool()?,
        has_staged_commit: r.bool()?,
        slice_cursor: usize::try_from(r.u64()?).map_err(|_| WireError::Overflow)?,
        portal_cursor: 0,
        portal_net: 0.0,
        staged_completed_tick: r.u64()?,
    };

    let mask_len = r.count()?;
    if mask_len != field.open_mask_slice().len() {
        return Err(SpatialError::InvalidField);
    }
    let open_mask = read_mask(&mut r, mask_len)?;
    let cells_per_layer = usize::from(cfg.floors) * cfg.width() * cfg.height();
    let total_cells = usize::from(cfg.layers) * cells_per_layer;
    let wire_total = r.count()?;
    let back_count = r.count()?;
    if wire_total != total_cells {
        return Err(SpatialError::InvalidField);
    }
    read_grid_progress(&mut r, &cfg, &mut meta, back_count)?;
    let mut h = meta.hasher(&config_hash, open_mask, total_cells);

    // Validate EVERY cell float bit pattern + zero-on-wall invariant before publishing!
    let vals_start = r.pos();
    for i in 0..total_cells {
        let fv = read_nonnegative(&mut r)?;
        let is_wall = open_mask[i % cells_per_layer] == 0;
        if is_wall && fv.to_bits() != 0 {
            return Err(SpatialError::InvalidField);
        }
        h.update(&fv.to_bits().to_le_bytes());
        if i < back_count {
            let bv = read_nonnegative(&mut r)?;
            if (is_wall && bv.to_bits() != 0)
                || (cfg.is_layer_static((i / cells_per_layer) as u8)
                    && bv.to_bits() != fv.to_bits())
            {
                return Err(SpatialError::InvalidField);
            }
            h.update(&bv.to_bits().to_le_bytes());
        }
    }
    let values_bytes = &payload[vals_start..r.pos()];

    let portals = WirePortals::read(&mut r, &cfg)?;
    hash_grid_portals(
        &mut h,
        &cfg,
        meta,
        open_mask,
        portals.count,
        portals.entries(),
    )?;
    r.finish()?;

    if h.finalize() != expected_digest {
        return Err(SpatialError::InvalidField);
    }

    // Verify Tile-CoW pool has enough free pages to perform the restore infallibly!
    let needed = field.wire_cow_needed(back_count);
    if !field.has_free_cow_pages(needed) {
        return Err(SpatialError::CapacityExceeded);
    }

    Ok(PreparedGridWireRestore {
        pool_id: field.pool_id(),
        pool_epoch: field.pool_epoch(),
        config_hash,
        expected_digest,
        meta,
        open_mask,
        values_bytes,
        back_count,
        portals,
    })
}

/// Infallible publish phase of portable `ChunkedGridField` wire restore (ADR-0007).
///
/// Restores cleanly into the host's local `FieldLayoutSkew` and Tile-CoW page pool!
pub fn publish_grid_wire_restore(
    field: &mut ChunkedGridField<'_>,
    prepared: PreparedGridWireRestore<'_>,
) {
    assert_eq!(
        prepared.pool_id,
        field.pool_id(),
        "foreign PreparedGridWireRestore"
    );
    assert_eq!(
        prepared.pool_epoch,
        field.pool_epoch(),
        "stale PreparedGridWireRestore: field mutated or CoW pool changed after prepare"
    );
    assert_eq!(prepared.config_hash, field.config_hash());

    let cfg = field.config();
    let layers = usize::from(cfg.layers);
    let floors = usize::from(cfg.floors);
    let width = cfg.width();
    let height = cfg.height();

    let mut vr = WireReader::new(prepared.values_bytes);
    let mut linear = 0usize;
    for l in 0..layers {
        let is_static = cfg.is_layer_static(l as u8);
        for f in 0..floors {
            for gy in 0..height {
                for gx in 0..width {
                    let fv = vr.canon_nonneg_f32().expect("pre-validated front float");
                    field.write_front_wire_cell(l, f, gy, gx, fv);
                    if linear < prepared.back_count {
                        let bv = vr.canon_nonneg_f32().expect("pre-validated back float");
                        if !is_static {
                            field.write_back_wire_cell(l, f, gy, gx, bv);
                        }
                    }
                    linear += 1;
                }
            }
        }
    }

    prepared.portals.publish(field);
    field.install_wire_metadata(
        prepared.meta,
        Some(prepared.open_mask),
        prepared.portals.count,
    );
    debug_assert_eq!(
        field.canonical_digest(),
        prepared.expected_digest,
        "grid wire restore digest mismatch"
    );
}

// =========================================================================
// KRISIXCP — TacticalGraphField checkpoint codec (via GraphSnapshot)
// =========================================================================

fn write_graph_checkpoint(
    snap: &GraphSnapshot<'_>,
    w: &mut WireWriter<'_>,
) -> Result<(), SpatialError> {
    if !snap.valid {
        return Err(SpatialError::InvalidField);
    }
    w.hash32(&snap.topology_hash)?;
    w.hash32(&snap.canonical_digest.ok_or(SpatialError::InvalidField)?)?;
    w.u64(snap.revision.0)?;
    w.bool(snap.dirty)?;
    w.bool(snap.slice_in_progress)?;
    w.u64(snap.slice_cursor as u64)?;
    w.u64(snap.slice_edge_cursor as u64)?;
    w.f64_bits(canon_nonneg_f64(snap.slice_w_sum))?;
    w.f64_bits(canon_nonneg_f64(snap.slice_val_sum))?;
    w.bool(snap.slice_any_diff)?;
    w.bool(snap.has_staged_commit)?;
    w.u64(if snap.has_staged_commit {
        snap.staged_completed_tick
    } else {
        u64::MAX
    })?;

    w.count(snap.open_nodes.len())?;
    w.bytes(&snap.open_nodes)?;
    write_layers(snap.layer_params, w)?;
    w.count(snap.edge_weights.len())?;
    for wgt in snap.edge_weights.iter() {
        w.u32(wgt.to_bits())?;
    }
    let val_count = snap.front_values.len();
    let back_count = if snap.has_staged_commit {
        val_count
    } else if snap.slice_in_progress {
        snap.slice_cursor.min(val_count)
    } else {
        0
    };
    w.count(val_count)?;
    w.count(back_count)?;
    for &v in snap.front_values.iter() {
        let uv = UtilityValue::try_new(v).map_err(|_| SpatialError::InvalidField)?;
        w.u32(uv.to_bits())?;
    }
    for &v in &snap.back_values[..back_count] {
        let uv = UtilityValue::try_new(v).map_err(|_| SpatialError::InvalidField)?;
        w.u32(uv.to_bits())?;
    }
    Ok(())
}

/// Exact encoded byte length of a `SectionKind::SPATIAL_GRAPH` checkpoint payload.
pub fn graph_checkpoint_len(snap: &GraphSnapshot<'_>) -> Result<usize, SpatialError> {
    let mut w = WireWriter::sizing();
    write_graph_checkpoint(snap, &mut w)?;
    Ok(w.finish())
}

/// Encode a captured [GraphSnapshot] into `dst` (zero-alloc).
pub fn encode_graph_checkpoint(
    snap: &GraphSnapshot<'_>,
    dst: &mut [u8],
) -> Result<usize, SpatialError> {
    let mut w = WireWriter::writing(dst);
    write_graph_checkpoint(snap, &mut w)?;
    Ok(w.finish())
}

/// Decode a `SectionKind::SPATIAL_GRAPH` payload into `dst` (caller then runs `prepare_restore` + `publish_restore`).
pub fn decode_graph_checkpoint_into(
    payload: &[u8],
    dst: &mut GraphSnapshot<'_>,
) -> Result<(), SpatialError> {
    dst.mark_recycled();
    let mut r = WireReader::new(payload);
    let topology_hash = r.hash32()?;
    let canonical_digest = r.hash32()?;
    let revision = FieldRevision(r.u64()?);
    let dirty = r.bool()?;
    let slice_in_progress = r.bool()?;
    let slice_cursor =
        usize::try_from(r.u64()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    let slice_edge_cursor =
        usize::try_from(r.u64()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    let slice_w_sum = r.f64_bits()?;
    let slice_val_sum = r.f64_bits()?;
    let slice_any_diff = r.bool()?;
    validate_edge_state(
        slice_edge_cursor,
        slice_w_sum,
        slice_val_sum,
        slice_any_diff,
    )?;
    let has_staged_commit = r.bool()?;
    let staged_completed_tick = r.u64()?;
    if (!slice_in_progress && (slice_cursor != 0 || slice_edge_cursor != 0))
        || (slice_in_progress && has_staged_commit)
        || (!has_staged_commit && staged_completed_tick != u64::MAX)
    {
        return Err(SpatialError::InvalidField);
    }

    let node_count = r.count()?;
    if node_count != dst.open_nodes.len() {
        return Err(SpatialError::CapacityExceeded);
    }
    let open_slice = r.take_slice(node_count)?;
    for &b in open_slice {
        if b > 1 {
            return Err(SpatialError::Wire(WireError::InvalidFlags));
        }
    }
    let layer_params = read_layers(&mut r)?;
    if r.count()? != dst.edge_weights.len() {
        return Err(SpatialError::CapacityExceeded);
    }
    for weight in dst.edge_weights.iter_mut() {
        *weight = read_score(&mut r)?;
    }
    let val_count = r.count()?;
    let back_count = r.count()?;
    if val_count != dst.front_values.len() || val_count != dst.back_values.len() {
        return Err(SpatialError::CapacityExceeded);
    }
    let expected_back = if has_staged_commit {
        val_count
    } else if slice_in_progress {
        if slice_cursor >= val_count {
            return Err(SpatialError::InvalidField);
        }
        slice_cursor
    } else {
        0
    };
    if back_count != expected_back {
        return Err(SpatialError::InvalidField);
    }

    dst.open_nodes.copy_from_slice(open_slice);
    for values in [
        &mut dst.front_values[..val_count],
        &mut dst.back_values[..back_count],
    ] {
        for (i, out) in values.iter_mut().enumerate() {
            let value = read_nonnegative(&mut r)?;
            if open_slice[i % node_count] == 0 && value != 0.0 {
                return Err(SpatialError::InvalidField);
            }
            *out = value;
        }
    }
    dst.back_values[back_count..].fill(0.0);
    r.finish()?;

    dst.layer_params = layer_params;
    dst.topology_hash = topology_hash;
    dst.canonical_digest = Some(canonical_digest);
    dst.revision = revision;
    dst.dirty = dirty;
    dst.slice_in_progress = slice_in_progress;
    dst.slice_cursor = slice_cursor;
    dst.slice_edge_cursor = slice_edge_cursor;
    dst.slice_w_sum = slice_w_sum;
    dst.slice_val_sum = slice_val_sum;
    dst.slice_any_diff = slice_any_diff;
    dst.has_staged_commit = has_staged_commit;
    dst.staged_completed_tick = staged_completed_tick;
    dst.valid = true;
    Ok(())
}

// =========================================================================
// KRISIXCP — EqsPool checkpoint codec (via EqsSnapshot)
// =========================================================================

fn write_eqs_checkpoint(
    snap: &EqsSnapshot<'_>,
    w: &mut WireWriter<'_>,
) -> Result<(), SpatialError> {
    if !snap.valid {
        return Err(SpatialError::InvalidField);
    }
    w.hash32(&snap.canonical_digest.ok_or(SpatialError::InvalidField)?)?;
    w.count(snap.max_queries)?;
    w.count(snap.max_top_k)?;
    w.u64(snap.next_query_id)?;
    w.u64(snap.round_robin_after_id)?;
    let active_count = snap.active_count();
    w.count(active_count)?;
    snap.for_each_ordered(active_count, |idx| {
        let s = &snap.slots[idx];
        w.u64(s.id.0)?;
        w.u64(s.agent.0)?;
        w.u32(s.query_tag)?;
        match s.generator {
            EqsGenerator::FullSource => w.u8(0)?,
            EqsGenerator::GridRadius {
                center,
                radius,
                open_only,
            } => {
                w.u8(1)?;
                write_cell(w, center)?;
                w.u16(radius)?;
                w.bool(open_only)?;
            }
            EqsGenerator::GridCylinder {
                center,
                radius,
                floor_min,
                floor_max,
            } => {
                w.u8(3)?;
                write_cell(w, center)?;
                w.u16(radius)?;
                w.u16(floor_min)?;
                w.u16(floor_max)?;
            }
            EqsGenerator::GraphHops {
                root_node,
                max_hops,
            } => {
                w.u8(2)?;
                w.u32(root_node)?;
                w.u16(max_hops)?;
            }
        }
        w.u8(s.status as u8)?;
        w.u64(s.source_id.0)?;
        w.u64(s.source_revision.0)?;
        w.u64(s.wire_cursor())?;
        if let Some(cell) = s.next_cell {
            write_cell(w, cell)?;
        }
        w.u16(s.top_k_cap)?;
        w.u16(s.top_k_len)?;
        w.u16(s.restarts_used)?;
        match s.restart_policy {
            EqsRestartPolicy::RestartOnChange { max_restarts } => {
                w.u8(0)?;
                w.u16(max_restarts)?;
            }
            EqsRestartPolicy::FailOnChange => w.u8(1)?,
        }
        w.u64(s.deadline.0)?;
        w.u64(s.completed_at_tick.0)?;
        if s.status == EqsStatus::Ready {
            w.bool(s.visible)?;
        }
        let base = idx * snap.max_top_k;
        for res in &snap.results[base..base + usize::from(s.top_k_len)] {
            w.target(res.target)?;
            w.u32(res.score.to_bits())?;
        }
        Ok(())
    })
}

/// Exact encoded byte length of a `SectionKind::SPATIAL_EQS` checkpoint payload.
pub fn eqs_checkpoint_len(snap: &EqsSnapshot<'_>) -> Result<usize, SpatialError> {
    let mut w = WireWriter::sizing();
    write_eqs_checkpoint(snap, &mut w)?;
    Ok(w.finish())
}

/// Encode a captured [EqsSnapshot] into `dst` (zero-alloc).
pub fn encode_eqs_checkpoint(
    snap: &EqsSnapshot<'_>,
    dst: &mut [u8],
) -> Result<usize, SpatialError> {
    let mut w = WireWriter::writing(dst);
    write_eqs_checkpoint(snap, &mut w)?;
    Ok(w.finish())
}

/// Decode a `SectionKind::SPATIAL_EQS` payload into `dst` (caller then runs `prepare_restore` + `publish_restore`).
pub fn decode_eqs_checkpoint_into(
    payload: &[u8],
    dst: &mut EqsSnapshot<'_>,
) -> Result<(), SpatialError> {
    dst.mark_recycled();
    let mut r = WireReader::new(payload);
    let canonical_digest = r.hash32()?;
    let max_queries = r.count()?;
    let max_top_k = r.count()?;
    let next_query_id = r.u64()?;
    let round_robin_after_id = r.u64()?;
    let active_count = r.count()?;

    if max_queries != dst.max_queries
        || max_top_k != dst.max_top_k
        || active_count > dst.max_queries
    {
        return Err(SpatialError::CapacityExceeded);
    }
    if round_robin_after_id >= next_query_id {
        return Err(SpatialError::InvalidField);
    }
    dst.slots.fill(EqsQuerySlot::default());
    dst.results.fill(EqsResult::default());

    let mut prev_id = 0u64;
    for slot_idx in 0..active_count {
        let id = EqsQueryId(r.u64()?);
        if id.0 == 0 || id.0 >= next_query_id || id.0 <= prev_id {
            return Err(SpatialError::InvalidField);
        }
        prev_id = id.0;
        let agent = AgentId(r.u64()?);
        let query_tag = r.u32()?;
        let generator = match r.u8()? {
            0 => EqsGenerator::FullSource,
            1 => EqsGenerator::GridRadius {
                center: read_cell(&mut r)?,
                radius: r.u16()?,
                open_only: r.bool()?,
            },
            3 => EqsGenerator::GridCylinder {
                center: read_cell(&mut r)?,
                radius: r.u16()?,
                floor_min: r.u16()?,
                floor_max: r.u16()?,
            },
            2 => EqsGenerator::GraphHops {
                root_node: r.u32()?,
                max_hops: r.u16()?,
            },
            _ => return Err(WireError::InvalidFlags.into()),
        };
        let status = match r.u8()? {
            0 => EqsStatus::InProgress,
            1 => EqsStatus::Ready,
            2 => EqsStatus::Stale,
            3 => EqsStatus::Failed,
            _ => return Err(SpatialError::Wire(WireError::InvalidFlags)),
        };
        let source_id = FieldSourceId(r.u64()?);
        let source_revision = FieldRevision(r.u64()?);
        let raw = r.u64()?;
        let cursor = usize::try_from(raw & !EqsQuerySlot::HAS_NEXT_CELL)
            .map_err(|_| SpatialError::Wire(WireError::Overflow))?;
        let next_cell = if raw & EqsQuerySlot::HAS_NEXT_CELL != 0 {
            Some(read_cell(&mut r)?)
        } else {
            None
        };
        let top_k_cap = r.u16()?;
        let top_k_len = r.u16()?;
        let restarts_used = r.u16()?;
        let restart_policy = match r.u8()? {
            0 => EqsRestartPolicy::RestartOnChange {
                max_restarts: r.u16()?,
            },
            1 => EqsRestartPolicy::FailOnChange,
            _ => return Err(SpatialError::Wire(WireError::InvalidFlags)),
        };
        let deadline = Tick(r.u64()?);
        let completed_at_tick = Tick(r.u64()?);
        dst.slots[slot_idx] = EqsQuerySlot {
            active: true,
            query_tag,
            generator,
            id,
            agent,
            status,
            source_id,
            source_revision,
            cursor,
            next_cell,
            needs_grid_bind: false,
            top_k_cap,
            top_k_len,
            restarts_used,
            restart_policy,
            deadline,
            completed_at_tick,
            visible: status == EqsStatus::Ready && r.bool()?,
        };
        dst.slots[slot_idx].validate(max_top_k)?;
        let base = slot_idx * max_top_k;
        let items = &mut dst.results[base..base + usize::from(top_k_len)];
        for item in &mut *items {
            *item = EqsResult {
                target: r.target()?,
                score: read_utility(&mut r)?,
            };
        }
        validate_finalists(generator, items)?;
    }
    r.finish()?;

    dst.next_query_id = next_query_id;
    dst.round_robin_after_id = round_robin_after_id;
    dst.canonical_digest = Some(canonical_digest);
    dst.valid = true;
    Ok(())
}

// =========================================================================
// KRISIXDL — logical grid tiles, independent of physical page placement
// =========================================================================

const MASK_CHANGED: u8 = 1;
const PORTALS_CHANGED: u8 = 2;

fn write_dirty_tiles(
    base: &GridSnapshot<'_>,
    target: &ChunkedGridField<'_>,
    back: bool,
    w: &mut WireWriter<'_>,
    sizing: bool,
) -> Result<u32, SpatialError> {
    let cfg = target.config();
    let tiles = cfg.total_tiles()?;
    let total = tiles * cfg.tile_cells();
    let old_count = base.metadata().back_count(total);
    let new_count = target.metadata().back_count(total);
    let same_origin = target.origin_chunk() == (base.origin_chunk_x, base.origin_chunk_y);
    w.u32(0)?;
    // GridConfig requires at least two pages per tile and fewer than u32::MAX pages.
    let mut dirty = 0u32;
    for ti in 0..tiles {
        let len = if back {
            cfg.tile_prefix(ti, new_count)
        } else {
            cfg.tile_cells()
        };
        if len == 0 {
            break;
        }
        let page = target.wire_tile_page(ti, back);
        let old_page = cfg.logical_tile_page(&base.front_pages, &base.back_pages, ti, back);
        let covered = !back || len <= cfg.tile_prefix(ti, old_count);
        if covered && same_origin && page == old_page {
            continue;
        }
        let current = target.wire_page(page);
        if covered {
            let old = target.wire_page(old_page);
            if current[..len].iter().zip(old).all(|(&a, &b)| {
                grid::canon_nonneg_f32(a).to_bits() == grid::canon_nonneg_f32(b).to_bits()
            }) {
                continue;
            }
        }
        dirty += 1;
        w.u32(ti as u32)?;
        if sizing {
            continue;
        }
        for &v in &current[..len] {
            w.f32_bits(grid::canon_nonneg_f32(v))?;
        }
        for _ in len..cfg.tile_cells() {
            w.u32(0)?;
        }
    }
    Ok(dirty)
}

fn write_grid_delta(
    base: &GridSnapshot<'_>,
    target: &ChunkedGridField<'_>,
    mut out: Option<&mut [u8]>,
) -> Result<usize, SpatialError> {
    if !base.valid
        || base.owner_pool_id != Some(target.pool_id())
        || base.config_hash != target.config_hash()
    {
        return Err(SpatialError::InvalidField);
    }
    let cfg = target.config();
    let meta = target.metadata();
    let sizing = out.is_none();
    let mut w = out
        .as_deref_mut()
        .map_or_else(WireWriter::sizing, WireWriter::writing);
    w.hash32(&target.config_hash())?;
    if !sizing {
        w.hash32(&target.snapshot_digest(base))?;
        w.hash32(&target.canonical_digest())?;
    } else {
        w.bytes(&[0; 64])?;
    }
    w.u64(meta.revision.0)?;
    w.i32(meta.origin.0)?;
    w.i32(meta.origin.1)?;
    w.bool(meta.dirty)?;
    w.bool(meta.slice_in_progress)?;
    w.u64(meta.slice_cursor as u64)?;
    w.bool(meta.has_staged_commit)?;
    w.u64(meta.staged_completed_tick)?;
    let total = cfg.total_tiles()? * cfg.tile_cells();
    w.u64(meta.back_count(total) as u64)?;
    write_portal_progress(&mut w, meta, total)?;
    let mask = target.open_mask_slice();
    let portals = target.portals_slice();
    let mask_changed = &base.open_mask[..mask.len()] != mask;
    let portals_changed = &base.portals[..base.portal_count] != portals;
    w.u8(u8::from(mask_changed) | (u8::from(portals_changed) << 1))?;
    if mask_changed {
        w.bytes(mask)?;
    }
    if portals_changed {
        write_portals(portals, &mut w)?;
    }
    let front_offset = w.pos();
    let front = write_dirty_tiles(base, target, false, &mut w, sizing)?;
    let back_offset = w.pos();
    let back = write_dirty_tiles(base, target, true, &mut w, sizing)?;
    let len = w.finish();
    if let Some(dst) = out {
        // Backfill the reserved counts without scanning either tile set again.
        WireWriter::writing(&mut dst[front_offset..]).u32(front)?;
        WireWriter::writing(&mut dst[back_offset..]).u32(back)?;
        Ok(len)
    } else {
        // Sizing counted the tile indices but skipped the fixed-width cell data.
        (front as usize + back as usize)
            .checked_mul(cfg.tile_cells() * 4)
            .and_then(|bytes| len.checked_add(bytes))
            .ok_or(WireError::Overflow.into())
    }
}

/// Exact SPATIAL_GRID delta size. The base must be a live snapshot of the target pool.
pub fn grid_delta_len(
    base: &GridSnapshot<'_>,
    target: &ChunkedGridField<'_>,
) -> Result<usize, SpatialError> {
    write_grid_delta(base, target, None)
}

/// Encode a portable KRISIXDL grid payload. A cached snapshot digest avoids rehashing the base.
pub fn encode_grid_delta(
    base: &GridSnapshot<'_>,
    target: &ChunkedGridField<'_>,
    out: &mut [u8],
) -> Result<usize, SpatialError> {
    write_grid_delta(base, target, Some(out))
}

#[derive(Debug, Clone, Copy)]
struct DirtyTiles<'a> {
    bytes: &'a [u8],
    stride: usize,
}

impl<'a> DirtyTiles<'a> {
    fn read(
        r: &mut WireReader<'a>,
        field: &ChunkedGridField<'_>,
        back: bool,
        valid_cells: usize,
        cow_needed: &mut usize,
    ) -> Result<Self, SpatialError> {
        let cfg = field.config();
        let tiles = cfg.total_tiles()?;
        let old_count = field.metadata().back_count(tiles * cfg.tile_cells());
        let count = r.count()?;
        if count > tiles {
            return Err(SpatialError::InvalidField);
        }
        let stride = 4 + cfg.tile_cells() * 4;
        let bytes = r.take_slice(count.checked_mul(stride).ok_or(WireError::Overflow)?)?;
        let dirty = Self { bytes, stride };
        let mut previous = None;
        for (ti, values) in dirty.entries() {
            if ti >= tiles || previous.is_some_and(|prev| prev >= ti) {
                return Err(SpatialError::InvalidField);
            }
            previous = Some(ti);
            let len = cfg.tile_prefix(ti, valid_cells);
            if len == 0 || values[len * 4..].iter().any(|&v| v != 0) {
                return Err(SpatialError::InvalidField);
            }
            // New back cells have no logical base, even when stale physical
            // bytes happen to match. They must be sent explicitly.
            let mut changed = back && len > cfg.tile_prefix(ti, old_count);
            let base = field.wire_page(field.wire_tile_page(ti, back));
            let mut cells = WireReader::new(values);
            for &old in &base[..len] {
                let new = read_nonnegative(&mut cells)?;
                changed |= new.to_bits() != grid::canon_nonneg_f32(old).to_bits();
            }
            if !changed {
                return Err(SpatialError::InvalidField);
            }
            if !back || !cfg.is_static_tile(ti) {
                *cow_needed += usize::from(field.wire_tile_shared(ti, back));
            }
        }
        Ok(dirty)
    }

    fn entries(self) -> impl Iterator<Item = (usize, &'a [u8])> + Clone {
        self.bytes.chunks_exact(self.stride).map(|entry| {
            let mut r = WireReader::new(entry);
            let index = r.u32().expect("fixed-width tile header");
            (index as usize, &entry[r.pos()..])
        })
    }

    fn publish(self, field: &mut ChunkedGridField<'_>, back: bool) {
        let cfg = field.config();
        for (ti, bytes) in self.entries() {
            if back && cfg.is_static_tile(ti) {
                continue;
            }
            let mut cells = WireReader::new(bytes);
            for v in field.wire_tile_mut(ti, back) {
                *v = cells.f32_bits().expect("pre-validated tile cell");
            }
        }
    }
}

/// Validated, borrowed grid delta. Publish once against the unchanged receiver.
#[derive(Debug)]
pub struct PreparedGridDeltaRestore<'a> {
    pool_id: u64,
    pool_epoch: u64,
    config_hash: [u8; 32],
    target_digest: [u8; 32],
    meta: GridMetadata,
    mask: Option<&'a [u8]>,
    portals: Option<WirePortals<'a>>,
    front: DirtyTiles<'a>,
    back: DirtyTiles<'a>,
}

fn overlay_cell(
    patch: Option<&[u8]>,
    original: &[f32],
    local: usize,
    wall: bool,
) -> Result<[u8; 4], SpatialError> {
    let bytes = match patch {
        Some(tile) => tile.as_chunks::<4>().0[local],
        None => grid::canon_nonneg_f32(original[local]).to_le_bytes(),
    };
    if wall && bytes != [0; 4] {
        return Err(SpatialError::InvalidField);
    }
    Ok(bytes)
}

impl PreparedGridDeltaRestore<'_> {
    fn verify_digest(&self, field: &ChunkedGridField<'_>) -> Result<(), SpatialError> {
        let cfg = field.config();
        let cols = usize::from(cfg.chunks_x);
        let cs = usize::from(cfg.chunk_size);
        let tiles = cfg.total_tiles()?;
        let total = tiles * cfg.tile_cells();
        let base_back = field.metadata().back_count(total);
        let target_back = self.meta.back_count(total);
        let mask = self.mask.unwrap_or_else(|| field.open_mask_slice());
        let mut h = self.meta.hasher(&self.config_hash, mask, total);
        let mut front = self.front.entries().peekable();
        let mut back = self.back.entries().peekable();
        let mut linear = 0;
        // Rewind just the current chunk row for each local scanline. Both cursors
        // advance in tile order, with constant space and no per-cell searches.
        for row in (0..tiles).step_by(cols) {
            let is_static = cfg.is_static_tile(row);
            let row_front = front.clone();
            let row_back = back.clone();
            for ly in 0..cs {
                front = row_front.clone();
                back = row_back.clone();
                for ti in row..row + cols {
                    let f = front.next_if(|&(idx, _)| idx == ti).map(|(_, v)| v);
                    let b = back.next_if(|&(idx, _)| idx == ti).map(|(_, v)| v);
                    let old_f = field.wire_page(field.wire_tile_page(ti, false));
                    let old_b = field.wire_page(field.wire_tile_page(ti, true));
                    for local in ly * cs..(ly + 1) * cs {
                        let wall = mask[linear % mask.len()] == 0;
                        let front_cell = overlay_cell(f, old_f, local, wall)?;
                        h.update(&front_cell);
                        if linear < target_back {
                            if b.is_none() && linear >= base_back {
                                // Physical bytes beyond the old prefix are not logical state.
                                return Err(SpatialError::InvalidField);
                            }
                            let back_cell = overlay_cell(b, old_b, local, wall)?;
                            // A missing patch inherits the base's logical back. Check
                            // it too, since the target front may have changed.
                            if is_static && back_cell != front_cell {
                                return Err(SpatialError::InvalidField);
                            }
                            h.update(&back_cell);
                        }
                        linear += 1;
                    }
                }
            }
        }
        if let Some(portals) = self.portals {
            hash_grid_portals(
                &mut h,
                &cfg,
                self.meta,
                mask,
                portals.count,
                portals.entries(),
            )?;
        } else {
            let portals = field.portals_slice();
            hash_grid_portals(
                &mut h,
                &cfg,
                self.meta,
                mask,
                portals.len(),
                portals.iter().copied().map(Ok),
            )?;
        }
        if h.finalize() != self.target_digest {
            return Err(SpatialError::InvalidField);
        }
        Ok(())
    }
}

/// Validate the base, effective target state and exact shared-page headroom without mutation.
pub fn prepare_grid_delta_restore<'a>(
    field: &ChunkedGridField<'_>,
    payload: &'a [u8],
) -> Result<PreparedGridDeltaRestore<'a>, SpatialError> {
    let mut r = WireReader::new(payload);
    let cfg = field.config();
    let config_hash = r.hash32()?;
    let base_digest = r.hash32()?;
    let target_digest = r.hash32()?;
    if config_hash != field.config_hash() || base_digest != field.canonical_digest() {
        return Err(SpatialError::InvalidField);
    }
    let mut meta = GridMetadata {
        revision: FieldRevision(r.u64()?),
        origin: (r.i32()?, r.i32()?),
        dirty: r.bool()?,
        slice_in_progress: r.bool()?,
        slice_cursor: usize::try_from(r.u64()?).map_err(|_| WireError::Overflow)?,
        portal_cursor: 0,
        portal_net: 0.0,
        has_staged_commit: r.bool()?,
        staged_completed_tick: r.u64()?,
    };
    let back_count = usize::try_from(r.u64()?).map_err(|_| WireError::Overflow)?;
    read_grid_progress(&mut r, &cfg, &mut meta, back_count)?;
    let flags = r.u8()?;
    if flags & !(MASK_CHANGED | PORTALS_CHANGED) != 0 {
        return Err(WireError::InvalidFlags.into());
    }
    let mask = (flags & MASK_CHANGED != 0)
        .then(|| read_mask(&mut r, field.open_mask_slice().len()))
        .transpose()?;
    let portals = (flags & PORTALS_CHANGED != 0)
        .then(|| WirePortals::read(&mut r, &cfg))
        .transpose()?;
    let mut needed = 0;
    let total = cfg.total_tiles()? * cfg.tile_cells();
    let front = DirtyTiles::read(&mut r, field, false, total, &mut needed)?;
    let back = DirtyTiles::read(&mut r, field, true, back_count, &mut needed)?;
    r.finish()?;
    let prepared = PreparedGridDeltaRestore {
        pool_id: field.pool_id(),
        pool_epoch: field.pool_epoch(),
        config_hash,
        target_digest,
        meta,
        mask,
        portals,
        front,
        back,
    };
    prepared.verify_digest(field)?;
    if !field.has_free_cow_pages(needed) {
        return Err(SpatialError::CapacityExceeded);
    }
    Ok(prepared)
}

/// Apply only the verified dirty tiles, metadata and changed mask or portals.
///
/// # Panics
/// Panics if the token belongs to another grid or the receiver changed after preparation.
pub fn publish_grid_delta_restore(
    field: &mut ChunkedGridField<'_>,
    prepared: PreparedGridDeltaRestore<'_>,
) {
    assert_eq!(
        prepared.pool_id,
        field.pool_id(),
        "foreign grid delta token"
    );
    assert_eq!(
        prepared.pool_epoch,
        field.pool_epoch(),
        "stale grid delta token"
    );
    assert_eq!(prepared.config_hash, field.config_hash());
    prepared.front.publish(field, false);
    prepared.back.publish(field, true);
    let portal_count = if let Some(portals) = prepared.portals {
        portals.publish(field);
        portals.count
    } else {
        field.portals_slice().len()
    };
    field.install_wire_metadata(prepared.meta, prepared.mask, portal_count);
    debug_assert_eq!(field.canonical_digest(), prepared.target_digest);
}

// KRISIXCP — SPATIAL_FLOW_FIELD. Counts are bounded by the logical
// configuration. No back cells or frontier bytes exist for an inactive pass.

/// Envelope kind for the flow checkpoint payload, with [SPATIAL_SCHEMA_VERSION].
pub const FLOW_CHECKPOINT_KIND: krisix::wire::SectionKind =
    krisix::wire::SectionKind::SPATIAL_FLOW_FIELD;

/// Exact payload size for the current logical state, excluding the envelope.
pub fn flow_checkpoint_len(field: &FlowField<'_>) -> Result<usize, SpatialError> {
    let m = field.view().meta();
    // Two hashes, three revisions, status, completion tick, active cell,
    // incoming cursor and two table counts, then the logical arrays.
    let header = 64 + 24 + 1 + 8 + 4 + 2 + 4 + 8 + 8 * m.goals as usize + 10 * m.portals as usize;
    field
        .config()
        .total_cells()?
        .checked_mul(if m.status.has_back() { 28 } else { 14 })
        .and_then(|n| n.checked_add(header))
        .ok_or(WireError::Overflow.into())
}

/// Encode a layout-independent flow checkpoint into caller storage.
pub fn encode_flow_checkpoint(
    field: &FlowField<'_>,
    dst: &mut [u8],
) -> Result<usize, SpatialError> {
    if dst.len() < flow_checkpoint_len(field)? {
        return Err(WireError::OutOfBounds.into());
    }
    let mut w = WireWriter::writing(dst);
    w.hash32(&field.config_hash())?;
    w.hash32(&field.canonical_digest())?;
    flow::emit_body(&field.view(), |bytes| w.bytes(bytes))?;
    Ok(w.finish())
}

#[derive(Debug)]
struct WireFlow<'a> {
    meta: FlowMeta,
    goals: &'a [[u8; 8]],
    portals: &'a [[u8; 10]],
    terrain: &'a [u8],
    search: &'a [u8],
    front: &'a [[u8; 13]],
    back: &'a [[u8; 13]],
}
impl FlowView for WireFlow<'_> {
    fn meta(&self) -> FlowMeta {
        self.meta
    }
    fn terrain(&self) -> &[u8] {
        self.terrain
    }
    fn search(&self) -> &[u8] {
        self.search
    }
    fn goal(&self, i: usize) -> (u32, u32) {
        let [a0, a1, a2, a3, b0, b1, b2, b3] = self.goals[i];
        (
            u32::from_le_bytes([a0, a1, a2, a3]),
            u32::from_le_bytes([b0, b1, b2, b3]),
        )
    }
    fn portal(&self, i: usize) -> FlowLink {
        let [f0, f1, f2, f3, t0, t1, t2, t3, c0, c1] = self.portals[i];
        FlowLink {
            from: u32::from_le_bytes([f0, f1, f2, f3]),
            to: u32::from_le_bytes([t0, t1, t2, t3]),
            cost: u16::from_le_bytes([c0, c1]),
        }
    }
    fn cell(&self, i: u32, back: bool) -> FlowCell {
        let [c0, c1, c2, c3, c4, c5, c6, c7, s0, s1, s2, s3, kind] = if back {
            self.back[i as usize]
        } else {
            self.front[i as usize]
        };
        FlowCell {
            cost: u64::from_le_bytes([c0, c1, c2, c3, c4, c5, c6, c7]),
            succ: u32::from_le_bytes([s0, s1, s2, s3]),
            kind,
        }
    }
}

/// Immutable validated flow payload bound to the destination pool and epoch.
#[derive(Debug)]
pub struct PreparedFlowWireRestore<'a> {
    token: (u64, u64),
    view: WireFlow<'a>,
}

/// Check all logical fields, digest and required CoW headroom before publication.
pub fn prepare_flow_wire_restore<'a>(
    field: &FlowField<'_>,
    payload: &'a [u8],
) -> Result<PreparedFlowWireRestore<'a>, SpatialError> {
    let mut r = WireReader::new(payload);
    let hash = r.hash32()?;
    let expected = r.hash32()?;
    if hash != field.config_hash() {
        return Err(SpatialError::InvalidField);
    }
    let meta = FlowMeta {
        topology: FieldRevision(r.u64()?),
        published: FieldRevision(r.u64()?),
        revision: FieldRevision(r.u64()?),
        status: match r.u8()? {
            0 => FlowStatus::Clean,
            1 => FlowStatus::Dirty,
            2 => FlowStatus::Searching,
            3 => FlowStatus::StagedForNextTick,
            _ => return Err(WireError::InvalidFlags.into()),
        },
        completed: r.u64()?,
        active: r.u32()?,
        cursor: r.u16()?,
        goals: r.u16()?,
        portals: r.u16()?,
        origin_chunk_x: r.i32()?,
        origin_chunk_y: r.i32()?,
    };
    let c = field.config();
    let n = c.total_cells()?;
    if meta.goals > c.max_goals || meta.portals > c.max_portals {
        return Err(SpatialError::InvalidField);
    }
    let values = n.checked_mul(13).ok_or(WireError::Overflow)?;
    let view = WireFlow {
        meta,
        goals: r.take_slice(meta.goals as usize * 8)?.as_chunks().0,
        portals: r.take_slice(meta.portals as usize * 10)?.as_chunks().0,
        terrain: r.take_slice(n)?,
        search: r.take_slice(if meta.status.has_back() { n } else { 0 })?,
        front: r.take_slice(values)?.as_chunks().0,
        back: r
            .take_slice(if meta.status.has_back() { values } else { 0 })?
            .as_chunks()
            .0,
    };
    r.finish()?;
    if flow::digest(&hash, &view) != expected {
        return Err(SpatialError::InvalidField);
    }
    let token = field.prepare_wire(&view)?;
    Ok(PreparedFlowWireRestore { token, view })
}

/// Install the prepared logical state and rebuild the heap. Panics before mutation
/// if the token is stale or belongs to another field.
pub fn publish_flow_wire_restore(field: &mut FlowField<'_>, prepared: PreparedFlowWireRestore<'_>) {
    field.install_wire(prepared.token, &prepared.view);
}

/// Single-runtime `SPATIAL_GRID` wire restore convenience (`prepare_grid_wire_restore` then
/// `publish_grid_wire_restore`).
pub fn restore_grid_wire(
    field: &mut ChunkedGridField<'_>,
    payload: &[u8],
) -> Result<(), SpatialError> {
    let prepared = prepare_grid_wire_restore(field, payload)?;
    publish_grid_wire_restore(field, prepared);
    Ok(())
}

/// Single-runtime `KRISIXDL` grid delta restore convenience (`prepare_grid_delta_restore` then
/// `publish_grid_delta_restore`).
pub fn restore_grid_delta(
    field: &mut ChunkedGridField<'_>,
    payload: &[u8],
) -> Result<(), SpatialError> {
    let prepared = prepare_grid_delta_restore(field, payload)?;
    publish_grid_delta_restore(field, prepared);
    Ok(())
}

/// Single-runtime `SPATIAL_FLOW_FIELD` wire restore convenience (`prepare_flow_wire_restore` then
/// `publish_flow_wire_restore`).
pub fn restore_flow_wire(field: &mut FlowField<'_>, payload: &[u8]) -> Result<(), SpatialError> {
    let prepared = prepare_flow_wire_restore(field, payload)?;
    publish_flow_wire_restore(field, prepared);
    Ok(())
}

/// Encode a `SPATIAL_GRID` config payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_grid_config_owned(cfg: &GridConfig) -> Result<Vec<u8>, SpatialError> {
    let len = grid_config_payload_len(cfg)?;
    let mut buf = vec![0u8; len];
    let written = encode_grid_config(cfg, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

/// Encode a `SPATIAL_GRID` checkpoint payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_grid_checkpoint_owned(field: &ChunkedGridField<'_>) -> Result<Vec<u8>, SpatialError> {
    let len = grid_checkpoint_len(field)?;
    let mut buf = vec![0u8; len];
    let written = encode_grid_checkpoint(field, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

/// Encode a `KRISIXDL` `SPATIAL_GRID` delta payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_grid_delta_owned(
    base: &GridSnapshot<'_>,
    target: &ChunkedGridField<'_>,
) -> Result<Vec<u8>, SpatialError> {
    let len = grid_delta_len(base, target)?;
    let mut buf = vec![0u8; len];
    let written = encode_grid_delta(base, target, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

/// Encode a `SPATIAL_GRAPH` checkpoint payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_graph_checkpoint_owned(snap: &GraphSnapshot<'_>) -> Result<Vec<u8>, SpatialError> {
    let len = graph_checkpoint_len(snap)?;
    let mut buf = vec![0u8; len];
    let written = encode_graph_checkpoint(snap, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

/// Encode a `SPATIAL_EQS` checkpoint payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_eqs_checkpoint_owned(snap: &EqsSnapshot<'_>) -> Result<Vec<u8>, SpatialError> {
    let len = eqs_checkpoint_len(snap)?;
    let mut buf = vec![0u8; len];
    let written = encode_eqs_checkpoint(snap, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

/// Encode a `SPATIAL_FLOW_FIELD` checkpoint payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_flow_checkpoint_owned(field: &FlowField<'_>) -> Result<Vec<u8>, SpatialError> {
    let len = flow_checkpoint_len(field)?;
    let mut buf = vec![0u8; len];
    let written = encode_flow_checkpoint(field, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_floats_distinguish_invalid_values_from_truncation() {
        for value in [-0.0, f32::from_bits(1), -1.0, f32::INFINITY, f32::NAN] {
            let bytes = value.to_le_bytes();
            assert_eq!(
                read_utility(&mut WireReader::new(&bytes)),
                Err(SpatialError::InvalidField)
            );
        }
        let bytes = 2.0f32.to_le_bytes();
        assert_eq!(
            read_score(&mut WireReader::new(&bytes)),
            Err(SpatialError::InvalidField)
        );
        assert_eq!(
            read_utility(&mut WireReader::new(&bytes)).unwrap().get(),
            2.0
        );
        assert_eq!(
            read_score(&mut WireReader::new(&bytes[..3])),
            Err(SpatialError::Wire(WireError::OutOfBounds))
        );
    }
}
