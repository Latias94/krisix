//! Frozen v1 wire section codecs for Spatial configs (`KRISIXBN v1`) and portable checkpoints
//! (`KRISIXCP v1`) across `ChunkedGridField`, `TacticalGraphField`, and `EqsPool` (ADR-0007..0009).
//!
//! Pure `#![no_std]` and zero-allocation. Strictly excludes `FieldLayoutSkew`, physical Tile-CoW
//! page indices, `pool_id`, and `cow_copy_count` so checkpoints restore bit-exact across arbitrary
//! memory layouts and ISAs.

use core::cmp::Ordering;

use krisix::{
    identity::{AgentId, CellKey, SlotId, TargetKey},
    score::{NormalizedScore, UtilityValue},
    snapshot::CanonicalHasher,
    tick::Tick,
    wire::WireError,
};

use crate::{
    EqsQueryId, EqsStatus, FieldLayoutSkew, FieldRevision, SpatialError, UpdatePolicy,
    eqs::{EqsRestartPolicy, EqsResult, EqsSlotState, EqsSnapshot},
    graph::{GraphSnapshot, canon_nonneg_f32, canon_signed_f32},
    grid::{ChunkedGridField, FloorPortal, GridConfig},
};

/// Frozen spatial wire schema version for `SPATIAL_GRID`, `SPATIAL_GRAPH`, and `SPATIAL_EQS`.
pub const SPATIAL_SCHEMA_VERSION: u16 = 1;

struct ByteWriter<'a> {
    dst: Option<&'a mut [u8]>,
    pos: usize,
}

impl<'a> ByteWriter<'a> {
    fn sizing() -> Self {
        Self { dst: None, pos: 0 }
    }
    fn writing(dst: &'a mut [u8]) -> Self {
        Self {
            dst: Some(dst),
            pos: 0,
        }
    }
    fn bytes(&mut self, src: &[u8]) -> Result<(), SpatialError> {
        let end = self
            .pos
            .checked_add(src.len())
            .ok_or(SpatialError::Wire(WireError::Overflow))?;
        if let Some(dst) = self.dst.as_deref_mut() {
            let s = dst
                .get_mut(self.pos..end)
                .ok_or(SpatialError::Wire(WireError::OutOfBounds))?;
            s.copy_from_slice(src);
        }
        self.pos = end;
        Ok(())
    }
    fn u8(&mut self, v: u8) -> Result<(), SpatialError> {
        self.bytes(&[v])
    }
    fn bool(&mut self, v: bool) -> Result<(), SpatialError> {
        self.u8(u8::from(v))
    }
    fn u16(&mut self, v: u16) -> Result<(), SpatialError> {
        self.bytes(&v.to_le_bytes())
    }
    fn u32(&mut self, v: u32) -> Result<(), SpatialError> {
        self.bytes(&v.to_le_bytes())
    }
    fn i32(&mut self, v: i32) -> Result<(), SpatialError> {
        self.bytes(&v.to_le_bytes())
    }
    fn u64(&mut self, v: u64) -> Result<(), SpatialError> {
        self.bytes(&v.to_le_bytes())
    }
    fn cell(&mut self, c: CellKey) -> Result<(), SpatialError> {
        self.i32(c.chunk_x)?;
        self.i32(c.chunk_y)?;
        self.u16(c.floor)?;
        self.u16(c.local_x)?;
        self.u16(c.local_y)
    }
    fn target(&mut self, tk: TargetKey) -> Result<(), SpatialError> {
        match tk {
            TargetKey::None => self.u8(0),
            TargetKey::Entity(id) => {
                self.u8(1)?;
                self.u64(id)
            }
            TargetKey::Cell(c) => {
                self.u8(2)?;
                self.cell(c)
            }
            TargetKey::Slot(s) => {
                self.u8(3)?;
                self.u32(s.0)
            }
        }
    }
}

struct ByteReader<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }
    fn take<const N: usize>(&mut self) -> Result<[u8; N], SpatialError> {
        let end = self
            .pos
            .checked_add(N)
            .ok_or(SpatialError::Wire(WireError::Overflow))?;
        let slice = self
            .src
            .get(self.pos..end)
            .ok_or(SpatialError::Wire(WireError::OutOfBounds))?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        self.pos = end;
        Ok(out)
    }
    fn take_slice(&mut self, len: usize) -> Result<&'a [u8], SpatialError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(SpatialError::Wire(WireError::Overflow))?;
        let slice = self
            .src
            .get(self.pos..end)
            .ok_or(SpatialError::Wire(WireError::OutOfBounds))?;
        self.pos = end;
        Ok(slice)
    }
    fn ensure_eof(&self) -> Result<(), SpatialError> {
        if self.pos == self.src.len() {
            Ok(())
        } else {
            Err(SpatialError::Wire(WireError::OutOfBounds))
        }
    }
    fn u8(&mut self) -> Result<u8, SpatialError> {
        Ok(self.take::<1>()?[0])
    }
    fn bool(&mut self) -> Result<bool, SpatialError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(SpatialError::Wire(WireError::InvalidFlags)),
        }
    }
    fn u16(&mut self) -> Result<u16, SpatialError> {
        Ok(u16::from_le_bytes(self.take::<2>()?))
    }
    fn u32(&mut self) -> Result<u32, SpatialError> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }
    fn i32(&mut self) -> Result<i32, SpatialError> {
        Ok(i32::from_le_bytes(self.take::<4>()?))
    }
    fn u64(&mut self) -> Result<u64, SpatialError> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }
    fn canon_nonneg_f32(&mut self) -> Result<f32, SpatialError> {
        let bits = self.u32()?;
        let uv =
            UtilityValue::try_new(f32::from_bits(bits)).map_err(|_| SpatialError::InvalidField)?;
        if uv.to_bits() != bits {
            return Err(SpatialError::InvalidField);
        }
        Ok(uv.get())
    }
    fn score(&mut self) -> Result<NormalizedScore, SpatialError> {
        let bits = self.u32()?;
        let s = NormalizedScore::try_new(f32::from_bits(bits))
            .map_err(|_| SpatialError::InvalidField)?;
        if s.to_bits() != bits {
            return Err(SpatialError::InvalidField);
        }
        Ok(s)
    }
    fn utility(&mut self) -> Result<UtilityValue, SpatialError> {
        let bits = self.u32()?;
        let u =
            UtilityValue::try_new(f32::from_bits(bits)).map_err(|_| SpatialError::InvalidField)?;
        if u.to_bits() != bits {
            return Err(SpatialError::InvalidField);
        }
        Ok(u)
    }
    fn cell(&mut self) -> Result<CellKey, SpatialError> {
        Ok(CellKey {
            chunk_x: self.i32()?,
            chunk_y: self.i32()?,
            floor: self.u16()?,
            local_x: self.u16()?,
            local_y: self.u16()?,
        })
    }
    fn target(&mut self) -> Result<TargetKey, SpatialError> {
        match self.u8()? {
            0 => Ok(TargetKey::None),
            1 => Ok(TargetKey::Entity(self.u64()?)),
            2 => Ok(TargetKey::Cell(self.cell()?)),
            3 => Ok(TargetKey::Slot(SlotId(self.u32()?))),
            _ => Err(SpatialError::Wire(WireError::InvalidFlags)),
        }
    }
}

// =========================================================================
// KRISIXBN v1 — Portable GridConfig (excludes FieldLayoutSkew & tile_pool_pages!)
// =========================================================================

fn write_grid_config(cfg: &GridConfig, w: &mut ByteWriter<'_>) -> Result<(), SpatialError> {
    cfg.validate()?;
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
    w.u32(u32::try_from(cfg.max_portals).map_err(|_| SpatialError::Wire(WireError::Overflow))?)?;
    Ok(())
}

/// Exact encoded byte length of a `SectionKind::SPATIAL_GRID` config payload.
pub fn grid_config_payload_len(cfg: &GridConfig) -> Result<usize, SpatialError> {
    let mut w = ByteWriter::sizing();
    write_grid_config(cfg, &mut w)?;
    Ok(w.pos)
}

/// Encode logical [GridConfig] into a `KRISIXBN v1` section payload (excludes `FieldLayoutSkew`).
pub fn encode_grid_config(cfg: &GridConfig, dst: &mut [u8]) -> Result<usize, SpatialError> {
    let mut w = ByteWriter::writing(dst);
    write_grid_config(cfg, &mut w)?;
    Ok(w.pos)
}

/// Decode a `KRISIXBN v1` grid config payload and bind caller's local `layout_skew` & `tile_pool_pages`.
pub fn decode_grid_config(
    payload: &[u8],
    layout_skew: FieldLayoutSkew,
    tile_pool_pages: usize,
) -> Result<GridConfig, SpatialError> {
    let mut r = ByteReader::new(payload);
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
    let diffusion = r.score()?.get();
    let decay = r.score()?.get();
    let max_portals =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    r.ensure_eof()?;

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
        layout_skew,
        max_portals,
        tile_pool_pages,
    };
    cfg.validate()?;
    Ok(cfg)
}

// =========================================================================
// KRISIXCP v1 — ChunkedGridField portable checkpoint (layout-skew independent!)
// =========================================================================

fn write_grid_checkpoint(
    field: &ChunkedGridField<'_>,
    w: &mut ByteWriter<'_>,
) -> Result<(), SpatialError> {
    let cfg = field.config();
    let (dirty, slice_in_progress, has_staged_commit, slice_cursor, staged_completed_tick) =
        field.wire_flags();
    let (ox, oy) = field.origin_chunk();

    w.bytes(&field.config_hash())?;
    w.bytes(&field.canonical_digest())?;
    w.u64(field.revision().0)?;
    w.i32(ox)?;
    w.i32(oy)?;
    w.bool(dirty)?;
    w.bool(slice_in_progress)?;
    w.bool(has_staged_commit)?;
    w.u64(slice_cursor as u64)?;
    w.u64(staged_completed_tick)?;

    let mask = field.open_mask_slice();
    w.u32(u32::try_from(mask.len()).map_err(|_| SpatialError::Wire(WireError::Overflow))?)?;
    w.bytes(mask)?;

    let layers = usize::from(cfg.layers);
    let floors = usize::from(cfg.floors);
    let width = cfg.width();
    let height = cfg.height();
    let total_cells = layers * floors * width * height;
    let back_count = if has_staged_commit {
        total_cells
    } else if slice_in_progress {
        slice_cursor
    } else {
        0
    };
    w.u32(u32::try_from(total_cells).map_err(|_| SpatialError::Wire(WireError::Overflow))?)?;
    w.u32(u32::try_from(back_count).map_err(|_| SpatialError::Wire(WireError::Overflow))?)?;

    let mut linear = 0usize;
    for l in 0..layers {
        for f in 0..floors {
            for gy in 0..height {
                for gx in 0..width {
                    w.u32(field.read_front_canonical(l, f, gy, gx).to_bits())?;
                    if linear < back_count {
                        w.u32(field.read_back_canonical(l, f, gy, gx).to_bits())?;
                    }
                    linear += 1;
                }
            }
        }
    }

    let portals = field.portals_slice();
    w.u32(u32::try_from(portals.len()).map_err(|_| SpatialError::Wire(WireError::Overflow))?)?;
    for p in portals {
        w.cell(p.from)?;
        w.cell(p.to)?;
        w.u32(p.weight.to_bits())?;
    }
    Ok(())
}

/// Exact encoded byte length of a `SectionKind::SPATIAL_GRID` checkpoint payload.
pub fn grid_checkpoint_len(field: &ChunkedGridField<'_>) -> Result<usize, SpatialError> {
    let mut w = ByteWriter::sizing();
    write_grid_checkpoint(field, &mut w)?;
    Ok(w.pos)
}

/// Encode logical [ChunkedGridField] state into `dst` (zero-alloc, layout-skew independent).
pub fn encode_grid_checkpoint(
    field: &ChunkedGridField<'_>,
    dst: &mut [u8],
) -> Result<usize, SpatialError> {
    let mut w = ByteWriter::writing(dst);
    write_grid_checkpoint(field, &mut w)?;
    Ok(w.pos)
}

/// Validated zero-allocation prepare token for portable `ChunkedGridField` wire restore (ADR-0007).
#[derive(Debug)]
pub struct PreparedGridWireRestore<'a> {
    pool_id: u64,
    pool_epoch: u64,
    config_hash: [u8; 32],
    expected_digest: [u8; 32],
    revision: FieldRevision,
    origin_chunk_x: i32,
    origin_chunk_y: i32,
    dirty: bool,
    slice_in_progress: bool,
    has_staged_commit: bool,
    slice_cursor: usize,
    staged_completed_tick: u64,
    open_mask: &'a [u8],
    values_bytes: &'a [u8],
    back_count: usize,
    portals_bytes: &'a [u8],
    portal_count: usize,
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

fn hash_cell_key_wire(c: CellKey, h: &mut CanonicalHasher) {
    h.update(&c.chunk_x.to_le_bytes());
    h.update(&c.chunk_y.to_le_bytes());
    h.update(&c.floor.to_le_bytes());
    h.update(&c.local_x.to_le_bytes());
    h.update(&c.local_y.to_le_bytes());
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
    let mut r = ByteReader::new(payload);
    let config_hash = r.take::<32>()?;
    let expected_digest = r.take::<32>()?;
    if config_hash != field.config_hash() {
        return Err(SpatialError::InvalidField);
    }
    let revision = FieldRevision(r.u64()?);
    let origin_chunk_x = r.i32()?;
    let origin_chunk_y = r.i32()?;
    if origin_chunk_x
        .checked_add(i32::from(cfg.chunks_x - 1))
        .is_none()
        || origin_chunk_y
            .checked_add(i32::from(cfg.chunks_y - 1))
            .is_none()
    {
        return Err(SpatialError::InvalidField);
    }
    let dirty = r.bool()?;
    let slice_in_progress = r.bool()?;
    let has_staged_commit = r.bool()?;
    if slice_in_progress && has_staged_commit {
        return Err(SpatialError::InvalidField);
    }
    let slice_cursor =
        usize::try_from(r.u64()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    let staged_completed_tick = r.u64()?;
    if !has_staged_commit && staged_completed_tick != u64::MAX {
        return Err(SpatialError::InvalidField);
    }

    let mask_len =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    if mask_len != field.open_mask_slice().len() {
        return Err(SpatialError::InvalidField);
    }
    let open_mask = r.take_slice(mask_len)?;
    for &m in open_mask {
        if m > 1 {
            return Err(SpatialError::Wire(WireError::InvalidFlags));
        }
    }

    let cells_per_layer = usize::from(cfg.floors) * cfg.width() * cfg.height();
    let total_cells = usize::from(cfg.layers) * cells_per_layer;
    let wire_total =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    let back_count =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    if wire_total != total_cells {
        return Err(SpatialError::InvalidField);
    }
    if slice_in_progress {
        if slice_cursor == 0 || slice_cursor >= total_cells {
            return Err(SpatialError::InvalidField);
        }
    } else if slice_cursor != 0 {
        return Err(SpatialError::InvalidField);
    }
    let expected_back = if has_staged_commit {
        total_cells
    } else if slice_in_progress {
        slice_cursor
    } else {
        0
    };
    if back_count != expected_back {
        return Err(SpatialError::InvalidField);
    }

    // Stream exact `spatial.grid.v1` canonical BLAKE3 digest while validating every cell!
    let mut h = CanonicalHasher::new(b"spatial.grid.v1");
    h.update(&config_hash);
    h.update(&revision.0.to_le_bytes());
    h.update(&origin_chunk_x.to_le_bytes());
    h.update(&origin_chunk_y.to_le_bytes());
    h.update(&[
        u8::from(dirty),
        u8::from(slice_in_progress),
        u8::from(has_staged_commit),
    ]);
    if slice_in_progress {
        h.update(&(slice_cursor as u64).to_le_bytes());
    }
    if has_staged_commit {
        h.update(&staged_completed_tick.to_le_bytes());
    }
    h.update(open_mask);

    // Validate EVERY cell float bit pattern + zero-on-wall invariant before publishing!
    let vals_start = r.pos;
    for i in 0..total_cells {
        let fv = r.canon_nonneg_f32()?;
        let is_wall = open_mask[i % cells_per_layer] == 0;
        if is_wall && fv.to_bits() != 0 {
            return Err(SpatialError::InvalidField);
        }
        h.update(&fv.to_bits().to_le_bytes());
        if i < back_count {
            let bv = r.canon_nonneg_f32()?;
            if is_wall && bv.to_bits() != 0 {
                return Err(SpatialError::InvalidField);
            }
            h.update(&bv.to_bits().to_le_bytes());
        }
    }
    let values_bytes = &payload[vals_start..r.pos];

    let portal_count =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    if portal_count > cfg.max_portals {
        return Err(SpatialError::CapacityExceeded);
    }
    h.update(&(portal_count as u64).to_le_bytes());
    let portals_start = r.pos;
    let mut prev_key: Option<(CellKey, CellKey)> = None;
    for _ in 0..portal_count {
        let from = r.cell()?;
        let to = r.cell()?;
        let w = r.score()?;
        if from == to
            || !cell_in_restored_grid(&cfg, origin_chunk_x, origin_chunk_y, from)
            || !cell_in_restored_grid(&cfg, origin_chunk_x, origin_chunk_y, to)
        {
            return Err(SpatialError::InvalidField);
        }
        // Verify canonical sorted unique portal order!
        if let Some((prev_to, prev_from)) = prev_key
            && (to, from) <= (prev_to, prev_from)
        {
            return Err(SpatialError::InvalidField);
        }
        prev_key = Some((to, from));
        hash_cell_key_wire(from, &mut h);
        hash_cell_key_wire(to, &mut h);
        h.update(&w.to_bits().to_le_bytes());
    }
    let portals_bytes = &payload[portals_start..r.pos];
    r.ensure_eof()?;

    if h.finalize() != expected_digest {
        return Err(SpatialError::InvalidField);
    }

    // Verify Tile-CoW pool has enough free pages to perform the restore infallibly!
    let needed = field.wire_cow_needed(back_count > 0);
    if !field.has_free_cow_pages(needed) {
        return Err(SpatialError::CapacityExceeded);
    }

    Ok(PreparedGridWireRestore {
        pool_id: field.pool_id(),
        pool_epoch: field.pool_epoch(),
        config_hash,
        expected_digest,
        revision,
        origin_chunk_x,
        origin_chunk_y,
        dirty,
        slice_in_progress,
        has_staged_commit,
        slice_cursor,
        staged_completed_tick,
        open_mask,
        values_bytes,
        back_count,
        portals_bytes,
        portal_count,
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

    let mut vr = ByteReader::new(prepared.values_bytes);
    let mut linear = 0usize;
    for l in 0..layers {
        for f in 0..floors {
            for gy in 0..height {
                for gx in 0..width {
                    let fv = vr.canon_nonneg_f32().expect("pre-validated front float");
                    field.write_front_wire_cell(l, f, gy, gx, fv);
                    if linear < prepared.back_count {
                        let bv = vr.canon_nonneg_f32().expect("pre-validated back float");
                        field.write_back_wire_cell(l, f, gy, gx, bv);
                    }
                    linear += 1;
                }
            }
        }
    }

    let mut pr = ByteReader::new(prepared.portals_bytes);
    for idx in 0..prepared.portal_count {
        let from = pr.cell().expect("pre-validated portal from");
        let to = pr.cell().expect("pre-validated portal to");
        let weight = pr.score().expect("pre-validated portal weight");
        field.set_wire_portal(idx, FloorPortal { from, to, weight });
    }

    field.install_wire_metadata(
        prepared.revision,
        prepared.origin_chunk_x,
        prepared.origin_chunk_y,
        prepared.dirty,
        prepared.slice_in_progress,
        prepared.slice_cursor,
        prepared.has_staged_commit,
        prepared.staged_completed_tick,
        prepared.open_mask,
        prepared.portal_count,
    );
    debug_assert_eq!(
        field.canonical_digest(),
        prepared.expected_digest,
        "grid wire restore digest mismatch"
    );
}

// =========================================================================
// KRISIXCP v1 — TacticalGraphField checkpoint codec (via GraphSnapshot)
// =========================================================================

fn write_graph_checkpoint(
    snap: &GraphSnapshot<'_>,
    w: &mut ByteWriter<'_>,
) -> Result<(), SpatialError> {
    if !snap.valid {
        return Err(SpatialError::InvalidField);
    }
    w.bytes(&snap.topology_hash)?;
    w.bytes(&snap.canonical_digest)?;
    w.u64(snap.revision.0)?;
    w.bool(snap.dirty)?;
    w.bool(snap.slice_in_progress)?;
    w.u64(snap.slice_cursor as u64)?;
    w.u64(snap.slice_edge_cursor as u64)?;
    w.u32(canon_nonneg_f32(snap.slice_w_sum).to_bits())?;
    w.u32(canon_signed_f32(snap.slice_diff_acc).to_bits())?;
    w.bool(snap.has_staged_commit)?;
    w.u64(if snap.has_staged_commit {
        snap.staged_completed_tick
    } else {
        u64::MAX
    })?;

    w.u32(
        u32::try_from(snap.open_nodes.len())
            .map_err(|_| SpatialError::Wire(WireError::Overflow))?,
    )?;
    w.bytes(&snap.open_nodes)?;
    let val_count = snap.front_values.len();
    let back_count = if snap.has_staged_commit {
        val_count
    } else if snap.slice_in_progress {
        snap.slice_cursor.min(val_count)
    } else {
        0
    };
    w.u32(u32::try_from(val_count).map_err(|_| SpatialError::Wire(WireError::Overflow))?)?;
    w.u32(u32::try_from(back_count).map_err(|_| SpatialError::Wire(WireError::Overflow))?)?;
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
    let mut w = ByteWriter::sizing();
    write_graph_checkpoint(snap, &mut w)?;
    Ok(w.pos)
}

/// Encode a captured [GraphSnapshot] into `dst` (zero-alloc).
pub fn encode_graph_checkpoint(
    snap: &GraphSnapshot<'_>,
    dst: &mut [u8],
) -> Result<usize, SpatialError> {
    let mut w = ByteWriter::writing(dst);
    write_graph_checkpoint(snap, &mut w)?;
    Ok(w.pos)
}

/// Decode a `SectionKind::SPATIAL_GRAPH` payload into `dst` (caller then runs `prepare_restore` + `publish_restore`).
pub fn decode_graph_checkpoint_into(
    payload: &[u8],
    dst: &mut GraphSnapshot<'_>,
) -> Result<(), SpatialError> {
    dst.valid = false;
    let mut r = ByteReader::new(payload);
    let topology_hash = r.take::<32>()?;
    let canonical_digest = r.take::<32>()?;
    let revision = FieldRevision(r.u64()?);
    let dirty = r.bool()?;
    let slice_in_progress = r.bool()?;
    let slice_cursor =
        usize::try_from(r.u64()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    let slice_edge_cursor =
        usize::try_from(r.u64()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    let w_sum_bits = r.u32()?;
    let slice_w_sum = f32::from_bits(w_sum_bits);
    let diff_acc_bits = r.u32()?;
    let slice_diff_acc = f32::from_bits(diff_acc_bits);
    if w_sum_bits != canon_nonneg_f32(slice_w_sum).to_bits()
        || diff_acc_bits != canon_signed_f32(slice_diff_acc).to_bits()
    {
        return Err(SpatialError::InvalidField);
    }
    let has_staged_commit = r.bool()?;
    let staged_completed_tick = r.u64()?;
    if (slice_in_progress && has_staged_commit)
        || (!has_staged_commit && staged_completed_tick != u64::MAX)
    {
        return Err(SpatialError::InvalidField);
    }

    let node_count =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    if node_count != dst.open_nodes.len() {
        return Err(SpatialError::CapacityExceeded);
    }
    let open_slice = r.take_slice(node_count)?;
    for &b in open_slice {
        if b > 1 {
            return Err(SpatialError::Wire(WireError::InvalidFlags));
        }
    }
    let val_count =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    let back_count =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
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
        if slice_cursor != 0 {
            return Err(SpatialError::InvalidField);
        }
        0
    };
    if back_count != expected_back {
        return Err(SpatialError::InvalidField);
    }

    dst.open_nodes.copy_from_slice(open_slice);
    for i in 0..val_count {
        dst.front_values[i] = r.canon_nonneg_f32()?;
    }
    for i in 0..back_count {
        dst.back_values[i] = r.canon_nonneg_f32()?;
    }
    dst.back_values[back_count..].fill(0.0);
    r.ensure_eof()?;

    dst.topology_hash = topology_hash;
    dst.canonical_digest = canonical_digest;
    dst.revision = revision;
    dst.dirty = dirty;
    dst.slice_in_progress = slice_in_progress;
    dst.slice_cursor = slice_cursor;
    dst.slice_edge_cursor = slice_edge_cursor;
    dst.slice_w_sum = slice_w_sum;
    dst.slice_diff_acc = slice_diff_acc;
    dst.has_staged_commit = has_staged_commit;
    dst.staged_completed_tick = staged_completed_tick;
    dst.capture_gen = dst.capture_gen.wrapping_add(1).max(1);
    dst.valid = true;
    Ok(())
}

// =========================================================================
// KRISIXCP v1 — EqsPool checkpoint codec (via EqsSnapshot)
// =========================================================================

fn write_eqs_checkpoint(
    snap: &EqsSnapshot<'_>,
    w: &mut ByteWriter<'_>,
) -> Result<(), SpatialError> {
    if !snap.valid {
        return Err(SpatialError::InvalidField);
    }
    w.bytes(&snap.canonical_digest)?;
    w.u32(u32::try_from(snap.max_queries).map_err(|_| SpatialError::Wire(WireError::Overflow))?)?;
    w.u32(u32::try_from(snap.max_top_k).map_err(|_| SpatialError::Wire(WireError::Overflow))?)?;
    w.u64(snap.next_query_id)?;

    // Emit active queries strictly in canonical `EqsQueryId ASC` order (independent of physical slot order).
    let active_count = snap
        .slots
        .iter()
        .take(snap.max_queries)
        .filter(|s| s.active)
        .count();
    w.u32(u32::try_from(active_count).map_err(|_| SpatialError::Wire(WireError::Overflow))?)?;
    let mut min_prev = 0u64;
    for _ in 0..active_count {
        let mut best: Option<(u64, usize)> = None;
        for (idx, s) in snap.slots.iter().take(snap.max_queries).enumerate() {
            if s.active && s.id.0 > min_prev && best.is_none_or(|(bid, _)| s.id.0 < bid) {
                best = Some((s.id.0, idx));
            }
        }
        let (id, idx) = best.ok_or(SpatialError::InvalidField)?;
        min_prev = id;
        let s = &snap.slots[idx];
        w.u64(s.id.0)?;
        w.u64(s.agent.0)?;
        w.u8(s.status as u8)?;
        w.u64(s.source_revision.0)?;
        w.u64(s.cursor as u64)?;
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
        w.u64(if s.status == EqsStatus::Ready {
            s.completed_at_tick.0
        } else {
            u64::MAX
        })?;
        let base = idx * snap.max_top_k;
        for res in &snap.results[base..base + usize::from(s.top_k_len)] {
            w.target(res.target)?;
            w.u32(res.score.to_bits())?;
        }
    }
    Ok(())
}

/// Exact encoded byte length of a `SectionKind::SPATIAL_EQS` checkpoint payload.
pub fn eqs_checkpoint_len(snap: &EqsSnapshot<'_>) -> Result<usize, SpatialError> {
    let mut w = ByteWriter::sizing();
    write_eqs_checkpoint(snap, &mut w)?;
    Ok(w.pos)
}

/// Encode a captured [EqsSnapshot] into `dst` (zero-alloc).
pub fn encode_eqs_checkpoint(
    snap: &EqsSnapshot<'_>,
    dst: &mut [u8],
) -> Result<usize, SpatialError> {
    let mut w = ByteWriter::writing(dst);
    write_eqs_checkpoint(snap, &mut w)?;
    Ok(w.pos)
}

/// Decode a `SectionKind::SPATIAL_EQS` payload into `dst` (caller then runs `prepare_restore` + `publish_restore`).
pub fn decode_eqs_checkpoint_into(
    payload: &[u8],
    dst: &mut EqsSnapshot<'_>,
) -> Result<(), SpatialError> {
    dst.valid = false;
    let mut r = ByteReader::new(payload);
    let canonical_digest = r.take::<32>()?;
    let max_queries =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    let max_top_k =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
    let next_query_id = r.u64()?;
    let active_count =
        usize::try_from(r.u32()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;

    if max_queries != dst.max_queries
        || max_top_k != dst.max_top_k
        || active_count > dst.max_queries
    {
        return Err(SpatialError::CapacityExceeded);
    }
    if next_query_id == 0 {
        return Err(SpatialError::InvalidField);
    }
    dst.slots.fill(EqsSlotState::default());
    dst.results.fill(EqsResult::default());

    let mut prev_id = 0u64;
    for slot_idx in 0..active_count {
        let id = EqsQueryId(r.u64()?);
        if id.0 == 0 || id.0 >= next_query_id || id.0 <= prev_id {
            return Err(SpatialError::InvalidField);
        }
        prev_id = id.0;
        let agent = AgentId(r.u64()?);
        let status = match r.u8()? {
            0 => EqsStatus::InProgress,
            1 => EqsStatus::Ready,
            2 => EqsStatus::Stale,
            3 => EqsStatus::Failed,
            _ => return Err(SpatialError::Wire(WireError::InvalidFlags)),
        };
        let source_revision = FieldRevision(r.u64()?);
        let cursor =
            usize::try_from(r.u64()?).map_err(|_| SpatialError::Wire(WireError::Overflow))?;
        let top_k_cap = r.u16()?;
        let top_k_len = r.u16()?;
        if top_k_cap == 0 || usize::from(top_k_cap) > max_top_k || top_k_len > top_k_cap {
            return Err(SpatialError::InvalidField);
        }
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
        match status {
            EqsStatus::Ready => {
                if top_k_len == 0 {
                    return Err(SpatialError::InvalidField);
                }
            }
            EqsStatus::InProgress => {
                if completed_at_tick != Tick(u64::MAX) {
                    return Err(SpatialError::InvalidField);
                }
            }
            EqsStatus::Stale | EqsStatus::Failed => {
                if top_k_len != 0 || completed_at_tick != Tick(u64::MAX) {
                    return Err(SpatialError::InvalidField);
                }
            }
        }
        match restart_policy {
            EqsRestartPolicy::RestartOnChange { max_restarts } if restarts_used > max_restarts => {
                return Err(SpatialError::InvalidField);
            }
            EqsRestartPolicy::FailOnChange if restarts_used != 0 => {
                return Err(SpatialError::InvalidField);
            }
            _ => {}
        }
        dst.slots[slot_idx] = EqsSlotState {
            active: true,
            id,
            agent,
            status,
            source_revision,
            cursor,
            top_k_cap,
            top_k_len,
            restarts_used,
            restart_policy,
            deadline,
            completed_at_tick,
        };
        let base = slot_idx * max_top_k;
        for k in 0..usize::from(top_k_len) {
            let item = EqsResult {
                target: r.target()?,
                score: r.utility()?,
            };
            if item.score == UtilityValue::ZERO {
                return Err(SpatialError::InvalidField);
            }
            if k > 0 && dst.results[base + k - 1].cmp_best_first(&item) != Ordering::Less {
                return Err(SpatialError::InvalidField);
            }
            for prev in 0..k {
                if dst.results[base + prev].target == item.target {
                    return Err(SpatialError::InvalidField);
                }
            }
            dst.results[base + k] = item;
        }
    }
    r.ensure_eof()?;

    dst.next_query_id = next_query_id;
    dst.canonical_digest = canonical_digest;
    dst.capture_gen = dst.capture_gen.wrapping_add(1).max(1);
    dst.valid = true;
    Ok(())
}
