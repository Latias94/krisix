//! 2.5D `ChunkedGridField` with zero-flux Neumann `verim` SIMD stencil, portals, `OriginRebase`,
//! configurable stride skew (excluded from wire/digests), and `#![no_std]` Tile-CoW snapshots.

mod edit;
mod region;
pub use edit::{StampBlend, StampFalloff, StampShape, StampSpec};
pub use region::GridRegion;

use krisix::{
    identity::{CellKey, TargetKey},
    score::{NormalizedScore, UtilityValue},
    snapshot::CanonicalHasher,
    tick::Tick,
};
use verim::{
    math::canonicalize_zero_f32,
    simd::{MAX_SIMD_LANES, Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd},
};

use crate::{
    CandidateSource, FieldLayoutSkew, FieldRevision, FieldSample, FieldSourceId, LayerDiffusion,
    MAX_LAYERS, SourceStamp, SpatialError, UpdatePolicy, buf::MutBuf,
};

/// Sentinel page index for unallocated tiles.
const NO_PAGE: u32 = u32::MAX;
pub(crate) const FREE_PAGE_BIT: u32 = 1 << 31;
const NO_FREE_PAGE: u32 = u32::MAX;
pub(crate) const MAX_REFS: u32 = FREE_PAGE_BIT - 1;
pub(crate) const MAX_CHUNK_SIZE: u16 = 256;

// All live tile handles are distinct, including across the two buffers. CoW
// replaces one handle at a time with an exclusive page from the free stack.
pub(crate) fn init_pages(refs: &mut [u32], front: &mut [u32], back: &mut [u32]) -> (u32, usize) {
    let live = front.len() + back.len();
    for (i, page) in front.iter_mut().chain(back).enumerate() {
        *page = i as u32;
    }
    refs[..live].fill(1);
    let mut head = NO_FREE_PAGE;
    for i in (live..refs.len()).rev() {
        refs[i] = FREE_PAGE_BIT | head;
        head = i as u32;
    }
    (head, refs.len() - live)
}

#[inline(always)]
fn canon_signed_f32(x: f32) -> f32 {
    if (x.to_bits() & 0x7F80_0000) == 0 {
        0.0
    } else {
        x
    }
}

/// Flush true IEEE-754 binary32 subnormals and `-0.0` to `+0.0` (matching `krisix::score`).
#[inline(always)]
pub(crate) fn canon_nonneg_f32(x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 || (x.to_bits() & 0x7F80_0000) == 0 {
        0.0
    } else if x >= f32::MAX || x.is_infinite() {
        f32::MAX
    } else {
        canonicalize_zero_f32(x)
    }
}

#[inline(always)]
fn flush_subnormal_exact_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    let exp_bits = s.bit_and_u32(s.f32_to_bits(x), s.splat_u32(0x7F80_0000));
    let zero_or_sub = s.cmp_eq_u32(exp_bits, s.splat_u32(0));
    s.select(zero_or_sub, s.splat_f32(0.0), x)
}

/// Directed 2.5D portal transferring influence between two open cells (e.g. stairs/bridges).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FloorPortal {
    /// Source cell.
    pub from: CellKey,
    /// Destination cell.
    pub to: CellKey,
    /// Transfer coupling weight in `[0, 1]`.
    pub weight: NormalizedScore,
}

impl Default for FloorPortal {
    fn default() -> Self {
        Self {
            from: CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 0,
                local_y: 0,
            },
            to: CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 0,
                local_y: 0,
            },
            weight: NormalizedScore::ZERO,
        }
    }
}

// A budget-bounded part of one destination group, within a single layer.
struct PortalGroup<'a> {
    layer: usize,
    entries: &'a [FloorPortal],
    complete: bool,
    prior_net: f64,
}

/// Configuration for a [ChunkedGridField].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridConfig {
    /// Cells per chunk side (`2..=256`).
    pub chunk_size: u16,
    /// Number of active chunks along X (`>= 1`).
    pub chunks_x: u16,
    /// Number of active chunks along Y (`>= 1`).
    pub chunks_y: u16,
    /// Number of 2.5D discrete elevation floors (`>= 1`).
    pub floors: u16,
    /// Number of independent influence layers (`1..=16`).
    pub layers: u8,
    /// Initial logical chunk X origin.
    pub origin_chunk_x: i32,
    /// Initial logical chunk Y origin.
    pub origin_chunk_y: i32,
    /// Update scheduling policy (`EveryTick`, `Periodic`, `DirtyEvent`).
    pub update_policy: UpdatePolicy,
    /// Diffusion coupling rate in `[0.0, 1.0]`.
    pub diffusion: f32,
    /// Per-step decay rate in `[0.0, 1.0]`.
    pub decay: f32,
    /// Optional overrides indexed by layer. Initialize with `[None; MAX_LAYERS]`.
    pub layer_params: [Option<LayerDiffusion>; 16],
    /// Physical stride skew in bytes (rounded up to 4-byte `f32` words; excluded from wire/digest).
    pub layout_skew: FieldLayoutSkew,
    /// Maximum registered 2.5D portals.
    pub max_portals: usize,
    /// Physical Tile-CoW pages, including snapshot headroom. Storage requires
    /// at least two pages per tile and fewer than 2^31 pages in total.
    pub tile_pool_pages: usize,
}

/// Exact caller-supplied buffer lengths for `#![no_std]` [ChunkedGridField::from_buffers].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridRequirements {
    /// Length required for `page_data` (`tile_pool_pages * tile_stride_f32`).
    pub page_data: usize,
    /// Length required for `page_refs` (`tile_pool_pages`).
    pub page_refs: usize,
    /// Length required for `front_pages` and `back_pages` (`total_tiles`).
    pub tile_tables: usize,
    /// Length required for `open_mask` and `candidate_keys` (`total_cells_per_layer`).
    pub cells_per_layer: usize,
    /// Length required for `portals` (`max_portals.max(1)`).
    pub portals: usize,
    /// Length required for each SIMD scratch row (`width + MAX_SIMD_LANES`).
    pub row_scratch: usize,
}

/// Caller-supplied mutable slices for pure `#![no_std]` [ChunkedGridField::from_buffers].
#[derive(Debug)]
pub struct GridBuffers<'s> {
    /// Physical Tile-CoW page storage.
    pub page_data: &'s mut [f32],
    /// Live reference counts and intrusive free-page links.
    pub page_refs: &'s mut [u32],
    /// Live readable front tile table.
    pub front_pages: &'s mut [u32],
    /// Staged back tile table.
    pub back_pages: &'s mut [u32],
    /// Per-cell openness mask (`1` = open, `0` = wall).
    pub open_mask: &'s mut [u8],
    /// Registered 2.5D portal storage.
    pub portals: &'s mut [FloorPortal],
    /// SIMD scratch row: center values.
    pub row_center: &'s mut [f32],
    /// SIMD scratch row: north values.
    pub row_north: &'s mut [f32],
    /// SIMD scratch row: south values.
    pub row_south: &'s mut [f32],
    /// SIMD scratch row: west values.
    pub row_west: &'s mut [f32],
    /// SIMD scratch row: east values.
    pub row_east: &'s mut [f32],
    /// SIMD scratch row: openness mask.
    pub row_open: &'s mut [f32],
    /// SIMD scratch row: output values.
    pub row_out: &'s mut [f32],
    /// Canonical in-bounds cell candidate list.
    pub candidate_keys: &'s mut [TargetKey],
}

/// Caller-supplied mutable slices for pure `#![no_std]` [GridSnapshot::from_buffers].
#[derive(Debug)]
pub struct GridSnapshotBuffers<'s> {
    /// Front tile handle table (`requirements.tile_tables`).
    pub front_pages: &'s mut [u32],
    /// Back tile handle table (`requirements.tile_tables`).
    pub back_pages: &'s mut [u32],
    /// Open cell mask (`requirements.cells_per_layer`).
    pub open_mask: &'s mut [u8],
    /// Registered portals (`requirements.portals`).
    pub portals: &'s mut [FloorPortal],
}

impl Default for GridConfig {
    fn default() -> Self {
        Self {
            chunk_size: 2,
            chunks_x: 1,
            chunks_y: 1,
            floors: 1,
            origin_chunk_x: 0,
            origin_chunk_y: 0,
            layout_skew: FieldLayoutSkew(0),
            max_portals: 0,
            tile_pool_pages: 2,
            layers: 1,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.0,
            decay: 0.0,
            layer_params: [None; MAX_LAYERS],
        }
    }
}

impl GridConfig {
    /// Set an override. An out-of-range layer makes validation fail.
    #[must_use]
    pub fn with_layer_diffusion(mut self, layer: u8, diffusion: f32, decay: f32) -> Self {
        if let Some(entry) = self.layer_params.get_mut(usize::from(layer)) {
            *entry = Some(LayerDiffusion { diffusion, decay });
        } else {
            self.layers = 0;
        }
        self
    }

    /// Resolve the rates for a layer, falling back to the field defaults.
    pub fn layer_diffusion(&self, layer: u8) -> LayerDiffusion {
        self.layer_params
            .get(usize::from(layer))
            .copied()
            .flatten()
            .unwrap_or(LayerDiffusion {
                diffusion: self.diffusion,
                decay: self.decay,
            })
    }

    /// Whether the effective canonical rates leave this layer unchanged during a pass.
    pub fn is_layer_static(&self, layer: u8) -> bool {
        let rates = self.layer_diffusion(layer);
        canon_nonneg_f32(rates.diffusion) == 0.0 && canon_nonneg_f32(rates.decay) == 0.0
    }

    pub(crate) fn is_static_tile(&self, tile: usize) -> bool {
        self.is_layer_static((tile / (self.tiles_per_floor() * usize::from(self.floors))) as u8)
    }

    // Static back storage is scratch for rebasing. The logical back prefix
    // always aliases the front of the particular snapshot being read.
    pub(crate) fn logical_tile_page(
        &self,
        front: &[u32],
        back: &[u32],
        ti: usize,
        read_back: bool,
    ) -> u32 {
        if read_back && !self.is_static_tile(ti) {
            back[ti]
        } else {
            front[ti]
        }
    }

    /// Validate geometry, numerical parameters, origin range, and update cadence.
    pub fn validate_logical(&self) -> Result<(), SpatialError> {
        if self.chunk_size < 2
            || self.chunk_size > MAX_CHUNK_SIZE
            || self.chunks_x == 0
            || self.chunks_y == 0
            || self.floors == 0
            || self.layers == 0
            || usize::from(self.layers) > MAX_LAYERS
        {
            return Err(SpatialError::InvalidField);
        }
        if self
            .origin_chunk_x
            .checked_add(i32::from(self.chunks_x - 1))
            .is_none()
            || self
                .origin_chunk_y
                .checked_add(i32::from(self.chunks_y - 1))
                .is_none()
        {
            return Err(SpatialError::InvalidField);
        }
        crate::validate_layers(self.layers, &self.layer_params)?;
        if NormalizedScore::try_new(self.diffusion).is_err()
            || NormalizedScore::try_new(self.decay).is_err()
        {
            return Err(SpatialError::InvalidField);
        }
        if let UpdatePolicy::Periodic { period } = self.update_policy
            && period == 0
        {
            return Err(SpatialError::InvalidField);
        }
        let cells = self.total_cells_per_layer()?;
        cells
            .checked_mul(usize::from(self.layers))
            .ok_or(SpatialError::CapacityExceeded)?;
        // Each directed pair is unique. Keep the logical portal table portable to wasm32.
        if self.max_portals > cells.saturating_mul(cells.saturating_sub(1))
            || self.max_portals > i32::MAX as usize / core::mem::size_of::<FloorPortal>()
        {
            return Err(SpatialError::InvalidField);
        }
        crate::buf::check_layout::<FloorPortal>(self.max_portals.max(1))
    }

    /// Hash the validated logical configuration independently of local storage and origin.
    pub fn logical_config_hash(&self) -> Result<[u8; 32], SpatialError> {
        self.validate_logical()?;
        Ok(compute_grid_config_hash(self))
    }

    /// Validate the logical configuration and local Tile-CoW storage.
    pub fn validate(&self) -> Result<(), SpatialError> {
        self.validate_logical()?;
        if self.tile_pool_pages < self.min_tile_pool_pages()?
            || self.tile_pool_pages >= NO_PAGE as usize
        {
            return Err(SpatialError::CapacityExceeded);
        }
        let _ = self.tile_stride_f32()?;
        Ok(())
    }

    /// Return a copy with `diffusion` and `decay` canonicalized (true subnormals flushed to `0.0`).
    fn canonicalized(mut self) -> Self {
        self.diffusion = canon_nonneg_f32(self.diffusion);
        self.decay = canon_nonneg_f32(self.decay);
        self.layer_params = crate::canonical_layers(self.layer_params);
        self
    }

    /// Compute the minimum `tile_pool_pages` required for front+back double buffering (`2 * total_tiles`).
    ///
    /// Origin changes use every back page as scratch, including static layers.
    /// Hosts maintaining a snapshot history ring should add extra spare pages for Tile-CoW writes.
    pub fn min_tile_pool_pages(&self) -> Result<usize, SpatialError> {
        self.total_tiles()?
            .checked_mul(2)
            .ok_or(SpatialError::CapacityExceeded)
    }

    /// Compute exact buffer lengths for `#![no_std]` construction.
    pub fn requirements(&self) -> Result<GridRequirements, SpatialError> {
        self.validate()?;
        // The all-ones link is reserved for the tail. Check physical page
        // indices here so config-only readers can still use a sizing sentinel.
        if self.tile_pool_pages >= FREE_PAGE_BIT as usize {
            return Err(SpatialError::CapacityExceeded);
        }
        let tile_stride = self.tile_stride_f32()?;
        let total_tiles = self.total_tiles()?;
        let cells_per_layer = self.total_cells_per_layer()?;
        let page_data = self
            .tile_pool_pages
            .checked_mul(tile_stride)
            .ok_or(SpatialError::CapacityExceeded)?;
        let row_scratch = self
            .width()
            .checked_add(MAX_SIMD_LANES)
            .ok_or(SpatialError::CapacityExceeded)?;
        crate::buf::check_layout::<f32>(page_data)?;
        crate::buf::check_layout::<u32>(self.tile_pool_pages)?;
        crate::buf::check_layout::<u32>(total_tiles)?;
        crate::buf::check_layout::<u8>(cells_per_layer)?;
        crate::buf::check_layout::<TargetKey>(cells_per_layer)?;
        crate::buf::check_layout::<f32>(row_scratch)?;
        Ok(GridRequirements {
            page_data,
            page_refs: self.tile_pool_pages,
            tile_tables: total_tiles,
            cells_per_layer,
            portals: self.max_portals.max(1),
            row_scratch,
        })
    }

    /// Total cells along X (`chunks_x * chunk_size`).
    pub const fn width(&self) -> usize {
        (self.chunks_x as usize) * (self.chunk_size as usize)
    }

    /// Total cells along Y (`chunks_y * chunk_size`).
    pub const fn height(&self) -> usize {
        (self.chunks_y as usize) * (self.chunk_size as usize)
    }

    /// Logical cells per chunk tile (`chunk_size * chunk_size`).
    pub const fn tile_cells(&self) -> usize {
        (self.chunk_size as usize) * (self.chunk_size as usize)
    }

    /// Physical `f32` stride per tile including cache-aliasing `layout_skew`.
    pub fn tile_stride_f32(&self) -> Result<usize, SpatialError> {
        let skew_words = (self.layout_skew.0 as usize).div_ceil(4);
        self.tile_cells()
            .checked_add(skew_words)
            .ok_or(SpatialError::CapacityExceeded)
    }

    /// Number of tiles across one floor of one layer (`chunks_x * chunks_y`).
    pub const fn tiles_per_floor(&self) -> usize {
        (self.chunks_x as usize) * (self.chunks_y as usize)
    }

    // Global row-major prefixes intersect each tile in a local row-major prefix.
    // A slice can stop partway through several horizontally adjacent tiles.
    pub(crate) fn tile_prefix(&self, ti: usize, count: usize) -> usize {
        let cs = usize::from(self.chunk_size);
        let cols = usize::from(self.chunks_x);
        let first = (ti / cols * self.width() + ti % cols) * cs;
        let remaining = count.saturating_sub(first);
        let rows = remaining / self.width();
        if rows >= cs {
            self.tile_cells()
        } else {
            rows * cs + (remaining % self.width()).min(cs)
        }
    }

    /// Total tiles across all layers and floors.
    pub fn total_tiles(&self) -> Result<usize, SpatialError> {
        (self.layers as usize)
            .checked_mul(self.floors as usize)
            .and_then(|v| v.checked_mul(self.tiles_per_floor()))
            .ok_or(SpatialError::CapacityExceeded)
    }

    /// Total cells across all floors of a single layer (`floors * width * height`).
    pub fn total_cells_per_layer(&self) -> Result<usize, SpatialError> {
        (self.floors as usize)
            .checked_mul(self.width())
            .and_then(|v| v.checked_mul(self.height()))
            .ok_or(SpatialError::CapacityExceeded)
    }
}

/// Reusable Tile-CoW snapshot slot for [ChunkedGridField].
///
/// Captures only the small tile-page handle table (`O(num_tiles)`) and retains refcounted
/// pages until recycled — zero pixel copying for unchanged cold tiles.
#[derive(Debug)]
#[must_use = "call ChunkedGridField::recycle and check its result before dropping a captured slot"]
pub struct GridSnapshot<'s> {
    pub(crate) valid: bool,
    pub(crate) owner_pool_id: Option<u64>,
    pub(crate) config_hash: [u8; 32],
    pub(crate) revision: FieldRevision,
    pub(crate) origin_chunk_x: i32,
    pub(crate) origin_chunk_y: i32,
    pub(crate) dirty: bool,
    pub(crate) slice_in_progress: bool,
    pub(crate) slice_cursor: usize,
    pub(crate) portal_cursor: usize,
    pub(crate) portal_net: f64,
    pub(crate) staged_completed_tick: u64,
    pub(crate) has_staged_commit: bool,
    pub(crate) portal_count: usize,
    pub(crate) canonical_digest: Option<[u8; 32]>,
    pub(crate) front_pages: MutBuf<'s, u32>,
    pub(crate) back_pages: MutBuf<'s, u32>,
    pub(crate) open_mask: MutBuf<'s, u8>,
    pub(crate) portals: MutBuf<'s, FloorPortal>,
}

/// Logical state shared by grid checkpoints and deltas.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GridMetadata {
    pub revision: FieldRevision,
    pub origin: (i32, i32),
    pub dirty: bool,
    pub slice_in_progress: bool,
    pub slice_cursor: usize,
    pub portal_cursor: usize,
    pub portal_net: f64,
    pub has_staged_commit: bool,
    pub staged_completed_tick: u64,
}

impl GridMetadata {
    pub(crate) fn back_count(self, total: usize) -> usize {
        if self.has_staged_commit {
            total
        } else if self.slice_in_progress {
            self.slice_cursor
        } else {
            0
        }
    }

    pub(crate) fn in_portal_pass(self, total: usize) -> bool {
        self.slice_in_progress && self.slice_cursor == total
    }

    // A nonzero sum can only straddle two transfers into the same destination.
    pub(crate) fn validate_progress(
        self,
        cfg: &GridConfig,
        count: usize,
        same_destination: impl FnOnce(usize) -> bool,
    ) -> Result<(), SpatialError> {
        let total = cfg.total_tiles()? * cfg.tile_cells();
        if self.slice_in_progress != (self.slice_cursor != 0)
            || self.slice_cursor > total
            || (self.slice_in_progress && self.has_staged_commit)
            || (!self.has_staged_commit && self.staged_completed_tick != u64::MAX)
        {
            return Err(SpatialError::InvalidField);
        }
        if self.in_portal_pass(total) {
            if self.portal_cursor >= count * usize::from(cfg.layers) {
                return Err(SpatialError::InvalidField);
            }
            let index = self.portal_cursor % count;
            let rates = cfg.layer_diffusion((self.portal_cursor / count) as u8);
            if self.portal_net.to_bits() != 0
                && (index == 0
                    || rates.diffusion == 0.0
                    || rates.decay == 1.0
                    || !same_destination(index)
                    || !self.portal_net.is_normal()
                    || self.portal_net.abs() > f64::from(f32::MAX) * index as f64)
            {
                return Err(SpatialError::InvalidField);
            }
        } else if self.portal_cursor != 0 || self.portal_net.to_bits() != 0 {
            return Err(SpatialError::InvalidField);
        }
        Ok(())
    }

    pub(crate) fn hasher(
        self,
        config_hash: &[u8; 32],
        mask: &[u8],
        total: usize,
    ) -> CanonicalHasher {
        let mut h = CanonicalHasher::new(b"spatial.grid.v1");
        h.update(config_hash);
        h.update(&self.revision.0.to_le_bytes());
        h.update(&self.origin.0.to_le_bytes());
        h.update(&self.origin.1.to_le_bytes());
        h.update(&[
            u8::from(self.dirty),
            u8::from(self.slice_in_progress),
            u8::from(self.has_staged_commit),
        ]);
        if self.slice_in_progress {
            h.update(&(self.slice_cursor as u64).to_le_bytes());
            if self.in_portal_pass(total) {
                h.update(&(self.portal_cursor as u64).to_le_bytes());
                h.update(&self.portal_net.to_le_bytes());
            }
        }
        if self.has_staged_commit {
            h.update(&self.staged_completed_tick.to_le_bytes());
        }
        h.update(mask);
        h
    }
}

impl FloorPortal {
    pub(crate) fn hash_into(&self, h: &mut CanonicalHasher) {
        crate::hash_cell_key(self.from, h);
        crate::hash_cell_key(self.to, h);
        h.update(&self.weight.to_bits().to_le_bytes());
    }
}

impl<'s> GridSnapshot<'s> {
    /// Construct a `#![no_std]` reusable Tile-CoW snapshot slot from caller-owned slices.
    #[must_use = "call ChunkedGridField::recycle and check its result before dropping a captured slot"]
    pub fn from_buffers(
        config: GridConfig,
        buffers: GridSnapshotBuffers<'s>,
    ) -> Result<Self, SpatialError> {
        let req = config.requirements()?;
        if buffers.front_pages.len() < req.tile_tables
            || buffers.back_pages.len() < req.tile_tables
            || buffers.open_mask.len() < req.cells_per_layer
            || buffers.portals.len() < req.portals
        {
            return Err(SpatialError::CapacityExceeded);
        }
        let fp = &mut buffers.front_pages[..req.tile_tables];
        fp.fill(NO_PAGE);
        let bp = &mut buffers.back_pages[..req.tile_tables];
        bp.fill(NO_PAGE);
        let om = &mut buffers.open_mask[..req.cells_per_layer];
        om.fill(1u8);
        let pt = &mut buffers.portals[..req.portals];
        pt.fill(FloorPortal::default());
        Ok(Self {
            valid: false,
            owner_pool_id: None,
            config_hash: [0; 32],
            revision: FieldRevision(0),
            origin_chunk_x: config.origin_chunk_x,
            origin_chunk_y: config.origin_chunk_y,
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            portal_cursor: 0,
            portal_net: 0.0,
            staged_completed_tick: u64::MAX,
            has_staged_commit: false,
            portal_count: 0,
            canonical_digest: None,
            front_pages: MutBuf::borrowed(fp),
            back_pages: MutBuf::borrowed(bp),
            open_mask: MutBuf::borrowed(om),
            portals: MutBuf::borrowed(pt),
        })
    }

    pub(crate) fn metadata(&self) -> GridMetadata {
        GridMetadata {
            revision: self.revision,
            origin: (self.origin_chunk_x, self.origin_chunk_y),
            dirty: self.dirty,
            slice_in_progress: self.slice_in_progress,
            slice_cursor: self.slice_cursor,
            portal_cursor: self.portal_cursor,
            portal_net: self.portal_net,
            has_staged_commit: self.has_staged_commit,
            staged_completed_tick: self.staged_completed_tick,
        }
    }

    /// Return whether this slot currently holds a valid captured snapshot.
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Captured canonical BLAKE3 digest when captured via [ChunkedGridField::capture_with_digest].
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        if self.is_valid() {
            self.canonical_digest
        } else {
            None
        }
    }

    /// Captured field revision.
    pub const fn revision(&self) -> FieldRevision {
        self.revision
    }
}

#[cfg(feature = "alloc")]
impl GridSnapshot<'static> {
    /// Preallocate a reusable Tile-CoW snapshot slot for `config`.
    #[must_use = "call ChunkedGridField::recycle and check its result before dropping a captured slot"]
    pub fn new_owned(config: GridConfig) -> Result<Self, SpatialError> {
        let req = config.requirements()?;
        Ok(Self {
            valid: false,
            owner_pool_id: None,
            config_hash: [0; 32],
            revision: FieldRevision(0),
            origin_chunk_x: config.origin_chunk_x,
            origin_chunk_y: config.origin_chunk_y,
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            portal_cursor: 0,
            portal_net: 0.0,
            staged_completed_tick: u64::MAX,
            has_staged_commit: false,
            portal_count: 0,
            canonical_digest: None,
            front_pages: MutBuf::owned_filled(req.tile_tables, NO_PAGE),
            back_pages: MutBuf::owned_filled(req.tile_tables, NO_PAGE),
            open_mask: MutBuf::owned_filled(req.cells_per_layer, 1u8),
            portals: MutBuf::owned_filled(req.portals, FloorPortal::default()),
        })
    }
}

/// Validated prepare token for infallible Stage 5 spatial publication (ADR-0007).
#[derive(Debug)]
pub struct PreparedGridCommit {
    pub(crate) pool_id: u64,
    pub(crate) commit_epoch: u64,
    pub(crate) publish_staged: bool,
    pub(crate) next_revision: FieldRevision,
}

/// Validated restore token for infallible joint spatial restore (ADR-0007).
/// The snapshot stays borrowed until publication.
///
/// ```compile_fail,E0502
/// use krisix_spatial::prelude::*;
/// fn invalid(grid: &mut ChunkedGridField<'_>, snap: &mut GridSnapshot<'_>) {
///     let prepared = grid.prepare_restore(snap).unwrap();
///     grid.recycle(snap);
///     grid.publish_restore(prepared);
/// }
/// ```
#[derive(Debug)]
pub struct PreparedGridRestore<'a, 'snap> {
    pool_id: u64,
    pool_epoch: u64,
    slot: &'a GridSnapshot<'snap>,
}

impl PreparedGridRestore<'_, '_> {
    /// Digest of the validated snapshot, absent for a lazy capture.
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        self.slot.canonical_digest()
    }
}

impl PreparedGridCommit {
    /// Whether publication will make a staged result visible.
    pub const fn will_publish(&self) -> bool {
        self.publish_staged
    }
}

/// Concrete 2.5D chunked influence field with Tile-CoW page pool and `verim` SIMD diffusion.
#[derive(Debug)]
pub struct ChunkedGridField<'s> {
    config: GridConfig,
    config_hash: [u8; 32],
    tile_stride: usize,
    total_tiles: usize,
    source_id: FieldSourceId,
    revision: FieldRevision,
    origin_chunk_x: i32,
    origin_chunk_y: i32,
    dirty: bool,
    slice_in_progress: bool,
    slice_cursor: usize,
    portal_cursor: usize,
    portal_net: f64,
    staged_completed_tick: u64,
    has_staged_commit: bool,
    portal_count: usize,

    // Non-digest runtime bookkeeping:
    pool_id: u64,
    pool_epoch: u64,
    commit_epoch: u64,
    free_head: u32,
    free_count: usize,
    cow_copy_count: u64,

    /// Preallocated physical page storage (`tile_pool_pages * tile_stride`).
    page_data: MutBuf<'s, f32>,
    /// Live reference counts or high-bit-tagged free stack links.
    page_refs: MutBuf<'s, u32>,
    /// Live readable tile handles (`total_tiles`).
    front_pages: MutBuf<'s, u32>,
    /// Double-buffered staging tile handles (`total_tiles`).
    back_pages: MutBuf<'s, u32>,
    /// Open cell mask (`1` = passable, `0` = wall) indexed by `(floor, gy, gx)`.
    open_mask: MutBuf<'s, u8>,
    /// Registered 2.5D portals.
    portals: MutBuf<'s, FloorPortal>,
    /// Scratch row buffers for SIMD horizontal stencil (`width + MAX_SIMD_LANES`).
    row_center: MutBuf<'s, f32>,
    row_north: MutBuf<'s, f32>,
    row_south: MutBuf<'s, f32>,
    row_west: MutBuf<'s, f32>,
    row_east: MutBuf<'s, f32>,
    row_open: MutBuf<'s, f32>,
    row_out: MutBuf<'s, f32>,
    /// Canonical `CandidateSource` cell list (`floors * width * height`).
    candidate_keys: MutBuf<'s, TargetKey>,
    candidate_len: usize,
}

#[cfg(feature = "alloc")]
impl ChunkedGridField<'static> {
    /// Preallocate a fixed-capacity owned [ChunkedGridField] using `alloc`.
    pub fn new_owned(config: GridConfig) -> Result<Self, SpatialError> {
        config.validate()?;
        let config = config.canonicalized();
        let req = config.requirements()?;
        let tile_stride = config.tile_stride_f32()?;
        let total_tiles = req.tile_tables;

        let mut page_refs = MutBuf::owned_filled(req.page_refs, 0u32);
        let mut front_pages = MutBuf::owned_filled(total_tiles, NO_PAGE);
        let mut back_pages = MutBuf::owned_filled(total_tiles, NO_PAGE);

        let (free_head, free_count) = init_pages(&mut page_refs, &mut front_pages, &mut back_pages);

        let config_hash = compute_grid_config_hash(&config);
        let mut field = Self {
            config,
            config_hash,
            source_id: FieldSourceId::derive(b"spatial.source.grid.v1", &config_hash),
            tile_stride,
            total_tiles,
            revision: FieldRevision(0),
            origin_chunk_x: config.origin_chunk_x,
            origin_chunk_y: config.origin_chunk_y,
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            portal_cursor: 0,
            portal_net: 0.0,
            staged_completed_tick: u64::MAX,
            has_staged_commit: false,
            portal_count: 0,
            pool_id: crate::next_instance_id(),
            pool_epoch: 1,
            commit_epoch: 1,
            free_head,
            free_count,
            cow_copy_count: 0,
            page_data: MutBuf::owned_filled(req.page_data, 0.0_f32),
            page_refs,
            front_pages,
            back_pages,
            open_mask: MutBuf::owned_filled(req.cells_per_layer, 1u8),
            portals: MutBuf::owned_filled(req.portals, FloorPortal::default()),
            row_center: MutBuf::owned_filled(req.row_scratch, 0.0_f32),
            row_north: MutBuf::owned_filled(req.row_scratch, 0.0_f32),
            row_south: MutBuf::owned_filled(req.row_scratch, 0.0_f32),
            row_west: MutBuf::owned_filled(req.row_scratch, 0.0_f32),
            row_east: MutBuf::owned_filled(req.row_scratch, 0.0_f32),
            row_open: MutBuf::owned_filled(req.row_scratch, 0.0_f32),
            row_out: MutBuf::owned_filled(req.row_scratch, 0.0_f32),
            candidate_keys: MutBuf::owned_filled(req.cells_per_layer, TargetKey::None),
            candidate_len: 0,
        };
        field.rebuild_candidate_keys();
        Ok(field)
    }
}

impl<'s> ChunkedGridField<'s> {
    #[cfg(feature = "alloc")]
    /// Allocate a matching reusable Tile-CoW snapshot slot.
    #[must_use = "call ChunkedGridField::recycle and check its result before dropping a captured slot"]
    pub fn alloc_snapshot(&self) -> GridSnapshot<'static> {
        GridSnapshot::new_owned(self.config).expect("validated field configuration")
    }

    /// Construct a pure `#![no_std]` zero-`alloc` [ChunkedGridField] from caller-owned slices.
    pub fn from_buffers(
        config: GridConfig,
        buffers: GridBuffers<'s>,
    ) -> Result<Self, SpatialError> {
        config.validate()?;
        let config = config.canonicalized();
        let req = config.requirements()?;
        if buffers.page_data.len() < req.page_data
            || buffers.page_refs.len() < req.page_refs
            || buffers.front_pages.len() < req.tile_tables
            || buffers.back_pages.len() < req.tile_tables
            || buffers.open_mask.len() < req.cells_per_layer
            || buffers.portals.len() < req.portals
            || buffers.row_center.len() < req.row_scratch
            || buffers.row_north.len() < req.row_scratch
            || buffers.row_south.len() < req.row_scratch
            || buffers.row_west.len() < req.row_scratch
            || buffers.row_east.len() < req.row_scratch
            || buffers.row_open.len() < req.row_scratch
            || buffers.row_out.len() < req.row_scratch
            || buffers.candidate_keys.len() < req.cells_per_layer
        {
            return Err(SpatialError::CapacityExceeded);
        }
        let tile_stride = config.tile_stride_f32()?;
        let total_tiles = req.tile_tables;

        let page_data = &mut buffers.page_data[..req.page_data];
        page_data.fill(0.0_f32);
        let page_refs = &mut buffers.page_refs[..req.page_refs];
        let front_pages = &mut buffers.front_pages[..total_tiles];
        let back_pages = &mut buffers.back_pages[..total_tiles];
        let (free_head, free_count) = init_pages(page_refs, front_pages, back_pages);
        let open_mask = &mut buffers.open_mask[..req.cells_per_layer];
        open_mask.fill(1u8);
        let portals = &mut buffers.portals[..req.portals];
        portals.fill(FloorPortal::default());
        let row_center = &mut buffers.row_center[..req.row_scratch];
        row_center.fill(0.0_f32);
        let row_north = &mut buffers.row_north[..req.row_scratch];
        row_north.fill(0.0_f32);
        let row_south = &mut buffers.row_south[..req.row_scratch];
        row_south.fill(0.0_f32);
        let row_west = &mut buffers.row_west[..req.row_scratch];
        row_west.fill(0.0_f32);
        let row_east = &mut buffers.row_east[..req.row_scratch];
        row_east.fill(0.0_f32);
        let row_open = &mut buffers.row_open[..req.row_scratch];
        row_open.fill(0.0_f32);
        let row_out = &mut buffers.row_out[..req.row_scratch];
        row_out.fill(0.0_f32);
        let candidate_keys = &mut buffers.candidate_keys[..req.cells_per_layer];
        candidate_keys.fill(TargetKey::None);

        let config_hash = compute_grid_config_hash(&config);
        let mut field = Self {
            config,
            config_hash,
            source_id: FieldSourceId::derive(b"spatial.source.grid.v1", &config_hash),
            tile_stride,
            total_tiles,
            revision: FieldRevision(0),
            origin_chunk_x: config.origin_chunk_x,
            origin_chunk_y: config.origin_chunk_y,
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            portal_cursor: 0,
            portal_net: 0.0,
            staged_completed_tick: u64::MAX,
            has_staged_commit: false,
            portal_count: 0,
            pool_id: crate::next_instance_id(),
            pool_epoch: 1,
            commit_epoch: 1,
            free_head,
            free_count,
            cow_copy_count: 0,
            page_data: MutBuf::borrowed(page_data),
            page_refs: MutBuf::borrowed(page_refs),
            front_pages: MutBuf::borrowed(front_pages),
            back_pages: MutBuf::borrowed(back_pages),
            open_mask: MutBuf::borrowed(open_mask),
            portals: MutBuf::borrowed(portals),
            row_center: MutBuf::borrowed(row_center),
            row_north: MutBuf::borrowed(row_north),
            row_south: MutBuf::borrowed(row_south),
            row_west: MutBuf::borrowed(row_west),
            row_east: MutBuf::borrowed(row_east),
            row_open: MutBuf::borrowed(row_open),
            row_out: MutBuf::borrowed(row_out),
            candidate_keys: MutBuf::borrowed(candidate_keys),
            candidate_len: 0,
        };
        field.rebuild_candidate_keys();
        Ok(field)
    }

    /// Grid configuration.
    pub const fn config(&self) -> GridConfig {
        self.config
    }

    /// Current committed [FieldRevision].
    pub const fn revision(&self) -> FieldRevision {
        self.revision
    }

    /// Logical EQS identity, derived from the field configuration by default.
    pub const fn source_id(&self) -> FieldSourceId {
        self.source_id
    }

    /// Identity and committed revision for EQS submission and revalidation.
    pub const fn source_stamp(&self) -> SourceStamp {
        SourceStamp {
            source_id: self.source_id,
            revision: self.revision,
        }
    }

    /// Bind a stable host ID before submitting queries. Use distinct IDs for independent
    /// fields with identical defaults and repeat this binding when loading a checkpoint.
    pub fn with_source_id(mut self, id: FieldSourceId) -> Self {
        self.source_id = id;
        self
    }

    /// Current logical origin chunk `(origin_chunk_x, origin_chunk_y)`.
    pub const fn origin_chunk(&self) -> (i32, i32) {
        (self.origin_chunk_x, self.origin_chunk_y)
    }

    /// Whether a multi-frame sliced diffusion pass is currently in progress.
    pub const fn is_slice_in_progress(&self) -> bool {
        self.slice_in_progress
    }

    /// Whether a completed diffusion pass is staged awaiting `F+1` publication.
    pub const fn has_staged_commit(&self) -> bool {
        self.has_staged_commit
    }

    /// Number of Copy-on-Write page copies performed so far (diagnostic metric outside digests).
    pub const fn cow_copy_count(&self) -> u64 {
        self.cow_copy_count
    }

    /// Physical page capacity, including both live buffers and snapshot headroom.
    pub const fn total_pages(&self) -> usize {
        self.config.tile_pool_pages
    }

    /// Pages immediately available for copy-on-write.
    pub const fn free_pages(&self) -> usize {
        self.free_count
    }

    /// Distinct pages referenced by live buffers or snapshots.
    pub const fn allocated_pages(&self) -> usize {
        self.total_pages() - self.free_pages()
    }

    /// Pages retained exclusively by snapshots. Each live front and back tile
    /// has its own page, so capturing a snapshot alone does not increase this count.
    pub const fn retained_snapshot_pages(&self) -> usize {
        self.allocated_pages() - 2 * self.total_tiles
    }

    /// Mark the field dirty for [UpdatePolicy::DirtyEvent].
    pub fn mark_dirty(&mut self) {
        if !self.dirty {
            self.dirty = true;
            self.pool_epoch = self.pool_epoch.wrapping_add(1);
        }
    }

    /// Map a logical [CellKey] into local grid coordinates `(floor, gy, gx)` if inside bounds.
    pub fn cell_to_local(&self, cell: CellKey) -> Option<(usize, usize, usize)> {
        if cell.floor >= self.config.floors
            || cell.local_x >= self.config.chunk_size
            || cell.local_y >= self.config.chunk_size
        {
            return None;
        }
        let rel_cx = cell.chunk_x.checked_sub(self.origin_chunk_x)?;
        let rel_cy = cell.chunk_y.checked_sub(self.origin_chunk_y)?;
        if rel_cx < 0
            || rel_cy < 0
            || rel_cx >= i32::from(self.config.chunks_x)
            || rel_cy >= i32::from(self.config.chunks_y)
        {
            return None;
        }
        let cs = usize::from(self.config.chunk_size);
        let gx = (rel_cx as usize) * cs + usize::from(cell.local_x);
        let gy = (rel_cy as usize) * cs + usize::from(cell.local_y);
        Some((usize::from(cell.floor), gy, gx))
    }

    /// Construct the logical [CellKey] for local coordinates `(floor, gy, gx)`.
    pub fn local_to_cell(&self, floor: usize, gy: usize, gx: usize) -> Option<CellKey> {
        if floor >= usize::from(self.config.floors)
            || gx >= self.config.width()
            || gy >= self.config.height()
        {
            return None;
        }
        let cs = usize::from(self.config.chunk_size);
        let cx = self.origin_chunk_x.checked_add((gx / cs) as i32)?;
        let cy = self.origin_chunk_y.checked_add((gy / cs) as i32)?;
        Some(CellKey {
            chunk_x: cx,
            chunk_y: cy,
            floor: floor as u16,
            local_x: (gx % cs) as u16,
            local_y: (gy % cs) as u16,
        })
    }

    /// Shift the logical chunk origin by relative offsets `(delta_chunks_x, delta_chunks_y)` while
    /// keeping every overlapping cell's logical [CellKey] and influence values invariant (ADR-0009).
    ///
    /// Cells shifted out of the active window are dropped; newly exposed cells start open and zero.
    /// Fails closed with zero mutation if origin arithmetic overflows or CoW pages are exhausted.
    pub fn shift_origin(
        &mut self,
        delta_chunks_x: i32,
        delta_chunks_y: i32,
    ) -> Result<(), SpatialError> {
        let new_ox = self
            .origin_chunk_x
            .checked_add(delta_chunks_x)
            .ok_or(SpatialError::InvalidField)?;
        let new_oy = self
            .origin_chunk_y
            .checked_add(delta_chunks_y)
            .ok_or(SpatialError::InvalidField)?;
        self.set_origin(new_ox, new_oy)
    }

    /// Move the logical chunk origin to absolute coordinates `(origin_chunk_x, origin_chunk_y)`
    /// while keeping every overlapping cell's logical [CellKey] and influence values invariant.
    ///
    /// No-op when the origin is unchanged. Cells outside the new window are dropped; newly exposed
    /// cells start open and zero. Fails closed with zero mutation if the window overflows `i32`
    /// coordinates or CoW pages are exhausted.
    pub fn set_origin(
        &mut self,
        origin_chunk_x: i32,
        origin_chunk_y: i32,
    ) -> Result<(), SpatialError> {
        if origin_chunk_x == self.origin_chunk_x && origin_chunk_y == self.origin_chunk_y {
            return Ok(());
        }
        let new_ox = origin_chunk_x;
        let new_oy = origin_chunk_y;
        if new_ox
            .checked_add(i32::from(self.config.chunks_x - 1))
            .is_none()
            || new_oy
                .checked_add(i32::from(self.config.chunks_y - 1))
                .is_none()
        {
            return Err(SpatialError::InvalidField);
        }

        let delta_chunks_x = i64::from(new_ox) - i64::from(self.origin_chunk_x);
        let delta_chunks_y = i64::from(new_oy) - i64::from(self.origin_chunk_y);

        let next_revision = self.revision.checked_next()?;
        // Pre-check exact CoW page availability for all back tiles before mutating anything.
        let needed_cow = (0..self.total_tiles)
            .filter(|&t| self.page_refs[self.back_pages[t] as usize] > 1)
            .count();
        if needed_cow > self.free_pages() {
            return Err(SpatialError::CapacityExceeded);
        }

        let cx_n = usize::from(self.config.chunks_x);
        let cy_n = usize::from(self.config.chunks_y);
        let floors = usize::from(self.config.floors);
        let layers = usize::from(self.config.layers);
        let cs = usize::from(self.config.chunk_size);
        let width = self.config.width();
        let height = self.config.height();

        for layer in 0..layers {
            for floor in 0..floors {
                let base = (layer * floors + floor) * self.config.tiles_per_floor();
                for ny in 0..cy_n {
                    for nx in 0..cx_n {
                        let old_cx = (nx as i64) + delta_chunks_x;
                        let old_cy = (ny as i64) + delta_chunks_y;
                        let dst_slot = base + ny * cx_n + nx;
                        let dst_page = self.ensure_unique_back_page(dst_slot)?;
                        let dst_off = (dst_page as usize) * self.tile_stride;
                        if old_cx >= 0
                            && old_cy >= 0
                            && old_cx < (cx_n as i64)
                            && old_cy < (cy_n as i64)
                        {
                            let src_slot = base + (old_cy as usize) * cx_n + (old_cx as usize);
                            let src_page = self.front_pages[src_slot] as usize;
                            let src_off = src_page * self.tile_stride;
                            let len = self.config.tile_cells();
                            for k in 0..len {
                                self.page_data[dst_off + k] = self.page_data[src_off + k];
                            }
                        } else {
                            let len = self.config.tile_cells();
                            self.page_data[dst_off..dst_off + len].fill(0.0);
                        }
                    }
                }
            }
        }
        for t in 0..self.total_tiles {
            let tmp = self.front_pages[t];
            self.front_pages[t] = self.back_pages[t];
            self.back_pages[t] = tmp;
        }

        let dy_cells = delta_chunks_y * (cs as i64);
        let dx_cells = delta_chunks_x * (cs as i64);
        for floor in 0..floors {
            let fbase = floor * width * height;
            let y_forward = dy_cells >= 0;
            let x_forward = dx_cells >= 0;
            for yi in 0..height {
                let ny = if y_forward { yi } else { height - 1 - yi };
                let oy = (ny as i64) + dy_cells;
                for xi in 0..width {
                    let nx = if x_forward { xi } else { width - 1 - xi };
                    let ox = (nx as i64) + dx_cells;
                    let val = if ox >= 0 && oy >= 0 && ox < (width as i64) && oy < (height as i64) {
                        self.open_mask[fbase + (oy as usize) * width + (ox as usize)]
                    } else {
                        1u8
                    };
                    self.open_mask[fbase + ny * width + nx] = val;
                }
            }
        }

        self.origin_chunk_x = new_ox;
        self.origin_chunk_y = new_oy;
        self.on_front_mutated(next_revision);

        let mut write = 0usize;
        for read in 0..self.portal_count {
            let p = self.portals[read];
            if self.cell_to_local(p.from).is_some() && self.cell_to_local(p.to).is_some() {
                self.portals[write] = p;
                write += 1;
            }
        }
        self.portal_count = write;
        self.rebuild_candidate_keys();
        Ok(())
    }

    /// Set whether `cell` is blocked (wall = `true`) or open (`false`).
    ///
    /// Blocked cells are zeroed on every layer so walls can never store or emit influence.
    /// Invalidates any in-flight/staged diffusion slice and bumps [FieldRevision].
    pub fn set_wall(&mut self, cell: CellKey, blocked: bool) -> Result<(), SpatialError> {
        self.set_walls_batch(&[(cell, blocked)])
    }

    /// Query whether `cell` is open (not blocked and within bounds).
    pub fn is_open(&self, cell: CellKey) -> bool {
        let Some((floor, gy, gx)) = self.cell_to_local(cell) else {
            return false;
        };
        self.open_mask[self.mask_index(floor, gy, gx)] != 0
    }

    /// Register a unique directed 2.5D portal connecting two valid in-bounds cells.
    ///
    /// Duplicate `(from, to)` portals are rejected to preserve order-independent diffusion.
    pub fn add_portal(&mut self, portal: FloorPortal) -> Result<(), SpatialError> {
        if self.portal_count >= self.config.max_portals {
            return Err(SpatialError::CapacityExceeded);
        }
        if self.cell_to_local(portal.from).is_none()
            || self.cell_to_local(portal.to).is_none()
            || portal.from == portal.to
        {
            return Err(SpatialError::InvalidField);
        }
        if self.portals[..self.portal_count]
            .iter()
            .any(|p| p.from == portal.from && p.to == portal.to)
        {
            return Err(SpatialError::InvalidField);
        }
        let next_revision = self.revision.checked_next()?;
        self.portals[self.portal_count] = portal;
        self.portal_count += 1;
        self.portals[..self.portal_count].sort_unstable_by(|a, b| {
            a.to.cmp(&b.to)
                .then_with(|| a.from.cmp(&b.from))
                .then_with(|| a.weight.cmp(&b.weight))
        });
        self.on_front_mutated(next_revision);
        Ok(())
    }

    /// Remove all directed portals and invalidate pending diffusion if any were present.
    pub fn clear_portals(&mut self) -> Result<(), SpatialError> {
        if self.portal_count != 0 {
            let next_revision = self.revision.checked_next()?;
            self.portal_count = 0;
            self.on_front_mutated(next_revision);
        }
        Ok(())
    }

    /// Write an influence value into one open cell on `layer` (triggers Tile-CoW if shared).
    ///
    /// Invalidates any in-flight/staged diffusion slice and bumps [FieldRevision].
    pub fn set_cell(
        &mut self,
        layer: u8,
        cell: CellKey,
        value: UtilityValue,
    ) -> Result<(), SpatialError> {
        if layer >= self.config.layers {
            return Err(SpatialError::InvalidField);
        }
        let (floor, gy, gx) = self.cell_to_local(cell).ok_or(SpatialError::InvalidField)?;
        if self.open_mask[self.mask_index(floor, gy, gx)] == 0 {
            return Ok(());
        }
        let next_revision = self.revision.checked_next()?;
        self.write_front_cell(usize::from(layer), floor, gy, gx, value.get())?;
        self.on_front_mutated(next_revision);
        Ok(())
    }

    /// Reset open cells on a layer, with the same CoW and revision rules as a fill.
    pub fn clear_layer(&mut self, layer: u8) -> Result<(), SpatialError> {
        self.fill_open_layer(layer, UtilityValue::ZERO)
    }

    /// Fill every open cell on `layer` with a uniform value (useful for Neumann wall invariance tests).
    ///
    /// Fails closed with zero mutation if CoW page pool capacity is insufficient.
    pub fn fill_open_layer(&mut self, layer: u8, value: UtilityValue) -> Result<(), SpatialError> {
        if layer >= self.config.layers {
            return Err(SpatialError::InvalidField);
        }
        let l = usize::from(layer);
        let floors = usize::from(self.config.floors);
        let tpf = self.config.tiles_per_floor();
        let cs = usize::from(self.config.chunk_size);
        let cx_n = usize::from(self.config.chunks_x);
        let cy_n = usize::from(self.config.chunks_y);

        let next_revision = self.revision.checked_next()?;
        // Pre-check exact distinct shared tiles containing at least one open cell.
        let mut needed = 0usize;
        for floor in 0..floors {
            for cy in 0..cy_n {
                for cx in 0..cx_n {
                    let tile = (l * floors + floor) * tpf + cy * cx_n + cx;
                    if self.page_refs[self.front_pages[tile] as usize] <= 1 {
                        continue;
                    }
                    let mut has_open = false;
                    'scan: for ly in 0..cs {
                        for lx in 0..cs {
                            if self.open_mask[self.mask_index(floor, cy * cs + ly, cx * cs + lx)]
                                != 0
                            {
                                has_open = true;
                                break 'scan;
                            }
                        }
                    }
                    if has_open {
                        needed += 1;
                    }
                }
            }
        }
        if needed > self.free_pages() {
            return Err(SpatialError::CapacityExceeded);
        }

        for floor in 0..floors {
            for gy in 0..self.config.height() {
                for gx in 0..self.config.width() {
                    if self.open_mask[self.mask_index(floor, gy, gx)] != 0 {
                        self.write_front_cell(l, floor, gy, gx, value.get())?;
                    }
                }
            }
        }
        self.on_front_mutated(next_revision);
        Ok(())
    }

    /// Splat a bounded linear-falloff Manhattan stamp around `center` using checked integer
    /// radius arithmetic (immune to signed/unsigned radius overflow).
    ///
    /// Fails closed with zero mutation if CoW page pool capacity is insufficient.
    pub fn splat_stamp(
        &mut self,
        layer: u8,
        center: CellKey,
        radius: u16,
        intensity: UtilityValue,
    ) -> Result<(), SpatialError> {
        // Historically a positive single stamp also invalidates an all-wall footprint.
        self.splat_many(layer, &[(center, radius, intensity)], true)
    }

    /// Apply Manhattan stamps in input order with one revision change for any open writes.
    /// Invalid inputs, revision overflow and insufficient CoW capacity leave the grid intact.
    pub fn splat_stamps_batch(
        &mut self,
        layer: u8,
        stamps: &[(CellKey, u16, UtilityValue)],
    ) -> Result<(), SpatialError> {
        self.splat_many(layer, stamps, false)
    }

    /// Signed east-minus-west and south-minus-north differences on the committed floor.
    /// Walls and missing neighbors use the center value. Portals do not participate.
    pub fn sample_gradient(&self, layer: u8, cell: CellKey) -> Option<(f32, f32)> {
        let (f, y, x) = self.cell_to_local(cell)?;
        if layer >= self.config.layers || self.open_mask[self.mask_index(f, y, x)] == 0 {
            return None;
        }
        let layer = usize::from(layer);
        let center = self.read_front_cell(layer, f, y, x);
        let at = |gy, gx| {
            if gy < self.config.height()
                && gx < self.config.width()
                && self.open_mask[self.mask_index(f, gy, gx)] != 0
            {
                self.read_front_cell(layer, f, gy, gx)
            } else {
                center
            }
        };
        Some((
            canon_signed_f32(at(y, x + 1) - at(y, x.wrapping_sub(1))),
            canon_signed_f32(at(y + 1, x) - at(y.wrapping_sub(1), x)),
        ))
    }

    /// Sample in input order, leaving the entire output untouched on capacity failure.
    pub fn sample_batch(
        &self,
        layer: u8,
        cells: &[CellKey],
        out: &mut [Option<FieldSample>],
    ) -> Result<(), SpatialError> {
        if out.len() < cells.len() {
            return Err(SpatialError::CapacityExceeded);
        }
        for (&cell, slot) in cells.iter().zip(out) {
            *slot = self.sample(layer, cell);
        }
        Ok(())
    }

    /// Sample one cell from the committed front buffer with its [FieldRevision].
    pub fn sample(&self, layer: u8, cell: CellKey) -> Option<FieldSample> {
        if layer >= self.config.layers {
            return None;
        }
        let (floor, gy, gx) = self.cell_to_local(cell)?;
        let raw = self.read_front_cell(usize::from(layer), floor, gy, gx);
        let value = UtilityValue::try_new(canon_nonneg_f32(raw)).ok()?;
        Some(FieldSample {
            revision: self.revision,
            value,
        })
    }

    /// Return whether an update should start on `tick` under `config.update_policy`.
    pub const fn should_start_update(&self, tick: Tick) -> bool {
        if self.slice_in_progress {
            return true;
        }
        match self.config.update_policy {
            UpdatePolicy::EveryTick => true,
            UpdatePolicy::Periodic { period } => tick.0.is_multiple_of(period as u64),
            UpdatePolicy::DirtyEvent => self.dirty,
        }
    }

    /// Number of completed (layer, portal) transfers in the current pass.
    pub const fn portal_cursor(&self) -> usize {
        self.portal_cursor
    }

    /// Advance at most `max_cells` work units. Each cell and each subsequent
    /// (layer, portal) transfer, including a blocked transfer, costs one unit.
    ///
    /// Uses the zero-flux Neumann wall-masked `verim::simd::Simd` stencil. Results are written
    /// only into the staged back buffer and become readable at `F+1` via [`Self::prepare_commit`] /
    /// [`Self::publish_commit`]. Fails closed with zero mutation if CoW pages are exhausted.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::CapacityExceeded`] if Tile-CoW page allocation cannot acquire a
    /// writable back page without mutating a shared snapshot page.
    pub fn step_slice(
        &mut self,
        tick: Tick,
        max_cells: u32,
        simd_mode: SimdMode,
    ) -> Result<u32, SpatialError> {
        if max_cells == 0 || self.has_staged_commit {
            return Ok(0);
        }
        if !self.should_start_update(tick) {
            return Ok(0);
        }

        let layers = usize::from(self.config.layers);
        let floors = usize::from(self.config.floors);
        let width = self.config.width();
        let height = self.config.height();
        let cells_per_floor = width * height;
        let total_work = layers * floors * cells_per_floor;

        let start_cursor = self.slice_cursor;
        let take = (total_work - start_cursor).min(max_cells as usize);
        let end_cursor = start_cursor + take;
        let portal_work = layers * self.portal_count;
        let transfers = (portal_work - self.portal_cursor).min(max_cells as usize - take);
        let portal_end = self.portal_cursor + transfers;

        let needed_cow = self.count_slice_cow_pages(start_cursor, end_cursor, portal_end);
        if needed_cow > self.free_pages() {
            return Err(SpatialError::CapacityExceeded);
        }

        if !self.slice_in_progress {
            self.slice_in_progress = true;
            self.slice_cursor = 0;
            // Consume prior dirty request at pass start so `mark_dirty()` arriving while the
            // staged commit awaits F+1 publication is preserved for the next pass.
            self.dirty = false;
        }

        let level = SimdLevel::resolve(simd_mode);
        let cs = usize::from(self.config.chunk_size);
        let chunks_x = usize::from(self.config.chunks_x);
        let tpf = self.config.tiles_per_floor();
        let stride = self.tile_stride;

        let cells_per_layer = floors * cells_per_floor;
        let mut cursor = start_cursor;
        while cursor < end_cursor {
            let layer = cursor / cells_per_layer;
            if self.config.is_layer_static(layer as u8) {
                cursor = end_cursor.min((layer + 1) * cells_per_layer);
                continue;
            }
            let LayerDiffusion { diffusion, decay } = self.config.layer_diffusion(layer as u8);
            let retain = 1.0 - decay;
            let rem_l = cursor % cells_per_layer;
            let floor = rem_l / cells_per_floor;
            let rem_f = rem_l % cells_per_floor;
            let gy = rem_f / width;
            let gx_start = rem_f % width;
            let row_rem = width - gx_start;
            let row_span = row_rem.min(end_cursor - cursor);

            let tile_plane = (layer * floors + floor) * tpf;
            let cy = gy / cs;
            let ly = gy % cs;
            let y_n = gy.saturating_sub(1);
            let cy_n = y_n / cs;
            let ly_n = y_n % cs;
            let y_s = (gy + 1).min(height - 1);
            let cy_s = y_s / cs;
            let ly_s = y_s % cs;

            let mask_plane = floor * cells_per_floor;
            let mask_c_row = mask_plane + gy * width;
            let mask_n_row = mask_plane + y_n * width;
            let mask_s_row = mask_plane + y_s * width;

            // Process one chunk segment at a time: ZERO runtime divisions inside the cell loop
            // and ONE Tile-CoW check + contiguous slice writeback per chunk segment!
            let mut gx_cur = gx_start;
            let gx_end_row = gx_start + row_span;
            while gx_cur < gx_end_row {
                let cx = gx_cur / cs;
                let lx_start = gx_cur % cs;
                let seg_len = (cs - lx_start).min(gx_end_row - gx_cur);

                let tile_c = tile_plane + cy * chunks_x + cx;
                let fp_c = self.front_pages[tile_c] as usize;
                let fp_n = self.front_pages[tile_plane + cy_n * chunks_x + cx] as usize;
                let fp_s = self.front_pages[tile_plane + cy_s * chunks_x + cx] as usize;
                let row_off_c = fp_c * stride + ly * cs;
                let row_off_n = fp_n * stride + ly_n * cs;
                let row_off_s = fp_s * stride + ly_s * cs;

                let west_chunk_val = if lx_start == 0 && cx > 0 {
                    let fp_w = self.front_pages[tile_c - 1] as usize;
                    self.page_data[fp_w * stride + ly * cs + (cs - 1)]
                } else {
                    0.0
                };
                let east_chunk_val = if lx_start + seg_len == cs && cx + 1 < chunks_x {
                    let fp_e = self.front_pages[tile_c + 1] as usize;
                    self.page_data[fp_e * stride + ly * cs]
                } else {
                    0.0
                };

                let mut fast_open = seg_len == cs && cs.is_multiple_of(MAX_SIMD_LANES);
                if fast_open {
                    let gx_lo = gx_cur.saturating_sub(usize::from(cx > 0));
                    let gx_hi = (gx_cur + cs + usize::from(cx + 1 < chunks_x)).min(width);
                    fast_open = self.open_mask[mask_c_row + gx_lo..mask_c_row + gx_hi]
                        .iter()
                        .all(|&m| m != 0)
                        && self.open_mask[mask_n_row + gx_cur..mask_n_row + gx_cur + cs]
                            .iter()
                            .all(|&m| m != 0)
                        && self.open_mask[mask_s_row + gx_cur..mask_s_row + gx_cur + cs]
                            .iter()
                            .all(|&m| m != 0);
                }

                if fast_open {
                    let center_row = &self.page_data[row_off_c..row_off_c + cs];
                    let north_row = &self.page_data[row_off_n..row_off_n + cs];
                    let south_row = &self.page_data[row_off_s..row_off_s + cs];
                    self.row_west[0] = if cx > 0 {
                        west_chunk_val
                    } else {
                        center_row[0]
                    };
                    self.row_west[1..cs].copy_from_slice(&center_row[..cs - 1]);
                    self.row_east[..cs - 1].copy_from_slice(&center_row[1..cs]);
                    self.row_east[cs - 1] = if cx + 1 < chunks_x {
                        east_chunk_val
                    } else {
                        center_row[cs - 1]
                    };

                    dispatch_simd(
                        level,
                        NeumannOpenRowKernel {
                            span: cs,
                            diffusion,
                            retain,
                            center: center_row,
                            north: north_row,
                            south: south_row,
                            west: &self.row_west,
                            east: &self.row_east,
                            out: &mut self.row_out,
                        },
                    );
                } else {
                    {
                        let center_row = &self.page_data[row_off_c..row_off_c + cs];
                        let north_row = &self.page_data[row_off_n..row_off_n + cs];
                        let south_row = &self.page_data[row_off_s..row_off_s + cs];
                        let mc = &self.open_mask[mask_c_row..mask_c_row + width];
                        let mn = &self.open_mask[mask_n_row..mask_n_row + width];
                        let ms = &self.open_mask[mask_s_row..mask_s_row + width];

                        for i in 0..seg_len {
                            let lx = lx_start + i;
                            let gx = gx_cur + i;
                            let c_open = mc[gx] != 0;
                            if c_open {
                                let c_val = center_row[lx];
                                self.row_open[i] = 1.0;
                                self.row_center[i] = c_val;
                                self.row_north[i] = if mn[gx] != 0 { north_row[lx] } else { c_val };
                                self.row_south[i] = if ms[gx] != 0 { south_row[lx] } else { c_val };
                                self.row_west[i] = if lx > 0 {
                                    if mc[gx - 1] != 0 {
                                        center_row[lx - 1]
                                    } else {
                                        c_val
                                    }
                                } else if cx > 0 && mc[gx - 1] != 0 {
                                    west_chunk_val
                                } else {
                                    c_val
                                };
                                self.row_east[i] = if lx + 1 < cs {
                                    if mc[gx + 1] != 0 {
                                        center_row[lx + 1]
                                    } else {
                                        c_val
                                    }
                                } else if cx + 1 < chunks_x && mc[gx + 1] != 0 {
                                    east_chunk_val
                                } else {
                                    c_val
                                };
                            } else {
                                self.row_open[i] = 0.0;
                                self.row_center[i] = 0.0;
                                self.row_north[i] = 0.0;
                                self.row_south[i] = 0.0;
                                self.row_west[i] = 0.0;
                                self.row_east[i] = 0.0;
                            }
                        }
                    }
                    for pad in seg_len..seg_len + MAX_SIMD_LANES {
                        self.row_open[pad] = 0.0;
                        self.row_center[pad] = 0.0;
                        self.row_north[pad] = 0.0;
                        self.row_south[pad] = 0.0;
                        self.row_west[pad] = 0.0;
                        self.row_east[pad] = 0.0;
                    }

                    dispatch_simd(
                        level,
                        NeumannRowKernel {
                            span: seg_len,
                            diffusion,
                            retain,
                            center: &self.row_center,
                            north: &self.row_north,
                            south: &self.row_south,
                            west: &self.row_west,
                            east: &self.row_east,
                            open: &self.row_open,
                            out: &mut self.row_out,
                        },
                    );
                }

                let bp = self.ensure_unique_back_page(tile_c)? as usize;
                let dst_off = bp * stride + ly * cs + lx_start;
                self.page_data[dst_off..dst_off + seg_len]
                    .copy_from_slice(&self.row_out[..seg_len]);
                gx_cur += seg_len;
            }
            cursor += row_span;
        }

        self.slice_cursor = end_cursor;
        if transfers != 0 {
            self.apply_portals_to_back(portal_end)?;
        }
        // Cursor progress alone invalidates wire tokens, even on static layers.
        self.pool_epoch = self.pool_epoch.wrapping_add(1);
        if end_cursor == total_work && portal_end == portal_work {
            self.slice_in_progress = false;
            self.slice_cursor = 0;
            self.portal_cursor = 0;
            self.has_staged_commit = true;
            // Strict F+1 visibility boundary (`tick.0 > staged_completed_tick`, safe even at u64::MAX).
            self.staged_completed_tick = tick.0;
            self.commit_epoch = self.commit_epoch.wrapping_add(1);
        }

        Ok((take + transfers) as u32)
    }

    /// Spend up to the remaining cell and portal budget without publishing.
    pub fn finish_slices(
        &mut self,
        tick: Tick,
        max_work: u32,
        simd_mode: SimdMode,
    ) -> Result<crate::SliceFinishReport, SpatialError> {
        let work_used = self.step_slice(tick, max_work, simd_mode)?;
        Ok(crate::SliceFinishReport {
            work_used,
            completed: self.has_staged_commit || !self.should_start_update(tick),
        })
    }

    /// Validate phase of joint commit (ADR-0007). Publishes staged updates once `tick > completed_tick`.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::RevisionOverflow`] if advancing [`FieldRevision`] would overflow `u64`.
    pub fn prepare_commit(&self, tick: Tick) -> Result<PreparedGridCommit, SpatialError> {
        let publish_staged = self.has_staged_commit && tick.0 > self.staged_completed_tick;
        let next_revision = if publish_staged {
            self.revision.checked_next()?
        } else {
            self.revision
        };
        Ok(PreparedGridCommit {
            pool_id: self.pool_id,
            commit_epoch: self.commit_epoch,
            publish_staged,
            next_revision,
        })
    }

    /// Infallible publish phase of joint commit (ADR-0007).
    ///
    /// # Panics
    ///
    /// Panics if `prepared` belongs to another grid instance or is stale.
    pub fn publish_commit(&mut self, prepared: PreparedGridCommit) {
        assert_eq!(
            prepared.pool_id, self.pool_id,
            "PreparedGridCommit belongs to a different ChunkedGridField"
        );
        assert_eq!(
            prepared.commit_epoch, self.commit_epoch,
            "stale PreparedGridCommit token"
        );
        if prepared.publish_staged {
            assert!(self.has_staged_commit, "staged commit missing");
            let tiles = self.config.tiles_per_floor() * usize::from(self.config.floors);
            for layer in 0..self.config.layers {
                if !self.config.is_layer_static(layer) {
                    let start = usize::from(layer) * tiles;
                    self.front_pages[start..start + tiles]
                        .swap_with_slice(&mut self.back_pages[start..start + tiles]);
                }
            }
            self.revision = prepared.next_revision;
            self.has_staged_commit = false;
            self.staged_completed_tick = u64::MAX;
            self.commit_epoch = self.commit_epoch.wrapping_add(1);
            self.pool_epoch = self.pool_epoch.wrapping_add(1);
        }
    }

    /// Convenience standalone commit ([`Self::prepare_commit`] + [`Self::publish_commit`]).
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::RevisionOverflow`] if advancing [`FieldRevision`] would overflow `u64`.
    pub fn commit(&mut self, tick: Tick) -> Result<FieldRevision, SpatialError> {
        let prepared = self.prepare_commit(tick)?;
        let rev = prepared.next_revision;
        self.publish_commit(prepared);
        Ok(rev)
    }

    /// Convenience standalone restore ([`Self::prepare_restore`] + [`Self::publish_restore`]).
    ///
    /// # Errors
    ///
    /// Forwards any validation error from [`Self::prepare_restore`] without mutating live state.
    pub fn restore(&mut self, slot: &GridSnapshot<'_>) -> Result<(), SpatialError> {
        let prepared = self.prepare_restore(slot)?;
        self.publish_restore(prepared);
        Ok(())
    }

    /// Capture logical state + Tile-CoW page handles into `slot` without copying cold pixels.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::InvalidField`] if `slot` belongs to a different grid pool, or
    /// [`SpatialError::CapacityExceeded`] if `slot` buffers are undersized or tile refcounts
    /// reach `u32` limits.
    pub fn capture(&mut self, slot: &mut GridSnapshot<'_>) -> Result<(), SpatialError> {
        if slot.valid && slot.owner_pool_id != Some(self.pool_id) {
            return Err(SpatialError::InvalidField);
        }
        if slot.front_pages.len() < self.total_tiles
            || slot.back_pages.len() < self.total_tiles
            || slot.open_mask.len() < self.open_mask.len()
            || slot.portals.len() < self.portal_count
        {
            return Err(SpatialError::CapacityExceeded);
        }
        // Pre-check refcount overflow before recycling/mutating anything.
        for t in 0..self.total_tiles {
            let fp = self.front_pages[t] as usize;
            let bp = self.back_pages[t] as usize;
            if self.page_refs[fp] >= MAX_REFS || self.page_refs[bp] >= MAX_REFS {
                return Err(SpatialError::CapacityExceeded);
            }
        }
        if slot.valid {
            self.recycle(slot)?;
        }
        for t in 0..self.total_tiles {
            let fp = self.front_pages[t];
            let bp = self.back_pages[t];
            slot.front_pages[t] = fp;
            slot.back_pages[t] = bp;
            self.page_refs[fp as usize] += 1;
            self.page_refs[bp as usize] += 1;
        }
        slot.open_mask[..self.open_mask.len()].copy_from_slice(&self.open_mask);
        slot.portals[..self.portal_count].copy_from_slice(&self.portals[..self.portal_count]);
        slot.owner_pool_id = Some(self.pool_id);
        slot.config_hash = self.config_hash;
        slot.revision = self.revision;
        slot.origin_chunk_x = self.origin_chunk_x;
        slot.origin_chunk_y = self.origin_chunk_y;
        slot.dirty = self.dirty;
        slot.slice_in_progress = self.slice_in_progress;
        slot.slice_cursor = self.slice_cursor;
        slot.portal_cursor = self.portal_cursor;
        slot.portal_net = self.portal_net;
        slot.staged_completed_tick = self.staged_completed_tick;
        slot.has_staged_commit = self.has_staged_commit;
        slot.portal_count = self.portal_count;
        slot.canonical_digest = None;
        slot.valid = true;
        self.pool_epoch = self.pool_epoch.wrapping_add(1);
        Ok(())
    }

    /// Capture Tile-CoW page handles AND eagerly compute the canonical BLAKE3 digest.
    ///
    /// # Errors
    ///
    /// Forwards any error from [`Self::capture`].
    pub fn capture_with_digest(&mut self, slot: &mut GridSnapshot<'_>) -> Result<(), SpatialError> {
        self.capture(slot)?;
        slot.canonical_digest = Some(self.canonical_digest());
        Ok(())
    }

    /// Validate phase of joint atomic restore (ADR-0007).
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::InvalidField`] if `slot` is invalid, belongs to another grid pool,
    /// fails internal invariant checks, or fails its canonical BLAKE3 digest check (when captured
    /// via [`Self::capture_with_digest`]).
    pub fn prepare_restore<'a, 'snap>(
        &self,
        slot: &'a GridSnapshot<'snap>,
    ) -> Result<PreparedGridRestore<'a, 'snap>, SpatialError> {
        if !slot.valid
            || slot.owner_pool_id != Some(self.pool_id)
            || slot.config_hash != self.config_hash
            || slot.front_pages.len() < self.total_tiles
            || slot.back_pages.len() < self.total_tiles
            || slot.open_mask.len() < self.open_mask.len()
            || slot.portal_count > self.config.max_portals
            || slot.portals.len() < slot.portal_count
            || slot
                .origin_chunk_x
                .checked_add(i32::from(self.config.chunks_x - 1))
                .is_none()
            || slot
                .origin_chunk_y
                .checked_add(i32::from(self.config.chunks_y - 1))
                .is_none()
        {
            return Err(SpatialError::InvalidField);
        }
        slot.metadata()
            .validate_progress(&self.config, slot.portal_count, |i| {
                slot.portals[i - 1].to == slot.portals[i].to
            })?;
        for t in 0..self.total_tiles {
            let fp = slot.front_pages[t] as usize;
            let bp = slot.back_pages[t] as usize;
            if fp >= self.page_refs.len()
                || bp >= self.page_refs.len()
                || self.page_refs[fp] == 0
                || self.page_refs[bp] == 0
                || self.page_refs[fp] >= MAX_REFS
                || self.page_refs[bp] >= MAX_REFS
            {
                return Err(SpatialError::InvalidField);
            }
        }
        if let Some(expected) = slot.canonical_digest {
            let actual = self.digest_pages(
                slot.metadata(),
                &slot.front_pages[..self.total_tiles],
                &slot.back_pages[..self.total_tiles],
                &slot.open_mask[..self.open_mask.len()],
                &slot.portals[..slot.portal_count],
            );
            if actual != expected {
                return Err(SpatialError::InvalidField);
            }
        }
        Ok(PreparedGridRestore {
            pool_id: self.pool_id,
            pool_epoch: self.pool_epoch,
            slot,
        })
    }

    /// Publish the validated snapshot.
    ///
    /// # Panics
    ///
    /// Panics if `prepared` was created for a different [`ChunkedGridField`] instance or a stale
    /// commit epoch.
    pub fn publish_restore(&mut self, prepared: PreparedGridRestore<'_, '_>) {
        assert_eq!(
            prepared.pool_id, self.pool_id,
            "foreign PreparedGridRestore"
        );
        assert_eq!(
            prepared.pool_epoch, self.pool_epoch,
            "stale PreparedGridRestore"
        );
        let slot = prepared.slot;
        for t in 0..self.total_tiles {
            let new_fp = slot.front_pages[t];
            let new_bp = slot.back_pages[t];
            let old_fp = self.front_pages[t];
            let old_bp = self.back_pages[t];
            if new_fp != old_fp {
                self.page_refs[new_fp as usize] += 1;
                self.release_page(old_fp);
                self.front_pages[t] = new_fp;
            }
            if new_bp != old_bp {
                self.page_refs[new_bp as usize] += 1;
                self.release_page(old_bp);
                self.back_pages[t] = new_bp;
            }
        }
        let mask_len = self.open_mask.len();
        self.open_mask.copy_from_slice(&slot.open_mask[..mask_len]);
        self.portals[..slot.portal_count].copy_from_slice(&slot.portals[..slot.portal_count]);
        self.portal_count = slot.portal_count;
        self.revision = slot.revision;
        self.origin_chunk_x = slot.origin_chunk_x;
        self.origin_chunk_y = slot.origin_chunk_y;
        self.dirty = slot.dirty;
        self.slice_in_progress = slot.slice_in_progress;
        self.slice_cursor = slot.slice_cursor;
        self.portal_cursor = slot.portal_cursor;
        self.portal_net = slot.portal_net;
        self.staged_completed_tick = slot.staged_completed_tick;
        self.has_staged_commit = slot.has_staged_commit;
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
        self.pool_epoch = self.pool_epoch.wrapping_add(1);
        self.rebuild_candidate_keys();
    }

    /// Checked release of Tile-CoW page references owned by `slot`, rejecting foreign snapshots.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::InvalidField`] if `slot` belongs to a different grid pool.
    pub fn recycle(&mut self, slot: &mut GridSnapshot<'_>) -> Result<(), SpatialError> {
        if !slot.valid {
            return Ok(());
        }
        if slot.owner_pool_id != Some(self.pool_id)
            || slot.front_pages.len() < self.total_tiles
            || slot.back_pages.len() < self.total_tiles
        {
            return Err(SpatialError::InvalidField);
        }
        for t in 0..self.total_tiles {
            self.release_page(slot.front_pages[t]);
            self.release_page(slot.back_pages[t]);
            slot.front_pages[t] = NO_PAGE;
            slot.back_pages[t] = NO_PAGE;
        }
        slot.valid = false;
        slot.canonical_digest = None;
        slot.owner_pool_id = None;
        self.pool_epoch = self.pool_epoch.wrapping_add(1);
        Ok(())
    }

    /// Canonical BLAKE3 digest of ALL authoritative logical grid state (ADR-0008).
    ///
    /// Strictly excludes `FieldLayoutSkew`, physical page handles, `pool_id`, and `cow_copy_count`.
    pub fn canonical_digest(&self) -> [u8; 32] {
        self.digest_pages(
            self.metadata(),
            &self.front_pages,
            &self.back_pages,
            &self.open_mask,
            self.portals_slice(),
        )
    }

    /// The caller has verified that the snapshot belongs to this pool.
    pub(crate) fn snapshot_digest(&self, base: &GridSnapshot<'_>) -> [u8; 32] {
        base.canonical_digest.unwrap_or_else(|| {
            self.digest_pages(
                base.metadata(),
                &base.front_pages,
                &base.back_pages,
                &base.open_mask[..self.open_mask.len()],
                &base.portals[..base.portal_count],
            )
        })
    }

    fn digest_pages(
        &self,
        meta: GridMetadata,
        front: &[u32],
        back: &[u32],
        mask: &[u8],
        portals: &[FloorPortal],
    ) -> [u8; 32] {
        let total = self.total_tiles * self.config.tile_cells();
        let mut h = meta.hasher(&self.config_hash, mask, total);
        let back_count = meta.back_count(total);
        let cs = usize::from(self.config.chunk_size);
        let cols = usize::from(self.config.chunks_x);
        let mut linear = 0;
        // Flatten layer, floor and chunk row while retaining global cell row order.
        for row in (0..self.total_tiles).step_by(cols) {
            for ly in 0..cs {
                for ti in row..row + cols {
                    let f = self.wire_page(front[ti]);
                    let b = self.wire_page(self.config.logical_tile_page(front, back, ti, true));
                    for local in ly * cs..(ly + 1) * cs {
                        h.update(&canon_nonneg_f32(f[local]).to_bits().to_le_bytes());
                        if linear < back_count {
                            h.update(&canon_nonneg_f32(b[local]).to_bits().to_le_bytes());
                        }
                        linear += 1;
                    }
                }
            }
        }
        h.update(&(portals.len() as u64).to_le_bytes());
        for p in portals {
            p.hash_into(&mut h);
        }
        h.finalize()
    }

    // ---- Internal wire & storage helpers ----

    pub(crate) const fn config_hash(&self) -> [u8; 32] {
        self.config_hash
    }

    pub(crate) const fn pool_id(&self) -> u64 {
        self.pool_id
    }

    pub(crate) const fn pool_epoch(&self) -> u64 {
        self.pool_epoch
    }

    pub(crate) fn set_wire_portal(&mut self, idx: usize, portal: FloorPortal) {
        self.portals[idx] = portal;
    }

    pub(crate) fn metadata(&self) -> GridMetadata {
        GridMetadata {
            revision: self.revision,
            origin: (self.origin_chunk_x, self.origin_chunk_y),
            dirty: self.dirty,
            slice_in_progress: self.slice_in_progress,
            slice_cursor: self.slice_cursor,
            portal_cursor: self.portal_cursor,
            portal_net: self.portal_net,
            has_staged_commit: self.has_staged_commit,
            staged_completed_tick: self.staged_completed_tick,
        }
    }

    pub(crate) fn wire_page(&self, page: u32) -> &[f32] {
        let start = page as usize * self.tile_stride;
        &self.page_data[start..start + self.config.tile_cells()]
    }

    pub(crate) fn wire_tile_page(&self, ti: usize, back: bool) -> u32 {
        self.config
            .logical_tile_page(&self.front_pages, &self.back_pages, ti, back)
    }

    pub(crate) fn wire_tile_shared(&self, ti: usize, back: bool) -> bool {
        let page = if back {
            self.back_pages[ti]
        } else {
            self.front_pages[ti]
        };
        self.page_refs[page as usize] > 1
    }

    pub(crate) fn wire_tile_mut(&mut self, ti: usize, back: bool) -> &mut [f32] {
        let page = if back {
            self.ensure_unique_back_page(ti)
        } else {
            self.ensure_unique_front_page(ti)
        }
        .expect("wire restore pre-verified CoW page capacity");
        let start = page as usize * self.tile_stride;
        &mut self.page_data[start..start + self.config.tile_cells()]
    }

    pub(crate) fn open_mask_slice(&self) -> &[u8] {
        &self.open_mask
    }

    pub(crate) fn portals_slice(&self) -> &[FloorPortal] {
        &self.portals[..self.portal_count]
    }

    pub(crate) fn read_front_canonical(
        &self,
        layer: usize,
        floor: usize,
        gy: usize,
        gx: usize,
    ) -> f32 {
        canon_nonneg_f32(self.read_front_cell(layer, floor, gy, gx))
    }

    pub(crate) fn read_back_canonical(
        &self,
        layer: usize,
        floor: usize,
        gy: usize,
        gx: usize,
    ) -> f32 {
        canon_nonneg_f32(self.read_back_cell(layer, floor, gy, gx))
    }

    pub(crate) fn wire_cow_needed(&self, back_count: usize) -> usize {
        let front = self
            .front_pages
            .iter()
            .filter(|&&page| self.page_refs[page as usize] > 1)
            .count();
        front + self.count_cell_cow_pages(0, back_count)
    }

    pub(crate) fn has_free_cow_pages(&self, needed: usize) -> bool {
        needed <= self.free_pages()
    }

    /// Infallibly replace logical state during wire restore (caller MUST pre-validate CoW pages!).
    pub(crate) fn install_wire_metadata(
        &mut self,
        meta: GridMetadata,
        open_mask: Option<&[u8]>,
        portal_count: usize,
    ) {
        if let Some(mask) = open_mask {
            self.open_mask.copy_from_slice(mask);
        }
        let shifted = self.origin_chunk() != meta.origin;
        self.portal_count = portal_count;
        self.revision = meta.revision;
        (self.origin_chunk_x, self.origin_chunk_y) = meta.origin;
        self.dirty = meta.dirty;
        self.slice_in_progress = meta.slice_in_progress;
        self.slice_cursor = meta.slice_cursor;
        self.portal_cursor = meta.portal_cursor;
        self.portal_net = meta.portal_net;
        self.has_staged_commit = meta.has_staged_commit;
        self.staged_completed_tick = meta.staged_completed_tick;
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
        self.pool_epoch = self.pool_epoch.wrapping_add(1);
        if shifted {
            self.rebuild_candidate_keys();
        }
    }

    pub(crate) fn write_front_wire_cell(
        &mut self,
        layer: usize,
        floor: usize,
        gy: usize,
        gx: usize,
        value: f32,
    ) {
        self.write_front_cell(layer, floor, gy, gx, value)
            .expect("wire restore pre-verified CoW page capacity");
    }

    pub(crate) fn write_back_wire_cell(
        &mut self,
        layer: usize,
        floor: usize,
        gy: usize,
        gx: usize,
        value: f32,
    ) {
        self.write_back_cell(layer, floor, gy, gx, value)
            .expect("wire restore pre-verified CoW page capacity");
    }

    #[inline]
    fn on_front_mutated(&mut self, next_revision: FieldRevision) {
        self.slice_in_progress = false;
        self.slice_cursor = 0;
        self.portal_cursor = 0;
        self.portal_net = 0.0;
        self.has_staged_commit = false;
        self.staged_completed_tick = u64::MAX;
        self.dirty = true;
        self.revision = next_revision;
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
        self.pool_epoch = self.pool_epoch.wrapping_add(1);
    }

    // Flatten (layer, floor, chunk_y) into bands. Within each band, a
    // row-major interval touches a single span, two wrapped spans, or all tiles.
    fn count_cell_cow_pages(&self, mut start: usize, end: usize) -> usize {
        let cs = usize::from(self.config.chunk_size);
        let cols = usize::from(self.config.chunks_x);
        let width = self.config.width();
        let band = width * cs;
        let cells_per_layer = width * self.config.height() * usize::from(self.config.floors);
        let mut needed = 0;
        while start < end {
            let layer = start / cells_per_layer;
            if self.config.is_layer_static(layer as u8) {
                start = (layer + 1) * cells_per_layer;
                continue;
            }
            let base = start / band * cols;
            let stop = end.min(start - start % band + band);
            let first = start % width / cs;
            let last = (stop - 1) % width / cs;
            let rows = (stop - 1) / width - start / width;
            let shared = |range: core::ops::Range<usize>| {
                range
                    .filter(|&col| self.wire_tile_shared(base + col, true))
                    .count()
            };
            needed += match rows {
                0 => shared(first..last + 1),
                1 if first > last => shared(first..cols) + shared(0..last + 1),
                _ => shared(0..cols),
            };
            start = stop;
        }
        needed
    }

    fn portal_group(&self, cursor: usize, limit: usize) -> PortalGroup<'_> {
        let first = cursor % self.portal_count;
        let to = self.portals[first].to;
        let stop = self.portal_count.min(first + (limit - cursor));
        let mut end = first + 1;
        while end < stop && self.portals[end].to == to {
            end += 1;
        }
        PortalGroup {
            layer: cursor / self.portal_count,
            entries: &self.portals[first..end],
            complete: end == self.portal_count || self.portals[end].to != to,
            prior_net: if cursor == self.portal_cursor {
                self.portal_net
            } else {
                0.0
            },
        }
    }

    fn count_slice_cow_pages(&self, start: usize, end: usize, portal_end: usize) -> usize {
        let mut needed = self.count_cell_cow_pages(start, end);
        if start == 0 && end == self.total_tiles * self.config.tile_cells() {
            // A single-shot diffusion already accounts for every destination.
            return needed;
        }
        let mut cursor = self.portal_cursor;
        let mut previous = None;
        // Portals are sorted by destination CellKey, with all chunk coordinates
        // before local coordinates. Each destination tile is therefore contiguous.
        while cursor < portal_end {
            let group = self.portal_group(cursor, portal_end);
            cursor += group.entries.len();
            if self.config.is_layer_static(group.layer as u8) {
                continue;
            }
            let to = group.entries[0].to;
            let (f, y, x) = self.cell_to_local(to).expect("validated portal");
            if !group.complete || self.open_mask[self.mask_index(f, y, x)] == 0 {
                continue;
            }
            let (tile, _) = self.tile_and_local(group.layer, f, y, x);
            if previous == Some(tile)
                || !self.wire_tile_shared(tile, true)
                || self.config.tile_prefix(tile, start) != self.config.tile_prefix(tile, end)
            {
                continue;
            }
            if group.prior_net != 0.0 || group.entries.iter().any(|p| self.is_open(p.from)) {
                previous = Some(tile);
                needed += 1;
            }
        }
        needed
    }

    #[inline(always)]
    fn mask_index(&self, floor: usize, gy: usize, gx: usize) -> usize {
        (floor * self.config.height() + gy) * self.config.width() + gx
    }

    #[inline(always)]
    fn tile_and_local(&self, layer: usize, floor: usize, gy: usize, gx: usize) -> (usize, usize) {
        let cs = usize::from(self.config.chunk_size);
        let cx = gx / cs;
        let cy = gy / cs;
        let lx = gx % cs;
        let ly = gy % cs;
        let tile = (layer * usize::from(self.config.floors) + floor)
            * self.config.tiles_per_floor()
            + cy * usize::from(self.config.chunks_x)
            + cx;
        let local = ly * cs + lx;
        (tile, local)
    }

    #[inline(always)]
    fn read_front_cell(&self, layer: usize, floor: usize, gy: usize, gx: usize) -> f32 {
        let (tile, local) = self.tile_and_local(layer, floor, gy, gx);
        let page = self.front_pages[tile] as usize;
        self.page_data[page * self.tile_stride + local]
    }

    #[inline(always)]
    fn read_back_cell(&self, layer: usize, floor: usize, gy: usize, gx: usize) -> f32 {
        let (tile, local) = self.tile_and_local(layer, floor, gy, gx);
        let page = self.back_pages[tile] as usize;
        self.page_data[page * self.tile_stride + local]
    }

    fn alloc_page(&mut self) -> Result<u32, SpatialError> {
        let page = self.free_head;
        if page == NO_FREE_PAGE {
            return Err(SpatialError::CapacityExceeded);
        }
        let link = self.page_refs[page as usize];
        debug_assert_ne!(link & FREE_PAGE_BIT, 0);
        self.free_head = if link == NO_FREE_PAGE {
            NO_FREE_PAGE
        } else {
            link & !FREE_PAGE_BIT
        };
        self.free_count -= 1;
        self.page_refs[page as usize] = 1;
        Ok(page)
    }

    fn release_page(&mut self, page: u32) {
        let refs = &mut self.page_refs[page as usize];
        debug_assert!((1..=MAX_REFS).contains(refs));
        *refs -= 1;
        if *refs == 0 {
            *refs = FREE_PAGE_BIT | self.free_head;
            self.free_head = page;
            self.free_count += 1;
        }
    }

    fn ensure_unique_front_page(&mut self, tile: usize) -> Result<u32, SpatialError> {
        let page = self.front_pages[tile];
        if self.page_refs[page as usize] <= 1 {
            return Ok(page);
        }
        let fresh = self.alloc_page()?;
        let src_off = (page as usize) * self.tile_stride;
        let dst_off = (fresh as usize) * self.tile_stride;
        let len = self.config.tile_cells();
        for k in 0..len {
            self.page_data[dst_off + k] = self.page_data[src_off + k];
        }
        self.release_page(page);
        self.front_pages[tile] = fresh;
        self.cow_copy_count += 1;
        Ok(fresh)
    }

    fn ensure_unique_back_page(&mut self, tile: usize) -> Result<u32, SpatialError> {
        let page = self.back_pages[tile];
        if self.page_refs[page as usize] <= 1 {
            return Ok(page);
        }
        let fresh = self.alloc_page()?;
        let src_off = (page as usize) * self.tile_stride;
        let dst_off = (fresh as usize) * self.tile_stride;
        let len = self.config.tile_cells();
        for k in 0..len {
            self.page_data[dst_off + k] = self.page_data[src_off + k];
        }
        self.release_page(page);
        self.back_pages[tile] = fresh;
        self.cow_copy_count += 1;
        Ok(fresh)
    }

    fn write_front_cell(
        &mut self,
        layer: usize,
        floor: usize,
        gy: usize,
        gx: usize,
        value: f32,
    ) -> Result<(), SpatialError> {
        let (tile, local) = self.tile_and_local(layer, floor, gy, gx);
        let page = self.ensure_unique_front_page(tile)? as usize;
        self.page_data[page * self.tile_stride + local] = canon_nonneg_f32(value);
        Ok(())
    }

    fn write_back_cell(
        &mut self,
        layer: usize,
        floor: usize,
        gy: usize,
        gx: usize,
        value: f32,
    ) -> Result<(), SpatialError> {
        let (tile, local) = self.tile_and_local(layer, floor, gy, gx);
        let page = self.ensure_unique_back_page(tile)? as usize;
        self.page_data[page * self.tile_stride + local] = canon_nonneg_f32(value);
        self.pool_epoch = self.pool_epoch.wrapping_add(1);
        Ok(())
    }

    fn apply_portals_to_back(&mut self, limit: usize) -> Result<(), SpatialError> {
        while self.portal_cursor < limit {
            let group = self.portal_group(self.portal_cursor, limit);
            let next = self.portal_cursor + group.entries.len();
            let layer = group.layer;
            if self.config.is_layer_static(layer as u8) {
                self.portal_cursor = next;
                continue;
            }
            let LayerDiffusion { diffusion, decay } = self.config.layer_diffusion(layer as u8);
            let retain = 1.0 - decay;
            let (tf, ty, tx) = self
                .cell_to_local(group.entries[0].to)
                .expect("validated portal");
            let mut net = group.prior_net;
            let mut touched = false;
            if self.open_mask[self.mask_index(tf, ty, tx)] != 0 {
                touched = net != 0.0;
                let dst_v = self.read_front_cell(layer, tf, ty, tx);
                for portal in group.entries {
                    let (ff, fy, fx) = self.cell_to_local(portal.from).expect("validated portal");
                    if self.open_mask[self.mask_index(ff, fy, fx)] == 0 {
                        continue;
                    }
                    let src_v = self.read_front_cell(layer, ff, fy, fx);
                    let delta = ((src_v - dst_v) * (portal.weight.get() * diffusion)) * 0.25_f32;
                    net += f64::from(delta * retain);
                    touched = true;
                }
            }
            // Preserve the widened sum across slices. Opposing fluxes must cancel
            // before the single addition to the diffused base and f32 saturation.
            if group.complete {
                if touched {
                    let base = self.read_back_cell(layer, tf, ty, tx);
                    let updated = canon_nonneg_f32((f64::from(base) + net) as f32);
                    self.write_back_cell(layer, tf, ty, tx, updated)?;
                }
                net = 0.0;
            }
            self.portal_net = net;
            self.portal_cursor = next;
        }
        Ok(())
    }

    fn rebuild_candidate_keys(&mut self) {
        let mut out = 0usize;
        for floor in 0..usize::from(self.config.floors) {
            for gy in 0..self.config.height() {
                for gx in 0..self.config.width() {
                    if let Some(cell) = self.local_to_cell(floor, gy, gx) {
                        self.candidate_keys[out] = TargetKey::Cell(cell);
                        out += 1;
                    }
                }
            }
        }
        self.candidate_len = out;
    }
}

impl CandidateSource for ChunkedGridField<'_> {
    fn as_grid(&self) -> Option<&ChunkedGridField<'_>> {
        Some(self)
    }
    fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
        (
            self.source_stamp(),
            &self.candidate_keys[..self.candidate_len],
        )
    }
}

#[inline(always)]
fn diffuse_lane_values<S: Simd>(
    s: S,
    c: S::F32s,
    [n, so, e, w]: [S::F32s; 4],
    diff: S::F32s,
    retain: S::F32s,
) -> S::F32s {
    // Scale before summing to avoid overflow. Bypass the rounded average on
    // uniform lanes because quartering near MIN_POSITIVE can discard bits.
    let quarter = s.splat_f32(0.25);
    let avg = s.add(
        s.add(s.mul(n, quarter), s.mul(so, quarter)),
        s.add(s.mul(e, quarter), s.mul(w, quarter)),
    );
    let uniform = s.mask_and(
        s.mask_and(s.cmp_eq(n, c), s.cmp_eq(so, c)),
        s.mask_and(s.cmp_eq(e, c), s.cmp_eq(w, c)),
    );
    let keep = s.sub(s.splat_f32(1.0), diff);
    let blended = s.select(uniform, c, s.add(s.mul(c, keep), s.mul(avg, diff)));
    s.mul(s.min(s.max_zero(blended), s.splat_f32(f32::MAX)), retain)
}

struct NeumannOpenRowKernel<'a> {
    span: usize,
    diffusion: f32,
    retain: f32,
    center: &'a [f32],
    north: &'a [f32],
    south: &'a [f32],
    west: &'a [f32],
    east: &'a [f32],
    out: &'a mut [f32],
}

impl SimdDispatch for NeumannOpenRowKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let diff = s.splat_f32(self.diffusion);
        let ret = s.splat_f32(self.retain);
        let mut i = 0usize;
        while i < self.span {
            let c = s.load_f32s(&self.center[i..]);
            let n = s.load_f32s(&self.north[i..]);
            let so = s.load_f32s(&self.south[i..]);
            let w = s.load_f32s(&self.west[i..]);
            let e = s.load_f32s(&self.east[i..]);

            let decayed = diffuse_lane_values(s, c, [n, so, e, w], diff, ret);
            let canonical = flush_subnormal_exact_simd(s, decayed);
            s.store_f32s(canonical, &mut self.out[i..]);
            i += S::LANES;
        }
    }
}

struct NeumannRowKernel<'a> {
    span: usize,
    diffusion: f32,
    retain: f32,
    center: &'a [f32],
    north: &'a [f32],
    south: &'a [f32],
    west: &'a [f32],
    east: &'a [f32],
    open: &'a [f32],
    out: &'a mut [f32],
}

impl SimdDispatch for NeumannRowKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn call<S: Simd>(self, s: S) {
        let diff = s.splat_f32(self.diffusion);
        let ret = s.splat_f32(self.retain);
        let zero = s.splat_f32(0.0_f32);
        let mut i = 0usize;
        while i < self.span {
            let c = s.load_f32s(&self.center[i..]);
            let n = s.load_f32s(&self.north[i..]);
            let so = s.load_f32s(&self.south[i..]);
            let w = s.load_f32s(&self.west[i..]);
            let e = s.load_f32s(&self.east[i..]);
            let op = s.load_f32s(&self.open[i..]);

            let decayed = diffuse_lane_values(s, c, [n, so, e, w], diff, ret);
            let masked = s.select(s.cmp_gt(op, zero), decayed, zero);
            let canonical = flush_subnormal_exact_simd(s, masked);
            s.store_f32s(canonical, &mut self.out[i..]);
            i += S::LANES;
        }
    }
}

/// Hash logical grid geometry and physics parameters ONLY (strictly excludes `layout_skew`!).
fn compute_grid_config_hash(c: &GridConfig) -> [u8; 32] {
    let mut h = CanonicalHasher::new(b"spatial.grid.cfg.v1");
    h.update(&c.chunk_size.to_le_bytes());
    h.update(&c.chunks_x.to_le_bytes());
    h.update(&c.chunks_y.to_le_bytes());
    h.update(&c.floors.to_le_bytes());
    h.update(&[c.layers]);
    crate::hash_layers(c.layer_params, &mut h);
    h.update(&(c.max_portals as u64).to_le_bytes());
    match c.update_policy {
        UpdatePolicy::EveryTick => h.update(&[0]),
        UpdatePolicy::Periodic { period } => {
            h.update(&[1]);
            h.update(&period.to_le_bytes());
        }
        UpdatePolicy::DirtyEvent => h.update(&[2]),
    }
    h.update(&canon_nonneg_f32(c.diffusion).to_bits().to_le_bytes());
    h.update(&canon_nonneg_f32(c.decay).to_bits().to_le_bytes());
    h.finalize()
}

#[cfg(all(test, feature = "alloc"))]
#[test]
fn restore_recomputes_audited_pages_and_leaves_lazy_slots_unhashed() {
    let mut grid = ChunkedGridField::new_owned(crate::tests::config()).unwrap();
    let mut snap = grid.alloc_snapshot();
    grid.capture_with_digest(&mut snap).unwrap();
    let digest = snap.canonical_digest;
    assert_eq!(
        grid.prepare_restore(&snap).unwrap().canonical_digest(),
        digest
    );
    snap.canonical_digest.as_mut().unwrap()[0] ^= 1;
    assert_eq!(
        grid.prepare_restore(&snap).unwrap_err(),
        SpatialError::InvalidField
    );
    snap.canonical_digest = digest;
    let offset = snap.front_pages[0] as usize * grid.tile_stride;
    grid.page_data[offset] = 5.0;
    assert_eq!(grid.snapshot_digest(&snap), digest.unwrap());
    assert_eq!(
        grid.prepare_restore(&snap).unwrap_err(),
        SpatialError::InvalidField
    );
    grid.capture(&mut snap).unwrap();
    grid.page_data[offset] = 7.0;
    let token = grid.prepare_restore(&snap).unwrap();
    assert_eq!(token.canonical_digest(), None);
    grid.publish_restore(token);
    assert_eq!(snap.canonical_digest(), None);
    grid.recycle(&mut snap).unwrap();
}
