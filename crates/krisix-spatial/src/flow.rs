//! Deterministic multi-floor navigation with sliced reverse Dijkstra and Tile-CoW history.

use crate::{
    FieldLayoutSkew, FieldRevision, SpatialError,
    buf::{MutBuf, check_layout},
    grid::{FREE_PAGE_BIT, MAX_REFS, init_pages},
};
use SpatialError::{CapacityExceeded, InvalidField};
use core::num::NonZeroU16;
use krisix::{identity::CellKey, snapshot::CanonicalHasher, tick::Tick};

/// Infinite cost in a committed flow field.
pub const FLOW_UNREACHABLE: u64 = u64::MAX;
/// Sentinel for an absent successor or inactive portal group.
pub const FLOW_PORTAL_NONE: u32 = u32::MAX;
const NONE: u32 = FLOW_PORTAL_NONE;
const UNSEEN: u8 = 0;
const OPEN: u8 = 1;
const SETTLED: u8 = 2;
const PORTAL: u8 = 8;
const GOAL: u8 = 9;
const UNREACHABLE: u8 = 10;

/// Clockwise grid headings, with positive Y pointing south.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FlowDir {
    /// North.
    N,
    /// Northeast.
    NE,
    /// East.
    E,
    /// Southeast.
    SE,
    /// South.
    S,
    /// Southwest.
    SW,
    /// West.
    W,
    /// Northwest.
    NW,
}

impl FlowDir {
    const ALL: [Self; 8] = [
        Self::N,
        Self::NE,
        Self::E,
        Self::SE,
        Self::S,
        Self::SW,
        Self::W,
        Self::NW,
    ];
    /// Unit displacement in logical grid coordinates.
    pub const fn delta(self) -> (i32, i32) {
        match self {
            Self::N => (0, -1),
            Self::NE => (1, -1),
            Self::E => (1, 0),
            Self::SE => (1, 1),
            Self::S => (0, 1),
            Self::SW => (-1, 1),
            Self::W => (-1, 0),
            Self::NW => (-1, -1),
        }
    }
}

/// Next action along a shortest path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FlowNext {
    /// No path to a passable goal.
    Unreachable,
    /// Already at a goal.
    Goal,
    /// Move to an adjacent cell on this floor.
    Step(FlowDir),
    /// Follow a directed link to its destination.
    Portal(CellKey),
}

/// Destination with an initial cost in the same units as the integration field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FlowGoal {
    /// Stable logical location.
    pub cell: CellKey,
    /// Cost of stopping here. A cheaper route to another goal can win.
    pub base_cost: u32,
}

impl Default for FlowGoal {
    fn default() -> Self {
        Self {
            cell: CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 0,
                local_y: 0,
            },
            base_cost: 0,
        }
    }
}

/// Directed link with a fixed, strictly positive traversal cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlowPortal {
    /// Source cell.
    pub from: CellKey,
    /// Destination cell.
    pub to: CellKey,
    /// Total cost, independent of terrain weight.
    pub cost: NonZeroU16,
}

/// State of the integration pass.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlowStatus {
    /// The published field reflects the current topology.
    Clean = 0,
    /// Topology changed since publication.
    Dirty = 1,
    /// A partial frontier is available for continuation.
    Searching = 2,
    /// Integration finished and awaits a later tick.
    StagedForNextTick = 3,
}

impl FlowStatus {
    pub(crate) fn has_back(self) -> bool {
        matches!(self, Self::Searching | Self::StagedForNextTick)
    }
}

/// Accounting for one call to [FlowField::step_slice].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowStepReport {
    /// Sum of settled cells and incoming links visited.
    pub work_consumed: u32,
    /// Heap removals, each including up to eight grid relaxations.
    pub settled_cells: u32,
    /// Incoming links examined, including blocked sources.
    pub portal_visits: u32,
    /// State after the slice.
    pub status: FlowStatus,
}

/// One read from the published field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowSample {
    /// Minimum remaining traversal cost or [FLOW_UNREACHABLE].
    pub cost: u64,
    /// Deterministic first move.
    pub next: FlowNext,
    /// Topology used to compute this sample.
    pub topology_revision: FieldRevision,
    /// Front revision, advanced by both publication and origin shifts.
    pub field_revision: FieldRevision,
}

/// Geometry, logical limits and local storage policy for a [FlowField].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowConfig {
    /// Cells along each side of a tile (2 through 256).
    pub chunk_size: u16,
    /// Active chunk columns.
    pub chunks_x: u16,
    /// Active chunk rows.
    pub chunks_y: u16,
    /// Number of discrete floors.
    pub floors: u8,
    /// Westernmost chunk coordinate.
    pub origin_chunk_x: i32,
    /// Northernmost chunk coordinate.
    pub origin_chunk_y: i32,
    /// Capacity for distinct goals.
    pub max_goals: u16,
    /// Capacity for directed portals.
    pub max_portals: u16,
    /// Physical padding per page, rounded up to whole flow cells.
    pub layout_skew: FieldLayoutSkew,
    /// Local page capacity, including headroom for retained snapshots.
    pub tile_pool_pages: usize,
}

impl FlowConfig {
    const fn at(self, meta: FlowMeta) -> Self {
        Self {
            origin_chunk_x: meta.origin_chunk_x,
            origin_chunk_y: meta.origin_chunk_y,
            ..self
        }
    }

    /// Logical width in cells.
    pub const fn width(self) -> usize {
        self.chunks_x as usize * self.chunk_size as usize
    }

    /// Logical height in cells.
    pub const fn height(self) -> usize {
        self.chunks_y as usize * self.chunk_size as usize
    }

    /// Cell count per unpadded page.
    pub const fn tile_cells(self) -> usize {
        self.chunk_size as usize * self.chunk_size as usize
    }

    /// Tile count per buffer across all floors.
    pub fn total_tiles(self) -> Result<usize, SpatialError> {
        (self.chunks_x as usize * self.chunks_y as usize)
            .checked_mul(self.floors as usize)
            .ok_or(CapacityExceeded)
    }

    /// Row-major cell count across all floors.
    pub fn total_cells(self) -> Result<usize, SpatialError> {
        self.total_tiles()?
            .checked_mul(self.tile_cells())
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or(CapacityExceeded)
    }

    /// Minimum page count without retained history.
    pub fn min_tile_pool_pages(self) -> Result<usize, SpatialError> {
        self.total_tiles()?.checked_mul(2).ok_or(CapacityExceeded)
    }

    /// Validate dimensions, indices and coordinate range independently of local storage.
    pub fn validate_logical(self) -> Result<(), SpatialError> {
        if !(2..=256).contains(&self.chunk_size)
            || self.floors == 0
            || self.chunks_x == 0
            || self.chunks_y == 0
            || self
                .origin_chunk_x
                .checked_add(i32::from(self.chunks_x - 1))
                .is_none()
            || self
                .origin_chunk_y
                .checked_add(i32::from(self.chunks_y - 1))
                .is_none()
        {
            return Err(InvalidField);
        }
        self.total_cells()?;
        Ok(())
    }

    /// Check logical bounds and all physical allocation sizes.
    pub fn validate(self) -> Result<(), SpatialError> {
        self.requirements().map(|_| ())
    }

    /// Logical identity shared by all physical layouts of this field.
    pub fn logical_config_hash(self) -> Result<[u8; 32], SpatialError> {
        self.validate_logical()?;
        let mut h = CanonicalHasher::new(b"spatial.flow.config.v1");
        h.update(&self.chunk_size.to_le_bytes());
        h.update(&self.chunks_x.to_le_bytes());
        h.update(&self.chunks_y.to_le_bytes());
        h.update(&[self.floors]);
        h.update(&self.max_goals.to_le_bytes());
        h.update(&self.max_portals.to_le_bytes());
        Ok(h.finalize())
    }

    /// Exact lengths for caller-provided storage.
    pub fn requirements(self) -> Result<FlowFieldRequirements, SpatialError> {
        self.validate_logical()?;
        if self.tile_pool_pages < self.min_tile_pool_pages()?
            || self.tile_pool_pages >= FREE_PAGE_BIT as usize
        {
            return Err(CapacityExceeded);
        }
        let cells = self.total_cells()?;
        let page_data = self
            .tile_pool_pages
            .checked_mul(self.stride())
            .ok_or(CapacityExceeded)?;
        check_layout::<FlowCell>(page_data)?;
        check_layout::<u32>(self.tile_pool_pages)?;
        check_layout::<u32>(cells)?;
        check_layout::<FlowGoal>(self.max_goals as usize)?;
        check_layout::<FlowLink>(self.max_portals as usize)?;
        Ok(FlowFieldRequirements {
            page_data,
            page_refs: self.tile_pool_pages,
            tile_tables: self.total_tiles()?,
            cells,
            goals: self.max_goals as usize,
            portals: self.max_portals as usize,
        })
    }

    fn stride(self) -> usize {
        self.tile_cells() + (self.layout_skew.0 as usize).div_ceil(size_of::<FlowCell>())
    }

    fn index(self, c: CellKey) -> Result<u32, SpatialError> {
        let cx = c
            .chunk_x
            .checked_sub(self.origin_chunk_x)
            .ok_or(InvalidField)?;
        let cy = c
            .chunk_y
            .checked_sub(self.origin_chunk_y)
            .ok_or(InvalidField)?;
        if !(0..i32::from(self.chunks_x)).contains(&cx)
            || !(0..i32::from(self.chunks_y)).contains(&cy)
            || c.floor >= u16::from(self.floors)
            || c.local_x >= self.chunk_size
            || c.local_y >= self.chunk_size
        {
            return Err(InvalidField);
        }
        let side = self.chunk_size as usize;
        Ok(
            (((c.floor as usize * self.height() + cy as usize * side + c.local_y as usize)
                * self.width())
                + cx as usize * side
                + c.local_x as usize) as u32,
        )
    }

    fn coords(self, i: u32) -> (usize, usize, usize) {
        let row = i as usize / self.width();
        (
            row / self.height(),
            row % self.height(),
            i as usize % self.width(),
        )
    }

    fn key(self, i: u32) -> CellKey {
        let (f, y, x) = self.coords(i);
        let s = self.chunk_size as usize;
        CellKey {
            floor: f as u16,
            chunk_x: self.origin_chunk_x + (x / s) as i32,
            chunk_y: self.origin_chunk_y + (y / s) as i32,
            local_x: (x % s) as u16,
            local_y: (y % s) as u16,
        }
    }

    fn tile_and_local(self, i: u32) -> (usize, usize) {
        let row = i as usize / self.width();
        let x = i as usize % self.width();
        let s = self.chunk_size as usize;
        (
            row / s * self.chunks_x as usize + x / s,
            row % s * s + x % s,
        )
    }

    fn offset(self, pages: &[u32], i: u32) -> usize {
        let (tile, local) = self.tile_and_local(i);
        pages[tile] as usize * self.stride() + local
    }
}

/// Opaque per-cell page storage. Use [Default] for unbound buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowCell {
    pub(crate) cost: u64,
    pub(crate) succ: u32,
    pub(crate) kind: u8,
}

impl Default for FlowCell {
    fn default() -> Self {
        Self {
            cost: FLOW_UNREACHABLE,
            succ: NONE,
            kind: UNREACHABLE,
        }
    }
}

impl FlowCell {
    const TARGET: Self = Self {
        cost: 0,
        succ: NONE,
        kind: GOAL,
    };
    fn key(self) -> (u64, u32, bool) {
        (self.cost, self.succ, self.kind == PORTAL)
    }
}

/// Opaque reverse portal table entry. Use [Default] for unbound buffers.
#[derive(Debug, Clone, Copy, Default)]
pub struct FlowLink {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) cost: u16,
}

impl FlowLink {
    fn key(self) -> (u32, u32) {
        (self.to, self.from)
    }
}

/// Minimum slice lengths for a field or snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowFieldRequirements {
    /// Physical cell slots with padding.
    pub page_data: usize,
    /// Refcount entries.
    pub page_refs: usize,
    /// Entries in each page table.
    pub tile_tables: usize,
    /// Entries in each per-cell array, including each heap array.
    pub cells: usize,
    /// Goal index capacity.
    pub goals: usize,
    /// Directed link capacity.
    pub portals: usize,
}

/// Caller-owned storage sized by [FlowConfig::requirements].
#[derive(Debug)]
pub struct FlowFieldBuffers<'s> {
    /// Padded Tile-CoW pool (length `page_data`).
    pub page_data: &'s mut [FlowCell],
    /// Live counts and intrusive free links (length `page_refs`).
    pub page_refs: &'s mut [u32],
    /// Indexed heap entries (length `cells`).
    pub heap: &'s mut [u32],
    /// Inverse heap positions (length `cells`).
    pub positions: &'s mut [u32],
    /// Published page handles (length `tile_tables`).
    pub front_pages: &'s mut [u32],
    /// Integration page handles (length `tile_tables`).
    pub back_pages: &'s mut [u32],
    /// Logical terrain weights (length `cells`).
    pub terrain_cost: &'s mut [u8],
    /// Logical frontier states (length `cells`).
    pub search_state: &'s mut [u8],
    /// Sorted weighted goals (length `goals`).
    pub goals: &'s mut [FlowGoal],
    /// Reverse portal table (length `portals`).
    pub portals: &'s mut [FlowLink],
}

/// Caller-owned storage sized by [FlowConfig::requirements].
#[derive(Debug)]
pub struct FlowFieldSnapshotBuffers<'s> {
    /// Published page handles (length `tile_tables`).
    pub front_pages: &'s mut [u32],
    /// Integration page handles (length `tile_tables`).
    pub back_pages: &'s mut [u32],
    /// Logical terrain weights (length `cells`).
    pub terrain_cost: &'s mut [u8],
    /// Logical frontier states (length `cells`).
    pub search_state: &'s mut [u8],
    /// Sorted weighted goals (length `goals`).
    pub goals: &'s mut [FlowGoal],
    /// Reverse portal table (length `portals`).
    pub portals: &'s mut [FlowLink],
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FlowMeta {
    pub(crate) origin_chunk_x: i32,
    pub(crate) origin_chunk_y: i32,
    pub(crate) topology: FieldRevision,
    pub(crate) published: FieldRevision,
    pub(crate) revision: FieldRevision,
    pub(crate) status: FlowStatus,
    pub(crate) completed: u64,
    pub(crate) active: u32,
    // Absolute index of the next incoming link, zero when inactive.
    pub(crate) cursor: u16,
    pub(crate) goals: u16,
    pub(crate) portals: u16,
}

impl FlowMeta {
    fn valid_revisions(self) -> bool {
        // Each topology change can clear the front once (a shift), and each
        // topology through the last solved one can publish at most once.
        self.published <= self.topology
            && (self.status == FlowStatus::Clean) == (self.published == self.topology)
            && (self.published.0 == 0 || self.revision.0 != 0)
            && self.revision.0 <= self.topology.0.saturating_add(self.published.0)
    }
}

impl Default for FlowMeta {
    fn default() -> Self {
        Self {
            origin_chunk_x: 0,
            origin_chunk_y: 0,
            topology: FieldRevision(0),
            published: FieldRevision(0),
            revision: FieldRevision(0),
            status: FlowStatus::Clean,
            completed: 0,
            active: NONE,
            cursor: 0,
            goals: 0,
            portals: 0,
        }
    }
}

#[derive(Debug)]
struct State<'s> {
    meta: FlowMeta,
    front_pages: MutBuf<'s, u32>,
    back_pages: MutBuf<'s, u32>,
    terrain_cost: MutBuf<'s, u8>,
    search_state: MutBuf<'s, u8>,
    goals: MutBuf<'s, FlowGoal>,
    portals: MutBuf<'s, FlowLink>,
}

fn bind<T>(slice: &mut [T], len: usize) -> Result<MutBuf<'_, T>, SpatialError> {
    Ok(MutBuf::borrowed(
        slice.get_mut(..len).ok_or(CapacityExceeded)?,
    ))
}

impl<'s> State<'s> {
    fn borrowed(
        r: FlowFieldRequirements,
        b: FlowFieldSnapshotBuffers<'s>,
    ) -> Result<Self, SpatialError> {
        Ok(Self {
            meta: FlowMeta::default(),
            front_pages: bind(b.front_pages, r.tile_tables)?,
            back_pages: bind(b.back_pages, r.tile_tables)?,
            terrain_cost: bind(b.terrain_cost, r.cells)?,
            search_state: bind(b.search_state, r.cells)?,
            goals: bind(b.goals, r.goals)?,
            portals: bind(b.portals, r.portals)?,
        })
    }

    #[cfg(feature = "alloc")]
    fn owned(r: FlowFieldRequirements) -> Self {
        Self {
            meta: FlowMeta::default(),
            front_pages: MutBuf::owned_filled(r.tile_tables, u32::default()),
            back_pages: MutBuf::owned_filled(r.tile_tables, u32::default()),
            terrain_cost: MutBuf::owned_filled(r.cells, u8::default()),
            search_state: MutBuf::owned_filled(r.cells, u8::default()),
            goals: MutBuf::owned_filled(r.goals, FlowGoal::default()),
            portals: MutBuf::owned_filled(r.portals, FlowLink::default()),
        }
    }

    fn goals(&self) -> &[FlowGoal] {
        &self.goals[..self.meta.goals as usize]
    }

    fn portals(&self) -> &[FlowLink] {
        &self.portals[..self.meta.portals as usize]
    }

    fn pages(&self) -> impl Iterator<Item = u32> + '_ {
        self.front_pages
            .iter()
            .chain(self.back_pages.iter())
            .copied()
    }

    fn copy_from(&mut self, src: &State<'_>) {
        self.meta = src.meta;
        self.front_pages.copy_from_slice(&src.front_pages);
        self.back_pages.copy_from_slice(&src.back_pages);
        self.terrain_cost.copy_from_slice(&src.terrain_cost);
        self.search_state.copy_from_slice(&src.search_state);
        self.goals[..src.goals().len()].copy_from_slice(src.goals());
        self.portals[..src.portals().len()].copy_from_slice(src.portals());
    }
}

/// Reusable snapshot sharing immutable pages with its originating field.
#[must_use = "call FlowField::recycle and check its result before dropping a captured slot"]
#[derive(Debug)]
pub struct FlowFieldSnapshot<'s> {
    owner: Option<u64>,
    config_hash: [u8; 32],
    digest: Option<[u8; 32]>,
    state: State<'s>,
}

impl<'s> FlowFieldSnapshot<'s> {
    /// Bind a reusable slot to caller memory.
    pub fn from_buffers(
        config: FlowConfig,
        buffers: FlowFieldSnapshotBuffers<'s>,
    ) -> Result<Self, SpatialError> {
        Self::empty(config, State::borrowed(config.requirements()?, buffers)?)
    }

    fn empty(config: FlowConfig, state: State<'s>) -> Result<Self, SpatialError> {
        Ok(Self {
            owner: None,
            config_hash: config.logical_config_hash()?,
            digest: None,
            state,
        })
    }

    /// Whether this slot holds a live capture.
    pub const fn is_valid(&self) -> bool {
        self.owner.is_some()
    }

    /// Logical digest saved by the last live capture.
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        if self.is_valid() { self.digest } else { None }
    }

    /// Front revision at capture.
    pub const fn revision(&self) -> FieldRevision {
        self.state.meta.revision
    }
}

#[cfg(feature = "alloc")]
impl FlowFieldSnapshot<'static> {
    /// Reserve a reusable slot with owned storage.
    pub fn new_owned(config: FlowConfig) -> Result<Self, SpatialError> {
        Self::empty(config, State::owned(config.requirements()?))
    }
}

/// Publication decision bound to a particular field and mutation epoch.
#[derive(Debug)]
pub struct PreparedFlowCommit {
    pool_id: u64,
    pool_epoch: u64,
    will_publish: bool,
    revision: FieldRevision,
}

/// Validated rollback borrowing its snapshot until publication.
#[derive(Debug)]
pub struct PreparedFlowRestore<'a, 'snap> {
    pool_id: u64,
    pool_epoch: u64,
    slot: &'a FlowFieldSnapshot<'snap>,
}

impl PreparedFlowRestore<'_, '_> {
    /// Digest of the validated snapshot, absent for a lazy capture.
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        self.slot.canonical_digest()
    }
}

impl PreparedFlowCommit {
    /// Whether publication will make a staged result visible.
    pub const fn will_publish(&self) -> bool {
        self.will_publish
    }
}

// Both searches use decrease-key with independent storage and tie breaks.
struct Frontier<'a, F> {
    heap: &'a mut [u32],
    positions: &'a mut [u32],
    len: &'a mut usize,
    key: F,
}

impl<K: Ord, F: Fn(u32) -> K> Frontier<'_, F> {
    fn heap_key(&self, pos: usize) -> K {
        (self.key)(self.heap[pos])
    }

    fn swap_heap(&mut self, a: usize, b: usize) {
        self.heap.swap(a, b);
        self.positions[self.heap[a] as usize] = a as u32;
        self.positions[self.heap[b] as usize] = b as u32;
    }

    // Only insertions and decreases can change a frontier key.
    fn upsert(&mut self, i: u32) {
        let pos = self.positions[i as usize];
        let mut k = if pos == NONE {
            let k = *self.len;
            *self.len += 1;
            self.heap[k] = i;
            self.positions[i as usize] = k as u32;
            k
        } else {
            pos as usize
        };
        while k != 0 {
            let parent = (k - 1) / 2;
            if self.heap_key(parent) <= self.heap_key(k) {
                break;
            }
            self.swap_heap(k, parent);
            k = parent;
        }
    }

    fn pop(&mut self) -> u32 {
        let i = self.heap[0];
        *self.len -= 1;
        self.swap_heap(0, *self.len);
        self.positions[i as usize] = NONE;
        let mut k = 0;
        while k < *self.len / 2 {
            let mut child = k * 2 + 1;
            if child + 1 < *self.len && self.heap_key(child + 1) < self.heap_key(child) {
                child += 1;
            }
            if self.heap_key(k) <= self.heap_key(child) {
                break;
            }
            self.swap_heap(k, child);
            k = child;
        }
        i
    }
}

/// A cell reachable within a forward movement allowance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ReachableCell {
    /// Destination (including the start).
    pub cell: CellKey,
    /// Minimum cost from the start.
    pub cost: u32,
}

impl Default for ReachableCell {
    fn default() -> Self {
        Self {
            cell: CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 0,
                local_y: 0,
            },
            cost: 0,
        }
    }
}

/// Result of a forward movement query on the current topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReachableReport {
    /// Length of the output prefix, ordered by (cost, cell).
    pub written: usize,
    /// At least one additional cell was reachable.
    pub truncated: bool,
    /// Terrain and portal revision used for this query.
    pub topology_revision: FieldRevision,
}

/// Storage lengths for [ReachableScratch].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReachableRequirements {
    /// Entries per distance, heap and position array.
    pub cells: usize,
    /// Entries in the outgoing portal table.
    pub portals: usize,
}

/// Reusable workspace independent of all published and staged flow data.
#[derive(Debug)]
pub struct ReachableScratch<'s> {
    distances: MutBuf<'s, u64>,
    heap: MutBuf<'s, u32>,
    positions: MutBuf<'s, u32>,
    outgoing: MutBuf<'s, FlowLink>,
}

impl<'s> ReachableScratch<'s> {
    /// Bind caller arrays. [FlowField::reachable_from_into] validates their sizes before use.
    pub fn from_buffers(
        distances: &'s mut [u64],
        heap: &'s mut [u32],
        positions: &'s mut [u32],
        outgoing: &'s mut [FlowLink],
    ) -> Self {
        Self {
            distances: MutBuf::borrowed(distances),
            heap: MutBuf::borrowed(heap),
            positions: MutBuf::borrowed(positions),
            outgoing: MutBuf::borrowed(outgoing),
        }
    }
}

/// Double-buffered reverse shortest paths with bounded, resumable portal groups.
#[derive(Debug)]
pub struct FlowField<'s> {
    config: FlowConfig,
    config_hash: [u8; 32],
    state: State<'s>,
    page_data: MutBuf<'s, FlowCell>,
    page_refs: MutBuf<'s, u32>,
    free_head: u32,
    free_count: usize,
    needs_back_check: bool,
    pool_id: u64,
    pool_epoch: u64,
    heap: MutBuf<'s, u32>,
    positions: MutBuf<'s, u32>,
    heap_len: usize,
}

#[cfg(feature = "alloc")]
impl FlowField<'static> {
    /// Reserve the pool, tables and indexed heap once.
    pub fn new_owned(config: FlowConfig) -> Result<Self, SpatialError> {
        let r = config.requirements()?;
        Self::build(
            config,
            State::owned(r),
            MutBuf::owned_filled(r.page_data, FlowCell::default()),
            MutBuf::owned_filled(r.page_refs, u32::default()),
            MutBuf::owned_filled(r.cells, u32::default()),
            MutBuf::owned_filled(r.cells, u32::default()),
        )
    }
}

impl<'s> FlowField<'s> {
    /// Bind caller storage and initialize a clean, unreachable field on unit terrain.
    pub fn from_buffers(config: FlowConfig, b: FlowFieldBuffers<'s>) -> Result<Self, SpatialError> {
        let r = config.requirements()?;
        let state = State::borrowed(
            r,
            FlowFieldSnapshotBuffers {
                front_pages: b.front_pages,
                back_pages: b.back_pages,
                terrain_cost: b.terrain_cost,
                search_state: b.search_state,
                goals: b.goals,
                portals: b.portals,
            },
        )?;
        Self::build(
            config,
            state,
            bind(b.page_data, r.page_data)?,
            bind(b.page_refs, r.page_refs)?,
            bind(b.heap, r.cells)?,
            bind(b.positions, r.cells)?,
        )
    }

    fn build(
        config: FlowConfig,
        mut state: State<'s>,
        mut page_data: MutBuf<'s, FlowCell>,
        mut page_refs: MutBuf<'s, u32>,
        heap: MutBuf<'s, u32>,
        mut positions: MutBuf<'s, u32>,
    ) -> Result<Self, SpatialError> {
        let (free_head, free_count) = init_pages(
            &mut page_refs,
            &mut state.front_pages,
            &mut state.back_pages,
        );
        state.meta.origin_chunk_x = config.origin_chunk_x;
        state.meta.origin_chunk_y = config.origin_chunk_y;
        page_data.fill(FlowCell::default());
        state.terrain_cost.fill(1);
        state.search_state.fill(UNSEEN);
        positions.fill(NONE);
        Ok(Self {
            config,
            config_hash: config.logical_config_hash()?,
            state,
            page_data,
            page_refs,
            free_head,
            free_count,
            needs_back_check: false,
            pool_id: crate::next_instance_id(),
            pool_epoch: 1,
            heap,
            positions,
            heap_len: 0,
        })
    }

    /// Allocate a matching history slot.
    #[cfg(feature = "alloc")]
    pub fn alloc_snapshot(&self) -> FlowFieldSnapshot<'static> {
        FlowFieldSnapshot::new_owned(self.config).expect("validated field configuration")
    }

    /// Current westernmost and northernmost chunks.
    pub const fn origin_chunk(&self) -> (i32, i32) {
        (
            self.state.meta.origin_chunk_x,
            self.state.meta.origin_chunk_y,
        )
    }

    /// Geometry and storage configuration with the current origin.
    pub const fn config(&self) -> FlowConfig {
        self.config.at(self.state.meta)
    }

    /// Current integration status.
    pub const fn status(&self) -> FlowStatus {
        self.state.meta.status
    }

    /// Revision of the committed field.
    pub const fn revision(&self) -> FieldRevision {
        self.state.meta.revision
    }

    /// Current terrain, goals and portals revision.
    pub const fn topology_revision(&self) -> FieldRevision {
        self.state.meta.topology
    }

    /// Last solved topology. Clearing paths on a shift leaves this unchanged.
    pub const fn published_topology_revision(&self) -> FieldRevision {
        self.state.meta.published
    }

    /// Whether a completed pass awaits publication.
    pub fn has_staged_commit(&self) -> bool {
        self.status() == FlowStatus::StagedForNextTick
    }

    /// Unused page count, including pages released by recycled history.
    pub const fn free_pages(&self) -> usize {
        self.free_count
    }

    /// Map a logical cell to (floor, row, column).
    pub fn cell_to_local(&self, cell: CellKey) -> Option<(usize, usize, usize)> {
        Some(self.config.coords(self.config().index(cell).ok()?))
    }

    /// Map a local (floor, row, column) to a stable cell key.
    pub fn local_to_cell(&self, floor: usize, gy: usize, gx: usize) -> Option<CellKey> {
        let c = self.config();
        (floor < c.floors as usize && gy < c.height() && gx < c.width())
            .then(|| c.key(((floor * c.height() + gy) * c.width() + gx) as u32))
    }

    /// Current traversal weight, including zero for walls.
    pub fn traversal_cost(&self, cell: CellKey) -> Option<u8> {
        Some(self.state.terrain_cost[self.config().index(cell).ok()? as usize])
    }

    /// Whether `cell` is in bounds and passable (`traversal_cost > 0`).
    pub fn is_open(&self, cell: CellKey) -> bool {
        self.traversal_cost(cell).is_some_and(|w| w > 0)
    }

    /// Array sizes sufficient even after adding portals up to capacity.
    pub fn reachable_scratch_requirements(&self) -> ReachableRequirements {
        ReachableRequirements {
            cells: self.state.terrain_cost.len(),
            portals: self.config.max_portals as usize,
        }
    }

    /// Reserve forward query storage once.
    #[cfg(feature = "alloc")]
    pub fn alloc_reachable_scratch(&self) -> ReachableScratch<'static> {
        let req = self.reachable_scratch_requirements();
        ReachableScratch {
            distances: MutBuf::owned_filled(req.cells, FLOW_UNREACHABLE),
            heap: MutBuf::owned_filled(req.cells, 0),
            positions: MutBuf::owned_filled(req.cells, NONE),
            outgoing: MutBuf::owned_filled(req.portals, FlowLink::default()),
        }
    }

    /// Forward Dijkstra on current terrain and directed portals, independent of goals.
    /// A blocked or out-of-window start returns [SpatialError::InvalidField]. The
    /// start costs zero. Output is the lowest (cost, cell) prefix within max_cost.
    pub fn reachable_from_into(
        &self,
        start: CellKey,
        max_cost: u32,
        scratch: &mut ReachableScratch<'_>,
        out: &mut [ReachableCell],
    ) -> Result<ReachableReport, SpatialError> {
        let cfg = self.config();
        let start = cfg.index(start)?;
        let terrain = &self.state.terrain_cost;
        if terrain[start as usize] == 0 {
            return Err(InvalidField);
        }
        let n = terrain.len();
        let links = self.state.portals();
        let outgoing = scratch
            .outgoing
            .get_mut(..links.len())
            .ok_or(CapacityExceeded)?;
        let distances = scratch.distances.get_mut(..n).ok_or(CapacityExceeded)?;
        let positions = scratch.positions.get_mut(..n).ok_or(CapacityExceeded)?;
        let heap = scratch.heap.get_mut(..n).ok_or(CapacityExceeded)?;
        outgoing.copy_from_slice(links);
        outgoing.sort_unstable_by_key(|p| (p.from, p.to));
        distances.fill(FLOW_UNREACHABLE);
        positions.fill(NONE);
        distances[start as usize] = 0;
        heap[0] = start;
        positions[start as usize] = 0;
        let mut len = 1;
        let mut written = 0;
        while len > 0 && written < out.len() {
            let u = Frontier {
                heap,
                positions,
                len: &mut len,
                key: |i| (distances[i as usize], cfg.key(i)),
            }
            .pop();
            let cost = distances[u as usize];
            out[written] = ReachableCell {
                cell: cfg.key(u),
                cost: cost as u32,
            };
            written += 1;
            // All edges are positive. A settled node can never be improved.
            let mut relax = |v: u32, edge: u64| {
                let next = cost + edge;
                if next <= u64::from(max_cost) && next < distances[v as usize] {
                    distances[v as usize] = next;
                    Frontier {
                        heap,
                        positions,
                        len: &mut len,
                        key: |i| (distances[i as usize], cfg.key(i)),
                    }
                    .upsert(v);
                }
            };
            for dir in FlowDir::ALL {
                if let Some((v, mult)) = adjacent(cfg, terrain, u, dir) {
                    relax(v, mult * u64::from(terrain[v as usize]));
                }
            }
            let first = outgoing.partition_point(|p| p.from < u);
            for p in outgoing[first..].iter().take_while(|p| p.from == u) {
                if terrain[p.to as usize] != 0 {
                    relax(p.to, u64::from(p.cost));
                }
            }
        }
        Ok(ReachableReport {
            written,
            truncated: len != 0,
            topology_revision: self.topology_revision(),
        })
    }

    /// Current logical goals in ascending row-major cell order.
    pub fn goals(&self) -> &[FlowGoal] {
        self.state.goals()
    }

    /// Current directed portals in deterministic reverse-search order.
    pub fn portals(&self) -> impl ExactSizeIterator<Item = FlowPortal> + '_ {
        let cfg = self.config();
        self.state.portals().iter().map(move |link| FlowPortal {
            from: cfg.key(link.from),
            to: cfg.key(link.to),
            cost: NonZeroU16::new(link.cost).expect("validated portal cost is non-zero"),
        })
    }

    fn changed(&mut self) {
        self.pool_epoch = self.pool_epoch.wrapping_add(1);
    }

    fn invalidate(&mut self) -> Result<(), SpatialError> {
        let m = &mut self.state.meta;
        m.topology = m.topology.checked_next()?;
        m.status = FlowStatus::Dirty;
        m.completed = 0;
        m.active = NONE;
        m.cursor = 0;
        self.heap_len = 0;
        self.changed();
        Ok(())
    }

    /// Set a destination weight (zero blocks the cell) and invalidate obsolete work.
    pub fn set_traversal_cost(&mut self, cell: CellKey, cost: u8) -> Result<(), SpatialError> {
        let i = self.config().index(cell)? as usize;
        if self.state.terrain_cost[i] != cost {
            self.invalidate()?;
            self.state.terrain_cost[i] = cost;
        }
        Ok(())
    }

    /// Apply terrain edits atomically, with later entries winning duplicate cells.
    pub fn set_traversal_costs_batch(
        &mut self,
        updates: &[(CellKey, u8)],
    ) -> Result<(), SpatialError> {
        let c = self.config();
        let mut changed = false;
        for &(cell, cost) in updates {
            changed |= self.state.terrain_cost[c.index(cell)? as usize] != cost;
        }
        if changed {
            self.invalidate()?;
            for &(cell, cost) in updates {
                self.state.terrain_cost[c.index(cell)? as usize] = cost;
            }
        }
        Ok(())
    }

    /// Insert or reset a goal to zero base cost. Blocked goals activate when opened.
    pub fn set_goal(&mut self, cell: CellKey) -> Result<(), SpatialError> {
        self.set_weighted_goal(cell, 0)
    }

    /// Insert a goal or update its base cost without occupying a second slot.
    pub fn set_weighted_goal(&mut self, cell: CellKey, base_cost: u32) -> Result<(), SpatialError> {
        let c = self.config();
        let i = c.index(cell)?;
        match self
            .goals()
            .binary_search_by_key(&i, |g| c.index(g.cell).expect("validated goal"))
        {
            Ok(pos) => {
                if self.state.goals[pos].base_cost != base_cost {
                    self.invalidate()?;
                    self.state.goals[pos].base_cost = base_cost;
                }
            }
            Err(pos) => {
                let n = self.goals().len();
                if n == self.state.goals.len() {
                    return Err(CapacityExceeded);
                }
                self.invalidate()?;
                self.state.goals.copy_within(pos..n, pos + 1);
                self.state.goals[pos] = FlowGoal { cell, base_cost };
                self.state.meta.goals += 1;
            }
        }
        Ok(())
    }

    /// Atomically replace the destination set. Duplicate cells are invalid.
    pub fn replace_goals(&mut self, goals: &[FlowGoal]) -> Result<(), SpatialError> {
        let c = self.config();
        if goals.len() > self.state.goals.len() {
            return Err(CapacityExceeded);
        }
        if goals.len() > self.state.terrain_cost.len() {
            return Err(InvalidField);
        }
        for g in goals {
            c.index(g.cell)?;
        }
        // Frontier tags occupy only the low bits. Mark touched indices transiently,
        // preserving an in-flight search even when a duplicate invalidates the batch.
        const SEEN: u8 = 1 << 7;
        let index = |g: &FlowGoal| c.index(g.cell).expect("validated goal") as usize;
        if !self.status().has_back() {
            for g in goals {
                self.state.search_state[index(g)] = UNSEEN;
            }
        }
        let mut duplicate = false;
        for g in goals {
            let tag = &mut self.state.search_state[index(g)];
            duplicate |= *tag & SEEN != 0;
            *tag |= SEEN;
        }
        for g in goals {
            self.state.search_state[index(g)] &= !SEEN;
        }
        if duplicate {
            return Err(InvalidField);
        }
        if self.goals().len() == goals.len()
            && goals.iter().all(|g| {
                self.goals()
                    .binary_search_by_key(&index(g), index)
                    .is_ok_and(|pos| self.goals()[pos] == *g)
            })
        {
            return Ok(());
        }
        self.invalidate()?;
        self.state.goals[..goals.len()].copy_from_slice(goals);
        self.state.goals[..goals.len()].sort_unstable_by_key(index);
        self.state.meta.goals = goals.len() as u16;
        Ok(())
    }

    /// Remove a goal and report whether it existed.
    pub fn remove_goal(&mut self, cell: CellKey) -> Result<bool, SpatialError> {
        let i = self.config().index(cell)?;
        let Ok(pos) = self
            .goals()
            .binary_search_by_key(&i, |g| self.config().index(g.cell).expect("validated goal"))
        else {
            return Ok(false);
        };
        self.invalidate()?;
        let n = self.state.goals().len();
        self.state.goals.copy_within(pos + 1..n, pos);
        self.state.meta.goals -= 1;
        Ok(true)
    }

    /// Clear all goals, advancing topology only if the set changed.
    pub fn clear_goals(&mut self) -> Result<(), SpatialError> {
        if self.state.meta.goals != 0 {
            self.invalidate()?;
            self.state.meta.goals = 0;
        }
        Ok(())
    }

    /// Insert one distinct directed portal in reverse adjacency order.
    pub fn add_portal(&mut self, portal: FlowPortal) -> Result<(), SpatialError> {
        let p = FlowLink {
            from: self.config().index(portal.from)?,
            to: self.config().index(portal.to)?,
            cost: portal.cost.get(),
        };
        if p.from == p.to {
            return Err(InvalidField);
        }
        let pos = self
            .state
            .portals()
            .binary_search_by_key(&p.key(), |p| p.key())
            .err()
            .ok_or(InvalidField)?;
        let n = self.state.portals().len();
        if n == self.state.portals.len() {
            return Err(CapacityExceeded);
        }
        self.invalidate()?;
        self.state.portals.copy_within(pos..n, pos + 1);
        self.state.portals[pos] = p;
        self.state.meta.portals += 1;
        Ok(())
    }

    /// Remove a directed portal, invalidating a solve only on success.
    pub fn remove_portal(&mut self, from: CellKey, to: CellKey) -> Result<bool, SpatialError> {
        let from = self.config().index(from)?;
        let to = self.config().index(to)?;
        if from == to {
            return Err(InvalidField);
        }
        let Ok(i) = self
            .state
            .portals()
            .binary_search_by_key(&(to, from), |p| p.key())
        else {
            return Ok(false);
        };
        self.invalidate()?;
        self.state
            .portals
            .copy_within(i + 1..self.state.meta.portals as usize, i);
        self.state.meta.portals -= 1;
        Ok(true)
    }

    /// Shift the logical chunk origin by relative offsets `(delta_chunks_x, delta_chunks_y)`.
    /// Preserve overlapping topology, open new terrain at cost one and clear obsolete paths under
    /// a new front revision until publication.
    ///
    /// Matches [`crate::grid::ChunkedGridField::shift_origin`] semantics; use [`Self::set_origin`]
    /// to jump directly to an absolute chunk origin.
    pub fn shift_origin(
        &mut self,
        delta_chunks_x: i32,
        delta_chunks_y: i32,
    ) -> Result<(), SpatialError> {
        let new_origin_x = self
            .state
            .meta
            .origin_chunk_x
            .checked_add(delta_chunks_x)
            .ok_or(InvalidField)?;
        let new_origin_y = self
            .state
            .meta
            .origin_chunk_y
            .checked_add(delta_chunks_y)
            .ok_or(InvalidField)?;
        self.set_origin(new_origin_x, new_origin_y)
    }

    /// Move to an absolute chunk origin `(origin_chunk_x, origin_chunk_y)`. Preserve overlapping
    /// topology, open new terrain at cost one and clear obsolete paths under a new front revision
    /// until publication. No-op when the origin is unchanged.
    pub fn set_origin(
        &mut self,
        origin_chunk_x: i32,
        origin_chunk_y: i32,
    ) -> Result<(), SpatialError> {
        let old = self.config();
        let new = FlowConfig {
            origin_chunk_x,
            origin_chunk_y,
            ..old
        };
        if old == new {
            return Ok(());
        }
        new.validate_logical()?;
        if self.shared(&self.state.front_pages) > self.free_count {
            return Err(CapacityExceeded);
        }
        let revision = self.revision().checked_next()?;
        self.invalidate()?;
        // Invalidation releases the search scratch. Remap by stable key without aliasing rows.
        for (i, v) in self.state.search_state.iter_mut().enumerate() {
            *v = old
                .index(new.key(i as u32))
                .map_or(1, |j| self.state.terrain_cost[j as usize]);
        }
        core::mem::swap(&mut self.state.terrain_cost, &mut self.state.search_state);
        let mut kept = 0;
        for i in 0..self.state.meta.goals as usize {
            let g = self.state.goals[i];
            if new.index(g.cell).is_ok() {
                self.state.goals[kept] = g;
                kept += 1;
            }
        }
        self.state.meta.goals = kept as u16;
        kept = 0;
        for i in 0..self.state.meta.portals as usize {
            let p = self.state.portals[i];
            if let (Ok(from), Ok(to)) = (new.index(old.key(p.from)), new.index(old.key(p.to))) {
                self.state.portals[kept] = FlowLink { from, to, ..p };
                kept += 1;
            }
        }
        self.state.meta.portals = kept as u16;
        self.state.meta.origin_chunk_x = origin_chunk_x;
        self.state.meta.origin_chunk_y = origin_chunk_y;
        self.state.meta.revision = revision;
        self.detach_for_overwrite(false);
        // Detaching the front may have consumed space reserved for shared back tiles.
        self.needs_back_check = true;
        for &page in self.state.front_pages.iter() {
            let start = page as usize * new.stride();
            self.page_data[start..start + new.tile_cells()].fill(FlowCell::default());
        }
        Ok(())
    }

    /// Remove all portals, advancing topology only if the set changed.
    pub fn clear_portals(&mut self) -> Result<(), SpatialError> {
        if self.state.meta.portals != 0 {
            self.invalidate()?;
            self.state.meta.portals = 0;
        }
        Ok(())
    }

    fn release(&mut self, page: u32) {
        let count = &mut self.page_refs[page as usize];
        debug_assert!((1..=MAX_REFS).contains(count));
        *count -= 1;
        if *count == 0 {
            *count = FREE_PAGE_BIT | self.free_head;
            self.free_head = page;
            self.free_count += 1;
        }
    }

    fn shared(&self, pages: &[u32]) -> usize {
        pages
            .iter()
            .filter(|&&p| self.page_refs[p as usize] > 1)
            .count()
    }

    // The caller preflights the write set. Full overwrites need fresh handles
    // only. A resumed frontier copies a shared tile on its first improvement.
    fn detach_tile(&mut self, t: usize, back: bool, preserve: bool) -> u32 {
        let old = if back {
            self.state.back_pages[t]
        } else {
            self.state.front_pages[t]
        };
        if self.page_refs[old as usize] == 1 {
            return old;
        }
        let fresh = self.free_head;
        let link = self.page_refs[fresh as usize];
        self.free_head = if link == NONE {
            NONE
        } else {
            link & !FREE_PAGE_BIT
        };
        self.page_refs[fresh as usize] = 1;
        self.free_count -= 1;
        if preserve {
            let stride = self.config.stride();
            let start = old as usize * stride;
            self.page_data.copy_within(
                start..start + self.config.tile_cells(),
                fresh as usize * stride,
            );
        }
        self.release(old);
        if back {
            self.state.back_pages[t] = fresh;
        } else {
            self.state.front_pages[t] = fresh;
        }
        fresh
    }

    fn detach_for_overwrite(&mut self, back: bool) {
        for t in 0..self.state.front_pages.len() {
            self.detach_tile(t, back, false);
        }
    }

    fn back(&self, i: u32) -> FlowCell {
        self.page_data[self.config.offset(&self.state.back_pages, i)]
    }

    fn frontier(&mut self) -> Frontier<'_, impl Fn(u32) -> (u64, u32) + '_> {
        let config = self.config;
        let pages = &self.state.back_pages;
        let data = &self.page_data;
        Frontier {
            heap: &mut self.heap,
            positions: &mut self.positions,
            len: &mut self.heap_len,
            key: move |i| (data[config.offset(pages, i)].cost, i),
        }
    }

    fn rebuild_heap(&mut self) {
        self.heap_len = 0;
        self.positions.fill(NONE);
        if self.status() == FlowStatus::Searching {
            for i in 0..self.state.search_state.len() {
                if self.state.search_state[i] == OPEN {
                    self.frontier().upsert(i as u32);
                }
            }
        }
    }

    fn start(&mut self) {
        let c = self.config();
        for &page in self.state.back_pages.iter() {
            let start = page as usize * c.stride();
            self.page_data[start..start + c.tile_cells()].fill(FlowCell::default());
        }
        self.state.search_state.fill(UNSEEN);
        self.positions.fill(NONE);
        self.heap_len = 0;
        self.state.meta.status = FlowStatus::Searching;
        for g in 0..self.state.meta.goals as usize {
            let goal = self.state.goals[g];
            let i = c.index(goal.cell).expect("validated goal");
            if self.state.terrain_cost[i as usize] == 0 {
                continue;
            }
            self.page_data[c.offset(&self.state.back_pages, i)] = FlowCell {
                cost: u64::from(goal.base_cost),
                ..FlowCell::TARGET
            };
            self.state.search_state[i as usize] = OPEN;
            self.frontier().upsert(i);
        }
    }

    fn relax(&mut self, u: u32, candidate: FlowCell) {
        let (tile, local) = self.config.tile_and_local(u);
        let stride = self.config.stride();
        let current = self.page_data[self.state.back_pages[tile] as usize * stride + local];
        if candidate.cost != FLOW_UNREACHABLE && candidate.key() < current.key() {
            debug_assert_ne!(self.state.search_state[u as usize], SETTLED);
            let page = self.detach_tile(tile, true, true);
            self.page_data[page as usize * stride + local] = candidate;
            self.state.search_state[u as usize] = OPEN;
            self.frontier().upsert(u);
        }
    }

    fn settle(&mut self) {
        let v = self.frontier().pop();
        self.state.search_state[v as usize] = SETTLED;
        let cost = self.back(v).cost;
        for dir in FlowDir::ALL {
            if let Some((u, candidate)) =
                grid_edge(self.config, &self.state.terrain_cost, v, cost, dir)
            {
                self.relax(u, candidate);
            }
        }
        let links = self.state.portals();
        let first = links.partition_point(|p| p.to < v);
        if links.get(first).is_some_and(|p| p.to == v) {
            self.state.meta.active = v;
            self.state.meta.cursor = first as u16;
        }
    }

    fn visit_portal(&mut self) {
        let pos = self.state.meta.cursor as usize;
        let p = self.state.portals[pos];
        if self.state.terrain_cost[p.from as usize] != 0 {
            self.relax(p.from, p.edge(self.back(p.to).cost));
        }
        if self
            .state
            .portals()
            .get(pos + 1)
            .is_some_and(|next| next.to == p.to)
        {
            self.state.meta.cursor += 1;
        } else {
            self.state.meta.active = NONE;
            self.state.meta.cursor = 0;
        }
    }

    /// Advance by at most the supplied number of heap pops plus portal visits.
    /// A positive first slice also initializes the back buffer and seeds all open goals.
    /// A retained snapshot may require one spare page per shared back tile.
    pub fn step_slice(
        &mut self,
        tick: Tick,
        work_budget: u32,
    ) -> Result<FlowStepReport, SpatialError> {
        let mut report = FlowStepReport {
            work_consumed: 0,
            settled_cells: 0,
            portal_visits: 0,
            status: self.status(),
        };
        if work_budget == 0
            || matches!(
                self.status(),
                FlowStatus::Clean | FlowStatus::StagedForNextTick
            )
        {
            return Ok(report);
        }
        if self.needs_back_check {
            if self.shared(&self.state.back_pages) > self.free_count {
                return Err(CapacityExceeded);
            }
            // Only back writes can consume headroom until another snapshot,
            // publication, origin shift or restore. Each write also unshares one tile.
            self.needs_back_check = false;
        }
        if self.status() == FlowStatus::Dirty {
            self.detach_for_overwrite(true);
            self.start();
        }
        while report.work_consumed < work_budget {
            if self.state.meta.active != NONE {
                self.visit_portal();
                report.portal_visits += 1;
            } else if self.heap_len != 0 {
                self.settle();
                report.settled_cells += 1;
            } else {
                break;
            }
            report.work_consumed += 1;
        }
        if self.heap_len == 0 && self.state.meta.active == NONE {
            self.state.meta.status = FlowStatus::StagedForNextTick;
            self.state.meta.completed = tick.0;
        }
        self.changed();
        report.status = self.status();
        Ok(report)
    }

    /// Exhaust the available reverse-search work allowance without publishing.
    pub fn finish_slices(
        &mut self,
        tick: Tick,
        max_work: u32,
    ) -> Result<crate::SliceFinishReport, SpatialError> {
        let report = self.step_slice(tick, max_work)?;
        Ok(crate::SliceFinishReport {
            work_used: report.work_consumed,
            completed: matches!(
                report.status,
                FlowStatus::Clean | FlowStatus::StagedForNextTick
            ),
        })
    }

    /// Prepare F+1 publication without changing either buffer.
    pub fn prepare_commit(&self, tick: Tick) -> Result<PreparedFlowCommit, SpatialError> {
        let will_publish = self.has_staged_commit() && tick.0 > self.state.meta.completed;
        let revision = if will_publish {
            self.revision().checked_next()?
        } else {
            self.revision()
        };
        Ok(PreparedFlowCommit {
            pool_id: self.pool_id,
            pool_epoch: self.pool_epoch,
            will_publish,
            revision,
        })
    }

    /// Publish a validated decision, returning whether the front changed.
    ///
    /// # Panics
    ///
    /// Panics before mutation if `prepared` belongs to another [`FlowField`] instance or is stale.
    pub fn publish_commit(&mut self, prepared: PreparedFlowCommit) -> bool {
        self.assert_current(prepared.pool_id, prepared.pool_epoch);
        if prepared.will_publish {
            core::mem::swap(&mut self.state.front_pages, &mut self.state.back_pages);
            let m = &mut self.state.meta;
            m.published = m.topology;
            m.revision = prepared.revision;
            m.status = FlowStatus::Clean;
            m.completed = 0;
            self.needs_back_check = true;
            self.changed();
        }
        prepared.will_publish
    }

    /// Single-runtime F+1 commit convenience ([`Self::prepare_commit`] then [`Self::publish_commit`]).
    ///
    /// For multi-subsystem atomic commits, call [`Self::prepare_commit`] on every participant before
    /// publishing any of them.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::RevisionOverflow`] if advancing [`FieldRevision`] would overflow `u64`.
    pub fn commit(&mut self, tick: Tick) -> Result<bool, SpatialError> {
        let prepared = self.prepare_commit(tick)?;
        Ok(self.publish_commit(prepared))
    }

    /// Single-runtime snapshot restore convenience ([`Self::prepare_restore`] then
    /// [`Self::publish_restore`]).
    ///
    /// For multi-subsystem atomic rollback, call [`Self::prepare_restore`] on every participant
    /// before publishing any of them.
    ///
    /// # Errors
    ///
    /// Forwards any validation error from [`Self::prepare_restore`] without mutating live state.
    pub fn restore(&mut self, slot: &FlowFieldSnapshot<'_>) -> Result<(), SpatialError> {
        let prepared = self.prepare_restore(slot)?;
        self.publish_restore(prepared);
        Ok(())
    }

    fn assert_current(&self, id: u64, epoch: u64) {
        assert_eq!(self.pool_id, id, "foreign flow token");
        assert_eq!(self.pool_epoch, epoch, "stale flow token");
    }

    /// Read only the published front, even after topology changes.
    pub fn sample_flow(&self, cell: CellKey) -> Option<FlowSample> {
        let i = self.config().index(cell).ok()?;
        let v = self.page_data[self.config.offset(&self.state.front_pages, i)];
        let next = match v.kind {
            UNREACHABLE => FlowNext::Unreachable,
            GOAL => FlowNext::Goal,
            PORTAL => FlowNext::Portal(self.config().key(v.succ)),
            k => FlowNext::Step(FlowDir::ALL[k as usize]),
        };
        Some(FlowSample {
            cost: v.cost,
            next,
            topology_revision: self.published_topology_revision(),
            field_revision: self.revision(),
        })
    }

    /// Normalize the downhill cost gradient over legal, cheaper grid neighbors.
    /// Returns None at walls, goals, unreachable cells and portal-only exits.
    pub fn sample_direction_smooth(&self, cell: CellKey) -> Option<(f32, f32)> {
        let c = self.config();
        let i = c.index(cell).ok()?;
        let sample = self.sample_flow(cell)?;
        if !self.is_open(cell) || matches!(sample.next, FlowNext::Goal | FlowNext::Unreachable) {
            return None;
        }
        let mut x = 0.0;
        let mut y = 0.0;
        let mut fallback = None;
        for dir in FlowDir::ALL {
            let Some((j, _)) = grid_edge(c, &self.state.terrain_cost, i, 0, dir) else {
                continue;
            };
            let cost = self.page_data[c.offset(&self.state.front_pages, j)].cost;
            if cost >= sample.cost {
                continue;
            }
            let (dx, dy) = dir.delta();
            // A predecessor lies opposite to the reverse edge. On cancellation,
            // fall back to a legal downhill neighbor, breaking ties by index.
            if fallback.is_none_or(|(best, _, _)| (cost, j) < best) {
                fallback = Some(((cost, j), -dx, -dy));
            }
            let weight = (sample.cost - cost) as f64 / if dx != 0 && dy != 0 { 2.0 } else { 1.0 };
            x -= f64::from(dx) * weight;
            y -= f64::from(dy) * weight;
        }
        if x == 0.0 && y == 0.0 {
            let (_, dx, dy) = fallback?;
            x = f64::from(dx);
            y = f64::from(dy);
        }
        let norm = verim::math::sqrt_f64(x * x + y * y);
        Some((
            verim::math::canonicalize_zero_f32((x / norm) as f32),
            verim::math::canonicalize_zero_f32((y / norm) as f32),
        ))
    }

    /// Read in request order. A short output fails before the first write.
    pub fn sample_flow_batch(
        &self,
        cells: &[CellKey],
        out: &mut [Option<FlowSample>],
    ) -> Result<(), SpatialError> {
        if out.len() < cells.len() {
            return Err(CapacityExceeded);
        }
        for (&cell, slot) in cells.iter().zip(out) {
            *slot = self.sample_flow(cell);
        }
        Ok(())
    }

    fn check_pages(&self, state: &State<'_>) -> Result<(), SpatialError> {
        for p in state.pages() {
            let count = *self.page_refs.get(p as usize).ok_or(InvalidField)?;
            if count == 0 || count > MAX_REFS {
                return Err(InvalidField);
            }
            if count == MAX_REFS {
                return Err(CapacityExceeded);
            }
        }
        Ok(())
    }

    /// Retain both page tables and copy logical topology and continuation into a slot
    /// without computing a full-field BLAKE3 digest (use [`Self::capture_with_digest`] for
    /// audited snapshots).
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::InvalidField`] if `slot` has a mismatched config hash or belongs to
    /// another [`FlowField`] pool, or [`SpatialError::CapacityExceeded`] if page refcounts reach
    /// their limit.
    pub fn capture(&mut self, slot: &mut FlowFieldSnapshot<'_>) -> Result<(), SpatialError> {
        if slot.config_hash != self.config_hash || slot.owner.is_some_and(|id| id != self.pool_id) {
            return Err(InvalidField);
        }
        self.check_pages(&self.state)?;
        self.recycle(slot)?;
        for p in self.state.pages() {
            self.page_refs[p as usize] += 1;
        }
        slot.state.copy_from(&self.state);
        slot.owner = Some(self.pool_id);
        slot.digest = None;
        self.needs_back_check = true;
        self.changed();
        Ok(())
    }

    /// Retain both page tables AND eagerly compute the canonical BLAKE3 digest.
    ///
    /// # Errors
    ///
    /// Forwards any error from [`Self::capture`].
    pub fn capture_with_digest(
        &mut self,
        slot: &mut FlowFieldSnapshot<'_>,
    ) -> Result<(), SpatialError> {
        self.capture(slot)?;
        slot.digest = Some(self.canonical_digest());
        Ok(())
    }

    /// Release both page tables. Releasing an empty slot is a no-op.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::InvalidField`] if `slot` belongs to another [`FlowField`] pool.
    pub fn recycle(&mut self, slot: &mut FlowFieldSnapshot<'_>) -> Result<(), SpatialError> {
        let Some(id) = slot.owner else {
            return Ok(());
        };
        if id != self.pool_id {
            return Err(InvalidField);
        }
        for p in slot.state.pages() {
            self.release(p);
        }
        slot.owner = None;
        slot.digest = None;
        self.changed();
        Ok(())
    }

    /// Validate a live snapshot and bind publication to the current pool epoch.
    ///
    /// Local snapshots created via [`Self::capture`] are verified in `O(tiles)` via pool ownership,
    /// config hash, refcount bounds, and metadata invariants. Snapshots captured via
    /// [`Self::capture_with_digest`] additionally run full edge-graph and BLAKE3 verification.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::InvalidField`] if `slot` is invalid, belongs to another pool, has a
    /// mismatched config hash, or fails invariant / digest verification; or
    /// [`SpatialError::CapacityExceeded`] if page refcounts cannot be retained safely.
    pub fn prepare_restore<'a, 'snap>(
        &self,
        slot: &'a FlowFieldSnapshot<'snap>,
    ) -> Result<PreparedFlowRestore<'a, 'snap>, SpatialError> {
        if slot.owner != Some(self.pool_id) || slot.config_hash != self.config_hash {
            return Err(InvalidField);
        }
        self.check_pages(&slot.state)?;
        let m = slot.state.meta;
        self.config.at(m).validate_logical()?;
        if m.goals > self.config.max_goals
            || m.portals > self.config.max_portals
            || !m.valid_revisions()
        {
            return Err(InvalidField);
        }
        if let Some(expected) = slot.digest {
            let view = LiveView {
                field: self,
                state: &slot.state,
            };
            validate(self.config, &view)?;
            if digest(&self.config_hash, &view) != expected {
                return Err(InvalidField);
            }
        }
        Ok(PreparedFlowRestore {
            pool_id: self.pool_id,
            pool_epoch: self.pool_epoch,
            slot,
        })
    }

    /// Restore immutable handles and rebuild the heap in logical cell order.
    ///
    /// # Panics
    ///
    /// Panics before mutation if `prepared` belongs to another [`FlowField`] instance or is stale.
    pub fn publish_restore(&mut self, prepared: PreparedFlowRestore<'_, '_>) {
        self.assert_current(prepared.pool_id, prepared.pool_epoch);
        let src = &prepared.slot.state;
        for p in src.pages() {
            self.page_refs[p as usize] += 1;
        }
        for t in 0..self.state.front_pages.len() {
            self.release(self.state.front_pages[t]);
            self.release(self.state.back_pages[t]);
        }
        self.state.copy_from(src);
        self.needs_back_check = true;
        self.rebuild_heap();
        self.changed();
    }

    /// Hash the logical topology, front and any live search or staged result.
    pub fn canonical_digest(&self) -> [u8; 32] {
        digest(&self.config_hash, &self.view())
    }

    pub(crate) fn view(&self) -> impl FlowView + '_ {
        LiveView {
            field: self,
            state: &self.state,
        }
    }

    pub(crate) fn config_hash(&self) -> [u8; 32] {
        self.config_hash
    }

    pub(crate) fn prepare_wire(&self, view: &impl FlowView) -> Result<(u64, u64), SpatialError> {
        validate(self.config, view)?;
        let mut needed = self.shared(&self.state.front_pages);
        if view.meta().status.has_back() {
            needed += self.shared(&self.state.back_pages);
        }
        if needed > self.free_count {
            return Err(CapacityExceeded);
        }
        Ok((self.pool_id, self.pool_epoch))
    }

    pub(crate) fn install_wire(&mut self, token: (u64, u64), view: &impl FlowView) {
        self.assert_current(token.0, token.1);
        let m = view.meta();
        self.detach_for_overwrite(false);
        self.needs_back_check = !m.status.has_back();
        if m.status.has_back() {
            self.detach_for_overwrite(true);
            self.state.search_state.copy_from_slice(view.search());
        }
        self.state.meta = m;
        self.state.terrain_cost.copy_from_slice(view.terrain());
        for i in 0..m.goals as usize {
            let (index, base_cost) = view.goal(i);
            self.state.goals[i] = FlowGoal {
                cell: self.config().key(index),
                base_cost,
            };
        }
        for i in 0..m.portals as usize {
            self.state.portals[i] = view.portal(i);
        }
        for i in 0..self.state.terrain_cost.len() as u32 {
            self.page_data[self.config.offset(&self.state.front_pages, i)] = view.cell(i, false);
            if m.status.has_back() {
                self.page_data[self.config.offset(&self.state.back_pages, i)] = view.cell(i, true);
            }
        }
        self.rebuild_heap();
        self.changed();
    }
}

impl FlowLink {
    fn edge(self, cost: u64) -> FlowCell {
        FlowCell {
            cost: cost.saturating_add(u64::from(self.cost)),
            succ: self.to,
            kind: PORTAL,
        }
    }
}

// A heading describes u -> v. Subtract it from the settled destination to
// find the predecessor, checking both orthogonal legs on the same floor.
fn predecessor(c: FlowConfig, v: u32, dir: FlowDir) -> Option<u32> {
    let (f, y, x) = c.coords(v);
    let (dx, dy) = dir.delta();
    let ux = x.checked_add_signed(-dx as isize)?;
    let uy = y.checked_add_signed(-dy as isize)?;
    (ux < c.width() && uy < c.height()).then(|| ((f * c.height() + uy) * c.width() + ux) as u32)
}

// Adjacency and corner blocking are symmetric. Each search charges the
// terrain of the actual forward destination, which differs by direction.
fn adjacent(c: FlowConfig, terrain: &[u8], v: u32, dir: FlowDir) -> Option<(u32, u64)> {
    let u = predecessor(c, v, dir)?;
    if terrain[u as usize] == 0 {
        return None;
    }
    let (dx, dy) = dir.delta();
    let mult = if dx != 0 && dy != 0 {
        let col = v as usize % c.width();
        let other = u as usize % c.width();
        if terrain[v as usize - col + other] == 0 || terrain[u as usize - other + col] == 0 {
            return None;
        }
        14
    } else {
        10
    };
    Some((u, mult))
}

fn grid_edge(
    c: FlowConfig,
    terrain: &[u8],
    v: u32,
    cost: u64,
    dir: FlowDir,
) -> Option<(u32, FlowCell)> {
    let (u, mult) = adjacent(c, terrain, v, dir)?;
    Some((
        u,
        FlowCell {
            cost: cost.saturating_add(mult * u64::from(terrain[v as usize])),
            succ: v,
            kind: dir as u8,
        },
    ))
}

// Shared random access lets snapshot and wire validation use exactly the same
// invariants without materializing decoded arrays or a second runtime.
pub(crate) trait FlowView {
    fn meta(&self) -> FlowMeta;
    fn terrain(&self) -> &[u8];
    fn search(&self) -> &[u8];
    fn goal(&self, i: usize) -> (u32, u32);
    fn portal(&self, i: usize) -> FlowLink;
    fn cell(&self, i: u32, back: bool) -> FlowCell;
}

struct LiveView<'a, 's> {
    field: &'a FlowField<'s>,
    state: &'a State<'s>,
}

impl FlowView for LiveView<'_, '_> {
    fn meta(&self) -> FlowMeta {
        self.state.meta
    }

    fn terrain(&self) -> &[u8] {
        &self.state.terrain_cost
    }

    fn search(&self) -> &[u8] {
        &self.state.search_state
    }

    fn goal(&self, i: usize) -> (u32, u32) {
        let g = self.state.goals[i];
        (
            self.field
                .config
                .at(self.state.meta)
                .index(g.cell)
                .expect("validated goal"),
            g.base_cost,
        )
    }

    fn portal(&self, i: usize) -> FlowLink {
        self.state.portals[i]
    }

    fn cell(&self, i: u32, back: bool) -> FlowCell {
        let pages = if back {
            &self.state.back_pages
        } else {
            &self.state.front_pages
        };
        self.field.page_data[self.field.config.offset(pages, i)]
    }
}

// Digest fields follow the same order and boundaries as the checkpoint body.
pub(crate) fn emit_body<E>(
    view: &impl FlowView,
    mut emit: impl FnMut(&[u8]) -> Result<(), E>,
) -> Result<(), E> {
    let m = view.meta();
    for rev in [m.topology, m.published, m.revision] {
        emit(&rev.0.to_le_bytes())?;
    }
    emit(&[m.status as u8])?;
    emit(&m.completed.to_le_bytes())?;
    emit(&m.active.to_le_bytes())?;
    emit(&m.cursor.to_le_bytes())?;
    emit(&m.goals.to_le_bytes())?;
    emit(&m.portals.to_le_bytes())?;
    emit(&m.origin_chunk_x.to_le_bytes())?;
    emit(&m.origin_chunk_y.to_le_bytes())?;
    for i in 0..m.goals as usize {
        let (index, cost) = view.goal(i);
        emit(&index.to_le_bytes())?;
        emit(&cost.to_le_bytes())?;
    }
    for i in 0..m.portals as usize {
        let p = view.portal(i);
        emit(&p.from.to_le_bytes())?;
        emit(&p.to.to_le_bytes())?;
        emit(&p.cost.to_le_bytes())?;
    }
    emit(view.terrain())?;
    if m.status.has_back() {
        emit(view.search())?;
    }
    for back in [false, true] {
        if back && !m.status.has_back() {
            break;
        }
        for i in 0..view.terrain().len() as u32 {
            let cell = view.cell(i, back);
            emit(&cell.cost.to_le_bytes())?;
            emit(&cell.succ.to_le_bytes())?;
            emit(&[cell.kind])?;
        }
    }
    Ok(())
}

pub(crate) fn digest(config_hash: &[u8; 32], view: &impl FlowView) -> [u8; 32] {
    let mut h = CanonicalHasher::new(b"spatial.flow.v1");
    h.update(config_hash);
    let Ok(()) = emit_body(view, |bytes| {
        h.update(bytes);
        Ok::<_, core::convert::Infallible>(())
    });
    h.finalize()
}

// A stale front belongs to a prior topology. Its paths must still descend and
// stay in bounds, but current walls, weights and links cannot validate them.
fn validate_front(c: FlowConfig, view: &impl FlowView, i: u32) -> Result<(), SpatialError> {
    let cell = view.cell(i, false);
    if cell == FlowCell::default() {
        return Ok(());
    }
    // A reachable path requires a solved front and no subsequent shift.
    let m = view.meta();
    if m.published.0 == 0 || m.revision.0 > m.published.0.saturating_mul(2) {
        return Err(InvalidField);
    }
    if cell.kind == GOAL && cell.succ == NONE && cell.cost <= u64::from(u32::MAX) {
        return Ok(());
    }
    if cell.cost == FLOW_UNREACHABLE || cell.succ as usize >= view.terrain().len() {
        return Err(InvalidField);
    }
    let next = view.cell(cell.succ, false);
    let weight = cell
        .cost
        .checked_sub(next.cost)
        .filter(|&w| w != 0)
        .ok_or(InvalidField)?;
    if cell.kind == PORTAL {
        if weight > u16::MAX as u64 || c.max_portals == 0 {
            return Err(InvalidField);
        }
    } else {
        let dir = *FlowDir::ALL.get(cell.kind as usize).ok_or(InvalidField)?;
        let mult = if cell.kind % 2 == 0 { 10 } else { 14 };
        if predecessor(c, cell.succ, dir) != Some(i) || weight % mult != 0 || weight / mult > 255 {
            return Err(InvalidField);
        }
    }
    Ok(())
}

fn validate(c: FlowConfig, view: &impl FlowView) -> Result<(), SpatialError> {
    let m = view.meta();
    let c = c.at(m);
    c.validate_logical()?;
    let n = c.total_cells()? as u32;
    let back = m.status.has_back();
    if m.goals > c.max_goals
        || m.portals > c.max_portals
        || !m.valid_revisions()
        || (m.status != FlowStatus::StagedForNextTick && m.completed != 0)
        || (m.active == NONE && m.cursor != 0)
        || (m.active != NONE
            && (m.status != FlowStatus::Searching
                || m.active >= n
                || m.cursor >= m.portals
                || view.portal(m.cursor as usize).to != m.active))
    {
        return Err(InvalidField);
    }
    for g in 0..m.goals as usize {
        if view.goal(g).0 >= n || (g > 0 && view.goal(g - 1).0 >= view.goal(g).0) {
            return Err(InvalidField);
        }
    }
    for k in 0..m.portals as usize {
        let p = view.portal(k);
        if p.from >= n
            || p.to >= n
            || p.from == p.to
            || p.cost == 0
            || (k > 0 && view.portal(k - 1).key() >= p.key())
        {
            return Err(InvalidField);
        }
    }
    let mut goal = 0;
    let mut first_open = None;
    let mut last_settled = None;
    let mut paths = 0;
    for i in 0..n {
        validate_front(c, view, i)?;
        if m.status == FlowStatus::Dirty {
            continue;
        }
        let cell = view.cell(i, back);
        let passable = view.terrain()[i as usize] != 0;
        let seed = if goal < m.goals as usize && view.goal(goal).0 == i {
            let cost = u64::from(view.goal(goal).1);
            goal += 1;
            passable.then_some(FlowCell {
                cost,
                ..FlowCell::TARGET
            })
        } else {
            None
        };
        if (cell.kind == GOAL && Some(cell) != seed)
            || seed.is_some_and(|g| g.key() < cell.key())
            || (!passable && cell != FlowCell::default())
        {
            return Err(InvalidField);
        }
        if cell != FlowCell::default() && cell.kind != GOAL {
            paths += 1usize;
        }
        if back {
            let key = (cell.cost, i);
            match view.search()[i as usize] {
                UNSEEN if cell == FlowCell::default() => {}
                OPEN if cell.cost != FLOW_UNREACHABLE => {
                    first_open = Some(first_open.map_or(key, |old| core::cmp::min(old, key)))
                }
                SETTLED if cell.cost != FLOW_UNREACHABLE => {
                    last_settled = Some(last_settled.map_or(key, |old| core::cmp::max(old, key)))
                }
                _ => return Err(InvalidField),
            }
        }
    }
    if m.status == FlowStatus::Dirty {
        return Ok(());
    }
    if (m.status == FlowStatus::Searching) != (first_open.is_some() || m.active != NONE)
        || (m.status == FlowStatus::Searching && last_settled.is_none())
        || (m.active != NONE && last_settled.map(|key| key.1) != Some(m.active))
        || first_open
            .zip(last_settled)
            .is_some_and(|(first, last)| first <= last)
    {
        return Err(InvalidField);
    }

    // Check every processed edge against the recorded best tuple. Since links
    // and grid headings are unique, each non-goal path must match exactly once.
    let settled = |v: u32| {
        if back {
            view.search()[v as usize] == SETTLED
        } else {
            view.cell(v, false).cost != FLOW_UNREACHABLE
        }
    };
    let mut matched = 0usize;
    let mut check = |u, candidate: FlowCell| {
        if candidate.cost == FLOW_UNREACHABLE {
            return Ok(());
        }
        let actual = view.cell(u, back);
        if candidate.key() < actual.key() {
            return Err(InvalidField);
        }
        matched += usize::from(candidate == actual);
        Ok(())
    };
    for v in 0..n {
        if !settled(v) {
            continue;
        }
        let cost = view.cell(v, back).cost;
        for dir in FlowDir::ALL {
            if let Some((u, edge)) = grid_edge(c, view.terrain(), v, cost, dir) {
                check(u, edge)?;
            }
        }
    }
    for k in 0..m.portals as usize {
        let p = view.portal(k);
        if settled(p.to)
            && (p.to != m.active || k < m.cursor as usize)
            && view.terrain()[p.from as usize] != 0
        {
            check(p.from, p.edge(view.cell(p.to, back).cost))?;
        }
    }
    if matched != paths {
        return Err(InvalidField);
    }
    Ok(())
}
