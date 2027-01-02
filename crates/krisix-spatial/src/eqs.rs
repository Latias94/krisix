//! Bounded, deterministic, time-sliced Environment Query Pool (`EqsPool`) (ADR-0009).

use core::cmp::Ordering;

use krisix::{
    identity::{AgentId, CellKey, TargetKey},
    scheduler::ExtensionMandatoryItem,
    score::UtilityValue,
    snapshot::CanonicalHasher,
    tick::{Tick, TickDelta},
};

use crate::{
    CandidateSource, EqsQueryId, EqsStatus, FieldRevision, FieldSourceId, SourceStamp,
    SpatialError,
    buf::MutBuf,
    graph::TacticalGraphField,
    grid::{ChunkedGridField, GridRegion},
};

/// Policy when the source [FieldRevision] changes while an EQS query is `InProgress`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EqsRestartPolicy {
    /// Discard partial ranking, reset cursor, charge one restart, and preserve the original deadline.
    RestartOnChange {
        /// Maximum allowed restarts before transitioning to `EqsStatus::Stale`.
        max_restarts: u16,
    },
    /// Immediately mark `EqsStatus::Stale` on any revision change.
    FailOnChange,
}

/// One ranked finalist inside a query's bounded Top-K buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EqsResult {
    /// Candidate target identity.
    pub target: TargetKey,
    /// Canonical nonnegative candidate utility.
    pub score: UtilityValue,
}

impl Default for EqsResult {
    fn default() -> Self {
        Self {
            target: TargetKey::None,
            score: UtilityValue::ZERO,
        }
    }
}

impl EqsResult {
    /// Strict total ranking: higher score wins, breaking ties by smaller `TargetKey` (ADR-0009).
    #[inline]
    pub fn cmp_best_first(&self, other: &Self) -> Ordering {
        other
            .score
            .cmp(&self.score)
            .then_with(|| self.target.cmp(&other.target))
    }
}

// Hashes only select buckets and probe sequences, never equality.
fn finalist_hash(target: TargetKey) -> u64 {
    let mut x = match target {
        TargetKey::None => 0,
        TargetKey::Entity(id) => id,
        TargetKey::Slot(id) => u64::from(id.0) ^ (1 << 63),
        TargetKey::Cell(CellKey {
            chunk_x,
            chunk_y,
            floor,
            local_x,
            local_y,
        })
        | TargetKey::Positioned {
            chunk_x,
            chunk_y,
            floor,
            local_x,
            local_y,
            ..
        } => {
            let chunk = (u64::from(chunk_x as u32) << 32) | u64::from(chunk_y as u32);
            let local = (u64::from(floor) << 32) | (u64::from(local_x) << 16) | u64::from(local_y);
            let entity = target
                .entity()
                .map_or(0, |id| id.wrapping_mul(0xd6e8_feb8_6659_fd93) ^ (1 << 63));
            chunk.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ local ^ entity
        }
    };
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Shared by wire decoding and immutable snapshot preparation. Each slot holds a
/// finalist index (K <= u16::MAX), keeping the stack table small even for cell keys.
pub(crate) fn validate_finalists(
    generator: EqsGenerator,
    items: &[EqsResult],
) -> Result<(), SpatialError> {
    match generator {
        EqsGenerator::GridRadius { center, radius, .. } if !items.is_empty() => {
            validate_disk(center, radius, center.floor..=center.floor, items)?
        }
        EqsGenerator::GridCylinder {
            center,
            radius,
            floor_min,
            floor_max,
        } => {
            if floor_min > floor_max || floor_max == u16::MAX || center.floor == u16::MAX {
                return Err(SpatialError::InvalidField);
            }
            validate_disk(center, radius, floor_min..=floor_max, items)?;
        }
        _ => {}
    }
    if items.iter().any(|r| r.score == UtilityValue::ZERO)
        || items
            .windows(2)
            .any(|w| w[0].cmp_best_first(&w[1]) != Ordering::Less)
    {
        return Err(SpatialError::InvalidField);
    }
    // A single score run is already strictly ordered by target.
    if items.len() < 2 || items[0].score == items[items.len() - 1].score {
        return Ok(());
    }
    // Keep small queries on a 1 KiB table. The 8 KiB variant bounds the
    // largest u16 ranking to 32 primary bucket scans and at most 21 spills.
    if items.len() <= 4096 {
        unique_targets::<512>(items)
    } else {
        unique_targets::<4096>(items)
    }
}

fn validate_disk(
    center: CellKey,
    radius: u16,
    floors: core::ops::RangeInclusive<u16>,
    items: &[EqsResult],
) -> Result<(), SpatialError> {
    // EQS stores no grid geometry. The smallest chunk fitting every local
    // coordinate minimizes both axis distances, including across chunk seams.
    let max_local =
        items.iter().fold(
            center.local_x.max(center.local_y).max(1),
            |max, item| match item.target {
                TargetKey::Cell(c) => max.max(c.local_x).max(c.local_y),
                _ => max,
            },
        );
    if max_local >= crate::grid::MAX_CHUNK_SIZE {
        return Err(SpatialError::InvalidField);
    }
    let side = i64::from(max_local) + 1;
    let coord = |chunk: i32, local: u16| i64::from(chunk) * side + i64::from(local);
    let x = coord(center.chunk_x, center.local_x);
    let y = coord(center.chunk_y, center.local_y);
    let r = u64::from(radius);
    for item in items {
        let TargetKey::Cell(c) = item.target else {
            return Err(SpatialError::InvalidField);
        };
        if !floors.contains(&c.floor) {
            return Err(SpatialError::InvalidField);
        }
        let dx = x.abs_diff(coord(c.chunk_x, c.local_x));
        let dy = y.abs_diff(coord(c.chunk_y, c.local_y));
        // Reject distant chunks before squaring to keep the sum in u64.
        if dx > r || dy > r || dx * dx + dy * dy > r * r {
            return Err(SpatialError::InvalidField);
        }
    }
    Ok(())
}

fn unique_targets<const SLOTS: usize>(items: &[EqsResult]) -> Result<(), SpatialError> {
    let limit = SLOTS * 3 / 4;
    let buckets = items.len().div_ceil(limit).next_power_of_two();
    for bucket in 0..buckets {
        let mut start = 0;
        while start < items.len() {
            let mut table = [u16::MAX; SLOTS];
            let mut used = 0;
            let mut spill = items.len();
            for (i, item) in items.iter().enumerate().skip(start) {
                let hash = finalist_hash(item.target);
                if hash as usize & (buckets - 1) != bucket {
                    continue;
                }
                let mut pos = (hash >> 8) as usize & (SLOTS - 1);
                let step = ((hash >> 32) as usize | 1) & (SLOTS - 1);
                while table[pos] != u16::MAX {
                    if items[usize::from(table[pos])].target == item.target {
                        return Err(SpatialError::InvalidField);
                    }
                    pos = (pos + step) & (SLOTS - 1);
                }
                if used < limit {
                    table[pos] = i as u16;
                    used += 1;
                } else {
                    // Probe the entire suffix against this batch, then handle any
                    // overflow in a fresh pass, even for identical hash values.
                    spill = spill.min(i);
                }
            }
            start = spill;
        }
    }
    Ok(())
}

/// Which candidates to enumerate on the bound source revision.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum EqsGenerator {
    /// Enumerate the entire source in its declared order.
    #[default]
    FullSource,
    /// Clip a Euclidean disk to the current grid window.
    GridRadius {
        /// In-bounds origin.
        center: CellKey,
        /// Inclusive radius in cells.
        radius: u16,
        /// Skip blocked cells before scoring.
        open_only: bool,
    },
    /// Breadth-first traversal in CSR order, including the open root.
    GraphHops {
        /// CSR index at depth zero.
        root_node: u32,
        /// Inclusive depth limit.
        max_hops: u16,
    },
    /// Visit all cells in the clipped disk on each floor, including walls.
    GridCylinder {
        /// In-bounds horizontal origin.
        center: CellKey,
        /// Inclusive Euclidean radius in cells.
        radius: u16,
        /// First included floor.
        floor_min: u16,
        /// Last included floor.
        floor_max: u16,
    },
}

impl EqsGenerator {
    fn region(self) -> Option<(GridRegion, bool)> {
        match self {
            Self::GridRadius {
                center,
                radius,
                open_only,
            } => Some((GridRegion::Disk { center, radius }, open_only)),
            Self::GridCylinder {
                center,
                radius,
                floor_min,
                floor_max,
            } => Some((
                GridRegion::Cylinder {
                    center,
                    radius,
                    floor_min,
                    floor_max,
                },
                false,
            )),
            _ => None,
        }
    }
}

/// Identity and source binding of a single scorer invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EqsScoreContext {
    /// Replay-stable request ID.
    pub query: EqsQueryId,
    /// Requesting agent.
    pub agent: AgentId,
    /// Revision being scored after any restart.
    pub source: SourceStamp,
    /// Host-supplied scoring policy tag.
    pub query_tag: u32,
}

/// Result of cheap filtering and optional expensive probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EqsCandidateVerdict {
    /// No probe attempted.
    FilteredOut,
    /// A probe was performed and rejected this target.
    ProbeDenied,
    /// A probe returned a utility. Zero consumes work without entering the ranking.
    Score(UtilityValue),
}

/// Submission parameters for starting a new sliced query in [EqsPool].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EqsRequest {
    /// Host-supplied scoring policy tag.
    pub query_tag: u32,
    /// Candidate enumeration for this request.
    pub generator: EqsGenerator,
    /// Requesting agent (woken via mandatory timeout on expiry).
    pub agent: AgentId,
    /// Maximum finalists retained (`1..=pool.max_top_k`).
    pub top_k: u16,
    /// Policy on source revision change.
    pub restart_policy: EqsRestartPolicy,
    /// Relative timeout from submission tick (`>= 1`).
    pub timeout: TickDelta,
}

impl Default for EqsRequest {
    fn default() -> Self {
        Self {
            agent: AgentId(0),
            top_k: 1,
            restart_policy: EqsRestartPolicy::FailOnChange,
            timeout: TickDelta(1),
            query_tag: 0,
            generator: EqsGenerator::FullSource,
        }
    }
}

/// Internal authoritative state of one query slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EqsQuerySlot {
    /// Host-supplied scoring policy tag.
    pub query_tag: u32,
    /// Candidate enumeration for this request.
    pub generator: EqsGenerator,
    /// Whether this slot is occupied.
    pub active: bool,
    /// Replay-stable handle.
    pub id: EqsQueryId,
    /// Requesting agent.
    pub agent: AgentId,
    /// Current lifecycle status.
    pub status: EqsStatus,
    /// Stable logical identity of the candidate source.
    pub source_id: FieldSourceId,
    /// Field revision bound at start or latest restart.
    pub source_revision: FieldRevision,
    /// Next unprocessed candidate index.
    pub cursor: usize,
    // Separate from the candidate count used for fair scheduling.
    pub(crate) next_cell: Option<CellKey>,
    // Restore-only validation cache. Excluded from wire, digest and diagnostics.
    pub(crate) needs_grid_bind: bool,
    /// Number of finalists retained (`<= max_top_k`).
    pub top_k_cap: u16,
    /// Number of currently stored finalists.
    pub top_k_len: u16,
    /// Number of restarts already consumed.
    pub restarts_used: u16,
    /// Restart policy.
    pub restart_policy: EqsRestartPolicy,
    /// Absolute deadline preserved across restarts (`InProgress` expires at `now >= deadline`;
    /// `Ready` expires at `now > deadline`).
    pub deadline: Tick,
    /// Tick on which scoring completed successfully or failed (visible iff `now > completed_at_tick`, strict F+1).
    pub completed_at_tick: Tick,
    /// Ready results were visible on the last successful step of this source.
    pub(crate) visible: bool,
}

impl EqsQuerySlot {
    /// Current source binding, including any restart on a newer revision.
    pub const fn source_stamp(&self) -> SourceStamp {
        SourceStamp {
            source_id: self.source_id,
            revision: self.source_revision,
        }
    }

    // No addressable candidate array can use the high bit. Old v1 cursors
    // without a continuation remain decodable.
    pub(crate) const HAS_NEXT_CELL: u64 = 1 << 63;
    pub(crate) fn wire_cursor(&self) -> u64 {
        self.cursor as u64
            | if self.next_cell.is_some() {
                Self::HAS_NEXT_CELL
            } else {
                0
            }
    }

    fn can_restart(&self) -> bool {
        matches!(self.restart_policy, EqsRestartPolicy::RestartOnChange { max_restarts } if self.restarts_used < max_restarts)
    }

    pub(crate) fn validate(&self, max_top_k: usize) -> Result<(), SpatialError> {
        let valid_status = match self.status {
            EqsStatus::Ready => self.top_k_len > 0 && self.completed_at_tick < self.deadline,
            EqsStatus::Failed => self.top_k_len == 0 && self.completed_at_tick < self.deadline,
            EqsStatus::InProgress => self.completed_at_tick == Tick(u64::MAX),
            EqsStatus::Stale => self.top_k_len == 0 && self.completed_at_tick == Tick(u64::MAX),
        };
        let allowed = match self.restart_policy {
            EqsRestartPolicy::RestartOnChange { max_restarts } => max_restarts,
            EqsRestartPolicy::FailOnChange => 0,
        };
        if let Some(cell) = self.next_cell {
            if self.status != EqsStatus::InProgress
                || self.cursor == 0
                || self.generator.region().is_none()
            {
                return Err(SpatialError::InvalidField);
            }
            validate_finalists(
                self.generator,
                &[EqsResult {
                    target: TargetKey::Cell(cell),
                    score: UtilityValue::ONE,
                }],
            )?;
        }
        if !valid_status
            || self.cursor > isize::MAX as usize
            || (matches!(self.generator, EqsGenerator::GridCylinder { .. })
                && self.status == EqsStatus::InProgress
                && self.cursor != 0
                && self.next_cell.is_none())
            || (self.visible && self.status != EqsStatus::Ready)
            || self.restarts_used > allowed
            || self.top_k_cap == 0
            || usize::from(self.top_k_cap) > max_top_k
            || self.top_k_len > self.top_k_cap
            || usize::from(self.top_k_len) > self.cursor
            || (matches!(self.generator, EqsGenerator::GraphHops { max_hops: 0, .. })
                && self.cursor > 1)
        {
            return Err(SpatialError::InvalidField);
        }
        Ok(())
    }
}

impl Default for EqsQuerySlot {
    fn default() -> Self {
        Self {
            active: false,
            query_tag: 0,
            generator: EqsGenerator::FullSource,
            id: EqsQueryId(0),
            agent: AgentId(0),
            status: EqsStatus::Failed,
            source_id: FieldSourceId(0),
            source_revision: FieldRevision(0),
            cursor: 0,
            next_cell: None,
            needs_grid_bind: false,
            top_k_cap: 0,
            top_k_len: 0,
            restarts_used: 0,
            restart_policy: EqsRestartPolicy::FailOnChange,
            deadline: Tick(0),
            completed_at_tick: Tick(u64::MAX),
            visible: false,
        }
    }
}

/// Exact buffer lengths for pure `#![no_std]` [EqsPool::from_buffers].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EqsRequirements {
    /// Length for `slots` and `active_order` (`max_queries`).
    pub slots: usize,
    /// Length for `results` (`max_queries * max_top_k`).
    pub results: usize,
}

/// Caller-supplied mutable slices for `#![no_std]` [EqsPool::from_buffers].
#[derive(Debug)]
pub struct EqsBuffers<'s> {
    /// Query slot storage (`requirements.slots`).
    pub slots: &'s mut [EqsQuerySlot],
    /// Ranked Top-K finalist storage (`requirements.results`).
    pub results: &'s mut [EqsResult],
    /// Canonical `EqsQueryId ASC` active slot index table (`requirements.slots`).
    pub active_order: &'s mut [u32],
}

/// Caller-supplied mutable slices for `#![no_std]` [EqsSnapshot::from_buffers].
#[derive(Debug)]
pub struct EqsSnapshotBuffers<'s> {
    /// Query slot storage (`requirements.slots`).
    pub slots: &'s mut [EqsQuerySlot],
    /// Ranked Top-K finalist storage (`requirements.results`).
    pub results: &'s mut [EqsResult],
}

impl EqsRequirements {
    /// Validate limits and compute exact slice lengths for `#![no_std]` construction.
    pub fn compute(max_queries: usize, max_top_k: usize) -> Result<Self, SpatialError> {
        if max_queries == 0
            || max_queries > u32::MAX as usize
            || max_top_k == 0
            || max_top_k > usize::from(u16::MAX)
        {
            return Err(SpatialError::InvalidField);
        }
        let results = max_queries
            .checked_mul(max_top_k)
            .ok_or(SpatialError::CapacityExceeded)?;
        crate::buf::check_layout::<EqsQuerySlot>(max_queries)?;
        crate::buf::check_layout::<u32>(max_queries)?;
        crate::buf::check_layout::<EqsResult>(results)?;
        Ok(Self {
            slots: max_queries,
            results,
        })
    }
}

/// Reusable snapshot slot for [EqsPool].
#[derive(Debug)]
pub struct EqsSnapshot<'s> {
    pub(crate) valid: bool,
    pub(crate) max_queries: usize,
    pub(crate) max_top_k: usize,
    pub(crate) next_query_id: u64,
    pub(crate) round_robin_after_id: u64,
    pub(crate) canonical_digest: Option<[u8; 32]>,
    pub(crate) slots: MutBuf<'s, EqsQuerySlot>,
    pub(crate) results: MutBuf<'s, EqsResult>,
}

impl<'s> EqsSnapshot<'s> {
    pub(crate) fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.active).count()
    }

    pub(crate) fn compute_digest(&self) -> Result<[u8; 32], SpatialError> {
        let mut h = eqs_hasher(
            self.max_queries,
            self.max_top_k,
            self.next_query_id,
            self.round_robin_after_id,
        );
        self.for_each_ordered(self.active_count(), |idx| {
            hash_slot(
                &self.slots[idx],
                &self.results[idx * self.max_top_k..],
                &mut h,
            );
            Ok(())
        })?;
        Ok(h.finalize())
    }

    // Captures and decoded checkpoints are already packed in ascending ID order.
    // Fall back to repeated selection for physically reordered snapshot buffers.
    pub(crate) fn for_each_ordered(
        &self,
        count: usize,
        mut visit: impl FnMut(usize) -> Result<(), SpatialError>,
    ) -> Result<(), SpatialError> {
        let prefix = &self.slots[..count];
        if prefix.iter().all(|s| s.active) && prefix.windows(2).all(|w| w[0].id.0 < w[1].id.0) {
            for idx in 0..count {
                visit(idx)?;
            }
        } else {
            let mut prev = 0;
            for _ in 0..count {
                let (idx, s) = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.active && s.id.0 > prev)
                    .min_by_key(|(_, s)| s.id.0)
                    .ok_or(SpatialError::InvalidField)?;
                prev = s.id.0;
                visit(idx)?;
            }
        }
        Ok(())
    }

    /// Construct a `#![no_std]` reusable [EqsSnapshot] from caller-owned slices.
    pub fn from_buffers(
        max_queries: usize,
        max_top_k: usize,
        buffers: EqsSnapshotBuffers<'s>,
    ) -> Result<Self, SpatialError> {
        let req = EqsRequirements::compute(max_queries, max_top_k)?;
        if buffers.slots.len() < req.slots || buffers.results.len() < req.results {
            return Err(SpatialError::CapacityExceeded);
        }
        let slots = &mut buffers.slots[..req.slots];
        slots.fill(EqsQuerySlot::default());
        let results = &mut buffers.results[..req.results];
        results.fill(EqsResult::default());
        Ok(Self {
            valid: false,
            max_queries,
            max_top_k,
            next_query_id: 1,
            round_robin_after_id: 0,
            canonical_digest: None,
            slots: MutBuf::borrowed(slots),
            results: MutBuf::borrowed(results),
        })
    }

    /// Whether this snapshot holds valid captured state.
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Captured canonical BLAKE3 digest.
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        if self.valid {
            self.canonical_digest
        } else {
            None
        }
    }

    /// Invalidate the capture while preserving its reusable storage.
    pub fn mark_recycled(&mut self) {
        self.valid = false;
        self.canonical_digest = None;
        self.next_query_id = 1;
        self.round_robin_after_id = 0;
        self.slots.fill(EqsQuerySlot::default());
    }
}

#[cfg(feature = "alloc")]
impl EqsSnapshot<'static> {
    /// Allocate a fixed-capacity owned [EqsSnapshot].
    pub fn new_owned(max_queries: usize, max_top_k: usize) -> Result<Self, SpatialError> {
        let req = EqsRequirements::compute(max_queries, max_top_k)?;
        Ok(Self {
            valid: false,
            max_queries,
            max_top_k,
            next_query_id: 1,
            round_robin_after_id: 0,
            canonical_digest: None,
            slots: MutBuf::owned_filled(req.slots, EqsQuerySlot::default()),
            results: MutBuf::owned_filled(req.results, EqsResult::default()),
        })
    }
}

/// Validated restore token for [EqsPool] (ADR-0007).
#[derive(Debug)]
pub struct PreparedEqsRestore<'a, 'snap> {
    instance_id: u64,
    mutation_epoch: u64,
    slot: &'a EqsSnapshot<'snap>,
}

impl PreparedEqsRestore<'_, '_> {
    /// Digest of the validated snapshot, absent for a lazy capture.
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        self.slot.canonical_digest()
    }
}

/// Bounded fixed-capacity pool of deterministic time-sliced environment queries.
#[derive(Debug)]
pub struct EqsPool<'s> {
    mutation_epoch: u64,
    instance_id: u64,
    max_queries: usize,
    max_top_k: usize,
    next_query_id: u64,
    round_robin_after_id: u64,
    slots: MutBuf<'s, EqsQuerySlot>,
    results: MutBuf<'s, EqsResult>,
    /// Active slot indices maintained strictly sorted by `slots[idx].id ASC` (`O(active)` scans).
    active_order: MutBuf<'s, u32>,
    active_len: usize,
}

#[cfg(feature = "alloc")]
impl EqsPool<'static> {
    /// Preallocate a fixed-capacity [`EqsPool`] using `alloc`.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::InvalidField`] if `max_queries == 0` or `max_top_k == 0`, or
    /// [`SpatialError::CapacityExceeded`] if required slice lengths overflow `usize`.
    pub fn new_owned(max_queries: usize, max_top_k: usize) -> Result<Self, SpatialError> {
        let req = EqsRequirements::compute(max_queries, max_top_k)?;
        Ok(Self {
            max_queries,
            max_top_k,
            next_query_id: 1,
            round_robin_after_id: 0,
            slots: MutBuf::owned_filled(req.slots, EqsQuerySlot::default()),
            results: MutBuf::owned_filled(req.results, EqsResult::default()),
            active_order: MutBuf::owned_filled(req.slots, 0u32),
            instance_id: crate::next_instance_id(),
            mutation_epoch: 1,
            active_len: 0,
        })
    }
}

impl<'s> EqsPool<'s> {
    #[cfg(feature = "alloc")]
    /// Allocate a matching reusable [EqsSnapshot].
    pub fn alloc_snapshot(&self) -> EqsSnapshot<'static> {
        EqsSnapshot::new_owned(self.max_queries, self.max_top_k).expect("validated pool dimensions")
    }

    fn changed(&mut self) {
        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
    }

    /// Construct a pure `#![no_std]` zero-`alloc` [EqsPool] from caller-owned slices.
    pub fn from_buffers(
        max_queries: usize,
        max_top_k: usize,
        buffers: EqsBuffers<'s>,
    ) -> Result<Self, SpatialError> {
        let req = EqsRequirements::compute(max_queries, max_top_k)?;
        if buffers.slots.len() < req.slots
            || buffers.results.len() < req.results
            || buffers.active_order.len() < req.slots
        {
            return Err(SpatialError::CapacityExceeded);
        }
        let slots = &mut buffers.slots[..req.slots];
        slots.fill(EqsQuerySlot::default());
        let results = &mut buffers.results[..req.results];
        results.fill(EqsResult::default());
        let active_order = &mut buffers.active_order[..req.slots];
        active_order.fill(0u32);
        Ok(Self {
            max_queries,
            max_top_k,
            next_query_id: 1,
            round_robin_after_id: 0,
            slots: MutBuf::borrowed(slots),
            results: MutBuf::borrowed(results),
            active_order: MutBuf::borrowed(active_order),
            instance_id: crate::next_instance_id(),
            mutation_epoch: 1,
            active_len: 0,
        })
    }

    /// Submit a new sliced environment query bound to `source_stamp` at `now`.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::InvalidField`] if `top_k == 0`, `top_k > max_top_k`, `timeout == 0`,
    /// the cylinder bounds are invalid, or deadline arithmetic overflows; or [`SpatialError::CapacityExceeded`] if all query slots
    /// are occupied or query IDs wrap.
    pub fn submit(
        &mut self,
        request: EqsRequest,
        source_stamp: SourceStamp,
        now: Tick,
    ) -> Result<EqsQueryId, SpatialError> {
        validate_finalists(request.generator, &[])?;
        if request.top_k == 0
            || usize::from(request.top_k) > self.max_top_k
            || request.timeout.0 == 0
        {
            return Err(SpatialError::InvalidField);
        }
        let deadline = now
            .checked_add(request.timeout)
            .ok_or(SpatialError::InvalidField)?;
        let Some(slot_idx) = self.slots.iter().position(|s| !s.active) else {
            return Err(SpatialError::CapacityExceeded);
        };
        let id = EqsQueryId(self.next_query_id);
        self.next_query_id = self
            .next_query_id
            .checked_add(1)
            .ok_or(SpatialError::CapacityExceeded)?;

        self.slots[slot_idx] = EqsQuerySlot {
            active: true,
            query_tag: request.query_tag,
            generator: request.generator,
            id,
            agent: request.agent,
            status: EqsStatus::InProgress,
            source_id: source_stamp.source_id,
            source_revision: source_stamp.revision,
            cursor: 0,
            next_cell: None,
            needs_grid_bind: false,
            top_k_cap: request.top_k,
            top_k_len: 0,
            restarts_used: 0,
            restart_policy: request.restart_policy,
            deadline,
            completed_at_tick: Tick(u64::MAX),
            visible: false,
        };
        // `id` is strictly greater than all existing active IDs -> O(1) append preserves ASC order!
        self.active_order[self.active_len] = slot_idx as u32;
        self.changed();
        self.active_len += 1;
        Ok(id)
    }

    /// Release a finished or cancelled query slot back to the pool.
    pub fn release(&mut self, id: EqsQueryId) -> bool {
        let Some(order_pos) = self.find_active_order_pos(id) else {
            return false;
        };
        let slot_idx = self.active_order[order_pos] as usize;
        self.slots[slot_idx].active = false;
        if order_pos + 1 < self.active_len {
            self.active_order
                .copy_within(order_pos + 1..self.active_len, order_pos);
        }
        self.changed();
        self.active_len -= 1;
        true
    }

    /// Release all queries owned by a despawning agent, including completed queries.
    /// The rotation cursor remains a logical ID even when its query is removed.
    pub fn cancel_agent_queries(&mut self, agent: AgentId) -> usize {
        let mut kept = 0;
        for pos in 0..self.active_len {
            let idx = self.active_order[pos];
            let slot = &mut self.slots[idx as usize];
            if slot.agent == agent {
                slot.active = false;
            } else {
                self.active_order[kept] = idx;
                kept += 1;
            }
        }
        let removed = self.active_len - kept;
        if removed != 0 {
            self.changed();
        }
        self.active_len = kept;
        removed
    }

    /// Inspect current status of `id` at `now` (respecting strict F+1 visibility and deadline expiry).
    pub fn status_at(&self, id: EqsQueryId, now: Tick) -> Option<EqsStatus> {
        let slot_idx = self.find_active_slot(id)?;
        let s = self.slots[slot_idx];
        Some(effective_status(&s, now, None))
    }

    /// Inspect current status of `id` at `now` against the live `source_stamp` of its source.
    pub fn status_at_stamp(
        &self,
        id: EqsQueryId,
        now: Tick,
        source_stamp: SourceStamp,
    ) -> Option<EqsStatus> {
        let slot_idx = self.find_active_slot(id)?;
        let s = self.slots[slot_idx];
        Some(effective_status(&s, now, Some(source_stamp)))
    }

    /// Read full query metadata for diagnostics or tests (`O(log active)`).
    pub fn query_state(&self, id: EqsQueryId) -> Option<EqsQuerySlot> {
        let slot_idx = self.find_active_slot(id)?;
        Some(EqsQuerySlot {
            needs_grid_bind: false,
            ..self.slots[slot_idx]
        })
    }

    /// Read finalists by time alone. Use a source stamp for live revalidation.
    pub fn ready_results(&self, id: EqsQueryId, now: Tick) -> Option<&[EqsResult]> {
        let idx = self.find_active_slot(id)?;
        (effective_status(&self.slots[idx], now, None) == EqsStatus::Ready)
            .then(|| self.finalists(idx))
    }

    /// Read finalists visible at the last successful step of this source, including
    /// zero-budget steps. Step the source each tick for F+1 publication and expiry.
    /// Use [Self::revalidate_best] to check a specific tick before committing.
    pub fn ready_results_for_stamp(
        &self,
        id: EqsQueryId,
        stamp: SourceStamp,
    ) -> Option<&[EqsResult]> {
        let idx = self.find_active_slot(id)?;
        let s = &self.slots[idx];
        (s.visible && s.source_stamp() == stamp).then(|| self.finalists(idx))
    }

    fn finalists(&self, idx: usize) -> &[EqsResult] {
        let base = idx * self.max_top_k;
        &self.results[base..base + usize::from(self.slots[idx].top_k_len)]
    }

    /// Revalidate Top-K finalists of a visible, unexpired `Ready` query against live eligibility
    /// rules before commit (ADR-0009). A `Stale` or unready query returns `None`.
    pub fn revalidate_best(
        &self,
        id: EqsQueryId,
        now: Tick,
        source_stamp: SourceStamp,
        mut is_still_valid: impl FnMut(TargetKey) -> bool,
    ) -> Option<EqsResult> {
        let idx = self.find_active_slot(id)?;
        if effective_status(&self.slots[idx], now, Some(source_stamp)) != EqsStatus::Ready {
            return None;
        }
        self.finalists(idx)
            .iter()
            .copied()
            .find(|r| is_still_valid(r.target))
    }

    /// Step only queries bound to this source, in rotating query ID order.
    /// Call once per source each tick, even with zero budget, to process deadlines.
    ///
    /// 1. Mandatory deadline checks run FIRST even when `candidate_budget == 0`, pushing one
    ///    `ExtensionMandatoryItem` into `mandatory_wakes` per expired `InProgress` query (failing
    ///    closed with zero state mutation if `mandatory_wakes` is too small).
    /// 2. Unconsumed `Ready` queries past deadline or on a superseded revision transition to `Stale`.
    /// 3. Revision changes on `InProgress` queries apply `RestartOnChange` (preserving original
    ///    deadline) or transition to `Stale`. A disk whose center left the grid goes stale directly.
    /// 4. Optional `candidate_budget` is distributed fairly across eligible `InProgress` queries
    ///    (eliminating head-of-line starvation) in rotating query ID order.
    /// 5. Successful and failed scores both have strict `F+1` visibility (`now > completed_at_tick`).
    ///
    /// Returns `(candidates_scored, mandatory_wakes_written)`.
    pub fn step_queries(
        &mut self,
        now: Tick,
        candidate_budget: u32,
        source: &dyn CandidateSource,
        mut scorer: impl FnMut(EqsScoreContext, TargetKey) -> Option<UtilityValue>,
        wakes: &mut [ExtensionMandatoryItem],
    ) -> Result<(u32, usize), SpatialError> {
        let (candidates, _, written) = self.step_queries_budgeted(
            now,
            candidate_budget,
            candidate_budget,
            source,
            |ctx, t| {
                scorer(ctx, t).map_or(EqsCandidateVerdict::FilteredOut, EqsCandidateVerdict::Score)
            },
            wakes,
        )?;
        Ok((candidates, written))
    }

    /// Step full-source and local disk requests without enumerating cells outside the disk bounds.
    pub fn step_queries_on_grid(
        &mut self,
        now: Tick,
        candidate_budget: u32,
        grid: &ChunkedGridField<'_>,
        scorer: impl FnMut(EqsScoreContext, TargetKey) -> Option<UtilityValue>,
        wakes: &mut [ExtensionMandatoryItem],
    ) -> Result<(u32, usize), SpatialError> {
        self.step_queries(now, candidate_budget, grid, scorer, wakes)
    }

    /// Step full-source and hop-limited requests. The inline queue fits 1024 reached nodes.
    /// For larger neighborhoods use [Self::step_queries_budgeted_with_scratch].
    pub fn step_queries_on_graph(
        &mut self,
        now: Tick,
        candidate_budget: u32,
        graph: &TacticalGraphField<'_>,
        scorer: impl FnMut(EqsScoreContext, TargetKey) -> Option<UtilityValue>,
        wakes: &mut [ExtensionMandatoryItem],
    ) -> Result<(u32, usize), SpatialError> {
        self.step_queries(now, candidate_budget, graph, scorer, wakes)
    }

    /// Return (candidates examined, probes consumed, wakes written). Stop before calling
    /// the scorer when either budget runs out, since a call may perform a probe.
    pub fn step_queries_budgeted(
        &mut self,
        now: Tick,
        candidate_budget: u32,
        probe_budget: u32,
        source: &dyn CandidateSource,
        scorer: impl FnMut(EqsScoreContext, TargetKey) -> EqsCandidateVerdict,
        wakes: &mut [ExtensionMandatoryItem],
    ) -> Result<(u32, u32, usize), SpatialError> {
        if source.as_graph().is_some() {
            self.step_queries_budgeted_with_scratch(
                now,
                candidate_budget,
                probe_budget,
                source,
                scorer,
                wakes,
                &mut [0; 1024],
            )
        } else {
            self.step_queries_budgeted_with_scratch(
                now,
                candidate_budget,
                probe_budget,
                source,
                scorer,
                wakes,
                &mut [],
            )
        }
    }

    /// As [Self::step_queries_budgeted], with caller-provided BFS queue storage. One word
    /// per graph node always suffices. An extra word per 32 nodes enables bitmap
    /// membership checks on graphs larger than 1024 nodes. Scratch is never captured.
    #[allow(clippy::too_many_arguments)]
    pub fn step_queries_budgeted_with_scratch(
        &mut self,
        now: Tick,
        mut candidate_budget: u32,
        probe_budget: u32,
        source: &dyn CandidateSource,
        mut scorer: impl FnMut(EqsScoreContext, TargetKey) -> EqsCandidateVerdict,
        mandatory_wakes: &mut [ExtensionMandatoryItem],
        queue: &mut [u32],
    ) -> Result<(u32, u32, usize), SpatialError> {
        let (source_stamp, full) = source.candidates();
        let mut work = QueryWork {
            full,
            grid: source.as_grid(),
            graph: source.as_graph(),
            queue,
            probes: probe_budget,
            scorer: &mut scorer,
        };

        // Fail closed before mutating any slot if mandatory deadline wakes exceed output capacity.
        let mut expired_count = 0usize;
        for oi in 0..self.active_len {
            let s = &self.slots[self.active_order[oi] as usize];
            if s.source_id == source_stamp.source_id
                && s.status == EqsStatus::InProgress
                && s.deadline.is_due(now)
            {
                expired_count += 1;
            }
        }
        if expired_count > mandatory_wakes.len() {
            return Err(SpatialError::CapacityExceeded);
        }

        // Validate all generator bindings and queue capacity before changing any slot.
        let scoring = candidate_budget != 0 && probe_budget != 0;
        if scoring || work.grid.is_some() {
            for &idx in &self.active_order[..self.active_len] {
                let s = &self.slots[idx as usize];
                if (scoring || s.needs_grid_bind)
                    && s.source_id == source_stamp.source_id
                    && s.status == EqsStatus::InProgress
                    && !s.deadline.is_due(now)
                    && (s.source_revision == source_stamp.revision || s.can_restart())
                {
                    work.validate(s, source_stamp.revision)?;
                }
            }
        }
        let mut changed = false;
        let mut wakes_written = 0usize;
        let mut eligible_count = 0u32;

        // Pass 1: Mandatory deadline expiry, stale-Ready cleanup, and revision-change handling.
        for oi in 0..self.active_len {
            let slot_idx = self.active_order[oi] as usize;
            let s = &mut self.slots[slot_idx];
            if s.source_id != source_stamp.source_id {
                continue;
            }
            match s.status {
                EqsStatus::Ready => {
                    changed |= now > s.deadline
                        || source_stamp.revision != s.source_revision
                        || s.visible != (now > s.completed_at_tick);
                    if now > s.deadline || source_stamp.revision != s.source_revision {
                        s.next_cell = None;
                        s.status = EqsStatus::Stale;
                        s.top_k_len = 0;
                        s.completed_at_tick = Tick(u64::MAX);
                        s.visible = false;
                    } else {
                        s.visible = now > s.completed_at_tick;
                    }
                }
                EqsStatus::InProgress => {
                    changed |= s.deadline.is_due(now) || source_stamp.revision != s.source_revision;
                    if s.deadline.is_due(now) {
                        s.next_cell = None;
                        s.status = EqsStatus::Stale;
                        s.top_k_len = 0;
                        mandatory_wakes[wakes_written] = ExtensionMandatoryItem {
                            agent: s.agent,
                            tag: (s.id.0 & 0xFFFF_FFFF) as u32,
                        };
                        wakes_written += 1;
                        continue;
                    }
                    // A scrolled-out center cannot restart on this window. Keep
                    // deadline wakes and unrelated queries on the same source live.
                    if let EqsGenerator::GridRadius { center, .. }
                    | EqsGenerator::GridCylinder { center, .. } = s.generator
                        && work
                            .grid
                            .is_some_and(|grid| grid.cell_to_local(center).is_none())
                    {
                        changed = true;
                        s.next_cell = None;
                        s.status = EqsStatus::Stale;
                        s.top_k_len = 0;
                        continue;
                    }
                    if source_stamp.revision != s.source_revision {
                        if !s.can_restart() {
                            s.next_cell = None;
                            s.status = EqsStatus::Stale;
                            s.top_k_len = 0;
                            continue;
                        }
                        s.restarts_used += 1;
                        s.source_revision = source_stamp.revision;
                        s.cursor = 0;
                        s.next_cell = None;
                        s.top_k_len = 0;
                    }
                    if work.grid.is_some() {
                        s.needs_grid_bind = false;
                    }
                    eligible_count += 1;
                }
                EqsStatus::Stale | EqsStatus::Failed => {}
            }
        }

        if changed || (eligible_count > 0 && candidate_budget > 0 && probe_budget > 0) {
            self.changed();
        }
        // Rotate only optional scoring. Deadline wakes remain ordered by ID.
        let initial_budget = candidate_budget;
        let mut remaining = eligible_count;
        while candidate_budget > 0 && work.probes > 0 && remaining > 0 {
            let before = (candidate_budget, remaining);
            let start = self.active_order[..self.active_len]
                .partition_point(|&idx| self.slots[idx as usize].id.0 <= self.round_robin_after_id);
            // When either budget is scarce, give one candidate to the least advanced
            // query. Rotating ID breaks ties even when sources share the pool.
            let (start, count, share) = if candidate_budget < remaining || work.probes < remaining {
                let Some(pos) = (start..self.active_len)
                    .chain(0..start)
                    .filter(|&pos| {
                        let s = &self.slots[self.active_order[pos] as usize];
                        s.source_id == source_stamp.source_id && s.status == EqsStatus::InProgress
                    })
                    .min_by_key(|&pos| self.slots[self.active_order[pos] as usize].cursor)
                else {
                    break;
                };
                (pos, 1, 1)
            } else if remaining == 1 {
                // Filtered candidates can use the whole candidate budget without a probe.
                (start, self.active_len, candidate_budget)
            } else {
                (
                    start,
                    self.active_len,
                    candidate_budget.min(work.probes) / remaining,
                )
            };
            for pos in (start..self.active_len).chain(0..start).take(count) {
                let idx = self.active_order[pos] as usize;
                let s = &self.slots[idx];
                if s.source_id != source_stamp.source_id || s.status != EqsStatus::InProgress {
                    continue;
                }
                self.round_robin_after_id = s.id.0;
                candidate_budget -= self.advance_slot(idx, now, share, &mut work);
                if self.slots[idx].status != EqsStatus::InProgress {
                    remaining -= 1;
                }
                if candidate_budget == 0 || work.probes == 0 {
                    break;
                }
            }
            // Each round must spend candidates or finish at least one query.
            if before == (candidate_budget, remaining) {
                break;
            }
        }
        let total_scored = initial_budget - candidate_budget;
        Ok((total_scored, probe_budget - work.probes, wakes_written))
    }

    /// Number of currently occupied query slots.
    pub const fn active_count(&self) -> usize {
        self.active_len
    }

    /// Maximum concurrent queries supported by this pool.
    pub const fn capacity(&self) -> usize {
        self.max_queries
    }

    /// Convenience standalone restore ([`Self::prepare_restore`] + [`Self::publish_restore`]).
    ///
    /// # Errors
    ///
    /// Forwards any validation error from [`Self::prepare_restore`] without mutating live queries.
    pub fn restore(&mut self, slot: &EqsSnapshot<'_>) -> Result<(), SpatialError> {
        let prepared = self.prepare_restore(slot)?;
        self.publish_restore(prepared);
        Ok(())
    }

    /// Capture authoritative pool state into `slot` in canonical [`EqsQueryId`] ascending order.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::CapacityExceeded`] if `slot` dimensions do not match this pool.
    pub fn capture(&self, slot: &mut EqsSnapshot<'_>) -> Result<(), SpatialError> {
        if slot.slots.len() != self.max_queries || slot.results.len() != self.results.len() {
            return Err(SpatialError::CapacityExceeded);
        }
        slot.slots.fill(EqsQuerySlot::default());
        slot.results.fill(EqsResult::default());
        for oi in 0..self.active_len {
            let src_idx = self.active_order[oi] as usize;
            let s = self.slots[src_idx];
            slot.slots[oi] = s;
            let klen = usize::from(s.top_k_len);
            let src_base = src_idx * self.max_top_k;
            let dst_base = oi * self.max_top_k;
            slot.results[dst_base..dst_base + klen]
                .copy_from_slice(&self.results[src_base..src_base + klen]);
        }
        slot.max_queries = self.max_queries;
        slot.max_top_k = self.max_top_k;
        slot.next_query_id = self.next_query_id;
        slot.round_robin_after_id = self.round_robin_after_id;
        slot.canonical_digest = Some(self.canonical_digest());
        slot.valid = true;
        Ok(())
    }

    /// Validate phase of joint atomic restore (checks per-slot invariants, Top-K ordering,
    /// ID uniqueness, and canonical BLAKE3 digest integrity).
    pub fn prepare_restore<'a, 'snap>(
        &self,
        slot: &'a EqsSnapshot<'snap>,
    ) -> Result<PreparedEqsRestore<'a, 'snap>, SpatialError> {
        if !slot.valid
            || slot.max_queries != self.max_queries
            || slot.max_top_k != self.max_top_k
            || slot.slots.len() != self.max_queries
            || slot.results.len() != self.results.len()
            || slot.round_robin_after_id >= slot.next_query_id
        {
            return Err(SpatialError::InvalidField);
        }

        for (i, s) in slot.slots.iter().enumerate() {
            if !s.active {
                continue;
            }
            if s.id.0 == 0 || s.id.0 >= slot.next_query_id {
                return Err(SpatialError::InvalidField);
            }
            s.validate(self.max_top_k)?;
            let base = i * self.max_top_k;
            let klen = usize::from(s.top_k_len);
            validate_finalists(s.generator, &slot.results[base..base + klen])?;
        }
        if Some(slot.compute_digest()?) != slot.canonical_digest {
            return Err(SpatialError::InvalidField);
        }

        Ok(PreparedEqsRestore {
            instance_id: self.instance_id,
            mutation_epoch: self.mutation_epoch,
            slot,
        })
    }

    /// Publish the validated snapshot. Panics after an intervening mutation or if prepared for another instance.
    pub fn publish_restore(&mut self, prepared: PreparedEqsRestore<'_, '_>) {
        assert_eq!(prepared.instance_id, self.instance_id, "foreign eqs token");
        assert_eq!(
            prepared.mutation_epoch, self.mutation_epoch,
            "stale PreparedEqsRestore"
        );
        self.changed();
        let slot = prepared.slot;
        self.next_query_id = slot.next_query_id;
        self.round_robin_after_id = slot.round_robin_after_id;
        self.slots.copy_from_slice(&slot.slots[..self.max_queries]);
        for s in &mut *self.slots {
            s.needs_grid_bind = s.next_cell.is_some();
        }
        let results_len = self.results.len();
        self.results.copy_from_slice(&slot.results[..results_len]);
        self.rebuild_active_order();
    }

    /// Canonical BLAKE3 digest over all active queries in `EqsQueryId ASC` order (`O(active)`).
    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut h = eqs_hasher(
            self.max_queries,
            self.max_top_k,
            self.next_query_id,
            self.round_robin_after_id,
        );
        for &idx in &self.active_order[..self.active_len] {
            let idx = idx as usize;
            hash_slot(
                &self.slots[idx],
                &self.results[idx * self.max_top_k..],
                &mut h,
            );
        }
        h.finalize()
    }

    // ---- Internal helpers ----

    fn find_active_order_pos(&self, id: EqsQueryId) -> Option<usize> {
        self.active_order[..self.active_len]
            .binary_search_by(|&slot_idx| self.slots[slot_idx as usize].id.cmp(&id))
            .ok()
    }

    fn find_active_slot(&self, id: EqsQueryId) -> Option<usize> {
        let pos = self.find_active_order_pos(id)?;
        Some(self.active_order[pos] as usize)
    }

    fn rebuild_active_order(&mut self) {
        let mut count = 0usize;
        for (idx, s) in self.slots.iter().enumerate() {
            if s.active {
                self.active_order[count] = idx as u32;
                count += 1;
            }
        }
        self.active_order[..count]
            .sort_unstable_by(|&a, &b| self.slots[a as usize].id.cmp(&self.slots[b as usize].id));
        self.active_len = count;
    }

    fn advance_slot(
        &mut self,
        slot_idx: usize,
        now: Tick,
        budget: u32,
        work: &mut QueryWork<'_>,
    ) -> u32 {
        let s = &mut self.slots[slot_idx];
        let ctx = EqsScoreContext {
            agent: s.agent,
            query: s.id,
            query_tag: s.query_tag,
            source: s.source_stamp(),
        };
        let base = slot_idx * self.max_top_k;
        let mut top = EqsTopK {
            out: &mut self.results[base..base + usize::from(s.top_k_cap)],
            len: usize::from(s.top_k_len),
        };
        let (scored, next) = work
            .evaluate(s.generator, ctx, budget, s.cursor, s.next_cell, &mut top)
            .expect("prevalidated generator and scratch");
        s.top_k_len = top.len as u16;
        s.cursor += scored as usize;
        s.next_cell = match next {
            Some(TargetKey::Cell(cell)) if s.generator.region().is_some() => Some(cell),
            _ => None,
        };
        if next.is_none() {
            s.status = if top.len == 0 {
                EqsStatus::Failed
            } else {
                EqsStatus::Ready
            };
            s.completed_at_tick = now;
        }
        scored
    }
}

struct EqsTopK<'a> {
    out: &'a mut [EqsResult],
    len: usize,
}

impl EqsTopK<'_> {
    fn insert(&mut self, item: EqsResult) {
        if item.score == UtilityValue::ZERO {
            return;
        }
        let ranked = &self.out[..self.len];
        let pos = ranked.partition_point(|r| r.cmp_best_first(&item).is_lt());
        if pos == self.out.len() {
            return;
        }
        let end = if let Some(dup) = ranked.iter().position(|r| r.target == item.target) {
            if ranked[dup].score >= item.score {
                return;
            }
            dup
        } else {
            self.len = (self.len + 1).min(self.out.len());
            self.len - 1
        };
        self.out.copy_within(pos..end, pos + 1);
        self.out[pos] = item;
    }

    fn score_iter(
        &mut self,
        ctx: EqsScoreContext,
        mut candidates: impl Iterator<Item = TargetKey>,
        budget: u32,
        probes: &mut u32,
        scorer: &mut dyn FnMut(EqsScoreContext, TargetKey) -> EqsCandidateVerdict,
    ) -> (u32, Option<TargetKey>) {
        let mut scored = 0;
        while scored < budget && *probes > 0 {
            let Some(target) = candidates.next() else {
                return (scored, None);
            };
            scored += 1;
            match scorer(ctx, target) {
                EqsCandidateVerdict::FilteredOut => continue,
                EqsCandidateVerdict::ProbeDenied => {}
                EqsCandidateVerdict::Score(score) => self.insert(EqsResult { target, score }),
            }
            *probes -= 1;
        }
        (scored, candidates.next())
    }
}

/// Accounting for an immediate, read-only query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EqsImmediateReport {
    /// Length of the sorted output prefix.
    pub written: usize,
    /// Scorer invocations, including cheap filters.
    pub candidates_examined: u32,
    /// Denied and scored probes, including zero scores.
    pub probes_consumed: u32,
    /// Every generated candidate was examined.
    pub complete: bool,
    /// Actual source revision supplied to the scorer.
    pub source_stamp: SourceStamp,
}

/// Rank exactly the supplied candidates in input order, using the output length
/// as K. The supplied stamp replaces the source in the scoring context.
pub fn evaluate_slice_top_k_into(
    candidates: &[TargetKey],
    source_stamp: SourceStamp,
    mut ctx: EqsScoreContext,
    candidate_budget: u32,
    probe_budget: u32,
    mut scorer: impl FnMut(EqsScoreContext, TargetKey) -> EqsCandidateVerdict,
    out: &mut [EqsResult],
) -> Result<EqsImmediateReport, SpatialError> {
    ctx.source = source_stamp;
    let mut probes = probe_budget;
    let mut top = EqsTopK { out, len: 0 };
    let (candidates_examined, next) = top.score_iter(
        ctx,
        candidates.iter().copied(),
        candidate_budget,
        &mut probes,
        &mut scorer,
    );
    Ok(EqsImmediateReport {
        written: top.len,
        candidates_examined,
        probes_consumed: probe_budget - probes,
        complete: next.is_none(),
        source_stamp,
    })
}

/// Rank a generator immediately without submitting or publishing a pooled query.
/// The field supplies the context's source stamp. Graph traversal defaults to a
/// 1024-word queue. One caller-provided word per node always suffices.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_top_k_into(
    source: &dyn CandidateSource,
    generator: EqsGenerator,
    mut ctx: EqsScoreContext,
    candidate_budget: u32,
    probe_budget: u32,
    mut scorer: impl FnMut(EqsScoreContext, TargetKey) -> EqsCandidateVerdict,
    graph_scratch: Option<&mut [u32]>,
    out: &mut [EqsResult],
) -> Result<EqsImmediateReport, SpatialError> {
    let (source_stamp, full) = source.candidates();
    ctx.source = source_stamp;
    let mut inline;
    let queue = match graph_scratch {
        Some(queue) => queue,
        None if matches!(generator, EqsGenerator::GraphHops { .. }) => {
            inline = [0; 1024];
            &mut inline[..]
        }
        None => &mut [],
    };
    let mut work = QueryWork {
        full,
        grid: source.as_grid(),
        graph: source.as_graph(),
        queue,
        probes: probe_budget,
        scorer: &mut scorer,
    };
    let mut top = EqsTopK { out, len: 0 };
    let (candidates_examined, next) =
        work.evaluate(generator, ctx, candidate_budget, 0, None, &mut top)?;
    Ok(EqsImmediateReport {
        written: top.len,
        candidates_examined,
        probes_consumed: probe_budget - work.probes,
        complete: next.is_none(),
        source_stamp,
    })
}

struct QueryWork<'a> {
    full: &'a [TargetKey],
    grid: Option<&'a ChunkedGridField<'a>>,
    graph: Option<&'a TacticalGraphField<'a>>,
    queue: &'a mut [u32],
    probes: u32,
    scorer: &'a mut dyn FnMut(EqsScoreContext, TargetKey) -> EqsCandidateVerdict,
}

impl QueryWork<'_> {
    fn evaluate(
        &mut self,
        generator: EqsGenerator,
        ctx: EqsScoreContext,
        budget: u32,
        cursor: usize,
        resume: Option<CellKey>,
        top: &mut EqsTopK<'_>,
    ) -> Result<(u32, Option<TargetKey>), SpatialError> {
        let mut score = |targets: &mut dyn Iterator<Item = TargetKey>| {
            top.score_iter(ctx, targets, budget, &mut self.probes, self.scorer)
        };
        Ok(match generator {
            EqsGenerator::FullSource => score(&mut self.full.iter().copied().skip(cursor)),
            EqsGenerator::GridRadius { .. } | EqsGenerator::GridCylinder { .. } => {
                let grid = self.grid.ok_or(SpatialError::InvalidField)?;
                let (region, open) = generator.region().expect("grid generator");
                let mut cells = grid.region_cells_from(region, open, resume)?;
                // Only legacy v1 checkpoints lack a continuation after scoring.
                if matches!(generator, EqsGenerator::GridRadius { .. })
                    && resume.is_none()
                    && cursor != 0
                {
                    cells.nth(cursor - 1);
                }
                score(&mut cells.map(TargetKey::Cell))
            }
            EqsGenerator::GraphHops {
                root_node,
                max_hops,
            } => {
                let graph = self.graph.ok_or(SpatialError::InvalidField)?;
                if root_node as usize >= graph.node_count() {
                    return Err(SpatialError::InvalidField);
                }
                let limit = cursor.saturating_add(budget as usize).saturating_add(1);
                let n = bfs(graph, root_node, max_hops, self.queue, limit)?;
                score(
                    &mut self.queue[..n]
                        .iter()
                        .skip(cursor)
                        .map(|&i| graph.node_key(i as usize).expect("validated graph node")),
                )
            }
        })
    }

    fn validate(
        &mut self,
        slot: &EqsQuerySlot,
        revision: FieldRevision,
    ) -> Result<(), SpatialError> {
        let generator = slot.generator;
        match generator {
            EqsGenerator::FullSource => {}
            EqsGenerator::GridRadius { center, .. } | EqsGenerator::GridCylinder { center, .. } => {
                let grid = self.grid.ok_or(SpatialError::InvalidField)?;
                let (region, open) = generator.region().expect("grid generator");
                let restarting = slot.source_revision != revision;
                // Pass 1 marks out-of-window centers stale even with no scoring budget.
                if grid.cell_to_local(center).is_none() {
                    return Ok(());
                }
                if !restarting && slot.cursor >= grid.config().total_cells_per_layer()? {
                    return Err(SpatialError::InvalidField);
                }
                let resume = if restarting { None } else { slot.next_cell };
                // Reconstruct the prefix once on bind. Subsequent slices seek directly.
                if slot.needs_grid_bind
                    && let Some(cell) = resume
                    && grid.region_cells(region, open)?.nth(slot.cursor) != Some(cell)
                {
                    return Err(SpatialError::InvalidField);
                }
                let _ = grid.region_cells_from(region, open, resume)?;
            }
            EqsGenerator::GraphHops {
                root_node,
                max_hops,
            } => {
                let graph = self.graph.ok_or(SpatialError::InvalidField)?;
                if root_node as usize >= graph.node_count() {
                    return Err(SpatialError::InvalidField);
                }
                if self.queue.len() < graph.node_count() {
                    bfs(graph, root_node, max_hops, self.queue, usize::MAX)?;
                }
            }
        }
        Ok(())
    }
}

// Reconstruct the deterministic prefix from the immutable revision. The logical
// cursor alone suffices to resume a query, even after restoring on another host.
fn bfs(
    graph: &TacticalGraphField<'_>,
    root: u32,
    hops: u16,
    queue: &mut [u32],
    limit: usize,
) -> Result<usize, SpatialError> {
    if !graph.is_node_open(root as usize) {
        return Ok(0);
    }
    *queue.first_mut().ok_or(SpatialError::CapacityExceeded)? = root;
    if limit <= 1 {
        return Ok(1);
    }
    // A small bitmap accelerates dense local rows. Larger graphs can provide
    // extra words after the queue to keep membership checks constant-time.
    let n = graph.node_count();
    let words = n.div_ceil(32);
    let mut inline = [0u32; 32];
    let (queue, seen) = if words <= inline.len() {
        (queue, &mut inline[..words])
    } else if queue.len() >= n.saturating_add(words) {
        let (queue, bits) = queue.split_at_mut(n);
        bits[..words].fill(0);
        (queue, &mut bits[..words])
    } else {
        (queue, &mut inline[..0])
    };
    if !seen.is_empty() {
        seen[root as usize / 32] |= 1 << (root % 32);
    }
    let mut head = 0;
    let mut len = 1;
    for _ in 0..hops {
        let end = len;
        if head == end {
            break;
        }
        while head < end {
            let (neighbors, weights) = graph
                .neighbors(queue[head] as usize)
                .expect("prevalidated graph node");
            head += 1;
            for (&v, &weight) in neighbors.iter().zip(weights) {
                if weight == krisix::score::NormalizedScore::ZERO || !graph.is_node_open(v as usize)
                {
                    continue;
                }
                if seen.is_empty() {
                    if queue[..len].contains(&v) {
                        continue;
                    }
                } else {
                    let word = &mut seen[v as usize / 32];
                    let bit = 1 << (v % 32);
                    if *word & bit != 0 {
                        continue;
                    }
                    *word |= bit;
                }
                *queue.get_mut(len).ok_or(SpatialError::CapacityExceeded)? = v;
                len += 1;
                if len >= limit {
                    return Ok(len);
                }
            }
        }
    }
    Ok(len)
}

#[inline]
fn effective_status(s: &EqsQuerySlot, now: Tick, source_stamp: Option<SourceStamp>) -> EqsStatus {
    if source_stamp.is_some_and(|stamp| stamp.source_id != s.source_id) {
        return EqsStatus::Stale;
    }
    let changed = source_stamp.is_some_and(|stamp| stamp.revision != s.source_revision);
    match s.status {
        EqsStatus::InProgress if s.deadline.is_due(now) || (changed && !s.can_restart()) => {
            EqsStatus::Stale
        }
        EqsStatus::Failed if now.0 <= s.completed_at_tick.0 => EqsStatus::InProgress,
        EqsStatus::Ready => {
            if now.0 > s.deadline.0 || changed {
                EqsStatus::Stale
            } else if now.0 <= s.completed_at_tick.0 {
                EqsStatus::InProgress
            } else {
                EqsStatus::Ready
            }
        }
        other => other,
    }
}

fn eqs_hasher(
    max_queries: usize,
    max_top_k: usize,
    next_id: u64,
    after_id: u64,
) -> CanonicalHasher {
    let mut h = CanonicalHasher::new(b"spatial.eqs.v1");
    h.update(&(max_queries as u64).to_le_bytes());
    h.update(&(max_top_k as u64).to_le_bytes());
    h.update(&next_id.to_le_bytes());
    h.update(&after_id.to_le_bytes());
    h
}

fn hash_slot(s: &EqsQuerySlot, results: &[EqsResult], h: &mut CanonicalHasher) {
    h.update(&s.id.0.to_le_bytes());
    h.update(&s.agent.0.to_le_bytes());
    h.update(&s.query_tag.to_le_bytes());
    match s.generator {
        EqsGenerator::FullSource => h.update(&[0]),
        EqsGenerator::GridRadius {
            center,
            radius,
            open_only,
        } => {
            h.update(&[1]);
            crate::hash_cell_key(center, h);
            h.update(&radius.to_le_bytes());
            h.update(&[u8::from(open_only)]);
        }
        EqsGenerator::GridCylinder {
            center,
            radius,
            floor_min,
            floor_max,
        } => {
            h.update(&[3]);
            crate::hash_cell_key(center, h);
            h.update(&radius.to_le_bytes());
            h.update(&floor_min.to_le_bytes());
            h.update(&floor_max.to_le_bytes());
        }
        EqsGenerator::GraphHops {
            root_node,
            max_hops,
        } => {
            h.update(&[2]);
            h.update(&root_node.to_le_bytes());
            h.update(&max_hops.to_le_bytes());
        }
    }
    h.update(&[s.status as u8]);
    h.update(&s.source_id.0.to_le_bytes());
    h.update(&s.source_revision.0.to_le_bytes());
    h.update(&s.wire_cursor().to_le_bytes());
    if let Some(cell) = s.next_cell {
        crate::hash_cell_key(cell, h);
    }
    h.update(&s.top_k_cap.to_le_bytes());
    h.update(&s.top_k_len.to_le_bytes());
    h.update(&s.restarts_used.to_le_bytes());
    match s.restart_policy {
        EqsRestartPolicy::RestartOnChange { max_restarts } => {
            h.update(&[0]);
            h.update(&max_restarts.to_le_bytes());
        }
        EqsRestartPolicy::FailOnChange => {
            h.update(&[1]);
        }
    }
    h.update(&s.deadline.0.to_le_bytes());
    if matches!(s.status, EqsStatus::Ready | EqsStatus::Failed) {
        h.update(&s.completed_at_tick.0.to_le_bytes());
    }
    if s.status == EqsStatus::Ready {
        h.update(&[u8::from(s.visible)]);
    }

    for r in &results[..usize::from(s.top_k_len)] {
        crate::hash_target_key(r.target, h);
        h.update(&r.score.to_bits().to_le_bytes());
    }
}
