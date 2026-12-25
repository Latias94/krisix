//! Bounded, deterministic, time-sliced Environment Query Pool (`EqsPool`) (ADR-0009).

use core::cmp::Ordering;

use krisix::{
    identity::{AgentId, TargetKey},
    scheduler::ExtensionMandatoryItem,
    score::UtilityValue,
    snapshot::CanonicalHasher,
    tick::{Tick, TickDelta},
};

use crate::{CandidateSource, EqsQueryId, EqsStatus, FieldRevision, SpatialError, buf::MutBuf};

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

/// Submission parameters for starting a new sliced query in [EqsPool].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EqsRequest {
    /// Requesting agent (woken via mandatory timeout on expiry).
    pub agent: AgentId,
    /// Maximum finalists retained (`1..=pool.max_top_k`).
    pub top_k: u16,
    /// Policy on source revision change.
    pub restart_policy: EqsRestartPolicy,
    /// Relative timeout from submission tick (`>= 1`).
    pub timeout: TickDelta,
}

/// Internal authoritative state of one query slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EqsSlotState {
    /// Whether this slot is occupied.
    pub active: bool,
    /// Replay-stable handle.
    pub id: EqsQueryId,
    /// Requesting agent.
    pub agent: AgentId,
    /// Current lifecycle status.
    pub status: EqsStatus,
    /// Field revision bound at start or latest restart.
    pub source_revision: FieldRevision,
    /// Next unprocessed candidate index.
    pub cursor: usize,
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
    /// Tick on which a `Ready` query completed (visible iff `now > completed_at_tick`, strict F+1).
    pub completed_at_tick: Tick,
}

impl Default for EqsSlotState {
    fn default() -> Self {
        Self {
            active: false,
            id: EqsQueryId(0),
            agent: AgentId(0),
            status: EqsStatus::Failed,
            source_revision: FieldRevision(0),
            cursor: 0,
            top_k_cap: 0,
            top_k_len: 0,
            restarts_used: 0,
            restart_policy: EqsRestartPolicy::FailOnChange,
            deadline: Tick(0),
            completed_at_tick: Tick(u64::MAX),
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
    pub slots: &'s mut [EqsSlotState],
    /// Ranked Top-K finalist storage (`requirements.results`).
    pub results: &'s mut [EqsResult],
    /// Canonical `EqsQueryId ASC` active slot index table (`requirements.slots`).
    pub active_order: &'s mut [u32],
}

/// Caller-supplied mutable slices for `#![no_std]` [EqsSnapshot::from_buffers].
#[derive(Debug)]
pub struct EqsSnapshotBuffers<'s> {
    /// Query slot storage (`requirements.slots`).
    pub slots: &'s mut [EqsSlotState],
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
    pub(crate) capture_gen: u64,
    pub(crate) max_queries: usize,
    pub(crate) max_top_k: usize,
    pub(crate) next_query_id: u64,
    pub(crate) canonical_digest: [u8; 32],
    pub(crate) slots: MutBuf<'s, EqsSlotState>,
    pub(crate) results: MutBuf<'s, EqsResult>,
}

impl<'s> EqsSnapshot<'s> {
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
        slots.fill(EqsSlotState::default());
        let results = &mut buffers.results[..req.results];
        results.fill(EqsResult::default());
        Ok(Self {
            valid: false,
            capture_gen: 0,
            max_queries,
            max_top_k,
            next_query_id: 1,
            canonical_digest: [0; 32],
            slots: MutBuf::borrowed(slots),
            results: MutBuf::borrowed(results),
        })
    }

    /// Whether this snapshot holds valid captured state.
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Captured canonical BLAKE3 digest.
    pub const fn canonical_digest(&self) -> [u8; 32] {
        self.canonical_digest
    }
}

#[cfg(feature = "alloc")]
impl EqsSnapshot<'static> {
    /// Allocate a fixed-capacity owned [EqsSnapshot].
    pub fn new_owned(max_queries: usize, max_top_k: usize) -> Result<Self, SpatialError> {
        let req = EqsRequirements::compute(max_queries, max_top_k)?;
        Ok(Self {
            valid: false,
            capture_gen: 0,
            max_queries,
            max_top_k,
            next_query_id: 1,
            canonical_digest: [0; 32],
            slots: MutBuf::owned_filled(req.slots, EqsSlotState::default()),
            results: MutBuf::owned_filled(req.results, EqsResult::default()),
        })
    }
}

/// Validated restore token for [EqsPool] (ADR-0007).
#[derive(Debug)]
pub struct PreparedEqsRestore {
    pub(crate) capture_gen: u64,
    pub(crate) max_queries: usize,
    pub(crate) max_top_k: usize,
}

/// Bounded fixed-capacity pool of deterministic time-sliced environment queries.
#[derive(Debug)]
pub struct EqsPool<'s> {
    max_queries: usize,
    max_top_k: usize,
    next_query_id: u64,
    slots: MutBuf<'s, EqsSlotState>,
    results: MutBuf<'s, EqsResult>,
    /// Active slot indices maintained strictly sorted by `slots[idx].id ASC` (`O(active)` scans).
    active_order: MutBuf<'s, u32>,
    active_len: usize,
}

#[cfg(feature = "alloc")]
impl EqsPool<'static> {
    /// Preallocate a fixed-capacity [EqsPool] using `alloc`.
    pub fn new_owned(max_queries: usize, max_top_k: usize) -> Result<Self, SpatialError> {
        let req = EqsRequirements::compute(max_queries, max_top_k)?;
        Ok(Self {
            max_queries,
            max_top_k,
            next_query_id: 1,
            slots: MutBuf::owned_filled(req.slots, EqsSlotState::default()),
            results: MutBuf::owned_filled(req.results, EqsResult::default()),
            active_order: MutBuf::owned_filled(req.slots, 0u32),
            active_len: 0,
        })
    }

    /// Allocate a matching reusable [EqsSnapshot].
    pub fn alloc_snapshot(&self) -> EqsSnapshot<'static> {
        EqsSnapshot {
            valid: false,
            capture_gen: 0,
            max_queries: self.max_queries,
            max_top_k: self.max_top_k,
            next_query_id: 1,
            canonical_digest: [0; 32],
            slots: MutBuf::owned_filled(self.max_queries, EqsSlotState::default()),
            results: MutBuf::owned_filled(self.results.len(), EqsResult::default()),
        }
    }
}

impl<'s> EqsPool<'s> {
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
        slots.fill(EqsSlotState::default());
        let results = &mut buffers.results[..req.results];
        results.fill(EqsResult::default());
        let active_order = &mut buffers.active_order[..req.slots];
        active_order.fill(0u32);
        Ok(Self {
            max_queries,
            max_top_k,
            next_query_id: 1,
            slots: MutBuf::borrowed(slots),
            results: MutBuf::borrowed(results),
            active_order: MutBuf::borrowed(active_order),
            active_len: 0,
        })
    }

    /// Submit a new sliced environment query bound to `source_revision` at `now`.
    pub fn submit(
        &mut self,
        request: EqsRequest,
        source_revision: FieldRevision,
        now: Tick,
    ) -> Result<EqsQueryId, SpatialError> {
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

        self.slots[slot_idx] = EqsSlotState {
            active: true,
            id,
            agent: request.agent,
            status: EqsStatus::InProgress,
            source_revision,
            cursor: 0,
            top_k_cap: request.top_k,
            top_k_len: 0,
            restarts_used: 0,
            restart_policy: request.restart_policy,
            deadline,
            completed_at_tick: Tick(u64::MAX),
        };
        // `id` is strictly greater than all existing active IDs -> O(1) append preserves ASC order!
        self.active_order[self.active_len] = slot_idx as u32;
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
        self.active_len -= 1;
        true
    }

    /// Inspect current status of `id` at `now` (respecting strict F+1 visibility and deadline expiry).
    pub fn status_at(&self, id: EqsQueryId, now: Tick) -> Option<EqsStatus> {
        let slot_idx = self.find_active_slot(id)?;
        let s = self.slots[slot_idx];
        Some(effective_status(&s, now, None))
    }

    /// Inspect current status of `id` at `now` against the live `current_revision` of its source.
    pub fn status_at_revision(
        &self,
        id: EqsQueryId,
        now: Tick,
        current_revision: FieldRevision,
    ) -> Option<EqsStatus> {
        let slot_idx = self.find_active_slot(id)?;
        let s = self.slots[slot_idx];
        Some(effective_status(&s, now, Some(current_revision)))
    }

    /// Read full query metadata for diagnostics or tests (`O(log active)`).
    pub fn query_state(&self, id: EqsQueryId) -> Option<EqsSlotState> {
        let slot_idx = self.find_active_slot(id)?;
        Some(self.slots[slot_idx])
    }

    /// Borrow ranked Top-K finalists ONLY if the query is `Ready`, strictly past F+1
    /// (`now > completed_at_tick`), and not past its deadline (`now <= deadline`).
    pub fn ready_results(&self, id: EqsQueryId, now: Tick) -> Option<&[EqsResult]> {
        let slot_idx = self.find_active_slot(id)?;
        let s = self.slots[slot_idx];
        if effective_status(&s, now, None) != EqsStatus::Ready {
            return None;
        }
        let base = slot_idx * self.max_top_k;
        Some(&self.results[base..base + usize::from(s.top_k_len)])
    }

    /// Borrow ranked Top-K finalists ONLY if `Ready`, visible, unexpired, AND matching `current_revision`.
    pub fn ready_results_for_revision(
        &self,
        id: EqsQueryId,
        now: Tick,
        current_revision: FieldRevision,
    ) -> Option<&[EqsResult]> {
        let slot_idx = self.find_active_slot(id)?;
        let s = self.slots[slot_idx];
        if effective_status(&s, now, Some(current_revision)) != EqsStatus::Ready {
            return None;
        }
        let base = slot_idx * self.max_top_k;
        Some(&self.results[base..base + usize::from(s.top_k_len)])
    }

    /// Revalidate Top-K finalists of a visible, unexpired `Ready` query against live eligibility
    /// rules before commit (ADR-0009). A `Stale` or unready query returns `None`.
    pub fn revalidate_best(
        &self,
        id: EqsQueryId,
        now: Tick,
        current_revision: FieldRevision,
        mut is_still_valid: impl FnMut(TargetKey) -> bool,
    ) -> Option<EqsResult> {
        let results = self.ready_results_for_revision(id, now, current_revision)?;
        results.iter().copied().find(|r| is_still_valid(r.target))
    }

    /// Step active queries in canonical `EqsQueryId ASC` order under a fair deterministic budget.
    ///
    /// 1. Mandatory deadline checks run FIRST even when `candidate_budget == 0`, pushing one
    ///    `ExtensionMandatoryItem` into `mandatory_wakes` per expired `InProgress` query (failing
    ///    closed with zero state mutation if `mandatory_wakes` is too small).
    /// 2. Unconsumed `Ready` queries past deadline or on a superseded revision transition to `Stale`.
    /// 3. Revision changes on `InProgress` queries apply `RestartOnChange` (preserving original
    ///    deadline) or transition to `Stale`.
    /// 4. Optional `candidate_budget` is distributed fairly across eligible `InProgress` queries
    ///    (eliminating head-of-line starvation) in canonical `EqsQueryId ASC` order.
    /// 5. Completed queries become `Ready` with strict `F+1` visibility (`now > completed_at_tick`).
    ///
    /// Returns `(candidates_scored, mandatory_wakes_written)`.
    pub fn step_queries(
        &mut self,
        now: Tick,
        mut candidate_budget: u32,
        source: &dyn CandidateSource,
        mut score_candidate: impl FnMut(AgentId, TargetKey) -> Option<UtilityValue>,
        mandatory_wakes: &mut [ExtensionMandatoryItem],
    ) -> Result<(u32, usize), SpatialError> {
        let (source_rev, candidates) = source.candidates();

        // Fail closed before mutating any slot if mandatory deadline wakes exceed output capacity.
        let mut expired_count = 0usize;
        for oi in 0..self.active_len {
            let s = &self.slots[self.active_order[oi] as usize];
            if s.status == EqsStatus::InProgress && s.deadline.is_due(now) {
                expired_count += 1;
            }
        }
        if expired_count > mandatory_wakes.len() {
            return Err(SpatialError::CapacityExceeded);
        }

        let mut wakes_written = 0usize;
        let mut eligible_count = 0u32;

        // Pass 1: Mandatory deadline expiry, stale-Ready cleanup, and revision-change handling.
        for oi in 0..self.active_len {
            let slot_idx = self.active_order[oi] as usize;
            let s = &mut self.slots[slot_idx];
            match s.status {
                EqsStatus::Ready => {
                    if now.0 > s.deadline.0 || source_rev != s.source_revision {
                        s.status = EqsStatus::Stale;
                        s.top_k_len = 0;
                        s.completed_at_tick = Tick(u64::MAX);
                    }
                }
                EqsStatus::InProgress => {
                    if s.deadline.is_due(now) {
                        s.status = EqsStatus::Stale;
                        s.top_k_len = 0;
                        mandatory_wakes[wakes_written] = ExtensionMandatoryItem {
                            agent: s.agent,
                            tag: (s.id.0 & 0xFFFF_FFFF) as u32,
                        };
                        wakes_written += 1;
                        continue;
                    }
                    if source_rev != s.source_revision {
                        match s.restart_policy {
                            EqsRestartPolicy::FailOnChange => {
                                s.status = EqsStatus::Stale;
                                s.top_k_len = 0;
                                continue;
                            }
                            EqsRestartPolicy::RestartOnChange { max_restarts } => {
                                if s.restarts_used >= max_restarts {
                                    s.status = EqsStatus::Stale;
                                    s.top_k_len = 0;
                                    continue;
                                }
                                s.restarts_used += 1;
                                s.source_revision = source_rev;
                                s.cursor = 0;
                                s.top_k_len = 0;
                                // Original `s.deadline` is strictly preserved.
                            }
                        }
                    }
                    eligible_count += 1;
                }
                EqsStatus::Stale | EqsStatus::Failed => {}
            }
        }

        // Pass 2: Fair deterministic budget slicing across eligible `InProgress` queries (no HOL starvation).
        let mut total_scored = 0u32;
        if candidate_budget > 0 && eligible_count > 0 {
            let fair_share = (candidate_budget / eligible_count).max(1);
            // Round 1: give every eligible query up to `fair_share` candidates in `EqsQueryId ASC`.
            for oi in 0..self.active_len {
                if candidate_budget == 0 {
                    break;
                }
                let slot_idx = self.active_order[oi] as usize;
                if self.slots[slot_idx].status != EqsStatus::InProgress {
                    continue;
                }
                let grant = candidate_budget.min(fair_share);
                let used =
                    self.advance_slot(slot_idx, now, grant, candidates, &mut score_candidate);
                candidate_budget -= used;
                total_scored += used;
            }
            // Round 2: distribute any leftover budget (from queries that finished early) in `EqsQueryId ASC`.
            if candidate_budget > 0 {
                for oi in 0..self.active_len {
                    if candidate_budget == 0 {
                        break;
                    }
                    let slot_idx = self.active_order[oi] as usize;
                    if self.slots[slot_idx].status != EqsStatus::InProgress {
                        continue;
                    }
                    let used = self.advance_slot(
                        slot_idx,
                        now,
                        candidate_budget,
                        candidates,
                        &mut score_candidate,
                    );
                    candidate_budget -= used;
                    total_scored += used;
                }
            }
        }

        Ok((total_scored, wakes_written))
    }

    /// Number of currently occupied query slots.
    pub const fn active_count(&self) -> usize {
        self.active_len
    }

    /// Maximum concurrent queries supported by this pool.
    pub const fn capacity(&self) -> usize {
        self.max_queries
    }

    /// Convenience standalone restore (`prepare_restore` + `publish_restore`).
    pub fn restore(&mut self, slot: &EqsSnapshot<'_>) -> Result<(), SpatialError> {
        let prepared = self.prepare_restore(slot)?;
        self.publish_restore(slot, prepared);
        Ok(())
    }

    /// Capture authoritative pool state into `slot` in canonical `EqsQueryId ASC` order.
    pub fn capture(&self, slot: &mut EqsSnapshot<'_>) -> Result<(), SpatialError> {
        if slot.slots.len() != self.max_queries || slot.results.len() != self.results.len() {
            return Err(SpatialError::CapacityExceeded);
        }
        slot.slots.fill(EqsSlotState::default());
        slot.results.fill(EqsResult::default());
        for oi in 0..self.active_len {
            let src_idx = self.active_order[oi] as usize;
            let mut s = self.slots[src_idx];
            if s.status != EqsStatus::Ready {
                s.completed_at_tick = Tick(u64::MAX);
            }
            slot.slots[oi] = s;
            let klen = usize::from(s.top_k_len);
            let src_base = src_idx * self.max_top_k;
            let dst_base = oi * self.max_top_k;
            slot.results[dst_base..dst_base + klen]
                .copy_from_slice(&self.results[src_base..src_base + klen]);
        }
        slot.capture_gen = slot.capture_gen.wrapping_add(1).max(1);
        slot.max_queries = self.max_queries;
        slot.max_top_k = self.max_top_k;
        slot.next_query_id = self.next_query_id;
        slot.canonical_digest = self.canonical_digest();
        slot.valid = true;
        Ok(())
    }

    /// Validate phase of joint atomic restore (checks per-slot invariants, Top-K ordering,
    /// ID uniqueness, and canonical BLAKE3 digest integrity).
    pub fn prepare_restore(
        &self,
        slot: &EqsSnapshot<'_>,
    ) -> Result<PreparedEqsRestore, SpatialError> {
        if !slot.valid
            || slot.max_queries != self.max_queries
            || slot.max_top_k != self.max_top_k
            || slot.slots.len() < self.max_queries
            || slot.results.len() < self.results.len()
            || slot.next_query_id == 0
        {
            return Err(SpatialError::InvalidField);
        }

        let mut active_count = 0usize;
        let mut is_compacted_sorted = true;
        let mut seen_inactive = false;
        let mut last_id = 0u64;

        for i in 0..self.max_queries {
            let s = &slot.slots[i];
            if !s.active {
                seen_inactive = true;
                continue;
            }
            if seen_inactive || s.id.0 <= last_id {
                is_compacted_sorted = false;
            }
            last_id = s.id.0;
            active_count += 1;

            if s.id.0 == 0
                || s.id.0 >= slot.next_query_id
                || s.top_k_cap == 0
                || usize::from(s.top_k_cap) > self.max_top_k
                || s.top_k_len > s.top_k_cap
            {
                return Err(SpatialError::InvalidField);
            }
            match s.status {
                EqsStatus::Ready => {
                    if s.top_k_len == 0 {
                        return Err(SpatialError::InvalidField);
                    }
                }
                EqsStatus::InProgress => {
                    if s.completed_at_tick != Tick(u64::MAX) {
                        return Err(SpatialError::InvalidField);
                    }
                }
                EqsStatus::Stale | EqsStatus::Failed => {
                    if s.top_k_len != 0 || s.completed_at_tick != Tick(u64::MAX) {
                        return Err(SpatialError::InvalidField);
                    }
                }
            }
            match s.restart_policy {
                EqsRestartPolicy::RestartOnChange { max_restarts } => {
                    if s.restarts_used > max_restarts {
                        return Err(SpatialError::InvalidField);
                    }
                }
                EqsRestartPolicy::FailOnChange => {
                    if s.restarts_used != 0 {
                        return Err(SpatialError::InvalidField);
                    }
                }
            }
            let base = i * self.max_top_k;
            let klen = usize::from(s.top_k_len);
            for k in 0..klen {
                let r = slot.results[base + k];
                if r.score == UtilityValue::ZERO {
                    return Err(SpatialError::InvalidField);
                }
                if k > 0 && slot.results[base + k - 1].cmp_best_first(&r) != Ordering::Less {
                    return Err(SpatialError::InvalidField);
                }
                for prev in 0..k {
                    if slot.results[base + prev].target == r.target {
                        return Err(SpatialError::InvalidField);
                    }
                }
            }
            if !is_compacted_sorted {
                for j in (i + 1)..self.max_queries {
                    if slot.slots[j].active && slot.slots[j].id == s.id {
                        return Err(SpatialError::InvalidField);
                    }
                }
            }
        }

        // Recompute canonical BLAKE3 digest in `EqsQueryId ASC` order with zero allocation!
        let mut h = CanonicalHasher::new(b"spatial.eqs.v1");
        h.update(&slot.next_query_id.to_le_bytes());
        let hash_slot = |idx: usize, h: &mut CanonicalHasher| {
            let s = &slot.slots[idx];
            h.update(&s.id.0.to_le_bytes());
            h.update(&s.agent.0.to_le_bytes());
            h.update(&[s.status as u8]);
            h.update(&s.source_revision.0.to_le_bytes());
            h.update(&(s.cursor as u64).to_le_bytes());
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
            if s.status == EqsStatus::Ready {
                h.update(&s.completed_at_tick.0.to_le_bytes());
            }
            let base = idx * self.max_top_k;
            for r in &slot.results[base..base + usize::from(s.top_k_len)] {
                hash_target_key(r.target, h);
                h.update(&r.score.to_bits().to_le_bytes());
            }
        };
        if is_compacted_sorted {
            for idx in 0..active_count {
                hash_slot(idx, &mut h);
            }
        } else {
            let mut min_prev = 0u64;
            for _ in 0..active_count {
                let mut best: Option<(u64, usize)> = None;
                for idx in 0..self.max_queries {
                    let s = &slot.slots[idx];
                    if s.active && s.id.0 > min_prev && best.is_none_or(|(bid, _)| s.id.0 < bid) {
                        best = Some((s.id.0, idx));
                    }
                }
                let (id, idx) = best.ok_or(SpatialError::InvalidField)?;
                min_prev = id;
                hash_slot(idx, &mut h);
            }
        }
        if h.finalize() != slot.canonical_digest {
            return Err(SpatialError::InvalidField);
        }

        Ok(PreparedEqsRestore {
            capture_gen: slot.capture_gen,
            max_queries: slot.max_queries,
            max_top_k: slot.max_top_k,
        })
    }

    /// Infallible publish phase of joint atomic restore.
    pub fn publish_restore(&mut self, slot: &EqsSnapshot<'_>, prepared: PreparedEqsRestore) {
        assert!(slot.valid, "invalid EqsSnapshot");
        assert_eq!(
            prepared.capture_gen, slot.capture_gen,
            "EqsSnapshot mutated after prepare_restore"
        );
        assert_eq!(prepared.max_queries, self.max_queries);
        assert_eq!(prepared.max_top_k, self.max_top_k);

        self.next_query_id = slot.next_query_id;
        self.slots.copy_from_slice(&slot.slots[..self.max_queries]);
        let results_len = self.results.len();
        self.results.copy_from_slice(&slot.results[..results_len]);
        self.rebuild_active_order();
    }

    /// Canonical BLAKE3 digest over all active queries in `EqsQueryId ASC` order (`O(active)`).
    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"spatial.eqs.v1");
        h.update(&self.next_query_id.to_le_bytes());
        for oi in 0..self.active_len {
            let idx = self.active_order[oi] as usize;
            let s = &self.slots[idx];
            h.update(&s.id.0.to_le_bytes());
            h.update(&s.agent.0.to_le_bytes());
            h.update(&[s.status as u8]);
            h.update(&s.source_revision.0.to_le_bytes());
            h.update(&(s.cursor as u64).to_le_bytes());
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
            if s.status == EqsStatus::Ready {
                h.update(&s.completed_at_tick.0.to_le_bytes());
            }
            let base = idx * self.max_top_k;
            for r in &self.results[base..base + usize::from(s.top_k_len)] {
                hash_target_key(r.target, &mut h);
                h.update(&r.score.to_bits().to_le_bytes());
            }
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
        mut budget: u32,
        candidates: &[TargetKey],
        score_candidate: &mut impl FnMut(AgentId, TargetKey) -> Option<UtilityValue>,
    ) -> u32 {
        let s = &mut self.slots[slot_idx];
        let base = slot_idx * self.max_top_k;
        let cap = usize::from(s.top_k_cap);
        let agent = s.agent;
        let mut scored = 0u32;

        while s.cursor < candidates.len() && budget > 0 {
            let target = candidates[s.cursor];
            s.cursor += 1;
            budget -= 1;
            scored += 1;

            if let Some(score) = score_candidate(agent, target) {
                if score == UtilityValue::ZERO {
                    continue;
                }
                let item = EqsResult { target, score };
                let cur_len = usize::from(s.top_k_len);
                let slice = &mut self.results[base..base + cap];

                // Deduplicate by `TargetKey` so a duplicate candidate cannot occupy two Top-K slots.
                if let Some(dup_idx) = slice[..cur_len].iter().position(|r| r.target == target) {
                    if item.score > slice[dup_idx].score {
                        slice[dup_idx].score = item.score;
                        slice[..cur_len].sort_unstable_by(|a, b| a.cmp_best_first(b));
                    }
                    continue;
                }

                let pos = slice[..cur_len]
                    .binary_search_by(|probe| probe.cmp_best_first(&item))
                    .unwrap_or_else(|p| p);
                if pos < cap {
                    let new_len = (cur_len + 1).min(cap);
                    if pos + 1 < new_len {
                        slice.copy_within(pos..new_len - 1, pos + 1);
                    }
                    slice[pos] = item;
                    s.top_k_len = new_len as u16;
                }
            }
        }

        if s.cursor >= candidates.len() {
            if s.top_k_len == 0 {
                s.status = EqsStatus::Failed;
            } else {
                s.status = EqsStatus::Ready;
                s.completed_at_tick = now;
            }
        }
        scored
    }
}

#[inline]
fn effective_status(
    s: &EqsSlotState,
    now: Tick,
    current_revision: Option<FieldRevision>,
) -> EqsStatus {
    match s.status {
        EqsStatus::Ready => {
            if now.0 > s.deadline.0 || current_revision.is_some_and(|rev| rev != s.source_revision)
            {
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

fn hash_target_key(tk: TargetKey, h: &mut CanonicalHasher) {
    match tk {
        TargetKey::None => h.update(&[0]),
        TargetKey::Entity(id) => {
            h.update(&[1]);
            h.update(&id.to_le_bytes());
        }
        TargetKey::Cell(c) => {
            h.update(&[2]);
            h.update(&c.chunk_x.to_le_bytes());
            h.update(&c.chunk_y.to_le_bytes());
            h.update(&c.floor.to_le_bytes());
            h.update(&c.local_x.to_le_bytes());
            h.update(&c.local_y.to_le_bytes());
        }
        TargetKey::Slot(s) => {
            h.update(&[3]);
            h.update(&s.0.to_le_bytes());
        }
    }
}
