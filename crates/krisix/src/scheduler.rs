//! Mandatory admission accounting, optional cadence, and indexed non-`O(N)` deadline heap.

use crate::{
    error::KrisixError,
    identity::{AgentId, AgentIdx, ChannelId, PhaseSlot},
    tick::Tick,
};

/// Sentinel indicating an entry is not currently present in the deadline heap.
pub(crate) const NOT_IN_HEAP: u32 = u32::MAX;

/// Worst-case simultaneous mandatory capacity reservation (ADR-0004, ADR-0009).
///
/// ```text
/// MandatoryCapacity >= max_feedback
///                    + max_events_and_invalidations
///                    + max_due_deadlines
///                    + max_expiring_leases
///                    + max_extension_mandatory
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MandatoryLimits {
    /// Maximum simultaneous pending feedback records admitted in one tick.
    pub max_feedback: u32,
    /// Maximum simultaneous host events and invalidations admitted in one tick.
    pub max_events_and_invalidations: u32,
    /// Maximum simultaneous due execution deadlines (awake or sleeping) in one tick.
    pub max_due_deadlines: u32,
    /// Maximum simultaneous expiring global quota leases in one tick.
    pub max_expiring_leases: u32,
    /// Maximum simultaneous mandatory extension items (e.g. EQS/HTN timeouts) in one tick.
    pub max_extension_mandatory: u32,
}

impl MandatoryLimits {
    /// Compute the exact checked total mandatory slot reservation required before coalescing.
    pub const fn total_capacity(&self) -> Result<u32, KrisixError> {
        let Some(a) = self
            .max_feedback
            .checked_add(self.max_events_and_invalidations)
        else {
            return Err(KrisixError::CapacityExceeded);
        };
        let Some(b) = a.checked_add(self.max_due_deadlines) else {
            return Err(KrisixError::CapacityExceeded);
        };
        let Some(c) = b.checked_add(self.max_expiring_leases) else {
            return Err(KrisixError::CapacityExceeded);
        };
        match c.checked_add(self.max_extension_mandatory) {
            Some(total) => Ok(total),
            None => Err(KrisixError::CapacityExceeded),
        }
    }
}

/// Check optional cadence eligibility for a positive period `K`.
#[inline(always)]
pub const fn phase_matches(tick: Tick, phase_slot: PhaseSlot, period: u32) -> bool {
    if period <= 1 {
        return true;
    }
    let k = period as u64;
    (tick.0 % k) == ((phase_slot.0 as u64) % k)
}

/// One node stored in the indexed binary min-heap for deadlines or lease expiries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeadlineEntry {
    /// Absolute tick when this entry becomes due (`deadline <= now`).
    pub deadline: Tick,
    /// Stable handle index into the owning slot table (used for O(log N) update/remove).
    pub handle: u32,
    /// Verification generation (execution id or lease id).
    pub generation: u64,
}

impl DeadlineEntry {
    #[inline(always)]
    fn less_than(&self, other: &Self) -> bool {
        (self.deadline.0, self.generation, self.handle)
            < (other.deadline.0, other.generation, other.handle)
    }
}

/// Zero-allocation indexed binary min-heap over caller-owned slices.
///
/// Guarantees:
/// - `O(1)` peek when no deadline is due (never scans sleeping agents).
/// - `O(D log N)` extraction for `D` due entries.
/// - `O(log N)` in-place renewal (`upsert`) with zero stale entry accumulation.
/// - `O(log N)` cancellation (`remove`).
#[derive(Debug, Default)]
pub(crate) struct IndexedDeadlineHeap {
    len: usize,
}

impl IndexedDeadlineHeap {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self { len: 0 }
    }

    pub(crate) fn clear(&mut self, pos: &mut [u32]) {
        self.len = 0;
        pos.fill(NOT_IN_HEAP);
    }

    /// Return the minimum entry if due at `now`.
    #[inline]
    pub(crate) fn peek_due(&self, nodes: &[DeadlineEntry], now: Tick) -> Option<DeadlineEntry> {
        if self.len == 0 {
            return None;
        }
        let top = nodes[0];
        if top.deadline.is_due(now) {
            Some(top)
        } else {
            None
        }
    }

    /// Insert a new handle or update an existing handle's deadline in place (`O(log N)`).
    pub(crate) fn upsert(
        &mut self,
        nodes: &mut [DeadlineEntry],
        pos: &mut [u32],
        entry: DeadlineEntry,
    ) -> Result<(), KrisixError> {
        let handle_idx = entry.handle as usize;
        if handle_idx >= pos.len() {
            return Err(KrisixError::CapacityExceeded);
        }
        let existing = pos[handle_idx];
        if existing != NOT_IN_HEAP {
            let idx = existing as usize;
            let old = nodes[idx];
            nodes[idx] = entry;
            if entry.less_than(&old) {
                self.sift_up(nodes, pos, idx);
            } else {
                self.sift_down(nodes, pos, idx);
            }
            return Ok(());
        }
        if self.len >= nodes.len() {
            return Err(KrisixError::CapacityExceeded);
        }
        let idx = self.len;
        self.len += 1;
        nodes[idx] = entry;
        pos[handle_idx] = idx as u32;
        self.sift_up(nodes, pos, idx);
        Ok(())
    }

    /// Remove `handle` if present (`O(log N)`).
    pub(crate) fn remove(&mut self, nodes: &mut [DeadlineEntry], pos: &mut [u32], handle: u32) {
        let handle_idx = handle as usize;
        if handle_idx >= pos.len() {
            return;
        }
        let existing = pos[handle_idx];
        if existing == NOT_IN_HEAP {
            return;
        }
        let idx = existing as usize;
        pos[handle_idx] = NOT_IN_HEAP;
        self.len -= 1;
        if idx == self.len {
            return;
        }
        let moved = nodes[self.len];
        nodes[idx] = moved;
        pos[moved.handle as usize] = idx as u32;
        self.sift_up(nodes, pos, idx);
        let cur_pos = pos[moved.handle as usize] as usize;
        self.sift_down(nodes, pos, cur_pos);
    }

    /// Inspect all due entries without mutating the heap by collecting into `out` in non-`O(N)`
    /// time (visits only subtrees rooted at due nodes, so `O(D)` nodes visited for `D` due entries).
    pub(crate) fn collect_due_readonly(
        &self,
        nodes: &[DeadlineEntry],
        now: Tick,
        out: &mut [DeadlineEntry],
        stack: &mut [usize],
    ) -> Result<usize, KrisixError> {
        if self.len == 0 || !nodes[0].deadline.is_due(now) {
            return Ok(0);
        }
        if stack.is_empty() {
            return Err(KrisixError::MandatoryOverload);
        }
        let mut count = 0usize;
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            let entry = nodes[idx];
            if !entry.deadline.is_due(now) {
                continue;
            }
            if count >= out.len() {
                return Err(KrisixError::MandatoryOverload);
            }
            out[count] = entry;
            count += 1;

            let left = idx * 2 + 1;
            let right = left + 1;
            if right < self.len && nodes[right].deadline.is_due(now) {
                if sp >= stack.len() {
                    return Err(KrisixError::MandatoryOverload);
                }
                stack[sp] = right;
                sp += 1;
            }
            if left < self.len && nodes[left].deadline.is_due(now) {
                if sp >= stack.len() {
                    return Err(KrisixError::MandatoryOverload);
                }
                stack[sp] = left;
                sp += 1;
            }
        }
        Ok(count)
    }

    fn sift_up(&self, nodes: &mut [DeadlineEntry], pos: &mut [u32], mut idx: usize) {
        let item = nodes[idx];
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if !item.less_than(&nodes[parent]) {
                break;
            }
            let p = nodes[parent];
            nodes[idx] = p;
            pos[p.handle as usize] = idx as u32;
            idx = parent;
        }
        nodes[idx] = item;
        pos[item.handle as usize] = idx as u32;
    }

    fn sift_down(&self, nodes: &mut [DeadlineEntry], pos: &mut [u32], mut idx: usize) {
        let item = nodes[idx];
        loop {
            let left = idx * 2 + 1;
            if left >= self.len {
                break;
            }
            let right = left + 1;
            let smallest = if right < self.len && nodes[right].less_than(&nodes[left]) {
                right
            } else {
                left
            };
            if !nodes[smallest].less_than(&item) {
                break;
            }
            let child = nodes[smallest];
            nodes[idx] = child;
            pos[child.handle as usize] = idx as u32;
            idx = smallest;
        }
        nodes[idx] = item;
        pos[item.handle as usize] = idx as u32;
    }
}

/// Mandatory host event targeted at one agent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AgentEvent {
    /// Target agent.
    pub agent: AgentId,
    /// Application event code matching `TransitionTrigger::OnEvent`.
    pub event_code: u32,
}

/// Mandatory host invalidation targeted at one agent (either one channel or all channels).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AgentInvalidation {
    /// Target agent.
    pub agent: AgentId,
    /// Specific channel to cancel, or `None` to invalidate all channels on the agent.
    pub channel: Option<ChannelId>,
}

/// Mandatory extension obligation (e.g., EQS query timeout or HTN executing-condition failure).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExtensionMandatoryItem {
    /// Agent woken by this mandatory extension event.
    pub agent: AgentId,
    /// Opaque extension tag preserved for tracing and deterministic ordering.
    pub tag: u32,
}

/// Planned evaluation item assigned to a worker batch in Stage 2 (`run_batch`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WorkItem {
    /// Stable agent identity (work list is sorted by `AgentId ASC`).
    pub agent_id: AgentId,
    /// Batch-local dense index valid only for this planned tick.
    pub agent_idx: AgentIdx,
    /// Whether this item was admitted via mandatory work (woke agent / handled invalidation).
    pub is_mandatory: bool,
    /// Whether this item consumed one unit of the optional tick budget.
    pub is_optional: bool,
}
