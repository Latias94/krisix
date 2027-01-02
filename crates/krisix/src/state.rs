//! Single active `StateScope`, generation-stamped slots, channel state, and stable ID indexing.

use core::cmp::Ordering;

use crate::{
    brain::{
        CompareOp, CompiledBrain, CompletionMatch, SlotKey, SlotValue, SlotWrite, SlotWriteOp,
        TransitionDef, TransitionTrigger,
    },
    error::KrisixError,
    identity::{
        ActionId, ActivationId, AgentId, AgentIdx, ChannelId, ExecutionId, GroupId, PhaseSlot,
        ScopeId, TargetKey,
    },
    intent::{FeedbackKey, IntentSlot, ResourceMask, TaskStatus},
    tick::Tick,
    world::WorldView,
};

/// Use schema defaults when the agent has no registered group row.
pub(crate) const NO_GROUP_ROW: u32 = u32::MAX;
pub(crate) const NO_LEASE_SLOT: u32 = u32::MAX;

/// Generation-stamped transient slot entry.
///
/// Stale stamps (not matching the agent's current [ActivationId]) transparently
/// read as the slot's declared initial value without zeroing memory on scope entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransientSlotEntry {
    /// Scope activation generation when this slot was last written.
    pub stamp: ActivationId,
    /// Stored value for `stamp`.
    pub value: SlotValue,
}

impl Default for TransientSlotEntry {
    fn default() -> Self {
        Self {
            stamp: ActivationId(0),
            value: SlotValue::Bool(false),
        }
    }
}

/// Live execution occupying one orthogonal action channel.
#[derive(Debug, Clone, Copy)]
pub struct ActiveExecution {
    /// Simulation-unique generation of this execution.
    pub execution_id: ExecutionId,
    /// Scope activation generation that owns this execution.
    pub activation_id: ActivationId,
    /// Executing action.
    pub action: ActionId,
    /// Paired target.
    pub target: TargetKey,
    /// Indivisible local resources granted to this execution.
    pub resources: ResourceMask,
    /// Action priority copied from the bound brain for fast arbitration.
    pub priority: u16,
    /// Tick when this execution entered.
    pub started_tick: Tick,
    /// Earliest tick at which equal-or-lower priority optional preemption is allowed.
    pub commit_until: Tick,
    /// Optional absolute execution timeout tick.
    pub deadline: Option<Tick>,
    /// Derived lease table indices in binding order, padded with `NO_LEASE_SLOT`.
    pub(crate) lease_slots: [u32; 2],
    /// Authoritative lease IDs in binding order, padded with zero.
    pub lease_ids: [u64; 2],
}

// Snapshot restore may relocate a lease without changing its logical owner.
impl PartialEq for ActiveExecution {
    fn eq(&self, other: &Self) -> bool {
        self.execution_id == other.execution_id
            && self.activation_id == other.activation_id
            && self.action == other.action
            && self.target == other.target
            && self.resources == other.resources
            && self.priority == other.priority
            && self.started_tick == other.started_tick
            && self.commit_until == other.commit_until
            && self.deadline == other.deadline
            && self.lease_ids == other.lease_ids
    }
}
impl Eq for ActiveExecution {}

impl ActiveExecution {
    pub(crate) fn leases(self) -> impl Iterator<Item = (u32, u64)> {
        self.lease_slots
            .into_iter()
            .zip(self.lease_ids)
            .take_while(|&(slot, _)| slot != NO_LEASE_SLOT)
    }
    /// Build the exact [FeedbackKey] identifying this execution.
    #[inline]
    pub const fn feedback_key(&self, agent: AgentId, channel: ChannelId) -> FeedbackKey {
        FeedbackKey {
            agent,
            activation: self.activation_id,
            channel,
            execution: self.execution_id,
        }
    }

    /// Build the pure-data [IntentSlot] exposed at Stage 6.
    #[inline]
    pub const fn intent_slot(&self, agent: AgentId, channel: ChannelId) -> IntentSlot {
        IntentSlot {
            key: self.feedback_key(agent, channel),
            action: self.action,
            target: self.target,
            resources: self.resources,
        }
    }
}

/// Dense per-agent header stored in the kernel's active agent table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgentHeader {
    /// Stable external identity.
    pub id: AgentId,
    /// Current quota partition.
    pub group: GroupId,
    pub(crate) group_row: u32,
    /// Stable cadence slot preserved across dense `swap_remove`.
    pub phase_slot: PhaseSlot,
    /// Positive optional cadence period (`>= 1`).
    pub cadence_period: u32,
    /// Currently active `StateScope`.
    pub active_scope: ScopeId,
    /// Generation of the current scope activation.
    pub activation_id: ActivationId,
    /// Last tick on which this agent was selected for optional evaluation (`u64::MAX` = never).
    pub last_optional_tick: u64,
    /// Whether the agent is currently sleeping (mirrored in `SleepBitset`).
    pub sleeping: bool,
}

impl Default for AgentHeader {
    fn default() -> Self {
        Self {
            id: AgentId(0),
            group: GroupId(0),
            group_row: NO_GROUP_ROW,
            phase_slot: PhaseSlot(0),
            cadence_period: 1,
            active_scope: ScopeId(0),
            activation_id: ActivationId(0),
            last_optional_tick: u64::MAX,
            sleeping: false,
        }
    }
}

/// Entry in the sorted `AgentId -> AgentIdx` lookup table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IdMapEntry {
    /// Stable agent identity.
    pub id: AgentId,
    /// Current dense index (`0..live_agents`).
    pub idx: AgentIdx,
}

/// Deterministic `AgentId -> AgentIdx` index backed by a caller-sized sorted slice.
pub(crate) fn id_map_find(map: &[IdMapEntry], id: AgentId) -> Option<AgentIdx> {
    map.binary_search_by_key(&id, |e| e.id)
        .ok()
        .map(|pos| map[pos].idx)
}

/// Monotonic forward lookup in a sorted `IdMapEntry` slice.
///
/// Hits contiguous ascending keys in `O(1)` and falls back to binary search on the remaining tail
/// so sparse scans keep `O(log N)` complexity while remaining exact even for out-of-order lookups.
#[inline]
pub(crate) fn id_map_find_monotonic(
    map: &[IdMapEntry],
    cursor: &mut usize,
    id: AgentId,
) -> Option<AgentIdx> {
    let c = *cursor;
    if c < map.len() {
        let cur = map[c];
        if cur.id == id {
            return Some(cur.idx);
        }
        if cur.id < id {
            let next = c + 1;
            if next < map.len() {
                let nxt = map[next];
                if nxt.id == id {
                    *cursor = next;
                    return Some(nxt.idx);
                }
                if nxt.id < id {
                    match map[next + 1..].binary_search_by_key(&id, |e| e.id) {
                        Ok(rel) => {
                            let pos = next + 1 + rel;
                            *cursor = pos;
                            return Some(map[pos].idx);
                        }
                        Err(rel) => {
                            *cursor = next + 1 + rel;
                            return None;
                        }
                    }
                } else {
                    *cursor = next;
                    return None;
                }
            } else {
                *cursor = map.len();
                return None;
            }
        }
    }
    match map.binary_search_by_key(&id, |e| e.id) {
        Ok(pos) => {
            *cursor = pos;
            Some(map[pos].idx)
        }
        Err(pos) => {
            *cursor = pos;
            None
        }
    }
}

/// Insert `(id, idx)` maintaining strictly increasing `AgentId` order.
pub(crate) fn id_map_insert(
    map: &mut [IdMapEntry],
    len: usize,
    id: AgentId,
    idx: AgentIdx,
) -> Result<usize, KrisixError> {
    let active = &map[..len];
    match active.binary_search_by_key(&id, |e| e.id) {
        Ok(_) => Err(KrisixError::InvalidInput),
        Err(pos) => {
            if len >= map.len() {
                return Err(KrisixError::CapacityExceeded);
            }
            map.copy_within(pos..len, pos + 1);
            map[pos] = IdMapEntry { id, idx };
            Ok(len + 1)
        }
    }
}

/// Remove `id` from the sorted index table and update `moved_id` (if any) to `new_idx`.
pub(crate) fn id_map_remove_and_rebind(
    map: &mut [IdMapEntry],
    len: usize,
    removed_id: AgentId,
    moved_id: Option<(AgentId, AgentIdx)>,
) -> Option<usize> {
    let pos = map[..len]
        .binary_search_by_key(&removed_id, |e| e.id)
        .ok()?;
    map.copy_within(pos + 1..len, pos);
    let new_len = len - 1;
    if let Some((mid, new_idx)) = moved_id
        && let Ok(mpos) = map[..new_len].binary_search_by_key(&mid, |e| e.id)
    {
        map[mpos].idx = new_idx;
    }
    Some(new_len)
}

/// Bitset word count needed for `max_agents`.
#[inline]
pub const fn sleep_bitset_words(max_agents: usize) -> usize {
    max_agents.div_ceil(64)
}

/// Query exact sleep bit for dense index `idx`.
#[inline(always)]
pub(crate) fn bitset_get(words: &[u64], idx: usize) -> bool {
    (words[idx / 64] & (1u64 << (idx % 64))) != 0
}

/// Set or clear exact sleep bit for dense index `idx`.
#[inline(always)]
pub(crate) fn bitset_set(words: &mut [u64], idx: usize, sleeping: bool) {
    let mask = 1u64 << (idx % 64);
    if sleeping {
        words[idx / 64] |= mask;
    } else {
        words[idx / 64] &= !mask;
    }
}

/// Read a generation-stamped transient slot, returning the brain's initial value if stale.
#[inline]
pub fn read_transient_slot(
    brain: &CompiledBrain<'_>,
    activation: ActivationId,
    agent_transient: &[TransientSlotEntry],
    slot_index: u16,
) -> Option<SlotValue> {
    let idx = usize::from(slot_index);
    let entry = agent_transient.get(idx)?;
    let def = brain.transient_slots().get(idx)?;
    if entry.stamp == activation {
        Some(entry.value)
    } else {
        Some(def.initial)
    }
}

/// Apply one [SlotWrite] to an agent's transient or persistent slice.
pub(crate) fn apply_slot_write(
    brain: &CompiledBrain<'_>,
    activation: ActivationId,
    agent_transient: &mut [TransientSlotEntry],
    agent_persistent: &mut [SlotValue],
    write: SlotWrite,
) -> Result<(), KrisixError> {
    if let SlotKey::Persistent(slot_index) = write.key {
        let idx = usize::from(slot_index);
        let slot = agent_persistent
            .get_mut(idx)
            .ok_or(KrisixError::InvalidBrain)?;
        match write.op {
            SlotWriteOp::Set(val) => *slot = val,
            SlotWriteOp::AddInt(delta) => {
                if let SlotValue::Int(cur) = *slot {
                    *slot = SlotValue::Int(cur.saturating_add(delta));
                } else {
                    return Err(KrisixError::InvalidBrain);
                }
            }
        }
    } else if let SlotKey::Transient(slot_index) = write.key {
        let idx = usize::from(slot_index);
        let current = read_transient_slot(brain, activation, agent_transient, slot_index)
            .ok_or(KrisixError::InvalidBrain)?;
        let next = match write.op {
            SlotWriteOp::Set(val) => val,
            SlotWriteOp::AddInt(delta) => {
                if let SlotValue::Int(cur) = current {
                    SlotValue::Int(cur.saturating_add(delta))
                } else {
                    return Err(KrisixError::InvalidBrain);
                }
            }
        };
        agent_transient[idx] = TransientSlotEntry {
            stamp: activation,
            value: next,
        };
    } else {
        return Err(KrisixError::InvalidBrain);
    }
    Ok(())
}

/// Compare two candidate transitions in strict deterministic priority order:
/// `Tier DESC -> Priority DESC -> SourceDepth DESC -> DeclarationOrder ASC`.
///
/// Returns `Ordering::Greater` when `a` beats `b`.
#[inline]
pub fn cmp_transition(
    a: &TransitionDef,
    a_depth: u16,
    b: &TransitionDef,
    b_depth: u16,
) -> Ordering {
    a.tier
        .cmp(&b.tier)
        .then_with(|| a.priority.cmp(&b.priority))
        .then_with(|| a_depth.cmp(&b_depth))
        .then_with(|| b.declaration_order.cmp(&a.declaration_order))
        .then_with(|| b.from.cmp(&a.from))
        .then_with(|| b.to.cmp(&a.to))
}

/// Filter mode controlling which triggers `select_best_transition` considers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TransitionFilter {
    /// Only `OnCompletion`.
    CompletionOnly,
    AlwaysOnly,
    /// Only `OnEvent(code)` and `Always`.
    EventAndAlways,
    /// Non-completion non-event transitions (`OnInputThreshold`, `OnSlotEquals`, `Always`).
    ConditionAndAlways,
}

/// Context used when matching transitions for a single agent.
pub(crate) struct TransitionContext<'a, W: WorldView + ?Sized> {
    pub agent: AgentId,
    pub activation: ActivationId,
    pub completion: Option<(ChannelId, ActionId, TaskStatus)>,
    pub event_code: Option<u32>,
    pub transient: &'a [TransientSlotEntry],
    pub group: &'a [SlotValue],
    pub persistent: &'a [SlotValue],
    /// Intrusive staged transition pool for Stage 1 transition writes already applied this tick.
    pub staged_transitions_pool: &'a [crate::pipeline::StagedTransitionNode],
    /// Head index in `staged_transitions_pool` (`NO_STAGED_TRANSITION` if empty).
    pub staged_transitions_head: u32,
    pub world: &'a W,
}

/// Evaluate effective slot value overlaying staged Stage 1 transition writes onto committed slots.
pub(crate) fn read_effective_slot<W: WorldView + ?Sized>(
    brain: &CompiledBrain<'_>,
    ctx: &TransitionContext<'_, W>,
    key: SlotKey,
) -> Result<SlotValue, KrisixError> {
    let mut val = match key {
        SlotKey::Group(i) => {
            let idx = usize::from(i);
            return ctx
                .group
                .get(idx)
                .copied()
                .or_else(|| brain.group_slots().get(idx).map(|d| d.initial))
                .ok_or(KrisixError::InvalidBrain);
        }
        SlotKey::Persistent(i) => ctx.persistent.get(usize::from(i)).copied(),
        SlotKey::Transient(i) => read_transient_slot(brain, ctx.activation, ctx.transient, i),
    }
    .ok_or(KrisixError::InvalidBrain)?;
    let mut cursor = ctx.staged_transitions_head;
    while cursor != crate::pipeline::NO_STAGED_TRANSITION {
        let Some(&node) = ctx.staged_transitions_pool.get(cursor as usize) else {
            break;
        };
        cursor = node.next;
        let tr_idx = node.tr_idx;
        let tr_act = node.activation;
        if matches!(key, SlotKey::Transient(_)) && tr_act != ctx.activation {
            continue;
        }
        let Some(tr) = brain.transitions().get(tr_idx as usize) else {
            continue;
        };
        let Some(writes) = tr.slot_writes.slice(brain.slot_writes()) else {
            continue;
        };
        for &w in writes {
            if w.key == key {
                match w.op {
                    SlotWriteOp::Set(v) => val = v,
                    SlotWriteOp::AddInt(delta) => {
                        if let SlotValue::Int(cur) = val {
                            val = SlotValue::Int(cur.saturating_add(delta));
                        } else {
                            return Err(KrisixError::InvalidBrain);
                        }
                    }
                }
            }
        }
    }
    Ok(val)
}

impl CompareOp {
    fn test<T: Ord>(self, a: T, b: T) -> bool {
        match self {
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
        }
    }
}
/// Evaluate whether a single transition trigger is satisfied.
pub(crate) fn trigger_matches<W: WorldView + ?Sized>(
    brain: &CompiledBrain<'_>,
    trigger: TransitionTrigger,
    ctx: &TransitionContext<'_, W>,
) -> Result<bool, KrisixError> {
    match trigger {
        TransitionTrigger::OnCompletion {
            channel,
            action,
            status,
        } => {
            let Some((c, a, s)) = ctx.completion else {
                return Ok(false);
            };
            if c != channel {
                return Ok(false);
            }
            if let Some(expected_action) = action
                && expected_action != a
            {
                return Ok(false);
            }
            Ok(matches!(
                (status, s),
                (CompletionMatch::Success, TaskStatus::Success)
                    | (CompletionMatch::Failure, TaskStatus::Failure)
                    | (
                        CompletionMatch::AnyTerminal,
                        TaskStatus::Success | TaskStatus::Failure
                    )
            ))
        }
        TransitionTrigger::OnEvent(code) => Ok(ctx.event_code == Some(code)),
        TransitionTrigger::OnInputThreshold {
            input,
            op,
            threshold,
        } => {
            let val = ctx.world.read_input(ctx.agent, TargetKey::None, input)?;
            Ok(op.test(val, threshold))
        }
        TransitionTrigger::OnSlotEquals { key, expected } => {
            Ok(read_effective_slot(brain, ctx, key)? == expected)
        }
        TransitionTrigger::OnSlotCompare { key, op, expected } => {
            match (read_effective_slot(brain, ctx, key)?, expected) {
                (SlotValue::Int(a), SlotValue::Int(b)) => Ok(op.test(a, b)),
                (SlotValue::Score(a), SlotValue::Score(b)) => Ok(op.test(a, b)),
                _ => Err(KrisixError::InvalidBrain),
            }
        }
        TransitionTrigger::Always => Ok(true),
    }
}

/// Select the highest-priority matching transition across the active scope and its ancestors.
pub(crate) fn select_best_transition<W: WorldView + ?Sized>(
    brain: &CompiledBrain<'_>,
    active_scope: ScopeId,
    ctx: &TransitionContext<'_, W>,
    filter: TransitionFilter,
) -> Result<Option<(u32, TransitionDef)>, KrisixError> {
    let mut best: Option<(u32, TransitionDef, u16)> = None;
    let mut cursor = Some(active_scope);

    while let Some(scope_id) = cursor {
        let scope = &brain.scopes()[usize::from(scope_id.0)];
        let transitions = scope
            .transitions
            .slice(brain.transitions())
            .ok_or(KrisixError::InvalidBrain)?;
        for (offset, &tr) in transitions.iter().enumerate() {
            let eligible = match filter {
                TransitionFilter::AlwaysOnly => matches!(tr.trigger, TransitionTrigger::Always),
                TransitionFilter::CompletionOnly => {
                    matches!(tr.trigger, TransitionTrigger::OnCompletion { .. })
                }
                TransitionFilter::EventAndAlways => {
                    matches!(
                        tr.trigger,
                        TransitionTrigger::OnEvent(_) | TransitionTrigger::Always
                    )
                }
                TransitionFilter::ConditionAndAlways => {
                    matches!(
                        tr.trigger,
                        TransitionTrigger::OnInputThreshold { .. }
                            | TransitionTrigger::OnSlotEquals { .. }
                            | TransitionTrigger::OnSlotCompare { .. }
                            | TransitionTrigger::Always
                    )
                }
            };
            if !eligible {
                continue;
            }
            if !trigger_matches(brain, tr.trigger, ctx)? {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, prev, prev_depth)) => {
                    cmp_transition(&tr, scope.depth, &prev, prev_depth) == Ordering::Greater
                }
            };
            if replace {
                best = Some((scope.transitions.start + offset as u32, tr, scope.depth));
            }
        }
        cursor = scope.parent;
    }

    Ok(best.map(|(index, tr, _)| (index, tr)))
}
