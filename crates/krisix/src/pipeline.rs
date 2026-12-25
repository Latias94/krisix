//! Seven-stage single-commit pipeline: `plan_tick -> run_batch -> prepare_commit / publish_commit`.

use core::ops::Range;

use verim::simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};

use crate::{
    brain::{
        ActionDeliveryPolicy, CompiledBrain, SlotValue, TransitionDef, TransitionTrigger,
        hash_target,
    },
    buf::MutBuf,
    error::KrisixError,
    iaus::{ChannelIncumbent, CommitLock, ScoringMode, score_channel_actions_with_simd},
    identity::{
        ActionId, ActivationId, AgentId, AgentIdx, ChannelId, ExecutionId, PhaseSlot, ScopeId,
        TargetKey,
    },
    intent::{
        ActionFeedback, EffectDelivery, EffectId, ExitReason, IntentEvent, IntentSlot, TaskStatus,
        UnhandledCompletionPolicy,
    },
    quota::{ActionProposal, LeaseKey, LeaseRecord, StagedQuotaRequest, lease_key_for_proposal},
    scheduler::{
        AgentEvent, AgentInvalidation, DeadlineEntry, ExtensionMandatoryItem, IndexedDeadlineHeap,
        MandatoryLimits, NOT_IN_HEAP, WorkItem, phase_matches,
    },
    snapshot::{
        CanonicalHasher, KrisixSnapshot, PreparedRestore, SnapshotContract, SnapshotRequirements,
        StageDigestEntry, StageId,
    },
    state::{
        ActiveExecution, AgentHeader, IdMapEntry, NO_LEASE_SLOT, TransientSlotEntry,
        TransitionContext, TransitionFilter, apply_slot_write, bitset_get, bitset_set, id_map_find,
        id_map_find_monotonic, id_map_insert, id_map_remove_and_rebind, read_transient_slot,
        select_best_transition, sleep_bitset_words,
    },
    tick::Tick,
    world::{TraceEvent, TraceSink, WorldView},
};

/// Maximum chained scope transitions staged for one agent in a single tick.
const MAX_STAGED_TRANSITIONS_PER_TICK: usize = 16;

/// Static capacity configuration for one [Kernel] instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelConfig {
    /// Maximum simultaneous live agents.
    pub max_agents: usize,
    /// Maximum simultaneous live global quota leases.
    pub max_leases: usize,
    /// Maximum simultaneous external proposals submitted in one tick (e.g. HTN/spatial extensions).
    pub max_external_proposals: usize,
    /// Worst-case mandatory admission reservation across all five obligation classes.
    pub mandatory: MandatoryLimits,
}

impl KernelConfig {
    /// Default single-agent or small-scenario helper configuration.
    ///
    /// Note: assumes at most 2 active channels per agent for `max_feedback` / `max_due_deadlines`.
    /// For multi-channel brains (`num_channels > 2`), prefer [KernelConfig::for_brain].
    pub fn uniform(max_agents: usize, max_leases: usize) -> Self {
        let ma = u32::try_from(max_agents).unwrap_or(u32::MAX);
        let ml = u32::try_from(max_leases).unwrap_or(u32::MAX);
        Self {
            max_agents,
            max_leases,
            max_external_proposals: max_agents,
            mandatory: MandatoryLimits {
                max_feedback: ma.saturating_mul(2),
                max_events_and_invalidations: ma.saturating_mul(2),
                max_due_deadlines: ma.saturating_mul(2),
                max_expiring_leases: ml,
                max_extension_mandatory: ma,
            },
        }
    }

    /// Size mandatory limits directly from `brain.num_channels()` so multi-channel agents cannot
    /// hit premature `MandatoryOverload` when all channels complete or expire simultaneously.
    pub fn for_brain(brain: &CompiledBrain<'_>, max_agents: usize, max_leases: usize) -> Self {
        let ma = u32::try_from(max_agents).unwrap_or(u32::MAX);
        let ml = u32::try_from(max_leases).unwrap_or(u32::MAX);
        let ch = u32::from(brain.num_channels()).max(1);
        Self {
            max_agents,
            max_leases,
            max_external_proposals: max_agents.saturating_mul(usize::from(brain.num_channels())),
            mandatory: MandatoryLimits {
                max_feedback: ma.saturating_mul(ch),
                max_events_and_invalidations: ma.saturating_mul(ch.max(2)),
                max_due_deadlines: ma.saturating_mul(ch),
                max_expiring_leases: ml,
                max_extension_mandatory: ma,
            },
        }
    }
}

/// Exact slice capacities required to construct a borrowed `#![no_std]` [Kernel].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelRequirements {
    /// Maximum agents.
    pub max_agents: usize,
    /// `max_agents * num_channels`.
    pub channel_slots: usize,
    /// `max_agents * transient_slots`.
    pub transient_slots: usize,
    /// `max_agents * persistent_slots`.
    pub persistent_slots: usize,
    /// `max_agents * actions`.
    pub cooldown_slots: usize,
    /// `max_agents * quota_pools`.
    pub waiting_age_slots: usize,
    /// Sleep bitset words (`ceil(max_agents / 64)`).
    pub sleep_words: usize,
    /// Maximum live leases.
    pub max_leases: usize,
    /// Maximum pending feedback records.
    pub max_feedback: usize,
    /// Maximum pending events/invalidations.
    pub max_events_and_invalidations: usize,
    /// Maximum due execution deadlines in one tick.
    pub max_due_deadlines: usize,
    /// Maximum expiring leases in one tick.
    pub max_expiring_leases: usize,
    /// Maximum extension mandatory items in one tick.
    pub max_extension_mandatory: usize,
    /// Maximum external proposals in one tick.
    pub max_external_proposals: usize,
    /// Maximum merged proposals (`channel_slots + max_external_proposals`).
    pub max_merged_proposals: usize,
    /// Maximum committed events per tick (`channel_slots * 2`).
    pub max_committed_events: usize,
    /// Readonly heap walk stack capacity.
    pub heap_walk_stack: usize,
    /// Stage 4 lease occupancy scratch capacity (`max_leases + max_merged_proposals`).
    pub lease_occupancy_scratch: usize,
    /// Staged trace merge buffer capacity.
    pub trace_scratch: usize,
    /// Snapshot requirements matching this kernel configuration.
    pub snapshot: SnapshotRequirements,
}

impl KernelRequirements {
    /// Compute checked storage requirements from `brain` and `config`.
    pub fn compute(brain: &CompiledBrain<'_>, config: KernelConfig) -> Result<Self, KrisixError> {
        let _total_mandatory = config.mandatory.total_capacity()?;
        let ch = usize::from(brain.num_channels());
        let channel_slots = config
            .max_agents
            .checked_mul(ch)
            .ok_or(KrisixError::CapacityExceeded)?;
        let max_merged_proposals = channel_slots
            .checked_add(config.max_external_proposals)
            .ok_or(KrisixError::CapacityExceeded)?;
        let max_committed_events = channel_slots
            .checked_mul(2)
            .ok_or(KrisixError::CapacityExceeded)?;
        let max_due_deadlines = config.mandatory.max_due_deadlines as usize;
        let max_expiring_leases = config.mandatory.max_expiring_leases as usize;
        let heap_walk_stack = max_due_deadlines
            .max(max_expiring_leases)
            .checked_mul(2)
            .and_then(|v| v.checked_add(4))
            .ok_or(KrisixError::CapacityExceeded)?;
        let lease_occupancy_scratch = config
            .max_leases
            .checked_add(max_merged_proposals)
            .ok_or(KrisixError::CapacityExceeded)?
            .max(1);
        let trace_scratch = channel_slots
            .checked_add(
                config
                    .max_agents
                    .checked_mul(2)
                    .ok_or(KrisixError::CapacityExceeded)?,
            )
            .ok_or(KrisixError::CapacityExceeded)?
            .max(16);
        let snapshot = SnapshotRequirements::compute(
            brain,
            config.max_agents,
            config.max_leases,
            config.mandatory,
            config.max_external_proposals,
            max_committed_events,
        )?;
        Ok(Self {
            max_agents: config.max_agents,
            channel_slots,
            transient_slots: snapshot.transient_slots,
            persistent_slots: snapshot.persistent_slots,
            cooldown_slots: snapshot.cooldown_slots,
            waiting_age_slots: snapshot.waiting_age_slots,
            sleep_words: sleep_bitset_words(config.max_agents),
            max_leases: config.max_leases,
            max_feedback: config.mandatory.max_feedback as usize,
            max_events_and_invalidations: config.mandatory.max_events_and_invalidations as usize,
            max_due_deadlines,
            max_expiring_leases,
            max_extension_mandatory: config.mandatory.max_extension_mandatory as usize,
            max_external_proposals: config.max_external_proposals,
            max_merged_proposals,
            max_committed_events,
            heap_walk_stack,
            lease_occupancy_scratch,
            trace_scratch,
            snapshot,
        })
    }
}

/// Optional recorder for per-stage canonical BLAKE3 digests (ADR-0003, ADR-0008).
#[derive(Debug)]
pub struct StageDigestBuffer<'a> {
    entries: &'a mut [StageDigestEntry],
    len: usize,
    dropped: usize,
}

impl<'a> StageDigestBuffer<'a> {
    /// Number of pipeline stage digests emitted per committed tick (`StageId` `0..=6`).
    pub const STAGES_PER_TICK: usize = 7;

    /// Wrap a caller-owned slice to record stage digests.
    pub fn new(entries: &'a mut [StageDigestEntry]) -> Self {
        Self {
            entries,
            len: 0,
            dropped: 0,
        }
    }

    /// Borrow recorded stage digest entries.
    pub fn as_slice(&self) -> &[StageDigestEntry] {
        &self.entries[..self.len]
    }

    /// Number of entries dropped because the backing slice was full.
    pub const fn dropped(&self) -> usize {
        self.dropped
    }

    /// Return `true` if any digest entries were dropped due to insufficient slice capacity.
    pub const fn is_truncated(&self) -> bool {
        self.dropped > 0
    }

    /// Reset recorded and dropped counts without reallocating.
    pub fn clear(&mut self) {
        self.len = 0;
        self.dropped = 0;
    }

    fn push(&mut self, entry: StageDigestEntry) {
        if self.len < self.entries.len() {
            self.entries[self.len] = entry;
            self.len += 1;
        } else {
            self.dropped = self.dropped.saturating_add(1);
        }
    }
}

/// Disjoint per-worker output buffer written exclusively by `Kernel::run_batch`.
#[derive(Debug)]
pub struct BatchOutput<'a> {
    pub(crate) tick: Tick,
    pub(crate) plan_gen: u64,
    pub(crate) range_start: usize,
    pub(crate) range_end: usize,
    pub(crate) completed: bool,
    pub(crate) proposals: MutBuf<'a, ActionProposal>,
    pub(crate) proposal_len: usize,
    pub(crate) traces: MutBuf<'a, (TraceEvent, u32)>,
    pub(crate) trace_len: usize,
    pub(crate) trace_enabled: bool,
}

impl<'a> BatchOutput<'a> {
    /// Create a worker output buffer over caller-borrowed `#![no_std]` slices.
    pub fn from_buffers(
        proposals: &'a mut [ActionProposal],
        traces: &'a mut [(TraceEvent, u32)],
        trace_enabled: bool,
    ) -> Self {
        Self {
            tick: Tick(0),
            plan_gen: 0,
            range_start: 0,
            range_end: 0,
            completed: false,
            proposals: MutBuf::borrowed(proposals),
            proposal_len: 0,
            traces: MutBuf::borrowed(traces),
            trace_len: 0,
            trace_enabled,
        }
    }

    /// Reset lengths and plan binding for reuse in the next tick.
    pub fn clear(&mut self, trace_enabled: bool) {
        self.plan_gen = 0;
        self.range_start = 0;
        self.range_end = 0;
        self.completed = false;
        self.proposal_len = 0;
        self.trace_len = 0;
        self.trace_enabled = trace_enabled;
    }

    /// Borrow proposals produced in this batch.
    pub fn proposals(&self) -> &[ActionProposal] {
        &self.proposals[..self.proposal_len]
    }

    fn push_proposal(&mut self, proposal: ActionProposal) -> Result<(), KrisixError> {
        if self.proposal_len >= self.proposals.len() {
            return Err(KrisixError::CapacityExceeded);
        }
        self.proposals[self.proposal_len] = proposal;
        self.proposal_len += 1;
        Ok(())
    }

    fn push_trace(&mut self, event: TraceEvent) {
        if self.trace_enabled && self.trace_len < self.traces.len() {
            let seq = self.trace_len as u32;
            self.traces[self.trace_len] = (event, seq);
            self.trace_len += 1;
        }
    }
}

#[cfg(feature = "alloc")]
impl BatchOutput<'static> {
    /// Allocate a fixed-capacity reusable worker output buffer.
    pub fn new_owned(max_proposals: usize, max_traces: usize, trace_enabled: bool) -> Self {
        let dummy_trace = (
            TraceEvent {
                tick: Tick(0),
                agent: AgentId(0),
                stage_id: StageId::ReadOnlyProposals,
            },
            0u32,
        );
        Self {
            tick: Tick(0),
            plan_gen: 0,
            range_start: 0,
            range_end: 0,
            completed: false,
            proposals: MutBuf::owned_filled(max_proposals, ActionProposal::default()),
            proposal_len: 0,
            traces: MutBuf::owned_filled(max_traces, dummy_trace),
            trace_len: 0,
            trace_enabled,
        }
    }
}

/// Read-only plan handle produced by `Kernel::plan_tick`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TickPlan {
    /// Tick being evaluated.
    pub tick: Tick,
    /// Number of work items in `0..work_count` that may be partitioned across `1..=N` workers.
    pub work_count: usize,
    /// Number of admitted mandatory items across all five classes.
    pub mandatory_count: u32,
    /// Number of admitted optional agents.
    pub optional_count: u32,
    /// Number of stale feedback items rejected during Stage 0.
    pub stale_feedback_count: u32,
    pub(crate) plan_gen: u64,
    pub(crate) record_digests: bool,
}

impl TickPlan {
    /// Compute the deterministic contiguous sub-range of `0..self.work_count` for `worker_idx`
    /// among `worker_count` workers (`worker_count >= 1`, `worker_idx < worker_count`).
    ///
    /// Returns an empty range when `worker_count == 0` or `worker_idx >= worker_count`.
    pub const fn worker_range(&self, worker_idx: usize, worker_count: usize) -> Range<usize> {
        if worker_count == 0 || worker_idx >= worker_count {
            return self.work_count..self.work_count;
        }
        let base = self.work_count / worker_count;
        let rem = self.work_count % worker_count;
        let start = worker_idx * base + if worker_idx < rem { worker_idx } else { rem };
        let len = base + if worker_idx < rem { 1 } else { 0 };
        start..(start + len)
    }
}

/// Read-only Stage 3/4 arbitration verdict for one contested or winning proposal before publish.
///
/// Hosts coordinating extensions such as `krisix-htn` can inspect verdicts after
/// [Kernel::prepare_commit] and before [Kernel::publish_commit] to construct exact
/// extension commit inputs without prematurely publishing Core state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreparedProposalVerdict {
    /// Subject agent.
    pub agent: AgentId,
    /// Action channel.
    pub channel: ChannelId,
    /// Arbitrated action.
    pub action: ActionId,
    /// Arbitrated target.
    pub target: TargetKey,
    /// Whether this proposal passed Stage 3 and Stage 4 arbitration and will commit on publish.
    pub accepted: bool,
    /// Whether this proposal renews the live `(action, target)` execution on `channel`.
    pub is_same_pair_renewal: bool,
    /// Bitmask of channels preempted on this agent if accepted.
    pub preempted_mask: u32,
}

/// Validated, fully prepared Stage 3–5 commit payload ready for infallible Stage 5–6 publication.
#[derive(Debug)]
pub struct PreparedCommit {
    pub(crate) tick: Tick,
    pub(crate) plan_gen: u64,
    pub(crate) prepare_gen: u64,
    pub(crate) mandatory_count: u32,
    pub(crate) optional_count: u32,
    pub(crate) stale_feedback_count: u32,
    pub(crate) quotas_granted: u32,
    pub(crate) quotas_denied: u32,
    pub(crate) quotas_renewed: u32,
    pub(crate) expected_events: usize,
    pub(crate) has_stage_digests: bool,
    pub(crate) stage2_digest: [u8; 32],
    pub(crate) stage3_digest: [u8; 32],
    pub(crate) stage4_digest: [u8; 32],
}

impl PreparedCommit {
    /// Simulation tick covered by this prepared commit.
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Upper-bound count of intent events validated for this commit.
    pub const fn expected_events(&self) -> usize {
        self.expected_events
    }
}

/// Summary returned after an atomic tick publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TickCommitReport {
    /// Committed simulation tick.
    pub tick: Tick,
    /// Total mandatory items admitted before wake coalescing.
    pub mandatory_count: u32,
    /// Optional agents evaluated in this tick.
    pub optional_count: u32,
    /// Stale feedback records safely rejected in Stage 0.
    pub stale_feedback_count: u32,
    /// Global quota requests granted in Stage 4.
    pub quotas_granted: u32,
    /// Global quota requests denied in Stage 4.
    pub quotas_denied: u32,
    /// Existing global quota leases renewed idempotently in Stage 4.
    pub quotas_renewed: u32,
    /// Number of committed `IntentEvent`s published in Stage 6.
    pub event_count: usize,
    /// Canonical BLAKE3 digest of all authoritative state when stage digests are enabled.
    ///
    /// Call [Kernel::canonical_digest] directly whenever a full-state digest is needed on demand.
    pub canonical_digest: Option<[u8; 32]>,
}

/// Opaque per-agent Stage 1 scratch entry for caller-owned `#![no_std]` [KernelBuffers].
#[derive(Debug, Clone, Copy)]
pub struct StagedAgentOverride {
    stamp: u64,
    woken_mandatory: bool,
    selected_optional: bool,
    scope_changed: bool,
    new_scope: ScopeId,
    new_activation: ActivationId,
    /// Bitmask of channels exited in Stage 1 (`1 << channel`).
    exited_channel_mask: u32,
    /// Exit reason per exited channel (up to 32 channels).
    exit_reasons: [ExitReason; 32],
    /// Staged `(transition_index, activation_id)` pairs whose `slot_writes` run on commit.
    applied_transitions: [(u32, ActivationId); MAX_STAGED_TRANSITIONS_PER_TICK],
    applied_transition_len: u8,
}

impl Default for StagedAgentOverride {
    fn default() -> Self {
        Self {
            stamp: 0,
            woken_mandatory: false,
            selected_optional: false,
            scope_changed: false,
            new_scope: ScopeId(0),
            new_activation: ActivationId(0),
            exited_channel_mask: 0,
            exit_reasons: [ExitReason::Invalidated; 32],
            applied_transitions: [(u32::MAX, ActivationId(0)); MAX_STAGED_TRANSITIONS_PER_TICK],
            applied_transition_len: 0,
        }
    }
}

/// Opaque Stage 3 local arbitration scratch entry for caller-owned `#![no_std]` [KernelBuffers].
#[derive(Debug, Clone, Copy, Default)]
pub struct LocalWinner {
    proposal: ActionProposal,
    agent_idx: AgentIdx,
    /// Bitmask of channels preempted if this proposal is accepted.
    preempted_mask: u32,
    /// Whether this proposal renews the exact live execution on `proposal.channel`.
    is_same_pair_renewal: bool,
    /// Final arbitration verdict (`true` = accepted, `false` = denied in Stage 4).
    accepted: bool,
    /// Granted/renewed lease slot assigned in Stage 4 (`NO_LEASE_SLOT` if none).
    assigned_lease_slot: u32,
    /// Assigned lease ID (for newly granted leases).
    assigned_lease_id: u64,
    /// Assigned absolute lease expiry tick.
    assigned_lease_expires: Tick,
}

/// Borrowed mutable slice bundle for constructing a zero-allocation `#![no_std]` [Kernel].
///
/// Use [KernelRequirements::compute] to size every slice before calling [Kernel::from_buffers].
#[derive(Debug)]
pub struct KernelBuffers<'s> {
    /// Active agent headers (`>= max_agents`).
    pub agents: &'s mut [AgentHeader],
    /// Sorted `AgentId -> AgentIdx` index (`>= max_agents`).
    pub id_map: &'s mut [IdMapEntry],
    /// Exact sleep bitset words (`>= sleep_words`).
    pub sleep_bits: &'s mut [u64],
    /// Channel execution slots (`>= channel_slots`).
    pub channels: &'s mut [Option<ActiveExecution>],
    /// Generation-stamped transient slots (`>= transient_slots`).
    pub transient_slots: &'s mut [TransientSlotEntry],
    /// Persistent slots (`>= persistent_slots`).
    pub persistent_slots: &'s mut [SlotValue],
    /// Per-agent action cooldown ticks (`>= cooldown_slots`).
    pub cooldowns: &'s mut [Tick],
    /// Per-agent per-pool quota waiting ages (`>= waiting_age_slots`).
    pub waiting_ages: &'s mut [u32],
    /// Global quota lease table (`>= max_leases`).
    pub leases: &'s mut [LeaseRecord],
    /// Derived active lease slots kept sorted by `lease_id ASC` (`>= max_leases`).
    pub active_lease_slots: &'s mut [u32],
    /// Execution deadline min-heap nodes (`>= channel_slots`).
    pub exec_heap_nodes: &'s mut [DeadlineEntry],
    /// Execution deadline min-heap back-pointers (`>= channel_slots`).
    pub exec_heap_pos: &'s mut [u32],
    /// Lease expiry min-heap nodes (`>= max_leases`).
    pub lease_heap_nodes: &'s mut [DeadlineEntry],
    /// Lease expiry min-heap back-pointers (`>= max_leases`).
    pub lease_heap_pos: &'s mut [u32],
    /// Pending host feedback queue (`>= max_feedback`).
    pub pending_feedback: &'s mut [ActionFeedback],
    /// Sorted feedback scratch (`>= max_feedback`).
    pub feedback_scratch: &'s mut [ActionFeedback],
    /// Pending host events queue (`>= max_events_and_invalidations`).
    pub pending_events: &'s mut [AgentEvent],
    /// Sorted events scratch (`>= max_events_and_invalidations`).
    pub event_scratch: &'s mut [AgentEvent],
    /// Pending host invalidations queue (`>= max_events_and_invalidations`).
    pub pending_invalidations: &'s mut [AgentInvalidation],
    /// Sorted invalidations scratch (`>= max_events_and_invalidations`).
    pub invalidation_scratch: &'s mut [AgentInvalidation],
    /// Pending extension mandatory queue (`>= max_extension_mandatory`).
    pub pending_ext_mandatory: &'s mut [ExtensionMandatoryItem],
    /// Pending external proposals (`>= max_external_proposals`).
    pub pending_external_proposals: &'s mut [ActionProposal],
    /// Committed pure-data intent events (`>= max_committed_events`).
    pub committed_events: &'s mut [IntentEvent],
    /// Committed pure-data active intent slots (`>= channel_slots`).
    pub committed_slots: &'s mut [IntentSlot],
    /// Stage 1 per-agent override scratch (`>= max_agents`).
    pub staged_overrides: &'s mut [StagedAgentOverride],
    /// Planned work list (`>= max_agents`).
    pub work_list: &'s mut [WorkItem],
    /// Optional selection candidate scratch (`>= max_agents`).
    pub optional_candidates: &'s mut [(u64, AgentId, AgentIdx)],
    /// Due execution deadline scratch (`>= max_due_deadlines`).
    pub due_exec_scratch: &'s mut [DeadlineEntry],
    /// Expiring lease scratch (`>= max_expiring_leases`).
    pub due_lease_scratch: &'s mut [DeadlineEntry],
    /// Readonly heap traversal stack (`>= heap_walk_stack`).
    pub heap_walk_stack: &'s mut [usize],
    /// Merged proposals scratch (`>= max_merged_proposals`).
    pub merged_proposals: &'s mut [ActionProposal],
    /// Stage 3 local winners scratch (`>= max_merged_proposals`).
    pub local_winners: &'s mut [LocalWinner],
    /// Stage 4 quota request scratch (`>= max_merged_proposals`).
    pub quota_requests: &'s mut [StagedQuotaRequest],
    /// Stage 4 lease occupancy scratch (`>= lease_occupancy_scratch`).
    pub lease_occupancy_scratch: &'s mut [(LeaseKey, u32)],
    /// Stage 1 lease release stamp per lease slot (`>= max_leases`).
    pub stage1_lease_released_gen: &'s mut [u64],
    /// Stage 3/4 prepare lease release stamp per lease slot (`>= max_leases`).
    pub prepare_lease_released_gen: &'s mut [u64],
    /// Staged trace merge scratch (`>= trace_scratch`).
    pub trace_scratch: &'s mut [(TraceEvent, u32)],
}

/// Deterministic game AI decision microkernel (M1).
///
/// Owns committed agent lifecycles, scopes, channels, quota leases, deadline heaps,
/// and staging buffers over fixed-capacity storage with zero hot-path allocation.
#[derive(Debug)]
pub struct Kernel<'b, 's> {
    brain: &'b CompiledBrain<'b>,
    config: KernelConfig,
    min_next_tick: Tick,
    next_activation_id: u64,
    next_execution_id: u64,
    next_lease_id: u64,
    live_agents: usize,
    live_leases: usize,
    plan_gen: u64,
    prepare_gen: u64,
    planned_tick: Option<Tick>,
    staged_next_activation_id: u64,
    staged_mandatory_count: u32,
    staged_optional_count: u32,
    staged_stale_feedback: u32,
    staged_work_len: usize,
    staged_local_winners_len: usize,
    frozen_feedback_len: usize,
    frozen_events_len: usize,
    frozen_invalidations_len: usize,
    frozen_ext_mandatory_len: usize,
    frozen_external_proposals_len: usize,

    agents: MutBuf<'s, AgentHeader>,
    id_map: MutBuf<'s, IdMapEntry>,
    sleep_bits: MutBuf<'s, u64>,
    channels: MutBuf<'s, Option<ActiveExecution>>,
    transient_slots: MutBuf<'s, TransientSlotEntry>,
    persistent_slots: MutBuf<'s, SlotValue>,
    cooldowns: MutBuf<'s, Tick>,
    waiting_ages: MutBuf<'s, u32>,
    leases: MutBuf<'s, LeaseRecord>,
    active_lease_slots: MutBuf<'s, u32>,

    exec_heap: IndexedDeadlineHeap,
    exec_heap_nodes: MutBuf<'s, DeadlineEntry>,
    exec_heap_pos: MutBuf<'s, u32>,
    lease_heap: IndexedDeadlineHeap,
    lease_heap_nodes: MutBuf<'s, DeadlineEntry>,
    lease_heap_pos: MutBuf<'s, u32>,

    pending_feedback: MutBuf<'s, ActionFeedback>,
    pending_feedback_len: usize,
    feedback_scratch: MutBuf<'s, ActionFeedback>,
    pending_events: MutBuf<'s, AgentEvent>,
    pending_events_len: usize,
    event_scratch: MutBuf<'s, AgentEvent>,
    pending_invalidations: MutBuf<'s, AgentInvalidation>,
    pending_invalidations_len: usize,
    invalidation_scratch: MutBuf<'s, AgentInvalidation>,
    pending_ext_mandatory: MutBuf<'s, ExtensionMandatoryItem>,
    pending_ext_mandatory_len: usize,
    pending_external_proposals: MutBuf<'s, ActionProposal>,
    pending_external_proposals_len: usize,

    committed_events: MutBuf<'s, IntentEvent>,
    committed_events_len: usize,
    committed_slots: MutBuf<'s, IntentSlot>,
    committed_slots_len: usize,

    staged_overrides: MutBuf<'s, StagedAgentOverride>,
    work_list: MutBuf<'s, WorkItem>,
    optional_candidates: MutBuf<'s, (u64, AgentId, AgentIdx)>,
    due_exec_scratch: MutBuf<'s, DeadlineEntry>,
    due_lease_scratch: MutBuf<'s, DeadlineEntry>,
    heap_walk_stack: MutBuf<'s, usize>,
    merged_proposals: MutBuf<'s, ActionProposal>,
    local_winners: MutBuf<'s, LocalWinner>,
    quota_requests: MutBuf<'s, StagedQuotaRequest>,
    lease_occupancy_scratch: MutBuf<'s, (LeaseKey, u32)>,
    stage1_lease_released_gen: MutBuf<'s, u64>,
    prepare_lease_released_gen: MutBuf<'s, u64>,
    trace_scratch: MutBuf<'s, (TraceEvent, u32)>,
}

#[cfg(feature = "alloc")]
impl<'b> Kernel<'b, 'static> {
    /// Preallocate all fixed-capacity kernel buffers once using `alloc`.
    ///
    /// After construction, no tick, snapshot, or restore path allocates.
    pub fn new_owned(
        brain: &'b CompiledBrain<'b>,
        config: KernelConfig,
    ) -> Result<Self, KrisixError> {
        let req = KernelRequirements::compute(brain, config)?;
        let default_fb = ActionFeedback {
            key: crate::intent::FeedbackKey {
                agent: AgentId(0),
                activation: ActivationId(0),
                channel: ChannelId(0),
                execution: ExecutionId(0),
            },
            status: TaskStatus::Running,
        };
        let default_ev = IntentEvent::Exit(default_fb.key, ExitReason::Invalidated);
        let default_slot = IntentSlot {
            key: default_fb.key,
            action: ActionId(0),
            target: TargetKey::None,
            resources: crate::intent::ResourceMask(0),
        };
        let dummy_trace = (
            TraceEvent {
                tick: Tick(0),
                agent: AgentId(0),
                stage_id: StageId::FreezeValidate,
            },
            0u32,
        );
        Ok(Self {
            brain,
            config,
            min_next_tick: Tick(0),
            next_activation_id: 1,
            next_execution_id: 1,
            next_lease_id: 1,
            live_agents: 0,
            live_leases: 0,
            plan_gen: 0,
            prepare_gen: 0,
            planned_tick: None,
            staged_next_activation_id: 1,
            staged_mandatory_count: 0,
            staged_optional_count: 0,
            staged_stale_feedback: 0,
            staged_work_len: 0,
            staged_local_winners_len: 0,
            frozen_feedback_len: 0,
            frozen_events_len: 0,
            frozen_invalidations_len: 0,
            frozen_ext_mandatory_len: 0,
            frozen_external_proposals_len: 0,
            agents: MutBuf::owned_filled(req.max_agents, AgentHeader::default()),
            id_map: MutBuf::owned_filled(req.max_agents, IdMapEntry::default()),
            sleep_bits: MutBuf::owned_filled(req.sleep_words, 0u64),
            channels: MutBuf::owned_filled(req.channel_slots, None),
            transient_slots: MutBuf::owned_filled(
                req.transient_slots,
                TransientSlotEntry::default(),
            ),
            persistent_slots: MutBuf::owned_filled(req.persistent_slots, SlotValue::Bool(false)),
            cooldowns: MutBuf::owned_filled(req.cooldown_slots, Tick(0)),
            waiting_ages: MutBuf::owned_filled(req.waiting_age_slots, 0u32),
            leases: MutBuf::owned_filled(req.max_leases, LeaseRecord::default()),
            active_lease_slots: MutBuf::owned_filled(req.max_leases, 0u32),
            exec_heap: IndexedDeadlineHeap::new(),
            exec_heap_nodes: MutBuf::owned_filled(req.channel_slots, DeadlineEntry::default()),
            exec_heap_pos: MutBuf::owned_filled(req.channel_slots, NOT_IN_HEAP),
            lease_heap: IndexedDeadlineHeap::new(),
            lease_heap_nodes: MutBuf::owned_filled(req.max_leases, DeadlineEntry::default()),
            lease_heap_pos: MutBuf::owned_filled(req.max_leases, NOT_IN_HEAP),
            pending_feedback: MutBuf::owned_filled(req.max_feedback, default_fb),
            pending_feedback_len: 0,
            feedback_scratch: MutBuf::owned_filled(req.max_feedback, default_fb),
            pending_events: MutBuf::owned_filled(
                req.max_events_and_invalidations,
                AgentEvent::default(),
            ),
            pending_events_len: 0,
            event_scratch: MutBuf::owned_filled(
                req.max_events_and_invalidations,
                AgentEvent::default(),
            ),
            pending_invalidations: MutBuf::owned_filled(
                req.max_events_and_invalidations,
                AgentInvalidation::default(),
            ),
            pending_invalidations_len: 0,
            invalidation_scratch: MutBuf::owned_filled(
                req.max_events_and_invalidations,
                AgentInvalidation::default(),
            ),
            pending_ext_mandatory: MutBuf::owned_filled(
                req.max_extension_mandatory,
                ExtensionMandatoryItem::default(),
            ),
            pending_ext_mandatory_len: 0,
            pending_external_proposals: MutBuf::owned_filled(
                req.max_external_proposals,
                ActionProposal::default(),
            ),
            pending_external_proposals_len: 0,
            committed_events: MutBuf::owned_filled(req.max_committed_events, default_ev),
            committed_events_len: 0,
            committed_slots: MutBuf::owned_filled(req.channel_slots, default_slot),
            committed_slots_len: 0,
            staged_overrides: MutBuf::owned_filled(req.max_agents, StagedAgentOverride::default()),
            work_list: MutBuf::owned_filled(req.max_agents, WorkItem::default()),
            optional_candidates: MutBuf::owned_filled(
                req.max_agents,
                (0u64, AgentId(0), AgentIdx(0)),
            ),
            due_exec_scratch: MutBuf::owned_filled(
                req.max_due_deadlines.max(1),
                DeadlineEntry::default(),
            ),
            due_lease_scratch: MutBuf::owned_filled(
                req.max_expiring_leases.max(1),
                DeadlineEntry::default(),
            ),
            heap_walk_stack: MutBuf::owned_filled(req.heap_walk_stack, 0usize),
            merged_proposals: MutBuf::owned_filled(
                req.max_merged_proposals.max(1),
                ActionProposal::default(),
            ),
            local_winners: MutBuf::owned_filled(
                req.max_merged_proposals.max(1),
                LocalWinner::default(),
            ),
            quota_requests: MutBuf::owned_filled(
                req.max_merged_proposals.max(1),
                StagedQuotaRequest::default(),
            ),
            lease_occupancy_scratch: MutBuf::owned_filled(
                req.lease_occupancy_scratch,
                (LeaseKey::default(), 0u32),
            ),
            stage1_lease_released_gen: MutBuf::owned_filled(req.max_leases.max(1), 0u64),
            prepare_lease_released_gen: MutBuf::owned_filled(req.max_leases.max(1), 0u64),
            trace_scratch: MutBuf::owned_filled(req.trace_scratch, dummy_trace),
        })
    }

    /// Allocate a matching reusable owned [KrisixSnapshot] for this kernel.
    pub fn alloc_snapshot(&self) -> Result<KrisixSnapshot<'static>, KrisixError> {
        let req = KernelRequirements::compute(self.brain, self.config)?;
        Ok(KrisixSnapshot::new_owned(req.snapshot))
    }
}

impl<'b, 's> Kernel<'b, 's> {
    /// Bound compiled brain.
    pub const fn brain(&self) -> &'b CompiledBrain<'b> {
        self.brain
    }

    /// Kernel capacity configuration.
    pub const fn config(&self) -> KernelConfig {
        self.config
    }

    /// Number of currently live agents.
    pub const fn live_agents(&self) -> usize {
        self.live_agents
    }

    /// Number of currently active global quota leases.
    pub const fn live_leases(&self) -> usize {
        self.live_leases
    }

    /// Minimum next simulation tick accepted by `plan_tick`.
    pub const fn min_next_tick(&self) -> Tick {
        self.min_next_tick
    }

    /// Pure-data intent events published by the most recent committed tick.
    pub fn committed_events(&self) -> &[IntentEvent] {
        &self.committed_events[..self.committed_events_len]
    }

    /// Pure-data active intent slots published by the most recent committed tick.
    pub fn committed_slots(&self) -> &[IntentSlot] {
        &self.committed_slots[..self.committed_slots_len]
    }

    /// Current active execution on `(agent, channel)`, if live.
    pub fn active_execution(&self, agent: AgentId, channel: ChannelId) -> Option<ActiveExecution> {
        if channel.0 >= self.brain.num_channels() {
            return None;
        }
        let idx = id_map_find(&self.id_map[..self.live_agents], agent)?;
        self.channels[self.channel_flat_index(idx.0 as usize, channel)]
    }

    /// Current active scope and activation generation for `agent`.
    pub fn agent_scope(&self, agent: AgentId) -> Option<(ScopeId, ActivationId)> {
        let idx = id_map_find(&self.id_map[..self.live_agents], agent)?;
        let h = self.agents[idx.0 as usize];
        Some((h.active_scope, h.activation_id))
    }

    /// Read a generation-stamped transient slot for `agent`.
    pub fn agent_transient_slot(&self, agent: AgentId, slot_index: u16) -> Option<SlotValue> {
        let idx = id_map_find(&self.id_map[..self.live_agents], agent)?.0 as usize;
        let stride = self.brain.transient_slots().len();
        let slice = &self.transient_slots[idx * stride..(idx + 1) * stride];
        read_transient_slot(
            self.brain,
            self.agents[idx].activation_id,
            slice,
            slot_index,
        )
    }

    /// Read a persistent slot for `agent`.
    pub fn agent_persistent_slot(&self, agent: AgentId, slot_index: u16) -> Option<SlotValue> {
        let idx = id_map_find(&self.id_map[..self.live_agents], agent)?.0 as usize;
        let stride = self.brain.persistent_slots().len();
        if usize::from(slot_index) >= stride {
            return None;
        }
        Some(self.persistent_slots[idx * stride + usize::from(slot_index)])
    }

    /// Return whether `agent` is currently marked sleeping.
    pub fn is_agent_sleeping(&self, agent: AgentId) -> Option<bool> {
        let idx = id_map_find(&self.id_map[..self.live_agents], agent)?.0 as usize;
        Some(bitset_get(&self.sleep_bits, idx))
    }

    /// Return an agent's stable `PhaseSlot`.
    pub fn agent_phase_slot(&self, agent: AgentId) -> Option<PhaseSlot> {
        let idx = id_map_find(&self.id_map[..self.live_agents], agent)?.0 as usize;
        Some(self.agents[idx].phase_slot)
    }

    /// Return an agent's current waiting age for `pool`.
    pub fn agent_waiting_age(&self, agent: AgentId, pool: crate::identity::PoolId) -> Option<u32> {
        let idx = id_map_find(&self.id_map[..self.live_agents], agent)?.0 as usize;
        let stride = self.brain.quota_pools().len();
        if usize::from(pool.0) >= stride {
            return None;
        }
        Some(self.waiting_ages[idx * stride + usize::from(pool.0)])
    }

    /// Count active leases held on `key`.
    pub fn active_lease_count(&self, key: LeaseKey) -> u32 {
        let mut count = 0u32;
        for &slot in &self.active_lease_slots[..self.live_leases] {
            let lease = self.leases[slot as usize];
            if lease.active && lease.key == key {
                count += 1;
            }
        }
        count
    }

    /// Return `true` when `agent` is currently spawned in this kernel.
    pub fn contains_agent(&self, agent: AgentId) -> bool {
        id_map_find(&self.id_map[..self.live_agents], agent).is_some()
    }

    /// Iterate over all live `AgentId`s in canonical ascending order.
    pub fn live_agent_ids(&self) -> impl ExactSizeIterator<Item = AgentId> + '_ {
        self.id_map[..self.live_agents].iter().map(|e| e.id)
    }

    /// Iterate over all active global quota leases in canonical `lease_id ASC` order.
    pub fn active_leases(&self) -> impl ExactSizeIterator<Item = LeaseRecord> + '_ {
        self.active_lease_slots[..self.live_leases]
            .iter()
            .map(|&s| self.leases[s as usize])
    }

    /// Return the earliest tick at which `action` is off cooldown for `agent` (`None` if unknown).
    pub fn agent_cooldown(&self, agent: AgentId, action: ActionId) -> Option<Tick> {
        let idx = id_map_find(&self.id_map[..self.live_agents], agent)?;
        let ac_stride = self.brain.actions().len();
        let aid = usize::from(action.0);
        if aid >= ac_stride {
            return None;
        }
        Some(self.cooldowns[idx.0 as usize * ac_stride + aid])
    }

    /// Number of queued host feedback items waiting for commit.
    pub const fn pending_feedback_len(&self) -> usize {
        self.pending_feedback_len
    }

    /// Number of queued mandatory host events waiting for commit.
    pub const fn pending_events_len(&self) -> usize {
        self.pending_events_len
    }

    /// Number of queued mandatory invalidations waiting for commit.
    pub const fn pending_invalidations_len(&self) -> usize {
        self.pending_invalidations_len
    }

    /// Number of queued mandatory extension wakes waiting for commit.
    pub const fn pending_extension_mandatory_len(&self) -> usize {
        self.pending_ext_mandatory_len
    }

    /// Number of queued external action proposals waiting for commit.
    pub const fn pending_external_proposals_len(&self) -> usize {
        self.pending_external_proposals_len
    }

    /// Clear all queued external action proposals (for recovery after a rejected prepare).
    pub fn clear_pending_external_proposals(&mut self) {
        self.pending_external_proposals_len = 0;
        self.frozen_external_proposals_len = 0;
    }

    /// Allocate a [BatchOutput] sized for the worst-case single-worker output of this kernel.
    #[cfg(feature = "alloc")]
    pub fn alloc_batch_output(&self, trace_enabled: bool) -> BatchOutput<'static> {
        let max_slots = self
            .config
            .max_agents
            .saturating_mul(usize::from(self.brain.num_channels()));
        BatchOutput::new_owned(
            max_slots,
            if trace_enabled { max_slots } else { 0 },
            trace_enabled,
        )
    }

    /// Inspect all Stage 3/4 arbitration verdicts staged in `prepared` before calling
    /// [Kernel::publish_commit].
    pub fn prepared_verdicts<'a>(
        &'a self,
        prepared: &PreparedCommit,
    ) -> Result<impl ExactSizeIterator<Item = PreparedProposalVerdict> + 'a, KrisixError> {
        if self.planned_tick != Some(prepared.tick)
            || self.plan_gen != prepared.plan_gen
            || self.prepare_gen != prepared.prepare_gen
        {
            return Err(KrisixError::InvalidInput);
        }
        Ok(self.local_winners[..self.staged_local_winners_len]
            .iter()
            .map(|w| PreparedProposalVerdict {
                agent: w.proposal.agent,
                channel: w.proposal.channel,
                action: w.proposal.action,
                target: w.proposal.target,
                accepted: w.accepted,
                is_same_pair_renewal: w.is_same_pair_renewal,
                preempted_mask: w.preempted_mask,
            }))
    }

    /// Look up the staged Stage 3/4 arbitration verdict for `(agent, channel)` in `O(log W)`
    /// before calling [Kernel::publish_commit].
    pub fn prepared_verdict(
        &self,
        prepared: &PreparedCommit,
        agent: AgentId,
        channel: ChannelId,
    ) -> Result<Option<PreparedProposalVerdict>, KrisixError> {
        if self.planned_tick != Some(prepared.tick)
            || self.plan_gen != prepared.plan_gen
            || self.prepare_gen != prepared.prepare_gen
        {
            return Err(KrisixError::InvalidInput);
        }
        let winners = &self.local_winners[..self.staged_local_winners_len];
        let Ok(pos) = winners.binary_search_by_key(&(agent, channel), |w| {
            (w.proposal.agent, w.proposal.channel)
        }) else {
            return Ok(None);
        };
        let w = winners[pos];
        Ok(Some(PreparedProposalVerdict {
            agent: w.proposal.agent,
            channel: w.proposal.channel,
            action: w.proposal.action,
            target: w.proposal.target,
            accepted: w.accepted,
            is_same_pair_renewal: w.is_same_pair_renewal,
            preempted_mask: w.preempted_mask,
        }))
    }

    /// Spawn a new live agent with stable `id` and `phase_slot`.
    pub fn spawn_agent(&mut self, id: AgentId, phase_slot: PhaseSlot) -> Result<(), KrisixError> {
        self.spawn_agent_with_cadence(id, phase_slot, self.brain.default_cadence_period())
    }

    /// Spawn a new live agent with an explicit positive cadence period.
    ///
    /// Fail-closed: duplicate IDs or full capacity leave `next_activation_id` and state intact.
    pub fn spawn_agent_with_cadence(
        &mut self,
        id: AgentId,
        phase_slot: PhaseSlot,
        cadence_period: u32,
    ) -> Result<(), KrisixError> {
        if cadence_period == 0 {
            return Err(KrisixError::InvalidInput);
        }
        if self.live_agents >= self.config.max_agents {
            return Err(KrisixError::CapacityExceeded);
        }
        let next_act = self
            .next_activation_id
            .checked_add(1)
            .ok_or(KrisixError::CapacityExceeded)?;
        let activation = ActivationId(self.next_activation_id);
        let dense = self.live_agents;
        let new_len = id_map_insert(
            &mut self.id_map,
            self.live_agents,
            id,
            AgentIdx(dense as u32),
        )?;
        self.live_agents = new_len;
        self.next_activation_id = next_act;

        self.agents[dense] = AgentHeader {
            id,
            phase_slot,
            cadence_period,
            active_scope: self.brain.root_scope(),
            activation_id: activation,
            last_optional_tick: u64::MAX,
            sleeping: false,
        };
        bitset_set(&mut self.sleep_bits, dense, false);

        let ch = usize::from(self.brain.num_channels());
        for c in 0..ch {
            let flat = dense * ch + c;
            self.channels[flat] = None;
            self.exec_heap.remove(
                &mut self.exec_heap_nodes,
                &mut self.exec_heap_pos,
                flat as u32,
            );
        }

        let tr = self.brain.transient_slots().len();
        for (i, def) in self.brain.transient_slots().iter().enumerate() {
            self.transient_slots[dense * tr + i] = TransientSlotEntry {
                stamp: ActivationId(0),
                value: def.initial,
            };
        }

        let pe = self.brain.persistent_slots().len();
        for (i, def) in self.brain.persistent_slots().iter().enumerate() {
            self.persistent_slots[dense * pe + i] = def.initial;
        }

        let ac = self.brain.actions().len();
        self.cooldowns[dense * ac..(dense + 1) * ac].fill(Tick(0));

        let qp = self.brain.quota_pools().len();
        self.waiting_ages[dense * qp..(dense + 1) * qp].fill(0);

        self.planned_tick = None;
        Ok(())
    }

    /// Despawn `id` using dense `swap_remove`, releasing all executions and quota leases
    /// while preserving the relocated agent's `PhaseSlot`, cadence, and state (ADR-0002).
    pub fn despawn_agent(&mut self, id: AgentId) -> Result<(), KrisixError> {
        let Some(idx) = id_map_find(&self.id_map[..self.live_agents], id) else {
            return Err(KrisixError::InvalidInput);
        };
        let dense = idx.0 as usize;
        let last = self.live_agents - 1;
        let ch = usize::from(self.brain.num_channels());

        // Release all live executions, deadlines, and verified quota leases of the removed agent.
        for c in 0..ch {
            let flat = dense * ch + c;
            if let Some(exec) = self.channels[flat].take() {
                self.exec_heap.remove(
                    &mut self.exec_heap_nodes,
                    &mut self.exec_heap_pos,
                    flat as u32,
                );
                self.release_lease_if_matching(exec.lease_slot, exec.lease_id);
            }
        }

        let moved = if dense != last {
            let moved_id = self.agents[last].id;
            self.agents[dense] = self.agents[last];
            let moved_sleeping = bitset_get(&self.sleep_bits, last);
            bitset_set(&mut self.sleep_bits, dense, moved_sleeping);
            bitset_set(&mut self.sleep_bits, last, false);

            // Relocate channels and re-index execution deadline handles from `last` -> `dense`.
            for c in 0..ch {
                let src_flat = last * ch + c;
                let dst_flat = dense * ch + c;
                let moved_exec = self.channels[src_flat].take();
                self.exec_heap.remove(
                    &mut self.exec_heap_nodes,
                    &mut self.exec_heap_pos,
                    src_flat as u32,
                );
                self.channels[dst_flat] = moved_exec;
                if let Some(exec) = moved_exec
                    && let Some(dl) = exec.deadline
                {
                    let _ = self.exec_heap.upsert(
                        &mut self.exec_heap_nodes,
                        &mut self.exec_heap_pos,
                        DeadlineEntry {
                            deadline: dl,
                            handle: dst_flat as u32,
                            generation: exec.execution_id.0,
                        },
                    );
                }
            }

            let tr = self.brain.transient_slots().len();
            if tr > 0 {
                self.transient_slots
                    .copy_within(last * tr..(last + 1) * tr, dense * tr);
            }
            let pe = self.brain.persistent_slots().len();
            if pe > 0 {
                self.persistent_slots
                    .copy_within(last * pe..(last + 1) * pe, dense * pe);
            }
            let ac = self.brain.actions().len();
            if ac > 0 {
                self.cooldowns
                    .copy_within(last * ac..(last + 1) * ac, dense * ac);
            }
            let qp = self.brain.quota_pools().len();
            if qp > 0 {
                self.waiting_ages
                    .copy_within(last * qp..(last + 1) * qp, dense * qp);
            }
            Some((moved_id, AgentIdx(dense as u32)))
        } else {
            bitset_set(&mut self.sleep_bits, dense, false);
            None
        };

        let new_len = id_map_remove_and_rebind(&mut self.id_map, self.live_agents, id, moved)
            .ok_or(KrisixError::InvalidInput)?;
        self.live_agents = new_len;
        self.planned_tick = None;
        Ok(())
    }

    /// Put `agent` to sleep or wake it explicitly outside a tick.
    ///
    /// Invalidates any uncommitted [TickPlan] or [PreparedCommit], matching `spawn_agent` and
    /// `despawn_agent`.
    pub fn set_agent_sleep(&mut self, agent: AgentId, sleeping: bool) -> Result<(), KrisixError> {
        let Some(idx) = id_map_find(&self.id_map[..self.live_agents], agent) else {
            return Err(KrisixError::InvalidInput);
        };
        let dense = idx.0 as usize;
        self.agents[dense].sleeping = sleeping;
        bitset_set(&mut self.sleep_bits, dense, sleeping);
        self.planned_tick = None;
        Ok(())
    }

    /// Validate whether `feedback` matches a currently live execution (ADR-0002, ADR-0006).
    pub fn validate_feedback(&self, feedback: ActionFeedback) -> Result<(), KrisixError> {
        let Some(exec) = self.active_execution(feedback.key.agent, feedback.key.channel) else {
            return Err(KrisixError::StaleFeedback);
        };
        let idx = id_map_find(&self.id_map[..self.live_agents], feedback.key.agent)
            .ok_or(KrisixError::StaleFeedback)?;
        if self.agents[idx.0 as usize].activation_id != feedback.key.activation
            || exec.activation_id != feedback.key.activation
            || exec.execution_id != feedback.key.execution
        {
            return Err(KrisixError::StaleFeedback);
        }
        Ok(())
    }

    /// Queue a host [ActionFeedback] record (consumed atomically only on successful commit).
    pub fn push_feedback(&mut self, feedback: ActionFeedback) -> Result<(), KrisixError> {
        if self.pending_feedback_len >= self.pending_feedback.len() {
            return Err(KrisixError::MandatoryOverload);
        }
        self.pending_feedback[self.pending_feedback_len] = feedback;
        self.pending_feedback_len += 1;
        Ok(())
    }

    /// Queue a mandatory host event (consumed atomically only on successful commit).
    pub fn push_event(&mut self, event: AgentEvent) -> Result<(), KrisixError> {
        if self
            .pending_events_len
            .saturating_add(self.pending_invalidations_len)
            >= self.config.mandatory.max_events_and_invalidations as usize
            || self.pending_events_len >= self.pending_events.len()
        {
            return Err(KrisixError::MandatoryOverload);
        }
        self.pending_events[self.pending_events_len] = event;
        self.pending_events_len += 1;
        Ok(())
    }

    /// Queue a mandatory channel or agent invalidation (consumed only on successful commit).
    pub fn push_invalidation(&mut self, inv: AgentInvalidation) -> Result<(), KrisixError> {
        if self
            .pending_events_len
            .saturating_add(self.pending_invalidations_len)
            >= self.config.mandatory.max_events_and_invalidations as usize
            || self.pending_invalidations_len >= self.pending_invalidations.len()
        {
            return Err(KrisixError::MandatoryOverload);
        }
        self.pending_invalidations[self.pending_invalidations_len] = inv;
        self.pending_invalidations_len += 1;
        Ok(())
    }

    /// Queue a mandatory extension obligation (EQS/HTN timeout or invalidation).
    pub fn push_extension_mandatory(
        &mut self,
        item: ExtensionMandatoryItem,
    ) -> Result<(), KrisixError> {
        if self.pending_ext_mandatory_len >= self.pending_ext_mandatory.len() {
            return Err(KrisixError::MandatoryOverload);
        }
        self.pending_ext_mandatory[self.pending_ext_mandatory_len] = item;
        self.pending_ext_mandatory_len += 1;
        Ok(())
    }

    /// Queue an external action proposal (e.g., from M3 HTN or M2 reservation) into single commit.
    ///
    /// Validates static [crate::brain::ActionDef] invariants upfront so structurally invalid
    /// proposals never enter the pending queue or poison snapshots.
    pub fn push_external_proposal(&mut self, proposal: ActionProposal) -> Result<(), KrisixError> {
        self.validate_proposal_static(&proposal)?;
        if self.pending_external_proposals_len >= self.pending_external_proposals.len() {
            return Err(KrisixError::CapacityExceeded);
        }
        self.pending_external_proposals[self.pending_external_proposals_len] = proposal;
        self.pending_external_proposals_len += 1;
        Ok(())
    }

    /// Stage 0 & Stage 1: freeze world observations, validate feedback, admit all five mandatory
    /// classes before optional work, and build a deterministic worker partition list.
    ///
    /// On any error (`MandatoryOverload`, `UnhandledCompletion`, `InvalidInput`, `CapacityExceeded`),
    /// committed state, pending queues, trace sink, and stage digests remain untouched.
    pub fn plan_tick<W: WorldView + ?Sized, T: TraceSink + ?Sized>(
        &mut self,
        world: &W,
        tick: Tick,
        optional_budget: u32,
        trace: &mut T,
        mut digests: Option<&mut StageDigestBuffer<'_>>,
    ) -> Result<TickPlan, KrisixError> {
        if tick < self.min_next_tick {
            return Err(KrisixError::InvalidInput);
        }

        // Advance staging generation (invalidates previous uncommitted plan in O(1)).
        self.plan_gen = self.plan_gen.wrapping_add(1);
        if self.plan_gen == 0 {
            for ov in &mut *self.staged_overrides {
                ov.stamp = 0;
            }
            self.stage1_lease_released_gen.fill(0);
            self.plan_gen = 1;
        }
        let stamp = self.plan_gen;
        self.planned_tick = None;
        self.staged_next_activation_id = self.next_activation_id;
        self.staged_work_len = 0;
        self.staged_stale_feedback = 0;

        // Collect due execution deadlines and expiring leases WITHOUT mutating the heaps.
        let max_dl = self.config.mandatory.max_due_deadlines as usize;
        let due_exec_count = if max_dl == 0 {
            if self
                .exec_heap
                .peek_due(&self.exec_heap_nodes, tick)
                .is_some()
            {
                return Err(KrisixError::MandatoryOverload);
            }
            0
        } else {
            self.exec_heap.collect_due_readonly(
                &self.exec_heap_nodes,
                tick,
                &mut self.due_exec_scratch[..max_dl],
                &mut self.heap_walk_stack,
            )?
        };

        let max_ls = self.config.mandatory.max_expiring_leases as usize;
        let due_lease_count = if max_ls == 0 {
            if self
                .lease_heap
                .peek_due(&self.lease_heap_nodes, tick)
                .is_some()
            {
                return Err(KrisixError::MandatoryOverload);
            }
            0
        } else {
            self.lease_heap.collect_due_readonly(
                &self.lease_heap_nodes,
                tick,
                &mut self.due_lease_scratch[..max_ls],
                &mut self.heap_walk_stack,
            )?
        };

        // Enforce strict five-class mandatory admission accounting BEFORE wake coalescing.
        let mandatory_cap = self.config.mandatory.total_capacity()?;
        let c_fb = self.pending_feedback_len as u32;
        let c_ev = (self.pending_events_len + self.pending_invalidations_len) as u32;
        let c_dl = due_exec_count as u32;
        let c_ls = due_lease_count as u32;
        let c_ex = self.pending_ext_mandatory_len as u32;
        let total_mandatory = c_fb
            .checked_add(c_ev)
            .and_then(|v| v.checked_add(c_dl))
            .and_then(|v| v.checked_add(c_ls))
            .and_then(|v| v.checked_add(c_ex))
            .ok_or(KrisixError::MandatoryOverload)?;
        if c_fb > self.config.mandatory.max_feedback
            || c_ev > self.config.mandatory.max_events_and_invalidations
            || c_dl > self.config.mandatory.max_due_deadlines
            || c_ls > self.config.mandatory.max_expiring_leases
            || c_ex > self.config.mandatory.max_extension_mandatory
            || total_mandatory > mandatory_cap
        {
            return Err(KrisixError::MandatoryOverload);
        }

        // Canonicalize all Stage 0/1 input queues into scratch slices (host push-order invariant,
        // without mutating authoritative pending queues if Stage 1 fails!).
        let fb_len = self.pending_feedback_len;
        self.feedback_scratch[..fb_len].copy_from_slice(&self.pending_feedback[..fb_len]);
        self.feedback_scratch[..fb_len].sort_unstable_by(|a, b| {
            a.key
                .agent
                .cmp(&b.key.agent)
                .then_with(|| a.key.channel.cmp(&b.key.channel))
                .then_with(|| status_order_rank(a.status).cmp(&status_order_rank(b.status)))
                .then_with(|| a.key.activation.cmp(&b.key.activation))
                .then_with(|| a.key.execution.cmp(&b.key.execution))
        });

        let ev_len = self.pending_events_len;
        self.event_scratch[..ev_len].copy_from_slice(&self.pending_events[..ev_len]);
        self.event_scratch[..ev_len].sort_unstable_by(|a, b| {
            a.agent
                .cmp(&b.agent)
                .then_with(|| a.event_code.cmp(&b.event_code))
        });

        let inv_len = self.pending_invalidations_len;
        self.invalidation_scratch[..inv_len]
            .copy_from_slice(&self.pending_invalidations[..inv_len]);
        self.invalidation_scratch[..inv_len].sort_unstable_by(|a, b| {
            a.agent
                .cmp(&b.agent)
                .then_with(|| a.channel.cmp(&b.channel))
        });

        self.due_exec_scratch[..due_exec_count].sort_unstable_by(|a, b| {
            (a.deadline.0, a.generation, a.handle).cmp(&(b.deadline.0, b.generation, b.handle))
        });
        self.due_lease_scratch[..due_lease_count].sort_unstable_by(|a, b| {
            (a.deadline.0, a.generation, a.handle).cmp(&(b.deadline.0, b.generation, b.handle))
        });

        // Stage 0: Freeze & Validate feedback in canonical `(AgentId, ChannelId, status)` order.
        let mut work_len = 0usize;
        for fi in 0..fb_len {
            let fb = self.feedback_scratch[fi];
            if fb.key.channel.0 >= self.brain.num_channels() {
                self.staged_stale_feedback += 1;
                continue;
            }
            let Some(idx) = id_map_find(&self.id_map[..self.live_agents], fb.key.agent) else {
                self.staged_stale_feedback += 1;
                continue;
            };
            let dense = idx.0 as usize;
            let flat = self.channel_flat_index(dense, fb.key.channel);
            let Some(exec) = self.channels[flat] else {
                self.staged_stale_feedback += 1;
                continue;
            };
            let (eff_scope, eff_act, already_exited) =
                self.effective_agent_scope_and_exit(dense, stamp, fb.key.channel);
            if already_exited
                || eff_act != fb.key.activation
                || exec.activation_id != fb.key.activation
                || exec.execution_id != fb.key.execution
            {
                self.staged_stale_feedback += 1;
                continue;
            }
            match fb.status {
                TaskStatus::Running => {}
                TaskStatus::Success | TaskStatus::Failure => {
                    let reason = if fb.status == TaskStatus::Success {
                        ExitReason::Success
                    } else {
                        ExitReason::Failure
                    };
                    self.stage_channel_exit(dense, stamp, fb.key.channel, reason);
                    if exec.lease_slot != NO_LEASE_SLOT {
                        self.stage1_lease_released_gen[exec.lease_slot as usize] = stamp;
                    }
                    self.mark_mandatory_agent(dense, stamp, &mut work_len);
                    self.stage_completion_routing(
                        dense,
                        stamp,
                        eff_scope,
                        eff_act,
                        fb.key.channel,
                        exec.action,
                        fb.status,
                        world,
                    )?;
                }
            }
        }

        // Stage 1A: Expiring quota leases -> stage lease release + invalidate owning execution.
        for i in 0..due_lease_count {
            let entry = self.due_lease_scratch[i];
            let slot = entry.handle as usize;
            if slot >= self.leases.len() {
                continue;
            }
            let lease = self.leases[slot];
            if !lease.active || lease.lease_id != entry.generation || !lease.expires_at.is_due(tick)
            {
                continue;
            }
            self.stage1_lease_released_gen[slot] = stamp;
            if let Some(idx) = id_map_find(&self.id_map[..self.live_agents], lease.owner.agent) {
                let dense = idx.0 as usize;
                let flat = self.channel_flat_index(dense, lease.owner.channel);
                if let Some(exec) = self.channels[flat] {
                    let (_, _, exited) =
                        self.effective_agent_scope_and_exit(dense, stamp, lease.owner.channel);
                    if !exited && exec.execution_id == lease.owner.execution {
                        self.stage_channel_exit(
                            dense,
                            stamp,
                            lease.owner.channel,
                            ExitReason::Invalidated,
                        );
                        self.mark_mandatory_agent(dense, stamp, &mut work_len);
                    }
                }
            }
        }

        // Stage 1B: Due execution deadlines (including sleeping agents!).
        let num_ch = usize::from(self.brain.num_channels());
        for i in 0..due_exec_count {
            let entry = self.due_exec_scratch[i];
            let flat = entry.handle as usize;
            if flat >= self.channels.len() {
                continue;
            }
            let dense = flat / num_ch;
            let ch = ChannelId((flat % num_ch) as u8);
            if dense >= self.live_agents {
                continue;
            }
            let Some(exec) = self.channels[flat] else {
                continue;
            };
            if exec.execution_id.0 != entry.generation
                || !exec.deadline.is_some_and(|d| d.is_due(tick))
            {
                continue;
            }
            let (_, _, exited) = self.effective_agent_scope_and_exit(dense, stamp, ch);
            if !exited {
                self.stage_channel_exit(dense, stamp, ch, ExitReason::Invalidated);
                if exec.lease_slot != NO_LEASE_SLOT {
                    self.stage1_lease_released_gen[exec.lease_slot as usize] = stamp;
                }
                self.mark_mandatory_agent(dense, stamp, &mut work_len);
            }
        }

        // Stage 1C: Host invalidations (canonical order).
        for i in 0..inv_len {
            let inv = self.invalidation_scratch[i];
            let Some(idx) = id_map_find(&self.id_map[..self.live_agents], inv.agent) else {
                continue;
            };
            let dense = idx.0 as usize;
            self.mark_mandatory_agent(dense, stamp, &mut work_len);
            match inv.channel {
                Some(ch) if ch.0 < self.brain.num_channels() => {
                    let flat = self.channel_flat_index(dense, ch);
                    if let Some(exec) = self.channels[flat] {
                        let (_, _, exited) = self.effective_agent_scope_and_exit(dense, stamp, ch);
                        if !exited {
                            self.stage_channel_exit(dense, stamp, ch, ExitReason::Invalidated);
                            if exec.lease_slot != NO_LEASE_SLOT {
                                self.stage1_lease_released_gen[exec.lease_slot as usize] = stamp;
                            }
                        }
                    }
                }
                None => {
                    for c in 0..self.brain.num_channels() {
                        let ch = ChannelId(c);
                        let flat = self.channel_flat_index(dense, ch);
                        if let Some(exec) = self.channels[flat] {
                            let (_, _, exited) =
                                self.effective_agent_scope_and_exit(dense, stamp, ch);
                            if !exited {
                                self.stage_channel_exit(dense, stamp, ch, ExitReason::Invalidated);
                                if exec.lease_slot != NO_LEASE_SLOT {
                                    self.stage1_lease_released_gen[exec.lease_slot as usize] =
                                        stamp;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Stage 1D: Host events (`OnEvent` + follow-up `Always` ONLY, in canonical AgentId order).
        for i in 0..ev_len {
            let ev = self.event_scratch[i];
            let Some(idx) = id_map_find(&self.id_map[..self.live_agents], ev.agent) else {
                continue;
            };
            let dense = idx.0 as usize;
            self.mark_mandatory_agent(dense, stamp, &mut work_len);
            self.stage_transitions(
                dense,
                stamp,
                Some(ev.event_code),
                TransitionFilter::EventAndAlways,
                world,
            )?;
        }

        // Stage 1E: Extension mandatory obligations (wake agents).
        for i in 0..self.pending_ext_mandatory_len {
            let ext = self.pending_ext_mandatory[i];
            if let Some(idx) = id_map_find(&self.id_map[..self.live_agents], ext.agent) {
                self.mark_mandatory_agent(idx.0 as usize, stamp, &mut work_len);
            }
        }

        // Stage 1F: Select optional agents via exact SleepBitset + PhaseSlot cadence + fairness.
        let mut optional_selected = 0u32;
        if optional_budget > 0 && self.live_agents > 0 {
            let mut opt_cand_len = 0usize;
            let full_words = self.live_agents / 64;
            let rem_bits = self.live_agents % 64;
            let word_count = full_words + usize::from(rem_bits > 0);
            for w in 0..word_count {
                let valid_mask = if w < full_words {
                    u64::MAX
                } else {
                    (1u64 << rem_bits) - 1
                };
                // Skip 64 sleeping agents in one instruction.
                let mut awake_mask = (!self.sleep_bits[w]) & valid_mask;
                while awake_mask != 0 {
                    let bit = awake_mask.trailing_zeros() as usize;
                    awake_mask &= awake_mask - 1;
                    let dense = w * 64 + bit;
                    let ov = &self.staged_overrides[dense];
                    if ov.stamp == stamp && ov.woken_mandatory {
                        continue;
                    }
                    let agent = self.agents[dense];
                    if !phase_matches(tick, agent.phase_slot, agent.cadence_period) {
                        continue;
                    }
                    let wait_ticks = if agent.last_optional_tick == u64::MAX {
                        u64::MAX
                    } else {
                        tick.0.saturating_sub(agent.last_optional_tick)
                    };
                    self.optional_candidates[opt_cand_len] =
                        (wait_ticks, agent.id, AgentIdx(dense as u32));
                    opt_cand_len += 1;
                }
            }

            // Anti-starvation order: longest wait DESC, tie-break AgentId ASC (strict total order).
            // Partition in `O(N)` only when candidates exceed budget; when all fit, take all directly.
            let take = opt_cand_len.min(optional_budget as usize);
            if opt_cand_len > take && take > 0 {
                self.optional_candidates[..opt_cand_len]
                    .select_nth_unstable_by(take - 1, |a, b| {
                        b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
            }
            for i in 0..take {
                let (_, id, idx) = self.optional_candidates[i];
                let dense = idx.0 as usize;
                let ov = self.ensure_override(dense, stamp);
                let need_push = !ov.woken_mandatory && !ov.selected_optional;
                ov.selected_optional = true;
                if need_push {
                    self.work_list[work_len] = WorkItem {
                        agent_id: id,
                        agent_idx: idx,
                        is_mandatory: false,
                        is_optional: true,
                    };
                    work_len += 1;
                }
                optional_selected += 1;
            }
        }

        // Canonical `AgentId ASC` ordering in `O(W)` steady-state or `O(W log W)` without scanning sleepers.
        if !self.work_list[..work_len].is_sorted_by_key(|w| w.agent_id) {
            self.work_list[..work_len].sort_unstable_by_key(|w| w.agent_id);
        }

        // Single pass of conditional/slot/Always transitions in canonical `AgentId ASC` order.
        if !self.brain.transitions().is_empty() {
            for i in 0..work_len {
                let dense = self.work_list[i].agent_idx.0 as usize;
                self.stage_transitions(
                    dense,
                    stamp,
                    None,
                    TransitionFilter::ConditionAndAlways,
                    world,
                )?;
            }
        }

        // All fallible steps in `plan_tick` succeeded — now commit plan metadata, frozen queue
        // prefixes, traces & digests.
        self.staged_work_len = work_len;
        self.staged_mandatory_count = total_mandatory;
        self.staged_optional_count = optional_selected;
        self.frozen_feedback_len = fb_len;
        self.frozen_events_len = ev_len;
        self.frozen_invalidations_len = inv_len;
        self.frozen_ext_mandatory_len = self.pending_ext_mandatory_len;
        self.planned_tick = Some(tick);

        if trace.is_enabled() {
            for i in 0..work_len {
                trace.record(TraceEvent {
                    tick,
                    agent: self.work_list[i].agent_id,
                    stage_id: StageId::MandatoryInvalidations,
                });
            }
        }

        let record_digests = digests.is_some();
        if let Some(ref mut db) = digests {
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::FreezeValidate,
                digest: self.stage0_digest(tick, fb_len),
            });
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::MandatoryInvalidations,
                digest: self.stage1_digest(tick, stamp, work_len),
            });
        }

        Ok(TickPlan {
            tick,
            work_count: work_len,
            mandatory_count: total_mandatory,
            optional_count: optional_selected,
            stale_feedback_count: self.staged_stale_feedback,
            plan_gen: stamp,
            record_digests,
        })
    }

    /// Stage 2: purely read-only parallel batch evaluation over `range` of `plan.work_count`.
    ///
    /// Takes `&self` so callers may safely invoke disjoint ranges across `1..=N` worker threads
    /// in any order and write only into private [BatchOutput] slices.
    pub fn run_batch<W: WorldView + ?Sized>(
        &self,
        plan: &TickPlan,
        range: Range<usize>,
        world: &W,
        simd_mode: SimdMode,
        scoring_mode: ScoringMode,
        out: &mut BatchOutput<'_>,
    ) -> Result<(), KrisixError> {
        if self.planned_tick != Some(plan.tick) || self.plan_gen != plan.plan_gen {
            return Err(KrisixError::InvalidInput);
        }
        if range.start > range.end || range.end > self.staged_work_len {
            return Err(KrisixError::InvalidInput);
        }
        out.tick = plan.tick;
        out.plan_gen = plan.plan_gen;
        out.range_start = range.start;
        out.range_end = range.end;
        out.completed = false;
        out.proposal_len = 0;
        out.trace_len = 0;

        struct RunBatchKernel<'k, 'brain, 's, 'w, 'o, 'ob, W: WorldView + ?Sized> {
            kernel: &'k Kernel<'brain, 's>,
            plan: &'k TickPlan,
            work: &'k [WorkItem],
            world: &'w W,
            scoring_mode: ScoringMode,
            out: &'o mut BatchOutput<'ob>,
        }

        impl<W: WorldView + ?Sized> SimdDispatch for RunBatchKernel<'_, '_, '_, '_, '_, '_, W> {
            type Output = Result<(), KrisixError>;

            #[inline(always)]
            fn call<S: Simd>(self, s: S) -> Self::Output {
                let mut target_scratch = [TargetKey::None; 64];
                let kernel = self.kernel;
                let plan = self.plan;
                let num_ch = kernel.brain.num_channels();
                let ac_stride = kernel.brain.actions().len();

                for wi in self.work {
                    let dense = wi.agent_idx.0 as usize;
                    let ov = &kernel.staged_overrides[dense];
                    let eff_scope = if ov.stamp == plan.plan_gen && ov.scope_changed {
                        ov.new_scope
                    } else {
                        kernel.agents[dense].active_scope
                    };
                    let exited_mask = if ov.stamp == plan.plan_gen {
                        ov.exited_channel_mask
                    } else {
                        0
                    };

                    let scope_def = &kernel.brain.scopes()[usize::from(eff_scope.0)];
                    let scope_actions = scope_def
                        .actions
                        .slice(kernel.brain.scope_actions())
                        .ok_or(KrisixError::InvalidBrain)?;
                    let agent_cooldowns =
                        &kernel.cooldowns[dense * ac_stride..(dense + 1) * ac_stride];

                    for c in 0..num_ch {
                        let channel = ChannelId(c);
                        let flat = kernel.channel_flat_index(dense, channel);
                        let channel_exited = (exited_mask & (1u32 << c)) != 0;
                        let retained = if channel_exited {
                            None
                        } else {
                            kernel.channels[flat]
                        };
                        let incumbent = retained.map(|exec| ChannelIncumbent {
                            action: exec.action,
                            target: exec.target,
                        });
                        // Enforce `min_commit_ticks` during Stage 2 so blocked lower/equal-priority
                        // candidates cannot shadow incumbent lease renewals or higher-priority preemptions.
                        let commit_lock = retained.and_then(|exec| {
                            if plan.tick < exec.commit_until {
                                Some(CommitLock {
                                    action: exec.action,
                                    target: exec.target,
                                    priority: exec.priority,
                                })
                            } else {
                                None
                            }
                        });

                        let is_ready = |aid: ActionId| -> bool {
                            if plan.tick < agent_cooldowns[usize::from(aid.0)] {
                                return false;
                            }
                            if exited_mask != 0 {
                                let cd = kernel.brain.actions()[usize::from(aid.0)].cooldown_ticks;
                                if cd.0 > 0 {
                                    for ec in 0..num_ch {
                                        if (exited_mask & (1u32 << ec)) != 0
                                            && let Some(ex) = kernel.channels
                                                [kernel.channel_flat_index(dense, ChannelId(ec))]
                                            && ex.action == aid
                                        {
                                            return false;
                                        }
                                    }
                                }
                            }
                            true
                        };

                        let winner = score_channel_actions_with_simd(
                            s,
                            kernel.brain,
                            scope_actions,
                            channel,
                            wi.agent_id,
                            is_ready,
                            incumbent,
                            commit_lock,
                            self.world,
                            self.scoring_mode,
                            &mut target_scratch,
                        )?;

                        if let Some(cand) = winner {
                            let action_def = &kernel.brain.actions()[usize::from(cand.action.0)];
                            self.out.push_proposal(ActionProposal {
                                agent: wi.agent_id,
                                channel,
                                action: cand.action,
                                target: cand.target,
                                priority: action_def.priority,
                                resources: action_def.resources,
                                utility: cand.utility,
                                is_incumbent: cand.is_incumbent,
                                quota_pool: action_def.quota_pool,
                                quota_lease_ticks: action_def.quota_lease_ticks,
                            })?;
                            self.out.push_trace(TraceEvent {
                                tick: plan.tick,
                                agent: wi.agent_id,
                                stage_id: StageId::ReadOnlyProposals,
                            });
                        }
                    }
                }

                Ok(())
            }
        }

        dispatch_simd(
            SimdLevel::resolve(simd_mode),
            RunBatchKernel {
                kernel: self,
                plan,
                work: &self.work_list[range],
                world,
                scoring_mode,
                out,
            },
        )?;
        out.completed = true;
        Ok(())
    }

    /// Stages 3 & 4 (Prepare phase of the ADR-0007 joint publication barrier):
    /// validates all worker and external proposals, resolves per-agent channels and atomic
    /// `ResourceMask`s, arbitrates global `QuotaPool` leases (crediting self-preempted leases),
    /// and validates output capacities.
    ///
    /// Retryable on failure: uses an isolated `prepare_gen` so a failed `prepare_commit` (or
    /// sibling extension failure) never corrupts Stage 1 state or committed queues.
    pub fn prepare_commit(
        &mut self,
        plan: &TickPlan,
        batches: &[BatchOutput<'_>],
    ) -> Result<PreparedCommit, KrisixError> {
        if self.planned_tick != Some(plan.tick) || self.plan_gen != plan.plan_gen {
            return Err(KrisixError::InvalidInput);
        }
        let stamp = plan.plan_gen;
        let tick = plan.tick;

        // Fresh prepare generation isolates Stage 3/4 release marks from Stage 1's `plan_gen`.
        // Keep `prepare_gen` within `1..(1 << 62)` so bit 0 encodes released-free vs reassigned.
        self.prepare_gen = self.prepare_gen.wrapping_add(1);
        if self.prepare_gen == 0 || self.prepare_gen >= (1u64 << 62) {
            self.prepare_lease_released_gen.fill(0);
            self.prepare_gen = 1;
        }
        let prep_gen = self.prepare_gen;
        let prep_free_tag = prep_gen << 1;
        let prep_taken_tag = (prep_gen << 1) | 1;

        // Validate batch plan bindings, completion status, and exact disjoint coverage of
        // `0..self.staged_work_len` (zero allocations, independent of worker count or order).
        let mut covered_work = 0usize;
        for (bi, batch) in batches.iter().enumerate() {
            if batch.completed {
                if batch.tick != tick
                    || batch.plan_gen != stamp
                    || batch.range_start > batch.range_end
                    || batch.range_end > self.staged_work_len
                {
                    return Err(KrisixError::InvalidInput);
                }
                let span = batch.range_end - batch.range_start;
                if span > 0 {
                    covered_work = covered_work
                        .checked_add(span)
                        .ok_or(KrisixError::InvalidInput)?;
                    for other in &batches[..bi] {
                        if other.completed
                            && other.range_start < other.range_end
                            && !(batch.range_end <= other.range_start
                                || other.range_end <= batch.range_start)
                        {
                            return Err(KrisixError::InvalidInput);
                        }
                    }
                }
            } else if batch.proposal_len > 0 || batch.trace_len > 0 || batch.plan_gen != 0 {
                // Reject failed/partial `run_batch` outputs or stale uncompleted batches.
                return Err(KrisixError::InvalidInput);
            }
        }
        if self.staged_work_len > 0 && covered_work != self.staged_work_len {
            return Err(KrisixError::InvalidInput);
        }

        // Gather and strictly validate all worker and external proposals against bound `ActionDef`.
        let mut merged_len = 0usize;
        for batch in batches {
            for i in 0..batch.proposal_len {
                let p = batch.proposals[i];
                self.validate_proposal_against_brain(&p, false, tick, stamp)?;
                if merged_len >= self.merged_proposals.len() {
                    return Err(KrisixError::CapacityExceeded);
                }
                self.merged_proposals[merged_len] = p;
                merged_len += 1;
            }
        }
        let ext_prop_len = self.pending_external_proposals_len;
        for i in 0..ext_prop_len {
            let p = self.pending_external_proposals[i];
            self.validate_proposal_against_brain(&p, true, tick, stamp)?;
            if merged_len >= self.merged_proposals.len() {
                return Err(KrisixError::CapacityExceeded);
            }
            self.merged_proposals[merged_len] = p;
            merged_len += 1;
        }

        // Strict canonical sort independent of worker count, split boundaries, or completion order.
        let proposals = &mut self.merged_proposals[..merged_len];
        if !proposals
            .is_sorted_by(|a, b| a.agent.cmp(&b.agent).then_with(|| b.cmp_local(a)).is_le())
        {
            proposals.sort_unstable_by(|a, b| a.agent.cmp(&b.agent).then_with(|| b.cmp_local(a)));
        }

        let stage2_digest = if plan.record_digests {
            Self::hash_merged_proposals(tick, &self.merged_proposals[..merged_len])
        } else {
            [0u8; 32]
        };

        // Stage 3: Per-agent channel occupancy and indivisible `ResourceMask` arbitration.
        // Maintain `finalized_preempted_mask` (only non-quota wins!) separately from provisional
        // quota wins so a quota denial in Stage 4 can never expose overlapping `ResourceMask`s.
        let mut winners_len = 0usize;
        let mut quota_req_len = 0usize;
        let mut cursor = 0usize;
        let mut id_cursor = 0usize;
        let num_ch = self.brain.num_channels();
        let qp_stride = self.brain.quota_pools().len();

        while cursor < merged_len {
            let agent_id = self.merged_proposals[cursor].agent;
            let mut end = cursor + 1;
            while end < merged_len && self.merged_proposals[end].agent == agent_id {
                end += 1;
            }

            if let Some(idx) =
                id_map_find_monotonic(&self.id_map[..self.live_agents], &mut id_cursor, agent_id)
            {
                let dense = idx.0 as usize;
                let ov = &self.staged_overrides[dense];
                let exited_mask = if ov.stamp == stamp {
                    ov.exited_channel_mask
                } else {
                    0
                };

                let mut channel_decided_mask = 0u32;
                let mut accepted_resource_mask = 0u32;
                let mut finalized_preempted_mask = 0u32;

                for p_idx in cursor..end {
                    let prop = self.merged_proposals[p_idx];
                    let ch_bit = 1u32 << prop.channel.0;
                    if (channel_decided_mask & ch_bit) != 0 {
                        continue;
                    }
                    let flat = self.channel_flat_index(dense, prop.channel);
                    let retained_on_ch = if (exited_mask & ch_bit) != 0 {
                        None
                    } else {
                        self.channels[flat]
                    };

                    // Case A: Same `(action, target)` renewal of live execution on this channel.
                    if let Some(exec) = retained_on_ch
                        && exec.action == prop.action
                        && exec.target == prop.target
                    {
                        if (finalized_preempted_mask & ch_bit) != 0
                            || (accepted_resource_mask & prop.resources.0) != 0
                        {
                            continue;
                        }
                        let quota_key = prop.quota_pool.and_then(|pool_id| {
                            let pool_def = &self.brain.quota_pools()[usize::from(pool_id.0)];
                            lease_key_for_proposal(
                                pool_id,
                                pool_def.keyed_by_target_slot,
                                prop.target,
                            )
                            .map(|k| (pool_id, k))
                        });
                        if prop.quota_pool.is_some() && quota_key.is_none() {
                            continue;
                        }
                        channel_decided_mask |= ch_bit;
                        accepted_resource_mask |= prop.resources.0;

                        let renew_slot = if prop.quota_pool.is_some()
                            && exec.lease_slot != NO_LEASE_SLOT
                            && self.leases[exec.lease_slot as usize].active
                            && self.leases[exec.lease_slot as usize].lease_id == exec.lease_id
                            && self.stage1_lease_released_gen[exec.lease_slot as usize] != stamp
                        {
                            Some(exec.lease_slot)
                        } else {
                            None
                        };
                        let win_idx = winners_len;
                        self.local_winners[win_idx] = LocalWinner {
                            proposal: prop,
                            agent_idx: idx,
                            preempted_mask: 0,
                            is_same_pair_renewal: true,
                            accepted: quota_key.is_none(),
                            assigned_lease_slot: renew_slot.unwrap_or(NO_LEASE_SLOT),
                            assigned_lease_id: exec.lease_id,
                            assigned_lease_expires: Tick(0),
                        };
                        winners_len += 1;

                        if let Some((pool_id, key)) = quota_key {
                            let wait_age =
                                self.waiting_ages[dense * qp_stride + usize::from(pool_id.0)];
                            self.quota_requests[quota_req_len] = StagedQuotaRequest {
                                proposal_index: win_idx as u32,
                                agent_id,
                                agent_idx: idx,
                                channel: prop.channel,
                                action: prop.action,
                                target: prop.target,
                                priority: prop.priority,
                                waiting_age: wait_age,
                                utility: prop.utility,
                                key,
                                lease_ticks: prop.quota_lease_ticks,
                                renew_slot,
                            };
                            quota_req_len += 1;
                        }
                        continue;
                    }

                    // Case B: New execution or replacement.
                    if let Some(cur) = retained_on_ch
                        && tick < cur.commit_until
                        && prop.priority <= cur.priority
                    {
                        continue;
                    }

                    // Atomic ResourceMask check against already-accepted Stage 3 winners.
                    if (accepted_resource_mask & prop.resources.0) != 0 {
                        continue;
                    }

                    // Check ResourceMask overlap against retained executions on other channels,
                    // skipping ONLY channels finalized as preempted (never provisional quota wins!).
                    let mut preempt_mask = if retained_on_ch.is_some() { ch_bit } else { 0 };
                    let mut blocked = false;
                    for oc in 0..num_ch {
                        if oc == prop.channel.0 {
                            continue;
                        }
                        let o_bit = 1u32 << oc;
                        if (exited_mask & o_bit) != 0 || (finalized_preempted_mask & o_bit) != 0 {
                            continue;
                        }
                        if let Some(other_exec) =
                            self.channels[self.channel_flat_index(dense, ChannelId(oc))]
                            && (other_exec.resources.0 & prop.resources.0) != 0
                        {
                            if prop.priority > other_exec.priority {
                                preempt_mask |= o_bit;
                            } else {
                                blocked = true;
                                break;
                            }
                        }
                    }
                    if blocked {
                        continue;
                    }

                    let quota_key = if let Some(pool_id) = prop.quota_pool {
                        let pool_def = &self.brain.quota_pools()[usize::from(pool_id.0)];
                        let Some(k) = lease_key_for_proposal(
                            pool_id,
                            pool_def.keyed_by_target_slot,
                            prop.target,
                        ) else {
                            continue;
                        };
                        Some((pool_id, k))
                    } else {
                        None
                    };

                    channel_decided_mask |= ch_bit;
                    accepted_resource_mask |= prop.resources.0;
                    if quota_key.is_none() {
                        finalized_preempted_mask |= preempt_mask;
                    }

                    let win_idx = winners_len;
                    self.local_winners[win_idx] = LocalWinner {
                        proposal: prop,
                        agent_idx: idx,
                        preempted_mask: preempt_mask,
                        is_same_pair_renewal: false,
                        accepted: quota_key.is_none(),
                        assigned_lease_slot: NO_LEASE_SLOT,
                        assigned_lease_id: 0,
                        assigned_lease_expires: Tick(0),
                    };
                    winners_len += 1;

                    if let Some((pool_id, key)) = quota_key {
                        let wait_age =
                            self.waiting_ages[dense * qp_stride + usize::from(pool_id.0)];
                        self.quota_requests[quota_req_len] = StagedQuotaRequest {
                            proposal_index: win_idx as u32,
                            agent_id,
                            agent_idx: idx,
                            channel: prop.channel,
                            action: prop.action,
                            target: prop.target,
                            priority: prop.priority,
                            waiting_age: wait_age,
                            utility: prop.utility,
                            key,
                            lease_ticks: prop.quota_lease_ticks,
                            renew_slot: None,
                        };
                        quota_req_len += 1;
                    }
                }
            }
            cursor = end;
        }

        let stage3_digest = if plan.record_digests {
            Self::hash_local_winners(tick, &self.local_winners[..winners_len])
        } else {
            [0u8; 32]
        };

        // Stage 4: Global ordered `QuotaPool` arbitration (`O((L + Q) log(L + Q))`).
        // Mark leases released by finalized non-quota Stage 3 preemptions using `prep_gen`.
        if self.live_leases > 0 {
            for i in 0..winners_len {
                let w = self.local_winners[i];
                if w.accepted && w.preempted_mask != 0 {
                    let dense = w.agent_idx.0 as usize;
                    for c in 0..num_ch {
                        if (w.preempted_mask & (1u32 << c)) != 0
                            && let Some(exec) =
                                self.channels[self.channel_flat_index(dense, ChannelId(c))]
                            && exec.lease_slot != NO_LEASE_SLOT
                            && self.leases[exec.lease_slot as usize].active
                            && self.leases[exec.lease_slot as usize].lease_id == exec.lease_id
                        {
                            self.prepare_lease_released_gen[exec.lease_slot as usize] =
                                prep_free_tag;
                        }
                    }
                }
            }
        }

        let mut quotas_renewed = 0u32;
        let mut quotas_granted = 0u32;
        let mut quotas_denied = 0u32;

        if quota_req_len > 0 {
            // Pre-populate occupancy table with ALL surviving lease keys + ALL quota_request keys,
            // sort and coalesce ONCE (`O((L + Q) log(L + Q))`) so Stage 4 never uses O(N^2) shifts.
            let mut occ_len = 0usize;
            let mut surviving_lease_count = 0usize;
            for &slot_u32 in &self.active_lease_slots[..self.live_leases] {
                let slot = slot_u32 as usize;
                let lease = self.leases[slot];
                if lease.active
                    && self.stage1_lease_released_gen[slot] != stamp
                    && (self.prepare_lease_released_gen[slot] >> 1) != prep_gen
                {
                    surviving_lease_count += 1;
                    self.lease_occupancy_scratch[occ_len] = (lease.key, 1);
                    occ_len += 1;
                }
            }
            for i in 0..quota_req_len {
                self.lease_occupancy_scratch[occ_len] = (self.quota_requests[i].key, 0);
                occ_len += 1;
            }
            if occ_len > 1 {
                self.lease_occupancy_scratch[..occ_len].sort_unstable_by_key(|&(k, _)| k);
                let mut write = 0usize;
                for read in 1..occ_len {
                    if self.lease_occupancy_scratch[read].0 == self.lease_occupancy_scratch[write].0
                    {
                        self.lease_occupancy_scratch[write].1 +=
                            self.lease_occupancy_scratch[read].1;
                    } else {
                        write += 1;
                        self.lease_occupancy_scratch[write] = self.lease_occupancy_scratch[read];
                    }
                }
                occ_len = write + 1;
            }

            let mut staged_lease_id = self.next_lease_id;
            let mut free_scan_cursor = 0usize;

            // First process idempotent renewals (consume zero extra capacity).
            for i in 0..quota_req_len {
                let req = self.quota_requests[i];
                if let Some(slot) = req.renew_slot {
                    let expires = tick
                        .checked_add(req.lease_ticks)
                        .ok_or(KrisixError::InvalidInput)?;
                    let w = &mut self.local_winners[req.proposal_index as usize];
                    w.accepted = true;
                    w.assigned_lease_slot = slot;
                    w.assigned_lease_id = self.leases[slot as usize].lease_id;
                    w.assigned_lease_expires = expires;
                    quotas_renewed += 1;
                }
            }

            // Sort new quota requests in strict ADR-0005 arbitration order.
            self.quota_requests[..quota_req_len]
                .sort_unstable_by(StagedQuotaRequest::cmp_arbitration_order);

            for i in 0..quota_req_len {
                let req = self.quota_requests[i];
                if req.renew_slot.is_some() {
                    continue;
                }
                let win_idx = req.proposal_index as usize;
                let w_preempted = self.local_winners[win_idx].preempted_mask;
                let dense = req.agent_idx.0 as usize;

                // Credit any surviving leases on channels this requester itself would preempt (fixes
                // capacity = 1 / max_leases self-lockout and frees capacity for later requests).
                let mut self_freed_slots = [NO_LEASE_SLOT; 32];
                let mut self_freed_len = 0usize;
                let mut self_freed_same_key = 0u32;
                if w_preempted != 0 {
                    for c in 0..num_ch {
                        if (w_preempted & (1u32 << c)) != 0
                            && let Some(exec) =
                                self.channels[self.channel_flat_index(dense, ChannelId(c))]
                            && exec.lease_slot != NO_LEASE_SLOT
                        {
                            let s = exec.lease_slot as usize;
                            let lease = self.leases[s];
                            if lease.active
                                && lease.lease_id == exec.lease_id
                                && self.stage1_lease_released_gen[s] != stamp
                                && (self.prepare_lease_released_gen[s] >> 1) != prep_gen
                            {
                                self_freed_slots[self_freed_len] = exec.lease_slot;
                                self_freed_len += 1;
                                if lease.key == req.key {
                                    self_freed_same_key += 1;
                                }
                            }
                        }
                    }
                }

                let pool_cap = self.brain.quota_pools()[usize::from(req.key.pool.0)].capacity;
                let occ_pos = self.lease_occupancy_scratch[..occ_len]
                    .binary_search_by_key(&req.key, |e| e.0)
                    .expect("all request keys pre-inserted into occupancy table");
                let effective_used = self.lease_occupancy_scratch[occ_pos]
                    .1
                    .saturating_sub(self_freed_same_key);
                let effective_total = surviving_lease_count.saturating_sub(self_freed_len);

                if effective_used < pool_cap && effective_total < self.leases.len() {
                    let expires = tick
                        .checked_add(req.lease_ticks)
                        .ok_or(KrisixError::InvalidInput)?;

                    // Release requester's own preempted leases immediately in staged Stage 4 state
                    // and rewind `free_scan_cursor` so low freed slots are always visible to later
                    // requests without layout dependence.
                    for &freed_slot in &self_freed_slots[..self_freed_len] {
                        let fs = freed_slot as usize;
                        let fk = self.leases[fs].key;
                        self.prepare_lease_released_gen[fs] = prep_free_tag;
                        if fs < free_scan_cursor {
                            free_scan_cursor = fs;
                        }
                        if let Ok(fpos) = self.lease_occupancy_scratch[..occ_len]
                            .binary_search_by_key(&fk, |e| e.0)
                        {
                            self.lease_occupancy_scratch[fpos].1 =
                                self.lease_occupancy_scratch[fpos].1.saturating_sub(1);
                        }
                        surviving_lease_count = surviving_lease_count.saturating_sub(1);
                    }

                    // Allocate the lowest available free or released lease slot and mark it
                    // `prep_taken_tag` so it can never be double-assigned even after cursor rewind.
                    let mut chosen_slot = NO_LEASE_SLOT;
                    while free_scan_cursor < self.leases.len() {
                        let s = free_scan_cursor;
                        free_scan_cursor += 1;
                        let tag = self.prepare_lease_released_gen[s];
                        if tag != prep_taken_tag
                            && (!self.leases[s].active
                                || self.stage1_lease_released_gen[s] == stamp
                                || tag == prep_free_tag)
                        {
                            self.prepare_lease_released_gen[s] = prep_taken_tag;
                            chosen_slot = s as u32;
                            break;
                        }
                    }
                    if chosen_slot == NO_LEASE_SLOT {
                        return Err(KrisixError::CapacityExceeded);
                    }
                    let next_id = staged_lease_id;
                    staged_lease_id = staged_lease_id
                        .checked_add(1)
                        .ok_or(KrisixError::CapacityExceeded)?;

                    self.lease_occupancy_scratch[occ_pos].1 += 1;
                    surviving_lease_count += 1;

                    let w = &mut self.local_winners[win_idx];
                    w.accepted = true;
                    w.assigned_lease_slot = chosen_slot;
                    w.assigned_lease_id = next_id;
                    w.assigned_lease_expires = expires;
                    quotas_granted += 1;
                } else {
                    // Denied: provisional Stage 3 win does NOT commit (no mask, lease, or preemption).
                    let w = &mut self.local_winners[win_idx];
                    w.accepted = false;
                    quotas_denied += 1;
                }
            }
        }

        // Validate execution ID overflow, deadline arithmetic, and exact upper bound on events (`O(W)`).
        let mut new_exec_count = 0u64;
        let mut expected_events = 0usize;
        for i in 0..self.staged_work_len {
            let dense = self.work_list[i].agent_idx.0 as usize;
            let ov = &self.staged_overrides[dense];
            if ov.stamp == stamp {
                expected_events += ov.exited_channel_mask.count_ones() as usize;
            }
        }
        // Sort winners in canonical commit order now so we can compute exact per-agent union of
        // preempted channels without double counting and prepare Stage 4 digest deterministically.
        let winners_slice = &mut self.local_winners[..winners_len];
        if !winners_slice.is_sorted_by_key(|w| (w.proposal.agent, w.proposal.channel)) {
            winners_slice.sort_unstable_by_key(|w| (w.proposal.agent, w.proposal.channel));
        }
        let mut wi = 0usize;
        while wi < winners_len {
            let agent = self.local_winners[wi].proposal.agent;
            let mut agent_preempt_union = 0u32;
            while wi < winners_len && self.local_winners[wi].proposal.agent == agent {
                let w = self.local_winners[wi];
                if w.accepted && !w.is_same_pair_renewal {
                    let action = &self.brain.actions()[usize::from(w.proposal.action.0)];
                    if tick.checked_add(action.min_commit_ticks).is_none() {
                        return Err(KrisixError::InvalidInput);
                    }
                    if let Some(md) = action.max_duration_ticks
                        && tick.checked_add(md).is_none()
                    {
                        return Err(KrisixError::InvalidInput);
                    }
                    agent_preempt_union |= w.preempted_mask;
                    new_exec_count += 1;
                    expected_events += 1;
                }
                wi += 1;
            }
            expected_events += agent_preempt_union.count_ones() as usize;
        }
        if self.next_execution_id.checked_add(new_exec_count).is_none() {
            return Err(KrisixError::CapacityExceeded);
        }
        if expected_events > self.committed_events.len() {
            return Err(KrisixError::CapacityExceeded);
        }

        let stage4_digest = if plan.record_digests {
            Self::hash_stage4_verdicts(tick, &self.local_winners[..winners_len])
        } else {
            [0u8; 32]
        };
        self.staged_local_winners_len = winners_len;
        self.frozen_external_proposals_len = ext_prop_len;

        Ok(PreparedCommit {
            tick,
            plan_gen: stamp,
            prepare_gen: prep_gen,
            mandatory_count: self.staged_mandatory_count,
            optional_count: self.staged_optional_count,
            stale_feedback_count: self.staged_stale_feedback,
            quotas_granted,
            quotas_denied,
            quotas_renewed,
            expected_events,
            has_stage_digests: plan.record_digests,
            stage2_digest,
            stage3_digest,
            stage4_digest,
        })
    }

    /// Stages 5 & 6 (Infallible Publish phase of ADR-0007): installs all prepared state,
    /// updates deadline heaps, consumes frozen pending prefixes, flushes ordered traces, and
    /// exposes pure-data intents and canonical digest.
    ///
    /// # Panics
    ///
    /// Panics if `prepared` is stale (does not match the latest `plan_tick` and `prepare_commit`)
    /// or if `digests` is `Some(_)` when `plan_tick` was invoked with `digests: None`.
    pub fn publish_commit<T: TraceSink + ?Sized>(
        &mut self,
        prepared: PreparedCommit,
        batches: &[BatchOutput<'_>],
        trace: &mut T,
        mut digests: Option<&mut StageDigestBuffer<'_>>,
    ) -> TickCommitReport {
        assert!(
            self.planned_tick == Some(prepared.tick)
                && self.plan_gen == prepared.plan_gen
                && self.prepare_gen == prepared.prepare_gen,
            "stale PreparedCommit passed to publish_commit"
        );
        let stamp = prepared.plan_gen;
        let prep_gen = prepared.prepare_gen;
        let tick = prepared.tick;
        let num_ch = self.brain.num_channels();
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();

        if let Some(ref mut db) = digests {
            assert!(
                prepared.has_stage_digests,
                "pass Some(&mut StageDigestBuffer) to plan_tick before requesting stage digests in publish_commit"
            );
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::ReadOnlyProposals,
                digest: prepared.stage2_digest,
            });
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::ChannelAndResourceArbitration,
                digest: prepared.stage3_digest,
            });
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::GlobalQuotaArbitration,
                digest: prepared.stage4_digest,
            });
        }

        self.committed_events_len = 0;

        // 1. Release leases expired/invalidated in Stage 1 or released in Stage 3/4.
        let mut idx = 0usize;
        while idx < self.live_leases {
            let slot = self.active_lease_slots[idx] as usize;
            if self.stage1_lease_released_gen[slot] == stamp
                || (self.prepare_lease_released_gen[slot] >> 1) == prep_gen
            {
                self.release_lease_slot(slot as u32);
                // `release_lease_slot` compacts `active_lease_slots`, so re-check `idx`.
            } else {
                idx += 1;
            }
        }

        // 2. Apply Stage 1 exits, scope transitions, per-activation slot writes, wakeups,
        //    and optional tick stamps in canonical `AgentId ASC` order (`O(W)` — zero sleeper scan!).
        for wi_i in 0..self.staged_work_len {
            let wi = self.work_list[wi_i];
            let dense = wi.agent_idx.0 as usize;
            let ov = self.staged_overrides[dense];
            if ov.stamp != stamp {
                continue;
            }
            if ov.woken_mandatory && self.agents[dense].sleeping {
                self.agents[dense].sleeping = false;
                bitset_set(&mut self.sleep_bits, dense, false);
            }
            if ov.selected_optional {
                self.agents[dense].last_optional_tick = tick.0;
            }

            // Publish Stage 1 channel exits in ascending ChannelId order.
            for c in 0..num_ch {
                if (ov.exited_channel_mask & (1u32 << c)) != 0 {
                    let ch = ChannelId(c);
                    let flat = self.channel_flat_index(dense, ch);
                    if let Some(exec) = self.channels[flat].take() {
                        self.exec_heap.remove(
                            &mut self.exec_heap_nodes,
                            &mut self.exec_heap_pos,
                            flat as u32,
                        );
                        self.release_lease_if_matching(exec.lease_slot, exec.lease_id);
                        let cd = self.brain.actions()[usize::from(exec.action.0)].cooldown_ticks;
                        if cd.0 > 0
                            && let Some(until) = tick.checked_add(cd)
                        {
                            self.cooldowns[dense * ac_stride + usize::from(exec.action.0)] = until;
                        }
                        self.push_committed_event(IntentEvent::Exit(
                            exec.feedback_key(wi.agent_id, ch),
                            ov.exit_reasons[usize::from(c)],
                        ));
                    }
                }
            }

            // Apply staged scope transition(s), stamping each transition's transient writes with
            // its OWN activation so a subsequent transition invalidates earlier transient writes.
            if ov.scope_changed {
                self.agents[dense].active_scope = ov.new_scope;
                self.agents[dense].activation_id = ov.new_activation;
                for &(tr_idx, tr_act) in
                    &ov.applied_transitions[..usize::from(ov.applied_transition_len)]
                {
                    if let Some(tr) = self.brain.transitions().get(tr_idx as usize)
                        && let Some(writes) = tr.slot_writes.slice(self.brain.slot_writes())
                    {
                        let t_slice =
                            &mut self.transient_slots[dense * tr_stride..(dense + 1) * tr_stride];
                        let p_slice =
                            &mut self.persistent_slots[dense * pe_stride..(dense + 1) * pe_stride];
                        for &w in writes {
                            let _ = apply_slot_write(self.brain, tr_act, t_slice, p_slice, w);
                        }
                    }
                }
            }
        }
        self.next_activation_id = self.staged_next_activation_id;

        // 3. Apply Stage 3 & Stage 4 outcomes in canonical `(AgentId ASC, ChannelId ASC)` order
        //    using a two-phase per-agent commit: exit the union of all preempted old channels
        //    ONCE before installing any newly accepted executions (prevents cross-channel
        //    preemption from taking a newly installed channel on the same tick).
        let win_len = self.staged_local_winners_len;
        let mut max_assigned_lease_id = self.next_lease_id;
        let mut wi = 0usize;

        while wi < win_len {
            let agent = self.local_winners[wi].proposal.agent;
            let dense = self.local_winners[wi].agent_idx.0 as usize;
            let mut agent_end = wi + 1;
            while agent_end < win_len && self.local_winners[agent_end].proposal.agent == agent {
                agent_end += 1;
            }
            let agent_events_start = self.committed_events_len;

            // Phase 3A: Exit the union of preempted old channels once in `ChannelId ASC` order.
            let mut preempt_union = 0u32;
            for k in wi..agent_end {
                let w = self.local_winners[k];
                if w.accepted && !w.is_same_pair_renewal {
                    preempt_union |= w.preempted_mask;
                }
            }
            if preempt_union != 0 {
                for c in 0..num_ch {
                    if (preempt_union & (1u32 << c)) != 0 {
                        let ch = ChannelId(c);
                        let flat = self.channel_flat_index(dense, ch);
                        if let Some(old_exec) = self.channels[flat].take() {
                            self.exec_heap.remove(
                                &mut self.exec_heap_nodes,
                                &mut self.exec_heap_pos,
                                flat as u32,
                            );
                            self.release_lease_if_matching(old_exec.lease_slot, old_exec.lease_id);
                            let cd =
                                self.brain.actions()[usize::from(old_exec.action.0)].cooldown_ticks;
                            if cd.0 > 0
                                && let Some(until) = tick.checked_add(cd)
                            {
                                self.cooldowns
                                    [dense * ac_stride + usize::from(old_exec.action.0)] = until;
                            }
                            self.push_committed_event(IntentEvent::Exit(
                                old_exec.feedback_key(agent, ch),
                                ExitReason::Preempted,
                            ));
                        }
                    }
                }
            }

            // Phase 3B: Apply denials, renewals, and install all accepted new executions.
            for k in wi..agent_end {
                let w = self.local_winners[k];
                let prop = w.proposal;

                if !w.accepted {
                    if let Some(pool_id) = prop.quota_pool {
                        let slot = dense * qp_stride + usize::from(pool_id.0);
                        self.waiting_ages[slot] = self.waiting_ages[slot].saturating_add(1);
                    }
                    continue;
                }

                if let Some(pool_id) = prop.quota_pool {
                    let slot = dense * qp_stride + usize::from(pool_id.0);
                    self.waiting_ages[slot] = 0;
                }

                if w.is_same_pair_renewal {
                    if w.assigned_lease_slot != NO_LEASE_SLOT {
                        let lslot = w.assigned_lease_slot as usize;
                        if self.leases[lslot].active
                            && self.leases[lslot].lease_id == w.assigned_lease_id
                        {
                            // Idempotent renewal of existing lease.
                            self.leases[lslot].expires_at = w.assigned_lease_expires;
                            let _ = self.lease_heap.upsert(
                                &mut self.lease_heap_nodes,
                                &mut self.lease_heap_pos,
                                DeadlineEntry {
                                    deadline: w.assigned_lease_expires,
                                    handle: w.assigned_lease_slot,
                                    generation: self.leases[lslot].lease_id,
                                },
                            );
                        } else if let Some(pool_id) = prop.quota_pool {
                            // Renewal acquired a fresh lease slot (e.g. restored without lease).
                            let pool_def = &self.brain.quota_pools()[usize::from(pool_id.0)];
                            let key = lease_key_for_proposal(
                                pool_id,
                                pool_def.keyed_by_target_slot,
                                prop.target,
                            )
                            .unwrap();
                            let flat = self.channel_flat_index(dense, prop.channel);
                            if let Some(ref mut exec) = self.channels[flat] {
                                exec.lease_slot = w.assigned_lease_slot;
                                exec.lease_id = w.assigned_lease_id;
                                let owner = exec.feedback_key(prop.agent, prop.channel);
                                self.install_lease_slot(
                                    w.assigned_lease_slot,
                                    LeaseRecord {
                                        lease_id: w.assigned_lease_id,
                                        key,
                                        owner,
                                        expires_at: w.assigned_lease_expires,
                                        active: true,
                                    },
                                );
                                if w.assigned_lease_id >= max_assigned_lease_id {
                                    max_assigned_lease_id = w.assigned_lease_id.saturating_add(1);
                                }
                            }
                        }
                    }
                    continue;
                }

                // Start the new execution with a fresh monotonic ExecutionId.
                let exec_id = ExecutionId(self.next_execution_id);
                self.next_execution_id += 1;
                let agent_hdr = self.agents[dense];
                let action_def = &self.brain.actions()[usize::from(prop.action.0)];
                let commit_until = tick
                    .checked_add(action_def.min_commit_ticks)
                    .unwrap_or(Tick(u64::MAX));
                let deadline = action_def
                    .max_duration_ticks
                    .and_then(|d| tick.checked_add(d));

                let new_exec = ActiveExecution {
                    execution_id: exec_id,
                    activation_id: agent_hdr.activation_id,
                    action: prop.action,
                    target: prop.target,
                    resources: prop.resources,
                    priority: prop.priority,
                    started_tick: tick,
                    commit_until,
                    deadline,
                    lease_slot: w.assigned_lease_slot,
                    lease_id: w.assigned_lease_id,
                    status: TaskStatus::Running,
                };

                let flat = self.channel_flat_index(dense, prop.channel);
                self.channels[flat] = Some(new_exec);
                if let Some(dl) = deadline {
                    let _ = self.exec_heap.upsert(
                        &mut self.exec_heap_nodes,
                        &mut self.exec_heap_pos,
                        DeadlineEntry {
                            deadline: dl,
                            handle: flat as u32,
                            generation: exec_id.0,
                        },
                    );
                }

                // Install newly granted global quota lease if any.
                if w.assigned_lease_slot != NO_LEASE_SLOT {
                    let pool_id = prop.quota_pool.unwrap();
                    let pool_def = &self.brain.quota_pools()[usize::from(pool_id.0)];
                    let key =
                        lease_key_for_proposal(pool_id, pool_def.keyed_by_target_slot, prop.target)
                            .unwrap();
                    self.install_lease_slot(
                        w.assigned_lease_slot,
                        LeaseRecord {
                            lease_id: w.assigned_lease_id,
                            key,
                            owner: new_exec.feedback_key(prop.agent, prop.channel),
                            expires_at: w.assigned_lease_expires,
                            active: true,
                        },
                    );
                    if w.assigned_lease_id >= max_assigned_lease_id {
                        max_assigned_lease_id = w.assigned_lease_id.saturating_add(1);
                    }
                }

                // Compute deterministic `EffectDelivery` scanning only this agent's events (`O(1)`).
                let delivery = match action_def.delivery {
                    ActionDeliveryPolicy::Continuous => EffectDelivery::Continuous,
                    ActionDeliveryPolicy::DeferredUntilSettlement => {
                        EffectDelivery::DeferredUntilSettlement
                    }
                    ActionDeliveryPolicy::DeduplicatedEdge => {
                        let ordinal = self.count_prior_matching_enter_edges(
                            agent_events_start,
                            prop.agent,
                            prop.action,
                            prop.target,
                        );
                        EffectDelivery::DeduplicatedEdge {
                            effect_id: EffectId::from_edge(
                                tick,
                                prop.agent,
                                agent_hdr.active_scope,
                                prop.action,
                                prop.target,
                                ordinal,
                            ),
                        }
                    }
                };
                self.push_committed_event(IntentEvent::Enter(
                    new_exec.intent_slot(prop.agent, prop.channel),
                    delivery,
                ));
            }
            wi = agent_end;
        }
        self.next_lease_id = max_assigned_lease_id;

        // 4. Consume ONLY the frozen prefix of each pending queue, preserving any async host
        //    inputs pushed after `plan_tick` / `prepare_commit` for the next tick.
        let taken_fb = self.frozen_feedback_len.min(self.pending_feedback_len);
        self.pending_feedback
            .copy_within(taken_fb..self.pending_feedback_len, 0);
        self.pending_feedback_len -= taken_fb;

        let taken_ev = self.frozen_events_len.min(self.pending_events_len);
        self.pending_events
            .copy_within(taken_ev..self.pending_events_len, 0);
        self.pending_events_len -= taken_ev;

        let taken_inv = self
            .frozen_invalidations_len
            .min(self.pending_invalidations_len);
        self.pending_invalidations
            .copy_within(taken_inv..self.pending_invalidations_len, 0);
        self.pending_invalidations_len -= taken_inv;

        let taken_em = self
            .frozen_ext_mandatory_len
            .min(self.pending_ext_mandatory_len);
        self.pending_ext_mandatory
            .copy_within(taken_em..self.pending_ext_mandatory_len, 0);
        self.pending_ext_mandatory_len -= taken_em;

        let taken_ep = self
            .frozen_external_proposals_len
            .min(self.pending_external_proposals_len);
        self.pending_external_proposals
            .copy_within(taken_ep..self.pending_external_proposals_len, 0);
        self.pending_external_proposals_len -= taken_ep;

        self.frozen_feedback_len = 0;
        self.frozen_events_len = 0;
        self.frozen_invalidations_len = 0;
        self.frozen_ext_mandatory_len = 0;
        self.frozen_external_proposals_len = 0;
        self.planned_tick = None;
        self.min_next_tick = Tick(tick.0.saturating_add(1));

        // 5. Stage 6: Incrementally maintain pure-data active IntentSlots in canonical
        //    `(AgentId ASC, ChannelId ASC)` in `O(active_slots + W_accepted)` steady state.
        let mut kept_len = 0usize;
        let mut id_cursor = 0usize;
        for i in 0..self.committed_slots_len {
            let prev = self.committed_slots[i];
            if let Some(idx) = id_map_find_monotonic(
                &self.id_map[..self.live_agents],
                &mut id_cursor,
                prev.key.agent,
            ) {
                let flat = self.channel_flat_index(idx.0 as usize, prev.key.channel);
                if let Some(exec) = self.channels[flat] {
                    self.committed_slots[kept_len] =
                        exec.intent_slot(prev.key.agent, prev.key.channel);
                    kept_len += 1;
                }
            }
        }
        let mut total_slots = kept_len;
        let mut kept_cursor = 0usize;
        for i in 0..self.staged_local_winners_len {
            let w = self.local_winners[i];
            if !w.accepted || w.is_same_pair_renewal {
                continue;
            }
            let key = (w.proposal.agent, w.proposal.channel);
            let mut found = false;
            if kept_cursor < kept_len {
                let ck = (
                    self.committed_slots[kept_cursor].key.agent,
                    self.committed_slots[kept_cursor].key.channel,
                );
                if ck == key {
                    found = true;
                    kept_cursor += 1;
                } else if ck < key {
                    let next = kept_cursor + 1;
                    if next < kept_len {
                        let nk = (
                            self.committed_slots[next].key.agent,
                            self.committed_slots[next].key.channel,
                        );
                        if nk == key {
                            found = true;
                            kept_cursor = next + 1;
                        } else if nk < key {
                            match self.committed_slots[next + 1..kept_len]
                                .binary_search_by_key(&key, |s| (s.key.agent, s.key.channel))
                            {
                                Ok(rel) => {
                                    found = true;
                                    kept_cursor = next + 1 + rel + 1;
                                }
                                Err(rel) => {
                                    kept_cursor = next + 1 + rel;
                                }
                            }
                        } else {
                            kept_cursor = next;
                        }
                    } else {
                        kept_cursor = kept_len;
                    }
                }
            }
            if !found {
                let dense = w.agent_idx.0 as usize;
                let flat = self.channel_flat_index(dense, w.proposal.channel);
                if let Some(exec) = self.channels[flat] {
                    self.committed_slots[total_slots] =
                        exec.intent_slot(w.proposal.agent, w.proposal.channel);
                    total_slots += 1;
                }
            }
        }
        if total_slots > kept_len
            && !self.committed_slots[..total_slots]
                .is_sorted_by_key(|s| (s.key.agent, s.key.channel))
        {
            self.committed_slots[..total_slots]
                .sort_unstable_by_key(|s| (s.key.agent, s.key.channel));
        }
        self.committed_slots_len = total_slots;

        // 6. Flush observational worker traces in canonical order ONLY when enabled (`TraceOff == On`).
        if trace.is_enabled() {
            let mut tlen = 0usize;
            for batch in batches {
                for i in 0..batch.trace_len {
                    if tlen < self.trace_scratch.len() {
                        self.trace_scratch[tlen] = batch.traces[i];
                        tlen += 1;
                    }
                }
            }
            self.trace_scratch[..tlen].sort_unstable_by(|a, b| {
                a.0.agent
                    .cmp(&b.0.agent)
                    .then_with(|| a.0.stage_id.cmp(&b.0.stage_id))
                    .then_with(|| a.1.cmp(&b.1))
            });
            for i in 0..tlen {
                trace.record(self.trace_scratch[i].0);
            }
            for i in 0..self.staged_work_len {
                trace.record(TraceEvent {
                    tick,
                    agent: self.work_list[i].agent_id,
                    stage_id: StageId::AtomicCommit,
                });
            }
        }

        let final_digest = if let Some(ref mut db) = digests {
            let d = self.canonical_digest();
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::AtomicCommit,
                digest: d,
            });
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::IntentPublication,
                digest: self.stage6_digest(tick),
            });
            Some(d)
        } else {
            None
        };

        TickCommitReport {
            tick,
            mandatory_count: prepared.mandatory_count,
            optional_count: prepared.optional_count,
            stale_feedback_count: prepared.stale_feedback_count,
            quotas_granted: prepared.quotas_granted,
            quotas_denied: prepared.quotas_denied,
            quotas_renewed: prepared.quotas_renewed,
            event_count: self.committed_events_len,
            canonical_digest: final_digest,
        }
    }

    /// Convenience single-participant commit executing `prepare_commit` then `publish_commit`.
    pub fn commit_tick<T: TraceSink + ?Sized>(
        &mut self,
        plan: &TickPlan,
        batches: &[BatchOutput<'_>],
        trace: &mut T,
        digests: Option<&mut StageDigestBuffer<'_>>,
    ) -> Result<TickCommitReport, KrisixError> {
        if digests.is_some() && !plan.record_digests {
            return Err(KrisixError::InvalidInput);
        }
        let prepared = self.prepare_commit(plan, batches)?;
        Ok(self.publish_commit(prepared, batches, trace, digests))
    }

    /// Convenience serial tick (`plan_tick` -> single `run_batch` -> `commit_tick`).
    #[allow(clippy::too_many_arguments)]
    pub fn tick_all<W: WorldView + ?Sized, T: TraceSink + ?Sized>(
        &mut self,
        world: &W,
        tick: Tick,
        optional_budget: u32,
        simd_mode: SimdMode,
        scoring_mode: ScoringMode,
        batch_out: &mut BatchOutput<'_>,
        trace: &mut T,
        mut digests: Option<&mut StageDigestBuffer<'_>>,
    ) -> Result<TickCommitReport, KrisixError> {
        let plan = self.plan_tick(world, tick, optional_budget, trace, digests.as_deref_mut())?;
        batch_out.clear(trace.is_enabled());
        self.run_batch(
            &plan,
            0..plan.work_count,
            world,
            simd_mode,
            scoring_mode,
            batch_out,
        )?;
        let prepared = self.prepare_commit(&plan, core::slice::from_ref(batch_out))?;
        Ok(self.publish_commit(prepared, core::slice::from_ref(batch_out), trace, digests))
    }

    /// Compute canonical BLAKE3 digest of ALL authoritative M1 state in `O(N + L)` time (ADR-0008).
    ///
    /// Iterates strictly in canonical `AgentId ASC` and `lease_id ASC` order, completely
    /// independent of dense `AgentIdx`, heap layout, physical lease slots, or tracing.
    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"kernel.state.v1");
        h.update(&self.brain.hash());
        h.update(&self.min_next_tick.0.to_le_bytes());
        h.update(&self.next_activation_id.to_le_bytes());
        h.update(&self.next_execution_id.to_le_bytes());
        h.update(&self.next_lease_id.to_le_bytes());
        h.update(&(self.live_agents as u64).to_le_bytes());

        let num_ch = self.brain.num_channels();
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();

        for map_i in 0..self.live_agents {
            let entry = self.id_map[map_i];
            let dense = entry.idx.0 as usize;
            let a = self.agents[dense];
            h.update(&a.id.0.to_le_bytes());
            h.update(&a.phase_slot.0.to_le_bytes());
            h.update(&a.cadence_period.to_le_bytes());
            h.update(&a.active_scope.0.to_le_bytes());
            h.update(&a.activation_id.0.to_le_bytes());
            h.update(&a.last_optional_tick.to_le_bytes());
            h.update(&[u8::from(a.sleeping)]);

            let t_slice = &self.transient_slots[dense * tr_stride..(dense + 1) * tr_stride];
            for s_idx in 0..tr_stride {
                let val = read_transient_slot(self.brain, a.activation_id, t_slice, s_idx as u16)
                    .unwrap_or(SlotValue::Bool(false));
                val.hash_into(&mut h);
            }
            for &val in &self.persistent_slots[dense * pe_stride..(dense + 1) * pe_stride] {
                val.hash_into(&mut h);
            }
            for c in 0..num_ch {
                match self.channels[self.channel_flat_index(dense, ChannelId(c))] {
                    None => h.update(&[0]),
                    Some(exec) => {
                        h.update(&[1]);
                        h.update(&exec.execution_id.0.to_le_bytes());
                        h.update(&exec.activation_id.0.to_le_bytes());
                        h.update(&exec.action.0.to_le_bytes());
                        hash_target(exec.target, &mut h);
                        h.update(&exec.resources.0.to_le_bytes());
                        h.update(&exec.priority.to_le_bytes());
                        h.update(&exec.started_tick.0.to_le_bytes());
                        h.update(&exec.commit_until.0.to_le_bytes());
                        match exec.deadline {
                            None => h.update(&[0]),
                            Some(d) => {
                                h.update(&[1]);
                                h.update(&d.0.to_le_bytes());
                            }
                        }
                        h.update(&exec.lease_id.to_le_bytes());
                    }
                }
            }
            for &cd in &self.cooldowns[dense * ac_stride..(dense + 1) * ac_stride] {
                h.update(&cd.0.to_le_bytes());
            }
            for &age in &self.waiting_ages[dense * qp_stride..(dense + 1) * qp_stride] {
                h.update(&age.to_le_bytes());
            }
        }

        // Active leases hashed in `O(L)` linear time via `active_lease_slots` (`lease_id ASC`).
        h.update(&(self.live_leases as u64).to_le_bytes());
        for &slot in &self.active_lease_slots[..self.live_leases] {
            let lease = self.leases[slot as usize];
            h.update(&lease.lease_id.to_le_bytes());
            h.update(&lease.key.pool.0.to_le_bytes());
            match lease.key.slot {
                None => h.update(&[0]),
                Some(s) => {
                    h.update(&[1]);
                    h.update(&s.0.to_le_bytes());
                }
            }
            h.update(&lease.owner.agent.0.to_le_bytes());
            h.update(&lease.owner.activation.0.to_le_bytes());
            h.update(&[lease.owner.channel.0]);
            h.update(&lease.owner.execution.0.to_le_bytes());
            h.update(&lease.expires_at.0.to_le_bytes());
        }

        // Pending queues (authoritative until consumed by commit).
        h.update(&(self.pending_feedback_len as u64).to_le_bytes());
        for i in 0..self.pending_feedback_len {
            let fb = self.pending_feedback[i];
            h.update(&fb.key.agent.0.to_le_bytes());
            h.update(&fb.key.activation.0.to_le_bytes());
            h.update(&[fb.key.channel.0]);
            h.update(&fb.key.execution.0.to_le_bytes());
            h.update(&[fb.status as u8]);
        }
        h.update(&(self.pending_events_len as u64).to_le_bytes());
        for i in 0..self.pending_events_len {
            let ev = self.pending_events[i];
            h.update(&ev.agent.0.to_le_bytes());
            h.update(&ev.event_code.to_le_bytes());
        }
        h.update(&(self.pending_invalidations_len as u64).to_le_bytes());
        for i in 0..self.pending_invalidations_len {
            let inv = self.pending_invalidations[i];
            h.update(&inv.agent.0.to_le_bytes());
            match inv.channel {
                None => h.update(&[0]),
                Some(c) => h.update(&[1, c.0]),
            }
        }
        h.update(&(self.pending_ext_mandatory_len as u64).to_le_bytes());
        for i in 0..self.pending_ext_mandatory_len {
            let ex = self.pending_ext_mandatory[i];
            h.update(&ex.agent.0.to_le_bytes());
            h.update(&ex.tag.to_le_bytes());
        }
        h.update(&(self.pending_external_proposals_len as u64).to_le_bytes());
        for i in 0..self.pending_external_proposals_len {
            hash_proposal(&self.pending_external_proposals[i], &mut h);
        }

        // Committed events from the last committed tick (ADR-0008).
        h.update(&(self.committed_events_len as u64).to_le_bytes());
        for i in 0..self.committed_events_len {
            hash_intent_event(&self.committed_events[i], &mut h);
        }

        h.finalize()
    }

    /// Capture complete authoritative state into a preallocated [KrisixSnapshot] without allocating.
    pub fn capture_snapshot(&self, slot: &mut KrisixSnapshot<'_>) -> Result<(), KrisixError> {
        let num_ch = usize::from(self.brain.num_channels());
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();

        if self.live_agents > slot.agents.len()
            || self.live_agents * num_ch > slot.channels.len()
            || self.live_agents * tr_stride > slot.transient_slots.len()
            || self.live_agents * pe_stride > slot.persistent_slots.len()
            || self.live_agents * ac_stride > slot.cooldowns.len()
            || self.live_agents * qp_stride > slot.waiting_ages.len()
            || self.live_leases > slot.leases.len()
            || self.pending_feedback_len > slot.pending_feedback.len()
            || self.pending_events_len > slot.pending_events.len()
            || self.pending_invalidations_len > slot.pending_invalidations.len()
            || self.pending_ext_mandatory_len > slot.pending_ext_mandatory.len()
            || self.pending_external_proposals_len > slot.pending_external_proposals.len()
            || self.committed_events_len > slot.committed_events.len()
        {
            return Err(KrisixError::CapacityExceeded);
        }

        for (dst, entry) in self.id_map[..self.live_agents].iter().enumerate() {
            let src = entry.idx.0 as usize;
            slot.agents[dst] = self.agents[src];
            slot.channels[dst * num_ch..(dst + 1) * num_ch]
                .copy_from_slice(&self.channels[src * num_ch..(src + 1) * num_ch]);
            if tr_stride > 0 {
                let tr_defs = self.brain.transient_slots();
                let src_base = src * tr_stride;
                let dst_base = dst * tr_stride;
                let cur_act = self.agents[src].activation_id;
                for k in 0..tr_stride {
                    let entry = self.transient_slots[src_base + k];
                    slot.transient_slots[dst_base + k] = if entry.stamp == cur_act {
                        entry
                    } else {
                        TransientSlotEntry {
                            stamp: ActivationId(0),
                            value: tr_defs[k].initial,
                        }
                    };
                }
            }
            if pe_stride > 0 {
                slot.persistent_slots[dst * pe_stride..(dst + 1) * pe_stride].copy_from_slice(
                    &self.persistent_slots[src * pe_stride..(src + 1) * pe_stride],
                );
            }
            if ac_stride > 0 {
                slot.cooldowns[dst * ac_stride..(dst + 1) * ac_stride]
                    .copy_from_slice(&self.cooldowns[src * ac_stride..(src + 1) * ac_stride]);
            }
            if qp_stride > 0 {
                slot.waiting_ages[dst * qp_stride..(dst + 1) * qp_stride]
                    .copy_from_slice(&self.waiting_ages[src * qp_stride..(src + 1) * qp_stride]);
            }
        }

        // Capture active leases in canonical `lease_id ASC` order directly from `active_lease_slots`.
        for (dst, &lslot) in self.active_lease_slots[..self.live_leases]
            .iter()
            .enumerate()
        {
            slot.leases[dst] = self.leases[lslot as usize];
        }

        slot.pending_feedback[..self.pending_feedback_len]
            .copy_from_slice(&self.pending_feedback[..self.pending_feedback_len]);
        slot.pending_events[..self.pending_events_len]
            .copy_from_slice(&self.pending_events[..self.pending_events_len]);
        slot.pending_invalidations[..self.pending_invalidations_len]
            .copy_from_slice(&self.pending_invalidations[..self.pending_invalidations_len]);
        slot.pending_ext_mandatory[..self.pending_ext_mandatory_len]
            .copy_from_slice(&self.pending_ext_mandatory[..self.pending_ext_mandatory_len]);
        slot.pending_external_proposals[..self.pending_external_proposals_len].copy_from_slice(
            &self.pending_external_proposals[..self.pending_external_proposals_len],
        );
        slot.committed_events[..self.committed_events_len]
            .copy_from_slice(&self.committed_events[..self.committed_events_len]);

        slot.brain_hash = self.brain.hash();
        slot.min_next_tick = self.min_next_tick;
        slot.next_activation_id = self.next_activation_id;
        slot.next_execution_id = self.next_execution_id;
        slot.next_lease_id = self.next_lease_id;
        slot.num_channels = self.brain.num_channels();
        slot.transient_stride = tr_stride;
        slot.persistent_stride = pe_stride;
        slot.cooldown_stride = ac_stride;
        slot.waiting_age_stride = qp_stride;
        slot.agent_count = self.live_agents;
        slot.lease_count = self.live_leases;
        slot.pending_feedback_len = self.pending_feedback_len;
        slot.pending_events_len = self.pending_events_len;
        slot.pending_invalidations_len = self.pending_invalidations_len;
        slot.pending_ext_mandatory_len = self.pending_ext_mandatory_len;
        slot.pending_external_proposals_len = self.pending_external_proposals_len;
        slot.committed_events_len = self.committed_events_len;
        slot.canonical_digest = self.canonical_digest();
        slot.capture_gen = slot.capture_gen.wrapping_add(1).max(1);
        slot.valid = true;
        Ok(())
    }

    /// Validate phase of atomic restore (ADR-0007).
    ///
    /// Any error leaves live state and pending queues 100% untouched.
    pub fn prepare_restore(
        &self,
        slot: &KrisixSnapshot<'_>,
    ) -> Result<PreparedRestore, KrisixError> {
        if !slot.valid
            || slot.brain_hash != self.brain.hash()
            || slot.next_activation_id == 0
            || slot.next_execution_id == 0
            || slot.next_lease_id == 0
            || slot.num_channels != self.brain.num_channels()
            || slot.transient_stride != self.brain.transient_slots().len()
            || slot.persistent_stride != self.brain.persistent_slots().len()
            || slot.cooldown_stride != self.brain.actions().len()
            || slot.waiting_age_stride != self.brain.quota_pools().len()
            || slot.agent_count > self.config.max_agents
            || slot.lease_count > self.leases.len()
            || slot.pending_feedback_len > self.pending_feedback.len()
            || slot.pending_events_len > self.pending_events.len()
            || slot.pending_invalidations_len > self.pending_invalidations.len()
            || slot
                .pending_events_len
                .saturating_add(slot.pending_invalidations_len)
                > self.config.mandatory.max_events_and_invalidations as usize
            || slot.pending_ext_mandatory_len > self.pending_ext_mandatory.len()
            || slot.pending_external_proposals_len > self.pending_external_proposals.len()
            || slot.committed_events_len > self.committed_events.len()
        {
            return Err(KrisixError::RestoreFailed);
        }

        // Validate active leases FIRST (strictly ascending `lease_id`, valid pools/owners,
        // and exact per-`LeaseKey` capacity check using a stack bitset filter).
        let mut lease_key_bits = [0u64; 128];
        for i in 0..slot.lease_count {
            let l = slot.leases[i];
            if !l.active
                || l.lease_id == 0
                || l.lease_id >= slot.next_lease_id
                || l.owner.channel.0 >= self.brain.num_channels()
                || l.owner.activation.0 == 0
                || l.owner.activation.0 >= slot.next_activation_id
                || l.owner.execution.0 == 0
                || l.owner.execution.0 >= slot.next_execution_id
            {
                return Err(KrisixError::RestoreFailed);
            }
            if i > 0 && l.lease_id <= slot.leases[i - 1].lease_id {
                return Err(KrisixError::RestoreFailed);
            }
            let Some(pool_def) = self.brain.quota_pools().get(usize::from(l.key.pool.0)) else {
                return Err(KrisixError::RestoreFailed);
            };
            if l.key.slot.is_some() != pool_def.keyed_by_target_slot || pool_def.capacity == 0 {
                return Err(KrisixError::RestoreFailed);
            }
            let key_hash = u64::from(l.key.pool.0).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ l.key
                    .slot
                    .map_or(0, |s| u64::from(s.0).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            let bit = (key_hash as usize) & 8191;
            let word = bit >> 6;
            let mask = 1u64 << (bit & 63);
            if (lease_key_bits[word] & mask) != 0 {
                let mut seen = 0u32;
                for prev in &slot.leases[..i] {
                    if prev.key == l.key {
                        seen += 1;
                        if seen >= pool_def.capacity {
                            return Err(KrisixError::RestoreFailed);
                        }
                    }
                }
            } else {
                lease_key_bits[word] |= mask;
            }
        }

        let num_ch = usize::from(self.brain.num_channels());
        let tr_defs = self.brain.transient_slots();
        let pe_defs = self.brain.persistent_slots();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();
        let mut matched_leases = 0usize;
        let mut exec_id_bits = [0u64; 128];

        // Simultaneously verify all agent/channel/slot invariants AND recompute the exact
        // canonical BLAKE3 digest with zero allocation.
        let mut h = CanonicalHasher::new(b"kernel.state.v1");
        h.update(&slot.brain_hash);
        h.update(&slot.min_next_tick.0.to_le_bytes());
        h.update(&slot.next_activation_id.to_le_bytes());
        h.update(&slot.next_execution_id.to_le_bytes());
        h.update(&slot.next_lease_id.to_le_bytes());
        h.update(&(slot.agent_count as u64).to_le_bytes());

        for i in 0..slot.agent_count {
            let a = slot.agents[i];
            if i > 0 && a.id <= slot.agents[i - 1].id {
                return Err(KrisixError::RestoreFailed);
            }
            if a.cadence_period == 0
                || usize::from(a.active_scope.0) >= self.brain.scopes().len()
                || a.activation_id.0 == 0
                || a.activation_id.0 >= slot.next_activation_id
            {
                return Err(KrisixError::RestoreFailed);
            }
            h.update(&a.id.0.to_le_bytes());
            h.update(&a.phase_slot.0.to_le_bytes());
            h.update(&a.cadence_period.to_le_bytes());
            h.update(&a.active_scope.0.to_le_bytes());
            h.update(&a.activation_id.0.to_le_bytes());
            h.update(&a.last_optional_tick.to_le_bytes());
            h.update(&[u8::from(a.sleeping)]);

            for (k, def) in tr_defs.iter().enumerate() {
                let entry = slot.transient_slots[i * tr_defs.len() + k];
                if !entry.value.same_kind(def.initial) {
                    return Err(KrisixError::RestoreFailed);
                }
                if entry.stamp == ActivationId(0) {
                    if entry.value != def.initial {
                        return Err(KrisixError::RestoreFailed);
                    }
                    def.initial.hash_into(&mut h);
                } else if entry.stamp == a.activation_id {
                    entry.value.hash_into(&mut h);
                } else {
                    return Err(KrisixError::RestoreFailed);
                }
            }
            for (k, def) in pe_defs.iter().enumerate() {
                let val = slot.persistent_slots[i * pe_defs.len() + k];
                if !val.same_kind(def.initial) {
                    return Err(KrisixError::RestoreFailed);
                }
                val.hash_into(&mut h);
            }

            let mut used_resources = 0u32;
            for c in 0..num_ch {
                match slot.channels[i * num_ch + c] {
                    None => h.update(&[0]),
                    Some(exec) => {
                        let Some(def) = self.brain.actions().get(usize::from(exec.action.0)) else {
                            return Err(KrisixError::RestoreFailed);
                        };
                        if usize::from(def.channel.0) != c
                            || exec.resources != def.resources
                            || exec.priority != def.priority
                            || (used_resources & exec.resources.0) != 0
                            || exec.activation_id != a.activation_id
                            || exec.execution_id.0 == 0
                            || exec.execution_id.0 >= slot.next_execution_id
                            || exec.status != TaskStatus::Running
                            || def.targeted != (exec.target != TargetKey::None)
                        {
                            return Err(KrisixError::RestoreFailed);
                        }
                        used_resources |= exec.resources.0;

                        // Guarantee global `ExecutionId` uniqueness across all live executions.
                        let eid_hash = exec.execution_id.0.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        let bit = (eid_hash as usize) & 8191;
                        let word = bit >> 6;
                        let mask = 1u64 << (bit & 63);
                        if (exec_id_bits[word] & mask) != 0 {
                            for pi in 0..=i {
                                let pc_end = if pi == i { c } else { num_ch };
                                for pc in 0..pc_end {
                                    if let Some(prev_exec) = slot.channels[pi * num_ch + pc]
                                        && prev_exec.execution_id == exec.execution_id
                                    {
                                        return Err(KrisixError::RestoreFailed);
                                    }
                                }
                            }
                        } else {
                            exec_id_bits[word] |= mask;
                        }

                        if let Some(pool) = def.quota_pool {
                            if exec.lease_id == 0 {
                                return Err(KrisixError::RestoreFailed);
                            }
                            let pool_def = &self.brain.quota_pools()[usize::from(pool.0)];
                            let Some(expected_key) = lease_key_for_proposal(
                                pool,
                                pool_def.keyed_by_target_slot,
                                exec.target,
                            ) else {
                                return Err(KrisixError::RestoreFailed);
                            };
                            let Ok(lpos) = slot.leases[..slot.lease_count]
                                .binary_search_by_key(&exec.lease_id, |l| l.lease_id)
                            else {
                                return Err(KrisixError::RestoreFailed);
                            };
                            let lease = slot.leases[lpos];
                            if lease.key != expected_key
                                || lease.owner != exec.feedback_key(a.id, ChannelId(c as u8))
                            {
                                return Err(KrisixError::RestoreFailed);
                            }
                            matched_leases += 1;
                        } else if exec.lease_id != 0 {
                            return Err(KrisixError::RestoreFailed);
                        }

                        h.update(&[1]);
                        h.update(&exec.execution_id.0.to_le_bytes());
                        h.update(&exec.activation_id.0.to_le_bytes());
                        h.update(&exec.action.0.to_le_bytes());
                        hash_target(exec.target, &mut h);
                        h.update(&exec.resources.0.to_le_bytes());
                        h.update(&exec.priority.to_le_bytes());
                        h.update(&exec.started_tick.0.to_le_bytes());
                        h.update(&exec.commit_until.0.to_le_bytes());
                        match exec.deadline {
                            None => h.update(&[0]),
                            Some(d) => {
                                h.update(&[1]);
                                h.update(&d.0.to_le_bytes());
                            }
                        }
                        h.update(&exec.lease_id.to_le_bytes());
                    }
                }
            }
            for &cd in &slot.cooldowns[i * ac_stride..(i + 1) * ac_stride] {
                h.update(&cd.0.to_le_bytes());
            }
            for &age in &slot.waiting_ages[i * qp_stride..(i + 1) * qp_stride] {
                h.update(&age.to_le_bytes());
            }
        }
        if matched_leases != slot.lease_count {
            return Err(KrisixError::RestoreFailed);
        }

        h.update(&(slot.lease_count as u64).to_le_bytes());
        for lease in &slot.leases[..slot.lease_count] {
            h.update(&lease.lease_id.to_le_bytes());
            h.update(&lease.key.pool.0.to_le_bytes());
            match lease.key.slot {
                None => h.update(&[0]),
                Some(s) => {
                    h.update(&[1]);
                    h.update(&s.0.to_le_bytes());
                }
            }
            h.update(&lease.owner.agent.0.to_le_bytes());
            h.update(&lease.owner.activation.0.to_le_bytes());
            h.update(&[lease.owner.channel.0]);
            h.update(&lease.owner.execution.0.to_le_bytes());
            h.update(&lease.expires_at.0.to_le_bytes());
        }

        h.update(&(slot.pending_feedback_len as u64).to_le_bytes());
        for fb in &slot.pending_feedback[..slot.pending_feedback_len] {
            h.update(&fb.key.agent.0.to_le_bytes());
            h.update(&fb.key.activation.0.to_le_bytes());
            h.update(&[fb.key.channel.0]);
            h.update(&fb.key.execution.0.to_le_bytes());
            h.update(&[fb.status as u8]);
        }
        h.update(&(slot.pending_events_len as u64).to_le_bytes());
        for ev in &slot.pending_events[..slot.pending_events_len] {
            h.update(&ev.agent.0.to_le_bytes());
            h.update(&ev.event_code.to_le_bytes());
        }
        h.update(&(slot.pending_invalidations_len as u64).to_le_bytes());
        for inv in &slot.pending_invalidations[..slot.pending_invalidations_len] {
            if let Some(ch) = inv.channel
                && ch.0 >= self.brain.num_channels()
            {
                return Err(KrisixError::RestoreFailed);
            }
            h.update(&inv.agent.0.to_le_bytes());
            match inv.channel {
                None => h.update(&[0]),
                Some(c) => h.update(&[1, c.0]),
            }
        }
        h.update(&(slot.pending_ext_mandatory_len as u64).to_le_bytes());
        for ex in &slot.pending_ext_mandatory[..slot.pending_ext_mandatory_len] {
            h.update(&ex.agent.0.to_le_bytes());
            h.update(&ex.tag.to_le_bytes());
        }
        h.update(&(slot.pending_external_proposals_len as u64).to_le_bytes());
        for prop in &slot.pending_external_proposals[..slot.pending_external_proposals_len] {
            let Some(def) = self.brain.actions().get(usize::from(prop.action.0)) else {
                return Err(KrisixError::RestoreFailed);
            };
            if prop.channel != def.channel
                || prop.priority != def.priority
                || prop.resources != def.resources
                || prop.quota_pool != def.quota_pool
                || prop.quota_lease_ticks != def.quota_lease_ticks
                || (def.targeted && prop.target == TargetKey::None)
                || (!def.targeted && prop.target != TargetKey::None)
            {
                return Err(KrisixError::RestoreFailed);
            }
            hash_proposal(prop, &mut h);
        }
        h.update(&(slot.committed_events_len as u64).to_le_bytes());
        for ev in &slot.committed_events[..slot.committed_events_len] {
            hash_intent_event(ev, &mut h);
        }

        if h.finalize() != slot.canonical_digest {
            return Err(KrisixError::RestoreFailed);
        }

        Ok(PreparedRestore {
            capture_gen: slot.capture_gen,
            brain_hash: slot.brain_hash,
            min_next_tick: slot.min_next_tick,
            agent_count: slot.agent_count,
            lease_count: slot.lease_count,
            canonical_digest: slot.canonical_digest,
        })
    }

    /// Infallible publish phase of atomic restore (ADR-0007): installs validated snapshot state
    /// and deterministically rebuilds all derived indexes (`id_map`, `SleepBitset`, `active_lease_slots`,
    /// and deadline heaps).
    pub fn publish_restore(&mut self, slot: &KrisixSnapshot<'_>, prepared: PreparedRestore) {
        assert!(slot.valid, "invalid KrisixSnapshot");
        assert_eq!(prepared.capture_gen, slot.capture_gen);
        assert_eq!(prepared.brain_hash, slot.brain_hash);
        assert_eq!(prepared.agent_count, slot.agent_count);
        assert_eq!(prepared.lease_count, slot.lease_count);
        assert_eq!(prepared.canonical_digest, slot.canonical_digest);

        let num_ch = usize::from(self.brain.num_channels());
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();

        self.min_next_tick = slot.min_next_tick;
        self.next_activation_id = slot.next_activation_id;
        self.next_execution_id = slot.next_execution_id;
        self.next_lease_id = slot.next_lease_id;
        self.live_agents = slot.agent_count;
        self.live_leases = slot.lease_count;
        self.planned_tick = None;

        self.sleep_bits.fill(0);
        self.exec_heap.clear(&mut self.exec_heap_pos);
        self.lease_heap.clear(&mut self.lease_heap_pos);
        for lease in &mut *self.leases {
            lease.active = false;
        }

        for i in 0..slot.lease_count {
            let lease = slot.leases[i];
            self.leases[i] = lease;
            self.active_lease_slots[i] = i as u32;
            let _ = self.lease_heap.upsert(
                &mut self.lease_heap_nodes,
                &mut self.lease_heap_pos,
                DeadlineEntry {
                    deadline: lease.expires_at,
                    handle: i as u32,
                    generation: lease.lease_id,
                },
            );
        }

        self.committed_slots_len = 0;
        for i in 0..slot.agent_count {
            let hdr = slot.agents[i];
            self.agents[i] = hdr;
            self.id_map[i] = IdMapEntry {
                id: hdr.id,
                idx: AgentIdx(i as u32),
            };
            if hdr.sleeping {
                bitset_set(&mut self.sleep_bits, i, true);
            }
            for c in 0..num_ch {
                let flat = i * num_ch + c;
                let mut exec_opt = slot.channels[flat];
                if let Some(ref mut exec) = exec_opt {
                    exec.lease_slot = if exec.lease_id != 0 {
                        self.leases[..slot.lease_count]
                            .binary_search_by_key(&exec.lease_id, |l| l.lease_id)
                            .map(|pos| pos as u32)
                            .unwrap_or(NO_LEASE_SLOT)
                    } else {
                        NO_LEASE_SLOT
                    };
                    if let Some(dl) = exec.deadline {
                        let _ = self.exec_heap.upsert(
                            &mut self.exec_heap_nodes,
                            &mut self.exec_heap_pos,
                            DeadlineEntry {
                                deadline: dl,
                                handle: flat as u32,
                                generation: exec.execution_id.0,
                            },
                        );
                    }
                    self.committed_slots[self.committed_slots_len] =
                        exec.intent_slot(hdr.id, ChannelId(c as u8));
                    self.committed_slots_len += 1;
                }
                self.channels[flat] = exec_opt;
            }
            if tr_stride > 0 {
                self.transient_slots[i * tr_stride..(i + 1) * tr_stride]
                    .copy_from_slice(&slot.transient_slots[i * tr_stride..(i + 1) * tr_stride]);
            }
            if pe_stride > 0 {
                self.persistent_slots[i * pe_stride..(i + 1) * pe_stride]
                    .copy_from_slice(&slot.persistent_slots[i * pe_stride..(i + 1) * pe_stride]);
            }
            if ac_stride > 0 {
                self.cooldowns[i * ac_stride..(i + 1) * ac_stride]
                    .copy_from_slice(&slot.cooldowns[i * ac_stride..(i + 1) * ac_stride]);
            }
            if qp_stride > 0 {
                self.waiting_ages[i * qp_stride..(i + 1) * qp_stride]
                    .copy_from_slice(&slot.waiting_ages[i * qp_stride..(i + 1) * qp_stride]);
            }
        }

        self.pending_feedback_len = slot.pending_feedback_len;
        self.pending_feedback[..slot.pending_feedback_len]
            .copy_from_slice(&slot.pending_feedback[..slot.pending_feedback_len]);
        self.pending_events_len = slot.pending_events_len;
        self.pending_events[..slot.pending_events_len]
            .copy_from_slice(&slot.pending_events[..slot.pending_events_len]);
        self.pending_invalidations_len = slot.pending_invalidations_len;
        self.pending_invalidations[..slot.pending_invalidations_len]
            .copy_from_slice(&slot.pending_invalidations[..slot.pending_invalidations_len]);
        self.pending_ext_mandatory_len = slot.pending_ext_mandatory_len;
        self.pending_ext_mandatory[..slot.pending_ext_mandatory_len]
            .copy_from_slice(&slot.pending_ext_mandatory[..slot.pending_ext_mandatory_len]);
        self.pending_external_proposals_len = slot.pending_external_proposals_len;
        self.pending_external_proposals[..slot.pending_external_proposals_len].copy_from_slice(
            &slot.pending_external_proposals[..slot.pending_external_proposals_len],
        );

        self.committed_events_len = slot.committed_events_len;
        self.committed_events[..slot.committed_events_len]
            .copy_from_slice(&slot.committed_events[..slot.committed_events_len]);
    }

    /// Convenience single-participant restore (`prepare_restore` then `publish_restore`).
    pub fn restore_snapshot(&mut self, slot: &KrisixSnapshot<'_>) -> Result<(), KrisixError> {
        let prepared = self.prepare_restore(slot)?;
        self.publish_restore(slot, prepared);
        Ok(())
    }

    /// Construct a kernel over caller-provided `#![no_std]` buffers.
    ///
    /// Truncates every slice to its exact validated capacity and zeroes internal generation stamps
    /// so reused or oversized caller slices are completely safe.
    pub fn from_buffers(
        brain: &'b CompiledBrain<'b>,
        config: KernelConfig,
        buffers: KernelBuffers<'s>,
    ) -> Result<Self, KrisixError> {
        let req = KernelRequirements::compute(brain, config)?;
        if buffers.agents.len() < req.max_agents
            || buffers.id_map.len() < req.max_agents
            || buffers.sleep_bits.len() < req.sleep_words
            || buffers.channels.len() < req.channel_slots
            || buffers.transient_slots.len() < req.transient_slots
            || buffers.persistent_slots.len() < req.persistent_slots
            || buffers.cooldowns.len() < req.cooldown_slots
            || buffers.waiting_ages.len() < req.waiting_age_slots
            || buffers.leases.len() < req.max_leases
            || buffers.active_lease_slots.len() < req.max_leases
            || buffers.exec_heap_nodes.len() < req.channel_slots
            || buffers.exec_heap_pos.len() < req.channel_slots
            || buffers.lease_heap_nodes.len() < req.max_leases
            || buffers.lease_heap_pos.len() < req.max_leases
            || buffers.pending_feedback.len() < req.max_feedback
            || buffers.feedback_scratch.len() < req.max_feedback
            || buffers.pending_events.len() < req.max_events_and_invalidations
            || buffers.event_scratch.len() < req.max_events_and_invalidations
            || buffers.pending_invalidations.len() < req.max_events_and_invalidations
            || buffers.invalidation_scratch.len() < req.max_events_and_invalidations
            || buffers.pending_ext_mandatory.len() < req.max_extension_mandatory
            || buffers.pending_external_proposals.len() < req.max_external_proposals
            || buffers.committed_events.len() < req.max_committed_events
            || buffers.committed_slots.len() < req.channel_slots
            || buffers.staged_overrides.len() < req.max_agents
            || buffers.work_list.len() < req.max_agents
            || buffers.optional_candidates.len() < req.max_agents
            || buffers.due_exec_scratch.len() < req.max_due_deadlines
            || buffers.due_lease_scratch.len() < req.max_expiring_leases
            || buffers.heap_walk_stack.len() < req.heap_walk_stack
            || buffers.merged_proposals.len() < req.max_merged_proposals
            || buffers.local_winners.len() < req.max_merged_proposals
            || buffers.quota_requests.len() < req.max_merged_proposals
            || buffers.lease_occupancy_scratch.len() < req.lease_occupancy_scratch
            || buffers.stage1_lease_released_gen.len() < req.max_leases
            || buffers.prepare_lease_released_gen.len() < req.max_leases
            || buffers.trace_scratch.len() < req.trace_scratch
        {
            return Err(KrisixError::CapacityExceeded);
        }

        let sleep_bits = &mut buffers.sleep_bits[..req.sleep_words];
        let exec_heap_pos = &mut buffers.exec_heap_pos[..req.channel_slots];
        let lease_heap_pos = &mut buffers.lease_heap_pos[..req.max_leases];
        let leases = &mut buffers.leases[..req.max_leases];
        let staged_overrides = &mut buffers.staged_overrides[..req.max_agents];
        let stage1_rel = &mut buffers.stage1_lease_released_gen[..req.max_leases];
        let prep_rel = &mut buffers.prepare_lease_released_gen[..req.max_leases];

        sleep_bits.fill(0);
        exec_heap_pos.fill(NOT_IN_HEAP);
        lease_heap_pos.fill(NOT_IN_HEAP);
        for lease in leases.iter_mut() {
            lease.active = false;
        }
        for ov in staged_overrides.iter_mut() {
            ov.stamp = 0;
        }
        stage1_rel.fill(0);
        prep_rel.fill(0);

        Ok(Self {
            brain,
            config,
            min_next_tick: Tick(0),
            next_activation_id: 1,
            next_execution_id: 1,
            next_lease_id: 1,
            live_agents: 0,
            live_leases: 0,
            plan_gen: 0,
            prepare_gen: 0,
            planned_tick: None,
            staged_next_activation_id: 1,
            staged_mandatory_count: 0,
            staged_optional_count: 0,
            staged_stale_feedback: 0,
            staged_work_len: 0,
            staged_local_winners_len: 0,
            frozen_feedback_len: 0,
            frozen_events_len: 0,
            frozen_invalidations_len: 0,
            frozen_ext_mandatory_len: 0,
            frozen_external_proposals_len: 0,
            agents: MutBuf::borrowed(&mut buffers.agents[..req.max_agents]),
            id_map: MutBuf::borrowed(&mut buffers.id_map[..req.max_agents]),
            sleep_bits: MutBuf::borrowed(sleep_bits),
            channels: MutBuf::borrowed(&mut buffers.channels[..req.channel_slots]),
            transient_slots: MutBuf::borrowed(&mut buffers.transient_slots[..req.transient_slots]),
            persistent_slots: MutBuf::borrowed(
                &mut buffers.persistent_slots[..req.persistent_slots],
            ),
            cooldowns: MutBuf::borrowed(&mut buffers.cooldowns[..req.cooldown_slots]),
            waiting_ages: MutBuf::borrowed(&mut buffers.waiting_ages[..req.waiting_age_slots]),
            leases: MutBuf::borrowed(leases),
            active_lease_slots: MutBuf::borrowed(&mut buffers.active_lease_slots[..req.max_leases]),
            exec_heap: IndexedDeadlineHeap::new(),
            exec_heap_nodes: MutBuf::borrowed(&mut buffers.exec_heap_nodes[..req.channel_slots]),
            exec_heap_pos: MutBuf::borrowed(exec_heap_pos),
            lease_heap: IndexedDeadlineHeap::new(),
            lease_heap_nodes: MutBuf::borrowed(&mut buffers.lease_heap_nodes[..req.max_leases]),
            lease_heap_pos: MutBuf::borrowed(lease_heap_pos),
            pending_feedback: MutBuf::borrowed(&mut buffers.pending_feedback[..req.max_feedback]),
            pending_feedback_len: 0,
            feedback_scratch: MutBuf::borrowed(&mut buffers.feedback_scratch[..req.max_feedback]),
            pending_events: MutBuf::borrowed(
                &mut buffers.pending_events[..req.max_events_and_invalidations],
            ),
            pending_events_len: 0,
            event_scratch: MutBuf::borrowed(
                &mut buffers.event_scratch[..req.max_events_and_invalidations],
            ),
            pending_invalidations: MutBuf::borrowed(
                &mut buffers.pending_invalidations[..req.max_events_and_invalidations],
            ),
            pending_invalidations_len: 0,
            invalidation_scratch: MutBuf::borrowed(
                &mut buffers.invalidation_scratch[..req.max_events_and_invalidations],
            ),
            pending_ext_mandatory: MutBuf::borrowed(
                &mut buffers.pending_ext_mandatory[..req.max_extension_mandatory],
            ),
            pending_ext_mandatory_len: 0,
            pending_external_proposals: MutBuf::borrowed(
                &mut buffers.pending_external_proposals[..req.max_external_proposals],
            ),
            pending_external_proposals_len: 0,
            committed_events: MutBuf::borrowed(
                &mut buffers.committed_events[..req.max_committed_events],
            ),
            committed_events_len: 0,
            committed_slots: MutBuf::borrowed(&mut buffers.committed_slots[..req.channel_slots]),
            committed_slots_len: 0,
            staged_overrides: MutBuf::borrowed(staged_overrides),
            work_list: MutBuf::borrowed(&mut buffers.work_list[..req.max_agents]),
            optional_candidates: MutBuf::borrowed(
                &mut buffers.optional_candidates[..req.max_agents],
            ),
            due_exec_scratch: MutBuf::borrowed(
                &mut buffers.due_exec_scratch[..req.max_due_deadlines],
            ),
            due_lease_scratch: MutBuf::borrowed(
                &mut buffers.due_lease_scratch[..req.max_expiring_leases],
            ),
            heap_walk_stack: MutBuf::borrowed(&mut buffers.heap_walk_stack[..req.heap_walk_stack]),
            merged_proposals: MutBuf::borrowed(
                &mut buffers.merged_proposals[..req.max_merged_proposals],
            ),
            local_winners: MutBuf::borrowed(&mut buffers.local_winners[..req.max_merged_proposals]),
            quota_requests: MutBuf::borrowed(
                &mut buffers.quota_requests[..req.max_merged_proposals],
            ),
            lease_occupancy_scratch: MutBuf::borrowed(
                &mut buffers.lease_occupancy_scratch[..req.lease_occupancy_scratch],
            ),
            stage1_lease_released_gen: MutBuf::borrowed(stage1_rel),
            prepare_lease_released_gen: MutBuf::borrowed(prep_rel),
            trace_scratch: MutBuf::borrowed(&mut buffers.trace_scratch[..req.trace_scratch]),
        })
    }

    // ---- Internal helpers ----

    #[inline(always)]
    fn channel_flat_index(&self, dense_agent: usize, channel: ChannelId) -> usize {
        dense_agent * usize::from(self.brain.num_channels()) + usize::from(channel.0)
    }

    fn alloc_staged_activation_id(&mut self) -> Result<ActivationId, KrisixError> {
        let id = ActivationId(self.staged_next_activation_id);
        self.staged_next_activation_id = self
            .staged_next_activation_id
            .checked_add(1)
            .ok_or(KrisixError::CapacityExceeded)?;
        Ok(id)
    }

    fn install_lease_slot(&mut self, slot: u32, record: LeaseRecord) {
        let idx = slot as usize;
        let was_active = self.leases[idx].active;
        let old_id = self.leases[idx].lease_id;
        self.leases[idx] = record;
        if was_active
            && let Ok(pos) =
                self.active_lease_slots[..self.live_leases].binary_search_by_key(&old_id, |&s| {
                    if s == slot {
                        old_id
                    } else {
                        self.leases[s as usize].lease_id
                    }
                })
        {
            self.active_lease_slots
                .copy_within(pos + 1..self.live_leases, pos);
            self.live_leases -= 1;
        }
        // Insert `slot` into `active_lease_slots[..live_leases]` keeping `lease_id ASC` (`O(1)`
        // fast path since new `lease_id` is strictly larger than all active leases).
        let insert_pos = if self.live_leases == 0
            || self.leases[self.active_lease_slots[self.live_leases - 1] as usize].lease_id
                < record.lease_id
        {
            self.live_leases
        } else {
            self.active_lease_slots[..self.live_leases]
                .binary_search_by_key(&record.lease_id, |&s| self.leases[s as usize].lease_id)
                .unwrap_or_else(|p| p)
        };
        self.active_lease_slots
            .copy_within(insert_pos..self.live_leases, insert_pos + 1);
        self.active_lease_slots[insert_pos] = slot;
        self.live_leases += 1;

        let _ = self.lease_heap.upsert(
            &mut self.lease_heap_nodes,
            &mut self.lease_heap_pos,
            DeadlineEntry {
                deadline: record.expires_at,
                handle: slot,
                generation: record.lease_id,
            },
        );
    }

    fn release_lease_if_matching(&mut self, slot: u32, expected_lease_id: u64) {
        if slot == NO_LEASE_SLOT {
            return;
        }
        let idx = slot as usize;
        if idx < self.leases.len()
            && self.leases[idx].active
            && self.leases[idx].lease_id == expected_lease_id
        {
            self.release_lease_slot(slot);
        }
    }

    fn release_lease_slot(&mut self, slot: u32) {
        let idx = slot as usize;
        if idx < self.leases.len() && self.leases[idx].active {
            let lid = self.leases[idx].lease_id;
            if let Ok(pos) = self.active_lease_slots[..self.live_leases]
                .binary_search_by_key(&lid, |&s| self.leases[s as usize].lease_id)
            {
                self.active_lease_slots
                    .copy_within(pos + 1..self.live_leases, pos);
                self.live_leases -= 1;
            }
            self.leases[idx].active = false;
            self.lease_heap
                .remove(&mut self.lease_heap_nodes, &mut self.lease_heap_pos, slot);
        }
    }

    fn validate_proposal_static(&self, p: &ActionProposal) -> Result<(), KrisixError> {
        let Some(def) = self.brain.actions().get(usize::from(p.action.0)) else {
            return Err(KrisixError::InvalidInput);
        };
        if p.channel != def.channel
            || p.resources != def.resources
            || p.priority != def.priority
            || p.quota_pool != def.quota_pool
            || p.quota_lease_ticks != def.quota_lease_ticks
            || def.targeted != (p.target != TargetKey::None)
            || p.utility == crate::score::UtilityValue::ZERO
        {
            return Err(KrisixError::InvalidInput);
        }
        if let Some(pool_id) = p.quota_pool {
            let Some(pool_def) = self.brain.quota_pools().get(usize::from(pool_id.0)) else {
                return Err(KrisixError::InvalidInput);
            };
            if lease_key_for_proposal(pool_id, pool_def.keyed_by_target_slot, p.target).is_none() {
                return Err(KrisixError::InvalidInput);
            }
        }
        Ok(())
    }

    fn validate_proposal_against_brain(
        &self,
        p: &ActionProposal,
        is_external: bool,
        tick: Tick,
        stamp: u64,
    ) -> Result<(), KrisixError> {
        self.validate_proposal_static(p)?;
        if is_external && let Some(idx) = id_map_find(&self.id_map[..self.live_agents], p.agent) {
            let dense = idx.0 as usize;
            let ac_stride = self.brain.actions().len();
            if tick < self.cooldowns[dense * ac_stride + usize::from(p.action.0)] {
                return Err(KrisixError::InvalidInput);
            }
            let ov = &self.staged_overrides[dense];
            if ov.stamp == stamp && ov.exited_channel_mask != 0 {
                let cd = self.brain.actions()[usize::from(p.action.0)].cooldown_ticks;
                if cd.0 > 0 {
                    let num_ch = self.brain.num_channels();
                    for ec in 0..num_ch {
                        if (ov.exited_channel_mask & (1u32 << ec)) != 0
                            && let Some(ex) =
                                self.channels[self.channel_flat_index(dense, ChannelId(ec))]
                            && ex.action == p.action
                        {
                            return Err(KrisixError::InvalidInput);
                        }
                    }
                }
            }
            let (eff_scope, _, _) = self.effective_agent_scope_and_exit(dense, stamp, p.channel);
            let scope_acts = self.brain.scopes()[usize::from(eff_scope.0)]
                .actions
                .slice(self.brain.scope_actions())
                .ok_or(KrisixError::InvalidBrain)?;
            if !scope_acts.contains(&p.action) {
                return Err(KrisixError::InvalidInput);
            }
        }
        Ok(())
    }

    #[inline]
    fn ensure_override(&mut self, dense: usize, stamp: u64) -> &mut StagedAgentOverride {
        let ov = &mut self.staged_overrides[dense];
        if ov.stamp != stamp {
            // Only reset header fields (`exit_reasons` and `applied_transitions` are strictly
            // gated by `exited_channel_mask` and `applied_transition_len`), avoiding ~288 B of
            // cold array overwrites per active agent per tick.
            ov.stamp = stamp;
            ov.woken_mandatory = false;
            ov.selected_optional = false;
            ov.scope_changed = false;
            ov.new_scope = ScopeId(0);
            ov.new_activation = ActivationId(0);
            ov.exited_channel_mask = 0;
            ov.applied_transition_len = 0;
        }
        ov
    }

    fn mark_mandatory_agent(&mut self, dense: usize, stamp: u64, work_len: &mut usize) {
        let agent_id = self.agents[dense].id;
        let ov = self.ensure_override(dense, stamp);
        let need_push = !ov.woken_mandatory && !ov.selected_optional;
        ov.woken_mandatory = true;
        if need_push {
            self.work_list[*work_len] = WorkItem {
                agent_id,
                agent_idx: AgentIdx(dense as u32),
                is_mandatory: true,
                is_optional: false,
            };
            *work_len += 1;
        }
    }

    fn stage_channel_exit(&mut self, dense: usize, stamp: u64, ch: ChannelId, reason: ExitReason) {
        let ov = self.ensure_override(dense, stamp);
        let bit = 1u32 << ch.0;
        if (ov.exited_channel_mask & bit) == 0 {
            ov.exited_channel_mask |= bit;
            ov.exit_reasons[usize::from(ch.0)] = reason;
        }
    }

    fn effective_agent_scope_and_exit(
        &self,
        dense: usize,
        stamp: u64,
        ch: ChannelId,
    ) -> (ScopeId, ActivationId, bool) {
        let ov = &self.staged_overrides[dense];
        if ov.stamp == stamp {
            let scope = if ov.scope_changed {
                ov.new_scope
            } else {
                self.agents[dense].active_scope
            };
            let act = if ov.scope_changed {
                ov.new_activation
            } else {
                self.agents[dense].activation_id
            };
            let exited = (ov.exited_channel_mask & (1u32 << ch.0)) != 0;
            (scope, act, exited)
        } else {
            (
                self.agents[dense].active_scope,
                self.agents[dense].activation_id,
                false,
            )
        }
    }

    fn stage_scope_entry(
        &mut self,
        dense: usize,
        stamp: u64,
        to_scope: ScopeId,
        transition_idx: Option<u32>,
    ) -> Result<ActivationId, KrisixError> {
        let new_act = self.alloc_staged_activation_id()?;
        let num_ch = self.brain.num_channels();
        for c in 0..num_ch {
            let ch = ChannelId(c);
            let flat = self.channel_flat_index(dense, ch);
            if let Some(exec) = self.channels[flat] {
                let (_, _, already_exited) = self.effective_agent_scope_and_exit(dense, stamp, ch);
                if !already_exited {
                    self.stage_channel_exit(dense, stamp, ch, ExitReason::Invalidated);
                    if exec.lease_slot != NO_LEASE_SLOT {
                        self.stage1_lease_released_gen[exec.lease_slot as usize] = stamp;
                    }
                }
            }
        }
        let ov = self.ensure_override(dense, stamp);
        ov.scope_changed = true;
        ov.new_scope = to_scope;
        ov.new_activation = new_act;
        if let Some(tr_idx) = transition_idx {
            let slot = usize::from(ov.applied_transition_len);
            if slot >= MAX_STAGED_TRANSITIONS_PER_TICK {
                return Err(KrisixError::CapacityExceeded);
            }
            ov.applied_transitions[slot] = (tr_idx, new_act);
            ov.applied_transition_len += 1;
        }
        Ok(new_act)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_completion_routing<W: WorldView + ?Sized>(
        &mut self,
        dense: usize,
        stamp: u64,
        eff_scope: ScopeId,
        eff_act: ActivationId,
        channel: ChannelId,
        action: ActionId,
        status: TaskStatus,
        world: &W,
    ) -> Result<(), KrisixError> {
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let staged_slice = self.staged_transitions_slice(dense, stamp);
        let ctx = TransitionContext {
            agent: self.agents[dense].id,
            activation: eff_act,
            completion: Some((channel, action, status)),
            event_code: None,
            transient: &self.transient_slots[dense * tr_stride..(dense + 1) * tr_stride],
            persistent: &self.persistent_slots[dense * pe_stride..(dense + 1) * pe_stride],
            staged_transitions: staged_slice,
            world,
        };
        if let Some(tr) = select_best_transition(
            self.brain,
            eff_scope,
            &ctx,
            TransitionFilter::CompletionOnly,
        )? {
            let tr_idx = self.find_transition_index(&tr);
            self.stage_scope_entry(dense, stamp, tr.to, tr_idx)?;
            return Ok(());
        }

        let scope_def = &self.brain.scopes()[usize::from(eff_scope.0)];
        match scope_def.unhandled_completion {
            UnhandledCompletionPolicy::Stay => Ok(()),
            UnhandledCompletionPolicy::FailScope => {
                let target = scope_def
                    .failure_target
                    .or(scope_def.parent)
                    .ok_or(KrisixError::InvalidBrain)?;
                self.stage_scope_entry(dense, stamp, target, None)?;
                Ok(())
            }
            UnhandledCompletionPolicy::Fault => Err(KrisixError::UnhandledCompletion),
        }
    }

    fn stage_transitions<W: WorldView + ?Sized>(
        &mut self,
        dense: usize,
        stamp: u64,
        mut event_code: Option<u32>,
        filter: TransitionFilter,
        world: &W,
    ) -> Result<(), KrisixError> {
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let max_hops = self
            .brain
            .scopes()
            .len()
            .min(MAX_STAGED_TRANSITIONS_PER_TICK);
        let mut conditional_taken = false;

        for _ in 0..max_hops {
            let (eff_scope, eff_act, _) =
                self.effective_agent_scope_and_exit(dense, stamp, ChannelId(0));
            let staged_slice = self.staged_transitions_slice(dense, stamp);
            let ctx = TransitionContext {
                agent: self.agents[dense].id,
                activation: eff_act,
                completion: None,
                event_code,
                transient: &self.transient_slots[dense * tr_stride..(dense + 1) * tr_stride],
                persistent: &self.persistent_slots[dense * pe_stride..(dense + 1) * pe_stride],
                staged_transitions: staged_slice,
                world,
            };
            let Some(tr) = select_best_transition(self.brain, eff_scope, &ctx, filter)? else {
                break;
            };
            let is_always = matches!(tr.trigger, TransitionTrigger::Always);
            if !is_always && conditional_taken {
                break;
            }
            let tr_idx = self.find_transition_index(&tr);
            self.stage_scope_entry(dense, stamp, tr.to, tr_idx)?;
            event_code = None;
            if !is_always {
                conditional_taken = true;
            }
        }
        Ok(())
    }

    fn staged_transitions_slice(&self, dense: usize, stamp: u64) -> &[(u32, ActivationId)] {
        let ov = &self.staged_overrides[dense];
        if ov.stamp == stamp {
            &ov.applied_transitions[..usize::from(ov.applied_transition_len)]
        } else {
            &[]
        }
    }

    fn find_transition_index(&self, target: &TransitionDef) -> Option<u32> {
        self.brain
            .transitions()
            .iter()
            .position(|t| t == target)
            .map(|i| i as u32)
    }

    fn push_committed_event(&mut self, event: IntentEvent) {
        if self.committed_events_len < self.committed_events.len() {
            self.committed_events[self.committed_events_len] = event;
            self.committed_events_len += 1;
        }
    }

    fn count_prior_matching_enter_edges(
        &self,
        agent_events_start: usize,
        agent: AgentId,
        action: ActionId,
        target: TargetKey,
    ) -> u32 {
        let mut count = 0u32;
        for i in agent_events_start..self.committed_events_len {
            if let IntentEvent::Enter(slot, _) = self.committed_events[i]
                && slot.key.agent == agent
                && slot.action == action
                && slot.target == target
            {
                count += 1;
            }
        }
        count
    }

    // ---- Stage-specific canonical digest helpers (ADR-0003, ADR-0008) ----

    fn stage0_digest(&self, tick: Tick, fb_len: usize) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"stage.0.freeze.v1");
        h.update(&tick.0.to_le_bytes());
        h.update(&self.canonical_digest());
        h.update(&(fb_len as u64).to_le_bytes());
        for i in 0..fb_len {
            let fb = self.feedback_scratch[i];
            h.update(&fb.key.agent.0.to_le_bytes());
            h.update(&fb.key.activation.0.to_le_bytes());
            h.update(&[fb.key.channel.0, fb.status as u8]);
            h.update(&fb.key.execution.0.to_le_bytes());
        }
        h.update(&self.staged_stale_feedback.to_le_bytes());
        h.finalize()
    }

    fn stage1_digest(&self, tick: Tick, stamp: u64, work_len: usize) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"stage.1.mandatory.v1");
        h.update(&tick.0.to_le_bytes());
        h.update(&(work_len as u64).to_le_bytes());
        for i in 0..work_len {
            let wi = self.work_list[i];
            let ov = &self.staged_overrides[wi.agent_idx.0 as usize];
            h.update(&wi.agent_id.0.to_le_bytes());
            h.update(&[u8::from(wi.is_mandatory), u8::from(wi.is_optional)]);
            if ov.stamp == stamp {
                h.update(&[u8::from(ov.scope_changed)]);
                h.update(&ov.new_scope.0.to_le_bytes());
                h.update(&ov.new_activation.0.to_le_bytes());
                h.update(&ov.exited_channel_mask.to_le_bytes());
            }
        }
        h.finalize()
    }

    fn hash_merged_proposals(tick: Tick, proposals: &[ActionProposal]) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"stage.2.proposals.v1");
        h.update(&tick.0.to_le_bytes());
        h.update(&(proposals.len() as u64).to_le_bytes());
        for p in proposals {
            hash_proposal(p, &mut h);
        }
        h.finalize()
    }

    fn hash_local_winners(tick: Tick, winners: &[LocalWinner]) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"stage.3.local.v1");
        h.update(&tick.0.to_le_bytes());
        h.update(&(winners.len() as u64).to_le_bytes());
        for w in winners {
            hash_proposal(&w.proposal, &mut h);
            h.update(&w.preempted_mask.to_le_bytes());
            h.update(&[u8::from(w.is_same_pair_renewal), u8::from(w.accepted)]);
        }
        h.finalize()
    }

    fn hash_stage4_verdicts(tick: Tick, winners: &[LocalWinner]) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"stage.4.quota.v1");
        h.update(&tick.0.to_le_bytes());
        h.update(&(winners.len() as u64).to_le_bytes());
        for w in winners {
            h.update(&w.proposal.agent.0.to_le_bytes());
            h.update(&[w.proposal.channel.0, u8::from(w.accepted)]);
            h.update(&w.assigned_lease_id.to_le_bytes());
            h.update(&w.assigned_lease_expires.0.to_le_bytes());
        }
        h.finalize()
    }

    fn stage6_digest(&self, tick: Tick) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"stage.6.intents.v1");
        h.update(&tick.0.to_le_bytes());
        h.update(&(self.committed_slots_len as u64).to_le_bytes());
        for i in 0..self.committed_slots_len {
            let s = self.committed_slots[i];
            h.update(&s.key.agent.0.to_le_bytes());
            h.update(&s.key.activation.0.to_le_bytes());
            h.update(&[s.key.channel.0]);
            h.update(&s.key.execution.0.to_le_bytes());
            h.update(&s.action.0.to_le_bytes());
            hash_target(s.target, &mut h);
            h.update(&s.resources.0.to_le_bytes());
        }
        h.update(&(self.committed_events_len as u64).to_le_bytes());
        for i in 0..self.committed_events_len {
            hash_intent_event(&self.committed_events[i], &mut h);
        }
        h.finalize()
    }
}

#[inline(always)]
const fn status_order_rank(status: TaskStatus) -> u8 {
    match status {
        TaskStatus::Running => 0,
        TaskStatus::Success => 1,
        TaskStatus::Failure => 2,
    }
}

fn hash_proposal(p: &ActionProposal, h: &mut CanonicalHasher) {
    h.update(&p.agent.0.to_le_bytes());
    h.update(&[p.channel.0, u8::from(p.is_incumbent)]);
    h.update(&p.action.0.to_le_bytes());
    hash_target(p.target, h);
    h.update(&p.priority.to_le_bytes());
    h.update(&p.resources.0.to_le_bytes());
    h.update(&p.utility.to_bits().to_le_bytes());
    match p.quota_pool {
        None => h.update(&[0]),
        Some(pid) => {
            h.update(&[1]);
            h.update(&pid.0.to_le_bytes());
        }
    }
    h.update(&p.quota_lease_ticks.0.to_le_bytes());
}

fn hash_intent_event(ev: &IntentEvent, h: &mut CanonicalHasher) {
    match *ev {
        IntentEvent::Enter(slot, delivery) => {
            h.update(&[0]);
            h.update(&slot.key.agent.0.to_le_bytes());
            h.update(&slot.key.activation.0.to_le_bytes());
            h.update(&[slot.key.channel.0]);
            h.update(&slot.key.execution.0.to_le_bytes());
            h.update(&slot.action.0.to_le_bytes());
            hash_target(slot.target, h);
            h.update(&slot.resources.0.to_le_bytes());
            match delivery {
                EffectDelivery::Continuous => h.update(&[0]),
                EffectDelivery::DeduplicatedEdge { effect_id } => {
                    h.update(&[1]);
                    h.update(&effect_id.0.to_le_bytes());
                }
                EffectDelivery::DeferredUntilSettlement => h.update(&[2]),
            }
        }
        IntentEvent::Exit(key, reason) => {
            h.update(&[1]);
            h.update(&key.agent.0.to_le_bytes());
            h.update(&key.activation.0.to_le_bytes());
            h.update(&[key.channel.0, reason as u8]);
            h.update(&key.execution.0.to_le_bytes());
        }
    }
}

impl<'b, 's> SnapshotContract for Kernel<'b, 's> {
    type Snapshot = KrisixSnapshot<'s>;

    fn capture(&self, slot: &mut Self::Snapshot) -> Result<(), KrisixError> {
        self.capture_snapshot(slot)
    }

    fn restore(&mut self, slot: &Self::Snapshot) -> Result<(), KrisixError> {
        self.restore_snapshot(slot)
    }

    fn recycle(&mut self, slot: &mut Self::Snapshot) {
        slot.mark_recycled();
    }
}
