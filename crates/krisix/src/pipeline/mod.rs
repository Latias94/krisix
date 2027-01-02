//! Seven-stage single-commit pipeline: `plan_tick -> run_batch -> prepare_commit / publish_commit`.

mod arbitrate;
mod commit;
pub(crate) mod digest;
mod lifecycle;
mod plan;
mod query;
#[cfg(feature = "alloc")]
mod reload;
mod restore;

pub use crate::{scheduler::MandatoryLimits, snapshot::PreparedRestore};
use core::{
    ops::Range,
    sync::atomic::{AtomicU64, Ordering},
};

use verim::simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd};

use crate::{
    brain::{
        ActionDeliveryPolicy, CompiledBrain, SlotKey, SlotUpdate, SlotValue, TransitionTrigger,
    },
    buf::MutBuf,
    error::KrisixError,
    iaus::{
        self, AGENT_CACHE_LEN, ActionWeightOverlay, AgentInputCache, ChannelIncumbent, CommitLock,
        MAX_TOP_K, ScoredCandidate, ScoringMode, SelectionPolicy, TopKBuffer,
        score_channel_actions_with_simd,
    },
    identity::{
        ActionId, ActivationId, AgentId, AgentIdx, ChannelId, ExecutionId, GroupId, PhaseSlot,
        ScopeId, TargetKey,
    },
    intent::{
        ActionFeedback, EffectDelivery, EffectId, ExitReason, FeedbackKey, IntentEvent, IntentSlot,
        TaskStatus, UnhandledCompletionPolicy,
    },
    quota::{ActionProposal, LeaseKey, LeaseRecord, StagedQuotaRequest, lease_key_for_proposal},
    scheduler::{
        AgentEvent, AgentInvalidation, DeadlineEntry, ExtensionMandatoryItem, IndexedDeadlineHeap,
        NOT_IN_HEAP, WorkItem, phase_matches,
    },
    snapshot::{CanonicalHasher, KrisixSnapshot, SnapshotRequirements, StageDigestEntry, StageId},
    state::{
        ActiveExecution, AgentHeader, IdMapEntry, NO_GROUP_ROW, NO_LEASE_SLOT, TransientSlotEntry,
        TransitionContext, TransitionFilter, apply_slot_write, bitset_get, bitset_set, id_map_find,
        id_map_find_monotonic, id_map_insert, id_map_remove_and_rebind, read_transient_slot,
        select_best_transition, sleep_bitset_words,
    },
    tick::Tick,
    world::{TraceDetail, TraceEvent, TraceSink, WorldView},
};

// Process-local identity only. Zero denotes an unbound batch buffer.
fn next_instance_id() -> Result<u64, KrisixError> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut id = NEXT.load(Ordering::Relaxed);
    loop {
        let next = id.checked_add(1).ok_or(KrisixError::CapacityExceeded)?;
        match NEXT.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(id),
            Err(current) => id = current,
        }
    }
}

/// Maximum chained zero-time `Always` scope transitions per trigger in a single tick.
pub(crate) const MAX_STAGED_TRANSITIONS_PER_TICK: usize = 16;

/// Sentinel index terminating an agent's intrusive staged-transition list.
pub(crate) const NO_STAGED_TRANSITION: u32 = u32::MAX;

/// Opaque Stage 1 staged-transition list node for caller-owned `#![no_std]` [KernelBuffers].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedTransitionNode {
    pub(crate) tr_idx: u32,
    pub(crate) activation: ActivationId,
    pub(crate) next: u32,
}

impl Default for StagedTransitionNode {
    fn default() -> Self {
        Self {
            tr_idx: u32::MAX,
            activation: ActivationId(0),
            next: NO_STAGED_TRANSITION,
        }
    }
}

/// Static capacity configuration for one [Kernel] instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelConfig {
    /// Maximum simultaneous live agents.
    pub max_agents: usize,
    /// Registered group capacity.
    pub max_groups: usize,
    /// Maximum simultaneous live global quota leases.
    pub max_leases: usize,
    /// Maximum simultaneous external proposals submitted in one tick (e.g. HTN/spatial extensions).
    pub max_external_proposals: usize,
    /// Worst-case mandatory admission reservation across all five obligation classes.
    pub mandatory: MandatoryLimits,
}

impl KernelConfig {
    /// Reserve rows for host-managed group state.
    pub const fn with_max_groups(mut self, n: usize) -> Self {
        self.max_groups = n;
        self
    }
    /// Default single-agent or small-scenario helper configuration.
    ///
    /// Note: assumes at most 2 active channels per agent for `max_feedback` / `max_due_deadlines`.
    /// For multi-channel brains (`num_channels > 2`), prefer [KernelConfig::for_brain].
    pub fn uniform(max_agents: usize, max_leases: usize) -> Self {
        let ma = u32::try_from(max_agents).unwrap_or(u32::MAX);
        let ml = u32::try_from(max_leases).unwrap_or(u32::MAX);
        Self {
            max_agents,
            max_groups: 0,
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
            max_groups: if brain.group_slots().is_empty() {
                0
            } else {
                max_agents
            },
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

/// Exact worker capacities for one proposal trace per emitted pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchRequirements {
    /// Maximum proposals in the batch.
    pub max_proposals: usize,
    /// Maximum Stage 2 trace events in the batch.
    pub max_traces: usize,
}
impl BatchRequirements {
    /// Size a worker for the given agent count and maximum proposals per channel.
    pub fn compute_with_top_k(
        brain: &CompiledBrain<'_>,
        agents: usize,
        k: usize,
        trace_enabled: bool,
    ) -> Result<Self, KrisixError> {
        if !(1..=MAX_TOP_K).contains(&k) {
            return Err(KrisixError::InvalidInput);
        }
        let max_proposals = agents
            .checked_mul(usize::from(brain.num_channels()))
            .and_then(|n| n.checked_mul(k))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or(KrisixError::CapacityExceeded)?;
        let max_traces = if trace_enabled { max_proposals } else { 0 };
        core::alloc::Layout::array::<ActionProposal>(max_proposals)
            .map_err(|_| KrisixError::CapacityExceeded)?;
        core::alloc::Layout::array::<(TraceEvent, u32)>(max_traces)
            .map_err(|_| KrisixError::CapacityExceeded)?;
        Ok(Self {
            max_proposals,
            max_traces,
        })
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
    /// Registered group capacity.
    pub max_groups: usize,
    /// Group value capacity.
    pub group_slots: usize,
    /// Derived shared cooldown capacity.
    pub group_cooldowns: usize,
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
    /// Maximum merged proposals (`channel_slots * k + max_external_proposals`).
    pub max_merged_proposals: usize,
    /// Maximum committed events per tick (`channel_slots * 2`).
    pub max_committed_events: usize,
    /// Readonly heap walk stack capacity.
    pub heap_walk_stack: usize,
    /// Stage 4 lease occupancy scratch capacity (`max_leases + 2 * max_merged_proposals`).
    pub lease_occupancy_scratch: usize,
    /// Staged trace merge buffer capacity.
    pub trace_scratch: usize,
    /// Stage 1 intrusive staged-transition pool capacity sized to guarantee every legal mandatory
    /// and conditional trigger fits without hitting a per-agent cap.
    pub staged_transitions: usize,
    /// Snapshot requirements matching this kernel configuration.
    pub snapshot: SnapshotRequirements,
}

impl KernelRequirements {
    /// Compute checked storage requirements from `brain` and `config`.
    pub fn compute(brain: &CompiledBrain<'_>, config: KernelConfig) -> Result<Self, KrisixError> {
        Self::compute_with_top_k(brain, config, 1)
    }

    /// Size merge, arbitration and trace scratch for K fallback proposals per channel.
    pub fn compute_with_top_k(
        brain: &CompiledBrain<'_>,
        config: KernelConfig,
        k: usize,
    ) -> Result<Self, KrisixError> {
        let batch = BatchRequirements::compute_with_top_k(brain, config.max_agents, k, true)?;
        let _total_mandatory = config.mandatory.total_capacity()?;
        let ch = usize::from(brain.num_channels());
        let channel_slots = config
            .max_agents
            .checked_mul(ch)
            .ok_or(KrisixError::CapacityExceeded)?;
        let max_merged_proposals = batch
            .max_proposals
            .checked_add(config.max_external_proposals)
            .ok_or(KrisixError::CapacityExceeded)?;
        if channel_slots >= u32::MAX as usize
            || config.max_leases >= u32::MAX as usize
            || max_merged_proposals > u32::MAX as usize
        {
            return Err(KrisixError::CapacityExceeded);
        }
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
            .checked_add(
                max_merged_proposals
                    .checked_mul(2)
                    .ok_or(KrisixError::CapacityExceeded)?,
            )
            .ok_or(KrisixError::CapacityExceeded)?
            .max(1);
        let trace_scratch = batch
            .max_traces
            .checked_add(
                config
                    .max_agents
                    .checked_mul(2)
                    .ok_or(KrisixError::CapacityExceeded)?,
            )
            .ok_or(KrisixError::CapacityExceeded)?
            .max(16);
        let staged_transitions = if brain.transitions().is_empty() {
            1
        } else {
            let mut has_always = false;
            let mut has_completion = false;
            let mut has_event = false;
            let mut has_cond = false;
            for tr in brain.transitions() {
                match tr.trigger {
                    TransitionTrigger::Always => has_always = true,
                    TransitionTrigger::OnCompletion { .. } => has_completion = true,
                    TransitionTrigger::OnEvent(_) => has_event = true,
                    TransitionTrigger::OnInputThreshold { .. }
                    | TransitionTrigger::OnSlotEquals { .. }
                    | TransitionTrigger::OnSlotCompare { .. } => has_cond = true,
                }
            }
            let always_chain = if has_always {
                MAX_STAGED_TRANSITIONS_PER_TICK
            } else {
                0
            };
            let completion_per_trigger = 1usize + always_chain;
            let event_per_trigger = if has_event {
                1usize + always_chain.saturating_mul(2)
            } else {
                always_chain
            };
            let cond_per_trigger = if has_cond {
                1usize + always_chain.saturating_mul(2)
            } else {
                always_chain
            };
            let completion_triggers = if has_completion || has_always {
                (config.mandatory.max_feedback as usize)
                    .checked_add(max_due_deadlines)
                    .ok_or(KrisixError::CapacityExceeded)?
            } else {
                0
            };
            let event_triggers = if has_event || has_always {
                config.mandatory.max_events_and_invalidations as usize
            } else {
                0
            };
            let cond_triggers = if has_cond || has_always {
                config.max_agents
            } else {
                0
            };
            let completion_cap = completion_triggers
                .checked_mul(completion_per_trigger)
                .ok_or(KrisixError::CapacityExceeded)?;
            let event_cap = event_triggers
                .checked_mul(event_per_trigger)
                .ok_or(KrisixError::CapacityExceeded)?;
            let cond_cap = cond_triggers
                .checked_mul(cond_per_trigger)
                .ok_or(KrisixError::CapacityExceeded)?;
            let cap = completion_cap
                .checked_add(event_cap)
                .and_then(|v| v.checked_add(cond_cap))
                .ok_or(KrisixError::CapacityExceeded)?
                .max(1);
            if cap >= u32::MAX as usize {
                return Err(KrisixError::CapacityExceeded);
            }
            cap
        };
        let snapshot = SnapshotRequirements::compute_with_groups(
            brain,
            config.max_groups,
            config.max_agents,
            config.max_leases,
            config.mandatory,
            config.max_external_proposals,
            max_committed_events,
        )?;
        let req = Self {
            max_agents: config.max_agents,
            channel_slots,
            transient_slots: snapshot.transient_slots,
            persistent_slots: snapshot.persistent_slots,
            max_groups: snapshot.max_groups,
            group_slots: snapshot.group_slots,
            group_cooldowns: config
                .max_agents
                .checked_mul(usize::from(brain.num_cooldown_groups()))
                .ok_or(KrisixError::CapacityExceeded)?,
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
            staged_transitions,
            snapshot,
        };
        req.check_layouts()?;
        Ok(req)
    }

    // A length can fit usize while its byte layout exceeds isize::MAX on wasm32.
    fn check_layouts(&self) -> Result<(), KrisixError> {
        fn array<T>(len: usize) -> Result<(), KrisixError> {
            core::alloc::Layout::array::<T>(len)
                .map(|_| ())
                .map_err(|_| KrisixError::CapacityExceeded)
        }
        array::<AgentHeader>(self.max_agents)?;
        array::<IdMapEntry>(self.max_agents)?;
        array::<StagedAgentOverride>(self.max_agents)?;
        array::<WorkItem>(self.max_agents)?;
        array::<(u64, AgentId, AgentIdx)>(self.max_agents)?;
        array::<u64>(self.sleep_words)?;
        array::<Option<ActiveExecution>>(self.channel_slots)?;
        array::<IntentSlot>(self.channel_slots)?;
        array::<TransientSlotEntry>(self.transient_slots)?;
        array::<SlotValue>(self.persistent_slots.max(self.transient_slots))?;
        array::<Tick>(self.cooldown_slots.max(self.group_cooldowns))?;
        array::<u32>(
            self.waiting_age_slots
                .max(self.max_leases)
                .max(self.channel_slots),
        )?;
        array::<LeaseRecord>(self.max_leases)?;
        array::<u64>(self.max_leases)?;
        array::<DeadlineEntry>(
            self.channel_slots
                .max(self.max_leases)
                .max(self.max_due_deadlines)
                .max(self.max_expiring_leases),
        )?;
        array::<ActionFeedback>(self.max_feedback)?;
        array::<AgentEvent>(self.max_events_and_invalidations)?;
        array::<AgentInvalidation>(self.max_events_and_invalidations)?;
        array::<ExtensionMandatoryItem>(self.max_extension_mandatory)?;
        array::<IntentEvent>(self.max_committed_events)?;
        array::<usize>(self.heap_walk_stack)?;
        array::<ActionProposal>(self.max_merged_proposals)?;
        array::<LocalWinner>(self.max_merged_proposals)?;
        array::<StagedQuotaRequest>(self.max_merged_proposals)?;
        array::<(LeaseKey, u32)>(self.lease_occupancy_scratch)?;
        array::<(TraceEvent, u32)>(self.trace_scratch)?;
        array::<StagedTransitionNode>(self.staged_transitions)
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

/// Per-worker output written by [`Kernel::run_batch`].
///
/// Running out of proposal slots returns [`KrisixError::CapacityExceeded`].
/// When tracing is enabled, each event beyond the trace buffer's capacity
/// increments [`Self::dropped_traces`]. Batch evaluation continues even with
/// zero trace slots.
#[derive(Debug)]
pub struct BatchOutput<'a> {
    instance_id: u64,
    pub(crate) tick: Tick,
    pub(crate) plan_gen: u64,
    pub(crate) range_start: usize,
    pub(crate) range_end: usize,
    pub(crate) completed: bool,
    pub(crate) proposals: MutBuf<'a, ActionProposal>,
    pub(crate) proposal_len: usize,
    pub(crate) traces: MutBuf<'a, (TraceEvent, u32)>,
    pub(crate) trace_len: usize,
    trace_dropped: usize,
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
            instance_id: 0,
            tick: Tick(0),
            plan_gen: 0,
            range_start: 0,
            range_end: 0,
            completed: false,
            proposals: MutBuf::borrowed(proposals),
            proposal_len: 0,
            traces: MutBuf::borrowed(traces),
            trace_len: 0,
            trace_dropped: 0,
            trace_enabled,
        }
    }

    /// Reset lengths and plan binding for reuse in the next tick.
    pub fn clear(&mut self, trace_enabled: bool) {
        self.instance_id = 0;
        self.plan_gen = 0;
        self.range_start = 0;
        self.range_end = 0;
        self.completed = false;
        self.proposal_len = 0;
        self.trace_len = 0;
        self.trace_dropped = 0;
        self.trace_enabled = trace_enabled;
    }

    /// Number of enabled trace events lost to insufficient storage since the last clear.
    pub const fn dropped_traces(&self) -> usize {
        self.trace_dropped
    }

    /// Whether the current batch exceeded its trace capacity.
    pub const fn is_trace_truncated(&self) -> bool {
        self.trace_dropped != 0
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
        } else if self.trace_enabled {
            self.trace_dropped += 1;
        }
    }
}

#[cfg(feature = "alloc")]
impl BatchOutput<'static> {
    /// Allocate a fixed-capacity reusable worker output buffer.
    pub fn new_owned(max_proposals: usize, max_traces: usize, trace_enabled: bool) -> Self {
        let dummy_trace = (
            TraceEvent {
                detail: TraceDetail::AtomicCommit,
                tick: Tick(0),
                agent: AgentId(0),
                stage_id: StageId::ReadOnlyProposals,
            },
            0u32,
        );
        Self {
            instance_id: 0,
            tick: Tick(0),
            plan_gen: 0,
            range_start: 0,
            range_end: 0,
            completed: false,
            proposals: MutBuf::owned_filled(max_proposals, ActionProposal::default()),
            proposal_len: 0,
            traces: MutBuf::owned_filled(max_traces, dummy_trace),
            trace_len: 0,
            trace_dropped: 0,
            trace_enabled,
        }
    }
}

/// Agents permitted to originate decisions this tick. Global obligations always run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DecisionSet {
    /// Normal mandatory and cadence scheduling.
    #[default]
    All,
    /// Admit this live agent regardless of cadence and budget. A sleeping actor
    /// stays asleep unless awakened by an ordinary mandatory obligation.
    Only(AgentId),
}
impl DecisionSet {
    fn admits(self, agent: AgentId) -> bool {
        self == Self::All || self == Self::Only(agent)
    }
}

/// Decision inputs frozen for every worker by [Kernel::plan_tick_with_options].
#[derive(Debug, Clone, Copy, Default)]
pub struct TickOptions<'a> {
    /// Who may propose new executions.
    pub decision_set: DecisionSet,
    /// How each channel chooses proposals.
    pub selection: SelectionPolicy,
    /// Immutable action scales. Pass the same contents to every worker.
    pub overlay: Option<&'a ActionWeightOverlay<'a>>,
}

/// Read-only plan handle produced by `Kernel::plan_tick`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TickPlan {
    decision_set: DecisionSet,
    selection: SelectionPolicy,
    overlay_hash: Option<[u8; 32]>,
    instance_id: u64,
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
    stage0_digest: [u8; 32],
    stage1_digest: [u8; 32],
}

impl TickPlan {
    /// Frozen decision admission rule.
    pub const fn decision_set(&self) -> DecisionSet {
        self.decision_set
    }
    /// Frozen per-channel selection policy.
    pub const fn selection(&self) -> SelectionPolicy {
        self.selection
    }
    /// Digest of the bound brain and all scales, if provided.
    pub const fn overlay_hash(&self) -> Option<[u8; 32]> {
        self.overlay_hash
    }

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

/// Initial agent state. Absent overrides use brain defaults.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SpawnOptions {
    /// Stable cadence phase.
    pub phase_slot: PhaseSlot,
    /// Optional positive period.
    pub cadence_period: Option<u32>,
    /// Optional initial scope.
    pub initial_scope: Option<ScopeId>,
    /// Quota partition.
    pub group: GroupId,
}
/// Final outcome of a staged proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerdictOutcome {
    /// Will commit.
    Accepted,
    /// Blocked by local arbitration.
    DeniedLocal,
    /// Lost quota arbitration.
    DeniedQuota,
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
    /// Scope after Stage 1.
    pub scope: ScopeId,
    /// Effective utility.
    pub utility: crate::score::UtilityValue,
    /// Arbitration outcome.
    pub outcome: VerdictOutcome,
    /// Whether this proposal renews the live `(action, target)` execution on `channel`.
    pub is_same_pair_renewal: bool,
    /// Bitmask of channels preempted on this agent if accepted.
    pub preempted_mask: u32,
    /// Exact execution feedback key bound to this winner when accepted (the incumbent
    /// key for same-pair renewals, or the pre-assigned key installed by [Kernel::publish_commit]).
    pub feedback_key: Option<FeedbackKey>,
}

impl PreparedProposalVerdict {
    /// Whether this proposal will commit.
    pub const fn is_accepted(&self) -> bool {
        matches!(self.outcome, VerdictOutcome::Accepted)
    }
}
/// Validated, fully prepared Stage 3–5 commit payload ready for infallible Stage 5–6 publication.
#[derive(Debug)]
pub struct PreparedCommit {
    staged_trace_len: usize,
    instance_id: u64,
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
    stage0_digest: [u8; 32],
    stage1_digest: [u8; 32],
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
    /// Global quota denials across Stage 4 rounds, saturating at u32::MAX.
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
    // An unhandled completion can enter a failure scope before any authored hops.
    failure_entry: Option<ScopeId>,
    new_scope: ScopeId,
    new_activation: ActivationId,
    /// Bitmask of channels exited in Stage 1 (`1 << channel`).
    exited_channel_mask: u32,
    /// Exit reason per exited channel (up to 32 channels).
    exit_reasons: [ExitReason; 32],
    /// Intrusive linked list head into `Kernel::staged_transitions` (`NO_STAGED_TRANSITION` if empty).
    first_transition: u32,
    /// Intrusive linked list tail into `Kernel::staged_transitions` (`NO_STAGED_TRANSITION` if empty).
    last_transition: u32,
    /// Number of staged transitions whose `slot_writes` run on commit.
    applied_transition_len: u32,
}

impl Default for StagedAgentOverride {
    fn default() -> Self {
        Self {
            stamp: 0,
            woken_mandatory: false,
            selected_optional: false,
            scope_changed: false,
            failure_entry: None,
            new_scope: ScopeId(0),
            new_activation: ActivationId(0),
            exited_channel_mask: 0,
            exit_reasons: [ExitReason::Invalidated; 32],
            first_transition: NO_STAGED_TRANSITION,
            last_transition: NO_STAGED_TRANSITION,
            applied_transition_len: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Decision {
    #[default]
    Blocked,
    Provisional,
    Accepted,
    Denied,
}

#[derive(Debug)]
enum BrainRef<'b> {
    Borrowed(&'b CompiledBrain<'b>),
    #[cfg(feature = "alloc")]
    Shared(alloc::sync::Arc<CompiledBrain<'static>>),
}

impl<'b> core::ops::Deref for BrainRef<'b> {
    type Target = CompiledBrain<'b>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(brain) => brain,
            #[cfg(feature = "alloc")]
            Self::Shared(brain) => brain,
        }
    }
}

impl Decision {
    fn excluded(self, probing_fallbacks: bool) -> bool {
        self == Self::Denied || (probing_fallbacks && self == Self::Provisional)
    }
}

impl LocalWinner {
    fn lease_ids(&self) -> [u64; 2] {
        let first = self.first_lease_id;
        [
            first,
            if first != 0 && self.lease_slots[1] != NO_LEASE_SLOT {
                first + 1
            } else {
                0
            },
        ]
    }
    fn lease_expiry(&self, tick: Tick, p: &ActionProposal) -> Tick {
        if self.first_lease_id == 0 {
            Tick(0)
        } else {
            tick.checked_add(p.quota_lease_ticks)
                .expect("validated in quota arbitration")
        }
    }
    #[inline(always)]
    fn accepted(&self) -> bool {
        self.decision == Decision::Accepted
    }
}

/// Opaque Stage 3 local arbitration scratch entry for caller-owned `#![no_std]` [KernelBuffers].
#[derive(Debug, Clone, Copy, Default)]
pub struct LocalWinner {
    conflict_mask: u32,
    /// Pre-assigned execution ID for accepted winners (`ExecutionId(0)` when denied/blocked).
    assigned_execution: ExecutionId,
    /// Dual grants always allocate a contiguous pair, in binding order.
    first_lease_id: u64,
    /// Index into `Kernel::merged_proposals`.
    proposal_index: u32,
    agent_idx: AgentIdx,
    /// Bitmask of channels preempted if this proposal is accepted.
    preempted_mask: u32,
    /// Granted/renewed lease slot assigned in Stage 4 (`NO_LEASE_SLOT` if none).
    lease_slots: [u32; 2],
    denied_pool_mask: u8,
    /// Whether this proposal renews the exact live execution on its channel.
    is_same_pair_renewal: bool,
    decision: Decision,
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
    /// Preallocated group cooldowns.
    pub group_cooldowns: &'s mut [Tick],
    /// Preallocated group slots.
    pub group_slots: &'s mut [SlotValue],
    /// Preallocated group ids.
    pub group_ids: &'s mut [GroupId],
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
    /// Stage 1 staged-transition pool (`>= staged_transitions`).
    pub staged_transitions: &'s mut [StagedTransitionNode],
}

/// Deterministic game AI decision microkernel (M1).
///
/// Owns committed agent lifecycles, scopes, channels, quota leases, deadline heaps,
/// and staging buffers over fixed-capacity storage with zero hot-path allocation.
#[derive(Debug)]
pub struct Kernel<'b, 's> {
    instance_id: u64,
    brain: BrainRef<'b>,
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
    mutation_epoch: u64,
    snapshot_req: SnapshotRequirements,
    staged_next_activation_id: u64,
    staged_mandatory_count: u32,
    staged_optional_count: u32,
    staged_stale_feedback: u32,
    staged_work_len: usize,
    staged_exited_channels_count: usize,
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
    live_groups: usize,
    group_cooldowns: MutBuf<'s, Tick>,
    group_slots: MutBuf<'s, SlotValue>,
    group_ids: MutBuf<'s, GroupId>,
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
    staged_transitions: MutBuf<'s, StagedTransitionNode>,
    staged_transitions_len: usize,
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
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `config` has invalid limits, or
    /// [`KrisixError::CapacityExceeded`] if computed buffer counts overflow `usize`.
    pub fn new_owned(
        brain: &'b CompiledBrain<'b>,
        config: KernelConfig,
    ) -> Result<Self, KrisixError> {
        Self::new_with_brain(BrainRef::Borrowed(brain), config)
    }

    fn new_with_brain(brain: BrainRef<'b>, config: KernelConfig) -> Result<Self, KrisixError> {
        let req = KernelRequirements::compute(&brain, config)?;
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
                detail: TraceDetail::AtomicCommit,
                tick: Tick(0),
                agent: AgentId(0),
                stage_id: StageId::FreezeValidate,
            },
            0u32,
        );
        Ok(Self {
            instance_id: next_instance_id()?,
            brain,
            config,
            min_next_tick: Tick(0),
            next_activation_id: 1,
            next_execution_id: 1,
            next_lease_id: 1,
            live_groups: 0,
            live_agents: 0,
            live_leases: 0,
            plan_gen: 0,
            prepare_gen: 0,
            planned_tick: None,
            mutation_epoch: 0,
            snapshot_req: req.snapshot,
            staged_next_activation_id: 1,
            staged_mandatory_count: 0,
            staged_optional_count: 0,
            staged_stale_feedback: 0,
            staged_work_len: 0,
            staged_exited_channels_count: 0,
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
            group_ids: MutBuf::owned_filled(req.max_groups, GroupId(0)),
            group_slots: MutBuf::owned_filled(req.group_slots, SlotValue::Bool(false)),
            group_cooldowns: MutBuf::owned_filled(req.group_cooldowns, Tick(0)),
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
            staged_transitions: MutBuf::owned_filled(
                req.staged_transitions,
                StagedTransitionNode::default(),
            ),
            staged_transitions_len: 0,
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
}
#[cfg(feature = "alloc")]
impl Kernel<'_, '_> {
    /// Allocate a matching reusable snapshot.
    pub fn alloc_snapshot(&self) -> KrisixSnapshot<'static> {
        KrisixSnapshot::new_owned(self.snapshot_req)
    }
}
#[cfg(feature = "alloc")]
impl Kernel<'static, 'static> {
    /// Preallocate a `'static` [`Kernel`] backed by a shared `Arc<CompiledBrain<'static>>`.
    ///
    /// Ideal for ECS `Resource`s and level-scoped containers that require `'static` ownership
    /// without `Box::leak`. After construction, no tick, snapshot, or restore path allocates.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `config` has invalid limits, or
    /// [`KrisixError::CapacityExceeded`] if computed buffer counts overflow `usize`.
    pub fn new_shared(
        brain: alloc::sync::Arc<CompiledBrain<'static>>,
        config: KernelConfig,
    ) -> Result<Self, KrisixError> {
        Self::new_with_brain(BrainRef::Shared(brain), config)
    }
}

impl<'b, 's> Kernel<'b, 's> {
    // Host-side restore token invalidation. Asynchronous queue pushes keep the current plan.
    fn bump_epoch(&mut self) {
        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
    }
    /// Precomputed snapshot buffer sizes.
    pub const fn snapshot_requirements(&self) -> SnapshotRequirements {
        self.snapshot_req
    }
    /// Bound compiled brain.
    #[inline]
    pub fn brain(&self) -> &CompiledBrain<'_> {
        &self.brain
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

    /// Edges of the last committed tick, retained across out-of-tick despawns.
    /// Compare with live slots immediately after commit, before despawning.
    pub fn committed_events(&self) -> &[IntentEvent] {
        &self.committed_events[..self.committed_events_len]
    }

    /// Currently live executions. Capture after commit before out-of-tick despawns
    /// to compare these slots with the last tick's edges.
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
            &self.brain,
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

    /// Return an agent's current positive optional-cadence period.
    pub fn agent_cadence_period(&self, agent: AgentId) -> Option<u32> {
        let idx = id_map_find(&self.id_map[..self.live_agents], agent)?.0 as usize;
        Some(self.agents[idx].cadence_period)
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
        Some(self.effective_cooldown(idx.0 as usize, action))
    }
    fn effective_cooldown(&self, dense: usize, id: ActionId) -> Tick {
        let i = usize::from(id.0);
        let own = self.cooldowns[dense * self.brain.actions().len() + i];
        self.brain.actions()[i].cooldown_group.map_or(own, |g| {
            own.max(
                self.group_cooldowns
                    [dense * usize::from(self.brain.num_cooldown_groups()) + usize::from(g.0)],
            )
        })
    }
    pub(crate) fn committed_ready(&self, agent: AgentId, id: ActionId, tick: Tick) -> bool {
        id_map_find(&self.id_map[..self.live_agents], agent)
            .is_some_and(|idx| self.action_ready(idx.0 as usize, id, tick, 0))
    }
    fn action_ready(&self, dense: usize, id: ActionId, tick: Tick, exited: u32) -> bool {
        if tick < self.effective_cooldown(dense, id) || self.exited_with_cooldown(dense, exited, id)
        {
            return false;
        }
        let def = &self.brain.actions()[usize::from(id.0)];
        if def.cooldown_group.is_none() {
            return true;
        }
        let ch = usize::from(self.brain.num_channels());
        !self.channels[dense * ch..(dense + 1) * ch]
            .iter()
            .enumerate()
            .any(|(i, e)| {
                exited & (1 << i) == 0
                    && e.is_some_and(|old| {
                        old.action != id
                            && (i == usize::from(def.channel.0)
                                || old.resources.intersects(def.resources))
                            && self.brain.actions()[usize::from(old.action.0)].exit_blocks(def)
                    })
            })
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

    /// Allocate a [BatchOutput] sized for the worst-case single-worker output of this kernel.
    #[cfg(feature = "alloc")]
    pub fn alloc_batch_output(&self, trace_enabled: bool) -> BatchOutput<'static> {
        let max_slots = self
            .config
            .max_agents
            .saturating_mul(usize::from(self.brain.num_channels()));
        let mut batch = BatchOutput::new_owned(
            max_slots,
            if trace_enabled { max_slots } else { 0 },
            trace_enabled,
        );
        batch.instance_id = self.instance_id;
        batch
    }

    /// Cold allocation for fallback selection. Also reserve the kernel's merge
    /// scratch once, preserving previous reservations and any prepared verdicts.
    /// Borrowed kernels must already have matching storage.
    #[cfg(feature = "alloc")]
    pub fn alloc_batch_output_with_top_k(
        &mut self,
        k: usize,
        trace_enabled: bool,
    ) -> Result<BatchOutput<'static>, KrisixError> {
        let batch = BatchRequirements::compute_with_top_k(
            &self.brain,
            self.config.max_agents,
            k,
            trace_enabled,
        )?;
        let req = KernelRequirements::compute_with_top_k(&self.brain, self.config, k)?;
        // Prepare all growth before publishing any parallel scratch buffer.
        let merged_proposals = self.merged_proposals.grown_to(req.max_merged_proposals)?;
        let local_winners = self.local_winners.grown_to(req.max_merged_proposals)?;
        let quota_requests = self.quota_requests.grown_to(req.max_merged_proposals)?;
        let lease_occupancy_scratch = self
            .lease_occupancy_scratch
            .grown_to(req.lease_occupancy_scratch)?;
        let trace_scratch = self.trace_scratch.grown_to(req.trace_scratch)?;
        if let Some(rows) = merged_proposals {
            self.merged_proposals = rows;
        }
        if let Some(rows) = local_winners {
            self.local_winners = rows;
        }
        if let Some(rows) = quota_requests {
            self.quota_requests = rows;
        }
        if let Some(rows) = lease_occupancy_scratch {
            self.lease_occupancy_scratch = rows;
        }
        if let Some(rows) = trace_scratch {
            self.trace_scratch = rows;
        }
        Ok(BatchOutput::new_owned(
            batch.max_proposals,
            batch.max_traces,
            trace_enabled,
        ))
    }

    fn validate_prepared_commit(&self, prepared: &PreparedCommit) -> Result<(), KrisixError> {
        if self.instance_id != prepared.instance_id
            || self.planned_tick != Some(prepared.tick)
            || self.plan_gen != prepared.plan_gen
            || self.prepare_gen != prepared.prepare_gen
        {
            return Err(KrisixError::InvalidInput);
        }
        Ok(())
    }

    fn winner_verdict(&self, stamp: u64, w: &LocalWinner) -> PreparedProposalVerdict {
        let prop = self.merged_proposals[w.proposal_index as usize];
        let accepted = w.accepted();
        let feedback_key = if !accepted {
            None
        } else if w.is_same_pair_renewal {
            let flat = self.channel_flat_index(w.agent_idx.0 as usize, prop.channel);
            self.channels[flat].map(|inc| inc.feedback_key(prop.agent, prop.channel))
        } else {
            let dense = w.agent_idx.0 as usize;
            let ov = &self.staged_overrides[dense];
            let activation = if ov.stamp == stamp && ov.scope_changed {
                ov.new_activation
            } else {
                self.agents[dense].activation_id
            };
            Some(FeedbackKey {
                agent: prop.agent,
                activation,
                channel: prop.channel,
                execution: w.assigned_execution,
            })
        };
        PreparedProposalVerdict {
            agent: prop.agent,
            channel: prop.channel,
            action: prop.action,
            target: prop.target,
            scope: self
                .effective_agent_scope_and_exit(w.agent_idx.0 as usize, stamp, prop.channel)
                .0,
            utility: prop.utility,
            outcome: match w.decision {
                Decision::Accepted => VerdictOutcome::Accepted,
                Decision::Blocked => VerdictOutcome::DeniedLocal,
                _ => VerdictOutcome::DeniedQuota,
            },
            is_same_pair_renewal: w.is_same_pair_renewal,
            preempted_mask: w.preempted_mask,
            feedback_key,
        }
    }

    /// Scope that will be active at publication.
    pub fn prepared_scope(
        &self,
        prepared: &PreparedCommit,
        agent: AgentId,
    ) -> Result<Option<ScopeId>, KrisixError> {
        self.validate_prepared_commit(prepared)?;
        Ok(
            id_map_find(&self.id_map[..self.live_agents], agent).map(|idx| {
                self.effective_agent_scope_and_exit(idx.0 as usize, prepared.plan_gen, ChannelId(0))
                    .0
            }),
        )
    }
    /// Preview new executions in publication order with their exact delivery identities.
    pub fn prepared_enters(
        &self,
        prepared: &PreparedCommit,
    ) -> Result<impl Iterator<Item = (IntentSlot, EffectDelivery)> + '_, KrisixError> {
        let tick = prepared.tick;
        Ok(self.prepared_verdicts(prepared)?.filter_map(move |v| {
            if v.is_same_pair_renewal {
                return None;
            }
            let slot = IntentSlot {
                key: v.feedback_key?,
                action: v.action,
                target: v.target,
                resources: self.brain.actions()[usize::from(v.action.0)].resources,
            };
            Some((slot, self.delivery_for(tick, v.scope, slot)))
        }))
    }
    // Each action belongs to one channel. At most one matching pair enters per tick.
    fn delivery_for(&self, tick: Tick, scope: ScopeId, slot: IntentSlot) -> EffectDelivery {
        match self.brain.actions()[usize::from(slot.action.0)].delivery {
            ActionDeliveryPolicy::Continuous => EffectDelivery::Continuous,
            ActionDeliveryPolicy::DeferredUntilSettlement => {
                EffectDelivery::DeferredUntilSettlement
            }
            ActionDeliveryPolicy::DeduplicatedEdge => EffectDelivery::DeduplicatedEdge {
                effect_id: EffectId::from_edge(
                    tick,
                    slot.key.agent,
                    scope,
                    slot.action,
                    slot.target,
                    0,
                ),
            },
        }
    }
    /// Inspect all Stage 3/4 arbitration verdicts staged in `prepared` before calling
    /// [Kernel::publish_commit].
    pub fn prepared_verdicts<'a>(
        &'a self,
        prepared: &PreparedCommit,
    ) -> Result<impl ExactSizeIterator<Item = PreparedProposalVerdict> + 'a, KrisixError> {
        self.validate_prepared_commit(prepared)?;
        let stamp = prepared.plan_gen;
        Ok(self.local_winners[..self.staged_local_winners_len]
            .iter()
            .map(move |w| self.winner_verdict(stamp, w)))
    }

    /// Look up the staged Stage 3/4 arbitration verdict for `(agent, channel)` in `O(log W)`
    /// before calling [`Kernel::publish_commit`]. Prefer the accepted replacement when a
    /// channel also has rejected proposals. Otherwise return the first denial in attempt order.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `prepared` is stale or belongs to another kernel.
    pub fn prepared_verdict(
        &self,
        prepared: &PreparedCommit,
        agent: AgentId,
        channel: ChannelId,
    ) -> Result<Option<PreparedProposalVerdict>, KrisixError> {
        self.validate_prepared_commit(prepared)?;
        let winners = &self.local_winners[..self.staged_local_winners_len];
        let proposals = &self.merged_proposals;
        // Accepted replacements precede denials on the same channel.
        let pos = winners.partition_point(|w| {
            let p = &proposals[w.proposal_index as usize];
            (p.agent, p.channel) < (agent, channel)
        });
        let Some(w) = winners.get(pos).filter(|w| {
            let p = &proposals[w.proposal_index as usize];
            (p.agent, p.channel) == (agent, channel)
        }) else {
            return Ok(None);
        };
        Ok(Some(self.winner_verdict(prepared.plan_gen, w)))
    }

    /// Query whether an active execution identified by `key` will exit during
    /// [Kernel::publish_commit], returning the exact [ExitReason] that will be emitted.
    ///
    /// Covers both Stage 1 exits (feedback completion, `max_duration_ticks` timeout,
    /// `quota_lease_ticks` expiry, host invalidation, scope transition) and Stage 3/4
    /// same-channel or cross-channel `ResourceMask` preemptions. Returns `Ok(None)` when
    /// `key` is not currently live or survives (including same-pair renewal) across commit.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `prepared` is stale or belongs to another kernel.
    pub fn prepared_exit(
        &self,
        prepared: &PreparedCommit,
        key: FeedbackKey,
    ) -> Result<Option<ExitReason>, KrisixError> {
        self.validate_prepared_commit(prepared)?;
        if key.channel.0 >= self.brain.num_channels() {
            return Ok(None);
        }
        let Some(idx) = id_map_find(&self.id_map[..self.live_agents], key.agent) else {
            return Ok(None);
        };
        let dense = idx.0 as usize;
        let flat = self.channel_flat_index(dense, key.channel);
        let Some(exec) = self.channels[flat] else {
            return Ok(None);
        };
        if self.agents[dense].activation_id != key.activation
            || exec.activation_id != key.activation
            || exec.execution_id != key.execution
        {
            return Ok(None);
        }
        let bit = 1u32 << key.channel.0;
        let ov = &self.staged_overrides[dense];
        if ov.stamp == prepared.plan_gen && (ov.exited_channel_mask & bit) != 0 {
            return Ok(Some(ov.exit_reasons[usize::from(key.channel.0)]));
        }
        let winners = &self.local_winners[..self.staged_local_winners_len];
        let proposals = &self.merged_proposals;
        let mut pos =
            winners.partition_point(|w| proposals[w.proposal_index as usize].agent < key.agent);
        while let Some(w) = winners.get(pos) {
            if proposals[w.proposal_index as usize].agent != key.agent {
                break;
            }
            if w.accepted() && !w.is_same_pair_renewal && (w.preempted_mask & bit) != 0 {
                return Ok(Some(ExitReason::Preempted));
            }
            pos += 1;
        }
        Ok(None)
    }

    /// Construct a kernel over caller-provided `#![no_std]` buffers.
    ///
    /// Truncates every slice to its exact validated capacity and zeroes internal generation stamps
    /// so reused or oversized caller slices are completely safe.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `config` has invalid limits, or
    /// [`KrisixError::CapacityExceeded`] if any caller slice in `buffers` is smaller than
    /// [`KernelRequirements::compute`].
    pub fn from_buffers(
        brain: &'b CompiledBrain<'b>,
        config: KernelConfig,
        buffers: KernelBuffers<'s>,
    ) -> Result<Self, KrisixError> {
        Self::from_buffers_with_top_k(brain, config, buffers, 1)
    }

    /// Bind storage sized by [KernelRequirements::compute_with_top_k].
    pub fn from_buffers_with_top_k(
        brain: &'b CompiledBrain<'b>,
        config: KernelConfig,
        buffers: KernelBuffers<'s>,
        k: usize,
    ) -> Result<Self, KrisixError> {
        let req = KernelRequirements::compute_with_top_k(brain, config, k)?;
        if buffers.agents.len() < req.max_agents
            || buffers.id_map.len() < req.max_agents
            || buffers.sleep_bits.len() < req.sleep_words
            || buffers.channels.len() < req.channel_slots
            || buffers.transient_slots.len() < req.transient_slots
            || buffers.persistent_slots.len() < req.persistent_slots
            || buffers.group_ids.len() < req.max_groups
            || buffers.group_slots.len() < req.group_slots
            || buffers.group_cooldowns.len() < req.group_cooldowns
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
            || buffers.staged_transitions.len() < req.staged_transitions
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
            instance_id: next_instance_id()?,
            brain: BrainRef::Borrowed(brain),
            config,
            min_next_tick: Tick(0),
            next_activation_id: 1,
            next_execution_id: 1,
            next_lease_id: 1,
            live_groups: 0,
            live_agents: 0,
            live_leases: 0,
            plan_gen: 0,
            prepare_gen: 0,
            planned_tick: None,
            mutation_epoch: 0,
            snapshot_req: req.snapshot,
            staged_next_activation_id: 1,
            staged_mandatory_count: 0,
            staged_optional_count: 0,
            staged_stale_feedback: 0,
            staged_work_len: 0,
            staged_exited_channels_count: 0,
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
            group_ids: MutBuf::borrowed(&mut buffers.group_ids[..req.max_groups]),
            group_slots: MutBuf::borrowed(&mut buffers.group_slots[..req.group_slots]),
            group_cooldowns: MutBuf::borrowed(&mut buffers.group_cooldowns[..req.group_cooldowns]),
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
            staged_transitions: MutBuf::borrowed(
                &mut buffers.staged_transitions[..req.staged_transitions],
            ),
            staged_transitions_len: 0,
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
}
