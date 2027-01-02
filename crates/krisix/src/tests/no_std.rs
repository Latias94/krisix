//! Pure `#![no_std]` (zero `alloc`) end-to-end runtime, snapshot, and KRISIXDL delta tests.

use crate::{
    brain::{
        ActionDef, ActionDeliveryPolicy, Aggregation, BrainSpec, CompiledBrain, ConsiderationDef,
        IndexRange, InputSource, QuotaPoolDef, ResponseCurve, ScopeDef, SlotDef, SlotValue,
        SlotWrite, SlotWriteOp, TransitionDef, TransitionTrigger,
    },
    error::KrisixError,
    iaus::ScoringMode,
    identity::{
        ActionId, ActivationId, AgentId, ChannelId, ExecutionId, InputKey, PhaseSlot, PoolId,
        ScopeId, SlotId, TargetKey,
    },
    intent::{
        ActionFeedback, ExitReason, FeedbackKey, IntentEvent, IntentSlot, ResourceMask, TaskStatus,
        UnhandledCompletionPolicy,
    },
    pipeline::{
        BatchOutput, Kernel, KernelBuffers, KernelConfig, KernelRequirements, LocalWinner,
        StagedAgentOverride, StagedTransitionNode,
    },
    quota::{ActionProposal, LeaseKey, LeaseRecord, StagedQuotaRequest},
    scheduler::{
        AgentEvent, AgentInvalidation, DeadlineEntry, ExtensionMandatoryItem, MandatoryLimits,
        WorkItem,
    },
    score::{NormalizedScore, UtilityValue},
    snapshot::{KrisixSnapshot, SnapshotBuffers, StageId},
    state::{ActiveExecution, AgentHeader, IdMapEntry, TransientSlotEntry},
    tick::{Tick, TickDelta},
    wire::{EnvelopeView, KRISIXDL_MAGIC, SectionFlags, SectionKind, SectionWriter, WireLimits},
    wire_codec::{
        CORE_SCHEMA_VERSION, apply_core_delta_into, core_delta_len, decode_core_checkpoint_into,
        encode_core_checkpoint, encode_core_delta,
    },
    world::{Candidate, CandidateBatch, NoopTrace, TraceEvent, WorldView},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

struct StackWorld {
    tick_bias: f32,
}

impl WorldView for StackWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let bonus = match target {
            TargetKey::Slot(SlotId(s)) => (s as f32) * 0.1,
            _ => 0.0,
        };
        let sum = 0.3 + (agent.0 as f32) * 0.05 + bonus + self.tick_bias;
        let raw = if sum > 1.0 { 1.0 } else { sum };
        NormalizedScore::try_new(raw)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static CANDS: [Candidate; 2] = [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
        ];
        CandidateBatch(&CANDS)
    }
}

#[test]
fn pure_no_std_kernel_lifecycle_checkpoint_and_delta_roundtrip() {
    let _guard = DeterministicFpGuard::enter();

    let scopes = [
        ScopeDef {
            id: ScopeId(0),
            parent: None,
            depth: 0,
            actions: IndexRange::new(0, 1),
            transitions: IndexRange::new(0, 1),
            unhandled_completion: UnhandledCompletionPolicy::Stay,
            failure_target: None,
        },
        ScopeDef {
            id: ScopeId(1),
            parent: None,
            depth: 0,
            actions: IndexRange::new(0, 1),
            transitions: IndexRange::new(0, 0),
            unhandled_completion: UnhandledCompletionPolicy::Stay,
            failure_target: None,
        },
    ];
    let slot_writes = [SlotWrite {
        key: crate::brain::SlotKey::Persistent(0),
        op: SlotWriteOp::AddInt(1),
    }];
    let transitions = [TransitionDef {
        from: ScopeId(0),
        to: ScopeId(1),
        tier: 0,
        priority: 5,
        declaration_order: 0,
        trigger: TransitionTrigger::OnEvent(7),
        slot_writes: IndexRange::new(0, 1),
    }];
    let considerations = [ConsiderationDef {
        source: InputSource::TargetPaired(InputKey(0)),
        curve: ResponseCurve::Linear {
            y0: NormalizedScore::ZERO,
            y1: NormalizedScore::ONE,
        },
        domain_min: NormalizedScore::ZERO,
        domain_max: NormalizedScore::ONE,
    }];
    let actions = [ActionDef {
        id: ActionId(0),
        channel: ChannelId(0),
        targeted: true,
        priority: 10,
        resources: ResourceMask(1),
        weight: UtilityValue::ONE,
        aggregation: Aggregation::CompensatedProduct,
        considerations: IndexRange::new(0, 1),
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        min_commit_ticks: TickDelta(1),
        max_duration_ticks: Some(TickDelta(4)),
        cooldown_group: None,
        cooldown_ticks: TickDelta(0),
        quota_bindings: crate::quota::QuotaBindings::from_single(Some(PoolId(0))),
        quota_lease_ticks: TickDelta(3),
        delivery: ActionDeliveryPolicy::DeduplicatedEdge,
    }];
    let scope_actions = [ActionId(0)];
    let persistent_slots = [SlotDef {
        initial: SlotValue::Int(0),
    }];
    let quota_pools = [QuotaPoolDef {
        id: PoolId(0),
        capacity: 1,
        keying: crate::brain::QuotaKeying::ByTargetSlot,
    }];

    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 1,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: &scopes,
        transitions: &transitions,
        scope_actions: &scope_actions,
        actions: &actions,
        considerations: &considerations,
        lut_table: &[],
        slot_writes: &slot_writes,
        transient_slots: &[],
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &persistent_slots,
        quota_pools: &quota_pools,
    })
    .unwrap();

    let cfg = KernelConfig {
        max_groups: 0,
        max_agents: 2,
        max_leases: 4,
        max_external_proposals: 2,
        mandatory: MandatoryLimits {
            max_feedback: 2,
            max_events_and_invalidations: 4,
            max_due_deadlines: 2,
            max_expiring_leases: 4,
            max_extension_mandatory: 2,
        },
    };
    let req = KernelRequirements::compute(&brain, cfg).unwrap();

    // All kernel backing buffers live strictly on the stack (zero heap / zero alloc!).
    let mut agents = [AgentHeader::default(); 2];
    let mut id_map = [IdMapEntry::default(); 2];
    let mut sleep_bits = [0u64; 1];
    let mut channels = [None::<ActiveExecution>; 2];
    let mut transient_slots = [TransientSlotEntry::default(); 1];
    let mut persistent_slots_buf = [SlotValue::Int(0); 2];
    let mut cooldowns = [Tick(0); 2];
    let mut waiting_ages = [0u32; 2];
    let mut leases = [LeaseRecord::default(); 4];
    let mut active_lease_slots = [0u32; 4];
    let mut exec_heap_nodes = [DeadlineEntry::default(); 2];
    let mut exec_heap_pos = [0u32; 2];
    let mut lease_heap_nodes = [DeadlineEntry::default(); 4];
    let mut lease_heap_pos = [0u32; 4];
    let dummy_key = FeedbackKey {
        agent: AgentId(0),
        activation: ActivationId(0),
        channel: ChannelId(0),
        execution: ExecutionId(0),
    };
    let dummy_fb = ActionFeedback {
        key: dummy_key,
        status: TaskStatus::Running,
    };
    let dummy_ev = AgentEvent {
        agent: AgentId(0),
        event_code: 0,
    };
    let dummy_inv = AgentInvalidation {
        agent: AgentId(0),
        channel: None,
    };
    let dummy_ext = ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    };
    let dummy_ce = IntentEvent::Exit(dummy_key, ExitReason::Invalidated);
    let dummy_slot = IntentSlot {
        key: dummy_key,
        action: ActionId(0),
        target: TargetKey::None,
        resources: ResourceMask(0),
    };

    let mut pending_feedback = [dummy_fb; 2];
    let mut feedback_scratch = [dummy_fb; 2];
    let mut pending_events = [dummy_ev; 4];
    let mut event_scratch = [dummy_ev; 4];
    let mut pending_invalidations = [dummy_inv; 4];
    let mut invalidation_scratch = [dummy_inv; 4];
    let mut pending_ext_mandatory = [dummy_ext; 2];
    let mut pending_external_proposals = [ActionProposal::default(); 2];
    let mut committed_events = [dummy_ce; 4];
    let mut committed_slots = [dummy_slot; 2];
    let mut staged_overrides = [StagedAgentOverride::default(); 2];
    let mut work_list = [WorkItem::default(); 2];
    let mut optional_candidates = [(0u64, AgentId(0), crate::identity::AgentIdx(0)); 2];
    let mut due_exec_scratch = [DeadlineEntry::default(); 2];
    let mut due_lease_scratch = [DeadlineEntry::default(); 4];
    let mut heap_walk_stack = [0usize; 16];
    let mut merged_proposals = [ActionProposal::default(); 4];
    let mut local_winners = [LocalWinner::default(); 4];
    let mut quota_requests = [StagedQuotaRequest::default(); 4];
    let mut lease_occupancy_scratch = [(LeaseKey::default(), 0u32); 16];
    let mut stage1_lease_released_gen = [0u64; 4];
    let mut prepare_lease_released_gen = [0u64; 4];
    let mut trace_scratch = [(
        TraceEvent {
            detail: crate::world::TraceDetail::AtomicCommit,
            tick: Tick(0),
            agent: AgentId(0),
            stage_id: StageId::FreezeValidate,
        },
        0u32,
    ); 16];
    let mut staged_transitions = [StagedTransitionNode::default(); 64];

    assert!(staged_transitions.len() >= req.staged_transitions);
    let mut kernel = Kernel::from_buffers(
        &brain,
        cfg,
        KernelBuffers {
            agents: &mut agents,
            id_map: &mut id_map,
            sleep_bits: &mut sleep_bits,
            channels: &mut channels,
            transient_slots: &mut transient_slots,
            group_slots: &mut [],
            group_ids: &mut [],
            persistent_slots: &mut persistent_slots_buf,
            group_cooldowns: &mut [],
            cooldowns: &mut cooldowns,
            waiting_ages: &mut waiting_ages,
            leases: &mut leases,
            active_lease_slots: &mut active_lease_slots,
            exec_heap_nodes: &mut exec_heap_nodes,
            exec_heap_pos: &mut exec_heap_pos,
            lease_heap_nodes: &mut lease_heap_nodes,
            lease_heap_pos: &mut lease_heap_pos,
            pending_feedback: &mut pending_feedback,
            feedback_scratch: &mut feedback_scratch,
            pending_events: &mut pending_events,
            event_scratch: &mut event_scratch,
            pending_invalidations: &mut pending_invalidations,
            invalidation_scratch: &mut invalidation_scratch,
            pending_ext_mandatory: &mut pending_ext_mandatory,
            pending_external_proposals: &mut pending_external_proposals,
            committed_events: &mut committed_events,
            committed_slots: &mut committed_slots,
            staged_overrides: &mut staged_overrides,
            work_list: &mut work_list,
            optional_candidates: &mut optional_candidates,
            due_exec_scratch: &mut due_exec_scratch,
            due_lease_scratch: &mut due_lease_scratch,
            heap_walk_stack: &mut heap_walk_stack,
            merged_proposals: &mut merged_proposals,
            local_winners: &mut local_winners,
            quota_requests: &mut quota_requests,
            lease_occupancy_scratch: &mut lease_occupancy_scratch,
            stage1_lease_released_gen: &mut stage1_lease_released_gen,
            prepare_lease_released_gen: &mut prepare_lease_released_gen,
            trace_scratch: &mut trace_scratch,
            staged_transitions: &mut staged_transitions,
        },
    )
    .unwrap();

    macro_rules! stack_snapshot {
        ($name:ident, $req:expr) => {
            let mut s_agents = [AgentHeader::default(); 2];
            let mut s_channels = [None::<ActiveExecution>; 2];
            let mut s_tr = [SlotValue::Int(0); 1];
            let mut s_pe = [SlotValue::Int(0); 2];
            let mut s_cd = [Tick(0); 2];
            let mut s_wa = [0u32; 2];
            let mut s_le = [LeaseRecord::default(); 4];
            let mut s_fb = [dummy_fb; 2];
            let mut s_ev = [dummy_ev; 4];
            let mut s_inv = [dummy_inv; 4];
            let mut s_ext = [dummy_ext; 2];
            let mut s_prop = [ActionProposal::default(); 2];
            let mut s_ce = [dummy_ce; 4];
            let mut $name = KrisixSnapshot::from_buffers(
                $req,
                SnapshotBuffers {
                    agents: &mut s_agents,
                    channels: &mut s_channels,
                    transient_slots: &mut s_tr,
                    group_slots: &mut [],
                    group_ids: &mut [],
                    persistent_slots: &mut s_pe,
                    cooldowns: &mut s_cd,
                    waiting_ages: &mut s_wa,
                    leases: &mut s_le,
                    pending_feedback: &mut s_fb,
                    pending_events: &mut s_ev,
                    pending_invalidations: &mut s_inv,
                    pending_ext_mandatory: &mut s_ext,
                    pending_external_proposals: &mut s_prop,
                    committed_events: &mut s_ce,
                },
            )
            .unwrap();
        };
    }

    stack_snapshot!(base, req.snapshot);
    stack_snapshot!(target, req.snapshot);
    stack_snapshot!(restored, req.snapshot);

    let mut batch_props = [ActionProposal::default(); 8];
    let mut batch_traces = [(
        TraceEvent {
            detail: crate::world::TraceDetail::AtomicCommit,
            tick: Tick(0),
            agent: AgentId(0),
            stage_id: StageId::ReadOnlyProposals,
        },
        0u32,
    ); 8];
    let mut batch = BatchOutput::from_buffers(&mut batch_props, &mut batch_traces, false);
    let mut trace = NoopTrace;

    kernel.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    kernel.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
    kernel
        .tick_all(
            &StackWorld { tick_bias: 0.0 },
            Tick(0),
            2,
            SimdMode::Scalar4,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
    let mut candidates = [crate::explain::CandidateBreakdown::default(); 4];
    let mut axes = [crate::explain::ConsiderationBreakdown::default(); 4];
    let summary = kernel
        .explain_agent_scoring_into(
            AgentId(1),
            &StackWorld { tick_bias: 0.0 },
            Tick(1),
            crate::explain::ExplainBuffers {
                candidates: &mut candidates,
                considerations: &mut axes,
            },
        )
        .unwrap();
    let winner = candidates[..summary.candidate_count]
        .iter()
        .find(|c| c.disposition == crate::explain::DecisionDisposition::Selected)
        .unwrap();
    assert_eq!(winner.target, kernel.committed_slots()[0].target);
    assert!(axes[winner.consideration_start].evaluated);
    kernel.capture_with_digest(&mut base).unwrap();

    // Advance one tick with a scope transition event + persistent slot write.
    kernel
        .push_event(AgentEvent {
            agent: AgentId(1),
            event_code: 7,
        })
        .unwrap();
    kernel
        .tick_all(
            &StackWorld { tick_bias: 0.1 },
            Tick(1),
            2,
            SimdMode::Scalar4,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
    kernel.capture(&mut target).unwrap();
    let d1 = kernel.canonical_digest();
    let i1 = kernel.intent_digest();
    assert_eq!(target.intent_digest(), Some(i1));
    assert_ne!(i1, d1);
    assert_eq!(
        kernel.agent_persistent_slot(AgentId(1), 0),
        Some(SlotValue::Int(1))
    );

    // 1. Full KRISIXCP Core v1 stack roundtrip.
    let mut cp_env = [0u8; 2048];
    let cp_bytes = encode_core_checkpoint(&base, &mut cp_env).unwrap();
    decode_core_checkpoint_into(cp_bytes, &WireLimits::default(), &mut restored).unwrap();
    let p_base = kernel.prepare_restore(&restored).unwrap();
    kernel.publish_restore(p_base);
    assert_eq!(kernel.canonical_digest(), base.canonical_digest().unwrap());

    // 2. KRISIXDL Core v1 stack roundtrip using `SectionWriter::push_with` + `apply_core_delta_into`.
    let delta_len = core_delta_len(&base, &target).unwrap();
    let mut dl_env = [0u8; 2048];
    let mut sw = SectionWriter::new(&mut dl_env, KRISIXDL_MAGIC, 1).unwrap();
    sw.push_with(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |out| encode_core_delta(&base, &target, out),
    )
    .unwrap();
    let dl_bytes = sw.finish().unwrap();
    let view = EnvelopeView::parse_with_limits(dl_bytes, &WireLimits::default()).unwrap();
    let delta_payload = view.section(SectionKind::CORE).unwrap();
    assert_eq!(delta_payload.len(), delta_len);
    apply_core_delta_into(&base, delta_payload, &mut restored).unwrap();
    let p_target = kernel.prepare_restore(&restored).unwrap();
    kernel.publish_restore(p_target);
    assert_eq!(kernel.canonical_digest(), d1);
    assert_eq!(kernel.intent_digest(), i1);
    assert_eq!(restored.intent_digest(), Some(i1));
    assert_eq!(
        kernel.agent_persistent_slot(AgentId(1), 0),
        Some(SlotValue::Int(1))
    );
}
