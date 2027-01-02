//! Keep this binary single-test so the global counter isolates one measured region (D7 & D8).

#[path = "support/search_game.rs"]
mod search_game;
use core::{
    alloc::{GlobalAlloc, Layout},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering},
};
use krisix::{
    brain::{ActionDeliveryPolicy, InputSource, ResponseCurve, SlotValue},
    error::KrisixError,
    explain::{CandidateBreakdown, ConsiderationBreakdown, ExplainBuffers},
    iaus::{ActionWeightOverlay, ScoredCandidate, ScoringMode, SelectionPolicy},
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{ActionFeedback, ResourceMask, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, DecisionSet, Kernel, KernelConfig, StageDigestBuffer, TickOptions},
    reconcile::{
        CallbackEpochTable, DeferredEntry, EdgeOverflowPolicy, EffectDeliveryReconciler,
        LedgerEntry,
    },
    scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem, MandatoryLimits},
    score::{NormalizedScore, UtilityValue},
    snapshot::StageDigestEntry,
    tick::{Tick, TickDelta},
    wire::*,
    wire_codec::{
        CORE_SCHEMA_VERSION, apply_core_delta_into, core_delta_len, decode_core_checkpoint_into,
        decode_snapshot_payload_into, encode_core_checkpoint, encode_core_delta,
        encode_snapshot_payload, snapshot_payload_len,
    },
    world::{Candidate, CandidateBatch, TraceEvent, TraceSink, WorldView},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use krisix_crowd::prelude::*;
use krisix_htn::{
    EffectType, FactKey, FactKind, FactValue, PlannerLimits,
    domain::{
        CompiledDomain, DomainSpec, FactDef, FactEffect, FactEffectOp, MethodDef, TaskDef, TaskId,
    },
    planner::{HtnPlanner, StepCommitOutcome},
    wire_section::{
        HTN_SCHEMA_VERSION, decode_htn_checkpoint_into, decode_htn_planner_set_into,
        encode_htn_checkpoint, encode_htn_planner_set, htn_checkpoint_len, htn_planner_set_len,
    },
};
use krisix_oracle::search_ref::Node::*;
use krisix_search::prelude::*;
use krisix_spatial::prelude::{
    EqsCandidateVerdict, EqsGenerator, EqsQueryId, EqsScoreContext, ReachableCell,
    evaluate_slice_top_k_into, evaluate_top_k_into,
};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy},
    flow::{FlowConfig, FlowField, FlowPortal},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, GridConfig},
    reservation::propose_reservation_from_eqs,
    wire_section::{
        SPATIAL_SCHEMA_VERSION, decode_eqs_checkpoint_into, decode_graph_checkpoint_into,
        decode_grid_config, encode_eqs_checkpoint, encode_flow_checkpoint, encode_graph_checkpoint,
        encode_grid_checkpoint, encode_grid_config, encode_grid_delta, eqs_checkpoint_len,
        flow_checkpoint_len, graph_checkpoint_len, grid_checkpoint_len, grid_config_payload_len,
        grid_delta_len, prepare_flow_wire_restore, prepare_grid_delta_restore,
        prepare_grid_wire_restore, publish_flow_wire_restore, publish_grid_delta_restore,
        publish_grid_wire_restore,
    },
};
use std::alloc::System;
use verim::simd::SimdMode;

struct CountingAlloc;
#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;
static CALLS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: All allocation operations forward the original layout and pointer to System.
// Default realloc and alloc_zeroed go through this allocator's alloc method.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: The caller supplies a valid, nonzero layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: System allocated this pointer with the same layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct ZeroAllocWorld {
    candidates: [Candidate; 4],
}

impl WorldView for ZeroAllocWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let seed = (agent.0.wrapping_mul(31) ^ u64::from(input.0)) as u32;
        let bonus = match target {
            TargetKey::Slot(SlotId(s)) => s * 17,
            TargetKey::Entity(e) => e as u32 * 13,
            _ => 0,
        };
        let raw = (((seed.wrapping_add(bonus)) % 900) + 100) as f32 / 1000.0;
        NormalizedScore::try_new(raw)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&self.candidates)
    }
}

struct LargeZeroAllocWorld {
    candidates: [Candidate; 64],
}

impl WorldView for LargeZeroAllocWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let preferred_slot = ((agent.0 as u32 - 1) % 64) + 1;
        let raw = match target {
            TargetKey::Slot(SlotId(s)) if s == preferred_slot => 0.98,
            TargetKey::Slot(SlotId(s)) => {
                let mix = (agent.0.wrapping_mul(37) ^ u64::from(s).wrapping_mul(29)) as u32;
                0.2 + ((mix % 500) as f32) / 1000.0
            }
            _ => {
                let mix = (agent.0.wrapping_mul(31) ^ u64::from(input.0)) as u32;
                0.25 + ((mix % 400) as f32) / 1000.0
            }
        };
        NormalizedScore::try_new(raw)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&self.candidates)
    }
}

struct CountingTrace(usize);

impl TraceSink for CountingTrace {
    fn is_enabled(&self) -> bool {
        true
    }
    fn record(&mut self, _event: TraceEvent) {
        self.0 += 1;
    }
}

#[test]
fn steady_state_ticks_snapshots_and_error_paths_allocate_nothing() {
    let _guard = verim::fp_guard::DeterministicFpGuard::enter();

    // Cold setup (preallocation happens ONCE before the measured region).
    let mut builder = BrainBuilder::new(2, 1);
    let pool = builder.add_quota_pool("cover", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let _tr = builder.add_transient_slot("t0", SlotValue::Int(0));
    let _pe = builder.add_persistent_slot("p0", SlotValue::Int(0));
    builder.add_persistent_slot(
        "aim",
        SlotValue::Target(TargetKey::positioned(
            CellKey {
                chunk_x: -1,
                chunk_y: 2,
                floor: 3,
                local_x: 4,
                local_y: 5,
            },
            42,
        )),
    );
    let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Fault);
    let act_cover = builder.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .quota(pool, TickDelta(3))
            .max_duration(TickDelta(5))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(1)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let act_aim = builder.add_action(
        "aim",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .resources(ResourceMask(0b10))
            .weight(UtilityValue::try_new(0.8).unwrap())
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Smoothstep {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    builder.scope_action(root, act_cover);
    builder.scope_action(root, act_aim);
    let built = builder.build().unwrap();

    let config = KernelConfig {
        max_groups: 0,
        max_agents: 8,
        max_leases: 8,
        max_external_proposals: 4,
        mandatory: MandatoryLimits {
            max_feedback: 2,
            max_events_and_invalidations: 2,
            max_due_deadlines: 8,
            max_expiring_leases: 8,
            max_extension_mandatory: 2,
        },
    };
    let mut kernel = Kernel::new_owned(&built.brain, config).unwrap();
    for i in 0..8 {
        kernel
            .spawn_agent(AgentId(i as u64 + 1), PhaseSlot(i as u32))
            .unwrap();
    }
    let mut snap = kernel.alloc_snapshot();
    let mut ring = [kernel.alloc_snapshot(), kernel.alloc_snapshot()];
    let mut bad_snap = kernel.alloc_snapshot();
    let mut batch = BatchOutput::new_owned(32, 64, true);
    let mut digest_entries = [StageDigestEntry {
        step_index: 0,
        stage_id: krisix::snapshot::StageId::FreezeValidate,
        digest: [0; 32],
    }; 16];

    let mut wire_buf = [0u8; 64];
    let mut w = SectionWriter::new(&mut wire_buf[1..], KRISIXBN_MAGIC, 1).unwrap();
    w.push(
        SectionKind::CORE,
        krisix::wire_codec::CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        b"abc",
    )
    .unwrap();
    let wire_bytes = w.finish().unwrap();

    let world = ZeroAllocWorld {
        candidates: [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(3)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(4)),
            },
        ],
    };
    let mut trace = CountingTrace(0);

    // M2 spatial cold setup (preallocated once before the measured region).
    let gcfg = GridConfig {
        layer_params: Default::default(),
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(64),
        max_portals: 2,
        tile_pool_pages: 32,
    };
    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    let mut g_snap = grid.alloc_snapshot();
    // Four front and four back pages, with only one spare page for CoW.
    let mut tight_grid = ChunkedGridField::new_owned(GridConfig {
        tile_pool_pages: 9,
        ..gcfg
    })
    .unwrap();
    let mut pinned = tight_grid.alloc_snapshot();
    let grcfg = GraphConfig {
        layer_params: Default::default(),
        layers: 1,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
    };
    let g_nodes = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let mut graph = TacticalGraphField::new_owned(
        grcfg,
        &g_nodes,
        &[0, 1, 2],
        &[1, 0],
        &[NormalizedScore::ONE, NormalizedScore::ONE],
    )
    .unwrap();
    let mut gr_snap = graph.alloc_snapshot();
    let mut eqs = EqsPool::new_owned(4, 2).unwrap();
    let mut eqs_snap = eqs.alloc_snapshot();
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];

    // M3 HTN cold setup (preallocated once before the measured region).
    let htn_domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &[FactDef {
            kind: FactKind::Integer,
            default: FactValue::Integer(0),
        }],
        tasks: &[
            TaskDef::Compound {
                method_start: 0,
                method_len: 2,
            },
            TaskDef::Primitive {
                action: built.brain.actions()[0].id,
                default_target: TargetKey::Slot(SlotId(1)),
                target_fact: None,
                precond_start: 0,
                precond_len: 1,
                exec_cond_start: 0,
                exec_cond_len: 0,
                effect_start: 0,
                effect_len: 1,
            },
            TaskDef::Primitive {
                action: built.brain.actions()[1].id,
                default_target: TargetKey::None,
                target_fact: None,
                precond_start: 0,
                precond_len: 0,
                exec_cond_start: 0,
                exec_cond_len: 0,
                effect_start: 0,
                effect_len: 1,
            },
        ],
        // The first method speculatively increments the fact, then fails.
        // The second only succeeds if the planner rewound that effect correctly.
        methods: &[
            MethodDef {
                exec_cond_start: 0,
                exec_cond_len: 0,
                method_index: 0,
                precond_start: 0,
                precond_len: 0,
                subtask_start: 0,
                subtask_len: 2,
            },
            MethodDef {
                exec_cond_start: 0,
                exec_cond_len: 0,
                method_index: 1,
                precond_start: 0,
                precond_len: 0,
                subtask_start: 2,
                subtask_len: 1,
            },
        ],
        subtasks: &[TaskId(2), TaskId(1), TaskId(1)],
        conditions: &[krisix_htn::domain::FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Integer(0),
        }],
        effects: &[FactEffect {
            key: FactKey(0),
            op: FactEffectOp::AddInt(1),
            effect_type: EffectType::PlanAndExecute,
        }],
    })
    .unwrap();
    let htn_limits = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 32,
        max_plan_steps: 4,
        max_undo_entries: 8,
    };
    let mut htn = HtnPlanner::new_owned(&htn_domain, htn_limits, AgentId(1)).unwrap();
    let mut impossible = HtnPlanner::new_owned(&htn_domain, htn_limits, AgentId(2)).unwrap();
    let mut htn_snap = htn.alloc_snapshot();

    // M4 portable checkpoint scratch buffers (preallocated ONCE before measured region).
    let mut cp_scratch = vec![0u8; 64 * 1024];
    let mut cp_env_buf = vec![0u8; 64 * 1024];

    // Large-N (N >= 512) & new-protocol (KRISIXDL, HTN_PLANNER_SET, push_with, multi-worker)
    // cold setup — all preallocated ONCE before the measured zero-alloc region!
    const BIG_AGENTS: usize = 512;
    const BIG_LEASES: usize = 64;
    const BIG_PLANNERS: usize = 32;
    let big_world = LargeZeroAllocWorld {
        candidates: core::array::from_fn(|i| Candidate {
            target: TargetKey::Slot(SlotId((i + 1) as u32)),
        }),
    };
    let mut big_kernel = Kernel::new_owned(
        &built.brain,
        KernelConfig::for_brain(&built.brain, BIG_AGENTS, BIG_LEASES),
    )
    .unwrap();
    for i in 0..BIG_AGENTS {
        big_kernel
            .spawn_agent(AgentId((i + 1) as u64), PhaseSlot((i % 4) as u32))
            .unwrap();
    }
    let mut big_base = big_kernel.alloc_snapshot();
    let mut big_target = big_kernel.alloc_snapshot();
    let mut big_dst = big_kernel.alloc_snapshot();
    let mut big_batches: [BatchOutput<'static>; 4] =
        core::array::from_fn(|_| BatchOutput::new_owned(1024, 1024, true));
    let mut big_env = vec![0u8; 512 * 1024];

    let big_gcfg = GridConfig {
        layer_params: Default::default(),
        chunk_size: 4,
        chunks_x: 8,
        chunks_y: 8, // 64 tiles!
        floors: 1,
        layers: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(64),
        max_portals: 4,
        tile_pool_pages: 512,
    }
    .with_layer_diffusion(1, 0., 0.);
    let mut big_grid = ChunkedGridField::new_owned(big_gcfg).unwrap();
    let mut big_g_base = big_grid.alloc_snapshot();

    let mut big_eqs = EqsPool::new_owned(64, 4).unwrap();
    let mut big_eqs_snap = big_eqs.alloc_snapshot();
    let mut big_eqs_wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 64];
    let big_eqs_targets: [TargetKey; 64] =
        core::array::from_fn(|i| TargetKey::Slot(SlotId((i + 1) as u32)));
    struct StaticEqsSource<'a>(krisix_spatial::SourceStamp, &'a [TargetKey]);
    impl krisix_spatial::CandidateSource for StaticEqsSource<'_> {
        fn candidates(&self) -> (krisix_spatial::SourceStamp, &[TargetKey]) {
            (self.0, self.1)
        }
    }

    let mut big_planners: [HtnPlanner<'_, 'static>; BIG_PLANNERS] = core::array::from_fn(|i| {
        HtnPlanner::new_owned(&htn_domain, htn_limits, AgentId((i + 1) as u64)).unwrap()
    });
    let mut big_htn_snaps: [krisix_htn::planner::HtnSnapshot<'static>; BIG_PLANNERS] =
        core::array::from_fn(|i| big_planners[i].alloc_snapshot());
    let mut big_htn_dsts: [krisix_htn::planner::HtnSnapshot<'static>; BIG_PLANNERS] =
        core::array::from_fn(|i| big_planners[i].alloc_snapshot());
    let big_limits = WireLimits {
        max_bytes: 512 * 1024,
        max_sections: 16,
        max_section_bytes: 512 * 1024,
    };

    // FlowField & CrowdWorld cold setup (preallocated ONCE before measured zero-alloc region).
    let flow_cfg = FlowConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        max_goals: 4,
        max_portals: 4,
        layout_skew: FieldLayoutSkew(64),
        tile_pool_pages: 48,
    };
    let mut flow = FlowField::new_owned(flow_cfg).unwrap();
    let mut flow_snap = flow.alloc_snapshot();
    let mut flow_wire_buf = vec![0u8; 64 * 1024];
    let flow_query_cells = [
        flow.local_to_cell(0, 0, 0).unwrap(),
        flow.local_to_cell(0, 3, 4).unwrap(),
        flow.local_to_cell(1, 2, 2).unwrap(),
        flow.local_to_cell(1, 7, 7).unwrap(),
    ];
    let mut flow_query_out = [None; 4];
    let grid_batch_cells = [
        big_grid.local_to_cell(0, 0, 0).unwrap(),
        big_grid.local_to_cell(0, 5, 5).unwrap(),
        big_grid.local_to_cell(0, 12, 12).unwrap(),
        big_grid.local_to_cell(0, 20, 20).unwrap(),
    ];
    let mut grid_batch_out = [None; 4];
    let grid_batch_stamps = [
        (
            big_grid.local_to_cell(0, 4, 4).unwrap(),
            1u16,
            UtilityValue::try_new(1.5).unwrap(),
        ),
        (
            big_grid.local_to_cell(0, 18, 18).unwrap(),
            1u16,
            UtilityValue::try_new(2.0).unwrap(),
        ),
    ];

    let crowd_compiled = CompiledCrowdConfig::bind_owned(OwnedCrowdConfigSpec {
        archetypes: vec![
            CrowdArchetypeDef {
                id: CrowdArchetypeId(0),
                actions: krisix::brain::IndexRange::new(0, 2),
            },
            CrowdArchetypeDef {
                id: CrowdArchetypeId(1),
                actions: krisix::brain::IndexRange::new(1, 2),
            },
        ],
        archetype_actions: vec![CrowdActionId(0), CrowdActionId(1), CrowdActionId(2)],
        actions: vec![
            CrowdActionDef {
                id: CrowdActionId(0),
                priority: 10,
                aggregation: krisix::brain::Aggregation::Product,
                weight: UtilityValue::ONE,
                hysteresis_multiplier: UtilityValue::try_new(1.1).unwrap(),
                hysteresis_additive: UtilityValue::ZERO,
                considerations: krisix::brain::IndexRange::new(0, 1),
                min_commit_ticks: TickDelta(2),
                cooldown_ticks: TickDelta(1),
            },
            CrowdActionDef {
                id: CrowdActionId(1),
                priority: 20,
                aggregation: krisix::brain::Aggregation::CompensatedProduct,
                weight: UtilityValue::try_new(1.2).unwrap(),
                hysteresis_multiplier: UtilityValue::ONE,
                hysteresis_additive: UtilityValue::ZERO,
                considerations: krisix::brain::IndexRange::new(1, 2),
                min_commit_ticks: TickDelta(1),
                cooldown_ticks: TickDelta(1),
            },
            CrowdActionDef {
                id: CrowdActionId(2),
                priority: 30,
                aggregation: krisix::brain::Aggregation::Minimum,
                weight: UtilityValue::try_new(1.3).unwrap(),
                hysteresis_multiplier: UtilityValue::ONE,
                hysteresis_additive: UtilityValue::ZERO,
                considerations: krisix::brain::IndexRange::new(0, 2),
                min_commit_ticks: TickDelta(0),
                cooldown_ticks: TickDelta(0),
            },
        ],
        considerations: vec![
            CrowdConsideration {
                input: InputKey(0),
                domain_min: NormalizedScore::ZERO,
                domain_max: NormalizedScore::ONE,
                curve: ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            },
            CrowdConsideration {
                input: InputKey(1),
                domain_min: NormalizedScore::ZERO,
                domain_max: NormalizedScore::ONE,
                curve: ResponseCurve::Smoothstep {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            },
            CrowdConsideration {
                input: InputKey(2),
                domain_min: NormalizedScore::ZERO,
                domain_max: NormalizedScore::ONE,
                curve: ResponseCurve::Polynomial {
                    exponent: 2,
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            },
        ],
        lut_table: Vec::new(),
    })
    .unwrap();
    let crowd_cfg = CrowdWorldConfig::new(512, 8, 4);
    let mut crowd = CrowdWorld::new_owned(&crowd_compiled, crowd_cfg).unwrap();
    for i in 0..512u64 {
        let group = if i % 4 == 0 {
            CrowdGroup::Independent
        } else {
            CrowdGroup::Regiment(AgentId(i % 4))
        };
        let arch = CrowdArchetypeId((i % 2) as u16);
        crowd.spawn_unit(CrowdUnitId(i + 1), group, arch).unwrap();
    }
    let mut crowd_snap = crowd.alloc_snapshot();
    let mut crowd_batches = [crowd.alloc_batch_output(1), crowd.alloc_batch_output(1)];
    let mut crowd_wire_buf = vec![0u8; 64 * 1024];
    struct ZeroAllocCrowdView {
        tick: u64,
    }
    impl CrowdWorldView for ZeroAllocCrowdView {
        fn read_unit_input(
            &self,
            unit: CrowdUnitId,
            _group: CrowdGroup,
            input: InputKey,
        ) -> Result<NormalizedScore, CrowdError> {
            let mix = unit
                .0
                .wrapping_mul(37)
                .wrapping_add(u64::from(input.0) * 19)
                .wrapping_add(self.tick * 11);
            let raw = ((mix % 900) + 100) as f32 / 1000.0;
            NormalizedScore::try_new(raw).map_err(|_| CrowdError::InvalidInput)
        }
    }
    let despawn_agent_ids = [AgentId(401), AgentId(410), AgentId(420), AgentId(430)];
    let despawn_crowd_ids = [CrowdUnitId(10), CrowdUnitId(200), CrowdUnitId(450)];

    let mut handshake = Kernel::new_owned(&built.brain, config).unwrap();
    handshake.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let mut handshake_batch = handshake.alloc_batch_output(false);
    let mut handshake_snapshot = handshake.alloc_snapshot();
    let mut inflight = htn.alloc_snapshot();
    let mut owned_callbacks = CallbackEpochTable::new_owned(8);
    let mut owned_effects =
        EffectDeliveryReconciler::new_owned(8, 8, EdgeOverflowPolicy::SuppressNew);
    let mut registrations = [None; 8];
    let mut ledger = [LedgerEntry::default(); 8];
    let mut pending = [DeferredEntry::default(); 8];
    let mut rows = [CandidateBreakdown::default(); 8];
    let mut axes = [ConsiderationBreakdown::default(); 8];
    let mut counts = [CrowdActionCount::default(); 32];
    let mut summaries = [CrowdGroupSummary::default(); 4];
    let mut ranked = [krisix_spatial::eqs::EqsResult::default(); 4];

    let mut turns = Kernel::new_owned(&built.brain, config).unwrap();
    turns.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let mut turn_batch = turns.alloc_batch_output_with_top_k(4, true).unwrap();
    let mut retry = Kernel::new_owned(&built.brain, config).unwrap();
    for i in 1..=3 {
        retry.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
    }
    let mut retry_batch = retry.alloc_batch_output_with_top_k(3, false).unwrap();
    let mut reach = flow.alloc_reachable_scratch();
    let mut preview = htn.alloc_preview_buffers();
    let game = search_game::Game {
        nodes: &[Max(0, &[(1, 0)]), Roll(&[(2, 1), (3, 1)]), Leaf(3), Leaf(7)],
        reverse: true,
    };
    let limit = SearchBudget {
        max_depth: 3,
        max_actions_per_node: 2,
        max_nodes: 10,
        max_chance_expansions: 2,
        beam_width: 2,
    };
    let mut tree = TreeSearchEngine::new(limit, 2, || 0, 0, 0).unwrap();
    let mut beam = BeamSearchEngine::new(limit, 2, || 0, 0, 0).unwrap();
    let mut dual_builder = BrainBuilder::new(1, 1);
    let shared = dual_builder.add_group_slot("enabled", SlotValue::Bool(false));
    let cooldown = dual_builder.add_cooldown_group("skills");
    let one = dual_builder.add_quota_pool(
        "squad",
        1,
        krisix::brain::QuotaKeying::ByGroupAndVantageCell,
    );
    let two = dual_builder.add_quota_pool("vantage", 1, krisix::brain::QuotaKeying::ByVantageCell);
    let scope = dual_builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let skill = dual_builder.add_action(
        "skill",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .quota_pools(two, one, TickDelta(2))
            .cooldown_group(cooldown)
            .cooldown(TickDelta(4))
            .consideration(shared.as_input(), ResponseCurve::identity()),
    );
    dual_builder.scope_action(scope, skill);
    let dual = dual_builder.build().unwrap();
    let mut squad =
        Kernel::new_owned(&dual.brain, KernelConfig::for_brain(&dual.brain, 1, 2)).unwrap();
    let mut dual_batch = squad.alloc_batch_output(false);
    let mut saved = squad.alloc_snapshot();
    let mut other = squad.alloc_snapshot();
    let mut dual_bytes = [0; 2048];
    let mut dual_base = squad.alloc_snapshot();
    let positioned = TargetKey::positioned(grid_batch_cells[0], 42);
    let dual_world = ZeroAllocWorld {
        candidates: core::array::from_fn(|i| Candidate {
            target: TargetKey::positioned(grid_batch_cells[i], 42),
        }),
    };
    let mut graph_reach = graph.alloc_reachable_scratch();
    let mut nodes = [krisix_spatial::graph::ReachableNode::default(); 2];
    let mut actor_seeds = [RankedAction::default(); 4];
    let mut targets = [TargetKey::None; 4];
    let mut tt = [TtEntry::EMPTY; 8];
    let dag = search_game::Game {
        nodes: &[
            Max(0, &[(1, 1), (2, 0)]),
            Max(0, &[(3, 0)]),
            Max(0, &[(4, 1), (3, 0)]),
            Max(0, &[(5, 0)]),
            Leaf(5),
            Leaf(1),
        ],
        reverse: false,
    };
    let crowd_scales = [
        UtilityValue::try_new(0.5).unwrap(),
        UtilityValue::ZERO,
        UtilityValue::ONE,
    ];
    let other_overlay = CrowdGroupWeightOverlay::new(&crowd_compiled, &[]).unwrap();
    // ===== MEASURED HOT REGION: ZERO HEAP ALLOCATIONS PERMITTED =====
    let before = CALLS.load(Ordering::SeqCst);

    let group = krisix::identity::GroupId(0);
    squad.spawn_agent(AgentId(0), PhaseSlot(0)).unwrap();
    squad.register_group(group).unwrap();
    squad.capture(&mut dual_base).unwrap();
    squad
        .set_group_slots(
            group,
            &[krisix::brain::SlotUpdate {
                key: shared.key(),
                value: SlotValue::Bool(true),
            }],
        )
        .unwrap();
    squad
        .tick_all(
            &dual_world,
            Tick(0),
            1,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut dual_batch,
            &mut trace,
            None,
        )
        .unwrap();
    assert_eq!(squad.live_leases(), 2);
    squad.capture(&mut saved).unwrap();
    assert_eq!(squad.committed_slots()[0].target, positioned);
    for l in squad.active_leases() {
        assert_eq!(l.key.target, TargetKey::Cell(grid_batch_cells[0]));
    }
    let len = encode_core_delta(&dual_base, &saved, &mut dual_bytes).unwrap();
    assert_ne!(dual_bytes[169] & 0x80, 0);
    apply_core_delta_into(&dual_base, &dual_bytes[..len], &mut other).unwrap();
    squad.restore(&other).unwrap();
    assert_eq!(
        squad.read_group_slot(group, shared.key()),
        Ok(SlotValue::Bool(true))
    );
    let wire = encode_core_checkpoint(&saved, &mut dual_bytes).unwrap();
    decode_core_checkpoint_into(wire, &WireLimits::DEFAULT, &mut other).unwrap();
    squad.restore(&other).unwrap();
    squad
        .tick_all(
            &dual_world,
            Tick(2),
            1,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut dual_batch,
            &mut trace,
            None,
        )
        .unwrap();
    assert_eq!(squad.live_leases(), 0);
    assert_eq!(squad.agent_cooldown(AgentId(0), skill.0), Some(Tick(6)));
    squad.despawn_agent(AgentId(0)).unwrap();
    squad.unregister_group(group).unwrap();
    let scales = [UtilityValue::try_new(3.0).unwrap(), UtilityValue::ONE];
    let weights = ActionWeightOverlay::new(&built.brain, &scales).unwrap();
    let overlay = Some(&weights);
    let mut finalists = [ScoredCandidate::default(); 4];
    for (i, selection) in [
        SelectionPolicy::TopKSoftmax {
            k: 4,
            temperature: UtilityValue::ONE,
            min_score_ratio: NormalizedScore::ZERO,
            seed: 5,
            resample_incumbent: true,
        },
        SelectionPolicy::TopKFallback { k: 4 },
    ]
    .into_iter()
    .enumerate()
    {
        let tick = Tick(i as u64);
        let actor = AgentId(1);
        let plan = turns
            .plan_tick_with_options(
                &world,
                tick,
                0,
                true,
                TickOptions {
                    decision_set: DecisionSet::Only(actor),
                    selection,
                    overlay,
                },
            )
            .unwrap();
        let mode = ScoringMode::Pruned;
        black_box(
            turns
                .score_agent_top_k_into(
                    actor,
                    ChannelId(0),
                    &world,
                    tick,
                    SimdMode::Auto,
                    mode,
                    overlay,
                    &mut finalists,
                )
                .unwrap(),
        );
        black_box(
            turns
                .score_planned_agent_top_k_into(
                    &plan,
                    actor,
                    ChannelId(0),
                    &world,
                    SimdMode::Auto,
                    mode,
                    overlay,
                    &mut finalists,
                )
                .unwrap(),
        );
        black_box(
            turns
                .explain_agent_scoring_with_options_into(
                    actor,
                    &world,
                    tick,
                    selection,
                    overlay,
                    ExplainBuffers {
                        candidates: &mut rows[..2],
                        considerations: &mut axes[..1],
                    },
                )
                .unwrap(),
        );
        turns
            .run_batch_with_overlay(
                &plan,
                0..plan.work_count,
                &world,
                SimdMode::Auto,
                mode,
                overlay,
                &mut turn_batch,
            )
            .unwrap();
        black_box(
            turns
                .commit_tick(&plan, core::slice::from_ref(&turn_batch), &mut trace, None)
                .unwrap(),
        );
    }

    let plan = retry
        .plan_tick_with_options(
            &world,
            Tick(0),
            3,
            false,
            TickOptions {
                selection: SelectionPolicy::TopKFallback { k: 3 },
                ..Default::default()
            },
        )
        .unwrap();
    retry
        .run_batch(
            &plan,
            0..3,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut retry_batch,
        )
        .unwrap();
    let report = retry
        .commit_tick(&plan, core::slice::from_ref(&retry_batch), &mut trace, None)
        .unwrap();
    assert_eq!((report.quotas_granted, report.quotas_denied), (3, 3));
    assert_eq!(retry.live_leases(), 3);
    let mut seeds = [RankedAction::default(); 4];
    assert_eq!(
        seed_actions_from_iaus_into(
            &built.brain,
            root.0,
            ChannelId(0),
            AgentId(1),
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut [TargetKey::None; 4],
            None,
            overlay,
            &mut finalists,
            100,
            &[],
            &mut seeds
        ),
        Ok(4)
    );
    assert_eq!(
        seed_actor_actions_from_iaus_into(
            &built.brain,
            root.0,
            ChannelId(0),
            AgentId(1),
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut targets,
            None,
            overlay,
            &mut finalists,
            100,
            &[],
            &mut actor_seeds
        ),
        Ok(4)
    );
    for (attributed, seed) in actor_seeds.iter().zip(seeds) {
        assert_eq!(attributed.action.actor, AgentId(1));
        assert_eq!(attributed.action.action, seed.action);
    }
    let mut steps = [PvStep::default(); 3];
    let mut records = [ChanceBreakdown::default(); 2];
    let mut pv = PvLine::new(&mut steps, &mut records);
    for (max_chance_expansions, status) in
        [(2, SearchStatus::Complete), (1, SearchStatus::Incomplete)]
    {
        let budget = SearchBudget {
            max_chance_expansions,
            ..limit
        };
        for result in [
            tree_search_into(&game, &0, budget, &mut tree.buffers(), &mut pv),
            beam_search_into(&game, &0, budget, &mut beam.buffers(), &mut pv),
        ] {
            let r = result.unwrap();
            assert_eq!(
                (r.status, r.chance_expansions),
                (status, max_chance_expansions)
            );
            if status == SearchStatus::Complete {
                assert_eq!(r.best_score, SearchScore(5));
            }
        }
    }
    let cached = tree_search_with_tt_into(
        &dag,
        &0,
        StepKind::ContinueActor,
        limit,
        |&s| Some((s, s as u64)),
        &mut tt,
        &mut tree.buffers(),
        &mut pv,
    )
    .unwrap();
    assert_eq!((cached.tt_stats.hits, cached.tt_stats.cutoffs), (1, 1));
    assert_eq!(
        graph
            .reachable_from_into(
                0,
                1,
                |_, _, _, _| core::num::NonZeroU32::new(1),
                &mut graph_reach,
                &mut nodes
            )
            .unwrap()
            .written,
        2
    );
    assert_eq!(nodes[1].cost, 1);
    let mut reachable = [ReachableCell::default(); 8];
    assert_eq!(
        flow.reachable_from_into(flow_query_cells[0], 20, &mut reach, &mut reachable)
            .unwrap()
            .written,
        6
    );
    let center = grid.local_to_cell(0, 3, 3).unwrap();
    grid.set_cell(0, center, UtilityValue::ONE).unwrap();
    let generator = EqsGenerator::GridCylinder {
        center,
        radius: 2,
        floor_min: 0,
        floor_max: 0,
    };
    let ctx = EqsScoreContext {
        query: EqsQueryId(1),
        source: grid.source_stamp(),
        agent: AgentId(1),
        query_tag: 0,
    };
    let score = |_, _| EqsCandidateVerdict::Score(UtilityValue::ONE);
    assert_eq!(
        evaluate_top_k_into(&grid, generator, ctx, 16, 16, score, None, &mut ranked)
            .unwrap()
            .candidates_examined,
        13
    );
    assert_eq!(
        evaluate_slice_top_k_into(&g_nodes, ctx.source, ctx, 2, 2, score, &mut ranked)
            .unwrap()
            .written,
        2
    );
    grid.clear_layer(0).unwrap();
    assert_eq!(
        htn.preview_plan_into(
            TaskId(0),
            32,
            &mut preview,
            &mut [krisix_htn::planner::PlanStep::default(); 4]
        )
        .unwrap()
        .steps_written,
        1
    );

    // 1. M0 wire parse + score validation.
    let view =
        EnvelopeView::parse_with_limits(black_box(wire_bytes), &WireLimits::default()).unwrap();
    black_box(view.section(SectionKind::CORE));
    black_box(NormalizedScore::try_new(black_box(0.5)).unwrap());
    assert!(NormalizedScore::try_new(black_box(f32::NAN)).is_err());

    let mut borrowed_callbacks = CallbackEpochTable::from_buffers(&mut registrations);
    let mut borrowed_effects = EffectDeliveryReconciler::from_buffers(
        &mut ledger,
        &mut pending,
        EdgeOverflowPolicy::EvictOldest,
    );
    let summary = kernel
        .explain_agent_scoring_into(
            AgentId(1),
            &world,
            Tick(0),
            ExplainBuffers {
                candidates: &mut rows,
                considerations: &mut axes,
            },
        )
        .unwrap();
    assert_eq!(
        (summary.candidate_count, summary.consideration_count),
        (5, 5)
    );

    // 2. Steady-state multi-tick execution with tracing, stage digests, leases, and deadlines.
    for t in 0..10 {
        let mut db = StageDigestBuffer::new(&mut digest_entries);
        let report = kernel
            .tick_all(
                &world,
                Tick(t),
                8,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                Some(&mut db),
            )
            .unwrap();
        black_box(report.canonical_digest);
        let slot = &mut ring[(t % 2) as usize];
        if t >= 2 {
            assert_eq!(slot.min_next_tick(), Tick(t - 1));
            slot.mark_recycled();
        }
        kernel.capture_with_digest(slot).unwrap();
        assert_eq!(slot.canonical_digest(), Some(kernel.canonical_digest()));
        assert_eq!(slot.intent_digest(), Some(kernel.intent_digest()));
        if t == 0 {
            let key = kernel
                .active_execution(AgentId(1), ChannelId(1))
                .unwrap()
                .feedback_key(AgentId(1), ChannelId(1));
            for callbacks in [&mut owned_callbacks, &mut borrowed_callbacks] {
                let task = callbacks.register(Tick(0), key).unwrap();
                callbacks
                    .on_restore(Tick(1), |k| kernel.validate_feedback(k).is_ok())
                    .unwrap();
                assert_eq!(
                    callbacks.validate_callback(task.registration, &kernel),
                    Some(key)
                );
                assert!(callbacks.close(task.registration));
            }
            for effects in [&mut owned_effects, &mut borrowed_effects] {
                let edges = effects
                    .ingest_tick(Tick(0), kernel.committed_events(), |_, _| {})
                    .fired_edges;
                assert!(edges > 0);
                let deferred = [krisix::intent::IntentEvent::Enter(
                    kernel.committed_slots()[0],
                    krisix::intent::EffectDelivery::DeferredUntilSettlement,
                )];
                assert_eq!(
                    effects
                        .ingest_tick(Tick(0), &deferred, |_, _| panic!())
                        .queued_deferred,
                    1
                );
                effects.on_rollback(Tick(1));
                assert_eq!(
                    effects
                        .ingest_tick(Tick(0), kernel.committed_events(), |_, _| panic!())
                        .deduplicated_edges,
                    edges
                );
                assert_eq!(effects.advance_settlement(Tick(0), |_, _| {}).unwrap(), 1);
            }
        }
        if t == 3 {
            kernel.capture_with_digest(&mut snap).unwrap();
        }
    }

    kernel.restore(&ring[0]).unwrap();
    assert_eq!(Some(kernel.canonical_digest()), ring[0].canonical_digest());
    assert_eq!(ring[0].intent_digest(), Some(kernel.intent_digest()));
    // 3. Snapshot capture, restore, and recycle allocate nothing.
    bad_snap.mark_recycled();
    assert_eq!(kernel.restore(&bad_snap), Err(KrisixError::RestoreFailed));
    kernel.restore(&snap).unwrap();
    bad_snap.mark_recycled();

    // 4. Error paths (MandatoryOverload, UnhandledCompletion Fault, StaleFeedback) allocate nothing.
    let live = kernel.active_execution(AgentId(1), ChannelId(1)).unwrap();
    let fb = ActionFeedback {
        key: live.feedback_key(AgentId(1), ChannelId(1)),
        status: TaskStatus::Success,
    };
    kernel.push_feedback(fb).unwrap();
    let plan_err = kernel.plan_tick(&world, Tick(4), 8, false);
    assert_eq!(plan_err, Err(KrisixError::UnhandledCompletion));

    // Overflow mandatory feedback queue cleanly.
    kernel.push_feedback(fb).unwrap();
    assert_eq!(
        kernel.push_feedback(fb),
        Err(KrisixError::MandatoryOverload)
    );

    // Overflow mandatory events/invalidations queue cleanly.
    kernel
        .push_event(AgentEvent {
            agent: AgentId(1),
            event_code: 1,
        })
        .unwrap();
    kernel
        .push_invalidation(AgentInvalidation {
            agent: AgentId(1),
            channel: None,
        })
        .unwrap();
    assert_eq!(
        kernel.push_event(AgentEvent {
            agent: AgentId(2),
            event_code: 2,
        }),
        Err(KrisixError::MandatoryOverload)
    );

    // 5. M2 spatial diffusion, Tile-CoW snapshot/restore/recycle, graph diffusion, and EQS allocate nothing.
    tight_grid.capture(&mut pinned).unwrap();
    let pinned_digest = tight_grid.canonical_digest();
    assert_eq!(
        tight_grid.step_slice(Tick(0), 64, SimdMode::Auto),
        Err(krisix_spatial::SpatialError::CapacityExceeded)
    );
    assert_eq!(tight_grid.canonical_digest(), pinned_digest);
    assert!(!tight_grid.is_slice_in_progress());
    tight_grid.recycle(&mut pinned).unwrap();
    tight_grid.step_slice(Tick(0), 64, SimdMode::Auto).unwrap();
    grid.splat_stamp(
        0,
        CellKey {
            chunk_x: 0,
            chunk_y: 0,
            floor: 0,
            local_x: 1,
            local_y: 1,
        },
        2,
        UtilityValue::try_new(5.0).unwrap(),
    )
    .unwrap();
    let region = krisix_spatial::grid::GridRegion::Rect {
        min: grid.local_to_cell(0, 0, 0).unwrap(),
        max: grid.local_to_cell(0, 3, 3).unwrap(),
    };
    let mut visited = 0;
    grid.visit_region(region, true, |_| visited += 1).unwrap();
    assert_eq!(visited, 16);
    let score = |c: CellKey| f32::from(c.local_x) + 4.0 * f32::from(c.local_y);
    assert_eq!(
        grid.top_k_into(
            region,
            true,
            |c| UtilityValue::try_new(score(c)).ok(),
            &mut ranked
        )
        .unwrap(),
        4
    );
    let (best, value) = grid
        .arg_max_in_region(region, true, |c| Some(score(c)))
        .unwrap()
        .unwrap();
    assert_eq!(value, 15.0);
    assert_eq!(ranked[0].target, TargetKey::Cell(best));
    grid.capture(&mut g_snap).unwrap();
    let _ = grid.step_slice(Tick(0), 64, SimdMode::Auto).unwrap();
    let g_prep = grid.prepare_commit(Tick(1)).unwrap();
    grid.publish_commit(g_prep);
    black_box(grid.canonical_digest());
    let g_rprep = grid.prepare_restore(&g_snap).unwrap();
    grid.publish_restore(g_rprep);
    grid.recycle(&mut g_snap).unwrap();

    graph
        .set_node_value(0, 0, UtilityValue::try_new(4.0).unwrap())
        .unwrap();
    graph.capture(&mut gr_snap).unwrap();
    let _ = graph.step_slice(Tick(0), 16).unwrap();
    let gr_prep = graph.prepare_commit(Tick(1)).unwrap();
    graph.publish_commit(gr_prep);
    let gr_rprep = graph.prepare_restore(&gr_snap).unwrap();
    graph.publish_restore(gr_rprep);

    let request = EqsRequest {
        query_tag: 0,
        generator: Default::default(),
        agent: AgentId(1),
        top_k: 2,
        restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 1 },
        timeout: TickDelta(5),
    };
    let ids: [_; 4] =
        core::array::from_fn(|_| eqs.submit(request, graph.source_stamp(), Tick(0)).unwrap());
    let full = eqs.canonical_digest();
    assert_eq!(
        eqs.submit(request, graph.source_stamp(), Tick(0)),
        Err(krisix_spatial::SpatialError::CapacityExceeded)
    );
    assert_eq!(eqs.canonical_digest(), full);
    for id in &ids[1..] {
        assert!(eqs.release(*id));
    }
    eqs.step_queries(
        Tick(0),
        1,
        &graph,
        |_, _| Some(UtilityValue::ONE),
        &mut wakes,
    )
    .unwrap();
    graph.set_node_value(0, 1, UtilityValue::ONE).unwrap();
    eqs.step_queries(
        Tick(1),
        1,
        &graph,
        |_, _| Some(UtilityValue::ONE),
        &mut wakes,
    )
    .unwrap();
    let restarted = eqs.query_state(ids[0]).unwrap();
    assert_eq!(restarted.restarts_used, 1);
    assert_eq!(restarted.deadline, Tick(5));
    assert!(eqs.release(ids[0]));

    let qid = eqs
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            graph.source_stamp(),
            Tick(0),
        )
        .unwrap();
    eqs.capture(&mut eqs_snap).unwrap();
    let _ = eqs
        .step_queries(
            Tick(0),
            16,
            &graph,
            |_, _| Some(UtilityValue::try_new(0.75).unwrap()),
            &mut wakes,
        )
        .unwrap();
    let _ = black_box(
        propose_reservation_from_eqs(
            &eqs,
            qid,
            Tick(1),
            graph.source_stamp(),
            AgentId(1),
            &built.brain.actions()[0],
            krisix::brain::QuotaKeying::ByTargetSlot,
            |_| false,
            |_| true,
        )
        .unwrap(),
    );
    let e_rprep = eqs.prepare_restore(&eqs_snap).unwrap();
    eqs.publish_restore(e_rprep);

    // 6. M3 HTN planning, proposal building, commit, digest, and snapshot/restore allocate nothing.
    impossible
        .set_fact(FactKey(0), FactValue::Integer(1))
        .unwrap();
    impossible
        .begin_plan(
            TaskId(0),
            Tick(0),
            TickDelta(5),
            krisix_htn::planner::ReplanMode::Replace,
        )
        .unwrap();
    assert_eq!(
        impossible.step_plan(Tick(0), 32).0,
        krisix_htn::PlanOutcome::NoPlan
    );
    assert!(!impossible.has_staged_plan());
    assert_eq!(impossible.fact(FactKey(0)), Some(FactValue::Integer(1)));
    htn.begin_plan(
        TaskId(0),
        Tick(0),
        TickDelta(5),
        krisix_htn::planner::ReplanMode::Replace,
    )
    .unwrap();
    assert_eq!(htn.step_plan(Tick(0), 16).0, krisix_htn::PlanOutcome::Ready);
    htn.capture(&mut htn_snap).unwrap();
    let hp = htn
        .prepare_commit(Tick(1), StepCommitOutcome::None)
        .unwrap();
    htn.publish_commit(hp);
    assert_eq!(htn.active_plan().len(), 1);
    assert_eq!(htn.current_step().unwrap().action, act_cover.0);
    let step = htn.current_step();
    let proposal = htn
        .propose_current_step(
            &built.brain.actions()[0],
            UtilityValue::try_new(2.0).unwrap(),
            false,
        )
        .unwrap()
        .unwrap();
    handshake.push_external_proposal(proposal).unwrap();
    let plan = handshake.plan_tick(&world, Tick(2), 1, false).unwrap();
    handshake
        .run_batch(
            &plan,
            0..plan.work_count,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut handshake_batch,
        )
        .unwrap();
    let core = handshake
        .prepare_commit(&plan, core::slice::from_ref(&handshake_batch))
        .unwrap();
    let outcome = krisix_htn::resolve_step_commit_outcome(&handshake, &core, &htn, step).unwrap();
    let StepCommitOutcome::AcceptedInFlight(htn_key) = outcome else {
        panic!("HTN proposal lost")
    };
    let hp_acc = htn.prepare_commit(Tick(2), outcome).unwrap();
    handshake.publish_commit(core, &mut trace, None);
    htn.publish_commit(hp_acc);
    htn.verify_active_step_binding(&handshake).unwrap();
    handshake.capture(&mut handshake_snapshot).unwrap();
    htn.capture(&mut inflight).unwrap();
    let restore = handshake.prepare_restore(&handshake_snapshot).unwrap();
    let _ = htn
        .prepare_restore_with_kernel(&inflight, &restore)
        .unwrap();
    let hp2 = htn
        .prepare_commit(Tick(3), StepCommitOutcome::StepCompleted(htn_key))
        .unwrap();
    htn.publish_commit(hp2);
    let changes = htn
        .set_facts(&[krisix_htn::planner::FactUpdate {
            key: FactKey(0),
            value: FactValue::Integer(42),
        }])
        .unwrap();
    assert_eq!(changes.changed, 1);
    black_box(htn.canonical_digest());
    let h_rprep = htn.prepare_restore(&htn_snap).unwrap();
    htn.publish_restore(h_rprep);

    // 7. M4 portable Wire v1 config + checkpoint encode/decode + full prepare/publish across ALL 5 subsystems allocate nothing!
    let gcfg_val = grid.config();
    let cfg_n = encode_grid_config(&gcfg_val, &mut cp_scratch).unwrap();
    assert_eq!(cfg_n, grid_config_payload_len(&gcfg_val).unwrap());
    let _ = black_box(decode_grid_config(&cp_scratch[..cfg_n], FieldLayoutSkew(128), 32).unwrap());

    let cn = encode_snapshot_payload(&snap, &mut cp_scratch).unwrap();
    assert_eq!(cn, snapshot_payload_len(&snap).unwrap());
    decode_snapshot_payload_into(&cp_scratch[..cn], &mut bad_snap).unwrap();
    kernel.restore(&bad_snap).unwrap();
    let cp_env = encode_core_checkpoint(&snap, &mut cp_env_buf).unwrap();
    decode_core_checkpoint_into(cp_env, &WireLimits::default(), &mut bad_snap).unwrap();
    kernel.restore(&bad_snap).unwrap();

    let gn = encode_grid_checkpoint(&grid, &mut cp_scratch).unwrap();
    assert_eq!(gn, grid_checkpoint_len(&grid).unwrap());
    let gwp = prepare_grid_wire_restore(&grid, &cp_scratch[..gn]).unwrap();
    publish_grid_wire_restore(&mut grid, gwp);

    let grn = encode_graph_checkpoint(&gr_snap, &mut cp_scratch).unwrap();
    assert_eq!(grn, graph_checkpoint_len(&gr_snap).unwrap());
    decode_graph_checkpoint_into(&cp_scratch[..grn], &mut gr_snap).unwrap();
    let gr_wp = graph.prepare_restore(&gr_snap).unwrap();
    graph.publish_restore(gr_wp);

    let en = encode_eqs_checkpoint(&eqs_snap, &mut cp_scratch).unwrap();
    assert_eq!(en, eqs_checkpoint_len(&eqs_snap).unwrap());
    decode_eqs_checkpoint_into(&cp_scratch[..en], &mut eqs_snap).unwrap();
    let eq_wp = eqs.prepare_restore(&eqs_snap).unwrap();
    eqs.publish_restore(eq_wp);

    let hn = encode_htn_checkpoint(&htn_snap, &mut cp_scratch).unwrap();
    assert_eq!(hn, htn_checkpoint_len(&htn_snap).unwrap());
    decode_htn_checkpoint_into(&cp_scratch[..hn], &mut htn_snap).unwrap();
    let h_wp = htn.prepare_restore(&htn_snap).unwrap();
    htn.publish_restore(h_wp);

    // 8. Large-N (512 agents / 64 leases / 64 tiles / 64 EQS / 32 HTN planners) + KRISIXDL +
    //    HTN_PLANNER_SET + SectionWriter::push_with + 4-worker plan/run_batch/prepare/verdict/publish!
    for t in 0..3u64 {
        let plan = big_kernel
            .plan_tick(&big_world, Tick(t), BIG_AGENTS as u32, false)
            .unwrap();
        for (w, out) in big_batches.iter_mut().enumerate() {
            out.clear(true);
            big_kernel
                .run_batch(
                    &plan,
                    plan.worker_range(w, 4),
                    &big_world,
                    SimdMode::Auto,
                    ScoringMode::Pruned,
                    out,
                )
                .unwrap();
        }
        let prep = big_kernel.prepare_commit(&plan, &big_batches).unwrap();
        let _ = black_box(
            big_kernel
                .prepared_verdict(&prep, AgentId(1), ChannelId(0))
                .unwrap(),
        );
        let report = big_kernel.publish_commit(prep, &mut trace, None);
        black_box(report.quotas_granted);
        if t == 1 {
            big_kernel.capture_with_digest(&mut big_base).unwrap();
        } else if t == 2 {
            big_kernel.capture_with_digest(&mut big_target).unwrap();
        }
    }
    assert!(big_kernel.live_leases() >= 64);

    // Large-N 64-tile Grid KRISIXDL roundtrip via SectionWriter::push_with!
    big_grid.capture_with_digest(&mut big_g_base).unwrap();
    for (cx, cy) in [(0, 0), (3, 5), (7, 2), (7, 7)] {
        big_grid
            .set_cell(
                0,
                CellKey {
                    chunk_x: cx,
                    chunk_y: cy,
                    floor: 0,
                    local_x: 1,
                    local_y: 2,
                },
                UtilityValue::try_new(6.0).unwrap(),
            )
            .unwrap();
    }
    big_grid
        .set_cell(1, grid_batch_cells[0], UtilityValue::ONE)
        .unwrap();
    big_grid.step_slice(Tick(0), 2048, SimdMode::Auto).unwrap();
    let bg_prep = big_grid.prepare_commit(Tick(1)).unwrap();
    big_grid.publish_commit(bg_prep);
    let big_grid_target_digest = big_grid.canonical_digest();

    let expected_core_dl = core_delta_len(&big_base, &big_target).unwrap();
    let expected_grid_dl = grid_delta_len(&big_g_base, &big_grid).unwrap();
    let dl_bytes_len = {
        let mut sw = SectionWriter::new(&mut big_env, KRISIXDL_MAGIC, 2).unwrap();
        sw.push_with(
            SectionKind::CORE,
            CORE_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            |out| encode_core_delta(&big_base, &big_target, out),
        )
        .unwrap();
        sw.push_with(
            SectionKind::SPATIAL_GRID,
            SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            |out| encode_grid_delta(&big_g_base, &big_grid, out),
        )
        .unwrap();
        sw.finish().unwrap().len()
    };
    let dl_view =
        EnvelopeView::parse_with_support(&big_env[..dl_bytes_len], &big_limits, |kind, ver| {
            kind == SectionKind::SPATIAL_GRID && ver == SPATIAL_SCHEMA_VERSION
        })
        .unwrap();
    let core_dl = dl_view.section(SectionKind::CORE).unwrap();
    let grid_dl = dl_view.section(SectionKind::SPATIAL_GRID).unwrap();
    assert_eq!(core_dl.len(), expected_core_dl);
    assert_eq!(grid_dl.len(), expected_grid_dl);
    apply_core_delta_into(&big_base, core_dl, &mut big_dst).unwrap();
    let pk_big = big_kernel.prepare_restore(&big_dst).unwrap();
    big_kernel.publish_restore(pk_big);
    assert_eq!(
        Some(big_kernel.canonical_digest()),
        big_target.canonical_digest()
    );

    let pg_base = big_grid.prepare_restore(&big_g_base).unwrap();
    big_grid.publish_restore(pg_base);
    let pg_dl = prepare_grid_delta_restore(&big_grid, grid_dl).unwrap();
    publish_grid_delta_restore(&mut big_grid, pg_dl);
    assert_eq!(big_grid.canonical_digest(), big_grid_target_digest);
    big_grid.recycle(&mut big_g_base).unwrap();
    assert_eq!(
        big_grid.sample(1, grid_batch_cells[0]).unwrap().value,
        UtilityValue::ONE
    );
    let n = encode_grid_checkpoint(&big_grid, &mut cp_scratch).unwrap();
    big_grid.clear_layer(1).unwrap();
    let prepared = prepare_grid_wire_restore(&big_grid, &cp_scratch[..n]).unwrap();
    publish_grid_wire_restore(&mut big_grid, prepared);
    assert_eq!(big_grid.canonical_digest(), big_grid_target_digest);

    // Large-N 64-query EQS pool (submit + step + stamp visibility + snapshot/restore + release).
    let big_src = StaticEqsSource(big_grid.source_stamp(), &big_eqs_targets);
    let mut big_qids = [krisix_spatial::EqsQueryId(0); 64];
    for (i, slot) in big_qids.iter_mut().enumerate() {
        *slot = big_eqs
            .submit(
                EqsRequest {
                    query_tag: 0,
                    generator: Default::default(),
                    agent: AgentId((i + 1) as u64),
                    top_k: 4,
                    restart_policy: EqsRestartPolicy::FailOnChange,
                    timeout: TickDelta(10),
                },
                big_src.0,
                Tick(0),
            )
            .unwrap();
    }
    big_eqs
        .step_queries(
            Tick(0),
            64 * 64,
            &big_src,
            |a, t| match t {
                TargetKey::Slot(SlotId(s)) => {
                    UtilityValue::try_new((((a.agent.0 as u32 + s) % 10) + 1) as f32 * 0.1).ok()
                }
                _ => None,
            },
            &mut big_eqs_wakes,
        )
        .unwrap();
    big_eqs
        .step_queries(Tick(1), 0, &big_src, |_, _| None, &mut big_eqs_wakes)
        .unwrap();
    assert!(
        big_eqs
            .ready_results_for_stamp(big_qids[63], big_src.0)
            .is_some()
    );
    big_eqs.capture(&mut big_eqs_snap).unwrap();
    let be_rp = big_eqs.prepare_restore(&big_eqs_snap).unwrap();
    big_eqs.publish_restore(be_rp);
    for qid in big_qids {
        assert!(big_eqs.release(qid));
    }

    // Large-N 32-planner HTN_PLANNER_SET via SectionWriter::push_with + zero-alloc decode/restore.
    for (i, p) in big_planners.iter_mut().enumerate() {
        p.begin_plan(
            TaskId(0),
            Tick(0),
            TickDelta(8),
            krisix_htn::planner::ReplanMode::Replace,
        )
        .unwrap();
        let _ = p.step_plan(Tick(0), 16);
        let tok = p.prepare_commit(Tick(1), StepCommitOutcome::None).unwrap();
        p.publish_commit(tok);
        p.capture(&mut big_htn_snaps[i]).unwrap();
    }
    let snap_refs: [&krisix_htn::planner::HtnSnapshot<'static>; BIG_PLANNERS] =
        core::array::from_fn(|i| &big_htn_snaps[i]);
    let expected_set_len = htn_planner_set_len(&snap_refs).unwrap();
    let set_env_len = {
        let mut sw = SectionWriter::new(&mut big_env, KRISIXCP_MAGIC, 1).unwrap();
        sw.push_with(
            SectionKind::HTN_PLANNER_SET,
            HTN_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            |out| encode_htn_planner_set(&snap_refs, out),
        )
        .unwrap();
        sw.finish().unwrap().len()
    };
    let set_view =
        EnvelopeView::parse_with_support(&big_env[..set_env_len], &big_limits, |kind, ver| {
            kind == SectionKind::HTN_PLANNER_SET && ver == HTN_SCHEMA_VERSION
        })
        .unwrap();
    let set_payload = set_view.section(SectionKind::HTN_PLANNER_SET).unwrap();
    assert_eq!(set_payload.len(), expected_set_len);
    let mut dst_refs: [&mut krisix_htn::planner::HtnSnapshot<'static>; BIG_PLANNERS] =
        big_htn_dsts.each_mut();
    assert_eq!(
        decode_htn_planner_set_into(set_payload, &mut dst_refs),
        Ok(BIG_PLANNERS)
    );
    for (p, dst) in big_planners.iter_mut().zip(big_htn_dsts.iter()) {
        let ph = p.prepare_restore(dst).unwrap();
        p.publish_restore(ph);
    }

    // Grid batch/gradient helpers + Core batch despawn_agents zero-alloc checks.
    assert!(big_grid.sample_gradient(0, grid_batch_cells[1]).is_some());
    big_grid
        .sample_batch(0, &grid_batch_cells, &mut grid_batch_out)
        .unwrap();
    big_grid.splat_stamps_batch(0, &grid_batch_stamps).unwrap();
    assert_eq!(big_kernel.despawn_agents(&despawn_agent_ids), Ok(4));

    // FlowField sliced solve, F+1 publish, Tile-CoW snapshot/restore, and Wire v1 zero-alloc.
    let f_goal = flow.local_to_cell(1, 7, 7).unwrap();
    let f_wall = flow.local_to_cell(0, 3, 3).unwrap();
    flow.set_traversal_cost(f_wall, 0).unwrap();
    flow.set_goal(f_goal).unwrap();
    flow.add_portal(FlowPortal {
        from: flow.local_to_cell(0, 4, 4).unwrap(),
        to: flow.local_to_cell(1, 4, 4).unwrap(),
        cost: core::num::NonZeroU16::new(12).unwrap(),
    })
    .unwrap();
    let _ = flow.step_slice(Tick(0), 16).unwrap();
    flow.capture(&mut flow_snap).unwrap();
    let _ = flow.step_slice(Tick(0), u32::MAX).unwrap();
    let fp0 = flow.prepare_commit(Tick(0)).unwrap();
    assert!(!flow.publish_commit(fp0));
    let fp1 = flow.prepare_commit(Tick(1)).unwrap();
    assert!(flow.publish_commit(fp1));
    assert!(flow.sample_flow(flow_query_cells[0]).is_some());
    flow.sample_flow_batch(&flow_query_cells, &mut flow_query_out)
        .unwrap();
    let flow_expected = flow.canonical_digest();
    let flow_wire_len = flow_checkpoint_len(&flow).unwrap();
    let flow_written = encode_flow_checkpoint(&flow, &mut flow_wire_buf[..flow_wire_len]).unwrap();
    assert_eq!(flow_written, flow_wire_len);
    let fr = flow.prepare_restore(&flow_snap).unwrap();
    flow.publish_restore(fr);
    let fwr = prepare_flow_wire_restore(&flow, &flow_wire_buf[..flow_written]).unwrap();
    publish_flow_wire_restore(&mut flow, fwr);
    assert_eq!(flow.canonical_digest(), flow_expected);
    flow.recycle(&mut flow_snap).unwrap();

    // CrowdWorld 2-worker SIMD tick, group order, zero-CoW casualties, snapshot & Wire v1 zero-alloc.
    crowd
        .set_group_order(
            AgentId(1),
            CrowdGroupOrder {
                action: CrowdActionId(2),
                priority: 40,
                utility: UtilityValue::try_new(1.5).unwrap(),
            },
        )
        .unwrap();
    for t in 0..3u64 {
        let cv = ZeroAllocCrowdView { tick: t };
        let rows = [CrowdGroupWeightRow {
            group: CrowdGroup::Independent,
            scales: &crowd_scales,
        }];
        let overlay = CrowdGroupWeightOverlay::new(&crowd_compiled, &rows).unwrap();
        let cplan = crowd
            .plan_tick_with_overlay(Tick(t), Some(&overlay))
            .unwrap();
        assert!(
            crowd
                .run_batch_with_overlay(
                    &cplan,
                    cplan.worker_range(0, 2),
                    &cv,
                    SimdMode::Auto,
                    &mut crowd_batches[0],
                    Some(&other_overlay)
                )
                .is_err()
        );
        for (w, out) in crowd_batches.iter_mut().enumerate() {
            crowd
                .run_batch_with_overlay(
                    &cplan,
                    cplan.worker_range(w, 2),
                    &cv,
                    SimdMode::Auto,
                    out,
                    Some(&overlay),
                )
                .unwrap();
        }
        let cp = crowd.prepare_commit(&cplan, &crowd_batches).unwrap();
        let _ = crowd.publish_commit(cp, &crowd_batches);
    }
    let n = crowd.action_counts_into(&mut counts).unwrap();
    assert_eq!(counts[..n].iter().map(|row| row.count).sum::<u32>(), 512);
    assert_eq!(crowd.group_summaries_into(&mut summaries).unwrap(), 4);
    assert!(
        summaries
            .iter()
            .all(|g| g.live_count == 128 && g.awake_count == 128)
    );
    crowd.capture(&mut crowd_snap).unwrap();
    let free_before_casualties = crowd.free_pages();
    assert_eq!(crowd.despawn_units(&despawn_crowd_ids), Ok(3));
    assert_eq!(crowd.free_pages(), free_before_casualties);
    crowd.set_unit_sleep(CrowdUnitId(1), true).unwrap();
    let crowd_after_casualties = crowd.canonical_digest();
    let crowd_wire_len = crowd_checkpoint_len(&crowd).unwrap();
    let crowd_written =
        encode_crowd_checkpoint(&crowd, &mut crowd_wire_buf[..crowd_wire_len]).unwrap();
    assert_eq!(crowd_written, crowd_wire_len);
    let cr = crowd.prepare_restore(&crowd_snap).unwrap();
    crowd.publish_restore(cr);
    let cwr = prepare_crowd_wire_restore(&crowd, &crowd_wire_buf[..crowd_written]).unwrap();
    publish_crowd_wire_restore(&mut crowd, cwr);
    assert_eq!(crowd.canonical_digest(), crowd_after_casualties);
    crowd.recycle(&mut crowd_snap).unwrap();

    let after = CALLS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "hot path / snapshot / error paths performed {} heap allocations",
        after - before
    );
    assert!(trace.0 > 0);
}
