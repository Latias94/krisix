//! Keep this binary single-test so the global counter isolates one measured region (D7 & D8).

use core::{
    alloc::{GlobalAlloc, Layout},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering},
};
use krisix::{
    brain::{ActionDeliveryPolicy, InputSource, ResponseCurve, SlotValue},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{
        ActionId, ActivationId, AgentId, CellKey, ChannelId, ExecutionId, InputKey, PhaseSlot,
        SlotId, TargetKey,
    },
    intent::{ActionFeedback, FeedbackKey, ResourceMask, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig, StageDigestBuffer},
    scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem, MandatoryLimits},
    score::{NormalizedScore, UtilityValue},
    snapshot::{SnapshotContract, StageDigestEntry},
    tick::{Tick, TickDelta},
    wire::*,
    wire_codec::{
        decode_core_checkpoint_into, decode_snapshot_payload_into, encode_core_checkpoint,
        encode_snapshot_payload, snapshot_payload_len,
    },
    world::{Candidate, CandidateBatch, TraceEvent, TraceSink, WorldView},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use krisix_htn::{
    EffectType, FactKey, FactKind, FactValue, PlannerLimits,
    domain::{
        CompiledDomain, DomainSpec, FactDef, FactEffect, FactEffectOp, MethodDef, TaskDef, TaskId,
    },
    planner::{HtnPlanner, StepCommitOutcome},
    wire_section::{decode_htn_checkpoint_into, encode_htn_checkpoint, htn_checkpoint_len},
};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, GridConfig},
    reservation::propose_reservation_from_eqs,
    wire_section::{
        decode_eqs_checkpoint_into, decode_graph_checkpoint_into, decode_grid_config,
        encode_eqs_checkpoint, encode_graph_checkpoint, encode_grid_checkpoint, encode_grid_config,
        eqs_checkpoint_len, graph_checkpoint_len, grid_checkpoint_len, grid_config_payload_len,
        prepare_grid_wire_restore, publish_grid_wire_restore,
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
    let pool = builder.add_quota_pool("cover", 1, true);
    let _tr = builder.add_transient_slot("t0", SlotValue::Int(0));
    let _pe = builder.add_persistent_slot("p0", SlotValue::Int(0));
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
    let mut snap = kernel.alloc_snapshot().unwrap();
    let mut ring = [
        kernel.alloc_snapshot().unwrap(),
        kernel.alloc_snapshot().unwrap(),
    ];
    let mut bad_snap = kernel.alloc_snapshot().unwrap();
    let mut batch = BatchOutput::new_owned(32, 64, true);
    let mut digest_entries = [StageDigestEntry {
        step_index: 0,
        stage_id: krisix::snapshot::StageId::FreezeValidate,
        digest: [0; 32],
    }; 16];

    let mut wire_buf = [0u8; 64];
    let mut w = SectionWriter::new(&mut wire_buf[1..], KRISIXBN_MAGIC, 1).unwrap();
    w.push(SectionKind::CORE, 1, SectionFlags::REQUIRED, b"abc")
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
    let mut g_snap = grid.alloc_snapshot().unwrap();
    // Four front and four back pages, with only one spare page for CoW.
    let mut tight_grid = ChunkedGridField::new_owned(GridConfig {
        tile_pool_pages: 9,
        ..gcfg
    })
    .unwrap();
    let mut pinned = tight_grid.alloc_snapshot().unwrap();
    let grcfg = GraphConfig {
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
                method_index: 0,
                precond_start: 0,
                precond_len: 0,
                subtask_start: 0,
                subtask_len: 2,
            },
            MethodDef {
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

    // ===== MEASURED HOT REGION: ZERO HEAP ALLOCATIONS PERMITTED =====
    let before = CALLS.load(Ordering::SeqCst);

    // 1. M0 wire parse + score validation.
    let view =
        EnvelopeView::parse_with_limits(black_box(wire_bytes), &WireLimits::default()).unwrap();
    black_box(view.section(SectionKind::CORE));
    black_box(NormalizedScore::try_new(black_box(0.5)).unwrap());
    assert!(NormalizedScore::try_new(black_box(f32::NAN)).is_err());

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
            kernel.recycle(slot);
        }
        kernel.capture(slot).unwrap();
        assert_eq!(slot.canonical_digest(), kernel.canonical_digest());
        if t == 3 {
            kernel.capture(&mut snap).unwrap();
        }
    }

    kernel.restore(&ring[0]).unwrap();
    assert_eq!(kernel.canonical_digest(), ring[0].canonical_digest());
    // 3. Snapshot capture, restore, and recycle allocate nothing.
    kernel.recycle(&mut bad_snap);
    assert_eq!(kernel.restore(&bad_snap), Err(KrisixError::RestoreFailed));
    kernel.restore(&snap).unwrap();
    kernel.recycle(&mut bad_snap);

    // 4. Error paths (MandatoryOverload, UnhandledCompletion Fault, StaleFeedback) allocate nothing.
    let live = kernel.active_execution(AgentId(1), ChannelId(1)).unwrap();
    let fb = ActionFeedback {
        key: live.feedback_key(AgentId(1), ChannelId(1)),
        status: TaskStatus::Success,
    };
    kernel.push_feedback(fb).unwrap();
    let plan_err = kernel.plan_tick(&world, Tick(4), 8, &mut trace, None);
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
    tight_grid.recycle(&mut pinned);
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
    grid.capture(&mut g_snap).unwrap();
    let _ = grid.step_slice(Tick(0), 64, SimdMode::Auto).unwrap();
    let g_prep = grid.prepare_commit(Tick(1)).unwrap();
    grid.publish_commit(g_prep);
    black_box(grid.canonical_digest());
    let g_rprep = grid.prepare_restore(&g_snap).unwrap();
    grid.publish_restore(g_rprep);
    grid.recycle(&mut g_snap);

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
        .begin_plan(TaskId(0), Tick(0), TickDelta(5), false)
        .unwrap();
    assert_eq!(
        impossible.step_plan(Tick(0), 32).0,
        krisix_htn::PlanOutcome::NoPlan
    );
    assert!(!impossible.has_staged_plan());
    assert_eq!(impossible.fact(FactKey(0)), Some(FactValue::Integer(1)));
    htn.begin_plan(TaskId(0), Tick(0), TickDelta(5), false)
        .unwrap();
    assert_eq!(htn.step_plan(Tick(0), 16).0, krisix_htn::PlanOutcome::Ready);
    htn.capture(&mut htn_snap).unwrap();
    let hp = htn
        .prepare_commit(Tick(1), StepCommitOutcome::None)
        .unwrap();
    htn.publish_commit(hp);
    assert_eq!(htn.active_plan().len(), 1);
    assert_eq!(htn.current_step().unwrap().action, act_cover.0);
    let _ = black_box(
        htn.propose_current_step(
            &built.brain.actions()[0],
            UtilityValue::try_new(0.8).unwrap(),
            false,
        )
        .unwrap(),
    );
    let htn_key = FeedbackKey {
        agent: AgentId(1),
        activation: ActivationId(1),
        channel: ChannelId(0),
        execution: ExecutionId(1),
    };
    let hp_acc = htn
        .prepare_commit(Tick(2), StepCommitOutcome::AcceptedInFlight(htn_key))
        .unwrap();
    htn.publish_commit(hp_acc);
    let hp2 = htn
        .prepare_commit(Tick(3), StepCommitOutcome::StepCompleted(htn_key))
        .unwrap();
    htn.publish_commit(hp2);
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
    let cp_env = encode_core_checkpoint(&snap, &mut cp_scratch, &mut cp_env_buf).unwrap();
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

    let after = CALLS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "hot path / snapshot / error paths performed {} heap allocations",
        after - before
    );
    assert!(trace.0 > 0);
}
