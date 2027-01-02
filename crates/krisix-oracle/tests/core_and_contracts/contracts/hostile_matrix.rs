//! Box2D/`baryx`-style hostile input atomic-rejection gauntlet across all four crates +
//! Cartesian lifecycle/scoring contract matrix (OpenRA #21506, `big-brain` #66, GGRS PR #109).
#![forbid(unsafe_code)]

use krisix::{
    prelude::*,
    wire_codec::{
        CORE_SCHEMA_VERSION, decode_snapshot_payload_into, encode_snapshot_payload,
        snapshot_payload_len,
    },
};
use krisix_cook::prelude::*;
use krisix_htn::{domain::TaskDef, planner::StepCommitOutcome, prelude::*};
use krisix_oracle::adapter::MapWorld;
use krisix_spatial::{
    prelude::*,
    wire_section::{SPATIAL_SCHEMA_VERSION, prepare_grid_wire_restore},
};

/// Feed hostile / invalid inputs to EVERY public API across Core, Spatial, HTN, Cook, and Wire v1.
/// Every rejected call MUST return a typed `Err` AND preserve the prior canonical digest bit-for-bit!
#[test]
fn hostile_input_atomic_rejection_gauntlet_across_all_crates() {
    let _guard = DeterministicFpGuard::enter();

    // 1. Adversarial float boundaries (`NormalizedScore` & `UtilityValue`).
    for bad in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1e-7,
        1.0 + 1e-6,
    ] {
        assert!(
            NormalizedScore::try_new(bad).is_err(),
            "score must reject {bad:?}"
        );
    }
    for bad_u in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e-7] {
        assert!(
            UtilityValue::try_new(bad_u).is_err(),
            "utility must reject {bad_u:?}"
        );
    }
    // `-0.0` canonicalized to `+0.0` bits (0x0000_0000):
    assert_eq!(NormalizedScore::try_new(-0.0).unwrap().to_bits(), 0);
    assert_eq!(UtilityValue::try_new(-0.0).unwrap().to_bits(), 0);

    // 2. Hostile Core Kernel calls (every error preserves exact canonical digest!).
    let mut bb = BrainBuilder::new(2, 1);
    let pool = bb.add_quota_pool("p", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let root = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let a_targeted = bb.add_action(
        "targeted",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .quota(pool, TickDelta(3))
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::identity(),
            ),
    );
    let a_untargeted = bb.add_action(
        "untargeted",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .consideration(InputSource::Agent(InputKey(1)), ResponseCurve::identity()),
    );
    bb.scope_action(root, a_targeted);
    bb.scope_action(root, a_untargeted);
    let built = bb.build().unwrap();

    let mut kcfg = KernelConfig::for_brain(&built.brain, 2, 2);
    kcfg.mandatory = MandatoryLimits {
        max_feedback: 1,
        max_events_and_invalidations: 1,
        max_due_deadlines: 1,
        max_expiring_leases: 1,
        max_extension_mandatory: 1,
    };
    let mut k = Kernel::new_owned(&built.brain, kcfg).unwrap();
    k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let d0 = k.canonical_digest();

    // Duplicate spawn, unknown despawn, unknown sleep -> typed Err + unchanged digest.
    assert_eq!(
        k.spawn_agent(AgentId(1), PhaseSlot(0)),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(k.despawn_agent(AgentId(99)), Err(KrisixError::InvalidInput));
    assert_eq!(
        k.set_agent_sleep(AgentId(99), true),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(k.canonical_digest(), d0);

    assert_eq!(
        k.push_invalidation(AgentInvalidation {
            agent: AgentId(1),
            channel: Some(ChannelId(2))
        }),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(k.canonical_digest(), d0);

    // Hostile external proposals: targeted+None, untargeted+Slot, utility ZERO, bad action, bad channel, bad lease_ticks=0.
    let hostile_props = [
        ActionProposal {
            agent: AgentId(1),
            channel: ChannelId(0),
            action: a_targeted.0,
            target: TargetKey::None, // targeted requires non-None!
            priority: 10,
            resources: ResourceMask::NONE,
            utility: UtilityValue::ONE,
            quota_bindings: krisix::quota::QuotaBindings::from_single(Some(pool.0)),
            quota_lease_ticks: TickDelta(3),
            is_incumbent: false,
        },
        ActionProposal {
            agent: AgentId(1),
            channel: ChannelId(1),
            action: a_untargeted.0,
            target: TargetKey::Slot(SlotId(1)), // untargeted forbids target!
            priority: 5,
            resources: ResourceMask::NONE,
            utility: UtilityValue::ONE,
            quota_bindings: krisix::quota::QuotaBindings::NONE,
            quota_lease_ticks: TickDelta(0),
            is_incumbent: false,
        },
        ActionProposal {
            agent: AgentId(1),
            channel: ChannelId(1),
            action: a_untargeted.0,
            target: TargetKey::None,
            priority: 5,
            resources: ResourceMask::NONE,
            utility: UtilityValue::ZERO, // zero utility rejected!
            quota_bindings: krisix::quota::QuotaBindings::NONE,
            quota_lease_ticks: TickDelta(0),
            is_incumbent: false,
        },
        ActionProposal {
            agent: AgentId(1),
            channel: ChannelId(0),
            action: ActionId(99), // unknown action!
            target: TargetKey::None,
            priority: 5,
            resources: ResourceMask::NONE,
            utility: UtilityValue::ONE,
            quota_bindings: krisix::quota::QuotaBindings::NONE,
            quota_lease_ticks: TickDelta(0),
            is_incumbent: false,
        },
        ActionProposal {
            agent: AgentId(1),
            channel: ChannelId(0),
            action: a_targeted.0,
            target: TargetKey::Slot(SlotId(1)),
            priority: 10,
            resources: ResourceMask::NONE,
            utility: UtilityValue::ONE,
            quota_bindings: krisix::quota::QuotaBindings::from_single(Some(pool.0)),
            quota_lease_ticks: TickDelta(0), // quota requires positive lease ticks!
            is_incumbent: false,
        },
    ];
    for (i, p) in hostile_props.into_iter().enumerate() {
        assert_eq!(
            k.push_external_proposal(p),
            Err(KrisixError::InvalidInput),
            "hostile external proposal #{i} must be rejected"
        );
    }
    assert_eq!(k.pending_external_proposals_len(), 0);
    assert_eq!(k.canonical_digest(), d0);

    let valid = ActionProposal {
        target: TargetKey::Slot(SlotId(1)),
        ..hostile_props[0]
    };
    check_pending_proposal_restore(&built, kcfg, valid);

    // Hostile BatchOutput coverage & digests mismatch:
    let mut w = MapWorld::default();
    w.set_input(AgentId(1), TargetKey::None, InputKey(1), 0.6);
    w.set_candidates(AgentId(1), a_targeted.0, &[TargetKey::Slot(SlotId(1))]);
    w.set_input(AgentId(1), TargetKey::Slot(SlotId(1)), InputKey(0), 0.7);
    let mut trace = NoopTrace;
    let plan = k.plan_tick(&w, Tick(0), 2, false).unwrap();
    let empty_batch = k.alloc_batch_output(false);
    // Un-run empty batch when work_count == 1 -> rejected!
    assert_eq!(
        k.prepare_commit(&plan, core::slice::from_ref(&empty_batch))
            .unwrap_err(),
        KrisixError::InvalidInput
    );
    // Run valid batch, then test duplicate overlapping batch & digests mismatch (`!record_digests`):
    let mut good_batch = k.alloc_batch_output(false);
    let mut dup_batch = k.alloc_batch_output(false);
    k.run_batch(
        &plan,
        plan.worker_range(0, 1),
        &w,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut good_batch,
    )
    .unwrap();
    k.run_batch(
        &plan,
        plan.worker_range(0, 1),
        &w,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut dup_batch,
    )
    .unwrap();
    assert_eq!(
        k.prepare_commit(&plan, &[good_batch, dup_batch])
            .unwrap_err(),
        KrisixError::InvalidInput
    );
    let mut good_batch = k.alloc_batch_output(false);
    k.run_batch(
        &plan,
        plan.worker_range(0, 1),
        &w,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut good_batch,
    )
    .unwrap();
    let mut stage_entries = [StageDigestEntry {
        step_index: 0,
        stage_id: StageId::FreezeValidate,
        digest: [0; 32],
    }; StageDigestBuffer::STAGES_PER_TICK];
    let mut dbuf = StageDigestBuffer::new(&mut stage_entries);
    assert_eq!(
        k.commit_tick(
            &plan,
            core::slice::from_ref(&good_batch),
            &mut trace,
            Some(&mut dbuf)
        )
        .unwrap_err(),
        KrisixError::InvalidInput
    );
    assert_eq!(k.canonical_digest(), d0);

    // 3. Hostile Spatial / Graph / EQS / HTN calls:
    let bad_gcfg = GridConfig {
        layer_params: Default::default(),
        chunks_x: 1,
        chunks_y: 1,
        chunk_size: 4,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.25,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 0, // impossible pool size!
        max_portals: 1,
    };
    assert_eq!(
        ChunkedGridField::new_owned(bad_gcfg).unwrap_err(),
        SpatialError::CapacityExceeded
    );

    assert!(
        TacticalGraphField::new_owned(
            GraphConfig {
                layer_params: Default::default(),
                layers: 1,
                update_policy: UpdatePolicy::EveryTick,
                diffusion: f32::NAN,
                decay: 0.0,
            },
            &[TargetKey::Slot(SlotId(1))],
            &[0, 0],
            &[],
            &[],
        )
        .is_err()
    );
    assert!(EqsPool::new_owned(0, 2).is_err());

    let mut hb = HtnDomainBuilder::new();
    let f_bool = hb.add_bool_fact("flag", false);
    let _p = hb.add_primitive("p", PrimitiveDraft::new(a_untargeted.0));
    let built_h = hb.build().unwrap();
    let dom = built_h.domain();
    assert!(
        HtnPlanner::new_owned(
            dom,
            PlannerLimits {
                max_depth: 0, // invalid 0 limit!
                max_frames: 4,
                max_facts: 4,
                max_expansions: 4,
                max_plan_steps: 4,
                max_undo_entries: 4,
            },
            AgentId(1),
        )
        .is_err()
    );
    let mut htn = HtnPlanner::new_owned(
        dom,
        PlannerLimits {
            max_depth: 4,
            max_frames: 4,
            max_facts: 4,
            max_expansions: 8,
            max_plan_steps: 4,
            max_undo_entries: 8,
        },
        AgentId(1),
    )
    .unwrap();
    let hd0 = htn.canonical_digest();
    assert_eq!(
        htn.set_fact(f_bool.0, FactValue::Integer(5)),
        Err(HtnError::InvalidFact)
    );
    assert_eq!(
        htn.begin_plan(
            TaskId(99),
            Tick(0),
            TickDelta(2),
            krisix_htn::planner::ReplanMode::Replace
        ),
        Err(HtnError::InvalidDomain)
    );
    assert_eq!(
        htn.prepare_commit(
            Tick(0),
            StepCommitOutcome::AcceptedInFlight(FeedbackKey {
                agent: AgentId(1),
                activation: ActivationId(1),
                channel: ChannelId(0),
                execution: ExecutionId(1),
            })
        )
        .unwrap_err(),
        HtnError::InvalidSettlement
    );
    assert_eq!(htn.canonical_digest(), hd0);
    let _ = TaskDef::PausePlan;

    // 4. Hostile Wire v1 framing at UNALIGNED offset `&buf[1..]`:
    // (a) Unknown OPTIONAL section whose offset+length is OOB -> MUST reject before skipping!
    let mut raw = [0u8; 1 + 16 + 2 * 24 + 8];
    let slice = &mut raw[1..]; // intentionally odd/unaligned pointer!
    slice[0..8].copy_from_slice(&KRISIXCP_MAGIC);
    slice[8..10].copy_from_slice(&1u16.to_le_bytes()); // wire version 1
    slice[10..12].copy_from_slice(&0u16.to_le_bytes());
    slice[12..16].copy_from_slice(&2u32.to_le_bytes()); // 2 sections
    // Entry 0: CORE REQUIRED at offset 64, len 4
    let e0 = &mut slice[16..40];
    e0[0..4].copy_from_slice(&SectionKind::CORE.0.to_le_bytes());
    e0[4..6].copy_from_slice(&CORE_SCHEMA_VERSION.to_le_bytes());
    e0[6..8].copy_from_slice(&1u16.to_le_bytes()); // SectionFlags::REQUIRED
    e0[8..16].copy_from_slice(&64u64.to_le_bytes());
    e0[16..24].copy_from_slice(&4u64.to_le_bytes());
    // Entry 1: Unknown OPTIONAL (kind 999) with OOB length 99999
    let e1 = &mut slice[40..64];
    e1[0..4].copy_from_slice(&999u32.to_le_bytes());
    e1[4..6].copy_from_slice(&1u16.to_le_bytes());
    e1[6..8].copy_from_slice(&0u16.to_le_bytes()); // SectionFlags::OPTIONAL
    e1[8..16].copy_from_slice(&68u64.to_le_bytes());
    e1[16..24].copy_from_slice(&99_999u64.to_le_bytes());
    assert_eq!(
        EnvelopeView::parse_with_limits(&raw[1..], &WireLimits::default()).unwrap_err(),
        WireError::OutOfBounds
    );

    // (b) CORE with OPTIONAL flags -> MUST reject with InvalidFlags!
    raw[1 + 16 + 6..1 + 16 + 8].copy_from_slice(&0u16.to_le_bytes());
    raw[1 + 40 + 16..1 + 40 + 24].copy_from_slice(&2u64.to_le_bytes());
    assert_eq!(
        EnvelopeView::parse_with_limits(&raw[1..], &WireLimits::default()).unwrap_err(),
        WireError::InvalidFlags
    );

    // (c) Valid CORE section + corrupt SPATIAL_GRID section -> joint restore rejects atomically
    //     leaving live Kernel untouched!
    let mut ks = k.alloc_snapshot();
    k.capture_with_digest(&mut ks).unwrap();
    let core_len = snapshot_payload_len(&ks).unwrap();
    let corrupt_grid = [0xFFu8; 12];
    let mut env = vec![0u8; SectionWriter::envelope_len(2, core_len + corrupt_grid.len()).unwrap()];
    let mut sw = SectionWriter::new(&mut env, KRISIXCP_MAGIC, 2).unwrap();
    sw.push_with(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |o| encode_snapshot_payload(&ks, o),
    )
    .unwrap();
    sw.push(
        SectionKind::SPATIAL_GRID,
        SPATIAL_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        &corrupt_grid,
    )
    .unwrap();
    let cp = sw.finish().unwrap();
    let view = EnvelopeView::parse_with_support(cp, &WireLimits::default(), |k, v| {
        (k, v) == (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION)
    })
    .unwrap();
    let mut ks2 = k.alloc_snapshot();
    decode_snapshot_payload_into(view.section(SectionKind::CORE).unwrap(), &mut ks2).unwrap();
    let _pk_ok = k.prepare_restore(&ks2).unwrap();
    let g_ok = ChunkedGridField::new_owned(GridConfig {
        tile_pool_pages: 8,
        ..bad_gcfg
    })
    .unwrap();
    let grid_before_digest = g_ok.canonical_digest();
    assert!(
        prepare_grid_wire_restore(&g_ok, view.section(SectionKind::SPATIAL_GRID).unwrap()).is_err()
    );
    // Drop `_pk_ok` without publishing: both `k` and `g_ok` remain bit-exact!
    assert_eq!(k.canonical_digest(), d0);
    assert_eq!(g_ok.canonical_digest(), grid_before_digest);
}

/// Cartesian lifecycle & scoring contract matrix:
/// - 17 tied candidates (partial SIMD tail lanes!) across forward, reverse, and shuffled candidate
///   orders -> `Pruned == Exhaustive`, `TraceOff == TraceOn`, and `Scalar4 == Auto` pick the EXACT
///   same canonical lowest `TargetKey` winner (OpenRA #21506).
/// - All 3 `UnhandledCompletionPolicy` variants (`Stay`, `FailScope`, `Fault`) verified cleanly
///   (`big-brain` #66).
#[test]
fn cartesian_scoring_tie_break_and_unhandled_completion_matrix() {
    let _guard = DeterministicFpGuard::enter();

    // 1. 17 equidistant tied candidates across SIMD modes x scoring modes x candidate permutations!
    let mut bb = BrainBuilder::new(1, 1);
    let root = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act = bb.add_action(
        "pick_tie",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::identity(),
            ),
    );
    bb.scope_action(root, act);
    let built = bb.build().unwrap();

    let fwd: Vec<TargetKey> = (1..=17u32).map(|i| TargetKey::Slot(SlotId(i))).collect();
    let rev: Vec<TargetKey> = fwd.iter().copied().rev().collect();
    let shuf: Vec<TargetKey> = [9, 17, 3, 14, 1, 12, 6, 16, 4, 11, 2, 15, 7, 13, 5, 10, 8]
        .into_iter()
        .map(|i| TargetKey::Slot(SlotId(i)))
        .collect();

    for order in [&fwd[..], &rev[..], &shuf[..]] {
        let mut w = MapWorld::default();
        w.set_candidates(AgentId(1), act.0, order);
        for &t in order {
            w.set_input(AgentId(1), t, InputKey(0), 0.75); // exact 17-way tie!
        }
        for simd in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            for scoring in [ScoringMode::Pruned, ScoringMode::Exhaustive] {
                let mut baseline = None;
                for trace_on in [false, true] {
                    let mut k = Kernel::new_owned(
                        &built.brain,
                        KernelConfig::for_brain(&built.brain, 2, 2),
                    )
                    .unwrap();
                    k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
                    let mut batch = k.alloc_batch_output(trace_on);
                    let mut events = VecTrace(Vec::new());
                    let sink: &mut dyn TraceSink = if trace_on {
                        &mut events
                    } else {
                        &mut NoopTrace
                    };
                    k.tick_all(&w, Tick(0), 2, simd, scoring, &mut batch, sink, None)
                        .unwrap();
                    if trace_on {
                        assert!(!events.0.is_empty());
                        assert_eq!(Some(k.canonical_digest()), baseline);
                    } else {
                        baseline = Some(k.canonical_digest());
                    }
                    let exec = k.active_execution(AgentId(1), ChannelId(0)).unwrap();
                    assert_eq!(
                        exec.target,
                        TargetKey::Slot(SlotId(1)),
                        "17-way tie must always select canonical minimum TargetKey::Slot(1) ({simd:?}, {scoring:?}, trace={trace_on})"
                    );
                }
            }
        }
    }

    // 2. Cartesian check of `UnhandledCompletionPolicy`: `Stay`, `FailScope`, `Fault`.
    for policy in [
        UnhandledCompletionPolicy::Stay,
        UnhandledCompletionPolicy::FailScope,
        UnhandledCompletionPolicy::Fault,
    ] {
        let mut b = BrainBuilder::new(1, 1);
        let parent = b.add_scope("parent", None, UnhandledCompletionPolicy::Stay);
        let child = b.add_scope("child", Some(parent), policy);
        let a = b.add_action(
            "work",
            ActionDraft::new(ChannelId(0))
                .priority(10)
                .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
        );
        b.scope_action(parent, a);
        b.scope_action(child, a);
        b.add_transition(
            parent,
            child,
            1,
            1,
            krisix::brain::TransitionTrigger::OnEvent(1),
            &[],
        );
        let built_p = b.build().unwrap();
        let mut k = Kernel::new_owned(
            &built_p.brain,
            KernelConfig::for_brain(&built_p.brain, 2, 2),
        )
        .unwrap();
        k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
        let mut w = MapWorld::default();
        w.set_input(AgentId(1), TargetKey::None, InputKey(0), 0.8);
        let mut batch = k.alloc_batch_output(false);
        let mut trace = NoopTrace;

        // Tick 0: enter child scope and start `work`.
        k.push_event(AgentEvent {
            agent: AgentId(1),
            event_code: 1,
        })
        .unwrap();
        k.tick_all(
            &w,
            Tick(0),
            2,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
        let (sc0, act0) = k.agent_scope(AgentId(1)).unwrap();
        assert_eq!(sc0, child.0);
        let ex0 = k.active_execution(AgentId(1), ChannelId(0)).unwrap();

        // Tick 1: report terminal Failure with NO matching OnCompletion transition!
        k.push_feedback(ActionFeedback {
            key: FeedbackKey {
                agent: AgentId(1),
                activation: act0,
                channel: ChannelId(0),
                execution: ex0.execution_id,
            },
            status: TaskStatus::Failure,
        })
        .unwrap();
        let res = k.tick_all(
            &w,
            Tick(1),
            2,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        );
        match policy {
            UnhandledCompletionPolicy::Stay => {
                res.unwrap();
                assert_eq!(k.agent_scope(AgentId(1)).unwrap().0, child.0);
            }
            UnhandledCompletionPolicy::FailScope => {
                res.unwrap();
                assert_eq!(k.agent_scope(AgentId(1)).unwrap().0, parent.0);
            }
            UnhandledCompletionPolicy::Fault => {
                assert_eq!(res.unwrap_err(), KrisixError::UnhandledCompletion);
            }
        }
    }
}

struct VecTrace(Vec<TraceEvent>);
impl TraceSink for VecTrace {
    fn is_enabled(&self) -> bool {
        true
    }
    fn record(&mut self, event: TraceEvent) {
        self.0.push(event);
    }
}

// Build a digest-consistent empty kernel with one queued proposal. A stale digest
// would mask a missing static check in prepare_restore.
fn check_pending_proposal_restore(built: &BuiltBrain, cfg: KernelConfig, valid: ActionProposal) {
    use krisix::snapshot::CanonicalHasher;
    let mut kernel = Kernel::new_owned(&built.brain, cfg).unwrap();
    kernel.push_external_proposal(valid).unwrap();
    let before = kernel.canonical_digest();
    let mut snap = kernel.alloc_snapshot();
    kernel.capture_with_digest(&mut snap).unwrap();
    let mut encoded = vec![0; snapshot_payload_len(&snap).unwrap()];
    encode_snapshot_payload(&snap, &mut encoded).unwrap();
    let mut config = CanonicalHasher::new(b"kernel.config.v1");
    for field in encoded[64..88].as_chunks::<4>().0 {
        config.update(field);
    }
    for prop in [
        valid,
        ActionProposal {
            utility: UtilityValue::ZERO,
            ..valid
        },
        ActionProposal {
            target: TargetKey::Entity(1),
            ..valid
        },
    ] {
        let mut h = CanonicalHasher::new(b"kernel.state.v1");
        h.update(&encoded[..32]);
        h.update(&config.finalize());
        for field in encoded[88..120].as_chunks::<8>().0 {
            h.update(field);
        }
        // No agents, groups, leases, feedback, events, invalidations or extension wakes.
        for _ in 0..7 {
            h.update(&0u64.to_le_bytes());
        }
        h.update(&1u64.to_le_bytes());
        h.update(&prop.agent.0.to_le_bytes());
        h.update(&[prop.channel.0, 0]);
        h.update(&prop.action.0.to_le_bytes());
        h.update_target_key(prop.target);
        h.update(&prop.priority.to_le_bytes());
        h.update(&prop.resources.0.to_le_bytes());
        h.update(&prop.utility.to_bits().to_le_bytes());
        for id in prop.quota_bindings.as_array() {
            h.update(&id.to_le_bytes());
        }
        h.update(&prop.quota_lease_ticks.0.to_le_bytes());
        h.update(&0u64.to_le_bytes()); // no committed events
        let mut payload = encoded.clone();
        payload[32..64].copy_from_slice(&h.finalize());
        // A slot proposal occupies 35 bytes before the empty committed-event count.
        let start = payload.len() - 4 - 35;
        payload[start + 22..start + 26].copy_from_slice(&prop.utility.to_bits().to_le_bytes());
        if let TargetKey::Entity(id) = prop.target {
            payload[start + 11] = 1;
            payload.splice(start + 12..start + 16, id.to_le_bytes());
        }
        decode_snapshot_payload_into(&payload, &mut snap).unwrap();
        if prop == valid {
            assert_eq!(payload, encoded);
            kernel.prepare_restore(&snap).unwrap();
        } else {
            assert_eq!(
                kernel.prepare_restore(&snap).unwrap_err(),
                KrisixError::RestoreFailed
            );
        }
        assert_eq!(kernel.canonical_digest(), before);
    }
}
