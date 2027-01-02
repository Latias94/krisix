//! Compiled doc-recipe tests (P1-9) and expanded independent-reference differential checks (P1-8).
//!
//! Exercises the exact host integration patterns documented in `README.md` and
//! `docs/host-integration.md` (including `HostBranchEpoch` abandoned-callback retirement,
//! D9 counter-reuse protection, `EffectDelivery` handling, and joint restore barriers)
//! plus differential checks against the expanded pure-`std` reference models in
//! `krisix_oracle::{reference, m1_ref, m3_ref}`.
#![forbid(unsafe_code)]

use krisix::reconcile::{CallbackEpochTable, EdgeOverflowPolicy, EffectDeliveryReconciler};
use std::collections::BTreeMap;

use krisix::{
    brain::{ActionDeliveryPolicy, InputSource, ResponseCurve},
    iaus::ScoringMode,
    identity::{ActionId, AgentId, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{
        EffectDelivery, FeedbackKey, IntentEvent, ResourceMask, TaskStatus,
        UnhandledCompletionPolicy,
    },
    pipeline::{Kernel, KernelConfig},
    quota::ActionProposal,
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
    wire::{KRISIXCP_MAGIC, KRISIXDL_MAGIC, SectionFlags, SectionKind, SectionWriter, WireLimits},
    wire_codec::{
        CORE_SCHEMA_VERSION, apply_core_delta_into, core_delta_len, encode_core_delta,
        encode_snapshot_payload, snapshot_payload_len,
    },
    world::NoopTrace,
};
use krisix_cook::{
    BundleExtras, DecodeOptions,
    builder::{ActionDraft, BrainBuilder},
    cook_bundle, decode_bundle,
    htn_builder::{HtnDomainBuilder, PrimitiveDraft},
};
use krisix_htn::{
    EffectType, FactValue, PlanOutcome, PlannerLimits,
    domain::{FactCondition, FactEffect, FactEffectOp, TaskId},
    planner::{HtnPlanner, StepCommitOutcome},
};
use krisix_oracle::{
    adapter::{MapWorld, assert_matches_reference, to_ref_brain, to_ref_target},
    m1_ref::{RefExternalProposal, RefKernel},
    m3_ref::{
        RefCond, RefEff, RefEffectType, RefExecEffect, RefExecSpec, RefExecState, RefFact,
        RefStepSettlement,
    },
    reference::{RefDeltaError, ref_apply_core_delta_map, ref_apply_grid_delta_tiles},
};
use krisix_spatial::{
    EqsStatus, FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, GridConfig},
    reservation::propose_reservation_from_eqs,
    wire_section::{
        SPATIAL_SCHEMA_VERSION, encode_grid_checkpoint, encode_grid_delta, grid_checkpoint_len,
        grid_delta_len, prepare_grid_delta_restore, publish_grid_delta_restore,
    },
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

const TEST_LIMITS: PlannerLimits = PlannerLimits {
    max_depth: 8,
    max_plan_steps: 16,
    max_frames: 16,
    max_undo_entries: 32,
    max_expansions: 64,
    max_facts: 16,
};

/// P1-9: Compiled doc recipe exercising `docs/host-integration.md` Sections 3, 5, 6, 8:
/// - `cook_bundle` + `decode_bundle` with `SpatialGrid` + `HtnDomain` + `DebugSymbols`
/// - Scheme A spatial F+1 publish -> EQS `status_at_stamp` + `propose_reservation_from_eqs`
/// - HTN `propose_current_step` -> `prepared_verdict` -> `StepCommitOutcome::AcceptedInFlight(key)`
/// - 5-subsystem joint restore barrier (`Kernel + Grid + Graph + EQS + HTN`)
/// - D9 counter reuse defense via `HostCallbackRegistry` (`branch_epoch` + `registration_id`)
/// - All three `EffectDelivery` policies (`Continuous`, `DeduplicatedEdge`, `DeferredUntilSettlement`)
/// - Zero-copy `SectionWriter::push_with` multi-section `KRISIXCP v1` envelope encoding.
#[test]
fn doc_recipe_host_integration_joint_lifecycle_and_d9_callback_retirement() {
    let _fp = DeterministicFpGuard::enter();

    let mut bb = BrainBuilder::new(2, 1);
    let root = bb.add_scope("Root", None, UnhandledCompletionPolicy::Stay);
    let pool = bb.add_quota_pool("CoverSlots", 2, krisix::brain::QuotaKeying::ByTargetSlot);
    let lin = ResponseCurve::Linear {
        y0: NormalizedScore::ZERO,
        y1: NormalizedScore::ONE,
    };

    let patrol = bb.add_action(
        "Patrol",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .resources(ResourceMask(1))
            .delivery(ActionDeliveryPolicy::Continuous)
            .consideration(InputSource::Agent(InputKey(0)), lin),
    );
    let take_cover = bb.add_action(
        "TakeCover",
        ActionDraft::new(ChannelId(1))
            .priority(20)
            .resources(ResourceMask(2))
            .targeted(true)
            .quota(pool, TickDelta(6))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(InputSource::Agent(InputKey(0)), lin),
    );
    let report_hq = bb.add_action(
        "ReportHq",
        ActionDraft::new(ChannelId(0))
            .priority(30)
            .resources(ResourceMask(4))
            .delivery(ActionDeliveryPolicy::DeferredUntilSettlement)
            .consideration(InputSource::Agent(InputKey(0)), lin),
    );
    bb.scope_action(root, patrol);
    bb.scope_action(root, take_cover);
    bb.scope_action(root, report_hq);
    let built_brain = bb.build().unwrap();

    let mut hb = HtnDomainBuilder::new();
    let f_has_cover = hb.add_bool_fact("HasCover", false);
    let f_slot = hb.add_target_fact("CoverSlot", TargetKey::Slot(SlotId(1)));
    let t_root = hb.add_compound("RootGoal");
    let t_cover = hb.add_primitive(
        "CoverStep",
        PrimitiveDraft::new(take_cover.0)
            .target_fact(f_slot)
            .effect(FactEffect {
                key: f_has_cover.0,
                op: FactEffectOp::Set(FactValue::Bool(true)),
                effect_type: EffectType::PlanAndExecute,
            }),
    );
    let t_report = hb.add_primitive(
        "ReportStep",
        PrimitiveDraft::new(report_hq.0).precond(FactCondition::Eq {
            key: f_has_cover.0,
            value: FactValue::Bool(true),
        }),
    );
    hb.add_method(t_root, [], [t_cover, t_report]).unwrap();
    let built_htn = hb.build().unwrap();

    let grid_cfg = GridConfig {
        layer_params: Default::default(),
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 48,
    };

    // Section 3: Cook + decode bundle in one pass.
    let cooked = cook_bundle(
        &built_brain,
        BundleExtras::new()
            .with_spatial_grid(&grid_cfg)
            .with_htn_domain(&built_htn)
            .with_symbols(true),
    )
    .unwrap();
    let decoded = decode_bundle(
        &cooked.0,
        &WireLimits::default(),
        DecodeOptions::new().with_spatial(FieldLayoutSkew(3), 48),
    )
    .unwrap();
    assert!(decoded.symbols.is_some());

    let brain = &decoded.brain;
    let domain = decoded.htn_domain.as_ref().unwrap();
    let mut kernel = Kernel::new_owned(brain, KernelConfig::for_brain(brain, 4, 8)).unwrap();
    let mut grid = ChunkedGridField::new_owned(decoded.spatial_grid.unwrap()).unwrap();
    let nodes = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let weights = [
        NormalizedScore::try_new(0.5).unwrap(),
        NormalizedScore::try_new(0.5).unwrap(),
    ];
    let mut graph = TacticalGraphField::new_owned(
        GraphConfig {
            layer_params: Default::default(),
            layers: 1,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.3,
            decay: 0.05,
        },
        &nodes,
        &[0, 1, 2],
        &[1, 0],
        &weights,
    )
    .unwrap();
    let mut eqs = EqsPool::new_owned(4, 2).unwrap();
    let agent = AgentId(1);
    let mut planner = HtnPlanner::new_owned(domain, TEST_LIMITS, agent).unwrap();
    kernel.spawn_agent(agent, PhaseSlot(0)).unwrap();
    graph
        .set_node_value(0, 0, UtilityValue::try_new(2.0).unwrap())
        .unwrap();

    // Capture clean anchor at tick 0 across all 5 subsystems.
    let mut snap_core = kernel.alloc_snapshot();
    let mut snap_grid = grid.alloc_snapshot();
    let mut snap_graph = graph.alloc_snapshot();
    let mut snap_eqs = eqs.alloc_snapshot();
    let mut snap_htn = planner.alloc_snapshot();
    kernel.capture_with_digest(&mut snap_core).unwrap();
    grid.capture(&mut snap_grid).unwrap();
    graph.capture(&mut snap_graph).unwrap();
    eqs.capture(&mut snap_eqs).unwrap();
    planner.capture(&mut snap_htn).unwrap();

    // Section 8: Zero-copy `SectionWriter::push_with` multi-section checkpoint.
    let cp_len = SectionWriter::envelope_len(
        2,
        snapshot_payload_len(&snap_core).unwrap() + grid_checkpoint_len(&grid).unwrap(),
    )
    .unwrap();
    let mut cp_buf = vec![0u8; cp_len];
    let mut sw = SectionWriter::new(&mut cp_buf, KRISIXCP_MAGIC, 2).unwrap();
    sw.push_with(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |dst| encode_snapshot_payload(&snap_core, dst),
    )
    .unwrap();
    sw.push_with(
        SectionKind::SPATIAL_GRID,
        SPATIAL_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |dst| encode_grid_checkpoint(&grid, dst),
    )
    .unwrap();
    let cp_bytes = sw.finish().unwrap();
    assert_eq!(cp_bytes.len(), cp_len);

    // Run branch 1 (ticks 0..=2) and register an async callback handle on `take_cover`.
    let mut world = MapWorld::default();
    world.set_input(agent, TargetKey::None, InputKey(0), 0.75);
    let mut batch = kernel.alloc_batch_output(false);
    let mut callbacks = CallbackEpochTable::new_owned(2);
    let mut effects = EffectDeliveryReconciler::new_owned(1, 2, EdgeOverflowPolicy::SuppressNew);

    // Tick 0: submit EQS + plan HTN (stages plan for F+1).
    let qid = eqs
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent,
                top_k: 2,
                timeout: TickDelta(4),
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 1 },
            },
            graph.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let mut wakes = [krisix::scheduler::ExtensionMandatoryItem { agent, tag: 0 }; 2];
    let (done0, _) = eqs
        .step_queries(
            Tick(0),
            4,
            &graph,
            |_, t| graph.sample_target(0, t).map(|s| s.value),
            &mut wakes,
        )
        .unwrap();
    assert!(done0 > 0);
    planner
        .begin_plan(
            TaskId(0),
            Tick(0),
            TickDelta(4),
            krisix_htn::planner::ReplanMode::Replace,
        )
        .unwrap();
    let (out0, _) = planner.step_plan(Tick(0), 32);
    assert_eq!(out0, PlanOutcome::Ready);
    let plan0 = kernel.plan_tick(&world, Tick(0), 4, false).unwrap();
    batch.clear(false);
    kernel
        .run_batch(
            &plan0,
            0..plan0.work_count,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
    let pk0 = kernel
        .prepare_commit(&plan0, core::slice::from_ref(&batch))
        .unwrap();
    let ph0 = planner
        .prepare_commit(Tick(0), StepCommitOutcome::None)
        .unwrap();
    kernel.publish_commit(pk0, &mut NoopTrace, None);
    planner.publish_commit(ph0);
    let first = effects.ingest_tick(Tick(0), kernel.committed_events(), |_, _| panic!());
    assert_eq!(first.queued_deferred, 1);
    let report_key = kernel
        .active_execution(agent, ChannelId(0))
        .unwrap()
        .feedback_key(agent, ChannelId(0));

    // Tick 1: EQS ready at live stamp; HTN publishes `t_cover` at F+1.
    assert_eq!(
        eqs.status_at_stamp(qid, Tick(1), graph.source_stamp()),
        Some(EqsStatus::Ready)
    );
    let eqs_prop = propose_reservation_from_eqs(
        &eqs,
        qid,
        Tick(1),
        graph.source_stamp(),
        agent,
        &brain.actions()[usize::from(take_cover.0.0)],
        krisix::brain::QuotaKeying::ByTargetSlot,
        |_| false,
        |_| true,
    )
    .unwrap();
    assert!(eqs_prop.is_some());

    let plan1 = kernel.plan_tick(&world, Tick(1), 4, false).unwrap();
    batch.clear(false);
    kernel
        .run_batch(
            &plan1,
            0..plan1.work_count,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
    let pk1 = kernel
        .prepare_commit(&plan1, core::slice::from_ref(&batch))
        .unwrap();
    let ph1 = planner
        .prepare_commit(Tick(1), StepCommitOutcome::None)
        .unwrap();
    kernel.publish_commit(pk1, &mut NoopTrace, None);
    planner.publish_commit(ph1);

    // Tick 2: propose HTN step `take_cover` -> enters with `DeduplicatedEdge` and registers callback.
    let step2 = planner.current_step().unwrap();
    let prop2 = planner
        .propose_current_step(
            &brain.actions()[usize::from(step2.action.0)],
            UtilityValue::try_new(2.0).unwrap(),
            false,
        )
        .unwrap()
        .unwrap();
    kernel.push_external_proposal(prop2).unwrap();
    let plan2 = kernel.plan_tick(&world, Tick(2), 4, false).unwrap();
    batch.clear(false);
    kernel
        .run_batch(
            &plan2,
            0..plan2.work_count,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
    let pk2 = kernel
        .prepare_commit(&plan2, core::slice::from_ref(&batch))
        .unwrap();
    let verdict2 = kernel
        .prepared_verdict(&pk2, agent, ChannelId(1))
        .unwrap()
        .unwrap();
    assert!(verdict2.is_accepted());
    let branch1_key = verdict2.feedback_key.unwrap();
    let ph2 = planner
        .prepare_commit(Tick(2), StepCommitOutcome::AcceptedInFlight(branch1_key))
        .unwrap();
    kernel.publish_commit(pk2, &mut NoopTrace, None);
    planner.publish_commit(ph2);

    let abandoned_reg = callbacks
        .register(Tick(2), branch1_key)
        .unwrap()
        .registration;
    let delivered = effects.ingest_tick(Tick(2), kernel.committed_events(), |slot, _| {
        assert_eq!(slot.key, branch1_key)
    });
    assert_eq!((delivered.fired_edges, delivered.queued_deferred), (1, 0));
    assert_eq!(effects.ledger_len(), 1);

    // Section 6: 5-subsystem joint restore to tick 0 + advance host branch epoch!
    let rk = kernel.prepare_restore(&snap_core).unwrap();
    let rg = grid.prepare_restore(&snap_grid).unwrap();
    let rgr = graph.prepare_restore(&snap_graph).unwrap();
    let re = eqs.prepare_restore(&snap_eqs).unwrap();
    let rh = planner.prepare_restore_with_kernel(&snap_htn, &rk).unwrap();

    kernel.publish_restore(rk);
    grid.publish_restore(rg);
    graph.publish_restore(rgr);
    eqs.publish_restore(re);
    planner.publish_restore(rh);
    callbacks
        .on_restore(Tick(0), |key| kernel.validate_feedback(key).is_ok())
        .unwrap();
    effects.on_rollback(Tick(0));
    assert_eq!(effects.deferred_len(), 0);
    assert_eq!(effects.ledger_len(), 1);

    // Replay ticks 0..=2 identically: Core counters reuse the EXACT same `FeedbackKey` (D9)!
    planner
        .begin_plan(
            TaskId(0),
            Tick(0),
            TickDelta(4),
            krisix_htn::planner::ReplanMode::Replace,
        )
        .unwrap();
    let _ = planner.step_plan(Tick(0), 32);
    for t in [0u64, 1u64] {
        let p = kernel.plan_tick(&world, Tick(t), 4, false).unwrap();
        batch.clear(false);
        kernel
            .run_batch(
                &p,
                0..p.work_count,
                &world,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
            )
            .unwrap();
        let pk = kernel
            .prepare_commit(&p, core::slice::from_ref(&batch))
            .unwrap();
        let ph = planner
            .prepare_commit(Tick(t), StepCommitOutcome::None)
            .unwrap();
        kernel.publish_commit(pk, &mut NoopTrace, None);
        planner.publish_commit(ph);
        let replay = effects.ingest_tick(Tick(t), kernel.committed_events(), |_, _| panic!());
        assert_eq!(replay.queued_deferred, usize::from(t == 0));
    }
    let replay_step = planner.current_step().unwrap();
    let replay_prop = planner
        .propose_current_step(
            &brain.actions()[usize::from(replay_step.action.0)],
            UtilityValue::try_new(2.0).unwrap(),
            false,
        )
        .unwrap()
        .unwrap();
    kernel.push_external_proposal(replay_prop).unwrap();
    let p2 = kernel.plan_tick(&world, Tick(2), 4, false).unwrap();
    batch.clear(false);
    kernel
        .run_batch(
            &p2,
            0..p2.work_count,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
    let pk2_r = kernel
        .prepare_commit(&p2, core::slice::from_ref(&batch))
        .unwrap();
    let branch2_key = kernel
        .prepared_verdict(&pk2_r, agent, ChannelId(1))
        .unwrap()
        .unwrap()
        .feedback_key
        .unwrap();
    assert_eq!(
        branch2_key, branch1_key,
        "D9 precondition: deterministic replay reuses exact FeedbackKey"
    );
    let ph2_r = planner
        .prepare_commit(Tick(2), StepCommitOutcome::AcceptedInFlight(branch2_key))
        .unwrap();
    kernel.publish_commit(pk2_r, &mut NoopTrace, None);
    planner.publish_commit(ph2_r);

    let replay = effects.ingest_tick(Tick(2), kernel.committed_events(), |_, _| {
        panic!("duplicate edge")
    });
    assert_eq!(replay.deduplicated_edges, 1);
    assert!(
        !callbacks
            .admit_into(abandoned_reg, TaskStatus::Success, &mut kernel)
            .unwrap()
    );
    let live = callbacks.register(Tick(2), branch2_key).unwrap();
    assert_ne!(live.registration, abandoned_reg);

    // A subsequent restore retains the task that predates the replay boundary.
    let mut surviving = kernel.alloc_snapshot();
    kernel.capture(&mut surviving).unwrap();
    kernel.despawn_agent(agent).unwrap();
    assert_eq!(
        callbacks.validate_callback(live.registration, &kernel),
        None
    );
    kernel.restore(&surviving).unwrap();
    let epoch = callbacks
        .on_restore(Tick(3), |key| kernel.validate_feedback(key).is_ok())
        .unwrap();
    assert_ne!(epoch, live.epoch);
    assert_eq!(
        callbacks.validate_callback(live.registration, &kernel),
        Some(branch2_key)
    );
    assert!(
        callbacks
            .admit_into(live.registration, TaskStatus::Success, &mut kernel)
            .unwrap()
    );
    assert!(callbacks.is_empty());
    assert_eq!(
        effects
            .advance_settlement(Tick(0), |tick, slot| assert_eq!(
                (tick, slot.key),
                (Tick(0), report_key)
            ))
            .unwrap(),
        1
    );
    assert_eq!(
        effects
            .advance_settlement(Tick(2), |_, _| panic!())
            .unwrap(),
        0
    );
    assert_eq!((effects.ledger_len(), effects.deferred_len()), (0, 0));

    grid.recycle(&mut snap_grid).unwrap();
}

/// P1-8: Independent pure-`std` differential checks for:
/// 1. `m1_ref::RefKernel` with `pending_external_proposals` + all 3 `EffectDelivery` policies
/// 2. `m3_ref::RefExecState` for `exec_conds` + `PlanOnly` vs `PlanAndExecute` effects
/// 3. `reference::ref_apply_core_delta_map` & `reference::ref_apply_grid_delta_tiles`
#[test]
fn expanded_independent_reference_models_match_production_core_htn_and_deltas() {
    let _fp = DeterministicFpGuard::enter();

    // --- 1. Core `RefKernel` external proposals + all 3 `EffectDelivery` policies ---
    let mut bb = BrainBuilder::new(2, 1);
    let root = bb.add_scope("Root", None, UnhandledCompletionPolicy::Stay);
    let pool = bb.add_quota_pool("Shared", 1, krisix::brain::QuotaKeying::Global);
    let lin = ResponseCurve::Linear {
        y0: NormalizedScore::ZERO,
        y1: NormalizedScore::ONE,
    };

    let act_cont = bb.add_action(
        "Cont",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .resources(ResourceMask(1))
            .delivery(ActionDeliveryPolicy::Continuous)
            .consideration(InputSource::Agent(InputKey(0)), lin),
    );
    let act_dedup = bb.add_action(
        "Dedup",
        ActionDraft::new(ChannelId(1))
            .priority(15)
            .resources(ResourceMask(2))
            .quota(pool, TickDelta(4))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(InputSource::Agent(InputKey(0)), lin),
    );
    let act_def = bb.add_action(
        "Deferred",
        ActionDraft::new(ChannelId(0))
            .priority(25)
            .resources(ResourceMask(1))
            .delivery(ActionDeliveryPolicy::DeferredUntilSettlement)
            .consideration(InputSource::Agent(InputKey(0)), lin),
    );
    bb.scope_action(root, act_cont);
    bb.scope_action(root, act_dedup);
    bb.scope_action(root, act_def);
    let built = bb.build().unwrap();
    let mut kernel =
        Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 4, 8)).unwrap();
    let mut ref_k = RefKernel::new(to_ref_brain(&built.brain), 8);
    let ids = [AgentId(1), AgentId(2)];
    for (i, &id) in ids.iter().enumerate() {
        kernel.spawn_agent(id, PhaseSlot(i as u32)).unwrap();
        ref_k.spawn(id.0, i as u32, 1);
    }

    let mut world = MapWorld::default();
    world.set_input(AgentId(1), TargetKey::None, InputKey(0), 0.5);
    world.set_input(AgentId(2), TargetKey::None, InputKey(0), 0.6);

    // Push external `DeferredUntilSettlement` proposal for Agent 1 on Channel 0 (beats IAUS `Cont`),
    // while IAUS wins `Dedup` (Channel 1) and `Cont` (Agent 2 Channel 0 -> or `Deferred`).
    // Give Agent 2 only `Cont` by making `Deferred` require higher input via a step curve? No:
    // keep `Deferred` non-IAUS-scoring for Agent 2 by setting input 0.4 on Agent 2 and threshold 0.9?
    // Even simpler: Agent 2 gets `Cont` because `Deferred` has a separate input or Agent 1 uses
    // external proposal with utility 2.0 while Agent 2 uses IAUS. Since `Deferred` is in `root`,
    // all three policies appear if we check `act_def` (Deferred) + `act_dedup` (Dedup) on Agent 1/2
    // AND make `act_cont` have higher utility than `act_def` in IAUS on Agent 2!
    let def_a = built.brain.actions()[usize::from(act_def.0.0)];
    let prop_def = ActionProposal {
        agent: AgentId(1),
        channel: def_a.channel,
        action: def_a.id,
        target: TargetKey::None,
        priority: def_a.priority,
        resources: def_a.resources,
        utility: UtilityValue::try_new(2.0).unwrap(),
        is_incumbent: false,
        quota_bindings: def_a.quota_bindings,
        quota_lease_ticks: def_a.quota_lease_ticks,
    };
    kernel.push_external_proposal(prop_def).unwrap();
    ref_k
        .push_external_proposal(RefExternalProposal {
            agent: 1,
            channel: def_a.channel.0,
            action: def_a.id.0,
            target: to_ref_target(TargetKey::None),
            priority: def_a.priority,
            resources: def_a.resources.0,
            utility: 2.0,
            quota_pools: [None; 2],
            quota_lease_ticks: 0,
        })
        .unwrap();

    let mut batch = kernel.alloc_batch_output(false);
    let report = kernel
        .tick_all(
            &world,
            Tick(0),
            4,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
    let expected = ref_k.step_tick(&world.to_ref_world(), 0, 4).unwrap();
    assert_matches_reference(
        &kernel,
        &ids,
        report.stale_feedback_count,
        &expected,
        "external proposal + EffectDelivery parity",
    );
    assert!(kernel.committed_events().iter().any(|ev| matches!(
        ev,
        IntentEvent::Enter(_, EffectDelivery::DeferredUntilSettlement)
    )));
    assert!(kernel.committed_events().iter().any(|ev| matches!(
        ev,
        IntentEvent::Enter(_, EffectDelivery::DeduplicatedEdge { .. })
    )));

    // The host can suppress a new edge or evict the oldest without blocking simulation.
    let events = kernel.committed_events().to_vec();
    let key = kernel.active_leases().next().unwrap().owner;
    kernel
        .push_feedback(krisix::intent::ActionFeedback {
            key,
            status: TaskStatus::Success,
        })
        .unwrap();
    kernel
        .tick_all(
            &world,
            Tick(1),
            4,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
    let committed = kernel.canonical_digest();
    let second = kernel.committed_events();
    for policy in [
        EdgeOverflowPolicy::SuppressNew,
        EdgeOverflowPolicy::EvictOldest,
    ] {
        let mut ledger = EffectDeliveryReconciler::new_owned(1, 4, policy);
        assert_eq!(
            ledger.ingest_tick(Tick(0), &events, |_, _| {}).fired_edges,
            1
        );
        let mut fired = 0;
        let overflow = ledger.ingest_tick(Tick(1), second, |_, _| fired += 1);
        let evict = usize::from(policy == EdgeOverflowPolicy::EvictOldest);
        assert_eq!(
            (overflow.evicted_edges, overflow.suppressed_edges, fired),
            (evict, 1 - evict, evict)
        );
        assert_eq!(ledger.ledger_len(), 1);
        assert_eq!(kernel.canonical_digest(), committed);
    }
    // --- 2. HTN `m3_ref::RefExecState` (`exec_conds` + `PlanOnly` vs `PlanAndExecute`) ---
    let mut hb = HtnDomainBuilder::new();
    let f_plan_only = hb.add_int_fact("PlanOnlyCounter", 0);
    let f_exec_commit = hb.add_int_fact("ExecCounter", 0);
    let f_alive = hb.add_bool_fact("Alive", true);
    let t_root = hb.add_compound("Root");
    let t_s1 = hb.add_primitive(
        "Step1",
        PrimitiveDraft::new(ActionId(0))
            .exec_cond(FactCondition::Eq {
                key: f_alive.0,
                value: FactValue::Bool(true),
            })
            .effect(FactEffect {
                key: f_plan_only.0,
                op: FactEffectOp::AddInt(10),
                effect_type: EffectType::PlanOnly,
            })
            .effect(FactEffect {
                key: f_exec_commit.0,
                op: FactEffectOp::AddInt(1),
                effect_type: EffectType::PlanAndExecute,
            }),
    );
    let t_s2 = hb.add_primitive(
        "Step2",
        PrimitiveDraft::new(ActionId(1)).exec_cond(FactCondition::Eq {
            key: f_alive.0,
            value: FactValue::Bool(true),
        }),
    );
    hb.add_method_draft(
        t_root,
        krisix_cook::htn_builder::MethodDraft {
            preconds: vec![],
            exec_conds: vec![FactCondition::CompareFacts {
                lhs: f_exec_commit.0,
                rhs: f_plan_only.0,
                op: krisix_htn::domain::FactCompareOp::Ge,
            }],
            subtasks: vec![t_s1, t_s2],
        },
    )
    .unwrap();
    let built_htn = hb.build().unwrap();
    let domain = built_htn.domain();
    let mut planner = HtnPlanner::new_owned(domain, TEST_LIMITS, AgentId(7)).unwrap();
    planner
        .begin_plan(
            TaskId(0),
            Tick(0),
            TickDelta(5),
            krisix_htn::planner::ReplanMode::Replace,
        )
        .unwrap();
    assert_eq!(planner.step_plan(Tick(0), 16).0, PlanOutcome::Ready);
    planner.commit(Tick(1), StepCommitOutcome::None).unwrap();

    let mut ref_exec = RefExecState {
        facts: vec![RefFact::Int(0), RefFact::Int(0), RefFact::Bool(true)],
        steps: vec![
            RefExecSpec {
                method_monitors: vec![RefCond::CompareFacts(
                    1,
                    krisix_oracle::m3_ref::RefFactCompare::Ge,
                    0,
                )],
                exec_conds: vec![RefCond::Eq(2, RefFact::Bool(true))],
                effects: vec![
                    RefExecEffect {
                        eff: RefEff::AddInt(0, 10),
                        effect_type: RefEffectType::PlanOnly,
                    },
                    RefExecEffect {
                        eff: RefEff::AddInt(1, 1),
                        effect_type: RefEffectType::PlanAndExecute,
                    },
                ],
            },
            RefExecSpec {
                method_monitors: vec![RefCond::CompareFacts(
                    1,
                    krisix_oracle::m3_ref::RefFactCompare::Ge,
                    0,
                )],
                exec_conds: vec![RefCond::Eq(2, RefFact::Bool(true))],
                effects: Vec::new(),
            },
        ],
        cursor: 0,
        is_paused: false,
        has_active_plan: true,
        in_flight: false,
        invalidated_awaiting_settlement: false,
    };

    let key = FeedbackKey {
        agent: AgentId(7),
        activation: krisix::identity::ActivationId(1),
        channel: ChannelId(0),
        execution: krisix::identity::ExecutionId(1),
    };
    planner
        .commit(Tick(2), StepCommitOutcome::AcceptedInFlight(key))
        .unwrap();
    assert!(
        !ref_exec
            .step_commit(RefStepSettlement::AcceptedInFlight)
            .unwrap()
    );
    assert_eq!(planner.is_active_step_in_flight(), ref_exec.in_flight);

    // Step completes: `PlanAndExecute` commits (`f_exec_commit == 1`), `PlanOnly` does NOT (`f_plan_only == 0`)!
    planner
        .commit(Tick(3), StepCommitOutcome::StepCompleted(key))
        .unwrap();
    assert!(
        !ref_exec
            .step_commit(RefStepSettlement::StepCompleted)
            .unwrap()
    );
    assert_eq!(planner.fact(f_plan_only.0), Some(FactValue::Integer(0)));
    assert_eq!(planner.fact(f_exec_commit.0), Some(FactValue::Integer(1)));
    assert_eq!(ref_exec.facts[0], RefFact::Int(0));
    assert_eq!(ref_exec.facts[1], RefFact::Int(1));
    assert_eq!(planner.active_cursor(), ref_exec.cursor);

    // Fail only the enclosing method monitor, then restore and fail only the primitive.
    let mut before_monitor = planner.alloc_snapshot();
    planner.capture(&mut before_monitor).unwrap();
    let mut monitored = ref_exec.clone();
    planner
        .set_fact(f_plan_only.0, FactValue::Integer(2))
        .unwrap();
    monitored.facts[0] = RefFact::Int(2);
    planner.commit(Tick(4), StepCommitOutcome::None).unwrap();
    assert!(monitored.step_commit(RefStepSettlement::None).unwrap());
    assert_eq!(planner.current_step().is_some(), monitored.has_active_plan);
    assert_eq!(planner.last_outcome(), Some(PlanOutcome::Invalidated));
    planner.restore(&before_monitor).unwrap();

    // Break `exec_conds` (`Alive = false`) while Step2 is NOT in flight -> immediate invalidation!
    planner.set_fact(f_alive.0, FactValue::Bool(false)).unwrap();
    ref_exec.facts[2] = RefFact::Bool(false);
    planner.commit(Tick(4), StepCommitOutcome::None).unwrap();
    assert!(ref_exec.step_commit(RefStepSettlement::None).unwrap());
    assert_eq!(planner.current_step().is_some(), ref_exec.has_active_plan);
    assert_eq!(planner.last_outcome(), Some(PlanOutcome::Invalidated));

    // --- 3. Pure-`std` `KRISIXDL` Core & Grid reference delta maps ---
    let mut snap0 = kernel.alloc_snapshot();
    let mut snap1 = kernel.alloc_snapshot();
    let mut applied = kernel.alloc_snapshot();
    kernel.capture_with_digest(&mut snap0).unwrap();
    kernel.despawn_agent(AgentId(2)).unwrap();
    kernel.spawn_agent(AgentId(3), PhaseSlot(2)).unwrap();
    kernel.capture_with_digest(&mut snap1).unwrap();

    let mut delta_buf = vec![0u8; core_delta_len(&snap0, &snap1).unwrap()];
    encode_core_delta(&snap0, &snap1, &mut delta_buf).unwrap();
    apply_core_delta_into(&snap0, &delta_buf, &mut applied).unwrap();
    assert_eq!(applied.canonical_digest(), snap1.canonical_digest());

    let mut base_agents = BTreeMap::new();
    base_agents.insert(1u64, 10u32);
    base_agents.insert(2u64, 20u32);
    let next_agents = ref_apply_core_delta_map(&base_agents, &[2], &[(3, 30)]).unwrap();
    assert_eq!(next_agents.keys().copied().collect::<Vec<_>>(), vec![1, 3]);
    assert_eq!(
        ref_apply_core_delta_map(&base_agents, &[99], &[]),
        Err(RefDeltaError::MissingKey)
    );
    assert_eq!(
        ref_apply_core_delta_map(&base_agents, &[], &[(1, 10)]),
        Err(RefDeltaError::RedundantEntry)
    );

    let grid_cfg = GridConfig {
        layer_params: Default::default(),
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 32,
    };
    let mut g_live = ChunkedGridField::new_owned(grid_cfg).unwrap();
    let mut g_base = g_live.alloc_snapshot();
    g_live.capture_with_digest(&mut g_base).unwrap();
    let mut g_base_wire = vec![0u8; grid_checkpoint_len(&g_live).unwrap()];
    encode_grid_checkpoint(&g_live, &mut g_base_wire).unwrap();
    let c0 = g_live.local_to_cell(0, 0, 0).unwrap();
    g_live
        .splat_stamp(0, c0, 0, UtilityValue::try_new(3.5).unwrap())
        .unwrap();
    let mut g_delta = vec![0u8; grid_delta_len(&g_base, &g_live).unwrap()];
    encode_grid_delta(&g_base, &g_live, &mut g_delta).unwrap();

    // Wrap in `KRISIXDL` envelope and apply onto a fresh mirror restored via wire checkpoint.
    let env_len = SectionWriter::envelope_len(1, g_delta.len()).unwrap();
    let mut env = vec![0u8; env_len];
    let mut sw = SectionWriter::new(&mut env, KRISIXDL_MAGIC, 1).unwrap();
    sw.push(
        SectionKind::SPATIAL_GRID,
        SPATIAL_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        &g_delta,
    )
    .unwrap();
    let _ = sw.finish().unwrap();

    let mut g_mirror = ChunkedGridField::new_owned(grid_cfg).unwrap();
    let rw =
        krisix_spatial::wire_section::prepare_grid_wire_restore(&g_mirror, &g_base_wire).unwrap();
    krisix_spatial::wire_section::publish_grid_wire_restore(&mut g_mirror, rw);
    let td = prepare_grid_delta_restore(&g_mirror, &g_delta).unwrap();
    publish_grid_delta_restore(&mut g_mirror, td);
    assert_eq!(g_mirror.canonical_digest(), g_live.canonical_digest());
    g_live.recycle(&mut g_base).unwrap();

    let mut base_tiles = BTreeMap::new();
    base_tiles.insert((0, 0, 0), vec![0u8; 4]);
    let next_tiles =
        ref_apply_grid_delta_tiles(&base_tiles, &[], &[((0, 0, 0), vec![1, 2, 3, 4])]).unwrap();
    assert_eq!(next_tiles[&(0, 0, 0)], vec![1, 2, 3, 4]);
    assert_eq!(
        ref_apply_grid_delta_tiles(&base_tiles, &[], &[((0, 0, 0), vec![0u8; 4])]),
        Err(RefDeltaError::RedundantEntry)
    );
}
