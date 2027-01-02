#![forbid(unsafe_code)]

use super::*;

#[test]
fn p0_3_p0_5_p1_6_to_p1_12_p2_16_audit_lockins() {
    use krisix::pipeline::StageDigestBuffer;
    use krisix::quota::ActionProposal;
    use krisix::snapshot::{StageDigestEntry, StageId};

    let _guard = DeterministicFpGuard::enter();

    // P1-11: Inherited ancestor Always cycle rejected.
    {
        let mut b = BrainBuilder::new(1, 1);
        let parent = b.add_scope("parent", None, UnhandledCompletionPolicy::Stay);
        let child = b.add_scope("child", Some(parent), UnhandledCompletionPolicy::Stay);
        b.add_transition(parent, child, 1, 1, TransitionTrigger::Always, &[]);
        assert!(b.build().is_err());
    }

    // P1-8, P1-10, P1-12: Chained OnSlotEquals + transient non-leak + dup spawn + slot OOB.
    {
        let mut b = BrainBuilder::new(1, 1);
        let tr0 = b.add_transient_slot("t0", SlotValue::Int(0));
        let pe0 = b.add_persistent_slot("p0", SlotValue::Int(0));
        let sa = b.add_scope("A", None, UnhandledCompletionPolicy::Stay);
        let sb = b.add_scope("B", None, UnhandledCompletionPolicy::Stay);
        let sc = b.add_scope("C", None, UnhandledCompletionPolicy::Stay);
        b.add_transition(
            sa,
            sb,
            5,
            5,
            TransitionTrigger::OnEvent(1),
            &[
                SlotWrite {
                    key: krisix::brain::SlotKey::Persistent(pe0.0),
                    op: SlotWriteOp::Set(SlotValue::Int(1)),
                },
                SlotWrite {
                    key: krisix::brain::SlotKey::Transient(tr0.0),
                    op: SlotWriteOp::Set(SlotValue::Int(42)),
                },
            ],
        );
        b.add_transition(
            sb,
            sc,
            5,
            5,
            TransitionTrigger::OnSlotEquals {
                key: krisix::brain::SlotKey::Persistent(pe0.0),
                expected: SlotValue::Int(1),
            },
            &[],
        );
        let built = b.build().unwrap();
        let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(3, 2)).unwrap();
        let a = AgentId(1);
        let a2 = AgentId(2);
        k.spawn_agent(a, PhaseSlot(0)).unwrap();
        k.spawn_agent(a2, PhaseSlot(0)).unwrap();

        let digest_before_dup = k.canonical_digest();
        assert_eq!(
            k.spawn_agent(a, PhaseSlot(0)),
            Err(KrisixError::InvalidInput)
        );
        assert_eq!(k.canonical_digest(), digest_before_dup);
        assert_eq!(k.agent_persistent_slot(a, 1), None);

        let w = MapWorld::default();
        let mut batch = BatchOutput::new_owned(8, 8, false);
        let mut trace = NoopTrace;
        k.push_event(AgentEvent {
            agent: a,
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
        assert_eq!(k.agent_scope(a).unwrap().0, sc.0);
        assert_eq!(k.agent_persistent_slot(a, pe0.0), Some(SlotValue::Int(1)));
        assert_eq!(k.agent_transient_slot(a, tr0.0), Some(SlotValue::Int(0)));
    }

    // P1-7, P1-9, P0-3, P0-5, P1-6, P2-16:
    {
        let mut b = BrainBuilder::new(1, 1);
        let pool = b.add_quota_pool("solo", 1, krisix::brain::QuotaKeying::Global);
        let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
        let act_a = b.add_action(
            "act_a",
            ActionDraft::new(ChannelId(0))
                .priority(10)
                .min_commit(TickDelta(2))
                .quota(pool, TickDelta(2))
                .consideration(
                    InputSource::Agent(InputKey(0)),
                    ResponseCurve::Linear {
                        y0: NormalizedScore::ZERO,
                        y1: NormalizedScore::ONE,
                    },
                ),
        );
        let act_b = b.add_action(
            "act_b",
            ActionDraft::new(ChannelId(0))
                .priority(10)
                .quota(pool, TickDelta(2))
                .consideration(
                    InputSource::Agent(InputKey(1)),
                    ResponseCurve::Linear {
                        y0: NormalizedScore::ZERO,
                        y1: NormalizedScore::ONE,
                    },
                ),
        );
        b.scope_action(root, act_a);
        b.scope_action(root, act_b);
        let built = b.build().unwrap();

        let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(2, 1)).unwrap();
        let a = AgentId(1);
        k.spawn_agent(a, PhaseSlot(0)).unwrap();
        let mut w = MapWorld::default();
        w.set_input(a, TargetKey::None, InputKey(0), 0.8);
        w.set_input(a, TargetKey::None, InputKey(1), 0.1);
        let mut batch = BatchOutput::new_owned(8, 8, false);
        let mut trace = NoopTrace;
        let mut stage_entries = [StageDigestEntry {
            step_index: 0,
            stage_id: StageId::FreezeValidate,
            digest: [0; 32],
        }; 7];
        let mut db = StageDigestBuffer::new(&mut stage_entries);

        k.tick_all(
            &w,
            Tick(0),
            1,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            Some(&mut db),
        )
        .unwrap();
        assert_eq!(db.as_slice().len(), 7);
        for (i, entry) in db.as_slice().iter().enumerate() {
            assert_eq!(entry.stage_id.as_u8(), i as u8);
        }
        assert_ne!(db.as_slice()[0].digest, db.as_slice()[1].digest);
        assert_ne!(db.as_slice()[2].digest, db.as_slice()[3].digest);
        assert_ne!(db.as_slice()[3].digest, db.as_slice()[4].digest);

        // Tick 1 (< commit_until=2): act_b has higher utility but equal priority -> act_a renews!
        w.set_input(a, TargetKey::None, InputKey(0), 0.5);
        w.set_input(a, TargetKey::None, InputKey(1), 0.99);
        let r1 = k
            .tick_all(
                &w,
                Tick(1),
                1,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        assert_eq!(r1.quotas_renewed, 1);
        assert_eq!(k.active_execution(a, ChannelId(0)).unwrap().action, act_a.0);

        // P0-3 & P0-5: Structurally invalid external proposal is rejected upfront at enqueue time
        // so it can never poison snapshots or block retry on the same kernel.
        let bad_ext = ActionProposal {
            agent: a,
            channel: ChannelId(0),
            action: act_b.0,
            target: TargetKey::None,
            priority: 10,
            resources: ResourceMask(0),
            utility: UtilityValue::ONE,
            is_incumbent: false,
            quota_bindings: krisix::quota::QuotaBindings::from_single(Some(PoolId(99))),
            quota_lease_ticks: TickDelta(2),
        };
        assert_eq!(
            k.push_external_proposal(bad_ext),
            Err(KrisixError::InvalidInput)
        );
        let plan2 = k.plan_tick(&w, Tick(2), 1, false).unwrap();
        k.run_batch(
            &plan2,
            0..plan2.work_count,
            &w,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
        let prep2 = k
            .prepare_commit(&plan2, core::slice::from_ref(&batch))
            .unwrap();
        let _ = k.publish_commit(prep2, &mut trace, None);

        // P1-6 & P1-7: Self-preemption at capacity=1 + snapshot preserves pending_external_proposals.
        let mut k_self = Kernel::new_owned(&built.brain, KernelConfig::uniform(2, 1)).unwrap();
        k_self.spawn_agent(a, PhaseSlot(0)).unwrap();
        w.set_input(a, TargetKey::None, InputKey(0), 0.8);
        w.set_input(a, TargetKey::None, InputKey(1), 0.1);
        k_self
            .tick_all(
                &w,
                Tick(0),
                1,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        w.set_input(a, TargetKey::None, InputKey(0), 0.1);
        w.set_input(a, TargetKey::None, InputKey(1), 0.95);
        let valid_ext = ActionProposal {
            agent: a,
            channel: ChannelId(0),
            action: act_b.0,
            target: TargetKey::None,
            priority: 10,
            resources: ResourceMask(0),
            utility: UtilityValue::ONE,
            is_incumbent: false,
            quota_bindings: krisix::quota::QuotaBindings::from_single(Some(pool.0)),
            quota_lease_ticks: TickDelta(2),
        };
        k_self.push_external_proposal(valid_ext).unwrap();
        let mut snap = k_self.alloc_snapshot();
        k_self.capture(&mut snap).unwrap();
        let d_with_ext = k_self.canonical_digest();
        k_self.restore(&snap).unwrap();
        assert_eq!(k_self.canonical_digest(), d_with_ext);

        let r2 = k_self
            .tick_all(
                &w,
                Tick(2),
                1,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        assert_eq!(r2.quotas_granted, 1);
        assert_eq!(
            k_self.active_execution(a, ChannelId(0)).unwrap().action,
            act_b.0
        );
        assert_eq!(k_self.live_leases(), 1);
    }
}

#[test]
fn p0_4_no_std_from_buffers_handles_oversized_slices_and_dirty_reuse() {
    use krisix::intent::{ExitReason, IntentEvent, IntentSlot};
    use krisix::pipeline::{KernelBuffers, KernelRequirements, LocalWinner, StagedAgentOverride};
    use krisix::quota::{ActionProposal, LeaseRecord, StagedQuotaRequest};
    use krisix::scheduler::{AgentInvalidation, DeadlineEntry, ExtensionMandatoryItem, WorkItem};
    use krisix::snapshot::StageId;
    use krisix::state::{AgentHeader, IdMapEntry, TransientSlotEntry};
    use krisix::world::TraceEvent;

    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(1, 1);
    let pool = b.add_quota_pool("p", 1, krisix::brain::QuotaKeying::Global);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act = b.add_action(
        "a",
        ActionDraft::new(ChannelId(0))
            .quota(pool, TickDelta(2))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, act);
    let built = b.build().unwrap();

    let cfg = KernelConfig::uniform(2, 2);
    let req = KernelRequirements::compute(&built.brain, cfg).unwrap();

    let mut agents = vec![AgentHeader::default(); req.max_agents + 4];
    let mut id_map = vec![IdMapEntry::default(); req.max_agents + 4];
    let mut sleep_bits = vec![u64::MAX; req.sleep_words + 2];
    let mut channels = vec![None; req.channel_slots + 4];
    let mut transient = vec![TransientSlotEntry::default(); req.transient_slots];
    let mut persistent = vec![SlotValue::Bool(false); req.persistent_slots];
    let mut cooldowns = vec![Tick(0); req.cooldown_slots];
    let mut waiting_ages = vec![0u32; req.waiting_age_slots];
    let mut leases = vec![LeaseRecord::default(); req.max_leases + 6];
    let mut active_lease_slots = vec![0u32; req.max_leases];
    let mut exec_nodes = vec![DeadlineEntry::default(); req.channel_slots];
    let mut exec_pos = vec![0u32; req.channel_slots];
    let mut lease_nodes = vec![DeadlineEntry::default(); req.max_leases];
    let mut lease_pos = vec![0u32; req.max_leases];
    let default_fb = ActionFeedback {
        key: FeedbackKey {
            agent: AgentId(0),
            activation: ActivationId(0),
            channel: ChannelId(0),
            execution: ExecutionId(0),
        },
        status: TaskStatus::Running,
    };
    let mut p_fb = vec![default_fb; req.max_feedback + 4];
    let mut s_fb = vec![default_fb; req.max_feedback];
    let mut p_ev = vec![AgentEvent::default(); req.max_events_and_invalidations];
    let mut s_ev = vec![AgentEvent::default(); req.max_events_and_invalidations];
    let mut p_inv = vec![AgentInvalidation::default(); req.max_events_and_invalidations];
    let mut s_inv = vec![AgentInvalidation::default(); req.max_events_and_invalidations];
    let mut p_ext = vec![ExtensionMandatoryItem::default(); req.max_extension_mandatory];
    let mut p_ext_prop = vec![ActionProposal::default(); req.max_external_proposals];
    let mut c_ev =
        vec![IntentEvent::Exit(default_fb.key, ExitReason::Invalidated); req.max_committed_events];
    let mut c_slots = vec![
        IntentSlot {
            key: default_fb.key,
            action: ActionId(0),
            target: TargetKey::None,
            resources: ResourceMask(0),
        };
        req.channel_slots
    ];
    let mut staged_ov = vec![StagedAgentOverride::default(); req.max_agents];
    let mut work_list = vec![WorkItem::default(); req.max_agents];
    let mut opt_cands = vec![(0u64, AgentId(0), AgentIdx(0)); req.max_agents];
    let mut due_exec = vec![DeadlineEntry::default(); req.max_due_deadlines];
    let mut due_lease = vec![DeadlineEntry::default(); req.max_expiring_leases];
    let mut walk_stack = vec![0usize; req.heap_walk_stack];
    let mut merged = vec![ActionProposal::default(); req.max_merged_proposals];
    let mut winners = vec![LocalWinner::default(); req.max_merged_proposals];
    let mut qreqs = vec![StagedQuotaRequest::default(); req.max_merged_proposals];
    let mut occ = vec![(LeaseKey::default(), 0u32); req.lease_occupancy_scratch];
    let mut s1_rel = vec![1u64; req.max_leases];
    let mut p_rel = vec![1u64; req.max_leases];
    let mut trace_s = vec![
        (
            TraceEvent {
                detail: krisix::world::TraceDetail::AtomicCommit,
                tick: Tick(0),
                agent: AgentId(0),
                stage_id: StageId::FreezeValidate,
            },
            0u32,
        );
        req.trace_scratch
    ];
    let mut staged_tr =
        vec![krisix::pipeline::StagedTransitionNode::default(); req.staged_transitions];

    let buffers = KernelBuffers {
        agents: &mut agents,
        id_map: &mut id_map,
        sleep_bits: &mut sleep_bits,
        channels: &mut channels,
        transient_slots: &mut transient,
        group_slots: &mut [],
        group_ids: &mut [],
        persistent_slots: &mut persistent,
        group_cooldowns: &mut [],
        cooldowns: &mut cooldowns,
        waiting_ages: &mut waiting_ages,
        leases: &mut leases,
        active_lease_slots: &mut active_lease_slots,
        exec_heap_nodes: &mut exec_nodes,
        exec_heap_pos: &mut exec_pos,
        lease_heap_nodes: &mut lease_nodes,
        lease_heap_pos: &mut lease_pos,
        pending_feedback: &mut p_fb,
        feedback_scratch: &mut s_fb,
        pending_events: &mut p_ev,
        event_scratch: &mut s_ev,
        pending_invalidations: &mut p_inv,
        invalidation_scratch: &mut s_inv,
        pending_ext_mandatory: &mut p_ext,
        pending_external_proposals: &mut p_ext_prop,
        committed_events: &mut c_ev,
        committed_slots: &mut c_slots,
        staged_overrides: &mut staged_ov,
        work_list: &mut work_list,
        optional_candidates: &mut opt_cands,
        due_exec_scratch: &mut due_exec,
        due_lease_scratch: &mut due_lease,
        heap_walk_stack: &mut walk_stack,
        merged_proposals: &mut merged,
        local_winners: &mut winners,
        quota_requests: &mut qreqs,
        lease_occupancy_scratch: &mut occ,
        stage1_lease_released_gen: &mut s1_rel,
        prepare_lease_released_gen: &mut p_rel,
        trace_scratch: &mut trace_s,
        staged_transitions: &mut staged_tr,
    };

    let mut k = Kernel::from_buffers(&built.brain, cfg, buffers).unwrap();
    k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let mut w = MapWorld::default();
    w.set_input(AgentId(1), TargetKey::None, InputKey(0), 0.9);
    let mut batch = BatchOutput::new_owned(8, 8, false);
    let mut trace = NoopTrace;
    let rep = k
        .tick_all(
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
    assert_eq!(rep.quotas_granted, 1);
    assert_eq!(k.live_leases(), 1);
}

#[test]
fn audit_p1_1_and_p1_3_prepared_verdict_and_batch_validation_and_error_traits() {
    use krisix_cook::{
        BundleExtras, CookError, cook_bundle, decode_bundle,
        htn_builder::{HtnDomainBuilder, PrimitiveDraft},
    };
    use krisix_htn::{
        HtnError, PlannerLimits,
        domain::TaskId,
        planner::{HtnPlanner, StepCommitOutcome},
    };
    use krisix_spatial::{
        FieldLayoutSkew, SpatialError, UpdatePolicy,
        grid::{ChunkedGridField, GridConfig},
    };

    // 1. Verify Display + core::error::Error `?` ergonomics across all 5 error types.
    fn check_err<E: core::error::Error + core::fmt::Display>(e: E) -> String {
        format!("{e}")
    }
    assert!(!check_err(KrisixError::MandatoryOverload).is_empty());
    assert!(!check_err(krisix::wire::WireError::InvalidMagic).is_empty());
    assert!(!check_err(SpatialError::InvalidField).is_empty());
    assert!(!check_err(HtnError::InvalidDomain).is_empty());
    assert!(!check_err(CookError::InvalidBrain).is_empty());

    // 2. Verify cook_bundle cross-asset validation + decode_bundle single-pass roundtrip.
    let mut bb = BrainBuilder::new(1, 1);
    let root = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act = bb.add_action(
        "patrol",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
    );
    bb.scope_action(root, act);
    bb.add_input_name(InputKey(0), "threat");
    let built = bb.build().unwrap();

    let mut bad_htn = HtnDomainBuilder::new();
    let _f_ghost = bad_htn.add_bool_fact("f", false);
    let _bad_p = bad_htn.add_primitive("ghost", PrimitiveDraft::new(ActionId(99)));
    let bad_dom = bad_htn.build().unwrap();
    assert_eq!(
        cook_bundle(&built, BundleExtras::new().with_htn_domain(&bad_dom)),
        Err(CookError::CrossAssetMismatch)
    );

    let mut good_htn = HtnDomainBuilder::new();
    let _f_done = good_htn.add_bool_fact("done", false);
    let p0 = good_htn.add_primitive("step0", PrimitiveDraft::new(act.0));
    let pause = good_htn.add_pause_plan("pause");
    let root_pause = good_htn.add_compound("root_pause");
    good_htn.add_method(root_pause, [], [p0, pause]).unwrap();
    let good_dom = good_htn.build().unwrap();
    let gcfg = GridConfig {
        layer_params: Default::default(),
        chunks_x: 1,
        chunks_y: 1,
        chunk_size: 4,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::DirtyEvent,
        diffusion: 0.25,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 4,
        max_portals: 2,
    };
    let cooked = cook_bundle(
        &built,
        BundleExtras::new()
            .with_spatial_grid(&gcfg)
            .with_htn_domain(&good_dom)
            .with_symbols(true),
    )
    .unwrap();
    let decoded = decode_bundle(
        &cooked.0,
        &krisix::wire::WireLimits::default(),
        krisix_cook::DecodeOptions::new().with_spatial(FieldLayoutSkew(0), 4),
    )
    .unwrap();
    assert_eq!(decoded.brain.hash(), built.brain.hash());
    assert!(decoded.spatial_grid.is_some());
    assert!(decoded.htn_domain.is_some());
    assert_eq!(
        decoded.symbols.as_ref().unwrap().input_name(InputKey(0)),
        Some("threat")
    );

    // 3. True joint prepare-before-publish using `Kernel::prepared_verdict` + BatchOutput checks.
    let mut k = Kernel::new_owned(
        &decoded.brain,
        KernelConfig::for_brain(&decoded.brain, 2, 2),
    )
    .unwrap();
    k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let dom = decoded.htn_domain.unwrap();
    let mut htn = HtnPlanner::new_owned(
        &dom,
        PlannerLimits {
            max_expansions: 16,
            max_depth: 4,
            max_plan_steps: 4,
            max_facts: 4,
            max_frames: 8,
            max_undo_entries: 16,
        },
        AgentId(1),
    )
    .unwrap();
    // P1-11: prepare_commit must reject AcceptedInFlight / StepCompleted before any plan is active.
    let dummy_key = FeedbackKey {
        agent: AgentId(1),
        activation: ActivationId(1),
        channel: ChannelId(0),
        execution: ExecutionId(1),
    };
    assert_eq!(
        htn.prepare_commit(Tick(0), StepCommitOutcome::AcceptedInFlight(dummy_key))
            .unwrap_err(),
        HtnError::InvalidSettlement
    );
    assert_eq!(
        htn.prepare_commit(Tick(0), StepCommitOutcome::StepCompleted(dummy_key))
            .unwrap_err(),
        HtnError::InvalidSettlement
    );

    htn.begin_plan(
        TaskId(0),
        Tick(0),
        TickDelta(4),
        krisix_htn::planner::ReplanMode::Replace,
    )
    .unwrap();
    let _ = htn.step_plan(Tick(0), 8);
    htn.commit(Tick(1), StepCommitOutcome::None).unwrap();
    let step = htn.current_step().unwrap();
    let prop = htn
        .propose_current_step(&decoded.brain.actions()[0], UtilityValue::ONE, false)
        .unwrap()
        .unwrap();
    k.push_external_proposal(prop).unwrap();

    let mut w = MapWorld::default();
    w.set_input(AgentId(1), TargetKey::None, InputKey(0), 0.1);
    let mut trace = NoopTrace;
    let plan = k.plan_tick(&w, Tick(1), 2, false).unwrap();
    // Passing an un-run empty batch when work_count == 1 MUST fail P1-3 coverage validation!
    let mut batch = k.alloc_batch_output(false);
    assert_eq!(
        k.prepare_commit(&plan, core::slice::from_ref(&batch))
            .unwrap_err(),
        KrisixError::InvalidInput
    );
    let r = plan.worker_range(0, 1);
    k.run_batch(
        &plan,
        r,
        &w,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    let pk = k
        .prepare_commit(&plan, core::slice::from_ref(&batch))
        .unwrap();
    let verdict = k
        .prepared_verdict(&pk, AgentId(1), ChannelId(0))
        .unwrap()
        .expect("verdict visible before publish");
    assert!(verdict.is_accepted());
    assert_eq!(verdict.action, step.action);
    let outcome = if verdict.is_accepted()
        && verdict.action == step.action
        && verdict.target == step.target
    {
        StepCommitOutcome::AcceptedInFlight(verdict.feedback_key.unwrap())
    } else {
        StepCommitOutcome::Rejected
    };
    let ph = htn.prepare_commit(Tick(1), outcome).unwrap();
    let _ = k.publish_commit(pk, &mut trace, None);
    htn.publish_commit(ph);
    assert!(htn.is_active_step_in_flight());

    // P1-11 + P1-12: While step 0 is in flight, stage a replacement `[p0, pause]` compound task.
    // On Tick(2) commit with None (still in flight), the replacement plan must stay staged
    // and NOT overwrite the active in-flight step; once StepCompleted fires, it swaps in.
    htn.begin_plan(
        root_pause.0,
        Tick(1),
        TickDelta(4),
        krisix_htn::planner::ReplanMode::Replace,
    )
    .unwrap();
    let _ = htn.step_plan(Tick(1), 8);
    assert!(!htn.is_awaiting_pause_continuation());
    htn.commit(Tick(2), StepCommitOutcome::None).unwrap();
    assert!(htn.is_active_step_in_flight());
    let key0 = htn.active_step_key().unwrap();
    htn.commit(Tick(3), StepCommitOutcome::StepCompleted(key0))
        .unwrap();
    assert!(!htn.is_active_step_in_flight());
    assert_eq!(htn.active_plan_remaining().len(), 1);
    assert!(!htn.is_awaiting_pause_continuation());
    let key1 = FeedbackKey {
        agent: AgentId(1),
        activation: ActivationId(1),
        channel: ChannelId(0),
        execution: ExecutionId(2),
    };
    htn.commit(Tick(4), StepCommitOutcome::AcceptedInFlight(key1))
        .unwrap();
    htn.commit(Tick(5), StepCommitOutcome::StepCompleted(key1))
        .unwrap();
    assert!(htn.active_plan_remaining().is_empty());
    assert!(htn.is_awaiting_pause_continuation());

    // 4. DirtyEvent `mark_dirty` during staged F+1 wait is preserved + large shift_origin safe.
    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    grid.mark_dirty();
    assert!(grid.step_slice(Tick(0), 64, SimdMode::Auto).unwrap() > 0);
    // Mark dirty again BEFORE F+1 publish!
    grid.mark_dirty();
    grid.commit(Tick(1)).unwrap();
    assert!(
        grid.step_slice(Tick(1), 64, SimdMode::Auto).unwrap() > 0,
        "mark_dirty during F+1 wait must not be swallowed by publish_commit"
    );
    grid.shift_origin(1 << 28, 0).unwrap();
}
