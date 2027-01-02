#![forbid(unsafe_code)]

use super::*;

#[test]
fn joint_core_spatial_htn_transaction_failure_injection_and_rollback_chaos() {
    let _guard = DeterministicFpGuard::enter();
    let (domain, _) = build_tactical_pair();

    let mut bb = BrainBuilder::new(1, 1);
    let pool = bb.add_quota_pool("cover", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let root_s = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    // ID 0 is a competing EQS reservation. IDs 1..=7 follow the tactical domain.
    for (i, name) in [
        "reserve", "cover", "heal", "aim", "burst", "patrol", "single", "reload",
    ]
    .iter()
    .enumerate()
    {
        let mut draft = ActionDraft::new(ChannelId(0))
            .priority(if i == 0 { 20 } else { 10 })
            .resources(ResourceMask(1))
            .targeted(matches!(i, 0 | 1 | 4 | 6))
            .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity());
        if i <= 1 {
            draft = draft.quota(pool, TickDelta(3));
        }
        let action = bb.add_action(name, draft);
        assert_eq!(action.0, ActionId(i as u16));
        bb.scope_action(root_s, action);
    }
    let built = bb.build().unwrap();
    let reservation = &built.brain.actions()[0];

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    kernel.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let gcfg = GridConfig {
        layer_params: Default::default(),
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(32),
        max_portals: 0,
        tile_pool_pages: 96,
    };
    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    let mut eqs = EqsPool::new_owned(4, 2).unwrap();
    let mut htn = HtnPlanner::new_owned(&domain, default_limits(16), AgentId(1)).unwrap();

    // Inject HTN restore failure -> ZERO subsystems mutated!
    let mut ks = kernel.alloc_snapshot();
    let mut gs = grid.alloc_snapshot();
    let mut es = eqs.alloc_snapshot();
    let mut hs = htn.alloc_snapshot();
    let bad_hs = htn.alloc_snapshot();
    kernel.capture_with_digest(&mut ks).unwrap();
    grid.capture(&mut gs).unwrap();
    eqs.capture(&mut es).unwrap();
    htn.capture(&mut hs).unwrap();
    // `bad_hs` is uncaptured (`!bad_hs.is_valid()`), triggering HTN prepare_restore failure.
    assert!(!bad_hs.is_valid());

    htn.set_fact(FactKey(1), FactValue::Integer(9)).unwrap();
    let live_d = (
        kernel.canonical_digest(),
        grid.canonical_digest(),
        eqs.canonical_digest(),
        htn.canonical_digest(),
    );
    let fail_res = (|| -> Result<(), &'static str> {
        let pk = kernel.prepare_restore(&ks).map_err(|_| "core")?;
        let pg = grid.prepare_restore(&gs).map_err(|_| "grid")?;
        let pe = eqs.prepare_restore(&es).map_err(|_| "eqs")?;
        let ph = htn
            .prepare_restore_with_kernel(&bad_hs, &pk)
            .map_err(|_| "htn")?;
        kernel.publish_restore(pk);
        grid.publish_restore(pg);
        eqs.publish_restore(pe);
        htn.publish_restore(ph);
        Ok(())
    })();
    assert_eq!(fail_res, Err("htn"));
    assert_eq!(
        (
            kernel.canonical_digest(),
            grid.canonical_digest(),
            eqs.canonical_digest(),
            htn.canonical_digest()
        ),
        live_d
    );
    grid.recycle(&mut gs).unwrap();

    // 100-tick 4-subsystem nested 1..=6 frame rollback chaos!
    let mut k_ring: Vec<_> = (0..16).map(|_| kernel.alloc_snapshot()).collect();
    let mut g_ring: Vec<_> = (0..16).map(|_| grid.alloc_snapshot()).collect();
    let mut e_ring: Vec<_> = (0..16).map(|_| eqs.alloc_snapshot()).collect();
    let mut h_ring: Vec<_> = (0..16).map(|_| htn.alloc_snapshot()).collect();
    let mut d_ring = vec![([0u8; 32], [0u8; 32], [0u8; 32], [0u8; 32]); 16];

    let mut batches = [BatchOutput::new_owned(16, 16, false)];
    let mut trace = NoopTrace;
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];
    let cover_slots = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    struct Src<'a>(SourceStamp, &'a [TargetKey]);
    impl CandidateSource for Src<'_> {
        fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
            (self.0, self.1)
        }
    }

    let mut rng = SplitMix64::new(0xA3_9999_7777);
    let mut cur_tick = 0u64;
    let mut oldest_valid = 0u64;
    let mut query = None;
    let mut query_ring = [None; 16];
    let mut cover_submitted = false;
    let (mut submitted, mut accepted, mut rejected, mut completed, mut ready, mut rollbacks) =
        (0, 0, 0, 0, 0, 0);
    for _step in 0..100u64 {
        let slot = (cur_tick as usize) % 16;
        kernel.capture_with_digest(&mut k_ring[slot]).unwrap();
        grid.capture(&mut g_ring[slot]).unwrap();
        eqs.capture(&mut e_ring[slot]).unwrap();
        query_ring[slot] = query;
        htn.capture(&mut h_ring[slot]).unwrap();
        d_ring[slot] = (
            kernel.canonical_digest(),
            grid.canonical_digest(),
            eqs.canonical_digest(),
            htn.canonical_digest(),
        );
        if cur_tick >= 16 {
            oldest_valid = oldest_valid.max(cur_tick - 15);
        }

        // Spatial step -> host projects health/ammo -> HTN sliced plan -> Core commit!
        let _ = grid.step_slice(Tick(cur_tick), 16, SimdMode::Auto).unwrap();
        let src = Src(grid.source_stamp(), &cover_slots);
        let now = Tick(cur_tick);
        let agent = AgentId(1);
        let channel = ChannelId(0);
        if query.is_none() {
            query = Some(
                eqs.submit(
                    EqsRequest {
                        query_tag: 0,
                        generator: Default::default(),
                        agent,
                        top_k: 2,
                        restart_policy: EqsRestartPolicy::FailOnChange,
                        timeout: TickDelta(4),
                    },
                    src.0,
                    now,
                )
                .unwrap(),
            );
        }
        let (_, wake_count) = eqs
            .step_queries(now, 4, &src, |_, _| Some(UtilityValue::ONE), &mut wakes)
            .unwrap();
        for &wake in &wakes[..wake_count] {
            kernel.push_extension_mandatory(wake).unwrap();
        }
        let id = query.unwrap();
        let mut competitor = None;
        match eqs.status_at_stamp(id, now, src.0).unwrap() {
            krisix_spatial::EqsStatus::InProgress => (),
            status => {
                if status == krisix_spatial::EqsStatus::Ready {
                    competitor = propose_reservation_from_eqs(
                        &eqs,
                        id,
                        now,
                        src.0,
                        agent,
                        reservation,
                        krisix::brain::QuotaKeying::ByTargetSlot,
                        |_| false,
                        |_| true,
                    )
                    .unwrap();
                    assert!(competitor.is_some());
                    ready += 1;
                }
                assert!(eqs.release(id));
                query = None;
            }
        }
        if !htn.is_search_active() && !htn.has_staged_plan() && htn.active_plan().is_empty() {
            let low = (rng.next_u64() & 1) == 0;
            htn.set_fact(
                FactKey(4),
                FactValue::Score(NormalizedScore::try_new(if low { 0.2 } else { 0.8 }).unwrap()),
            )
            .unwrap();
            htn.set_fact(FactKey(2), FactValue::Bool(false)).unwrap();
            htn.begin_plan(
                TaskId(0),
                Tick(cur_tick),
                TickDelta(10),
                ReplanMode::Replace,
            )
            .unwrap();
        }
        let (_, wake_opt) = htn.step_plan(Tick(cur_tick), 2);
        if let Some(w) = wake_opt {
            kernel.push_extension_mandatory(w).unwrap();
        }
        let active_key = htn.active_step_key();
        if let Some(exec) = kernel.active_execution(agent, channel) {
            if let Some(key) = active_key {
                let step = htn.current_step().unwrap();
                assert_eq!((exec.action, exec.target), (step.action, step.target));
                assert_eq!(exec.feedback_key(agent, channel), key);
            } else {
                assert_eq!(exec.action, reservation.id);
            }
            kernel
                .push_feedback(ActionFeedback {
                    key: exec.feedback_key(agent, channel),
                    status: TaskStatus::Success,
                })
                .unwrap();
        } else {
            assert!(active_key.is_none());
        }
        let mut proposed = None;
        if active_key.is_none()
            && let Some(step) = htn.current_step()
        {
            let def = &built.brain.actions()[usize::from(step.action.0)];
            let prop = htn
                .propose_current_step(def, UtilityValue::try_new(0.9).unwrap(), false)
                .unwrap()
                .unwrap();
            kernel.push_external_proposal(prop).unwrap();
            proposed = Some(prop);
            cover_submitted |= prop.action == ActionId(1);
            submitted += 1;
            if let Some(other) = competitor {
                kernel.push_external_proposal(other).unwrap();
            }
        }
        let plan = kernel
            .plan_tick(&EmptyWorld, Tick(cur_tick), 4, false)
            .unwrap();
        assert_eq!(plan.stale_feedback_count, 0);
        batches[0].clear(false);
        kernel
            .run_batch(
                &plan,
                0..plan.work_count,
                &EmptyWorld,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batches[0],
            )
            .unwrap();
        let pk = kernel.prepare_commit(&plan, &batches).unwrap();
        let pg = grid.prepare_commit(Tick(cur_tick)).unwrap();
        let step_outcome = if let Some(prop) = proposed {
            let verdict = kernel
                .prepared_verdict(&pk, agent, channel)
                .unwrap()
                .unwrap();
            if verdict.is_accepted()
                && (verdict.action, verdict.target) == (prop.action, prop.target)
            {
                accepted += 1;
                StepCommitOutcome::AcceptedInFlight(verdict.feedback_key.unwrap())
            } else {
                let winner = competitor.unwrap();
                assert!(verdict.is_accepted());
                assert_eq!(
                    (verdict.action, verdict.target),
                    (winner.action, winner.target)
                );
                rejected += 1;
                StepCommitOutcome::Rejected
            }
        } else if let Some(key) = active_key {
            completed += 1;
            StepCommitOutcome::StepCompleted(key)
        } else {
            StepCommitOutcome::None
        };
        let ph = htn.prepare_commit(Tick(cur_tick), step_outcome).unwrap();
        let _ = kernel.publish_commit(pk, &mut trace, None);
        grid.publish_commit(pg);
        htn.publish_commit(ph);
        cur_tick += 1;

        let max_back = cur_tick.saturating_sub(oldest_valid).min(6);
        if max_back >= 1 && (rng.next_u64() % 6) == 0 {
            let back = (rng.next_u64() % max_back) + 1;
            let target_tick = cur_tick - back;
            let rslot = (target_tick as usize) % 16;
            let rpk = kernel.prepare_restore(&k_ring[rslot]).unwrap();
            let rpg = grid.prepare_restore(&g_ring[rslot]).unwrap();
            let rpe = eqs.prepare_restore(&e_ring[rslot]).unwrap();
            let rph = htn
                .prepare_restore_with_kernel(&h_ring[rslot], &rpk)
                .unwrap();
            kernel.publish_restore(rpk);
            grid.publish_restore(rpg);
            eqs.publish_restore(rpe);
            htn.publish_restore(rph);
            query = query_ring[rslot];
            rollbacks += 1;
            assert_eq!(
                (
                    kernel.canonical_digest(),
                    grid.canonical_digest(),
                    eqs.canonical_digest(),
                    htn.canonical_digest()
                ),
                d_ring[rslot]
            );
            cur_tick = target_tick;
        }
    }
    if let Some(id) = query {
        assert!(eqs.release(id));
    }
    assert_eq!(eqs.active_count(), 0);
    assert!(cover_submitted);
    assert_eq!(submitted, accepted + rejected);
    assert!(
        submitted > 0 && accepted > 0 && rejected > 0 && completed > 0,
        "submitted={submitted} accepted={accepted} rejected={rejected} completed={completed}"
    );
    assert!(
        ready > 0 && rollbacks > 0,
        "ready={ready} rollbacks={rollbacks}"
    );
    for s in &mut g_ring {
        grid.recycle(s).unwrap();
    }
}

#[test]
fn no_std_from_buffers_matches_owned_bit_exact() {
    let _guard = DeterministicFpGuard::enter();
    let (domain, _) = build_tactical_pair();
    let lim = default_limits(16);
    let req = PlannerRequirements::compute(&domain, lim).unwrap();

    let mut cf = vec![FactValue::Bool(true); req.facts + 3];
    let mut sf = vec![FactValue::Bool(true); req.facts + 3];
    let mut us = vec![UndoEntry::default(); req.undo_entries + 2];
    let mut fr = vec![SearchFrame::default(); req.frames + 2];
    let mut fp = vec![StackTask::default(); req.frame_task_pool + 2];
    let mut ts = vec![StackTask::default(); req.task_stack + 2];
    let mut wp = vec![PlanStep::default(); req.plan_steps + 2];
    let mut wm = vec![99u16; req.mtr_len + 2];
    let mut sp = vec![PlanStep::default(); req.plan_steps + 2];
    let mut sm = vec![99u16; req.mtr_len + 2];
    let mut spt = vec![StackTask::default(); req.task_stack + 2];
    let mut ap = vec![PlanStep::default(); req.plan_steps + 2];
    let mut am = vec![99u16; req.mtr_len + 2];
    let mut apt = vec![StackTask::default(); req.task_stack + 2];

    let mut monitors = core::array::from_fn::<_, 3, _>(|_| vec![0; req.monitor_slots]);
    let [working, active, staged] = &mut monitors;
    let mut b_htn = HtnPlanner::from_buffers(
        &domain,
        lim,
        AgentId(42),
        PlannerBuffers {
            working_monitors: working,
            active_monitors: active,
            staged_monitors: staged,
            committed_facts: &mut cf,
            shadow_facts: &mut sf,
            undo_stack: &mut us,
            frames: &mut fr,
            frame_task_pool: &mut fp,
            task_stack: &mut ts,
            working_plan: &mut wp,
            working_mtr: &mut wm,
            staged_plan: &mut sp,
            staged_mtr: &mut sm,
            staged_pause_tail: &mut spt,
            active_plan: &mut ap,
            active_mtr: &mut am,
            active_pause_tail: &mut apt,
        },
    )
    .unwrap();
    let mut o_htn = HtnPlanner::new_owned(&domain, lim, AgentId(42)).unwrap();
    assert_eq!(b_htn.canonical_digest(), o_htn.canonical_digest());

    // Also test borrowed HtnSnapshot::from_buffers!
    let mut scf = vec![FactValue::default(); req.facts];
    let mut ssf = vec![FactValue::default(); req.facts];
    let mut sus = vec![UndoEntry::default(); req.undo_entries];
    let mut sfr = vec![SearchFrame::default(); req.frames];
    let mut sfp = vec![StackTask::default(); req.frame_task_pool];
    let mut sts = vec![StackTask::default(); req.task_stack];
    let mut swp = vec![PlanStep::default(); req.plan_steps];
    let mut swm = vec![0u16; req.mtr_len];
    let mut ssp = vec![PlanStep::default(); req.plan_steps];
    let mut ssm = vec![0u16; req.mtr_len];
    let mut sspt = vec![StackTask::default(); req.task_stack];
    let mut sap = vec![PlanStep::default(); req.plan_steps];
    let mut sam = vec![0u16; req.mtr_len];
    let mut sapt = vec![StackTask::default(); req.task_stack];
    let mut monitors = core::array::from_fn::<_, 3, _>(|_| vec![0; req.monitor_slots]);
    let [working, active, staged] = &mut monitors;
    let mut b_snap = HtnSnapshot::from_buffers(
        &domain,
        lim,
        PlannerBuffers {
            working_monitors: working,
            active_monitors: active,
            staged_monitors: staged,
            committed_facts: &mut scf,
            shadow_facts: &mut ssf,
            undo_stack: &mut sus,
            frames: &mut sfr,
            frame_task_pool: &mut sfp,
            task_stack: &mut sts,
            working_plan: &mut swp,
            working_mtr: &mut swm,
            staged_plan: &mut ssp,
            staged_mtr: &mut ssm,
            staged_pause_tail: &mut sspt,
            active_plan: &mut sap,
            active_mtr: &mut sam,
            active_pause_tail: &mut sapt,
        },
    )
    .unwrap();

    b_htn
        .begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
        .unwrap();
    o_htn
        .begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
        .unwrap();
    let _ = finish_and_publish(&mut b_htn, Tick(0), 3);
    let _ = finish_and_publish(&mut o_htn, Tick(0), 100);
    assert_eq!(b_htn.canonical_digest(), o_htn.canonical_digest());

    b_htn.capture(&mut b_snap).unwrap();
    let prep = b_htn.prepare_restore(&b_snap).unwrap();
    b_htn.publish_restore(prep);
    assert_eq!(b_htn.canonical_digest(), o_htn.canonical_digest());
}
