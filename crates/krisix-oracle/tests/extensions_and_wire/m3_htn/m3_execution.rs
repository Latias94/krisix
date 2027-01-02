#![forbid(unsafe_code)]

use super::*;

#[test]
fn zero_speculative_poisoning_forced_rejection_at_every_step_and_exec_invalidation() {
    let _guard = DeterministicFpGuard::enter();
    // Build a 3-step sequential plan where EVERY step has a PlanAndExecute counter increment
    // AND an ExecutingCondition (`abort_flag == false`), all competing for an exclusive Core slot!
    let mut bb = BrainBuilder::new(1, 1);
    let slot_pool = bb.add_quota_pool("exclusive_op", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let root_s = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let a0 = bb.add_action(
        "step0",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(5)
            .resources(ResourceMask(1))
            .quota(slot_pool, TickDelta(3))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let a1 = bb.add_action(
        "step1",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(5)
            .resources(ResourceMask(1))
            .quota(slot_pool, TickDelta(3))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let a2 = bb.add_action(
        "step2",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(5)
            .resources(ResourceMask(1))
            .quota(slot_pool, TickDelta(3))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let blocker = bb.add_action(
        "blocker_high_prio",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(50) // strictly outranks HTN steps -> forces arbitration rejection!
            .resources(ResourceMask(1))
            .quota(slot_pool, TickDelta(1))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    for a in [a0, a1, a2, blocker] {
        bb.scope_action(root_s, a);
    }
    let built = bb.build().unwrap();

    // HTN domain: fact 0 = progress (Int=0), fact 1 = ok_to_run (Bool=true).
    let facts = [
        FactDef {
            kind: FactKind::Integer,
            default: FactValue::Integer(0),
        },
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(true),
        },
    ];
    let conditions = [FactCondition::Eq {
        key: FactKey(1),
        value: FactValue::Bool(true),
    }];
    let effects = [FactEffect {
        key: FactKey(0),
        op: FactEffectOp::AddInt(1),
        effect_type: EffectType::PlanAndExecute,
    }];
    let methods = [MethodDef {
        exec_cond_start: 0,
        exec_cond_len: 0,
        method_index: 0,
        precond_start: 0,
        precond_len: 0,
        subtask_start: 0,
        subtask_len: 3,
    }];
    let subtasks = [TaskId(1), TaskId(2), TaskId(3)];
    let mk_prim = |act: ActionId| TaskDef::Primitive {
        action: act,
        default_target: TargetKey::Slot(SlotId(7)),
        target_fact: None,
        precond_start: 0,
        precond_len: 0,
        exec_cond_start: 0,
        exec_cond_len: 1,
        effect_start: 0,
        effect_len: 1,
    };
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 1,
        },
        mk_prim(a0.0),
        mk_prim(a1.0),
        mk_prim(a2.0),
    ];
    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &effects,
    })
    .unwrap();

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    kernel.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap(); // blocker
    kernel.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap(); // HTN agent
    let mut batches = [BatchOutput::new_owned(16, 16, false)];
    let mut trace = NoopTrace;

    let mut planner = HtnPlanner::new_owned(&domain, default_limits(4), AgentId(2)).unwrap();
    planner
        .begin_plan(TaskId(0), Tick(0), TickDelta(20), ReplanMode::Replace)
        .unwrap();
    let (out, mut tick) = finish_and_publish(&mut planner, Tick(0), 20);
    assert_eq!(out, PlanOutcome::Ready);
    assert_eq!(planner.active_plan().len(), 3);

    // Force arbitration rejection at EVERY step (0, 1, 2) before letting it succeed!
    for expected_step in 0..3usize {
        let step = planner.current_step().unwrap();
        let action_def = &built.brain.actions()[usize::from(step.action.0)];
        let prop_htn = planner
            .propose_current_step(action_def, UtilityValue::try_new(0.9).unwrap(), false)
            .unwrap()
            .unwrap();
        // High-priority blocker claims the exact same Slot(7)!
        let blocker_def = &built.brain.actions()[usize::from(blocker.0.0)];
        let prop_block = krisix::quota::ActionProposal {
            agent: AgentId(1),
            channel: blocker_def.channel,
            action: blocker_def.id,
            target: TargetKey::Slot(SlotId(7)),
            priority: blocker_def.priority,
            resources: blocker_def.resources,
            utility: UtilityValue::try_new(1.0).unwrap(),
            is_incumbent: false,
            quota_bindings: blocker_def.quota_bindings,
            quota_lease_ticks: blocker_def.quota_lease_ticks,
        };
        kernel.push_external_proposal(prop_block).unwrap();
        kernel.push_external_proposal(prop_htn).unwrap();

        let plan = kernel.plan_tick(&EmptyWorld, tick, 0, false).unwrap();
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
        let _ = kernel.publish_commit(pk, &mut trace, None);

        // Core rejected Agent 2!
        assert!(kernel.active_execution(AgentId(2), ChannelId(0)).is_none());
        let ph = planner
            .prepare_commit(tick, StepCommitOutcome::Rejected)
            .unwrap();
        planner.publish_commit(ph);

        // ZERO SPECULATIVE POISONING: cursor, committed facts, and active MTR are IDENTICAL!
        assert_eq!(planner.last_outcome(), Some(PlanOutcome::Rejected));
        assert_eq!(planner.active_cursor(), expected_step);
        assert_eq!(
            planner.fact(FactKey(0)),
            Some(FactValue::Integer(expected_step as i32))
        );
        assert_eq!(planner.active_mtr(), &[0]);

        // Compare against a freshly rebuilt planner from committed facts: MUST choose the same next step!
        let mut rebuilt = HtnPlanner::new_owned(&domain, default_limits(4), AgentId(2)).unwrap();
        for (k, &v) in planner.committed_facts().iter().enumerate() {
            rebuilt.set_fact(FactKey(k as u16), v).unwrap();
        }
        rebuilt
            .begin_plan(TaskId(0), tick, TickDelta(20), ReplanMode::Replace)
            .unwrap();
        let _ = finish_and_publish(&mut rebuilt, tick, 20);
        assert_eq!(rebuilt.active_plan()[expected_step], step);

        // Next tick (blocker's 1-tick lease expired): HTN step now wins and completes!
        tick = Tick(tick.0 + 1);
        kernel.push_external_proposal(prop_htn).unwrap();
        let plan2 = kernel.plan_tick(&EmptyWorld, tick, 0, false).unwrap();
        batches[0].clear(false);
        kernel
            .run_batch(
                &plan2,
                0..plan2.work_count,
                &EmptyWorld,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batches[0],
            )
            .unwrap();
        let pk2 = kernel.prepare_commit(&plan2, &batches).unwrap();
        let accepted_key = kernel
            .prepared_verdict(&pk2, AgentId(2), ChannelId(0))
            .unwrap()
            .unwrap()
            .feedback_key
            .unwrap();
        let ph_in = planner
            .prepare_commit(tick, StepCommitOutcome::AcceptedInFlight(accepted_key))
            .unwrap();
        let _ = kernel.publish_commit(pk2, &mut trace, None);
        planner.publish_commit(ph_in);
        let live = kernel.active_execution(AgentId(2), ChannelId(0)).unwrap();
        assert_eq!(live.action, step.action);
        assert_eq!(live.feedback_key(AgentId(2), ChannelId(0)), accepted_key);
        // Settle completion feedback on next tick.
        kernel
            .push_feedback(ActionFeedback {
                key: accepted_key,
                status: TaskStatus::Success,
            })
            .unwrap();
        let ph_done = planner
            .prepare_commit(tick, StepCommitOutcome::StepCompleted(accepted_key))
            .unwrap();
        planner.publish_commit(ph_done);
        assert_eq!(
            planner.fact(FactKey(0)),
            Some(FactValue::Integer((expected_step + 1) as i32))
        );
        tick = Tick(tick.0 + 1);
    }

    // Now test ExecutingConditions invalidation + mandatory timeout at zero slice budget!
    planner
        .begin_plan(TaskId(0), tick, TickDelta(3), ReplanMode::Replace)
        .unwrap();
    // Zero slice budget at deadline terminates cleanly (`Invalidated`, NOT resumable `BudgetExhausted`)
    // and emits mandatory wake!
    let (out_to, wake) = planner.step_plan(Tick(tick.0 + 3), 0);
    assert_eq!(out_to, PlanOutcome::Invalidated);
    assert!(!planner.is_search_active());
    assert_eq!(wake.unwrap().agent, AgentId(2));
    assert_eq!(wake.unwrap().tag, 0);

    // Replan, publish, then flip `ok_to_run = false` -> `ExecutingConditions` invalidates plan!
    let t_re = Tick(tick.0 + 4);
    planner
        .begin_plan(TaskId(0), t_re, TickDelta(10), ReplanMode::Replace)
        .unwrap();
    let (_, t_pub) = finish_and_publish(&mut planner, t_re, 20);
    planner
        .set_fact(FactKey(1), FactValue::Bool(false))
        .unwrap();
    assert!(!planner.executing_conditions_hold());
    assert!(
        planner
            .propose_current_step(
                &built.brain.actions()[0],
                UtilityValue::try_new(0.8).unwrap(),
                false
            )
            .unwrap()
            .is_none()
    );
    let pinv = planner
        .prepare_commit(Tick(t_pub.0 + 1), StepCommitOutcome::None)
        .unwrap();
    planner.publish_commit(pinv);
    assert_eq!(planner.last_outcome(), Some(PlanOutcome::Invalidated));
    assert!(planner.active_plan().is_empty());
}

// ===== FOUR HEADLESS BEHAVIORAL ARENAS (M3 EXIT EVIDENCE) =====

#[test]
fn headless_arena_1_tactical_squad_cover_exclusivity_and_progress() {
    let _guard = DeterministicFpGuard::enter();
    let mut bb = BrainBuilder::new(1, 1);
    let cover_pool = bb.add_quota_pool("cover", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let root = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let take_cover = bb.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(1))
            .quota(cover_pool, TickDelta(4))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    bb.scope_action(root, take_cover);
    let built = bb.build().unwrap();
    let act_def = &built.brain.actions()[0];

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(6, 12)).unwrap();
    for i in 1..=6u64 {
        kernel.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
    }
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
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 16,
    };
    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    grid.set_cell(
        0,
        CellKey {
            chunk_x: 0,
            chunk_y: 0,
            floor: 0,
            local_x: 0,
            local_y: 0,
        },
        UtilityValue::try_new(10.0).unwrap(),
    )
    .unwrap();
    let mut eqs = EqsPool::new_owned(6, 3).unwrap();
    let cover_slots = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
    ];
    struct CoverSrc<'a>(SourceStamp, &'a [TargetKey]);
    impl CandidateSource for CoverSrc<'_> {
        fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
            (self.0, self.1)
        }
    }

    let mut qids = Vec::new();
    for i in 1..=6u64 {
        qids.push(
            eqs.submit(
                EqsRequest {
                    query_tag: 0,
                    generator: Default::default(),
                    agent: AgentId(i),
                    top_k: 3,
                    restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 4 },
                    timeout: TickDelta(20),
                },
                grid.source_stamp(),
                Tick(0),
            )
            .unwrap(),
        );
    }
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 6];
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;
    let mut grants_per_agent = [0u32; 6];

    for t in 0..24u64 {
        let src = CoverSrc(grid.source_stamp(), &cover_slots);
        let _ = eqs
            .step_queries(
                Tick(t),
                24,
                &src,
                |ag, tk| {
                    let s = match tk {
                        TargetKey::Slot(SlotId(id)) => {
                            0.4 + (((ag.agent.0 + u64::from(id)) % 3) as f32) * 0.2
                        }
                        _ => 0.0,
                    };
                    UtilityValue::try_new(s).ok()
                },
                &mut wakes,
            )
            .unwrap();
        for (idx, &qid) in qids.iter().enumerate() {
            let aid = AgentId(idx as u64 + 1);
            if kernel.active_execution(aid, ChannelId(0)).is_none()
                && let Some(prop) = propose_reservation_from_eqs(
                    &eqs,
                    qid,
                    Tick(t),
                    grid.source_stamp(),
                    aid,
                    act_def,
                    krisix::brain::QuotaKeying::ByTargetSlot,
                    |_| false,
                    |_| true,
                )
                .unwrap()
            {
                let _ = kernel.push_external_proposal(prop);
            }
        }
        let _ = kernel
            .tick_all(
                &EmptyWorld,
                Tick(t),
                0,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();

        // Judge invariant: ZERO dual-occupied cover slots on ANY tick!
        let mut occupied = [0u32; 4];
        for (i, grant) in grants_per_agent.iter_mut().enumerate() {
            if let Some(ex) = kernel.active_execution(AgentId(i as u64 + 1), ChannelId(0)) {
                *grant += 1;
                if let TargetKey::Slot(SlotId(s)) = ex.target {
                    occupied[s as usize] += 1;
                    assert!(
                        occupied[s as usize] <= 1,
                        "tick {t}: dual occupancy on cover slot {s}"
                    );
                }
            }
        }
    }
    assert!(
        grants_per_agent.iter().filter(|&&g| g > 0).count() >= 3,
        "squad failed to utilize available cover slots: {grants_per_agent:?}"
    );
}

#[test]
fn headless_arena_2_priority_survival_interrupt_without_htn_effect_leak() {
    let _guard = DeterministicFpGuard::enter();
    let (domain, _) = build_tactical_pair();
    let mut planner = HtnPlanner::new_owned(&domain, default_limits(16), AgentId(1)).unwrap();
    // Start healthy patrol/engage plan (health = 0.8, ammo = 2 -> BurstFire MTR [1, 0]).
    planner
        .begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
        .unwrap();
    let (_, t1) = finish_and_publish(&mut planner, Tick(0), 50);
    assert_eq!(planner.active_mtr(), &[1, 0]);

    // Sudden hazard drops health to 0.2 -> strict MTR replan switches to [0] (TakeCover + Heal)
    // WITHOUT leaking BurstFire's `ammo -= 1` into committed_facts!
    planner
        .set_fact(
            FactKey(4),
            FactValue::Score(NormalizedScore::try_new(0.2).unwrap()),
        )
        .unwrap();
    planner
        .begin_plan(TaskId(0), t1, TickDelta(10), ReplanMode::StrictlyBetter)
        .unwrap();
    let (out, _) = finish_and_publish(&mut planner, t1, 50);
    assert_eq!(out, PlanOutcome::Ready);
    assert_eq!(planner.active_mtr(), &[0]);
    assert_eq!(planner.active_plan()[0].action, ActionId(1)); // TakeCover!
    assert_eq!(planner.fact(FactKey(1)), Some(FactValue::Integer(2))); // Ammo untouched!
}

#[test]
fn headless_arena_3_shared_station_quota_fairness_zero_starvation() {
    let _guard = DeterministicFpGuard::enter();
    let mut bb = BrainBuilder::new(1, 1);
    let station_pool = bb.add_quota_pool("ammo_station", 2, krisix::brain::QuotaKeying::Global); // 2 shared stations for 6 agents
    let root = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let resupply = bb.add_action(
        "resupply",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .resources(ResourceMask(1))
            .quota(station_pool, TickDelta(2))
            .max_duration(TickDelta(2))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    bb.scope_action(root, resupply);
    let built = bb.build().unwrap();

    struct NeedWorld;
    impl WorldView for NeedWorld {
        fn read_input(
            &self,
            _agent: AgentId,
            _target: TargetKey,
            _input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            Ok(NormalizedScore::ONE)
        }
        fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
            CandidateBatch(&[] as &[Candidate])
        }
    }

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(6, 12)).unwrap();
    for i in 1..=6u64 {
        kernel.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
    }
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;
    let mut served = [0u32; 6];

    for t in 0..30u64 {
        let _ = kernel
            .tick_all(
                &NeedWorld,
                Tick(t),
                6,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        let mut active_now = 0u32;
        for (i, slot) in served.iter_mut().enumerate() {
            if kernel
                .active_execution(AgentId(i as u64 + 1), ChannelId(0))
                .is_some()
            {
                active_now += 1;
                *slot += 1;
            }
        }
        assert!(
            active_now <= 2,
            "tick {t}: exceeded station quota capacity 2!"
        );
    }
    // Aging fairness ensures EVERY agent gets served (zero starvation)!
    for (i, &count) in served.iter().enumerate() {
        assert!(count > 0, "agent {} starved at shared station!", i + 1);
    }
}

#[test]
fn headless_arena_4_multi_phase_pause_plan_recon_branches_accurately() {
    let _guard = DeterministicFpGuard::enter();
    // Run the exact PausePlan domain across both outcomes (`threat_high = true` vs `false`)
    // and confirm distinct accurate post-recon decisions.
    let facts = [
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
    ];
    let conditions = [FactCondition::Eq {
        key: FactKey(0),
        value: FactValue::Bool(true),
    }];
    let methods = [
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 0,
            subtask_len: 3,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 0,
            precond_len: 1,
            subtask_start: 3,
            subtask_len: 1,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 1,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 4,
            subtask_len: 1,
        },
    ];
    let subtasks = [TaskId(2), TaskId(3), TaskId(1), TaskId(4), TaskId(5)];
    let mk_p = |id: u16| TaskDef::Primitive {
        action: ActionId(id),
        default_target: TargetKey::None,
        target_fact: None,
        precond_start: 0,
        precond_len: 0,
        exec_cond_start: 0,
        exec_cond_len: 0,
        effect_start: 0,
        effect_len: 0,
    };
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 1,
        },
        TaskDef::Compound {
            method_start: 1,
            method_len: 2,
        },
        mk_p(1),
        TaskDef::PausePlan,
        mk_p(2), // Retreat
        mk_p(3), // Strike
    ];
    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &[],
    })
    .unwrap();

    for (threat_after_recon, expected_action) in [(true, ActionId(2)), (false, ActionId(3))] {
        let mut p = HtnPlanner::new_owned(&domain, default_limits(4), AgentId(1)).unwrap();
        p.begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
            .unwrap();
        let (o1, t1) = finish_and_publish(&mut p, Tick(0), 10);
        assert_eq!(o1, PlanOutcome::Pending);
        accept_and_complete_step(&mut p, Tick(t1.0 + 1), 1);
        assert!(p.is_awaiting_pause_continuation());
        p.set_fact(FactKey(0), FactValue::Bool(threat_after_recon))
            .unwrap();
        p.begin_resume_pause(Tick(t1.0 + 2), TickDelta(10)).unwrap();
        let (o2, _) = finish_and_publish(&mut p, Tick(t1.0 + 2), 10);
        assert_eq!(o2, PlanOutcome::Ready);
        assert_eq!(p.active_plan()[0].action, expected_action);
    }
}
