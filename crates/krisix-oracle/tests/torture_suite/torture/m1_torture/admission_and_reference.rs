#![forbid(unsafe_code)]

use super::*;

#[test]
fn mandatory_five_class_admission_runs_with_zero_optional_and_fails_closed_on_overload() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(2, 10);
    let pool = b.add_quota_pool("slot_pool", 2, krisix::brain::QuotaKeying::Global);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let next_scope = b.add_scope("alert", Some(root), UnhandledCompletionPolicy::Stay);
    let a0 = b.add_action(
        "timed_work",
        ActionDraft::new(ChannelId(0))
            .max_duration(TickDelta(2))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let a1 = b.add_action(
        "leased_work",
        ActionDraft::new(ChannelId(1))
            .quota(pool, TickDelta(2))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, a0);
    b.scope_action(root, a1);
    b.add_transition(root, next_scope, 5, 5, TransitionTrigger::OnEvent(77), &[]);
    let built = b.build().unwrap();

    // Exact tight MandatoryLimits: 1 feedback + 2 events/inv + 1 due deadline + 1 expiring lease + 1 ext = 6.
    let cfg = KernelConfig {
        max_groups: 0,
        max_agents: 5,
        max_leases: 4,
        max_external_proposals: 2,
        mandatory: MandatoryLimits {
            max_feedback: 1,
            max_events_and_invalidations: 2,
            max_due_deadlines: 1,
            max_expiring_leases: 1,
            max_extension_mandatory: 1,
        },
    };
    let mut k = Kernel::new_owned(&built.brain, cfg).unwrap();
    for i in 1..=5 {
        k.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
    }
    let mut w = MapWorld::default();
    for i in 1..=5 {
        w.set_input(AgentId(i), TargetKey::None, InputKey(0), 0.8);
    }
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;

    // Tick 0: start executions on agents 1..=2 (so at tick 2 we get due deadlines + expiring leases!).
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
    // Put ALL agents to sleep!
    for i in 1..=5 {
        k.set_agent_sleep(AgentId(i), true).unwrap();
    }

    // At tick 2, both Agent 1 and Agent 2 have due deadlines on ch0 (2 > max_due_deadlines = 1)
    // AND both have expiring leases on ch1 (2 > max_expiring_leases = 1)!
    // Must fail closed with MandatoryOverload and preserve committed digest & pending feedback!
    let exec1 = k.active_execution(AgentId(1), ChannelId(0)).unwrap();
    let fb1 = ActionFeedback {
        key: exec1.feedback_key(AgentId(1), ChannelId(0)),
        status: TaskStatus::Success,
    };
    k.push_feedback(fb1).unwrap();
    let digest_before = k.canonical_digest();
    assert_eq!(
        k.plan_tick(&w, Tick(2), 0, false),
        Err(KrisixError::MandatoryOverload)
    );
    assert_eq!(
        k.canonical_digest(),
        digest_before,
        "MandatoryOverload must leave committed state and pending queues intact"
    );

    // Now test exact-fit five-class admission with ZERO optional budget (`optional_budget = 0`):
    // Despawn Agent 2 so exactly 1 due deadline (Agent 1 ch0) and 1 expiring lease (Agent 1 ch1) remain!
    k.despawn_agent(AgentId(2)).unwrap();
    k.push_event(AgentEvent {
        agent: AgentId(3),
        event_code: 77,
    })
    .unwrap();
    k.push_invalidation(AgentInvalidation {
        agent: AgentId(4),
        channel: None,
    })
    .unwrap();
    k.push_extension_mandatory(ExtensionMandatoryItem {
        agent: AgentId(5),
        tag: 42,
    })
    .unwrap();

    // Tick 2 with optional_budget = 0 MUST admit all 5 mandatory classes and wake sleeping agents!
    let report = k
        .tick_all(
            &w,
            Tick(2),
            0,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
    assert_eq!(report.optional_count, 0);
    assert_eq!(report.mandatory_count, 6); // 1 fb + 1 ev + 1 inv + 1 dl + 1 lease + 1 ext
    assert_eq!(k.agent_scope(AgentId(3)).unwrap().0, next_scope.0);
    assert_eq!(k.is_agent_sleeping(AgentId(3)), Some(false));
    assert_eq!(k.is_agent_sleeping(AgentId(5)), Some(false));
}

#[test]
fn phase_starvation_fairness_and_reservation_livelock_detection() {
    let _guard = DeterministicFpGuard::enter();

    // 1. Phase Starvation guard: 20 awake agents with tight optional_budget = 4 per tick.
    //    Anti-starvation longest-wait ordering guarantees EVERY agent (including highest AgentId)
    //    is selected within 5 ticks (exact fair rotation).
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act = b.add_action(
        "ping",
        ActionDraft::new(ChannelId(0))
            .max_duration(TickDelta(1))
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

    let n = 20usize;
    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(n, 4)).unwrap();
    let mut w = MapWorld::default();
    for i in 1..=n {
        let id = AgentId(i as u64);
        k.spawn_agent(id, PhaseSlot(0)).unwrap();
        w.set_input(id, TargetKey::None, InputKey(0), 0.7);
    }
    let mut batch = BatchOutput::new_owned(n * 2, 16, false);
    let mut trace = NoopTrace;
    let mut visited = BTreeSet::new();
    for t in 0..5u64 {
        k.tick_all(
            &w,
            Tick(t),
            4,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
        for ev in k.committed_events() {
            if let IntentEvent::Enter(slot, _) = *ev {
                visited.insert(slot.key.agent);
            }
        }
    }
    assert_eq!(
        visited.len(),
        n,
        "all 20 agents including highest AgentId must run within 5 ticks under budget=4"
    );

    // 2. Quota Aging & Reservation Livelock detector:
    //    6 equal-priority equal-utility agents contend for a capacity=1 quota pool with lease=2 ticks.
    //    Verify waiting_age rotates ownership across all 6 agents AND tracks completion vs churn.
    let mut b2 = BrainBuilder::new(1, 1);
    let pool = b2.add_quota_pool("exclusive", 1, krisix::brain::QuotaKeying::Global);
    let r2 = b2.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let job = b2.add_action(
        "job",
        ActionDraft::new(ChannelId(0))
            .priority(10)
            .quota(pool, TickDelta(2))
            .cooldown(TickDelta(1))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b2.scope_action(r2, job);
    let built2 = b2.build().unwrap();

    let m = 6usize;
    let mut k2 = Kernel::new_owned(&built2.brain, KernelConfig::uniform(m, 4)).unwrap();
    let mut w2 = MapWorld::default();
    for i in 1..=m {
        let id = AgentId(i as u64);
        k2.spawn_agent(id, PhaseSlot(0)).unwrap();
        w2.set_input(id, TargetKey::None, InputKey(0), 0.5);
    }
    let mut winners = BTreeSet::new();
    let mut completions = 0u32;
    let mut churn_preemptions = 0u32;
    for t in 0..24u64 {
        // Complete any running job after 1 tick of work so lease releases cleanly.
        for i in 1..=m {
            let id = AgentId(i as u64);
            if let Some(exec) = k2.active_execution(id, ChannelId(0))
                && exec.started_tick.0 < t
            {
                k2.push_feedback(ActionFeedback {
                    key: exec.feedback_key(id, ChannelId(0)),
                    status: TaskStatus::Success,
                })
                .unwrap();
                completions += 1;
            }
        }
        k2.tick_all(
            &w2,
            Tick(t),
            m as u32,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
        for ev in k2.committed_events() {
            match *ev {
                IntentEvent::Enter(slot, _) => {
                    winners.insert(slot.key.agent);
                }
                IntentEvent::Exit(_, krisix::intent::ExitReason::Preempted) => {
                    churn_preemptions += 1;
                }
                _ => {}
            }
        }
    }
    assert_eq!(
        winners.len(),
        m,
        "aging must grant the exclusive lease to all 6 contending agents"
    );
    assert!(completions >= m as u32);
    assert_eq!(churn_preemptions, 0, "no reservation livelock churn");
}

#[test]
fn ddmin_shrinks_faulty_decision_sequence_preserving_failure_class() {
    // Demonstrate ddmin shrinking a 24-step sequence down to the minimal 2-step reproducer
    // while preserving `FailureClass::WrongWinner`.
    let steps: Vec<u32> = (0..24).collect();
    let classify = |candidate: &[u32]| -> Option<FailureClass> {
        let has_5 = candidate.iter().position(|&s| s == 5);
        let has_19 = candidate.iter().position(|&s| s == 19);
        match (has_5, has_19) {
            (Some(a), Some(b)) if a < b => Some(FailureClass::WrongWinner),
            _ => None,
        }
    };
    let reduced = ddmin::ddmin(&steps, |candidate| {
        classify(candidate) == Some(FailureClass::WrongWinner)
    });
    assert_eq!(reduced, vec![5, 19]);
}

#[test]
fn reference_matches_global_lease_limit_missing_axes_and_tick_boundaries() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let other = b.add_scope("other", Some(root), UnhandledCompletionPolicy::Stay);
    b.add_transition(
        root,
        other,
        1,
        1,
        TransitionTrigger::OnInputThreshold {
            input: InputKey(0),
            op: krisix::brain::CompareOp::Ge,
            threshold: NormalizedScore::ONE,
        },
        &[],
    );
    let pool = b.add_quota_pool("tokens", 2, krisix::brain::QuotaKeying::Global);
    let action = b.add_action(
        "use",
        ActionDraft::new(ChannelId(0))
            .quota(pool, TickDelta(2))
            .cooldown(TickDelta(5))
            .consideration(InputSource::Agent(InputKey(1)), ResponseCurve::identity()),
    );
    b.scope_action(root, action);
    let built = b.build().unwrap();
    let cfg = KernelConfig::for_brain(&built.brain, 2, 1);
    let mut prod = Kernel::new_owned(&built.brain, cfg).unwrap();
    let mut reference = RefKernel::new(to_ref_brain(&built.brain), cfg.max_leases);
    let ids = [AgentId(1), AgentId(2)];
    for id in ids {
        prod.spawn_agent(id, PhaseSlot(0)).unwrap();
        reference.spawn(id.0, 0, 1);
    }
    let mut batch = prod.alloc_batch_output(false);
    let mut run = |k: &mut Kernel<'_, '_>, world: &MapWorld, tick, budget| {
        k.tick_all(
            world,
            Tick(tick),
            budget,
            SimdMode::Scalar4,
            ScoringMode::Exhaustive,
            &mut batch,
            &mut NoopTrace,
            None,
        )
    };
    let mut world = MapWorld::default();
    // Missing transition axis, missing scoring axis, lease expiry overflow, forbidden tick.
    for (case, tick) in [0, 0, u64::MAX - 1, u64::MAX].into_iter().enumerate() {
        let before = prod.canonical_digest();
        assert_eq!(
            run(&mut prod, &world, tick, 2).unwrap_err(),
            KrisixError::InvalidInput
        );
        assert_eq!(
            reference.step_tick(&world.to_ref_world(), tick, 2),
            Err("InvalidInput")
        );
        assert_eq!(prod.canonical_digest(), before);
        assert_eq!(reference.min_next_tick, 0);
        if case < 2 {
            for id in ids {
                world.set_input(id, TargetKey::None, InputKey(case as u16), case as f32);
            }
        }
    }
    let start = u64::MAX - 3;
    run(&mut prod, &world, start, 2).unwrap();
    let state = reference
        .step_tick(&world.to_ref_world(), start, 2)
        .unwrap();
    assert_matches_reference(
        &prod,
        &ids,
        0,
        &state,
        "one global slot for two eligible owners",
    );
    assert_eq!(prod.live_leases(), 1);
    let key = prod.active_leases().next().unwrap().owner;
    assert_eq!(
        prod.active_leases().next().unwrap().expires_at,
        Tick(start + 2)
    );
    prod.push_feedback(ActionFeedback {
        key,
        status: TaskStatus::Success,
    })
    .unwrap();
    reference.pending_feedback.push(RefFeedback {
        agent: key.agent.0,
        activation: key.activation.0,
        channel: 0,
        execution: key.execution.0,
        status: 1,
    });
    run(&mut prod, &world, start + 1, 0).unwrap();
    let state = reference
        .step_tick(&world.to_ref_world(), start + 1, 0)
        .unwrap();
    assert_matches_reference(&prod, &ids, 0, &state, "saturating cooldown");
    assert_eq!(
        prod.agent_cooldown(key.agent, action.0),
        Some(Tick(u64::MAX))
    );
    assert_eq!(reference.agents[&key.agent.0].cooldowns[0], u64::MAX);
    assert_eq!(
        reference.step_tick(&world.to_ref_world(), start + 1, 0),
        Err("InvalidInput")
    );
    assert_eq!(
        run(&mut prod, &world, start + 1, 0).unwrap_err(),
        KrisixError::InvalidInput
    );
}

#[test]
fn reference_matches_cross_pool_release_and_always_before_event() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(1, 1);
    let s0 = b.add_scope("s0", None, UnhandledCompletionPolicy::Stay);
    let s1 = b.add_scope("s1", None, UnhandledCompletionPolicy::Stay);
    let s2 = b.add_scope("s2", None, UnhandledCompletionPolicy::Stay);
    b.add_transition(s0, s1, 0, 1, TransitionTrigger::Always, &[]);
    b.add_transition(s1, s2, 0, 1, TransitionTrigger::OnEvent(7), &[]);
    let p0 = b.add_quota_pool("p0", 1, krisix::brain::QuotaKeying::Global);
    let p1 = b.add_quota_pool("p1", 1, krisix::brain::QuotaKeying::Global);
    let a_p0_hi = b.add_action(
        "p0_hi",
        ActionDraft::new(ChannelId(0))
            .priority(20)
            .quota(p0, TickDelta(10)),
    );
    let a_p0_lo = b.add_action(
        "p0_lo",
        ActionDraft::new(ChannelId(0))
            .priority(10)
            .quota(p0, TickDelta(10)),
    );
    let a_p1_hi = b.add_action(
        "p1_hi",
        ActionDraft::new(ChannelId(0))
            .priority(20)
            .quota(p1, TickDelta(10)),
    );
    let a_fb = b.add_action("fb", ActionDraft::new(ChannelId(0)).priority(5));
    for a in [a_p0_hi, a_p0_lo, a_p1_hi, a_fb] {
        b.scope_action(s2, a);
    }
    let built = b.build().unwrap();
    let cfg = KernelConfig {
        max_external_proposals: 16,
        ..KernelConfig::for_brain(&built.brain, 4, 2)
    };
    let mut prod = Kernel::new_owned(&built.brain, cfg).unwrap();
    let mut reference = RefKernel::new(to_ref_brain(&built.brain), cfg.max_leases);
    let ids = [AgentId(1), AgentId(2), AgentId(3), AgentId(4)];
    for id in ids {
        prod.spawn_agent(id, PhaseSlot(0)).unwrap();
        reference.spawn(id.0, 0, 1);
        prod.push_event(krisix::scheduler::AgentEvent {
            agent: id,
            event_code: 7,
        })
        .unwrap();
        reference.pending_events.push((id.0, 7));
    }
    let world = MapWorld::default();
    let mut batch = prod.alloc_batch_output(false);
    // Tick 0: Always S0->S1 MUST preserve OnEvent(7) -> S2 in both Kernel and RefKernel.
    prod.tick_all(
        &world,
        Tick(0),
        0,
        SimdMode::Scalar4,
        ScoringMode::Pruned,
        &mut batch,
        &mut NoopTrace,
        None,
    )
    .unwrap();
    let st0 = reference.step_tick(&world.to_ref_world(), 0, 0).unwrap();
    assert_matches_reference(&prod, &ids, 0, &st0, "Always->OnEvent parity");
    for id in ids {
        assert_eq!(prod.agent_scope(id).unwrap().0, s2.0);
    }

    let push = |prod: &mut Kernel<'_, '_>,
                reference: &mut RefKernel,
                agent: AgentId,
                act: ActionId,
                util: f32| {
        let def = *prod.brain().action(act).unwrap();
        prod.push_external_proposal(krisix::quota::ActionProposal {
            agent,
            channel: def.channel,
            action: act,
            target: TargetKey::None,
            priority: def.priority,
            resources: def.resources,
            utility: UtilityValue::try_new(util).unwrap(),
            is_incumbent: false,
            quota_bindings: def.quota_bindings,
            quota_lease_ticks: def.quota_lease_ticks,
        })
        .unwrap();
        reference
            .push_external_proposal(krisix_oracle::m1_ref::RefExternalProposal {
                agent: agent.0,
                channel: def.channel.0,
                action: act.0,
                target: krisix_oracle::m1_ref::RefTarget::None,
                priority: def.priority,
                resources: def.resources.0,
                utility: util,
                quota_pools: [def.quota_bindings.first(), def.quota_bindings.second()]
                    .map(|p| p.map(|id| id.0)),
                quota_lease_ticks: def.quota_lease_ticks.0,
            })
            .unwrap();
    };

    // Tick 1: Agent 1 holds p0, Agent 2 holds p1.
    push(&mut prod, &mut reference, AgentId(1), a_p0_hi.0, 1.0);
    push(&mut prod, &mut reference, AgentId(2), a_p1_hi.0, 1.0);
    prod.tick_all(
        &world,
        Tick(1),
        0,
        SimdMode::Scalar4,
        ScoringMode::Pruned,
        &mut batch,
        &mut NoopTrace,
        None,
    )
    .unwrap();
    let st1 = reference.step_tick(&world.to_ref_world(), 1, 0).unwrap();
    assert_matches_reference(&prod, &ids, 0, &st1, "seed p0/p1 owners");

    // Tick 2: Agent 1 requests p1 + fallback (releasing p0); Agent 3 submits 1 high-prio p0;
    // Agent 4 submits 2 low-prio p0 requests. Both prod and RefKernel must grant p0 to Agent 3.
    push(&mut prod, &mut reference, AgentId(1), a_p1_hi.0, 1.0);
    push(&mut prod, &mut reference, AgentId(1), a_fb.0, 1.0);
    push(&mut prod, &mut reference, AgentId(3), a_p0_hi.0, 1.0);
    push(&mut prod, &mut reference, AgentId(4), a_p0_lo.0, 2.0);
    push(&mut prod, &mut reference, AgentId(4), a_p0_lo.0, 1.0);
    prod.tick_all(
        &world,
        Tick(2),
        0,
        SimdMode::Scalar4,
        ScoringMode::Pruned,
        &mut batch,
        &mut NoopTrace,
        None,
    )
    .unwrap();
    let st2 = reference.step_tick(&world.to_ref_world(), 2, 0).unwrap();
    assert_matches_reference(
        &prod,
        &ids,
        0,
        &st2,
        "cross-pool release single-request wins",
    );
    assert_eq!(
        prod.active_execution(AgentId(3), ChannelId(0))
            .unwrap()
            .action,
        a_p0_hi.0
    );
}

#[test]
fn targeted_actions_skip_none_even_when_quota_is_not_keyed_by_target() {
    use krisix::brain::QuotaKeying;

    let _guard = DeterministicFpGuard::enter();
    for keying in [QuotaKeying::Global, QuotaKeying::ByGroup] {
        let mut b = BrainBuilder::new(1, 1);
        let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
        let pool = b.add_quota_pool("tokens", 2, keying);
        let action = b.add_action(
            "attack",
            ActionDraft::new(ChannelId(0))
                .targeted(true)
                .quota(pool, TickDelta(2))
                .consideration(
                    InputSource::TargetPaired(InputKey(0)),
                    ResponseCurve::identity(),
                ),
        );
        b.scope_action(root, action);
        let built = b.build().unwrap();
        let cfg = KernelConfig::for_brain(&built.brain, 2, 2);
        let mut prod = Kernel::new_owned(&built.brain, cfg).unwrap();
        let mut reference = RefKernel::new(to_ref_brain(&built.brain), cfg.max_leases);
        let mut world = MapWorld::default();
        let ids = [AgentId(1), AgentId(2)];
        for id in ids {
            prod.spawn_agent(id, PhaseSlot(0)).unwrap();
            reference.spawn(id.0, 0, 1);
            // None would win on utility if it reached scoring.
            world.set_input(id, TargetKey::None, InputKey(0), 1.0);
        }
        let target = TargetKey::Entity(42);
        world.set_candidates(ids[0], action.0, &[TargetKey::None, target]);
        world.set_input(ids[0], target, InputKey(0), 0.5);
        world.set_candidates(ids[1], action.0, &[TargetKey::None]);

        let mut batch = prod.alloc_batch_output(false);
        prod.tick_all(
            &world,
            Tick(0),
            2,
            SimdMode::Scalar4,
            ScoringMode::Exhaustive,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
        let state = reference.step_tick(&world.to_ref_world(), 0, 2).unwrap();
        assert_matches_reference(&prod, &ids, 0, &state, &format!("{keying:?}"));
        let exec = prod.active_execution(ids[0], ChannelId(0)).unwrap();
        assert_eq!((exec.action, exec.target), (action.0, target));
        assert!(prod.active_execution(ids[1], ChannelId(0)).is_none());
        assert_eq!(prod.live_leases(), 1);
    }
}
