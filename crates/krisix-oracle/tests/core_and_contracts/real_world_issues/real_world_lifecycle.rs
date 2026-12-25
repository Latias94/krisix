#![forbid(unsafe_code)]

use super::*;

#[test]
fn feedback_key_equality_includes_agent_channel_activation_and_execution() {
    let live = FeedbackKey {
        agent: AgentId(7),
        activation: ActivationId(4),
        execution: ExecutionId(2),
        channel: ChannelId(1),
    };
    assert_ne!(
        live,
        FeedbackKey {
            agent: AgentId(8),
            ..live
        }
    );
    assert_ne!(
        live,
        FeedbackKey {
            channel: ChannelId(2),
            ..live
        }
    );
    assert_ne!(
        live,
        FeedbackKey {
            activation: ActivationId(5),
            ..live
        }
    );
    assert_ne!(
        live,
        FeedbackKey {
            execution: ExecutionId(3),
            ..live
        }
    );
}

#[test]
fn self_transition_clears_transient_preserves_persistent_and_rejects_late_feedback() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(1, 1);
    let tr_cursor = b.add_transient_slot("cursor", SlotValue::Int(0));
    let pe_visits = b.add_persistent_slot("visits", SlotValue::Int(0));
    let scope = b.add_scope("work", None, UnhandledCompletionPolicy::Stay);
    let act = b.add_action(
        "do_step",
        ActionDraft::new(ChannelId(0)).consideration(
            InputSource::Agent(InputKey(0)),
            ResponseCurve::Linear {
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        ),
    );
    b.scope_action(scope, act);
    // Event 1 mutates both transient and persistent slots on self-transition.
    b.add_transition(
        scope,
        scope,
        10,
        10,
        TransitionTrigger::OnEvent(1),
        &[
            SlotWrite {
                persistent: false,
                slot_index: tr_cursor.0,
                op: SlotWriteOp::Set(SlotValue::Int(77)),
            },
            SlotWrite {
                persistent: true,
                slot_index: pe_visits.0,
                op: SlotWriteOp::AddInt(1),
            },
        ],
    );
    // Event 2 self-transitions WITHOUT writing transient slot -> transient MUST reset to initial 0,
    // while persistent counter MUST survive and increment!
    b.add_transition(
        scope,
        scope,
        10,
        10,
        TransitionTrigger::OnEvent(2),
        &[SlotWrite {
            persistent: true,
            slot_index: pe_visits.0,
            op: SlotWriteOp::AddInt(1),
        }],
    );
    let built = b.build().unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(2, 2)).unwrap();
    let a = AgentId(1);
    k.spawn_agent(a, PhaseSlot(0)).unwrap();
    let mut w = MapWorld::default();
    w.set_input(a, TargetKey::None, InputKey(0), 0.9);
    let mut batch = BatchOutput::new_owned(8, 8, false);
    let mut trace = NoopTrace;

    // Tick 0: start action on activation 1.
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
    let old_key = k
        .active_execution(a, ChannelId(0))
        .unwrap()
        .feedback_key(a, ChannelId(0));

    // Tick 1: self-transition via Event 1 -> transient becomes 77, persistent becomes 1.
    k.push_event(AgentEvent {
        agent: a,
        event_code: 1,
    })
    .unwrap();
    k.tick_all(
        &w,
        Tick(1),
        2,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )
    .unwrap();
    assert_eq!(
        k.agent_transient_slot(a, tr_cursor.0),
        Some(SlotValue::Int(77))
    );
    assert_eq!(
        k.agent_persistent_slot(a, pe_visits.0),
        Some(SlotValue::Int(1))
    );

    // Late feedback from previous visit of the exact same scope and action MUST be rejected!
    assert_eq!(
        k.validate_feedback(ActionFeedback {
            key: old_key,
            status: TaskStatus::Success,
        }),
        Err(KrisixError::StaleFeedback)
    );

    // Tick 2: self-transition via Event 2 -> transient resets to 0, persistent increments to 2!
    k.push_event(AgentEvent {
        agent: a,
        event_code: 2,
    })
    .unwrap();
    k.tick_all(
        &w,
        Tick(2),
        2,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )
    .unwrap();
    assert_eq!(
        k.agent_transient_slot(a, tr_cursor.0),
        Some(SlotValue::Int(0))
    );
    assert_eq!(
        k.agent_persistent_slot(a, pe_visits.0),
        Some(SlotValue::Int(2))
    );
}

#[test]
fn unhandled_completion_policies_stay_fail_scope_and_atomic_fault() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(1, 1);
    let s_stay = b.add_scope("stay", None, UnhandledCompletionPolicy::Stay);
    let s_fail = b.add_scope("fail", Some(s_stay), UnhandledCompletionPolicy::FailScope);
    let s_fault = b.add_scope("fault", Some(s_stay), UnhandledCompletionPolicy::Fault);
    let act = b.add_action(
        "run",
        ActionDraft::new(ChannelId(0)).consideration(
            InputSource::Agent(InputKey(0)),
            ResponseCurve::Linear {
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        ),
    );
    b.scope_action(s_stay, act);
    b.scope_action(s_fail, act);
    b.scope_action(s_fault, act);
    b.add_transition(s_stay, s_fail, 1, 1, TransitionTrigger::OnEvent(1), &[]);
    b.add_transition(s_stay, s_fault, 1, 1, TransitionTrigger::OnEvent(2), &[]);
    // Only handle Failure on s_stay so Success triggers UnhandledCompletionPolicy.
    b.add_transition(
        s_stay,
        s_fail,
        1,
        1,
        TransitionTrigger::OnCompletion {
            channel: ChannelId(0),
            action: None,
            status: CompletionMatch::Failure,
        },
        &[],
    );
    let built = b.build().unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(3, 2)).unwrap();
    let a_stay = AgentId(1);
    let a_fail = AgentId(2);
    let a_fault = AgentId(3);
    for a in [a_stay, a_fail, a_fault] {
        k.spawn_agent(a, PhaseSlot(0)).unwrap();
    }
    let mut w = MapWorld::default();
    for a in [a_stay, a_fail, a_fault] {
        w.set_input(a, TargetKey::None, InputKey(0), 0.9);
    }
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;

    // Move a_fail -> s_fail, a_fault -> s_fault on tick 0.
    k.push_event(AgentEvent {
        agent: a_fail,
        event_code: 1,
    })
    .unwrap();
    k.push_event(AgentEvent {
        agent: a_fault,
        event_code: 2,
    })
    .unwrap();
    k.tick_all(
        &w,
        Tick(0),
        3,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )
    .unwrap();
    assert_eq!(k.agent_scope(a_stay).unwrap().0, s_stay.0);
    assert_eq!(k.agent_scope(a_fail).unwrap().0, s_fail.0);
    assert_eq!(k.agent_scope(a_fault).unwrap().0, s_fault.0);

    // Tick 1: unmatched Success on a_stay (Stay) and a_fail (FailScope -> s_stay).
    let k_stay = k
        .active_execution(a_stay, ChannelId(0))
        .unwrap()
        .feedback_key(a_stay, ChannelId(0));
    let k_fail = k
        .active_execution(a_fail, ChannelId(0))
        .unwrap()
        .feedback_key(a_fail, ChannelId(0));
    k.push_feedback(ActionFeedback {
        key: k_stay,
        status: TaskStatus::Success,
    })
    .unwrap();
    k.push_feedback(ActionFeedback {
        key: k_fail,
        status: TaskStatus::Success,
    })
    .unwrap();
    w.set_input(a_stay, TargetKey::None, InputKey(0), 0.0);
    w.set_input(a_fail, TargetKey::None, InputKey(0), 0.0);
    k.tick_all(
        &w,
        Tick(1),
        3,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )
    .unwrap();
    assert_eq!(k.agent_scope(a_stay).unwrap().0, s_stay.0);
    assert_eq!(k.agent_scope(a_fail).unwrap().0, s_stay.0);

    // Tick 2: unmatched Success on a_fault (Fault) -> returns UnhandledCompletion AND preserves state!
    let k_fault = k
        .active_execution(a_fault, ChannelId(0))
        .unwrap()
        .feedback_key(a_fault, ChannelId(0));
    k.push_feedback(ActionFeedback {
        key: k_fault,
        status: TaskStatus::Success,
    })
    .unwrap();
    let before = k.canonical_digest();
    assert_eq!(
        k.tick_all(
            &w,
            Tick(2),
            3,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None
        ),
        Err(KrisixError::UnhandledCompletion)
    );
    assert_eq!(k.canonical_digest(), before);
}

#[test]
fn p0_2_feedback_and_event_host_push_order_invariance() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(1, 1);
    let s0 = b.add_scope("s0", None, UnhandledCompletionPolicy::Stay);
    let s1 = b.add_scope("s1", Some(s0), UnhandledCompletionPolicy::Stay);
    let act = b.add_action(
        "work",
        ActionDraft::new(ChannelId(0)).consideration(
            InputSource::Agent(InputKey(0)),
            ResponseCurve::Linear {
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        ),
    );
    b.scope_action(s0, act);
    b.add_transition(
        s0,
        s1,
        5,
        5,
        TransitionTrigger::OnCompletion {
            channel: ChannelId(0),
            action: None,
            status: CompletionMatch::Success,
        },
        &[],
    );
    b.add_transition(s0, s1, 5, 5, TransitionTrigger::OnEvent(42), &[]);
    let built = b.build().unwrap();

    let run = |reverse_push: bool| -> ([u8; 32], u32) {
        let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 2)).unwrap();
        for id in [AgentId(1), AgentId(2), AgentId(3), AgentId(4)] {
            k.spawn_agent(id, PhaseSlot(0)).unwrap();
        }
        let mut w = MapWorld::default();
        for id in [AgentId(1), AgentId(2), AgentId(3), AgentId(4)] {
            w.set_input(id, TargetKey::None, InputKey(0), 0.9);
        }
        let mut batch = BatchOutput::new_owned(16, 16, false);
        let mut trace = NoopTrace;
        k.tick_all(
            &w,
            Tick(0),
            4,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();

        let k1 = k
            .active_execution(AgentId(1), ChannelId(0))
            .unwrap()
            .feedback_key(AgentId(1), ChannelId(0));
        let k2 = k
            .active_execution(AgentId(2), ChannelId(0))
            .unwrap()
            .feedback_key(AgentId(2), ChannelId(0));
        let fbs = if reverse_push {
            vec![
                ActionFeedback {
                    key: k2,
                    status: TaskStatus::Success,
                },
                ActionFeedback {
                    key: k1,
                    status: TaskStatus::Success,
                },
                ActionFeedback {
                    key: k1,
                    status: TaskStatus::Running,
                },
            ]
        } else {
            vec![
                ActionFeedback {
                    key: k1,
                    status: TaskStatus::Running,
                },
                ActionFeedback {
                    key: k1,
                    status: TaskStatus::Success,
                },
                ActionFeedback {
                    key: k2,
                    status: TaskStatus::Success,
                },
            ]
        };
        for fb in fbs {
            k.push_feedback(fb).unwrap();
        }
        let evs = if reverse_push {
            [
                AgentEvent {
                    agent: AgentId(4),
                    event_code: 42,
                },
                AgentEvent {
                    agent: AgentId(3),
                    event_code: 42,
                },
            ]
        } else {
            [
                AgentEvent {
                    agent: AgentId(3),
                    event_code: 42,
                },
                AgentEvent {
                    agent: AgentId(4),
                    event_code: 42,
                },
            ]
        };
        for ev in evs {
            k.push_event(ev).unwrap();
        }
        let rep = k
            .tick_all(
                &w,
                Tick(1),
                4,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        (k.canonical_digest(), rep.stale_feedback_count)
    };

    assert_eq!(run(false), run(true));
}

#[test]
fn audit_p0_2_post_freeze_pending_inputs_survive_publish() {
    // Reproduces Codex P0-2: feedback pushed after `plan_tick` and external proposals pushed
    // after `prepare_commit` must survive `publish_commit` for the next tick.
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act = b.add_action(
        "work",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
    );
    b.scope_action(root, act);
    let built = b.build().unwrap();

    let mut k =
        Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 2, 2)).unwrap();
    let a = AgentId(1);
    k.spawn_agent(a, PhaseSlot(0)).unwrap();
    let mut w = MapWorld::default();
    w.set_input(a, TargetKey::None, InputKey(0), 0.8);
    let mut batch = k.alloc_batch_output(false);
    let mut trace = NoopTrace;

    // Tick 0 establishes a live execution.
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
    let live = k.active_execution(a, ChannelId(0)).unwrap();

    // Tick 1: plan_tick freezes empty feedback queue, then async feedback arrives before publish.
    let plan = k.plan_tick(&w, Tick(1), 2, &mut trace, None).unwrap();
    k.push_feedback(ActionFeedback {
        key: live.feedback_key(a, ChannelId(0)),
        status: TaskStatus::Success,
    })
    .unwrap();
    k.run_batch(
        &plan,
        0..plan.work_count,
        &w,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    let prep = k
        .prepare_commit(&plan, core::slice::from_ref(&batch))
        .unwrap();
    // External proposal arrives after prepare_commit!
    k.push_external_proposal(krisix::quota::ActionProposal {
        agent: a,
        channel: ChannelId(0),
        action: act.0,
        target: TargetKey::None,
        priority: 5,
        resources: ResourceMask::NONE,
        utility: UtilityValue::ONE,
        is_incumbent: false,
        quota_pool: None,
        quota_lease_ticks: TickDelta(0),
    })
    .unwrap();
    let _ = k.publish_commit(prep, core::slice::from_ref(&batch), &mut trace, None);

    assert_eq!(
        k.pending_feedback_len(),
        1,
        "post-freeze feedback preserved"
    );
    assert_eq!(
        k.pending_external_proposals_len(),
        1,
        "post-prepare external proposal preserved"
    );

    // Tick 2 consumes both cleanly!
    w.set_input(a, TargetKey::None, InputKey(0), 0.0);
    let rep2 = k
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
    assert_eq!(rep2.mandatory_count, 1);
    assert_eq!(k.pending_feedback_len(), 0);
    assert_eq!(k.pending_external_proposals_len(), 0);
    assert!(k.active_execution(a, ChannelId(0)).is_some());
}
