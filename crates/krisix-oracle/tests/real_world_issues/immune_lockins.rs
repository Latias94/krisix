use krisix::{
    brain::{
        CompletionMatch, InputSource, ResponseCurve, SlotValue, SlotWrite, SlotWriteOp,
        TransitionTrigger,
    },
    error::KrisixError,
    iaus::ScoringMode,
    identity::*,
    intent::{ActionFeedback, FeedbackKey, ResourceMask, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    quota::LeaseKey,
    scheduler::AgentEvent,
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
    world::NoopTrace,
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use krisix_oracle::adapter::MapWorld;
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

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
fn atomic_resource_mask_and_quota_denial_reverts_provisional_local_preemption() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(2, 1);
    let pool = b.add_quota_pool("exclusive_weapon", 1, false);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);

    // Ch0: left hand only (priority 10).
    let left_only = b.add_action(
        "left_hand",
        ActionDraft::new(ChannelId(0))
            .priority(10)
            .resources(ResourceMask(0b01))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    // Ch1: two-handed equal-priority action (needs BOTH 0b11) -> blocked atomically when left occupied!
    let two_hand_eq = b.add_action(
        "two_hand_eq",
        ActionDraft::new(ChannelId(1))
            .priority(10)
            .resources(ResourceMask(0b11))
            .consideration(
                InputSource::Agent(InputKey(1)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    // Ch1: higher-priority two-handed action requiring exclusive quota -> if Stage 4 denies quota,
    // provisional Stage 3 preemption of `left_hand` MUST be rolled back!
    let two_hand_quota = b.add_action(
        "two_hand_quota",
        ActionDraft::new(ChannelId(1))
            .priority(20)
            .resources(ResourceMask(0b11))
            .quota(pool, TickDelta(5))
            .weight(UtilityValue::try_new(2.0).unwrap())
            .consideration(
                InputSource::Agent(InputKey(2)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, left_only);
    b.scope_action(root, two_hand_eq);
    b.scope_action(root, two_hand_quota);
    let built = b.build().unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(2, 2)).unwrap();
    let holder = AgentId(1);
    let contender = AgentId(2);
    k.spawn_agent(holder, PhaseSlot(0)).unwrap();
    k.spawn_agent(contender, PhaseSlot(0)).unwrap();

    let mut w = MapWorld::default();
    // Tick 0: holder claims the exclusive quota; contender runs `left_hand` (0b01) and tries `two_hand_eq` (0b11).
    w.set_input(holder, TargetKey::None, InputKey(0), 0.0);
    w.set_input(holder, TargetKey::None, InputKey(1), 0.0);
    w.set_input(holder, TargetKey::None, InputKey(2), 0.9);
    w.set_input(contender, TargetKey::None, InputKey(0), 0.9);
    w.set_input(contender, TargetKey::None, InputKey(1), 0.8);
    w.set_input(contender, TargetKey::None, InputKey(2), 0.0);

    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;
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
    assert_eq!(
        k.active_execution(holder, ChannelId(1)).unwrap().action,
        two_hand_quota.0
    );
    // Atomic ResourceMask: contender got `left_hand` on ch0, and `two_hand_eq` acquired NEITHER hand!
    let contender_left_exec = k.active_execution(contender, ChannelId(0)).unwrap();
    assert_eq!(contender_left_exec.action, left_only.0);
    assert!(k.active_execution(contender, ChannelId(1)).is_none());

    // Tick 1: contender proposes higher-priority `two_hand_quota` (priority 20 > 10), which wins Stage 3
    // locally (provisionally marking ch0 for preemption) and then LOSES Stage 4 quota to `holder`!
    // Contender's `left_hand` MUST survive intact with the exact same ExecutionId!
    w.set_input(contender, TargetKey::None, InputKey(2), 0.95);
    let r1 = k
        .tick_all(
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
    assert_eq!(r1.quotas_denied, 1);
    assert_eq!(
        k.active_execution(contender, ChannelId(0))
            .unwrap()
            .execution_id,
        contender_left_exec.execution_id,
        "denied Stage 4 quota must revert provisional Stage 3 preemption"
    );
    assert!(k.active_execution(contender, ChannelId(1)).is_none());
    assert_eq!(k.agent_waiting_age(contender, pool.0), Some(1));
}

#[test]
fn idempotent_lease_renewal_survives_original_expiry_without_consuming_extra_token() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(1, 1);
    let pool = b.add_quota_pool("single_token", 1, false);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let hold = b.add_action(
        "hold_token",
        ActionDraft::new(ChannelId(0))
            .quota(pool, TickDelta(3))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, hold);
    let built = b.build().unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(2, 2)).unwrap();
    let a = AgentId(1);
    k.spawn_agent(a, PhaseSlot(0)).unwrap();
    let mut w = MapWorld::default();
    w.set_input(a, TargetKey::None, InputKey(0), 0.9);
    let mut batch = BatchOutput::new_owned(8, 8, false);
    let mut trace = NoopTrace;

    // Tick 0: acquires lease expiring at tick 3.
    let r0 = k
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
    assert_eq!(r0.quotas_granted, 1);
    let orig_exec = k.active_execution(a, ChannelId(0)).unwrap();

    // Ticks 1..=6: idempotently renews every tick (expires_at advances past original Tick(3)!),
    // keeping the EXACT same ExecutionId and consuming only 1 total lease token!
    for t in 1..=6u64 {
        let rep = k
            .tick_all(
                &w,
                Tick(t),
                1,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        assert_eq!(rep.quotas_renewed, 1);
        assert_eq!(rep.quotas_granted, 0);
        assert_eq!(
            k.active_lease_count(LeaseKey {
                pool: pool.0,
                slot: None,
            }),
            1
        );
        let cur = k.active_execution(a, ChannelId(0)).unwrap();
        assert_eq!(cur.execution_id, orig_exec.execution_id);
        assert_eq!(cur.lease_id, orig_exec.lease_id);
    }
}

#[test]
fn p0_1_provisional_quota_denial_never_allows_overlapping_resource_masks() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(3, 1);
    let pool = b.add_quota_pool("busy_pool", 1, false);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let a0 = b.add_action(
        "e0",
        ActionDraft::new(ChannelId(0))
            .priority(1)
            .resources(ResourceMask(0b01))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let a1 = b.add_action(
        "p1_quota",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .resources(ResourceMask(0b10))
            .quota(pool, TickDelta(5))
            .weight(UtilityValue::try_new(2.0).unwrap())
            .consideration(
                InputSource::Agent(InputKey(1)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let a2 = b.add_action(
        "p2_overlap",
        ActionDraft::new(ChannelId(1))
            .priority(1)
            .resources(ResourceMask(0b01))
            .consideration(
                InputSource::Agent(InputKey(2)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, a0);
    b.scope_action(root, a1);
    b.scope_action(root, a2);
    let built = b.build().unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(2, 2)).unwrap();
    let holder = AgentId(1);
    let victim = AgentId(2);
    k.spawn_agent(holder, PhaseSlot(0)).unwrap();
    k.spawn_agent(victim, PhaseSlot(0)).unwrap();

    let mut w = MapWorld::default();
    w.set_input(holder, TargetKey::None, InputKey(0), 0.0);
    w.set_input(holder, TargetKey::None, InputKey(1), 0.9);
    w.set_input(holder, TargetKey::None, InputKey(2), 0.0);
    w.set_input(victim, TargetKey::None, InputKey(0), 0.9);
    w.set_input(victim, TargetKey::None, InputKey(1), 0.0);
    w.set_input(victim, TargetKey::None, InputKey(2), 0.0);
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;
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
    assert_eq!(
        k.active_execution(victim, ChannelId(0)).unwrap().action,
        a0.0
    );

    w.set_input(victim, TargetKey::None, InputKey(1), 0.95);
    w.set_input(victim, TargetKey::None, InputKey(2), 0.95);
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
    let ch0 = k.active_execution(victim, ChannelId(0));
    let ch1 = k.active_execution(victim, ChannelId(1));
    assert_eq!(ch0.unwrap().action, a0.0);
    assert!(
        ch1.is_none(),
        "overlapping ResourceMask 0b01 must NOT commit on ch1 when ch0's E0 survives quota denial"
    );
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
fn p0_3_p0_5_p1_6_to_p1_12_p2_16_audit_lockins() {
    use krisix::pipeline::StageDigestBuffer;
    use krisix::quota::ActionProposal;
    use krisix::snapshot::{SnapshotContract, StageDigestEntry, StageId};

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
                    persistent: true,
                    slot_index: pe0.0,
                    op: SlotWriteOp::Set(SlotValue::Int(1)),
                },
                SlotWrite {
                    persistent: false,
                    slot_index: tr0.0,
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
                persistent: true,
                slot_index: pe0.0,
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
        let pool = b.add_quota_pool("solo", 1, false);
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

        // P0-3 & P0-5: Bad external proposal fails prepare_commit cleanly without poisoning retry.
        let bad_ext = ActionProposal {
            agent: a,
            channel: ChannelId(0),
            action: act_b.0,
            target: TargetKey::None,
            priority: 10,
            resources: ResourceMask(0),
            utility: UtilityValue::ONE,
            is_incumbent: false,
            quota_pool: Some(PoolId(99)),
            quota_lease_ticks: TickDelta(2),
        };
        let plan2 = k.plan_tick(&w, Tick(2), 1, &mut trace, None).unwrap();
        k.run_batch(
            &plan2,
            0..plan2.work_count,
            &w,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
        k.push_external_proposal(bad_ext).unwrap();
        assert_eq!(
            k.prepare_commit(&plan2, core::slice::from_ref(&batch))
                .unwrap_err(),
            KrisixError::InvalidInput
        );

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
            quota_pool: Some(pool.0),
            quota_lease_ticks: TickDelta(2),
        };
        k_self.push_external_proposal(valid_ext).unwrap();
        let mut snap = k_self.alloc_snapshot().unwrap();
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
    let pool = b.add_quota_pool("p", 1, false);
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
                tick: Tick(0),
                agent: AgentId(0),
                stage_id: StageId::FreezeValidate,
            },
            0u32,
        );
        req.trace_scratch
    ];

    let buffers = KernelBuffers {
        agents: &mut agents,
        id_map: &mut id_map,
        sleep_bits: &mut sleep_bits,
        channels: &mut channels,
        transient_slots: &mut transient,
        persistent_slots: &mut persistent,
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
