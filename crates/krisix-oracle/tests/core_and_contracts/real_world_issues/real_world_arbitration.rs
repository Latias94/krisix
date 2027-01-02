#![forbid(unsafe_code)]

use super::*;

#[test]
fn atomic_resource_mask_and_quota_denial_reverts_provisional_local_preemption() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(2, 1);
    let pool = b.add_quota_pool("exclusive_weapon", 1, krisix::brain::QuotaKeying::Global);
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
    let pool = b.add_quota_pool("single_token", 1, krisix::brain::QuotaKeying::Global);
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
                group: None,
                target: TargetKey::None,
            }),
            1
        );
        let cur = k.active_execution(a, ChannelId(0)).unwrap();
        assert_eq!(cur.execution_id, orig_exec.execution_id);
        assert_eq!(cur.lease_ids, orig_exec.lease_ids);
    }
}

#[test]
fn p0_1_provisional_quota_denial_never_allows_overlapping_resource_masks() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(3, 1);
    let pool = b.add_quota_pool("busy_pool", 1, krisix::brain::QuotaKeying::Global);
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
fn audit_p0_1_cross_channel_preemption_does_not_cancel_new_execution() {
    // Reproduces Codex P0-1: ch0 holds mask 0b01 (prio 1). Next tick ch1 proposes mask 0b01
    // (prio 3, preempting old ch0) AND ch0 simultaneously proposes mask 0b10 (prio 2, replacing
    // old ch0). Two-phase per-agent publish must exit old ch0 ONCE and keep BOTH new executions.
    let mut b = BrainBuilder::new(2, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let a_ch0_old = b.add_action(
        "ch0_old",
        ActionDraft::new(ChannelId(0))
            .priority(1)
            .resources(ResourceMask(0b01))
            .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
    );
    let a_ch0_new = b.add_action(
        "ch0_new",
        ActionDraft::new(ChannelId(0))
            .priority(2)
            .resources(ResourceMask(0b10))
            .consideration(InputSource::Agent(InputKey(1)), ResponseCurve::identity()),
    );
    let a_ch1_preempt = b.add_action(
        "ch1_preempt",
        ActionDraft::new(ChannelId(1))
            .priority(3)
            .resources(ResourceMask(0b01))
            .consideration(InputSource::Agent(InputKey(2)), ResponseCurve::identity()),
    );
    b.scope_action(root, a_ch0_old);
    b.scope_action(root, a_ch0_new);
    b.scope_action(root, a_ch1_preempt);
    let built = b.build().unwrap();

    let mut k =
        Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 2, 4)).unwrap();
    let a = AgentId(1);
    k.spawn_agent(a, PhaseSlot(0)).unwrap();
    let mut batch = k.alloc_batch_output(false);
    let mut trace = NoopTrace;

    // Tick 0: ch0 enters a_ch0_old (mask 0b01, prio 1).
    let mut w = MapWorld::default();
    w.set_input(a, TargetKey::None, InputKey(0), 0.9);
    w.set_input(a, TargetKey::None, InputKey(1), 0.0);
    w.set_input(a, TargetKey::None, InputKey(2), 0.0);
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
        k.active_execution(a, ChannelId(0)).unwrap().action,
        a_ch0_old.0
    );
    assert!(k.active_execution(a, ChannelId(1)).is_none());

    // Tick 1: ch1 proposes mask 0b01 (prio 3) + ch0 proposes mask 0b10 (prio 2).
    w.set_input(a, TargetKey::None, InputKey(0), 0.0);
    w.set_input(a, TargetKey::None, InputKey(1), 0.9);
    w.set_input(a, TargetKey::None, InputKey(2), 0.9);
    let rep = k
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

    // BOTH new executions MUST survive with disjoint masks (0b10 and 0b01), and old ch0 exited ONCE!
    assert_eq!(
        k.active_execution(a, ChannelId(0)).map(|e| e.action),
        Some(a_ch0_new.0),
        "cross-channel preemption must NOT cancel newly installed ch0 execution"
    );
    assert_eq!(
        k.active_execution(a, ChannelId(1)).map(|e| e.action),
        Some(a_ch1_preempt.0)
    );
    let exits = k
        .committed_events()
        .iter()
        .filter(|e| matches!(e, krisix::intent::IntentEvent::Exit(..)))
        .count();
    let enters = k
        .committed_events()
        .iter()
        .filter(|e| matches!(e, krisix::intent::IntentEvent::Enter(..)))
        .count();
    assert_eq!(exits, 1, "old ch0 must exit exactly once");
    assert_eq!(enters, 2, "both new executions must emit Enter");
    assert_eq!(rep.event_count, 3);
}

#[test]
fn audit_p1_2_stage4_multi_lease_self_preemption_reuses_low_freed_slots() {
    // Reproduces Gemini P0-1 / Codex P1-2: max_leases = 3; Agent 2 holds slots 0 & 1 on ch0 & ch1;
    // Agent 1 takes free slot 2 (advancing free_scan_cursor to end == 3); Agent 2 self-preempts
    // BOTH ch0 and ch1 with a single 2-handed quota action (freeing 2 slots, taking 1); Agent 3
    // MUST acquire the remaining freed slot instead of hitting spurious CapacityExceeded!
    let mut b = BrainBuilder::new(2, 1);
    let pool = b.add_quota_pool("tokens", 3, krisix::brain::QuotaKeying::Global);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let a_ch0 = b.add_action(
        "ch0_lease",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .resources(ResourceMask(0b01))
            .quota(pool, TickDelta(10))
            .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
    );
    let a_ch1 = b.add_action(
        "ch1_lease",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .resources(ResourceMask(0b10))
            .quota(pool, TickDelta(10))
            .consideration(InputSource::Agent(InputKey(1)), ResponseCurve::identity()),
    );
    let a_twohand = b.add_action(
        "twohand_lease",
        ActionDraft::new(ChannelId(0))
            .priority(10)
            .resources(ResourceMask(0b11))
            .quota(pool, TickDelta(10))
            .consideration(InputSource::Agent(InputKey(2)), ResponseCurve::identity()),
    );
    b.scope_action(root, a_ch0);
    b.scope_action(root, a_ch1);
    b.scope_action(root, a_twohand);
    let built = b.build().unwrap();

    let mut k =
        Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 4, 3)).unwrap();
    let (a1, a2, a3) = (AgentId(1), AgentId(2), AgentId(3));
    k.spawn_agent(a1, PhaseSlot(0)).unwrap();
    k.spawn_agent(a2, PhaseSlot(0)).unwrap();
    k.spawn_agent(a3, PhaseSlot(0)).unwrap();
    let mut batch = k.alloc_batch_output(false);
    let mut trace = NoopTrace;

    // Tick 0: Agent 2 grabs slots 0 and 1 (ch0 + ch1). Slot 2 remains free.
    let mut w = MapWorld::default();
    for agent in [a1, a2, a3] {
        for key in [InputKey(0), InputKey(1), InputKey(2)] {
            w.set_input(agent, TargetKey::None, key, 0.0);
        }
    }
    w.set_input(a2, TargetKey::None, InputKey(0), 0.9);
    w.set_input(a2, TargetKey::None, InputKey(1), 0.9);
    let r0 = k
        .tick_all(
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
    assert_eq!(r0.quotas_granted, 2);

    // Tick 1:
    // - Agent 1 (prio 10, util 0.95) grabs free slot 2 -> free_scan_cursor reaches 3.
    // - Agent 2 (prio 10, util 0.90) self-preempts BOTH slots 0 and 1 -> frees 2, takes 1.
    // - Agent 3 (prio 5, util 0.80) has self_freed_len == 0 and MUST get the remaining free slot!
    w.set_input(a1, TargetKey::None, InputKey(2), 0.95);
    w.set_input(a2, TargetKey::None, InputKey(0), 0.0);
    w.set_input(a2, TargetKey::None, InputKey(1), 0.0);
    w.set_input(a2, TargetKey::None, InputKey(2), 0.90);
    w.set_input(a3, TargetKey::None, InputKey(0), 0.80);
    let r1 = k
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
        .expect("Stage 4 must reuse low freed lease slot without spurious CapacityExceeded");
    assert_eq!(r1.quotas_granted, 3);
    assert_eq!(k.live_leases(), 3);
    assert!(k.active_execution(a1, ChannelId(0)).is_some());
    assert!(k.active_execution(a2, ChannelId(0)).is_some());
    assert!(k.active_execution(a3, ChannelId(0)).is_some());
}
