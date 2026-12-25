#![forbid(unsafe_code)]

use super::*;

#[test]
fn d3_rollback_chaos_16_slot_ring_nested_1_to_8_frame_rewinds() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_m1_brain();
    let n = 32usize;
    let total_ticks = 400usize;
    let ring_size = 16usize;

    // Pre-generate authoritative timeline of worlds and host events.
    let mut rng = SplitMix64::new(0xD3_4011_BAC4);
    let slots = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
    ];
    let worlds: Vec<MapWorld> = (0..total_ticks)
        .map(|_| {
            let mut w = MapWorld::default();
            for i in 0..n {
                let id = AgentId(i as u64 + 1);
                w.set_input(id, TargetKey::None, InputKey(0), rng.next_score());
                w.set_candidates(id, ActionId(1), &slots);
                w.set_candidates(id, ActionId(2), &slots);
                for &sl in &slots {
                    w.set_input(id, sl, InputKey(1), rng.next_score());
                    w.set_input(id, sl, InputKey(2), rng.next_score());
                }
            }
            w
        })
        .collect();
    let event_schedule: Vec<Option<AgentEvent>> = (0..total_ticks)
        .map(|t| {
            if t % 7 == 0 {
                Some(AgentEvent {
                    agent: AgentId((t % n) as u64 + 1),
                    event_code: 99,
                })
            } else {
                None
            }
        })
        .collect();

    // 1. Clean uninterrupted forward run recording canonical digest after each tick.
    let mut clean = Kernel::new_owned(&built.brain, KernelConfig::uniform(n, 64)).unwrap();
    for i in 0..n {
        clean
            .spawn_agent(AgentId(i as u64 + 1), PhaseSlot(i as u32))
            .unwrap();
    }
    let mut batch = BatchOutput::new_owned(n * 2, n * 2, false);
    let mut trace = NoopTrace;
    let mut clean_digests = Vec::with_capacity(total_ticks);
    for t in 0..total_ticks {
        if let Some(ev) = event_schedule[t] {
            clean.push_event(ev).unwrap();
        }
        let _ = clean
            .tick_all(
                &worlds[t],
                Tick(t as u64),
                n as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        clean_digests.push(clean.canonical_digest());
    }

    // 2. Chaos run with a 16-slot caller-owned SnapshotRing, nested 1..=8 frame rewinds,
    //    mispredicted branch inputs before rewind, and failed restore injection!
    let mut chaos = Kernel::new_owned(&built.brain, KernelConfig::uniform(n, 64)).unwrap();
    for i in 0..n {
        chaos
            .spawn_agent(AgentId(i as u64 + 1), PhaseSlot(i as u32))
            .unwrap();
    }
    let mut ring: Vec<KrisixSnapshot<'static>> = (0..ring_size)
        .map(|_| chaos.alloc_snapshot().unwrap())
        .collect();
    let mut bad_slot = chaos.alloc_snapshot().unwrap();
    let mut chaos_rng = SplitMix64::new(0xC4A0_5999);

    for t in 0..total_ticks {
        // Capture pre-tick state into ring slot `t % 16` (recycling previous contents).
        chaos.recycle(&mut ring[t % ring_size]);
        chaos.capture(&mut ring[t % ring_size]).unwrap();

        // Periodically inject a speculative mispredicted suffix + rewind 1..=8 frames!
        if t >= 10 && t % 17 == 0 {
            let depth = (chaos_rng.next_usize(8) + 1).min(t);
            let rewind_to = t - depth;

            // First verify an invalid/recycled restore leaves state completely intact!
            let pre_corrupt_digest = chaos.canonical_digest();
            chaos.recycle(&mut bad_slot);
            assert_eq!(chaos.restore(&bad_slot), Err(KrisixError::RestoreFailed));
            assert_eq!(chaos.canonical_digest(), pre_corrupt_digest);

            // Rewind to `rewind_to` and first run a deliberately diverged mispredicted branch!
            chaos.restore(&ring[rewind_to % ring_size]).unwrap();
            for step in rewind_to..t {
                // Deliberately invert event schedule on abandoned branch.
                chaos
                    .push_invalidation(AgentInvalidation {
                        agent: AgentId(1),
                        channel: None,
                    })
                    .unwrap();
                chaos
                    .tick_all(
                        &worlds[total_ticks - 1 - step],
                        Tick(step as u64),
                        n as u32,
                        SimdMode::Auto,
                        ScoringMode::Pruned,
                        &mut batch,
                        &mut trace,
                        None,
                    )
                    .unwrap();
            }

            // Now rewind AGAIN to `rewind_to` and replay the true timeline up to `t`.
            chaos.restore(&ring[rewind_to % ring_size]).unwrap();
            for step in rewind_to..t {
                chaos.recycle(&mut ring[step % ring_size]);
                chaos.capture(&mut ring[step % ring_size]).unwrap();
                if let Some(ev) = event_schedule[step] {
                    chaos.push_event(ev).unwrap();
                }
                let _ = chaos
                    .tick_all(
                        &worlds[step],
                        Tick(step as u64),
                        n as u32,
                        SimdMode::Auto,
                        ScoringMode::Pruned,
                        &mut batch,
                        &mut trace,
                        None,
                    )
                    .unwrap();
                assert_eq!(
                    chaos.canonical_digest(),
                    clean_digests[step],
                    "replay divergence at step {step} after rewind from {t} to {rewind_to}"
                );
            }
            // Refresh slot for tick `t`.
            chaos.recycle(&mut ring[t % ring_size]);
            chaos.capture(&mut ring[t % ring_size]).unwrap();
        }

        if let Some(ev) = event_schedule[t] {
            chaos.push_event(ev).unwrap();
        }
        let _ = chaos
            .tick_all(
                &worlds[t],
                Tick(t as u64),
                n as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        assert_eq!(
            chaos.canonical_digest(),
            clean_digests[t],
            "canonical digest diverged at tick {t}"
        );
    }
}

#[test]
fn d9_aba_reuse_swap_remove_and_host_branch_epoch_rebind() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(2, 3);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act0 = b.add_action(
        "long_task",
        ActionDraft::new(ChannelId(0))
            .min_commit(TickDelta(20))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let act1 = b.add_action(
        "side_task",
        ActionDraft::new(ChannelId(1))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(1)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, act0);
    b.scope_action(root, act1);
    let built = b.build().unwrap();

    // Part A: ABA despawn+respawn & swap_remove cadence preservation.
    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 4)).unwrap();
    k.spawn_agent(AgentId(100), PhaseSlot(0)).unwrap();
    k.spawn_agent(AgentId(200), PhaseSlot(2)).unwrap();
    let mut w = MapWorld::default();
    for a in [AgentId(100), AgentId(200)] {
        w.set_input(a, TargetKey::None, InputKey(0), 0.9);
        w.set_input(a, TargetKey::None, InputKey(1), 0.0);
    }
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;
    // Tick 0: Agent 100 (phase 0) runs; Agent 200 (phase 2) waits.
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
    let old_key = k
        .active_execution(AgentId(100), ChannelId(0))
        .unwrap()
        .feedback_key(AgentId(100), ChannelId(0));

    // Despawn Agent 100 -> Agent 200 is swap_removed into dense index 0, keeping PhaseSlot(2)!
    k.despawn_agent(AgentId(100)).unwrap();
    assert_eq!(k.agent_phase_slot(AgentId(200)), Some(PhaseSlot(2)));

    // Respawn Agent 100 (ABA ID reuse!) -> must get a fresh ActivationId / ExecutionId.
    k.spawn_agent(AgentId(100), PhaseSlot(0)).unwrap();
    assert_eq!(
        k.validate_feedback(ActionFeedback {
            key: old_key,
            status: TaskStatus::Success
        }),
        Err(KrisixError::StaleFeedback)
    );

    // Tick 1: neither phase 0 nor phase 2 matches `1 % 3 == 1` -> Agent 200 stays idle!
    k.tick_all(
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
    assert!(k.active_execution(AgentId(200), ChannelId(0)).is_none());
    // Tick 2: `2 % 3 == 2` -> Agent 200 runs on its exact preserved PhaseSlot(2)!
    k.tick_all(
        &w,
        Tick(2),
        4,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )
    .unwrap();
    assert!(k.active_execution(AgentId(200), ChannelId(0)).is_some());

    // Part B: ADR-0006 rewind 15 -> 10 with HostBranchEpoch reconciliation and EffectId ledger.
    let mut k2 = Kernel::new_owned(&built.brain, KernelConfig::uniform(2, 2)).unwrap();
    k2.spawn_agent_with_cadence(AgentId(7), PhaseSlot(0), 1)
        .unwrap();
    let mut snap10 = k2.alloc_snapshot().unwrap();
    let mut host_epoch: u64 = 1;
    // Host callback registry: `(FeedbackKey, origin_tick) -> HostBranchEpoch`.
    let mut host_bindings: BTreeMap<FeedbackKey, (u64, u64)> = BTreeMap::new();
    let mut delivered_edges: BTreeSet<EffectId> = BTreeSet::new();
    let mut world2 = MapWorld::default();

    let mut run_host_tick = |kernel: &mut Kernel<'_, '_>,
                             tick: u64,
                             w: &MapWorld,
                             epoch: u64,
                             bindings: &mut BTreeMap<FeedbackKey, (u64, u64)>,
                             ledger: &mut BTreeSet<EffectId>|
     -> Vec<EffectId> {
        kernel
            .tick_all(
                w,
                Tick(tick),
                2,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        let mut newly_delivered = Vec::new();
        for ev in kernel.committed_events() {
            if let IntentEvent::Enter(slot, delivery) = *ev {
                bindings.insert(slot.key, (tick, epoch));
                if let EffectDelivery::DeduplicatedEdge { effect_id } = delivery
                    && ledger.insert(effect_id)
                {
                    newly_delivered.push(effect_id);
                }
            }
        }
        newly_delivered
    };

    // Tick 8: start surviving task on ch0 (`act0`).
    world2.set_input(AgentId(7), TargetKey::None, InputKey(0), 0.8);
    world2.set_input(AgentId(7), TargetKey::None, InputKey(1), 0.0);
    let edge8 = run_host_tick(
        &mut k2,
        8,
        &world2,
        host_epoch,
        &mut host_bindings,
        &mut delivered_edges,
    );
    assert_eq!(edge8.len(), 1);
    let key_tick8 = k2
        .active_execution(AgentId(7), ChannelId(0))
        .unwrap()
        .feedback_key(AgentId(7), ChannelId(0));

    // Tick 9 & capture before tick 10.
    run_host_tick(
        &mut k2,
        9,
        &world2,
        host_epoch,
        &mut host_bindings,
        &mut delivered_edges,
    );
    k2.capture(&mut snap10).unwrap();

    // Tick 10..=15: on tick 12, start `act1` on ch1 (will be abandoned on rewind!).
    for t in 10..=15u64 {
        if t == 12 {
            world2.set_input(AgentId(7), TargetKey::None, InputKey(1), 0.7);
        }
        run_host_tick(
            &mut k2,
            t,
            &world2,
            host_epoch,
            &mut host_bindings,
            &mut delivered_edges,
        );
    }
    let abandoned_key_tick12 = k2
        .active_execution(AgentId(7), ChannelId(1))
        .unwrap()
        .feedback_key(AgentId(7), ChannelId(1));
    let abandoned_binding_epoch = host_bindings[&abandoned_key_tick12].1;
    assert_eq!(abandoned_binding_epoch, 1);

    // Rewind to tick 10: advance host epoch -> rebind surviving work (origin < 10), retire >= 10!
    k2.restore(&snap10).unwrap();
    host_epoch += 1;
    host_bindings.retain(|key, (origin, ep)| {
        if *origin < 10
            && k2
                .validate_feedback(ActionFeedback {
                    key: *key,
                    status: TaskStatus::Running,
                })
                .is_ok()
        {
            *ep = host_epoch; // Rebind surviving tick-8 work!
            true
        } else {
            false // Retire abandoned tick-12 registration!
        }
    });
    assert_eq!(host_bindings.get(&key_tick8), Some(&(8, 2)));
    assert!(!host_bindings.contains_key(&abandoned_key_tick12));

    // Replay tick 10, 11, 12 with the same input:
    // - Tick 11: surviving tick-8 callback arrives through its rebound epoch and succeeds!
    k2.push_feedback(ActionFeedback {
        key: key_tick8,
        status: TaskStatus::Success,
    })
    .unwrap();
    world2.set_input(AgentId(7), TargetKey::None, InputKey(0), 0.0);
    world2.set_input(AgentId(7), TargetKey::None, InputKey(1), 0.0);
    run_host_tick(
        &mut k2,
        10,
        &world2,
        host_epoch,
        &mut host_bindings,
        &mut delivered_edges,
    );
    assert!(k2.active_execution(AgentId(7), ChannelId(0)).is_none());

    // - Tick 12: replay starts `act1` with the SAME numeric ExecutionId as abandoned branch,
    //   gets fresh epoch=2 registration, and `DeduplicatedEdge` ledger deduplicates identical edge!
    world2.set_input(AgentId(7), TargetKey::None, InputKey(1), 0.7);
    let newly_at_12 = run_host_tick(
        &mut k2,
        12,
        &world2,
        host_epoch,
        &mut host_bindings,
        &mut delivered_edges,
    );
    assert!(
        newly_at_12.is_empty(),
        "identical replayed edge must be deduplicated by EffectId ledger"
    );
    let replayed_key_tick12 = k2
        .active_execution(AgentId(7), ChannelId(1))
        .unwrap()
        .feedback_key(AgentId(7), ChannelId(1));
    assert_eq!(
        replayed_key_tick12.execution,
        abandoned_key_tick12.execution
    );
    // Old abandoned callback carrying epoch 1 is rejected by host branch check despite identical key!
    assert_ne!(
        host_bindings[&replayed_key_tick12].1,
        abandoned_binding_epoch
    );
}

#[test]
fn d10_trace_off_on_and_exhaustive_pruned_invariance() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_m1_brain();
    let n = 48usize;
    let mut rng = SplitMix64::new(0xD10_7ACE);
    let slots = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
    ];
    let mut world = MapWorld::default();
    for i in 0..n {
        let id = AgentId(i as u64 + 1);
        world.set_input(id, TargetKey::None, InputKey(0), rng.next_score());
        world.set_candidates(id, ActionId(1), &slots);
        world.set_candidates(id, ActionId(2), &slots);
        for &sl in &slots {
            // Mix exact ties and 1-ULP gaps to stress pruning bounds.
            let base = if i % 3 == 0 { 0.5 } else { rng.next_score() };
            let tweaked = if sl == TargetKey::Slot(SlotId(2)) && i % 3 == 0 {
                base.next_up()
            } else {
                base
            };
            world.set_input(id, sl, InputKey(1), tweaked);
            world.set_input(id, sl, InputKey(2), base);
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

    let run =
        |scoring: ScoringMode, trace_on: bool| -> ([u8; 32], Vec<IntentEvent>, Vec<TraceEvent>) {
            let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(n, 64)).unwrap();
            for i in 0..n {
                k.spawn_agent(AgentId(i as u64 + 1), PhaseSlot(i as u32))
                    .unwrap();
            }
            let mut batch = BatchOutput::new_owned(n * 2, n * 4, trace_on);
            let mut noop = NoopTrace;
            let mut rec = VecTrace(Vec::new());
            let mut events = Vec::new();
            for t in 0..10u64 {
                if t == 1 {
                    for i in (1..=n).step_by(4) {
                        k.push_event(AgentEvent {
                            agent: AgentId(i as u64),
                            event_code: 99,
                        })
                        .unwrap();
                    }
                }
                let sink: &mut dyn TraceSink = if trace_on { &mut rec } else { &mut noop };
                k.tick_all(
                    &world,
                    Tick(t),
                    n as u32,
                    SimdMode::Auto,
                    scoring,
                    &mut batch,
                    sink,
                    None,
                )
                .unwrap();
                events.extend_from_slice(k.committed_events());
            }
            (k.canonical_digest(), events, rec.0)
        };

    let (d_pruned_off, ev_pruned_off, t_off) = run(ScoringMode::Pruned, false);
    let (d_pruned_on, ev_pruned_on, t_on) = run(ScoringMode::Pruned, true);
    let (d_exh_off, ev_exh_off, _) = run(ScoringMode::Exhaustive, false);
    let (d_exh_on, ev_exh_on, _) = run(ScoringMode::Exhaustive, true);

    assert!(t_off.is_empty());
    assert!(!t_on.is_empty());
    assert_eq!(d_pruned_off, d_pruned_on);
    assert_eq!(ev_pruned_off, ev_pruned_on);
    assert_eq!(d_pruned_off, d_exh_off);
    assert_eq!(ev_pruned_off, ev_exh_off);
    assert_eq!(d_exh_off, d_exh_on);
    assert_eq!(ev_exh_off, ev_exh_on);
}
