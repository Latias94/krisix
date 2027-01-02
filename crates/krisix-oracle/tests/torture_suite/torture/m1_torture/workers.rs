#![forbid(unsafe_code)]

use super::*;

#[test]
fn differential_10k_agents_run_and_dense_subset_matches_independent_reference() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_m1_brain();

    // 1. Full 10,000-agent kernel run verifying staggered cadence, sleep wakes, quotas, and zero errors.
    let n10k = 10_000usize;
    let cfg10k = KernelConfig {
        max_groups: 0,
        max_agents: n10k,
        max_leases: 256,
        max_external_proposals: 64,
        mandatory: MandatoryLimits {
            max_feedback: 256,
            max_events_and_invalidations: 256,
            max_due_deadlines: 4096,
            max_expiring_leases: 256,
            max_extension_mandatory: 64,
        },
    };
    let mut k10k = Kernel::new_owned(&built.brain, cfg10k).unwrap();
    for i in 0..n10k {
        let id = AgentId(i as u64 + 1);
        k10k.spawn_agent(id, PhaseSlot(i as u32)).unwrap();
        if i % 3 == 0 {
            k10k.set_agent_sleep(id, true).unwrap();
        }
    }
    let mut batch = BatchOutput::new_owned(n10k * 2, 16, false);
    let mut trace = NoopTrace;
    let mut total_events = 0usize;
    for t in 0..12u64 {
        let world = Procedural10kWorld::new(t);
        if t == 2 {
            // Wake several sleeping agents with mandatory events.
            for k in (1..=30).step_by(3) {
                k10k.push_event(AgentEvent {
                    agent: AgentId(k),
                    event_code: 99,
                })
                .unwrap();
            }
        }
        let report = k10k
            .tick_all(
                &world,
                Tick(t),
                2500,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        total_events += report.event_count;
        // Verify exclusive cover slots never exceed capacity = 1 and squad pool never exceeds 4.
        for s in 1..=4 {
            assert!(
                k10k.active_lease_count(LeaseKey {
                    pool: PoolId(0),
                    group: None,
                    target: TargetKey::Slot(SlotId(s)),
                }) <= 1
            );
        }
        assert!(
            k10k.active_lease_count(LeaseKey {
                pool: PoolId(1),
                group: None,
                target: TargetKey::None,
            }) <= 4
        );
    }
    assert!(total_events > 0);

    // 2. Exact differential check against independent pure-std `RefKernel` across 64 diverse agents × 30 ticks.
    let n = 64usize;
    let mut prod = Kernel::new_owned(&built.brain, KernelConfig::uniform(n, 64)).unwrap();
    let mut reference = RefKernel::new(to_ref_brain(&built.brain), 64);
    let mut ids = Vec::with_capacity(n);
    for i in 0..n {
        let id = AgentId((i as u64 + 1) * 10);
        ids.push(id);
        let phase = (i * 7) as u32;
        prod.spawn_agent(id, PhaseSlot(phase)).unwrap();
        reference.spawn(id.0, phase, built.brain.default_cadence_period());
        if i % 4 == 0 {
            prod.set_agent_sleep(id, true).unwrap();
            reference.set_sleep(id.0, true);
        }
    }

    let mut rng = SplitMix64::new(0xA11C_E001);
    let mut batch_d = BatchOutput::new_owned(n * 2, n * 4, false);
    for t in 0..30u64 {
        let mut world = MapWorld::default();
        let slots = [
            TargetKey::Slot(SlotId(1)),
            TargetKey::Slot(SlotId(2)),
            TargetKey::Slot(SlotId(3)),
            TargetKey::Slot(SlotId(4)),
        ];
        for &id in &ids {
            world.set_input(id, TargetKey::None, InputKey(0), rng.next_score());
            world.set_candidates(id, ActionId(1), &slots);
            world.set_candidates(id, ActionId(2), &slots);
            for &sl in &slots {
                world.set_input(id, sl, InputKey(1), rng.next_score());
                world.set_input(id, sl, InputKey(2), rng.next_score());
            }
        }
        let rw = world.to_ref_world();

        // Inject mixed mandatory events, invalidations, valid & stale feedback.
        if t % 5 == 1 {
            let target_agent = ids[rng.next_usize(ids.len())];
            prod.push_event(AgentEvent {
                agent: target_agent,
                event_code: 99,
            })
            .unwrap();
            reference.pending_events.push((target_agent.0, 99));
        }
        if t % 4 == 2 {
            let target_agent = ids[rng.next_usize(ids.len())];
            prod.push_invalidation(AgentInvalidation {
                agent: target_agent,
                channel: Some(ChannelId(0)),
            })
            .unwrap();
            reference
                .pending_invalidations
                .push((target_agent.0, Some(0)));
        }
        if t % 3 == 0 {
            // Submit one valid feedback (if live on ch1) and one deliberately stale feedback.
            for &id in &ids {
                if let Some(exec) = prod.active_execution(id, ChannelId(1)) {
                    let fb = ActionFeedback {
                        key: exec.feedback_key(id, ChannelId(1)),
                        status: TaskStatus::Success,
                    };
                    prod.push_feedback(fb).unwrap();
                    reference.pending_feedback.push(RefFeedback {
                        agent: fb.key.agent.0,
                        activation: fb.key.activation.0,
                        channel: fb.key.channel.0,
                        execution: fb.key.execution.0,
                        status: 1,
                    });
                    break;
                }
            }
            let stale_fb = ActionFeedback {
                key: FeedbackKey {
                    agent: ids[0],
                    activation: krisix::identity::ActivationId(999_999),
                    channel: ChannelId(0),
                    execution: krisix::identity::ExecutionId(999_999),
                },
                status: TaskStatus::Failure,
            };
            prod.push_feedback(stale_fb).unwrap();
            reference.pending_feedback.push(RefFeedback {
                agent: stale_fb.key.agent.0,
                activation: stale_fb.key.activation.0,
                channel: stale_fb.key.channel.0,
                execution: stale_fb.key.execution.0,
                status: 2,
            });
        }

        let budget = 20u32;
        let report = prod
            .tick_all(
                &world,
                Tick(t),
                budget,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch_d,
                &mut trace,
                None,
            )
            .unwrap();
        let ref_state = reference.step_tick(&rw, t, budget).unwrap();
        assert_matches_reference(
            &prod,
            &ids,
            report.stale_feedback_count,
            &ref_state,
            &format!("tick {t}"),
        );
    }
}

#[test]
fn d2_worker_parity_1_through_16_and_reversed_batch_order() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_m1_brain();
    let n = 128usize;

    // Build deterministic 10-tick frozen worlds once.
    let mut rng = SplitMix64::new(0xD2_0000_0016);
    let slots = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
    ];
    let worlds: Vec<MapWorld> = (0..10)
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

    let run_with_workers =
        |workers: usize, reverse_batches: bool| -> ([u8; 32], Vec<IntentEvent>) {
            let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(n, 64)).unwrap();
            for i in 0..n {
                kernel
                    .spawn_agent(AgentId(i as u64 + 1), PhaseSlot(i as u32))
                    .unwrap();
            }
            let mut trace = NoopTrace;
            let mut all_events = Vec::new();
            for (t, world) in worlds.iter().enumerate() {
                if t == 2 {
                    for i in (1..=n).step_by(5) {
                        kernel
                            .push_event(AgentEvent {
                                agent: AgentId(i as u64),
                                event_code: 99,
                            })
                            .unwrap();
                    }
                }
                let plan: TickPlan = kernel
                    .plan_tick(world, Tick(t as u64), n as u32, false)
                    .unwrap();

                // Partition work into uneven ranges across `workers` OS threads via std::thread::scope!
                let total = plan.work_count;
                let mut ranges = Vec::with_capacity(workers);
                let mut start = 0usize;
                for w_idx in 0..workers {
                    let remaining = total - start;
                    let left_workers = workers - w_idx;
                    let chunk = if left_workers == 1 {
                        remaining
                    } else {
                        (remaining / left_workers)
                            + usize::from(w_idx % 2 == 0 && remaining > left_workers)
                    }
                    .min(remaining);
                    ranges.push(start..start + chunk);
                    start += chunk;
                }
                assert_eq!(start, total);

                let mut outputs: Vec<BatchOutput<'static>> = (0..workers)
                    .map(|_| BatchOutput::new_owned(n * 2, n * 2, false))
                    .collect();

                #[cfg(not(target_arch = "wasm32"))]
                {
                    let kernel_ref = &kernel;
                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(workers);
                        for (r, out) in ranges.into_iter().zip(outputs.iter_mut()) {
                            handles.push(scope.spawn(move || {
                                let _g = DeterministicFpGuard::enter();
                                kernel_ref
                                    .run_batch(
                                        &plan,
                                        r,
                                        world,
                                        SimdMode::Auto,
                                        ScoringMode::Pruned,
                                        out,
                                    )
                                    .unwrap();
                            }));
                        }
                        for h in handles {
                            h.join().unwrap();
                        }
                    });
                }
                #[cfg(target_arch = "wasm32")]
                {
                    for (r, out) in ranges.into_iter().zip(outputs.iter_mut()) {
                        kernel
                            .run_batch(&plan, r, world, SimdMode::Auto, ScoringMode::Pruned, out)
                            .unwrap();
                    }
                }

                if reverse_batches {
                    outputs.reverse();
                }

                kernel
                    .commit_tick(&plan, &outputs, &mut trace, None)
                    .unwrap();
                all_events.extend_from_slice(kernel.committed_events());
            }
            (kernel.canonical_digest(), all_events)
        };

    let (expected_digest, expected_events) = run_with_workers(1, false);
    for workers in [1, 2, 3, 4, 8, 16] {
        for reverse in [false, true] {
            let (d, ev) = run_with_workers(workers, reverse);
            assert_eq!(d, expected_digest, "workers={workers}, reverse={reverse}");
            assert_eq!(ev, expected_events, "workers={workers}, reverse={reverse}");
        }
    }
}

#[test]
fn real_multithreaded_worker_range_with_traces_stage_digests_and_worker_error_atomicity() {
    use krisix::{
        pipeline::StageDigestBuffer,
        snapshot::{StageDigestEntry, StageId},
        world::{TraceEvent, TraceSink},
    };
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_m1_brain();
    let n = 64usize;

    struct VecTrace(Vec<TraceEvent>);
    impl TraceSink for VecTrace {
        fn is_enabled(&self) -> bool {
            true
        }
        fn record(&mut self, event: TraceEvent) {
            self.0.push(event);
        }
    }

    let mut rng = SplitMix64::new(0x0002_CAFE_9999);
    let slots = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
    ];
    let worlds: Vec<MapWorld> = (0..6)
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

    let run = |workers: usize,
               reverse: bool|
     -> ([u8; 32], Vec<IntentEvent>, Vec<TraceEvent>, Vec<[u8; 32]>) {
        let mut kernel =
            Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, n, 32)).unwrap();
        for i in 0..n {
            kernel
                .spawn_agent(AgentId(i as u64 + 1), PhaseSlot(i as u32))
                .unwrap();
        }
        let mut trace = VecTrace(Vec::new());
        let mut all_events = Vec::new();
        let mut all_stage_digests = Vec::new();
        for (t, world) in worlds.iter().enumerate() {
            let mut entries = [StageDigestEntry {
                step_index: 0,
                stage_id: StageId::FreezeValidate,
                digest: [0; 32],
            }; 16];
            let mut db = StageDigestBuffer::new(&mut entries);
            let plan = kernel
                .plan_tick(world, Tick(t as u64), n as u32, true)
                .unwrap();

            // Explicitly exercise `TickPlan::worker_range` including `workers > work_count`!
            assert_eq!(plan.worker_range(0, 0), plan.work_count..plan.work_count);
            assert_eq!(
                plan.worker_range(workers, workers),
                plan.work_count..plan.work_count
            );
            let mut outputs: Vec<BatchOutput<'static>> = (0..workers)
                .map(|_| BatchOutput::new_owned(n * 2, n * 4, true))
                .collect();

            #[cfg(not(target_arch = "wasm32"))]
            {
                let kernel_ref = &kernel;
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for (w_idx, out) in outputs.iter_mut().enumerate() {
                        let range = plan.worker_range(w_idx, workers);
                        handles.push(scope.spawn(move || {
                            let _g = DeterministicFpGuard::enter();
                            kernel_ref
                                .run_batch(
                                    &plan,
                                    range,
                                    world,
                                    SimdMode::Auto,
                                    ScoringMode::Pruned,
                                    out,
                                )
                                .unwrap();
                        }));
                    }
                    for h in handles {
                        h.join().unwrap();
                    }
                });
            }
            #[cfg(target_arch = "wasm32")]
            {
                for (w_idx, out) in outputs.iter_mut().enumerate() {
                    let range = plan.worker_range(w_idx, workers);
                    kernel
                        .run_batch(
                            &plan,
                            range,
                            world,
                            SimdMode::Auto,
                            ScoringMode::Pruned,
                            out,
                        )
                        .unwrap();
                }
            }

            if reverse {
                outputs.reverse();
            }
            let prep = kernel.prepare_commit(&plan, &outputs).unwrap();
            let _ = kernel.publish_commit(prep, &mut trace, Some(&mut db));
            assert_eq!(db.as_slice().len(), StageDigestBuffer::STAGES_PER_TICK);
            assert!(!db.is_truncated());
            all_stage_digests.extend(db.as_slice().iter().map(|e| e.digest));
            all_events.extend_from_slice(kernel.committed_events());
        }
        (
            kernel.canonical_digest(),
            all_events,
            trace.0,
            all_stage_digests,
        )
    };

    let base = run(1, false);
    assert!(!base.2.is_empty(), "expected non-empty trace stream");
    // Includes `workers = 96 > work_count (64)` so 32 workers receive empty ranges!
    for workers in [2, 4, 8, 96] {
        for reverse in [false, true] {
            let got = run(workers, reverse);
            assert_eq!(
                got.0, base.0,
                "digest mismatch workers={workers} rev={reverse}"
            );
            assert_eq!(
                got.1, base.1,
                "events mismatch workers={workers} rev={reverse}"
            );
            assert_eq!(
                got.2, base.2,
                "traces mismatch workers={workers} rev={reverse}"
            );
            assert_eq!(
                got.3, base.3,
                "stage digests mismatch workers={workers} rev={reverse}"
            );
        }
    }

    // Single-worker error atomicity: one worker fails with CapacityExceeded (tiny proposal buffer),
    // leaving its BatchOutput incomplete -> prepare_commit MUST reject cleanly with ZERO live mutation,
    // and retrying with a properly sized buffer commits cleanly!
    let mut k =
        Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, n, 32)).unwrap();
    for i in 0..n {
        k.spawn_agent(AgentId(i as u64 + 1), PhaseSlot(i as u32))
            .unwrap();
    }
    let before_digest = k.canonical_digest();
    let mut trace = NoopTrace;
    let plan = k.plan_tick(&worlds[0], Tick(0), n as u32, false).unwrap();
    let mut good_or_bad: [BatchOutput<'static>; 4] = [
        BatchOutput::new_owned(n * 2, n * 2, true),
        BatchOutput::new_owned(0, 0, true), // Forces CapacityExceeded in worker 1!
        BatchOutput::new_owned(n * 2, n * 2, true),
        BatchOutput::new_owned(n * 2, n * 2, true),
    ];
    let mut errs = [Ok(()), Ok(()), Ok(()), Ok(())];
    #[cfg(not(target_arch = "wasm32"))]
    {
        let k_ref = &k;
        let w0 = &worlds[0];
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(4);
            for (idx, (out, slot)) in good_or_bad.iter_mut().zip(errs.iter_mut()).enumerate() {
                let range = plan.worker_range(idx, 4);
                handles.push(scope.spawn(move || {
                    let _g = DeterministicFpGuard::enter();
                    *slot =
                        k_ref.run_batch(&plan, range, w0, SimdMode::Auto, ScoringMode::Pruned, out);
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (idx, (out, slot)) in good_or_bad.iter_mut().zip(errs.iter_mut()).enumerate() {
            let range = plan.worker_range(idx, 4);
            *slot = k.run_batch(
                &plan,
                range,
                &worlds[0],
                SimdMode::Auto,
                ScoringMode::Pruned,
                out,
            );
        }
    }
    assert_eq!(errs[0], Ok(()));
    assert_eq!(errs[1], Err(KrisixError::CapacityExceeded));
    assert_eq!(errs[2], Ok(()));
    assert_eq!(errs[3], Ok(()));
    assert!(k.prepare_commit(&plan, &good_or_bad).is_err());
    assert_eq!(k.canonical_digest(), before_digest);

    // Fix ONLY the failed worker's buffer and re-run that range -> commit succeeds!
    good_or_bad[1] = BatchOutput::new_owned(n * 2, n * 2, true);
    k.run_batch(
        &plan,
        plan.worker_range(1, 4),
        &worlds[0],
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut good_or_bad[1],
    )
    .unwrap();
    let prep = k.prepare_commit(&plan, &good_or_bad).unwrap();
    let _ = k.publish_commit(prep, &mut trace, None);
    assert_ne!(k.canonical_digest(), before_digest);
}
