use std::collections::{BTreeMap, BTreeSet};

use krisix::{
    brain::{
        ActionDeliveryPolicy, Aggregation, CompletionMatch, InputSource, ResponseCurve, SlotValue,
        SlotWrite, SlotWriteOp, TransitionTrigger,
    },
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, ChannelId, InputKey, PhaseSlot, PoolId, SlotId, TargetKey},
    intent::{
        ActionFeedback, EffectDelivery, EffectId, FeedbackKey, IntentEvent, ResourceMask,
        TaskStatus, UnhandledCompletionPolicy,
    },
    pipeline::{BatchOutput, Kernel, KernelConfig, TickPlan},
    quota::LeaseKey,
    scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem, MandatoryLimits},
    score::{NormalizedScore, UtilityValue},
    snapshot::{KrisixSnapshot, SnapshotContract},
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, TraceEvent, TraceSink, WorldView},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder, BuiltBrain};
use krisix_oracle::{
    adapter::{MapWorld, SplitMix64, assert_matches_reference, to_ref_brain},
    ddmin,
    failure::FailureClass,
    m1_ref::{RefFeedback, RefKernel},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

/// Lightweight procedural world for 10,000-agent differential qualification without huge maps.
struct Procedural10kWorld {
    tick: u64,
    candidates: [Candidate; 4],
}

impl Procedural10kWorld {
    fn new(tick: u64) -> Self {
        Self {
            tick,
            candidates: [
                Candidate {
                    target: TargetKey::Slot(SlotId(1)),
                },
                Candidate {
                    target: TargetKey::Slot(SlotId(2)),
                },
                Candidate {
                    target: TargetKey::Slot(SlotId(3)),
                },
                Candidate {
                    target: TargetKey::Slot(SlotId(4)),
                },
            ],
        }
    }

    fn eval_raw(tick: u64, agent: u64, target_salt: u64, input: u16) -> f32 {
        let mut h = agent.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ tick.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ target_salt.wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ u64::from(input).wrapping_mul(131);
        h ^= h >> 30;
        ((h % 901) + 100) as f32 / 1000.0
    }
}

impl WorldView for Procedural10kWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let salt = match target {
            TargetKey::None => 0,
            TargetKey::Entity(e) => e,
            TargetKey::Slot(SlotId(s)) => u64::from(s) + 1000,
            TargetKey::Cell(c) => (c.local_x as u64) << 16 | (c.local_y as u64),
        };
        NormalizedScore::try_new(Self::eval_raw(self.tick, agent.0, salt, input.0))
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&self.candidates)
    }
}

fn build_rich_m1_brain() -> BuiltBrain {
    let mut b = BrainBuilder::new(2, 4);
    let cover_pool = b.add_quota_pool("cover_slot", 1, true);
    let squad_pool = b.add_quota_pool("attack_token", 4, false);
    let tr_step = b.add_transient_slot("cursor", SlotValue::Int(0));
    let pe_done = b.add_persistent_slot("completed", SlotValue::Int(0));

    let patrol = b.add_scope("patrol", None, UnhandledCompletionPolicy::Stay);
    let combat = b.add_scope("combat", Some(patrol), UnhandledCompletionPolicy::FailScope);

    let act_patrol = b.add_action(
        "patrol_move",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .resources(ResourceMask(0b01))
            .min_commit(TickDelta(2))
            .max_duration(TickDelta(6))
            .delivery(ActionDeliveryPolicy::Continuous)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::try_new(0.1).unwrap(),
                    y1: NormalizedScore::try_new(0.9).unwrap(),
                },
            ),
    );
    let act_cover = b.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .aggregation(Aggregation::CompensatedProduct)
            .hysteresis(
                UtilityValue::try_new(1.15).unwrap(),
                UtilityValue::try_new(0.05).unwrap(),
            )
            .quota(cover_pool, TickDelta(4))
            .cooldown(TickDelta(2))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(1)),
                ResponseCurve::Smoothstep {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            )
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::RationalSigmoid {
                    k: 3.0,
                    y0: NormalizedScore::try_new(0.1).unwrap(),
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let act_attack = b.add_action(
        "fire",
        ActionDraft::new(ChannelId(1))
            .targeted(true)
            .priority(12)
            .resources(ResourceMask(0b10))
            .aggregation(Aggregation::Product)
            .weight(UtilityValue::try_new(1.5).unwrap())
            .quota(squad_pool, TickDelta(3))
            .max_duration(TickDelta(5))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(2)),
                ResponseCurve::Polynomial {
                    exponent: 2,
                    y0: NormalizedScore::try_new(0.05).unwrap(),
                    y1: NormalizedScore::ONE,
                },
            ),
    );

    b.scope_action(patrol, act_patrol);
    b.scope_action(patrol, act_cover);
    b.scope_action(combat, act_cover);
    b.scope_action(combat, act_attack);

    b.add_transition(
        patrol,
        combat,
        10,
        10,
        TransitionTrigger::OnEvent(99),
        &[
            SlotWrite {
                persistent: false,
                slot_index: tr_step.0,
                op: SlotWriteOp::Set(SlotValue::Int(1)),
            },
            SlotWrite {
                persistent: true,
                slot_index: pe_done.0,
                op: SlotWriteOp::AddInt(1),
            },
        ],
    );
    b.add_transition(
        combat,
        patrol,
        5,
        5,
        TransitionTrigger::OnCompletion {
            channel: ChannelId(1),
            action: None,
            status: CompletionMatch::Success,
        },
        &[SlotWrite {
            persistent: true,
            slot_index: pe_done.0,
            op: SlotWriteOp::AddInt(1),
        }],
    );

    b.build().unwrap()
}

#[test]
fn differential_10k_agents_run_and_dense_subset_matches_independent_reference() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_m1_brain();

    // 1. Full 10,000-agent kernel run verifying staggered cadence, sleep wakes, quotas, and zero errors.
    let n10k = 10_000usize;
    let cfg10k = KernelConfig {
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
                    slot: Some(SlotId(s)),
                }) <= 1
            );
        }
        assert!(
            k10k.active_lease_count(LeaseKey {
                pool: PoolId(1),
                slot: None,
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
                    .plan_tick(world, Tick(t as u64), n as u32, &mut trace, None)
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
                .plan_tick(world, Tick(t as u64), n as u32, &mut trace, Some(&mut db))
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
            let _ = kernel.publish_commit(prep, &outputs, &mut trace, Some(&mut db));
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
    let plan = k
        .plan_tick(&worlds[0], Tick(0), n as u32, &mut trace, None)
        .unwrap();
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
    let _ = k.publish_commit(prep, &good_or_bad, &mut trace, None);
    assert_ne!(k.canonical_digest(), before_digest);
}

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

#[test]
fn mandatory_five_class_admission_runs_with_zero_optional_and_fails_closed_on_overload() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(2, 10);
    let pool = b.add_quota_pool("slot_pool", 2, false);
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
        k.plan_tick(&w, Tick(2), 0, &mut trace, None),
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
    let pool = b2.add_quota_pool("exclusive", 1, false);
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
    let pool = b.add_quota_pool("tokens", 2, false);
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
