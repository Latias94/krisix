use krisix::{
    iaus::{score_scope_top_k_into, select_softmax_q24, softmax_draw_u32},
    prelude::*,
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use krisix_oracle::{
    adapter::{MapWorld, SplitMix64, from_ref_target, to_ref_brain},
    m1_ref::{ref_softmax, ref_top_k},
};

const A: AgentId = AgentId(1);
const C: ChannelId = ChannelId(0);
const S: ScopeId = ScopeId(0);
const SEED: u64 = 0x1234_5678_deaf_beef;
const SCALES: [f32; 3] = [0.5, 3.0, 0.0];
fn utility(x: f32) -> UtilityValue {
    UtilityValue::try_new(x).unwrap()
}
fn score(x: f32) -> NormalizedScore {
    NormalizedScore::try_new(x).unwrap()
}
fn soft(k: usize, t: f32, ratio: f32) -> SelectionPolicy {
    SelectionPolicy::TopKSoftmax {
        k: k as u8,
        temperature: utility(t),
        min_score_ratio: score(ratio),
        seed: SEED,
        resample_incumbent: true,
    }
}
fn fixture() -> (CompiledBrain<'static>, MapWorld) {
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    for (i, weight) in [1.0, 0.25, 5.0].into_iter().enumerate() {
        let action = b.add_action(
            &format!("a{i}"),
            ActionDraft::new(C)
                .priority(10 - i as u16)
                .targeted(true)
                .weight(utility(weight))
                .aggregation(Aggregation::CompensatedProduct)
                .consideration(
                    InputSource::TargetPaired(InputKey(0)),
                    ResponseCurve::identity(),
                )
                .consideration(
                    InputSource::TargetPaired(InputKey(1)),
                    ResponseCurve::polynomial(2),
                ),
        );
        b.scope_action(root, action);
    }
    let mut world = MapWorld::default();
    let mut targets: Vec<_> = (1..=72).rev().map(TargetKey::Entity).collect();
    targets.extend([targets[0], targets[7], targets[0], targets[1]]);
    for id in 0..3 {
        world.set_candidates(A, ActionId(id), &targets);
    }
    for i in 1..=72 {
        world.set_input(
            A,
            TargetKey::Entity(i),
            InputKey(0),
            if i > 69 { 1.0 } else { (i % 13) as f32 / 13.0 },
        );
        world.set_input(
            A,
            TargetKey::Entity(i),
            InputKey(1),
            if i > 69 { 1.0 } else { (i % 17) as f32 / 17.0 },
        );
    }
    (b.build().unwrap().brain, world)
}

#[test]
fn scalar_reference_matches_all_k_pages_lanes_cutoffs_and_intervals() {
    let _guard = DeterministicFpGuard::enter();
    let (brain, world) = fixture();
    let scales = SCALES.map(utility);
    let overlay = ActionWeightOverlay::new(&brain, &scales).unwrap();
    let exhaustive = ref_top_k(
        &to_ref_brain(&brain),
        &world.to_ref_world(),
        A.0,
        0,
        0,
        &SCALES,
        16,
    );
    assert_eq!(exhaustive.len(), 16);
    assert_eq!(exhaustive[0].0, 1);
    let mut kernel = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 1, 0)).unwrap();
    kernel.spawn_agent(A, PhaseSlot(0)).unwrap();
    let mut batch = kernel.alloc_batch_output(false);
    let mut out = [ScoredCandidate::default(); MAX_TOP_K];
    for k in 1..=MAX_TOP_K {
        let expected = &exhaustive[..k];
        for width in [1, 7, 64, 80] {
            for simd in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                for mode in [ScoringMode::Pruned, ScoringMode::Exhaustive] {
                    let n = score_scope_top_k_into(
                        &brain,
                        S,
                        C,
                        A,
                        &world,
                        simd,
                        mode,
                        &mut [TargetKey::None; 80][..width],
                        None,
                        Some(&overlay),
                        &mut out[..k],
                    )
                    .unwrap();
                    assert_eq!(n, k);
                    for (actual, &(id, target, value)) in out[..n].iter().zip(expected) {
                        assert_eq!(
                            (actual.action, actual.target, actual.utility),
                            (ActionId(id), from_ref_target(target), utility(value))
                        );
                    }
                }
            }
        }
        let utilities: Vec<_> = expected.iter().map(|v| v.2).collect();
        for temperature in [0.0, 1e-4, 0.12, 10.0] {
            for ratio in [0.0, 0.55, 1.0] {
                let draw = softmax_draw_u32(SEED, Tick(7), A, C, S);
                let (selected, widths) =
                    ref_softmax(&utilities, temperature, ratio, draw, verim::math::exp);
                let mut start = 0u64;
                for (i, &width) in widths.iter().enumerate() {
                    if width == 0 {
                        continue;
                    }
                    for edge in [start, start + width - 1] {
                        let result = select_softmax_q24(
                            &out[..k],
                            utility(temperature),
                            score(ratio),
                            edge as u32,
                        )
                        .unwrap();
                        assert_eq!(result.index, i);
                        assert_eq!(&result.widths[..k], &widths);
                        assert_eq!(result.widths.iter().sum::<u64>(), 1 << 32);
                    }
                    start += width;
                }
                let policy = soft(k, temperature, ratio);
                let plan = kernel
                    .plan_tick_with_options(
                        &world,
                        Tick(7),
                        1,
                        false,
                        TickOptions {
                            selection: policy,
                            overlay: Some(&overlay),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                kernel
                    .run_batch_with_overlay(
                        &plan,
                        0..1,
                        &world,
                        SimdMode::Auto,
                        ScoringMode::Pruned,
                        Some(&overlay),
                        &mut batch,
                    )
                    .unwrap();
                let [winner] = batch.proposals() else {
                    panic!("exactly one sample")
                };
                assert_eq!(
                    (winner.action, winner.target),
                    (out[selected].action, out[selected].target)
                );
                let full = kernel
                    .explain_agent_scoring_with_options(A, &world, Tick(7), policy, Some(&overlay))
                    .unwrap();
                assert_eq!(
                    full.candidates.iter().filter(|r| r.rank.is_some()).count(),
                    k
                );
                for (rank, candidate) in out[..k].iter().enumerate() {
                    let row = full
                        .candidates
                        .iter()
                        .find(|r| r.rank == Some(rank as u8))
                        .unwrap();
                    assert_eq!(
                        (row.action, row.target),
                        (candidate.action, candidate.target)
                    );
                    assert_eq!(
                        row.selection_probability,
                        score((widths[rank] as f64 / 4294967296.0) as f32)
                    );
                    assert_eq!(
                        row.disposition == DecisionDisposition::Selected,
                        rank == selected
                    );
                    if k > 1 {
                        assert_eq!(
                            row.disposition == DecisionDisposition::FilteredByMinScoreRatio,
                            utilities[rank] < utilities[0] * ratio
                        );
                    }
                }
                let mut rows = [CandidateBreakdown::default(); 82];
                let summary = kernel
                    .explain_agent_scoring_with_options_into(
                        A,
                        &world,
                        Tick(7),
                        policy,
                        Some(&overlay),
                        ExplainBuffers {
                            candidates: &mut rows,
                            considerations: &mut [],
                        },
                    )
                    .unwrap();
                assert!(summary.truncated_candidates > 0);
                for (a, b) in rows.iter().zip(&full.candidates) {
                    assert_eq!(
                        (a.rank, a.selection_probability, a.disposition),
                        (b.rank, b.selection_probability, b.disposition)
                    );
                }
            }
        }
    }
}

fn quota_fixture() -> (CompiledBrain<'static>, MapWorld) {
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let pool = b.add_quota_pool("chairs", 1, QuotaKeying::ByTarget);
    let sit = b.add_action(
        "sit",
        ActionDraft::new(C)
            .targeted(true)
            .resources(ResourceMask(3))
            .quota(pool, TickDelta(1))
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::identity(),
            ),
    );
    b.scope_action(root, sit);
    let mut w = MapWorld::default();
    for i in 1..=16 {
        let agent = AgentId(i);
        w.set_candidates(
            agent,
            ActionId(0),
            &[4, 1, 2, 1, 3, 4].map(TargetKey::Entity),
        );
        for t in 1..=4 {
            w.set_input(
                agent,
                TargetKey::Entity(t),
                InputKey(0),
                1.0 - t as f32 * 0.1,
            );
        }
    }
    (b.build().unwrap().brain, w)
}

struct Trace(bool);
impl TraceSink for Trace {
    fn is_enabled(&self) -> bool {
        self.0
    }
    fn record(&mut self, _: TraceEvent) {
        assert!(self.0);
    }
}

#[test]
fn shuffled_workers_trace_modes_and_same_tick_quota_fallback() {
    let _guard = DeterministicFpGuard::enter();
    let (brain, world) = quota_fixture();
    let scales = [utility(0.5)];
    let overlay = ActionWeightOverlay::new(&brain, &scales).unwrap();
    let mut rng = SplitMix64::new(312);
    for (agents, selection) in [
        (4, SelectionPolicy::TopKFallback { k: 4 }),
        (16, SelectionPolicy::TopKFallback { k: 4 }),
        (16, soft(4, 0.12, 0.0)),
    ] {
        let mut baseline = None;
        for workers in 1..=16 {
            for trace_mode in 0..3 {
                let config = KernelConfig::for_brain(&brain, agents, 4);
                let mut k = Kernel::new_owned(&brain, config).unwrap();
                for i in (1..=agents).rev() {
                    k.spawn_agent(AgentId(i as u64), PhaseSlot(0)).unwrap();
                }
                let enabled = trace_mode != 0;
                let mut batches: Vec<_> = (0..workers)
                    .map(|_| k.alloc_batch_output_with_top_k(4, enabled).unwrap())
                    .collect();
                if trace_mode == 2 {
                    for b in &mut batches {
                        *b = BatchOutput::new_owned(agents * 4, 0, true);
                    }
                }
                let plan = k
                    .plan_tick_with_options(
                        &world,
                        Tick(0),
                        16,
                        true,
                        TickOptions {
                            selection,
                            overlay: Some(&overlay),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                if agents == 4 && workers == 1 {
                    let mut small = k.alloc_batch_output(false);
                    assert_eq!(
                        k.run_batch_with_overlay(
                            &plan,
                            0..4,
                            &world,
                            SimdMode::Auto,
                            ScoringMode::Pruned,
                            Some(&overlay),
                            &mut small
                        ),
                        Err(KrisixError::CapacityExceeded)
                    );
                    assert!(k.prepare_commit(&plan, &[small]).is_err());
                }
                let evaluate = |w, batch: &mut BatchOutput<'_>| {
                    let _guard = DeterministicFpGuard::enter();
                    let range = plan.worker_range(w, workers);
                    let mode = if (w + workers + trace_mode) % 2 == 0 {
                        ScoringMode::Pruned
                    } else {
                        ScoringMode::Exhaustive
                    };
                    let simd =
                        [SimdMode::Scalar4, SimdMode::Auto, SimdMode::Wide4][(w + trace_mode) % 3];
                    k.run_batch_with_overlay(
                        &plan,
                        range.clone(),
                        &world,
                        simd,
                        mode,
                        Some(&overlay),
                        batch,
                    )
                    .unwrap();
                    let count = if matches!(selection, SelectionPolicy::TopKFallback { .. }) {
                        4
                    } else {
                        1
                    };
                    assert_eq!(batch.proposals().len(), range.len() * count);
                    assert_eq!(
                        batch.is_trace_truncated(),
                        trace_mode == 2 && !range.is_empty()
                    );
                };
                #[cfg(target_arch = "wasm32")]
                for (w, batch) in batches.iter_mut().enumerate() {
                    evaluate(w, batch);
                }
                #[cfg(not(target_arch = "wasm32"))]
                std::thread::scope(|threads| {
                    for (w, batch) in batches.iter_mut().enumerate() {
                        threads.spawn(move || evaluate(w, batch));
                    }
                });
                for i in (1..workers).rev() {
                    batches.swap(i, rng.next_usize(i + 1));
                }
                let mut entries = [StageDigestEntry {
                    step_index: 0,
                    stage_id: StageId::FreezeValidate,
                    digest: [0; 32],
                }; 7];
                let mut db = StageDigestBuffer::new(&mut entries);
                let report = k
                    .commit_tick(&plan, &batches, &mut Trace(enabled), Some(&mut db))
                    .unwrap();
                let result = (report, db.as_slice().to_vec(), k.canonical_digest());
                assert_eq!(baseline.get_or_insert_with(|| result.clone()), &result);
                if matches!(selection, SelectionPolicy::TopKFallback { .. }) {
                    assert_eq!((report.quotas_granted, k.live_leases()), (4, 4));
                    for i in 1..=agents as u64 {
                        let agent = AgentId(i);
                        assert_eq!(
                            k.active_execution(agent, C)
                                .map(|e| (e.target, e.resources)),
                            (i <= 4).then_some((TargetKey::Entity(i), ResourceMask(3)))
                        );
                        assert_eq!(
                            k.agent_waiting_age(agent, PoolId(0)),
                            Some(u32::from(i > 4))
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn only_actor_settles_global_obligations_and_rejects_external_bypass() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(2, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let pool = b.add_quota_pool("lease", 2, QuotaKeying::Global);
    let deadline = b.add_action("timer", ActionDraft::new(C).max_duration(TickDelta(1)));
    let lease = b.add_action(
        "hold",
        ActionDraft::new(ChannelId(1)).quota(pool, TickDelta(1)),
    );
    b.scope_action(root, deadline);
    b.scope_action(root, lease);
    let brain = b.build().unwrap().brain;
    let world = MapWorld::default();
    let mut k = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 3, 2)).unwrap();
    let mut batch = k.alloc_batch_output(false);
    let other = AgentId(2);
    let third = AgentId(3);
    for id in [other, third] {
        k.spawn_agent(id, PhaseSlot(0)).unwrap();
    }
    k.tick_all(
        &world,
        Tick(0),
        2,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut NoopTrace,
        None,
    )
    .unwrap();
    assert_eq!(k.live_leases(), 2);
    let mut external = batch.proposals()[0];
    external.agent = other;
    let options = TickOptions {
        decision_set: DecisionSet::Only(A),
        ..Default::default()
    };
    assert_eq!(
        k.plan_tick_with_options(&world, Tick(1), 0, false, options),
        Err(KrisixError::UnknownAgent)
    );
    k.spawn_agent_with_cadence(A, PhaseSlot(0), 99).unwrap();
    let key = k.active_execution(third, C).unwrap().feedback_key(third, C);
    k.push_feedback(ActionFeedback {
        key,
        status: TaskStatus::Success,
    })
    .unwrap();
    k.push_invalidation(AgentInvalidation {
        agent: third,
        channel: None,
    })
    .unwrap();
    k.push_event(AgentEvent {
        agent: other,
        event_code: 3,
    })
    .unwrap();
    k.push_extension_mandatory(ExtensionMandatoryItem {
        agent: other,
        tag: 4,
    })
    .unwrap();
    let plan = k
        .plan_tick_with_options(&world, Tick(1), 0, false, options)
        .unwrap();
    assert_eq!((plan.mandatory_count, plan.optional_count), (8, 1));
    k.run_batch(
        &plan,
        0..plan.work_count,
        &world,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    assert_eq!(batch.proposals().len(), 2);
    assert!(batch.proposals().iter().all(|p| p.agent == A));
    k.push_external_proposals(&[external]).unwrap();
    let before = k.canonical_digest();
    assert_eq!(
        k.prepare_commit(&plan, core::slice::from_ref(&batch))
            .unwrap_err(),
        KrisixError::InvalidInput
    );
    assert_eq!(k.canonical_digest(), before);
    assert_eq!(k.pending_feedback_len(), 1);
    k.clear_pending_external_proposals();
    let report = k
        .commit_tick(&plan, core::slice::from_ref(&batch), &mut NoopTrace, None)
        .unwrap();
    assert_eq!(report.event_count, 6);
    assert_eq!(
        (
            k.pending_feedback_len(),
            k.pending_extension_mandatory_len(),
            k.live_leases()
        ),
        (0, 0, 1)
    );
    for ch in [C, ChannelId(1)] {
        assert!(k.active_execution(A, ch).is_some());
        for id in [other, third] {
            assert!(k.active_execution(id, ch).is_none());
        }
    }
    k.set_agent_sleep(other, true).unwrap();
    k.tick_agent(
        &world,
        Tick(2),
        other,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut NoopTrace,
        None,
    )
    .unwrap();
    assert!(batch.proposals().is_empty());
    assert_eq!(k.is_agent_sleeping(other), Some(true));
    assert_eq!(k.live_leases(), 0);
    k.tick_agent(
        &world,
        Tick(3),
        A,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut NoopTrace,
        None,
    )
    .unwrap();
    assert_eq!(batch.proposals().len(), 2);
}

#[test]
fn draw_encoding_and_stage_zero_bind_all_decision_inputs() {
    let _guard = DeterministicFpGuard::enter();
    let mut h = blake3::Hasher::new();
    h.update(b"krisix.canonical.v1\0");
    for field in [
        b"krisix.softmax.v1".as_slice(),
        &SEED.to_le_bytes(),
        &7u64.to_le_bytes(),
        &23u64.to_le_bytes(),
        &[3],
        &999u16.to_le_bytes(),
    ] {
        h.update(&(field.len() as u64).to_le_bytes()).update(field);
    }
    assert_eq!(
        softmax_draw_u32(SEED, Tick(7), AgentId(23), ChannelId(3), ScopeId(999)).to_le_bytes(),
        h.finalize().as_bytes()[..4]
    );
    let (brain, world) = quota_fixture();
    let digest = |options| {
        let mut k = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 1, 1)).unwrap();
        k.spawn_agent(A, PhaseSlot(0)).unwrap();
        let mut batch = k.alloc_batch_output_with_top_k(4, false).unwrap();
        let plan = k
            .plan_tick_with_options(&world, Tick(0), 1, true, options)
            .unwrap();
        k.run_batch_with_overlay(
            &plan,
            0..1,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            options.overlay,
            &mut batch,
        )
        .unwrap();
        let mut entries = [StageDigestEntry {
            step_index: 0,
            stage_id: StageId::FreezeValidate,
            digest: [0; 32],
        }; 7];
        k.commit_tick(
            &plan,
            &[batch],
            &mut NoopTrace,
            Some(&mut StageDigestBuffer::new(&mut entries)),
        )
        .unwrap();
        entries[0].digest
    };
    let base = TickOptions::default();
    let one = ActionWeightOverlay::new(&brain, &[UtilityValue::ONE]).unwrap();
    let zero = ActionWeightOverlay::new(&brain, &[UtilityValue::ZERO]).unwrap();
    let mut digests = vec![
        digest(base),
        digest(TickOptions {
            decision_set: DecisionSet::Only(A),
            ..base
        }),
        digest(TickOptions {
            overlay: Some(&one),
            ..base
        }),
        digest(TickOptions {
            overlay: Some(&zero),
            ..base
        }),
    ];
    for selection in [
        SelectionPolicy::TopKFallback { k: 4 },
        soft(3, 0.12, 0.0),
        soft(4, 0.12, 0.0),
        soft(4, 0.12, 0.5),
        soft(4, 0.0, 0.5),
    ] {
        digests.push(digest(TickOptions { selection, ..base }));
    }
    let count = digests.len();
    digests.sort_unstable();
    digests.dedup();
    assert_eq!(digests.len(), count);
}

#[test]
fn softmax_binds_nonzero_channel_and_post_transition_scope_through_publication() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(2, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let next = b.add_scope("next", None, UnhandledCompletionPolicy::Stay);
    b.add_transition(root, next, 0, 1, TransitionTrigger::Always, &[]);
    let channel = ChannelId(1);
    let values = [1.0, 0.875, 0.75, 0.625];
    for (name, value) in ["a", "b", "c", "d"].into_iter().zip(values) {
        let action = b.add_action(name, ActionDraft::new(channel).weight(utility(value)));
        b.scope_action(next, action);
    }
    let brain = b.build().unwrap().brain;
    let world = MapWorld::default();
    let tick = Tick(7);
    let draw = softmax_draw_u32(SEED, tick, A, channel, next.0);
    let (index, widths) = ref_softmax(&values, 0.5, 0., draw, verim::math::exp);
    // Both the pre-transition scope and channel zero would select rank 1.
    assert_eq!((draw, index), (3_774_502_403, 3));
    assert_eq!(
        widths,
        [1_502_946_550, 1_170_495_954, 911_583_172, 709_941_620]
    );
    let expected = [
        "f62eac8cd52a0c5ed4d25c8eefbe93c6d1463f8565d2f5a5ea333b6724074678",
        "08522d81ad936f15d5f7515501e3566456f84ad9b84ed7af8ab979fd369f8b18",
        "9ee2962eaba63618253ca9e604091476ac09d0fbc86f85416a46d3bed922bd77",
        "6cfa05e95b6500986ac9d1fab3ba3993a45787f953ae7ea23178bae7496fc410",
        "d921e68abf830c09c3d7293ca9f2e2b4a85fa2bc2c8609f2c80fb87155454719",
        "5d3060f760097e3551841e5a8ee28b09e2e1b2beb7a9ef712ccdf8f991e7641c",
        "67192dd97258ca4c73f3b788b52905ec86c3f853c55c8d261aab572a747f943a",
    ];
    for simd in [SimdMode::Scalar4, SimdMode::Auto, SimdMode::Wide4] {
        let mut k = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 1, 0)).unwrap();
        k.spawn_agent(A, PhaseSlot(0)).unwrap();
        assert_eq!(k.agent_scope(A).unwrap().0, ScopeId(0));
        let mut batch = k.alloc_batch_output_with_top_k(4, false).unwrap();
        let plan = k
            .plan_tick_with_options(
                &world,
                tick,
                1,
                true,
                TickOptions {
                    selection: soft(4, 0.5, 0.),
                    ..Default::default()
                },
            )
            .unwrap();
        let mut ranked = [ScoredCandidate::default(); 4];
        assert_eq!(
            k.score_planned_agent_top_k_into(
                &plan,
                A,
                channel,
                &world,
                simd,
                ScoringMode::Pruned,
                None,
                &mut ranked
            ),
            Ok(4)
        );
        let sample = select_softmax_q24(&ranked, utility(0.5), score(0.), draw).unwrap();
        assert_eq!(&sample.widths[..4], &widths);
        assert_eq!(sample.index, index);
        k.run_batch(
            &plan,
            0..plan.work_count,
            &world,
            simd,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
        let [proposal] = batch.proposals() else {
            panic!()
        };
        assert_eq!(
            (proposal.channel, proposal.action),
            (channel, ActionId(index as u16))
        );
        let mut entries = [StageDigestEntry {
            step_index: 0,
            stage_id: StageId::FreezeValidate,
            digest: [0; 32],
        }; 7];
        let mut db = StageDigestBuffer::new(&mut entries);
        k.commit_tick(&plan, &[batch], &mut NoopTrace, Some(&mut db))
            .unwrap();
        assert_eq!(db.as_slice().len(), 7);
        assert_eq!(k.agent_scope(A).unwrap().0, ScopeId(1));
        assert_eq!(
            k.active_execution(A, channel).unwrap().action,
            ActionId(index as u16)
        );
        for (entry, hex) in entries.iter().zip(expected) {
            assert_eq!(
                blake3::Hash::from(entry.digest).to_hex().as_str(),
                hex,
                "{:?}",
                entry.stage_id
            );
        }
    }
}
