//! B1-B12 Behavior & Throughput Qualification Runner (`bench/README.md`, ADR-0010 L6).
//!
//! Verifies authoritative outcomes before printing timing percentiles (p50/p95/p99/max).
//! Pass `--quick` for fast CI smoke runs or omit it for full 10k/50k/256x256x4 qualification scale.
#![forbid(unsafe_code)]

use std::{hint::black_box, time::Instant};

use krisix::{
    brain::{ActionDeliveryPolicy, Aggregation, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{ResourceMask, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::{AgentEvent, ExtensionMandatoryItem, MandatoryLimits},
    score::{NormalizedScore, UtilityValue},
    snapshot::SnapshotContract,
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_bench::{SampleStats, print_run_header};
use krisix_cook::{
    builder::{ActionDraft, BrainBuilder, BuiltBrain},
    htn_builder::{HtnDomainBuilder, PrimitiveDraft},
};
use krisix_htn::{
    EffectType, FactValue, PlannerLimits,
    domain::{FactCondition, FactEffect, FactEffectOp, TaskId},
    planner::{HtnPlanner, StepCommitOutcome},
};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, FloorPortal, GridConfig},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

struct BenchWorld {
    tick: u64,
}

impl WorldView for BenchWorld {
    #[inline]
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let tid = match target {
            TargetKey::Slot(SlotId(s)) => u64::from(s),
            TargetKey::Entity(e) => e,
            _ => 0,
        };
        let mix = agent.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ tid.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ u64::from(input.0).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ self.tick.wrapping_mul(0x517C_C1B7_2722_0A95);
        let raw = ((mix >> 48) as f32) / 65535.0;
        NormalizedScore::try_new(raw)
    }

    #[inline]
    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static CANDS: [Candidate; 4] = [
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
        ];
        CandidateBatch(&CANDS)
    }
}

fn build_b1_brain() -> BuiltBrain {
    let mut b = BrainBuilder::new(2, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    for a in 0..8u16 {
        let mut draft = ActionDraft::new(ChannelId((a % 2) as u8))
            .targeted(true)
            .priority(10)
            .aggregation(Aggregation::CompensatedProduct)
            .weight(UtilityValue::try_new(1.0 + f32::from(a) * 0.05).unwrap());
        for ax in 0..4u16 {
            draft = draft.consideration(
                InputSource::TargetPaired(InputKey(a * 4 + ax)),
                ResponseCurve::Polynomial {
                    exponent: 2,
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            );
        }
        let name = format!("act_{a}");
        let act = b.add_action(&name, draft);
        b.scope_action(root, act);
    }
    b.build().unwrap()
}

fn bench_b1_b2(quick: bool) {
    let agents = if quick { 1_000 } else { 10_000 };
    let ticks = if quick { 6 } else { 15 };
    let built = build_b1_brain();

    let mut k_pruned = Kernel::new_owned(&built.brain, KernelConfig::uniform(agents, 64)).unwrap();
    let mut k_exh = Kernel::new_owned(&built.brain, KernelConfig::uniform(agents, 64)).unwrap();
    for i in 1..=agents as u64 {
        k_pruned
            .spawn_agent(AgentId(i), PhaseSlot(i as u32))
            .unwrap();
        k_exh.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
    }
    let mut b_pruned = BatchOutput::new_owned(agents * 2 + 16, agents * 2 + 16, false);
    let mut b_exh = BatchOutput::new_owned(agents * 2 + 16, agents * 2 + 16, false);
    let mut trace = NoopTrace;

    // Correctness check first: Pruned == Exhaustive bit-exact on tick 0!
    let w0 = BenchWorld { tick: 0 };
    let _ = k_pruned
        .tick_all(
            &w0,
            Tick(0),
            agents as u32,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut b_pruned,
            &mut trace,
            None,
        )
        .unwrap();
    let _ = k_exh
        .tick_all(
            &w0,
            Tick(0),
            agents as u32,
            SimdMode::Auto,
            ScoringMode::Exhaustive,
            &mut b_exh,
            &mut trace,
            None,
        )
        .unwrap();
    assert_eq!(
        k_pruned.canonical_digest(),
        k_exh.canonical_digest(),
        "B1 Pruned != Exhaustive!"
    );

    let mut nanos = Vec::with_capacity(ticks);
    let mut total_events = 0usize;
    for t in 1..=(ticks as u64) {
        let w = BenchWorld { tick: t };
        let t0 = Instant::now();
        let rep = k_pruned
            .tick_all(
                &w,
                Tick(t),
                agents as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut b_pruned,
                &mut trace,
                None,
            )
            .unwrap();
        nanos.push(t0.elapsed().as_nanos() as u64);
        total_events += rep.event_count;
    }
    let st = SampleStats::from_nanos(&nanos);
    println!(
        "[B1/B2] agents={agents} 8actx4tgtx4axis Pruned==Exhaustive=OK events={total_events} | {}",
        st.fmt_us()
    );
}

fn bench_b3_b4(quick: bool) {
    let built = build_b1_brain();
    let active = 200usize;
    let sleeper_counts: &[usize] = if quick {
        &[0, 1_000, 5_000]
    } else {
        &[0, 5_000, 20_000, 50_000]
    };
    let ticks = if quick { 6 } else { 15 };

    println!("[B3/B4] Sleep scalability (fixed active={active}, varying sleepers):");
    for &sleepers in sleeper_counts {
        let total = active + sleepers;
        let mut k =
            Kernel::new_owned(&built.brain, KernelConfig::uniform(total.max(1), 256)).unwrap();
        for i in 1..=(total as u64) {
            k.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
            if i as usize > active {
                k.set_agent_sleep(AgentId(i), true).unwrap();
            }
        }
        let mut batch = BatchOutput::new_owned(active * 4 + 32, active * 4 + 32, false);
        let mut trace = NoopTrace;
        // Warmup
        let _ = k
            .tick_all(
                &BenchWorld { tick: 0 },
                Tick(0),
                active as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        let mut nanos = Vec::with_capacity(ticks);
        for t in 1..=(ticks as u64) {
            let t0 = Instant::now();
            let rep = k
                .tick_all(
                    &BenchWorld { tick: t },
                    Tick(t),
                    active as u32,
                    SimdMode::Auto,
                    ScoringMode::Pruned,
                    &mut batch,
                    &mut trace,
                    None,
                )
                .unwrap();
            nanos.push(t0.elapsed().as_nanos() as u64);
            assert_eq!(rep.optional_count as usize, active);
        }
        println!(
            "  sleepers={sleepers:>6} active={active} | {}",
            SampleStats::from_nanos(&nanos).fmt_us()
        );
    }
}

fn bench_b5_mandatory_burst(quick: bool) {
    let agents = if quick { 1_000 } else { 10_000 };
    let mut b = BrainBuilder::new(1, 1);
    let pool = b.add_quota_pool("q", 512, false);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act = b.add_action(
        "run",
        ActionDraft::new(ChannelId(0))
            .priority(10)
            .quota(pool, TickDelta(2))
            .max_duration(TickDelta(2))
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

    let mut cfg = KernelConfig::uniform(agents, 512);
    cfg.mandatory = MandatoryLimits {
        max_feedback: 32,
        max_events_and_invalidations: 32,
        max_due_deadlines: 64,
        max_expiring_leases: 64,
        max_extension_mandatory: 32,
    };
    let mut k = Kernel::new_owned(&built.brain, cfg).unwrap();
    for i in 1..=(agents as u64) {
        k.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
    }
    let mut batch = BatchOutput::new_owned(512, 512, false);
    let mut trace = NoopTrace;
    // Tick 0 admits 32 executions (due deadlines + expiring leases at tick 2).
    let _ = k
        .tick_all(
            &BenchWorld { tick: 0 },
            Tick(0),
            32,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
    // Push exact capacity of events + extension mandatory items!
    for i in 1..=32u64 {
        k.push_event(AgentEvent {
            agent: AgentId(i),
            event_code: 1,
        })
        .unwrap();
        k.push_extension_mandatory(ExtensionMandatoryItem {
            agent: AgentId(i + 100),
            tag: i as u32,
        })
        .unwrap();
    }
    // One item above capacity MUST fail closed with MandatoryOverload!
    assert_eq!(
        k.push_event(AgentEvent {
            agent: AgentId(999),
            event_code: 1,
        }),
        Err(KrisixError::MandatoryOverload)
    );
    // Optional = 0 burst admits ALL mandatory classes cleanly!
    let t0 = Instant::now();
    let rep = k
        .tick_all(
            &BenchWorld { tick: 2 },
            Tick(2),
            0, // Optional = 0!
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
    let elapsed_us = t0.elapsed().as_nanos() as f64 / 1_000.0;
    assert_eq!(rep.optional_count, 0);
    assert!(rep.mandatory_count >= 64);
    println!(
        "[B5] agents={agents} Optional=0 mandatory_admitted={} atomic_overload=OK time={elapsed_us:.2}us",
        rep.mandatory_count
    );
}

fn bench_b6_b7(quick: bool) {
    // B6: 32-agent squad simultaneous channel preemption + exclusive masks
    let mut b6 = BrainBuilder::new(2, 1);
    let r6 = b6.add_scope("squad", None, UnhandledCompletionPolicy::Stay);
    let a_low = b6.add_action(
        "patrol",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .resources(ResourceMask(0b11))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let a_high = b6.add_action(
        "reload",
        ActionDraft::new(ChannelId(1))
            .priority(20)
            .resources(ResourceMask(0b10))
            .consideration(
                InputSource::Agent(InputKey(1)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b6.scope_action(r6, a_low);
    b6.scope_action(r6, a_high);
    let built6 = b6.build().unwrap();
    let mut k6 = Kernel::new_owned(&built6.brain, KernelConfig::uniform(32, 32)).unwrap();
    for i in 1..=32u64 {
        k6.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
    }
    let mut batch6 = BatchOutput::new_owned(128, 128, false);
    let mut trace = NoopTrace;
    let mut nanos6 = Vec::new();
    for t in 0..20u64 {
        let t0 = Instant::now();
        let _ = k6
            .tick_all(
                &BenchWorld { tick: t },
                Tick(t),
                32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch6,
                &mut trace,
                None,
            )
            .unwrap();
        nanos6.push(t0.elapsed().as_nanos() as u64);
        // Verify zero ResourceMask overlap across channels on every agent!
        for i in 1..=32u64 {
            if let (Some(e0), Some(e1)) = (
                k6.active_execution(AgentId(i), ChannelId(0)),
                k6.active_execution(AgentId(i), ChannelId(1)),
            ) {
                assert_eq!(e0.resources.0 & e1.resources.0, 0);
            }
        }
    }
    println!(
        "[B6] 32-agent channel preemption mask_exclusive=OK | {}",
        SampleStats::from_nanos(&nanos6).fmt_us()
    );

    // B7: Scarce quota contention (10k workers in full mode, 1k in quick)
    let workers = if quick { 1_000 } else { 10_000 };
    let mut b7 = BrainBuilder::new(1, 1);
    let pool = b7.add_quota_pool("mine", 16, false);
    let r7 = b7.add_scope("work", None, UnhandledCompletionPolicy::Stay);
    let mine = b7.add_action(
        "mine",
        ActionDraft::new(ChannelId(0))
            .priority(10)
            .quota(pool, TickDelta(3))
            .max_duration(TickDelta(3))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b7.scope_action(r7, mine);
    let built7 = b7.build().unwrap();
    let mut k7 = Kernel::new_owned(&built7.brain, KernelConfig::uniform(workers, 64)).unwrap();
    for i in 1..=(workers as u64) {
        k7.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
    }
    let mut batch7 = BatchOutput::new_owned(workers + 16, workers + 16, false);
    let mut nanos7 = Vec::new();
    let mut granted = 0u64;
    let mut renewed = 0u64;
    for t in 0..10u64 {
        let t0 = Instant::now();
        let rep = k7
            .tick_all(
                &BenchWorld { tick: t },
                Tick(t),
                workers as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch7,
                &mut trace,
                None,
            )
            .unwrap();
        nanos7.push(t0.elapsed().as_nanos() as u64);
        assert!(k7.live_leases() <= 16, "B7 quota capacity exceeded!");
        granted += u64::from(rep.quotas_granted);
        renewed += u64::from(rep.quotas_renewed);
    }
    println!(
        "[B7] workers={workers} cap=16 granted={granted} renewed={renewed} | {}",
        SampleStats::from_nanos(&nanos7).fmt_us()
    );
}

fn bench_b8_b9_b10(quick: bool) {
    // B8 & B9: 256x256x4 open + masked/portal grid + CSR graph (64x64x4 in quick mode)
    let (cs, chunks) = if quick { (16u16, 4u16) } else { (32u16, 8u16) };
    let cfg = GridConfig {
        chunk_size: cs,
        chunks_x: chunks,
        chunks_y: chunks,
        floors: 2,
        layers: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 4,
        tile_pool_pages: usize::from(chunks) * usize::from(chunks) * 2 * 2 * 2 + 8,
    };
    let mut g_open = ChunkedGridField::new_owned(cfg).unwrap();
    let mut g_scalar = ChunkedGridField::new_owned(cfg).unwrap();
    let center = CellKey {
        chunk_x: 0,
        chunk_y: 0,
        floor: 0,
        local_x: 4,
        local_y: 4,
    };
    g_open
        .splat_stamp(0, center, 6, UtilityValue::try_new(10.0).unwrap())
        .unwrap();
    g_scalar
        .splat_stamp(0, center, 6, UtilityValue::try_new(10.0).unwrap())
        .unwrap();

    let _ = g_scalar
        .step_slice(Tick(0), u32::MAX, SimdMode::Scalar4)
        .unwrap();
    let ps = g_scalar.prepare_commit(Tick(1)).unwrap();
    g_scalar.publish_commit(ps);

    let mut nanos8 = Vec::new();
    for s in 0..8u64 {
        let tick = s * 2;
        let t0 = Instant::now();
        let worked = g_open
            .step_slice(Tick(tick), u32::MAX, SimdMode::Auto)
            .unwrap();
        let p = g_open.prepare_commit(Tick(tick + 1)).unwrap();
        g_open.publish_commit(p);
        nanos8.push(t0.elapsed().as_nanos() as u64);
        assert!(
            worked > 0,
            "B8 must execute a full diffusion sweep on every sample"
        );
        if s == 0 {
            assert_eq!(
                g_open.canonical_digest(),
                g_scalar.canonical_digest(),
                "B8 SIMD != Scalar4!"
            );
        }
    }
    println!(
        "[B8] {}x{}x4 open grid Auto==Scalar4=OK | {}",
        usize::from(cs) * usize::from(chunks),
        usize::from(cs) * usize::from(chunks),
        SampleStats::from_nanos(&nanos8).fmt_us()
    );

    // B9: Masked + 2.5D portals + CSR graph
    let mut g_mask = ChunkedGridField::new_owned(cfg).unwrap();
    let wall_cell = CellKey {
        chunk_x: 0,
        chunk_y: 0,
        floor: 0,
        local_x: 3,
        local_y: 3,
    };
    g_mask.set_wall(wall_cell, true).unwrap();
    g_mask
        .add_portal(FloorPortal {
            from: CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 0,
                local_y: 0,
            },
            to: CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 1,
                local_x: 0,
                local_y: 0,
            },
            weight: NormalizedScore::try_new(0.8).unwrap(),
        })
        .unwrap();
    g_mask
        .fill_open_layer(0, UtilityValue::try_new(3.5).unwrap())
        .unwrap();
    let _ = g_mask
        .step_slice(Tick(0), u32::MAX, SimdMode::Auto)
        .unwrap();
    let pm = g_mask.prepare_commit(Tick(0)).unwrap();
    g_mask.publish_commit(pm);
    assert_eq!(
        g_mask.sample(0, wall_cell).unwrap().value,
        UtilityValue::ZERO
    );

    // B10: 64 concurrent EQS queries x 256 candidates, 2,048 candidates/tick -> 8 ticks static work!
    let n_nodes = 256usize;
    let nodes: Vec<TargetKey> = (0..n_nodes as u32)
        .map(|i| TargetKey::Slot(SlotId(i + 1)))
        .collect();
    let mut ro = Vec::with_capacity(n_nodes + 1);
    let mut ci = Vec::with_capacity(n_nodes);
    let mut ew = Vec::with_capacity(n_nodes);
    ro.push(0);
    for i in 0..n_nodes {
        ci.push(((i + 1) % n_nodes) as u32);
        ew.push(NormalizedScore::try_new(0.5).unwrap());
        ro.push((i + 1) as u32);
    }
    let graph = TacticalGraphField::new_owned(
        GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::DirtyEvent,
            diffusion: 0.4,
            decay: 0.05,
        },
        &nodes,
        &ro,
        &ci,
        &ew,
    )
    .unwrap();
    let mut eqs = EqsPool::new_owned(64, 4).unwrap();
    let mut qids = Vec::with_capacity(64);
    for q in 0..64u64 {
        let id = eqs
            .submit(
                EqsRequest {
                    agent: AgentId(q + 1),
                    top_k: 4,
                    restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                    timeout: TickDelta(16),
                },
                graph.revision(),
                Tick(0),
            )
            .unwrap();
        qids.push(id);
    }
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 64];
    let mut nanos10 = Vec::new();
    for t in 0..8u64 {
        let t0 = Instant::now();
        let (scored, _) = eqs
            .step_queries(
                Tick(t),
                2_048,
                &graph,
                |a, tgt| {
                    let s = match tgt {
                        TargetKey::Slot(SlotId(x)) => {
                            (((u64::from(x) ^ a.0.wrapping_mul(17)) % 97) + 1) as f32 / 100.0
                        }
                        _ => 0.1,
                    };
                    UtilityValue::try_new(s).ok()
                },
                &mut wakes,
            )
            .unwrap();
        nanos10.push(t0.elapsed().as_nanos() as u64);
        assert_eq!(scored, 2_048);
    }
    // Strict F+1 visibility check: completed on tick 7 -> NOT visible on tick 7, visible on tick 8!
    assert!(eqs.ready_results(qids[0], Tick(7)).is_none());
    assert!(eqs.ready_results(qids[0], Tick(8)).is_some());
    println!(
        "[B9/B10] wall_zero=OK 64x256_EQS F+1_visibility=OK | {}",
        SampleStats::from_nanos(&nanos10).fmt_us()
    );
}

fn bench_b11_b12(quick: bool) {
    // B11: 32 HTN planners x 64 expansions/tick with failing branches & deep chains
    let mut hb = HtnDomainBuilder::new();
    let f_depth = hb.add_int_fact("depth", 0);
    let f_gate = hb.add_bool_fact("gate", false);
    let root = hb.add_compound("root");
    let branch = hb.add_compound("branch");
    let dead = hb.add_primitive(
        "dead",
        PrimitiveDraft::new(ActionId(0)).precond(FactCondition::Eq {
            key: f_gate.0,
            value: FactValue::Bool(true),
        }),
    );
    let step = hb.add_primitive(
        "step",
        PrimitiveDraft::new(ActionId(0)).effect(FactEffect {
            key: f_depth.0,
            op: FactEffectOp::AddInt(1),
            effect_type: EffectType::PlanAndExecute,
        }),
    );
    hb.add_method(root, [], [branch, branch, step]).unwrap();
    hb.add_method(branch, [], [dead]).unwrap(); // always fails -> forces backtracking!
    hb.add_method(branch, [], [step]).unwrap();
    let h_built = hb.build().unwrap();
    let h_dom = h_built.bind().unwrap();
    let h_lim = PlannerLimits {
        max_depth: 8,
        max_frames: 16,
        max_facts: 8,
        max_expansions: 64,
        max_plan_steps: 16,
        max_undo_entries: 32,
    };
    let mut planners: Vec<HtnPlanner<'_, 'static>> = (1..=32u64)
        .map(|i| HtnPlanner::new_owned(&h_dom, h_lim, AgentId(i)).unwrap())
        .collect();
    let mut nanos11 = Vec::new();
    for t in 0..10u64 {
        let t0 = Instant::now();
        for p in &mut planners {
            p.begin_plan(TaskId(0), Tick(t), TickDelta(5), false)
                .unwrap();
            let _ = black_box(p.step_plan(Tick(t), 64));
            let c = p
                .prepare_commit(Tick(t + 1), StepCommitOutcome::None)
                .unwrap();
            p.publish_commit(c);
        }
        nanos11.push(t0.elapsed().as_nanos() as u64);
    }
    println!(
        "[B11] 32 HTN planners x 64 exp/tick | {}",
        SampleStats::from_nanos(&nanos11).fmt_us()
    );

    // B12: Full colony simulation with 8-frame rollback bursts (timed as 1 restore + 8 replays + 8 captures!)
    let agents = if quick { 64 } else { 256 };
    let built = build_b1_brain();
    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(agents, 64)).unwrap();
    for i in 1..=(agents as u64) {
        k.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
    }
    let mut ring: Vec<_> = (0..16).map(|_| k.alloc_snapshot().unwrap()).collect();
    let mut batch = BatchOutput::new_owned(agents * 2 + 16, agents * 2 + 16, false);
    let mut trace = NoopTrace;

    // Run 10 initial ticks filling history ring.
    for t in 0..10u64 {
        let _ = k
            .tick_all(
                &BenchWorld { tick: t },
                Tick(t),
                agents as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        k.capture(&mut ring[(t as usize) % 16]).unwrap();
    }
    let expected_end = k.canonical_digest();
    let burst_reps = if quick { 5 } else { 15 };
    let mut burst_nanos = Vec::with_capacity(burst_reps);
    for _ in 0..burst_reps {
        let t0 = Instant::now();
        // 1 restore (8 frames back -> tick 1) + 8 replays (ticks 2..=9) + 8 captures!
        let pr = k.prepare_restore(&ring[1]).unwrap();
        k.publish_restore(&ring[1], pr);
        for t in 2..10u64 {
            let _ = k
                .tick_all(
                    &BenchWorld { tick: t },
                    Tick(t),
                    agents as u32,
                    SimdMode::Auto,
                    ScoringMode::Pruned,
                    &mut batch,
                    &mut trace,
                    None,
                )
                .unwrap();
            k.capture(&mut ring[(t as usize) % 16]).unwrap();
        }
        burst_nanos.push(t0.elapsed().as_nanos() as u64);
        assert_eq!(
            k.canonical_digest(),
            expected_end,
            "B12 8-frame rollback burst diverged!"
        );
    }
    println!(
        "[B12/D5] agents={agents} 8-frame rollback burst (1 restore + 8 ticks + 8 captures) bit-exact=OK | {}",
        SampleStats::from_nanos(&burst_nanos).fmt_us()
    );
}

fn main() {
    let _guard = DeterministicFpGuard::enter();
    let quick = std::env::args().any(|a| a == "--quick");
    print_run_header(
        if quick { "B1_B12_quick" } else { "B1_B12_full" },
        0xB112_0001,
        1,
    );
    bench_b1_b2(quick);
    bench_b3_b4(quick);
    bench_b5_mandatory_burst(quick);
    bench_b6_b7(quick);
    bench_b8_b9_b10(quick);
    bench_b11_b12(quick);
    println!("ALL B1-B12 QUALIFICATION GATES PASSED.");
}
