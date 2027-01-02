//! B1-B14 Behavior & Throughput Qualification Runner (`bench/README.md`, ADR-0010 L6, ADR-0011).
//!
//! Verifies authoritative outcomes before printing timing percentiles (p50/p95/p99/max).
//! Pass `--quick` for fast CI smoke runs or omit it for full 10k/50k/256x256x4 qualification scale.
#![forbid(unsafe_code)]

use std::time::Instant;

use krisix::{
    brain::{ActionDeliveryPolicy, Aggregation, InputSource, QuotaKeying, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{
        ActionFeedback, ExitReason, IntentEvent, ResourceMask, TaskStatus,
        UnhandledCompletionPolicy,
    },
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::{AgentEvent, ExtensionMandatoryItem, MandatoryLimits},
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_bench::{SampleStats, print_run_header};
use krisix_cook::{
    builder::{ActionDraft, BrainBuilder, BuiltBrain},
    htn_builder::{HtnDomainBuilder, PrimitiveDraft},
};
use krisix_crowd::prelude::*;
use krisix_htn::{
    EffectType, FactValue, PlanOutcome, PlannerLimits,
    domain::{FactCondition, FactEffect, FactEffectOp},
    planner::{HtnPlanner, ReplanMode, StepCommitOutcome},
};
use krisix_spatial::{
    EqsStatus, FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsGenerator, EqsPool, EqsRequest, EqsRestartPolicy},
    flow::{FlowConfig, FlowField, FlowNext, FlowPortal, FlowStatus},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, FloorPortal, GridConfig},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

static B1_CANDS: [Candidate; 4] = [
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

#[inline]
fn target_salt(target: TargetKey) -> u64 {
    match target {
        TargetKey::None => 0,
        TargetKey::Slot(SlotId(s)) => u64::from(s),
        TargetKey::Entity(e) => e,
        TargetKey::Cell(_) | TargetKey::Positioned { .. } => {
            let mut h = krisix::snapshot::CanonicalHasher::new(b"bench.target");
            h.update_target_key(target);
            u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
        }
    }
}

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
        let tid = target_salt(target);
        let mix = agent.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ tid.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ u64::from(input.0).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ self.tick.wrapping_mul(0x517C_C1B7_2722_0A95);
        let raw = ((mix >> 48) as f32) / 65535.0;
        NormalizedScore::try_new(raw)
    }

    #[inline]
    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&B1_CANDS)
    }
}

struct BatchBenchWorld {
    tick: u64,
}

impl WorldView for BatchBenchWorld {
    #[inline]
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        BenchWorld { tick: self.tick }.read_input(agent, target, input)
    }

    #[inline]
    fn read_input_batch(
        &self,
        agent: AgentId,
        targets: &[TargetKey],
        input: InputKey,
        out: &mut [f32],
    ) -> Result<(), KrisixError> {
        let n = targets.len();
        if out.len() < n {
            return Err(KrisixError::CapacityExceeded);
        }
        let base = agent.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ u64::from(input.0).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ self.tick.wrapping_mul(0x517C_C1B7_2722_0A95);
        let mut offset = 0usize;
        while offset < n {
            let chunk_n = (n - offset).min(8);
            let mut hi = [0u32; 8];
            for i in 0..chunk_n {
                let tid = target_salt(targets[offset + i]);
                let mix = base ^ tid.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                hi[i] = (mix >> 48) as u32;
            }
            for i in 0..chunk_n {
                out[offset + i] = (hi[i] as f32) / 65535.0;
            }
            offset += chunk_n;
        }
        Ok(())
    }

    #[inline]
    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&B1_CANDS)
    }
}

fn build_b1_brain(optimize_order: bool) -> BuiltBrain {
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
    if optimize_order {
        b.optimize_scope_action_order();
    }
    b.build().unwrap()
}

fn bench_b1_b2(quick: bool) {
    let agents = if quick { 1_000 } else { 10_000 };
    let ticks = if quick { 6 } else { 15 };
    let built = build_b1_brain(false);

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

    let mut nanos = Vec::with_capacity(ticks);
    let mut exh_ns = Vec::with_capacity(ticks);
    let mut plan_ns = Vec::with_capacity(ticks);
    let mut batch_ns = Vec::with_capacity(ticks);
    let mut prep_ns = Vec::with_capacity(ticks);
    let mut pub_ns = Vec::with_capacity(ticks);
    let mut total_events = 0usize;
    for t in 0..=(ticks as u64) {
        let w = BenchWorld { tick: t };
        let t0 = Instant::now();
        let plan = k_pruned
            .plan_tick(&w, Tick(t), agents as u32, false)
            .unwrap();
        let t1 = Instant::now();
        b_pruned.clear(false);
        k_pruned
            .run_batch(
                &plan,
                0..plan.work_count,
                &w,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut b_pruned,
            )
            .unwrap();
        let t2 = Instant::now();
        let prepared = k_pruned
            .prepare_commit(&plan, std::slice::from_ref(&b_pruned))
            .unwrap();
        let t3 = Instant::now();
        let rep = k_pruned.publish_commit(prepared, &mut trace, None);
        let t4 = Instant::now();
        if t != 0 {
            nanos.push(t4.duration_since(t0).as_nanos() as u64);
            plan_ns.push(t1.duration_since(t0).as_nanos() as u64);
            batch_ns.push(t2.duration_since(t1).as_nanos() as u64);
            prep_ns.push(t3.duration_since(t2).as_nanos() as u64);
            pub_ns.push(t4.duration_since(t3).as_nanos() as u64);
            total_events += rep.event_count;
        }
        let te0 = Instant::now();
        k_exh
            .tick_all(
                &w,
                Tick(t),
                agents as u32,
                SimdMode::Auto,
                ScoringMode::Exhaustive,
                &mut b_exh,
                &mut trace,
                None,
            )
            .unwrap();
        if t != 0 {
            exh_ns.push(te0.elapsed().as_nanos() as u64);
        }
        assert_eq!(k_pruned.committed_slots().len(), agents * 2);
        assert_eq!(
            k_pruned.committed_slots(),
            k_exh.committed_slots(),
            "B1/B2 winners at tick {t}"
        );
        assert_eq!(
            k_pruned.committed_events(),
            k_exh.committed_events(),
            "B1/B2 edges at tick {t}"
        );
        assert_eq!(
            k_pruned.canonical_digest(),
            k_exh.canonical_digest(),
            "B1/B2 state at tick {t}"
        );
    }
    let st = SampleStats::from_nanos(&nanos);
    let st_exh = SampleStats::from_nanos(&exh_ns);
    let st_plan = SampleStats::from_nanos(&plan_ns);
    let st_batch = SampleStats::from_nanos(&batch_ns);
    let st_prep = SampleStats::from_nanos(&prep_ns);
    let st_pub = SampleStats::from_nanos(&pub_ns);
    let us = |ns: u64| ns as f64 / 1_000.0;
    let safe_us = |v: f64| if v > 0.001 { v } else { 0.001 };
    let total_p50 = safe_us(us(st.p50_ns));
    println!(
        "[B1/B2] agents={agents} 8actx4tgtx4axis Pruned==Exhaustive=OK events={total_events} | {}",
        st.fmt_us()
    );
    println!(
        "  [stages p50] plan={:.1}us ({:.1}%) | run_batch={:.1}us ({:.1}%) | prepare={:.1}us ({:.1}%) | publish={:.1}us ({:.1}%) | exhaustive={:.1}us ({:.2}x pruned speedup)",
        us(st_plan.p50_ns),
        100.0 * us(st_plan.p50_ns) / total_p50,
        us(st_batch.p50_ns),
        100.0 * us(st_batch.p50_ns) / total_p50,
        us(st_prep.p50_ns),
        100.0 * us(st_prep.p50_ns) / total_p50,
        us(st_pub.p50_ns),
        100.0 * us(st_pub.p50_ns) / total_p50,
        us(st_exh.p50_ns),
        us(st_exh.p50_ns) / total_p50,
    );

    // Offline `BrainBuilder::optimize_scope_action_order()` pruning impact (exact same winners/events).
    let built_opt = build_b1_brain(true);
    let mut k_opt = Kernel::new_owned(&built_opt.brain, KernelConfig::uniform(agents, 64)).unwrap();
    for i in 1..=agents as u64 {
        k_opt.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
    }
    let mut b_opt = BatchOutput::new_owned(agents * 2 + 16, agents * 2 + 16, false);
    let mut opt_ns = Vec::with_capacity(ticks);
    for t in 0..=(ticks as u64) {
        let w = BenchWorld { tick: t };
        let t0 = Instant::now();
        let _ = k_opt
            .tick_all(
                &w,
                Tick(t),
                agents as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut b_opt,
                &mut trace,
                None,
            )
            .unwrap();
        if t != 0 {
            opt_ns.push(t0.elapsed().as_nanos() as u64);
        }
    }
    assert_eq!(
        k_opt.committed_slots(),
        k_pruned.committed_slots(),
        "optimize_scope_action_order winners mismatch"
    );
    assert_eq!(
        k_opt.committed_events(),
        k_pruned.committed_events(),
        "optimize_scope_action_order events mismatch"
    );
    let st_opt = SampleStats::from_nanos(&opt_ns);
    println!(
        "  [action-order opt] optimize_scope_action_order() winners==default=OK | {} ({:.2}x vs default, {:.2}x vs exhaustive)",
        st_opt.fmt_us(),
        total_p50 / safe_us(us(st_opt.p50_ns)),
        us(st_exh.p50_ns) / safe_us(us(st_opt.p50_ns)),
    );

    // Phase 2 `WorldView::read_input_batch` (bit-exact digest parity vs scalar `BenchWorld`).
    let mut k_bw = Kernel::new_owned(&built.brain, KernelConfig::uniform(agents, 64)).unwrap();
    let mut k_bw_opt =
        Kernel::new_owned(&built_opt.brain, KernelConfig::uniform(agents, 64)).unwrap();
    for i in 1..=agents as u64 {
        k_bw.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
        k_bw_opt
            .spawn_agent(AgentId(i), PhaseSlot(i as u32))
            .unwrap();
    }
    let mut b_bw = BatchOutput::new_owned(agents * 2 + 16, agents * 2 + 16, false);
    let mut bw_ns = Vec::with_capacity(ticks);
    let mut bw_batch_ns = Vec::with_capacity(ticks);
    let mut bw_opt_ns = Vec::with_capacity(ticks);
    for t in 0..=(ticks as u64) {
        let w = BatchBenchWorld { tick: t };
        let t0 = Instant::now();
        let plan = k_bw.plan_tick(&w, Tick(t), agents as u32, false).unwrap();
        let tb0 = Instant::now();
        b_bw.clear(false);
        k_bw.run_batch(
            &plan,
            0..plan.work_count,
            &w,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut b_bw,
        )
        .unwrap();
        let tb1 = Instant::now();
        let prepared = k_bw
            .prepare_commit(&plan, std::slice::from_ref(&b_bw))
            .unwrap();
        let _ = k_bw.publish_commit(prepared, &mut trace, None);
        let t_end = Instant::now();

        let to0 = Instant::now();
        let _ = k_bw_opt
            .tick_all(
                &w,
                Tick(t),
                agents as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut b_bw,
                &mut trace,
                None,
            )
            .unwrap();
        let to1 = Instant::now();
        if t != 0 {
            bw_ns.push(t_end.duration_since(t0).as_nanos() as u64);
            bw_batch_ns.push(tb1.duration_since(tb0).as_nanos() as u64);
            bw_opt_ns.push(to1.duration_since(to0).as_nanos() as u64);
        }
    }
    assert_eq!(
        k_bw.canonical_digest(),
        k_pruned.canonical_digest(),
        "read_input_batch digest mismatch vs scalar BenchWorld"
    );
    assert_eq!(
        k_bw_opt.committed_slots(),
        k_pruned.committed_slots(),
        "read_input_batch + optimize_scope_action_order winners mismatch"
    );
    let st_bw = SampleStats::from_nanos(&bw_ns);
    let st_bw_bat = SampleStats::from_nanos(&bw_batch_ns);
    let st_bw_opt = SampleStats::from_nanos(&bw_opt_ns);
    println!(
        "  [read_input_batch] digest==scalar=OK | default {} (run_batch p50={:.1}us, {:.2}x vs scalar) | +action-order {}",
        st_bw.fmt_us(),
        us(st_bw_bat.p50_ns),
        total_p50 / safe_us(us(st_bw.p50_ns)),
        st_bw_opt.fmt_us(),
    );

    // Multi-core worker scaling (`1 / 2 / 4 / 8` scoped worker threads, bit-exact digest parity).
    let scale_ticks = if quick { 4 } else { 10 };
    let mut ref_digest = None;
    let mut base_total_us = 0.0_f64;
    let mut base_batch_us = 0.0_f64;
    println!("  [worker scaling (read_input_batch)] agents={agents} ticks={scale_ticks}:");
    for &workers in &[1usize, 2, 4, 8] {
        let mut kw = Kernel::new_owned(&built.brain, KernelConfig::uniform(agents, 64)).unwrap();
        for i in 1..=agents as u64 {
            kw.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
        }
        let per_worker_cap = (agents / workers + 2) * 2 + 16;
        let mut batches: Vec<BatchOutput<'static>> = (0..workers)
            .map(|_| BatchOutput::new_owned(per_worker_cap, 0, false))
            .collect();
        let mut s_total_ns = Vec::with_capacity(scale_ticks);
        let mut s_batch_ns = Vec::with_capacity(scale_ticks);
        for t in 0..=(scale_ticks as u64) {
            let w = BatchBenchWorld { tick: t };
            let t0 = Instant::now();
            let plan = kw.plan_tick(&w, Tick(t), agents as u32, false).unwrap();
            let tb0 = Instant::now();
            if workers == 1 {
                batches[0].clear(false);
                kw.run_batch(
                    &plan,
                    0..plan.work_count,
                    &w,
                    SimdMode::Auto,
                    ScoringMode::Pruned,
                    &mut batches[0],
                )
                .unwrap();
            } else {
                let k_ref = &kw;
                let w_ref = &w;
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for (wi, batch) in batches.iter_mut().enumerate() {
                        batch.clear(false);
                        let range = plan.worker_range(wi, workers);
                        handles.push(scope.spawn(move || {
                            let _guard = DeterministicFpGuard::enter();
                            k_ref.run_batch(
                                &plan,
                                range,
                                w_ref,
                                SimdMode::Auto,
                                ScoringMode::Pruned,
                                batch,
                            )
                        }));
                    }
                    for h in handles {
                        h.join().unwrap().unwrap();
                    }
                });
            }
            let tb1 = Instant::now();
            let prepared = kw.prepare_commit(&plan, &batches).unwrap();
            let _ = kw.publish_commit(prepared, &mut trace, None);
            let t_end = Instant::now();
            if t != 0 {
                s_total_ns.push(t_end.duration_since(t0).as_nanos() as u64);
                s_batch_ns.push(tb1.duration_since(tb0).as_nanos() as u64);
            }
        }
        let d = kw.canonical_digest();
        match ref_digest {
            None => ref_digest = Some(d),
            Some(expected) => {
                assert_eq!(
                    d, expected,
                    "worker scaling digest mismatch for workers={workers}"
                );
            }
        }
        let st_tot = SampleStats::from_nanos(&s_total_ns);
        let st_bat = SampleStats::from_nanos(&s_batch_ns);
        let tot_us = us(st_tot.p50_ns);
        let bat_us = us(st_bat.p50_ns);
        if workers == 1 {
            base_total_us = safe_us(tot_us);
            base_batch_us = safe_us(bat_us);
        }
        println!(
            "    workers={workers}: total p50={tot_us:.1}us ({:.2}x) | run_batch p50={bat_us:.1}us ({:.2}x) | digest=OK",
            base_total_us / safe_us(tot_us),
            base_batch_us / safe_us(bat_us),
        );
    }
}

fn bench_b3_b4(quick: bool) {
    let built = build_b1_brain(false);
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
            assert_eq!(k.committed_slots().len(), active * 2);
            assert!(
                k.committed_slots()
                    .iter()
                    .all(|slot| slot.key.agent.0 <= active as u64)
            );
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
    let pool = b.add_quota_pool("q", 512, QuotaKeying::Global);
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
    // Tick 0 admits 64 executions (due deadlines + expiring leases at tick 2).
    let _ = k
        .tick_all(
            &BenchWorld { tick: 0 },
            Tick(0),
            64,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
    assert_eq!(k.live_leases(), 64);
    for i in 0..32 {
        let key = k.committed_slots()[i].key;
        k.push_feedback(ActionFeedback {
            key,
            status: TaskStatus::Success,
        })
        .unwrap();
    }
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
    let at_capacity = k.canonical_digest();
    assert_eq!(
        k.push_event(AgentEvent {
            agent: AgentId(999),
            event_code: 1,
        }),
        Err(KrisixError::MandatoryOverload)
    );
    assert_eq!(
        k.canonical_digest(),
        at_capacity,
        "B5 overload mutated pending work"
    );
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
    assert_eq!(rep.mandatory_count, 32 + 32 + 64 + 64 + 32);
    assert_eq!(rep.stale_feedback_count, 0);
    assert_eq!(
        k.committed_events()
            .iter()
            .filter(|ev| matches!(ev, IntentEvent::Exit(_, ExitReason::Success)))
            .count(),
        32
    );
    println!(
        "[B5] agents={agents} Optional=0 mandatory_admitted={} atomic_overload=OK time={elapsed_us:.2}us",
        rep.mandatory_count
    );
}

fn bench_b6_b7(quick: bool) {
    // B6: 32-agent squad simultaneous channel preemption + exclusive masks
    struct SquadWorld(u64);
    impl WorldView for SquadWorld {
        fn read_input(
            &self,
            _: AgentId,
            _: TargetKey,
            input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            Ok(if input == InputKey(1) && self.0 % 4 != 1 {
                NormalizedScore::ZERO
            } else {
                NormalizedScore::ONE
            })
        }
    }
    let mut b6 = BrainBuilder::new(4, 1);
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
            .max_duration(TickDelta(1))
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
    for channel in [2, 3] {
        let parallel = b6.add_action(
            &format!("support_{channel}"),
            ActionDraft::new(ChannelId(channel)).resources(ResourceMask(1 << channel)),
        );
        b6.scope_action(r6, parallel);
    }
    let built6 = b6.build().unwrap();
    let mut k6 = Kernel::new_owned(
        &built6.brain,
        KernelConfig::for_brain(&built6.brain, 32, 32),
    )
    .unwrap();
    for i in 1..=32u64 {
        k6.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
    }
    let mut batch6 = BatchOutput::new_owned(128, 128, false);
    let mut trace = NoopTrace;
    let mut nanos6 = Vec::new();
    let mut preemptions = 0;
    for t in 0..20u64 {
        let prior = std::array::from_fn::<_, 32, _>(|i| {
            k6.active_execution(AgentId(i as u64 + 1), ChannelId(0))
        });
        let t0 = Instant::now();
        let _ = k6
            .tick_all(
                &SquadWorld(t),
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
        for (i, patrol) in prior.into_iter().enumerate() {
            let agent = AgentId(i as u64 + 1);
            let mut used = ResourceMask::NONE;
            let mut active = 0;
            for channel in 0..built6.brain.num_channels() {
                if let Some(exec) = k6.active_execution(agent, ChannelId(channel)) {
                    assert!(
                        !used.intersects(exec.resources),
                        "B6 mask conflict {agent:?} at {t}"
                    );
                    used |= exec.resources;
                    active += 1;
                }
            }
            assert_eq!(active, 3);
            if t % 4 == 1 {
                let old = patrol.unwrap();
                let new = k6.active_execution(agent, ChannelId(1)).unwrap();
                assert_eq!((old.action, new.action), (a_low.0, a_high.0));
                assert!(new.priority > old.priority && old.resources.intersects(new.resources));
                let events = k6.committed_events();
                let exit =
                    IntentEvent::Exit(old.feedback_key(agent, ChannelId(0)), ExitReason::Preempted);
                let pos = events.iter().position(|ev| *ev == exit).unwrap();
                let key = new.feedback_key(agent, ChannelId(1));
                assert!(
                    events[pos + 1..]
                        .iter()
                        .any(|ev| matches!(ev, IntentEvent::Enter(slot, _) if slot.key == key))
                );
                preemptions += 1;
            }
        }
    }
    assert!(preemptions > 0);
    println!(
        "[B6] 32-agent preemptions={preemptions} mask_exclusive=OK | {}",
        SampleStats::from_nanos(&nanos6).fmt_us()
    );

    // B7: Scarce quota contention (10k workers in full mode, 1k in quick)
    let workers = if quick { 1_000 } else { 10_000 };
    let mut b7 = BrainBuilder::new(1, 1);
    let pool = b7.add_quota_pool("mine", 16, QuotaKeying::Global);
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
        assert_eq!(k7.live_leases(), 16);
        assert_eq!(rep.quotas_granted + rep.quotas_renewed, 16);
        assert!(rep.quotas_denied > 0);
        granted += u64::from(rep.quotas_granted);
        renewed += u64::from(rep.quotas_renewed);
    }
    assert!(granted > 16 && renewed > 0);
    println!(
        "[B7] workers={workers} cap=16 granted={granted} renewed={renewed} | {}",
        SampleStats::from_nanos(&nanos7).fmt_us()
    );
}

fn ring_graph(n_nodes: usize) -> TacticalGraphField<'static> {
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
    TacticalGraphField::new_owned(
        GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::DirtyEvent,
            diffusion: 0.4,
            decay: 0.05,
            layer_params: Default::default(),
        },
        &nodes,
        &ro,
        &ci,
        &ew,
    )
    .unwrap()
}

fn bench_b8_b9(quick: bool) {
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
        layer_params: Default::default(),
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
        assert_eq!(
            worked as usize,
            cfg.total_cells_per_layer().unwrap() * usize::from(cfg.layers)
        );
        assert_eq!(
            g_scalar
                .step_slice(Tick(tick), u32::MAX, SimdMode::Scalar4)
                .unwrap(),
            worked
        );
        g_scalar.commit(Tick(tick + 1)).unwrap();
        assert_eq!(
            g_open.canonical_digest(),
            g_scalar.canonical_digest(),
            "B8 sweep {s}"
        );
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
    let from = g_mask.local_to_cell(0, 0, 0).unwrap();
    let to = g_mask.local_to_cell(1, 0, 0).unwrap();
    g_mask
        .add_portal(FloorPortal {
            from,
            to,
            weight: NormalizedScore::try_new(0.8).unwrap(),
        })
        .unwrap();
    g_mask
        .fill_open_layer(0, UtilityValue::try_new(3.5).unwrap())
        .unwrap();
    // Isolate the portal transfer on layer 1 while layer 0 stays uniform.
    g_mask
        .set_cell(1, from, UtilityValue::try_new(10.0).unwrap())
        .unwrap();
    let worked = g_mask
        .step_slice(Tick(0), u32::MAX, SimdMode::Auto)
        .unwrap();
    assert!(worked > 0);
    let pm = g_mask.prepare_commit(Tick(1)).unwrap();
    g_mask.publish_commit(pm);
    assert_eq!(
        g_mask.sample(0, wall_cell).unwrap().value,
        UtilityValue::ZERO
    );

    assert_eq!(g_mask.sample(1, to).unwrap().value.get(), 0.95);
    let seam = g_mask.local_to_cell(0, 1, usize::from(cs)).unwrap();
    let uniform = 3.5 * 0.95f32;
    for x in [usize::from(cs) - 1, usize::from(cs)] {
        let cell = g_mask.local_to_cell(0, 1, x).unwrap();
        assert_eq!(g_mask.sample(0, cell).unwrap().value.get(), uniform);
    }
    g_mask.shift_origin(1, 0).unwrap();
    assert_eq!(g_mask.sample(0, seam).unwrap().value.get(), uniform);
    assert!(g_mask.sample(0, wall_cell).is_none());

    // One directed ring sweep has only two nonzero outputs.
    let n_nodes = 256usize;
    let mut graph = ring_graph(n_nodes);
    graph
        .set_node_value(0, 0, UtilityValue::try_new(10.0).unwrap())
        .unwrap();
    assert_eq!(graph.step_slice(Tick(0), u32::MAX).unwrap(), n_nodes as u32);
    graph.commit(Tick(1)).unwrap();
    for node in 0..n_nodes {
        let value = match node {
            0 => 6.0,
            255 => 4.0,
            _ => 0.0,
        };
        assert_eq!(
            graph.sample_node(0, node).unwrap().value.get(),
            value * 0.95f32
        );
    }
    bench_b10(graph);
}

fn bench_b10(mut graph: TacticalGraphField<'_>) {
    // 64 concurrent EQS queries x 256 candidates at 2,048 candidates/tick.
    let mut eqs = EqsPool::new_owned(64, 4).unwrap();
    let mut qids = Vec::with_capacity(64);
    for q in 0..64u64 {
        let id = eqs
            .submit(
                EqsRequest {
                    query_tag: 0,
                    generator: EqsGenerator::FullSource,
                    agent: AgentId(q + 1),
                    top_k: 4,
                    restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                    timeout: TickDelta(16),
                },
                graph.source_stamp(),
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
        let (scored, expired) = eqs
            .step_queries(
                Tick(t),
                2_048,
                &graph,
                |ctx, tgt| {
                    let s = (((target_salt(tgt) ^ ctx.agent.0.wrapping_mul(17)) % 97) + 1) as f32
                        / 100.0;
                    UtilityValue::try_new(s).ok()
                },
                &mut wakes,
            )
            .unwrap();
        nanos10.push(t0.elapsed().as_nanos() as u64);
        assert_eq!((scored, expired), (2_048, 0));
    }
    for &id in &qids {
        assert!(eqs.ready_results(id, Tick(7)).is_none());
        let top = eqs.ready_results(id, Tick(8)).unwrap();
        assert_eq!(top.len(), 4);
        assert_eq!(
            eqs.revalidate_best(id, Tick(8), graph.source_stamp(), |target| target
                != top[0].target),
            Some(top[1])
        );
    }
    // Even a completed ranking must fail live revalidation on a new revision.
    graph.set_node_blocked(0, true).unwrap();
    for id in qids {
        assert!(
            eqs.revalidate_best(id, Tick(8), graph.source_stamp(), |_| true)
                .is_none()
        );
        assert!(eqs.release(id));
    }
    let request = |agent, restart_policy, timeout| EqsRequest {
        query_tag: 0,
        generator: EqsGenerator::FullSource,
        agent: AgentId(agent),
        top_k: 4,
        restart_policy,
        timeout: TickDelta(timeout),
    };
    let stamp = graph.source_stamp();
    let fail = eqs
        .submit(
            request(1, EqsRestartPolicy::FailOnChange, 8),
            stamp,
            Tick(8),
        )
        .unwrap();
    let restart = eqs
        .submit(
            request(2, EqsRestartPolicy::RestartOnChange { max_restarts: 1 }, 8),
            stamp,
            Tick(8),
        )
        .unwrap();
    let timeout = eqs
        .submit(
            request(3, EqsRestartPolicy::FailOnChange, 1),
            stamp,
            Tick(8),
        )
        .unwrap();
    let score = |_, _| Some(UtilityValue::try_new(1.0).unwrap());
    assert_eq!(
        eqs.step_queries(Tick(8), 96, &graph, score, &mut wakes)
            .unwrap(),
        (96, 0)
    );
    for id in [fail, restart, timeout] {
        let state = eqs.query_state(id).unwrap();
        assert_eq!((state.cursor, state.top_k_len), (32, 4));
    }
    graph.set_node_blocked(1, true).unwrap();
    assert_ne!(stamp, graph.source_stamp());
    assert_eq!(
        eqs.step_queries(Tick(9), 0, &graph, score, &mut wakes)
            .unwrap(),
        (0, 1)
    );
    assert_eq!(wakes[0].agent, AgentId(3));
    let state = eqs.query_state(restart).unwrap();
    assert_eq!(state.status, EqsStatus::InProgress);
    assert_eq!(state.source_stamp(), graph.source_stamp());
    assert_eq!(
        (
            state.cursor,
            state.top_k_len,
            state.restarts_used,
            state.deadline
        ),
        (0, 0, 1, Tick(16))
    );
    for id in [fail, timeout] {
        assert_eq!(eqs.status_at(id, Tick(9)), Some(EqsStatus::Stale));
    }
    assert_eq!(
        eqs.step_queries(Tick(10), 16, &graph, score, &mut wakes)
            .unwrap(),
        (16, 0)
    );
    graph.set_node_blocked(2, true).unwrap();
    assert_eq!(
        eqs.step_queries(Tick(11), 256, &graph, score, &mut wakes)
            .unwrap(),
        (0, 0)
    );
    for id in [fail, restart, timeout] {
        assert_eq!(eqs.query_state(id).unwrap().status, EqsStatus::Stale);
        assert!(eqs.ready_results(id, Tick(12)).is_none());
        assert!(
            eqs.revalidate_best(id, Tick(12), graph.source_stamp(), |_| true)
                .is_none()
        );
    }
    println!(
        "[B9/B10] wall_zero=OK 64x256_EQS F+1_visibility=OK restart_cap=OK fail_on_change=OK timeout=OK | {}",
        SampleStats::from_nanos(&nanos10).fmt_us()
    );
}

fn bench_b11_b12(quick: bool) {
    // B11: 32 HTN planners x 64 expansions/tick with repeated backtracking across slices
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
    hb.add_method(root, [], [branch; 24]).unwrap();
    hb.add_method(branch, [], [dead]).unwrap(); // always fails -> forces backtracking!
    hb.add_method(branch, [], [step]).unwrap();
    let h_built = hb.build().unwrap();
    let h_dom = h_built.domain();
    let h_lim = PlannerLimits {
        max_depth: 8,
        max_frames: 32,
        max_facts: 8,
        max_expansions: 128,
        max_plan_steps: 32,
        max_undo_entries: 32,
    };
    let mut planners: Vec<HtnPlanner<'_, 'static>> = (1..=32u64)
        .map(|i| HtnPlanner::new_owned(h_dom, h_lim, AgentId(i)).unwrap())
        .collect();
    let mut nanos11 = Vec::new();
    let mut ready_count = 0;
    let mut resumptions = 0;
    for t in 0..10u64 {
        let t0 = Instant::now();
        for p in &mut planners {
            if !p.is_search_active() {
                p.cancel_plan();
                p.begin_plan(root.0, Tick(t), TickDelta(5), ReplanMode::Replace)
                    .unwrap();
            }
            let before = p.expansions_used();
            let (outcome, wake) = p.step_plan(Tick(t), 64);
            assert!(wake.is_none());
            assert!(p.expansions_used() > before);
            p.commit(Tick(t), StepCommitOutcome::None).unwrap();
            assert!(p.current_step().is_none(), "B11 published on F");
            match outcome {
                PlanOutcome::BudgetExhausted => {
                    assert!(p.is_search_active());
                    assert_eq!(p.expansions_used() - before, 64);
                    resumptions += 1;
                }
                PlanOutcome::Ready => {
                    assert!(p.has_staged_plan());
                    p.commit(Tick(t + 1), StepCommitOutcome::None).unwrap();
                    assert!(!p.has_staged_plan());
                    assert_eq!(p.active_plan().len(), 24);
                    assert!(p.active_plan().iter().all(|s| s.task == step.0));
                    assert_eq!(p.current_step().unwrap().task, step.0);
                    ready_count += 1;
                }
                other => panic!("unexpected B11 outcome {other:?} for {:?}", p.agent()),
            }
        }
        nanos11.push(t0.elapsed().as_nanos() as u64);
    }
    assert!(ready_count > 0);
    assert_eq!(ready_count, planners.len() * 5);
    assert_eq!(resumptions, ready_count);
    assert!(
        planners
            .iter()
            .all(|p| p.current_step().is_some() && !p.is_search_active())
    );
    println!(
        "[B11] 32 HTN planners x 64 exp/tick ready_count={ready_count} resumptions={resumptions} F+1=OK | {}",
        SampleStats::from_nanos(&nanos11).fmt_us()
    );

    // B12: Full colony simulation with 8-frame rollback bursts (timed as 1 restore + 8 replays + 8 captures!)
    let agents = if quick { 64 } else { 256 };
    let built = build_b1_brain(false);
    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(agents, 64)).unwrap();
    for i in 1..=(agents as u64) {
        k.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
    }
    let grid = ChunkedGridField::new_owned(GridConfig {
        chunk_size: 8,
        chunks_x: 2,
        chunks_y: 2,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layer_params: Default::default(),
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        // Live double buffer and room for all ten retained versions.
        tile_pool_pages: 8 * 11,
    })
    .unwrap();
    let mut colony = Colony {
        core: k,
        grid,
        graph: ring_graph(16),
        eqs: EqsPool::new_owned(10, 2).unwrap(),
        htn: HtnPlanner::new_owned(h_dom, h_lim, AgentId(1)).unwrap(),
    };
    let mut batch = colony.core.alloc_batch_output(false);
    let mut ring: Vec<_> = (0..10)
        .map(|_| ColonySnapshot {
            core: colony.core.alloc_snapshot(),
            grid: colony.grid.alloc_snapshot(),
            graph: colony.graph.alloc_snapshot(),
            eqs: colony.eqs.alloc_snapshot(),
            htn: colony.htn.alloc_snapshot(),
        })
        .collect();
    let advance = |c: &mut Colony<'_>, t: u64, batch: &mut BatchOutput<'_>| {
        let tick = Tick(t);
        c.grid.commit(tick).unwrap();
        let cell = c.grid.local_to_cell(0, 0, t as usize).unwrap();
        c.grid
            .splat_stamp(0, cell, 1, UtilityValue::try_new(t as f32 + 1.0).unwrap())
            .unwrap();
        c.graph
            .set_node_value(0, t as usize, c.grid.sample(0, cell).unwrap().value)
            .unwrap();
        assert!(c.grid.step_slice(tick, u32::MAX, SimdMode::Auto).unwrap() > 0);
        c.eqs
            .submit(
                EqsRequest {
                    query_tag: 0,
                    generator: EqsGenerator::FullSource,
                    agent: AgentId(t + 1),
                    top_k: 2,
                    restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 1 },
                    timeout: TickDelta(16),
                },
                c.graph.source_stamp(),
                tick,
            )
            .unwrap();
        let (scored, wakes) = c
            .eqs
            .step_queries(
                tick,
                8,
                &c.graph,
                |_, target| c.graph.sample_target(0, target).map(|sample| sample.value),
                &mut [ExtensionMandatoryItem::default(); 10],
            )
            .unwrap();
        assert_eq!((scored, wakes), (8, 0));
        c.htn.commit(tick, StepCommitOutcome::None).unwrap();
        c.htn
            .set_fact(f_depth.0, FactValue::Integer(c.eqs.active_count() as i32))
            .unwrap();
        c.htn
            .begin_plan(root.0, tick, TickDelta(5), ReplanMode::Replace)
            .unwrap();
        assert_eq!(c.htn.step_plan(tick, 128).0, PlanOutcome::Ready);
        c.core
            .tick_all(
                &BenchWorld { tick: t },
                tick,
                agents as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                batch,
                &mut NoopTrace,
                None,
            )
            .unwrap();
    };
    let mut capture_nanos = Vec::with_capacity(ring.len());
    let mut history = [[[0; 32]; 5]; 10];
    for (t, slot) in ring.iter_mut().enumerate() {
        advance(&mut colony, t as u64, &mut batch);
        let start = Instant::now();
        colony.capture(slot);
        capture_nanos.push(start.elapsed().as_nanos() as u64);
        history[t] = colony.digests();
    }
    let anchor = history[1];
    let expected_end = history[9];
    assert!(
        anchor.iter().zip(expected_end).all(|(a, end)| *a != end),
        "B12 inactive subsystem"
    );
    let burst_reps = if quick { 5 } else { 15 };
    let mut burst_nanos = Vec::with_capacity(burst_reps);
    let mut restore_nanos = Vec::with_capacity(burst_reps);
    for _ in 0..burst_reps {
        let start = Instant::now();
        colony.restore(&ring[1]);
        let restore = start.elapsed();
        for (t, slot) in ring.iter_mut().enumerate().skip(2) {
            advance(&mut colony, t as u64, &mut batch);
            colony.capture(slot);
        }
        burst_nanos.push(start.elapsed().as_nanos() as u64);
        restore_nanos.push(restore.as_nanos() as u64);
        assert_eq!(
            colony.digests(),
            expected_end,
            "B12 Core/Grid/Graph/EQS/HTN replay diverged"
        );
    }
    // Validate every captured frame outside the burst timer.
    for (t, slot) in ring.iter().enumerate().skip(1) {
        colony.restore(slot);
        assert_eq!(colony.digests(), history[t], "B12 restored frame {t}");
    }
    for slot in &mut ring {
        colony.grid.recycle(&mut slot.grid).unwrap();
    }
    println!(
        "[B12/D5] agents={agents} Core+Grid+Graph+EQS+HTN 8-frame rollback burst (1 restore + 8 ticks + 8 captures) bit-exact=OK capture_p99={:.2}us restore_p99={:.2}us | {}",
        SampleStats::from_nanos(&capture_nanos).p99_ns as f64 / 1000.0,
        SampleStats::from_nanos(&restore_nanos).p99_ns as f64 / 1000.0,
        SampleStats::from_nanos(&burst_nanos).fmt_us()
    );
}

struct Colony<'a> {
    core: Kernel<'a, 'static>,
    grid: ChunkedGridField<'static>,
    graph: TacticalGraphField<'static>,
    eqs: EqsPool<'static>,
    htn: HtnPlanner<'a, 'static>,
}

struct ColonySnapshot {
    core: krisix::snapshot::KrisixSnapshot<'static>,
    grid: krisix_spatial::grid::GridSnapshot<'static>,
    graph: krisix_spatial::graph::GraphSnapshot<'static>,
    eqs: krisix_spatial::eqs::EqsSnapshot<'static>,
    htn: krisix_htn::planner::HtnSnapshot<'static>,
}

impl Colony<'_> {
    fn capture(&mut self, slot: &mut ColonySnapshot) {
        self.core.capture(&mut slot.core).unwrap();
        self.grid.capture(&mut slot.grid).unwrap();
        self.graph.capture(&mut slot.graph).unwrap();
        self.eqs.capture(&mut slot.eqs).unwrap();
        self.htn.capture(&mut slot.htn).unwrap();
    }

    fn restore(&mut self, slot: &ColonySnapshot) {
        let core = self.core.prepare_restore(&slot.core).unwrap();
        let grid = self.grid.prepare_restore(&slot.grid).unwrap();
        let graph = self.graph.prepare_restore(&slot.graph).unwrap();
        let eqs = self.eqs.prepare_restore(&slot.eqs).unwrap();
        let htn = self
            .htn
            .prepare_restore_with_kernel(&slot.htn, &core)
            .unwrap();
        self.core.publish_restore(core);
        self.grid.publish_restore(grid);
        self.graph.publish_restore(graph);
        self.eqs.publish_restore(eqs);
        self.htn.publish_restore(htn);
    }

    fn digests(&self) -> [[u8; 32]; 5] {
        [
            self.core.canonical_digest(),
            self.grid.canonical_digest(),
            self.graph.canonical_digest(),
            self.eqs.canonical_digest(),
            self.htn.canonical_digest(),
        ]
    }
}

fn bench_b13_flow_field(quick: bool) {
    let chunks_side = if quick { 4u16 } else { 16u16 }; // 64x64 quick vs 256x256 full
    let floors = 2u8;
    let total_tiles = usize::from(chunks_side) * usize::from(chunks_side) * usize::from(floors);
    let cfg = FlowConfig {
        chunk_size: 16,
        chunks_x: chunks_side,
        chunks_y: chunks_side,
        floors,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        max_goals: 8,
        max_portals: 16,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: total_tiles * 6,
    };
    let mut flow = FlowField::new_owned(cfg).unwrap();
    let side = cfg.width();

    // Build siege rampart wall across floor 0 with a breachable gate and two ramp portals to floor 1.
    let wall_y = side / 2;
    for x in 0..side {
        if x != side / 2 && x != side / 2 + 1 {
            let cell = flow.local_to_cell(0, wall_y, x).unwrap();
            flow.set_traversal_cost(cell, 0).unwrap();
        }
    }
    for x in (side / 4)..(3 * side / 4) {
        let mud = flow.local_to_cell(0, wall_y - 2, x).unwrap();
        flow.set_traversal_cost(mud, 4).unwrap();
    }
    let goal0 = flow.local_to_cell(1, side - 2, side / 2).unwrap();
    flow.set_goal(goal0).unwrap();
    for p_x in [side / 4, 3 * side / 4] {
        let from = flow.local_to_cell(0, wall_y + 1, p_x).unwrap();
        let to = flow.local_to_cell(1, wall_y + 1, p_x).unwrap();
        flow.add_portal(FlowPortal {
            from,
            to,
            cost: core::num::NonZeroU16::new(18).unwrap(),
        })
        .unwrap();
    }

    // Measure full reverse-Dijkstra pass + F+1 publish across repeated siege gate toggles.
    let reps = if quick { 3 } else { 6 };
    let mut solve_nanos = Vec::with_capacity(reps);
    let mut batch_nanos = Vec::with_capacity(reps);
    let gate_cell = flow.local_to_cell(0, wall_y, side / 2).unwrap();
    let sample_cells: Vec<CellKey> = (0..1024usize)
        .map(|i| {
            flow.local_to_cell(i % 2, (i * 17) % side, (i * 31) % side)
                .unwrap()
        })
        .collect();
    let mut sample_out = vec![None; sample_cells.len()];

    for r in 0..reps {
        let cost = if r % 2 == 0 { 1 } else { 3 };
        flow.set_traversal_cost(gate_cell, cost).unwrap();
        let t_solve = Tick((r as u64) * 2);
        let t0 = Instant::now();
        let step = flow.step_slice(t_solve, u32::MAX).unwrap();
        solve_nanos.push(t0.elapsed().as_nanos() as u64);
        assert_eq!(step.status, FlowStatus::StagedForNextTick);
        let p_same = flow.prepare_commit(t_solve).unwrap();
        assert!(!flow.publish_commit(p_same));
        let p_next = flow.prepare_commit(Tick(t_solve.0 + 1)).unwrap();
        assert!(flow.publish_commit(p_next));

        let tb0 = Instant::now();
        flow.sample_flow_batch(&sample_cells, &mut sample_out)
            .unwrap();
        batch_nanos.push(tb0.elapsed().as_nanos() as u64);
        assert_eq!(flow.sample_flow(goal0).unwrap().next, FlowNext::Goal);
    }

    // Verify mid-slice snapshot + breach + rollback + resume bit-exactness.
    flow.set_traversal_cost(gate_cell, 2).unwrap();
    let mut snap = flow.alloc_snapshot();
    let slice_budget = ((side * side) / 4) as u32;
    let first = flow.step_slice(Tick(100), slice_budget).unwrap();
    assert_eq!(first.status, FlowStatus::Searching);
    flow.capture(&mut snap).unwrap();
    let _ = flow.step_slice(Tick(100), u32::MAX).unwrap();
    let expected_digest = flow.canonical_digest();
    flow.set_traversal_cost(gate_cell, 0).unwrap();
    let r0 = Instant::now();
    let prep = flow.prepare_restore(&snap).unwrap();
    flow.publish_restore(prep);
    let restore_us = r0.elapsed().as_nanos() as f64 / 1000.0;
    let _ = flow.step_slice(Tick(100), u32::MAX).unwrap();
    assert_eq!(flow.canonical_digest(), expected_digest);
    flow.recycle(&mut snap).unwrap();

    println!(
        "[B13] FlowField {}x{}x{} ({} cells) full_solve={} | 1024-sample_batch={} | mid_slice_restore={restore_us:.1}us bit-exact=OK",
        side,
        side,
        floors,
        side * side * usize::from(floors),
        SampleStats::from_nanos(&solve_nanos).fmt_us(),
        SampleStats::from_nanos(&batch_nanos).fmt_us(),
    );
}

fn build_b14_crowd_config() -> CompiledCrowdConfig<'static> {
    let mut actions = Vec::with_capacity(4);
    let mut considerations = Vec::with_capacity(12);
    for a in 0..4u16 {
        let start = considerations.len() as u32;
        for ax in 0..3u16 {
            considerations.push(CrowdConsideration {
                input: InputKey(ax),
                domain_min: NormalizedScore::ZERO,
                domain_max: NormalizedScore::ONE,
                curve: match (a + ax) % 3 {
                    0 => ResponseCurve::Linear {
                        y0: NormalizedScore::ZERO,
                        y1: NormalizedScore::ONE,
                    },
                    1 => ResponseCurve::Smoothstep {
                        y0: NormalizedScore::ZERO,
                        y1: NormalizedScore::ONE,
                    },
                    _ => ResponseCurve::Polynomial {
                        exponent: 2,
                        y0: NormalizedScore::ZERO,
                        y1: NormalizedScore::ONE,
                    },
                },
            });
        }
        actions.push(CrowdActionDef {
            id: CrowdActionId(a),
            priority: 10 + a * 5,
            aggregation: if a % 2 == 0 {
                Aggregation::CompensatedProduct
            } else {
                Aggregation::Product
            },
            weight: UtilityValue::try_new(0.85 + f32::from(a) * 0.1).unwrap(),
            hysteresis_multiplier: UtilityValue::try_new(1.1).unwrap(),
            hysteresis_additive: UtilityValue::ZERO,
            considerations: krisix::brain::IndexRange::new(start, 3),
            min_commit_ticks: TickDelta(2),
            cooldown_ticks: TickDelta(1),
        });
    }
    CompiledCrowdConfig::bind_owned(OwnedCrowdConfigSpec {
        archetypes: vec![
            CrowdArchetypeDef {
                id: CrowdArchetypeId(0),
                actions: krisix::brain::IndexRange::new(0, 4),
            },
            CrowdArchetypeDef {
                id: CrowdArchetypeId(1),
                actions: krisix::brain::IndexRange::new(0, 3),
            },
        ],
        archetype_actions: vec![
            CrowdActionId(0),
            CrowdActionId(1),
            CrowdActionId(2),
            CrowdActionId(3),
        ],
        actions,
        considerations,
        lut_table: Vec::new(),
    })
    .unwrap()
}

struct BattlefieldCrowdView {
    tick: u64,
}

impl CrowdWorldView for BattlefieldCrowdView {
    #[inline]
    fn read_unit_input(
        &self,
        unit: CrowdUnitId,
        group: CrowdGroup,
        input: InputKey,
    ) -> Result<NormalizedScore, CrowdError> {
        let reg = match group {
            CrowdGroup::Independent => 0u64,
            CrowdGroup::Regiment(id) => id.0,
        };
        let mix = unit.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ reg.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ u64::from(input.0).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ self.tick.wrapping_mul(0x517C_C1B7_2722_0A95);
        NormalizedScore::try_new(((mix >> 48) as f32) / 65535.0)
            .map_err(|_| CrowdError::InvalidInput)
    }

    #[inline]
    fn read_unit_input_batch(
        &self,
        units: &[CrowdUnitId],
        group: CrowdGroup,
        input: InputKey,
        out: &mut [f32],
    ) -> Result<(), CrowdError> {
        if out.len() < units.len() {
            return Err(CrowdError::CapacityExceeded);
        }
        let reg = match group {
            CrowdGroup::Independent => 0u64,
            CrowdGroup::Regiment(id) => id.0,
        };
        let base = reg.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ u64::from(input.0).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ self.tick.wrapping_mul(0x517C_C1B7_2722_0A95);
        for (dst, &u) in out[..units.len()].iter_mut().zip(units) {
            let mix = base ^ u.0.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            *dst = ((mix >> 48) as f32) / 65535.0;
        }
        Ok(())
    }
}

fn bench_b14_total_war_crowd(quick: bool) {
    let soldiers = if quick { 5_000usize } else { 50_000usize };
    let regiments = if quick { 40usize } else { 200usize };
    let chunks_side = if quick { 4u16 } else { 16u16 };
    let ticks = if quick { 6u64 } else { 12u64 };

    let reg_brain = build_b1_brain(true);
    let crowd_cfg = build_b14_crowd_config();

    let mut reg_kernel =
        Kernel::new_owned(&reg_brain.brain, KernelConfig::uniform(regiments, 64)).unwrap();
    for r in 1..=(regiments as u64) {
        reg_kernel
            .spawn_agent(AgentId(r), PhaseSlot(r as u32))
            .unwrap();
    }
    let mut reg_batch = reg_kernel.alloc_batch_output(false);

    let grid_tiles = usize::from(chunks_side) * usize::from(chunks_side) * 4;
    let mut grid = ChunkedGridField::new_owned(GridConfig {
        chunk_size: 16,
        chunks_x: chunks_side,
        chunks_y: chunks_side,
        floors: 1,
        layers: 4,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::DirtyEvent,
        diffusion: 0.25,
        decay: 0.05,
        layer_params: Default::default(),
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: grid_tiles * 3 + 64,
    })
    .unwrap();
    let flow_tiles = usize::from(chunks_side) * usize::from(chunks_side);
    let mut flow = FlowField::new_owned(FlowConfig {
        chunk_size: 16,
        chunks_x: chunks_side,
        chunks_y: chunks_side,
        floors: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        max_goals: 4,
        max_portals: 4,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: flow_tiles * 3 + 32,
    })
    .unwrap();
    let goal = flow
        .local_to_cell(0, flow.config().height() - 1, flow.config().width() / 2)
        .unwrap();
    flow.set_goal(goal).unwrap();
    let _ = flow.step_slice(Tick(0), u32::MAX).unwrap();
    let fp = flow.prepare_commit(Tick(1)).unwrap();
    flow.publish_commit(fp);

    let wcfg = CrowdWorldConfig::new(soldiers, regiments, 10);
    let mut crowd_1t = CrowdWorld::new_owned(&crowd_cfg, wcfg).unwrap();
    let mut crowd_4t = CrowdWorld::new_owned(&crowd_cfg, wcfg).unwrap();
    let spawn_list: Vec<(CrowdUnitId, CrowdGroup, CrowdArchetypeId)> = (0..soldiers)
        .map(|i| {
            let reg_idx = (i * regiments) / soldiers;
            let reg_id = AgentId(reg_idx as u64 + 1);
            let arch = CrowdArchetypeId((reg_idx % 2) as u16);
            (
                CrowdUnitId(i as u64 + 1),
                CrowdGroup::Regiment(reg_id),
                arch,
            )
        })
        .collect();
    crowd_1t.spawn_units(&spawn_list).unwrap();
    crowd_4t.spawn_units(&spawn_list).unwrap();

    let mut out_1t = crowd_1t.alloc_batch_output(crowd_1t.page_count());
    let mut outs_4t: Vec<CrowdBatchOutput<'static>> = (0..4)
        .map(|w| {
            let pages = crowd_4t.page_count().div_ceil(4);
            let _ = w;
            crowd_4t.alloc_batch_output(pages)
        })
        .collect();

    let mut t1_nanos = Vec::with_capacity(ticks as usize);
    let mut t4_nanos = Vec::with_capacity(ticks as usize);
    let mut snap_ring: Vec<CrowdSnapshot<'static>> =
        (0..10).map(|_| crowd_4t.alloc_snapshot()).collect();
    let mut snap_capture_nanos = Vec::new();
    let mut digest_ring = [[0u8; 32]; 10];

    for t in 0..ticks {
        let now = Tick(t);
        // 1. 200 Regiments run in Core Kernel -> F+1 project orders into CrowdWorld.
        reg_kernel
            .tick_all(
                &BenchWorld { tick: t },
                now,
                regiments as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut reg_batch,
                &mut NoopTrace,
                None,
            )
            .unwrap();
        let reg_order_action = CrowdActionId((t % 4) as u16);
        let order = CrowdGroupOrder {
            action: reg_order_action,
            priority: 25,
            utility: UtilityValue::try_new(1.15).unwrap(),
        };
        let proj_reg = AgentId((t as usize % regiments) as u64 + 1);
        crowd_1t.set_group_order(proj_reg, order).unwrap();
        crowd_4t.set_group_order(proj_reg, order).unwrap();

        let view = BattlefieldCrowdView { tick: t };
        // Single-threaded baseline.
        let s0 = Instant::now();
        let rep1 = crowd_1t
            .tick_all(&view, now, SimdMode::Auto, &mut out_1t)
            .unwrap();
        t1_nanos.push(s0.elapsed().as_nanos() as u64);

        // 4-thread parallel workers with DeterministicFpGuard per worker.
        let p0 = Instant::now();
        let plan = crowd_4t.plan_tick(now).unwrap();
        std::thread::scope(|scope| {
            let crowd_ref = &crowd_4t;
            let view_ref = &view;
            for (w, out) in outs_4t.iter_mut().enumerate() {
                let range = plan.worker_range(w, 4);
                scope.spawn(move || {
                    let _fp = DeterministicFpGuard::enter();
                    crowd_ref
                        .run_batch(&plan, range, view_ref, SimdMode::Auto, out)
                        .unwrap();
                });
            }
        });
        let prep = crowd_4t.prepare_commit(&plan, &outs_4t).unwrap();
        let rep4 = crowd_4t.publish_commit(prep, &outs_4t);
        t4_nanos.push(p0.elapsed().as_nanos() as u64);

        assert_eq!(rep1, rep4);
        assert_eq!(
            crowd_1t.canonical_digest(),
            crowd_4t.canonical_digest(),
            "B14 1T vs 4T diverged at tick {t}"
        );

        // Capture rollback ring on 4T world.
        let ring_idx = t as usize;
        if ring_idx < snap_ring.len() {
            let c0 = Instant::now();
            crowd_4t.capture(&mut snap_ring[ring_idx]).unwrap();
            snap_capture_nanos.push(c0.elapsed().as_nanos() as u64);
            digest_ring[ring_idx] = crowd_4t.canonical_digest();
        }
    }

    // 500-casualty catapult volley: scattered across all pages while snapshots are retained!
    let casualties = if quick { 200usize } else { 500usize };
    let stride = soldiers / casualties;
    let casualty_ids: Vec<CrowdUnitId> = (0..casualties)
        .map(|i| CrowdUnitId((i * stride) as u64 + 1))
        .collect();
    let free_before = crowd_4t.free_pages();
    let cas0 = Instant::now();
    assert_eq!(crowd_4t.despawn_units(&casualty_ids), Ok(casualties));
    let cas_us = cas0.elapsed().as_nanos() as f64 / 1000.0;
    assert_eq!(
        crowd_4t.free_pages(),
        free_before,
        "B14 scattered casualties must perform ZERO CrowdPage CoW copies"
    );

    // Roll back to tick 0 snapshot and verify exact digest restoration (and Grid + Flow presence).
    let g_cell = grid.local_to_cell(0, 1, 1).unwrap();
    grid.splat_stamp(0, g_cell, 1, UtilityValue::ONE).unwrap();
    let r0 = Instant::now();
    let pr = crowd_4t.prepare_restore(&snap_ring[0]).unwrap();
    crowd_4t.publish_restore(pr);
    let restore_us = r0.elapsed().as_nanos() as f64 / 1000.0;
    assert_eq!(crowd_4t.canonical_digest(), digest_ring[0]);
    for slot in &mut snap_ring {
        crowd_4t.recycle(slot).unwrap();
    }

    println!(
        "[B14] Total War crowd soldiers={soldiers} regiments={regiments} 1T={} | 4T={} | {casualties}-casualty_despawn={cas_us:.1}us (0 page CoW) | snap_cap={} | restore={restore_us:.1}us bit-exact=OK",
        SampleStats::from_nanos(&t1_nanos).fmt_us(),
        SampleStats::from_nanos(&t4_nanos).fmt_us(),
        SampleStats::from_nanos(&snap_capture_nanos).fmt_us(),
    );
}

fn main() {
    let _guard = DeterministicFpGuard::enter();
    let quick = std::env::args().any(|a| a == "--quick");
    print_run_header(
        if quick { "B1_B14_quick" } else { "B1_B14_full" },
        0xB114_0001,
        1,
    );
    bench_b1_b2(quick);
    bench_b3_b4(quick);
    bench_b5_mandatory_burst(quick);
    bench_b6_b7(quick);
    bench_b8_b9(quick);
    bench_b11_b12(quick);
    bench_b13_flow_field(quick);
    bench_b14_total_war_crowd(quick);
    if quick {
        println!(
            "B1-B14 QUICK SMOKE PASSED (reduced scale — run without --quick for full qualification gate)"
        );
    } else {
        println!("ALL B1-B14 QUALIFICATION GATES PASSED");
    }
}
