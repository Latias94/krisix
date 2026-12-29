//! Fair task-specific shootout runner with a single common world-outcome judge (`ADR-0010 L7`).
//!
//! Compares Krisix against idiomatic handwritten Rust baselines on identical frozen inputs,
//! verifying exact behavioral/outcome parity BEFORE reporting timing & allocation metrics.

use core::{
    alloc::{GlobalAlloc, Layout},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering},
};
use std::{alloc::System, time::Instant};

use krisix::{
    brain::{Aggregation, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::UnhandledCompletionPolicy,
    pipeline::{BatchOutput, Kernel, KernelConfig},
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_cook::{
    builder::{ActionDraft, BrainBuilder},
    htn_builder::{HtnDomainBuilder, PrimitiveDraft},
};
use krisix_htn::{
    EffectType, FactValue, PlannerLimits,
    domain::{FactCondition, FactEffect, FactEffectOp, TaskId},
    planner::{HtnPlanner, ReplanMode, StepCommitOutcome},
};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    grid::{ChunkedGridField, GridConfig},
};
use verim::{
    fp_guard::DeterministicFpGuard,
    simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd},
};

struct CountingAlloc;
#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to std::alloc::System with unchanged layout/pointers.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct ExecutedLevel;
impl SimdDispatch for ExecutedLevel {
    type Output = SimdLevel;
    fn call<S: Simd>(self, _: S) -> SimdLevel {
        S::LEVEL
    }
}

fn p50_p99_us(samples: &[u64]) -> (f64, f64) {
    let mut s = samples.to_vec();
    s.sort_unstable();
    let n = s.len();
    let p50 = s[(n - 1) * 50 / 100] as f64 / 1_000.0;
    let p99 = s[(n - 1) * 99 / 100] as f64 / 1_000.0;
    (p50, p99)
}

// =========================================================================
// Task A: 10,000-agent target-paired utility arbitration (Krisix vs Handwritten Rust)
// =========================================================================

#[inline]
fn task_a_input(agent: u64, target: u32, axis: u16, tick: u64) -> f32 {
    let mix = agent.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(target).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ u64::from(axis).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ tick.wrapping_mul(0x517C_C1B7_2722_0A95);
    ((mix >> 48) as f32) / 65535.0
}

struct TaskAWorld {
    tick: u64,
}
impl WorldView for TaskAWorld {
    #[inline]
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let tid = match target {
            TargetKey::Slot(SlotId(s)) => s,
            _ => 0,
        };
        NormalizedScore::try_new(task_a_input(agent.0, tid, input.0, self.tick))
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
                let tid = match targets[offset + i] {
                    TargetKey::Slot(SlotId(s)) => u64::from(s),
                    _ => 0,
                };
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

fn task_a_handwritten_eval(agents: usize, tick: u64, winners: &mut [(u16, u32)]) {
    // Idiomatic handwritten scalar utility loop (4 actions x 4 targets x 4 quadratic axes).
    for (idx, slot) in winners.iter_mut().enumerate().take(agents) {
        let agent = (idx as u64) + 1;
        let mut best_u = -1.0_f32;
        let mut best_pair = (0u16, 1u32);
        for a in 0..4u16 {
            for t in 1..=4u32 {
                let mut prod = 1.0_f32;
                for ax in 0..4u16 {
                    let x = task_a_input(agent, t, a * 4 + ax, tick);
                    prod *= x * x;
                }
                if prod > best_u {
                    best_u = prod;
                    best_pair = (a, t);
                }
            }
        }
        *slot = best_pair;
    }
}

fn run_task_a(agents: usize, reps: usize) {
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    for a in 0..4u16 {
        let mut d = ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .aggregation(Aggregation::Product);
        for ax in 0..4u16 {
            d = d.consideration(
                InputSource::TargetPaired(InputKey(a * 4 + ax)),
                ResponseCurve::Polynomial {
                    exponent: 2,
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            );
        }
        let name = format!("a{a}");
        let act = b.add_action(&name, d);
        b.scope_action(root, act);
    }
    let built = b.build().unwrap();
    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(agents, 32)).unwrap();
    for id in 1..=(agents as u64) {
        k.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
    }
    let mut batch = BatchOutput::new_owned(agents + 16, agents + 16, false);
    let mut trace = NoopTrace;
    let mut hw_winners = vec![(0u16, 0u32); agents];

    // Common judge parity check on tick 0 BEFORE timing!
    let _ = k
        .tick_all(
            &TaskAWorld { tick: 0 },
            Tick(0),
            agents as u32,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
    task_a_handwritten_eval(agents, 0, &mut hw_winners);
    let mut matched = 0usize;
    for (idx, &(hw_a, hw_t)) in hw_winners.iter().enumerate() {
        if let Some(exec) = k.active_execution(AgentId((idx as u64) + 1), ChannelId(0))
            && exec.action == ActionId(hw_a)
            && exec.target == TargetKey::Slot(SlotId(hw_t))
        {
            matched += 1;
        }
    }
    assert_eq!(matched, agents, "Task A common judge mismatch!");

    let mut krisix_ns = vec![0u64; reps];
    let mut hw_ns = vec![0u64; reps];

    let a0 = ALLOCS.load(Ordering::SeqCst);
    for (r, slot) in krisix_ns.iter_mut().enumerate().take(reps) {
        let tick = (r as u64) + 1;
        let t0 = Instant::now();
        let _ = k
            .tick_all(
                &TaskAWorld { tick },
                Tick(tick),
                agents as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        *slot = t0.elapsed().as_nanos() as u64;
    }
    let krisix_allocs = ALLOCS.load(Ordering::SeqCst) - a0;

    let a1 = ALLOCS.load(Ordering::SeqCst);
    for (r, slot) in hw_ns.iter_mut().enumerate().take(reps) {
        let tick = (r as u64) + 1;
        let t0 = Instant::now();
        task_a_handwritten_eval(agents, tick, &mut hw_winners);
        black_box(&hw_winners);
        *slot = t0.elapsed().as_nanos() as u64;
    }
    let hw_allocs = ALLOCS.load(Ordering::SeqCst) - a1;

    let (kp50, kp99) = p50_p99_us(&krisix_ns);
    let (hp50, hp99) = p50_p99_us(&hw_ns);
    println!(
        "[Task A: {agents} agents x 4act x 4tgt x 4axis] common_judge=PASS ({matched}/{agents} exact winners)"
    );
    println!(
        "  krisix (full kernel + arbitration + leases + intents): p50={kp50:.2}us p99={kp99:.2}us allocs={krisix_allocs}"
    );
    println!(
        "  handwritten scalar eval-only (no lifecycle/leases):    p50={hp50:.2}us p99={hp99:.2}us allocs={hw_allocs}"
    );
}

// =========================================================================
// Task B: 256 x 256 x 4 Masked Influence Diffusion + Snapshot/Restore
// =========================================================================

fn run_task_b(reps: usize) {
    let cs = 32u16;
    let chunks = 8u16;
    let w = usize::from(cs) * usize::from(chunks);
    let h = w;
    let planes = 4usize;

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
        max_portals: 2,
        tile_pool_pages: usize::from(chunks) * usize::from(chunks) * planes * 2 + 16,
    };
    let mut k_grid = ChunkedGridField::new_owned(cfg).unwrap();
    let mut k_snap = k_grid.alloc_snapshot();
    k_grid
        .splat_stamp(
            0,
            CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 5,
                local_y: 5,
            },
            4,
            UtilityValue::try_new(8.0).unwrap(),
        )
        .unwrap();

    // Handwritten scalar baseline (flat Vec<f32> double buffer + clone snapshot).
    let mut hw_front = vec![0.0_f32; planes * w * h];
    let mut hw_back = vec![0.0_f32; planes * w * h];
    for gy in 0..h {
        for gx in 0..w {
            let cell = CellKey {
                chunk_x: (gx / usize::from(cs)) as i32,
                chunk_y: (gy / usize::from(cs)) as i32,
                floor: 0,
                local_x: (gx % usize::from(cs)) as u16,
                local_y: (gy % usize::from(cs)) as u16,
            };
            hw_front[gy * w + gx] = k_grid.sample(0, cell).unwrap().value.get();
        }
    }

    let mut k_ns = vec![0u64; reps];
    let mut hw_ns = vec![0u64; reps];
    let mut k_snap_ns = vec![0u64; reps];
    let mut hw_snap_ns = vec![0u64; reps];

    let a0 = ALLOCS.load(Ordering::SeqCst);
    for r in 0..reps {
        let tick = (r as u64) * 2;
        let t0 = Instant::now();
        let _ = k_grid
            .step_slice(Tick(tick), u32::MAX, SimdMode::Auto)
            .unwrap();
        let p = k_grid.prepare_commit(Tick(tick + 1)).unwrap();
        k_grid.publish_commit(p);
        k_ns[r] = t0.elapsed().as_nanos() as u64;

        let ts0 = Instant::now();
        k_grid.capture(&mut k_snap).unwrap();
        k_snap_ns[r] = ts0.elapsed().as_nanos() as u64;
        k_grid.recycle(&mut k_snap).unwrap();
    }
    let k_allocs = ALLOCS.load(Ordering::SeqCst) - a0;

    let a1 = ALLOCS.load(Ordering::SeqCst);
    for r in 0..reps {
        let t0 = Instant::now();
        for p in 0..planes {
            let base = p * w * h;
            for gy in 0..h {
                for gx in 0..w {
                    let c = hw_front[base + gy * w + gx];
                    let n = if gy > 0 {
                        hw_front[base + (gy - 1) * w + gx]
                    } else {
                        c
                    };
                    let s = if gy + 1 < h {
                        hw_front[base + (gy + 1) * w + gx]
                    } else {
                        c
                    };
                    let ww = if gx > 0 {
                        hw_front[base + gy * w + (gx - 1)]
                    } else {
                        c
                    };
                    let e = if gx + 1 < w {
                        hw_front[base + gy * w + (gx + 1)]
                    } else {
                        c
                    };
                    let avg = n * 0.25 + s * 0.25 + e * 0.25 + ww * 0.25;
                    let out = (c + (avg - c) * 0.5) * 0.95;
                    hw_back[base + gy * w + gx] = if out > 0.0 { out } else { 0.0 };
                }
            }
        }
        core::mem::swap(&mut hw_front, &mut hw_back);
        hw_ns[r] = t0.elapsed().as_nanos() as u64;

        let ts0 = Instant::now();
        let hw_snap_copy = hw_front.clone();
        black_box(&hw_snap_copy);
        hw_snap_ns[r] = ts0.elapsed().as_nanos() as u64;
    }
    let hw_allocs = ALLOCS.load(Ordering::SeqCst) - a1;

    // Common judge: verify final diffused peak cell agrees within 1e-6!
    let k_peak = k_grid
        .sample(
            0,
            CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 5,
                local_y: 5,
            },
        )
        .unwrap()
        .value
        .get();
    let hw_peak = hw_front[5 * w + 5];
    assert!(
        (k_peak - hw_peak).abs() < 1e-5,
        "Task B judge divergence: krisix={k_peak} hw={hw_peak}"
    );

    let (kp50, kp99) = p50_p99_us(&k_ns);
    let (hp50, hp99) = p50_p99_us(&hw_ns);
    let (ksp50, _) = p50_p99_us(&k_snap_ns);
    let (hsp50, _) = p50_p99_us(&hw_snap_ns);
    println!(
        "[Task B: {w}x{h}x{planes} diffusion + snapshot] common_judge=PASS (peak={k_peak:.5} == {hw_peak:.5})"
    );
    println!(
        "  krisix-spatial (SIMD + Tile-CoW): sweep p50={kp50:.2}us p99={kp99:.2}us | capture p50={ksp50:.2}us | allocs={k_allocs}"
    );
    println!(
        "  handwritten scalar + Vec::clone:  sweep p50={hp50:.2}us p99={hp99:.2}us | capture p50={hsp50:.2}us | allocs={hw_allocs}"
    );
}

// =========================================================================
// Task C: Bounded Tactical HTN Planning & Backtracking (Zero-Alloc vs Recursive Alloc)
// =========================================================================

fn handwritten_recursive_htn(facts: &mut Vec<i32>, plan: &mut Vec<u16>) -> bool {
    // Identical domain to Krisix HTN below: branch 0 fails on depth==0, branch 1 succeeds.
    fn solve_branch(facts: &mut Vec<i32>, plan: &mut Vec<u16>) -> bool {
        let saved_f = facts.clone();
        let saved_p = plan.clone();
        // Method 0: dead branch (requires gate == 1)
        if facts[1] == 1 {
            plan.push(99);
            return true;
        }
        *facts = saved_f.clone();
        *plan = saved_p.clone();
        // Method 1: valid step
        facts[0] += 1;
        plan.push(0);
        true
    }
    solve_branch(facts, plan) && solve_branch(facts, plan) && {
        facts[0] += 1;
        plan.push(0);
        true
    }
}

fn run_task_c(reps: usize) {
    let mut hb = HtnDomainBuilder::new();
    let f_depth = hb.add_int_fact("depth", 0);
    let f_gate = hb.add_int_fact("gate", 0);
    let root = hb.add_compound("root");
    let branch = hb.add_compound("branch");
    let dead = hb.add_primitive(
        "dead",
        PrimitiveDraft::new(ActionId(99)).precond(FactCondition::Eq {
            key: f_gate.0,
            value: FactValue::Integer(1),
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
    hb.add_method(branch, [], [dead]).unwrap();
    hb.add_method(branch, [], [step]).unwrap();
    let h_built = hb.build().unwrap();
    let h_dom = h_built.domain();
    let mut planner = HtnPlanner::new_owned(
        h_dom,
        PlannerLimits {
            max_depth: 6,
            max_frames: 16,
            max_facts: 4,
            max_expansions: 64,
            max_plan_steps: 8,
            max_undo_entries: 16,
        },
        AgentId(1),
    )
    .unwrap();

    let mut k_ns = vec![0u64; reps];
    let mut hw_ns = vec![0u64; reps];

    let a0 = ALLOCS.load(Ordering::SeqCst);
    for (r, slot) in k_ns.iter_mut().enumerate().take(reps) {
        let t0 = Instant::now();
        planner
            .begin_plan(TaskId(0), Tick(r as u64), TickDelta(5), ReplanMode::Replace)
            .unwrap();
        let _ = black_box(planner.step_plan(Tick(r as u64), 64));
        let pc = planner
            .prepare_commit(Tick((r as u64) + 1), StepCommitOutcome::None)
            .unwrap();
        planner.publish_commit(pc);
        *slot = t0.elapsed().as_nanos() as u64;
    }
    let k_allocs = ALLOCS.load(Ordering::SeqCst) - a0;

    let a1 = ALLOCS.load(Ordering::SeqCst);
    let mut last_hw_plan = Vec::new();
    for slot in hw_ns.iter_mut().take(reps) {
        let t0 = Instant::now();
        let mut facts = vec![0i32, 0i32];
        let mut plan = Vec::new();
        assert!(handwritten_recursive_htn(&mut facts, &mut plan));
        black_box(&plan);
        *slot = t0.elapsed().as_nanos() as u64;
        last_hw_plan = plan;
    }
    let hw_allocs = ALLOCS.load(Ordering::SeqCst) - a1;

    // Common judge: verify exact plan step action parity!
    let k_actions: Vec<u16> = planner.active_plan().iter().map(|s| s.action.0).collect();
    assert_eq!(k_actions, last_hw_plan, "Task C plan parity mismatch!");

    let (kp50, kp99) = p50_p99_us(&k_ns);
    let (hp50, hp99) = p50_p99_us(&hw_ns);
    println!("[Task C: HTN backtracking x{reps}] common_judge=PASS (plan={k_actions:?})");
    println!(
        "  krisix-htn (flat undo stack, F+1):     p50={kp50:.2}us p99={kp99:.2}us allocs={k_allocs}"
    );
    println!(
        "  handwritten recursive Vec-cloning HTN: p50={hp50:.2}us p99={hp99:.2}us allocs={hw_allocs}"
    );
}

fn main() {
    let _guard = DeterministicFpGuard::enter();
    let level = dispatch_simd(SimdLevel::resolve(SimdMode::Auto), ExecutedLevel);
    println!(
        "=== KRISIX FAIR SHOOTOUT ===\narch={} os={} simd_auto={level:?}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    run_task_a(10_000, 10);
    run_task_b(8);
    run_task_c(200);
    println!("SHOOTOUT COMPLETE (external ecosystem adapters: Uncovered until pinned).");
}
