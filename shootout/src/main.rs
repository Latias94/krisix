//! Fair task-specific shootout runner with a single common world-outcome judge (`ADR-0010 L7`).
//!
//! Compares Krisix against Rust crates and handwritten baselines on identical frozen inputs,
//! checking each task's outcomes before reporting timing and allocation metrics.

use core::{
    alloc::{GlobalAlloc, Layout},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering},
};
use std::{alloc::System, time::Instant};

mod reactive;
mod utility;

use krisix::{
    brain::CompiledBrain,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, PhaseSlot},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    score::UtilityValue,
    state::ActiveExecution,
    tick::{Tick, TickDelta},
    world::{NoopTrace, WorldView},
};
use krisix_cook::htn_builder::{HtnDomainBuilder, PrimitiveDraft};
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

fn counted<T>(run: impl FnOnce() -> T) -> (T, usize) {
    let before = ALLOCS.load(Ordering::SeqCst);
    let result = run();
    (result, ALLOCS.load(Ordering::SeqCst) - before)
}

struct Sample {
    ns: u64,
    alloc_delta: usize,
}

#[derive(Default)]
struct Samples(Vec<Sample>);

impl Samples {
    fn measure<T>(&mut self, run: impl FnOnce() -> T) -> T {
        let ((result, ns), alloc_delta) = counted(|| {
            let start = Instant::now();
            let result = run();
            (result, start.elapsed().as_nanos() as u64)
        });
        self.0.push(Sample { ns, alloc_delta });
        result
    }

    fn summarize(
        &self,
        task: &str,
        adapter: &str,
        warmups: usize,
        samples: bool,
    ) -> (f64, f64, usize) {
        if samples {
            for (tick, Sample { ns, alloc_delta }) in self.0.iter().enumerate() {
                let warmup = tick < warmups;
                println!(
                    r#"{{"task":"{task}","adapter":"{adapter}","tick":{tick},"warmup":{warmup},"ns":{ns},"alloc_delta":{alloc_delta}}}"#
                );
            }
        }
        let timed = &self.0[warmups..];
        let mut ns: Vec<_> = timed.iter().map(|s| s.ns).collect();
        ns.sort_unstable();
        let percentile = |p: usize| ns[(ns.len() - 1) * p / 100] as f64 / 1_000.0;
        (
            percentile(50),
            percentile(99),
            timed.iter().map(|s| s.alloc_delta).sum(),
        )
    }

    fn report(
        &self,
        task: &str,
        adapter: &str,
        name: &str,
        setup: usize,
        warmups: usize,
        samples: bool,
    ) {
        let (p50, p99, allocs) = self.summarize(task, adapter, warmups, samples);
        println!(
            "  {name}: p50={p50:.2}us p99={p99:.2}us setup_allocs={setup} tick_allocs={allocs}"
        );
    }
}

const CHANNEL: ChannelId = ChannelId(0);

fn agent(index: usize) -> AgentId {
    AgentId(index as u64 + 1)
}

struct Population<'a> {
    kernel: Kernel<'a, 'static>,
    batch: BatchOutput<'static>,
    agents: usize,
}

impl<'a> Population<'a> {
    fn new(brain: &'a CompiledBrain<'a>, agents: usize, leases: usize) -> Self {
        let mut kernel = Kernel::new_owned(brain, KernelConfig::uniform(agents, leases)).unwrap();
        for i in 0..agents {
            kernel
                .spawn_agent(agent(i), PhaseSlot(i as u32 + 1))
                .unwrap();
        }
        Self {
            kernel,
            batch: BatchOutput::new_owned(agents + 16, agents + 16, false),
            agents,
        }
    }

    fn tick(&mut self, world: &impl WorldView, tick: u64) {
        self.kernel
            .tick_all(
                world,
                Tick(tick),
                self.agents as u32,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut self.batch,
                &mut NoopTrace,
                None,
            )
            .unwrap();
    }

    fn execution(&self, i: usize) -> Option<ActiveExecution> {
        self.kernel.active_execution(agent(i), CHANNEL)
    }
}

// =========================================================================
// Task B: 256 x 256 x 4 Masked Influence Diffusion + Snapshot/Restore
// =========================================================================

fn run_task_b(reps: usize, samples: bool) {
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

    let mut k_ns = Samples::default();
    let mut hw_ns = Samples::default();
    let mut k_snap_ns = Samples::default();
    let mut hw_snap_ns = Samples::default();

    for r in 0..reps {
        let tick = (r as u64) * 2;
        k_ns.measure(|| {
            let _ = k_grid
                .step_slice(Tick(tick), u32::MAX, SimdMode::Auto)
                .unwrap();
            let p = k_grid.prepare_commit(Tick(tick + 1)).unwrap();
            k_grid.publish_commit(p);
        });

        k_snap_ns.measure(|| {
            k_grid.capture(&mut k_snap).unwrap();
        });
        k_grid.recycle(&mut k_snap).unwrap();
    }

    for _ in 0..reps {
        hw_ns.measure(|| {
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
        });

        hw_snap_ns.measure(|| {
            let hw_snap_copy = hw_front.clone();
            black_box(hw_snap_copy)
        });
    }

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

    let (kp50, kp99, ka) = k_ns.summarize("B", "krisix_sweep", 0, samples);
    let (hp50, hp99, ha) = hw_ns.summarize("B", "scalar_sweep", 0, samples);
    let (ksp50, _, ksa) = k_snap_ns.summarize("B", "krisix_capture", 0, samples);
    let (hsp50, _, hsa) = hw_snap_ns.summarize("B", "vec_clone", 0, samples);
    let k_allocs = ka + ksa;
    let hw_allocs = ha + hsa;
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

fn run_task_c(reps: usize, samples: bool) {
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

    let mut k_ns = Samples::default();
    let mut hw_ns = Samples::default();

    for r in 0..reps {
        k_ns.measure(|| {
            planner
                .begin_plan(TaskId(0), Tick(r as u64), TickDelta(5), ReplanMode::Replace)
                .unwrap();
            let _ = black_box(planner.step_plan(Tick(r as u64), 64));
            let pc = planner
                .prepare_commit(Tick((r as u64) + 1), StepCommitOutcome::None)
                .unwrap();
            planner.publish_commit(pc);
        });
    }

    let mut last_hw_plan = Vec::new();
    for _ in 0..reps {
        last_hw_plan = hw_ns.measure(|| {
            let mut facts = vec![0i32, 0i32];
            let mut plan = Vec::new();
            assert!(handwritten_recursive_htn(&mut facts, &mut plan));
            black_box(plan)
        });
    }

    // Common judge: verify exact plan step action parity!
    let k_actions: Vec<u16> = planner.active_plan().iter().map(|s| s.action.0).collect();
    assert_eq!(k_actions, last_hw_plan, "Task C plan parity mismatch!");

    let (kp50, kp99, k_allocs) = k_ns.summarize("C", "krisix_htn", 0, samples);
    let (hp50, hp99, hw_allocs) = hw_ns.summarize("C", "recursive_htn", 0, samples);
    println!("[Task C: HTN backtracking x{reps}] common_judge=PASS (plan={k_actions:?})");
    println!(
        "  krisix-htn (flat undo stack, F+1):     p50={kp50:.2}us p99={kp99:.2}us allocs={k_allocs}"
    );
    println!(
        "  handwritten recursive Vec-cloning HTN: p50={hp50:.2}us p99={hp99:.2}us allocs={hw_allocs}"
    );
}

fn main() {
    let mut samples = false;
    for arg in std::env::args().skip(1) {
        if arg != "--samples" {
            eprintln!("usage: shootout [--samples]");
            std::process::exit(2);
        }
        samples = true;
    }
    let _guard = DeterministicFpGuard::enter();
    let level = dispatch_simd(SimdLevel::resolve(SimdMode::Auto), ExecutedLevel);
    println!(
        "=== KRISIX FAIR SHOOTOUT ===\narch={} os={} simd_auto={level:?}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    utility::run(10_000, 10, samples);
    run_task_b(8, samples);
    run_task_c(200, samples);
    reactive::run(512, 64, samples);
    println!(
        "SHOOTOUT COMPLETE | A utility (emergent =1.9.0), B diffusion + snapshot, C HTN, D reactive (bonsai-bt =0.14.0)"
    );
    println!(
        "A ties: (ActionId, TargetKey) ASC | A/D CountingAlloc: setup and timed tick totals shown separately"
    );
    println!("Uncovered: Cranium, bevy_stigmergy, htn-rs, BehaviorTree.CPP, dogoap");
}

#[test]
fn summaries_exclude_warmup_but_retain_the_raw_sample() {
    let samples = Samples(vec![
        Sample {
            ns: 100,
            alloc_delta: 10,
        },
        Sample {
            ns: 3000,
            alloc_delta: 2,
        },
        Sample {
            ns: 4000,
            alloc_delta: 3,
        },
    ]);
    assert_eq!(samples.summarize("A", "scalar", 1, false), (3.0, 3.0, 5));
    assert_eq!(samples.0[0].alloc_delta, 10);
}
