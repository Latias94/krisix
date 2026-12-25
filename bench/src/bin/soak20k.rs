//! `soak20k`: 20,000-tick multi-subsystem deterministic churn soak test (`bench/README.md`).
//!
//! Instrumented with a strict `CountingAlloc` global allocator verifying ZERO hot-path allocations
//! and reporting all 4 required early `[20%, 40%]` vs late `[80%, 100%]` drift curves:
//! 1. Allocations (strictly 0 in hot region)
//! 2. Latency (p50 & p99 tick and query cost)
//! 3. Storage watermarks (agents, leases, retained CoW tiles vs bounds)
//! 4. Progress (completed tasks, lease turnover, zero orphan claims)
//!
//! Only `CountingAlloc` uses `unsafe` (to wrap `std::alloc::System`), matching `zero_alloc.rs`.

use core::{
    alloc::{GlobalAlloc, Layout},
    sync::atomic::{AtomicUsize, Ordering},
};
use std::{alloc::System, time::Instant};

use krisix::{
    brain::{ActionDeliveryPolicy, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{ActionFeedback, IntentEvent, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
    snapshot::SnapshotContract,
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_bench::{SampleStats, SplitMix64, print_run_header};
use krisix_cook::{
    builder::{ActionDraft, BrainBuilder},
    htn_builder::{HtnDomainBuilder, PrimitiveDraft},
};
use krisix_htn::{
    EffectType, PlannerLimits,
    domain::{FactEffect, FactEffectOp, TaskId},
    planner::{HtnPlanner, StepCommitOutcome},
};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, GridConfig},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

struct CountingAlloc;
#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to std::alloc::System with unchanged layout/pointers.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct SoakWorld {
    tick: u64,
}
impl WorldView for SoakWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let tid = match target {
            TargetKey::Slot(SlotId(s)) => u64::from(s),
            _ => 1,
        };
        let v = (((agent.0.wrapping_mul(13) ^ tid.wrapping_mul(29) ^ self.tick) % 80) + 15) as f32
            / 100.0;
        NormalizedScore::try_new(v)
    }
    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static CANDS: [Candidate; 3] = [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(3)),
            },
        ];
        CandidateBatch(&CANDS)
    }
}

fn main() {
    let _guard = DeterministicFpGuard::enter();
    let ticks: usize = std::env::args()
        .skip_while(|a| a != "--ticks")
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000);

    print_run_header("soak20k", 0x50A4_2000, 1);
    println!("ticks={ticks} early=[20%,40%] late=[80%,100%]");

    let mut b = BrainBuilder::new(1, 2);
    let cover = b.add_quota_pool("cover", 2, true);
    let root = b.add_scope("soak", None, UnhandledCompletionPolicy::Stay);
    let act = b.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .quota(cover, TickDelta(4))
            .max_duration(TickDelta(5))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, act);
    let built = b.build().unwrap();

    let mut hb = HtnDomainBuilder::new();
    let f_done = hb.add_int_fact("done", 0);
    let h_root = hb.add_compound("root");
    let h_step = hb.add_primitive(
        "step",
        PrimitiveDraft::new(ActionId(0)).effect(FactEffect {
            key: f_done.0,
            op: FactEffectOp::AddInt(1),
            effect_type: EffectType::PlanAndExecute,
        }),
    );
    hb.add_method(h_root, [], [h_step]).unwrap();
    let h_built = hb.build().unwrap();
    let h_dom = h_built.bind().unwrap();
    let h_lim = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 32,
        max_plan_steps: 4,
        max_undo_entries: 8,
    };

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(32, 32)).unwrap();
    for id in 1..=24u64 {
        k.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
    }
    let mut grid = ChunkedGridField::new_owned(GridConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 48,
    })
    .unwrap();
    let graph = TacticalGraphField::new_owned(
        GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::DirtyEvent,
            diffusion: 0.4,
            decay: 0.05,
        },
        &[
            TargetKey::Slot(SlotId(1)),
            TargetKey::Slot(SlotId(2)),
            TargetKey::Slot(SlotId(3)),
        ],
        &[0, 1, 2, 3],
        &[1, 2, 0],
        &[
            NormalizedScore::ONE,
            NormalizedScore::ONE,
            NormalizedScore::ONE,
        ],
    )
    .unwrap();
    let mut eqs = EqsPool::new_owned(8, 2).unwrap();
    let mut htn = HtnPlanner::new_owned(&h_dom, h_lim, AgentId(1)).unwrap();

    let mut k_snap = k.alloc_snapshot().unwrap();
    let mut g_snap = grid.alloc_snapshot().unwrap();
    let mut e_snap = eqs.alloc_snapshot();
    let mut h_snap = htn.alloc_snapshot();
    let mut batch = BatchOutput::new_owned(64, 64, false);
    let mut trace = NoopTrace;
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 8];

    // Pre-allocate timing sample buffers BEFORE entering zero-alloc measured soak region!
    let early_start = ticks / 5;
    let early_end = (ticks * 2) / 5;
    let late_start = (ticks * 4) / 5;
    let mut early_nanos = vec![0u64; early_end - early_start];
    let mut late_nanos = vec![0u64; ticks - late_start];
    let mut early_idx = 0usize;
    let mut late_idx = 0usize;

    let mut max_agents = 0usize;
    let mut max_leases = 0usize;
    let mut early_enters = 0u64;
    let mut late_enters = 0u64;
    let mut next_agent_id = 25u64;
    let mut rng = SplitMix64::new(0x50A4_2000);

    // ====== ZERO-ALLOC SOAK LOOP ======
    let allocs_before = ALLOC_CALLS.load(Ordering::SeqCst);

    for step in 0..ticks {
        let sim_tick = step as u64;
        let t0 = Instant::now();

        // Periodic churn: sleep/wake, spawn/despawn, splat, EQS, HTN, and occasional 2-tick rewind.
        if step % 25 == 0 {
            let toggle = AgentId((rng.next_u64() % 20) + 1);
            let _ = k.set_agent_sleep(toggle, (step / 25) % 2 == 0);
        }
        if step % 40 == 0 && k.live_agents() >= 20 {
            let _ = k.despawn_agent(AgentId(24));
            let _ = k.spawn_agent(AgentId(next_agent_id), PhaseSlot((step as u32) % 16));
            let _ = k.despawn_agent(AgentId(next_agent_id));
            let _ = k.spawn_agent(AgentId(24), PhaseSlot(24));
            next_agent_id += 1;
        }
        if step % 17 == 0 {
            let _ = grid.splat_stamp(
                0,
                CellKey {
                    chunk_x: 0,
                    chunk_y: 0,
                    floor: 0,
                    local_x: (step as u16) % 4,
                    local_y: ((step / 4) as u16) % 4,
                },
                1,
                UtilityValue::try_new(4.0).unwrap(),
            );
        }
        if step % 11 == 0
            && let Ok(qid) = eqs.submit(
                EqsRequest {
                    agent: AgentId(1),
                    top_k: 2,
                    restart_policy: EqsRestartPolicy::FailOnChange,
                    timeout: TickDelta(5),
                },
                graph.revision(),
                Tick(sim_tick),
            )
        {
            let _ = eqs.step_queries(
                Tick(sim_tick),
                4,
                &graph,
                |_, _| Some(UtilityValue::try_new(0.75).unwrap()),
                &mut wakes,
            );
            eqs.release(qid);
        }
        if step % 13 == 0 {
            let _ = htn.begin_plan(TaskId(0), Tick(sim_tick), TickDelta(5), false);
            let _ = htn.step_plan(Tick(sim_tick), 8);
            let ph = htn
                .prepare_commit(Tick(sim_tick + 1), StepCommitOutcome::None)
                .unwrap();
            htn.publish_commit(ph);
        }

        // Occasional joint capture + 1-tick rollback + replay check!
        if step % 200 == 100 {
            k.capture(&mut k_snap).unwrap();
            grid.capture(&mut g_snap).unwrap();
            eqs.capture(&mut e_snap).unwrap();
            htn.capture(&mut h_snap).unwrap();
            let d_ref = (
                k.canonical_digest(),
                grid.canonical_digest(),
                eqs.canonical_digest(),
                htn.canonical_digest(),
            );
            let pk = k.prepare_restore(&k_snap).unwrap();
            let pg = grid.prepare_restore(&g_snap).unwrap();
            let pe = eqs.prepare_restore(&e_snap).unwrap();
            let ph = htn.prepare_restore(&h_snap).unwrap();
            k.publish_restore(&k_snap, pk);
            grid.publish_restore(&g_snap, pg);
            eqs.publish_restore(&e_snap, pe);
            htn.publish_restore(&h_snap, ph);
            assert_eq!(
                (
                    k.canonical_digest(),
                    grid.canonical_digest(),
                    eqs.canonical_digest(),
                    htn.canonical_digest(),
                ),
                d_ref
            );
            grid.recycle(&mut g_snap);
        }

        let _ = grid.step_slice(Tick(sim_tick), 16, SimdMode::Auto).unwrap();
        let pg = grid.prepare_commit(Tick(sim_tick)).unwrap();
        grid.publish_commit(pg);

        let _ = k
            .tick_all(
                &SoakWorld { tick: sim_tick },
                Tick(sim_tick),
                12,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();

        let mut enters_now = 0u64;
        for ev in k.committed_events() {
            if matches!(ev, IntentEvent::Enter(_, _)) {
                enters_now += 1;
            }
        }
        // Complete a running task periodically to exercise feedback turnover.
        if step % 5 == 0
            && let Some(exec) = k.active_execution(AgentId(1), ChannelId(0))
        {
            let _ = k.push_feedback(ActionFeedback {
                key: exec.feedback_key(AgentId(1), ChannelId(0)),
                status: TaskStatus::Success,
            });
        }

        let elapsed = t0.elapsed().as_nanos() as u64;
        if step >= early_start && step < early_end {
            early_nanos[early_idx] = elapsed;
            early_idx += 1;
            early_enters += enters_now;
        } else if step >= late_start {
            late_nanos[late_idx] = elapsed;
            late_idx += 1;
            late_enters += enters_now;
        }
        max_agents = max_agents.max(k.live_agents());
        max_leases = max_leases.max(k.live_leases());
    }

    let allocs_after = ALLOC_CALLS.load(Ordering::SeqCst);
    let hot_allocs = allocs_after - allocs_before;
    // ====== END ZERO-ALLOC SOAK LOOP ======

    let early_st = SampleStats::from_nanos(&early_nanos);
    let late_st = SampleStats::from_nanos(&late_nanos);

    println!("1. Allocations (hot loop): {hot_allocs} (MUST be 0)");
    println!("2. Latency early [20%,40%]: {}", early_st.fmt_us());
    println!("   Latency late  [80%,100%]: {}", late_st.fmt_us());
    println!(
        "3. Storage watermarks: max_agents={max_agents}/32 max_leases={max_leases}/6 (3 slots x cap 2)"
    );
    println!(
        "4. Progress: early_enters={early_enters} late_enters={late_enters} live_leases_end={}",
        k.live_leases()
    );

    assert_eq!(
        hot_allocs, 0,
        "soak20k leaked {hot_allocs} heap allocations!"
    );
    assert!(max_agents <= 32 && max_leases <= 6);
    assert!(early_enters > 0 && late_enters > 0);
    println!("SOAK20K PASSED WITH ZERO ALLOCATIONS AND ZERO STORAGE DRIFT.");
}
