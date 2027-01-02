//! `soak20k`: 20,000-tick multi-subsystem deterministic churn soak test (`bench/README.md`).
//!
//! Instrumented with a strict `CountingAlloc` global allocator verifying ZERO hot-path allocations
//! and reporting all 4 required early `[20%, 40%]` vs late `[80%, 100%]` drift curves:
//! 1. Allocations (strictly 0 in hot region)
//! 2. Forward tick latency including sliced query work (p50 & p99)
//! 3. Storage watermarks (agents, leases, retained CoW tiles vs bounds)
//! 4. Progress (committed action starts)
//!
//! Only `CountingAlloc` uses `unsafe` (to wrap `std::alloc::System`), matching `zero_alloc.rs`.

#![deny(unsafe_code)]

use core::{
    alloc::{GlobalAlloc, Layout},
    sync::atomic::{AtomicUsize, Ordering},
};
use std::alloc::System;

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

fn main() {
    soak::run();
}

mod soak {
    #![forbid(unsafe_code)]
    use super::{ALLOC_CALLS, Ordering};
    use krisix::{
        brain::{ActionDeliveryPolicy, InputSource, QuotaKeying, ResponseCurve},
        error::KrisixError,
        iaus::ScoringMode,
        identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
        intent::{ActionFeedback, IntentEvent, TaskStatus, UnhandledCompletionPolicy},
        pipeline::{BatchOutput, Kernel, KernelConfig},
        scheduler::ExtensionMandatoryItem,
        score::{NormalizedScore, UtilityValue},
        tick::{Tick, TickDelta},
        world::{Candidate, CandidateBatch, NoopTrace, WorldView},
    };
    use krisix_bench::{SampleStats, SplitMix64, print_run_header};
    use krisix_cook::{
        builder::{ActionDraft, BrainBuilder},
        htn_builder::{HtnDomainBuilder, PrimitiveDraft},
    };
    use krisix_htn::{
        EffectType, FactValue, PlanOutcome, PlannerLimits,
        domain::{FactEffect, FactEffectOp},
        planner::{HtnPlanner, ReplanMode, StepCommitOutcome},
    };
    use krisix_spatial::{
        EqsQueryId, FieldLayoutSkew, UpdatePolicy,
        eqs::{EqsGenerator, EqsPool, EqsRequest, EqsRestartPolicy},
        graph::{GraphConfig, TacticalGraphField},
        grid::{ChunkedGridField, GridConfig},
    };
    use std::time::Instant;
    use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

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
            let v = (((agent.0.wrapping_mul(13) ^ tid.wrapping_mul(29) ^ self.tick) % 80) + 15)
                as f32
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

    const SEED: u64 = 0x50A4_2000;

    struct Soak<'a> {
        k: Kernel<'a, 'static>,
        grid: ChunkedGridField<'static>,
        graph: TacticalGraphField<'static>,
        eqs: EqsPool<'static>,
        htn: HtnPlanner<'a, 'static>,
        query: Option<EqsQueryId>,
        revision: krisix_htn::FactKey,
        root: krisix_htn::domain::TaskId,
        batch: BatchOutput<'static>,
        wakes: [ExtensionMandatoryItem; 8],
    }

    impl Soak<'_> {
        fn digests(&self) -> [[u8; 32]; 5] {
            [
                self.k.canonical_digest(),
                self.grid.canonical_digest(),
                self.graph.canonical_digest(),
                self.eqs.canonical_digest(),
                self.htn.canonical_digest(),
            ]
        }

        // Derive the entire input stream from the logical tick, including churn IDs.
        // Replay never consumes a mutable host RNG or advances a host ID counter.
        fn advance(&mut self, step: usize) -> u64 {
            let tick = Tick(step as u64);
            let mut rng = SplitMix64::new(SEED ^ tick.0);
            if step.is_multiple_of(25) {
                let toggle = AgentId(rng.next_u64() % 20 + 1);
                self.k
                    .set_agent_sleep(toggle, (step / 25).is_multiple_of(2))
                    .unwrap();
            }
            if step.is_multiple_of(40) {
                let transient = AgentId(25 + tick.0 / 40);
                self.k.despawn_agent(AgentId(24)).unwrap();
                self.k
                    .spawn_agent(transient, PhaseSlot((step % 16) as u32))
                    .unwrap();
                self.k.despawn_agent(transient).unwrap();
                self.k.spawn_agent(AgentId(24), PhaseSlot(24)).unwrap();
            }
            self.grid.commit(tick).unwrap();
            if step.is_multiple_of(17) {
                let cell = CellKey {
                    chunk_x: 0,
                    chunk_y: 0,
                    floor: 0,
                    local_x: (step % 4) as u16,
                    local_y: ((step / 4) % 4) as u16,
                };
                self.grid
                    .splat_stamp(0, cell, 1, UtilityValue::try_new(4.0).unwrap())
                    .unwrap();
            }
            assert_eq!(self.grid.step_slice(tick, 32, SimdMode::Auto).unwrap(), 32);

            self.htn.commit(tick, StepCommitOutcome::None).unwrap();
            if step.is_multiple_of(4) {
                if let Some(id) = self.query.take() {
                    assert_eq!(self.eqs.ready_results(id, tick).unwrap().len(), 2);
                    assert!(self.eqs.release(id));
                }
                self.graph
                    .set_node_value(
                        0,
                        (step / 4) % 3,
                        UtilityValue::try_new(1.0 + rng.next_unit_f32()).unwrap(),
                    )
                    .unwrap();
                self.query = Some(
                    self.eqs
                        .submit(
                            EqsRequest {
                                query_tag: 0,
                                generator: EqsGenerator::FullSource,
                                agent: AgentId(1),
                                top_k: 2,
                                restart_policy: EqsRestartPolicy::FailOnChange,
                                timeout: TickDelta(5),
                            },
                            self.graph.source_stamp(),
                            tick,
                        )
                        .unwrap(),
                );
                self.htn
                    .set_fact(
                        self.revision,
                        FactValue::Integer(self.graph.revision().0 as i32),
                    )
                    .unwrap();
                self.htn
                    .begin_plan(self.root, tick, TickDelta(5), ReplanMode::Replace)
                    .unwrap();
                assert_eq!(self.htn.step_plan(tick, 8).0, PlanOutcome::Ready);
            }
            let (scored, wakes) = self
                .eqs
                .step_queries(
                    tick,
                    1,
                    &self.graph,
                    |_, target| {
                        self.graph
                            .sample_target(0, target)
                            .map(|sample| sample.value)
                    },
                    &mut self.wakes,
                )
                .unwrap();
            assert_eq!((scored, wakes), (u32::from(step % 4 < 3), 0));
            self.k
                .tick_all(
                    &SoakWorld { tick: tick.0 },
                    tick,
                    12,
                    SimdMode::Auto,
                    ScoringMode::Pruned,
                    &mut self.batch,
                    &mut NoopTrace,
                    None,
                )
                .unwrap();
            if step.is_multiple_of(5)
                && let Some(exec) = self.k.active_execution(AgentId(1), ChannelId(0))
            {
                self.k
                    .push_feedback(ActionFeedback {
                        key: exec.feedback_key(AgentId(1), ChannelId(0)),
                        status: TaskStatus::Success,
                    })
                    .unwrap();
            }
            self.k
                .committed_events()
                .iter()
                .filter(|e| matches!(e, IntentEvent::Enter(_, _)))
                .count() as u64
        }
    }

    pub(super) fn run() {
        let _guard = DeterministicFpGuard::enter();
        let ticks: usize = std::env::args()
            .skip_while(|a| a != "--ticks")
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(20_000);

        print_run_header("soak20k", SEED, 1);
        println!("ticks={ticks} early=[20%,40%] late=[80%,100%]");

        let mut b = BrainBuilder::new(1, 2);
        let cover = b.add_quota_pool("cover", 2, QuotaKeying::ByTargetSlot);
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
        let revision = hb.add_int_fact("revision", 0);
        let h_root = hb.add_compound("root");
        let h_step = hb.add_primitive(
            "step",
            PrimitiveDraft::new(ActionId(0)).effect(FactEffect {
                key: revision.0,
                op: FactEffectOp::AddInt(1),
                effect_type: EffectType::PlanAndExecute,
            }),
        );
        hb.add_method(h_root, [], [h_step]).unwrap();
        let h_built = hb.build().unwrap();
        let h_dom = h_built.domain();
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
        let grid = ChunkedGridField::new_owned(GridConfig {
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
            layer_params: Default::default(),
            layout_skew: FieldLayoutSkew(0),
            max_portals: 2,
            tile_pool_pages: 16, // Two live tile tables and one fully detached snapshot.
        })
        .unwrap();
        let mut graph = TacticalGraphField::new_owned(
            GraphConfig {
                layers: 1,
                update_policy: UpdatePolicy::DirtyEvent,
                diffusion: 0.4,
                decay: 0.05,
                layer_params: Default::default(),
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
        for node in 0..graph.node_count() {
            graph
                .set_node_value(0, node, UtilityValue::try_new(0.5).unwrap())
                .unwrap();
        }
        let eqs = EqsPool::new_owned(8, 2).unwrap();
        let htn = HtnPlanner::new_owned(h_dom, h_lim, AgentId(1)).unwrap();

        let mut k_snap = k.alloc_snapshot();
        let mut g_snap = grid.alloc_snapshot();
        let mut graph_snap = graph.alloc_snapshot();
        let mut e_snap = eqs.alloc_snapshot();
        let mut h_snap = htn.alloc_snapshot();
        let live_pages = grid.config().min_tile_pool_pages().unwrap();
        let page_limit = grid.config().tile_pool_pages;
        let mut sim = Soak {
            k,
            grid,
            graph,
            eqs,
            htn,
            query: None,
            revision: revision.0,
            root: h_root.0,
            batch: BatchOutput::new_owned(64, 64, false),
            wakes: [ExtensionMandatoryItem::default(); 8],
        };
        const REPLAY: usize = 8;
        assert!(ticks >= REPLAY, "soak requires at least eight ticks");
        let mut targets = [[[0; 32]; 5]; REPLAY];
        let mut rollbacks = 0;
        let mut max_pages = 0;
        let mut early_pages = 0;
        let mut late_pages = 0;
        let mut max_eqs = 0;

        // Pre-allocate timing sample buffers BEFORE entering zero-alloc measured soak region!
        let early_start = ticks / 5;
        let early_end = (ticks * 2) / 5;
        let late_start = (ticks * 4) / 5;
        let mut early_nanos = vec![0u64; early_end - early_start];
        let mut late_nanos = vec![0u64; ticks - late_start];

        let mut max_agents = 0usize;
        let mut max_leases = 0usize;
        let mut early_enters = 0u64;
        let mut late_enters = 0u64;
        // ====== ZERO-ALLOC SOAK LOOP ======
        let allocs_before = ALLOC_CALLS.load(Ordering::SeqCst);
        for anchor in (0..ticks).step_by(REPLAY) {
            let count = REPLAY.min(ticks - anchor);
            let rewind = anchor % 200 == 0 && count == REPLAY;
            let anchor_query = sim.query;
            let mut anchor_digests = [[0; 32]; 5];
            if rewind {
                sim.k.capture(&mut k_snap).unwrap();
                sim.graph.capture(&mut graph_snap).unwrap();
                sim.eqs.capture(&mut e_snap).unwrap();
                sim.htn.capture(&mut h_snap).unwrap();
                anchor_digests = sim.digests();
            }
            // Keep one grid snapshot for every block so both windows see the same
            // retention pressure. Each CoW copy detaches exactly one shared page
            // until this sole snapshot is recycled or restored.
            sim.grid.capture(&mut g_snap).unwrap();
            for (offset, target) in targets[..count].iter_mut().enumerate() {
                let step = anchor + offset;
                let start = Instant::now();
                let enters = sim.advance(step);
                let elapsed = start.elapsed().as_nanos() as u64;
                let pages = sim.grid.allocated_pages();
                assert_eq!(
                    pages + sim.grid.free_pages(),
                    sim.grid.total_pages(),
                    "page pool accounting mismatch"
                );
                max_pages = max_pages.max(pages);
                max_agents = max_agents.max(sim.k.live_agents());
                max_leases = max_leases.max(sim.k.live_leases());
                max_eqs = max_eqs.max(sim.eqs.active_count());
                if (early_start..early_end).contains(&step) {
                    early_nanos[step - early_start] = elapsed;
                    early_enters += enters;
                    early_pages = early_pages.max(pages);
                } else if step >= late_start {
                    late_nanos[step - late_start] = elapsed;
                    late_enters += enters;
                    late_pages = late_pages.max(pages);
                }
                if rewind {
                    *target = sim.digests();
                }
            }
            if rewind {
                assert!(
                    anchor_digests
                        .iter()
                        .zip(targets[REPLAY - 1])
                        .all(|(a, end)| *a != end),
                    "inactive subsystem at anchor {anchor}"
                );
                let pk = sim.k.prepare_restore(&k_snap).unwrap();
                let pg = sim.grid.prepare_restore(&g_snap).unwrap();
                let pgraph = sim.graph.prepare_restore(&graph_snap).unwrap();
                let pe = sim.eqs.prepare_restore(&e_snap).unwrap();
                let ph = sim.htn.prepare_restore_with_kernel(&h_snap, &pk).unwrap();
                sim.k.publish_restore(pk);
                sim.grid.publish_restore(pg);
                sim.graph.publish_restore(pgraph);
                sim.eqs.publish_restore(pe);
                sim.htn.publish_restore(ph);
                sim.query = anchor_query;
                assert_eq!(sim.digests(), anchor_digests, "restore at {anchor}");
            }
            sim.grid.recycle(&mut g_snap).unwrap();
            assert!(!g_snap.is_valid());
            assert_eq!(
                sim.grid.retained_snapshot_pages(),
                0,
                "recycled snapshot must retain zero pages"
            );
            assert_eq!(
                sim.grid.allocated_pages(),
                live_pages,
                "live grid page count drifted after recycle"
            );
            if rewind {
                let copies = sim.grid.cow_copy_count();
                for (offset, target) in targets.iter().enumerate() {
                    let step = anchor + offset;
                    sim.advance(step);
                    assert_eq!(
                        &sim.digests(),
                        target,
                        "Core/Grid/Graph/EQS/HTN replay at {step}"
                    );
                }
                assert_eq!(
                    sim.grid.cow_copy_count(),
                    copies,
                    "snapshot still holds pages"
                );
                rollbacks += 1;
            }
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
            "3. Storage watermarks: max_agents={max_agents}/32 max_leases={max_leases}/6 max_eqs={max_eqs}/8 max_pages={max_pages}/{page_limit} early_pages={early_pages} late_pages={late_pages}"
        );
        println!(
            "4. Progress: early_enters={early_enters} late_enters={late_enters} live_leases_end={}",
            sim.k.live_leases()
        );

        assert_eq!(
            hot_allocs, 0,
            "soak20k leaked {hot_allocs} heap allocations!"
        );
        println!(
            "   joint_rollbacks={rollbacks} replayed_ticks={} bit_exact=OK",
            rollbacks * REPLAY
        );
        assert!(rollbacks > 0);
        assert!(max_agents <= 32 && max_leases <= 6);
        assert_eq!(max_eqs, 1);
        assert!(max_eqs <= sim.eqs.capacity());
        assert_eq!(max_pages, page_limit);
        // Very short windows may see only part of a block. Compare complete
        // watermarks once each window necessarily spans a block boundary.
        if early_nanos.len() >= REPLAY {
            assert_eq!(late_pages, early_pages, "retained page drift");
        }
        assert!(early_enters > 0 && late_enters > 0);
        println!("SOAK20K PASSED WITH ZERO ALLOCATIONS AND ZERO STORAGE DRIFT.");
    }
}
