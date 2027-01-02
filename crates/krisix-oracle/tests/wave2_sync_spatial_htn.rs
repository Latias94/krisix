//! Independent forward shortest paths and synchronous query publication contracts.
#![forbid(unsafe_code)]

use core::num::NonZeroU16;
use krisix::{
    identity::{ActionId, AgentId, CellKey, TargetKey},
    score::UtilityValue,
    tick::{Tick, TickDelta},
};
use krisix_htn::prelude::*;
use krisix_spatial::{prelude::*, wire_section::*};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

fn cell(x: u16, y: u16, floor: u16) -> CellKey {
    CellKey {
        chunk_x: i32::from(x / 3) - 1,
        chunk_y: i32::from(y / 3),
        local_x: x % 3,
        local_y: y % 3,
        floor,
    }
}

fn flow() -> FlowField<'static> {
    FlowField::new_owned(FlowConfig {
        chunk_size: 3,
        chunks_x: 2,
        chunks_y: 2,
        floors: 2,
        origin_chunk_x: -1,
        origin_chunk_y: 0,
        max_goals: 1,
        max_portals: 4,
        layout_skew: FieldLayoutSkew(8),
        tile_pool_pages: 24,
    })
    .unwrap()
}

#[test]
fn bounded_forward_search_matches_independent_prefixes() {
    let mut f = flow();
    let mut scratch = f.alloc_reachable_scratch();
    let key = |i: usize| cell((i % 6) as u16, (i / 6 % 6) as u16, (i / 36) as u16);
    let links = [(0, 36, 3), (14, 54, 9), (6, 36, 2), (1, 60, 1)];
    let mut terrain = [1; 72];
    terrain[1] = 9;
    for i in [2, 8, 13, 21, 38, 55, 60] {
        terrain[i] = 0;
    }
    terrain[49] = 5;
    for (i, &cost) in terrain.iter().enumerate() {
        f.set_traversal_cost(key(i), cost).unwrap();
    }
    for (from, to, cost) in links {
        f.add_portal(FlowPortal {
            from: key(from),
            to: key(to),
            cost: NonZeroU16::new(cost).unwrap(),
        })
        .unwrap();
    }
    f.set_goal(key(1)).unwrap();
    assert_eq!(
        f.finish_slices(Tick(4), 1).unwrap(),
        SliceFinishReport {
            work_used: 1,
            completed: false
        }
    );
    let before = f.canonical_digest();
    let mut out = [ReachableCell::default(); 72];
    for start in [0, 1, 7, 14, 36, 49, 71] {
        for budget in [0, 3, 10, 14, 20, 90, u32::MAX] {
            let expected: Vec<_> =
                krisix_oracle::reachability_ref::reachable(&terrain, &links, start, budget)
                    .into_iter()
                    .map(|(i, cost)| ReachableCell { cell: key(i), cost })
                    .collect();
            for capacity in [0, 1, 5, expected.len(), 72] {
                let report = f
                    .reachable_from_into(key(start), budget, &mut scratch, &mut out[..capacity])
                    .unwrap();
                assert_eq!(report.topology_revision, f.topology_revision());
                assert_eq!(report.truncated, expected.len() > capacity);
                assert_eq!(
                    &out[..report.written],
                    &expected[..expected.len().min(capacity)],
                    "start={start}, budget={budget}"
                );
            }
        }
    }
    for bad in [key(2), cell(6, 0, 0)] {
        assert_eq!(
            f.reachable_from_into(bad, 20, &mut scratch, &mut out),
            Err(SpatialError::InvalidField)
        );
    }
    assert_eq!(before, f.canonical_digest());
    assert!(f.finish_slices(Tick(4), 1000).unwrap().completed);
    assert!(!f.commit(Tick(4)).unwrap());
    assert!(f.commit(Tick(5)).unwrap());
    assert_eq!(f.sample_flow(key(0)).unwrap().cost, 90);
    let mut reachable = |start, budget| {
        let r = f
            .reachable_from_into(key(start), budget, &mut scratch, &mut out)
            .unwrap();
        out[..r.written].to_vec()
    };
    assert!(!reachable(0, 20).iter().any(|r| r.cell == key(1)));
    assert!(reachable(1, 20).contains(&ReachableCell {
        cell: key(0),
        cost: 10
    }));
    assert!(reachable(0, 3).contains(&ReachableCell {
        cell: key(36),
        cost: 3
    }));
    assert!(reachable(36, u32::MAX).iter().all(|r| r.cell.floor == 1));
    assert!(!reachable(7, 14).iter().any(|r| r.cell == key(14)));
}

fn grid() -> ChunkedGridField<'static> {
    ChunkedGridField::new_owned(
        GridConfig {
            chunk_size: 3,
            chunks_x: 2,
            chunks_y: 2,
            floors: 2,
            layers: 2,
            origin_chunk_x: -1,
            origin_chunk_y: 0,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.25,
            decay: 0.5,
            layer_params: [None; MAX_LAYERS],
            layout_skew: FieldLayoutSkew(16),
            tile_pool_pages: 64,
            max_portals: 1,
        }
        .with_layer_diffusion(1, 0.0, 0.0),
    )
    .unwrap()
}

#[test]
fn static_layer_survives_partial_cow_wire_and_page_swaps() {
    let _fp = DeterministicFpGuard::enter();
    let mut g = grid();
    let mut peer = grid();
    let mut full = grid();
    let c = cell(4, 3, 1);
    let destination = cell(2, 2, 0);
    // Work unit 77 leaves x=5 pending on the first static row. Distinct
    // values bracket that cut and the x=2/3 and y=2/3 chunk seams.
    let samples = [
        cell(2, 0, 0),
        cell(3, 0, 0),
        cell(4, 0, 0),
        cell(5, 0, 0),
        cell(4, 2, 1),
        c,
    ];
    for field in [&mut g, &mut full] {
        field.set_wall(cell(0, 2, 0), true).unwrap();
        for (i, key) in samples.into_iter().enumerate() {
            field
                .set_cell(1, key, UtilityValue::try_new((i + 1) as f32).unwrap())
                .unwrap();
        }
        field.fill_open_layer(0, UtilityValue::ONE).unwrap();
        field
            .add_portal(FloorPortal {
                from: c,
                to: destination,
                weight: krisix::score::NormalizedScore::ONE,
            })
            .unwrap();
    }
    let mut snap = g.alloc_snapshot();
    let partial = g.finish_slices(Tick(0), 77, SimdMode::Auto).unwrap();
    assert_eq!(
        partial,
        SliceFinishReport {
            work_used: 77,
            completed: false
        }
    );
    g.capture_with_digest(&mut snap).unwrap();
    restore_grid_wire(&mut peer, &encode_grid_checkpoint_owned(&g).unwrap()).unwrap();
    let copies = g.cow_copy_count();
    g.finish_slices(Tick(0), 3, SimdMode::Auto).unwrap();
    assert!(g.cow_copy_count() > copies);
    g.restore(&snap).unwrap();
    assert_eq!(g.canonical_digest(), peer.canonical_digest());
    g.recycle(&mut snap).unwrap();
    for t in 0..4 {
        let single = full.finish_slices(Tick(t), 146, SimdMode::Scalar4).unwrap();
        assert!(single.completed);
        full.commit(Tick(t + 1)).unwrap();
        for (field, mode) in [(&mut g, SimdMode::Auto), (&mut peer, SimdMode::Scalar4)] {
            let r = field.finish_slices(Tick(t), 200, mode).unwrap();
            assert_eq!(
                r,
                SliceFinishReport {
                    work_used: if t == 0 { 69 } else { 146 },
                    completed: true
                }
            );
            assert!(!field.prepare_commit(Tick(t)).unwrap().will_publish());
            assert!(field.prepare_commit(Tick(t + 1)).unwrap().will_publish());
            field.commit(Tick(t + 1)).unwrap();
            assert_eq!(field.canonical_digest(), full.canonical_digest());
            for (i, key) in samples.into_iter().enumerate() {
                assert_eq!(field.sample(1, key).unwrap().value.get(), (i + 1) as f32);
            }
            assert_eq!(
                field.sample(1, destination).unwrap().value,
                UtilityValue::ZERO
            );
            assert!(field.sample(0, c).unwrap().value < UtilityValue::ONE);
        }
        assert_eq!(g.canonical_digest(), peer.canonical_digest());
    }
    g.clear_layer(1).unwrap();
    assert_eq!(g.sample(1, c).unwrap().value, UtilityValue::ZERO);
    assert_eq!(g.clear_layer(2), Err(SpatialError::InvalidField));
}

#[test]
fn cylinder_resumes_every_cell_across_wire_and_matches_immediate_ranking() {
    let g = grid();
    let center = cell(2, 3, 0);
    let generator = EqsGenerator::GridCylinder {
        center,
        radius: 3,
        floor_min: 0,
        floor_max: 1,
    };
    let mut expected = vec![];
    for f in 0..2 {
        for y in 0..6i32 {
            for x in 0..6i32 {
                if (x - 2).pow(2) + (y - 3).pow(2) <= 9 {
                    expected.push(cell(x as u16, y as u16, f));
                }
            }
        }
    }
    expected.sort_by_key(|&c| (c.floor, c));
    let mut pool = EqsPool::new_owned(1, 5).unwrap();
    let id = pool
        .submit(
            EqsRequest {
                generator,
                top_k: 5,
                timeout: TickDelta(10),
                ..Default::default()
            },
            g.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let ctx = EqsScoreContext {
        source: g.source_stamp(),
        agent: AgentId(0),
        query: id,
        query_tag: 0,
    };
    let scorer = |actual, target| {
        assert_eq!(actual, ctx);
        let TargetKey::Cell(c) = target else { panic!() };
        EqsCandidateVerdict::Score(
            UtilityValue::try_new(f32::from(c.floor * 3 + c.local_x)).unwrap(),
        )
    };
    let mut out = [EqsResult::default(); 5];
    let before = pool.canonical_digest();
    let report = evaluate_top_k_into(&g, generator, ctx, 100, 100, scorer, None, &mut out).unwrap();
    assert!(report.complete);
    assert_eq!(report.candidates_examined as usize, expected.len());
    assert_eq!(pool.canonical_digest(), before);
    let mut snap = pool.alloc_snapshot();
    for (i, &c) in expected.iter().enumerate() {
        assert_eq!(
            pool.step_queries_budgeted(
                Tick(0),
                1,
                1,
                &g,
                |ctx, t| {
                    assert_eq!(t, TargetKey::Cell(c));
                    scorer(ctx, t)
                },
                &mut []
            )
            .unwrap(),
            (1, 1, 0)
        );
        pool.capture(&mut snap).unwrap();
        let bytes = encode_eqs_checkpoint_owned(&snap).unwrap();
        decode_eqs_checkpoint_into(&bytes, &mut snap).unwrap();
        pool.restore(&snap).unwrap();
        assert_eq!(pool.query_state(id).unwrap().cursor, i + 1);
    }
    assert!(pool.ready_results(id, Tick(0)).is_none());
    assert_eq!(pool.ready_results(id, Tick(1)).unwrap(), out);
    for (floor_min, floor_max) in [(1, 0), (0, 2)] {
        assert_eq!(
            g.visit_region(
                GridRegion::Cylinder {
                    center,
                    radius: u16::MAX,
                    floor_min,
                    floor_max
                },
                false,
                |_| panic!()
            ),
            Err(SpatialError::InvalidField)
        );
    }
}

#[test]
fn preview_uses_committed_facts_without_changing_live_or_staged_work() {
    let first = TargetKey::positioned(cell(2, 0, 0), 7);
    let second = TargetKey::positioned(cell(3, 0, 0), 7);
    let effects = [FactEffect {
        key: FactKey(0),
        op: FactEffectOp::Set(FactValue::Target(second)),
        effect_type: EffectType::PlanOnly,
    }];
    let domain = CompiledDomain::bind(DomainSpec {
        facts: &[FactDef {
            kind: FactKind::Target,
            default: FactValue::Target(TargetKey::None),
        }],
        tasks: &[
            TaskDef::Compound {
                method_start: 0,
                method_len: 1,
            },
            TaskDef::Primitive {
                action: ActionId(2),
                default_target: TargetKey::None,
                target_fact: Some(FactKey(0)),
                precond_start: 0,
                precond_len: 0,
                exec_cond_start: 0,
                exec_cond_len: 0,
                effect_start: 0,
                effect_len: 1,
            },
        ],
        methods: &[MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            subtask_start: 0,
            subtask_len: 2,
        }],
        subtasks: &[TaskId(1), TaskId(1)],
        conditions: &[],
        effects: &effects,
    })
    .unwrap();
    let limits = PlannerLimits {
        max_facts: 1,
        max_depth: 3,
        max_frames: 3,
        max_plan_steps: 2,
        max_undo_entries: 2,
        max_expansions: 8,
    };
    let mut p = HtnPlanner::new_owned(&domain, limits, AgentId(4)).unwrap();
    let mut scratch = p.alloc_preview_buffers();
    let root = TaskId(0);
    p.set_fact(FactKey(0), FactValue::Target(first)).unwrap();
    p.begin_plan(root, Tick(0), TickDelta(5), ReplanMode::Replace)
        .unwrap();
    assert_eq!(p.finish_slices(Tick(0), 1).0, PlanOutcome::BudgetExhausted);
    let before = p.canonical_digest();
    assert_eq!(
        p.preview_plan(root, 1).unwrap(),
        (PlanOutcome::BudgetExhausted, vec![])
    );
    assert_eq!(p.canonical_digest(), before);
    assert_eq!(p.finish_slices(Tick(0), 1).0, PlanOutcome::BudgetExhausted);
    let before = p.canonical_digest();
    let mut preview = [PlanStep::default(); 2];
    let report = p
        .preview_plan_into(root, 3, &mut scratch, &mut preview)
        .unwrap();
    assert_eq!(report.outcome, PlanOutcome::Ready);
    assert_eq!(preview.map(|s| s.target), [first, second]);
    assert_eq!(p.canonical_digest(), before);
    assert_eq!(p.finish_slices(Tick(0), 1).0, PlanOutcome::Ready);
    assert_eq!(p.staged_plan().unwrap(), preview);
    p.commit(Tick(0), StepCommitOutcome::None).unwrap();
    assert!(p.active_plan().is_empty());
    p.commit(Tick(1), StepCommitOutcome::None).unwrap();
    assert_eq!(p.active_plan().len(), 2);
    p.set_fact(FactKey(0), FactValue::Target(TargetKey::Entity(9)))
        .unwrap();
    p.begin_plan(TaskId(1), Tick(1), TickDelta(5), ReplanMode::Replace)
        .unwrap();
    assert_eq!(p.finish_slices(Tick(1), 1).0, PlanOutcome::Ready);
    let before = p.canonical_digest();
    let active = p.active_plan().to_vec();
    let staged = p.staged_plan().unwrap().to_vec();
    let mut out = [PlanStep::default()];
    let report = p
        .preview_plan_into(root, 99, &mut scratch, &mut out)
        .unwrap();
    assert_eq!(
        report,
        PlanPreviewReport {
            outcome: PlanOutcome::Ready,
            steps_written: 1,
            total_steps: 2,
            truncated: true,
            expansions_used: 3
        }
    );
    assert_eq!(out[0].target, TargetKey::Entity(9));
    assert_eq!(
        p.preview_plan(root, 4).unwrap(),
        (PlanOutcome::Ready, vec![out[0], preview[1]])
    );
    assert_eq!(p.active_plan(), active);
    assert_eq!(p.staged_plan().unwrap(), staged);
    assert_eq!(p.canonical_digest(), before);
    for (limits, expected) in [
        (
            PlannerLimits {
                max_expansions: 2,
                ..limits
            },
            PlanOutcome::ExpansionLimitReached,
        ),
        (
            PlannerLimits {
                max_plan_steps: 1,
                ..limits
            },
            PlanOutcome::CapacityExceeded,
        ),
    ] {
        let p = HtnPlanner::new_owned(&domain, limits, AgentId(4)).unwrap();
        assert_eq!(p.preview_plan(root, 99).unwrap(), (expected, vec![]));
    }
}
