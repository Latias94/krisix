//! Independent forward shortest paths and synchronous query publication contracts.
#![forbid(unsafe_code)]

use core::num::{NonZeroU16, NonZeroU32};
use krisix::{
    identity::{ActionId, AgentId, CellKey, TargetKey},
    score::{NormalizedScore, UtilityValue},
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

#[test]
fn weighted_graph_prefixes_match_scalar_dijkstra_during_diffusion() {
    let _fp = DeterministicFpGuard::enter();
    // Node 2 wins the cost-2 tie despite following node 1 in the CSR table.
    let keys = [30, 80, 10, 50, 40, 60, 70, 20, 90];
    let nodes = keys.map(TargetKey::Entity);
    let rows = [0, 8, 10, 12, 13, 13, 13, 13, 14, 14];
    let cols = [1, 4, 5, 1, 2, 3, 6, 7, 0, 3, 3, 1, 2, 8];
    let mut weights = [NormalizedScore::ONE; 14];
    weights[2] = NormalizedScore::ZERO;
    weights[8] = NormalizedScore::try_new(0.25).unwrap();
    let mut graph = TacticalGraphField::new_owned(
        GraphConfig {
            diffusion: 0.5,
            ..GraphConfig::default()
        },
        &nodes,
        &rows,
        &cols,
        &weights,
    )
    .unwrap();
    graph.set_node_blocked(4, true).unwrap();
    graph.set_node_value(0, 1, UtilityValue::ONE).unwrap();
    let prices = [9, 1, 1, 2, 2, 8, 0, u32::MAX, 13, 1, 3, 4, 1, 1];
    let price = |from: u32, offset: u32, to: u32, weight: NormalizedScore| {
        let edge = (rows[from as usize] + offset) as usize;
        assert_eq!((to, weight), (cols[edge], weights[edge]));
        assert_ne!(to, 4);
        assert_ne!(weight, NormalizedScore::ZERO);
        NonZeroU32::new(prices[edge])
    };
    // Explicit adjacency excludes blocked 4, uncoupled 5 and callback-filtered 6.
    // The path through 7 exceeds u32::MAX by one when starting at 0.
    let edges = [
        (0, 1, 9),
        (0, 1, 2),
        (0, 2, 2),
        (0, 3, 8),
        (0, 7, u32::MAX),
        (1, 0, 13),
        (1, 3, 1),
        (2, 3, 3),
        (2, 1, 4),
        (3, 2, 1),
        (7, 8, 1),
    ];
    assert_eq!(graph.reachable_scratch_requirements().nodes, keys.len());
    let mut owned = graph.alloc_reachable_scratch();
    let (mut d, mut h, mut p) = ([0; 9], [0; 9], [0; 9]);
    let mut borrowed = GraphReachableScratch::from_buffers(&mut d, &mut h, &mut p);
    let mut out = [ReachableNode::default(); 9];
    let revision = graph.revision();
    for (work, scratch) in [(1, &mut borrowed), (100, &mut owned)] {
        graph.step_slice(Tick(4), work).unwrap();
        let before = graph.canonical_digest();
        for start in [0, 1, 2, 3, 7, 8] {
            for budget in [0, 1, 2, 3, 12, 13, u32::MAX] {
                let expected: Vec<_> =
                    krisix_oracle::reachability_ref::graph_reachable(&keys, &edges, start, budget)
                        .into_iter()
                        .map(|(i, cost)| ReachableNode {
                            node_index: i as u32,
                            target: nodes[i],
                            cost,
                        })
                        .collect();
                for cap in 0..=out.len() {
                    let report = graph
                        .reachable_from_into(start, budget, price, scratch, &mut out[..cap])
                        .unwrap();
                    assert_eq!(report.revision, revision);
                    assert_eq!(report.truncated, expected.len() > cap);
                    assert_eq!(&out[..report.written], &expected[..expected.len().min(cap)]);
                }
            }
        }
        for bad in [4, nodes.len(), usize::MAX] {
            assert_eq!(
                graph.reachable_from_into(bad, 10, price, scratch, &mut out),
                Err(SpatialError::InvalidField)
            );
        }
        assert_eq!(graph.canonical_digest(), before);
    }
    assert_eq!(graph.commit(Tick(4)).unwrap(), revision);
    assert_eq!(graph.commit(Tick(5)).unwrap().0, revision.0 + 1);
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
                weight: NormalizedScore::ONE,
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
    assert_eq!(g.cow_copy_count(), copies);
    let delta = encode_grid_delta_owned(&snap, &g).unwrap();
    let mut peer_base = peer.alloc_snapshot();
    peer.capture(&mut peer_base).unwrap();
    restore_grid_delta(&mut peer, &delta).unwrap();
    assert_eq!(peer.canonical_digest(), g.canonical_digest());
    assert_eq!(peer.cow_copy_count(), 0);
    peer.restore(&peer_base).unwrap();
    peer.recycle(&mut peer_base).unwrap();
    // Finish the static cells before the dynamic portal detaches its destination.
    assert_eq!(g.step_slice(Tick(0), 64, SimdMode::Auto).unwrap(), 64);
    assert_eq!(g.cow_copy_count(), copies);
    assert_eq!(g.step_slice(Tick(0), 1, SimdMode::Auto).unwrap(), 1);
    assert_eq!(g.cow_copy_count(), copies + 1);
    let before_static_portal = g.cow_copy_count();
    assert_eq!(g.step_slice(Tick(0), 1, SimdMode::Auto).unwrap(), 1);
    assert_eq!(g.cow_copy_count(), before_static_portal);
    g.commit(Tick(1)).unwrap();
    assert_eq!(g.cow_copy_count(), before_static_portal);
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
fn static_only_pass_uses_no_spares_and_preserves_rebase_scratch() {
    let _fp = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunks_x: 2,
        max_portals: 2,
        tile_pool_pages: 4,
        update_policy: UpdatePolicy::DirtyEvent,
        ..GridConfig::default()
    };
    assert!(cfg.is_layer_static(0));
    assert_eq!(cfg.min_tile_pool_pages().unwrap(), 4);
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let kept = g.local_to_cell(0, 0, 2).unwrap();
    g.set_cell(0, kept, UtilityValue::ONE).unwrap();
    for x in [0, 1] {
        g.add_portal(FloorPortal {
            from: g.local_to_cell(0, 0, x).unwrap(),
            to: kept,
            weight: NormalizedScore::ONE,
        })
        .unwrap();
    }
    let mut snapshot = g.alloc_snapshot();
    g.capture(&mut snapshot).unwrap();
    let rev = g.revision();
    assert_eq!(g.free_pages(), 0);
    for t in 0..2 {
        assert_eq!(g.step_slice(Tick(t), 8, SimdMode::Auto).unwrap(), 8);
        assert_eq!(g.step_slice(Tick(t), 1, SimdMode::Auto).unwrap(), 1);
        assert_eq!(g.portal_cursor(), 1);
        if t == 0 {
            g.mark_dirty();
        }
        assert_eq!(g.step_slice(Tick(t), 1, SimdMode::Auto).unwrap(), 1);
        assert_eq!(g.commit(Tick(t)).unwrap().0, rev.0 + t);
        assert_eq!(g.commit(Tick(t + 1)).unwrap().0, rev.0 + t + 1);
        assert_eq!(g.sample(0, kept).unwrap().value, UtilityValue::ONE);
        assert_eq!(g.cow_copy_count(), 0);
    }
    assert!(!g.should_start_update(Tick(2)));
    g.recycle(&mut snapshot).unwrap();
    g.shift_origin(1, 0).unwrap();
    assert_eq!(g.sample(0, kept).unwrap().value, UtilityValue::ONE);
    let exposed = g.local_to_cell(0, 0, 2).unwrap();
    assert_eq!(g.sample(0, exposed).unwrap().value, UtilityValue::ZERO);
}

// Wire v1 fixture: one open 2x2 tile, first cell completed, no portals.
// Recompute the digest independently so a forged back value passes hashing.
fn partial_tile_digest(cp: &[u8]) -> [u8; 32] {
    let mut h = krisix::snapshot::CanonicalHasher::new(b"spatial.grid.v1");
    for range in [0..32, 64..72, 72..76, 76..80, 80..83, 83..91, 103..107] {
        h.update(&cp[range]);
    }
    for value in cp[115..135].as_chunks::<4>().0 {
        h.update(value);
    }
    h.update(&0u64.to_le_bytes());
    h.finalize()
}

#[test]
fn static_wire_checks_merged_front_even_with_a_matching_forged_digest() {
    let _fp = DeterministicFpGuard::enter();
    // One spare suffices for the front write under a retained snapshot.
    let cfg = GridConfig {
        tile_pool_pages: 3,
        ..GridConfig::default()
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let key = g.local_to_cell(0, 0, 0).unwrap();
    g.set_cell(0, key, UtilityValue::ONE).unwrap();
    g.step_slice(Tick(0), 1, SimdMode::Auto).unwrap();
    let mut base = g.alloc_snapshot();
    g.capture(&mut base).unwrap();
    let before = g.canonical_digest();
    let mut peer = ChunkedGridField::new_owned(cfg).unwrap();
    restore_grid_wire(&mut peer, &encode_grid_checkpoint_owned(&g).unwrap()).unwrap();
    let mut retained = peer.alloc_snapshot();
    peer.capture(&mut retained).unwrap();
    g.set_cell(0, key, UtilityValue::try_new(2.0).unwrap())
        .unwrap();
    assert!(!g.is_slice_in_progress());
    g.step_slice(Tick(1), 1, SimdMode::Auto).unwrap();
    let cp = encode_grid_checkpoint_owned(&g).unwrap();
    let dl = encode_grid_delta_owned(&base, &g).unwrap();
    assert_eq!(partial_tile_digest(&cp), g.canonical_digest());
    assert_eq!(&cp[115..119], &cp[119..123]);
    assert_eq!(dl.len(), 188); // Header plus one front and one back record.
    assert_eq!(&dl[148..152], &dl[172..176]);
    for forged in [1.0_f32, 3.0] {
        let mut bad_cp = cp.clone();
        bad_cp[119..123].copy_from_slice(&forged.to_le_bytes());
        let digest = partial_tile_digest(&bad_cp);
        bad_cp[32..64].copy_from_slice(&digest);
        let mut bad_dl = dl.clone();
        bad_dl[64..96].copy_from_slice(&digest);
        if forged == 1.0 {
            // Omit the patch to inherit the old logical back after a front edit.
            bad_dl.truncate(168);
            bad_dl[164..168].fill(0);
        } else {
            bad_dl[172..176].copy_from_slice(&forged.to_le_bytes());
        }
        assert_eq!(
            restore_grid_wire(&mut peer, &bad_cp),
            Err(SpatialError::InvalidField)
        );
        assert_eq!(
            restore_grid_delta(&mut peer, &bad_dl),
            Err(SpatialError::InvalidField)
        );
        assert_eq!(peer.canonical_digest(), before);
        assert_eq!(peer.cow_copy_count(), 0);
    }
    restore_grid_delta(&mut peer, &dl).unwrap();
    assert_eq!(peer.cow_copy_count(), 1);
    assert_eq!(encode_grid_checkpoint_owned(&peer).unwrap(), cp);
    peer.restore(&retained).unwrap();
    restore_grid_wire(&mut peer, &cp).unwrap();
    assert_eq!(peer.cow_copy_count(), 2);
    assert_eq!(peer.canonical_digest(), g.canonical_digest());
    peer.recycle(&mut retained).unwrap();
    g.recycle(&mut base).unwrap();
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
