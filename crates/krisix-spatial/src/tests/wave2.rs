use super::*;
use core::num::NonZeroU16;
use krisix::{
    brain::QuotaKeying,
    identity::{CellKey, SlotId},
};

fn grid_config() -> GridConfig {
    GridConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        layers: 2,
        tile_pool_pages: 32,
        ..config()
    }
}
fn graph_config() -> GraphConfig {
    GraphConfig {
        layers: 2,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 1.0,
        decay: 0.0,
        layer_params: [None; MAX_LAYERS],
    }
}
fn cell(x: u16, y: u16) -> CellKey {
    CellKey {
        chunk_x: i32::from(x / 4),
        chunk_y: i32::from(y / 4),
        local_x: x % 4,
        local_y: y % 4,
        floor: 0,
    }
}
fn read(g: &ChunkedGridField<'_>, layer: u8, key: CellKey) -> f32 {
    g.sample(layer, key).unwrap().value.get()
}

#[test]
fn layer_override_validation_and_wire_canonicalization() {
    for (l, d, r) in [
        (2, 1.0, 1.0),
        (255, 0.0, 0.0),
        (1, f32::NAN, 0.0),
        (0, 0.0, f32::INFINITY),
        (1, -0.5, 0.0),
        (1, 1.0, 1.1),
    ] {
        assert_eq!(
            grid_config().with_layer_diffusion(l, d, r).validate(),
            Err(SpatialError::InvalidField)
        );
        assert_eq!(
            graph_config().with_layer_diffusion(l, d, r).validate(),
            Err(SpatialError::InvalidField)
        );
    }
    let raw = grid_config().with_layer_diffusion(1, -0.0, f32::from_bits(1));
    let zero = grid_config().with_layer_diffusion(1, 0.0, 0.0);
    assert_eq!(raw.logical_config_hash(), zero.logical_config_hash());
    assert!(raw.is_layer_static(1));
    assert!(!raw.is_layer_static(0));
    assert!(!zero.with_layer_diffusion(1, 0.0, 0.5).is_layer_static(1));
    assert_ne!(
        raw.logical_config_hash(),
        grid_config().logical_config_hash()
    );
    let bytes = encode_grid_config_owned(&raw).unwrap();
    assert_eq!(bytes, encode_grid_config_owned(&zero).unwrap());
    let cfg = decode_grid_config(&bytes, FieldLayoutSkew(0), 32).unwrap();
    assert_eq!(cfg.layer_diffusion(1).decay.to_bits(), 0);
    assert_eq!(cfg.layer_diffusion(0).diffusion, 1.0);
    assert_ne!(
        graph_config().logical_config_hash(),
        graph_config()
            .with_layer_diffusion(1, 0.0, 0.5)
            .logical_config_hash()
    );
    let mut bad = bytes;
    bad[31] = 2;
    assert!(decode_grid_config(&bad, FieldLayoutSkew(0), 32).is_err());
}

#[test]
fn static_tiles_keep_both_physical_pages_through_mixed_publication() {
    let _guard = DeterministicFpGuard::enter();
    // Four spares cover exactly the dynamic layer, even across a layer boundary.
    let cfg = GridConfig {
        tile_pool_pages: 20,
        ..grid_config()
    }
    .with_layer_diffusion(0, 0.0, 0.0);
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    g.fill_open_layer(0, UtilityValue::ONE).unwrap();
    let mut before = g.alloc_snapshot();
    let mut after = g.alloc_snapshot();
    g.capture(&mut before).unwrap();
    assert_eq!(g.step_slice(Tick(0), 128, SimdMode::Auto), Ok(128));
    assert_eq!(g.cow_copy_count(), 4);
    g.commit(Tick(1)).unwrap();
    g.capture(&mut after).unwrap();
    assert_eq!(&before.front_pages[..4], &after.front_pages[..4]);
    assert_eq!(&before.back_pages[..4], &after.back_pages[..4]);
    for &page in &after.back_pages[..4] {
        assert!(g.wire_page(page).iter().all(|&v| v == 0.0));
    }
    assert_eq!(&after.back_pages[4..], &before.front_pages[4..]);
    g.recycle(&mut before).unwrap();
    g.step_slice(Tick(1), 65, SimdMode::Auto).unwrap();
    assert!(g.is_slice_in_progress());
    let rev = g.revision();
    // A static front edit still needs all four shared pages. The dynamic
    // slice has used one spare, so the failure must leave progress intact.
    assert_eq!(g.clear_layer(0), Err(SpatialError::CapacityExceeded));
    assert!(g.is_slice_in_progress());
    assert_eq!(g.revision(), rev);
    g.recycle(&mut after).unwrap();
    g.clear_layer(0).unwrap();
    assert!(!g.is_slice_in_progress());
    assert_eq!(g.revision().0, rev.0 + 1);
}

#[test]
fn grid_layers_control_stencil_and_portals_across_checkpoint_and_delta() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = grid_config().with_layer_diffusion(1, 0.0, 0.5);
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let from = cell(2, 2);
    let to = cell(6, 6);
    for l in 0..2 {
        g.set_cells_batch(l, &[(from, 8.0)]).unwrap();
    }
    g.add_portal(FloorPortal {
        from,
        to,
        weight: NormalizedScore::ONE,
    })
    .unwrap();
    let mut base = g.alloc_snapshot();
    g.capture_with_digest(&mut base).unwrap();
    let mut other = ChunkedGridField::new_owned(cfg).unwrap();
    restore_grid_wire(&mut other, &encode_grid_checkpoint_owned(&g).unwrap()).unwrap();
    g.step_slice(Tick(0), 129, SimdMode::Auto).unwrap();
    let delta = encode_grid_delta_owned(&base, &g).unwrap();
    restore_grid_delta(&mut other, &delta).unwrap();
    assert_eq!(other.canonical_digest(), g.canonical_digest());
    for field in [&mut g, &mut other] {
        field.step_slice(Tick(0), 1, SimdMode::Scalar4).unwrap();
        assert!(!field.prepare_commit(Tick(0)).unwrap().will_publish());
        assert!(field.prepare_commit(Tick(1)).unwrap().will_publish());
        field.commit(Tick(1)).unwrap();
        assert_eq!(read(field, 0, to), 2.0);
        assert_eq!(read(field, 0, cell(2, 3)), 2.0);
        assert_eq!(read(field, 1, to), 0.0);
        assert_eq!(read(field, 1, from), 4.0);
        assert!(field.remove_portal(from, to).unwrap());
        assert!(!field.remove_portal(from, to).unwrap());
    }
    assert_eq!(other.recycle(&mut base), Err(SpatialError::InvalidField));
    g.recycle(&mut base).unwrap();
    g.recycle(&mut base).unwrap();
}

#[test]
fn region_order_clipping_signed_extrema_and_top_k() {
    let mut g = ChunkedGridField::new_owned(grid_config()).unwrap();
    let center = cell(3, 3);
    let disk = GridRegion::Disk { center, radius: 3 };
    let rect = GridRegion::Rect {
        min: cell(2, 2),
        max: cell(5, 5),
    };
    let diamond = GridRegion::Manhattan {
        center: cell(0, 0),
        radius: 2,
    };
    g.set_walls_batch(&[(center, true), (cell(4, 4), true)])
        .unwrap();
    assert_eq!(g.revision(), FieldRevision(1));
    for (region, open, n) in [
        (disk, true, 27),
        (rect, false, 16),
        (diamond, false, 6),
        (
            GridRegion::Disk {
                center,
                radius: u16::MAX,
            },
            false,
            64,
        ),
    ] {
        let mut keys = vec![];
        g.visit_region(region, open, |k| keys.push(k)).unwrap();
        assert_eq!(keys.len(), n);
        assert!(keys.windows(2).all(|w| w[0] < w[1]));
        let mut out = [EqsResult::default(); 3];
        assert_eq!(
            g.top_k_into(region, open, |_| Some(UtilityValue::ONE), &mut out),
            Ok(3)
        );
        assert_eq!(
            out.map(|r| r.target),
            [0, 1, 2].map(|i| TargetKey::Cell(keys[i]))
        );
    }
    g.set_cells_batch(0, &[(cell(5, 5), 2.0), (cell(5, 5), 4.0)])
        .unwrap();
    g.set_cells_batch(1, &[(cell(2, 2), 6.0)]).unwrap();
    let evaluate = |c| Some(read(&g, 0, c) - 2.0 * read(&g, 1, c));
    assert_eq!(
        g.arg_max_in_region(rect, true, evaluate),
        Ok(Some((cell(5, 5), 4.0)))
    );
    assert_eq!(
        g.arg_min_in_region(rect, true, evaluate),
        Ok(Some((cell(2, 2), -12.0)))
    );
    assert_eq!(
        g.arg_max_in_region(rect, true, |_| Some(-2.0)),
        Ok(Some((cell(2, 2), -2.0)))
    );
    assert_eq!(g.arg_min_in_region(rect, true, |_| None), Ok(None));
    for bad in [f32::NAN, f32::NEG_INFINITY] {
        assert_eq!(
            g.arg_min_in_region(rect, false, |_| Some(bad)),
            Err(SpatialError::InvalidField)
        );
    }
    for bad in [
        GridRegion::Rect {
            min: cell(4, 2),
            max: cell(3, 5),
        },
        GridRegion::Disk {
            center: cell(8, 0),
            radius: 0,
        },
        GridRegion::Manhattan {
            center: CellKey { floor: 1, ..center },
            radius: 0,
        },
    ] {
        assert_eq!(
            g.visit_region(bad, false, |_| panic!()),
            Err(SpatialError::InvalidField)
        );
    }
    g.shift_origin(1, 0).unwrap();
    assert!(g.visit_region(disk, true, |_| panic!()).is_err());
}

#[test]
fn stamps_cover_metrics_falloffs_blends_and_atomic_preflight() {
    let _guard = DeterministicFpGuard::enter();
    let mut g = ChunkedGridField::new_owned(grid_config()).unwrap();
    let center = cell(3, 3);
    let spec = StampSpec {
        layer: 0,
        center,
        radius: 1,
        strength: 8.0,
        shape: StampShape::Square,
        falloff: StampFalloff::Quadratic,
        blend: StampBlend::Replace,
    };
    g.splat_stamp_ex(spec).unwrap();
    assert_eq!(read(&g, 0, cell(4, 4)), 2.0);
    let cone = StampSpec {
        shape: StampShape::Cone {
            dir_x: 2.0,
            dir_y: 0.0,
            cos_half_angle: 0.9,
        },
        falloff: StampFalloff::Constant,
        blend: StampBlend::Max,
        ..spec
    };
    let sub = StampSpec {
        shape: StampShape::Disk,
        blend: StampBlend::Sub,
        falloff: StampFalloff::Linear,
        ..spec
    };
    g.splat_stamps_ex_batch(&[cone, sub]).unwrap();
    assert_eq!(g.revision(), FieldRevision(2));
    assert_eq!(read(&g, 0, cell(4, 3)), 4.0);
    assert_eq!(read(&g, 0, cell(2, 3)), 0.0);
    assert_eq!(read(&g, 0, cell(4, 4)), 2.0);
    let before = g.canonical_digest();
    for invalid in [
        StampSpec {
            strength: f32::NAN,
            ..spec
        },
        StampSpec { layer: 2, ..spec },
        StampSpec {
            shape: StampShape::Cone {
                dir_x: 0.0,
                dir_y: 0.0,
                cos_half_angle: 0.5,
            },
            ..spec
        },
    ] {
        assert_eq!(
            g.splat_stamps_ex_batch(&[spec, invalid]),
            Err(SpatialError::InvalidField)
        );
    }
    assert!(
        g.set_cells_batch(0, &[(center, 5.0), (center, f32::INFINITY)])
            .is_err()
    );
    assert!(
        g.set_walls_batch(&[(center, true), (cell(8, 0), true)])
            .is_err()
    );
    assert_eq!(before, g.canonical_digest());
    let mut tight = ChunkedGridField::new_owned(GridConfig {
        tile_pool_pages: 17,
        ..grid_config()
    })
    .unwrap();
    let mut snap = tight.alloc_snapshot();
    tight.capture_with_digest(&mut snap).unwrap();
    assert_eq!(
        tight.splat_stamp_ex(spec),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(
        tight.set_walls_batch(&[(center, true)]),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(
        tight.set_cells_batch(0, &[(center, 1.0), (cell(5, 5), 1.0)]),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(Some(tight.canonical_digest()), snap.canonical_digest());
    tight
        .splat_stamps_ex_batch(
            &[StampSpec {
                radius: 0,
                blend: StampBlend::Add,
                ..spec
            }; 2],
        )
        .unwrap();
    assert_eq!(read(&tight, 0, center), 16.0);
    tight.restore(&snap).unwrap();
    tight.recycle(&mut snap).unwrap();
}

fn flow_cfg() -> FlowConfig {
    FlowConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 1,
        floors: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        max_goals: 3,
        max_portals: 2,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 10,
    }
}

#[test]
fn weighted_solve_and_direction_resume_at_every_slice() {
    let _guard = DeterministicFpGuard::enter();
    let mut f = FlowField::new_owned(flow_cfg()).unwrap();
    let mut peer = FlowField::new_owned(flow_cfg()).unwrap();
    let a = cell(0, 1);
    let b = cell(7, 1);
    assert_eq!(f.sample_direction_smooth(a), None);
    f.set_weighted_goal(a, u32::MAX).unwrap();
    f.set_goal(b).unwrap();
    f.set_weighted_goal(b, 3).unwrap();
    assert_eq!(f.goals().len(), 2);
    f.set_traversal_costs_batch(&[(cell(0, 3), 0), (cell(1, 3), 4)])
        .unwrap();
    let mut snap = f.alloc_snapshot();
    for _ in 0..32 {
        f.step_slice(Tick(0), 1).unwrap();
        let payload = encode_flow_checkpoint_owned(&f).unwrap();
        restore_flow_wire(&mut peer, &payload).unwrap();
        assert_eq!(peer.canonical_digest(), f.canonical_digest());
        f.capture_with_digest(&mut snap).unwrap();
        assert_eq!(
            f.prepare_restore(&snap).unwrap().canonical_digest(),
            snap.canonical_digest()
        );
        if f.has_staged_commit() {
            break;
        }
    }
    assert!(!f.prepare_commit(Tick(0)).unwrap().will_publish());
    assert!(f.prepare_commit(Tick(1)).unwrap().will_publish());
    f.commit(Tick(1)).unwrap();
    assert_eq!(f.sample_flow(a).unwrap().cost, 73);
    assert_eq!(f.sample_flow(b).unwrap().cost, 3);
    assert_eq!(f.sample_direction_smooth(a), Some((1.0, 0.0)));
    assert_eq!(f.sample_direction_smooth(b), None);
    assert_eq!(f.sample_direction_smooth(cell(0, 3)), None);
    let (dx, dy) = f.sample_direction_smooth(cell(5, 3)).unwrap();
    assert!(dx > 0.0 && dy < 0.0 && (dx * dx + dy * dy - 1.0).abs() < 1e-6);
    assert_eq!(peer.recycle(&mut snap), Err(SpatialError::InvalidField));
    f.recycle(&mut snap).unwrap();
    f.recycle(&mut snap).unwrap();
}

#[test]
fn flow_shift_retains_overlap_and_restores_across_origins() {
    let cfg = flow_cfg();
    let mut f = FlowField::new_owned(cfg).unwrap();
    let a = cell(0, 0);
    let b = cell(4, 1);
    let c = cell(7, 2);
    let goal = FlowGoal {
        cell: b,
        base_cost: 11,
    };
    f.replace_goals(&[
        goal,
        FlowGoal {
            cell: a,
            base_cost: 1,
        },
    ])
    .unwrap();
    assert_eq!(f.goals()[0].cell, a);
    f.set_traversal_costs_batch(&[(a, 0), (b, 2), (c, 7)])
        .unwrap();
    for from in [a, b] {
        f.add_portal(FlowPortal {
            from,
            to: c,
            cost: NonZeroU16::new(2).unwrap(),
        })
        .unwrap();
    }
    f.step_slice(Tick(0), 1).unwrap();
    let before = f.canonical_digest();
    assert!(f.replace_goals(&[goal, goal]).is_err());
    assert!(
        f.set_traversal_costs_batch(&[(a, 1), (cell(8, 0), 1)])
            .is_err()
    );
    assert!(f.shift_origin(i32::MAX, 0).is_err());
    assert_eq!(f.canonical_digest(), before);
    let mut s = f.alloc_snapshot();
    f.capture_with_digest(&mut s).unwrap();
    let topology = f.topology_revision();
    f.shift_origin(1, 0).unwrap();
    assert_eq!(f.topology_revision(), FieldRevision(topology.0 + 1));
    assert_eq!(f.status(), FlowStatus::Dirty);
    assert_eq!(f.origin_chunk(), (1, 0));
    assert_eq!(f.goals(), &[goal]);
    assert_eq!(f.traversal_cost(a), None);
    assert_eq!(f.traversal_cost(c), Some(7));
    assert_eq!(f.traversal_cost(cell(8, 0)), Some(1));
    assert_eq!(f.portals().len(), 1);
    assert_eq!(f.portals().next().unwrap().from, b);
    assert_eq!(f.config().logical_config_hash(), cfg.logical_config_hash());
    f.step_slice(Tick(1), 2).unwrap();
    let mut peer = FlowField::new_owned(cfg).unwrap();
    restore_flow_wire(&mut peer, &encode_flow_checkpoint_owned(&f).unwrap()).unwrap();
    assert_eq!(peer.origin_chunk(), (1, 0));
    assert_eq!(peer.goals(), &[goal]);
    for state in [&mut peer, &mut f] {
        state.step_slice(Tick(2), 100).unwrap();
        state.commit(Tick(3)).unwrap();
    }
    assert_eq!(peer.canonical_digest(), f.canonical_digest());
    assert!(f.remove_portal(b, c).unwrap());
    assert!(!f.remove_portal(b, c).unwrap());
    f.restore(&s).unwrap();
    assert_eq!(f.origin_chunk(), (0, 0));
    assert_eq!(f.canonical_digest(), before);
    f.recycle(&mut s).unwrap();
}

fn network(weight: NormalizedScore) -> TacticalGraphField<'static> {
    TacticalGraphField::new_owned(
        graph_config().with_layer_diffusion(1, 0.0, 0.25),
        &[0, 1, 2, 3, 4].map(TargetKey::Entity),
        &[0, 3, 5, 6, 6, 7],
        &[1, 2, 3, 0, 4, 4, 0],
        &[
            weight,
            NormalizedScore::ZERO,
            NormalizedScore::ONE,
            NormalizedScore::ONE,
            NormalizedScore::ONE,
            NormalizedScore::ONE,
            NormalizedScore::ONE,
        ],
    )
    .unwrap()
}

#[test]
fn graph_weights_are_mutable_and_validate_mid_row_using_snapshot_weights() {
    let _guard = DeterministicFpGuard::enter();
    let mut g = network(NormalizedScore::ONE);
    let mut peer = network(NormalizedScore::ZERO);
    assert_eq!(g.source_id(), peer.source_id());
    assert_ne!(g.canonical_digest(), peer.canonical_digest());
    assert_eq!(g.node_key(1), Some(TargetKey::Entity(1)));
    assert_eq!(g.target_to_node_index(TargetKey::Entity(1)), Some(1));
    assert!(g.neighbors(usize::MAX).is_none());
    assert_eq!(g.neighbors(0).unwrap().0, &[1, 2, 3]);
    g.set_node_value(0, 1, value(8.0)).unwrap();
    g.set_node_value(1, 0, value(8.0)).unwrap();
    g.step_slice(Tick(0), 100).unwrap();
    assert!(g.prepare_commit(Tick(1)).unwrap().will_publish());
    let rev = g.revision();
    g.set_directed_edge_weight(0, 3, NormalizedScore::ZERO)
        .unwrap();
    assert_eq!(g.revision(), FieldRevision(rev.0 + 1));
    assert!(!g.prepare_commit(Tick(1)).unwrap().will_publish());
    assert!(g.set_edge_weight(0, 3, NormalizedScore::ONE).is_err());
    assert!(
        g.set_directed_edge_weight(0, 4, NormalizedScore::ONE)
            .is_err()
    );
    g.step_slice(Tick(1), 1).unwrap();
    let mut snap = g.alloc_snapshot();
    g.capture(&mut snap).unwrap();
    let bytes = encode_graph_checkpoint_owned(&snap).unwrap();
    snap.mark_recycled();
    assert!(!snap.is_valid());
    assert_eq!(snap.canonical_digest(), None);
    decode_graph_checkpoint_into(&bytes, &mut snap).unwrap();
    let token = peer.prepare_restore(&snap).unwrap();
    assert_eq!(token.canonical_digest(), Some(g.canonical_digest()));
    peer.publish_restore(token);
    snap.edge_weights[1] = NormalizedScore::ONE;
    assert!(peer.prepare_restore(&snap).is_err());
    assert_eq!(g.neighbors(0), peer.neighbors(0));
    for field in [&mut g, &mut peer] {
        field.step_slice(Tick(2), 100).unwrap();
        field.commit(Tick(3)).unwrap();
        assert_eq!(field.sample_node(0, 0).unwrap().value, value(8.0));
        assert_eq!(field.sample_node(1, 0).unwrap().value, value(6.0));
    }
    assert_eq!(g.canonical_digest(), peer.canonical_digest());
}

#[test]
#[should_panic(expected = "stale PreparedGraphRestore")]
fn graph_partial_work_invalidates_restore_even_without_revision_change() {
    let mut g = network(NormalizedScore::ONE);
    let mut s = g.alloc_snapshot();
    g.capture(&mut s).unwrap();
    let token = g.prepare_restore(&s).unwrap();
    g.step_slice(Tick(0), 1).unwrap();
    g.publish_restore(token);
}

#[test]
#[should_panic(expected = "stale PreparedEqsRestore")]
fn eqs_work_invalidates_restore() {
    let mut p = EqsPool::new_owned(1, 1).unwrap();
    submit(&mut p, 1);
    let mut s = p.alloc_snapshot();
    p.capture(&mut s).unwrap();
    let token = p.prepare_restore(&s).unwrap();
    p.step_queries(Tick(0), 1, &Source, |_, _| None, &mut [])
        .unwrap();
    p.publish_restore(token);
}

fn request(generator: EqsGenerator) -> EqsRequest {
    EqsRequest {
        generator,
        query_tag: 77,
        agent: AgentId(9),
        top_k: 4,
        timeout: TickDelta(20),
        ..Default::default()
    }
}

#[test]
fn local_grid_context_filter_and_probe_accounting_survive_wire() {
    let mut g = ChunkedGridField::new_owned(grid_config()).unwrap();
    let center = cell(3, 3);
    g.set_wall(center, true).unwrap();
    let generator = EqsGenerator::GridRadius {
        center,
        radius: 1,
        open_only: true,
    };
    let mut pool = EqsPool::new_owned(1, 4).unwrap();
    let source = g.source_stamp();
    let id = pool.submit(request(generator), source, Tick(0)).unwrap();
    let ctx = EqsScoreContext {
        query: id,
        agent: AgentId(9),
        source,
        query_tag: 77,
    };
    let mut seen = vec![];
    assert_eq!(
        pool.step_queries_budgeted(Tick(0), 4, 0, &g, |_, _| panic!(), &mut []),
        Ok((0, 0, 0))
    );
    assert_eq!(
        pool.step_queries_budgeted(
            Tick(0),
            4,
            1,
            &g,
            |context, t| {
                assert_eq!(context, ctx);
                seen.push(t);
                if seen.len() == 1 {
                    EqsCandidateVerdict::FilteredOut
                } else {
                    EqsCandidateVerdict::ProbeDenied
                }
            },
            &mut []
        ),
        Ok((2, 1, 0))
    );
    roundtrip(&mut pool);
    let s = pool.query_state(id).unwrap();
    assert_eq!((s.cursor, s.generator, s.query_tag), (2, generator, 77));
    assert_eq!(
        pool.step_queries_budgeted(
            Tick(1),
            1,
            3,
            &g,
            |context, t| {
                assert_eq!(context, ctx);
                seen.push(t);
                EqsCandidateVerdict::Score(UtilityValue::ONE)
            },
            &mut []
        ),
        Ok((1, 1, 0))
    );
    assert_eq!(
        pool.step_queries_on_grid(
            Tick(2),
            10,
            &g,
            |context, t| {
                assert_eq!(context, ctx);
                seen.push(t);
                Some(value(2.0))
            },
            &mut []
        ),
        Ok((1, 0))
    );
    assert_eq!(
        seen,
        [cell(2, 3), cell(3, 2), cell(3, 4), cell(4, 3)].map(TargetKey::Cell)
    );
    assert!(pool.ready_results(id, Tick(2)).is_none());
    assert_eq!(pool.ready_results(id, Tick(3)).unwrap()[0].target, seen[3]);
    let mut snap = pool.alloc_snapshot();
    pool.capture(&mut snap).unwrap();
    assert_eq!(
        pool.prepare_restore(&snap).unwrap().canonical_digest(),
        Some(pool.canonical_digest())
    );
    snap.slots[0].query_tag += 1;
    assert!(pool.prepare_restore(&snap).is_err());
    snap.mark_recycled();
    assert!(!snap.is_valid());
    assert_eq!(snap.canonical_digest(), None);
}

#[test]
fn graph_hops_respects_closed_edges_blocked_nodes_cycles_and_depth() {
    let mut g = network(NormalizedScore::ONE);
    g.set_node_blocked(3, true).unwrap();
    for (max_hops, expected) in [
        (0, &[0][..]),
        (1, &[0, 1]),
        (2, &[0, 1, 4]),
        (u16::MAX, &[0, 1, 4]),
    ] {
        let mut p = EqsPool::new_owned(1, 4).unwrap();
        let generator = EqsGenerator::GraphHops {
            root_node: 0,
            max_hops,
        };
        let id = p
            .submit(request(generator), g.source_stamp(), Tick(0))
            .unwrap();
        let before = p.canonical_digest();
        assert_eq!(
            p.step_queries_budgeted_with_scratch(
                Tick(0),
                4,
                4,
                &g,
                |_, _| panic!(),
                &mut [],
                &mut []
            ),
            Err(SpatialError::CapacityExceeded)
        );
        assert_eq!(before, p.canonical_digest());
        let mut seen = vec![];
        for t in 0..expected.len() {
            p.step_queries_on_graph(
                Tick(t as u64),
                1,
                &g,
                |ctx, target| {
                    assert_eq!(ctx.query, id);
                    seen.push(target);
                    Some(UtilityValue::ONE)
                },
                &mut [],
            )
            .unwrap();
            roundtrip(&mut p);
        }
        assert_eq!(p.query_state(id).unwrap().generator, generator);
        assert_eq!(p.status_at(id, Tick(5)), Some(EqsStatus::Ready));
        assert!(
            seen.iter()
                .copied()
                .eq(expected.iter().copied().map(TargetKey::Entity))
        );
    }
}

#[test]
fn reservations_revalidate_and_rank_fallbacks_by_quota_keying() {
    use krisix::{
        brain::{ActionDef, ActionDeliveryPolicy, Aggregation, IndexRange},
        identity::{ActionId, ChannelId, PoolId},
        intent::ResourceMask,
        quota::{ActionProposal, QuotaBindings},
    };
    let action = ActionDef {
        id: ActionId(1),
        channel: ChannelId(0),
        priority: 7,
        resources: ResourceMask(2),
        targeted: true,
        aggregation: Aggregation::Product,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::default(),
        min_commit_ticks: TickDelta(0),
        cooldown_ticks: TickDelta(0),
        cooldown_group: None,
        max_duration_ticks: None,
        quota_bindings: QuotaBindings::from_single(Some(PoolId(3))),
        quota_lease_ticks: TickDelta(4),
        delivery: ActionDeliveryPolicy::Continuous,
    };
    struct Mixed([TargetKey; 6]);
    impl CandidateSource for Mixed {
        fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
            (stamp(1), &self.0)
        }
    }
    let slot = TargetKey::Slot(SlotId(3));
    let entity = TargetKey::Entity(4);
    let key = TargetKey::Cell(cell(3, 3));
    let source = Mixed([
        slot,
        entity,
        slot,
        key,
        TargetKey::None,
        TargetKey::Entity(7),
    ]);
    let mut p = EqsPool::new_owned(1, 6).unwrap();
    let id = p
        .submit(
            EqsRequest {
                top_k: 6,
                ..request(EqsGenerator::FullSource)
            },
            stamp(1),
            Tick(0),
        )
        .unwrap();
    let mut score = 0.0;
    p.step_queries(
        Tick(0),
        10,
        &source,
        |_, _| {
            score += 1.0;
            Some(value(score))
        },
        &mut [],
    )
    .unwrap();
    let mut out = [ActionProposal::default(); 3];
    let mut emit = |now, source, agent, max| {
        reservation_proposals_into(
            &p,
            id,
            Tick(now),
            source,
            AgentId(agent),
            &action,
            QuotaKeying::ByGroupAndTarget,
            |k| k == entity,
            |k| k != TargetKey::Entity(7),
            max,
            &mut out,
        )
    };
    assert_eq!(emit(1, stamp(1), 9, 4), Err(SpatialError::CapacityExceeded));
    assert_eq!(emit(1, stamp(1), 1, 3), Err(SpatialError::InvalidField));
    assert_eq!(emit(0, stamp(1), 9, 3), Ok(0));
    assert_eq!(emit(21, stamp(1), 9, 3), Ok(0));
    assert_eq!(emit(1, stamp(2), 9, 3), Ok(0));
    assert_eq!(emit(1, stamp(1), 9, 2), Ok(2));
    assert_eq!(emit(1, stamp(1), 9, 3), Ok(3));
    assert_eq!(out.map(|p| p.target), [key, slot, entity]);
    assert_eq!(out[1].utility, value(3.0));
    assert!(out[2].is_incumbent);
    assert!(
        out.iter()
            .all(|p| p.quota_bindings == action.quota_bindings && p.resources == action.resources)
    );
    for (keying, target) in [
        (QuotaKeying::ByGroupAndSlot, slot),
        (QuotaKeying::ByTargetSlot, slot),
        (QuotaKeying::ByTarget, TargetKey::Entity(7)),
    ] {
        let best = propose_reservation_from_eqs(
            &p,
            id,
            Tick(1),
            stamp(1),
            AgentId(9),
            &action,
            keying,
            |_| false,
            |_| true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(best.target, target);
    }
    assert!(
        build_slot_reservation_proposal(
            AgentId(9),
            &ActionDef {
                quota_bindings: QuotaBindings::NONE,
                ..action
            },
            SlotId(2),
            UtilityValue::ONE,
            false
        )
        .is_err()
    );
}

#[test]
fn core_error_keeps_its_source() {
    use core::error::Error;
    let err = SpatialError::from(krisix::error::KrisixError::InvalidInput);
    assert!(err.source().is_some());
    assert!(alloc::format!("{err}").contains("input"));
}

#[test]
fn large_graph_queue_capacity_failure_is_atomic_and_caller_scratch_resumes() {
    const N: usize = 1030;
    let nodes = core::array::from_fn::<_, N, _>(|i| TargetKey::Entity(i as u64));
    let offsets = core::array::from_fn::<_, { N + 1 }, _>(|i| i as u32);
    let edges = core::array::from_fn::<_, N, _>(|i| ((i + 1) % N) as u32);
    let g = TacticalGraphField::new_owned(
        GraphConfig::default(),
        &nodes,
        &offsets,
        &edges,
        &[NormalizedScore::ONE; N],
    )
    .unwrap();
    let mut p = EqsPool::new_owned(1, 4).unwrap();
    let id = p
        .submit(
            request(EqsGenerator::GraphHops {
                root_node: 0,
                max_hops: u16::MAX,
            }),
            g.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let before = p.canonical_digest();
    assert_eq!(
        p.step_queries_on_graph(Tick(0), 1, &g, |_, _| panic!(), &mut []),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(p.canonical_digest(), before);
    let mut scratch = [u32::MAX; N + N.div_ceil(32)];
    let mut n = 0;
    for (tick, words) in [(0, N), (1, scratch.len())] {
        let result = p.step_queries_budgeted_with_scratch(
            Tick(tick),
            515,
            515,
            &g,
            |_, t| {
                assert_eq!(t, nodes[n]);
                n += 1;
                EqsCandidateVerdict::Score(UtilityValue::ONE)
            },
            &mut [],
            &mut scratch[..words],
        );
        assert_eq!(result, Ok((515, 515, 0)));
    }
    assert_eq!(p.status_at(id, Tick(2)), Some(EqsStatus::Ready));
}

#[test]
fn flow_shift_exhaustion_is_atomic_and_new_window_is_open() {
    let mut f = FlowField::new_owned(FlowConfig {
        tile_pool_pages: 4,
        ..flow_cfg()
    })
    .unwrap();
    f.set_goal(cell(0, 0)).unwrap();
    f.step_slice(Tick(0), 100).unwrap();
    f.commit(Tick(1)).unwrap();
    let mut slot = f.alloc_snapshot();
    f.capture(&mut slot).unwrap();
    let digest = f.canonical_digest();
    assert_eq!(f.shift_origin(-2, 1), Err(SpatialError::CapacityExceeded));
    assert_eq!(f.canonical_digest(), digest);
    f.recycle(&mut slot).unwrap();
    f.shift_origin(-2, 1).unwrap();
    assert!(f.goals().is_empty());
    let start = f.local_to_cell(0, 0, 0).unwrap();
    assert!(f.is_open(start));
    assert_eq!(f.sample_flow(start).unwrap().next, FlowNext::Unreachable);
    let mut peer = FlowField::new_owned(flow_cfg()).unwrap();
    restore_flow_wire(&mut peer, &encode_flow_checkpoint_owned(&f).unwrap()).unwrap();
    assert_eq!(peer.canonical_digest(), f.canonical_digest());
}

#[test]
fn eqs_restart_binds_new_revision_and_validates_generator_before_scoring() {
    let mut grid = ChunkedGridField::new_owned(grid_config()).unwrap();
    let mut p = EqsPool::new_owned(1, 4).unwrap();
    let id = p
        .submit(
            EqsRequest {
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 1 },
                ..request(EqsGenerator::GridRadius {
                    center: cell(3, 3),
                    radius: 1,
                    open_only: false,
                })
            },
            grid.source_stamp(),
            Tick(0),
        )
        .unwrap();
    p.step_queries_on_grid(Tick(0), 1, &grid, |_, _| Some(value(10.0)), &mut [])
        .unwrap();
    grid.set_wall(cell(3, 3), true).unwrap();
    let mut seen = 0;
    p.step_queries_on_grid(
        Tick(1),
        5,
        &grid,
        |ctx, _| {
            assert_eq!(ctx.source, grid.source_stamp());
            seen += 1;
            Some(UtilityValue::ONE)
        },
        &mut [],
    )
    .unwrap();
    assert_eq!(seen, 5);
    assert_eq!(
        p.ready_results(id, Tick(2)).unwrap()[0].score,
        UtilityValue::ONE
    );
    p.release(id);
    p.submit(
        request(EqsGenerator::GraphHops {
            root_node: 0,
            max_hops: 0,
        }),
        grid.source_stamp(),
        Tick(2),
    )
    .unwrap();
    let before = p.canonical_digest();
    assert_eq!(
        p.step_queries_on_grid(Tick(2), 4, &grid, |_, _| panic!(), &mut []),
        Err(SpatialError::InvalidField)
    );
    assert_eq!(p.canonical_digest(), before);
}

#[test]
fn flow_shift_rechecks_shared_back_pages_after_detaching_front() {
    let mut f = FlowField::new_owned(FlowConfig {
        chunk_size: 2,
        chunks_x: 1,
        tile_pool_pages: 3,
        ..flow_cfg()
    })
    .unwrap();
    f.set_goal(cell(0, 0)).unwrap();
    f.step_slice(Tick(0), 1).unwrap();
    let mut snap = f.alloc_snapshot();
    f.capture(&mut snap).unwrap();
    f.step_slice(Tick(0), 1).unwrap();
    f.shift_origin(1, 0).unwrap();
    assert_eq!(f.free_pages(), 0);
    let before = f.canonical_digest();
    assert_eq!(
        f.step_slice(Tick(1), 1),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(f.canonical_digest(), before);
    f.recycle(&mut snap).unwrap();
    assert_eq!(
        f.step_slice(Tick(1), 1).unwrap().status,
        FlowStatus::StagedForNextTick
    );
}

#[test]
fn flow_shift_advances_overlap_sample_revision_before_republishing() {
    let mut f = FlowField::new_owned(flow_cfg()).unwrap();
    let mut peer = FlowField::new_owned(flow_cfg()).unwrap();
    let goal = cell(4, 1);
    f.set_goal(goal).unwrap();
    f.step_slice(Tick(0), 100).unwrap();
    f.commit(Tick(1)).unwrap();
    let mut snap = f.alloc_snapshot();
    for dx in [1, -1] {
        let previous = f.sample_flow(goal).unwrap();
        assert_eq!(previous.next, FlowNext::Goal);
        f.shift_origin(dx, 0).unwrap();
        let cleared = f.sample_flow(goal).unwrap();
        assert_eq!(cleared.next, FlowNext::Unreachable);
        assert_eq!(
            cleared.field_revision,
            FieldRevision(previous.field_revision.0 + 1)
        );
        assert_eq!(cleared.topology_revision, previous.topology_revision);
        f.capture_with_digest(&mut snap).unwrap();
        f.step_slice(Tick(2), 100).unwrap();
        f.commit(Tick(3)).unwrap();
        assert_eq!(f.revision(), FieldRevision(cleared.field_revision.0 + 1));
        restore_flow_wire(&mut peer, &encode_flow_checkpoint_owned(&f).unwrap()).unwrap();
        assert_eq!(peer.sample_flow(goal), f.sample_flow(goal));
        f.restore(&snap).unwrap();
        assert_eq!(f.sample_flow(goal), Some(cleared));
        f.recycle(&mut snap).unwrap();
        f.step_slice(Tick(2), 100).unwrap();
        f.commit(Tick(3)).unwrap();
        assert_eq!(peer.canonical_digest(), f.canonical_digest());
    }
}

#[test]
fn grid_and_flow_origin_shift_and_set_origin_symmetry() {
    // 1. FlowField: consecutive relative shift_origin accumulates; set_origin jumps absolutely
    // and is a no-op when targeting the current origin.
    let mut f = FlowField::new_owned(flow_cfg()).unwrap();
    f.shift_origin(1, 0).unwrap();
    assert_eq!(f.origin_chunk(), (1, 0));
    f.shift_origin(1, -1).unwrap();
    assert_eq!(f.origin_chunk(), (2, -1));
    let rev = f.revision();
    f.shift_origin(0, 0).unwrap();
    f.set_origin(2, -1).unwrap();
    assert_eq!(f.revision(), rev);
    f.set_origin(-3, 4).unwrap();
    assert_eq!(f.origin_chunk(), (-3, 4));
    assert_eq!(f.revision(), FieldRevision(rev.0 + 1));

    // Extreme i32 jump (i32::MIN -> 1 exceeds i32 delta range) succeeds without overflow.
    let mut f_extreme = FlowField::new_owned(FlowConfig {
        origin_chunk_x: i32::MIN,
        ..flow_cfg()
    })
    .unwrap();
    f_extreme.set_origin(1, 0).unwrap();
    assert_eq!(f_extreme.origin_chunk(), (1, 0));
    assert_eq!(
        f_extreme.shift_origin(i32::MAX, 0),
        Err(SpatialError::InvalidField)
    );
    assert_eq!(f_extreme.origin_chunk(), (1, 0));

    // 2. ChunkedGridField: set_origin matches shift_origin cell-for-cell and handles extreme jumps.
    let mut g_shift = ChunkedGridField::new_owned(grid_config()).unwrap();
    let mut g_abs = ChunkedGridField::new_owned(grid_config()).unwrap();
    let overlap = CellKey {
        chunk_x: 1,
        chunk_y: 0,
        floor: 0,
        local_x: 1,
        local_y: 1,
    };
    g_shift.set_cell(0, overlap, value(3.5)).unwrap();
    g_abs.set_cell(0, overlap, value(3.5)).unwrap();
    g_shift.shift_origin(1, 0).unwrap();
    g_abs.set_origin(1, 0).unwrap();
    assert_eq!(g_shift.origin_chunk(), (1, 0));
    assert_eq!(g_abs.origin_chunk(), (1, 0));
    assert_eq!(g_shift.canonical_digest(), g_abs.canonical_digest());
    let g_rev = g_abs.revision();
    g_abs.set_origin(1, 0).unwrap();
    assert_eq!(g_abs.revision(), g_rev);

    let mut g_extreme = ChunkedGridField::new_owned(GridConfig {
        origin_chunk_x: i32::MIN,
        ..grid_config()
    })
    .unwrap();
    g_extreme.set_origin(1, 0).unwrap();
    assert_eq!(g_extreme.origin_chunk(), (1, 0));
}

#[test]
fn scrolled_out_disk_does_not_block_deadline_wakes() {
    let mut g = ChunkedGridField::new_owned(grid_config()).unwrap();
    let mut pool = EqsPool::new_owned(2, 4).unwrap();
    let q1 = pool
        .submit(
            EqsRequest {
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 1 },
                ..request(EqsGenerator::GridRadius {
                    center: cell(1, 1),
                    radius: 1,
                    open_only: false,
                })
            },
            g.source_stamp(),
            Tick(0),
        )
        .unwrap();
    pool.step_queries_on_grid(Tick(0), 1, &g, |_, _| Some(UtilityValue::ONE), &mut [])
        .unwrap();
    assert_eq!(pool.query_state(q1).unwrap().top_k_len, 1);
    let q2 = pool
        .submit(
            EqsRequest {
                agent: AgentId(10),
                timeout: TickDelta(1),
                ..request(EqsGenerator::FullSource)
            },
            g.source_stamp(),
            Tick(0),
        )
        .unwrap();
    g.shift_origin(1, 0).unwrap();
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }];
    assert_eq!(
        pool.step_queries_on_grid(Tick(1), 2, &g, |_, _| panic!(), &mut wakes),
        Ok((0, 1))
    );
    let first = pool.query_state(q1).unwrap();
    assert_eq!((first.status, first.top_k_len), (EqsStatus::Stale, 0));
    assert_eq!((wakes[0].agent, wakes[0].tag), (AgentId(10), q2.0 as u32));
    roundtrip(&mut pool);
}

#[test]
fn graph_hops_redistributes_unused_shares_until_all_queries_finish() {
    let g = TacticalGraphField::new_owned(
        graph_config(),
        &[0, 1, 2, 3, 4].map(TargetKey::Entity),
        &[0, 1, 2, 3, 4, 4],
        &[1, 2, 3, 4],
        &[NormalizedScore::ONE; 4],
    )
    .unwrap();
    let mut pool = EqsPool::new_owned(3, 4).unwrap();
    let ids = [0, 3, 4].map(|max_hops| {
        pool.submit(
            request(EqsGenerator::GraphHops {
                root_node: 0,
                max_hops,
            }),
            g.source_stamp(),
            Tick(0),
        )
        .unwrap()
    });
    assert_eq!(
        pool.step_queries_budgeted(
            Tick(0),
            10,
            10,
            &g,
            |_, _| EqsCandidateVerdict::Score(UtilityValue::ONE),
            &mut []
        ),
        Ok((10, 10, 0))
    );
    assert_eq!(
        ids.map(|id| pool.query_state(id).unwrap().cursor),
        [1, 4, 5]
    );
    for id in ids {
        assert_eq!(pool.query_state(id).unwrap().status, EqsStatus::Ready);
    }
}

#[test]
fn cones_include_diagonal_rays_and_respect_obtuse_angles() {
    let _guard = DeterministicFpGuard::enter();
    for (dir_x, dir_y, cos_half_angle, inside, outside) in [
        (1.0, 1.0, 1.0, cell(4, 4), cell(2, 2)),
        (-1.0, -1.0, 1.0, cell(2, 2), cell(4, 4)),
        (1.0, 0.0, -0.5, cell(2, 5), cell(2, 4)),
    ] {
        let mut g = ChunkedGridField::new_owned(grid_config()).unwrap();
        let center = cell(3, 3);
        g.splat_stamp_ex(StampSpec {
            layer: 0,
            center,
            radius: 3,
            strength: 1.0,
            shape: StampShape::Cone {
                dir_x,
                dir_y,
                cos_half_angle,
            },
            falloff: StampFalloff::Constant,
            blend: StampBlend::Replace,
        })
        .unwrap();
        assert_eq!(read(&g, 0, center), 1.0);
        assert_eq!(read(&g, 0, inside), 1.0);
        assert_eq!(read(&g, 0, outside), 0.0);
    }
}

#[test]
fn eqs_rejects_impossible_generator_results_even_with_matching_digest() {
    let mut pool = EqsPool::new_owned(1, 4).unwrap();
    let center = cell(0, 0);
    let disk = |radius| EqsGenerator::GridRadius {
        center,
        radius,
        open_only: false,
    };
    pool.submit(request(disk(1)), stamp(1), Tick(0)).unwrap();
    let mut snap = pool.alloc_snapshot();
    pool.capture(&mut snap).unwrap();
    snap.slots[0].top_k_len = 1;
    for (generator, cursor, target) in [
        (
            EqsGenerator::GridCylinder {
                center,
                radius: 1,
                floor_min: 0,
                floor_max: 1,
            },
            1,
            TargetKey::Cell(CellKey { floor: 2, ..center }),
        ),
        (disk(1), 1, TargetKey::Entity(1)),
        (disk(1), 1, TargetKey::Cell(CellKey { floor: 1, ..center })),
        (disk(0), 1, TargetKey::Cell(cell(1, 0))),
        (disk(1), 1, TargetKey::Cell(cell(1, 1))),
        (disk(1), 1, TargetKey::Cell(cell(4, 0))),
        (
            disk(u16::MAX),
            1,
            TargetKey::Cell(CellKey {
                chunk_x: i32::MIN,
                chunk_y: i32::MAX,
                ..center
            }),
        ),
        (
            EqsGenerator::GraphHops {
                root_node: 0,
                max_hops: 0,
            },
            2,
            TargetKey::Entity(1),
        ),
    ] {
        snap.slots[0].generator = generator;
        snap.slots[0].cursor = cursor;
        snap.results[0] = EqsResult {
            target,
            score: UtilityValue::ONE,
        };
        snap.canonical_digest = Some(snap.compute_digest().unwrap());
        assert_eq!(
            pool.prepare_restore(&snap).unwrap_err(),
            SpatialError::InvalidField
        );
        let bytes = encode_eqs_checkpoint_owned(&snap).unwrap();
        let mut dst = pool.alloc_snapshot();
        assert_eq!(
            decode_eqs_checkpoint_into(&bytes, &mut dst),
            Err(SpatialError::InvalidField)
        );
        assert!(!dst.is_valid());
    }
}

#[test]
fn zero_flux_layer_rejects_nonzero_pending_portal_sum() {
    let _guard = DeterministicFpGuard::enter();
    for (diffusion, decay) in [(0.0, 0.25), (0.5, 1.0)] {
        let cfg = grid_config().with_layer_diffusion(1, diffusion, decay);
        let mut g = ChunkedGridField::new_owned(cfg).unwrap();
        for from in [cell(1, 1), cell(2, 2)] {
            g.add_portal(FloorPortal {
                from,
                to: cell(6, 6),
                weight: NormalizedScore::ONE,
            })
            .unwrap();
        }
        let mut base = g.alloc_snapshot();
        g.capture(&mut base).unwrap();
        let mut peer = ChunkedGridField::new_owned(cfg).unwrap();
        restore_grid_wire(&mut peer, &encode_grid_checkpoint_owned(&g).unwrap()).unwrap();
        // Finish 128 stencil cells, both first-layer portals and one second-layer portal.
        g.step_slice(Tick(0), 131, SimdMode::Auto).unwrap();
        let mut meta = g.metadata();
        assert_eq!(meta.portal_cursor, 3);
        assert_eq!(meta.portal_net.to_bits(), 0);
        prepare_grid_delta_restore(&peer, &delta_bytes(&base, &g)).unwrap();
        meta.portal_net = 1.0;
        g.install_wire_metadata(meta, None, 2);
        let mut snap = g.alloc_snapshot();
        g.capture_with_digest(&mut snap).unwrap();
        assert!(matches!(
            g.prepare_restore(&snap),
            Err(SpatialError::InvalidField)
        ));
        let bytes = encode_grid_checkpoint_owned(&g).unwrap();
        assert!(matches!(
            prepare_grid_wire_restore(&peer, &bytes),
            Err(SpatialError::InvalidField)
        ));
        assert!(matches!(
            prepare_grid_delta_restore(&peer, &delta_bytes(&base, &g)),
            Err(SpatialError::InvalidField)
        ));
        g.recycle(&mut snap).unwrap();
        g.recycle(&mut base).unwrap();
    }
}

#[test]
fn wrong_grid_source_and_out_of_range_graph_root_fail_before_scoring() {
    let g = network(NormalizedScore::ONE);
    for generator in [
        EqsGenerator::GridRadius {
            center: cell(0, 0),
            radius: 0,
            open_only: false,
        },
        EqsGenerator::GraphHops {
            root_node: g.node_count() as u32,
            max_hops: 0,
        },
    ] {
        let mut pool = EqsPool::new_owned(2, 4).unwrap();
        for query in [EqsGenerator::FullSource, generator] {
            pool.submit(request(query), g.source_stamp(), Tick(0))
                .unwrap();
        }
        let before = pool.canonical_digest();
        assert_eq!(
            pool.step_queries_on_graph(Tick(0), 2, &g, |_, _| panic!(), &mut []),
            Err(SpatialError::InvalidField)
        );
        assert_eq!(before, pool.canonical_digest());
    }
}

#[test]
fn disk_finalists_on_chunk_seams_survive_restore() {
    let mut grid = ChunkedGridField::new_owned(grid_config()).unwrap();
    grid.shift_origin(-1, -1).unwrap();
    let center = cell(0, 0);
    let mut pool = EqsPool::new_owned(1, 4).unwrap();
    let id = pool
        .submit(
            request(EqsGenerator::GridRadius {
                center,
                radius: 1,
                open_only: false,
            }),
            grid.source_stamp(),
            Tick(0),
        )
        .unwrap();
    pool.step_queries_on_grid(
        Tick(0),
        5,
        &grid,
        |_, target| (target != TargetKey::Cell(center)).then_some(UtilityValue::ONE),
        &mut [],
    )
    .unwrap();
    roundtrip(&mut pool);
    assert_eq!(pool.ready_results(id, Tick(1)).unwrap().len(), 4);
}

#[test]
fn immediate_ranking_matches_pool_for_exact_slices_and_both_budgets() {
    struct Repeated;
    impl CandidateSource for Repeated {
        fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
            (
                stamp(3),
                &[
                    TargetKey::Entity(0),
                    TargetKey::Entity(1),
                    TargetKey::Entity(3),
                    TargetKey::Entity(2),
                    TargetKey::Entity(4),
                    TargetKey::Entity(3),
                    TargetKey::Entity(2),
                ],
            )
        }
    }
    let (source, targets) = Repeated.candidates();
    let mut pool = EqsPool::new_owned(1, 4).unwrap();
    let id = pool
        .submit(request(EqsGenerator::FullSource), source, Tick(0))
        .unwrap();
    let ctx = EqsScoreContext {
        source,
        query: id,
        agent: AgentId(9),
        query_tag: 77,
    };
    let scores = || {
        let mut n = 0;
        move |actual, target| {
            assert_eq!(ctx, actual);
            assert_eq!(targets[n], target);
            n += 1;
            match n {
                1 => EqsCandidateVerdict::FilteredOut,
                2 => EqsCandidateVerdict::ProbeDenied,
                3 | 7 => EqsCandidateVerdict::Score(UtilityValue::ONE),
                5 => EqsCandidateVerdict::Score(UtilityValue::ZERO),
                _ => EqsCandidateVerdict::Score(value(4.0)),
            }
        }
    };
    assert_eq!(
        pool.step_queries_budgeted(Tick(0), 7, 6, &Repeated, scores(), &mut [])
            .unwrap(),
        (7, 6, 0)
    );
    let expected = pool.ready_results(id, Tick(1)).unwrap();
    assert_eq!(
        expected,
        &[2, 3].map(|id| EqsResult {
            target: TargetKey::Entity(id),
            score: value(4.0)
        })
    );
    for (budget, probes, count, used) in [
        (0, 9, 0, 0),
        (9, 0, 0, 0),
        (3, 9, 3, 2),
        (9, 4, 5, 4),
        (7, 6, 7, 6),
    ] {
        let mut a = [EqsResult::default(); 4];
        let mut b = a;
        let r = evaluate_slice_top_k_into(targets, source, ctx, budget, probes, scores(), &mut a)
            .unwrap();
        assert_eq!(
            evaluate_top_k_into(
                &Repeated,
                EqsGenerator::FullSource,
                ctx,
                budget,
                probes,
                scores(),
                None,
                &mut b
            )
            .unwrap(),
            r
        );
        assert_eq!(a, b);
        assert_eq!(
            (
                r.candidates_examined,
                r.probes_consumed,
                r.complete,
                r.source_stamp
            ),
            (count, used, count == 7, source)
        );
        if r.complete {
            assert_eq!(&a[..r.written], expected);
        }
    }
}

#[test]
fn immediate_graph_and_masked_disk_match_sliced_order() {
    let graph = network(NormalizedScore::ONE);
    let mut grid = ChunkedGridField::new_owned(grid_config()).unwrap();
    for y in 0..8 {
        grid.set_wall(cell(3, y), true).unwrap();
    }
    let sources: [(&dyn CandidateSource, EqsGenerator); 2] = [
        (
            &graph,
            EqsGenerator::GraphHops {
                root_node: 0,
                max_hops: 3,
            },
        ),
        (
            &grid,
            EqsGenerator::GridRadius {
                center: cell(3, 4),
                radius: u16::MAX,
                open_only: true,
            },
        ),
    ];
    for (src, generator) in sources {
        let source = src.candidates().0;
        let mut pool = EqsPool::new_owned(1, 4).unwrap();
        let query = pool.submit(request(generator), source, Tick(0)).unwrap();
        let ctx = EqsScoreContext {
            query,
            agent: AgentId(9),
            source,
            query_tag: 77,
        };
        let mut out = [EqsResult::default(); 4];
        let mut seen = vec![];
        let report = evaluate_top_k_into(
            src,
            generator,
            ctx,
            99,
            99,
            |_, t| {
                seen.push(t);
                EqsCandidateVerdict::Score(UtilityValue::ONE)
            },
            Some(&mut [0; 5]),
            &mut out,
        )
        .unwrap();
        assert!(report.complete);
        assert_eq!(seen.len(), if src.as_graph().is_some() { 4 } else { 56 });
        for (i, &t) in seen.iter().enumerate() {
            pool.step_queries_budgeted(
                Tick(0),
                1,
                1,
                src,
                |_, actual| {
                    assert_eq!(actual, t);
                    EqsCandidateVerdict::Score(UtilityValue::ONE)
                },
                &mut [],
            )
            .unwrap();
            if src.as_grid().is_some() && i + 1 < seen.len() {
                assert_eq!(
                    pool.query_state(query)
                        .unwrap()
                        .next_cell
                        .map(TargetKey::Cell),
                    Some(seen[i + 1])
                );
            }
        }
        assert_eq!(pool.ready_results(query, Tick(1)).unwrap(), out);
    }
}

#[test]
fn cylinder_bounds_and_finalists_fail_closed() {
    let grid = ChunkedGridField::new_owned(grid_config()).unwrap();
    let mut pool = EqsPool::new_owned(1, 4).unwrap();
    let center = cell(0, 0);
    let cylinder = |floor_min, floor_max| EqsGenerator::GridCylinder {
        center,
        radius: 0,
        floor_min,
        floor_max,
    };
    let stamp = grid.source_stamp();
    assert_eq!(
        pool.submit(request(cylinder(1, 0)), stamp, Tick(0)),
        Err(SpatialError::InvalidField)
    );
    pool.submit(request(cylinder(0, 1)), stamp, Tick(0))
        .unwrap();
    let before = pool.canonical_digest();
    assert_eq!(
        pool.step_queries_on_grid(Tick(0), 1, &grid, |_, _| panic!(), &mut []),
        Err(SpatialError::InvalidField)
    );
    assert_eq!(pool.canonical_digest(), before);
    for (c, valid) in [
        (center, true),
        (CellKey { floor: 1, ..center }, true),
        (CellKey { floor: 2, ..center }, false),
        (cell(1, 0), false),
    ] {
        let item = EqsResult {
            target: TargetKey::Cell(c),
            score: UtilityValue::ONE,
        };
        assert_eq!(
            crate::eqs::validate_finalists(cylinder(0, 1), &[item]).is_ok(),
            valid
        );
    }
}

#[test]
fn legacy_disk_checkpoint_recovers_continuation_once() {
    let grid = ChunkedGridField::new_owned(grid_config()).unwrap();
    let mut pool = EqsPool::new_owned(1, 4).unwrap();
    let center = cell(3, 3);
    let generator = EqsGenerator::GridRadius {
        center,
        radius: 1,
        open_only: true,
    };
    let id = pool
        .submit(request(generator), grid.source_stamp(), Tick(0))
        .unwrap();
    pool.step_queries_on_grid(Tick(0), 2, &grid, |_, _| None, &mut [])
        .unwrap();
    let mut snap = pool.alloc_snapshot();
    pool.capture(&mut snap).unwrap();
    assert_eq!(snap.slots[0].next_cell.take(), Some(center));
    snap.canonical_digest = Some(snap.compute_digest().unwrap());
    let bytes = encode_eqs_checkpoint_owned(&snap).unwrap();
    decode_eqs_checkpoint_into(&bytes, &mut snap).unwrap();
    pool.restore(&snap).unwrap();
    pool.step_queries_on_grid(
        Tick(0),
        1,
        &grid,
        |_, t| {
            assert_eq!(t, TargetKey::Cell(center));
            None
        },
        &mut [],
    )
    .unwrap();
    assert_eq!(pool.query_state(id).unwrap().next_cell, Some(cell(3, 4)));
}

#[test]
fn cylinder_outside_window_is_stale_with_or_without_work() {
    let grid = ChunkedGridField::new_owned(grid_config()).unwrap();
    let mut baseline = None;
    for budget in [0, 1] {
        let mut pool = EqsPool::new_owned(1, 4).unwrap();
        let id = pool
            .submit(
                request(EqsGenerator::GridCylinder {
                    center: cell(8, 0),
                    radius: 2,
                    floor_min: 0,
                    floor_max: 0,
                }),
                grid.source_stamp(),
                Tick(0),
            )
            .unwrap();
        assert_eq!(
            pool.step_queries_on_grid(Tick(0), budget, &grid, |_, _| panic!(), &mut []),
            Ok((0, 0))
        );
        assert_eq!(pool.query_state(id).unwrap().status, EqsStatus::Stale);
        assert_eq!(
            *baseline.get_or_insert(pool.canonical_digest()),
            pool.canonical_digest()
        );
    }
}

#[test]
fn cylinder_extrema_break_cross_floor_and_chunk_ties_by_cell_key() {
    let grid = ChunkedGridField::new_owned(GridConfig {
        floors: 2,
        ..grid_config()
    })
    .unwrap();
    let center = cell(4, 3);
    let smaller = CellKey {
        floor: 1,
        ..cell(3, 3)
    };
    assert!(smaller < center);
    let region = GridRegion::Cylinder {
        center,
        radius: 1,
        floor_min: 0,
        floor_max: 1,
    };
    let eval = |c| [center, smaller].contains(&c).then_some(1.0);
    let mut out = [EqsResult::default()];
    assert_eq!(
        grid.top_k_into(
            region,
            false,
            |c| eval(c).map(|_| UtilityValue::ONE),
            &mut out
        ),
        Ok(1)
    );
    assert_eq!(out[0].target, TargetKey::Cell(smaller));
    assert_eq!(
        grid.arg_max_in_region(region, false, eval),
        Ok(Some((smaller, 1.0)))
    );
    assert_eq!(
        grid.arg_min_in_region(region, false, eval),
        Ok(Some((smaller, 1.0)))
    );
}

#[test]
fn rehashed_grid_continuation_must_match_the_exact_cursor_on_bind() {
    let grid = ChunkedGridField::new_owned(grid_config()).unwrap();
    let center = cell(3, 3);
    for generator in [
        EqsGenerator::GridRadius {
            center,
            radius: 1,
            open_only: true,
        },
        EqsGenerator::GridCylinder {
            center,
            radius: 1,
            floor_min: 0,
            floor_max: 0,
        },
    ] {
        let mut pool = EqsPool::new_owned(1, 4).unwrap();
        pool.submit(request(generator), grid.source_stamp(), Tick(0))
            .unwrap();
        pool.step_queries_on_grid(Tick(0), 2, &grid, |_, _| None, &mut [])
            .unwrap();
        let mut snap = pool.alloc_snapshot();
        pool.capture(&mut snap).unwrap();
        assert_eq!(snap.slots[0].next_cell, Some(center));
        snap.slots[0].cursor = 1;
        snap.canonical_digest = Some(snap.compute_digest().unwrap());
        let bytes = encode_eqs_checkpoint_owned(&snap).unwrap();
        decode_eqs_checkpoint_into(&bytes, &mut snap).unwrap();
        pool.restore(&snap).unwrap();
        let before = pool.canonical_digest();
        for budget in [0, 1] {
            assert_eq!(
                pool.step_queries_on_grid(Tick(0), budget, &grid, |_, _| panic!(), &mut []),
                Err(SpatialError::InvalidField)
            );
            assert_eq!(pool.canonical_digest(), before);
        }
    }
}
