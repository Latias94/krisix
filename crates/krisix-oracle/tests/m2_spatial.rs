//! M2 Spatial Fields & EQS qualification suite + adversarial audit regression locks (ADR-0007..0009).
#![forbid(unsafe_code)]

use krisix::{
    brain::{ActionDeliveryPolicy, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{ResourceMask, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
    snapshot::SnapshotContract,
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use krisix_oracle::{
    adapter::SplitMix64,
    m2_ref::{RefCell, RefGraph, RefGrid, RefGridConfig, RefPortal, ref_eqs_top_k},
};
use krisix_spatial::{
    CandidateSource, EqsStatus, FieldLayoutSkew, FieldRevision, FieldSourceId, SourceStamp,
    SpatialError, UpdatePolicy,
    eqs::{
        EqsBuffers, EqsPool, EqsQuerySlot, EqsRequest, EqsRequirements, EqsRestartPolicy,
        EqsResult, EqsSnapshot, EqsSnapshotBuffers,
    },
    graph::{GraphBuffers, GraphConfig, GraphSnapshot, GraphSnapshotBuffers, TacticalGraphField},
    grid::{
        ChunkedGridField, FloorPortal, GridBuffers, GridConfig, GridSnapshot, GridSnapshotBuffers,
    },
    reservation::propose_reservation_from_eqs,
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

fn cell(cx: i32, cy: i32, floor: u16, lx: u16, ly: u16) -> CellKey {
    CellKey {
        chunk_x: cx,
        chunk_y: cy,
        floor,
        local_x: lx,
        local_y: ly,
    }
}

fn rcell(c: CellKey) -> RefCell {
    RefCell {
        chunk_x: c.chunk_x,
        chunk_y: c.chunk_y,
        floor: c.floor,
        local_x: c.local_x,
        local_y: c.local_y,
    }
}

fn rcfg(c: GridConfig) -> RefGridConfig {
    RefGridConfig {
        chunk_size: usize::from(c.chunk_size),
        chunks_x: usize::from(c.chunks_x),
        chunks_y: usize::from(c.chunks_y),
        floors: usize::from(c.floors),
        layers: usize::from(c.layers),
        origin_chunk_x: c.origin_chunk_x,
        origin_chunk_y: c.origin_chunk_y,
        diffusion: c.diffusion,
        decay: c.decay,
    }
}

fn rportal(p: FloorPortal) -> RefPortal {
    RefPortal {
        from: rcell(p.from),
        to: rcell(p.to),
        weight: p.weight.get(),
    }
}

fn step_and_commit_grid(
    field: &mut ChunkedGridField<'_>,
    tick: Tick,
    slice_budget: u32,
    mode: SimdMode,
) -> Tick {
    let mut cur = tick;
    loop {
        let _ = field.step_slice(cur, slice_budget, mode).unwrap();
        let prep = field.prepare_commit(cur).unwrap();
        let rev_before = field.revision();
        field.publish_commit(prep);
        if field.revision() != rev_before {
            return cur;
        }
        cur = Tick(cur.0 + 1);
        let prep2 = field.prepare_commit(cur).unwrap();
        field.publish_commit(prep2);
        if field.revision() != rev_before {
            return cur;
        }
    }
}

#[test]
fn grid_matches_independent_scalar_reference_and_digest_across_slicing() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 3,
        chunks_y: 2,
        floors: 2,
        layers: 2,
        origin_chunk_x: -1,
        origin_chunk_y: 2,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.08,
        layout_skew: FieldLayoutSkew(64),
        max_portals: 8,
        tile_pool_pages: 96,
    };

    let mut prod = ChunkedGridField::new_owned(cfg).unwrap();
    let mut sliced = ChunkedGridField::new_owned(cfg).unwrap();
    let mut reference = RefGrid::new(rcfg(cfg));

    let walls = [
        cell(-1, 2, 0, 3, 1),
        cell(0, 2, 0, 0, 2),
        cell(0, 3, 0, 2, 0),
        cell(1, 2, 1, 1, 3),
    ];
    for &w in &walls {
        prod.set_wall(w, true).unwrap();
        sliced.set_wall(w, true).unwrap();
        reference.set_wall(rcell(w), true);
    }

    let portals = [
        FloorPortal {
            from: cell(0, 2, 0, 1, 1),
            to: cell(0, 2, 1, 1, 1),
            weight: NormalizedScore::try_new(0.8).unwrap(),
        },
        FloorPortal {
            from: cell(1, 3, 1, 2, 2),
            to: cell(-1, 2, 0, 0, 0),
            weight: NormalizedScore::try_new(0.45).unwrap(),
        },
        FloorPortal {
            from: cell(0, 2, 0, 2, 2),
            to: walls[0],
            weight: NormalizedScore::ONE,
        },
    ];
    for &p in &portals {
        prod.add_portal(p).unwrap();
        reference.add_portal(rportal(p));
    }
    for &p in portals.iter().rev() {
        sliced.add_portal(p).unwrap();
    }

    let stamps = [
        (0u8, cell(-1, 2, 0, 2, 2), 3u16, 12.5_f32),
        (0u8, cell(1, 3, 1, 3, 1), 2u16, 7.0_f32),
        (1u8, cell(0, 2, 0, 3, 3), 4u16, 25.0_f32),
        (1u8, cell(0, 3, 1, 0, 0), 1u16, 1e-35_f32),
    ];
    for &(l, c, r, v) in &stamps {
        let uv = UtilityValue::try_new(v).unwrap();
        prod.splat_stamp(l, c, r, uv).unwrap();
        sliced.splat_stamp(l, c, r, uv).unwrap();
        reference.splat_stamp(l, rcell(c), r, v);
    }

    let mut prod_tick = Tick(0);
    let mut sliced_tick = Tick(0);
    for _step in 0..10 {
        prod_tick = step_and_commit_grid(&mut prod, prod_tick, u32::MAX, SimdMode::Auto);
        sliced_tick = step_and_commit_grid(&mut sliced, sliced_tick, 17, SimdMode::Scalar4);
        reference.step_one();

        // P0-5 #2 regression lock: single-shot and sliced execution produce BIT-EXACT canonical digests!
        assert_eq!(prod.canonical_digest(), sliced.canonical_digest());

        for l in 0..cfg.layers {
            for f in 0..cfg.floors {
                for gy in 0..cfg.height() {
                    for gx in 0..cfg.width() {
                        let ck = prod.local_to_cell(usize::from(f), gy, gx).unwrap();
                        let p_bits = prod.sample(l, ck).unwrap().value.to_bits();
                        let s_bits = sliced.sample(l, ck).unwrap().value.to_bits();
                        let r_bits = reference.sample(l, rcell(ck)).unwrap().to_bits();
                        assert_eq!(p_bits, r_bits, "prod vs ref mismatch at l={l} {ck:?}");
                        assert_eq!(s_bits, r_bits, "sliced vs ref mismatch at l={l} {ck:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn neumann_wall_uniform_field_invariance_and_zero_leakage_across_barrier() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 2,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.75,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 4,
        tile_pool_pages: 48,
    };
    let mut uniform = ChunkedGridField::new_owned(cfg).unwrap();
    for x in 0..4 {
        uniform.set_wall(cell(0, 0, 0, x, 2), true).unwrap();
    }
    uniform.set_wall(cell(1, 1, 0, 1, 1), true).unwrap();
    uniform
        .add_portal(FloorPortal {
            from: cell(0, 0, 0, 0, 0),
            to: cell(1, 1, 1, 3, 3),
            weight: NormalizedScore::ONE,
        })
        .unwrap();
    let const_val = UtilityValue::try_new(3.25).unwrap();
    uniform.fill_open_layer(0, const_val).unwrap();

    let mut t = Tick(0);
    for _ in 0..15 {
        t = step_and_commit_grid(&mut uniform, t, u32::MAX, SimdMode::Auto);
    }
    for f in 0..cfg.floors {
        for gy in 0..cfg.height() {
            for gx in 0..cfg.width() {
                let ck = uniform.local_to_cell(usize::from(f), gy, gx).unwrap();
                let s = uniform.sample(0, ck).unwrap().value;
                if uniform.is_open(ck) {
                    assert_eq!(s.to_bits(), const_val.to_bits());
                } else {
                    assert_eq!(s, UtilityValue::ZERO);
                }
            }
        }
    }

    let mut barrier = ChunkedGridField::new_owned(cfg).unwrap();
    for gy in 0..cfg.height() {
        let ck = barrier.local_to_cell(0, gy, 4).unwrap();
        barrier.set_wall(ck, true).unwrap();
    }
    barrier
        .set_cell(
            0,
            cell(0, 0, 0, 3, 2),
            UtilityValue::try_new(100.0).unwrap(),
        )
        .unwrap();
    let mut tb = Tick(0);
    for _ in 0..20 {
        tb = step_and_commit_grid(&mut barrier, tb, u32::MAX, SimdMode::Auto);
    }
    for gy in 0..cfg.height() {
        for gx in 4..cfg.width() {
            let ck = barrier.local_to_cell(0, gy, gx).unwrap();
            assert_eq!(barrier.sample(0, ck).unwrap().value, UtilityValue::ZERO);
        }
    }
}

#[test]
fn field_layout_skew_invariance_is_bit_exact() {
    let _guard = DeterministicFpGuard::enter();
    let run = |skew: u32| -> ([u8; 32], Vec<u32>) {
        let cfg = GridConfig {
            chunk_size: 8,
            chunks_x: 2,
            chunks_y: 2,
            floors: 1,
            layers: 2,
            origin_chunk_x: 0,
            origin_chunk_y: 0,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.6,
            decay: 0.05,
            layout_skew: FieldLayoutSkew(skew),
            max_portals: 2,
            tile_pool_pages: 64,
        };
        let mut g = ChunkedGridField::new_owned(cfg).unwrap();
        g.set_wall(cell(0, 0, 0, 7, 3), true).unwrap();
        g.splat_stamp(
            0,
            cell(0, 0, 0, 6, 3),
            5,
            UtilityValue::try_new(9.5).unwrap(),
        )
        .unwrap();
        g.splat_stamp(
            1,
            cell(1, 1, 0, 2, 2),
            4,
            UtilityValue::try_new(4.25).unwrap(),
        )
        .unwrap();
        let mut t = Tick(0);
        for _ in 0..6 {
            t = step_and_commit_grid(&mut g, t, 73, SimdMode::Auto);
        }
        let mut bits = Vec::new();
        for l in 0..2 {
            for gy in 0..cfg.height() {
                for gx in 0..cfg.width() {
                    let ck = g.local_to_cell(0, gy, gx).unwrap();
                    bits.push(g.sample(l, ck).unwrap().value.to_bits());
                }
            }
        }
        (g.canonical_digest(), bits)
    };

    let base = run(0);
    for skew in [4, 64, 1024, 4096] {
        let got = run(skew);
        assert_eq!(got.0, base.0, "digest depended on FieldLayoutSkew({skew})");
        assert_eq!(got.1, base.1, "samples depended on FieldLayoutSkew({skew})");
    }
}

#[test]
fn shift_origin_preserves_logical_cell_keys_values_and_drops_oob_portals() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 3,
        chunks_y: 3,
        floors: 1,
        layers: 1,
        origin_chunk_x: 10,
        origin_chunk_y: -5,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.02,
        layout_skew: FieldLayoutSkew(32),
        max_portals: 4,
        tile_pool_pages: 48,
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let mut r = RefGrid::new(rcfg(cfg));

    let keep_cell = cell(11, -4, 0, 2, 3);
    let drop_cell = cell(10, -5, 0, 1, 1);
    g.set_cell(0, keep_cell, UtilityValue::try_new(5.5).unwrap())
        .unwrap();
    r.set_cell(0, rcell(keep_cell), 5.5);
    g.set_cell(0, drop_cell, UtilityValue::try_new(9.0).unwrap())
        .unwrap();
    r.set_cell(0, rcell(drop_cell), 9.0);
    g.set_wall(cell(11, -4, 0, 0, 0), true).unwrap();
    r.set_wall(rcell(cell(11, -4, 0, 0, 0)), true);
    let p_drop = FloorPortal {
        from: drop_cell,
        to: keep_cell,
        weight: NormalizedScore::ONE,
    };
    g.add_portal(p_drop).unwrap();
    r.add_portal(rportal(p_drop));

    g.shift_origin(1, 1).unwrap();
    r.shift_origin(1, 1);
    assert_eq!(g.origin_chunk(), (11, -4));
    assert!(g.sample(0, drop_cell).is_none());
    assert_eq!(
        g.sample(0, keep_cell).unwrap().value.to_bits(),
        5.5_f32.to_bits()
    );
    assert!(!g.is_open(cell(11, -4, 0, 0, 0)));

    g.shift_origin(-1, -1).unwrap();
    r.shift_origin(-1, -1);
    assert_eq!(g.sample(0, drop_cell).unwrap().value, UtilityValue::ZERO);
    assert_eq!(
        g.sample(0, keep_cell).unwrap().value.to_bits(),
        5.5_f32.to_bits()
    );

    let _ = step_and_commit_grid(&mut g, Tick(0), u32::MAX, SimdMode::Auto);
    r.step_one();
    for gy in 0..cfg.height() {
        for gx in 0..cfg.width() {
            let ck = g.local_to_cell(0, gy, gx).unwrap();
            assert_eq!(
                g.sample(0, ck).unwrap().value.to_bits(),
                r.sample(0, rcell(ck)).unwrap().to_bits()
            );
        }
    }
}

#[test]
fn splat_stamp_large_radius_never_overflows_or_panics() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::DirtyEvent,
        diffusion: 0.25,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 16,
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let mut r = RefGrid::new(rcfg(cfg));
    g.splat_stamp(
        0,
        cell(0, 0, 0, 0, 0),
        u16::MAX,
        UtilityValue::try_new(10.0).unwrap(),
    )
    .unwrap();
    r.splat_stamp(0, rcell(cell(0, 0, 0, 0, 0)), u16::MAX, 10.0);
    g.splat_stamp(
        0,
        cell(1, 1, 0, 3, 3),
        u16::MAX,
        UtilityValue::try_new(3.0).unwrap(),
    )
    .unwrap();
    r.splat_stamp(0, rcell(cell(1, 1, 0, 3, 3)), u16::MAX, 3.0);
    for gy in 0..cfg.height() {
        for gx in 0..cfg.width() {
            let ck = g.local_to_cell(0, gy, gx).unwrap();
            assert_eq!(
                g.sample(0, ck).unwrap().value.to_bits(),
                r.sample(0, rcell(ck)).unwrap().to_bits()
            );
        }
    }
}

#[test]
fn update_policies_and_f_plus_one_visibility_boundary() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 1,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::Periodic { period: 3 },
        diffusion: 0.5,
        decay: 0.1,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 8,
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let c = cell(0, 0, 0, 1, 1);
    g.set_cell(0, c, UtilityValue::try_new(10.0).unwrap())
        .unwrap();
    let rev_after_set = g.revision();
    assert_eq!(rev_after_set, FieldRevision(1));

    assert_eq!(g.step_slice(Tick(1), u32::MAX, SimdMode::Auto).unwrap(), 0);
    assert_eq!(g.step_slice(Tick(2), u32::MAX, SimdMode::Auto).unwrap(), 0);

    // Tick 3 completes step, staging commit for > Tick(3) (F+1).
    assert_eq!(g.step_slice(Tick(3), u32::MAX, SimdMode::Auto).unwrap(), 16);
    let p3 = g.prepare_commit(Tick(3)).unwrap();
    g.publish_commit(p3);
    assert_eq!(g.revision(), rev_after_set);
    assert_eq!(g.sample(0, c).unwrap().value.to_bits(), 10.0_f32.to_bits());

    // Published at Tick(4) (F+1).
    let p4 = g.prepare_commit(Tick(4)).unwrap();
    g.publish_commit(p4);
    assert_eq!(g.revision(), FieldRevision(2));
    assert!(g.sample(0, c).unwrap().value.get() < 10.0);

    // DirtyEvent: clean does nothing, dirty runs once.
    let dirty_cfg = GridConfig {
        update_policy: UpdatePolicy::DirtyEvent,
        ..cfg
    };
    let mut gd = ChunkedGridField::new_owned(dirty_cfg).unwrap();
    assert_eq!(gd.step_slice(Tick(0), u32::MAX, SimdMode::Auto).unwrap(), 0);
    gd.mark_dirty();
    assert_eq!(
        gd.step_slice(Tick(0), u32::MAX, SimdMode::Auto).unwrap(),
        16
    );
    let p1 = gd.prepare_commit(Tick(1)).unwrap();
    gd.publish_commit(p1);
    assert_eq!(gd.revision(), FieldRevision(1));
    assert_eq!(gd.step_slice(Tick(2), u32::MAX, SimdMode::Auto).unwrap(), 0);
}

#[test]
fn tile_cow_snapshot_avoids_copying_cold_tiles_and_recycles_cleanly() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 4,
        chunks_y: 2,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::DirtyEvent,
        diffusion: 0.5,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 20,
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let mut snap = g.alloc_snapshot().unwrap();
    let hot_cell = cell(0, 0, 0, 1, 1);
    let cold_cell = cell(3, 1, 0, 2, 2);
    g.set_cell(0, cold_cell, UtilityValue::try_new(7.5).unwrap())
        .unwrap();
    let digest_before = g.canonical_digest();

    g.capture(&mut snap).unwrap();
    assert_eq!(g.cow_copy_count(), 0);

    // Zero-intensity stamp must trigger ZERO CoW copies!
    g.splat_stamp(0, hot_cell, 4, UtilityValue::ZERO).unwrap();
    assert_eq!(g.cow_copy_count(), 0);

    g.set_cell(0, hot_cell, UtilityValue::try_new(42.0).unwrap())
        .unwrap();
    assert_eq!(g.cow_copy_count(), 1);
    g.set_cell(0, cell(0, 0, 0, 2, 2), UtilityValue::try_new(11.0).unwrap())
        .unwrap();
    assert_eq!(g.cow_copy_count(), 1);
    assert_ne!(g.canonical_digest(), digest_before);

    let prep = g.prepare_restore(&snap).unwrap();
    g.publish_restore(prep);
    assert_eq!(g.canonical_digest(), digest_before);
    assert_eq!(g.sample(0, hot_cell).unwrap().value, UtilityValue::ZERO);
    assert_eq!(
        g.sample(0, cold_cell).unwrap().value.to_bits(),
        7.5_f32.to_bits()
    );

    for round in 0..50u32 {
        g.capture(&mut snap).unwrap();
        g.set_cell(
            0,
            hot_cell,
            UtilityValue::try_new((round + 1) as f32).unwrap(),
        )
        .unwrap();
        g.recycle(&mut snap);
    }
    assert!(!snap.is_valid());
}

#[test]
fn tactical_graph_matches_independent_reference_and_rolls_back() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GraphConfig {
        layers: 2,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.6,
        decay: 0.05,
    };
    let nodes = [
        TargetKey::Entity(10),
        TargetKey::Entity(20),
        TargetKey::Entity(30),
        TargetKey::Entity(40),
        TargetKey::Entity(50),
    ];
    let adj_spec: Vec<Vec<(usize, f32)>> = vec![
        vec![(1, 0.8), (2, 0.4)],
        vec![(0, 0.8), (2, 0.6), (3, 1.0)],
        vec![(0, 0.4), (1, 0.6), (4, 0.5)],
        vec![(1, 1.0), (4, 0.75)],
        vec![(2, 0.5), (3, 0.75)],
    ];
    let mut row_offsets = vec![0u32];
    let mut col_indices = Vec::new();
    let mut edge_weights = Vec::new();
    for edges in &adj_spec {
        for &(nb, w) in edges {
            col_indices.push(nb as u32);
            edge_weights.push(NormalizedScore::try_new(w).unwrap());
        }
        row_offsets.push(col_indices.len() as u32);
    }

    let mut graph =
        TacticalGraphField::new_owned(cfg, &nodes, &row_offsets, &col_indices, &edge_weights)
            .unwrap();
    let mut sliced =
        TacticalGraphField::new_owned(cfg, &nodes, &row_offsets, &col_indices, &edge_weights)
            .unwrap();
    let mut reference = RefGraph::new(2, nodes.len(), cfg.diffusion, cfg.decay, adj_spec);

    graph.set_node_blocked(2, true).unwrap();
    sliced.set_node_blocked(2, true).unwrap();
    reference.open[2] = false;

    graph
        .set_node_value(0, 0, UtilityValue::try_new(15.0).unwrap())
        .unwrap();
    sliced
        .set_node_value(0, 0, UtilityValue::try_new(15.0).unwrap())
        .unwrap();
    reference.values[0][0] = 15.0;
    graph
        .set_node_value(1, 4, UtilityValue::try_new(8.0).unwrap())
        .unwrap();
    sliced
        .set_node_value(1, 4, UtilityValue::try_new(8.0).unwrap())
        .unwrap();
    reference.values[1][4] = 8.0;

    let mut snap = graph.alloc_snapshot();
    graph.capture(&mut snap).unwrap();
    let d0 = graph.canonical_digest();

    let mut t_full = Tick(0);
    let mut t_slice = Tick(0);
    for _ in 0..8 {
        let _ = graph.step_slice(t_full, 100).unwrap();
        let p_same = graph.prepare_commit(t_full).unwrap();
        graph.publish_commit(p_same);
        t_full = Tick(t_full.0 + 1);
        let p_next = graph.prepare_commit(t_full).unwrap();
        graph.publish_commit(p_next);

        // Strict budget = 1 edge per tick (forces intra-node edge slicing across every node!).
        let rev0 = sliced.revision();
        while sliced.revision() == rev0 {
            let spent = sliced.step_slice(t_slice, 1).unwrap();
            assert!(spent <= 1, "graph exceeded max_edge_visits budget!");
            let p = sliced.prepare_commit(t_slice).unwrap();
            sliced.publish_commit(p);
            t_slice = Tick(t_slice.0 + 1);
        }

        reference.step_one();
        assert_eq!(graph.canonical_digest(), sliced.canonical_digest());
        for l in 0..2 {
            for (u, &ref_val) in reference.values[usize::from(l)].iter().enumerate() {
                assert_eq!(
                    graph.sample_node(l, u).unwrap().value.to_bits(),
                    ref_val.to_bits()
                );
                assert_eq!(
                    sliced.sample_node(l, u).unwrap().value.to_bits(),
                    ref_val.to_bits()
                );
                assert_eq!(
                    graph.sample_target(l, nodes[u]).unwrap().value.to_bits(),
                    ref_val.to_bits()
                );
            }
        }
    }

    let prep = graph.prepare_restore(&snap).unwrap();
    graph.publish_restore(prep);
    assert_eq!(graph.canonical_digest(), d0);
}

const TEST_SOURCE: FieldSourceId = FieldSourceId(0x511C_E001);

const fn test_stamp(rev: u64) -> SourceStamp {
    SourceStamp {
        source_id: TEST_SOURCE,
        revision: FieldRevision(rev),
    }
}

struct SliceSource<'a> {
    stamp: SourceStamp,
    items: &'a [TargetKey],
}

impl CandidateSource for SliceSource<'_> {
    fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
        (self.stamp, self.items)
    }
}

#[test]
fn eqs_sliced_matches_exhaustive_reference_and_enforces_f_plus_one() {
    let _guard = DeterministicFpGuard::enter();
    let candidates: Vec<TargetKey> = (1..=37).map(|i| TargetKey::Slot(SlotId(i))).collect();
    let scorer = |_agent: AgentId, target: TargetKey| -> Option<UtilityValue> {
        let TargetKey::Slot(SlotId(id)) = target else {
            return None;
        };
        if id % 7 == 0 {
            return Some(UtilityValue::ZERO);
        }
        let bucket = (id % 5) as f32 * 0.25 + 0.1;
        UtilityValue::try_new(bucket).ok()
    };
    let expected = ref_eqs_top_k(&candidates, 5, |t| {
        scorer(AgentId(1), t).map(UtilityValue::to_bits)
    });
    assert_eq!(expected.len(), 5);

    for budget in [1u32, 2, 3, 7, 13, 100] {
        let mut pool = EqsPool::new_owned(4, 5).unwrap();
        let src = SliceSource {
            stamp: test_stamp(4),
            items: &candidates,
        };
        let qid = pool
            .submit(
                EqsRequest {
                    agent: AgentId(1),
                    top_k: 5,
                    restart_policy: EqsRestartPolicy::FailOnChange,
                    timeout: TickDelta(60),
                },
                src.stamp,
                Tick(0),
            )
            .unwrap();
        let mut wakes = [ExtensionMandatoryItem {
            agent: AgentId(0),
            tag: 0,
        }; 4];
        let mut tick = Tick(0);
        let finish_tick = loop {
            let _ = pool
                .step_queries(tick, budget, &src, scorer, &mut wakes)
                .unwrap();
            if pool.query_state(qid).unwrap().status == EqsStatus::Ready {
                assert_eq!(pool.status_at(qid, tick), Some(EqsStatus::InProgress));
                assert!(pool.ready_results(qid, tick).is_none());
                break tick;
            }
            tick = Tick(tick.0 + 1);
            assert!(tick.0 < 60);
        };
        let visible_tick = Tick(finish_tick.0 + 1);
        assert_eq!(pool.status_at(qid, visible_tick), Some(EqsStatus::Ready));
        let got: Vec<(TargetKey, u32)> = pool
            .ready_results(qid, visible_tick)
            .unwrap()
            .iter()
            .map(|r| (r.target, r.score.to_bits()))
            .collect();
        assert_eq!(got, expected, "budget={budget}");
    }
}

#[test]
fn eqs_revision_churn_preserves_deadline_and_terminates_stale() {
    let _guard = DeterministicFpGuard::enter();
    let candidates: Vec<TargetKey> = (1..=20).map(|i| TargetKey::Slot(SlotId(i))).collect();
    let mut pool = EqsPool::new_owned(4, 4).unwrap();
    let q_restart = pool
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 3,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                timeout: TickDelta(10),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    let q_fail = pool
        .submit(
            EqsRequest {
                agent: AgentId(2),
                top_k: 3,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(10),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();

    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];

    for step in 1..=4u64 {
        if step == 1 || step == 3 {
            let id = if step == 1 { q_fail } else { q_restart };
            assert_eq!(pool.status_at(id, Tick(step)), Some(EqsStatus::InProgress));
            assert_eq!(
                pool.status_at_stamp(id, Tick(step), test_stamp(step)),
                Some(EqsStatus::Stale)
            );
        }
        let src = SliceSource {
            stamp: test_stamp(step),
            items: &candidates,
        };
        let _ = pool
            .step_queries(
                Tick(step),
                3,
                &src,
                |_, _| Some(UtilityValue::try_new(1.0).unwrap()),
                &mut wakes,
            )
            .unwrap();
        assert_eq!(pool.query_state(q_restart).unwrap().deadline, Tick(10));
        if step == 1 {
            assert_eq!(pool.status_at(q_fail, Tick(step)), Some(EqsStatus::Stale));
            assert_eq!(pool.query_state(q_restart).unwrap().restarts_used, 1);
            assert_eq!(
                pool.status_at(q_restart, Tick(step)),
                Some(EqsStatus::InProgress)
            );
        } else if step == 2 {
            assert_eq!(pool.query_state(q_restart).unwrap().restarts_used, 2);
            assert_eq!(
                pool.status_at(q_restart, Tick(step)),
                Some(EqsStatus::InProgress)
            );
        } else if step == 3 {
            assert_eq!(
                pool.status_at(q_restart, Tick(step)),
                Some(EqsStatus::Stale)
            );
        }
    }
}

#[test]
fn eqs_mandatory_deadline_wakes_at_zero_budget_and_fails_closed() {
    let _guard = DeterministicFpGuard::enter();
    let candidates = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let src = SliceSource {
        stamp: test_stamp(0),
        items: &candidates,
    };
    let mut pool = EqsPool::new_owned(4, 2).unwrap();
    let q1 = pool
        .submit(
            EqsRequest {
                agent: AgentId(7),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(3),
            },
            src.stamp,
            Tick(0),
        )
        .unwrap();
    let q2 = pool
        .submit(
            EqsRequest {
                agent: AgentId(9),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(3),
            },
            src.stamp,
            Tick(0),
        )
        .unwrap();

    let digest_before = pool.canonical_digest();
    let mut tiny = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 1];
    assert_eq!(
        pool.step_queries(Tick(3), 0, &src, |_, _| None, &mut tiny),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(pool.canonical_digest(), digest_before);
    assert_eq!(pool.status_at(q1, Tick(3)), Some(EqsStatus::Stale));

    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 2];
    let (scored, wake_count) = pool
        .step_queries(Tick(3), 0, &src, |_, _| None, &mut wakes)
        .unwrap();
    assert_eq!(scored, 0);
    assert_eq!(wake_count, 2);
    assert_eq!(wakes[0].agent, AgentId(7));
    assert_eq!(wakes[1].agent, AgentId(9));
    assert_eq!(pool.status_at(q1, Tick(3)), Some(EqsStatus::Stale));
    assert_eq!(pool.status_at(q2, Tick(3)), Some(EqsStatus::Stale));
}

struct EmptyWorld;
impl WorldView for EmptyWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        _target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        Ok(NormalizedScore::ZERO)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&[] as &[Candidate])
    }
}

#[test]
fn eqs_revalidation_and_cover_reservation_reject_stale_and_enforce_exclusivity() {
    let _guard = DeterministicFpGuard::enter();
    let mut builder = BrainBuilder::new(1, 1);
    let cover_pool = builder.add_quota_pool("cover_slots", 1, true);
    let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let take_cover = builder.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(1))
            .quota(cover_pool, TickDelta(5))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    builder.scope_action(root, take_cover);
    let built = builder.build().unwrap();
    let action_def = &built.brain.actions()[0];

    let mut eqs = EqsPool::new_owned(4, 3).unwrap();
    let candidates = [
        TargetKey::Slot(SlotId(10)),
        TargetKey::Slot(SlotId(11)),
        TargetKey::Slot(SlotId(12)),
    ];
    let src = SliceSource {
        stamp: test_stamp(1),
        items: &candidates,
    };
    let q_a = eqs
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 3,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            src.stamp,
            Tick(0),
        )
        .unwrap();
    let q_b = eqs
        .submit(
            EqsRequest {
                agent: AgentId(2),
                top_k: 3,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            src.stamp,
            Tick(0),
        )
        .unwrap();
    let q_stale = eqs
        .submit(
            EqsRequest {
                agent: AgentId(3),
                top_k: 3,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(1),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();

    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];
    let _ = eqs
        .step_queries(
            Tick(0),
            100,
            &src,
            |_a, t| match t {
                TargetKey::Slot(SlotId(10)) => Some(UtilityValue::try_new(0.95).unwrap()),
                TargetKey::Slot(SlotId(11)) => Some(UtilityValue::try_new(0.80).unwrap()),
                TargetKey::Slot(SlotId(12)) => Some(UtilityValue::try_new(0.60).unwrap()),
                _ => None,
            },
            &mut wakes,
        )
        .unwrap();

    // At Tick(0), Ready queries are STILL invisible -> no reservation proposals!
    assert!(
        propose_reservation_from_eqs(
            &eqs,
            q_a,
            Tick(0),
            src.stamp,
            AgentId(1),
            action_def,
            |_| false,
            |_| true,
        )
        .unwrap()
        .is_none()
    );

    // P0-7: Wrong agent ownership is rejected!
    assert_eq!(
        propose_reservation_from_eqs(
            &eqs,
            q_a,
            Tick(1),
            src.stamp,
            AgentId(2),
            action_def,
            |_| false,
            |_| true,
        ),
        Err(SpatialError::InvalidField)
    );

    // P0-7: Superseded SourceStamp or past-deadline Ready query NEVER grants a reservation!
    assert!(
        propose_reservation_from_eqs(
            &eqs,
            q_a,
            Tick(1),
            test_stamp(2),
            AgentId(1),
            action_def,
            |_| false,
            |_| true,
        )
        .unwrap()
        .is_none()
    );
    assert!(
        propose_reservation_from_eqs(
            &eqs,
            q_a,
            Tick(6), // deadline = Tick(5) -> expired!
            src.stamp,
            AgentId(1),
            action_def,
            |_| false,
            |_| true,
        )
        .unwrap()
        .is_none()
    );

    assert_eq!(eqs.status_at(q_stale, Tick(1)), Some(EqsStatus::Stale));
    assert!(
        propose_reservation_from_eqs(
            &eqs,
            q_stale,
            Tick(1),
            src.stamp,
            AgentId(3),
            action_def,
            |_| false,
            |_| true,
        )
        .unwrap()
        .is_none()
    );

    // Agent 1's #1 finalist Slot(10) is invalidated -> falls back to #2 Slot(11)!
    let prop_a = propose_reservation_from_eqs(
        &eqs,
        q_a,
        Tick(1),
        src.stamp,
        AgentId(1),
        action_def,
        |_| false,
        |t| t != TargetKey::Slot(SlotId(10)),
    )
    .unwrap()
    .unwrap();
    assert_eq!(prop_a.target, TargetKey::Slot(SlotId(11)));

    let prop_b = propose_reservation_from_eqs(
        &eqs,
        q_b,
        Tick(1),
        src.stamp,
        AgentId(2),
        action_def,
        |_| false,
        |t| t != TargetKey::Slot(SlotId(10)),
    )
    .unwrap()
    .unwrap();
    assert_eq!(prop_b.target, TargetKey::Slot(SlotId(11)));

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    kernel.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    kernel.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
    kernel.push_external_proposal(prop_a).unwrap();
    kernel.push_external_proposal(prop_b).unwrap();

    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;
    let _ = kernel
        .tick_all(
            &EmptyWorld,
            Tick(1),
            0,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();

    let a1 = kernel.active_execution(AgentId(1), ChannelId(0));
    let a2 = kernel.active_execution(AgentId(2), ChannelId(0));
    assert!(a1.is_some() && a2.is_none());
    assert_eq!(a1.unwrap().target, TargetKey::Slot(SlotId(11)));
}

#[test]
fn joint_core_plus_spatial_transaction_failure_injection_and_rollback_chaos() {
    let _guard = DeterministicFpGuard::enter();
    let mut builder = BrainBuilder::new(1, 1);
    let pool = builder.add_quota_pool("cover", 1, true);
    let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act = builder.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(5)
            .resources(ResourceMask(1))
            .quota(pool, TickDelta(4))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    builder.scope_action(root, act);
    let built = builder.build().unwrap();
    let action_def = &built.brain.actions()[0];

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(8, 16)).unwrap();
    for i in 1..=6u64 {
        kernel.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
    }

    let gcfg = GridConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(64),
        max_portals: 2,
        tile_pool_pages: 160,
    };
    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    let mut eqs = EqsPool::new_owned(8, 2).unwrap();

    let mut k_snaps: Vec<_> = (0..16).map(|_| kernel.alloc_snapshot().unwrap()).collect();
    let mut g_snaps: Vec<_> = (0..16).map(|_| grid.alloc_snapshot().unwrap()).collect();
    let mut e_snaps: Vec<_> = (0..16).map(|_| eqs.alloc_snapshot()).collect();
    let mut digests: Vec<([u8; 32], [u8; 32], [u8; 32])> = vec![([0; 32], [0; 32], [0; 32]); 16];

    let mut batches = [BatchOutput::new_owned(32, 32, false)];
    let mut trace = NoopTrace;
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 8];
    let cover_targets = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
    ];

    grid.set_cell(0, cell(0, 0, 0, 1, 1), UtilityValue::try_new(5.0).unwrap())
        .unwrap();
    kernel.capture(&mut k_snaps[0]).unwrap();
    grid.capture(&mut g_snaps[0]).unwrap();
    eqs.capture(&mut e_snaps[0]).unwrap();
    let snap_d = (
        kernel.canonical_digest(),
        grid.canonical_digest(),
        eqs.canonical_digest(),
    );

    grid.set_cell(0, cell(1, 1, 0, 2, 2), UtilityValue::try_new(9.0).unwrap())
        .unwrap();
    let _ = grid.step_slice(Tick(0), 100, SimdMode::Auto).unwrap();
    let _ = eqs
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                timeout: TickDelta(4),
            },
            grid.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let live_d = (
        kernel.canonical_digest(),
        grid.canonical_digest(),
        eqs.canonical_digest(),
    );
    assert_ne!(live_d, snap_d);

    let mut other_cfg = gcfg;
    other_cfg.decay = 0.25;
    let mut other_grid = ChunkedGridField::new_owned(other_cfg).unwrap();
    let mut bad_g = other_grid.alloc_snapshot().unwrap();
    other_grid.capture(&mut bad_g).unwrap();
    let joint_res = (|| -> Result<(), &'static str> {
        let pk = kernel.prepare_restore(&k_snaps[0]).map_err(|_| "core")?;
        let pg = grid.prepare_restore(&bad_g).map_err(|_| "grid")?;
        let pe = eqs.prepare_restore(&e_snaps[0]).map_err(|_| "eqs")?;
        kernel.publish_restore(pk);
        grid.publish_restore(pg);
        eqs.publish_restore(pe);
        Ok(())
    })();
    assert_eq!(joint_res, Err("grid"));
    assert_eq!(
        (
            kernel.canonical_digest(),
            grid.canonical_digest(),
            eqs.canonical_digest()
        ),
        live_d,
    );
    grid.recycle(&mut bad_g);

    let pk = kernel.prepare_restore(&k_snaps[0]).unwrap();
    let pg = grid.prepare_restore(&g_snaps[0]).unwrap();
    let pe = eqs.prepare_restore(&e_snaps[0]).unwrap();
    kernel.publish_restore(pk);
    grid.publish_restore(pg);
    eqs.publish_restore(pe);
    assert_eq!(
        (
            kernel.canonical_digest(),
            grid.canonical_digest(),
            eqs.canonical_digest()
        ),
        snap_d
    );

    // 120-tick joint Core + Grid + EQS nested 1..=6 frame rollback chaos with explicit ring horizon!
    let mut rng = SplitMix64::new(0x52_C001_BA11);
    let mut cur_tick = 0u64;
    let mut oldest_valid_tick = 0u64;
    let mut active_qids = [None; 6];
    let mut handle_history = [active_qids; 16];
    for step in 0..120u64 {
        let slot = (cur_tick as usize) % 16;
        kernel.capture(&mut k_snaps[slot]).unwrap();
        grid.capture(&mut g_snaps[slot]).unwrap();
        eqs.capture(&mut e_snaps[slot]).unwrap();
        handle_history[slot] = active_qids;
        digests[slot] = (
            kernel.canonical_digest(),
            grid.canonical_digest(),
            eqs.canonical_digest(),
        );
        if cur_tick >= 16 {
            oldest_valid_tick = oldest_valid_tick.max(cur_tick - 15);
        }

        if !grid.is_slice_in_progress() && !grid.has_staged_commit() {
            let lx = (rng.next_u64() % 4) as u16;
            let ly = (rng.next_u64() % 4) as u16;
            grid.set_cell(
                0,
                cell(0, 0, 0, lx, ly),
                UtilityValue::try_new(2.0).unwrap(),
            )
            .unwrap();
        }
        let _ = grid.step_slice(Tick(cur_tick), 25, SimdMode::Auto).unwrap();

        let src = SliceSource {
            stamp: grid.source_stamp(),
            items: &cover_targets,
        };
        let a_idx = (step as usize) % 6;
        if active_qids[a_idx].is_none() {
            let qid = eqs
                .submit(
                    EqsRequest {
                        agent: AgentId(a_idx as u64 + 1),
                        top_k: 2,
                        restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                        timeout: TickDelta(4),
                    },
                    grid.source_stamp(),
                    Tick(cur_tick),
                )
                .unwrap();
            active_qids[a_idx] = Some(qid);
        }
        let (_, wake_n) = eqs
            .step_queries(
                Tick(cur_tick),
                4,
                &src,
                |ag, t| {
                    let bonus = match t {
                        TargetKey::Slot(SlotId(s)) => {
                            ((ag.0 + u64::from(s)) % 5) as f32 * 0.2 + 0.1
                        }
                        _ => 0.1,
                    };
                    UtilityValue::try_new(bonus).ok()
                },
                &mut wakes,
            )
            .unwrap();
        for w in &wakes[..wake_n] {
            kernel.push_extension_mandatory(*w).unwrap();
        }
        for (i, qopt) in active_qids.iter_mut().enumerate() {
            if let Some(qid) = *qopt {
                if let Some(prop) = propose_reservation_from_eqs(
                    &eqs,
                    qid,
                    Tick(cur_tick),
                    grid.source_stamp(),
                    AgentId(i as u64 + 1),
                    action_def,
                    |_| false,
                    |_| true,
                )
                .unwrap()
                {
                    kernel.push_external_proposal(prop).unwrap();
                    assert!(eqs.release(qid));
                    *qopt = None;
                } else if matches!(
                    eqs.status_at_stamp(qid, Tick(cur_tick), grid.source_stamp()),
                    Some(EqsStatus::Stale | EqsStatus::Failed | EqsStatus::Ready)
                ) {
                    assert!(eqs.release(qid));
                    *qopt = None;
                }
            }
        }

        assert_eq!(eqs.active_count(), active_qids.iter().flatten().count());
        let plan = kernel
            .plan_tick(&EmptyWorld, Tick(cur_tick), 6, &mut trace, None)
            .unwrap();
        batches[0].clear(false);
        kernel
            .run_batch(
                &plan,
                0..plan.work_count,
                &EmptyWorld,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batches[0],
            )
            .unwrap();
        let pk = kernel.prepare_commit(&plan, &batches).unwrap();
        let pg = grid.prepare_commit(Tick(cur_tick)).unwrap();
        let _ = kernel.publish_commit(pk, &batches, &mut trace, None);
        grid.publish_commit(pg);
        cur_tick += 1;

        let max_back = cur_tick.saturating_sub(oldest_valid_tick).min(6);
        if max_back >= 1 && (rng.next_u64() % 7) == 0 {
            let back = (rng.next_u64() % max_back) + 1;
            let target_tick = cur_tick - back;
            let rslot = (target_tick as usize) % 16;
            let rpk = kernel.prepare_restore(&k_snaps[rslot]).unwrap();
            let rpg = grid.prepare_restore(&g_snaps[rslot]).unwrap();
            let rpe = eqs.prepare_restore(&e_snaps[rslot]).unwrap();
            kernel.publish_restore(rpk);
            grid.publish_restore(rpg);
            eqs.publish_restore(rpe);
            assert_eq!(
                (
                    kernel.canonical_digest(),
                    grid.canonical_digest(),
                    eqs.canonical_digest()
                ),
                digests[rslot],
                "joint rollback to tick {target_tick} diverged"
            );
            active_qids = handle_history[rslot];
            for id in active_qids.iter().flatten() {
                assert!(eqs.query_state(*id).is_some());
            }
            cur_tick = target_tick;
        }
    }

    for id in active_qids.into_iter().flatten() {
        assert!(eqs.release(id));
    }
    assert_eq!(eqs.active_count(), 0);
    for s in &mut g_snaps {
        grid.recycle(s);
    }
}

#[test]
fn no_std_from_buffers_matches_owned_bit_exact_even_with_dirty_memory() {
    let _guard = DeterministicFpGuard::enter();
    let gcfg = GridConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.1,
        layout_skew: FieldLayoutSkew(16),
        max_portals: 2,
        tile_pool_pages: 12,
    };
    let req = gcfg.requirements().unwrap();
    let mut page_data = vec![999.0_f32; req.page_data + 13];
    let mut page_refs = vec![77u32; req.page_refs + 5];
    let mut front_pages = vec![123u32; req.tile_tables + 3];
    let mut back_pages = vec![456u32; req.tile_tables + 3];
    let mut open_mask = vec![0u8; req.cells_per_layer + 7];
    let mut portals = vec![FloorPortal::default(); req.portals + 2];
    let mut rc = vec![-1.0_f32; req.row_scratch + 4];
    let mut rn = vec![-1.0_f32; req.row_scratch + 4];
    let mut rs = vec![-1.0_f32; req.row_scratch + 4];
    let mut rw = vec![-1.0_f32; req.row_scratch + 4];
    let mut re = vec![-1.0_f32; req.row_scratch + 4];
    let mut ro = vec![-1.0_f32; req.row_scratch + 4];
    let mut rout = vec![-1.0_f32; req.row_scratch + 4];
    let mut ckeys = vec![TargetKey::Entity(999); req.cells_per_layer + 5];

    let mut borrowed_grid = ChunkedGridField::from_buffers(
        gcfg,
        GridBuffers {
            page_data: &mut page_data,
            page_refs: &mut page_refs,
            front_pages: &mut front_pages,
            back_pages: &mut back_pages,
            open_mask: &mut open_mask,
            portals: &mut portals,
            row_center: &mut rc,
            row_north: &mut rn,
            row_south: &mut rs,
            row_west: &mut rw,
            row_east: &mut re,
            row_open: &mut ro,
            row_out: &mut rout,
            candidate_keys: &mut ckeys,
        },
    )
    .unwrap();
    let mut owned_grid = ChunkedGridField::new_owned(gcfg).unwrap();
    assert_eq!(
        borrowed_grid.canonical_digest(),
        owned_grid.canonical_digest()
    );

    let mut s_fp = vec![99u32; req.tile_tables + 2];
    let mut s_bp = vec![88u32; req.tile_tables + 2];
    let mut s_om = vec![0u8; req.cells_per_layer + 2];
    let mut s_pt = vec![FloorPortal::default(); req.portals + 2];
    let mut borrowed_snap = GridSnapshot::from_buffers(
        gcfg,
        GridSnapshotBuffers {
            front_pages: &mut s_fp,
            back_pages: &mut s_bp,
            open_mask: &mut s_om,
            portals: &mut s_pt,
        },
    )
    .unwrap();
    borrowed_grid.capture(&mut borrowed_snap).unwrap();
    borrowed_grid
        .set_cell(0, cell(0, 0, 0, 1, 1), UtilityValue::try_new(4.0).unwrap())
        .unwrap();
    owned_grid
        .set_cell(0, cell(0, 0, 0, 1, 1), UtilityValue::try_new(4.0).unwrap())
        .unwrap();
    let _ = step_and_commit_grid(&mut borrowed_grid, Tick(0), u32::MAX, SimdMode::Auto);
    let _ = step_and_commit_grid(&mut owned_grid, Tick(0), u32::MAX, SimdMode::Auto);
    assert_eq!(
        borrowed_grid.canonical_digest(),
        owned_grid.canonical_digest()
    );
    borrowed_grid.recycle(&mut borrowed_snap);

    let grcfg = GraphConfig {
        layers: 1,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.1,
    };
    let nodes = [TargetKey::Entity(1), TargetKey::Entity(2)];
    let roff = [0u32, 1, 2];
    let cidx = [1u32, 0];
    let ew = [NormalizedScore::ONE, NormalizedScore::ONE];
    let greq = grcfg.requirements(2, 2).unwrap();
    let mut gn = vec![TargetKey::None; greq.nodes + 1];
    let mut gno = vec![99u32; greq.nodes + 1];
    let mut gro = vec![99u32; greq.row_offsets + 1];
    let mut gci = vec![99u32; greq.edges + 1];
    let mut gew = vec![NormalizedScore::ZERO; greq.edges + 1];
    let mut gon = vec![0u8; greq.nodes + 1];
    let mut gfv = vec![-5.0_f32; greq.values + 1];
    let mut gbv = vec![-5.0_f32; greq.values + 1];
    let mut b_graph = TacticalGraphField::from_buffers(
        grcfg,
        &nodes,
        &roff,
        &cidx,
        &ew,
        GraphBuffers {
            nodes: &mut gn,
            node_order: &mut gno,
            row_offsets: &mut gro,
            col_indices: &mut gci,
            edge_weights: &mut gew,
            open_nodes: &mut gon,
            front_values: &mut gfv,
            back_values: &mut gbv,
        },
    )
    .unwrap();
    let o_graph = TacticalGraphField::new_owned(grcfg, &nodes, &roff, &cidx, &ew).unwrap();
    assert_eq!(b_graph.canonical_digest(), o_graph.canonical_digest());
    let mut sfv = vec![1.0_f32; greq.values];
    let mut sbv = vec![1.0_f32; greq.values];
    let mut son = vec![0u8; greq.nodes];
    let mut b_gsnap = GraphSnapshot::from_buffers(
        grcfg,
        2,
        GraphSnapshotBuffers {
            front_values: &mut sfv,
            back_values: &mut sbv,
            open_nodes: &mut son,
        },
    )
    .unwrap();
    b_graph.capture(&mut b_gsnap).unwrap();
    let gp = b_graph.prepare_restore(&b_gsnap).unwrap();
    b_graph.publish_restore(gp);

    let ereq = EqsRequirements::compute(2, 3).unwrap();
    let mut eslots = vec![EqsQuerySlot::default(); ereq.slots + 1];
    let mut eres = vec![EqsResult::default(); ereq.results + 1];
    let mut eord = vec![99u32; ereq.slots + 1];
    let mut b_eqs = EqsPool::from_buffers(
        2,
        3,
        EqsBuffers {
            slots: &mut eslots,
            results: &mut eres,
            active_order: &mut eord,
        },
    )
    .unwrap();
    let o_eqs = EqsPool::new_owned(2, 3).unwrap();
    assert_eq!(b_eqs.canonical_digest(), o_eqs.canonical_digest());
    let mut s_eslots = vec![EqsQuerySlot::default(); ereq.slots];
    let mut s_eres = vec![EqsResult::default(); ereq.results];
    let mut b_esnap = EqsSnapshot::from_buffers(
        2,
        3,
        EqsSnapshotBuffers {
            slots: &mut s_eslots,
            results: &mut s_eres,
        },
    )
    .unwrap();
    b_eqs.capture(&mut b_esnap).unwrap();
    let ep = b_eqs.prepare_restore(&b_esnap).unwrap();
    b_eqs.publish_restore(ep);
}

// ===== M2 ADVERSARIAL AUDIT REGRESSION LOCKS (P0-1..P1-6) =====

#[test]
fn audit_lock_cross_instance_grid_snapshot_cannot_corrupt_refcounts_or_panic() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 1,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 6,
    };
    let mut g1 = ChunkedGridField::new_owned(cfg).unwrap();
    let mut g2 = ChunkedGridField::new_owned(cfg).unwrap();
    let mut snap = g1.alloc_snapshot().unwrap();
    g1.set_cell(0, cell(0, 0, 0, 0, 0), UtilityValue::try_new(5.0).unwrap())
        .unwrap();
    g1.capture(&mut snap).unwrap();

    // Foreign capture, restore, and try_recycle are strictly rejected!
    assert_eq!(g2.capture(&mut snap), Err(SpatialError::InvalidField));
    assert_eq!(
        g2.prepare_restore(&snap).unwrap_err(),
        SpatialError::InvalidField
    );
    assert_eq!(g2.try_recycle(&mut snap), Err(SpatialError::InvalidField));
    // Safe recycle on a larger grid must not panic OOB!
    let big_cfg = GridConfig {
        chunks_x: 3,
        tile_pool_pages: 12,
        ..cfg
    };
    let mut big = ChunkedGridField::new_owned(big_cfg).unwrap();
    big.recycle(&mut snap);
    assert!(snap.is_valid());
    g1.recycle(&mut snap);
    assert!(!snap.is_valid());
}

#[test]
fn audit_lock_atomic_cow_exhaustion_prevents_portal_double_apply_and_partial_writes() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 2,
        chunks_x: 2,
        chunks_y: 1, // 2 tiles -> 2 front + 2 back + only 1 free page = 5 pages
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 5,
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let p1 = FloorPortal {
        from: cell(0, 0, 0, 0, 0),
        to: cell(1, 0, 0, 0, 0),
        weight: NormalizedScore::ONE,
    };
    g.add_portal(p1).unwrap();
    // Duplicate portal rejected (P0-8)!
    assert_eq!(g.add_portal(p1), Err(SpatialError::InvalidField));
    g.set_cell(0, cell(0, 0, 0, 0, 0), UtilityValue::try_new(8.0).unwrap())
        .unwrap();

    // Pin all 4 live pages via snapshot -> only 1 free page left.
    let mut snap = g.alloc_snapshot().unwrap();
    g.capture(&mut snap).unwrap();
    let d_before = g.canonical_digest();

    // Full step needs 2 back CoW pages (> 1 free) -> fails closed with ZERO mutation!
    assert_eq!(
        g.step_slice(Tick(0), 8, SimdMode::Auto),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(g.canonical_digest(), d_before);
    assert!(!g.is_slice_in_progress());

    // shift_origin needs 2 back CoW pages -> fails closed with ZERO mutation!
    assert_eq!(g.shift_origin(1, 0), Err(SpatialError::CapacityExceeded));
    assert_eq!(g.canonical_digest(), d_before);

    // fill_open_layer needs 2 front CoW pages -> fails closed with ZERO mutation!
    assert_eq!(
        g.fill_open_layer(0, UtilityValue::try_new(1.0).unwrap()),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(g.canonical_digest(), d_before);

    g.recycle(&mut snap);
}

#[test]
fn audit_lock_mid_slice_wall_and_digest_completeness_and_max_tick_f_plus_one() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 2,
        chunks_x: 2,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 16,
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let target = cell(0, 0, 0, 0, 0);
    g.set_cell(0, target, UtilityValue::try_new(10.0).unwrap())
        .unwrap();
    let _ = g.step_slice(Tick(0), 8, SimdMode::Auto).unwrap();
    assert!(g.has_staged_commit());

    // P0-4: Blocking `target` while staged cancels the staged commit & bumps revision -> wall stays 0!
    let rev_before = g.revision();
    g.set_wall(target, true).unwrap();
    assert_eq!(g.revision(), FieldRevision(rev_before.0 + 1));
    assert!(!g.has_staged_commit());
    let p = g.prepare_commit(Tick(1)).unwrap();
    g.publish_commit(p);
    assert_eq!(g.sample(0, target).unwrap().value, UtilityValue::ZERO);

    // P1-1: Strict F+1 even at `Tick(u64::MAX)`!
    let _ = g.step_slice(Tick(u64::MAX), 8, SimdMode::Auto).unwrap();
    let p_max = g.prepare_commit(Tick(u64::MAX)).unwrap();
    let rev_at_max = g.revision();
    g.publish_commit(p_max);
    assert_eq!(g.revision(), rev_at_max, "F+1 violated at Tick(u64::MAX)!");

    // P0-5 #1: Mid-slice canonical_digest excludes dead uncomputed back cells `>= slice_cursor`!
    let mut g_fresh = ChunkedGridField::new_owned(cfg).unwrap();
    let mut g_dirty_back = ChunkedGridField::new_owned(cfg).unwrap();
    g_dirty_back
        .set_cell(0, cell(1, 0, 0, 1, 1), UtilityValue::try_new(7.0).unwrap())
        .unwrap();
    let _ = step_and_commit_grid(&mut g_dirty_back, Tick(0), 8, SimdMode::Auto);
    // Align `revision` and `dirty` while keeping dead back-buffer bytes different (`7.0` vs `2.0`).
    g_fresh
        .fill_open_layer(0, UtilityValue::try_new(2.0).unwrap())
        .unwrap();
    let _ = step_and_commit_grid(&mut g_fresh, Tick(0), 8, SimdMode::Auto);
    g_fresh
        .fill_open_layer(0, UtilityValue::try_new(2.0).unwrap())
        .unwrap();
    g_dirty_back
        .fill_open_layer(0, UtilityValue::try_new(2.0).unwrap())
        .unwrap();
    let _ = g_fresh.step_slice(Tick(4), 1, SimdMode::Auto).unwrap();
    let _ = g_dirty_back.step_slice(Tick(4), 1, SimdMode::Auto).unwrap();
    assert_eq!(g_fresh.revision(), g_dirty_back.revision());
    assert_eq!(g_fresh.canonical_digest(), g_dirty_back.canonical_digest());
}

#[test]
fn audit_lock_numeric_extremes_subnormal_cfg_and_graph_uniform_zero_drift() {
    let _guard = DeterministicFpGuard::enter();
    // P0-9: Subnormal diffusion (1e-40) canonicalizes to 0.0 identically in config_hash AND stepping!
    let mk = |diff: f32| GridConfig {
        chunk_size: 2,
        chunks_x: 1,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: diff,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 4,
    };
    let mut g_sub = ChunkedGridField::new_owned(mk(1e-40_f32)).unwrap();
    let mut g_zero = ChunkedGridField::new_owned(mk(0.0_f32)).unwrap();
    assert_eq!(g_sub.canonical_digest(), g_zero.canonical_digest());
    g_sub
        .set_cell(0, cell(0, 0, 0, 0, 0), UtilityValue::try_new(1e38).unwrap())
        .unwrap();
    g_zero
        .set_cell(0, cell(0, 0, 0, 0, 0), UtilityValue::try_new(1e38).unwrap())
        .unwrap();
    let _ = step_and_commit_grid(&mut g_sub, Tick(0), 4, SimdMode::Auto);
    let _ = step_and_commit_grid(&mut g_zero, Tick(0), 4, SimdMode::Auto);
    assert_eq!(g_sub.canonical_digest(), g_zero.canonical_digest());

    // P1-2: `UtilityValue::MAX` uniform grid with diffusion=0.0 never collapses via `+inf * 0 = NaN`!
    let mut g_max = ChunkedGridField::new_owned(mk(0.0)).unwrap();
    g_max.fill_open_layer(0, UtilityValue::MAX).unwrap();
    let _ = step_and_commit_grid(&mut g_max, Tick(0), 4, SimdMode::Auto);
    assert_eq!(
        g_max
            .sample(0, cell(0, 0, 0, 0, 0))
            .unwrap()
            .value
            .to_bits(),
        UtilityValue::MAX.to_bits()
    );

    // P1-3: `origin_chunk + chunks - 1` overflow rejected!
    let bad_origin = GridConfig {
        origin_chunk_x: i32::MAX,
        chunks_x: 2,
        tile_pool_pages: 8,
        ..mk(0.5)
    };
    assert_eq!(
        ChunkedGridField::new_owned(bad_origin).unwrap_err(),
        SpatialError::InvalidField
    );

    // P1-2 & P0-5 #4 & P1-4: Graph uniform field stays bit-exact with weights `[0.1, 0.2, 0.3]`,
    // `update_policy` enters `topology_hash`, and duplicate `TargetKey`s are rejected!
    let nodes = [
        TargetKey::Entity(1),
        TargetKey::Entity(2),
        TargetKey::Entity(3),
        TargetKey::Entity(4),
    ];
    let dup_nodes = [
        TargetKey::Entity(1),
        TargetKey::Entity(1),
        TargetKey::Entity(3),
        TargetKey::Entity(4),
    ];
    let ro = [0u32, 3, 4, 5, 6];
    let ci = [1u32, 2, 3, 0, 0, 0];
    let ew = [
        NormalizedScore::try_new(0.1).unwrap(),
        NormalizedScore::try_new(0.2).unwrap(),
        NormalizedScore::try_new(0.3).unwrap(),
        NormalizedScore::ONE,
        NormalizedScore::ONE,
        NormalizedScore::ONE,
    ];
    let cfg_every = GraphConfig {
        layers: 1,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.75,
        decay: 0.0,
    };
    let cfg_dirty = GraphConfig {
        update_policy: UpdatePolicy::DirtyEvent,
        ..cfg_every
    };
    assert_eq!(
        TacticalGraphField::new_owned(cfg_every, &dup_nodes, &ro, &ci, &ew).unwrap_err(),
        SpatialError::InvalidField
    );
    let mut g_e = TacticalGraphField::new_owned(cfg_every, &nodes, &ro, &ci, &ew).unwrap();
    let g_d = TacticalGraphField::new_owned(cfg_dirty, &nodes, &ro, &ci, &ew).unwrap();
    assert_ne!(g_e.canonical_digest(), g_d.canonical_digest());

    let c77 = UtilityValue::try_new(7.7).unwrap();
    for u in 0..4 {
        g_e.set_node_value(0, u, c77).unwrap();
    }
    for step in 0..10u64 {
        let _ = g_e.step_slice(Tick(step * 2), 100).unwrap();
        let p = g_e.prepare_commit(Tick(step * 2 + 1)).unwrap();
        g_e.publish_commit(p);
    }
    assert_eq!(
        g_e.sample_node(0, 0).unwrap().value.to_bits(),
        c77.to_bits()
    );
}

#[test]
fn audit_lock_eqs_policy_digest_dedup_and_fair_budget_prevent_hol_starvation() {
    let _guard = DeterministicFpGuard::enter();
    // P0-5 #5: Different `EqsRestartPolicy` produces distinct `canonical_digest`!
    let mut p1 = EqsPool::new_owned(2, 2).unwrap();
    let mut p2 = EqsPool::new_owned(2, 2).unwrap();
    let _ = p1
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    let _ = p2
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                timeout: TickDelta(5),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    assert_ne!(p1.canonical_digest(), p2.canonical_digest());

    // P1-4: Duplicate `TargetKey` in CandidateSource never occupies 2 Top-K slots!
    let dup_cands = [
        TargetKey::Slot(SlotId(5)),
        TargetKey::Slot(SlotId(5)),
        TargetKey::Slot(SlotId(6)),
    ];
    let src_dup = SliceSource {
        stamp: test_stamp(0),
        items: &dup_cands,
    };
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 2];
    let mut q_pool = EqsPool::new_owned(2, 2).unwrap();
    let q_id = q_pool
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    let mut seen = 0u32;
    let _ = q_pool
        .step_queries(
            Tick(0),
            10,
            &src_dup,
            |_, t| {
                seen += 1;
                match t {
                    TargetKey::Slot(SlotId(5)) => {
                        UtilityValue::try_new(if seen == 1 { 0.4 } else { 0.9 }).ok()
                    }
                    TargetKey::Slot(SlotId(6)) => UtilityValue::try_new(0.5).ok(),
                    _ => None,
                }
            },
            &mut wakes,
        )
        .unwrap();
    let res = q_pool.ready_results(q_id, Tick(1)).unwrap();
    assert_eq!(res.len(), 2);
    assert_eq!(res[0].target, TargetKey::Slot(SlotId(5)));
    assert_eq!(res[0].score.to_bits(), 0.9_f32.to_bits());
    assert_eq!(res[1].target, TargetKey::Slot(SlotId(6)));

    // P1-5: Fair budget sharing prevents lowest-ID query from starving higher-ID queries!
    let many_cands: Vec<TargetKey> = (1..=20).map(|i| TargetKey::Slot(SlotId(i))).collect();
    let src_many = SliceSource {
        stamp: test_stamp(0),
        items: &many_cands,
    };
    let mut fair_pool = EqsPool::new_owned(4, 2).unwrap();
    let qa = fair_pool
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(20),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    let qb = fair_pool
        .submit(
            EqsRequest {
                agent: AgentId(2),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(20),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    let _ = fair_pool
        .step_queries(
            Tick(0),
            6,
            &src_many,
            |_, _| Some(UtilityValue::try_new(1.0).unwrap()),
            &mut wakes,
        )
        .unwrap();
    assert_eq!(fair_pool.query_state(qa).unwrap().cursor, 3);
    assert_eq!(fair_pool.query_state(qb).unwrap().cursor, 3);
}

#[test]
fn audit_p2_21_chunk_direct_simd_fast_path_matches_scalar_oracle() {
    // Directly tests `chunk_size = 8` and `16` (multiples of MAX_SIMD_LANES = 8) hitting
    // `NeumannOpenRowKernel` AND partial mid-row slices hitting `NeumannRowKernel` against
    // the independent scalar reference grid (`RefGrid`).
    for &cs in &[8u16, 16u16] {
        let cfg = GridConfig {
            chunks_x: 2,
            chunks_y: 2,
            chunk_size: cs,
            floors: 1,
            layers: 2,
            origin_chunk_x: 0,
            origin_chunk_y: 0,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.4,
            decay: 0.05,
            layout_skew: FieldLayoutSkew(64),
            tile_pool_pages: 32,
            max_portals: 4,
        };
        let mut g_full = ChunkedGridField::new_owned(cfg).unwrap();
        let mut g_sliced = ChunkedGridField::new_owned(cfg).unwrap();
        let mut r_grid = RefGrid::new(rcfg(cfg));

        // Put a wall in chunk (1, 1) so chunk (0, 0) & (0, 1) take the all-open fast path while
        // chunk (1, 1) takes the masked fallback path in the exact same sweep!
        let wall = cell(1, 1, 0, 2, 3);
        g_full.set_wall(wall, true).unwrap();
        g_sliced.set_wall(wall, true).unwrap();
        r_grid.set_wall(rcell(wall), true);

        for layer in 0..2u8 {
            let src = cell(0, 0, 0, cs - 1, cs / 2);
            let v = UtilityValue::try_new(10.0 + f32::from(layer) * 5.0).unwrap();
            g_full.set_cell(layer, src, v).unwrap();
            g_sliced.set_cell(layer, src, v).unwrap();
            r_grid.set_cell(layer, rcell(src), v.get());
        }

        for step in 0..3u64 {
            let t_step = Tick(step * 2);
            let t_pub = Tick(step * 2 + 1);
            let worked = g_full.step_slice(t_step, u32::MAX, SimdMode::Auto).unwrap();
            assert!(worked > 0);
            g_full.commit(t_pub).unwrap();

            // Slice with an odd budget (13 cells) to cross chunk boundaries mid-row!
            loop {
                let w = g_sliced.step_slice(t_step, 13, SimdMode::Scalar4).unwrap();
                if w == 0 {
                    break;
                }
            }
            g_sliced.commit(t_pub).unwrap();
            r_grid.step_one();

            assert_eq!(g_full.canonical_digest(), g_sliced.canonical_digest());
            for layer in 0..2u8 {
                for cy in 0..2i32 {
                    for cx in 0..2i32 {
                        for ly in 0..cs {
                            for lx in 0..cs {
                                let c = cell(cx, cy, 0, lx, ly);
                                let got = g_full.sample(layer, c).unwrap().value.to_bits();
                                let exp = r_grid.sample(layer, rcell(c)).unwrap().to_bits();
                                assert_eq!(
                                    got, exp,
                                    "chunk-direct SIMD mismatch at cs={cs} step={step} layer={layer} cell={c:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn reference_neumann_rounding_and_rebase_by_a_full_wasm_address_space() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 1,
        chunks_y: 1,
        layers: 1,
        floors: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 1.0,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 4,
        max_portals: 0,
    };
    let mut grid = ChunkedGridField::new_owned(cfg).unwrap();
    let mut reference = RefGrid::new(rcfg(cfg));
    // Quartering this normal number loses one bit, even without flushing subnormals.
    let value = f32::from_bits(f32::MIN_POSITIVE.to_bits() + 1);
    grid.fill_open_layer(0, UtilityValue::try_new(value).unwrap())
        .unwrap();
    reference.values.fill(value);
    step_and_commit_grid(&mut grid, Tick(0), 16, SimdMode::Auto);
    reference.step_one();
    let origin = cell(0, 0, 0, 0, 0);
    assert_eq!(
        grid.sample(0, origin).unwrap().value.to_bits(),
        value.to_bits()
    );
    assert_eq!(
        reference.sample(0, rcell(origin)).unwrap().to_bits(),
        value.to_bits()
    );
    let delta = 1 << 30; // four cells per chunk, so the displacement is 2^32 cells
    grid.shift_origin(delta, delta).unwrap();
    reference.shift_origin(delta, delta);
    let shifted = cell(delta, delta, 0, 0, 0);
    assert_eq!(grid.sample(0, shifted).unwrap().value, UtilityValue::ZERO);
    assert_eq!(reference.sample(0, rcell(shifted)), Some(0.0));
}

#[test]
fn graph_f64_accumulation_avoids_subnormal_underflow_and_premature_saturation() {
    let _guard = DeterministicFpGuard::enter();
    let nodes = [
        TargetKey::Entity(1),
        TargetKey::Entity(2),
        TargetKey::Entity(3),
    ];
    for (weight, value, decay, expected) in [
        (0.5, f32::MIN_POSITIVE, 0.0, f32::MIN_POSITIVE),
        (1.0, f32::MAX, 0.5, f32::MAX * 0.5),
    ] {
        let cfg = GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 1.0,
            decay,
        };
        let mut graph = TacticalGraphField::new_owned(
            cfg,
            &nodes,
            &[0, 2, 2, 2],
            &[1, 2],
            &[NormalizedScore::try_new(weight).unwrap(); 2],
        )
        .unwrap();
        let mut reference = RefGraph::new(
            1,
            3,
            1.0,
            decay,
            vec![vec![(1, weight), (2, weight)], vec![], vec![]],
        );
        for (i, slot) in reference.values[0].iter_mut().enumerate().skip(1) {
            graph
                .set_node_value(0, i, UtilityValue::try_new(value).unwrap())
                .unwrap();
            *slot = value;
        }
        reference.step_one();
        for t in 0..5 {
            graph.step_slice(Tick(t), 1).unwrap();
            graph.commit(Tick(t)).unwrap();
        }
        assert_eq!(reference.values[0][0].to_bits(), expected.to_bits());
        assert_eq!(
            graph.sample_node(0, 0).unwrap().value.to_bits(),
            expected.to_bits()
        );
    }
}
