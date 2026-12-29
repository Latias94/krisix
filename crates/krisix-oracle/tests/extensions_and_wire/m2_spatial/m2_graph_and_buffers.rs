#![forbid(unsafe_code)]

use super::*;

#[test]
fn tactical_graph_matches_independent_reference_and_rolls_back() {
    let _guard = DeterministicFpGuard::enter();
    let mut cfg = GraphConfig {
        layer_params: Default::default(),
        layers: 2,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.6,
        decay: 0.05,
    };
    cfg.layer_params[1] = Some(krisix_spatial::LayerDiffusion {
        diffusion: 0.125,
        decay: 0.25,
    });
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

    reference.layer_params[1] = (0.125, 0.25);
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
    for step in 0..8 {
        if step == 3 {
            let weight = NormalizedScore::try_new(0.125).unwrap();
            graph.set_directed_edge_weight(1, 3, weight).unwrap();
            sliced.set_edge_weight(1, 2, weight).unwrap();
            reference.adj[1][2].1 = weight.get();
        }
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

#[test]
fn audit_lock_numeric_extremes_subnormal_cfg_and_graph_uniform_zero_drift() {
    let _guard = DeterministicFpGuard::enter();
    // P0-9: Subnormal diffusion (1e-40) canonicalizes to 0.0 identically in config_hash AND stepping!
    let mk = |diff: f32| GridConfig {
        layer_params: Default::default(),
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
        layer_params: Default::default(),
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
            layer_params: Default::default(),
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

#[test]
fn no_std_from_buffers_matches_owned_bit_exact_even_with_dirty_memory() {
    let _guard = DeterministicFpGuard::enter();
    let gcfg = GridConfig {
        layer_params: Default::default(),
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
    borrowed_grid.recycle(&mut borrowed_snap).unwrap();

    let grcfg = GraphConfig {
        layer_params: Default::default(),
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
    let mut weights = vec![NormalizedScore::ZERO; ew.len()];
    let mut b_gsnap = GraphSnapshot::from_buffers(
        grcfg,
        2,
        GraphSnapshotBuffers {
            edge_weights: &mut weights,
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
