#![forbid(unsafe_code)]

use super::*;

#[test]
fn grid_matches_independent_scalar_reference_and_digest_across_slicing() {
    let _guard = DeterministicFpGuard::enter();
    let mut cfg = GridConfig {
        layer_params: Default::default(),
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
    cfg.layer_params[1] = Some(krisix_spatial::LayerDiffusion {
        diffusion: 0.125,
        decay: 0.25,
    });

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
        // Shared destination with opposing/mixed flux from two distinct sources.
        FloorPortal {
            from: cell(-1, 2, 0, 2, 2),
            to: cell(0, 2, 1, 1, 1),
            weight: NormalizedScore::try_new(0.6).unwrap(),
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
        layer_params: Default::default(),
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
            layer_params: Default::default(),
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
        layer_params: Default::default(),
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
        layer_params: Default::default(),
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
        layer_params: Default::default(),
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
        layer_params: Default::default(),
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
    let mut snap = g.alloc_snapshot();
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
        g.recycle(&mut snap).unwrap();
    }
    assert!(!snap.is_valid());
}

#[test]
fn audit_p2_21_chunk_direct_simd_fast_path_matches_scalar_oracle() {
    // Directly tests `chunk_size = 8` and `16` (multiples of MAX_SIMD_LANES = 8) hitting
    // `NeumannOpenRowKernel` AND partial mid-row slices hitting `NeumannRowKernel` against
    // the independent scalar reference grid (`RefGrid`).
    for &cs in &[8u16, 16u16] {
        let cfg = GridConfig {
            layer_params: Default::default(),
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
        layer_params: Default::default(),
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
