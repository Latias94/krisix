use crate::{prelude::*, wire_section::*};
use alloc::vec;
use krisix::{
    identity::{AgentId, TargetKey},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
    snapshot::CanonicalHasher,
    tick::{Tick, TickDelta},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

mod wave2;

pub(crate) fn config() -> GridConfig {
    GridConfig {
        chunk_size: 16,
        chunks_x: 1,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 1.0,
        decay: 0.0,
        layer_params: [None; 16],
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 2,
    }
}

#[test]
fn logical_config_omits_page_pool_but_bounds_and_hashes_portals() {
    let mut cfg = config();
    cfg.tile_pool_pages = 0;
    assert!(cfg.validate().is_err());
    cfg.validate_logical().unwrap();
    let field = ChunkedGridField::new_owned(config()).unwrap();
    assert_eq!(cfg.logical_config_hash().unwrap(), field.config_hash());
    assert_eq!(
        field.source_id(),
        expected_source_id(b"spatial.source.grid.v1", &field.config_hash())
    );
    let mut bytes = [0; 46];
    assert_eq!(encode_grid_config(&cfg, &mut bytes).unwrap(), 46);
    assert_eq!(
        decode_grid_config(&bytes, FieldLayoutSkew(0), 2).unwrap(),
        config()
    );
    bytes[26..30].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_grid_config(&bytes, FieldLayoutSkew(0), 2).is_err());
    cfg.max_portals = u32::MAX as usize;
    cfg.chunks_x = 512; // More than u32::MAX directed pairs, still too many bytes.
    assert!(cfg.validate_logical().is_err());
    assert!(cfg.logical_config_hash().is_err());
    let a = ChunkedGridField::new_owned(config()).unwrap();
    let b = ChunkedGridField::new_owned(GridConfig {
        max_portals: 3,
        ..config()
    })
    .unwrap();
    assert_ne!(a.canonical_digest(), b.canonical_digest());
}

#[test]
fn wire_restore_reserves_only_the_shared_back_tiles_in_the_slice() {
    let cfg = GridConfig {
        chunks_x: 2,
        tile_pool_pages: 7,
        ..config()
    };
    let mut src = ChunkedGridField::new_owned(cfg).unwrap();
    src.fill_open_layer(0, UtilityValue::ONE).unwrap();
    src.step_slice(Tick(0), 1, SimdMode::Auto).unwrap();
    let mut bytes = vec![0; grid_checkpoint_len(&src).unwrap()];
    encode_grid_checkpoint(&src, &mut bytes).unwrap();
    let mut dst = ChunkedGridField::new_owned(cfg).unwrap();
    let mut old = dst.alloc_snapshot();
    dst.capture(&mut old).unwrap();
    let token = prepare_grid_wire_restore(&dst, &bytes).unwrap();
    publish_grid_wire_restore(&mut dst, token);
    assert_eq!(dst.cow_copy_count(), 3);
    assert_eq!(src.canonical_digest(), dst.canonical_digest());
    dst.recycle(&mut old).unwrap();
}

fn expected_source_id(domain: &[u8], hash: &[u8; 32]) -> FieldSourceId {
    let mut h = CanonicalHasher::new(domain);
    h.update(hash);
    FieldSourceId(u64::from_le_bytes(h.finalize()[..8].try_into().unwrap()))
}

fn value(x: f32) -> UtilityValue {
    UtilityValue::try_new(x).unwrap()
}

#[test]
fn both_grid_kernels_preserve_uniform_lanes_and_clamp_before_decay() {
    let _guard = DeterministicFpGuard::enter();
    let tiny = f32::from_bits(0x0080_0001);
    for masked in [false, true] {
        for (center, background, diffusion, decay, expected) in [
            (tiny, tiny, 1.0, 0.0, tiny),
            (tiny, tiny, 0.37, 0.0, tiny),
            (f32::MAX, f32::MAX, 1.0, 0.0, f32::MAX),
            (f32::MAX, 1.0, 1.0, 0.0, 1.0),
            (8.0, 4.0, 0.25, 0.5, 3.5),
            (
                f32::from_bits(0x73c0_0000),
                f32::MAX,
                1.0,
                0.5,
                f32::MAX * 0.5,
            ),
            (f32::from_bits(0x73c0_0000), f32::MAX, 1.0, 1.0, 0.0),
        ] {
            let mut reference = None;
            for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                let mut g = ChunkedGridField::new_owned(GridConfig {
                    diffusion,
                    decay,
                    ..config()
                })
                .unwrap();
                let cell = g.local_to_cell(0, 8, 8).unwrap();
                g.fill_open_layer(0, value(background)).unwrap();
                g.set_cell(0, cell, value(center)).unwrap();
                if masked {
                    g.set_wall(g.local_to_cell(0, 8, 0).unwrap(), true).unwrap();
                }
                g.step_slice(Tick(0), u32::MAX, mode).unwrap();
                g.commit(Tick(1)).unwrap();
                assert_eq!(
                    g.sample(0, cell).unwrap().value.to_bits(),
                    expected.to_bits()
                );
                if center == background {
                    for &key in g.candidates().1 {
                        let TargetKey::Cell(cell) = key else { panic!() };
                        let expected = if g.is_open(cell) { center } else { 0.0 };
                        assert_eq!(
                            g.sample(0, cell).unwrap().value.to_bits(),
                            expected.to_bits()
                        );
                    }
                }
                let digest = g.canonical_digest();
                assert_eq!(*reference.get_or_insert(digest), digest);
            }
        }
    }
}

#[test]
fn opposing_portal_fluxes_cancel_before_saturation() {
    let _guard = DeterministicFpGuard::enter();
    let mut g = ChunkedGridField::new_owned(config()).unwrap();
    let to = g.local_to_cell(0, 8, 8).unwrap();
    g.set_cell(0, to, value(4.0)).unwrap();
    for x in 0..2 {
        let from = g.local_to_cell(0, 0, x).unwrap();
        g.set_cell(0, from, value(8.0 * x as f32)).unwrap();
        g.add_portal(FloorPortal {
            from,
            to,
            weight: NormalizedScore::ONE,
        })
        .unwrap();
    }
    g.step_slice(Tick(0), u32::MAX, SimdMode::Auto).unwrap();
    g.commit(Tick(1)).unwrap();
    assert_eq!(g.sample(0, to).unwrap().value, UtilityValue::ZERO);
}

fn graph() -> TacticalGraphField<'static> {
    TacticalGraphField::new_owned(
        GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 1.0,
            decay: 0.5,
            layer_params: [None; 16],
        },
        &[TargetKey::Entity(1), TargetKey::Entity(2)],
        &[0, 1, 1],
        &[1],
        &[NormalizedScore::ONE],
    )
    .unwrap()
}

#[test]
fn graph_clamps_before_decay_and_rejects_inconsistent_wire_state() {
    let _guard = DeterministicFpGuard::enter();
    let mut g = graph();
    g.set_node_value(0, 0, value(f32::from_bits(0x73c0_0000)))
        .unwrap();
    g.set_node_value(0, 1, value(f32::MAX)).unwrap();
    g.step_slice(Tick(0), 16).unwrap();
    g.commit(Tick(1)).unwrap();
    assert_eq!(g.sample_node(0, 0).unwrap().value, value(f32::MAX * 0.5));
    let mut dst = g.alloc_snapshot();
    for case in 0..4 {
        let mut snap = g.alloc_snapshot();
        g.capture(&mut snap).unwrap();
        match case {
            0 => snap.slice_edge_cursor = 1,
            1 => snap.slice_w_sum = 1.0,
            2 => snap.slice_val_sum = 1.0,
            _ => snap.open_nodes[0] = 0,
        }
        let mut bytes = vec![0; graph_checkpoint_len(&snap).unwrap()];
        encode_graph_checkpoint(&snap, &mut bytes).unwrap();
        assert!(decode_graph_checkpoint_into(&bytes, &mut dst).is_err());
        assert!(!dst.is_valid());
    }
}

fn hub() -> TacticalGraphField<'static> {
    TacticalGraphField::new_owned(
        GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 1.0,
            decay: 0.0,
            layer_params: [None; 16],
        },
        &[0, 1, 2, 3].map(TargetKey::Entity),
        &[0, 3, 4, 4, 4],
        &[1, 2, 3, 0],
        &[NormalizedScore::ONE; 4],
    )
    .unwrap()
}

#[test]
fn graph_extremes_and_uniform_values_survive_mid_row_wire_restore() {
    let _guard = DeterministicFpGuard::enter();
    let tiny = f32::from_bits(0x0080_0001);
    for (center, neighbors, expected) in [
        (
            0.0,
            [f32::MAX, f32::MAX, 0.0],
            (2.0 * f64::from(f32::MAX) / 3.0) as f32,
        ),
        (f32::MAX, [1.0; 3], 1.0),
        (tiny, [tiny; 3], tiny),
        (f32::MAX, [f32::MAX; 3], f32::MAX),
    ] {
        let mut g = hub();
        g.set_node_value(0, 0, value(center)).unwrap();
        for (i, v) in neighbors.into_iter().enumerate() {
            g.set_node_value(0, i + 1, value(v)).unwrap();
        }
        assert_eq!(g.step_slice(Tick(0), 2), Ok(2));
        let mut snap = g.alloc_snapshot();
        g.capture(&mut snap).unwrap();
        assert_eq!(
            g.source_id(),
            expected_source_id(b"spatial.source.graph.v1", &snap.topology_hash)
        );
        assert_eq!(snap.slice_w_sum, 2.0);
        assert_eq!(snap.slice_val_sum, 2.0 * f64::from(neighbors[0]));
        assert_eq!(snap.slice_any_diff, center != neighbors[0]);
        let mut bytes = vec![0; graph_checkpoint_len(&snap).unwrap()];
        encode_graph_checkpoint(&snap, &mut bytes).unwrap();
        let mut resumed = hub();
        let mut decoded = resumed.alloc_snapshot();
        decode_graph_checkpoint_into(&bytes, &mut decoded).unwrap();
        resumed.restore(&decoded).unwrap();
        assert_eq!(resumed.canonical_digest(), g.canonical_digest());
        for field in [&mut g, &mut resumed] {
            field.step_slice(Tick(0), u32::MAX).unwrap();
            field.commit(Tick(1)).unwrap();
            assert_eq!(
                field.sample_node(0, 0).unwrap().value.to_bits(),
                expected.to_bits()
            );
        }
        assert_eq!(resumed.canonical_digest(), g.canonical_digest());
    }
}

#[test]
fn graph_reflects_blocked_neighbors_and_blends_before_decay() {
    let _guard = DeterministicFpGuard::enter();
    let half = NormalizedScore::try_new(0.5).unwrap();
    let mut g = TacticalGraphField::new_owned(
        GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.25,
            decay: 0.5,
            layer_params: [None; 16],
        },
        &[0, 1, 2].map(TargetKey::Entity),
        &[0, 2, 3, 3],
        &[1, 2, 0],
        &[half, NormalizedScore::ONE, NormalizedScore::ZERO],
    )
    .unwrap();
    g.set_node_value(0, 0, value(8.0)).unwrap();
    g.set_node_value(0, 1, value(2.0)).unwrap();
    g.set_node_blocked(2, true).unwrap();
    for _ in 0..4 {
        assert_eq!(g.step_slice(Tick(0), 1), Ok(1));
    }
    g.commit(Tick(1)).unwrap();
    // The reflected edge contributes 8, giving (2 * 0.5 + 8) / 1.5 = 6.
    assert_eq!(g.sample_node(0, 0).unwrap().value, value(3.75));
    assert_eq!(g.sample_node(0, 1).unwrap().value, UtilityValue::ONE);
    assert_eq!(g.sample_node(0, 2).unwrap().value, UtilityValue::ZERO);
}

// Recompute the test digest so a mismatch cannot mask missing cursor validation.
fn rehash_unstaged_graph(s: &mut GraphSnapshot<'_>) {
    assert!(!s.has_staged_commit);
    let mut h = CanonicalHasher::new(b"spatial.graph.v1");
    h.update(&s.topology_hash);
    for w in s.edge_weights.iter() {
        h.update(&w.to_bits().to_le_bytes());
    }
    h.update(&s.revision.0.to_le_bytes());
    h.update(&[u8::from(s.dirty), u8::from(s.slice_in_progress), 0]);
    if s.slice_in_progress {
        h.update(&(s.slice_cursor as u64).to_le_bytes());
        h.update(&(s.slice_edge_cursor as u64).to_le_bytes());
        h.update(&s.slice_w_sum.to_le_bytes());
        h.update(&s.slice_val_sum.to_le_bytes());
        h.update(&[u8::from(s.slice_any_diff)]);
    }
    h.update(&s.open_nodes);
    for v in s
        .front_values
        .iter()
        .chain(&s.back_values[..s.slice_cursor])
    {
        h.update(&v.to_le_bytes());
    }
    s.canonical_digest = Some(h.finalize());
}

#[test]
fn graph_rejects_accumulators_before_first_edge_and_nonzero_blocked_back_values() {
    let mut g = hub();
    let mut snap = g.alloc_snapshot();
    let mut dst = g.alloc_snapshot();
    g.step_slice(Tick(0), 3).unwrap(); // At the start of another open, nonempty row.
    for (w, val, different) in [(1.0, 0.0, false), (0.0, 1.0, false), (0.0, 0.0, true)] {
        g.capture(&mut snap).unwrap();
        assert_eq!((snap.slice_cursor, snap.slice_edge_cursor), (1, 0));
        snap.slice_w_sum = w;
        snap.slice_val_sum = val;
        snap.slice_any_diff = different;
        rehash_unstaged_graph(&mut snap);
        assert_eq!(g.restore(&snap), Err(SpatialError::InvalidField));
        let mut bytes = vec![0; graph_checkpoint_len(&snap).unwrap()];
        encode_graph_checkpoint(&snap, &mut bytes).unwrap();
        assert_eq!(
            decode_graph_checkpoint_into(&bytes, &mut dst),
            Err(SpatialError::InvalidField)
        );
    }
    g.set_node_blocked(0, true).unwrap();
    g.step_slice(Tick(0), 1).unwrap();
    g.capture(&mut snap).unwrap();
    snap.back_values[0] = 1.0;
    let mut bytes = vec![0; graph_checkpoint_len(&snap).unwrap()];
    encode_graph_checkpoint(&snap, &mut bytes).unwrap();
    assert_eq!(
        decode_graph_checkpoint_into(&bytes, &mut dst),
        Err(SpatialError::InvalidField)
    );
    assert!(!dst.is_valid());
}

#[test]
fn graph_rejects_noncanonical_f64_accumulators_mid_row() {
    let mut g = hub();
    g.step_slice(Tick(0), 1).unwrap();
    let mut snap = g.alloc_snapshot();
    g.capture(&mut snap).unwrap();
    let mut bytes = vec![0; graph_checkpoint_len(&snap).unwrap()];
    encode_graph_checkpoint(&snap, &mut bytes).unwrap();
    let mut dst = g.alloc_snapshot();
    const SUM_OFFSET: usize = 32 + 32 + 8 + 2 + 8 + 8;
    for offset in [SUM_OFFSET, SUM_OFFSET + 8] {
        for bad in [-0.0, -1.0, f64::INFINITY, f64::NAN] {
            let mut malformed = bytes.clone();
            malformed[offset..offset + 8].copy_from_slice(&bad.to_le_bytes());
            assert_eq!(
                decode_graph_checkpoint_into(&malformed, &mut dst),
                Err(SpatialError::InvalidField)
            );
        }
    }
}

#[test]
fn revision_overflow_leaves_front_and_staged_state_unchanged() {
    let _guard = DeterministicFpGuard::enter();
    let mut grid = ChunkedGridField::new_owned(GridConfig {
        tile_pool_pages: 4,
        ..config()
    })
    .unwrap();
    let from = grid.local_to_cell(0, 1, 1).unwrap();
    let to = grid.local_to_cell(0, 1, 2).unwrap();
    let portal = FloorPortal {
        from,
        to,
        weight: NormalizedScore::ONE,
    };
    grid.add_portal(portal).unwrap();
    let mut meta = grid.metadata();
    meta.revision = FieldRevision(u64::MAX - 1);
    grid.install_wire_metadata(meta, None, 1);
    grid.set_cell(0, from, UtilityValue::ONE).unwrap();
    grid.step_slice(Tick(0), u32::MAX, SimdMode::Auto).unwrap();
    let mut pinned = grid.alloc_snapshot();
    grid.capture(&mut pinned).unwrap();
    let before = grid.canonical_digest();
    let copies = grid.cow_copy_count();
    let overflow = SpatialError::RevisionOverflow;
    assert_eq!(grid.commit(Tick(0)), Ok(FieldRevision(u64::MAX)));
    assert_eq!(grid.commit(Tick(1)), Err(overflow));
    assert_eq!(grid.set_cell(0, from, UtilityValue::ZERO), Err(overflow));
    assert_eq!(
        grid.splat_stamp(0, from, 2, UtilityValue::ONE),
        Err(overflow)
    );
    assert_eq!(grid.fill_open_layer(0, UtilityValue::ZERO), Err(overflow));
    assert_eq!(grid.set_wall(from, true), Err(overflow));
    assert_eq!(
        grid.add_portal(FloorPortal {
            from: to,
            to: from,
            ..portal
        }),
        Err(overflow)
    );
    assert_eq!(grid.clear_portals(), Err(overflow));
    assert_eq!(grid.shift_origin(1, 0), Err(overflow));
    assert_eq!(grid.cow_copy_count(), copies);
    assert_eq!(grid.canonical_digest(), before);
    grid.recycle(&mut pinned).unwrap();

    let mut g = graph();
    let mut snap = g.alloc_snapshot();
    g.capture(&mut snap).unwrap();
    snap.revision = FieldRevision(u64::MAX - 1);
    rehash_unstaged_graph(&mut snap);
    g.restore(&snap).unwrap();
    g.set_node_value(0, 0, UtilityValue::ONE).unwrap();
    g.step_slice(Tick(0), u32::MAX).unwrap();
    let before = g.canonical_digest();
    assert_eq!(g.commit(Tick(0)), Ok(FieldRevision(u64::MAX)));
    assert_eq!(g.commit(Tick(1)), Err(overflow));
    assert_eq!(g.set_node_value(0, 0, UtilityValue::ZERO), Err(overflow));
    assert_eq!(g.set_node_blocked(0, true), Err(overflow));
    assert_eq!(g.canonical_digest(), before);
}

fn stamp(revision: u64) -> SourceStamp {
    SourceStamp {
        source_id: FieldSourceId(42),
        revision: FieldRevision(revision),
    }
}

struct Source;
impl CandidateSource for Source {
    fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
        (
            stamp(1),
            &[
                TargetKey::Entity(1),
                TargetKey::Entity(2),
                TargetKey::Entity(3),
                TargetKey::Entity(4),
            ],
        )
    }
}

fn submit(pool: &mut EqsPool<'_>, agent: u64) -> EqsQueryId {
    pool.submit(
        EqsRequest {
            query_tag: 0,
            generator: Default::default(),
            agent: AgentId(agent),
            top_k: 1,
            timeout: TickDelta(10),
            restart_policy: EqsRestartPolicy::FailOnChange,
        },
        stamp(1),
        Tick(0),
    )
    .unwrap()
}

fn roundtrip(pool: &mut EqsPool<'static>) {
    let mut snap = pool.alloc_snapshot();
    pool.capture(&mut snap).unwrap();
    let mut bytes = vec![0; eqs_checkpoint_len(&snap).unwrap()];
    encode_eqs_checkpoint(&snap, &mut bytes).unwrap();
    let mut dst = pool.alloc_snapshot();
    decode_eqs_checkpoint_into(&bytes, &mut dst).unwrap();
    let mut other = EqsPool::new_owned(dst.max_queries, dst.max_top_k).unwrap();
    other.restore(&dst).unwrap();
    assert_eq!(other.canonical_digest(), pool.canonical_digest());
    *pool = other;
}

#[test]
fn equal_revisions_do_not_splice_rankings_or_expire_other_sources() {
    let mut a = graph().with_source_id(FieldSourceId(11));
    let mut b = ChunkedGridField::new_owned(config())
        .unwrap()
        .with_source_id(FieldSourceId(22));
    let cell = b.local_to_cell(0, 0, 0).unwrap();
    for _ in 0..7 {
        a.set_node_value(0, 0, UtilityValue::ONE).unwrap();
        b.set_cell(0, cell, UtilityValue::ONE).unwrap();
    }
    assert_eq!(a.revision(), FieldRevision(7));
    assert_eq!(b.revision(), a.revision());
    let sa = a.source_stamp();
    let sb = b.source_stamp();
    let mut pool = EqsPool::new_owned(2, 2).unwrap();
    let request = EqsRequest {
        query_tag: 0,
        generator: Default::default(),
        agent: AgentId(1),
        top_k: 2,
        timeout: TickDelta(5),
        restart_policy: EqsRestartPolicy::FailOnChange,
    };
    let qa = pool.submit(request, sa, Tick(0)).unwrap();
    let qb = pool.submit(request, sb, Tick(0)).unwrap();
    let score = |_, _| Some(UtilityValue::ONE);
    assert_eq!(
        pool.step_queries(Tick(0), 1, &a, score, &mut []),
        Ok((1, 0))
    );
    let partial = pool.query_state(qa).unwrap();
    assert_eq!(partial.source_stamp(), sa);
    assert_eq!(partial.cursor, 1);
    assert_eq!(
        pool.step_queries(Tick(0), 4, &b, score, &mut []),
        Ok((4, 0))
    );
    assert_eq!(pool.query_state(qa), Some(partial));
    roundtrip(&mut pool);
    let other = pool.query_state(qb).unwrap();
    assert_eq!(other.source_stamp(), sb);
    assert_eq!(other.cursor, 4);
    assert_eq!(
        pool.step_queries(Tick(1), 8, &a, score, &mut []),
        Ok((1, 0))
    );
    assert!(pool.ready_results_for_stamp(qa, sa).is_none());
    assert!(
        pool.revalidate_best(qa, Tick(2), sb, |_| panic!())
            .is_none()
    );
    assert!(pool.revalidate_best(qa, Tick(2), sa, |_| true).is_some());
    pool.step_queries(Tick(2), 0, &a, score, &mut []).unwrap();
    roundtrip(&mut pool);
    let results = pool.ready_results_for_stamp(qa, sa).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].target, TargetKey::Entity(1));
    assert_eq!(results[1].target, TargetKey::Entity(2));
    assert!(pool.ready_results_for_stamp(qa, sb).is_none());
    a.set_node_blocked(0, true).unwrap();
    assert!(pool.ready_results_for_stamp(qa, a.source_stamp()).is_none());
    // The expired B query must neither consume wake capacity nor be marked stale by A.
    assert_eq!(
        pool.step_queries(Tick(5), 0, &a, score, &mut []),
        Ok((0, 0))
    );
    assert_eq!(pool.query_state(qa).unwrap().status, EqsStatus::Stale);
    assert_eq!(pool.query_state(qb), Some(other));
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }];
    assert_eq!(
        pool.step_queries(Tick(5), 0, &b, score, &mut wakes),
        Ok((0, 1))
    );
    assert_eq!(wakes[0].tag, qb.0 as u32);
}

#[test]
fn eqs_snapshot_digest_binds_source_identity() {
    let mut pool = EqsPool::new_owned(1, 1).unwrap();
    submit(&mut pool, 1);
    let mut snap = pool.alloc_snapshot();
    pool.capture(&mut snap).unwrap();
    snap.slots[0].source_id = FieldSourceId(100);
    assert_eq!(pool.restore(&snap), Err(SpatialError::InvalidField));
}

#[test]
fn single_candidate_budget_rotates_across_restore_and_agent_removal() {
    let mut pool = EqsPool::new_owned(3, 1).unwrap();
    let ids = [1, 2, 3].map(|a| submit(&mut pool, a));
    for tick in 0..6 {
        pool.step_queries(
            Tick(tick),
            1,
            &Source,
            |agent, _| {
                assert_eq!(agent.agent, AgentId(tick % 3 + 1));
                Some(UtilityValue::ONE)
            },
            &mut [],
        )
        .unwrap();
        roundtrip(&mut pool);
    }
    for id in ids {
        assert_eq!(pool.query_state(id).unwrap().cursor, 2);
    }
    assert_eq!(pool.cancel_agent_queries(AgentId(3)), 1);
    assert!(pool.query_state(ids[2]).is_none());
    submit(&mut pool, 1);
    assert_eq!(pool.cancel_agent_queries(AgentId(1)), 2);
    assert_eq!(pool.active_count(), 1);
    assert!(pool.query_state(ids[1]).is_some());
}

#[test]
fn expired_work_is_visibly_stale_even_before_a_successful_wake() {
    let mut pool = EqsPool::new_owned(1, 1).unwrap();
    let id = submit(&mut pool, 7);
    assert_eq!(
        pool.status_at_stamp(id, Tick(1), stamp(2)),
        Some(EqsStatus::Stale)
    );
    assert_eq!(pool.status_at(id, Tick(9)), Some(EqsStatus::InProgress));
    assert_eq!(pool.status_at(id, Tick(10)), Some(EqsStatus::Stale));
    let digest = pool.canonical_digest();
    assert_eq!(
        pool.step_queries(Tick(10), 0, &Source, |_, _| None, &mut []),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(pool.canonical_digest(), digest);
    assert_eq!(pool.query_state(id).unwrap().status, EqsStatus::InProgress);
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }];
    assert_eq!(
        pool.step_queries(Tick(10), 0, &Source, |_, _| None, &mut wakes),
        Ok((0, 1))
    );
    assert_eq!(wakes[0].agent, AgentId(7));
    assert_eq!(pool.query_state(id).unwrap().status, EqsStatus::Stale);
}

#[test]
fn failed_and_ready_scores_share_visibility_and_deadline_checks() {
    let mut pool = EqsPool::new_owned(2, 1).unwrap();
    let ids = [0, 1].map(|a| submit(&mut pool, a));
    pool.step_queries(
        Tick(9),
        8,
        &Source,
        |a, _| (a.agent.0 == 1).then_some(UtilityValue::ONE),
        &mut [],
    )
    .unwrap();
    roundtrip(&mut pool);
    for (idx, status) in [EqsStatus::Failed, EqsStatus::Ready]
        .into_iter()
        .enumerate()
    {
        assert_eq!(
            pool.status_at(ids[idx], Tick(9)),
            Some(EqsStatus::InProgress)
        );
        assert_eq!(pool.status_at(ids[idx], Tick(10)), Some(status));
        let mut snap = pool.alloc_snapshot();
        pool.capture(&mut snap).unwrap();
        snap.slots[idx].completed_at_tick = Tick(10);
        assert!(pool.prepare_restore(&snap).is_err());
        let mut bytes = vec![0; eqs_checkpoint_len(&snap).unwrap()];
        encode_eqs_checkpoint(&snap, &mut bytes).unwrap();
        assert!(decode_eqs_checkpoint_into(&bytes, &mut snap).is_err());
        assert!(!snap.is_valid());
    }
}

#[test]
#[should_panic(expected = "foreign graph token")]
fn graph_commit_tokens_cannot_cross_instances() {
    let token = graph().prepare_commit(Tick(0)).unwrap();
    graph().publish_commit(token);
}

#[test]
#[should_panic(expected = "foreign eqs token")]
fn eqs_restore_tokens_cannot_cross_instances() {
    let pool = EqsPool::new_owned(2, 1).unwrap();
    let mut snap = pool.alloc_snapshot();
    pool.capture(&mut snap).unwrap();
    let token = pool.prepare_restore(&snap).unwrap();
    EqsPool::new_owned(2, 1).unwrap().publish_restore(token);
}

#[test]
fn graph_restore_publishes_the_prepared_snapshot_at_the_same_revision() {
    let mut g = graph();
    let mut a = g.alloc_snapshot();
    let mut b = g.alloc_snapshot();
    g.capture(&mut a).unwrap();
    g.step_slice(Tick(0), 1).unwrap();
    g.capture(&mut b).unwrap();
    let token = g.prepare_restore(&a).unwrap();
    assert_eq!(a.revision, b.revision);
    assert_ne!(a.canonical_digest(), b.canonical_digest());
    g.publish_restore(token);
    assert_eq!(Some(g.canonical_digest()), a.canonical_digest());
}

#[test]
fn leftover_budget_is_shared_and_capacities_affect_replay() {
    let mut pool = EqsPool::new_owned(3, 1).unwrap();
    for (n, k) in [(4, 1), (3, 2)] {
        assert_ne!(
            pool.canonical_digest(),
            EqsPool::new_owned(n, k).unwrap().canonical_digest()
        );
    }
    let ids = [1, 2, 3].map(|a| submit(&mut pool, a));
    assert_eq!(
        pool.step_queries(Tick(0), 8, &Source, |_, _| None, &mut []),
        Ok((8, 0))
    );
    assert_eq!(
        ids.map(|id| pool.query_state(id).unwrap().cursor),
        [3, 3, 2]
    );
}

#[test]
fn revision_changes_are_stale_only_after_restart_allowance_is_spent() {
    let mut pool = EqsPool::new_owned(1, 1).unwrap();
    let id = pool
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(0),
                top_k: 1,
                timeout: TickDelta(10),
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 1 },
            },
            stamp(0),
            Tick(0),
        )
        .unwrap();
    assert_eq!(
        pool.status_at_stamp(id, Tick(1), stamp(1)),
        Some(EqsStatus::InProgress)
    );
    pool.step_queries(Tick(1), 0, &Source, |_, _| None, &mut [])
        .unwrap();
    assert_eq!(
        pool.status_at_stamp(id, Tick(2), stamp(2)),
        Some(EqsStatus::Stale)
    );
}

const DELTA_FLAGS: usize = 139;
const DELTA_FRONT: usize = DELTA_FLAGS + 1;
const TILE_BYTES: usize = 4 + 4 * 4 * 4;

fn delta_cfg() -> GridConfig {
    GridConfig {
        chunks_x: 8,
        chunks_y: 8,
        chunk_size: 4,
        tile_pool_pages: 256,
        ..config()
    }
}

fn delta_bytes(base: &GridSnapshot<'_>, src: &ChunkedGridField<'_>) -> alloc::vec::Vec<u8> {
    let mut bytes = vec![0; grid_delta_len(base, src).unwrap()];
    assert_eq!(encode_grid_delta(base, src, &mut bytes), Ok(bytes.len()));
    bytes
}

fn apply_delta(dst: &mut ChunkedGridField<'_>, bytes: &[u8], src: &ChunkedGridField<'_>) {
    let prepared = prepare_grid_delta_restore(dst, bytes).unwrap();
    publish_grid_delta_restore(dst, prepared);
    assert_eq!(dst.canonical_digest(), src.canonical_digest());
}

#[test]
fn grid_delta_two_tiles_cross_layout_and_exact_cow_reservation() {
    let _guard = DeterministicFpGuard::enter();
    let mut src = ChunkedGridField::new_owned(delta_cfg()).unwrap();
    let mut base = src.alloc_snapshot();
    assert_eq!(grid_delta_len(&base, &src), Err(SpatialError::InvalidField));
    src.capture_with_digest(&mut base).unwrap();
    for xy in [1, 25] {
        src.splat_stamp(0, src.local_to_cell(0, xy, xy).unwrap(), 0, value(8.0))
            .unwrap();
    }
    src.step_slice(Tick(0), u32::MAX, SimdMode::Auto).unwrap();
    src.commit(Tick(1)).unwrap();
    let bytes = delta_bytes(&base, &src);
    assert_eq!(bytes.len(), DELTA_FRONT + 8 + 2 * TILE_BYTES);
    assert_eq!(&bytes[DELTA_FRONT..DELTA_FRONT + 4], &2u32.to_le_bytes());
    assert!(bytes.len() < grid_checkpoint_len(&src).unwrap() / 4);
    let receiver = |spare: usize| {
        ChunkedGridField::new_owned(GridConfig {
            layout_skew: FieldLayoutSkew(13),
            tile_pool_pages: 128 + spare,
            ..delta_cfg()
        })
        .unwrap()
    };
    let mut dst = receiver(2);
    assert_eq!(grid_delta_len(&base, &dst), Err(SpatialError::InvalidField));
    let mut old = dst.alloc_snapshot();
    dst.capture(&mut old).unwrap();
    apply_delta(&mut dst, &bytes, &src);
    assert_eq!(dst.cow_copy_count(), 2);
    assert_eq!(delta_bytes(&old, &dst), bytes);
    assert!(matches!(
        prepare_grid_delta_restore(&dst, &bytes),
        Err(SpatialError::InvalidField)
    ));
    dst.recycle(&mut old).unwrap();
    src.recycle(&mut base).unwrap();
    for tick in 1..=3 {
        src.step_slice(Tick(tick), u32::MAX, SimdMode::Auto)
            .unwrap();
        dst.step_slice(Tick(tick), u32::MAX, SimdMode::Scalar4)
            .unwrap();
        assert_eq!(src.canonical_digest(), dst.canonical_digest());
        src.commit(Tick(tick + 1)).unwrap();
        dst.commit(Tick(tick + 1)).unwrap();
        assert_eq!(src.canonical_digest(), dst.canonical_digest());
    }

    let mut tight = receiver(1);
    tight.capture(&mut old).unwrap();
    let before = tight.canonical_digest();
    let epoch = tight.pool_epoch();
    assert!(matches!(
        prepare_grid_delta_restore(&tight, &bytes),
        Err(SpatialError::CapacityExceeded)
    ));
    assert_eq!(tight.canonical_digest(), before);
    assert_eq!(tight.pool_epoch(), epoch);
    assert_eq!(tight.cow_copy_count(), 0);
    tight.recycle(&mut old).unwrap();
    let token = prepare_grid_delta_restore(&tight, &bytes).unwrap();
    publish_grid_delta_restore(&mut tight, token);
    assert_eq!(&tight.canonical_digest(), &bytes[64..96]);
}

#[test]
fn grid_delta_partial_rows_multiple_layers_and_staged_commit() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunks_x: 3,
        chunks_y: 2,
        floors: 2,
        layers: 2,
        ..delta_cfg()
    };
    let mut src = ChunkedGridField::new_owned(cfg).unwrap();
    let mut dst = ChunkedGridField::new_owned(GridConfig {
        layout_skew: FieldLayoutSkew(13),
        ..cfg
    })
    .unwrap();
    let mut base = src.alloc_snapshot();
    for field in [&mut src, &mut dst] {
        field.fill_open_layer(0, value(2.0)).unwrap();
        field.fill_open_layer(1, value(4.0)).unwrap();
        field
            .set_cell(1, field.local_to_cell(1, 3, 6).unwrap(), value(8.0))
            .unwrap();
    }
    for budget in [17, 2, 192, 88, u32::MAX] {
        src.capture(&mut base).unwrap();
        src.step_slice(Tick(5), budget, SimdMode::Auto).unwrap();
        let bytes = delta_bytes(&base, &src);
        let back = DELTA_FRONT + 4;
        if budget == 17 {
            // One complete scanline + five cells, with three separately padded tiles.
            assert_eq!(&bytes[back..back + 4], &3u32.to_le_bytes());
            for (i, valid) in [8, 5, 4].into_iter().enumerate() {
                let mut bad = bytes.clone();
                let padding = back + 8 + TILE_BYTES * i + valid * 4;
                assert_eq!(bad[padding], 0);
                bad[padding] = 1;
                assert!(prepare_grid_delta_restore(&dst, &bad).is_err());
            }
        } else if budget == 2 {
            assert_eq!(bytes.len(), back + 4 + TILE_BYTES);
            assert_eq!(&bytes[back + 4..back + 8], &1u32.to_le_bytes());
        }
        apply_delta(&mut dst, &bytes, &src);
        if budget == 192 {
            // Resume independently from a restored partial slice across a layer boundary.
            src.step_slice(Tick(5), 5, SimdMode::Auto).unwrap();
            dst.step_slice(Tick(5), 5, SimdMode::Scalar4).unwrap();
            assert_eq!(src.canonical_digest(), dst.canonical_digest());
        }
    }
    assert!(dst.has_staged_commit());
    src.capture_with_digest(&mut base).unwrap();
    src.commit(Tick(6)).unwrap();
    apply_delta(&mut dst, &delta_bytes(&base, &src), &src);
    assert!(!dst.has_staged_commit());
}

#[test]
fn grid_delta_mask_portals_and_origin_rebase() {
    let mut src = ChunkedGridField::new_owned(delta_cfg()).unwrap();
    let mut dst = ChunkedGridField::new_owned(delta_cfg()).unwrap();
    let mut base = src.alloc_snapshot();
    let wall = src.local_to_cell(0, 2, 10).unwrap();
    for field in [&mut src, &mut dst] {
        field.set_cell(0, wall, UtilityValue::ONE).unwrap();
    }
    src.capture_with_digest(&mut base).unwrap();
    src.set_wall(wall, true).unwrap();
    // An inconsistent target with a matching digest must still fail the wall check
    // even though the tile itself is identical to the base and thus omitted.
    src.wire_tile_mut(2, false)[10] = 1.0;
    let bad = delta_bytes(&base, &src);
    assert_eq!(bad.len(), DELTA_FRONT + 1024 + 8);
    assert!(prepare_grid_delta_restore(&dst, &bad).is_err());
    src.wire_tile_mut(2, false)[10] = 0.0;
    let bytes = delta_bytes(&base, &src);
    assert_eq!(bytes[DELTA_FLAGS], 1);
    apply_delta(&mut dst, &bytes, &src);
    assert!(!dst.is_open(wall));
    src.capture(&mut base).unwrap();
    for x in [20, 12] {
        src.add_portal(FloorPortal {
            from: src.local_to_cell(0, 3, x).unwrap(),
            to: src.local_to_cell(0, 5, 8).unwrap(),
            weight: NormalizedScore::ONE,
        })
        .unwrap();
    }
    let bytes = delta_bytes(&base, &src);
    assert_eq!(bytes[DELTA_FLAGS], 2);
    let mut duplicate = bytes.clone();
    duplicate.copy_within(144..176, 176);
    assert!(prepare_grid_delta_restore(&dst, &duplicate).is_err());
    apply_delta(&mut dst, &bytes, &src);
    // An origin-only update cannot retain portals outside the restored grid, even
    // when the target digest covers exactly that inconsistent state.
    src.capture(&mut base).unwrap();
    let mut invalid = src.metadata();
    invalid.origin = (3, 0);
    src.install_wire_metadata(invalid, None, 2);
    let bad = delta_bytes(&base, &src);
    assert_eq!(bad[DELTA_FLAGS], 0);
    assert!(prepare_grid_delta_restore(&dst, &bad).is_err());
    src.restore(&base).unwrap();
    for (shift, flags) in [(1, 1), (2, 3)] {
        src.capture(&mut base).unwrap();
        src.shift_origin(shift, 0).unwrap();
        let bytes = delta_bytes(&base, &src);
        assert_eq!(bytes[DELTA_FLAGS], flags);
        apply_delta(&mut dst, &bytes, &src);
        assert_eq!(dst.candidates(), src.candidates());
    }
    assert!(dst.portals_slice().is_empty());
}

#[test]
fn grid_delta_rejects_malformed_header_tiles_and_trailing_bytes() {
    let mut src = ChunkedGridField::new_owned(delta_cfg()).unwrap();
    let dst = ChunkedGridField::new_owned(delta_cfg()).unwrap();
    let mut base = src.alloc_snapshot();
    src.capture(&mut base).unwrap();
    for x in [4, 8] {
        src.set_cell(0, src.local_to_cell(0, 0, x).unwrap(), UtilityValue::ONE)
            .unwrap();
    }
    let bytes = delta_bytes(&base, &src);
    let reject = |bad: &[u8]| assert!(prepare_grid_delta_restore(&dst, bad).is_err());
    let first = DELTA_FRONT + 4;
    for offset in [0, 32, 64, 96, 114, 123, 131, first + 4] {
        let mut bad = bytes.clone();
        bad[offset] ^= 1;
        reject(&bad);
    }
    for idx in [0u32, 1, 64, u32::MAX] {
        let mut bad = bytes.clone();
        bad[first + TILE_BYTES..first + TILE_BYTES + 4].copy_from_slice(&idx.to_le_bytes());
        reject(&bad);
    }
    for v in [-0.0, -1.0, f32::from_bits(1), f32::NAN, f32::INFINITY] {
        let mut bad = bytes.clone();
        bad[first + 4..first + 8].copy_from_slice(&v.to_le_bytes());
        reject(&bad);
    }
    let mut bad = bytes.clone();
    bad[DELTA_FLAGS] = 4;
    reject(&bad);
    reject(&bytes[..bytes.len() - 1]);
    let mut bad = bytes;
    bad.push(0);
    reject(&bad);
    assert_eq!(base.canonical_digest(), None);
    assert_eq!(dst.cow_copy_count(), 0);
}

#[test]
fn grid_delta_new_back_cells_must_be_explicit_even_when_zero() {
    let _guard = DeterministicFpGuard::enter();
    let mut src = ChunkedGridField::new_owned(delta_cfg()).unwrap();
    let mut dst = ChunkedGridField::new_owned(GridConfig {
        tile_pool_pages: 130,
        ..delta_cfg()
    })
    .unwrap();
    let mut base = src.alloc_snapshot();
    let mut old = dst.alloc_snapshot();
    src.capture(&mut base).unwrap();
    dst.capture(&mut old).unwrap();
    src.step_slice(Tick(0), 5, SimdMode::Auto).unwrap();
    let bytes = delta_bytes(&base, &src);
    let count = DELTA_FRONT + 4;
    assert_eq!(bytes.len(), count + 4 + 2 * TILE_BYTES);
    let mut missing = bytes[..count + 4 + TILE_BYTES].to_vec();
    missing[count..count + 4].copy_from_slice(&1u32.to_le_bytes());
    assert!(prepare_grid_delta_restore(&dst, &missing).is_err());
    for index in [0u32, 2, 64] {
        let mut bad = bytes.clone();
        let second = count + 4 + TILE_BYTES;
        bad[second..second + 4].copy_from_slice(&index.to_le_bytes());
        assert!(prepare_grid_delta_restore(&dst, &bad).is_err());
    }
    apply_delta(&mut dst, &bytes, &src);
    assert_eq!(dst.cow_copy_count(), 2);
    dst.restore(&old).unwrap();
    assert_eq!(dst.canonical_digest(), src.snapshot_digest(&base));
}

#[test]
#[should_panic(expected = "stale grid delta token")]
fn grid_delta_token_expires_on_metadata_change() {
    let mut field = ChunkedGridField::new_owned(delta_cfg()).unwrap();
    let mut base = field.alloc_snapshot();
    field.capture(&mut base).unwrap();
    let bytes = delta_bytes(&base, &field);
    let token = prepare_grid_delta_restore(&field, &bytes).unwrap();
    field.mark_dirty();
    publish_grid_delta_restore(&mut field, token);
}

fn portal_grid(spare: usize) -> ChunkedGridField<'static> {
    let mut field = ChunkedGridField::new_owned(GridConfig {
        chunk_size: 4,
        chunks_x: 2,
        floors: 2,
        layers: 2,
        max_portals: 3,
        tile_pool_pages: 16 + spare,
        ..config()
    })
    .unwrap();
    let to = field.local_to_cell(1, 1, 1).unwrap();
    let a = field.local_to_cell(0, 0, 5).unwrap();
    let b = field.local_to_cell(0, 0, 6).unwrap();
    for layer in 0..2 {
        field.set_cell(layer, to, value(4.0)).unwrap();
        field
            .set_cell(layer, b, value(8.0 + f32::from(layer)))
            .unwrap();
    }
    for (from, to) in [(to, a), (b, to), (a, to)] {
        field
            .add_portal(FloorPortal {
                from,
                to,
                weight: NormalizedScore::ONE,
            })
            .unwrap();
    }
    field
}

#[test]
fn grid_single_unit_portal_resume_snapshot_checkpoint_and_delta() {
    let _guard = DeterministicFpGuard::enter();
    let tick = Tick(9);
    let mut full = portal_grid(0);
    assert_eq!(full.step_slice(tick, u32::MAX, SimdMode::Auto), Ok(134));
    let mut sliced = portal_grid(16);
    let mut base = sliced.alloc_snapshot();
    sliced.capture(&mut base).unwrap();
    for _ in 0..128 {
        assert_eq!(sliced.step_slice(tick, 1, SimdMode::Auto), Ok(1));
        assert_eq!(sliced.portal_cursor(), 0);
        assert!(!sliced.has_staged_commit());
    }
    let before = sliced.canonical_digest();
    assert_eq!(sliced.step_slice(tick, 1, SimdMode::Auto), Ok(1));
    assert_eq!(sliced.portal_cursor(), 1);
    assert_eq!(sliced.metadata().portal_net, -1.0);
    let middle = sliced.canonical_digest();
    assert_ne!(before, middle);
    let mut snap = sliced.alloc_snapshot();
    sliced.capture_with_digest(&mut snap).unwrap();
    let delta = delta_bytes(&base, &sliced);
    let mut peer = portal_grid(8);
    let mut pinned = peer.alloc_snapshot();
    peer.capture(&mut pinned).unwrap();
    apply_delta(&mut peer, &delta, &sliced);
    assert_eq!(peer.free_pages(), 0);
    assert_eq!(peer.retained_snapshot_pages(), 8);
    peer.recycle(&mut pinned).unwrap();
    assert_eq!(peer.free_pages(), 8);
    let mut bytes = vec![0; grid_checkpoint_len(&sliced).unwrap()];
    encode_grid_checkpoint(&sliced, &mut bytes).unwrap();
    let mut wire = ChunkedGridField::new_owned(GridConfig {
        layout_skew: FieldLayoutSkew(13),
        ..sliced.config()
    })
    .unwrap();
    wire.capture(&mut pinned).unwrap();
    let token = prepare_grid_wire_restore(&wire, &bytes).unwrap();
    publish_grid_wire_restore(&mut wire, token);
    assert_eq!(wire.free_pages(), 0);
    assert_eq!(wire.retained_snapshot_pages(), 16);
    wire.recycle(&mut pinned).unwrap();
    assert_eq!(wire.free_pages(), 16);
    assert_eq!(wire.canonical_digest(), middle);

    sliced.step_slice(tick, 5, SimdMode::Auto).unwrap();
    assert_eq!(sliced.canonical_digest(), full.canonical_digest());
    sliced.restore(&snap).unwrap();
    assert_eq!(sliced.canonical_digest(), middle);
    sliced.recycle(&mut snap).unwrap();
    sliced.recycle(&mut base).unwrap();
    for cursor in 1..=5 {
        for field in [&mut sliced, &mut wire, &mut peer] {
            assert!(field.is_slice_in_progress());
            assert_eq!(field.portal_cursor(), cursor);
            assert_eq!(field.step_slice(tick, 1, SimdMode::Auto), Ok(1));
        }
        assert_eq!(wire.canonical_digest(), sliced.canonical_digest());
        assert_eq!(peer.canonical_digest(), sliced.canonical_digest());
    }
    let staged = full.canonical_digest();
    full.commit(Tick(10)).unwrap();
    let to = full.local_to_cell(1, 1, 1).unwrap();
    // Clamping the first negative transfer early would give 1.0 here.
    assert_eq!(full.sample(0, to).unwrap().value, UtilityValue::ZERO);
    for field in [&mut sliced, &mut wire, &mut peer] {
        assert!(field.has_staged_commit());
        assert_eq!(field.portal_cursor(), 0);
        assert_eq!(field.canonical_digest(), staged);
        field.commit(Tick(10)).unwrap();
        assert_eq!(field.canonical_digest(), full.canonical_digest());
    }
}

#[test]
fn portal_cow_preflight_only_counts_completed_destinations_in_budget() {
    let _guard = DeterministicFpGuard::enter();
    let mut field = portal_grid(1);
    let mut snap = field.alloc_snapshot();
    assert_eq!(field.step_slice(Tick(0), 129, SimdMode::Auto), Ok(129));
    field.capture_with_digest(&mut snap).unwrap();
    assert_eq!(
        field.step_slice(Tick(0), 2, SimdMode::Auto),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(Some(field.canonical_digest()), snap.canonical_digest());
    assert_eq!(field.portal_cursor(), 1);
    assert_eq!(field.free_pages(), 1);
    assert_eq!(field.step_slice(Tick(0), 1, SimdMode::Auto), Ok(1));
    assert_eq!(field.free_pages(), 0);
    assert_eq!(
        field.step_slice(Tick(0), 1, SimdMode::Auto),
        Err(SpatialError::CapacityExceeded)
    );
    field.recycle(&mut snap).unwrap();
    assert_eq!(field.step_slice(Tick(0), 4, SimdMode::Auto), Ok(4));
    assert!(field.has_staged_commit());
}

#[test]
fn grid_delta_rejects_redundant_front_and_partial_back_on_full_pool() {
    let mut field = ChunkedGridField::new_owned(GridConfig {
        chunk_size: 4,
        ..config()
    })
    .unwrap();
    field.fill_open_layer(0, UtilityValue::ONE).unwrap();
    field.step_slice(Tick(0), 3, SimdMode::Auto).unwrap();
    let mut snap = field.alloc_snapshot();
    field.capture_with_digest(&mut snap).unwrap();
    assert_eq!(field.free_pages(), 0);
    let clean = delta_bytes(&snap, &field);
    assert_eq!(clean.len(), DELTA_FRONT + 8);
    prepare_grid_delta_restore(&field, &clean).unwrap();
    for (offset, len) in [(DELTA_FRONT, 16), (DELTA_FRONT + 4, 3)] {
        let mut bad = clean.clone();
        bad[offset..offset + 4].copy_from_slice(&1_u32.to_le_bytes());
        let mut tile = [0; TILE_BYTES];
        tile[4..4 + 4 * len]
            .as_chunks_mut::<4>()
            .0
            .fill(1.0_f32.to_le_bytes());
        bad.splice(offset + 4..offset + 4, tile);
        assert!(matches!(
            prepare_grid_delta_restore(&field, &bad),
            Err(SpatialError::InvalidField)
        ));
        assert_eq!(Some(field.canonical_digest()), snap.canonical_digest());
    }
    field.recycle(&mut snap).unwrap();
}

#[test]
fn eqs_maximum_top_k_checks_full_keys_and_the_last_index() {
    let mut items: alloc::vec::Vec<_> = (0..u16::MAX)
        .map(|i| EqsResult {
            target: TargetKey::Entity(u64::from(i)),
            score: value(f32::from(u16::MAX - i)),
        })
        .collect();
    // These have the same hash as Entity(0), but are different targets.
    items[1].target = TargetKey::None;
    items[2].target = TargetKey::Cell(krisix::identity::CellKey {
        chunk_x: 0,
        chunk_y: 0,
        floor: 0,
        local_x: 0,
        local_y: 0,
    });
    crate::eqs::validate_finalists(EqsGenerator::FullSource, &items).unwrap();
    items.last_mut().unwrap().target = TargetKey::Entity(0);
    assert_eq!(
        crate::eqs::validate_finalists(EqsGenerator::FullSource, &items),
        Err(SpatialError::InvalidField)
    );
}

#[test]
fn grid_cow_reserves_exact_wrapped_rows_and_portal_overlap() {
    let _guard = DeterministicFpGuard::enter();
    let mut field = ChunkedGridField::new_owned(GridConfig {
        chunk_size: 2,
        chunks_x: 5,
        max_portals: 3,
        tile_pool_pages: 12,
        ..config()
    })
    .unwrap();
    // The wrapped slice touches tiles 4 and 0. The final slice writes tile 4
    // via both the stencil and a portal, plus two destinations in tile 0.
    for x in [0, 1, 8] {
        field
            .add_portal(FloorPortal {
                from: field.local_to_cell(0, 0, 9).unwrap(),
                to: field.local_to_cell(0, 1, x).unwrap(),
                weight: NormalizedScore::ONE,
            })
            .unwrap();
    }
    let mut snap = field.alloc_snapshot();
    assert_eq!(field.step_slice(Tick(0), 9, SimdMode::Auto), Ok(9));
    field.capture(&mut snap).unwrap();
    assert_eq!(field.step_slice(Tick(0), 2, SimdMode::Auto), Ok(2));
    assert_eq!(field.retained_snapshot_pages(), 2);
    field.recycle(&mut snap).unwrap();
    assert_eq!(field.step_slice(Tick(0), 8, SimdMode::Auto), Ok(8));
    field.capture(&mut snap).unwrap();
    assert_eq!(field.step_slice(Tick(0), 4, SimdMode::Auto), Ok(4));
    assert!(field.has_staged_commit());
    assert_eq!(field.retained_snapshot_pages(), 2);
    field.restore(&snap).unwrap();
    assert_eq!(field.free_pages(), 2);
    field.recycle(&mut snap).unwrap();
}

#[test]
fn grid_rejects_impossible_portal_progress_even_with_matching_digests() {
    let mut field = portal_grid(8);
    let mut base = field.alloc_snapshot();
    field.capture(&mut base).unwrap();
    field.step_slice(Tick(1), 129, SimdMode::Auto).unwrap();
    let mut meta = field.metadata();
    let receiver = portal_grid(0);
    for (cursor, net) in [
        (6, 0.0),
        (0, 1.0),
        (2, 1.0),
        (1, -0.0),
        (1, f64::NAN),
        (1, f64::INFINITY),
    ] {
        meta.portal_cursor = cursor;
        meta.portal_net = net;
        field.install_wire_metadata(meta, None, 3);
        let mut bytes = vec![0; grid_checkpoint_len(&field).unwrap()];
        encode_grid_checkpoint(&field, &mut bytes).unwrap();
        assert!(matches!(
            prepare_grid_wire_restore(&receiver, &bytes),
            Err(SpatialError::InvalidField)
        ));
        let delta = delta_bytes(&base, &field);
        assert!(matches!(
            prepare_grid_delta_restore(&receiver, &delta),
            Err(SpatialError::InvalidField)
        ));
    }
    field.recycle(&mut base).unwrap();
}

#[test]
fn eqs_multi_source_and_odd_budget_fairness_avoid_starvation() {
    struct TaggedSource {
        id: u64,
        targets: [TargetKey; 12],
    }
    impl CandidateSource for TaggedSource {
        fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
            (
                SourceStamp {
                    source_id: FieldSourceId(self.id),
                    revision: FieldRevision(1),
                },
                &self.targets,
            )
        }
    }
    use krisix::identity::SlotId;
    let targets = core::array::from_fn(|i| TargetKey::Slot(SlotId(i as u32 + 1)));
    let src_a = TaggedSource { id: 10, targets };
    let src_b = TaggedSource { id: 20, targets };

    // Either budget can limit the first source to one score per tick.
    let req = |agent| EqsRequest {
        query_tag: 0,
        generator: Default::default(),
        agent: AgentId(agent),
        top_k: 2,
        restart_policy: EqsRestartPolicy::FailOnChange,
        timeout: TickDelta(20),
    };
    for (candidate_budget, probe_budget) in [(1, 1), (2, 1)] {
        let mut pool = EqsPool::new_owned(4, 2).unwrap();
        let q1 = pool.submit(req(1), src_a.candidates().0, Tick(0)).unwrap();
        let q2 = pool.submit(req(2), src_a.candidates().0, Tick(0)).unwrap();
        let q3 = pool.submit(req(3), src_b.candidates().0, Tick(0)).unwrap();
        for t in 0..6 {
            pool.step_queries_budgeted(
                Tick(t),
                candidate_budget,
                probe_budget,
                &src_a,
                |_, _| EqsCandidateVerdict::Score(UtilityValue::ONE),
                &mut [],
            )
            .unwrap();
            pool.step_queries(Tick(t), 1, &src_b, |_, _| Some(UtilityValue::ONE), &mut [])
                .unwrap();
        }
        assert_eq!(pool.query_state(q1).unwrap().cursor, 3);
        assert_eq!(pool.query_state(q2).unwrap().cursor, 3);
        assert_eq!(pool.query_state(q3).unwrap().cursor, 6);
    }

    // Case 2: Odd budget=3 across 2 long-running queries stays 1:1 balanced across ticks.
    let mut odd_pool = EqsPool::new_owned(2, 2).unwrap();
    let qa = odd_pool
        .submit(req(10), src_a.candidates().0, Tick(0))
        .unwrap();
    let qb = odd_pool
        .submit(req(11), src_a.candidates().0, Tick(0))
        .unwrap();
    for t in 0..4 {
        odd_pool
            .step_queries(Tick(t), 3, &src_a, |_, _| Some(UtilityValue::ONE), &mut [])
            .unwrap();
    }
    assert_eq!(odd_pool.query_state(qa).unwrap().cursor, 6);
    assert_eq!(odd_pool.query_state(qb).unwrap().cursor, 6);
}

#[test]
fn eqs_and_graph_restore_reject_inconsistent_counts_and_partial_accumulators() {
    use krisix::identity::SlotId;
    // 1. EQS rejects `top_k_len > cursor`.
    let mut pool = EqsPool::new_owned(2, 2).unwrap();
    let _ = submit(&mut pool, 1);
    let mut esnap = pool.alloc_snapshot();
    pool.capture(&mut esnap).unwrap();
    esnap.slots[0].cursor = 0;
    esnap.slots[0].top_k_len = 1;
    esnap.results[0] = EqsResult {
        target: TargetKey::Slot(SlotId(1)),
        score: UtilityValue::ONE,
    };
    assert_eq!(
        pool.prepare_restore(&esnap).unwrap_err(),
        SpatialError::InvalidField
    );

    // 2. Graph rejects oversized snapshot buffer AND tampered partial CSR accumulators.
    let cfg = GraphConfig {
        layers: 1,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.1,
        layer_params: [None; 16],
    };
    let nodes = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
    ];
    let row_offsets = [0u32, 2, 3, 4];
    let col_indices = [1u32, 2, 0, 0];
    let weights = [NormalizedScore::ONE; 4];
    let mut graph =
        TacticalGraphField::new_owned(cfg, &nodes, &row_offsets, &col_indices, &weights).unwrap();
    graph
        .set_node_value(0, 1, UtilityValue::try_new(4.0).unwrap())
        .unwrap();
    assert_eq!(graph.step_slice(Tick(0), 1).unwrap(), 1);
    let mut gsnap = graph.alloc_snapshot();
    graph.capture(&mut gsnap).unwrap();
    // Tamper partial accumulator (`slice_w_sum = 0.0` while `slice_val_sum = 4.0`).
    gsnap.slice_w_sum = 0.0;
    assert_eq!(
        graph.prepare_restore(&gsnap).unwrap_err(),
        SpatialError::InvalidField
    );

    // Oversized snapshot slot must be rejected even with matching topology hash.
    let big_nodes = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
    ];
    let big_ro = [0u32, 1, 2, 3, 4];
    let big_ci = [1u32, 0, 3, 2];
    let big_graph =
        TacticalGraphField::new_owned(cfg, &big_nodes, &big_ro, &big_ci, &weights).unwrap();
    let mut big_snap = big_graph.alloc_snapshot();
    big_graph.capture(&mut big_snap).unwrap();
    big_snap.topology_hash = gsnap.topology_hash;
    assert_eq!(
        graph.prepare_restore(&big_snap).unwrap_err(),
        SpatialError::InvalidField
    );
}

#[test]
fn grid_gradient_and_batch_follow_logical_neighbors() {
    let _guard = DeterministicFpGuard::enter();
    let mut g = ChunkedGridField::new_owned(GridConfig {
        chunk_size: 2,
        chunks_x: 2,
        chunks_y: 2,
        tile_pool_pages: 8,
        ..config()
    })
    .unwrap();
    let center = g.local_to_cell(0, 1, 1).unwrap();
    let east = g.local_to_cell(0, 1, 2).unwrap();
    let west = g.local_to_cell(0, 1, 0).unwrap();
    let north = g.local_to_cell(0, 0, 1).unwrap();
    let south = g.local_to_cell(0, 2, 1).unwrap();
    let outside = krisix::identity::CellKey { floor: 2, ..center };
    g.set_cell(0, center, value(2.0)).unwrap();
    g.set_cell(0, west, value(5.0)).unwrap();
    g.set_cell(0, east, value(1.0)).unwrap();
    g.set_cell(0, south, value(1e-30)).unwrap();
    g.add_portal(FloorPortal {
        from: center,
        to: west,
        weight: NormalizedScore::ONE,
    })
    .unwrap();
    assert_eq!(g.sample_gradient(0, center), Some((-4.0, 1e-30)));
    assert_eq!(g.sample_gradient(0, west), Some((-3.0, 0.0)));
    g.set_wall(east, true).unwrap();
    g.set_cell(0, north, value(2e-30)).unwrap();
    assert_eq!(g.sample_gradient(0, center), Some((-3.0, -1e-30)));
    g.set_cell(0, north, value(f32::from_bits(0x0080_0001)))
        .unwrap();
    g.set_cell(0, south, value(f32::MIN_POSITIVE)).unwrap();
    assert_eq!(g.sample_gradient(0, center).unwrap().1.to_bits(), 0);
    assert_eq!(g.sample_gradient(0, east), None);
    assert_eq!(g.sample_gradient(1, center), None);
    assert_eq!(g.sample_gradient(0, outside), None);
    let cells = [center, outside, east, west, center];
    let mut out = [Some(FieldSample {
        revision: FieldRevision(999),
        value: UtilityValue::ONE,
    }); 6];
    let before = out;
    assert_eq!(
        g.sample_batch(0, &cells, &mut out[..4]),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(out, before);
    for layer in [0, 1] {
        g.sample_batch(layer, &cells, &mut out).unwrap();
        assert_eq!(out[..5], cells.map(|c| g.sample(layer, c)));
        assert_eq!(out[5], before[5]);
    }
}

#[test]
fn stamp_batch_preflights_union_and_preserves_sequential_values() {
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
        chunk_size: 3,
        chunks_x: 2,
        tile_pool_pages: 5,
        ..config()
    };
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let a = g.local_to_cell(0, 1, 1).unwrap();
    let b = g.local_to_cell(0, 1, 3).unwrap();
    let wall = g.local_to_cell(0, 1, 2).unwrap();
    g.set_wall(wall, true).unwrap();
    let bad = krisix::identity::CellKey { floor: 1, ..b };
    let mut snap = g.alloc_snapshot();
    g.capture(&mut snap).unwrap();
    let original = g.canonical_digest();
    let rev = g.revision();
    g.splat_stamps_batch(0, &[]).unwrap();
    g.splat_stamps_batch(
        0,
        &[
            (wall, 0, UtilityValue::ONE),
            (b, u16::MAX, UtilityValue::ZERO),
        ],
    )
    .unwrap();
    assert_eq!(
        g.splat_stamps_batch(1, &[]),
        Err(SpatialError::InvalidField)
    );
    let first = (a, 1, value(3.0));
    assert_eq!(
        g.splat_stamps_batch(0, &[first, (bad, 0, UtilityValue::ZERO)]),
        Err(SpatialError::InvalidField)
    );
    assert_eq!(
        g.splat_stamps_batch(0, &[first, first, (b, 0, UtilityValue::ONE)]),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(g.canonical_digest(), original);
    assert_eq!(g.free_pages(), 1);
    assert_eq!(g.cow_copy_count(), 0);
    let stamps = [
        first,
        first,
        (a, 0, UtilityValue::MAX),
        (a, 0, UtilityValue::MAX),
        (b, 1, UtilityValue::ZERO),
    ];
    g.splat_stamps_batch(0, &stamps).unwrap();
    assert_eq!(g.revision().0, rev.0 + 1);
    assert_eq!(g.cow_copy_count(), 1);
    assert_eq!(g.sample(0, a).unwrap().value, UtilityValue::MAX);
    assert_eq!(
        g.sample(0, g.local_to_cell(0, 1, 0).unwrap())
            .unwrap()
            .value,
        value(3.0)
    );
    let mut reference = ChunkedGridField::new_owned(cfg).unwrap();
    reference.set_wall(wall, true).unwrap();
    for (c, r, s) in stamps {
        reference.splat_stamp(0, c, r, s).unwrap();
    }
    g.recycle(&mut snap).unwrap();
    let more = [
        (a, u16::MAX, value(0.9)),
        (b, 3, value(1e-30)),
        (wall, 2, value(0.7)),
    ];
    g.splat_stamps_batch(0, &more).unwrap();
    for (c, r, s) in more {
        reference.splat_stamp(0, c, r, s).unwrap();
    }
    for y in 0..cfg.height() {
        for x in 0..cfg.width() {
            let c = g.local_to_cell(0, y, x).unwrap();
            assert_eq!(
                g.sample(0, c).unwrap().value,
                reference.sample(0, c).unwrap().value
            );
        }
    }
}

mod flow_tests {
    use super::*;
    use alloc::vec::Vec;
    use core::num::NonZeroU16;
    use krisix::identity::CellKey;

    fn cfg(skew: u32) -> FlowConfig {
        FlowConfig {
            chunk_size: 3,
            chunks_x: 2,
            chunks_y: 2,
            floors: 2,
            origin_chunk_x: -3,
            origin_chunk_y: 4,
            max_goals: 4,
            max_portals: 40,
            layout_skew: FieldLayoutSkew(skew),
            tile_pool_pages: 32,
        }
    }

    fn key(x: u16, y: u16, f: u16) -> CellKey {
        CellKey {
            chunk_x: -3 + i32::from(x / 3),
            chunk_y: 4 + i32::from(y / 3),
            local_x: x % 3,
            local_y: y % 3,
            floor: f,
        }
    }

    fn link(from: CellKey, to: CellKey, cost: u16) -> FlowPortal {
        FlowPortal {
            from,
            to,
            cost: NonZeroU16::new(cost).unwrap(),
        }
    }

    fn finish(g: &mut FlowField<'_>, budget: u32) -> (u32, u32) {
        let mut totals = (0, 0);
        for _ in 0..200 {
            let r = g.step_slice(Tick(8), budget).unwrap();
            assert!(r.work_consumed <= budget);
            assert_eq!(r.work_consumed, r.settled_cells + r.portal_visits);
            totals.0 += r.settled_cells;
            totals.1 += r.portal_visits;
            if r.status == FlowStatus::StagedForNextTick {
                return totals;
            }
            assert_eq!(r.status, FlowStatus::Searching);
            assert!(r.work_consumed > 0);
        }
        panic!("search did not terminate");
    }

    fn publish(g: &mut FlowField<'_>) {
        let token = g.prepare_commit(Tick(9)).unwrap();
        assert!(g.publish_commit(token));
    }

    fn bytes(g: &FlowField<'_>) -> Vec<u8> {
        let mut out = vec![0; flow_checkpoint_len(g).unwrap()];
        assert_eq!(encode_flow_checkpoint(g, &mut out).unwrap(), out.len());
        out
    }

    fn scene(skew: u32) -> FlowField<'static> {
        let mut g = FlowField::new_owned(cfg(skew)).unwrap();
        let goal = key(5, 5, 1);
        g.set_goal(goal).unwrap();
        g.set_traversal_cost(key(2, 2, 0), 0).unwrap();
        g.set_traversal_cost(key(2, 3, 1), 255).unwrap();
        for i in (0..30).rev() {
            g.add_portal(link(key(i % 6, i / 6, 0), goal, 3 + i * 7))
                .unwrap();
        }
        g
    }

    fn samples(g: &FlowField<'_>) -> Vec<Option<FlowSample>> {
        let cells: Vec<_> = (0..72).map(|i| key(i % 6, i / 6 % 6, i / 36)).collect();
        let mut out = vec![None; cells.len()];
        g.sample_flow_batch(&cells, &mut out).unwrap();
        for (&c, &s) in cells.iter().zip(&out) {
            assert_eq!(g.sample_flow(c), s);
        }
        out
    }

    #[test]
    fn exact_navigation_corner_rules_destination_weight_and_later_visibility() {
        let mut g = FlowField::new_owned(cfg(0)).unwrap();
        let origin = key(0, 0, 0);
        let exit = key(1, 1, 0);
        let goal = key(5, 5, 1);
        let initial = g.sample_flow(origin).unwrap();
        assert_eq!(initial.cost, FLOW_UNREACHABLE);
        g.set_goal(goal).unwrap();
        g.set_traversal_cost(goal, 255).unwrap();
        g.add_portal(link(exit, goal, 7)).unwrap();
        g.set_traversal_cost(exit, 3).unwrap();
        g.set_traversal_cost(key(1, 0, 0), 0).unwrap();
        assert_eq!(g.step_slice(Tick(8), 0).unwrap().status, FlowStatus::Dirty);
        finish(&mut g, 1);
        assert_eq!(g.step_slice(Tick(9), 99).unwrap().work_consumed, 0);
        let early = g.prepare_commit(Tick(8)).unwrap();
        assert!(!g.publish_commit(early));
        assert_eq!(g.sample_flow(origin), Some(initial));
        publish(&mut g);
        assert_eq!(g.step_slice(Tick(9), 99).unwrap().work_consumed, 0);
        let s = g.sample_flow(origin).unwrap();
        assert_eq!((s.cost, s.next), (47, FlowNext::Step(FlowDir::S)));
        assert_eq!(s.topology_revision, g.topology_revision());
        assert_eq!(s.field_revision, FieldRevision(1));
        assert_eq!(g.sample_flow(exit).unwrap().next, FlowNext::Portal(goal));
        assert_eq!(g.sample_flow(goal).unwrap().next, FlowNext::Goal);
        // A cardinal detour enters the expensive destination more cheaply.
        let detour = g.sample_flow(key(4, 4, 1)).unwrap();
        assert_eq!(
            (detour.cost, detour.next),
            (10 + 10 * 255, FlowNext::Step(FlowDir::E))
        );
        g.set_traversal_cost(key(0, 1, 0), 0).unwrap();
        assert_eq!(g.sample_flow(origin), Some(s));
        finish(&mut g, 3);
        publish(&mut g);
        assert_eq!(g.sample_flow(origin).unwrap().next, FlowNext::Unreachable);
        g.set_traversal_cost(key(1, 0, 0), 1).unwrap();
        g.set_traversal_cost(key(0, 1, 0), 1).unwrap();
        g.set_traversal_cost(exit, 1).unwrap();
        finish(&mut g, 7);
        publish(&mut g);
        let s = g.sample_flow(origin).unwrap();
        assert_eq!((s.cost, s.next), (21, FlowNext::Step(FlowDir::SE)));
        let mut short = [Some(s)];
        assert_eq!(
            g.sample_flow_batch(&[goal, exit], &mut short),
            Err(SpatialError::CapacityExceeded)
        );
        assert_eq!(short, [Some(s)]);
    }

    #[test]
    fn ties_prefer_successor_index_before_edge_kind() {
        let mut g = FlowField::new_owned(cfg(0)).unwrap();
        let left = key(1, 2, 0);
        let right = key(3, 2, 0);
        let center = key(2, 2, 0);
        g.set_goal(right).unwrap();
        g.set_goal(left).unwrap();
        g.add_portal(link(center, left, 10)).unwrap();
        finish(&mut g, 1);
        publish(&mut g);
        assert_eq!(
            g.sample_flow(center).unwrap().next,
            FlowNext::Step(FlowDir::W)
        );
        g.set_traversal_cost(left, 2).unwrap();
        finish(&mut g, 1);
        publish(&mut g);
        assert_eq!(g.sample_flow(center).unwrap().next, FlowNext::Portal(left));
        // A later, more expensive settled successor can win a total-cost tie.
        g.clear_goals().unwrap();
        g.clear_portals().unwrap();
        let goal = key(5, 5, 1);
        g.set_goal(goal).unwrap();
        for (v, w) in [(right, 1), (left, 4)] {
            g.add_portal(link(v, goal, w)).unwrap();
            g.add_portal(link(center, v, 6 - w)).unwrap();
        }
        finish(&mut g, 3);
        publish(&mut g);
        assert_eq!(g.sample_flow(center).unwrap().next, FlowNext::Portal(left));
    }

    #[test]
    fn slice_and_layout_identity_with_blocked_portal_sources() {
        let mut reference = scene(0);
        assert_eq!(finish(&mut reference, u32::MAX), (71, 30));
        let staged = bytes(&reference);
        publish(&mut reference);
        for budget in [1, 3, 7, 17, u32::MAX] {
            let mut g = scene(64);
            assert_eq!(finish(&mut g, budget), (71, 30));
            assert_eq!(bytes(&g), staged);
            publish(&mut g);
            assert_eq!(g.canonical_digest(), reference.canonical_digest());
            assert_eq!(bytes(&g), bytes(&reference));
            assert_eq!(samples(&g), samples(&reference));
        }
    }

    #[test]
    fn rollback_after_wall_breach_restores_active_portals_and_heap() {
        for budget in [1, 12, 31, 57, 100] {
            let mut g = scene(0);
            let mut slot = g.alloc_snapshot();
            let mut reference = scene(64);
            let r = g.step_slice(Tick(7), budget).unwrap();
            assert_eq!(r.status, FlowStatus::Searching);
            assert_eq!(r, reference.step_slice(Tick(7), budget).unwrap());
            g.capture_with_digest(&mut slot).unwrap();
            assert_eq!(slot.canonical_digest(), Some(reference.canonical_digest()));
            g.set_traversal_cost(key(2, 2, 0), 1).unwrap();
            finish(&mut g, 17);
            publish(&mut g);
            assert!(reference.prepare_restore(&slot).is_err());
            assert!(reference.recycle(&mut slot).is_err());
            let restore = g.prepare_restore(&slot).unwrap();
            g.publish_restore(restore);
            assert_eq!(g.traversal_cost(key(2, 2, 0)), Some(0));
            assert_eq!(bytes(&g), bytes(&reference));
            assert_eq!(finish(&mut g, 3), finish(&mut reference, 7));
            publish(&mut g);
            publish(&mut reference);
            assert_eq!(g.canonical_digest(), reference.canonical_digest());
            g.recycle(&mut slot).unwrap();
            assert_eq!(g.free_pages(), 16);
            assert!(!slot.is_valid());
        }
    }

    #[test]
    fn wire_roundtrip_at_every_frontier_and_publication_state() {
        assert_eq!(FLOW_CHECKPOINT_KIND.0, 8);
        assert_eq!(SPATIAL_SCHEMA_VERSION, 1);
        let mut src = scene(0);
        let mut dst = FlowField::new_owned(FlowConfig {
            tile_pool_pages: 16,
            ..cfg(64)
        })
        .unwrap();
        for _ in 0..=101 {
            let payload = bytes(&src);
            let token = prepare_flow_wire_restore(&dst, &payload).unwrap();
            publish_flow_wire_restore(&mut dst, token);
            assert_eq!(bytes(&dst), payload);
            assert_eq!(src.step_slice(Tick(8), 1), dst.step_slice(Tick(8), 1));
            assert_eq!(src.canonical_digest(), dst.canonical_digest());
        }
        publish(&mut src);
        for edited in [false, true] {
            if edited {
                src.clear_portals().unwrap();
                src.set_traversal_cost(key(5, 5, 1), 0).unwrap();
            }
            let payload = bytes(&src);
            let token = prepare_flow_wire_restore(&dst, &payload).unwrap();
            publish_flow_wire_restore(&mut dst, token);
            assert_eq!(bytes(&dst), payload);
            assert_eq!(samples(&dst), samples(&src));
        }
    }

    #[test]
    fn corrupt_and_truncated_payloads_fail_without_mutating_retained_history() {
        let mut src = scene(0);
        src.step_slice(Tick(7), 6).unwrap();
        let mut payload = bytes(&src);
        let mut dst = scene(64);
        let mut slot = dst.alloc_snapshot();
        dst.capture(&mut slot).unwrap();
        let before = bytes(&dst);
        for i in 0..payload.len() {
            assert!(prepare_flow_wire_restore(&dst, &payload[..i]).is_err());
        }
        for i in [0, 32, 64, 88, 97, 103, 109, 120, payload.len() - 1] {
            payload[i] ^= 1;
            assert!(prepare_flow_wire_restore(&dst, &payload).is_err());
            payload[i] ^= 1;
        }
        payload.push(0);
        assert!(prepare_flow_wire_restore(&dst, &payload).is_err());
        payload.pop();
        assert_eq!(bytes(&dst), before);
        assert_eq!(dst.free_pages(), 16);
        let token = prepare_flow_wire_restore(&dst, &payload).unwrap();
        publish_flow_wire_restore(&mut dst, token);
        assert_eq!(dst.free_pages(), 0);
        let restore = dst.prepare_restore(&slot).unwrap();
        dst.publish_restore(restore);
        assert_eq!(bytes(&dst), before);
        dst.recycle(&mut slot).unwrap();
    }

    #[test]
    fn limits_noops_and_empty_goal_passes() {
        for bad in [
            FlowConfig {
                chunk_size: 1,
                ..cfg(0)
            },
            FlowConfig {
                origin_chunk_x: i32::MAX,
                ..cfg(0)
            },
            FlowConfig {
                floors: 0,
                ..cfg(0)
            },
            FlowConfig {
                chunks_x: u16::MAX,
                chunks_y: u16::MAX,
                ..cfg(0)
            },
            FlowConfig {
                tile_pool_pages: 15,
                ..cfg(0)
            },
        ] {
            assert!(bad.validate().is_err());
        }
        let mut g = FlowField::new_owned(FlowConfig {
            max_goals: 1,
            max_portals: 1,
            ..cfg(0)
        })
        .unwrap();
        let a = key(1, 1, 0);
        let b = key(2, 2, 1);
        let bad = key(6, 0, 0);
        assert_eq!(g.sample_flow(bad), None);
        assert!(g.set_goal(bad).is_err());
        assert!(g.remove_goal(bad).is_err());
        assert_eq!(g.step_slice(Tick(2), 1).unwrap().status, FlowStatus::Clean);
        g.set_goal(a).unwrap();
        g.add_portal(link(b, a, 1)).unwrap();
        g.set_traversal_cost(a, 0).unwrap();
        assert_eq!(finish(&mut g, 1), (0, 0));
        let digest = g.canonical_digest();
        g.set_traversal_cost(a, 0).unwrap();
        g.set_goal(a).unwrap();
        assert!(!g.remove_goal(b).unwrap());
        assert_eq!(g.set_goal(b), Err(SpatialError::CapacityExceeded));
        for p in [
            link(a, a, 1),
            link(b, a, 2),
            link(a, bad, 1),
            link(bad, a, 1),
        ] {
            assert_eq!(g.add_portal(p), Err(SpatialError::InvalidField));
        }
        assert_eq!(
            g.add_portal(link(a, b, 1)),
            Err(SpatialError::CapacityExceeded)
        );
        assert_eq!(digest, g.canonical_digest());
        assert!(g.remove_goal(a).unwrap());
        assert!(!g.has_staged_commit());
        assert_eq!(finish(&mut g, 1), (0, 0));
        publish(&mut g);
        assert!(
            samples(&g)
                .iter()
                .all(|s| s.unwrap().next == FlowNext::Unreachable)
        );
        let rev = g.topology_revision();
        g.clear_goals().unwrap();
        g.clear_portals().unwrap();
        g.clear_portals().unwrap();
        assert_eq!(g.topology_revision().0, rev.0 + 1);
    }

    #[test]
    fn cow_exhaustion_is_atomic_for_search_and_wire() {
        let mut g = FlowField::new_owned(FlowConfig {
            tile_pool_pages: 16,
            ..cfg(0)
        })
        .unwrap();
        g.set_goal(key(1, 1, 0)).unwrap();
        let mut slot = g.alloc_snapshot();
        for _ in 0..2 {
            g.capture(&mut slot).unwrap();
            let digest = g.canonical_digest();
            assert_eq!(
                g.step_slice(Tick(2), 1),
                Err(SpatialError::CapacityExceeded)
            );
            assert!(matches!(
                prepare_flow_wire_restore(&g, &bytes(&scene(0))),
                Err(SpatialError::CapacityExceeded)
            ));
            assert_eq!(digest, g.canonical_digest());
            g.recycle(&mut slot).unwrap();
            g.step_slice(Tick(2), 1).unwrap();
        }
    }

    #[test]
    #[should_panic(expected = "stale flow token")]
    fn stale_wire_token_rejected_before_publication() {
        let mut g = scene(0);
        let payload = bytes(&g);
        let token = prepare_flow_wire_restore(&g, &payload).unwrap();
        g.step_slice(Tick(1), 1).unwrap();
        publish_flow_wire_restore(&mut g, token);
    }

    #[test]
    #[should_panic(expected = "stale flow token")]
    fn stale_snapshot_token_rejected_before_publication() {
        let mut g = scene(0);
        let mut slot = g.alloc_snapshot();
        g.capture(&mut slot).unwrap();
        let token = g.prepare_restore(&slot).unwrap();
        g.clear_goals().unwrap();
        g.publish_restore(token);
    }

    #[test]
    #[should_panic(expected = "foreign flow token")]
    fn foreign_commit_token_rejected_before_publication() {
        let g = scene(0);
        let token = g.prepare_commit(Tick(2)).unwrap();
        scene(0).publish_commit(token);
    }

    #[test]
    fn continuing_after_capture_detaches_only_improved_tiles() {
        let mut g = scene(0);
        g.step_slice(Tick(0), 1).unwrap();
        let mut slot = g.alloc_snapshot();
        g.capture(&mut slot).unwrap();
        let before = g.free_pages();
        for _ in 0..3 {
            assert_eq!(g.step_slice(Tick(1), 1).unwrap().portal_visits, 1);
            assert_eq!(g.free_pages(), before - 1);
        }
        g.step_slice(Tick(1), 1).unwrap();
        assert_eq!(g.free_pages(), before - 2);
        let restore = g.prepare_restore(&slot).unwrap();
        g.publish_restore(restore);
        assert_eq!(g.free_pages(), before);
        g.recycle(&mut slot).unwrap();
    }

    #[test]
    fn wire_semantics_reject_invalid_frontiers_even_with_matching_digest() {
        use crate::flow::emit_body;
        let mut src = scene(0);
        src.step_slice(Tick(7), 6).unwrap();
        let dst = scene(64);
        // The v1 header is followed by a single goal and thirty directed links.
        let goal = 115;
        let links = goal + 8;
        let terrain = links + 30 * 10;
        let states = terrain + 72;
        let back = states + 72 + 72 * 13;
        for (offset, value) in [
            (101, 31),         // Cursor beyond this portal group.
            (goal, 72),        // Out-of-range goal.
            (links + 8, 0),    // Zero portal cost.
            (links + 10, 0),   // Duplicate link.
            (terrain + 71, 0), // Settled wall.
            (states, 3),       // Invalid search tag.
            (states + 71, 1),  // Active destination is not settled.
            (back, 9),         // Incorrect path cost.
            (back + 12, 0),    // Wrong edge kind.
        ] {
            let mut payload = bytes(&src);
            assert_ne!(payload[offset], value);
            payload[offset] = value;
            let mut h = CanonicalHasher::new(b"spatial.flow.v1");
            h.update(&payload[..32]);
            let mut start = 64;
            emit_body(&src.view(), |field| {
                let end = start + field.len();
                h.update(&payload[start..end]);
                start = end;
                Ok::<_, SpatialError>(())
            })
            .unwrap();
            assert_eq!(start, payload.len());
            payload[32..64].copy_from_slice(&h.finalize());
            assert!(
                matches!(
                    prepare_flow_wire_restore(&dst, &payload),
                    Err(SpatialError::InvalidField)
                ),
                "offset {offset}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "stale flow token")]
    fn stale_commit_cannot_publish_a_superseded_pass() {
        let mut g = scene(0);
        finish(&mut g, 17);
        let token = g.prepare_commit(Tick(9)).unwrap();
        g.set_traversal_cost(key(2, 2, 0), 1).unwrap();
        g.publish_commit(token);
    }
}
