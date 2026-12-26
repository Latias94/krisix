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

fn config() -> GridConfig {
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
    let mut bytes = [0; 30];
    assert_eq!(encode_grid_config(&cfg, &mut bytes).unwrap(), 30);
    assert_eq!(
        decode_grid_config(&bytes, FieldLayoutSkew(0), 2).unwrap(),
        config()
    );
    bytes[26..].copy_from_slice(&u32::MAX.to_le_bytes());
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
    let mut old = dst.alloc_snapshot().unwrap();
    dst.capture(&mut old).unwrap();
    let token = prepare_grid_wire_restore(&dst, &bytes).unwrap();
    publish_grid_wire_restore(&mut dst, token);
    assert_eq!(dst.cow_copy_count(), 3);
    assert_eq!(src.canonical_digest(), dst.canonical_digest());
    dst.recycle(&mut old);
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
    s.canonical_digest = h.finalize();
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
    let mut pinned = grid.alloc_snapshot().unwrap();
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
    grid.recycle(&mut pinned);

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
                assert_eq!(agent, AgentId(tick % 3 + 1));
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
        |a, _| (a.0 == 1).then_some(UtilityValue::ONE),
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
    assert_eq!(g.canonical_digest(), a.canonical_digest());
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
    let mut base = src.alloc_snapshot().unwrap();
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
    let mut old = dst.alloc_snapshot().unwrap();
    dst.capture(&mut old).unwrap();
    apply_delta(&mut dst, &bytes, &src);
    assert_eq!(dst.cow_copy_count(), 2);
    assert_eq!(delta_bytes(&old, &dst), bytes);
    assert!(matches!(
        prepare_grid_delta_restore(&dst, &bytes),
        Err(SpatialError::InvalidField)
    ));
    dst.recycle(&mut old);
    src.recycle(&mut base);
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
    tight.recycle(&mut old);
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
    let mut base = src.alloc_snapshot().unwrap();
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
    let mut base = src.alloc_snapshot().unwrap();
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
    let mut base = src.alloc_snapshot().unwrap();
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
    let mut base = src.alloc_snapshot().unwrap();
    let mut old = dst.alloc_snapshot().unwrap();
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
    let mut base = field.alloc_snapshot().unwrap();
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
    let mut base = sliced.alloc_snapshot().unwrap();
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
    let mut snap = sliced.alloc_snapshot().unwrap();
    sliced.capture_with_digest(&mut snap).unwrap();
    let delta = delta_bytes(&base, &sliced);
    let mut peer = portal_grid(8);
    let mut pinned = peer.alloc_snapshot().unwrap();
    peer.capture(&mut pinned).unwrap();
    apply_delta(&mut peer, &delta, &sliced);
    assert_eq!(peer.free_pages(), 0);
    assert_eq!(peer.retained_snapshot_pages(), 8);
    peer.recycle(&mut pinned);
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
    wire.try_recycle(&mut pinned).unwrap();
    assert_eq!(wire.free_pages(), 16);
    assert_eq!(wire.canonical_digest(), middle);

    sliced.step_slice(tick, 5, SimdMode::Auto).unwrap();
    assert_eq!(sliced.canonical_digest(), full.canonical_digest());
    sliced.restore(&snap).unwrap();
    assert_eq!(sliced.canonical_digest(), middle);
    sliced.recycle(&mut snap);
    sliced.recycle(&mut base);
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
    let mut snap = field.alloc_snapshot().unwrap();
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
    field.recycle(&mut snap);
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
    let mut snap = field.alloc_snapshot().unwrap();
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
    field.recycle(&mut snap);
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
    crate::eqs::validate_finalists(&items).unwrap();
    items.last_mut().unwrap().target = TargetKey::Entity(0);
    assert_eq!(
        crate::eqs::validate_finalists(&items),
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
    let mut snap = field.alloc_snapshot().unwrap();
    assert_eq!(field.step_slice(Tick(0), 9, SimdMode::Auto), Ok(9));
    field.capture(&mut snap).unwrap();
    assert_eq!(field.step_slice(Tick(0), 2, SimdMode::Auto), Ok(2));
    assert_eq!(field.retained_snapshot_pages(), 2);
    field.recycle(&mut snap);
    assert_eq!(field.step_slice(Tick(0), 8, SimdMode::Auto), Ok(8));
    field.capture(&mut snap).unwrap();
    assert_eq!(field.step_slice(Tick(0), 4, SimdMode::Auto), Ok(4));
    assert!(field.has_staged_commit());
    assert_eq!(field.retained_snapshot_pages(), 2);
    field.restore(&snap).unwrap();
    assert_eq!(field.free_pages(), 2);
    field.recycle(&mut snap);
}

#[test]
fn grid_rejects_impossible_portal_progress_even_with_matching_digests() {
    let mut field = portal_grid(8);
    let mut base = field.alloc_snapshot().unwrap();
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
    field.recycle(&mut base);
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

    // Case 1: Two sources sharing one pool with budget=1 per source per tick must NOT starve Q2.
    let mut pool = EqsPool::new_owned(4, 2).unwrap();
    let req = |agent| EqsRequest {
        agent: AgentId(agent),
        top_k: 2,
        restart_policy: EqsRestartPolicy::FailOnChange,
        timeout: TickDelta(20),
    };
    let q1 = pool.submit(req(1), src_a.candidates().0, Tick(0)).unwrap();
    let q2 = pool.submit(req(2), src_a.candidates().0, Tick(0)).unwrap();
    let q3 = pool.submit(req(3), src_b.candidates().0, Tick(0)).unwrap();
    for t in 0..6 {
        pool.step_queries(Tick(t), 1, &src_a, |_, _| Some(UtilityValue::ONE), &mut [])
            .unwrap();
        pool.step_queries(Tick(t), 1, &src_b, |_, _| Some(UtilityValue::ONE), &mut [])
            .unwrap();
    }
    assert_eq!(pool.query_state(q1).unwrap().cursor, 3);
    assert_eq!(pool.query_state(q2).unwrap().cursor, 3);
    assert_eq!(pool.query_state(q3).unwrap().cursor, 6);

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
