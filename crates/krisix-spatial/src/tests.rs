use crate::{prelude::*, wire_section::*};
use alloc::vec;
use krisix::{
    identity::{AgentId, TargetKey},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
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

fn value(x: f32) -> UtilityValue {
    UtilityValue::try_new(x).unwrap()
}

#[test]
fn both_grid_kernels_preserve_uniform_lanes_and_clamp_before_decay() {
    let _guard = DeterministicFpGuard::enter();
    let tiny = f32::from_bits(0x0080_0001);
    for masked in [false, true] {
        for (center, background, decay, expected) in [
            (tiny, tiny, 0.0, tiny),
            (f32::from_bits(0x73c0_0000), f32::MAX, 0.5, f32::MAX * 0.5),
            (f32::from_bits(0x73c0_0000), f32::MAX, 1.0, 0.0),
        ] {
            let mut reference = None;
            for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                let mut g = ChunkedGridField::new_owned(GridConfig { decay, ..config() }).unwrap();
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
            2 => snap.slice_diff_acc = -1.0,
            _ => snap.open_nodes[0] = 0,
        }
        let mut bytes = vec![0; graph_checkpoint_len(&snap).unwrap()];
        encode_graph_checkpoint(&snap, &mut bytes).unwrap();
        assert!(decode_graph_checkpoint_into(&bytes, &mut dst).is_err());
        assert!(!dst.is_valid());
    }
}

struct Source;
impl CandidateSource for Source {
    fn candidates(&self) -> (FieldRevision, &[TargetKey]) {
        (
            FieldRevision(1),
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
        FieldRevision(1),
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
        pool.status_at_revision(id, Tick(1), FieldRevision(2)),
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
    EqsPool::new_owned(2, 1)
        .unwrap()
        .publish_restore(&snap, token);
}

#[test]
#[should_panic(expected = "snapshot digest changed")]
fn graph_restore_rejects_a_different_snapshot_at_the_same_revision() {
    let mut g = graph();
    let mut a = g.alloc_snapshot();
    let mut b = g.alloc_snapshot();
    g.capture(&mut a).unwrap();
    g.step_slice(Tick(0), 1).unwrap();
    g.capture(&mut b).unwrap();
    let token = g.prepare_restore(&a).unwrap();
    g.publish_restore(&b, token);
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
            FieldRevision(0),
            Tick(0),
        )
        .unwrap();
    assert_eq!(
        pool.status_at_revision(id, Tick(1), FieldRevision(1)),
        Some(EqsStatus::InProgress)
    );
    pool.step_queries(Tick(1), 0, &Source, |_, _| None, &mut [])
        .unwrap();
    assert_eq!(
        pool.status_at_revision(id, Tick(2), FieldRevision(2)),
        Some(EqsStatus::Stale)
    );
}
