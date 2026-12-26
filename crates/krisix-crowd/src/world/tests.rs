use super::*;
use crate::{
    no_std_tests::{ACTION, ARCH, AXIS, Full},
    wire_section::*,
};
use alloc::{sync::Arc, vec, vec::Vec};
use krisix::{
    brain::{Aggregation, IndexRange, ResponseCurve},
    identity::InputKey,
    score::NormalizedScore,
    tick::TickDelta,
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};
const A: CrowdActionId = CrowdActionId(0);
const B: CrowdActionId = CrowdActionId(1);
const REG: CrowdGroup = CrowdGroup::Regiment(AgentId(0));
const IND: CrowdGroup = CrowdGroup::Independent;
fn unit(id: u64) -> (CrowdUnitId, CrowdGroup, CrowdArchetypeId) {
    (CrowdUnitId(id), IND, ARCH.id)
}

fn spec() -> OwnedCrowdConfigSpec {
    OwnedCrowdConfigSpec {
        archetypes: vec![
            CrowdArchetypeDef {
                actions: IndexRange::new(0, 2),
                ..ARCH
            },
            CrowdArchetypeDef {
                id: CrowdArchetypeId(1),
                actions: IndexRange::new(2, 1),
            },
        ],
        archetype_actions: vec![B, A, B],
        actions: vec![
            CrowdActionDef {
                hysteresis_additive: UtilityValue::try_new(0.25).unwrap(),
                aggregation: Aggregation::CompensatedProduct,
                considerations: IndexRange::new(0, 2),
                ..ACTION
            },
            CrowdActionDef {
                id: B,
                aggregation: Aggregation::Minimum,
                considerations: IndexRange::new(2, 1),
                ..ACTION
            },
        ],
        considerations: vec![
            AXIS,
            CrowdConsideration {
                input: InputKey(2),
                ..AXIS
            },
            CrowdConsideration {
                input: InputKey(1),
                ..AXIS
            },
        ],
        lut_table: vec![],
    }
}

fn make(cfg: CrowdWorldConfig) -> CrowdWorld<'static> {
    CrowdWorld::new_shared(
        Arc::new(CompiledCrowdConfig::bind_owned(spec()).unwrap()),
        cfg,
    )
    .unwrap()
}

fn order(action: CrowdActionId, priority: u16) -> CrowdGroupOrder {
    CrowdGroupOrder {
        action,
        priority,
        utility: UtilityValue::try_new(4.0).unwrap(),
    }
}

fn active(w: &CrowdWorld<'_>, id: u64) -> Option<CrowdActionId> {
    w.unit_state(CrowdUnitId(id)).unwrap().active_action
}

#[test]
fn invalid_tables_fail_binding() {
    let _fp = DeterministicFpGuard::enter();
    for change in [
        (|s: &mut OwnedCrowdConfigSpec| s.archetypes.clear()) as fn(&mut OwnedCrowdConfigSpec),
        |s| s.actions.clear(),
        |s| s.archetypes[0].id = CrowdArchetypeId(1),
        |s| s.actions[1].id = A,
        |s| s.archetypes[1].actions.start = u32::MAX,
        |s| s.archetype_actions[1] = CrowdActionId(9),
        |s| s.actions[0].considerations.len = u32::MAX,
        |s| s.actions[0].hysteresis_multiplier = UtilityValue::ZERO,
        |s| s.considerations[2].domain_min = NormalizedScore::ONE,
        |s| s.considerations[0].curve = ResponseCurve::polynomial(0),
        |s| s.considerations[0].curve = ResponseCurve::BakedLut { offset: 0, len: 2 },
        |s| {
            s.considerations[0].curve = ResponseCurve::RationalSigmoid {
                k: -0.0,
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            }
        },
    ] {
        let mut s = spec();
        change(&mut s);
        assert_eq!(
            CompiledCrowdConfig::bind_owned(s).unwrap_err(),
            InvalidConfig
        );
    }
}

struct Mixed {
    frame: usize,
    width: core::cell::Cell<usize>,
}

impl CrowdWorldView for Mixed {
    fn read_unit_input(
        &self,
        _: CrowdUnitId,
        _: CrowdGroup,
        _: InputKey,
    ) -> Result<NormalizedScore, CrowdError> {
        panic!("expected batch input")
    }

    fn read_unit_input_batch(
        &self,
        ids: &[CrowdUnitId],
        group: CrowdGroup,
        input: InputKey,
        out: &mut [f32],
    ) -> Result<(), CrowdError> {
        self.width.set(self.width.get().max(ids.len()));
        assert_eq!(ids.len(), out.len());
        for (&id, dst) in ids.iter().zip(out) {
            assert_eq!(group, if id.0 < 9 { IND } else { REG });
            assert_eq!(id.0 >= 14, ids[0].0 >= 14);
            if id.0 >= 14 {
                assert_eq!(input, InputKey(1));
            }
            *dst = match (self.frame, input.0) {
                (_, 2) => 1.0,
                (0, _) => 1.0,
                (1, 0) => 0.01,
                (3, 0) => 0.5,
                (3, 1) => 0.8,
                (4, 0) => 0.01,
                (6, 1) => f32::from_bits(1),
                (6, 0) => 0.0,
                (5, 0) => 1.0,
                (5, 1) => 0.01,
                _ => 1.0,
            };
        }
        Ok(())
    }
}

#[test]
fn mixed_runs_parity_ties_veto_hysteresis_and_timers() {
    let _fp = DeterministicFpGuard::enter();
    let mut baseline = Vec::new();
    for mode in [SimdMode::Scalar4, SimdMode::Auto] {
        let mut w = make(CrowdWorldConfig::new(17, 1, 1));
        let mut out = w.alloc_batch_output(1);
        for id in 0..17 {
            w.spawn_unit(
                CrowdUnitId(id),
                if id < 9 { IND } else { REG },
                CrowdArchetypeId(u16::from(id >= 14)),
            )
            .unwrap();
        }
        for (i, (frame, expected)) in [
            (0, Some(A)),
            (1, Some(A)),
            (3, Some(A)),
            (4, Some(B)),
            (5, Some(B)),
            (6, None),
            (7, None),
            (8, Some(A)),
        ]
        .into_iter()
        .enumerate()
        {
            let input = Mixed {
                frame,
                width: core::cell::Cell::new(0),
            };
            let report = w
                .tick_all(&input, Tick(frame as u64), mode, &mut out)
                .unwrap();
            assert!(input.width.get() >= 4);
            assert_eq!(report.evaluated_units, 17);
            for id in 0..14 {
                assert_eq!(active(&w, id), expected, "frame {frame}");
            }
            for id in 14..17 {
                assert_eq!(active(&w, id), expected.map(|_| B));
            }
            let u = w.unit_state(CrowdUnitId(0)).unwrap();
            if frame == 3 {
                assert_eq!(u.commit_until, Tick(3));
            }
            if frame == 4 {
                assert_eq!((u.commit_until, u.cooldown_until), (Tick(7), Tick(6)));
            }
            if frame == 6 {
                assert_eq!((u.commit_until, u.cooldown_until), (Tick(0), Tick(8)));
            }
            if i == baseline.len() {
                baseline.push(w.canonical_digest());
            } else {
                assert_eq!(w.canonical_digest(), baseline[i]);
            }
        }
    }
}

#[test]
fn regiment_zero_orders_obey_locks_and_global_cooldown() {
    let _fp = DeterministicFpGuard::enter();
    let mut w = make(CrowdWorldConfig::new(3, 1, 2));
    let mut out = w.alloc_batch_output(1);
    w.spawn_units(&[
        unit(0),
        (CrowdUnitId(1), REG, ARCH.id),
        (CrowdUnitId(2), REG, CrowdArchetypeId(1)),
    ])
    .unwrap();
    assert_eq!(active(&w, 0), None);
    w.tick_all(&Full, Tick(0), SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(active(&w, 0), Some(A));
    assert_eq!(active(&w, 2), Some(B));
    let stale = w.plan_tick(Tick(1)).unwrap();
    w.set_group_order(AgentId(0), order(B, 1)).unwrap();
    assert_eq!(
        w.run_batch(&stale, 0..1, &Full, SimdMode::Auto, &mut out),
        Err(InvalidState)
    );
    w.tick_all(&Full, Tick(1), SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(active(&w, 1), Some(A));
    w.set_group_order(AgentId(0), order(B, 2)).unwrap();
    w.tick_all(&Full, Tick(2), SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(active(&w, 0), Some(A));
    assert_eq!(active(&w, 1), Some(B));
    w.set_group_order(AgentId(0), order(A, 9)).unwrap();
    w.tick_all(&Full, Tick(3), SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(active(&w, 1), Some(B));
    assert_eq!(active(&w, 2), Some(A));
    w.tick_all(&Full, Tick(4), SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(active(&w, 1), Some(A));
    assert!(w.clear_group_order(AgentId(0)));
    assert!(!w.clear_group_order(AgentId(0)));
}

#[test]
#[cfg(feature = "std")]
fn worker_partitions_and_reversed_merge_are_bit_exact() {
    extern crate std;
    let _fp = DeterministicFpGuard::enter();
    let mut expected = None;
    for count in [1, 2, 4, 8, 16] {
        let mut w = make(CrowdWorldConfig::new(4113, 2, 1));
        let units: Vec<_> = (0..4113)
            .map(|i| {
                (
                    CrowdUnitId(4112 - i),
                    if i / 19 % 2 == 0 { IND } else { REG },
                    CrowdArchetypeId((i / 29 % 2) as u16),
                )
            })
            .collect();
        w.spawn_units(&units).unwrap();
        w.set_group_order(AgentId(0), order(B, 4)).unwrap();
        w.set_unit_sleep(CrowdUnitId(0), true).unwrap();
        let plan = w.plan_tick(Tick(5)).unwrap();
        let mut batches: Vec<_> = (0..count)
            .map(|i| w.alloc_batch_output(plan.worker_range(i, count).len()))
            .collect();
        let world = &w;
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|scope| {
            for (i, out) in batches.iter_mut().enumerate() {
                let range = plan.worker_range(i, count);
                scope.spawn(move || {
                    let _fp = DeterministicFpGuard::enter();
                    world
                        .run_batch(&plan, range, &Full, SimdMode::Auto, out)
                        .unwrap();
                });
            }
        });
        #[cfg(target_arch = "wasm32")]
        for (i, out) in batches.iter_mut().enumerate() {
            let range = plan.worker_range(i, count);
            world
                .run_batch(&plan, range, &Full, SimdMode::Auto, out)
                .unwrap();
        }
        batches.reverse();
        let token = w.prepare_commit(&plan, &batches).unwrap();
        assert_eq!(token.changed_count(), 4112);
        let report = w.publish_commit(token, &batches);
        assert_eq!(report.evaluated_units, 4112);
        assert_eq!(
            *expected.get_or_insert(w.canonical_digest()),
            w.canonical_digest()
        );
    }
}

#[test]
fn five_hundred_scattered_casualties_share_all_196_pages() {
    let _fp = DeterministicFpGuard::enter();
    let cfg = CrowdWorldConfig::new(50_000, 0, 1);
    let mut bulk = make(cfg);
    let mut sequential = make(cfg);
    let units: Vec<_> = (0..50000).rev().map(unit).collect();
    for w in [&mut bulk, &mut sequential] {
        w.spawn_units(&units).unwrap();
        w.set_unit_sleep(CrowdUnitId(0), true).unwrap();
    }
    let mut snap = bulk.alloc_snapshot().unwrap();
    bulk.capture(&mut snap).unwrap();
    let handles = bulk.unit_pages.to_vec();
    let index = bulk.current_index_handle;
    let ids: Vec<_> = (0..500).map(|i| CrowdUnitId(i * 997 % 50000)).collect();
    assert_eq!(bulk.despawn_units(&ids), Ok(500));
    assert_ne!(bulk.current_index_handle, index);
    assert_eq!(bulk.free_pages(), 196);
    assert_eq!(&*bulk.unit_pages, &handles);
    assert!(handles.iter().all(|&h| bulk.pages.count(h) == 2));
    for &id in &ids {
        sequential.despawn_unit(id).unwrap();
    }
    assert_eq!(bulk.canonical_digest(), sequential.canonical_digest());
    assert_eq!(bulk.live_count(), 49500);
    let replacement = [unit(100002), unit(0), unit(100001)];
    bulk.spawn_units(&replacement).unwrap();
    assert!(bulk.units_by_id().map(|u| u.id).is_sorted());
    assert!(!bulk.unit_state(CrowdUnitId(0)).unwrap().sleeping);
    let restore = bulk.prepare_restore(&snap).unwrap();
    bulk.publish_restore(restore);
    assert_eq!(bulk.current_index_handle, index);
    assert!(bulk.unit_state(CrowdUnitId(0)).unwrap().sleeping);
    bulk.try_recycle(&mut snap).unwrap();
    assert_eq!(bulk.free_pages(), 196);
}

#[test]
fn retained_versions_rollback_eight_frames_and_replay() {
    let _fp = DeterministicFpGuard::enter();
    let cfg = CrowdWorldConfig::new(513, 1, 8);
    let mut w = make(cfg);
    let mut out = w.alloc_batch_output(w.page_count());
    w.spawn_units(&(0..513).map(unit).collect::<Vec<_>>())
        .unwrap();
    let mut ring = Vec::new();
    let advance = |w: &mut CrowdWorld<'_>, t: u64, out: &mut CrowdBatchOutput<'_>| {
        w.despawn_unit(CrowdUnitId(t)).unwrap();
        w.spawn_unit(CrowdUnitId(900 + t), REG, ARCH.id).unwrap();
        w.set_group_order(AgentId(0), order(if t % 2 == 0 { A } else { B }, 7))
            .unwrap();
        w.set_unit_group(CrowdUnitId(300 + t), REG).unwrap();
        w.set_unit_sleep(CrowdUnitId(512), t % 2 == 0).unwrap();
        w.tick_all(&Full, Tick(t), SimdMode::Auto, out).unwrap();
    };
    for t in 0..8 {
        let mut snap = w.alloc_snapshot().unwrap();
        w.capture_with_digest(&mut snap).unwrap();
        ring.push(snap);
        advance(&mut w, t, &mut out);
    }
    let end = w.canonical_digest();
    let stale = w.plan_tick(Tick(8)).unwrap();
    for slot in ring.iter().rev() {
        let token = w.prepare_restore(slot).unwrap();
        w.publish_restore(token);
        assert_eq!(Some(w.canonical_digest()), slot.canonical_digest());
    }
    assert_eq!(
        w.run_batch(&stale, 0..3, &Full, SimdMode::Scalar4, &mut out),
        Err(InvalidState)
    );
    let mut other = make(cfg);
    assert!(other.prepare_restore(&ring[0]).is_err());
    assert_eq!(other.try_recycle(&mut ring[0]), Err(RestoreFailed));
    for slot in &mut ring {
        w.try_recycle(slot).unwrap();
        assert!(!slot.is_valid());
        assert!(w.prepare_restore(slot).is_err());
    }
    assert_eq!(w.free_pages(), cfg.page_pool_slots - w.page_count());
    assert_eq!(w.indices.free, cfg.index_pool_slots - 1);
    for t in 0..8 {
        advance(&mut w, t, &mut out);
    }
    assert_eq!(end, w.canonical_digest());
}

#[test]
fn exhausted_pools_and_invalid_edits_preserve_the_plan() {
    let _fp = DeterministicFpGuard::enter();
    let mut cfg = CrowdWorldConfig::new(4, 1, 0);
    cfg.index_pool_slots = 1;
    let mut w = make(cfg);
    w.spawn_units(&[unit(0), unit(1)]).unwrap();
    w.set_group_order(AgentId(0), order(A, 1)).unwrap();
    let mut slot = w.alloc_snapshot().unwrap();
    w.capture(&mut slot).unwrap();
    let plan = w.plan_tick(Tick(0)).unwrap();
    let digest = w.canonical_digest();
    assert_eq!(w.despawn_units(&[]), Ok(0));
    assert_eq!(w.spawn_units(&[]), Ok(0));
    for ids in [
        [CrowdUnitId(0), CrowdUnitId(0)],
        [CrowdUnitId(1), CrowdUnitId(4)],
    ] {
        assert_eq!(w.despawn_units(&ids), Err(InvalidInput));
    }
    assert_eq!(w.spawn_units(&[unit(2), unit(2)]), Err(InvalidInput));
    assert_eq!(w.spawn_units(&[unit(2), unit(0)]), Err(InvalidInput));
    assert_eq!(
        w.spawn_unit(CrowdUnitId(2), IND, CrowdArchetypeId(9)),
        Err(InvalidInput)
    );
    assert_eq!(w.despawn_unit(CrowdUnitId(0)), Err(CapacityExceeded));
    assert_eq!(w.spawn_units(&[unit(2)]), Err(CapacityExceeded));
    assert_eq!(w.set_unit_group(CrowdUnitId(0), REG), Err(CapacityExceeded));
    assert_eq!(
        w.set_group_order(AgentId(1), order(A, 1)),
        Err(CapacityExceeded)
    );
    assert_eq!(
        w.set_group_order(AgentId(0), CrowdGroupOrder::default()),
        Err(InvalidInput)
    );
    assert_eq!(
        w.set_group_order(AgentId(0), order(CrowdActionId(2), 1)),
        Err(InvalidInput)
    );
    let mut out = w.alloc_batch_output(1);
    w.run_batch(&plan, 0..1, &Full, SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(
        w.prepare_commit(&plan, &[out]).unwrap_err(),
        CapacityExceeded
    );
    assert_eq!(w.canonical_digest(), digest);
    assert_eq!(w.live_count(), 2);
    assert_eq!(w.free_pages(), 0);
    w.set_unit_sleep(CrowdUnitId(1), true).unwrap();
    assert_eq!(w.free_pages(), 0);
    w.try_recycle(&mut slot).unwrap();
    w.pages.refs[0] = MAX_REFS;
    assert_eq!(w.capture(&mut slot), Err(CapacityExceeded));
    assert!(!slot.is_valid());
    assert_eq!(w.indices.count(0), 1);
    w.pages.refs[0] = 1;
    w.indices.refs[0] = MAX_REFS;
    assert_eq!(w.capture(&mut slot), Err(CapacityExceeded));
    assert_eq!(w.pages.count(0), 1);
    w.indices.refs[0] = 1;
    w.spawn_units(&[unit(2)]).unwrap();
}

#[test]
fn full_page_preflight_and_unchanged_renewals() {
    let _fp = DeterministicFpGuard::enter();
    let mut cfg = CrowdWorldConfig::new(257, 0, 0);
    cfg.page_pool_slots = 3;
    let mut w = make(cfg);
    let mut snap = w.alloc_snapshot().unwrap();
    let mut out = w.alloc_batch_output(2);
    let units: Vec<_> = (0..257).map(unit).collect();
    w.capture(&mut snap).unwrap();
    assert_eq!(w.spawn_units(&units), Err(CapacityExceeded));
    assert_eq!((w.live_count(), w.free_pages()), (0, 1));
    w.try_recycle(&mut snap).unwrap();
    w.spawn_units(&units).unwrap();
    w.capture(&mut snap).unwrap();
    assert_eq!(
        w.tick_all(&Full, Tick(0), SimdMode::Auto, &mut out),
        Err(CapacityExceeded)
    );
    assert_eq!(w.free_pages(), 1);
    w.set_unit_sleep(CrowdUnitId(256), true).unwrap();
    assert_eq!(
        w.tick_all(&Full, Tick(0), SimdMode::Auto, &mut out)
            .unwrap()
            .changed_units,
        256
    );
    assert_eq!(w.free_pages(), 0);
    w.capture(&mut snap).unwrap();
    let handles = w.unit_pages.to_vec();
    let mut empty = CrowdBatchOutput::new_owned(0);
    assert_eq!(
        w.tick_all(&Full, Tick(1), SimdMode::Auto, &mut empty)
            .unwrap()
            .changed_units,
        0
    );
    assert_eq!(&*w.unit_pages, &handles);
    assert_eq!(w.unit_state(CrowdUnitId(0)).unwrap().commit_until, Tick(3));
    w.try_recycle(&mut snap).unwrap();
}

struct Bad(f32);
impl CrowdWorldView for Bad {
    fn read_unit_input(
        &self,
        _: CrowdUnitId,
        _: CrowdGroup,
        _: InputKey,
    ) -> Result<NormalizedScore, CrowdError> {
        unreachable!()
    }

    fn read_unit_input_batch(
        &self,
        _: &[CrowdUnitId],
        _: CrowdGroup,
        _: InputKey,
        out: &mut [f32],
    ) -> Result<(), CrowdError> {
        out.fill(self.0);
        Ok(())
    }
}

#[test]
fn invalid_lanes_incomplete_overlap_stale_and_deadline_overflow() {
    let _fp = DeterministicFpGuard::enter();
    let mut w = make(CrowdWorldConfig::new(257, 0, 1));
    w.spawn_units(&[unit(1)]).unwrap();
    let mut out = w.alloc_batch_output(1);
    let plan = w.plan_tick(Tick(0)).unwrap();
    w.run_batch(&plan, 0..1, &Full, SimdMode::Auto, &mut out)
        .unwrap();
    assert!(
        w.prepare_commit(&plan, core::slice::from_ref(&out))
            .is_err()
    );
    let mut overlap = w.alloc_batch_output(1);
    w.run_batch(&plan, 0..1, &Full, SimdMode::Auto, &mut overlap)
        .unwrap();
    assert!(w.prepare_commit(&plan, &[out, overlap]).is_err());
    let mut out = w.alloc_batch_output(2);
    let mut short = CrowdBatchOutput::new_owned(0);
    assert_eq!(
        w.run_batch(&plan, 0..2, &Full, SimdMode::Auto, &mut short),
        Err(CapacityExceeded)
    );
    for raw in [
        f32::NAN,
        f32::INFINITY,
        -0.1,
        1.01,
        f32::from_bits(0x8000_0001),
    ] {
        assert_eq!(
            w.run_batch(&plan, 0..2, &Bad(raw), SimdMode::Auto, &mut out),
            Err(InvalidInput)
        );
        assert!(!out.completed());
        assert!(
            w.prepare_commit(&plan, core::slice::from_ref(&out))
                .is_err()
        );
    }
    assert_eq!(
        w.run_batch(&plan, 0..3, &Full, SimdMode::Auto, &mut out),
        Err(InvalidState)
    );
    w.run_batch(&plan, 0..2, &Full, SimdMode::Auto, &mut out)
        .unwrap();
    let newer = w.plan_tick(Tick(0)).unwrap();
    assert!(
        w.prepare_commit(&newer, core::slice::from_ref(&out))
            .is_err()
    );
    assert_eq!(w.plan_tick(Tick(u64::MAX)), Err(InvalidState));
    let late = Tick(u64::MAX - 1);
    assert_eq!(
        w.tick_all(&Full, late, SimdMode::Auto, &mut out),
        Err(InvalidState)
    );
    assert_eq!(active(&w, 1), None);
    w.tick_all(&Full, Tick(1), SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(w.plan_tick(Tick(1)), Err(InvalidState));
    assert_eq!(
        w.tick_all(&Bad(0.0), late, SimdMode::Auto, &mut out),
        Err(InvalidState)
    );
    assert_eq!(active(&w, 1), Some(A));
}

fn encode_state(world: &CrowdWorld<'_>) -> Vec<u8> {
    let mut bytes = vec![0; crowd_state_payload_len(world).unwrap()];
    assert_eq!(
        encode_crowd_state_payload(world, &mut bytes).unwrap(),
        bytes.len()
    );
    bytes
}

#[test]
fn config_wire_all_curves_and_malformed_payloads() {
    let _fp = DeterministicFpGuard::enter();
    let mut s = spec();
    let z = NormalizedScore::ZERO;
    let one = NormalizedScore::ONE;
    for curve in [
        ResponseCurve::Step {
            threshold: one,
            below: z,
            above: one,
        },
        ResponseCurve::smoothstep(),
        ResponseCurve::polynomial(4),
        ResponseCurve::RationalSigmoid {
            k: 2.0,
            y0: z,
            y1: one,
        },
        ResponseCurve::BakedLut { offset: 0, len: 2 },
    ] {
        s.considerations.push(CrowdConsideration { curve, ..AXIS });
    }
    s.lut_table = vec![one, z];
    s.actions[1].cooldown_ticks = TickDelta(77);
    let config = CompiledCrowdConfig::bind_owned(s).unwrap();
    let mut bytes = vec![0; crowd_config_payload_len(&config).unwrap()];
    assert_eq!(
        encode_crowd_config_payload(&config, &mut bytes).unwrap(),
        bytes.len()
    );
    let decoded = decode_crowd_config_owned(&bytes).unwrap();
    assert_eq!(config.config_hash(), decoded.config_hash());
    assert_eq!(
        decoded.as_spec().considerations,
        config.as_spec().considerations
    );
    for end in 0..bytes.len() {
        assert!(decode_crowd_config_owned(&bytes[..end]).is_err());
    }
    for i in 0..bytes.len() {
        bytes[i] ^= 128;
        assert!(decode_crowd_config_owned(&bytes).is_err(), "byte {i}");
        bytes[i] ^= 128;
    }
    bytes.push(0);
    assert!(decode_crowd_config_owned(&bytes).is_err());
}
// Recompute the advertised digest after changing records, so structural validation
// must reject noncanonical order and tags independently of digest verification.
fn rehash_fixture(bytes: &mut [u8]) {
    let mut h = krisix::snapshot::CanonicalHasher::new(b"crowd.state.v1");
    for field in [
        &bytes[..32],
        &bytes[64..72],
        &bytes[72..76],
        &bytes[76..80],
        &bytes[80..96],
        &bytes[96..112],
    ] {
        h.update(field);
    }
    for record in bytes[112..].as_chunks::<39>().0 {
        h.update(record);
    }
    bytes[32..64].copy_from_slice(&h.finalize());
}

#[test]
fn wire_repacking_order_tags_hash_and_rollback_retention() {
    let _fp = DeterministicFpGuard::enter();
    let mut source = make(CrowdWorldConfig::new(300, 2, 0));
    source
        .spawn_units(&[(CrowdUnitId(77), REG, ARCH.id), unit(0), unit(42)])
        .unwrap();
    source.set_unit_sleep(CrowdUnitId(42), true).unwrap();
    source.set_group_order(AgentId(42), order(A, 7)).unwrap();
    source.set_group_order(AgentId(0), order(B, 2)).unwrap();
    source
        .tick_all(
            &Full,
            Tick(23),
            SimdMode::Scalar4,
            &mut source.alloc_batch_output(2),
        )
        .unwrap();
    let bytes = encode_state(&source);
    let mut check = bytes.clone();
    rehash_fixture(&mut check);
    assert_eq!(bytes, check);
    let mut w = make(CrowdWorldConfig::new(4, 3, 1));
    w.spawn_units(&[unit(9)]).unwrap();
    let mut snap = w.alloc_snapshot().unwrap();
    w.capture(&mut snap).unwrap();
    let before = w.canonical_digest();
    let plan = w.plan_tick(Tick(0)).unwrap();
    for end in 0..bytes.len() {
        assert!(prepare_crowd_wire_restore(&w, &bytes[..end]).is_err());
    }
    for i in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[i] ^= 128;
        assert!(prepare_crowd_wire_restore(&w, &bad).is_err(), "byte {i}");
    }
    for (i, v) in [
        (80, 43),
        (96, 0),
        (112, 43),
        (151, 0),
        (120, 2),
        (121, 1),
        (129, 7),
        (131, 2),
        (133, 9),
        (172, 1),
    ] {
        let mut bad = bytes.clone();
        bad[i] = v;
        rehash_fixture(&mut bad);
        assert!(prepare_crowd_wire_restore(&w, &bad).is_err(), "byte {i}");
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(prepare_crowd_wire_restore(&w, &trailing).is_err());
    assert_eq!(w.canonical_digest(), before);
    assert_eq!(w.planned_tick, Some(plan.tick));
    let prepared = prepare_crowd_wire_restore(&w, &bytes).unwrap();
    publish_crowd_wire_restore(&mut w, prepared);
    assert_eq!(encode_state(&w), bytes);
    assert_eq!(w.canonical_digest(), source.canonical_digest());
    assert_eq!(w.find(CrowdUnitId(0)), Some(0));
    assert!(w.units_by_id().eq(source.units_by_id()));
    assert_eq!(w.group_order(AgentId(0)), Some(order(B, 2)));
    let restore = w.prepare_restore(&snap).unwrap();
    w.publish_restore(restore);
    assert!(w.unit_state(CrowdUnitId(9)).is_some());
    w.try_recycle(&mut snap).unwrap();
}

#[test]
#[should_panic(expected = "assertion")]
fn prepared_commit_rejects_replaced_output() {
    let _fp = DeterministicFpGuard::enter();
    let mut w = make(CrowdWorldConfig::new(1, 0, 1));
    w.spawn_units(&[unit(1)]).unwrap();
    let plan = w.plan_tick(Tick(0)).unwrap();
    let mut out = w.alloc_batch_output(1);
    w.run_batch(&plan, 0..1, &Full, SimdMode::Auto, &mut out)
        .unwrap();
    let token = w
        .prepare_commit(&plan, core::slice::from_ref(&out))
        .unwrap();
    w.run_batch(&plan, 0..1, &Bad(0.0), SimdMode::Auto, &mut out)
        .unwrap();
    w.publish_commit(token, &[out]);
}

#[test]
#[should_panic(expected = "assertion")]
fn local_restore_rejects_changed_pool_epoch() {
    let _fp = DeterministicFpGuard::enter();
    let mut w = make(CrowdWorldConfig::new(1, 0, 1));
    let mut snap = w.alloc_snapshot().unwrap();
    w.capture(&mut snap).unwrap();
    let token = w.prepare_restore(&snap).unwrap();
    w.spawn_units(&[unit(3)]).unwrap();
    w.publish_restore(token);
}

#[test]
#[should_panic(expected = "assertion")]
fn wire_restore_rejects_changed_pool_epoch() {
    let _fp = DeterministicFpGuard::enter();
    let mut w = make(CrowdWorldConfig::new(1, 0, 1));
    let bytes = encode_state(&w);
    let token = prepare_crowd_wire_restore(&w, &bytes).unwrap();
    let mut snap = w.alloc_snapshot().unwrap();
    w.capture(&mut snap).unwrap();
    publish_crowd_wire_restore(&mut w, token);
}

#[test]
fn incumbent_order_uses_explicit_utility_without_a_second_bonus() {
    let _fp = DeterministicFpGuard::enter();
    let mut w = make(CrowdWorldConfig::new(1, 1, 0));
    let mut out = w.alloc_batch_output(1);
    w.spawn_unit(CrowdUnitId(9), REG, ARCH.id).unwrap();
    w.tick_all(&Full, Tick(0), SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(active(&w, 9), Some(A));
    w.set_group_order(
        AgentId(0),
        CrowdGroupOrder {
            action: A,
            priority: 99,
            utility: UtilityValue::try_new(0.9).unwrap(),
        },
    )
    .unwrap();
    // The local A score falls below B. Adding the incumbent bonus to the
    // explicit order would incorrectly turn its 0.9 into 1.15 and beat B.
    let view = Mixed {
        frame: 4,
        width: core::cell::Cell::new(0),
    };
    w.tick_all(&view, Tick(4), SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(active(&w, 9), Some(B));
}

#[test]
fn stable_index_across_commits_and_wire_headroom_preflight() {
    let _fp = DeterministicFpGuard::enter();
    for (page_pool_slots, index_pool_slots) in [(1, 2), (2, 1)] {
        let cfg = CrowdWorldConfig {
            max_units: 2,
            max_group_orders: 0,
            page_pool_slots,
            index_pool_slots,
        };
        let mut w = make(cfg);
        w.spawn_units(&[unit(1), unit(0)]).unwrap();
        let mut out = w.alloc_batch_output(1);
        w.tick_all(&Full, Tick(0), SimdMode::Auto, &mut out)
            .unwrap();
        let bytes = encode_state(&w);
        let mut snap = w.alloc_snapshot().unwrap();
        w.capture_with_digest(&mut snap).unwrap();
        let index = w.current_index_handle;
        for tick in 1..9 {
            w.tick_all(&Full, Tick(tick), SimdMode::Scalar4, &mut out)
                .unwrap();
            assert_eq!(index, w.current_index_handle);
            assert_eq!(w.indices.count(index), 2);
        }
        let before = encode_state(&w);
        assert_eq!(
            prepare_crowd_wire_restore(&w, &bytes).unwrap_err(),
            CapacityExceeded
        );
        assert_eq!(before, encode_state(&w));
        w.try_recycle(&mut snap).unwrap();
        let prepared = prepare_crowd_wire_restore(&w, &bytes).unwrap();
        publish_crowd_wire_restore(&mut w, prepared);
        assert_eq!(encode_state(&w), bytes);
    }
}

#[test]
fn multi_error_view_returns_identical_error_across_simd_widths() {
    let _fp = DeterministicFpGuard::enter();
    struct MultiErrorView;
    impl CrowdWorldView for MultiErrorView {
        fn read_unit_input(
            &self,
            unit: CrowdUnitId,
            _group: CrowdGroup,
            input: InputKey,
        ) -> Result<NormalizedScore, CrowdError> {
            // Unit 4 on axis 0 vs Unit 0 on axis 1: a 4-lane chunking order would return
            // `InvalidState` while an 8-lane chunking order would return `InvalidInput`.
            if unit == CrowdUnitId(4) && input == InputKey(0) {
                return Err(CrowdError::InvalidInput);
            }
            if unit == CrowdUnitId(0) && input == InputKey(1) {
                return Err(CrowdError::InvalidState);
            }
            Ok(NormalizedScore::ONE)
        }
    }
    let cfg = CompiledCrowdConfig::bind_owned(OwnedCrowdConfigSpec {
        archetypes: alloc::vec![CrowdArchetypeDef {
            id: CrowdArchetypeId(0),
            actions: IndexRange::new(0, 1),
        }],
        archetype_actions: alloc::vec![CrowdActionId(0)],
        actions: alloc::vec![CrowdActionDef {
            id: CrowdActionId(0),
            priority: 1,
            aggregation: Aggregation::Product,
            weight: UtilityValue::ONE,
            hysteresis_multiplier: UtilityValue::ONE,
            hysteresis_additive: UtilityValue::ZERO,
            considerations: IndexRange::new(0, 2),
            min_commit_ticks: TickDelta(0),
            cooldown_ticks: TickDelta(0),
        }],
        considerations: alloc::vec![
            CrowdConsideration {
                input: InputKey(0),
                domain_min: NormalizedScore::ZERO,
                domain_max: NormalizedScore::ONE,
                curve: ResponseCurve::identity(),
            },
            CrowdConsideration {
                input: InputKey(1),
                domain_min: NormalizedScore::ZERO,
                domain_max: NormalizedScore::ONE,
                curve: ResponseCurve::identity(),
            },
        ],
        lut_table: alloc::vec![],
    })
    .unwrap();
    for count in [5usize, 7, 9] {
        let mut w = CrowdWorld::new_owned(&cfg, CrowdWorldConfig::new(count, 0, 1)).unwrap();
        for id in 0..count as u64 {
            w.spawn_unit(
                CrowdUnitId(id),
                CrowdGroup::Independent,
                CrowdArchetypeId(0),
            )
            .unwrap();
        }
        let plan = w.plan_tick(Tick(0)).unwrap();
        let mut out = w.alloc_batch_output(1);
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            assert_eq!(
                w.run_batch(&plan, 0..1, &MultiErrorView, mode, &mut out),
                Err(CrowdError::InvalidInput),
                "count={count} mode={mode:?}"
            );
            assert!(!out.completed());
        }
    }
}
