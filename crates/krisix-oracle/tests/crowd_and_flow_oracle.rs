//! Differential navigation, mass combat and host transactions.
#![forbid(unsafe_code)]
use core::num::NonZeroU16;
use core::panic::AssertUnwindSafe;
use krisix::{
    brain::{Aggregation, CompiledBrain, IndexRange, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{ActionFeedback, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig, PreparedCommit},
    score::{NormalizedScore, UtilityValue},
    snapshot::KrisixSnapshot,
    tick::{Tick, TickDelta},
    world::{NoopTrace, WorldView},
};
use krisix_cook::{
    builder::{ActionDraft, BrainBuilder},
    htn_builder::{HtnDomainBuilder, PrimitiveDraft},
};
use krisix_crowd::prelude::*;
use krisix_htn::{
    FactKey, FactValue, PlanOutcome, PlannerLimits,
    domain::TaskId,
    planner::{HtnPlanner, HtnSnapshot, StepCommitOutcome},
};
use krisix_oracle::{
    crowd_ref::*,
    flow_ref::*,
    m1_ref::{RefAgg, RefConsideration, RefCurve, RefInputSource},
};
use krisix_spatial::{
    FieldLayoutSkew, SpatialError, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy, EqsSnapshot},
    flow::*,
    graph::{GraphConfig, GraphSnapshot, TacticalGraphField},
    grid::{ChunkedGridField, GridConfig, GridSnapshot},
    wire_section::{
        encode_flow_checkpoint, flow_checkpoint_len, prepare_flow_wire_restore,
        publish_flow_wire_restore,
    },
};
use std::{panic::catch_unwind, sync::Arc};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

type Digest = [u8; 32];

fn util(x: f32) -> UtilityValue {
    UtilityValue::try_new(x).unwrap()
}

fn score(x: f32) -> NormalizedScore {
    NormalizedScore::try_new(x).unwrap()
}

fn siege(seed: u32) -> RefFlowSolver {
    let floors = 2 + (seed as usize % 2);
    let mut rng = seed;
    let mut terrain: Vec<_> = (0..96 * floors)
        .map(|_| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            if rng.is_multiple_of(5) {
                0
            } else {
                (rng >> 24) as u8
            }
        })
        .collect();
    // A corridor with a grid/portal tie, a walled goal and a corner trap.
    terrain[..12].fill(1);
    terrain[12..23].fill(0);
    for i in [23, 95, 96, 97, 98, 99] {
        terrain[i] = 1;
    }
    terrain[83] = 0;
    terrain[94] = 0;
    terrain[82] = 255;
    let mut portals = vec![];
    for (from, to, cost) in [
        (1, 0, 10),
        (96, 0, 7),
        (97, 0, 17),
        (12, 0, 1),
        (98, 12, 1),
        (99, 11, 3),
        (11, 99, 23),
        (82, 96, u16::MAX),
    ] {
        portals.push(RefFlowPortal { from, to, cost });
    }
    if floors == 3 {
        terrain[192] = 1;
        portals.push(RefFlowPortal {
            from: 192,
            to: 99,
            cost: 2,
        });
    }
    RefFlowSolver {
        width: 12,
        height: 8,
        floors,
        terrain,
        goals: vec![(0, 0), (12, 0), (82, 0)],
        portals,
    }
}

fn flow_key(f: &FlowField<'_>, i: usize) -> CellKey {
    let w = f.config().width();
    let h = f.config().height();
    f.local_to_cell(i / w / h, i / w % h, i % w).unwrap()
}

fn flow(s: &RefFlowSolver, skew: u32) -> FlowField<'static> {
    let mut f = FlowField::new_owned(FlowConfig {
        chunk_size: 4,
        chunks_x: (s.width / 4) as u16,
        chunks_y: (s.height / 4) as u16,
        floors: s.floors as u8,
        origin_chunk_x: -2,
        origin_chunk_y: -1,
        max_goals: 8,
        max_portals: 32,
        layout_skew: FieldLayoutSkew(skew),
        tile_pool_pages: 96,
    })
    .unwrap();
    for (i, &cost) in s.terrain.iter().enumerate() {
        f.set_traversal_cost(flow_key(&f, i), cost).unwrap();
    }
    for &(i, base) in &s.goals {
        f.set_weighted_goal(flow_key(&f, i), base).unwrap();
    }
    for p in &s.portals {
        f.add_portal(FlowPortal {
            from: flow_key(&f, p.from),
            to: flow_key(&f, p.to),
            cost: NonZeroU16::new(p.cost).unwrap(),
        })
        .unwrap();
    }
    f
}

fn flow_bytes(f: &FlowField<'_>) -> Vec<u8> {
    let mut bytes = vec![0; flow_checkpoint_len(f).unwrap()];
    assert_eq!(encode_flow_checkpoint(f, &mut bytes).unwrap(), bytes.len());
    bytes
}

fn finish_flow(f: &mut FlowField<'_>, budget: u32) -> Digest {
    let revision = f.revision();
    let before = f.sample_flow(flow_key(f, 0));
    let mut remaining = f.config().total_cells().unwrap() + f.config().max_portals as usize;
    while !f.has_staged_commit() {
        let r = f.step_slice(Tick(7), budget).unwrap();
        assert!((1..=budget).contains(&r.work_consumed));
        assert_eq!(r.work_consumed, r.settled_cells + r.portal_visits);
        remaining = remaining.checked_sub(r.work_consumed as usize).unwrap();
    }
    let staged = f.canonical_digest();
    let same = f.prepare_commit(Tick(7)).unwrap();
    assert!(!f.publish_commit(same));
    assert_eq!(f.canonical_digest(), staged);
    assert_eq!(f.revision(), revision);
    assert_eq!(f.sample_flow(flow_key(f, 0)), before);
    let next = f.prepare_commit(Tick(8)).unwrap();
    assert!(f.publish_commit(next));
    assert_eq!(f.status(), FlowStatus::Clean);
    assert_eq!(f.published_topology_revision(), f.topology_revision());
    assert_eq!(f.sample_flow(flow_key(f, 0)).unwrap().next, FlowNext::Goal);
    staged
}

fn check_flow(f: &FlowField<'_>, expected: &[RefFlowCell]) {
    use RefFlowDir::*;
    for (i, c) in expected.iter().enumerate() {
        let next = match c.next {
            RefFlowNext::Goal => FlowNext::Goal,
            RefFlowNext::Unreachable => FlowNext::Unreachable,
            RefFlowNext::Portal(j) => FlowNext::Portal(flow_key(f, j)),
            RefFlowNext::Step(d) => FlowNext::Step(match d {
                N => FlowDir::N,
                NE => FlowDir::NE,
                E => FlowDir::E,
                SE => FlowDir::SE,
                S => FlowDir::S,
                SW => FlowDir::SW,
                W => FlowDir::W,
                NW => FlowDir::NW,
            }),
        };
        let got = f.sample_flow(flow_key(f, i)).unwrap();
        assert_eq!((got.cost, got.next), (c.cost, next), "cell {i}");
    }
}

#[test]
fn weighted_stopping_cost_can_make_another_goal_cheaper() {
    let mut case = siege(3);
    case.goals = vec![(0, 5), (1, 20), (2, 25), (82, u32::MAX)];
    let expected = case.solve();
    assert_eq!(expected[0].cost, 5);
    assert_eq!(expected[1].cost, 15);
    assert_eq!(expected[1].next, RefFlowNext::Step(RefFlowDir::W));
    assert_eq!(expected[2].next, RefFlowNext::Step(RefFlowDir::W));
    let mut field = flow(&case, 64);
    finish_flow(&mut field, 2);
    check_flow(&field, &expected);
    let bytes = flow_bytes(&field);
    let mut peer = flow(&siege(3), 0);
    let restore = prepare_flow_wire_restore(&peer, &bytes).unwrap();
    publish_flow_wire_restore(&mut peer, restore);
    assert_eq!(peer.goals(), field.goals());
    check_flow(&peer, &expected);
}

#[test]
fn weighted_siege_all_cells_budgets_layouts_and_publication() {
    for seed in 0..10 {
        let s = siege(seed);
        let expected = s.solve();
        assert_eq!(expected[1].next, RefFlowNext::Step(RefFlowDir::W));
        assert_eq!(expected[95].next, RefFlowNext::Unreachable);
        assert_eq!(expected[97].next, RefFlowNext::Portal(0));
        let mut baseline = None;
        for skew in [0, 64] {
            for budget in [1, 2, 3, 7, 17, u32::MAX] {
                let mut f = flow(&s, skew);
                let staged = finish_flow(&mut f, budget);
                check_flow(&f, &expected);
                let result = (staged, f.canonical_digest(), flow_bytes(&f));
                assert_eq!(
                    &result,
                    baseline.get_or_insert_with(|| result.clone()),
                    "seed {seed}, skew {skew}, budget {budget}"
                );
            }
        }
    }
}

#[test]
fn flow_origin_shift_advances_the_front_revision_once() {
    let mut field = flow(&siege(3), 0);
    finish_flow(&mut field, u32::MAX);
    let goal = flow_key(&field, 0);
    let before = field.sample_flow(goal).unwrap();
    let cfg = field.config();
    let origin = (cfg.origin_chunk_x - 1, cfg.origin_chunk_y);
    field.set_origin(origin.0, origin.1).unwrap();
    let shifted = field.sample_flow(goal).unwrap();
    assert_eq!(shifted.next, FlowNext::Unreachable);
    assert_eq!(shifted.field_revision.0, before.field_revision.0 + 1);
    assert_eq!(shifted.field_revision, field.revision());

    field.set_origin(origin.0, origin.1).unwrap();
    field.shift_origin(0, 0).unwrap();
    assert_eq!(field.revision(), shifted.field_revision);

    field.shift_origin(1, 0).unwrap();
    assert_eq!(
        field.origin_chunk(),
        (cfg.origin_chunk_x, cfg.origin_chunk_y)
    );
    assert_eq!(field.revision().0, shifted.field_revision.0 + 1);
}

#[test]
fn breach_restore_during_incoming_portal_scan() {
    let s = siege(9);
    let mut baseline = flow(&s, 0);
    finish_flow(&mut baseline, u32::MAX);
    let mut f = flow(&s, 64);
    let free = f.free_pages();
    let report = f.step_slice(Tick(3), 2).unwrap();
    assert_eq!(
        (report.status, report.portal_visits),
        (FlowStatus::Searching, 1)
    );
    let mut snap = f.alloc_snapshot();
    f.capture(&mut snap).unwrap();
    let bytes = flow_bytes(&f);
    let mut decoded = FlowField::new_owned(baseline.config()).unwrap();
    let token = prepare_flow_wire_restore(&decoded, &bytes).unwrap();
    publish_flow_wire_restore(&mut decoded, token);
    assert_eq!(flow_bytes(&decoded), bytes);
    f.set_traversal_cost(flow_key(&f, 12), 1).unwrap();
    f.clear_portals().unwrap();
    finish_flow(&mut f, 7);
    assert_ne!(f.canonical_digest(), baseline.canonical_digest());
    let token = f.prepare_restore(&snap).unwrap();
    f.publish_restore(token);
    assert_eq!(flow_bytes(&f), bytes);
    for resumed in [&mut f, &mut decoded] {
        finish_flow(resumed, 3);
        assert_eq!(resumed.canonical_digest(), baseline.canonical_digest());
    }
    f.recycle(&mut snap).unwrap();
    assert_eq!(f.free_pages(), free);
}

fn malformed(bytes: &[u8], offsets: &[usize]) -> Vec<Vec<u8>> {
    let mut cases = vec![bytes[..bytes.len() - 1].to_vec(), [bytes, &[0]].concat()];
    for &i in offsets {
        let mut b = bytes.to_vec();
        b[i] ^= 0x80;
        cases.push(b);
    }
    cases
}

fn reseal_flow(bytes: &mut [u8]) {
    let mut h = krisix::snapshot::CanonicalHasher::new(b"spatial.flow.v1");
    h.update(&bytes[..32]);
    // Canonical fields are length-prefixed individually. These cases mutate a clean front.
    let goals = u16::from_le_bytes(bytes[103..105].try_into().unwrap());
    let portals = u16::from_le_bytes(bytes[105..107].try_into().unwrap());
    let mut rest = &bytes[64..];
    let mut feed = |sizes: &[usize]| {
        for &size in sizes {
            let (field, tail) = rest.split_at(size);
            h.update(field);
            rest = tail;
        }
    };
    feed(&[8, 8, 8, 1, 8, 4, 2, 2, 2, 4, 4]);
    for _ in 0..goals {
        feed(&[4, 4]);
    }
    for _ in 0..portals {
        feed(&[4, 4, 2]);
    }
    let cells = (bytes.len() - 115 - usize::from(goals) * 8 - usize::from(portals) * 10) / 14;
    feed(&[cells]);
    for _ in 0..cells {
        feed(&[8, 4, 1]);
    }
    assert!(rest.is_empty());
    bytes[32..64].copy_from_slice(&h.finalize());
}

#[test]
fn flow_wire_corruption_stale_and_foreign_tokens() {
    let s = siege(0);
    let mut f = flow(&s, 0);
    finish_flow(&mut f, 3);
    let bytes = flow_bytes(&f);
    // Config hash, digest, status and final front cell (un-resealed digest mismatches).
    for bad in malformed(&bytes, &[0, 32, 88, bytes.len() - 13]) {
        assert!(prepare_flow_wire_restore(&f, &bad).is_err());
    }
    let mut control = bytes.clone();
    reseal_flow(&mut control);
    assert_eq!(control, bytes);
    // Re-sealed structural mutations exercise `flow::validate()` beyond digest checking.
    for mutate in [
        // Invalid status discriminant (4).
        (|b: &mut [u8]| b[88] = 4) as fn(&mut [u8]),
        // Claim `StagedForNextTick` (3) with status byte flipped to `Dirty` (1) while keeping
        // `published == topology` (violates `(status == Clean) == (published == topology)`).
        |b| b[88] = 1,
        // Invalid cell kind (99) on final front cell.
        |b| *b.last_mut().unwrap() = 99,
        // Non-zero `staged_completed_tick` while status is `Clean`.
        |b| b[89] = 1,
    ] {
        let mut bad = bytes.clone();
        mutate(&mut bad);
        reseal_flow(&mut bad);
        assert!(prepare_flow_wire_restore(&f, &bad).is_err());
    }
    assert_eq!(flow_bytes(&f), bytes);
    let mut other = flow(&s, 0);
    let mut snap = f.alloc_snapshot();
    f.capture(&mut snap).unwrap();
    assert!(other.prepare_restore(&snap).is_err());
    for foreign in [true, false] {
        let token = prepare_flow_wire_restore(&f, &bytes).unwrap();
        let dest = if foreign {
            &mut other
        } else {
            f.clear_goals().unwrap();
            &mut f
        };
        let unchanged = flow_bytes(dest);
        assert!(catch_unwind(AssertUnwindSafe(|| publish_flow_wire_restore(dest, token))).is_err());
        assert_eq!(flow_bytes(dest), unchanged);
    }
    f.recycle(&mut snap).unwrap();
}

fn grid_config() -> GridConfig {
    GridConfig {
        layer_params: Default::default(),
        chunk_size: 4,
        chunks_x: 3,
        chunks_y: 2,
        floors: 2,
        layers: 1,
        origin_chunk_x: -2,
        origin_chunk_y: -1,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.25,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 0,
        tile_pool_pages: 64,
    }
}

#[test]
fn grid_helpers_match_flat_manhattan_stamps_and_signed_differences() {
    let _fp = DeterministicFpGuard::enter();
    let mut grid = ChunkedGridField::new_owned(grid_config()).unwrap();
    let cells: Vec<_> = (0..192)
        .map(|i| grid.local_to_cell(i / 96, i / 12 % 8, i % 12).unwrap())
        .collect();
    let walls = [4, 15, 40, 116];
    for i in walls {
        grid.set_wall(cells[i], true).unwrap();
    }
    let stamps = [
        (14, 4, 3.0),
        (19, 5, 7.0),
        (31, 2, 0.75),
        (116, 2, 2.0),
        (156, 0, 1e-30),
        (176, 0, f32::MIN_POSITIVE),
        (178, 0, f32::from_bits(0x0080_0001)),
    ];
    let before = grid.revision();
    grid.splat_stamps_batch(0, &stamps.map(|(i, r, v)| (cells[i], r, util(v))))
        .unwrap();
    assert_eq!(grid.revision().0, before.0 + 1);
    let mut values = [0.0f32; 192];
    for (i, v) in values.iter_mut().enumerate() {
        for (j, r, strength) in stamps {
            let dist = (i % 12).abs_diff(j % 12) + (i / 12).abs_diff(j / 12);
            if !walls.contains(&i) && i / 96 == j / 96 && dist <= usize::from(r) {
                *v += strength * (1.0 - dist as f32 * (1.0 / (1.0 + f32::from(r))));
            }
        }
    }
    let mut samples = vec![None; cells.len()];
    grid.sample_batch(0, &cells, &mut samples).unwrap();
    let bits = |v: f32| {
        if v.is_subnormal() || v == 0.0 {
            0
        } else {
            v.to_bits()
        }
    };
    for (i, &cell) in cells.iter().enumerate() {
        let s = samples[i].unwrap();
        assert_eq!(s.revision, grid.revision());
        assert_eq!(s.value.get().to_bits(), values[i].to_bits());
        let at = |dx: isize, dy: isize| {
            let x = (i % 12) as isize + dx;
            let y = (i / 12 % 8) as isize + dy;
            if !(0..12).contains(&x) || !(0..8).contains(&y) {
                return values[i];
            }
            let j = i / 96 * 96 + y as usize * 12 + x as usize;
            if walls.contains(&j) {
                values[i]
            } else {
                values[j]
            }
        };
        let expected =
            (!walls.contains(&i)).then(|| (bits(at(1, 0) - at(-1, 0)), bits(at(0, 1) - at(0, -1))));
        assert_eq!(
            grid.sample_gradient(0, cell)
                .map(|(x, y)| (x.to_bits(), y.to_bits())),
            expected,
            "cell {i}"
        );
    }
    assert_eq!(grid.sample_gradient(0, cells[157]).unwrap().0, -1e-30);
    assert_eq!(grid.sample_gradient(0, cells[177]).unwrap().0.to_bits(), 0);
    let saved = samples.clone();
    assert_eq!(
        grid.sample_batch(1, &cells, &mut samples[..191]),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(samples, saved);
}

#[test]
fn stamp_pool_exhaustion_is_atomic() {
    let _fp = DeterministicFpGuard::enter();
    let mut cfg = grid_config();
    cfg.tile_pool_pages = cfg.min_tile_pool_pages().unwrap() + 1;
    let mut g = ChunkedGridField::new_owned(cfg).unwrap();
    let mut snap = g.alloc_snapshot();
    g.capture(&mut snap).unwrap();
    let stamp = |x| (g.local_to_cell(0, 1, x).unwrap(), 0, util(3.0));
    let stamps = [stamp(1), stamp(5)];
    let before = (g.canonical_digest(), g.revision(), g.free_pages());
    assert_eq!(
        g.splat_stamps_batch(0, &stamps),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!((g.canonical_digest(), g.revision(), g.free_pages()), before);
    g.splat_stamps_batch(0, &stamps[..1]).unwrap();
    g.recycle(&mut snap).unwrap();
}

// Author each axis once, with separate scalar and runtime representations.
fn rules() -> (CompiledCrowdConfig<'static>, RefCrowdWorld) {
    let (y0, y1) = (NormalizedScore::ZERO, NormalizedScore::ONE);
    let lut = [0.0, 0.125, 0.8, 1.0];
    let ramp = (
        ResponseCurve::identity(),
        RefCurve::Linear { y0: 0.0, y1: 1.0 },
    );
    let curves = [
        ramp.clone(),
        ramp,
        (
            ResponseCurve::Smoothstep { y0, y1 },
            RefCurve::Smoothstep { y0: 0.0, y1: 1.0 },
        ),
        (
            ResponseCurve::polynomial(3),
            RefCurve::Polynomial {
                exponent: 3,
                y0: 0.0,
                y1: 1.0,
            },
        ),
        (
            ResponseCurve::Step {
                threshold: score(0.5),
                below: y0,
                above: y1,
            },
            RefCurve::Step {
                threshold: 0.5,
                below: 0.0,
                above: 1.0,
            },
        ),
        (
            ResponseCurve::RationalSigmoid { k: 3.0, y0, y1 },
            RefCurve::RationalSigmoid {
                k: 3.0,
                y0: 0.0,
                y1: 1.0,
            },
        ),
        (
            ResponseCurve::BakedLut { offset: 0, len: 4 },
            RefCurve::BakedLut(lut.to_vec()),
        ),
        (
            ResponseCurve::RationalSigmoid { k: 0.0, y0, y1 },
            RefCurve::RationalSigmoid {
                k: 0.0,
                y0: 0.0,
                y1: 1.0,
            },
        ),
    ];
    let mut model = RefCrowdWorld {
        archetypes: vec![vec![3, 2, 1, 0], vec![0, 3]],
        ..Default::default()
    };
    let mut spec = OwnedCrowdConfigSpec {
        archetypes: vec![],
        archetype_actions: vec![],
        actions: vec![],
        considerations: vec![],
        lut_table: lut.map(score).to_vec(),
    };
    for (i, ids) in model.archetypes.iter().enumerate() {
        spec.archetypes.push(CrowdArchetypeDef {
            id: CrowdArchetypeId(i as u16),
            actions: IndexRange::new(spec.archetype_actions.len() as u32, ids.len() as u32),
        });
        spec.archetype_actions
            .extend(ids.iter().copied().map(CrowdActionId));
    }
    for (i, (aggregation, fold)) in [
        (Aggregation::Product, RefAgg::Product),
        (Aggregation::CompensatedProduct, RefAgg::CompensatedProduct),
        (Aggregation::Minimum, RefAgg::Minimum),
        (Aggregation::Product, RefAgg::Product),
    ]
    .into_iter()
    .enumerate()
    {
        let priority = [2, 2, 4, 1][i];
        let weight = [1.0, 1.0, 1.5, 1.25][i];
        let mut axes = vec![];
        for (key, (curve, shape)) in curves.iter().enumerate().skip(2 * i).take(2) {
            let (lo, hi) = if key == 2 { (0.125, 0.875) } else { (0.0, 1.0) };
            spec.considerations.push(CrowdConsideration {
                input: InputKey(key as u16),
                curve: *curve,
                domain_min: score(lo),
                domain_max: score(hi),
            });
            axes.push(RefConsideration {
                source: RefInputSource::Agent(key as u16),
                curve: shape.clone(),
                domain_min: lo,
                domain_max: hi,
            });
        }
        model.actions.push(RefCrowdAction {
            priority,
            axes,
            aggregation: fold,
            weight,
            hysteresis_mul: 1.125,
            hysteresis_add: 0.0625,
            min_commit_ticks: 3,
            cooldown_ticks: 2,
        });
        spec.actions.push(CrowdActionDef {
            id: CrowdActionId(i as u16),
            priority,
            aggregation,
            weight: util(weight),
            hysteresis_multiplier: util(1.125),
            hysteresis_additive: util(0.0625),
            min_commit_ticks: TickDelta(3),
            cooldown_ticks: TickDelta(2),
            considerations: IndexRange::new((2 * i) as u32, 2),
        });
    }
    (CompiledCrowdConfig::bind_owned(spec).unwrap(), model)
}

fn crowd(n: usize, history: usize) -> CrowdWorld<'static> {
    CrowdWorld::new_shared(Arc::new(rules().0), CrowdWorldConfig::new(n, 10, history)).unwrap()
}

fn group(g: RefCrowdGroup) -> CrowdGroup {
    match g {
        RefCrowdGroup::Independent => CrowdGroup::Independent,
        RefCrowdGroup::Regiment(id) => CrowdGroup::Regiment(AgentId(id)),
    }
}

fn order(action: u16, priority: u16, value: f32) -> CrowdGroupOrder {
    CrowdGroupOrder {
        action: CrowdActionId(action),
        priority,
        utility: util(value),
    }
}

fn crowd_bytes(w: &CrowdWorld<'_>) -> Vec<u8> {
    let mut b = vec![0; crowd_checkpoint_len(w).unwrap()];
    assert_eq!(encode_crowd_checkpoint(w, &mut b).unwrap(), b.len());
    b
}

struct Inputs(u64);

impl Inputs {
    fn raw(&self, id: u64, key: u16) -> f32 {
        // A tie, a locked challenge, preemption, cooldown, then a product veto.
        if id == 0 && self.0 <= 5 {
            return match (self.0, key) {
                (0, 0..=3) | (1, 1..=3) | (2, 4..=5) | (3, 0..=1) | (5, 0..=1) => 1.0,
                (1, 0) => 0.1,
                (3, 4) => 0.5,
                (3, 5) => 0.1,
                (4, 0..=1) => 1e-20,
                _ => 0.0,
            };
        }
        if id == 1 && self.0 <= 4 {
            return match key {
                0 => 0.875,
                1 => 1.0,
                2 | 3 if self.0 >= 3 => 1.0,
                _ => 0.0,
            };
        }
        let x = (id * 37 + self.0 * 13 + u64::from(key) * 29) % 101;
        match x {
            0 => -0.0,
            1 => f32::from_bits(1),
            2 => 1e-30,
            _ => x as f32 / 100.0,
        }
    }
}

impl CrowdWorldView for Inputs {
    fn read_unit_input(
        &self,
        id: CrowdUnitId,
        _: CrowdGroup,
        k: InputKey,
    ) -> Result<NormalizedScore, CrowdError> {
        Ok(score(self.raw(id.0, k.0)))
    }
}

fn compare_units(w: &CrowdWorld<'_>, m: &RefCrowdWorld, t: u64) {
    assert_eq!(w.live_count(), m.units.len());
    for (u, r) in w.units_by_id().zip(m.units.values()) {
        assert_eq!(
            u,
            CrowdUnitState {
                id: CrowdUnitId(r.id),
                group: group(r.group),
                archetype: CrowdArchetypeId(r.archetype),
                active_action: r.active_action.map(CrowdActionId),
                commit_until: Tick(r.commit_until),
                cooldown_until: Tick(r.cooldown_until),
                sleeping: r.sleeping
            },
            "tick {t}, unit {}",
            r.id
        );
    }
}

#[test]
fn mixed_page_thirty_frames_matching_every_soldier() {
    let _fp = DeterministicFpGuard::enter();
    let mut trace = vec![];
    for mode in [
        SimdMode::Scalar4,
        SimdMode::Wide4,
        SimdMode::Auto,
        #[cfg(target_arch = "x86_64")]
        SimdMode::Avx2,
    ] {
        let (config, mut model) = rules();
        let mut w =
            CrowdWorld::new_shared(Arc::new(config), CrowdWorldConfig::new(17, 2, 1)).unwrap();
        let mut out = w.alloc_batch_output(1);
        for id in 0..17 {
            let g = match id {
                0..=8 => RefCrowdGroup::Independent,
                9..=12 => RefCrowdGroup::Regiment(0),
                _ => RefCrowdGroup::Regiment(5),
            };
            let a = u16::from(id >= 12);
            model.spawn(id, g, a);
            w.spawn_unit(CrowdUnitId(id), group(g), CrowdArchetypeId(a))
                .unwrap();
        }
        for t in 0..30 {
            for reg in [0, 5] {
                if (t + reg) % 4 == 0 {
                    model.clear_group_order(reg);
                    w.clear_group_order(AgentId(reg));
                } else {
                    let action = ((reg + t) % 4) as u16;
                    let priority = (t % 6) as u16;
                    let value = if t % 3 == 0 { 0.4 } else { 2.0 };
                    model.set_group_order(
                        reg,
                        RefGroupOrder {
                            action,
                            priority,
                            utility: value,
                        },
                    );
                    w.set_group_order(AgentId(reg), order(action, priority, value))
                        .unwrap();
                }
            }
            if t == 6 || t == 11 {
                model.set_sleep(10, t == 6);
                w.set_unit_sleep(CrowdUnitId(10), t == 6).unwrap();
            }
            if t == 13 {
                model.despawn(15);
                w.despawn_unit(CrowdUnitId(15)).unwrap();
            }
            if t == 16 {
                model.spawn(42, RefCrowdGroup::Independent, 1);
                w.spawn_unit(
                    CrowdUnitId(42),
                    CrowdGroup::Independent,
                    CrowdArchetypeId(1),
                )
                .unwrap();
            }
            if t == 20 {
                model.set_group(2, RefCrowdGroup::Regiment(0));
                w.set_unit_group(CrowdUnitId(2), CrowdGroup::Regiment(AgentId(0)))
                    .unwrap();
            }
            let input = Inputs(t);
            let expected = model.tick_decisions(t, |id, _, key| input.raw(id, key));
            let report = w.tick_all(&input, Tick(t), mode, &mut out).unwrap();
            assert_eq!(report.changed_units, expected.len());
            let mut transitions = out.transitions().collect::<Vec<_>>();
            transitions.sort_by_key(|d| d.unit);
            assert_eq!(transitions.len(), expected.len());
            for (d, r) in transitions.iter().zip(expected) {
                assert_eq!(
                    (d.unit, d.group, d.previous, d.current),
                    (
                        CrowdUnitId(r.unit),
                        group(r.group),
                        r.previous.map(CrowdActionId),
                        r.current.map(CrowdActionId)
                    )
                );
            }
            assert_eq!(
                report.evaluated_units,
                model.units.values().filter(|u| !u.sleeping).count()
            );
            compare_units(&w, &model, t);
            if t <= 5 {
                assert_eq!(
                    model.units[&0].active_action,
                    [Some(0), Some(0), Some(2), Some(2), None, None][t as usize]
                );
            }
            if t == 3 {
                assert_eq!(model.units[&1].active_action, Some(0));
                assert_eq!(model.units[&1].commit_until, 3);
            }
            if mode == SimdMode::Scalar4 {
                trace.push(w.canonical_digest());
            } else {
                assert_eq!(w.canonical_digest(), trace[t as usize]);
            }
        }
    }
}

struct Axes([f32; 8]);

impl CrowdWorldView for Axes {
    fn read_unit_input(
        &self,
        _: CrowdUnitId,
        _: CrowdGroup,
        key: InputKey,
    ) -> Result<NormalizedScore, CrowdError> {
        Ok(score(self.0[usize::from(key.0)]))
    }
}

#[test]
fn group_cadences_match_scalar_evaluation_through_the_tick_boundary() {
    let _fp = DeterministicFpGuard::enter();
    let (config, mut model) = rules();
    let mut w = CrowdWorld::new_shared(Arc::new(config), CrowdWorldConfig::new(4, 2, 0)).unwrap();
    let mut out = w.alloc_batch_output(1);
    let regiment = RefCrowdGroup::Regiment(0);
    let independent = RefCrowdGroup::Independent;
    for (g, phase) in [(regiment, 1), (independent, 0)] {
        model.set_group_cadence(g, 3, phase);
        w.set_group_cadence(group(g), CrowdGroupCadence { period: 3, phase })
            .unwrap();
    }
    // Different group sizes distinguish which schedule fired even without a transition.
    for (id, g) in [
        (0, regiment),
        (1, independent),
        (2, independent),
        (3, RefCrowdGroup::Regiment(5)),
    ] {
        model.spawn(id, g, 0);
        w.spawn_unit(CrowdUnitId(id), group(g), CrowdArchetypeId(0))
            .unwrap();
    }

    for t in (0..9).chain(u64::MAX - 4..=u64::MAX) {
        // Veto every action at tick 4. Off-phase units keep their incumbent.
        // Keep winners stable near MAX so all deadlines remain representable.
        let inputs = Axes([if t == 4 { 0.0 } else { 1.0 }; 8]);
        let mut evaluated = [false; 4];
        let changed = model.tick(t, |id, _, key| {
            evaluated[id as usize] = true;
            inputs.0[usize::from(key)]
        });
        let phase_one = matches!(t, 1 | 4 | 7) || t == u64::MAX - 2;
        let phase_zero = matches!(t, 0 | 3 | 6 | u64::MAX) || t == u64::MAX - 3;
        assert_eq!(
            evaluated,
            [phase_one, phase_zero, phase_zero, true],
            "tick {t}"
        );

        if t == u64::MAX {
            // The scalar schedule is defined here, but the runtime cannot advance min_next_tick.
            let before = w.canonical_digest();
            let result = w.tick_all(&inputs, Tick(t), SimdMode::Auto, &mut out);
            assert_eq!(result.unwrap_err(), CrowdError::InvalidState);
            assert_eq!(w.min_next_tick(), Tick(u64::MAX));
            assert_eq!(w.canonical_digest(), before);
        } else {
            let report = w
                .tick_all(&inputs, Tick(t), SimdMode::Auto, &mut out)
                .unwrap();
            assert_eq!(
                report.evaluated_units,
                evaluated.into_iter().filter(|&v| v).count(),
                "tick {t}"
            );
            assert_eq!(report.changed_units, changed, "tick {t}");
        }
        compare_units(&w, &model, t);
    }
}

#[test]
fn local_scores_bracketed_by_projected_orders_one_ulp_apart() {
    let _fp = DeterministicFpGuard::enter();
    // The public state exposes only the winner. Orders just above and below
    // the scalar score make even a single rounding error observable.
    for (id, pair) in [
        (0, [0.71, 0.93]),
        (1, [0.67, 0.89]),
        (2, [0.5, 0.43]),
        (3, [0.78, 0.71]),
        (3, [0.6, 1e-30]),
    ] {
        let mut input = Axes([0.0; 8]);
        input.0[id * 2..id * 2 + 2].copy_from_slice(&pair);
        let rival = u16::from(id == 0);
        for incumbent in [false, true] {
            let (config, mut model) = rules();
            let a = &model.actions[id];
            let value = a.score(incumbent, |k| input.0[usize::from(k)]);
            assert!(value.is_normal());
            let cases = [
                (value.next_down(), a.priority + 1, id as u16),
                (value, a.priority - 1, id as u16),
                (value, a.priority + 1, rival),
                (value.next_up(), a.priority - 1, rival),
                (
                    value,
                    a.priority,
                    if incumbent || id == 0 {
                        id as u16
                    } else {
                        rival
                    },
                ),
            ];
            let mut w =
                CrowdWorld::new_shared(Arc::new(config), CrowdWorldConfig::new(5, 5, 0)).unwrap();
            let mut out = w.alloc_batch_output(1);
            for i in 0..5 {
                model.spawn(i, RefCrowdGroup::Regiment(i), 0);
                w.spawn_unit(
                    CrowdUnitId(i),
                    CrowdGroup::Regiment(AgentId(i)),
                    CrowdArchetypeId(0),
                )
                .unwrap();
            }
            if incumbent {
                model.tick(0, |_, _, k| input.0[usize::from(k)]);
                w.tick_all(&input, Tick(0), SimdMode::Auto, &mut out)
                    .unwrap();
                compare_units(&w, &model, 0);
            }
            for (i, (utility, priority, _)) in cases.into_iter().enumerate() {
                model.set_group_order(
                    i as u64,
                    RefGroupOrder {
                        action: rival,
                        priority,
                        utility,
                    },
                );
                w.set_group_order(AgentId(i as u64), order(rival, priority, utility))
                    .unwrap();
            }
            model.tick(3, |_, _, k| input.0[usize::from(k)]);
            w.tick_all(&input, Tick(3), SimdMode::Auto, &mut out)
                .unwrap();
            compare_units(&w, &model, 3);
            for (u, (_, _, expected)) in w.units_by_id().zip(cases) {
                assert_eq!(u.active_action, Some(CrowdActionId(expected)));
            }
        }
    }
}

#[test]
fn veto_and_projected_renewal_do_not_receive_incumbent_bonuses() {
    let _fp = DeterministicFpGuard::enter();
    let mut w = crowd(2, 1);
    let mut m = rules().1;
    for i in 0..2 {
        m.spawn(i, RefCrowdGroup::Regiment(i), 0);
        w.spawn_unit(
            CrowdUnitId(i),
            CrowdGroup::Regiment(AgentId(i)),
            CrowdArchetypeId(0),
        )
        .unwrap();
    }
    let mut out = w.alloc_batch_output(1);
    for (t, input) in [
        (0, Axes([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
        (3, Axes([1e-20, 1e-20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
        (4, Axes([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])),
    ] {
        if t == 3 {
            // An order at 0.9 would beat 1.0 if hysteresis were applied twice.
            w.set_group_order(AgentId(1), order(0, 2, 0.9)).unwrap();
            m.set_group_order(
                1,
                RefGroupOrder {
                    action: 0,
                    priority: 2,
                    utility: 0.9,
                },
            );
        }
        m.tick(t, |_, _, k| input.0[usize::from(k)]);
        w.tick_all(&input, Tick(t), SimdMode::Auto, &mut out)
            .unwrap();
        compare_units(&w, &m, t);
        if t == 3 {
            assert_eq!(m.units[&0].active_action, None);
            assert_eq!(m.units[&1].active_action, Some(0));
        }
    }
    assert_eq!(m.units[&0].active_action, None);
    assert_eq!(m.units[&1].active_action, Some(1));
}

fn populate(w: &mut CrowdWorld<'_>, n: u64) {
    let units: Vec<_> = (0..n)
        .map(|i| {
            (
                CrowdUnitId(i),
                CrowdGroup::Regiment(AgentId(i / 17 % 10)),
                CrowdArchetypeId((i / 31 % 2) as u16),
            )
        })
        .collect();
    assert_eq!(w.spawn_units(&units), Ok(n as usize));
}

#[test]
fn worker_counts_and_reversed_submission_are_wire_identical() {
    let _fp = DeterministicFpGuard::enter();
    let mut baseline = vec![];
    for workers in [1, 2, 4, 8, 16] {
        for reverse in [false, true] {
            let mut w = crowd(4096, 1);
            populate(&mut w, 4096);
            for t in 0..3 {
                w.set_group_order(AgentId(0), order(t as u16, 6, 2.0))
                    .unwrap();
                let plan = w.plan_tick(Tick(t)).unwrap();
                let mut batches: Vec<_> = (0..workers)
                    .map(|i| w.alloc_batch_output(plan.worker_range(i, workers).len()))
                    .collect();
                #[cfg(not(target_arch = "wasm32"))]
                std::thread::scope(|scope| {
                    let world = &w;
                    for (i, b) in batches.iter_mut().enumerate() {
                        scope.spawn(move || {
                            let _fp = DeterministicFpGuard::enter();
                            world
                                .run_batch(
                                    &plan,
                                    plan.worker_range(i, workers),
                                    &Inputs(t),
                                    SimdMode::Auto,
                                    b,
                                )
                                .unwrap();
                        });
                    }
                });
                #[cfg(target_arch = "wasm32")]
                for (i, b) in batches.iter_mut().enumerate() {
                    w.run_batch(
                        &plan,
                        plan.worker_range(i, workers),
                        &Inputs(t),
                        SimdMode::Auto,
                        b,
                    )
                    .unwrap();
                }
                if reverse {
                    batches.reverse();
                }
                let p = w.prepare_commit(&plan, &batches).unwrap();
                assert_eq!(w.publish_commit(p, &batches).evaluated_units, 4096);
                let result = (w.canonical_digest(), crowd_bytes(&w));
                if workers == 1 && !reverse {
                    baseline.push(result);
                } else {
                    assert_eq!(result, baseline[t as usize]);
                }
            }
        }
    }
}

fn casualties(scattered: bool, n: u64) -> Vec<u64> {
    (0..500)
        .map(|i| if scattered { (i * 1031) % n } else { 256 + i })
        .collect()
}

#[test]
fn retained_crowd_casualties_never_copy_unit_pages() {
    let _fp = DeterministicFpGuard::enter();
    for scattered in [true, false] {
        let (mut w, mut seq) = (crowd(4096, 2), crowd(4096, 2));
        for c in [&mut w, &mut seq] {
            populate(c, 4096);
            c.set_unit_sleep(CrowdUnitId(300), true).unwrap();
            let mut out = c.alloc_batch_output(16);
            c.tick_all(&Inputs(0), Tick(0), SimdMode::Auto, &mut out)
                .unwrap();
        }
        let mut snap = w.alloc_snapshot();
        w.capture(&mut snap).unwrap();
        let before = w.canonical_digest();
        let free = w.free_pages();
        for end in [7, 4096] {
            assert_eq!(
                w.despawn_units(&[CrowdUnitId(7), CrowdUnitId(end)]),
                Err(CrowdError::InvalidInput)
            );
            assert_eq!(w.canonical_digest(), before);
            assert_eq!(w.free_pages(), free);
        }
        let ids: Vec<_> = casualties(scattered, 4096)
            .into_iter()
            .map(CrowdUnitId)
            .collect();
        assert_eq!(w.despawn_units(&ids), Ok(500));
        assert_eq!(w.free_pages(), free);
        for id in ids {
            seq.despawn_unit(id).unwrap();
            assert!(w.unit_state(id).is_none());
        }
        assert_eq!(w.canonical_digest(), seq.canonical_digest());
        assert_eq!(crowd_bytes(&w), crowd_bytes(&seq));
        let p = w.prepare_restore(&snap).unwrap();
        w.publish_restore(p);
        assert_eq!(w.canonical_digest(), before);
        w.recycle(&mut snap).unwrap();
    }
}

#[test]
fn eight_frame_rewind_replays_and_reclaims_every_page() {
    let _fp = DeterministicFpGuard::enter();
    let mut w = crowd(1024, 13);
    populate(&mut w, 1024);
    let free = w.free_pages();
    let mut out = w.alloc_batch_output(4);
    let mut advance = |w: &mut CrowdWorld<'_>, t| {
        w.set_group_order(AgentId(3), order((t % 4) as u16, 10, 3.0))
            .unwrap();
        w.tick_all(&Inputs(t), Tick(t), SimdMode::Auto, &mut out)
            .unwrap();
    };
    let mut frames = vec![];
    for t in 0..12 {
        advance(&mut w, t);
        let mut snap = w.alloc_snapshot();
        w.capture_with_digest(&mut snap).unwrap();
        frames.push(snap);
    }
    let token = w.prepare_restore(&frames[3]).unwrap();
    w.publish_restore(token);
    assert_eq!(Some(w.canonical_digest()), frames[3].canonical_digest());
    for (t, frame) in (4..12).zip(&frames[4..]) {
        advance(&mut w, t);
        assert_eq!(Some(w.canonical_digest()), frame.canonical_digest());
    }
    assert!(w.free_pages() < free);
    for frame in &mut frames {
        w.recycle(frame).unwrap();
    }
    assert_eq!(w.free_pages(), free);
}

fn config_bytes(c: &CompiledCrowdConfig<'_>) -> Vec<u8> {
    let mut b = vec![0; crowd_config_payload_len(c).unwrap()];
    assert_eq!(encode_crowd_config_payload(c, &mut b).unwrap(), b.len());
    b
}

// Repair the digest after structural mutations so checksum validation alone cannot pass.
fn reseal_state(bytes: &mut [u8], orders: usize) {
    let mut h = krisix::snapshot::CanonicalHasher::new(b"crowd.state.v1");
    for field in [
        &bytes[..32],
        &bytes[64..72],
        &bytes[72..76],
        &bytes[76..80],
        &bytes[80..84],
    ] {
        h.update(field);
    }
    let (groups, units) = bytes[84..].split_at(orders * 16);
    for record in groups.as_chunks::<16>().0 {
        h.update(record);
    }
    for record in units.as_chunks::<39>().0 {
        h.update(record);
    }
    bytes[32..64].copy_from_slice(&h.finalize());
}

#[test]
fn crowd_config_and_state_wire_validation() {
    let _fp = DeterministicFpGuard::enter();
    let mut w = crowd(17, 1);
    let bytes = config_bytes(w.compiled_config());
    let config = decode_crowd_config_owned(&bytes).unwrap();
    assert_eq!(config_bytes(&config), bytes);
    for b in malformed(&bytes, &[0, bytes.len() - 1]) {
        assert!(decode_crowd_config_owned(&b).is_err());
    }
    populate(&mut w, 16);
    w.set_unit_group(CrowdUnitId(0), CrowdGroup::Independent)
        .unwrap();
    w.set_unit_sleep(CrowdUnitId(0), true).unwrap();
    for id in [5, 0] {
        w.set_group_order(AgentId(id), order(0, 3, 2.0)).unwrap();
    }
    let mut out = w.alloc_batch_output(1);
    w.tick_all(&Inputs(0), Tick(0), SimdMode::Auto, &mut out)
        .unwrap();
    let good = crowd_bytes(&w);
    let mut recv =
        CrowdWorld::new_shared(Arc::new(config), CrowdWorldConfig::new(32, 2, 1)).unwrap();
    let valid = prepare_crowd_wire_restore(&recv, &good).unwrap();
    publish_crowd_wire_restore(&mut recv, valid);
    assert_eq!(recv.canonical_digest(), w.canonical_digest());
    assert_eq!(crowd_bytes(&recv), good);
    for b in malformed(&good, &[0, 32]) {
        assert!(prepare_crowd_wire_restore(&recv, &b).is_err());
    }
    let mut control = good.clone();
    reseal_state(&mut control, 2);
    assert_eq!(control, good);
    let first = 84 + 2 * 16;
    // Descending regiment IDs, descending soldier IDs and nonzero absent payloads.
    for offset in [84, first, first + 9, first + 21] {
        let mut bad = good.clone();
        assert_eq!(bad[offset], 0);
        bad[offset] = if offset == first + 21 { 1 } else { 42 };
        reseal_state(&mut bad, 2);
        assert_eq!(
            prepare_crowd_wire_restore(&recv, &bad).unwrap_err(),
            CrowdError::RestoreFailed
        );
    }
    assert_eq!(crowd_bytes(&recv), good);
    for (units, orders) in [(15, 2), (16, 1)] {
        let small =
            CrowdWorld::new_shared(Arc::new(rules().0), CrowdWorldConfig::new(units, orders, 1))
                .unwrap();
        assert_eq!(
            prepare_crowd_wire_restore(&small, &good).unwrap_err(),
            CrowdError::CapacityExceeded
        );
    }
}

fn kernel<'a>(brain: &'a CompiledBrain<'a>, count: usize) -> Kernel<'a, 'static> {
    let mut k = Kernel::new_owned(brain, KernelConfig::for_brain(brain, count, count)).unwrap();
    for id in 0..count {
        k.spawn_agent(AgentId(id as u64), PhaseSlot(id as u32))
            .unwrap();
    }
    k
}

fn prepare_kernel(
    k: &mut Kernel<'_, '_>,
    view: &impl WorldView,
    now: Tick,
    out: &mut [BatchOutput<'_>; 1],
) -> PreparedCommit {
    let plan = k.plan_tick(view, now, u32::MAX, false).unwrap();
    k.run_batch(
        &plan,
        0..plan.work_count,
        view,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut out[0],
    )
    .unwrap();
    k.prepare_commit(&plan, out).unwrap()
}

struct Full;

impl WorldView for Full {
    fn read_input(
        &self,
        _: AgentId,
        _: TargetKey,
        _: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        Ok(NormalizedScore::ONE)
    }
}

#[test]
fn kernel_casualties_release_executions_and_leases_but_keep_feedback() {
    let _fp = DeterministicFpGuard::enter();
    const N: usize = 1024;
    let mut b = BrainBuilder::new(1, 1);
    let pool = b.add_quota_pool("mounts", N as u32, krisix::brain::QuotaKeying::Global);
    let scope = b.add_scope("battle", None, UnhandledCompletionPolicy::Stay);
    let a = b.add_action(
        "charge",
        ActionDraft::new(ChannelId(0))
            .quota(pool, TickDelta(4))
            .max_duration(TickDelta(5))
            .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
    );
    b.scope_action(scope, a);
    let brain = b.build().unwrap().brain;
    for scattered in [true, false] {
        let ids: Vec<_> = casualties(scattered, N as u64)
            .into_iter()
            .map(AgentId)
            .collect();
        let survivor = (0..N as u64)
            .map(AgentId)
            .find(|id| !ids.contains(id))
            .unwrap();
        let (mut batch, mut seq) = (kernel(&brain, N), kernel(&brain, N));
        for k in [&mut batch, &mut seq] {
            let mut out = [k.alloc_batch_output(false)];
            let p = prepare_kernel(k, &Full, Tick(0), &mut out);
            k.publish_commit(p, &mut NoopTrace, None);
            assert_eq!(k.live_leases(), N);
            assert_eq!(k.committed_slots().len(), N);
            for id in [ids[0], survivor] {
                let key = k
                    .active_execution(id, ChannelId(0))
                    .unwrap()
                    .feedback_key(id, ChannelId(0));
                k.push_feedback(ActionFeedback {
                    key,
                    status: TaskStatus::Success,
                })
                .unwrap();
            }
        }
        let before = batch.canonical_digest();
        for invalid in [ids[0], AgentId(N as u64)] {
            assert_eq!(
                batch.despawn_agents(&[ids[0], ids[1], invalid]),
                Err(KrisixError::InvalidInput)
            );
            assert_eq!(batch.canonical_digest(), before);
            assert_eq!(batch.pending_feedback_len(), 2);
        }
        assert_eq!(batch.despawn_agents(&ids), Ok(500));
        for id in ids {
            seq.despawn_agent(id).unwrap();
            assert!(batch.active_execution(id, ChannelId(0)).is_none());
        }
        assert_eq!(batch.live_agents(), N - 500);
        assert_eq!(batch.live_leases(), N - 500);
        assert_eq!(batch.pending_feedback_len(), 2);
        assert_eq!(batch.committed_slots(), seq.committed_slots());
        assert!(batch.active_leases().eq(seq.active_leases()));
        assert_eq!(batch.canonical_digest(), seq.canonical_digest());
        for t in 1..=6 {
            for k in [&mut batch, &mut seq] {
                let mut out = [k.alloc_batch_output(false)];
                let p = prepare_kernel(k, &Full, Tick(t), &mut out);
                let report = k.publish_commit(p, &mut NoopTrace, None);
                assert_eq!(report.stale_feedback_count, u32::from(t == 1));
                assert_eq!(k.pending_feedback_len(), 0);
            }
            assert_eq!(batch.canonical_digest(), seq.canonical_digest());
        }
    }
}

struct Battle<'a> {
    kernel: Kernel<'a, 'static>,
    grid: ChunkedGridField<'static>,
    graph: TacticalGraphField<'static>,
    eqs: EqsPool<'static>,
    flow: FlowField<'static>,
    planner: HtnPlanner<'a, 'static>,
    soldiers: CrowdWorld<'static>,
}

struct Checkpoint {
    core: KrisixSnapshot<'static>,
    grid: GridSnapshot<'static>,
    graph: GraphSnapshot<'static>,
    eqs: EqsSnapshot<'static>,
    flow: FlowFieldSnapshot<'static>,
    planner: HtnSnapshot<'static>,
    soldiers: CrowdSnapshot<'static>,
}

struct Battlefield<'a> {
    grid: &'a ChunkedGridField<'static>,
    flow: &'a FlowField<'static>,
}

impl WorldView for Battlefield<'_> {
    fn read_input(
        &self,
        id: AgentId,
        target: TargetKey,
        k: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        assert_eq!(target, TargetKey::None);
        let cell = flow_key(self.flow, 1 + id.0 as usize);
        let value = match k.0 {
            0 => {
                let path = self.flow.sample_flow(cell).unwrap();
                assert!(matches!(path.next, FlowNext::Step(FlowDir::W)));
                1.0 / (1.0 + path.cost as f32 * 0.01)
            }
            1 => self.grid.sample(0, cell).unwrap().value.get(),
            _ => panic!("unexpected regiment input"),
        };
        NormalizedScore::try_new(value)
    }
}

struct MoraleAndThreat(u64);

impl CrowdWorldView for MoraleAndThreat {
    fn read_unit_input(
        &self,
        id: CrowdUnitId,
        _: CrowdGroup,
        k: InputKey,
    ) -> Result<NormalizedScore, CrowdError> {
        let threatened = (id.0 / 10 + self.0 / 3).is_multiple_of(7);
        Ok(score(match k.0 {
            0 => 0.25 + (id.0 % 5) as f32 * 0.1,
            1 => 1.0,
            4 | 5 if threatened => 1.0,
            _ => 0.0,
        }))
    }
}

impl Battle<'_> {
    fn digests(&self) -> [Digest; 7] {
        [
            self.kernel.canonical_digest(),
            self.grid.canonical_digest(),
            self.graph.canonical_digest(),
            self.eqs.canonical_digest(),
            self.flow.canonical_digest(),
            self.planner.canonical_digest(),
            self.soldiers.canonical_digest(),
        ]
    }

    fn checkpoint(&mut self) -> Checkpoint {
        let mut s = Checkpoint {
            core: self.kernel.alloc_snapshot(),
            grid: self.grid.alloc_snapshot(),
            graph: self.graph.alloc_snapshot(),
            eqs: self.eqs.alloc_snapshot(),
            flow: self.flow.alloc_snapshot(),
            planner: self.planner.alloc_snapshot(),
            soldiers: self.soldiers.alloc_snapshot(),
        };
        self.kernel.capture_with_digest(&mut s.core).unwrap();
        self.grid.capture_with_digest(&mut s.grid).unwrap();
        self.graph.capture(&mut s.graph).unwrap();
        self.eqs.capture(&mut s.eqs).unwrap();
        self.flow.capture(&mut s.flow).unwrap();
        self.planner.capture(&mut s.planner).unwrap();
        self.soldiers.capture(&mut s.soldiers).unwrap();
        s
    }

    fn restore(&mut self, s: &Checkpoint) -> Result<(), CrowdError> {
        // The final participant may reject the transaction after all six other checks.
        let core = self.kernel.prepare_restore(&s.core).unwrap();
        let grid = self.grid.prepare_restore(&s.grid).unwrap();
        let graph = self.graph.prepare_restore(&s.graph).unwrap();
        let eqs = self.eqs.prepare_restore(&s.eqs).unwrap();
        let flow = self.flow.prepare_restore(&s.flow).unwrap();
        let htn = self
            .planner
            .prepare_restore_with_kernel(&s.planner, &core)
            .unwrap();
        let crowd = self.soldiers.prepare_restore(&s.soldiers)?;
        self.kernel.publish_restore(core);
        self.grid.publish_restore(grid);
        self.graph.publish_restore(graph);
        self.eqs.publish_restore(eqs);
        self.flow.publish_restore(flow);
        self.planner.publish_restore(htn);
        self.soldiers.publish_restore(crowd);
        Ok(())
    }

    fn frame(&mut self, t: u64) {
        let now = Tick(t);
        let next = Tick(t + 1);
        for id in 0..10 {
            let cell = flow_key(&self.flow, 1 + id);
            let threat = if (id as u64 + t) % 2 == 1 { 1.0 } else { 0.05 };
            self.grid.set_cell(0, cell, util(threat)).unwrap();
        }
        self.grid.step_slice(now, u32::MAX, SimdMode::Auto).unwrap();
        self.graph.set_node_value(0, 0, util(t as f32)).unwrap();
        self.graph.set_node_value(0, 1, util(0.5)).unwrap();
        self.graph.step_slice(now, u32::MAX).unwrap();
        self.flow
            .set_traversal_cost(flow_key(&self.flow, 2), 1 + (t % 3) as u8)
            .unwrap();
        self.flow.step_slice(now, u32::MAX).unwrap();
        self.planner
            .set_fact(
                FactKey(0),
                FactValue::Integer(self.soldiers.live_count() as i32),
            )
            .unwrap();
        self.planner
            .begin_plan(
                TaskId(0),
                now,
                TickDelta(4),
                krisix_htn::planner::ReplanMode::Replace,
            )
            .unwrap();
        assert_eq!(self.planner.step_plan(now, 32).0, PlanOutcome::Ready);

        // EQS has no commit token. Stage a query in a separate pool, then use
        // its validated snapshot as this participant's publication token.
        let mut pending = self.eqs.alloc_snapshot();
        self.eqs.capture(&mut pending).unwrap();
        let mut queries = EqsPool::new_owned(1, 2).unwrap();
        queries.restore(&pending).unwrap();
        queries.cancel_agent_queries(AgentId(0));
        let q = queries
            .submit(
                EqsRequest {
                    query_tag: 0,
                    generator: Default::default(),
                    agent: AgentId(0),
                    top_k: 2,
                    timeout: TickDelta(4),
                    restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 1 },
                },
                self.graph.source_stamp(),
                now,
            )
            .unwrap();
        queries
            .step_queries(
                now,
                32,
                &self.graph,
                |_, target| self.graph.sample_target(0, target).map(|s| s.value),
                &mut [],
            )
            .unwrap();
        assert!(queries.ready_results(q, now).is_none());
        assert_eq!(queries.ready_results(q, next).unwrap().len(), 2);
        queries.capture(&mut pending).unwrap();

        let mut core_out = [self.kernel.alloc_batch_output(false)];
        let core = prepare_kernel(
            &mut self.kernel,
            &Battlefield {
                grid: &self.grid,
                flow: &self.flow,
            },
            now,
            &mut core_out,
        );
        let plan = self.soldiers.plan_tick(now).unwrap();
        let mut out = [self.soldiers.alloc_batch_output(plan.page_count)];
        self.soldiers
            .run_batch(
                &plan,
                0..plan.page_count,
                &MoraleAndThreat(t),
                SimdMode::Auto,
                &mut out[0],
            )
            .unwrap();
        let crowd = self.soldiers.prepare_commit(&plan, &out).unwrap();
        let grid = self.grid.prepare_commit(next).unwrap();
        let graph = self.graph.prepare_commit(next).unwrap();
        let flow = self.flow.prepare_commit(next).unwrap();
        let eqs = self.eqs.prepare_restore(&pending).unwrap();
        let htn = self
            .planner
            .prepare_commit(next, StepCommitOutcome::None)
            .unwrap();
        self.kernel.publish_commit(core, &mut NoopTrace, None);
        self.grid.publish_commit(grid);
        self.graph.publish_commit(graph);
        self.flow.publish_commit(flow);
        self.eqs.publish_restore(eqs);
        self.planner.publish_commit(htn);
        let report = self.soldiers.publish_commit(crowd, &out);
        assert_eq!(report.evaluated_units, self.soldiers.live_count());

        // Compare against the order present before projection. At tick two
        // regiment zero changes to advance while its soldiers still defend.
        if t == 1 {
            assert_eq!(
                self.soldiers
                    .unit_state(CrowdUnitId(10))
                    .unwrap()
                    .active_action,
                Some(CrowdActionId(0))
            );
        }
        if t == 2 {
            assert_eq!(
                self.soldiers.group_order(AgentId(0)).unwrap().action,
                CrowdActionId(1)
            );
            assert_eq!(
                self.soldiers
                    .unit_state(CrowdUnitId(10))
                    .unwrap()
                    .active_action,
                Some(CrowdActionId(1))
            );
            assert_eq!(
                self.soldiers
                    .unit_state(CrowdUnitId(0))
                    .unwrap()
                    .active_action,
                Some(CrowdActionId(2))
            );
        }
        for id in 0..10 {
            let regiment = AgentId(id);
            let exec = self
                .kernel
                .active_execution(regiment, ChannelId(0))
                .unwrap();
            assert_eq!(
                (exec.action, exec.target),
                (ActionId(((id + t) % 2) as u16), TargetKey::None)
            );
            self.soldiers
                .set_group_order(regiment, order(exec.action.0, 9, 1.25))
                .unwrap();
        }
    }
}

#[test]
fn seven_participant_battle_projection_atomic_restore_and_five_frame_replay() {
    let _fp = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(1, 1);
    let scope = b.add_scope("battle", None, UnhandledCompletionPolicy::Stay);
    for (i, name) in ["advance", "defend"].into_iter().enumerate() {
        let a = b.add_action(
            name,
            ActionDraft::new(ChannelId(0)).consideration(
                InputSource::Agent(InputKey(i as u16)),
                ResponseCurve::identity(),
            ),
        );
        b.scope_action(scope, a);
    }
    let brain = b.build().unwrap().brain;
    let mut h = HtnDomainBuilder::new();
    h.add_int_fact("strength", 1024);
    let root = h.add_compound("maneuver");
    let advance = h.add_primitive("advance", PrimitiveDraft::new(ActionId(0)));
    h.add_method(root, [], [advance]).unwrap();
    let built = h.build().unwrap();
    let domain = built.domain();
    let limits = PlannerLimits {
        max_depth: 6,
        max_frames: 16,
        max_facts: 8,
        max_expansions: 128,
        max_plan_steps: 8,
        max_undo_entries: 16,
    };
    let graph = TacticalGraphField::new_owned(
        GraphConfig {
            layer_params: Default::default(),
            layers: 1,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.5,
            decay: 0.1,
        },
        &[TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))],
        &[0, 1, 2],
        &[1, 0],
        &[score(1.0); 2],
    )
    .unwrap();
    let mut nav = flow(&siege(0), 0);
    nav.clear_portals().unwrap();
    nav.step_slice(Tick(0), u32::MAX).unwrap();
    let initial = nav.prepare_commit(Tick(1)).unwrap();
    assert!(nav.publish_commit(initial));
    let mut battle = Battle {
        kernel: kernel(&brain, 10),
        grid: ChunkedGridField::new_owned(grid_config()).unwrap(),
        graph,
        eqs: EqsPool::new_owned(1, 2).unwrap(),
        flow: nav,
        planner: HtnPlanner::new_owned(domain, limits, AgentId(0)).unwrap(),
        soldiers: crowd(1024, 3),
    };
    let units: Vec<_> = (0..1024)
        .map(|i| {
            (
                CrowdUnitId(i),
                CrowdGroup::Regiment(AgentId(i % 10)),
                CrowdArchetypeId(0),
            )
        })
        .collect();
    battle.soldiers.spawn_units(&units).unwrap();
    for t in 1..=4 {
        battle.frame(t);
    }
    let volley: Vec<_> = (0..128).map(|i| CrowdUnitId(i * 7)).collect();
    assert_eq!(battle.soldiers.despawn_units(&volley), Ok(128));
    let mut saved = battle.checkpoint();
    let original = battle.digests();
    let timeline: Vec<_> = (5..10)
        .map(|t| {
            battle.frame(t);
            battle.digests()
        })
        .collect();
    let live = battle.digests();
    for (i, hash) in live.iter().enumerate() {
        assert_ne!(*hash, original[i], "participant {i} never diverged");
    }
    let mut other = crowd(1024, 3);
    let mut foreign = other.alloc_snapshot();
    other.capture(&mut foreign).unwrap();
    core::mem::swap(&mut saved.soldiers, &mut foreign);
    assert_eq!(battle.restore(&saved), Err(CrowdError::RestoreFailed));
    assert_eq!(battle.digests(), live);
    core::mem::swap(&mut saved.soldiers, &mut foreign);
    other.recycle(&mut foreign).unwrap();
    battle.restore(&saved).unwrap();
    assert_eq!(battle.digests(), original);
    for (t, expected) in (5..10).zip(timeline) {
        battle.frame(t);
        assert_eq!(battle.digests(), expected, "tick {t}");
    }
    battle.grid.recycle(&mut saved.grid).unwrap();
    battle.flow.recycle(&mut saved.flow).unwrap();
    battle.soldiers.recycle(&mut saved.soldiers).unwrap();
}

#[test]
fn group_weights_bind_workers_and_veto_local_reads_without_scaling_orders() {
    let _fp = DeterministicFpGuard::enter();
    let config = rules().0;
    let zero = CrowdGroupWeightRow {
        group: CrowdGroup::Regiment(AgentId(0)),
        scales: &[UtilityValue::ZERO; 4],
    };
    let scale = [
        util(3.0),
        UtilityValue::ZERO,
        UtilityValue::ZERO,
        UtilityValue::ZERO,
    ];
    let boost = CrowdGroupWeightRow {
        group: CrowdGroup::Regiment(AgentId(1)),
        scales: &scale,
    };
    for bad in [
        [zero, zero],
        [boost, zero],
        [
            zero,
            CrowdGroupWeightRow {
                scales: &[],
                ..boost
            },
        ],
    ] {
        assert!(CrowdGroupWeightOverlay::new(&config, &bad).is_err());
    }
    let rows = [zero, boost];
    let overlay = CrowdGroupWeightOverlay::new(&config, &rows).unwrap();
    let other = CrowdGroupWeightOverlay::new(&config, &[]).unwrap();
    let mut changed = config.actions().to_vec();
    changed[0].weight = util(9.0);
    let foreign = CompiledCrowdConfig::bind(CrowdConfigSpec {
        actions: &changed,
        ..config.as_spec()
    })
    .unwrap();
    let wrong = CrowdGroupWeightOverlay::new(&foreign, &rows).unwrap();
    assert!(
        crowd(1, 1)
            .plan_tick_with_overlay(Tick(0), Some(&wrong))
            .is_err()
    );
    struct Check;
    impl CrowdWorldView for Check {
        fn read_unit_input(
            &self,
            _: CrowdUnitId,
            g: CrowdGroup,
            k: InputKey,
        ) -> Result<NormalizedScore, CrowdError> {
            assert_ne!(g, CrowdGroup::Regiment(AgentId(0)));
            if g == CrowdGroup::Regiment(AgentId(1)) {
                assert!(k.0 < 2);
            }
            Ok(NormalizedScore::ONE)
        }
    }
    let mut baseline = None;
    for workers in 1..=16 {
        let mut w = crowd(4096, 1);
        populate(&mut w, 4096);
        w.set_group_order(AgentId(0), order(2, 1, 0.1)).unwrap();
        w.set_group_order(AgentId(1), order(1, 2, 2.)).unwrap();
        let before = crowd_bytes(&w);
        let plan = w.plan_tick_with_overlay(Tick(0), Some(&overlay)).unwrap();
        assert_eq!(plan.overlay_hash(), Some(overlay.content_hash()));
        assert_eq!(crowd_bytes(&w), before);
        let mut batches = Vec::new();
        for i in (0..workers).rev() {
            let range = plan.worker_range(i, workers);
            let mut out = w.alloc_batch_output(range.len());
            assert!(
                w.run_batch(&plan, range.clone(), &Check, SimdMode::Auto, &mut out)
                    .is_err()
            );
            assert!(
                w.run_batch_with_overlay(
                    &plan,
                    range.clone(),
                    &Check,
                    SimdMode::Auto,
                    &mut out,
                    Some(&other)
                )
                .is_err()
            );
            w.run_batch_with_overlay(
                &plan,
                range,
                &Check,
                SimdMode::Auto,
                &mut out,
                Some(&overlay),
            )
            .unwrap();
            batches.push(out);
        }
        let prepared = w.prepare_commit(&plan, &batches).unwrap();
        w.publish_commit(prepared, &batches);
        assert_eq!(
            w.unit_state(CrowdUnitId(0)).unwrap().active_action,
            Some(CrowdActionId(2))
        );
        assert_eq!(
            w.unit_state(CrowdUnitId(17)).unwrap().active_action,
            Some(CrowdActionId(0))
        );
        let result = (w.canonical_digest(), crowd_bytes(&w));
        assert_eq!(baseline.get_or_insert_with(|| result.clone()), &result);
    }
}

#[test]
fn scaled_nonunit_weight_competes_with_unscaled_orders_across_chunks() {
    let _fp = DeterministicFpGuard::enter();
    let (config, mut model) = rules();
    let mut w = crowd(34, 1);
    let scales = [util(0.), util(0.), util(0.5), util(0.)];
    let groups = [RefCrowdGroup::Regiment(0), RefCrowdGroup::Regiment(1)];
    let rows = groups.map(|g| CrowdGroupWeightRow {
        group: group(g),
        scales: &scales,
    });
    let overlay = CrowdGroupWeightOverlay::new(&config, &rows).unwrap();
    let mut reference = std::collections::BTreeMap::new();
    for (id, utility) in [(0, 0.6), (1, 0.8)] {
        let g = RefCrowdGroup::Regiment(id);
        reference.insert(g, vec![0., 0., 0.5, 0.]);
        model.set_group_order(
            id,
            RefGroupOrder {
                action: 0,
                priority: 1,
                utility,
            },
        );
        w.set_group_order(AgentId(id), order(0, 1, utility))
            .unwrap();
        for unit in id * 17..id * 17 + 17 {
            model.spawn(unit, g, 0);
            w.spawn_unit(CrowdUnitId(unit), group(g), CrowdArchetypeId(0))
                .unwrap();
        }
    }
    model.tick_with_overlay(0, &reference, |_, _, key| {
        assert!(matches!(key, 4 | 5));
        1.0
    });
    let plan = w.plan_tick_with_overlay(Tick(0), Some(&overlay)).unwrap();
    let mut batches = [w.alloc_batch_output(1)];
    w.run_batch_with_overlay(
        &plan,
        plan.worker_range(0, 1),
        &Axes([1.; 8]),
        SimdMode::Auto,
        &mut batches[0],
        Some(&overlay),
    )
    .unwrap();
    let prepared = w.prepare_commit(&plan, &batches).unwrap();
    w.publish_commit(prepared, &batches);
    compare_units(&w, &model, 0);
    for unit in w.units_by_id() {
        assert_eq!(
            unit.active_action,
            Some(CrowdActionId(if unit.group == group(groups[0]) {
                2
            } else {
                0
            }))
        );
    }
}
