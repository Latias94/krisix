//! Structured fuzz harnesses for Wire v1 assets, checkpoints, deltas, diffs and stateful lifecycle.
//!
//! Each entrypoint accepts arbitrary untrusted bytes and enforces zero panics, fail-closed
//! rejection of hostile inputs, and structural/rollback invariants across all participating subsystems.
#![forbid(unsafe_code)]

use krisix::{
    brain::{
        ActionDeliveryPolicy, Aggregation, InputSource, QuotaKeying, ResponseCurve, SlotKey,
        SlotUpdate, SlotValue,
    },
    error::KrisixError,
    iaus::ScoringMode,
    identity::{
        ActionId, AgentId, CellKey, ChannelId, GroupId, InputKey, PhaseSlot, SlotId, TargetKey,
    },
    intent::{ActionFeedback, ResourceMask, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{Kernel, KernelConfig},
    scheduler::{AgentEvent, AgentInvalidation},
    score::{NormalizedScore, UtilityValue},
    snapshot::KrisixSnapshot,
    tick::{Tick, TickDelta},
    wire::{
        EnvelopeView, KRISIXBN_MAGIC, KRISIXCP_MAGIC, KRISIXDL_MAGIC, SectionFlags, SectionKind,
        SectionWriter, WireLimits, WireReader,
    },
    wire_codec::{
        CORE_SCHEMA_VERSION, apply_core_delta_into, core_delta_len, decode_brain_envelope_owned,
        decode_brain_payload_owned, decode_core_checkpoint_into, decode_snapshot_payload_into,
        encode_core_delta, encode_snapshot_payload, snapshot_payload_len,
    },
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_cook::{
    BundleExtras, DecodeOptions,
    builder::{ActionDraft, BrainBuilder, BuiltBrain},
    cook_brain, cook_bundle,
    crowd_builder::{BuiltCrowdConfig, CrowdActionDraft, CrowdConfigBuilder},
    decode_bundle,
    diff::{DiffOptions, diff_checkpoints},
    extract_debug_symbols,
    htn_builder::{BuiltHtnDomain, HtnDomainBuilder, MethodDraft, PrimitiveDraft},
    symbols::DebugSymbolTable,
};
use krisix_crowd::prelude::*;
use krisix_htn::{
    EffectType, PlannerLimits,
    domain::{FactCompareOp, FactCondition, FactEffect, FactEffectOp, TaskId},
    planner::{HtnPlanner, ReplanMode},
    wire_section::{
        HTN_SCHEMA_VERSION, decode_domain_payload_owned, decode_htn_checkpoint_into,
        decode_htn_planner_set_into, encode_htn_checkpoint, encode_htn_planner_set,
        htn_checkpoint_len, htn_planner_set_len,
    },
};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsGenerator, EqsPool, EqsRequest},
    flow::{FlowConfig, FlowField},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, GridConfig},
    wire_section::{
        SPATIAL_SCHEMA_VERSION, decode_eqs_checkpoint_into, decode_graph_checkpoint_into,
        decode_grid_config, encode_eqs_checkpoint, encode_flow_checkpoint_owned,
        encode_graph_checkpoint, encode_grid_checkpoint, encode_grid_delta, eqs_checkpoint_len,
        graph_checkpoint_len, grid_checkpoint_len, grid_delta_len, prepare_flow_wire_restore,
        prepare_grid_delta_restore, prepare_grid_wire_restore, publish_flow_wire_restore,
        publish_grid_delta_restore, publish_grid_wire_restore,
    },
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

const fn positioned(local_x: u16) -> TargetKey {
    TargetKey::positioned(
        CellKey {
            chunk_x: -2,
            chunk_y: 3,
            floor: 4,
            local_x,
            local_y: 6,
        },
        u64::MAX,
    )
}

struct FuzzWorld {
    seed: u64,
    tick: u64,
}

impl CrowdWorldView for FuzzWorld {
    fn read_unit_input(
        &self,
        _: CrowdUnitId,
        _: CrowdGroup,
        _: InputKey,
    ) -> Result<NormalizedScore, CrowdError> {
        Ok(NormalizedScore::ONE)
    }
}

impl WorldView for FuzzWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let tid = match target {
            TargetKey::Slot(SlotId(s)) => u64::from(s),
            TargetKey::Entity(e) => e,
            TargetKey::None => 0,
            TargetKey::Cell(_) | TargetKey::Positioned { .. } => {
                let mut h = krisix::snapshot::CanonicalHasher::new(b"fuzz.target");
                h.update_target_key(target);
                u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
            }
        };
        let mix = self.seed.wrapping_add(agent.0.wrapping_mul(31))
            ^ tid.wrapping_mul(17)
            ^ u64::from(input.0).wrapping_mul(13)
            ^ self.tick.wrapping_mul(7);
        NormalizedScore::try_new(((mix % 101) as f32) / 100.0)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static CANDS: [Candidate; 2] = [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
        ];
        CandidateBatch(&CANDS)
    }
}

/// Build the canonical small reference brain shared by the fuzz harnesses.
pub fn fuzz_brain() -> BuiltBrain {
    let mut b = BrainBuilder::new(2, 1);
    let pool = b.add_quota_pool("cover", 1, QuotaKeying::ByTargetSlot);
    b.add_transient_slot("count", SlotValue::Int(0));
    let enabled = b.add_persistent_slot("enabled", SlotValue::Bool(true));
    b.add_persistent_slot("aim", SlotValue::Target(positioned(1)));
    b.name_channel(ChannelId(0), "movement");
    b.name_resource_bit(0, "legs");
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let a0 = b.add_action(
        "cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .aggregation(Aggregation::CompensatedProduct)
            .quota(pool, TickDelta(3))
            .max_duration(TickDelta(4))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let a1 = b.add_action(
        "watch",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .consideration(enabled.as_input(), ResponseCurve::identity())
            .resources(ResourceMask(0b10))
            .consideration(
                InputSource::Agent(InputKey(1)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, a0);
    b.scope_action(root, a1);
    b.build().unwrap()
}

/// Target 1: Fuzz `KRISIXBN v1` envelope & section payloads (Core brain, Spatial config, HTN domain, Symbols).
pub fn fuzz_wire_krisixbn(data: &[u8]) {
    let _guard = DeterministicFpGuard::enter();
    let limits = WireLimits {
        max_bytes: 256 * 1024,
        max_sections: 32,
        max_section_bytes: 128 * 1024,
    };

    // 1. Direct envelope parsing (strict Core-only and full-support).
    let _ = EnvelopeView::parse_with_limits(data, &limits);
    if let Ok(view) = EnvelopeView::parse_with_support(data, &limits, |k, v| {
        matches!(
            (k, v),
            (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION)
                | (SectionKind::HTN_DOMAIN, HTN_SCHEMA_VERSION)
                | (SectionKind::CROWD_CONFIG, CROWD_SCHEMA_VERSION)
        )
    }) && view.header().magic == KRISIXBN_MAGIC
    {
        if let Some((_, p)) = view.section_entry(SectionKind::CORE) {
            let _ = decode_brain_payload_owned(p);
        }
        if let Some((_, p)) = view.section_entry(SectionKind::SPATIAL_GRID) {
            let _ = decode_grid_config(p, FieldLayoutSkew(64), 32);
        }
        if let Some((_, p)) = view.section_entry(SectionKind::HTN_DOMAIN) {
            let _ = decode_domain_payload_owned(p);
        }
        if let Some(p) = view.section(SectionKind::CROWD_CONFIG) {
            let _ = decode_crowd_config_owned(p);
        }
        if let Some((_, p)) = view.section_entry(SectionKind::DEBUG_SYMBOLS) {
            let _ = DebugSymbolTable::decode_payload(p);
        }
    }
    let _ = decode_brain_envelope_owned(data, &limits);
    let _ = extract_debug_symbols(data, &limits);
    let _ = decode_bundle(
        data,
        &limits,
        DecodeOptions::new().with_spatial(FieldLayoutSkew(64), 32),
    );

    // 2. Direct raw section payload fuzzing (bypasses envelope magic to hammer inner decoders directly!).
    let _ = decode_brain_payload_owned(data);
    let _ = decode_grid_config(data, FieldLayoutSkew(0), 16);
    let _ = decode_domain_payload_owned(data);
    let _ = decode_crowd_config_owned(data);
    let _ = DebugSymbolTable::decode_payload(data);
}

fn fuzz_domain() -> BuiltHtnDomain {
    let mut hb = HtnDomainBuilder::new();
    let f = hb.add_int_fact("x", 0);
    let limit = hb.add_int_fact("limit", 4);
    let r = hb.add_compound("r");
    let p = hb.add_primitive(
        "p",
        PrimitiveDraft::new(ActionId(0))
            .target(TargetKey::Slot(SlotId(1)))
            .precond(FactCondition::IntGte { key: f.0, min: 0 })
            .effect(FactEffect {
                key: f.0,
                op: FactEffectOp::AddInt(1),
                effect_type: EffectType::PlanAndExecute,
            }),
    );
    hb.add_method_draft(
        r,
        MethodDraft::new()
            .exec_condition(f.compare_with(limit, FactCompareOp::Lt))
            .subtask(p),
    )
    .unwrap();
    hb.build().unwrap()
}

fn planner_limits() -> PlannerLimits {
    PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 32,
        max_plan_steps: 4,
        max_undo_entries: 8,
    }
}

fn fuzz_crowd() -> BuiltCrowdConfig {
    let mut builder = CrowdConfigBuilder::new();
    builder.add_action(
        "march",
        CrowdActionDraft::new().cooldown_ticks(TickDelta(3)),
    );
    builder.add_archetype("guard");
    builder.build().unwrap()
}

fn fuzz_grid_config() -> GridConfig {
    GridConfig {
        chunk_size: 2,
        chunks_x: 1,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layer_params: Default::default(),
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 8,
    }
    .with_layer_diffusion(0, 0.35, 0.1)
}

fn fuzz_graph() -> TacticalGraphField<'static> {
    TacticalGraphField::new_owned(
        GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.4,
            decay: 0.05,
            layer_params: Default::default(),
        }
        .with_layer_diffusion(0, 0.3, 0.1),
        &[TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))],
        &[0, 1, 2],
        &[1, 0],
        &[NormalizedScore::ONE, NormalizedScore::ONE],
    )
    .unwrap()
}

fn fuzz_flow() -> FlowField<'static> {
    FlowField::new_owned(FlowConfig {
        chunk_size: 2,
        chunks_x: 1,
        chunks_y: 1,
        floors: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        max_goals: 2,
        max_portals: 2,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 8,
    })
    .unwrap()
}

const DELTA_SECTIONS: &[(SectionKind, u16)] = &[
    (SectionKind::CORE, CORE_SCHEMA_VERSION),
    (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION),
];
const CHECKPOINT_SECTIONS: &[(SectionKind, u16)] = &[
    (SectionKind::CORE, CORE_SCHEMA_VERSION),
    (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION),
    (SectionKind::SPATIAL_GRAPH, SPATIAL_SCHEMA_VERSION),
    (SectionKind::SPATIAL_EQS, SPATIAL_SCHEMA_VERSION),
    (SectionKind::HTN_PLANNER, HTN_SCHEMA_VERSION),
    (SectionKind::HTN_PLANNER_SET, HTN_SCHEMA_VERSION),
    (SectionKind::SPATIAL_FLOW_FIELD, SPATIAL_SCHEMA_VERSION),
    (SectionKind::CROWD_STATE, CROWD_SCHEMA_VERSION),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Digests {
    core: [u8; 32],
    grid: [u8; 32],
    graph: [u8; 32],
    eqs: [u8; 32],
    planners: [[u8; 32]; 2],
    flow: [u8; 32],
    crowd: [u8; 32],
}

struct Receivers {
    core: Kernel<'static, 'static>,
    grid: ChunkedGridField<'static>,
    graph: TacticalGraphField<'static>,
    eqs: EqsPool<'static>,
    planners: [HtnPlanner<'static, 'static>; 2],
    flow: FlowField<'static>,
    crowd: CrowdWorld<'static>,
}

// Grid, Flow and Crowd Wire v1 tokens hide their target digest. Read it from
// the validated payload, after the config hash and (for deltas) the base hash.
fn wire_target(payload: &[u8], delta: bool) -> [u8; 32] {
    let mut reader = WireReader::new(payload);
    reader.hash32().unwrap();
    if delta {
        reader.hash32().unwrap();
    }
    reader.hash32().unwrap()
}

impl Receivers {
    fn new() -> Self {
        let mut core =
            Kernel::new_shared(fuzz_brain().brain.into(), KernelConfig::uniform(4, 8)).unwrap();
        core.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
        let domain = std::sync::Arc::new(fuzz_domain().into_domain());
        Self {
            core,
            grid: ChunkedGridField::new_owned(fuzz_grid_config()).unwrap(),
            graph: fuzz_graph(),
            eqs: EqsPool::new_owned(2, 2).unwrap(),
            planners: [AgentId(1), AgentId(2)].map(|agent| {
                HtnPlanner::new_shared(domain.clone(), planner_limits(), agent).unwrap()
            }),
            flow: fuzz_flow(),
            crowd: CrowdWorld::new_shared(
                fuzz_crowd().into_config().into(),
                CrowdWorldConfig::new(8, 4, 1),
            )
            .unwrap(),
        }
    }

    fn digests(&self) -> Digests {
        Digests {
            core: self.core.canonical_digest(),
            grid: self.grid.canonical_digest(),
            graph: self.graph.canonical_digest(),
            eqs: self.eqs.canonical_digest(),
            planners: self.planners.each_ref().map(HtnPlanner::canonical_digest),
            flow: self.flow.canonical_digest(),
            crowd: self.crowd.canonical_digest(),
        }
    }

    fn free_pages(&self) -> [usize; 3] {
        [
            self.grid.free_pages(),
            self.flow.free_pages(),
            self.crowd.free_pages(),
        ]
    }

    fn restore<'a>(
        &mut self,
        delta: bool,
        section: impl Fn(SectionKind) -> Option<&'a [u8]>,
    ) -> Result<usize, SectionKind> {
        let before = self.digests();
        let pages = self.free_pages();
        let mut expected = before;
        let result = self.prepare_and_publish(delta, section, &mut expected);
        if result.is_err() {
            assert_eq!(self.digests(), before);
            assert_eq!(self.free_pages(), pages);
        } else {
            // Absent participants must also keep their original digest.
            assert_eq!(self.digests(), expected);
        }
        result
    }

    fn prepare_and_publish<'a>(
        &mut self,
        delta: bool,
        section: impl Fn(SectionKind) -> Option<&'a [u8]>,
        expected: &mut Digests,
    ) -> Result<usize, SectionKind> {
        let mut ks = self.core.alloc_snapshot();
        let core = if let Some(p) = section(SectionKind::CORE) {
            if delta {
                let mut base = self.core.alloc_snapshot();
                self.core.capture(&mut base).unwrap();
                apply_core_delta_into(&base, p, &mut ks)
            } else {
                decode_snapshot_payload_into(p, &mut ks)
            }
            .map_err(|_| SectionKind::CORE)?;
            let token = self
                .core
                .prepare_restore(&ks)
                .map_err(|_| SectionKind::CORE)?;
            expected.core = token.canonical_digest().unwrap();
            Some(token)
        } else {
            None
        };

        let mut grid = None;
        let mut grid_delta = None;
        if let Some(p) = section(SectionKind::SPATIAL_GRID) {
            if delta {
                grid_delta = Some(
                    prepare_grid_delta_restore(&self.grid, p)
                        .map_err(|_| SectionKind::SPATIAL_GRID)?,
                );
            } else {
                grid = Some(
                    prepare_grid_wire_restore(&self.grid, p)
                        .map_err(|_| SectionKind::SPATIAL_GRID)?,
                );
            }
            expected.grid = wire_target(p, delta);
        }

        let mut grs = self.graph.alloc_snapshot();
        let graph = if let Some(p) = section(SectionKind::SPATIAL_GRAPH) {
            decode_graph_checkpoint_into(p, &mut grs).map_err(|_| SectionKind::SPATIAL_GRAPH)?;
            let token = self
                .graph
                .prepare_restore(&grs)
                .map_err(|_| SectionKind::SPATIAL_GRAPH)?;
            expected.graph = token.canonical_digest().unwrap();
            Some(token)
        } else {
            None
        };
        let mut es = self.eqs.alloc_snapshot();
        let eqs = if let Some(p) = section(SectionKind::SPATIAL_EQS) {
            decode_eqs_checkpoint_into(p, &mut es).map_err(|_| SectionKind::SPATIAL_EQS)?;
            let token = self
                .eqs
                .prepare_restore(&es)
                .map_err(|_| SectionKind::SPATIAL_EQS)?;
            expected.eqs = token.canonical_digest().unwrap();
            Some(token)
        } else {
            None
        };

        let mut snapshots = self.planners.each_ref().map(HtnPlanner::alloc_snapshot);
        let single = if let Some(p) = section(SectionKind::HTN_PLANNER) {
            decode_htn_checkpoint_into(p, &mut snapshots[0])
                .map_err(|_| SectionKind::HTN_PLANNER)?;
            1
        } else {
            0
        };
        let mut count = single;
        if let Some(p) = section(SectionKind::HTN_PLANNER_SET) {
            count += decode_htn_planner_set_into(p, &mut snapshots.each_mut()[single..])
                .map_err(|_| SectionKind::HTN_PLANNER_SET)?;
        }
        // prepare_restore checks AgentId, so a singleton can target either planner.
        let mut planners = [None, None];
        for (index, snap) in snapshots[..count].iter().enumerate() {
            let kind = if index < single {
                SectionKind::HTN_PLANNER
            } else {
                SectionKind::HTN_PLANNER_SET
            };
            let (i, token) = self
                .planners
                .iter()
                .enumerate()
                .find_map(|(i, planner)| {
                    let result = match &core {
                        Some(token) => planner.prepare_restore_with_kernel(snap, token),
                        None => planner.prepare_restore(snap),
                    };
                    result.ok().map(|token| (i, token))
                })
                .ok_or(kind)?;
            if planners[i].is_some() {
                return Err(kind);
            }
            expected.planners[i] = token.canonical_digest().unwrap();
            planners[i] = Some(token);
        }
        let flow = if let Some(p) = section(SectionKind::SPATIAL_FLOW_FIELD) {
            let token = prepare_flow_wire_restore(&self.flow, p)
                .map_err(|_| SectionKind::SPATIAL_FLOW_FIELD)?;
            expected.flow = wire_target(p, false);
            Some(token)
        } else {
            None
        };
        let crowd = if let Some(p) = section(SectionKind::CROWD_STATE) {
            let token =
                prepare_crowd_wire_restore(&self.crowd, p).map_err(|_| SectionKind::CROWD_STATE)?;
            expected.crowd = wire_target(p, false);
            Some(token)
        } else {
            None
        };

        // No fallible operations past the joint barrier.
        let mut published = 0;
        if let Some(token) = core {
            self.core.publish_restore(token);
            assert_snapshot(&self.core, &ks);
            published += 1;
        }
        if let Some(token) = grid {
            publish_grid_wire_restore(&mut self.grid, token);
            published += 1;
        }
        if let Some(token) = grid_delta {
            publish_grid_delta_restore(&mut self.grid, token);
            published += 1;
        }
        if let Some(token) = graph {
            self.graph.publish_restore(token);
            published += 1;
        }
        if let Some(token) = eqs {
            self.eqs.publish_restore(token);
            published += 1;
        }
        for (planner, token) in self.planners.iter_mut().zip(planners) {
            if let Some(token) = token {
                planner.publish_restore(token);
                published += 1;
            }
        }
        if let Some(token) = flow {
            publish_flow_wire_restore(&mut self.flow, token);
            published += 1;
        }
        if let Some(token) = crowd {
            publish_crowd_wire_restore(&mut self.crowd, token);
            published += 1;
        }
        Ok(published)
    }
}

const RESTORE_LIMITS: WireLimits = WireLimits {
    max_bytes: 256 * 1024,
    max_sections: 32,
    max_section_bytes: 128 * 1024,
};

fn parse_restore(data: &[u8], delta: bool) -> Option<EnvelopeView<'_>> {
    let sections = if delta {
        DELTA_SECTIONS
    } else {
        CHECKPOINT_SECTIONS
    };
    let view = EnvelopeView::parse_with_support(data, &RESTORE_LIMITS, |kind, version| {
        sections.contains(&(kind, version))
    })
    .ok()?;
    let magic = if delta {
        KRISIXDL_MAGIC
    } else {
        KRISIXCP_MAGIC
    };
    (view.header().magic == magic).then_some(view)
}

fn exercise_restore(data: &[u8], delta: bool) -> Option<usize> {
    let _guard = DeterministicFpGuard::enter();
    let mut receivers = Receivers::new();
    if !delta {
        let _ = decode_core_checkpoint_into(
            data,
            &RESTORE_LIMITS,
            &mut receivers.core.alloc_snapshot(),
        );
    }
    if let Some(view) = parse_restore(data, delta) {
        return receivers
            .restore(delta, |kind| view.section(kind))
            .ok()
            .filter(|&n| n > 0);
    }
    // Raw sections still exercise their decoders and the same rollback checks.
    let sections = if delta {
        DELTA_SECTIONS
    } else {
        CHECKPOINT_SECTIONS
    };
    for &(kind, _) in sections {
        let _ = receivers.restore(delta, |k| (k == kind).then_some(data));
    }
    None
}

/// Target 2: Fuzz Wire v1 checkpoint payloads and joint restore.
pub fn fuzz_wire_krisixcp(data: &[u8]) {
    let _ = exercise_checkpoint(data);
}

fn exercise_checkpoint(data: &[u8]) -> Option<usize> {
    exercise_restore(data, false)
}

/// Target 4: Fuzz Wire v1 Core and Grid deltas and joint restore.
pub fn fuzz_wire_krisixdl(data: &[u8]) {
    let _ = exercise_delta(data);
}

fn exercise_delta(data: &[u8]) -> Option<usize> {
    exercise_restore(data, true)
}

/// Target 5: Fuzz `krisix_cook::diff::diff_checkpoints` on arbitrary checkpoint pairs.
pub fn fuzz_checkpoint_diff(left: &[u8], right: &[u8]) {
    let _guard = DeterministicFpGuard::enter();
    let limits = WireLimits {
        max_bytes: 256 * 1024,
        max_sections: 32,
        max_section_bytes: 128 * 1024,
    };
    let mut opts = DiffOptions::new();
    opts.max_entries_per_section = 16;
    if let Ok(report) = diff_checkpoints(left, right, &limits, None, opts) {
        let _ = report.format_report();
    }
}

// Only inspect decoded snapshots after the kernel has validated them.
fn assert_snapshot(kernel: &Kernel<'_, '_>, snapshot: &KrisixSnapshot<'_>) {
    assert_eq!(snapshot.canonical_digest(), Some(kernel.canonical_digest()));
    assert_eq!(snapshot.committed_events(), Some(kernel.committed_events()));
    assert!(
        snapshot
            .committed_slots()
            .unwrap()
            .eq(kernel.committed_slots().iter().copied())
    );
    assert_eq!(snapshot.intent_digest(), Some(kernel.intent_digest()));
}

/// Target 3: Fuzz stateful multi-subsystem lifecycle commands + capture/restore/wire round-trip invariants!
pub fn fuzz_stateful_lifecycle(ops: &[u8]) {
    let _guard = DeterministicFpGuard::enter();
    let built = fuzz_brain();
    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(8, 16)).unwrap();
    let mut grid = ChunkedGridField::new_owned(GridConfig {
        chunk_size: 2,
        chunks_x: 2,
        chunks_y: 2,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layer_params: Default::default(),
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 24,
    })
    .unwrap();
    let mut batch = k.alloc_batch_output(false);
    let mut trace = NoopTrace;
    let mut snap_k = k.alloc_snapshot();
    let mut snap_g = grid.alloc_snapshot();
    let mut tick = 0u64;
    let mut has_snap = false;
    let mut snap_tick = 0u64;

    for chunk in ops.chunks(3) {
        let op = chunk[0] % 12;
        let arg1 = *chunk.get(1).unwrap_or(&0);
        let arg2 = *chunk.get(2).unwrap_or(&0);
        let agent = AgentId(u64::from((arg1 % 6) + 1));

        match op {
            0 => {
                let _ = k.spawn_agent(agent, PhaseSlot(u32::from(arg2 % 4)));
            }
            1 => {
                let _ = k.despawn_agent(agent);
            }
            2 => {
                let _ = k.set_agent_sleep(agent, (arg2 & 1) == 1);
            }
            3 => {
                let _ = k.push_event(AgentEvent {
                    agent,
                    event_code: u32::from(arg2 % 4),
                });
            }
            4 => {
                let _ = k.push_invalidation(AgentInvalidation {
                    agent,
                    channel: if (arg2 & 1) == 0 {
                        None
                    } else {
                        Some(ChannelId(arg2 % 2))
                    },
                });
            }
            5 => {
                let ch = ChannelId(arg2 % 2);
                if let Some(exec) = k.active_execution(agent, ch) {
                    let _ = k.push_feedback(ActionFeedback {
                        key: exec.feedback_key(agent, ch),
                        status: if (arg2 & 2) == 0 {
                            TaskStatus::Success
                        } else {
                            TaskStatus::Failure
                        },
                    });
                }
            }
            6 => {
                let _ = grid.splat_stamp(
                    0,
                    CellKey {
                        chunk_x: i32::from(arg1 % 2),
                        chunk_y: i32::from((arg1 / 2) % 2),
                        floor: 0,
                        local_x: u16::from(arg2 % 2),
                        local_y: u16::from((arg2 / 2) % 2),
                    },
                    1,
                    UtilityValue::try_new(3.0).unwrap(),
                );
            }
            10 => {
                let updates = [
                    SlotUpdate {
                        key: SlotKey::Transient(0),
                        value: SlotValue::Int(arg2.into()),
                    },
                    SlotUpdate {
                        key: SlotKey::Persistent(0),
                        value: SlotValue::Bool(arg2 & 1 != 0),
                    },
                ];
                if k.set_agent_slots(agent, &updates).is_ok() {
                    for update in updates {
                        assert_eq!(k.read_slot(agent, update.key), Some(update.value));
                    }
                }
            }
            11 => {
                let _ = k.set_agent_group(agent, GroupId(arg2.into()));
            }
            7 => {
                // Capture joint snapshot and verify wire round-trip matches live digest bit-exact!
                k.capture_with_digest(&mut snap_k).unwrap();
                grid.capture_with_digest(&mut snap_g).unwrap();
                assert_snapshot(&k, &snap_k);
                let digest = grid.canonical_digest();
                assert_eq!(
                    grid.prepare_restore(&snap_g).unwrap().canonical_digest(),
                    Some(digest)
                );
                has_snap = true;
                snap_tick = tick;
                let mut p_k = vec![0u8; snapshot_payload_len(&snap_k).unwrap()];
                encode_snapshot_payload(&snap_k, &mut p_k).unwrap();
                let mut ks2 = k.alloc_snapshot();
                decode_snapshot_payload_into(&p_k, &mut ks2).unwrap();
                k.validate_snapshot(&ks2).unwrap();
                assert_snapshot(&k, &ks2);

                let mut p_g = vec![0u8; grid_checkpoint_len(&grid).unwrap()];
                encode_grid_checkpoint(&grid, &mut p_g).unwrap();
                assert!(prepare_grid_wire_restore(&grid, &p_g).is_ok());
            }
            8 if has_snap => {
                // Rewind cleanly to captured snapshot!
                let pk = k.prepare_restore(&snap_k).unwrap();
                let pg = grid.prepare_restore(&snap_g).unwrap();
                k.publish_restore(pk);
                grid.publish_restore(pg);
                assert_snapshot(&k, &snap_k);
                assert_eq!(snap_g.canonical_digest(), Some(grid.canonical_digest()));
                tick = snap_tick;
            }
            _ => {
                let _ = grid.step_slice(Tick(tick), u32::from((arg2 % 8) + 1), SimdMode::Auto);
                let w = FuzzWorld {
                    seed: u64::from(arg1),
                    tick,
                };
                if k.tick_all(
                    &w,
                    Tick(tick),
                    u32::from(arg2 % 8),
                    SimdMode::Auto,
                    ScoringMode::Pruned,
                    &mut batch,
                    &mut trace,
                    None,
                )
                .is_ok()
                {
                    let pg = grid.prepare_commit(Tick(tick)).unwrap();
                    grid.publish_commit(pg);
                    tick += 1;
                }
            }
        }

        // Global invariants checked after EVERY single fuzz command!
        assert!(k.live_leases() <= 2, "exclusive cover pool cap violated!");
    }
    if has_snap {
        grid.recycle(&mut snap_g).unwrap();
        assert_eq!(snap_g.canonical_digest(), None);
        assert!(grid.prepare_restore(&snap_g).is_err());
    }
}

/// Valid seed corpus payloads (full envelopes + raw sections) for deterministic smoke & libFuzzer.
pub struct SeedCorpus {
    /// `KRISIXBN v1` bundle and raw asset payloads.
    pub bn: Vec<Vec<u8>>,
    /// `KRISIXCP v1` full and partial checkpoints followed by raw sections.
    pub cp: Vec<Vec<u8>>,
    /// `KRISIXDL v1` joint and single-participant deltas followed by raw sections.
    pub dl: Vec<Vec<u8>>,
}

impl SeedCorpus {
    /// Check the expected publication count for each valid envelope. The full checkpoint has two planners.
    pub fn assert_publication(&self) {
        for (i, count) in [8, 1, 2, 1, 1].into_iter().enumerate() {
            assert_eq!(
                exercise_checkpoint(&self.cp[i]),
                Some(count),
                "checkpoint seed {i}"
            );
        }
        for (i, count) in [2, 1, 1].into_iter().enumerate() {
            assert_eq!(exercise_delta(&self.dl[i]), Some(count), "delta seed {i}");
        }
    }
}

/// Produce rich valid seed corpus payloads (full envelopes + raw sections) for deterministic smoke
/// and libFuzzer seeding.
pub fn generate_seed_corpus() -> SeedCorpus {
    let _guard = DeterministicFpGuard::enter();
    let built = fuzz_brain();
    let cooked_bn = cook_brain(&built, true).unwrap();

    let gcfg = fuzz_grid_config();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let mut ks = k.alloc_snapshot();
    k.capture_with_digest(&mut ks).unwrap();
    let mut p_k = vec![0u8; snapshot_payload_len(&ks).unwrap()];
    encode_snapshot_payload(&ks, &mut p_k).unwrap();

    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    let mut g_base = grid.alloc_snapshot();
    grid.capture_with_digest(&mut g_base).unwrap();

    // Advance Core + Grid to produce valid KRISIXDL delta payloads!
    k.spawn_agent(AgentId(2), PhaseSlot(1)).unwrap();
    let mut ks_next = k.alloc_snapshot();
    k.set_agent_group(AgentId(2), GroupId(7)).unwrap();
    k.set_agent_slots(
        AgentId(1),
        &[SlotUpdate {
            key: SlotKey::Persistent(1),
            value: SlotValue::Target(positioned(2)),
        }],
    )
    .unwrap();
    let mut batch = k.alloc_batch_output(false);
    let world = FuzzWorld { seed: 7, tick: 0 };
    k.tick_all(
        &world,
        Tick(0),
        2,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut NoopTrace,
        None,
    )
    .unwrap();
    k.capture_with_digest(&mut ks_next).unwrap();
    assert_snapshot(&k, &ks_next);
    assert!(!k.committed_events().is_empty());
    let mut d_k = vec![0u8; core_delta_len(&ks, &ks_next).unwrap()];
    encode_core_delta(&ks, &ks_next, &mut d_k).unwrap();

    grid.set_cell(
        0,
        CellKey {
            chunk_x: 0,
            chunk_y: 0,
            floor: 0,
            local_x: 0,
            local_y: 0,
        },
        UtilityValue::try_new(5.0).unwrap(),
    )
    .unwrap();
    let mut d_g = vec![0u8; grid_delta_len(&g_base, &grid).unwrap()];
    encode_grid_delta(&g_base, &grid, &mut d_g).unwrap();
    grid.recycle(&mut g_base).unwrap();
    let p_g = krisix_spatial::wire_section::encode_grid_checkpoint_owned(&grid).unwrap();

    let mut flow = fuzz_flow();
    let revision = flow.revision();
    flow.shift_origin(1, 0).unwrap();
    assert_eq!(flow.revision().0, revision.0 + 1);
    flow.set_goal(CellKey {
        chunk_x: 1,
        chunk_y: 0,
        floor: 0,
        local_x: 0,
        local_y: 0,
    })
    .unwrap();
    flow.step_slice(Tick(0), 1).unwrap();
    let p_flow = encode_flow_checkpoint_owned(&flow).unwrap();

    let mut graph = fuzz_graph();
    graph
        .set_edge_weight(0, 0, NormalizedScore::try_new(0.5).unwrap())
        .unwrap();
    let mut grs = graph.alloc_snapshot();
    graph.capture(&mut grs).unwrap();
    let mut p_gr = vec![0u8; graph_checkpoint_len(&grs).unwrap()];
    encode_graph_checkpoint(&grs, &mut p_gr).unwrap();

    let mut eqs = EqsPool::new_owned(2, 2).unwrap();
    eqs.submit(
        EqsRequest {
            agent: AgentId(1),
            query_tag: 42,
            generator: EqsGenerator::GraphHops {
                root_node: 0,
                max_hops: 1,
            },
            ..Default::default()
        },
        graph.source_stamp(),
        Tick(0),
    )
    .unwrap();
    let mut eqs_s = eqs.alloc_snapshot();
    eqs.capture(&mut eqs_s).unwrap();
    let mut p_eq = vec![0u8; eqs_checkpoint_len(&eqs_s).unwrap()];
    encode_eqs_checkpoint(&eqs_s, &mut p_eq).unwrap();

    let h_built = fuzz_domain();
    let h_dom = h_built.domain();
    let h_lim = planner_limits();
    let mut htn1 = HtnPlanner::new_owned(h_dom, h_lim, AgentId(1)).unwrap();
    let mut htn2 = HtnPlanner::new_owned(h_dom, h_lim, AgentId(2)).unwrap();
    htn1.begin_plan(TaskId(0), Tick(0), TickDelta(5), ReplanMode::Replace)
        .unwrap();
    let _ = htn1.step_plan(Tick(0), 1);
    htn2.begin_plan(TaskId(0), Tick(0), TickDelta(5), ReplanMode::Replace)
        .unwrap();
    let mut hs1 = htn1.alloc_snapshot();
    let mut hs2 = htn2.alloc_snapshot();
    htn1.capture(&mut hs1).unwrap();
    htn2.capture(&mut hs2).unwrap();
    let mut p_h = vec![0u8; htn_checkpoint_len(&hs1).unwrap()];
    encode_htn_checkpoint(&hs1, &mut p_h).unwrap();
    let mut p_hset = vec![0u8; htn_planner_set_len(&[&hs1, &hs2]).unwrap()];
    encode_htn_planner_set(&[&hs1, &hs2], &mut p_hset).unwrap();

    let config = fuzz_crowd();
    let mut crowd = CrowdWorld::new_owned(config.config(), CrowdWorldConfig::new(8, 4, 1)).unwrap();
    let group = CrowdGroup::Regiment(AgentId(1));
    crowd
        .spawn_unit(CrowdUnitId(1), group, CrowdArchetypeId(0))
        .unwrap();
    crowd
        .set_group_cadence(
            group,
            CrowdGroupCadence {
                period: 3,
                phase: 1,
            },
        )
        .unwrap();
    let mut out = crowd.alloc_batch_output(crowd.page_count());
    crowd
        .tick_all(&world, Tick(0), SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(crowd.min_next_tick(), ks_next.min_next_tick());
    let p_crowd = encode_crowd_checkpoint_owned(&crowd).unwrap();

    let full_bundle = cook_bundle(
        &built,
        BundleExtras::new()
            .with_spatial_grid(&gcfg)
            .with_htn_domain(&h_built)
            .with_crowd_config(&config)
            .with_symbols(true),
    )
    .unwrap()
    .0;

    let wrap_env = |magic: [u8; 8], sections: &[(SectionKind, u16, &[u8])]| -> Vec<u8> {
        let total: usize = sections.iter().map(|(_, _, p)| p.len()).sum();
        let mut buf = vec![0u8; SectionWriter::envelope_len(sections.len() as u32, total).unwrap()];
        let mut sw = SectionWriter::new(&mut buf, magic, sections.len() as u32).unwrap();
        for &(kind, ver, payload) in sections {
            sw.push(kind, ver, SectionFlags::REQUIRED, payload).unwrap();
        }
        sw.finish().unwrap().to_vec()
    };

    let p_next = krisix::wire_codec::encode_snapshot_payload_owned(&ks_next).unwrap();
    let flow_section = (
        SectionKind::SPATIAL_FLOW_FIELD,
        SPATIAL_SCHEMA_VERSION,
        p_flow.as_slice(),
    );
    let checkpoints: &[(SectionKind, u16, &[u8])] = &[
        (SectionKind::CORE, CORE_SCHEMA_VERSION, &p_next),
        (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION, &p_g),
        (SectionKind::SPATIAL_GRAPH, SPATIAL_SCHEMA_VERSION, &p_gr),
        (SectionKind::SPATIAL_EQS, SPATIAL_SCHEMA_VERSION, &p_eq),
        (SectionKind::HTN_PLANNER_SET, HTN_SCHEMA_VERSION, &p_hset),
        flow_section,
        (SectionKind::CROWD_STATE, CROWD_SCHEMA_VERSION, &p_crowd),
    ];
    let deltas: &[(SectionKind, u16, &[u8])] = &[
        (SectionKind::CORE, CORE_SCHEMA_VERSION, &d_k),
        (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION, &d_g),
    ];

    let bn_seeds = vec![
        full_bundle,
        cooked_bn.0,
        krisix::wire_codec::encode_brain_payload_owned(&built.brain).unwrap(),
        krisix_spatial::wire_section::encode_grid_config_owned(&gcfg).unwrap(),
        encode_crowd_config_owned(config.config()).unwrap(),
        h_built.encode_wire_payload().unwrap(),
        built.symbols.encode_payload().unwrap(),
    ];
    // A second branch differs only in the vantage cell of a persistent target.
    k.set_agent_slots(
        AgentId(1),
        &[SlotUpdate {
            key: SlotKey::Persistent(1),
            value: SlotValue::Target(positioned(3)),
        }],
    )
    .unwrap();
    k.capture_with_digest(&mut ks_next).unwrap();
    let alternate = krisix::wire_codec::encode_core_checkpoint_owned(&ks_next).unwrap();
    let cp_seeds = vec![
        wrap_env(KRISIXCP_MAGIC, checkpoints),
        wrap_env(KRISIXCP_MAGIC, &checkpoints[..1]),
        wrap_env(KRISIXCP_MAGIC, &checkpoints[..2]),
        wrap_env(
            KRISIXCP_MAGIC,
            &[(SectionKind::HTN_PLANNER, HTN_SCHEMA_VERSION, &p_h)],
        ),
        wrap_env(KRISIXCP_MAGIC, &[flow_section]),
        p_flow,
        p_k,
        p_g,
        p_gr,
        p_eq,
        p_h,
        p_hset,
        p_crowd,
        p_next,
        alternate,
    ];
    let dl_seeds = vec![
        wrap_env(KRISIXDL_MAGIC, deltas),
        wrap_env(KRISIXDL_MAGIC, &deltas[..1]),
        wrap_env(KRISIXDL_MAGIC, &deltas[1..]),
        d_k,
        d_g,
    ];
    SeedCorpus {
        bn: bn_seeds,
        cp: cp_seeds,
        dl: dl_seeds,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_v1_seeds_reach_joint_publication() {
        let _guard = DeterministicFpGuard::enter();
        assert_eq!(
            [
                CORE_SCHEMA_VERSION,
                SPATIAL_SCHEMA_VERSION,
                HTN_SCHEMA_VERSION,
                CROWD_SCHEMA_VERSION
            ],
            [1; 4]
        );
        let seeds = generate_seed_corpus();
        let limits = WireLimits::default();
        let bundle = decode_bundle(
            &seeds.bn[0],
            &limits,
            DecodeOptions::new().with_spatial(FieldLayoutSkew(64), 32),
        )
        .unwrap();
        assert!(bundle.crowd_config.is_some());
        seeds.assert_publication();
        let alternate = seeds.cp.last().unwrap();
        assert_eq!(exercise_checkpoint(alternate), Some(1));
        let report =
            diff_checkpoints(&seeds.cp[1], alternate, &limits, None, DiffOptions::new()).unwrap();
        assert!(report.format_report().contains("Positioned"));
        assert!(
            diff_checkpoints(
                &seeds.cp[0],
                &seeds.cp[0],
                &limits,
                bundle.symbols.as_deref(),
                DiffOptions::new()
            )
            .unwrap()
            .is_identical()
        );
    }

    #[test]
    fn wire_v1_partial_seeds_publish_only_the_requested_participants() {
        let _guard = DeterministicFpGuard::enter();
        let seeds = generate_seed_corpus();
        let restored = |data: &[u8], delta| {
            let mut dst = Receivers::new();
            let view = parse_restore(data, delta).unwrap();
            dst.restore(delta, |kind| view.section(kind)).unwrap();
            dst.digests()
        };
        let base = Receivers::new().digests();
        let full = restored(&seeds.cp[0], false);
        assert_ne!(full.core, base.core);
        assert_ne!(full.grid, base.grid);
        assert_ne!(full.graph, base.graph);
        assert_ne!(full.eqs, base.eqs);
        assert_ne!(full.planners[0], base.planners[0]);
        assert_ne!(full.planners[1], base.planners[1]);
        assert_ne!(full.flow, base.flow);
        assert_ne!(full.crowd, base.crowd);

        let core = Digests {
            core: full.core,
            ..base
        };
        let joint = Digests {
            grid: full.grid,
            ..core
        };
        assert_eq!(restored(&seeds.cp[1], false), core);
        assert_eq!(restored(&seeds.cp[2], false), joint);
        assert_eq!(
            restored(&seeds.cp[3], false),
            Digests {
                planners: [full.planners[0], base.planners[1]],
                ..base
            }
        );
        assert_eq!(
            restored(&seeds.cp[4], false),
            Digests {
                flow: full.flow,
                ..base
            }
        );
        assert_eq!(restored(&seeds.dl[0], true), joint);
        assert_eq!(restored(&seeds.dl[1], true), core);
        assert_eq!(
            restored(&seeds.dl[2], true),
            Digests {
                grid: full.grid,
                ..base
            }
        );
    }

    #[test]
    fn wire_v1_last_participant_failure_preserves_state_and_pages_for_retry() {
        let _guard = DeterministicFpGuard::enter();
        let seeds = generate_seed_corpus();
        for (valid, delta, last, count) in [
            (&seeds.cp[0], false, SectionKind::CROWD_STATE, 8),
            (&seeds.dl[0], true, SectionKind::SPATIAL_GRID, 2),
        ] {
            let mut dst = Receivers::new();
            // Retain all three pools so premature publication must detach pages.
            let mut grid = dst.grid.alloc_snapshot();
            let mut flow = dst.flow.alloc_snapshot();
            let mut crowd = dst.crowd.alloc_snapshot();
            dst.grid.capture(&mut grid).unwrap();
            dst.flow.capture(&mut flow).unwrap();
            dst.crowd.capture(&mut crowd).unwrap();
            let before = dst.digests();
            let pages = dst.free_pages();
            let view = parse_restore(valid, delta).unwrap();
            assert_eq!(view.entries().last().unwrap().kind, last);
            // Preserve framing and damage one payload at a time, including the last.
            for entry in view.entries() {
                let mut corrupt = valid.clone();
                corrupt[(entry.offset + entry.length - 1) as usize] ^= 1;
                let bad = parse_restore(&corrupt, delta).unwrap();
                assert_eq!(
                    dst.restore(delta, |kind| bad.section(kind)),
                    Err(entry.kind)
                );
                assert_eq!(dst.digests(), before);
                assert_eq!(dst.free_pages(), pages);
            }
            assert_eq!(dst.restore(delta, |kind| view.section(kind)), Ok(count));
            assert_ne!(dst.core.canonical_digest(), before.core);
            assert!(dst.grid.free_pages() < pages[0]);
            if !delta {
                assert_eq!(dst.core.min_next_tick(), dst.crowd.min_next_tick());
                assert!(dst.flow.free_pages() < pages[1]);
                assert!(dst.crowd.free_pages() < pages[2]);
            }
            dst.grid.recycle(&mut grid).unwrap();
            dst.flow.recycle(&mut flow).unwrap();
            dst.crowd.recycle(&mut crowd).unwrap();
            assert_eq!(dst.free_pages(), pages);
        }
    }

    #[test]
    fn grid_restore_checks_retained_pages_and_rejects_bad_wire_digest() {
        let _guard = DeterministicFpGuard::enter();
        let mut grid = ChunkedGridField::new_owned(fuzz_grid_config()).unwrap();
        let mut snap = grid.alloc_snapshot();
        grid.capture_with_digest(&mut snap).unwrap();
        let expected = snap.canonical_digest().unwrap();
        let mut bytes = krisix_spatial::wire_section::encode_grid_checkpoint_owned(&grid).unwrap();
        let offset = bytes
            .windows(expected.len())
            .position(|w| w == expected)
            .unwrap();
        bytes[offset] ^= 1;
        grid.fill_open_layer(0, UtilityValue::ONE).unwrap();
        let changed = grid.canonical_digest();
        assert_ne!(changed, expected);
        assert!(prepare_grid_wire_restore(&grid, &bytes).is_err());
        assert_eq!(grid.canonical_digest(), changed);
        let prepared = grid.prepare_restore(&snap).unwrap();
        assert_eq!(prepared.canonical_digest(), Some(expected));
        grid.publish_restore(prepared);
        assert_eq!(grid.canonical_digest(), expected);
        grid.recycle(&mut snap).unwrap();
    }
}
