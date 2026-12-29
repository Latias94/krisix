//! Structured fuzz harnesses for Krisix (`KRISIXBN v2`, `KRISIXCP v2`, and stateful lifecycle).
//!
//! Each entrypoint accepts arbitrary untrusted bytes and enforces zero panics, fail-closed
//! rejection of hostile inputs, and structural/rollback invariants across all six subsystems.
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
        SectionWriter, WireLimits,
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
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, GridConfig},
    wire_section::{
        SPATIAL_SCHEMA_VERSION, decode_eqs_checkpoint_into, decode_graph_checkpoint_into,
        decode_grid_config, encode_eqs_checkpoint, encode_graph_checkpoint, encode_grid_checkpoint,
        encode_grid_delta, eqs_checkpoint_len, graph_checkpoint_len, grid_checkpoint_len,
        grid_delta_len, prepare_grid_delta_restore, prepare_grid_wire_restore,
        publish_grid_delta_restore, publish_grid_wire_restore,
    },
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

struct FuzzWorld {
    seed: u64,
    tick: u64,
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
            _ => 0,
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

/// Target 1: Fuzz `KRISIXBN v2` envelope & section payloads (Core brain, Spatial config, HTN domain, Symbols).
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

/// Target 2: Fuzz `KRISIXCP v2` portable checkpoint decoders & prepare/publish atomic barriers across all six subsystems!
pub fn fuzz_wire_krisixcp(data: &[u8]) {
    let _ = exercise_checkpoint(data);
}

fn exercise_checkpoint(data: &[u8]) -> Option<()> {
    let _guard = DeterministicFpGuard::enter();
    let built = fuzz_brain();
    let h_dom = fuzz_domain().into_domain();
    let h_lim = planner_limits();
    let config = fuzz_crowd();
    let mut crowd = CrowdWorld::new_owned(config.config(), CrowdWorldConfig::new(8, 4, 1)).unwrap();
    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let mut grid = ChunkedGridField::new_owned(fuzz_grid_config()).unwrap();
    let mut graph = fuzz_graph();
    let mut eqs = EqsPool::new_owned(2, 2).unwrap();
    let mut htn = HtnPlanner::new_owned(&h_dom, h_lim, AgentId(1)).unwrap();
    let mut htn2 = HtnPlanner::new_owned(&h_dom, h_lim, AgentId(2)).unwrap();

    let mut ks = k.alloc_snapshot();
    let mut grs = graph.alloc_snapshot();
    let mut eqs_s = eqs.alloc_snapshot();
    let mut hs = htn.alloc_snapshot();
    let mut hs_set = [htn.alloc_snapshot(), htn2.alloc_snapshot()];

    let limits = WireLimits {
        max_bytes: 256 * 1024,
        max_sections: 32,
        max_section_bytes: 128 * 1024,
    };
    let _ = decode_core_checkpoint_into(data, &limits, &mut ks);

    // Exercise raw section payloads independently of envelope parsing.
    if let Ok(pc) = prepare_crowd_wire_restore(&crowd, data) {
        publish_crowd_wire_restore(&mut crowd, pc);
    }
    if decode_snapshot_payload_into(data, &mut ks).is_ok()
        && let Ok(pk) = k.prepare_restore(&ks)
    {
        k.publish_restore(pk);
        assert_snapshot(&k, &ks);
    }
    if let Ok(pg) = prepare_grid_wire_restore(&grid, data) {
        publish_grid_wire_restore(&mut grid, pg);
    }
    if decode_graph_checkpoint_into(data, &mut grs).is_ok()
        && let Ok(pgr) = graph.prepare_restore(&grs)
    {
        graph.publish_restore(pgr);
    }
    if decode_eqs_checkpoint_into(data, &mut eqs_s).is_ok()
        && let Ok(pe) = eqs.prepare_restore(&eqs_s)
    {
        eqs.publish_restore(pe);
    }
    if decode_htn_checkpoint_into(data, &mut hs).is_ok()
        && let Ok(ph) = htn.prepare_restore(&hs)
    {
        htn.publish_restore(ph);
    }
    if let Ok(count) = decode_htn_planner_set_into(data, &mut hs_set.each_mut()) {
        for (planner, snap) in [&mut htn, &mut htn2].into_iter().zip(&hs_set).take(count) {
            if let Ok(ph) = planner.prepare_restore(snap) {
                planner.publish_restore(ph);
            }
        }
    }

    // The full fixture has two planners. Validate all sections before publication.
    let view = EnvelopeView::parse_with_support(data, &limits, |k, v| {
        matches!(
            (k, v),
            (
                SectionKind::SPATIAL_GRID | SectionKind::SPATIAL_GRAPH | SectionKind::SPATIAL_EQS,
                SPATIAL_SCHEMA_VERSION
            ) | (SectionKind::HTN_PLANNER_SET, HTN_SCHEMA_VERSION)
                | (SectionKind::CROWD_STATE, CROWD_SCHEMA_VERSION)
        )
    })
    .ok()?;
    if view.header().magic != KRISIXCP_MAGIC {
        return None;
    }
    decode_snapshot_payload_into(view.section(SectionKind::CORE)?, &mut ks).ok()?;
    decode_graph_checkpoint_into(view.section(SectionKind::SPATIAL_GRAPH)?, &mut grs).ok()?;
    decode_eqs_checkpoint_into(view.section(SectionKind::SPATIAL_EQS)?, &mut eqs_s).ok()?;
    let count = decode_htn_planner_set_into(
        view.section(SectionKind::HTN_PLANNER_SET)?,
        &mut hs_set.each_mut(),
    )
    .ok()?;
    if count != hs_set.len() {
        return None;
    }
    let pk = k.prepare_restore(&ks).ok()?;
    let pg = prepare_grid_wire_restore(&grid, view.section(SectionKind::SPATIAL_GRID)?).ok()?;
    let pgr = graph.prepare_restore(&grs).ok()?;
    let pe = eqs.prepare_restore(&eqs_s).ok()?;
    let ph = htn.prepare_restore(&hs_set[0]).ok()?;
    let ph2 = htn2.prepare_restore(&hs_set[1]).ok()?;
    let pc = prepare_crowd_wire_restore(&crowd, view.section(SectionKind::CROWD_STATE)?).ok()?;
    k.publish_restore(pk);
    publish_grid_wire_restore(&mut grid, pg);
    graph.publish_restore(pgr);
    eqs.publish_restore(pe);
    htn.publish_restore(ph);
    htn2.publish_restore(ph2);
    publish_crowd_wire_restore(&mut crowd, pc);
    assert_snapshot(&k, &ks);
    Some(())
}

/// Target 4: Fuzz `KRISIXDL v2` Core & Grid delta decoders and atomic prepare/publish barriers.
pub fn fuzz_wire_krisixdl(data: &[u8]) {
    let _ = exercise_delta(data);
}

fn exercise_delta(data: &[u8]) -> Option<()> {
    let _guard = DeterministicFpGuard::enter();
    let built = fuzz_brain();
    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let mut base_k = k.alloc_snapshot();
    k.capture(&mut base_k).unwrap();
    let mut dst_k = k.alloc_snapshot();

    let mut grid = ChunkedGridField::new_owned(fuzz_grid_config()).unwrap();

    let limits = WireLimits {
        max_bytes: 256 * 1024,
        max_sections: 32,
        max_section_bytes: 128 * 1024,
    };

    // Raw Core & Grid delta decoders.
    if apply_core_delta_into(&base_k, data, &mut dst_k).is_ok()
        && let Ok(pk) = k.prepare_restore(&dst_k)
    {
        k.publish_restore(pk);
        assert_snapshot(&k, &dst_k);
    }
    if let Ok(pg) = prepare_grid_delta_restore(&grid, data) {
        publish_grid_delta_restore(&mut grid, pg);
    }

    // Prepare both targets against the same base before publishing either.
    let view = EnvelopeView::parse_with_support(data, &limits, |k, v| {
        k == SectionKind::SPATIAL_GRID && v == SPATIAL_SCHEMA_VERSION
    })
    .ok()?;
    if view.header().magic != KRISIXDL_MAGIC {
        return None;
    }
    apply_core_delta_into(&base_k, view.section(SectionKind::CORE)?, &mut dst_k).ok()?;
    let pk = k.prepare_restore(&dst_k).ok()?;
    let pg = prepare_grid_delta_restore(&grid, view.section(SectionKind::SPATIAL_GRID)?).ok()?;
    k.publish_restore(pk);
    publish_grid_delta_restore(&mut grid, pg);
    assert_snapshot(&k, &dst_k);
    Some(())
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
    /// `KRISIXBN v2` bundle and raw asset payloads.
    pub bn: Vec<Vec<u8>>,
    /// `KRISIXCP v2` full six-section checkpoint and raw section payloads.
    pub cp: Vec<Vec<u8>>,
    /// `KRISIXDL v2` Core+Grid delta envelope and raw delta payloads.
    pub dl: Vec<Vec<u8>>,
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
    let mut p_g = vec![0u8; grid_checkpoint_len(&grid).unwrap()];
    encode_grid_checkpoint(&grid, &mut p_g).unwrap();

    // Advance Core + Grid to produce valid KRISIXDL delta payloads!
    k.spawn_agent(AgentId(2), PhaseSlot(1)).unwrap();
    let mut ks_next = k.alloc_snapshot();
    k.set_agent_group(AgentId(2), GroupId(7)).unwrap();
    let mut batch = k.alloc_batch_output(false);
    k.tick_all(
        &FuzzWorld { seed: 7, tick: 0 },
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
    let htn2 = HtnPlanner::new_owned(h_dom, h_lim, AgentId(2)).unwrap();
    htn1.begin_plan(TaskId(0), Tick(0), TickDelta(5), ReplanMode::Replace)
        .unwrap();
    let _ = htn1.step_plan(Tick(0), 1);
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
    let p_crowd = encode_crowd_state_owned(&crowd).unwrap();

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
    let full_cp_env = wrap_env(
        KRISIXCP_MAGIC,
        &[
            (SectionKind::CORE, CORE_SCHEMA_VERSION, &p_next),
            (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION, &p_g),
            (SectionKind::SPATIAL_GRAPH, SPATIAL_SCHEMA_VERSION, &p_gr),
            (SectionKind::SPATIAL_EQS, SPATIAL_SCHEMA_VERSION, &p_eq),
            (SectionKind::HTN_PLANNER_SET, HTN_SCHEMA_VERSION, &p_hset),
            (SectionKind::CROWD_STATE, CROWD_SCHEMA_VERSION, &p_crowd),
        ],
    );
    let full_dl_env = wrap_env(
        KRISIXDL_MAGIC,
        &[
            (SectionKind::CORE, CORE_SCHEMA_VERSION, &d_k),
            (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION, &d_g),
        ],
    );

    let bn_seeds = vec![
        full_bundle,
        cooked_bn.0,
        krisix::wire_codec::encode_brain_payload_owned(&built.brain).unwrap(),
        krisix_spatial::wire_section::encode_grid_config_owned(&gcfg).unwrap(),
        encode_crowd_config_owned(config.config()).unwrap(),
        h_built.encode_wire_payload().unwrap(),
        built.symbols.encode_payload().unwrap(),
    ];
    let cp_seeds = vec![
        full_cp_env,
        p_k,
        p_g,
        p_gr,
        p_eq,
        p_h,
        p_hset,
        p_crowd,
        p_next,
    ];
    let dl_seeds = vec![full_dl_env, d_k, d_g];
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
    fn wire_v2_seeds_reach_joint_publication() {
        let _guard = DeterministicFpGuard::enter();
        assert_eq!(
            [
                CORE_SCHEMA_VERSION,
                SPATIAL_SCHEMA_VERSION,
                HTN_SCHEMA_VERSION,
                CROWD_SCHEMA_VERSION
            ],
            [2; 4]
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
        assert!(exercise_checkpoint(&seeds.cp[0]).is_some());
        assert!(exercise_delta(&seeds.dl[0]).is_some());
        assert!(
            diff_checkpoints(
                &seeds.cp[0],
                &seeds.cp[0],
                &limits,
                bundle.symbols.as_ref(),
                DiffOptions::new()
            )
            .unwrap()
            .is_identical()
        );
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
