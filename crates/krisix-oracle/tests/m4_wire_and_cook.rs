//! M4 Frozen Wire v1 (`KRISIXBN v1` & `KRISIXCP v1`), `krisix-cook` bundler, cross-layout
//! portable checkpoints, joint failure injection, and hostile payload suite (ADR-0007, ADR-0008).
#![forbid(unsafe_code)]

use krisix::{
    brain::{
        ActionDeliveryPolicy, Aggregation, CompareOp, InputSource, ResponseCurve, SlotValue,
        TransitionTrigger, UnavailableProbePolicy,
    },
    error::KrisixError,
    iaus::ScoringMode,
    identity::{
        ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, ProbeKind, SlotId, TargetKey,
    },
    intent::{ResourceMask, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
    snapshot::{SnapshotContract, StageId},
    tick::{Tick, TickDelta},
    wire::{
        EnvelopeView, KRISIXBN_MAGIC, KRISIXCP_MAGIC, SectionFlags, SectionKind, SectionWriter,
        WireError, WireLimits,
    },
    wire_codec::{
        CORE_SCHEMA_VERSION, decode_brain_envelope_owned, decode_brain_payload_owned,
        decode_core_checkpoint_into, decode_snapshot_payload_into, encode_core_checkpoint,
        encode_snapshot_payload, snapshot_payload_len,
    },
    world::{Candidate, CandidateBatch, NoopTrace, TraceEvent, WorldView},
};
use krisix_cook::{
    BundleExtras, CookError, DecodeOptions,
    builder::{ActionDraft, BrainBuilder},
    cook_brain, cook_bundle, decode_bundle, extract_debug_symbols,
    htn_builder::{HtnDomainBuilder, PrimitiveDraft},
    symbols::DebugSymbolTable,
};
use krisix_htn::{
    EffectType, FactValue, PlannerLimits,
    domain::{FactCondition, FactEffect, FactEffectOp, TaskId},
    planner::{HtnPlanner, StepCommitOutcome},
    wire_section::{
        HTN_SCHEMA_VERSION, decode_domain_payload_owned, decode_htn_checkpoint_into,
        encode_htn_checkpoint, htn_checkpoint_len,
    },
};
use krisix_oracle::{adapter::SplitMix64, inspect_cooked};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, FloorPortal, GridConfig},
    wire_section::{
        SPATIAL_SCHEMA_VERSION, decode_eqs_checkpoint_into, decode_graph_checkpoint_into,
        decode_grid_config, encode_eqs_checkpoint, encode_graph_checkpoint, encode_grid_checkpoint,
        eqs_checkpoint_len, graph_checkpoint_len, grid_checkpoint_len, prepare_grid_wire_restore,
        publish_grid_wire_restore,
    },
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

struct StaticWorld;
impl WorldView for StaticWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let base = ((agent.0.wrapping_mul(17) ^ u64::from(input.0).wrapping_mul(31)) % 70 + 20)
            as f32
            / 100.0;
        let bonus = match target {
            TargetKey::Slot(SlotId(s)) => (s % 4) as f32 * 0.05,
            TargetKey::Entity(e) => (e % 3) as f32 * 0.03,
            _ => 0.0,
        };
        let s = base + bonus;
        NormalizedScore::try_new(if s > 1.0 { 1.0 } else { s })
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static CANDS: [Candidate; 3] = [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(3)),
            },
        ];
        CandidateBatch(&CANDS)
    }
}

fn build_rich_core_brain() -> krisix_cook::builder::BuiltBrain {
    let mut b = BrainBuilder::new(2, 1);
    let cover_pool = b.add_quota_pool("cover", 1, true);
    let tr = b.add_transient_slot("staged_flag", SlotValue::Bool(false));
    let _pe = b.add_persistent_slot("kills", SlotValue::Int(0));
    let lut = b
        .add_monotonic_lut(&[
            NormalizedScore::try_new(0.1).unwrap(),
            NormalizedScore::try_new(0.4).unwrap(),
            NormalizedScore::try_new(0.9).unwrap(),
        ])
        .unwrap();
    let s_idle = b.add_scope("idle", None, UnhandledCompletionPolicy::Stay);
    let s_combat = b.add_scope("combat", Some(s_idle), UnhandledCompletionPolicy::FailScope);

    let act_cover = b.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .aggregation(Aggregation::CompensatedProduct)
            .weight(UtilityValue::try_new(1.5).unwrap())
            .quota(cover_pool, TickDelta(4))
            .max_duration(TickDelta(6))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(1)),
                ResponseCurve::RationalSigmoid {
                    k: 4.0,
                    y0: NormalizedScore::try_new(0.1).unwrap(),
                    y1: NormalizedScore::ONE,
                },
            )
            .consideration(
                InputSource::SpatialProbe {
                    kind: ProbeKind(2),
                    on_unavailable: UnavailableProbePolicy::Fallback(
                        NormalizedScore::try_new(0.6).unwrap(),
                    ),
                },
                lut.as_curve(),
            ),
    );
    let act_watch = b.add_action(
        "overwatch",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .resources(ResourceMask(0b10))
            .aggregation(Aggregation::Minimum)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Polynomial {
                    exponent: 3,
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            )
            .consideration(
                InputSource::Agent(InputKey(2)),
                ResponseCurve::Step {
                    threshold: NormalizedScore::try_new(0.25).unwrap(),
                    below: NormalizedScore::try_new(0.2).unwrap(),
                    above: NormalizedScore::try_new(0.95).unwrap(),
                },
            ),
    );
    b.scope_action(s_idle, act_cover);
    b.scope_action(s_idle, act_watch);
    b.scope_action(s_combat, act_cover);
    b.scope_action(s_combat, act_watch);
    b.add_transition(
        s_idle,
        s_combat,
        1,
        10,
        TransitionTrigger::OnInputThreshold {
            input: InputKey(0),
            op: CompareOp::Ge,
            threshold: NormalizedScore::try_new(0.5).unwrap(),
        },
        &[krisix::brain::SlotWrite {
            persistent: false,
            slot_index: tr.0,
            op: krisix::brain::SlotWriteOp::Set(SlotValue::Bool(true)),
        }],
    );
    b.build().unwrap()
}

fn build_rich_htn_domain() -> krisix_cook::htn_builder::BuiltHtnDomain {
    let mut hb = HtnDomainBuilder::new();
    let f_alert = hb.add_bool_fact("alert", false);
    let f_ammo = hb.add_int_fact("ammo", 3);
    let f_hp = hb.add_score_fact("hp", NormalizedScore::try_new(0.85).unwrap());
    let f_target = hb.add_target_fact("target", TargetKey::Slot(SlotId(2)));

    let root = hb.add_compound("root");
    let sub = hb.add_compound("sub_engage");
    let p_cover = hb.add_primitive(
        "move_cover",
        PrimitiveDraft::new(ActionId(0))
            .target_fact(f_target)
            .precond(FactCondition::ScoreGte {
                key: f_hp.0,
                min: NormalizedScore::try_new(0.2).unwrap(),
            })
            .exec_cond(FactCondition::Eq {
                key: f_alert.0,
                value: FactValue::Bool(false),
            })
            .effect(FactEffect {
                key: f_ammo.0,
                op: FactEffectOp::AddInt(-1),
                effect_type: EffectType::PlanAndExecute,
            }),
    );
    let p_pause = hb.add_pause_plan("recon_pause");
    let p_watch = hb.add_primitive(
        "watch",
        PrimitiveDraft::new(ActionId(1))
            .precond(FactCondition::IntGte {
                key: f_ammo.0,
                min: 1,
            })
            .effect(FactEffect {
                key: f_alert.0,
                op: FactEffectOp::Set(FactValue::Bool(true)),
                effect_type: EffectType::PlanOnly,
            }),
    );
    hb.add_method(root, [], [p_cover, p_pause, sub]).unwrap();
    hb.add_method(sub, [], [p_watch]).unwrap();
    hb.build().unwrap()
}

#[test]
fn cook_brain_and_bundle_roundtrip_with_independent_wire_oracle_and_trajectory_parity() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let htn_built = build_rich_htn_domain();
    let grid_cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 2,
        layers: 2,
        origin_chunk_x: -1,
        origin_chunk_y: 3,
        update_policy: UpdatePolicy::Periodic { period: 2 },
        diffusion: 0.5,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(1024),
        max_portals: 4,
        tile_pool_pages: 48,
    };

    // 1. Standalone Core brain with optional DEBUG_SYMBOLS.
    let cooked_core = cook_brain(&built, true).unwrap();
    let (hdr, entries) = inspect_cooked(&cooked_core).unwrap();
    assert_eq!(hdr.magic, KRISIXBN_MAGIC);
    assert_eq!(hdr.version, 1);
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].kind, SectionKind::CORE.0);
    assert_eq!(entries[1].kind, SectionKind::DEBUG_SYMBOLS.0);

    // Core-only runtime reader cleanly skips optional DEBUG_SYMBOLS and binds identical brain_hash!
    let decoded_core = decode_brain_envelope_owned(&cooked_core.0, &WireLimits::default()).unwrap();
    assert_eq!(decoded_core.hash(), built.brain.hash());

    // Extract optional debug symbols & verify trace hydration!
    let syms = extract_debug_symbols(&cooked_core.0, &WireLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(syms, built.symbols);
    let hydrated = syms.hydrate_trace(
        TraceEvent {
            tick: Tick(7),
            agent: AgentId(42),
            stage_id: StageId::AtomicCommit,
        },
        Some(krisix::identity::ScopeId(1)),
        Some(ActionId(0)),
    );
    assert_eq!(hydrated.scope_name.as_deref(), Some("combat"));
    assert_eq!(hydrated.action_name.as_deref(), Some("take_cover"));
    assert!(hydrated.summary.contains("stage=AtomicCommit"));

    // 2. Full bundle (`CORE` + `SPATIAL_GRID` + `HTN_DOMAIN` + `DEBUG_SYMBOLS`).
    let bundle = cook_bundle(
        &built,
        BundleExtras::new()
            .with_spatial_grid(&grid_cfg)
            .with_htn_domain(&htn_built)
            .with_symbols(true),
    )
    .unwrap();
    // Independent Core-only wire oracle MUST reject unknown required SPATIAL_GRID(2),
    // and full-support wire oracle MUST decode all 4 sections!
    assert_eq!(
        inspect_cooked(&bundle).unwrap_err(),
        krisix_oracle::reference::RefWireError::UnknownRequired(SectionKind::SPATIAL_GRID.0)
    );
    let (_, b_entries) = krisix_oracle::reference::wire_with_support(&bundle.0, |k, v| {
        (k == SectionKind::SPATIAL_GRID.0 && v == SPATIAL_SCHEMA_VERSION)
            || (k == SectionKind::HTN_DOMAIN.0 && v == HTN_SCHEMA_VERSION)
    })
    .unwrap();
    assert_eq!(b_entries.len(), 4);

    // A Core-only reader MUST reject a bundle containing REQUIRED spatial/HTN sections!
    assert_eq!(
        EnvelopeView::parse_with_limits(&bundle.0, &WireLimits::default()).unwrap_err(),
        WireError::UnknownRequired(SectionKind::SPATIAL_GRID)
    );

    // Full-capability reader admits SPATIAL_GRID(1) + HTN_DOMAIN(1) and restores every artifact!
    let view = EnvelopeView::parse_with_support(&bundle.0, &WireLimits::default(), |kind, ver| {
        (kind == SectionKind::SPATIAL_GRID && ver == SPATIAL_SCHEMA_VERSION)
            || (kind == SectionKind::HTN_DOMAIN && ver == HTN_SCHEMA_VERSION)
    })
    .unwrap();
    let b_core = decode_brain_payload_owned(view.section(SectionKind::CORE).unwrap()).unwrap();
    assert_eq!(b_core.hash(), built.brain.hash());

    let b_grid_cfg = decode_grid_config(
        view.section(SectionKind::SPATIAL_GRID).unwrap(),
        FieldLayoutSkew(64), // different physical skew from authoring!
        64,
    )
    .unwrap();
    let g_orig = ChunkedGridField::new_owned(grid_cfg).unwrap();
    let g_wire = ChunkedGridField::new_owned(b_grid_cfg).unwrap();
    assert_eq!(g_orig.canonical_digest(), g_wire.canonical_digest());

    let b_htn =
        decode_domain_payload_owned(view.section(SectionKind::HTN_DOMAIN).unwrap()).unwrap();
    assert_eq!(b_htn.hash(), htn_built.bind().unwrap().hash());

    // 3. Builder-direct vs cooked-wire execution produce BIT-EXACT multi-tick digests!
    let run_brain = |brain: &krisix::brain::CompiledBrain<'_>| -> [u8; 32] {
        let mut k = Kernel::new_owned(brain, KernelConfig::uniform(8, 16)).unwrap();
        for i in 1..=8u64 {
            k.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
        }
        let mut batch = BatchOutput::new_owned(32, 32, false);
        let mut trace = NoopTrace;
        for t in 0..10 {
            let _ = k
                .tick_all(
                    &StaticWorld,
                    Tick(t),
                    8,
                    SimdMode::Auto,
                    ScoringMode::Pruned,
                    &mut batch,
                    &mut trace,
                    None,
                )
                .unwrap();
        }
        k.canonical_digest()
    };
    assert_eq!(run_brain(&built.brain), run_brain(&decoded_core));
}

#[test]
fn joint_krisixcp_v1_portable_checkpoint_matches_live_trajectory_across_layout_skew_and_unaligned_bytes()
 {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let htn_built = build_rich_htn_domain();
    let htn_dom = htn_built.bind().unwrap();
    let htn_lim = PlannerLimits {
        max_depth: 6,
        max_frames: 16,
        max_facts: 8,
        max_expansions: 128,
        max_plan_steps: 8,
        max_undo_entries: 16,
    };

    let mk_grid_cfg = |skew: u32| GridConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 2,
        floors: 2,
        layers: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(skew),
        max_portals: 4,
        tile_pool_pages: 96,
    };
    let graph_cfg = GraphConfig {
        layers: 2,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
    };
    let g_nodes = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
    ];
    let g_ro = [0u32, 1, 3, 4];
    let g_ci = [1u32, 0, 2, 1];
    let g_ew = [
        NormalizedScore::try_new(0.8).unwrap(),
        NormalizedScore::try_new(0.8).unwrap(),
        NormalizedScore::try_new(0.5).unwrap(),
        NormalizedScore::try_new(0.5).unwrap(),
    ];

    // Source host (`FieldLayoutSkew(0)`).
    let mut k_src = Kernel::new_owned(&built.brain, KernelConfig::uniform(6, 12)).unwrap();
    for i in 1..=6u64 {
        k_src.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
    }
    let mut grid_src = ChunkedGridField::new_owned(mk_grid_cfg(0)).unwrap();
    grid_src
        .set_wall(
            CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 2,
                local_y: 1,
            },
            true,
        )
        .unwrap();
    grid_src
        .add_portal(FloorPortal {
            from: CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 0,
                local_y: 0,
            },
            to: CellKey {
                chunk_x: 1,
                chunk_y: 1,
                floor: 1,
                local_x: 3,
                local_y: 3,
            },
            weight: NormalizedScore::try_new(0.75).unwrap(),
        })
        .unwrap();
    grid_src
        .splat_stamp(
            0,
            CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 1,
                local_y: 1,
            },
            3,
            UtilityValue::try_new(9.0).unwrap(),
        )
        .unwrap();

    let mut graph_src =
        TacticalGraphField::new_owned(graph_cfg, &g_nodes, &g_ro, &g_ci, &g_ew).unwrap();
    graph_src
        .set_node_value(0, 0, UtilityValue::try_new(6.5).unwrap())
        .unwrap();
    let mut eqs_src = EqsPool::new_owned(4, 3).unwrap();
    let _qid = eqs_src
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 3 },
                timeout: TickDelta(10),
            },
            graph_src.revision(),
            Tick(0),
        )
        .unwrap();
    let mut htn_src = HtnPlanner::new_owned(&htn_dom, htn_lim, AgentId(1)).unwrap();
    htn_src
        .begin_plan(TaskId(0), Tick(0), TickDelta(10), false)
        .unwrap();

    let mut batch = BatchOutput::new_owned(32, 32, false);
    let mut trace = NoopTrace;
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];

    // Run 4 ticks so every subsystem has rich mid-flight state (leases, mid-slice grid/graph,
    // mid-slice EQS, paused/staged HTN).
    for t in 0..4u64 {
        let _ = grid_src.step_slice(Tick(t), 19, SimdMode::Auto).unwrap();
        let _ = graph_src.step_slice(Tick(t), 2).unwrap();
        let _ = eqs_src
            .step_queries(
                Tick(t),
                1,
                &graph_src,
                |_, _| Some(UtilityValue::try_new(0.8).unwrap()),
                &mut wakes,
            )
            .unwrap();
        let _ = htn_src.step_plan(Tick(t), 2);
        let _ = k_src
            .tick_all(
                &StaticWorld,
                Tick(t),
                6,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        let pg = grid_src.prepare_commit(Tick(t)).unwrap();
        let pgr = graph_src.prepare_commit(Tick(t)).unwrap();
        let ph = htn_src
            .prepare_commit(Tick(t), StepCommitOutcome::None)
            .unwrap();
        grid_src.publish_commit(pg);
        graph_src.publish_commit(pgr);
        htn_src.publish_commit(ph);
    }

    // Encode unified 5-section `KRISIXCP v1` portable checkpoint!
    let mut k_snap = k_src.alloc_snapshot().unwrap();
    let mut gr_snap = graph_src.alloc_snapshot();
    let mut e_snap = eqs_src.alloc_snapshot();
    let mut h_snap = htn_src.alloc_snapshot();
    k_src.capture(&mut k_snap).unwrap();
    graph_src.capture(&mut gr_snap).unwrap();
    eqs_src.capture(&mut e_snap).unwrap();
    htn_src.capture(&mut h_snap).unwrap();

    let mut p_core = vec![0u8; snapshot_payload_len(&k_snap).unwrap()];
    encode_snapshot_payload(&k_snap, &mut p_core).unwrap();
    let mut p_grid = vec![0u8; grid_checkpoint_len(&grid_src).unwrap()];
    encode_grid_checkpoint(&grid_src, &mut p_grid).unwrap();
    let mut p_graph = vec![0u8; graph_checkpoint_len(&gr_snap).unwrap()];
    encode_graph_checkpoint(&gr_snap, &mut p_graph).unwrap();
    let mut p_eqs = vec![0u8; eqs_checkpoint_len(&e_snap).unwrap()];
    encode_eqs_checkpoint(&e_snap, &mut p_eqs).unwrap();
    let mut p_htn = vec![0u8; htn_checkpoint_len(&h_snap).unwrap()];
    encode_htn_checkpoint(&h_snap, &mut p_htn).unwrap();

    // Intentionally place envelope at unaligned offset `+1` to prove alignment-free parsing!
    let total_env =
        16 + 5 * 24 + p_core.len() + p_grid.len() + p_graph.len() + p_eqs.len() + p_htn.len();
    let mut raw_buf = vec![0xCCu8; total_env + 1];
    let cp_slice = {
        let mut sw = SectionWriter::new(&mut raw_buf[1..], KRISIXCP_MAGIC, 5).unwrap();
        sw.push(
            SectionKind::CORE,
            CORE_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            &p_core,
        )
        .unwrap();
        sw.push(
            SectionKind::SPATIAL_GRID,
            SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            &p_grid,
        )
        .unwrap();
        sw.push(
            SectionKind::SPATIAL_GRAPH,
            SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            &p_graph,
        )
        .unwrap();
        sw.push(
            SectionKind::SPATIAL_EQS,
            SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            &p_eqs,
        )
        .unwrap();
        sw.push(
            SectionKind::HTN_PLANNER,
            HTN_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            &p_htn,
        )
        .unwrap();
        sw.finish().unwrap()
    };

    // Destination host with DIFFERENT `FieldLayoutSkew(2048)`!
    let mut k_dst = Kernel::new_owned(&built.brain, KernelConfig::uniform(6, 12)).unwrap();
    let mut grid_dst = ChunkedGridField::new_owned(mk_grid_cfg(2048)).unwrap();
    let mut graph_dst =
        TacticalGraphField::new_owned(graph_cfg, &g_nodes, &g_ro, &g_ci, &g_ew).unwrap();
    let mut eqs_dst = EqsPool::new_owned(4, 3).unwrap();
    let mut htn_dst = HtnPlanner::new_owned(&htn_dom, htn_lim, AgentId(1)).unwrap();

    let mut kd_snap = k_dst.alloc_snapshot().unwrap();
    let mut grd_snap = graph_dst.alloc_snapshot();
    let mut ed_snap = eqs_dst.alloc_snapshot();
    let mut hd_snap = htn_dst.alloc_snapshot();

    // Joint atomic `validate all -> prepare all -> publish all` portable restore!
    let cp_view = EnvelopeView::parse_with_support(cp_slice, &WireLimits::default(), |k, v| {
        matches!(
            (k, v),
            (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION)
                | (SectionKind::SPATIAL_GRAPH, SPATIAL_SCHEMA_VERSION)
                | (SectionKind::SPATIAL_EQS, SPATIAL_SCHEMA_VERSION)
                | (SectionKind::HTN_PLANNER, HTN_SCHEMA_VERSION)
        )
    })
    .unwrap();
    assert_eq!(cp_view.header().magic, KRISIXCP_MAGIC);

    let (ce, cp) = cp_view.section_entry(SectionKind::CORE).unwrap();
    assert_eq!(
        (ce.flags, ce.schema_version),
        (SectionFlags::REQUIRED, CORE_SCHEMA_VERSION)
    );
    decode_snapshot_payload_into(cp, &mut kd_snap).unwrap();
    let (gre, grp) = cp_view.section_entry(SectionKind::SPATIAL_GRAPH).unwrap();
    assert_eq!(
        (gre.flags, gre.schema_version),
        (SectionFlags::REQUIRED, SPATIAL_SCHEMA_VERSION)
    );
    decode_graph_checkpoint_into(grp, &mut grd_snap).unwrap();
    let (ee, ep) = cp_view.section_entry(SectionKind::SPATIAL_EQS).unwrap();
    assert_eq!(
        (ee.flags, ee.schema_version),
        (SectionFlags::REQUIRED, SPATIAL_SCHEMA_VERSION)
    );
    decode_eqs_checkpoint_into(ep, &mut ed_snap).unwrap();
    let (he, hp) = cp_view.section_entry(SectionKind::HTN_PLANNER).unwrap();
    assert_eq!(
        (he.flags, he.schema_version),
        (SectionFlags::REQUIRED, HTN_SCHEMA_VERSION)
    );
    decode_htn_checkpoint_into(hp, &mut hd_snap).unwrap();

    let (ge, gp) = cp_view.section_entry(SectionKind::SPATIAL_GRID).unwrap();
    assert_eq!(
        (ge.flags, ge.schema_version),
        (SectionFlags::REQUIRED, SPATIAL_SCHEMA_VERSION)
    );
    let pk = k_dst.prepare_restore(&kd_snap).unwrap();
    let pg = prepare_grid_wire_restore(&grid_dst, gp).unwrap();
    let pgr = graph_dst.prepare_restore(&grd_snap).unwrap();
    let pe = eqs_dst.prepare_restore(&ed_snap).unwrap();
    let ph = htn_dst.prepare_restore(&hd_snap).unwrap();

    k_dst.publish_restore(&kd_snap, pk);
    publish_grid_wire_restore(&mut grid_dst, pg);
    graph_dst.publish_restore(&grd_snap, pgr);
    eqs_dst.publish_restore(&ed_snap, pe);
    htn_dst.publish_restore(&hd_snap, ph);

    // ALL 5 canonical digests MUST match BIT-FOR-BIT right after portable restore!
    assert_eq!(k_dst.canonical_digest(), k_src.canonical_digest());
    assert_eq!(grid_dst.canonical_digest(), grid_src.canonical_digest());
    assert_eq!(graph_dst.canonical_digest(), graph_src.canonical_digest());
    assert_eq!(eqs_dst.canonical_digest(), eqs_src.canonical_digest());
    assert_eq!(htn_dst.canonical_digest(), htn_src.canonical_digest());

    // Continue BOTH hosts for 15 more ticks -> EVERY tick remains BIT-EXACT identical!
    let mut batch2 = BatchOutput::new_owned(32, 32, false);
    for t in 4..19u64 {
        for (k, g, gr, eq, h, b) in [
            (
                &mut k_src,
                &mut grid_src,
                &mut graph_src,
                &mut eqs_src,
                &mut htn_src,
                &mut batch,
            ),
            (
                &mut k_dst,
                &mut grid_dst,
                &mut graph_dst,
                &mut eqs_dst,
                &mut htn_dst,
                &mut batch2,
            ),
        ] {
            let _ = g.step_slice(Tick(t), 23, SimdMode::Auto).unwrap();
            let _ = gr.step_slice(Tick(t), 2).unwrap();
            let _ = eq
                .step_queries(
                    Tick(t),
                    2,
                    gr,
                    |_, _| Some(UtilityValue::try_new(0.8).unwrap()),
                    &mut wakes,
                )
                .unwrap();
            let _ = h.step_plan(Tick(t), 3);
            let _ = k
                .tick_all(
                    &StaticWorld,
                    Tick(t),
                    6,
                    SimdMode::Auto,
                    ScoringMode::Pruned,
                    b,
                    &mut trace,
                    None,
                )
                .unwrap();
            let pg = g.prepare_commit(Tick(t)).unwrap();
            let pgr = gr.prepare_commit(Tick(t)).unwrap();
            let ph = h.prepare_commit(Tick(t), StepCommitOutcome::None).unwrap();
            g.publish_commit(pg);
            gr.publish_commit(pgr);
            h.publish_commit(ph);
        }
        assert_eq!(k_dst.canonical_digest(), k_src.canonical_digest(), "t={t}");
        assert_eq!(
            grid_dst.canonical_digest(),
            grid_src.canonical_digest(),
            "t={t}"
        );
        assert_eq!(
            graph_dst.canonical_digest(),
            graph_src.canonical_digest(),
            "t={t}"
        );
        assert_eq!(
            eqs_dst.canonical_digest(),
            eqs_src.canonical_digest(),
            "t={t}"
        );
        assert_eq!(
            htn_dst.canonical_digest(),
            htn_src.canonical_digest(),
            "t={t}"
        );
    }
}

#[test]
fn hostile_and_malformed_wire_payloads_never_panic_and_fail_closed() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let htn_built = build_rich_htn_domain();
    let htn_dom = htn_built.bind().unwrap();
    let htn_lim = PlannerLimits {
        max_depth: 6,
        max_frames: 8,
        max_facts: 8,
        max_expansions: 64,
        max_plan_steps: 8,
        max_undo_entries: 16,
    };

    let cooked_brain = cook_brain(&built, true).unwrap();
    let core_view =
        EnvelopeView::parse_with_limits(&cooked_brain.0, &WireLimits::default()).unwrap();
    let valid_brain_payload = core_view.section(SectionKind::CORE).unwrap();
    let valid_sym_payload = core_view.section(SectionKind::DEBUG_SYMBOLS).unwrap();
    let valid_htn_dom_payload = htn_built.encode_wire_payload().unwrap();

    // Capture valid checkpoints for every subsystem.
    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let mut k_snap = k.alloc_snapshot().unwrap();
    k.capture(&mut k_snap).unwrap();
    let mut k_cp_payload = vec![0u8; snapshot_payload_len(&k_snap).unwrap()];
    encode_snapshot_payload(&k_snap, &mut k_cp_payload).unwrap();
    let mut k_env_scratch = vec![0u8; k_cp_payload.len()];
    let mut k_env_buf = vec![0u8; 16 + 24 + k_cp_payload.len()];
    let valid_core_cp_env = encode_core_checkpoint(&k_snap, &mut k_env_scratch, &mut k_env_buf)
        .unwrap()
        .to_vec();

    let gcfg = GridConfig {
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
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 8,
    };
    let grid = ChunkedGridField::new_owned(gcfg).unwrap();
    let mut grid_cp = vec![0u8; grid_checkpoint_len(&grid).unwrap()];
    encode_grid_checkpoint(&grid, &mut grid_cp).unwrap();

    let grcfg = GraphConfig {
        layers: 1,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
    };
    let graph = TacticalGraphField::new_owned(
        grcfg,
        &[TargetKey::Entity(1), TargetKey::Entity(2)],
        &[0, 1, 2],
        &[1, 0],
        &[NormalizedScore::ONE, NormalizedScore::ONE],
    )
    .unwrap();
    let mut gr_snap = graph.alloc_snapshot();
    graph.capture(&mut gr_snap).unwrap();
    let mut graph_cp = vec![0u8; graph_checkpoint_len(&gr_snap).unwrap()];
    encode_graph_checkpoint(&gr_snap, &mut graph_cp).unwrap();

    let eqs = EqsPool::new_owned(2, 2).unwrap();
    let mut e_snap = eqs.alloc_snapshot();
    eqs.capture(&mut e_snap).unwrap();
    let mut eqs_cp = vec![0u8; eqs_checkpoint_len(&e_snap).unwrap()];
    encode_eqs_checkpoint(&e_snap, &mut eqs_cp).unwrap();

    let htn = HtnPlanner::new_owned(&htn_dom, htn_lim, AgentId(1)).unwrap();
    let mut h_snap = htn.alloc_snapshot();
    htn.capture(&mut h_snap).unwrap();
    let mut htn_cp = vec![0u8; htn_checkpoint_len(&h_snap).unwrap()];
    encode_htn_checkpoint(&h_snap, &mut htn_cp).unwrap();

    // 1. Wrong magic rejected by both brain and checkpoint decoders!
    assert_eq!(
        decode_brain_envelope_owned(&valid_core_cp_env, &WireLimits::default()).unwrap_err(),
        KrisixError::Wire(WireError::InvalidMagic)
    );
    let mut k_dst_snap = k.alloc_snapshot().unwrap();
    assert_eq!(
        decode_core_checkpoint_into(&cooked_brain.0, &WireLimits::default(), &mut k_dst_snap)
            .unwrap_err(),
        KrisixError::Wire(WireError::InvalidMagic)
    );

    // 2. Trailing byte rejected across EVERY codec!
    let with_trailer = |src: &[u8]| -> Vec<u8> {
        let mut v = src.to_vec();
        v.push(0x00);
        v
    };
    assert!(decode_brain_payload_owned(&with_trailer(valid_brain_payload)).is_err());
    assert!(decode_snapshot_payload_into(&with_trailer(&k_cp_payload), &mut k_dst_snap).is_err());
    assert!(!k_dst_snap.is_valid());
    assert!(prepare_grid_wire_restore(&grid, &with_trailer(&grid_cp)).is_err());
    assert!(decode_graph_checkpoint_into(&with_trailer(&graph_cp), &mut gr_snap).is_err());
    assert!(decode_eqs_checkpoint_into(&with_trailer(&eqs_cp), &mut e_snap).is_err());
    assert!(decode_domain_payload_owned(&with_trailer(&valid_htn_dom_payload)).is_err());
    assert!(decode_htn_checkpoint_into(&with_trailer(&htn_cp), &mut h_snap).is_err());
    assert!(DebugSymbolTable::decode_payload(&with_trailer(valid_sym_payload)).is_err());

    // 3. Truncation at EVERY prefix length fails cleanly with ZERO panics!
    for cut in 0..valid_brain_payload.len().min(64) {
        assert!(decode_brain_payload_owned(&valid_brain_payload[..cut]).is_err());
    }
    for cut in 0..k_cp_payload.len() {
        assert!(decode_snapshot_payload_into(&k_cp_payload[..cut], &mut k_dst_snap).is_err());
        assert!(!k_dst_snap.is_valid());
    }
    for cut in 0..grid_cp.len() {
        assert!(prepare_grid_wire_restore(&grid, &grid_cp[..cut]).is_err());
    }
    for cut in 0..graph_cp.len() {
        assert!(decode_graph_checkpoint_into(&graph_cp[..cut], &mut gr_snap).is_err());
    }
    for cut in 0..eqs_cp.len() {
        assert!(decode_eqs_checkpoint_into(&eqs_cp[..cut], &mut e_snap).is_err());
    }
    for cut in 0..valid_htn_dom_payload.len().min(64) {
        assert!(decode_domain_payload_owned(&valid_htn_dom_payload[..cut]).is_err());
    }
    for cut in 0..htn_cp.len() {
        assert!(decode_htn_checkpoint_into(&htn_cp[..cut], &mut h_snap).is_err());
    }

    // 3b. Exhaustive byte-by-byte 1-bit flip across EVERY byte of ALL 7 BLAKE3-verified Wire v1
    //     payloads so no non-canonical or unverified byte can exist in any codec!
    for idx in 0..valid_brain_payload.len() {
        let mut bad = valid_brain_payload.to_vec();
        bad[idx] ^= 1;
        assert!(
            decode_brain_payload_owned(&bad).is_err(),
            "exhaustive 1-bit flip at BRAIN byte {idx} must fail"
        );
    }
    for idx in 0..valid_htn_dom_payload.len() {
        let mut bad = valid_htn_dom_payload.to_vec();
        bad[idx] ^= 1;
        assert!(
            decode_domain_payload_owned(&bad).is_err(),
            "exhaustive 1-bit flip at HTN_DOMAIN byte {idx} must fail"
        );
    }
    for kidx in 0..k_cp_payload.len() {
        let mut bad_k = k_cp_payload.clone();
        bad_k[kidx] ^= 1;
        let k_ok = decode_snapshot_payload_into(&bad_k, &mut k_dst_snap)
            .and_then(|()| k.prepare_restore(&k_dst_snap).map(|_| ()));
        assert!(
            k_ok.is_err(),
            "exhaustive 1-bit flip at CORE cp byte {kidx} must fail"
        );
    }
    for gidx in 0..grid_cp.len() {
        let mut bad_g = grid_cp.clone();
        bad_g[gidx] ^= 1;
        assert!(
            prepare_grid_wire_restore(&grid, &bad_g).is_err(),
            "exhaustive 1-bit flip at GRID cp byte {gidx} must fail"
        );
    }
    for gridx in 0..graph_cp.len() {
        let mut bad_gr = graph_cp.clone();
        bad_gr[gridx] ^= 1;
        let gr_ok = decode_graph_checkpoint_into(&bad_gr, &mut gr_snap)
            .and_then(|()| graph.prepare_restore(&gr_snap).map(|_| ()));
        assert!(
            gr_ok.is_err(),
            "exhaustive 1-bit flip at GRAPH cp byte {gridx} must fail"
        );
    }
    for eidx in 0..eqs_cp.len() {
        let mut bad_eq = eqs_cp.clone();
        bad_eq[eidx] ^= 1;
        let eq_ok = decode_eqs_checkpoint_into(&bad_eq, &mut e_snap)
            .and_then(|()| eqs.prepare_restore(&e_snap).map(|_| ()));
        assert!(
            eq_ok.is_err(),
            "exhaustive 1-bit flip at EQS cp byte {eidx} must fail"
        );
    }
    for hidx in 0..htn_cp.len() {
        let mut bad_h = htn_cp.clone();
        bad_h[hidx] ^= 1;
        let h_ok = decode_htn_checkpoint_into(&bad_h, &mut h_snap)
            .and_then(|()| htn.prepare_restore(&h_snap).map(|_| ()));
        assert!(
            h_ok.is_err(),
            "exhaustive 1-bit flip at HTN cp byte {hidx} must fail"
        );
    }

    // 4. Randomized 1-bit-flip hostility sweep across ALL 8 payloads: zero panics & EVERY single
    //    1-bit flip on all 7 BLAKE3-verified codecs MUST fail closed!
    let mut rng = SplitMix64::new(0x0004_BAAD_F00D);
    for _ in 0..200 {
        let mut bad_b = valid_brain_payload.to_vec();
        let idx = rng.next_usize(bad_b.len());
        bad_b[idx] ^= 1 << ((rng.next_u64() % 8) as u8);
        assert!(decode_brain_payload_owned(&bad_b).is_err());

        let mut bad_d = valid_htn_dom_payload.to_vec();
        let didx = rng.next_usize(bad_d.len());
        bad_d[didx] ^= 1 << ((rng.next_u64() % 8) as u8);
        assert!(decode_domain_payload_owned(&bad_d).is_err());

        let mut bad_k = k_cp_payload.clone();
        let kidx = rng.next_usize(bad_k.len());
        bad_k[kidx] ^= 1 << ((rng.next_u64() % 8) as u8);
        let k_ok = decode_snapshot_payload_into(&bad_k, &mut k_dst_snap)
            .and_then(|()| k.prepare_restore(&k_dst_snap).map(|_| ()));
        assert!(k_ok.is_err(), "1-bit flip at CORE cp byte {kidx} must fail");

        let mut bad_g = grid_cp.clone();
        let gidx = rng.next_usize(bad_g.len());
        bad_g[gidx] ^= 1 << ((rng.next_u64() % 8) as u8);
        assert!(
            prepare_grid_wire_restore(&grid, &bad_g).is_err(),
            "1-bit flip at GRID cp byte {gidx} must fail"
        );

        let mut bad_gr = graph_cp.clone();
        let gridx = rng.next_usize(bad_gr.len());
        bad_gr[gridx] ^= 1 << ((rng.next_u64() % 8) as u8);
        let gr_ok = decode_graph_checkpoint_into(&bad_gr, &mut gr_snap)
            .and_then(|()| graph.prepare_restore(&gr_snap).map(|_| ()));
        assert!(
            gr_ok.is_err(),
            "1-bit flip at GRAPH cp byte {gridx} must fail"
        );

        let mut bad_eq = eqs_cp.clone();
        let eidx = rng.next_usize(bad_eq.len());
        bad_eq[eidx] ^= 1 << ((rng.next_u64() % 8) as u8);
        let eq_ok = decode_eqs_checkpoint_into(&bad_eq, &mut e_snap)
            .and_then(|()| eqs.prepare_restore(&e_snap).map(|_| ()));
        assert!(eq_ok.is_err(), "1-bit flip at EQS cp byte {eidx} must fail");

        let mut bad_h = htn_cp.clone();
        let hidx = rng.next_usize(bad_h.len());
        bad_h[hidx] ^= 1 << ((rng.next_u64() % 8) as u8);
        let h_ok = decode_htn_checkpoint_into(&bad_h, &mut h_snap)
            .and_then(|()| htn.prepare_restore(&h_snap).map(|_| ()));
        assert!(h_ok.is_err(), "1-bit flip at HTN cp byte {hidx} must fail");

        let mut bad_sym = valid_sym_payload.to_vec();
        let sidx = rng.next_usize(bad_sym.len());
        bad_sym[sidx] ^= 1 << ((rng.next_u64() % 8) as u8);
        let _ = DebugSymbolTable::decode_payload(&bad_sym);
    }

    // 5. Verify TRUE Tile-CoW exhaustion during `prepare_grid_wire_restore` fails closed cleanly!
    // `tile_pool_pages: 2` for a 1-tile grid => 0 free pages when 1 snapshot pins the front page!
    let tight_cfg = GridConfig {
        tile_pool_pages: 2,
        ..gcfg
    };
    let mut tight_grid = ChunkedGridField::new_owned(tight_cfg).unwrap();
    let mut tight_pin = tight_grid.alloc_snapshot().unwrap();
    tight_grid.capture(&mut tight_pin).unwrap();
    assert_eq!(
        prepare_grid_wire_restore(&tight_grid, &grid_cp).unwrap_err(),
        krisix_spatial::SpatialError::CapacityExceeded
    );
    tight_grid.recycle(&mut tight_pin);
    // Once unpinned, the exact same restore succeeds cleanly!
    let prep_ok = prepare_grid_wire_restore(&tight_grid, &grid_cp).unwrap();
    publish_grid_wire_restore(&mut tight_grid, prep_ok);
    assert_eq!(tight_grid.canonical_digest(), grid.canonical_digest());
}

#[test]
fn frozen_v1_wire_determinism_is_byte_exact_across_repeated_cooks() {
    let _guard = DeterministicFpGuard::enter();
    let b1 = build_rich_core_brain();
    let b2 = build_rich_core_brain();
    let h1 = build_rich_htn_domain();
    let h2 = build_rich_htn_domain();
    let c1 = cook_bundle(
        &b1,
        BundleExtras::new().with_htn_domain(&h1).with_symbols(true),
    )
    .unwrap();
    let c2 = cook_bundle(
        &b2,
        BundleExtras::new().with_htn_domain(&h2).with_symbols(true),
    )
    .unwrap();
    assert_eq!(c1.0, c2.0, "cooked KRISIXBN v1 bytes must be deterministic");
    // Verify header fields follow the frozen v1 specification byte-for-byte.
    assert_eq!(&c1.0[0..8], &KRISIXBN_MAGIC);
    assert_eq!(u16::from_le_bytes([c1.0[8], c1.0[9]]), 1);
    assert_eq!(u16::from_le_bytes([c1.0[10], c1.0[11]]), 0);
    assert_eq!(
        u32::from_le_bytes([c1.0[12], c1.0[13], c1.0[14], c1.0[15]]),
        3
    );

    // Stripped build (no symbols) extracts `Ok(None)` cleanly.
    let stripped = cook_brain(&b1, false).unwrap();
    assert_eq!(
        extract_debug_symbols(&stripped.0, &WireLimits::default()).unwrap(),
        None
    );

    // Checked-in historical Wire v1 golden fixtures (ADR-0008, ADR-0010 Release Blocker #4).
    // Decoding directly from raw frozen bytes MUST stay bit-exact across future releases!
    const FROZEN_V1_KRISIXBN: [u8; 190] = [
        0x4b, 0x52, 0x49, 0x53, 0x49, 0x58, 0x42, 0x4e, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
        0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x28, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x96, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xd8, 0xca, 0x9c, 0x87, 0x34,
        0x7a, 0x55, 0x7b, 0x77, 0x79, 0x46, 0x9f, 0x49, 0xd5, 0x76, 0xc9, 0x0e, 0x32, 0x77, 0x9a,
        0xa9, 0x31, 0xd2, 0x59, 0xae, 0x5a, 0x7f, 0x97, 0x87, 0x1e, 0xf5, 0x8d, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    let hist_brain =
        decode_brain_envelope_owned(&FROZEN_V1_KRISIXBN, &WireLimits::default()).unwrap();
    // 2. Freshly cooking/encoding the identical semantic model MUST match frozen v1 byte-for-byte!
    let mut min_b = BrainBuilder::new(1, 1);
    let s0 = min_b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let a0 = min_b.add_action("idle", ActionDraft::new(ChannelId(0)));
    min_b.scope_action(s0, a0);
    let min_built = min_b.build().unwrap();
    let min_cooked = cook_brain(&min_built, false).unwrap();
    assert_eq!(min_cooked.0.as_slice(), &FROZEN_V1_KRISIXBN);
    assert_eq!(hist_brain.hash(), min_built.brain.hash());
}

#[test]
fn frozen_checkpoint_with_active_leases_transient_writes_and_logical_limits() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let mut cfg = KernelConfig::for_brain(&built.brain, 4, 3);
    cfg.mandatory = krisix::scheduler::MandatoryLimits {
        max_feedback: 7,
        max_events_and_invalidations: 8,
        max_due_deadlines: 9,
        max_expiring_leases: 10,
        max_extension_mandatory: 11,
    };
    let mut live = Kernel::new_owned(&built.brain, cfg).unwrap();
    for id in [2, 3] {
        live.spawn_agent(AgentId(id), PhaseSlot(0)).unwrap();
    }
    let mut batch = live.alloc_batch_output(false);
    let mut run = |k: &mut Kernel<'_, '_>, t| {
        k.tick_all(
            &StaticWorld,
            Tick(t),
            4,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
    };
    run(&mut live, 0);
    run(&mut live, 1);
    let mut snap = live.alloc_snapshot().unwrap();
    live.capture(&mut snap).unwrap();
    let len = snapshot_payload_len(&snap).unwrap();
    let mut scratch = vec![0; len];
    let mut buf = vec![0; 40 + len];
    let bytes = encode_core_checkpoint(&snap, &mut scratch, &mut buf).unwrap();
    let frozen = include_bytes!("m4_wire_and_cook/active-v1.krisixcp");
    assert_eq!(bytes, frozen);

    let mut restored = Kernel::new_owned(&built.brain, cfg).unwrap();
    let mut decoded = restored.alloc_snapshot().unwrap();
    decode_core_checkpoint_into(frozen, &WireLimits::default(), &mut decoded).unwrap();
    let mut more_leases = cfg;
    more_leases.max_leases += 1;
    let mut more_feedback = cfg;
    more_feedback.mandatory.max_feedback += 1;
    for other in [more_leases, more_feedback] {
        let incompatible = Kernel::new_owned(&built.brain, other).unwrap();
        assert_eq!(
            incompatible.prepare_restore(&decoded).unwrap_err(),
            KrisixError::RestoreFailed
        );
    }
    restored.restore(&decoded).unwrap();
    assert_eq!(restored.canonical_digest(), live.canonical_digest());
    assert!(restored.live_leases() > 0);
    assert!(restored.committed_slots().len() >= 2);
    assert_eq!(
        restored.agent_transient_slot(AgentId(2), 0),
        Some(SlotValue::Bool(true))
    );
    restored.capture(&mut decoded).unwrap();
    let mut roundtrip = vec![0; 40 + len];
    assert_eq!(
        encode_core_checkpoint(&decoded, &mut scratch, &mut roundtrip).unwrap(),
        frozen
    );
    for t in 2..12 {
        run(&mut live, t);
        run(&mut restored, t);
        assert_eq!(
            restored.canonical_digest(),
            live.canonical_digest(),
            "tick {t}"
        );
        assert_eq!(restored.committed_events(), live.committed_events());
    }
}

#[test]
fn joint_five_section_portable_restore_failure_injection_is_atomic_and_retryable() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let htn_built = build_rich_htn_domain();
    let htn_dom = htn_built.bind().unwrap();
    let htn_lim = PlannerLimits {
        max_depth: 6,
        max_frames: 16,
        max_facts: 8,
        max_expansions: 128,
        max_plan_steps: 8,
        max_undo_entries: 16,
    };

    let grid_cfg = GridConfig {
        chunk_size: 4,
        chunks_x: 1,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 16,
    };
    let graph_cfg = GraphConfig {
        layers: 1,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
    };
    let nodes = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let ro = [0u32, 1, 2];
    let ci = [1u32, 0];
    let ew = [NormalizedScore::ONE, NormalizedScore::ONE];

    // Source world at tick 2.
    let mut k_src = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    k_src.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    k_src.spawn_agent(AgentId(2), PhaseSlot(1)).unwrap();
    let mut g_src = ChunkedGridField::new_owned(grid_cfg).unwrap();
    g_src
        .splat_stamp(
            0,
            CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 1,
                local_y: 1,
            },
            1,
            UtilityValue::try_new(5.0).unwrap(),
        )
        .unwrap();
    let mut gr_src = TacticalGraphField::new_owned(graph_cfg, &nodes, &ro, &ci, &ew).unwrap();
    gr_src
        .set_node_value(0, 0, UtilityValue::try_new(4.0).unwrap())
        .unwrap();
    let mut eq_src = EqsPool::new_owned(2, 2).unwrap();
    let _ = eq_src
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 1,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 1 },
                timeout: TickDelta(5),
            },
            gr_src.revision(),
            Tick(0),
        )
        .unwrap();
    let mut h_src = HtnPlanner::new_owned(&htn_dom, htn_lim, AgentId(1)).unwrap();
    h_src
        .begin_plan(TaskId(0), Tick(0), TickDelta(5), false)
        .unwrap();

    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 2];
    let mut earlier_grid = Vec::new();
    for t in 0..2u64 {
        let _ = g_src.step_slice(Tick(t), 16, SimdMode::Auto).unwrap();
        let _ = gr_src.step_slice(Tick(t), 2).unwrap();
        let _ = eq_src
            .step_queries(
                Tick(t),
                1,
                &gr_src,
                |_, _| Some(UtilityValue::try_new(0.7).unwrap()),
                &mut wakes,
            )
            .unwrap();
        let _ = h_src.step_plan(Tick(t), 2);
        let _ = k_src
            .tick_all(
                &StaticWorld,
                Tick(t),
                4,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        let pg = g_src.prepare_commit(Tick(t)).unwrap();
        let pgr = gr_src.prepare_commit(Tick(t)).unwrap();
        let ph = h_src
            .prepare_commit(Tick(t), StepCommitOutcome::None)
            .unwrap();
        g_src.publish_commit(pg);
        gr_src.publish_commit(pgr);
        h_src.publish_commit(ph);
        if t == 0 {
            earlier_grid.resize(grid_checkpoint_len(&g_src).unwrap(), 0);
            encode_grid_checkpoint(&g_src, &mut earlier_grid).unwrap();
        }
    }

    // Encode valid source payloads.
    let mut ks_src = k_src.alloc_snapshot().unwrap();
    let mut grs_src = gr_src.alloc_snapshot();
    let mut eqs_src = eq_src.alloc_snapshot();
    let mut hs_src = h_src.alloc_snapshot();
    k_src.capture(&mut ks_src).unwrap();
    gr_src.capture(&mut grs_src).unwrap();
    eq_src.capture(&mut eqs_src).unwrap();
    h_src.capture(&mut hs_src).unwrap();

    let mut p_core = vec![0u8; snapshot_payload_len(&ks_src).unwrap()];
    encode_snapshot_payload(&ks_src, &mut p_core).unwrap();
    let mut p_grid = vec![0u8; grid_checkpoint_len(&g_src).unwrap()];
    encode_grid_checkpoint(&g_src, &mut p_grid).unwrap();
    let mut p_graph = vec![0u8; graph_checkpoint_len(&grs_src).unwrap()];
    encode_graph_checkpoint(&grs_src, &mut p_graph).unwrap();
    let mut p_eqs = vec![0u8; eqs_checkpoint_len(&eqs_src).unwrap()];
    encode_eqs_checkpoint(&eqs_src, &mut p_eqs).unwrap();
    let mut p_htn = vec![0u8; htn_checkpoint_len(&hs_src).unwrap()];
    encode_htn_checkpoint(&hs_src, &mut p_htn).unwrap();

    // Destination world holds a DIFFERENT live state that MUST remain untouched on any failure.
    let mut k_dst = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    k_dst.spawn_agent(AgentId(99), PhaseSlot(0)).unwrap();
    let mut g_dst = ChunkedGridField::new_owned(grid_cfg).unwrap();
    g_dst
        .splat_stamp(
            0,
            CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 3,
                local_y: 3,
            },
            0,
            UtilityValue::try_new(2.0).unwrap(),
        )
        .unwrap();
    let mut gr_dst = TacticalGraphField::new_owned(graph_cfg, &nodes, &ro, &ci, &ew).unwrap();
    gr_dst
        .set_node_value(0, 1, UtilityValue::try_new(9.0).unwrap())
        .unwrap();
    let mut eq_dst = EqsPool::new_owned(2, 2).unwrap();
    let mut h_dst = HtnPlanner::new_owned(&htn_dom, htn_lim, AgentId(1)).unwrap();

    let d_before = (
        k_dst.canonical_digest(),
        g_dst.canonical_digest(),
        gr_dst.canonical_digest(),
        eq_dst.canonical_digest(),
        h_dst.canonical_digest(),
    );

    let mut ks_dst = k_dst.alloc_snapshot().unwrap();
    let mut grs_dst = gr_dst.alloc_snapshot();
    let mut eqs_dst = eq_dst.alloc_snapshot();
    let mut hs_dst = h_dst.alloc_snapshot();

    // Extension work may span frames. Its internal progress timestamps are not
    // capture ticks. Bind the five payloads to one host history entry instead.
    struct Capture {
        tick: Tick,
        hashes: [blake3::Hash; 5],
    }
    let sections: [&[u8]; 5] = [&p_core, &p_grid, &p_graph, &p_eqs, &p_htn];
    let capture = Capture {
        tick: ks_src.min_next_tick(),
        hashes: sections.map(blake3::hash),
    };
    assert_eq!(capture.tick, Tick(2));
    assert_ne!(earlier_grid, p_grid);
    prepare_grid_wire_restore(&g_dst, &earlier_grid).unwrap();

    #[allow(clippy::too_many_arguments)]
    fn try_joint_restore(
        capture: &Capture,
        sections: [&[u8]; 5],
        k: &mut Kernel<'_, '_>,
        g: &mut ChunkedGridField<'_>,
        gr: &mut TacticalGraphField<'_>,
        eq: &mut EqsPool<'_>,
        h: &mut HtnPlanner<'_, '_>,
        ks: &mut krisix::snapshot::KrisixSnapshot,
        grs: &mut krisix_spatial::graph::GraphSnapshot,
        eqs: &mut krisix_spatial::eqs::EqsSnapshot,
        hs: &mut krisix_htn::planner::HtnSnapshot,
    ) -> Result<(), &'static str> {
        let [c_bytes, g_bytes, gr_bytes, eq_bytes, h_bytes] = sections;
        decode_snapshot_payload_into(c_bytes, ks).map_err(|_| "core_decode")?;
        decode_graph_checkpoint_into(gr_bytes, grs).map_err(|_| "graph_decode")?;
        decode_eqs_checkpoint_into(eq_bytes, eqs).map_err(|_| "eqs_decode")?;
        decode_htn_checkpoint_into(h_bytes, hs).map_err(|_| "htn_decode")?;
        let pk = k.prepare_restore(ks).map_err(|_| "core_prepare")?;
        let pg = prepare_grid_wire_restore(g, g_bytes).map_err(|_| "grid_prepare")?;
        let pgr = gr.prepare_restore(grs).map_err(|_| "graph_prepare")?;
        let pe = eq.prepare_restore(eqs).map_err(|_| "eqs_prepare")?;
        let ph = h.prepare_restore(hs).map_err(|_| "htn_prepare")?;
        if ks.min_next_tick() != capture.tick || sections.map(blake3::hash) != capture.hashes {
            return Err("capture_mismatch");
        }
        k.publish_restore(ks, pk);
        publish_grid_wire_restore(g, pg);
        gr.publish_restore(grs, pgr);
        eq.publish_restore(eqs, pe);
        h.publish_restore(hs, ph);
        Ok(())
    }

    // Inject failure into each of the 5 participants (including digest tamper on GRID & EQS)!
    for fault in 0..8 {
        let mut bc = p_core.clone();
        let mut bg = p_grid.clone();
        let mut bgr = p_graph.clone();
        let mut beq = p_eqs.clone();
        let mut bh = p_htn.clone();
        match fault {
            0 => bc[4] ^= 0xFF,  // corrupt core brain_hash -> core_prepare error
            1 => bg[0] ^= 0xFF,  // corrupt grid config_hash -> grid_prepare error
            2 => bgr[0] ^= 0xFF, // corrupt graph topology_hash -> graph_prepare error
            3 => beq[0] ^= 0xFF, // corrupt EQS canonical_digest -> eqs_prepare error
            4 => bh[0] ^= 0xFF,  // corrupt HTN domain_hash -> htn_prepare error
            5 => bg[32] ^= 0x01, // corrupt GRID expected_digest -> grid_prepare error (NO publish panic!)
            6 => bg.clone_from(&earlier_grid), // valid grid captured one frame earlier
            7 => (),             // intact sections with the wrong host tick
            _ => unreachable!(),
        }
        let wrong_tick = Capture {
            tick: Tick(1),
            ..capture
        };
        let res = try_joint_restore(
            if fault == 7 { &wrong_tick } else { &capture },
            [&bc, &bg, &bgr, &beq, &bh],
            &mut k_dst,
            &mut g_dst,
            &mut gr_dst,
            &mut eq_dst,
            &mut h_dst,
            &mut ks_dst,
            &mut grs_dst,
            &mut eqs_dst,
            &mut hs_dst,
        );
        if fault >= 6 {
            assert_eq!(res, Err("capture_mismatch"));
        }
        assert!(res.is_err(), "fault {fault} must abort joint restore");
        assert_eq!(
            (
                k_dst.canonical_digest(),
                g_dst.canonical_digest(),
                gr_dst.canonical_digest(),
                eq_dst.canonical_digest(),
                h_dst.canonical_digest(),
            ),
            d_before,
            "fault {fault} must leave all 5 subsystems untouched"
        );
    }

    // Retry with intact 5-section checkpoint -> MUST succeed & match source bit-for-bit!
    try_joint_restore(
        &capture,
        sections,
        &mut k_dst,
        &mut g_dst,
        &mut gr_dst,
        &mut eq_dst,
        &mut h_dst,
        &mut ks_dst,
        &mut grs_dst,
        &mut eqs_dst,
        &mut hs_dst,
    )
    .unwrap();
    assert_eq!(k_dst.canonical_digest(), k_src.canonical_digest());
    assert_eq!(g_dst.canonical_digest(), g_src.canonical_digest());
    assert_eq!(gr_dst.canonical_digest(), gr_src.canonical_digest());
    assert_eq!(eq_dst.canonical_digest(), eq_src.canonical_digest());
    assert_eq!(h_dst.canonical_digest(), h_src.canonical_digest());
}

#[test]
fn m4_audit_regressions_locked() {
    let _guard = DeterministicFpGuard::enter();

    // P1-5: Authoritative extension sections marked OPTIONAL MUST fail with InvalidFlags in BOTH
    // production EnvelopeView and independent wire oracle!
    for kind in [
        SectionKind::CORE,
        SectionKind::SPATIAL_GRID,
        SectionKind::SPATIAL_GRAPH,
        SectionKind::SPATIAL_EQS,
        SectionKind::HTN_DOMAIN,
        SectionKind::HTN_PLANNER,
    ] {
        let mut buf = [0u8; 64];
        let mut sw = SectionWriter::new(&mut buf, KRISIXBN_MAGIC, 1).unwrap();
        assert_eq!(
            sw.push(kind, 1, SectionFlags::OPTIONAL, &[]),
            Err(WireError::InvalidFlags)
        );
        // Forge raw bytes directly to verify parser + independent oracle both reject!
        let mut raw = [0u8; 40];
        raw[0..8].copy_from_slice(&KRISIXBN_MAGIC);
        raw[8..10].copy_from_slice(&1u16.to_le_bytes());
        raw[12..16].copy_from_slice(&1u32.to_le_bytes());
        raw[16..20].copy_from_slice(&kind.0.to_le_bytes());
        raw[20..22].copy_from_slice(&1u16.to_le_bytes());
        raw[22..24].copy_from_slice(&0u16.to_le_bytes()); // OPTIONAL!
        raw[24..32].copy_from_slice(&40u64.to_le_bytes());
        raw[32..40].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            EnvelopeView::parse_with_limits(&raw, &WireLimits::default()).unwrap_err(),
            WireError::InvalidFlags
        );
        assert_eq!(
            krisix_oracle::reference::wire_with_support(&raw, |_, _| true).unwrap_err(),
            krisix_oracle::reference::RefWireError::InvalidFlags
        );
    }

    // P0-2: OOM allocation bombs rejected upfront before Vec::with_capacity!
    let mut bomb_htn = vec![0u8; 36 + 100_000 * 3];
    bomb_htn[32..36].copy_from_slice(&100_000u32.to_le_bytes()); // fact_count > u16::MAX
    assert_eq!(
        decode_domain_payload_owned(&bomb_htn).unwrap_err(),
        krisix_htn::HtnError::InvalidDomain
    );

    let mut bomb_core = vec![0u8; 43 + 100_000 * 23];
    bomb_core[35] = 1; // cadence
    bomb_core[32] = 1; // num_channels
    bomb_core[39..43].copy_from_slice(&100_000u32.to_le_bytes()); // scope_count > u16::MAX
    assert_eq!(
        decode_brain_payload_owned(&bomb_core).unwrap_err(),
        KrisixError::InvalidBrain
    );

    // P0-3: Non-canonical `-0.0` and subnormal `RationalSigmoid::k` rejected!
    {
        let mut b = BrainBuilder::new(1, 1);
        let s = b.add_scope("s", None, UnhandledCompletionPolicy::Stay);
        let a = b.add_action(
            "a",
            ActionDraft::new(ChannelId(0)).consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::RationalSigmoid {
                    k: -0.0,
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
        );
        b.scope_action(s, a);
        assert_eq!(b.build().unwrap_err(), krisix_cook::CookError::InvalidBrain);

        let mut b2 = BrainBuilder::new(1, 1);
        let s2 = b2.add_scope("s", None, UnhandledCompletionPolicy::Stay);
        let a2 = b2.add_action(
            "a",
            ActionDraft::new(ChannelId(0)).consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::RationalSigmoid {
                    k: f32::from_bits(1), // binary32 subnormal
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
        );
        b2.scope_action(s2, a2);
        assert_eq!(
            b2.build().unwrap_err(),
            krisix_cook::CookError::InvalidBrain
        );
    }

    // P1-4: `decode_core_checkpoint_into` MUST clear `dst.valid = false` on envelope error!
    {
        let built = build_rich_core_brain();
        let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(2, 4)).unwrap();
        k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
        let mut snap = k.alloc_snapshot().unwrap();
        k.capture(&mut snap).unwrap();
        assert!(snap.is_valid());
        assert!(
            decode_core_checkpoint_into(b"BADMAGIC", &WireLimits::default(), &mut snap).is_err()
        );
        assert!(!snap.is_valid(), "envelope error must invalidate stale dst");
    }

    // P0-5: EQS physical slot order MUST NOT leak onto wire bytes!
    {
        let graph_cfg = GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.4,
            decay: 0.05,
        };
        let graph = TacticalGraphField::new_owned(
            graph_cfg,
            &[TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))],
            &[0, 1, 2],
            &[1, 0],
            &[NormalizedScore::ONE, NormalizedScore::ONE],
        )
        .unwrap();
        let req = |agent: u64| EqsRequest {
            agent: AgentId(agent),
            top_k: 2,
            restart_policy: EqsRestartPolicy::FailOnChange,
            timeout: TickDelta(5),
        };
        // Pool A: submit 1 (slot 0), submit 2 (slot 1), release 1, submit 3 (reuses slot 0!).
        let mut a = EqsPool::new_owned(2, 2).unwrap();
        let q1 = a.submit(req(1), graph.revision(), Tick(0)).unwrap();
        let _q2 = a.submit(req(2), graph.revision(), Tick(0)).unwrap();
        a.release(q1);
        let _q3 = a.submit(req(3), graph.revision(), Tick(0)).unwrap();
        let mut sa = a.alloc_snapshot();
        a.capture(&mut sa).unwrap();
        let mut ba = vec![0u8; eqs_checkpoint_len(&sa).unwrap()];
        encode_eqs_checkpoint(&sa, &mut ba).unwrap();

        // Pool B: submit 1 (slot 0), release 1, submit 2 (slot 0), submit 3 (slot 1).
        let mut b = EqsPool::new_owned(2, 2).unwrap();
        let qb1 = b.submit(req(1), graph.revision(), Tick(0)).unwrap();
        b.release(qb1);
        let _qb2 = b.submit(req(2), graph.revision(), Tick(0)).unwrap();
        let _qb3 = b.submit(req(3), graph.revision(), Tick(0)).unwrap();
        let mut sb = b.alloc_snapshot();
        b.capture(&mut sb).unwrap();
        let mut bb = vec![0u8; eqs_checkpoint_len(&sb).unwrap()];
        encode_eqs_checkpoint(&sb, &mut bb).unwrap();

        assert_eq!(a.canonical_digest(), b.canonical_digest());
        assert_eq!(
            ba, bb,
            "EQS wire bytes must be independent of physical slot layout"
        );
    }

    // P2-2: Unsorted DebugSymbolTable keys rejected with Unsorted, wrong version -> UnsupportedVersion!
    {
        let mut raw = Vec::new();
        // 1 map (scopes) with 2 unsorted entries: key=2 then key=1, plus 5 empty maps.
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.push(b'b');
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.push(b'a');
        for _ in 0..5 {
            raw.extend_from_slice(&0u32.to_le_bytes());
        }
        assert_eq!(
            DebugSymbolTable::decode_payload(&raw).unwrap_err(),
            krisix_cook::CookError::Wire(WireError::Unsorted)
        );

        let mut env = [0u8; 64];
        let mut sw = SectionWriter::new(&mut env, KRISIXBN_MAGIC, 1).unwrap();
        sw.push(SectionKind::DEBUG_SYMBOLS, 99, SectionFlags::OPTIONAL, &[])
            .unwrap();
        let bytes = sw.finish().unwrap();
        assert_eq!(
            extract_debug_symbols(bytes, &WireLimits::default()).unwrap_err(),
            krisix_cook::CookError::Wire(WireError::UnsupportedVersion)
        );
    }
}

#[path = "m4_wire_and_cook/regressions.rs"]
mod regressions;
