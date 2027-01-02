#![forbid(unsafe_code)]

use super::*;

#[test]
fn cook_brain_and_bundle_roundtrip_with_independent_wire_oracle_and_trajectory_parity() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let htn_built = build_rich_htn_domain();
    let grid_cfg = GridConfig {
        layer_params: Default::default(),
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
    use krisix::{identity::ScopeId, world::TraceDetail};
    let event = TraceEvent {
        tick: Tick(7),
        agent: AgentId(42),
        stage_id: StageId::MandatoryInvalidations,
        detail: TraceDetail::ScopeTransition {
            from: ScopeId(0),
            to: ScopeId(1),
        },
    };
    assert_eq!(
        syms.hydrate_trace(event).scope_name.as_deref(),
        Some("combat")
    );
    let hydrated = syms.hydrate_trace(TraceEvent {
        stage_id: StageId::GlobalQuotaArbitration,
        detail: TraceDetail::QuotaGranted {
            pool: krisix::identity::PoolId(0),
            channel: krisix::identity::ChannelId(0),
            action: ActionId(0),
            lease_id: 1,
        },
        ..event
    });
    assert_eq!(hydrated.action_name.as_deref(), Some("take_cover"));
    assert!(hydrated.summary.contains("stage=GlobalQuotaArbitration"));
    assert!(
        syms.hydrate_trace(TraceEvent {
            stage_id: StageId::AtomicCommit,
            detail: TraceDetail::AtomicCommit,
            ..event
        })
        .summary
        .contains("stage=AtomicCommit")
    );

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
    assert_eq!(b_htn.hash(), htn_built.hash());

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
    let htn_dom = htn_built.domain();
    let htn_lim = wire_fixture::LIMITS;

    let mk_grid_cfg = |skew: u32| GridConfig {
        layer_params: Default::default(),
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
        layer_params: Default::default(),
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
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 3 },
                timeout: TickDelta(10),
            },
            graph_src.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let mut htn_src = HtnPlanner::new_owned(htn_dom, htn_lim, AgentId(1)).unwrap();
    htn_src
        .begin_plan(
            TaskId(0),
            Tick(0),
            TickDelta(10),
            krisix_htn::planner::ReplanMode::Replace,
        )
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
    let mut k_snap = k_src.alloc_snapshot();
    let mut gr_snap = graph_src.alloc_snapshot();
    let mut e_snap = eqs_src.alloc_snapshot();
    let mut h_snap = htn_src.alloc_snapshot();
    k_src.capture_with_digest(&mut k_snap).unwrap();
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
    let mut htn_dst = HtnPlanner::new_owned(htn_dom, htn_lim, AgentId(1)).unwrap();

    let mut kd_snap = k_dst.alloc_snapshot();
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
    let ph = htn_dst.prepare_restore_with_kernel(&hd_snap, &pk).unwrap();

    k_dst.publish_restore(pk);
    publish_grid_wire_restore(&mut grid_dst, pg);
    graph_dst.publish_restore(pgr);
    eqs_dst.publish_restore(pe);
    htn_dst.publish_restore(ph);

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
