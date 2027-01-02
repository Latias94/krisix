#![forbid(unsafe_code)]

use super::*;

#[test]
fn joint_five_section_portable_restore_failure_injection_is_atomic_and_retryable() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let htn_built = build_rich_htn_domain();
    let htn_dom = htn_built.domain();
    let htn_lim = wire_fixture::LIMITS;

    let grid_cfg = GridConfig {
        layer_params: Default::default(),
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
        layer_params: Default::default(),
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
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 1,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 1 },
                timeout: TickDelta(5),
            },
            gr_src.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let mut h_src = HtnPlanner::new_owned(htn_dom, htn_lim, AgentId(1)).unwrap();
    h_src
        .begin_plan(
            TaskId(0),
            Tick(0),
            TickDelta(5),
            krisix_htn::planner::ReplanMode::Replace,
        )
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
    let mut ks_src = k_src.alloc_snapshot();
    let mut grs_src = gr_src.alloc_snapshot();
    let mut eqs_src = eq_src.alloc_snapshot();
    let mut hs_src = h_src.alloc_snapshot();
    k_src.capture_with_digest(&mut ks_src).unwrap();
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
    let mut h_dst = HtnPlanner::new_owned(htn_dom, htn_lim, AgentId(1)).unwrap();

    let d_before = (
        k_dst.canonical_digest(),
        g_dst.canonical_digest(),
        gr_dst.canonical_digest(),
        eq_dst.canonical_digest(),
        h_dst.canonical_digest(),
    );

    let mut ks_dst = k_dst.alloc_snapshot();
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
        let ph = h
            .prepare_restore_with_kernel(hs, &pk)
            .map_err(|_| "htn_prepare")?;
        if ks.min_next_tick() != capture.tick || sections.map(blake3::hash) != capture.hashes {
            return Err("capture_mismatch");
        }
        k.publish_restore(pk);
        publish_grid_wire_restore(g, pg);
        gr.publish_restore(pgr);
        eq.publish_restore(pe);
        h.publish_restore(ph);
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
        SectionKind::HTN_PLANNER_SET,
        SectionKind::CROWD_CONFIG,
        SectionKind::CROWD_STATE,
        SectionKind::SPATIAL_FLOW_FIELD,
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
        let mut snap = k.alloc_snapshot();
        k.capture_with_digest(&mut snap).unwrap();
        assert!(snap.is_valid());
        assert!(
            decode_core_checkpoint_into(b"BADMAGIC", &WireLimits::default(), &mut snap).is_err()
        );
        assert!(!snap.is_valid(), "envelope error must invalidate stale dst");
    }

    // P0-5: EQS physical slot order MUST NOT leak onto wire bytes!
    {
        let graph_cfg = GraphConfig {
            layer_params: Default::default(),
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
            query_tag: 0,
            generator: Default::default(),
            agent: AgentId(agent),
            top_k: 2,
            restart_policy: EqsRestartPolicy::FailOnChange,
            timeout: TickDelta(5),
        };
        // Pool A: submit 1 (slot 0), submit 2 (slot 1), release 1, submit 3 (reuses slot 0!).
        let mut a = EqsPool::new_owned(2, 2).unwrap();
        let q1 = a.submit(req(1), graph.source_stamp(), Tick(0)).unwrap();
        let _q2 = a.submit(req(2), graph.source_stamp(), Tick(0)).unwrap();
        a.release(q1);
        let _q3 = a.submit(req(3), graph.source_stamp(), Tick(0)).unwrap();
        let mut sa = a.alloc_snapshot();
        a.capture(&mut sa).unwrap();
        let mut ba = vec![0u8; eqs_checkpoint_len(&sa).unwrap()];
        encode_eqs_checkpoint(&sa, &mut ba).unwrap();

        // Pool B: submit 1 (slot 0), release 1, submit 2 (slot 0), submit 3 (slot 1).
        let mut b = EqsPool::new_owned(2, 2).unwrap();
        let qb1 = b.submit(req(1), graph.source_stamp(), Tick(0)).unwrap();
        b.release(qb1);
        let _qb2 = b.submit(req(2), graph.source_stamp(), Tick(0)).unwrap();
        let _qb3 = b.submit(req(3), graph.source_stamp(), Tick(0)).unwrap();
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
