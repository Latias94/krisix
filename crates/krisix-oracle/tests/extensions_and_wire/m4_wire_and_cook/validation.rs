#![forbid(unsafe_code)]

use super::*;

#[test]
fn hostile_and_malformed_wire_payloads_never_panic_and_fail_closed() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let htn_built = build_rich_htn_domain();
    let htn_dom = htn_built.domain();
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
    let mut k_snap = k.alloc_snapshot();
    k.capture_with_digest(&mut k_snap).unwrap();
    let mut k_cp_payload = vec![0u8; snapshot_payload_len(&k_snap).unwrap()];
    encode_snapshot_payload(&k_snap, &mut k_cp_payload).unwrap();
    let mut k_env_buf = vec![0u8; 16 + 24 + k_cp_payload.len()];
    let valid_core_cp_env = encode_core_checkpoint(&k_snap, &mut k_env_buf)
        .unwrap()
        .to_vec();

    let gcfg = GridConfig {
        layer_params: Default::default(),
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
        layer_params: Default::default(),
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

    let htn = HtnPlanner::new_owned(htn_dom, htn_lim, AgentId(1)).unwrap();
    let mut h_snap = htn.alloc_snapshot();
    htn.capture(&mut h_snap).unwrap();
    let mut htn_cp = vec![0u8; htn_checkpoint_len(&h_snap).unwrap()];
    encode_htn_checkpoint(&h_snap, &mut htn_cp).unwrap();

    // 1. Wrong magic rejected by both brain and checkpoint decoders!
    assert_eq!(
        decode_brain_envelope_owned(&valid_core_cp_env, &WireLimits::default()).unwrap_err(),
        KrisixError::Wire(WireError::InvalidMagic)
    );
    let mut k_dst_snap = k.alloc_snapshot();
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
    let mut tight_pin = tight_grid.alloc_snapshot();
    tight_grid.capture(&mut tight_pin).unwrap();
    assert_eq!(
        prepare_grid_wire_restore(&tight_grid, &grid_cp).unwrap_err(),
        krisix_spatial::SpatialError::CapacityExceeded
    );
    tight_grid.recycle(&mut tight_pin).unwrap();
    // Once unpinned, the exact same restore succeeds cleanly!
    let prep_ok = prepare_grid_wire_restore(&tight_grid, &grid_cp).unwrap();
    publish_grid_wire_restore(&mut tight_grid, prep_ok);
    assert_eq!(tight_grid.canonical_digest(), grid.canonical_digest());
}

#[test]
fn frozen_v1_wire_determinism_is_byte_exact_across_repeated_cooks() {
    let _guard = DeterministicFpGuard::enter();
    assert_eq!(
        [
            CORE_SCHEMA_VERSION,
            SPATIAL_SCHEMA_VERSION,
            HTN_SCHEMA_VERSION,
            krisix_crowd::CROWD_SCHEMA_VERSION,
            krisix_cook::SYMBOLS_SCHEMA_VERSION
        ],
        [1; 5]
    );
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

    let frozen = include_bytes!("minimal-v1.krisixbn");
    let mut min_b = BrainBuilder::new(1, 1);
    let s0 = min_b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let a0 = min_b.add_action("idle", ActionDraft::new(ChannelId(0)));
    min_b.scope_action(s0, a0);
    let min_built = min_b.build().unwrap();
    let min_cooked = cook_brain(&min_built, false).unwrap();
    assert_eq!(min_cooked.0.as_slice(), frozen);
    let hist_brain = decode_brain_envelope_owned(frozen, &WireLimits::default()).unwrap();
    assert_eq!(hist_brain.hash(), min_built.brain.hash());
}

#[test]
fn frozen_v1_envelopes_reject_future_core_schema_even_with_extension_support() {
    use krisix_oracle::reference::{RefWireError, wire_with_support};

    for frozen in [
        include_bytes!("minimal-v1.krisixbn").as_slice(),
        include_bytes!("active-v1.krisixcp"),
        include_bytes!("bundle-full-v1.krisixbn"),
        include_bytes!("checkpoint-full-v1.krisixcp"),
        include_bytes!("delta-core-grid-v1.krisixdl"),
    ] {
        let (_, entries) = wire_with_support(frozen, |_, _| true).unwrap();
        assert_eq!(entries[0].kind, SectionKind::CORE.0);
        assert!(entries.iter().all(|entry| entry.schema_version == 1));
        EnvelopeView::parse_with_support(frozen, &WireLimits::default(), |_, _| true).unwrap();

        // The first directory record follows the 16-byte header and starts with a u32 kind.
        let mut future = frozen.to_vec();
        future[20..22].copy_from_slice(&(CORE_SCHEMA_VERSION + 1).to_le_bytes());
        assert_eq!(
            EnvelopeView::parse_with_support(&future, &WireLimits::default(), |_, _| true)
                .unwrap_err(),
            WireError::UnknownRequired(SectionKind::CORE)
        );
        assert_eq!(
            wire_with_support(&future, |_, _| true).unwrap_err(),
            RefWireError::UnknownRequired(SectionKind::CORE.0)
        );
    }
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
    let mut snap = live.alloc_snapshot();
    live.capture_with_digest(&mut snap).unwrap();
    let len = snapshot_payload_len(&snap).unwrap();
    let mut buf = vec![0; 40 + len];
    let bytes = encode_core_checkpoint(&snap, &mut buf).unwrap();
    let frozen = include_bytes!("active-v1.krisixcp");
    assert_eq!(bytes, frozen);

    let mut restored = Kernel::new_owned(&built.brain, cfg).unwrap();
    let mut decoded = restored.alloc_snapshot();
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
        encode_core_checkpoint(&decoded, &mut roundtrip).unwrap(),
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
