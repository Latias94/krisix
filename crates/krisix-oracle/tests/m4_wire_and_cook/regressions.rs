use super::*;
use krisix::{
    identity::{ActivationId, ExecutionId},
    intent::FeedbackKey,
};
use krisix_oracle::reference::{RefWireError, wire_with_support};

#[test]
fn contiguous_envelope_and_core_schema_are_mandatory_even_with_extension_support() {
    let mut buf = [0; 68];
    let mut writer = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 2).unwrap();
    writer
        .push(SectionKind::CORE, 1, SectionFlags::REQUIRED, b"ab")
        .unwrap();
    writer
        .push(SectionKind::SPATIAL_GRID, 1, SectionFlags::REQUIRED, b"cd")
        .unwrap();
    let good = writer.finish().unwrap();
    let limits = WireLimits::default();
    EnvelopeView::parse_with_support(good, &limits, |_, _| true).unwrap();
    wire_with_support(good, |_, _| true).unwrap();
    let mut gap = good.to_vec();
    gap.insert(66, 0);
    gap[48..56].copy_from_slice(&67u64.to_le_bytes());
    let mut trailer = good.to_vec();
    trailer.push(0);
    let mut schema = good.to_vec();
    schema[20..22].copy_from_slice(&2u16.to_le_bytes());
    for (bytes, expected, reference) in [
        (gap, WireError::Overlap, RefWireError::Overlap),
        (trailer, WireError::OutOfBounds, RefWireError::OutOfBounds),
        (
            schema,
            WireError::UnknownRequired(SectionKind::CORE),
            RefWireError::UnknownRequired(1),
        ),
    ] {
        assert_eq!(
            EnvelopeView::parse_with_support(&bytes, &limits, |_, _| true).unwrap_err(),
            expected
        );
        assert_eq!(
            wire_with_support(&bytes, |_, _| true).unwrap_err(),
            reference
        );
    }
}

#[test]
fn independently_valid_htn_and_core_must_agree_at_cook_and_decode() {
    let built = build_rich_core_brain();
    let limits = WireLimits::default();
    let asset = cook_brain(&built, false).unwrap();
    let core = EnvelopeView::parse_with_limits(&asset.0, &limits)
        .unwrap()
        .section(SectionKind::CORE)
        .unwrap();
    for (action, target) in [
        (ActionId(2), TargetKey::None),
        (ActionId(0), TargetKey::None),
        (ActionId(1), TargetKey::Entity(8)),
        (ActionId(0), TargetKey::Entity(8)),
        (ActionId(0), TargetKey::Slot(SlotId(8))),
    ] {
        let mut hb = HtnDomainBuilder::new();
        hb.add_bool_fact("seen", false);
        hb.add_primitive("step", PrimitiveDraft::new(action).target(target));
        let domain = hb.build().unwrap();
        let htn = domain.encode_wire_payload().unwrap();
        decode_domain_payload_owned(&htn).unwrap();
        // Assemble independently to reach the decoder even when the cooker refuses the pair.
        let mut buf = vec![0; SectionWriter::envelope_len(2, core.len() + htn.len()).unwrap()];
        let mut sw = SectionWriter::new(&mut buf, KRISIXBN_MAGIC, 2).unwrap();
        sw.push(
            SectionKind::CORE,
            CORE_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            core,
        )
        .unwrap();
        sw.push(
            SectionKind::HTN_DOMAIN,
            HTN_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            &htn,
        )
        .unwrap();
        let bytes = sw.finish().unwrap();
        let cooked = cook_bundle(&built, BundleExtras::new().with_htn_domain(&domain));
        let decoded = decode_bundle(bytes, &limits, DecodeOptions::new());
        if matches!(target, TargetKey::Slot(_)) {
            assert_eq!(cooked.unwrap().0, bytes);
            assert!(decoded.unwrap().htn_domain.is_some());
        } else {
            assert_eq!(
                cooked.unwrap_err(),
                CookError::InvalidBrain,
                "{action:?} {target:?}"
            );
            assert_eq!(
                decoded.unwrap_err(),
                CookError::InvalidBrain,
                "{action:?} {target:?}"
            );
        }
    }
}

#[test]
fn missing_trace_symbols_keep_numeric_identifiers() {
    let trace = DebugSymbolTable::default().hydrate_trace(
        TraceEvent {
            tick: Tick(9),
            agent: AgentId(3),
            stage_id: StageId::AtomicCommit,
        },
        Some(krisix::identity::ScopeId(42)),
        Some(ActionId(23)),
    );
    assert!(trace.scope_name.is_none() && trace.action_name.is_none());
    assert!(trace.summary.contains("scope=#42 action=#23"));
}

#[test]
fn builders_reject_item_65536_without_wrapping_handles() {
    let mut brain = BrainBuilder::new(1, 1);
    brain.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let mut htn = HtnDomainBuilder::new();
    htn.add_primitive("step", PrimitiveDraft::new(ActionId(0)));
    for id in 0..u16::MAX {
        assert_eq!(brain.add_transient_slot("", SlotValue::Bool(false)).0, id);
        assert_eq!(htn.add_bool_fact("", false).0, krisix_htn::FactKey(id));
    }
    assert_eq!(
        brain
            .add_transient_slot("overflow", SlotValue::Bool(false))
            .0,
        u16::MAX
    );
    assert_eq!(
        htn.add_bool_fact("overflow", false).0,
        krisix_htn::FactKey(u16::MAX)
    );
    assert_eq!(brain.build().unwrap_err(), CookError::CapacityExceeded);
    assert_eq!(htn.build().unwrap_err(), CookError::CapacityExceeded);
}

#[test]
fn lowering_rejects_deep_scope_chains_before_flattening() {
    let mut brain = BrainBuilder::new(1, 1);
    let mut parent = None;
    for _ in 0..(krisix::brain::MAX_SCOPE_DEPTH * 256) {
        parent = Some(brain.add_scope("", parent, UnhandledCompletionPolicy::Stay));
    }
    assert_eq!(brain.build().unwrap_err(), CookError::InvalidBrain);
}

#[test]
fn htn_planner_set_multi_agent_roundtrip_and_rejection() {
    use krisix_htn::wire_section::{
        decode_htn_planner_set_into, encode_htn_planner_set, htn_planner_set_len,
    };
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_htn_domain();
    let domain = built.bind().unwrap();
    let fresh = || {
        [1, 4, 17, u64::MAX]
            .map(|id| HtnPlanner::new_owned(&domain, wire_fixture::LIMITS, AgentId(id)).unwrap())
    };
    let mut live = fresh();
    let snaps: [_; 4] = core::array::from_fn(|i| {
        let p = &mut live[i];
        p.begin_plan(TaskId(0), Tick(0), TickDelta(10), false)
            .unwrap();
        p.step_plan(Tick(0), i as u32 + 1);
        p.commit(Tick(0), StepCommitOutcome::None).unwrap();
        let mut snap = p.alloc_snapshot();
        p.capture(&mut snap).unwrap();
        snap
    });
    let ordered = snaps.each_ref();
    let mut payload = vec![0; htn_planner_set_len(&ordered).unwrap()];
    assert_eq!(
        encode_htn_planner_set(&ordered, &mut payload),
        Ok(payload.len())
    );
    let bytes = wire_fixture::envelope(KRISIXCP_MAGIC, &[(SectionKind::HTN_PLANNER_SET, &payload)]);
    let view = wire_fixture::parse(&bytes, KRISIXCP_MAGIC, 1);
    let set = view.section(SectionKind::HTN_PLANNER_SET).unwrap();
    let mut peer = fresh();
    let mut slots = peer.each_ref().map(HtnPlanner::alloc_snapshot);
    assert_eq!(
        decode_htn_planner_set_into(set, &mut slots.each_mut()),
        Ok(4)
    );
    for (p, snap) in peer.iter_mut().zip(&slots) {
        p.restore(snap).unwrap();
    }
    let digests = |ps: &[HtnPlanner<'_, '_>; 4]| ps.each_ref().map(HtnPlanner::canonical_digest);
    let initial = digests(&live);
    assert_eq!(digests(&peer), initial);
    for t in 1..=8 {
        for p in live.iter_mut().chain(&mut peer) {
            if p.is_awaiting_pause_continuation() && !p.is_search_active() && !p.has_staged_plan() {
                p.begin_resume_pause(Tick(t), TickDelta(10)).unwrap();
            }
            if p.is_search_active() {
                p.step_plan(Tick(t), 4);
            }
            let outcome = if p.current_step().is_some() {
                if let Some(key) = p.active_step_key() {
                    StepCommitOutcome::StepCompleted(key)
                } else {
                    StepCommitOutcome::AcceptedInFlight(FeedbackKey {
                        agent: p.agent(),
                        activation: ActivationId(1),
                        channel: ChannelId(0),
                        execution: ExecutionId(t + 1),
                    })
                }
            } else {
                StepCommitOutcome::None
            };
            p.commit(Tick(t), outcome).unwrap();
        }
        assert_eq!(digests(&peer), digests(&live), "tick {t}");
    }
    assert!(
        digests(&peer)
            .iter()
            .zip(initial)
            .all(|(after, before)| *after != before)
    );

    for order in [[0, 2, 1, 3], [0, 1, 1, 3]] {
        let bad = order.map(|i| &snaps[i]);
        assert!(htn_planner_set_len(&bad).is_err());
        assert!(encode_htn_planner_set(&bad, &mut payload).is_err());
        // Splice intact, variable-length planner records to exercise receiver-side ordering.
        let mut malformed = set[..36].to_vec();
        for s in bad {
            let mut entry = vec![0; htn_checkpoint_len(s).unwrap()];
            encode_htn_checkpoint(s, &mut entry).unwrap();
            malformed.extend_from_slice(&(entry.len() as u32).to_le_bytes());
            malformed.extend_from_slice(&entry);
        }
        assert_eq!(
            decode_htn_planner_set_into(&malformed, &mut slots.each_mut()),
            Err(krisix_htn::HtnError::Wire(WireError::Unsorted))
        );
        assert!(slots.iter().all(|s| !s.is_valid()));
    }
    let mut corrupt = set.to_vec();
    for offset in 0..set.len() {
        corrupt[offset] ^= 1;
        assert!(
            decode_htn_planner_set_into(&corrupt, &mut slots.each_mut()).is_err(),
            "byte {offset}"
        );
        corrupt[offset] ^= 1;
    }
    assert_eq!(
        decode_htn_planner_set_into(set, &mut slots.each_mut()),
        Ok(4)
    );
}

#[test]
fn krisixdl_v1_core_and_grid_delta_envelope_roundtrip_and_compression() {
    use krisix::{wire::KRISIXDL_MAGIC, wire_codec::apply_core_delta_into};
    use krisix_spatial::wire_section::{prepare_grid_delta_restore, publish_grid_delta_restore};
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let new_kernel =
        || Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 128, 16)).unwrap();
    let mut live = new_kernel();
    for id in 1..=128 {
        live.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
        if id > 13 {
            live.set_agent_sleep(AgentId(id), true).unwrap();
        }
    }
    let mut batch = live.alloc_batch_output(false);
    let mut tick = |k: &mut Kernel<'_, '_>, time| {
        k.tick_all(
            &StaticWorld,
            Tick(time),
            13,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
    };
    tick(&mut live, 0);
    let mut base = live.alloc_snapshot().unwrap();
    live.capture(&mut base).unwrap();
    let config = GridConfig {
        chunk_size: 4,
        chunks_x: 8,
        chunks_y: 8,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 256,
    };
    let mut grid = ChunkedGridField::new_owned(config).unwrap();
    let mut old = grid.alloc_snapshot().unwrap();
    grid.capture_with_digest(&mut old).unwrap();
    for xy in [1, 25] {
        grid.set_cell(
            0,
            grid.local_to_cell(0, xy, xy).unwrap(),
            UtilityValue::try_new(7.5).unwrap(),
        )
        .unwrap();
    }
    tick(&mut live, 1);
    let mut target = live.alloc_snapshot().unwrap();
    live.capture(&mut target).unwrap();
    assert_eq!(
        (1..=128)
            .filter(|&id| live.is_agent_sleeping(AgentId(id)) == Some(true))
            .count(),
        115
    );
    let encode = |magic, bases| {
        let (c, g) = wire_fixture::core_grid_payloads(&target, &grid, bases);
        wire_fixture::envelope(
            magic,
            &[(SectionKind::CORE, &c), (SectionKind::SPATIAL_GRID, &g)],
        )
    };
    let full = encode(KRISIXCP_MAGIC, None);
    let delta = encode(KRISIXDL_MAGIC, Some((&base, &old)));
    assert!(
        delta.len() < full.len() / 3,
        "delta {} full {}",
        delta.len(),
        full.len()
    );
    let view = wire_fixture::parse(&delta, KRISIXDL_MAGIC, 2);
    let c = view.section(SectionKind::CORE).unwrap();
    let g = view.section(SectionKind::SPATIAL_GRID).unwrap();
    let mut peer = new_kernel();
    peer.restore(&base).unwrap();
    let mut dst = peer.alloc_snapshot().unwrap();
    let mut receiver = ChunkedGridField::new_owned(GridConfig {
        layout_skew: FieldLayoutSkew(11),
        ..config
    })
    .unwrap();
    let mut pinned = receiver.alloc_snapshot().unwrap();
    receiver.capture_with_digest(&mut pinned).unwrap();
    assert_eq!(pinned.canonical_digest(), old.canonical_digest());

    // Core validates the reconstructed target digest at prepare, after the sparse merge.
    assert!(apply_core_delta_into(&target, c, &mut dst).is_err());
    for offset in [32, 64, c.len() - 1] {
        let mut bad = c.to_vec();
        bad[offset] ^= 1;
        assert!(
            apply_core_delta_into(&base, &bad, &mut dst).is_err()
                || peer.prepare_restore(&dst).is_err(),
            "core byte {offset}"
        );
    }
    for offset in [32, 64, g.len() - 1] {
        let mut bad = g.to_vec();
        bad[offset] ^= 1;
        assert!(
            prepare_grid_delta_restore(&receiver, &bad).is_err(),
            "grid byte {offset}"
        );
    }
    assert_eq!(peer.canonical_digest(), base.canonical_digest());
    assert_eq!(Some(receiver.canonical_digest()), old.canonical_digest());
    apply_core_delta_into(&base, c, &mut dst).unwrap();
    let pk = peer.prepare_restore(&dst).unwrap();
    let pg = prepare_grid_delta_restore(&receiver, g).unwrap();
    peer.publish_restore(pk);
    publish_grid_delta_restore(&mut receiver, pg);
    assert_eq!(receiver.cow_copy_count(), 2);
    assert_eq!(peer.canonical_digest(), live.canonical_digest());
    assert_eq!(receiver.canonical_digest(), grid.canonical_digest());
    assert!(prepare_grid_delta_restore(&receiver, g).is_err());
    receiver.try_recycle(&mut pinned).unwrap();
    grid.try_recycle(&mut old).unwrap();
}
