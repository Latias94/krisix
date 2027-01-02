#![forbid(unsafe_code)]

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
        .push(
            SectionKind::CORE,
            krisix::wire_codec::CORE_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            b"ab",
        )
        .unwrap();
    writer
        .push(
            SectionKind::SPATIAL_GRID,
            SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            b"cd",
        )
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
    schema[20..22].copy_from_slice(&(CORE_SCHEMA_VERSION + 1).to_le_bytes());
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
                CookError::CrossAssetMismatch,
                "{action:?} {target:?}"
            );
            assert_eq!(
                decoded.unwrap_err(),
                CookError::CrossAssetMismatch,
                "{action:?} {target:?}"
            );
        }
    }
}

#[test]
fn missing_trace_symbols_keep_numeric_identifiers() {
    use krisix::{identity::ScopeId, world::TraceDetail};
    for (detail, stage_id, numeric) in [
        (
            TraceDetail::ScopeTransition {
                from: ScopeId(0),
                to: ScopeId(42),
            },
            StageId::MandatoryInvalidations,
            "ScopeId(42)",
        ),
        (
            TraceDetail::QuotaGranted {
                pool: krisix::identity::PoolId(1),
                channel: krisix::identity::ChannelId(0),
                action: ActionId(23),
                lease_id: 1,
            },
            StageId::GlobalQuotaArbitration,
            "ActionId(23)",
        ),
    ] {
        let trace = DebugSymbolTable::default().hydrate_trace(TraceEvent {
            tick: Tick(9),
            agent: AgentId(3),
            stage_id,
            detail,
        });
        assert!(trace.scope_name.is_none() && trace.action_name.is_none());
        assert!(trace.summary.contains(numeric));
    }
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
    let domain = built.domain();
    let fresh = || {
        [1, 4, 17, u64::MAX]
            .map(|id| HtnPlanner::new_owned(domain, wire_fixture::LIMITS, AgentId(id)).unwrap())
    };
    let mut live = fresh();
    let snaps: [_; 4] = core::array::from_fn(|i| {
        let p = &mut live[i];
        p.begin_plan(
            TaskId(0),
            Tick(0),
            TickDelta(10),
            krisix_htn::planner::ReplanMode::Replace,
        )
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
    let mut base = live.alloc_snapshot();
    live.capture_with_digest(&mut base).unwrap();
    let config = GridConfig {
        layer_params: Default::default(),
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
    let mut old = grid.alloc_snapshot();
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
    let mut target = live.alloc_snapshot();
    live.capture_with_digest(&mut target).unwrap();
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
    let mut dst = peer.alloc_snapshot();
    let mut receiver = ChunkedGridField::new_owned(GridConfig {
        layout_skew: FieldLayoutSkew(11),
        ..config
    })
    .unwrap();
    let mut pinned = receiver.alloc_snapshot();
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
    assert_eq!(Some(peer.canonical_digest()), base.canonical_digest());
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
    receiver.recycle(&mut pinned).unwrap();
    grid.recycle(&mut old).unwrap();
}

#[test]
fn core_delta_multi_hop_chain_and_all_seven_aux_queue_capacities() {
    use krisix::{
        intent::{ActionFeedback, TaskStatus},
        quota::ActionProposal,
        scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem, MandatoryLimits},
        wire_codec::{apply_core_delta_into, core_delta_len, encode_core_delta},
    };
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let base_cfg = KernelConfig {
        max_groups: 0,
        max_agents: 8,
        max_leases: 6,
        max_external_proposals: 4,
        mandatory: MandatoryLimits {
            max_feedback: 4,
            max_events_and_invalidations: 8,
            max_due_deadlines: 6,
            max_expiring_leases: 6,
            max_extension_mandatory: 4,
        },
    };

    // 1. Multi-hop Core delta chain: s0 -> d1 -> s1 -> d2 -> s2 (with spawn, despawn, sleep, leases).
    let mut live = Kernel::new_owned(&built.brain, base_cfg).unwrap();
    for id in 1..=4u64 {
        live.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
    }
    let mut batch = live.alloc_batch_output(false);
    let mut step = |k: &mut Kernel<'_, '_>, t| {
        k.tick_all(
            &StaticWorld,
            Tick(t),
            8,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
    };
    step(&mut live, 0);
    let mut s0 = live.alloc_snapshot();
    live.capture_with_digest(&mut s0).unwrap();

    // Hop 1: despawn 2, spawn 5, sleep 4, push event, tick 1.
    live.despawn_agent(AgentId(2)).unwrap();
    live.spawn_agent(AgentId(5), PhaseSlot(0)).unwrap();
    live.set_agent_sleep(AgentId(4), true).unwrap();
    live.push_event(AgentEvent {
        agent: AgentId(1),
        event_code: 9,
    })
    .unwrap();
    step(&mut live, 1);
    let mut s1 = live.alloc_snapshot();
    live.capture_with_digest(&mut s1).unwrap();

    // Hop 2: wake 4, spawn 6, tick 2.
    live.set_agent_sleep(AgentId(4), false).unwrap();
    live.spawn_agent(AgentId(6), PhaseSlot(1)).unwrap();
    step(&mut live, 2);
    let mut s2 = live.alloc_snapshot();
    live.capture_with_digest(&mut s2).unwrap();

    let mut d1 = vec![0u8; core_delta_len(&s0, &s1).unwrap()];
    encode_core_delta(&s0, &s1, &mut d1).unwrap();
    let mut d2 = vec![0u8; core_delta_len(&s1, &s2).unwrap()];
    encode_core_delta(&s1, &s2, &mut d2).unwrap();

    let mut peer = Kernel::new_owned(&built.brain, base_cfg).unwrap();
    let mut r1 = peer.alloc_snapshot();
    let mut r2 = peer.alloc_snapshot();
    apply_core_delta_into(&s0, &d1, &mut r1).unwrap();
    peer.restore(&r1).unwrap();
    assert_eq!(Some(peer.canonical_digest()), s1.canonical_digest());

    apply_core_delta_into(&r1, &d2, &mut r2).unwrap();
    peer.restore(&r2).unwrap();
    assert_eq!(Some(peer.canonical_digest()), s2.canonical_digest());

    // Continued simulation after chained restore matches live bit-for-bit!
    for t in 3..7 {
        step(&mut live, t);
        step(&mut peer, t);
        assert_eq!(peer.canonical_digest(), live.canonical_digest(), "tick {t}");
    }

    // 2. All 7 Core auxiliary queues (leases, feedback, events, invalidations, ext_mandatory,
    //    external_proposals, committed_events) fail closed when overflowing a tighter dst slot
    //    for BOTH inherited (unchanged) and replaced (changed) delta paths!
    let mut aux_k = Kernel::new_owned(&built.brain, base_cfg).unwrap();
    for id in 1..=3u64 {
        aux_k.spawn_agent(AgentId(id), PhaseSlot(0)).unwrap();
    }
    let act0 = built.brain.actions()[0];
    for id in 1..=2u64 {
        aux_k
            .push_external_proposal(ActionProposal {
                agent: AgentId(id),
                channel: act0.channel,
                action: act0.id,
                target: TargetKey::Slot(SlotId(id as u32)),
                priority: act0.priority,
                resources: act0.resources,
                utility: UtilityValue::try_new(5.0).unwrap(),
                is_incumbent: false,
                quota_bindings: act0.quota_bindings,
                quota_lease_ticks: act0.quota_lease_ticks,
            })
            .unwrap();
    }
    step(&mut aux_k, 0); // populates 2+ active leases + committed_events!
    assert!(aux_k.live_leases() >= 2);
    assert!(aux_k.committed_events().len() >= 2);
    let live_exec = aux_k.active_execution(AgentId(1), ChannelId(0)).unwrap();
    let fb = ActionFeedback {
        key: live_exec.feedback_key(AgentId(1), ChannelId(0)),
        status: TaskStatus::Running,
    };
    let act1 = built.brain.actions()[1];
    let ext_prop = ActionProposal {
        agent: AgentId(1),
        channel: act1.channel,
        action: act1.id,
        target: TargetKey::None,
        priority: act1.priority,
        resources: act1.resources,
        utility: UtilityValue::ONE,
        is_incumbent: false,
        quota_bindings: act1.quota_bindings,
        quota_lease_ticks: act1.quota_lease_ticks,
    };
    for i in 0..2u32 {
        aux_k.push_feedback(fb).unwrap();
        aux_k
            .push_event(AgentEvent {
                agent: AgentId(1),
                event_code: i + 1,
            })
            .unwrap();
        aux_k
            .push_invalidation(AgentInvalidation {
                agent: AgentId(u64::from(i + 1)),
                channel: None,
            })
            .unwrap();
        aux_k
            .push_extension_mandatory(ExtensionMandatoryItem {
                agent: AgentId(u64::from(i + 1)),
                tag: i,
            })
            .unwrap();
        aux_k.push_external_proposal(ext_prop).unwrap();
    }
    let mut aux_base = aux_k.alloc_snapshot();
    aux_k.capture_with_digest(&mut aux_base).unwrap();

    // Create a second snapshot that mutates ALL 6 pending queues (plus leases/committed via tick).
    aux_k.push_feedback(fb).unwrap();
    aux_k
        .push_event(AgentEvent {
            agent: AgentId(2),
            event_code: 99,
        })
        .unwrap();
    aux_k
        .push_invalidation(AgentInvalidation {
            agent: AgentId(3),
            channel: Some(ChannelId(0)),
        })
        .unwrap();
    aux_k
        .push_extension_mandatory(ExtensionMandatoryItem {
            agent: AgentId(3),
            tag: 9,
        })
        .unwrap();
    aux_k.push_external_proposal(ext_prop).unwrap();
    let mut aux_changed = aux_k.alloc_snapshot();
    aux_k.capture_with_digest(&mut aux_changed).unwrap();

    // Inherited-queue delta (same state) AND replaced-queue delta (mutated queues).
    let mut dl_inherit = vec![0u8; core_delta_len(&aux_base, &aux_base).unwrap()];
    encode_core_delta(&aux_base, &aux_base, &mut dl_inherit).unwrap();
    let mut dl_replace = vec![0u8; core_delta_len(&aux_base, &aux_changed).unwrap()];
    encode_core_delta(&aux_base, &aux_changed, &mut dl_replace).unwrap();

    // Test tightening each of the 7 auxiliary capacities to 1 (below 2 items in base / 3 in changed):
    let tight_configs: [(&str, KernelConfig); 6] = [
        (
            "max_leases",
            KernelConfig {
                max_leases: 1,
                ..base_cfg
            },
        ),
        (
            "max_feedback",
            KernelConfig {
                mandatory: MandatoryLimits {
                    max_feedback: 1,
                    ..base_cfg.mandatory
                },
                ..base_cfg
            },
        ),
        (
            "max_events_and_invalidations",
            KernelConfig {
                mandatory: MandatoryLimits {
                    max_events_and_invalidations: 1,
                    ..base_cfg.mandatory
                },
                ..base_cfg
            },
        ),
        (
            "max_extension_mandatory",
            KernelConfig {
                mandatory: MandatoryLimits {
                    max_extension_mandatory: 1,
                    ..base_cfg.mandatory
                },
                ..base_cfg
            },
        ),
        (
            "max_external_proposals",
            KernelConfig {
                max_external_proposals: 1,
                ..base_cfg
            },
        ),
        (
            "committed_events_via_small_agents",
            KernelConfig {
                max_groups: 0,
                max_agents: 1,
                ..base_cfg
            },
        ),
    ];
    for (label, tcfg) in tight_configs {
        let tk = Kernel::new_owned(&built.brain, tcfg).unwrap();
        let mut tdst = tk.alloc_snapshot();
        assert!(
            apply_core_delta_into(&aux_base, &dl_inherit, &mut tdst).is_err(),
            "inherited delta should fail tight {label}"
        );
        assert!(
            apply_core_delta_into(&aux_base, &dl_replace, &mut tdst).is_err(),
            "replaced delta should fail tight {label}"
        );
    }
    // Also isolate `pending_invalidations` when events == 0 and invalidations == 2:
    let mut inv_k = Kernel::new_owned(&built.brain, base_cfg).unwrap();
    inv_k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    inv_k
        .push_invalidation(AgentInvalidation {
            agent: AgentId(1),
            channel: None,
        })
        .unwrap();
    inv_k
        .push_invalidation(AgentInvalidation {
            agent: AgentId(1),
            channel: Some(ChannelId(0)),
        })
        .unwrap();
    let mut inv_base = inv_k.alloc_snapshot();
    inv_k.capture_with_digest(&mut inv_base).unwrap();
    inv_k
        .push_invalidation(AgentInvalidation {
            agent: AgentId(1),
            channel: Some(ChannelId(1)),
        })
        .unwrap();
    let mut inv_next = inv_k.alloc_snapshot();
    inv_k.capture_with_digest(&mut inv_next).unwrap();
    let mut dl_inv_inh = vec![0u8; core_delta_len(&inv_base, &inv_base).unwrap()];
    encode_core_delta(&inv_base, &inv_base, &mut dl_inv_inh).unwrap();
    let mut dl_inv_rep = vec![0u8; core_delta_len(&inv_base, &inv_next).unwrap()];
    encode_core_delta(&inv_base, &inv_next, &mut dl_inv_rep).unwrap();
    let tight_inv_k = Kernel::new_owned(
        &built.brain,
        KernelConfig {
            mandatory: MandatoryLimits {
                max_events_and_invalidations: 1,
                ..base_cfg.mandatory
            },
            ..base_cfg
        },
    )
    .unwrap();
    let mut tight_inv_dst = tight_inv_k.alloc_snapshot();
    assert!(apply_core_delta_into(&inv_base, &dl_inv_inh, &mut tight_inv_dst).is_err());
    assert!(apply_core_delta_into(&inv_base, &dl_inv_rep, &mut tight_inv_dst).is_err());
}

#[test]
fn joint_core_grid_delta_fault_injection_is_atomic_and_retryable() {
    use krisix::wire_codec::apply_core_delta_into;
    use krisix_spatial::wire_section::{prepare_grid_delta_restore, publish_grid_delta_restore};
    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let kcfg = KernelConfig::for_brain(&built.brain, 4, 8);
    let gcfg = GridConfig {
        layer_params: Default::default(),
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
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 32,
    };

    let mut k_src = Kernel::new_owned(&built.brain, kcfg).unwrap();
    k_src.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let mut batch = k_src.alloc_batch_output(false);
    k_src
        .tick_all(
            &StaticWorld,
            Tick(0),
            4,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
    let mut k_base = k_src.alloc_snapshot();
    k_src.capture_with_digest(&mut k_base).unwrap();

    let mut g_src = ChunkedGridField::new_owned(gcfg).unwrap();
    let mut g_base = g_src.alloc_snapshot();
    g_src.capture_with_digest(&mut g_base).unwrap();

    // Mutate both Core and Grid at tick 1.
    k_src
        .tick_all(
            &StaticWorld,
            Tick(1),
            4,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
    let mut k_next = k_src.alloc_snapshot();
    k_src.capture_with_digest(&mut k_next).unwrap();
    g_src
        .set_cell(
            0,
            g_src.local_to_cell(0, 1, 1).unwrap(),
            UtilityValue::try_new(9.0).unwrap(),
        )
        .unwrap();
    let (core_dl, grid_dl) =
        wire_fixture::core_grid_payloads(&k_next, &g_src, Some((&k_base, &g_base)));

    let mut k_dst = Kernel::new_owned(&built.brain, kcfg).unwrap();
    k_dst.restore(&k_base).unwrap();
    let mut g_dst = ChunkedGridField::new_owned(gcfg).unwrap();
    let mut k_slot = k_dst.alloc_snapshot();
    let d_before = (k_dst.canonical_digest(), g_dst.canonical_digest());

    let try_joint_delta = |c_bytes: &[u8],
                           g_bytes: &[u8],
                           k: &mut Kernel<'_, '_>,
                           g: &mut ChunkedGridField<'_>,
                           slot: &mut krisix::snapshot::KrisixSnapshot<'_>|
     -> Result<(), &'static str> {
        apply_core_delta_into(&k_base, c_bytes, slot).map_err(|_| "core_delta")?;
        let pk = k.prepare_restore(slot).map_err(|_| "core_prepare")?;
        let pg = prepare_grid_delta_restore(g, g_bytes).map_err(|_| "grid_prepare")?;
        k.publish_restore(pk);
        publish_grid_delta_restore(g, pg);
        Ok(())
    };

    // Fault 1: bad Grid delta while Core delta succeeds -> NEITHER subsystem mutates!
    let mut bad_grid_dl = grid_dl.clone();
    bad_grid_dl[32] ^= 0xFF;
    assert_eq!(
        try_joint_delta(&core_dl, &bad_grid_dl, &mut k_dst, &mut g_dst, &mut k_slot),
        Err("grid_prepare")
    );
    assert_eq!(
        (k_dst.canonical_digest(), g_dst.canonical_digest()),
        d_before
    );

    // Fault 2: bad Core delta while Grid delta would succeed -> NEITHER subsystem mutates!
    let mut bad_core_dl = core_dl.clone();
    bad_core_dl[32] ^= 0xFF;
    assert!(try_joint_delta(&bad_core_dl, &grid_dl, &mut k_dst, &mut g_dst, &mut k_slot).is_err());
    assert_eq!(
        (k_dst.canonical_digest(), g_dst.canonical_digest()),
        d_before
    );

    // Retry with intact pair -> BOTH publish cleanly!
    try_joint_delta(&core_dl, &grid_dl, &mut k_dst, &mut g_dst, &mut k_slot).unwrap();
    assert_eq!(k_dst.canonical_digest(), k_src.canonical_digest());
    assert_eq!(g_dst.canonical_digest(), g_src.canonical_digest());
    g_src.recycle(&mut g_base).unwrap();
}

#[test]
#[should_panic(expected = "foreign")]
fn grid_delta_foreign_token_cannot_publish_across_instances() {
    use krisix_spatial::wire_section::{
        encode_grid_delta, grid_delta_len, prepare_grid_delta_restore, publish_grid_delta_restore,
    };
    let _guard = DeterministicFpGuard::enter();
    let cfg = GridConfig {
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
        max_portals: 0,
        tile_pool_pages: 8,
    };
    let mut g_src = ChunkedGridField::new_owned(cfg).unwrap();
    let mut g_a = ChunkedGridField::new_owned(cfg).unwrap();
    let mut g_b = ChunkedGridField::new_owned(cfg).unwrap();
    let mut base = g_src.alloc_snapshot();
    g_src.capture_with_digest(&mut base).unwrap();
    g_src
        .set_cell(
            0,
            g_src.local_to_cell(0, 0, 0).unwrap(),
            UtilityValue::try_new(3.0).unwrap(),
        )
        .unwrap();
    let mut delta = vec![0u8; grid_delta_len(&base, &g_src).unwrap()];
    encode_grid_delta(&base, &g_src, &mut delta).unwrap();
    let token_for_a = prepare_grid_delta_restore(&g_a, &delta).unwrap();
    // Publishing A's prepared grid delta token onto distinct instance B MUST panic!
    publish_grid_delta_restore(&mut g_b, token_for_a);
    let _ = g_src.recycle(&mut base);
    let _ = &mut g_a;
}

#[test]
fn frozen_full_v1_bundle_checkpoint_and_delta_goldens_roundtrip_byte_exact() {
    use krisix::{wire::KRISIXDL_MAGIC, wire_codec::apply_core_delta_into};
    use krisix_htn::wire_section::{
        decode_htn_planner_set_into, encode_htn_planner_set, htn_planner_set_len,
    };
    use krisix_spatial::wire_section::{prepare_grid_delta_restore, publish_grid_delta_restore};

    let _guard = DeterministicFpGuard::enter();
    let built = build_rich_core_brain();
    let htn_built = build_rich_htn_domain();
    let gcfg = GridConfig {
        layer_params: Default::default(),
        chunk_size: 2,
        chunks_x: 2,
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
    let bundle = cook_bundle(
        &built,
        BundleExtras::new()
            .with_spatial_grid(&gcfg)
            .with_htn_domain(&htn_built)
            .with_symbols(true),
    )
    .unwrap()
    .0;

    let decoded = decode_bundle(
        &bundle,
        &WireLimits::default(),
        DecodeOptions::new().with_spatial(FieldLayoutSkew(0), 16),
    )
    .unwrap();
    let htn_dom = decoded.htn_domain.as_ref().unwrap();
    let kcfg = KernelConfig::for_brain(&decoded.brain, 3, 6);
    let grcfg = GraphConfig {
        layer_params: Default::default(),
        layers: 1,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
    };
    let gnodes = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let gro = [0u32, 1, 2];
    let gci = [1u32, 0];
    let gew = [NormalizedScore::ONE, NormalizedScore::ONE];

    let mut core = Kernel::new_owned(&decoded.brain, kcfg).unwrap();
    core.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    core.spawn_agent(AgentId(2), PhaseSlot(1)).unwrap();
    let mut grid = ChunkedGridField::new_owned(decoded.spatial_grid.unwrap()).unwrap();
    grid.set_wall(grid.local_to_cell(0, 0, 1).unwrap(), true)
        .unwrap();
    grid.set_cell(
        0,
        grid.local_to_cell(0, 0, 0).unwrap(),
        UtilityValue::try_new(4.0).unwrap(),
    )
    .unwrap();
    let mut graph = TacticalGraphField::new_owned(grcfg, &gnodes, &gro, &gci, &gew).unwrap();
    graph
        .set_node_value(0, 0, UtilityValue::try_new(5.0).unwrap())
        .unwrap();
    let mut eqs = EqsPool::new_owned(2, 2).unwrap();
    let _ = eqs
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 1 },
                timeout: TickDelta(6),
            },
            graph.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let mut planners = [
        HtnPlanner::new_owned(htn_dom, wire_fixture::LIMITS, AgentId(1)).unwrap(),
        HtnPlanner::new_owned(htn_dom, wire_fixture::LIMITS, AgentId(2)).unwrap(),
    ];
    for p in &mut planners {
        p.begin_plan(
            TaskId(0),
            Tick(0),
            TickDelta(8),
            krisix_htn::planner::ReplanMode::Replace,
        )
        .unwrap();
    }

    let mut batch = core.alloc_batch_output(false);
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 2];
    let advance_one = |t: u64,
                       core: &mut Kernel<'_, '_>,
                       grid: &mut ChunkedGridField<'_>,
                       graph: &mut TacticalGraphField<'_>,
                       eqs: &mut EqsPool<'_>,
                       planners: &mut [HtnPlanner<'_, '_>; 2],
                       batch: &mut BatchOutput<'_>,
                       wakes: &mut [ExtensionMandatoryItem; 2]| {
        grid.step_slice(Tick(t), 16, SimdMode::Auto).unwrap();
        graph.step_slice(Tick(t), 4).unwrap();
        eqs.step_queries(
            Tick(t),
            2,
            graph,
            |_, tk| graph.sample_target(0, tk).map(|s| s.value),
            wakes,
        )
        .unwrap();
        for p in planners.iter_mut() {
            if p.is_search_active() {
                let _ = p.step_plan(Tick(t), 4);
            }
        }
        core.tick_all(
            &StaticWorld,
            Tick(t),
            4,
            SimdMode::Auto,
            ScoringMode::Pruned,
            batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
        let pg = grid.prepare_commit(Tick(t + 1)).unwrap();
        let pgr = graph.prepare_commit(Tick(t + 1)).unwrap();
        grid.publish_commit(pg);
        graph.publish_commit(pgr);
        for p in planners.iter_mut() {
            p.commit(Tick(t + 1), StepCommitOutcome::None).unwrap();
        }
    };

    advance_one(
        0,
        &mut core,
        &mut grid,
        &mut graph,
        &mut eqs,
        &mut planners,
        &mut batch,
        &mut wakes,
    );
    advance_one(
        1,
        &mut core,
        &mut grid,
        &mut graph,
        &mut eqs,
        &mut planners,
        &mut batch,
        &mut wakes,
    );

    // Build full 5-section checkpoint at tick 2.
    let mut k_base = core.alloc_snapshot();
    core.capture(&mut k_base).unwrap();
    let mut g_base = grid.alloc_snapshot();
    grid.capture_with_digest(&mut g_base).unwrap();
    let (p_core, p_grid) = wire_fixture::core_grid_payloads(&k_base, &grid, None);
    let mut gr_s = graph.alloc_snapshot();
    graph.capture(&mut gr_s).unwrap();
    let mut p_graph = vec![0u8; graph_checkpoint_len(&gr_s).unwrap()];
    encode_graph_checkpoint(&gr_s, &mut p_graph).unwrap();
    let mut eq_s = eqs.alloc_snapshot();
    eqs.capture(&mut eq_s).unwrap();
    let mut p_eqs = vec![0u8; eqs_checkpoint_len(&eq_s).unwrap()];
    encode_eqs_checkpoint(&eq_s, &mut p_eqs).unwrap();
    let h_snaps = planners.each_ref().map(|p| {
        let mut s = p.alloc_snapshot();
        p.capture(&mut s).unwrap();
        s
    });
    let mut p_hset = vec![0u8; htn_planner_set_len(&h_snaps.each_ref()).unwrap()];
    encode_htn_planner_set(&h_snaps.each_ref(), &mut p_hset).unwrap();

    let checkpoint = wire_fixture::envelope(
        KRISIXCP_MAGIC,
        &[
            (SectionKind::CORE, &p_core),
            (SectionKind::SPATIAL_GRID, &p_grid),
            (SectionKind::SPATIAL_GRAPH, &p_graph),
            (SectionKind::SPATIAL_EQS, &p_eqs),
            (SectionKind::HTN_PLANNER_SET, &p_hset),
        ],
    );

    // Advance one more tick and produce KRISIXDL v1 (Core + Grid delta).
    advance_one(
        2,
        &mut core,
        &mut grid,
        &mut graph,
        &mut eqs,
        &mut planners,
        &mut batch,
        &mut wakes,
    );
    let mut k_t3 = core.alloc_snapshot();
    core.capture(&mut k_t3).unwrap();
    let (d_core, d_grid) = wire_fixture::core_grid_payloads(&k_t3, &grid, Some((&k_base, &g_base)));
    let delta = wire_fixture::envelope(
        KRISIXDL_MAGIC,
        &[
            (SectionKind::CORE, &d_core),
            (SectionKind::SPATIAL_GRID, &d_grid),
        ],
    );
    grid.recycle(&mut g_base).unwrap();

    let golden_bn: &[u8] = include_bytes!("bundle-full-v1.krisixbn");
    let golden_cp: &[u8] = include_bytes!("checkpoint-full-v1.krisixcp");
    let golden_dl: &[u8] = include_bytes!("delta-core-grid-v1.krisixdl");
    assert!(
        golden_bn.len() + golden_cp.len() + golden_dl.len() < 5 * 1024,
        "frozen goldens exceeded 5 KB budget"
    );
    assert_eq!(
        bundle.as_slice(),
        golden_bn,
        "bundle-full-v1.krisixbn drift"
    );
    assert_eq!(
        checkpoint.as_slice(),
        golden_cp,
        "checkpoint-full-v1.krisixcp drift"
    );
    assert_eq!(
        delta.as_slice(),
        golden_dl,
        "delta-core-grid-v1.krisixdl drift"
    );

    // Decode all 3 frozen goldens on a fresh peer world and verify exact digest & byte-for-byte re-encode!
    let peer_assets = decode_bundle(
        golden_bn,
        &WireLimits::default(),
        DecodeOptions::new().with_spatial(FieldLayoutSkew(32), 16),
    )
    .unwrap();
    let peer_dom = peer_assets.htn_domain.as_ref().unwrap();
    let mut peer_core = Kernel::new_owned(&peer_assets.brain, kcfg).unwrap();
    let mut peer_grid = ChunkedGridField::new_owned(peer_assets.spatial_grid.unwrap()).unwrap();
    let mut peer_graph = TacticalGraphField::new_owned(grcfg, &gnodes, &gro, &gci, &gew).unwrap();
    let mut peer_eqs = EqsPool::new_owned(2, 2).unwrap();
    let mut peer_planners = [
        HtnPlanner::new_owned(peer_dom, wire_fixture::LIMITS, AgentId(1)).unwrap(),
        HtnPlanner::new_owned(peer_dom, wire_fixture::LIMITS, AgentId(2)).unwrap(),
    ];

    let cp_view = wire_fixture::parse(golden_cp, KRISIXCP_MAGIC, 5);
    let mut pk_slot = peer_core.alloc_snapshot();
    let mut pgr_slot = peer_graph.alloc_snapshot();
    let mut peq_slot = peer_eqs.alloc_snapshot();
    let mut ph_slots = peer_planners.each_ref().map(HtnPlanner::alloc_snapshot);
    decode_snapshot_payload_into(cp_view.section(SectionKind::CORE).unwrap(), &mut pk_slot)
        .unwrap();
    decode_graph_checkpoint_into(
        cp_view.section(SectionKind::SPATIAL_GRAPH).unwrap(),
        &mut pgr_slot,
    )
    .unwrap();
    decode_eqs_checkpoint_into(
        cp_view.section(SectionKind::SPATIAL_EQS).unwrap(),
        &mut peq_slot,
    )
    .unwrap();
    assert_eq!(
        decode_htn_planner_set_into(
            cp_view.section(SectionKind::HTN_PLANNER_SET).unwrap(),
            &mut ph_slots.each_mut()
        ),
        Ok(2)
    );
    let tk = peer_core.prepare_restore(&pk_slot).unwrap();
    let tg = prepare_grid_wire_restore(
        &peer_grid,
        cp_view.section(SectionKind::SPATIAL_GRID).unwrap(),
    )
    .unwrap();
    let tgr = peer_graph.prepare_restore(&pgr_slot).unwrap();
    let teq = peer_eqs.prepare_restore(&peq_slot).unwrap();
    let th: [_; 2] =
        core::array::from_fn(|i| peer_planners[i].prepare_restore(&ph_slots[i]).unwrap());
    peer_core.publish_restore(tk);
    publish_grid_wire_restore(&mut peer_grid, tg);
    peer_graph.publish_restore(tgr);
    peer_eqs.publish_restore(teq);
    for (p, tok) in peer_planners.iter_mut().zip(th) {
        p.publish_restore(tok);
    }

    // Apply frozen KRISIXDL delta onto tick-2 restored peer -> MUST match live tick-3 digests!
    let dl_view = wire_fixture::parse(golden_dl, KRISIXDL_MAGIC, 2);
    let mut pk_t3 = peer_core.alloc_snapshot();
    apply_core_delta_into(
        &pk_slot,
        dl_view.section(SectionKind::CORE).unwrap(),
        &mut pk_t3,
    )
    .unwrap();
    let tk3 = peer_core.prepare_restore(&pk_t3).unwrap();
    let tg3 = prepare_grid_delta_restore(
        &peer_grid,
        dl_view.section(SectionKind::SPATIAL_GRID).unwrap(),
    )
    .unwrap();
    peer_core.publish_restore(tk3);
    publish_grid_delta_restore(&mut peer_grid, tg3);
    assert_eq!(peer_core.canonical_digest(), core.canonical_digest());
    assert_eq!(peer_grid.canonical_digest(), grid.canonical_digest());
}
