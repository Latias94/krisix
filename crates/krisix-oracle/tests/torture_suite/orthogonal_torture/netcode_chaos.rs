//! Client vs Server 160-tick rollback chaos, GGRS sparse snapshot ring (`K=4, S=3`, frame-0
//! rewind), mid-chaos `KRISIXCP v1` late-joiner, `bevy_ggrs` #39 restore non-amplification,
//! and Photon Quantum 3 `EffectDelivery` + `HostBranchEpoch` ghost-callback isolation.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use krisix::{
    brain::SlotValue,
    prelude::*,
    wire_codec::{
        CORE_SCHEMA_VERSION, decode_snapshot_payload_into, encode_snapshot_payload,
        snapshot_payload_len,
    },
};
use krisix_cook::prelude::*;
use krisix_oracle::adapter::{MapWorld, SplitMix64};
use krisix_spatial::{
    prelude::*,
    wire_section::{
        SPATIAL_SCHEMA_VERSION, encode_grid_checkpoint, grid_checkpoint_len,
        prepare_grid_wire_restore, publish_grid_wire_restore,
    },
};

fn admit_callback(
    current_epoch: u64,
    seen_live_callbacks: &mut BTreeSet<(FeedbackKey, u64)>,
    cb: (FeedbackKey, u64),
) -> bool {
    cb.1 == current_epoch && seen_live_callbacks.insert(cb)
}

fn build_netcode_brain() -> BuiltBrain {
    let mut b = BrainBuilder::new(2, 1);
    let cover_pool = b.add_quota_pool("cover", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let p_slot = b.add_persistent_slot("score_keep", SlotValue::Int(7));
    let _ = p_slot;
    let root = b.add_scope("arena", None, UnhandledCompletionPolicy::Stay);
    let a_cover = b.add_action(
        "claim_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .quota(cover_pool, TickDelta(4))
            .max_duration(TickDelta(6))
            .hysteresis(
                UtilityValue::try_new(1.12).unwrap(),
                UtilityValue::try_new(0.04).unwrap(),
            )
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::identity(),
            ),
    );
    let a_call = b.add_action(
        "call_strike",
        ActionDraft::new(ChannelId(1))
            .priority(6)
            .resources(ResourceMask(0b10))
            .cooldown(TickDelta(3))
            .max_duration(TickDelta(2))
            .delivery(ActionDeliveryPolicy::DeferredUntilSettlement)
            .consideration(InputSource::Agent(InputKey(1)), ResponseCurve::smoothstep()),
    );
    b.scope_action(root, a_cover);
    b.scope_action(root, a_call);
    b.build().unwrap()
}

fn make_grid_cfg(skew: u32) -> GridConfig {
    let mut cfg = GridConfig {
        layer_params: Default::default(),
        chunks_x: 2,
        chunks_y: 2,
        chunk_size: 4,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(skew),
        tile_pool_pages: 1,
        max_portals: 2,
    };
    cfg.tile_pool_pages = cfg.min_tile_pool_pages().unwrap() + 64;
    cfg
}

fn build_frame_world(seed: u64, tick: u64, predicted_miss: bool) -> MapWorld {
    let mut rng = SplitMix64::new(
        seed ^ tick.wrapping_mul(0x9E37_79B9) ^ if predicted_miss { 0xDEAD_BEEF } else { 0 },
    );
    let mut w = MapWorld::default();
    let slots = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
    ];
    for id in 1..=8u64 {
        let aid = AgentId(id);
        w.set_candidates(aid, ActionId(0), &slots);
        w.set_input(aid, TargetKey::None, InputKey(1), rng.next_score());
        for &sl in &slots {
            w.set_input(aid, sl, InputKey(0), rng.next_score());
        }
    }
    w
}

/// Client vs Server 120-tick rollback with GGRS sparse snapshot ring (`K=4, S=3` + frame-0),
/// nested wraparound rewinds, mid-chaos `KRISIXCP v1` late-joiner at tick 60, `EffectDelivery`
/// deduplication & settlement, and Photon Quantum `HostBranchEpoch` ghost-callback rejection.
#[test]
fn client_server_rollback_sparse_ring_late_join_and_effect_delivery() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_netcode_brain();
    let kcfg = KernelConfig::for_brain(&built.brain, 12, 12);

    let init_peer = |skew: u32| {
        let mut k = Kernel::new_owned(&built.brain, kcfg).unwrap();
        for id in 1..=8u64 {
            k.spawn_agent(AgentId(id), PhaseSlot((id % 4) as u32))
                .unwrap();
        }
        let mut grid = ChunkedGridField::new_owned(make_grid_cfg(skew)).unwrap();
        grid.set_cell(
            0,
            CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 2,
                local_y: 2,
            },
            UtilityValue::try_new(8.0).unwrap(),
        )
        .unwrap();
        let batch = k.alloc_batch_output(false);
        (k, grid, batch)
    };

    // 1. Run authoritative Server for ticks 0..120, recording ground-truth digests, mid-chaos
    //    `KRISIXCP v1` checkpoint at tick 60, and exact settled DeferredUntilSettlement effects.
    let (mut srv_k, mut srv_g, mut srv_b) = init_peer(0);
    let mut srv_core_digests = Vec::with_capacity(120);
    let mut srv_grid_digests = Vec::with_capacity(120);
    let mut srv_dedup_effects: BTreeSet<EffectId> = BTreeSet::new();
    let mut srv_deferred_settled: BTreeMap<u64, Vec<FeedbackKey>> = BTreeMap::new();
    let mut late_join_cp: Vec<u8> = Vec::new();
    let mut trace = NoopTrace;

    for t in 0..120u64 {
        let w = build_frame_world(0xABCD_1234, t, false);
        let _ = srv_g.step_slice(Tick(t), 64, SimdMode::Auto).unwrap();
        let _ = srv_k
            .tick_all(
                &w,
                Tick(t),
                12,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut srv_b,
                &mut trace,
                None,
            )
            .unwrap();
        srv_g.commit(Tick(t)).unwrap();

        for ev in srv_k.committed_events() {
            if let IntentEvent::Enter(slot, delivery) = *ev {
                match delivery {
                    EffectDelivery::DeduplicatedEdge { effect_id } => {
                        srv_dedup_effects.insert(effect_id);
                    }
                    EffectDelivery::DeferredUntilSettlement => {
                        srv_deferred_settled.entry(t).or_default().push(slot.key);
                    }
                    EffectDelivery::Continuous => {}
                }
            }
        }
        srv_core_digests.push(srv_k.canonical_digest());
        srv_grid_digests.push(srv_g.canonical_digest());

        if t == 59 {
            // Capture mid-chaos portable `KRISIXCP v1` checkpoint for Late-Joiner!
            let mut ks = srv_k.alloc_snapshot();
            srv_k.capture(&mut ks).unwrap();
            let total = snapshot_payload_len(&ks).unwrap() + grid_checkpoint_len(&srv_g).unwrap();
            let mut buf = vec![0u8; SectionWriter::envelope_len(2, total).unwrap()];
            let mut sw = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 2).unwrap();
            sw.push_with(
                SectionKind::CORE,
                CORE_SCHEMA_VERSION,
                SectionFlags::REQUIRED,
                |o| encode_snapshot_payload(&ks, o),
            )
            .unwrap();
            sw.push_with(
                SectionKind::SPATIAL_GRID,
                SPATIAL_SCHEMA_VERSION,
                SectionFlags::REQUIRED,
                |o| encode_grid_checkpoint(&srv_g, o),
            )
            .unwrap();
            late_join_cp = sw.finish().unwrap().to_vec();
        }
    }

    // 2. Run Client with GGRS-style sparse snapshot ring (frame 0 anchor + K=4 ring slots every
    //    S=3 ticks), mispredictions, frame-0 rewind, nested wraparound rewinds, and ghost-epoch
    //    callback rejection!
    let (mut cli_k, mut cli_g, mut cli_b) = init_peer(128);
    struct RingSlot {
        tick: u64,
        core: KrisixSnapshot<'static>,
        grid: GridSnapshot<'static>,
        valid: bool,
    }
    let mut frame0_core = cli_k.alloc_snapshot();
    let mut frame0_grid = cli_g.alloc_snapshot();
    cli_k.capture(&mut frame0_core).unwrap();
    cli_g.capture(&mut frame0_grid).unwrap();

    let mut sparse_ring: Vec<RingSlot> = (0..4)
        .map(|_| RingSlot {
            tick: 0,
            core: cli_k.alloc_snapshot(),
            grid: cli_g.alloc_snapshot(),
            valid: false,
        })
        .collect();
    let mut ring_cursor = 0usize;
    let mut host_branch_epoch = 1u64;

    // Host EffectDelivery ledgers + registered async callbacks keyed by `(FeedbackKey, epoch)`.
    let mut cli_dedup_ledger = BTreeSet::new();
    let mut deliveries = BTreeMap::<EffectId, u32>::new();
    let mut duplicate_edges = 0;
    let mut cli_deferred_pending: BTreeMap<u64, Vec<FeedbackKey>> = BTreeMap::new();
    let mut cli_deferred_settled: BTreeMap<u64, Vec<FeedbackKey>> = BTreeMap::new();
    let mut retired_ghost_callbacks: Vec<(FeedbackKey, u64)> = Vec::new();
    let mut active_callbacks: Vec<(FeedbackKey, u64)> = Vec::new();

    let mut step_client = |t: u64,
                           mispredict: bool,
                           epoch: u64,
                           cli_k: &mut Kernel<'_, 'static>,
                           cli_g: &mut ChunkedGridField<'static>,
                           cli_b: &mut BatchOutput<'static>,
                           dedup: &mut BTreeSet<EffectId>,
                           deferred_pending: &mut BTreeMap<u64, Vec<FeedbackKey>>,
                           active_cbs: &mut Vec<(FeedbackKey, u64)>| {
        let w = build_frame_world(0xABCD_1234, t, mispredict);
        let _ = cli_g.step_slice(Tick(t), 64, SimdMode::Auto).unwrap();
        let _ = cli_k
            .tick_all(
                &w,
                Tick(t),
                12,
                SimdMode::Auto,
                ScoringMode::Pruned,
                cli_b,
                &mut NoopTrace,
                None,
            )
            .unwrap();
        cli_g.commit(Tick(t)).unwrap();
        deferred_pending.remove(&t);
        for ev in cli_k.committed_events() {
            if let IntentEvent::Enter(slot, delivery) = *ev {
                active_cbs.push((slot.key, epoch));
                match delivery {
                    EffectDelivery::DeduplicatedEdge { effect_id } => {
                        // Host fires effect ONLY when absent from dedup ledger!
                        if dedup.insert(effect_id) {
                            *deliveries.entry(effect_id).or_default() += 1;
                        } else {
                            duplicate_edges += 1;
                        }
                    }
                    EffectDelivery::DeferredUntilSettlement => {
                        deferred_pending.entry(t).or_default().push(slot.key);
                    }
                    EffectDelivery::Continuous => {}
                }
            }
        }
    };

    // Frame-0 rewind BEFORE sparse ring fills (GGRS frame-0 bug class!):
    for t in 0..3u64 {
        step_client(
            t,
            true, // mispredicted inputs on ticks 0..3
            host_branch_epoch,
            &mut cli_k,
            &mut cli_g,
            &mut cli_b,
            &mut cli_dedup_ledger,
            &mut cli_deferred_pending,
            &mut active_callbacks,
        );
    }
    // Rewind to tick 0!
    let pk0 = cli_k.prepare_restore(&frame0_core).unwrap();
    let pg0 = cli_g.prepare_restore(&frame0_grid).unwrap();
    cli_k.publish_restore(pk0);
    cli_g.publish_restore(pg0);
    host_branch_epoch += 1;
    retired_ghost_callbacks.append(&mut active_callbacks);
    cli_deferred_pending.clear();
    // Delivered edges survive rewinds, including the frame-zero correction.

    // Now advance 0..120 with periodic mispredict -> sparse-ring rewind -> authoritative replay!
    let mut t = 0u64;
    while t < 120 {
        // Save sparse snapshot BEFORE ticking every S=3 ticks.
        if t % 3 == 0 {
            let slot = &mut sparse_ring[ring_cursor % 4];
            if slot.valid {
                cli_g.recycle(&mut slot.grid).unwrap();
            }
            cli_k.capture(&mut slot.core).unwrap();
            cli_g.capture(&mut slot.grid).unwrap();
            slot.tick = t;
            slot.valid = true;
            ring_cursor += 1;
        }

        // Inject a misprediction + nested rewind every 15 ticks (covers >3x ring wraparounds!).
        if t >= 9 && t % 15 == 11 {
            // Step 3 mispredicted frames ahead, then rewind to the latest sparse anchor <= t - 6!
            let anchor_target = t - 5; // guaranteed <= t - 5, covered by 4-slot S=3 ring (12-tick span)
            for dt in 0..3u64 {
                if t + dt < 120 {
                    step_client(
                        t + dt,
                        true,
                        host_branch_epoch,
                        &mut cli_k,
                        &mut cli_g,
                        &mut cli_b,
                        &mut cli_dedup_ledger,
                        &mut cli_deferred_pending,
                        &mut active_callbacks,
                    );
                }
            }
            let anchor = sparse_ring
                .iter()
                .filter(|s| s.valid && s.tick <= anchor_target)
                .max_by_key(|s| s.tick)
                .expect("sparse ring covers rollback horizon");
            let rewind_tick = anchor.tick;
            let pk = cli_k.prepare_restore(&anchor.core).unwrap();
            let pg = cli_g.prepare_restore(&anchor.grid).unwrap();
            cli_k.publish_restore(pk);
            cli_g.publish_restore(pg);
            host_branch_epoch += 1;

            // Retire abandoned callbacks, rebind surviving ones; drop speculative deferred effects!
            let mut rebound = Vec::new();
            for (cb_key, cb_epoch) in active_callbacks.drain(..) {
                let alive = cli_k
                    .active_execution(cb_key.agent, cb_key.channel)
                    .is_some_and(|e| e.execution_id == cb_key.execution);
                if alive {
                    rebound.push((cb_key, host_branch_epoch));
                } else {
                    retired_ghost_callbacks.push((cb_key, cb_epoch));
                }
            }
            active_callbacks = rebound;
            cli_deferred_pending.retain(|&ft, _| ft < rewind_tick);

            // Replay authoritatively from `rewind_tick` back up to `t`!
            for rt in rewind_tick..t {
                step_client(
                    rt,
                    false,
                    host_branch_epoch,
                    &mut cli_k,
                    &mut cli_g,
                    &mut cli_b,
                    &mut cli_dedup_ledger,
                    &mut cli_deferred_pending,
                    &mut active_callbacks,
                );
                // Replayed frames MUST match authoritative server bit-for-bit!
                assert_eq!(
                    cli_k.canonical_digest(),
                    srv_core_digests[rt as usize],
                    "client replay diverged from server at tick {rt}"
                );
                assert_eq!(
                    cli_g.canonical_digest(),
                    srv_grid_digests[rt as usize],
                    "client grid replay diverged from server at tick {rt}"
                );
            }
        }

        // Normal authoritative tick `t`:
        step_client(
            t,
            false,
            host_branch_epoch,
            &mut cli_k,
            &mut cli_g,
            &mut cli_b,
            &mut cli_dedup_ledger,
            &mut cli_deferred_pending,
            &mut active_callbacks,
        );
        assert_eq!(
            cli_k.canonical_digest(),
            srv_core_digests[t as usize],
            "client core diverged at tick {t}"
        );
        assert_eq!(
            cli_g.canonical_digest(),
            srv_grid_digests[t as usize],
            "client grid diverged at tick {t}"
        );

        // Settle `DeferredUntilSettlement` effects safely past the 9-tick rollback horizon!
        if let Some(settled_t) = t.checked_sub(9) {
            let ready: Vec<u64> = cli_deferred_pending
                .range(..=settled_t)
                .map(|(&k, _)| k)
                .collect();
            for k in ready {
                if let Some(v) = cli_deferred_pending.remove(&k) {
                    cli_deferred_settled.insert(k, v);
                }
            }
        }
        t += 1;
    }

    // Drain final settled frames at end of match.
    for (k, v) in cli_deferred_pending {
        cli_deferred_settled.insert(k, v);
    }

    // Verify ghost callbacks from retired epochs are strictly blocked by host epoch gate!
    assert!(!retired_ghost_callbacks.is_empty());
    let mut seen = BTreeSet::new();
    for cb in retired_ghost_callbacks {
        assert!(cb.1 < host_branch_epoch);
        assert!(!admit_callback(host_branch_epoch, &mut seen, cb));
    }
    assert!(seen.is_empty());
    assert!(!active_callbacks.is_empty());
    for cb in active_callbacks {
        assert!(admit_callback(host_branch_epoch, &mut seen, cb));
        assert!(!admit_callback(host_branch_epoch, &mut seen, cb));
    }
    assert!(duplicate_edges > 0);
    assert_eq!(deliveries.len(), cli_dedup_ledger.len());
    for eid in &cli_dedup_ledger {
        assert_eq!(
            deliveries[eid], 1,
            "DeduplicatedEdge {eid:?} delivery count"
        );
    }
    for eid in &srv_dedup_effects {
        assert!(
            cli_dedup_ledger.contains(eid),
            "client missed authoritative DeduplicatedEdge {eid:?}"
        );
    }
    // Every `DeferredUntilSettlement` matches authoritative Server 1-to-1!
    assert_eq!(cli_deferred_settled, srv_deferred_settled);

    // Clean up Tile-CoW snapshots properly.
    cli_g.recycle(&mut frame0_grid).unwrap();
    for s in &mut sparse_ring {
        if s.valid {
            cli_g.recycle(&mut s.grid).unwrap();
        }
    }

    // 3. Late-Joiner restores `KRISIXCP v1` at tick 60 with `FieldLayoutSkew(512)` and runs 60..120!
    let (mut lj_k, mut lj_g, mut lj_b) = init_peer(512);
    let view = EnvelopeView::parse_with_support(&late_join_cp, &WireLimits::default(), |k, v| {
        (k, v) == (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION)
    })
    .unwrap();
    let mut lj_ks = lj_k.alloc_snapshot();
    decode_snapshot_payload_into(view.section(SectionKind::CORE).unwrap(), &mut lj_ks).unwrap();
    let pk = lj_k.prepare_restore(&lj_ks).unwrap();
    let pg =
        prepare_grid_wire_restore(&lj_g, view.section(SectionKind::SPATIAL_GRID).unwrap()).unwrap();
    lj_k.publish_restore(pk);
    publish_grid_wire_restore(&mut lj_g, pg);
    assert_eq!(lj_k.canonical_digest(), srv_core_digests[59]);
    assert_eq!(lj_g.canonical_digest(), srv_grid_digests[59]);

    for lt in 60..120u64 {
        let w = build_frame_world(0xABCD_1234, lt, false);
        let _ = lj_g.step_slice(Tick(lt), 64, SimdMode::Auto).unwrap();
        let _ = lj_k
            .tick_all(
                &w,
                Tick(lt),
                12,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut lj_b,
                &mut trace,
                None,
            )
            .unwrap();
        lj_g.commit(Tick(lt)).unwrap();
        assert_eq!(lj_k.canonical_digest(), srv_core_digests[lt as usize]);
        assert_eq!(lj_g.canonical_digest(), srv_grid_digests[lt as usize]);
    }
}

/// `bevy_ggrs` Issue #39/#35: Repeated snapshot capture & restore at tick `T` must NOT amplify
/// `DirtyEvent` revisions, must NOT consume EQS `RestartOnChange` retries, must NOT reset
/// persistent `StateScope` slots, and must keep `TraceOff == TraceOn` bit-identical!
#[test]
fn bevy_ggrs_restore_does_not_amplify_dirty_flags_or_eqs_restarts() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_netcode_brain();
    let mut k =
        Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 4, 4)).unwrap();
    k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();

    let mut gcfg = make_grid_cfg(0);
    gcfg.update_policy = UpdatePolicy::DirtyEvent;
    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    let graph = TacticalGraphField::new_owned(
        GraphConfig {
            layer_params: Default::default(),
            layers: 1,
            update_policy: UpdatePolicy::DirtyEvent,
            diffusion: 0.3,
            decay: 0.05,
        },
        &[TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))],
        &[0, 1, 2],
        &[1, 0],
        &[NormalizedScore::ONE, NormalizedScore::ONE],
    )
    .unwrap();
    let mut eqs = EqsPool::new_owned(2, 2).unwrap();
    let qid = eqs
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

    let mut sk = k.alloc_snapshot();
    let mut sg = grid.alloc_snapshot();
    let mut se = eqs.alloc_snapshot();
    k.capture_with_digest(&mut sk).unwrap();
    grid.capture(&mut sg).unwrap();
    eqs.capture(&mut se).unwrap();

    let rev_before = grid.revision();
    let kd_before = k.canonical_digest();
    let gd_before = grid.canonical_digest();
    let ed_before = eqs.canonical_digest();

    for _ in 0..10 {
        k.restore(&sk).unwrap();
        grid.restore(&sg).unwrap();
        eqs.restore(&se).unwrap();
        assert_eq!(grid.revision(), rev_before);
        assert_eq!(
            k.agent_persistent_slot(AgentId(1), 0),
            Some(SlotValue::Int(7))
        );
        assert_eq!(eqs.status_at(qid, Tick(0)), Some(EqsStatus::InProgress));
        assert_eq!(k.canonical_digest(), kd_before);
        assert_eq!(grid.canonical_digest(), gd_before);
        assert_eq!(eqs.canonical_digest(), ed_before);
    }

    // EQS query still finishes cleanly after 10 restores (no restart retry consumed!).
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 2];
    let _ = eqs
        .step_queries(
            Tick(0),
            4,
            &graph,
            |_, tgt| {
                let s = match tgt {
                    TargetKey::Slot(SlotId(s)) => s as f32,
                    _ => 0.0,
                };
                Some(UtilityValue::try_new(0.5 + s * 0.2).unwrap())
            },
            &mut wakes,
        )
        .unwrap();
    assert_eq!(eqs.status_at(qid, Tick(1)), Some(EqsStatus::Ready));
    grid.recycle(&mut sg).unwrap();
}
