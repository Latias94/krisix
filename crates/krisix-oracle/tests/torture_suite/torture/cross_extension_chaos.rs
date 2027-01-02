//! Combined-arms cross-extension chaos, Factorio "Heavy Mode", Photon Quantum Tile-CoW
//! dirty-tracking completeness oracle, and Unreal/Fluid-HTN/BT.CPP joint-barrier torture tests.
#![forbid(unsafe_code)]

use krisix::{
    prelude::*,
    wire_codec::{
        CORE_SCHEMA_VERSION, decode_snapshot_payload_into, encode_snapshot_payload,
        snapshot_payload_len,
    },
};
use krisix_cook::prelude::*;
use krisix_htn::{
    domain::FactCondition,
    planner::StepCommitOutcome,
    prelude::*,
    wire_section::{
        HTN_SCHEMA_VERSION, decode_htn_checkpoint_into, encode_htn_checkpoint, htn_checkpoint_len,
    },
};
use krisix_oracle::adapter::{MapWorld, SplitMix64};
use krisix_spatial::{
    prelude::*,
    wire_section::{
        SPATIAL_SCHEMA_VERSION, decode_eqs_checkpoint_into, decode_graph_checkpoint_into,
        encode_eqs_checkpoint, encode_graph_checkpoint, encode_grid_checkpoint, eqs_checkpoint_len,
        graph_checkpoint_len, grid_checkpoint_len, prepare_grid_wire_restore,
        publish_grid_wire_restore,
    },
};

fn build_heavy_mode_assets() -> (BuiltBrain, BuiltHtnDomain, GridConfig) {
    let mut bb = BrainBuilder::new(2, 2);
    let cover_pool = bb.add_quota_pool("cover", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let root = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let a_cover = bb.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .quota(cover_pool, TickDelta(3))
            .max_duration(TickDelta(5))
            .hysteresis(
                UtilityValue::try_new(1.1).unwrap(),
                UtilityValue::try_new(0.05).unwrap(),
            )
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::identity(),
            ),
    );
    let a_watch = bb.add_action(
        "watch",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .resources(ResourceMask(0b10))
            .consideration(InputSource::Agent(InputKey(1)), ResponseCurve::smoothstep()),
    );
    bb.scope_action(root, a_cover);
    bb.scope_action(root, a_watch);
    let built = bb.build().unwrap();

    let mut hb = HtnDomainBuilder::new();
    let f_armed = hb.add_bool_fact("armed", false);
    let f_count = hb.add_int_fact("count", 0);
    let p_cover = hb.add_primitive(
        "p_cover",
        PrimitiveDraft::new(a_cover.0)
            .target(TargetKey::Slot(SlotId(1)))
            .effect(FactEffect {
                key: f_count.0,
                op: FactEffectOp::AddInt(1),
                effect_type: EffectType::PlanAndExecute,
            }),
    );
    let p_watch = hb.add_primitive(
        "p_watch",
        PrimitiveDraft::new(a_watch.0).effect(FactEffect {
            key: f_armed.0,
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanAndExecute,
        }),
    );
    let pause = hb.add_pause_plan("pause");
    let root_task = hb.add_compound("squad_plan");
    hb.add_method(root_task, [], [p_cover, pause, p_watch])
        .unwrap();
    let htn_dom = hb.build().unwrap();

    let mut gcfg = GridConfig {
        layer_params: Default::default(),
        chunks_x: 2,
        chunks_y: 2,
        chunk_size: 4,
        floors: 2,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::DirtyEvent,
        diffusion: 0.4,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 1,
        max_portals: 4,
    };
    gcfg.tile_pool_pages = gcfg.min_tile_pool_pages().unwrap() + 24;
    (built, htn_dom, gcfg)
}

/// Factorio FFF #63/#315 "Heavy Mode": compare (A) uninterrupted run vs (B) every-tick hot
/// snapshot capture->restore vs (C) every-tick `KRISIXCP v1` wire encode->decode into a freshly
/// allocated runtime with different `FieldLayoutSkew`. Any unserialized hidden tie-break counter,
/// waiting_age, cursor, or revision field causes immediate drift!
#[test]
fn factorio_heavy_mode_every_tick_snapshot_and_wire_v1_zero_drift() {
    let _guard = DeterministicFpGuard::enter();
    let (built, built_htn, gcfg) = build_heavy_mode_assets();
    let htn_dom = built_htn.domain();
    let kcfg = KernelConfig::for_brain(&built.brain, 8, 8);
    let hlim = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 16,
        max_plan_steps: 6,
        max_undo_entries: 16,
    };
    let graph_cfg = GraphConfig {
        layer_params: Default::default(),
        layers: 1,
        update_policy: UpdatePolicy::DirtyEvent,
        diffusion: 0.35,
        decay: 0.05,
    };
    let graph_nodes = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
    ];
    let graph_offsets = [0u32, 1, 2, 2]; // Node 2 is isolated (zero outgoing edges)!
    let graph_neighbors = [1u32, 0];
    let graph_weights = [NormalizedScore::ONE, NormalizedScore::try_new(0.5).unwrap()];

    struct Rig<'a> {
        k: Kernel<'a, 'static>,
        grid: ChunkedGridField<'static>,
        graph: TacticalGraphField<'static>,
        eqs: EqsPool<'static>,
        query: Option<krisix_spatial::EqsQueryId>,
        htn: HtnPlanner<'a, 'static>,
        batch: BatchOutput<'static>,
    }

    let make_rig = |skew: u32| -> Rig<'_> {
        let mut k = Kernel::new_owned(&built.brain, kcfg).unwrap();
        for id in 1..=6u64 {
            k.spawn_agent(AgentId(id), PhaseSlot((id % 3) as u32))
                .unwrap();
        }
        k.set_agent_sleep(AgentId(5), true).unwrap();
        let mut grid = ChunkedGridField::new_owned(GridConfig {
            layout_skew: FieldLayoutSkew(skew),
            ..gcfg
        })
        .unwrap();
        grid.add_portal(FloorPortal {
            from: CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 2,
                local_y: 2,
            },
            to: CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 1,
                local_x: 2,
                local_y: 2,
            },
            weight: NormalizedScore::try_new(0.5).unwrap(),
        })
        .unwrap();
        grid.set_cell(
            0,
            CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 1,
                local_y: 1,
            },
            UtilityValue::try_new(5.0).unwrap(),
        )
        .unwrap();
        let mut graph = TacticalGraphField::new_owned(
            graph_cfg,
            &graph_nodes,
            &graph_offsets,
            &graph_neighbors,
            &graph_weights,
        )
        .unwrap();
        graph
            .set_node_value(0, 0, UtilityValue::try_new(4.0).unwrap())
            .unwrap();
        let eqs = EqsPool::new_owned(4, 2).unwrap();
        let htn = HtnPlanner::new_owned(htn_dom, hlim, AgentId(1)).unwrap();
        let batch = k.alloc_batch_output(false);
        Rig {
            k,
            grid,
            graph,
            eqs,
            query: None,
            htn,
            batch,
        }
    };

    let mut rig_clean = make_rig(0);
    let mut rig_snap = make_rig(64);
    let mut rig_wire = make_rig(256);

    let mut snap_k = rig_snap.k.alloc_snapshot();
    let mut snap_grid = rig_snap.grid.alloc_snapshot();
    let mut snap_graph = rig_snap.graph.alloc_snapshot();
    let mut snap_eqs = rig_snap.eqs.alloc_snapshot();
    let mut snap_htn = rig_snap.htn.alloc_snapshot();

    let step_one = |rig: &mut Rig<'_>, t: u64, world: &MapWorld| {
        if t % 4 == 0 {
            rig.grid.mark_dirty();
            rig.graph.mark_dirty();
        }
        if t % 7 == 0 {
            assert!(rig.query.is_none());
            rig.query = Some(
                rig.eqs
                    .submit(
                        EqsRequest {
                            query_tag: 0,
                            generator: Default::default(),
                            agent: AgentId(2),
                            top_k: 2,
                            restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                            timeout: TickDelta(6),
                        },
                        rig.graph.source_stamp(),
                        Tick(t),
                    )
                    .unwrap(),
            );
        }
        if t == 0 {
            rig.htn
                .begin_plan(
                    TaskId(3),
                    Tick(t),
                    TickDelta(8),
                    krisix_htn::planner::ReplanMode::Replace,
                )
                .unwrap();
        } else if rig.htn.is_awaiting_pause_continuation() {
            let _ = rig.htn.begin_resume_pause(Tick(t), TickDelta(8));
        }

        let _ = rig.grid.step_slice(Tick(t), 16, SimdMode::Auto).unwrap();
        let _ = rig.graph.step_slice(Tick(t), 4).unwrap();
        let mut wakes = [ExtensionMandatoryItem {
            agent: AgentId(0),
            tag: 0,
        }; 4];
        let (_scored, wc) = rig
            .eqs
            .step_queries(
                Tick(t),
                2,
                &rig.graph,
                |_, tgt| {
                    let s = match tgt {
                        TargetKey::Slot(SlotId(s)) => s as f32,
                        _ => 0.0,
                    };
                    Some(UtilityValue::try_new(0.2 + s * 0.25).unwrap())
                },
                &mut wakes,
            )
            .unwrap();
        for &w in &wakes[..wc] {
            let _ = rig.k.push_extension_mandatory(w);
        }
        if let Some(id) = rig.query {
            let status = rig
                .eqs
                .status_at_stamp(id, Tick(t), rig.graph.source_stamp())
                .unwrap();
            if status != EqsStatus::InProgress {
                if status == EqsStatus::Ready {
                    assert!(!rig.eqs.ready_results(id, Tick(t)).unwrap().is_empty());
                }
                assert!(rig.eqs.release(id));
                rig.query = None;
            }
        }
        let (_out, hw) = rig.htn.step_plan(Tick(t), 2);
        if let Some(w) = hw {
            let _ = rig.k.push_extension_mandatory(w);
        }

        let mut proposed = None;
        if let Some(step) = rig.htn.current_step()
            && !rig.htn.is_active_step_in_flight()
            && let Some(prop) = rig
                .htn
                .propose_current_step(
                    &built.brain.actions()[usize::from(step.action.0)],
                    UtilityValue::try_new(0.9).unwrap(),
                    false,
                )
                .unwrap()
        {
            rig.k.push_external_proposal(prop).unwrap();
            proposed = Some(step);
        }

        let mut trace = NoopTrace;
        let plan = rig.k.plan_tick(world, Tick(t), 6, false).unwrap();
        rig.batch.clear(false);
        rig.k
            .run_batch(
                &plan,
                plan.worker_range(0, 1),
                world,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut rig.batch,
            )
            .unwrap();
        let pk = rig
            .k
            .prepare_commit(&plan, core::slice::from_ref(&rig.batch))
            .unwrap();
        let outcome = if let Some(step) = proposed {
            let def = &built.brain.actions()[usize::from(step.action.0)];
            match rig
                .k
                .prepared_verdict(&pk, AgentId(1), def.channel)
                .unwrap()
            {
                Some(v)
                    if v.is_accepted() && v.action == step.action && v.target == step.target =>
                {
                    StepCommitOutcome::AcceptedInFlight(v.feedback_key.unwrap())
                }
                _ => StepCommitOutcome::Rejected,
            }
        } else if let Some(key) = rig.htn.active_step_key()
            && t % 3 == 2
        {
            StepCommitOutcome::StepCompleted(key)
        } else {
            StepCommitOutcome::None
        };
        let pg = rig.grid.prepare_commit(Tick(t)).unwrap();
        let pgr = rig.graph.prepare_commit(Tick(t)).unwrap();
        let ph = rig.htn.prepare_commit(Tick(t), outcome).unwrap();

        let _ = rig.k.publish_commit(pk, &mut trace, None);
        rig.grid.publish_commit(pg);
        rig.graph.publish_commit(pgr);
        rig.htn.publish_commit(ph);
    };

    let mut rng = SplitMix64::new(0xFAC7_0123);
    let mut world = MapWorld::default();
    let slots = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let limits = WireLimits::default();

    for t in 0..60u64 {
        for id in 1..=6u64 {
            let aid = AgentId(id);
            world.set_candidates(aid, ActionId(0), &slots);
            world.set_input(aid, TargetKey::None, InputKey(1), rng.next_score());
            for &sl in &slots {
                world.set_input(aid, sl, InputKey(0), rng.next_score());
            }
        }

        step_one(&mut rig_clean, t, &world);
        step_one(&mut rig_snap, t, &world);
        step_one(&mut rig_wire, t, &world);

        // Trajectory B: every-tick hot capture -> restore!
        rig_snap.grid.recycle(&mut snap_grid).unwrap();
        rig_snap.k.capture_with_digest(&mut snap_k).unwrap();
        rig_snap.grid.capture(&mut snap_grid).unwrap();
        rig_snap.graph.capture(&mut snap_graph).unwrap();
        rig_snap.eqs.capture(&mut snap_eqs).unwrap();
        rig_snap.htn.capture(&mut snap_htn).unwrap();
        rig_snap.k.restore(&snap_k).unwrap();
        rig_snap.grid.restore(&snap_grid).unwrap();
        rig_snap.graph.restore(&snap_graph).unwrap();
        rig_snap.eqs.restore(&snap_eqs).unwrap();
        rig_snap.htn.restore(&snap_htn).unwrap();

        // Trajectory C: every-tick KRISIXCP v1 wire round-trip into a brand-new skewed runtime!
        let mut wk = rig_wire.k.alloc_snapshot();
        let mut wgr = rig_wire.graph.alloc_snapshot();
        let mut weq = rig_wire.eqs.alloc_snapshot();
        let mut wht = rig_wire.htn.alloc_snapshot();
        rig_wire.k.capture_with_digest(&mut wk).unwrap();
        rig_wire.graph.capture(&mut wgr).unwrap();
        rig_wire.eqs.capture(&mut weq).unwrap();
        rig_wire.htn.capture(&mut wht).unwrap();

        let payload_total = snapshot_payload_len(&wk).unwrap()
            + grid_checkpoint_len(&rig_wire.grid).unwrap()
            + graph_checkpoint_len(&wgr).unwrap()
            + eqs_checkpoint_len(&weq).unwrap()
            + htn_checkpoint_len(&wht).unwrap();
        let mut buf = vec![0u8; SectionWriter::envelope_len(5, payload_total).unwrap()];
        let mut sw = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 5).unwrap();
        sw.push_with(
            SectionKind::CORE,
            CORE_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            |o| encode_snapshot_payload(&wk, o),
        )
        .unwrap();
        sw.push_with(
            SectionKind::SPATIAL_GRID,
            SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            |o| encode_grid_checkpoint(&rig_wire.grid, o),
        )
        .unwrap();
        sw.push_with(
            SectionKind::SPATIAL_GRAPH,
            SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            |o| encode_graph_checkpoint(&wgr, o),
        )
        .unwrap();
        sw.push_with(
            SectionKind::SPATIAL_EQS,
            SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            |o| encode_eqs_checkpoint(&weq, o),
        )
        .unwrap();
        sw.push_with(
            SectionKind::HTN_PLANNER,
            HTN_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            |o| encode_htn_checkpoint(&wht, o),
        )
        .unwrap();
        let cp = sw.finish().unwrap().to_vec();

        let mut fresh = make_rig(((t * 128) % 1024) as u32);
        let view = EnvelopeView::parse_with_support(&cp, &limits, |k, v| {
            matches!(
                (k, v),
                (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION)
                    | (SectionKind::SPATIAL_GRAPH, SPATIAL_SCHEMA_VERSION)
                    | (SectionKind::SPATIAL_EQS, SPATIAL_SCHEMA_VERSION)
                    | (SectionKind::HTN_PLANNER, HTN_SCHEMA_VERSION)
            )
        })
        .unwrap();
        decode_snapshot_payload_into(view.section(SectionKind::CORE).unwrap(), &mut wk).unwrap();
        decode_graph_checkpoint_into(view.section(SectionKind::SPATIAL_GRAPH).unwrap(), &mut wgr)
            .unwrap();
        decode_eqs_checkpoint_into(view.section(SectionKind::SPATIAL_EQS).unwrap(), &mut weq)
            .unwrap();
        decode_htn_checkpoint_into(view.section(SectionKind::HTN_PLANNER).unwrap(), &mut wht)
            .unwrap();
        let pk = fresh.k.prepare_restore(&wk).unwrap();
        let pg = prepare_grid_wire_restore(
            &fresh.grid,
            view.section(SectionKind::SPATIAL_GRID).unwrap(),
        )
        .unwrap();
        let pgr = fresh.graph.prepare_restore(&wgr).unwrap();
        let peq = fresh.eqs.prepare_restore(&weq).unwrap();
        let ph = fresh.htn.prepare_restore_with_kernel(&wht, &pk).unwrap();
        fresh.k.publish_restore(pk);
        publish_grid_wire_restore(&mut fresh.grid, pg);
        fresh.graph.publish_restore(pgr);
        fresh.eqs.publish_restore(peq);
        fresh.htn.publish_restore(ph);
        fresh.query = rig_wire.query;
        rig_wire = fresh;
        for rig in [&rig_clean, &rig_snap, &rig_wire] {
            assert_eq!(rig.eqs.active_count(), usize::from(rig.query.is_some()));
            if let Some(id) = rig.query {
                assert!(rig.eqs.query_state(id).is_some());
            }
        }

        // Every single subsystem digest MUST match across Clean == HotSnap == FreshWire on EVERY tick!
        assert_eq!(
            rig_snap.k.canonical_digest(),
            rig_clean.k.canonical_digest(),
            "tick={t} core hot-snap drift"
        );
        assert_eq!(
            rig_wire.k.canonical_digest(),
            rig_clean.k.canonical_digest(),
            "tick={t} core wire drift"
        );
        assert_eq!(
            rig_snap.grid.canonical_digest(),
            rig_clean.grid.canonical_digest(),
            "tick={t} grid hot-snap drift"
        );
        assert_eq!(
            rig_wire.grid.canonical_digest(),
            rig_clean.grid.canonical_digest(),
            "tick={t} grid wire drift"
        );
        assert_eq!(
            rig_snap.graph.canonical_digest(),
            rig_clean.graph.canonical_digest(),
            "tick={t} graph hot-snap drift"
        );
        assert_eq!(
            rig_wire.graph.canonical_digest(),
            rig_clean.graph.canonical_digest(),
            "tick={t} graph wire drift"
        );
        assert_eq!(
            rig_snap.eqs.canonical_digest(),
            rig_clean.eqs.canonical_digest(),
            "tick={t} eqs hot-snap drift"
        );
        assert_eq!(
            rig_wire.eqs.canonical_digest(),
            rig_clean.eqs.canonical_digest(),
            "tick={t} eqs wire drift"
        );
        assert_eq!(
            rig_snap.htn.canonical_digest(),
            rig_clean.htn.canonical_digest(),
            "tick={t} htn hot-snap drift"
        );
        assert_eq!(
            rig_wire.htn.canonical_digest(),
            rig_clean.htn.canonical_digest(),
            "tick={t} htn wire drift"
        );
    }

    for rig in [&mut rig_clean, &mut rig_snap, &mut rig_wire] {
        if let Some(id) = rig.query.take() {
            assert!(rig.eqs.release(id));
        }
        assert_eq!(rig.eqs.active_count(), 0);
    }
    rig_snap.grid.recycle(&mut snap_grid).unwrap();
}

/// Photon Quantum 3 Diff-Copy / Tile-CoW Dirty-Tracking Completeness Oracle:
/// Captures 8 snapshots sharing cold tiles, mutates EVERY write path (`set_cell`, `splat_stamp`,
/// `set_wall`, `fill_open_layer`, `step_slice`, `shift_origin`), recycles out-of-order, restores
/// across branches, and verifies EVERY cell matches its deep-cloned full reference bit-for-bit!
#[test]
fn photon_quantum_tile_cow_dirty_tracking_completeness_and_out_of_order_recycle() {
    let _guard = DeterministicFpGuard::enter();
    let mut cfg = GridConfig {
        layer_params: Default::default(),
        chunks_x: 4,
        chunks_y: 4,
        chunk_size: 4,
        floors: 2,
        layers: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::DirtyEvent,
        diffusion: 0.4,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(128),
        tile_pool_pages: 1,
        max_portals: 4,
    };
    cfg.tile_pool_pages = cfg.min_tile_pool_pages().unwrap() + 512;
    let mut grid = ChunkedGridField::new_owned(cfg).unwrap();

    #[derive(Clone)]
    struct DeepOracle {
        digest: [u8; 32],
        cells: Vec<(u8, usize, usize, usize, bool, u32)>,
    }
    let snapshot_oracle = |g: &ChunkedGridField<'_>| -> DeepOracle {
        let mut cells = Vec::new();
        for layer in 0..2u8 {
            for floor in 0..2usize {
                for gy in 0..16usize {
                    for gx in 0..16usize {
                        let ck = g.local_to_cell(floor, gy, gx).unwrap();
                        let open = g.is_open(ck);
                        let bits = g
                            .sample(layer, ck)
                            .map_or(0u32, |s| s.value.get().to_bits());
                        cells.push((layer, floor, gy, gx, open, bits));
                    }
                }
            }
        }
        DeepOracle {
            digest: g.canonical_digest(),
            cells,
        }
    };

    let mut rng = SplitMix64::new(0xC077_A11A);
    let mut snaps: Vec<(GridSnapshot<'static>, DeepOracle)> = Vec::new();

    for step in 0..32u64 {
        let floor = (rng.next_u64() % 2) as usize;
        let layer = (rng.next_u64() % 2) as u8;
        let gy = (rng.next_u64() % 16) as usize;
        let gx = (rng.next_u64() % 16) as usize;
        let cell = grid.local_to_cell(floor, gy, gx).unwrap();

        match step % 6 {
            0 => {
                grid.set_cell(
                    layer,
                    cell,
                    UtilityValue::try_new(1.0 + (step % 5) as f32).unwrap(),
                )
                .unwrap();
            }
            1 => {
                grid.splat_stamp(layer, cell, 2, UtilityValue::try_new(3.5).unwrap())
                    .unwrap();
            }
            2 => {
                grid.set_wall(cell, step % 12 == 2).unwrap();
            }
            3 => {
                grid.fill_open_layer(
                    layer,
                    UtilityValue::try_new(0.25 * ((step % 4) as f32)).unwrap(),
                )
                .unwrap();
            }
            4 => {
                grid.mark_dirty();
                let _ = grid.step_slice(Tick(step), 64, SimdMode::Auto).unwrap();
                grid.commit(Tick(step + 1)).unwrap();
            }
            _ => {
                grid.shift_origin(
                    if step % 2 == 0 { 1 } else { -1 },
                    if step % 3 == 0 { 1 } else { 0 },
                )
                .unwrap();
            }
        }

        if snaps.len() < 8 && step % 4 == 0 {
            let mut s = grid.alloc_snapshot();
            grid.capture(&mut s).unwrap();
            snaps.push((s, snapshot_oracle(&grid)));
        }
    }

    assert_eq!(snaps.len(), 8);

    // Out-of-order recycle S0, S2, S4, S7; mutate live grid; then restore & verify S3, S5, S1, S6!
    for idx in [7usize, 4, 2, 0] {
        let (mut old, _) = snaps.remove(idx);
        grid.recycle(&mut old).unwrap();
    }

    // Mutate after partial recycle — MUST NOT bleed into remaining snapshots!
    let c0 = grid.local_to_cell(0, 5, 5).unwrap();
    grid.set_cell(0, c0, UtilityValue::try_new(99.0).unwrap())
        .unwrap();
    grid.mark_dirty();
    let _ = grid.step_slice(Tick(100), 128, SimdMode::Auto).unwrap();
    grid.commit(Tick(101)).unwrap();

    for (i, (snap, oracle)) in snaps.iter().enumerate() {
        grid.restore(snap).unwrap();
        assert_eq!(
            grid.canonical_digest(),
            oracle.digest,
            "Tile-CoW digest bleed on surviving snapshot #{i}"
        );
        let got = snapshot_oracle(&grid);
        assert_eq!(
            got.cells, oracle.cells,
            "Tile-CoW pixel bleed on surviving snapshot #{i}"
        );
        // Mutate again between restores to verify copy-on-write triggers cleanly after restore!
        let cx = grid.local_to_cell(1, i * 2, i * 2).unwrap();
        grid.set_cell(1, cx, UtilityValue::try_new(42.0).unwrap())
            .unwrap();
    }

    for (mut snap, _) in snaps {
        grid.recycle(&mut snap).unwrap();
    }
}

/// Unreal UE-200115 (EQS same-frame abort & F->F+1 Top-K #1 invalidation fallback) +
/// UE-41293 / Recast #797/#826 (extreme negative/large origin rebase + portal preservation) +
/// BehaviorTree.CPP #875 / Fluid-HTN (rejection at every step, PausePlan, exact expansion cap
/// precedence, MTR strict lexicographic ordering, and joint prepare-failure rollback).
#[test]
fn combined_arms_eqs_abort_portal_rebase_and_htn_rejection_fault_matrix() {
    let _guard = DeterministicFpGuard::enter();

    // 1. UE-41293 / Recast #797/#826: extreme negative & near-max origin shift + portal wire roundtrip.
    let mut gcfg = GridConfig {
        layer_params: Default::default(),
        chunks_x: 2,
        chunks_y: 2,
        chunk_size: 4,
        floors: 2,
        layers: 1,
        origin_chunk_x: -1_000_000,
        origin_chunk_y: 500_000_000,
        update_policy: UpdatePolicy::DirtyEvent,
        diffusion: 0.4,
        decay: 0.0,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 1,
        max_portals: 2,
    };
    gcfg.tile_pool_pages = gcfg.min_tile_pool_pages().unwrap() + 8;
    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    let p_a = grid.local_to_cell(0, 2, 2).unwrap();
    let p_b = grid.local_to_cell(1, 2, 2).unwrap();
    grid.add_portal(FloorPortal {
        from: p_a,
        to: p_b,
        weight: NormalizedScore::try_new(0.5).unwrap(),
    })
    .unwrap();
    grid.set_cell(0, p_a, UtilityValue::try_new(8.0).unwrap())
        .unwrap();
    grid.mark_dirty();
    assert!(grid.step_slice(Tick(0), 256, SimdMode::Auto).unwrap() > 0);
    grid.commit(Tick(1)).unwrap();
    // Floor 1 must receive cross-floor portal influence at p_b even at extreme world coordinates!
    assert!(
        grid.sample(0, p_b).unwrap().value.get() > 0.0,
        "cross-floor portal lost at extreme coordinates"
    );
    // Wire round-trip preserves portals (Recast #797)!
    let mut wire = vec![0u8; grid_checkpoint_len(&grid).unwrap()];
    let written = encode_grid_checkpoint(&grid, &mut wire).unwrap();
    let mut grid2 = ChunkedGridField::new_owned(gcfg).unwrap();
    let pr = prepare_grid_wire_restore(&grid2, &wire[..written]).unwrap();
    publish_grid_wire_restore(&mut grid2, pr);
    assert_eq!(grid2.canonical_digest(), grid.canonical_digest());
    grid2.mark_dirty();
    grid2.step_slice(Tick(1), 256, SimdMode::Auto).unwrap();
    grid2.commit(Tick(2)).unwrap();
    grid.mark_dirty();
    grid.step_slice(Tick(1), 256, SimdMode::Auto).unwrap();
    grid.commit(Tick(2)).unwrap();
    assert_eq!(
        grid2.canonical_digest(),
        grid.canonical_digest(),
        "post-restore portal diffusion diverged (portal dropped on save/load)"
    );

    // 2. UE-200115: EQS same-frame abort race + F->F+1 Top-K #1 invalidation fallback to #2!
    let graph = TacticalGraphField::new_owned(
        GraphConfig {
            layer_params: Default::default(),
            layers: 1,
            update_policy: UpdatePolicy::DirtyEvent,
            diffusion: 0.2,
            decay: 0.0,
        },
        &[
            TargetKey::Slot(SlotId(1)),
            TargetKey::Slot(SlotId(2)),
            TargetKey::Slot(SlotId(3)),
        ],
        &[0, 1, 2, 2],
        &[1, 0],
        &[NormalizedScore::ONE, NormalizedScore::ONE],
    )
    .unwrap();
    let mut eqs = EqsPool::new_owned(4, 3).unwrap();
    let q_abort = eqs
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            graph.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let q_fallback = eqs
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(2),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            graph.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];
    let _ = eqs
        .step_queries(
            Tick(0),
            16,
            &graph,
            |_, tgt| {
                // Slot 1 highest (0.9), Slot 2 second (0.7), Slot 3 lowest (0.3)
                let score = match tgt {
                    TargetKey::Slot(SlotId(1)) => 0.9,
                    TargetKey::Slot(SlotId(2)) => 0.7,
                    _ => 0.3,
                };
                Some(UtilityValue::try_new(score).unwrap())
            },
            &mut wakes,
        )
        .unwrap();
    // Release q_abort on exact frame it finishes (UE-200115 race):
    assert!(eqs.release(q_abort));
    assert_eq!(eqs.status_at(q_abort, Tick(1)), None);
    // Invisible on frame F (Tick 0), visible on frame F+1 (Tick 1):
    assert!(eqs.ready_results(q_fallback, Tick(0)).is_none());
    // Invalidate #1 (SlotId(1)) at commit revalidation -> MUST fall back to #2 (SlotId(2))!
    let picked = eqs
        .revalidate_best(q_fallback, Tick(1), graph.source_stamp(), |t| {
            t != TargetKey::Slot(SlotId(1))
        })
        .expect("must fall back to #2 when #1 is invalidated at commit");
    assert_eq!(picked.target, TargetKey::Slot(SlotId(2)));

    // 3. Fluid-HTN + BT.CPP #875: Rejection at EVERY step [0, 1, 2], exact expansion-cap
    // precedence (`max_expansions == slice_remaining` -> ExpansionLimitReached), and MTR strict order!
    let mut hb = HtnDomainBuilder::new();
    let f_s0 = hb.add_bool_fact("s0", false);
    let f_s1 = hb.add_bool_fact("s1", false);
    let f_s2 = hb.add_bool_fact("s2", false);
    let f_alt = hb.add_bool_fact("alt", false);
    let p0 = hb.add_primitive(
        "p0",
        PrimitiveDraft::new(ActionId(0)).effect(FactEffect {
            key: f_s0.0,
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanAndExecute,
        }),
    );
    let p1 = hb.add_primitive(
        "p1",
        PrimitiveDraft::new(ActionId(1)).effect(FactEffect {
            key: f_s1.0,
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanAndExecute,
        }),
    );
    let p2 = hb.add_primitive(
        "p2",
        PrimitiveDraft::new(ActionId(2)).effect(FactEffect {
            key: f_s2.0,
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanAndExecute,
        }),
    );
    let root = hb.add_compound("root");
    // Method 0 (higher priority, requires f_alt == true), Method 1 (lower priority fallback)
    hb.add_method(
        root,
        [FactCondition::Eq {
            key: f_alt.0,
            value: FactValue::Bool(true),
        }],
        [p0, p1],
    )
    .unwrap();
    hb.add_method(root, [], [p0, p1, p2]).unwrap();
    let built_h = hb.build().unwrap();
    let dom = built_h.domain();

    // Check exact precedence: expanded == max_expansions AND slice_remaining == 0 -> ExpansionLimitReached!
    let lim_exact = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 1,
        max_plan_steps: 4,
        max_undo_entries: 16,
    };
    assert_eq!(
        lim_exact.check_expansion(1, 0),
        Err(PlanOutcome::ExpansionLimitReached)
    );

    let lim = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 32,
        max_plan_steps: 4,
        max_undo_entries: 16,
    };
    let mut htn = HtnPlanner::new_owned(dom, lim, AgentId(1)).unwrap();
    htn.begin_plan(
        root.0,
        Tick(0),
        TickDelta(10),
        krisix_htn::planner::ReplanMode::Replace,
    )
    .unwrap();
    assert_eq!(htn.step_plan(Tick(0), 16).0, PlanOutcome::Ready);
    htn.commit(Tick(1), StepCommitOutcome::None).unwrap();
    assert_eq!(htn.active_mtr(), &[1]); // Method 1 selected (f_alt == false)
    assert_eq!(htn.active_plan_remaining().len(), 3);

    // Reject Step 0 -> cursor stays at 0, f_s0 stays false!
    htn.commit(Tick(2), StepCommitOutcome::Rejected).unwrap();
    assert_eq!(htn.fact(f_s0.0), Some(FactValue::Bool(false)));
    assert_eq!(htn.active_plan_remaining().len(), 3);
    // Accept & complete Step 0 -> f_s0 flips true, cursor advances to 1!
    let k0 = FeedbackKey {
        agent: AgentId(1),
        activation: ActivationId(1),
        channel: ChannelId(0),
        execution: ExecutionId(1),
    };
    htn.commit(Tick(3), StepCommitOutcome::AcceptedInFlight(k0))
        .unwrap();
    htn.commit(Tick(4), StepCommitOutcome::StepCompleted(k0))
        .unwrap();
    assert_eq!(htn.fact(f_s0.0), Some(FactValue::Bool(true)));
    assert_eq!(htn.active_plan_remaining().len(), 2);

    // Reject Step 1 -> cursor stays at 1, f_s1 stays false!
    htn.commit(Tick(5), StepCommitOutcome::Rejected).unwrap();
    assert_eq!(htn.fact(f_s1.0), Some(FactValue::Bool(false)));
    assert_eq!(htn.active_plan_remaining().len(), 2);

    // MTR identical replan (`require_better_mtr = true`) must NOT preempt method [1] with [1]!
    htn.begin_plan(
        root.0,
        Tick(5),
        TickDelta(10),
        krisix_htn::planner::ReplanMode::StrictlyBetter,
    )
    .unwrap();
    assert_eq!(htn.step_plan(Tick(5), 16).0, PlanOutcome::NoPlan);
    // Now flip `f_alt = true` -> method [0] strictly beats [1] -> replan succeeds!
    htn.set_fact(f_alt.0, FactValue::Bool(true)).unwrap();
    htn.begin_plan(
        root.0,
        Tick(6),
        TickDelta(10),
        krisix_htn::planner::ReplanMode::StrictlyBetter,
    )
    .unwrap();
    assert_eq!(htn.step_plan(Tick(6), 16).0, PlanOutcome::Ready);
    htn.commit(Tick(7), StepCommitOutcome::None).unwrap();
    assert_eq!(htn.active_mtr(), &[0]);

    // Joint prepare-failure isolation: after cancel_plan(), StepCompleted must fail cleanly
    // with InvalidDomain without mutating canonical state!
    htn.cancel_plan();
    let digest_h_before = htn.canonical_digest();
    assert_eq!(
        htn.prepare_commit(Tick(7), StepCommitOutcome::StepCompleted(k0))
            .unwrap_err(),
        HtnError::InvalidSettlement
    );
    assert_eq!(htn.canonical_digest(), digest_h_before);
}
