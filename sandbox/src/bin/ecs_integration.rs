//! Minimal single-component `KrisixAgent` Host / ECS Integration Example (`ADR-0010 L7`).
//!
//! Demonstrates clean zero-ECS-coupling host integration:
//! - Single lightweight component (`KrisixAgent { id, phase }`) stored in any ECS or world array.
//! - Offline-cooked `KRISIXBN v2` bundle decoded in one pass via `krisix_cook::decode_bundle`.
//! - Start-of-tick spatial publication and joint Core/HTN arbitration with `resolve_step_commit_outcome`.
//! - Four-party Core, grid, EQS and HTN checkpoint restore.
//! - Host reconciliation of all three `EffectDelivery` modes (`Continuous`, `DeduplicatedEdge`
//!   with `EffectId` ledger, and `DeferredUntilSettlement`).
//! - Zero-copy portable `KRISIXCP v2` save/load via `SectionWriter::push_with` +
//!   `DebugSymbolTable` trace/intent hydration.
#![forbid(unsafe_code)]

use std::sync::Arc;

use krisix::{
    prelude::*,
    reconcile::{CallbackEpochTable, EdgeOverflowPolicy, EffectDeliveryReconciler},
    wire_codec::{
        CORE_SCHEMA_VERSION, decode_snapshot_payload_into, encode_snapshot_payload,
        snapshot_payload_len,
    },
};
use krisix_cook::prelude::*;
use krisix_htn::{
    prelude::*,
    wire_section::{
        HTN_SCHEMA_VERSION, decode_htn_checkpoint_into, encode_htn_checkpoint, htn_checkpoint_len,
    },
};
use krisix_spatial::{
    prelude::*,
    wire_section::{
        SPATIAL_SCHEMA_VERSION, decode_eqs_checkpoint_into, encode_eqs_checkpoint,
        encode_grid_checkpoint, eqs_checkpoint_len, grid_checkpoint_len, prepare_grid_wire_restore,
        publish_grid_wire_restore,
    },
};

/// Minimal single component attached to an entity in any host ECS (Bevy, hecs, custom SoA).
#[derive(Debug, Clone, Copy)]
struct KrisixAgent {
    id: AgentId,
    phase: PhaseSlot,
    x: f32,
    y: f32,
}

/// Host game world holding ECS entities and exposing a read-only `WorldView`.
struct GameEcsWorld {
    agents: Vec<KrisixAgent>,
    tick: u64,
}

impl WorldView for GameEcsWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let bonus = match target {
            TargetKey::Slot(SlotId(s)) => (s as f32) * 0.15,
            _ => 0.2,
        };
        let base = 0.4 + ((agent.0 + self.tick) % 3) as f32 * 0.05 + bonus;
        Ok(NormalizedScore::clamp_finite(base))
    }

    fn read_input_batch(
        &self,
        agent: AgentId,
        targets: &[TargetKey],
        _input: InputKey,
        out: &mut [f32],
    ) -> Result<(), KrisixError> {
        if out.len() < targets.len() {
            return Err(KrisixError::CapacityExceeded);
        }
        let agent_base = 0.4 + ((agent.0 + self.tick) % 3) as f32 * 0.05;
        for (dst, &target) in out[..targets.len()].iter_mut().zip(targets.iter()) {
            let bonus = match target {
                TargetKey::Slot(SlotId(s)) => (s as f32) * 0.15,
                _ => 0.2,
            };
            let raw = agent_base + bonus;
            *dst = if raw > 1.0 { 1.0 } else { raw };
        }
        Ok(())
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static COVERS: [Candidate; 2] = [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
        ];
        CandidateBatch(&COVERS)
    }
}

struct VecTrace(Vec<TraceEvent>);
impl TraceSink for VecTrace {
    fn is_enabled(&self) -> bool {
        true
    }
    fn record(&mut self, event: TraceEvent) {
        self.0.push(event);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = DeterministicFpGuard::enter();

    // 1. Offline cooking phase -> emit a unified `KRISIXBN v2` bundle with optional debug symbols.
    let mut b = BrainBuilder::new(3, 1);
    b.name_channel(ChannelId(0), "movement");
    b.name_channel(ChannelId(1), "radio");
    b.name_channel(ChannelId(2), "steering");
    let leader: SlotKey = b
        .add_persistent_slot("squad_leader", SlotValue::Bool(false))
        .key();
    let cover_pool = b.add_quota_pool("cover", 1, QuotaKeying::ByTargetSlot);
    let root = b.add_scope("patrol_or_cover", None, UnhandledCompletionPolicy::Stay);
    let take_cover = b.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .quota(cover_pool, TickDelta(4))
            .max_duration(TickDelta(6))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::identity(),
            ),
    );
    let radio_report = b.add_action(
        "radio_report",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .resources(ResourceMask(0b10))
            .delivery(ActionDeliveryPolicy::DeferredUntilSettlement)
            .consideration(InputSource::Agent(InputKey(1)), ResponseCurve::smoothstep()),
    );
    let steer = b.add_action(
        "steer",
        ActionDraft::new(ChannelId(2))
            .resources(ResourceMask(0b100))
            .delivery(ActionDeliveryPolicy::Continuous)
            .consideration(InputSource::Agent(InputKey(2)), ResponseCurve::identity()),
    );
    b.scope_action(root, take_cover);
    b.scope_action(root, radio_report);
    b.scope_action(root, steer);
    b.add_input_name(InputKey(0), "cover_score");
    b.add_input_name(InputKey(1), "radio_urgency");
    b.add_input_name(InputKey(2), "steering_drive");
    b.optimize_scope_action_order();
    let built_core = b.build()?;

    let mut hb = HtnDomainBuilder::new();
    let f_moved = hb.add_int_fact("moves", 0);
    let h_root = hb.add_compound("squad_order");
    let h_step = hb.add_primitive(
        "move_to_cover",
        PrimitiveDraft::new(take_cover.0)
            .target(TargetKey::Slot(SlotId(1)))
            .effect(FactEffect {
                key: f_moved.0,
                op: FactEffectOp::AddInt(1),
                effect_type: EffectType::PlanAndExecute,
            }),
    );
    hb.add_method(h_root, [], [h_step])?;
    let built_htn = hb.build()?;

    let mut grid_cfg = GridConfig {
        chunk_size: 4,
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
        tile_pool_pages: 1,
    };
    grid_cfg.tile_pool_pages = grid_cfg.min_tile_pool_pages()? + 16;

    let bundle = cook_bundle(
        &built_core,
        BundleExtras::new()
            .with_spatial_grid(&grid_cfg)
            .with_htn_domain(&built_htn)
            .with_symbols(true),
    )?;

    // 2. Runtime load phase -> single-pass `decode_bundle` with local `FieldLayoutSkew(256)`!
    let limits = WireLimits::default();
    let decoded = decode_bundle(
        &bundle.0,
        &limits,
        DecodeOptions::new().with_spatial(FieldLayoutSkew(256), 32),
    )?;
    let brain = Arc::new(decoded.brain);
    let local_grid_cfg = decoded.spatial_grid.expect("grid config present");
    let htn_dom = Arc::new(decoded.htn_domain.expect("htn domain present"));
    let symbols = decoded.symbols.expect("debug symbols present");

    // 3. Construct host ECS world with single-component `KrisixAgent`s.
    let mut ecs = GameEcsWorld {
        agents: vec![
            KrisixAgent {
                id: AgentId(1),
                phase: PhaseSlot(0),
                x: 1.0,
                y: 2.0,
            },
            KrisixAgent {
                id: AgentId(2),
                phase: PhaseSlot(1),
                x: 3.0,
                y: 4.0,
            },
            KrisixAgent {
                id: AgentId(3),
                phase: PhaseSlot(2),
                x: 5.0,
                y: 1.0,
            },
        ],
        tick: 0,
    };

    let mut kernel: Kernel<'static, 'static> =
        Kernel::new_shared(Arc::clone(&brain), KernelConfig::for_brain(&brain, 8, 16))?;
    for a in &ecs.agents {
        kernel.spawn_agent(a.id, a.phase)?;
    }
    kernel.set_agent_slots(
        AgentId(1),
        &[SlotUpdate {
            key: leader,
            value: SlotValue::Bool(true),
        }],
    )?;
    // Dynamic AI LOD example: keep far-away Agent(3) at cadence 2 without despawning it.
    kernel.set_agent_cadence(AgentId(3), 2)?;
    assert_eq!(kernel.agent_cadence_period(AgentId(3)), Some(2));
    kernel.set_agent_cadence(AgentId(3), 1)?;
    let mut grid = ChunkedGridField::new_owned(local_grid_cfg)?;
    grid.splat_stamp(
        0,
        CellKey {
            chunk_x: 0,
            chunk_y: 0,
            floor: 0,
            local_x: 1,
            local_y: 1,
        },
        2,
        UtilityValue::try_new(6.0)?,
    )?;
    let graph = TacticalGraphField::new_owned(
        GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::DirtyEvent,
            diffusion: 0.4,
            decay: 0.05,
            layer_params: Default::default(),
        },
        &[TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))],
        &[0, 1, 2],
        &[1, 0],
        &[NormalizedScore::ONE, NormalizedScore::ONE],
    )?;
    let mut eqs = EqsPool::new_owned(4, 2)?;
    let qid = eqs.submit(
        EqsRequest {
            query_tag: 1,
            generator: EqsGenerator::GraphHops {
                root_node: 0,
                max_hops: 1,
            },
            agent: AgentId(1),
            top_k: 2,
            restart_policy: EqsRestartPolicy::FailOnChange,
            timeout: TickDelta(5),
        },
        graph.source_stamp(),
        Tick(0),
    )?;
    let h_lim = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 32,
        max_plan_steps: 4,
        max_undo_entries: 8,
    };
    let mut htn: HtnPlanner<'static, 'static> =
        HtnPlanner::new_shared(Arc::clone(&htn_dom), h_lim, AgentId(1))?;
    htn.begin_plan(TaskId(0), Tick(0), TickDelta(5), ReplanMode::Replace)?;

    let mut batch = kernel.alloc_batch_output(true);
    let mut trace = VecTrace(Vec::new());
    let mut stages = [StageDigestEntry {
        step_index: 0,
        stage_id: StageId::FreezeValidate,
        digest: [0; 32],
    }; StageDigestBuffer::STAGES_PER_TICK];
    let mut callbacks = CallbackEpochTable::new_owned(1);
    let mut step_callback = None;
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];

    // Host EffectDelivery ledgers (Continuous / DeduplicatedEdge / DeferredUntilSettlement).
    let mut effects = EffectDeliveryReconciler::new_owned(16, 16, EdgeOverflowPolicy::SuppressNew);
    let mut fired_edges = 0usize;
    let mut continuous_updates = 0usize;
    let mut continuous_enters = 0usize;
    let mut settled_effects = 0usize;

    let query_score = UtilityValue::try_new(0.8)?;

    // 4. Plan and commit jointly before applying any host effects.
    for t in 0..4u64 {
        ecs.tick = t;
        if t > 0 {
            let pg = grid.prepare_commit(Tick(t))?;
            grid.publish_commit(pg);
        }
        let (_scored, wake_count) = eqs.step_queries(
            Tick(t),
            4,
            &graph,
            |ctx: EqsScoreContext, _| {
                assert_eq!((ctx.query, ctx.agent, ctx.query_tag), (qid, AgentId(1), 1));
                Some(query_score)
            },
            &mut wakes,
        )?;
        for &w in &wakes[..wake_count] {
            kernel.push_extension_mandatory(w)?;
        }
        let (_htn_outcome, htn_wake) = htn.step_plan(Tick(t), 8);
        if let Some(w) = htn_wake {
            kernel.push_extension_mandatory(w)?;
        }

        // Submit active HTN step proposal (if published and not yet in flight).
        let mut proposed_step = None;
        if let Some(step) = htn.current_step()
            && !htn.is_active_step_in_flight()
            && let Some(action_def) = brain.action(step.action)
            && let Some(prop) = htn.propose_current_step(action_def, UtilityValue::ONE, false)?
        {
            kernel.push_external_proposal(prop)?;
            proposed_step = Some(step);
        }

        // Only a registration for a live execution on this branch can submit feedback.
        if t == 3 {
            let registration = step_callback.take().ok_or("missing HTN callback")?;
            assert!(callbacks.admit_into(registration, TaskStatus::Success, &mut kernel)?);
        }

        let mut digests = StageDigestBuffer::new(&mut stages);
        let plan = kernel.plan_tick(&ecs, Tick(t), 8, true)?;
        batch.clear(trace.is_enabled());
        kernel.run_batch(
            &plan,
            plan.worker_range(0, 1),
            &ecs,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )?;

        // Resolve the proposed action and target against the prepared Core verdict.
        let pk = kernel.prepare_commit(&plan, core::slice::from_ref(&batch))?;
        let htn_outcome =
            krisix_htn::resolve_step_commit_outcome(&kernel, &pk, &htn, proposed_step)?;
        let ph = htn.prepare_commit(Tick(t), htn_outcome)?;

        kernel.publish_commit(pk, &mut trace, Some(&mut digests));
        htn.publish_commit(ph);
        assert_eq!(digests.as_slice().len(), StageDigestBuffer::STAGES_PER_TICK);
        assert_eq!(
            digests.as_slice().last().unwrap().digest,
            kernel.intent_digest()
        );
        if let StepCommitOutcome::AcceptedInFlight(key) = htn_outcome {
            step_callback = Some(callbacks.register(Tick(t), key)?.registration);
        }

        // Reconcile the current state even when no new Enter edge was emitted.
        for slot in kernel.committed_continuous_slots() {
            let agent = ecs
                .agents
                .iter_mut()
                .find(|a| a.id == slot.key.agent)
                .ok_or("unknown agent")?;
            agent.x += 0.25;
            continuous_updates += 1;
        }
        let events = kernel.committed_events();
        continuous_enters += events
            .iter()
            .filter(|ev| matches!(ev, IntentEvent::Enter(_, EffectDelivery::Continuous)))
            .count();
        let report = effects.ingest_tick(Tick(t), events, |slot, _| {
            let agent = ecs
                .agents
                .iter_mut()
                .find(|a| a.id == slot.key.agent)
                .expect("spawned agent");
            agent.x += 0.5;
            agent.y += 0.25;
        });
        assert_eq!(
            (report.suppressed_edges, report.overflowed_deferred),
            (0, 0)
        );
        fired_edges += report.fired_edges;
        // Settle once the two-tick rollback horizon has passed.
        if let Some(settled_tick) = t.checked_sub(2) {
            settled_effects += effects.advance_settlement(Tick(settled_tick), |_, slot| {
                assert_eq!(slot.action, radio_report.0);
            })?;
        }
        assert_eq!(continuous_updates, (t as usize + 1) * ecs.agents.len());
        assert_eq!(settled_effects, if t < 2 { 0 } else { 3 });
        grid.step_slice(Tick(t), u32::MAX, SimdMode::Auto)?;
    }
    assert!(callbacks.is_empty());
    assert_eq!(continuous_enters, 3);
    assert_eq!(continuous_updates, 12);
    assert_eq!(
        htn.committed_facts()[usize::from(f_moved.0.0)],
        FactValue::Integer(1)
    );
    assert_eq!(settled_effects, 3);
    assert_eq!(effects.deferred_len(), 0);
    assert!(fired_edges > 0);

    // 5. Zero-copy portable `KRISIXCP v2` save via `SectionWriter::push_with` + cross-skew restore!
    let mut ks = kernel.alloc_snapshot();
    let mut es = eqs.alloc_snapshot();
    let mut hs = htn.alloc_snapshot();
    kernel.capture_with_digest(&mut ks)?;
    eqs.capture(&mut es)?;
    htn.capture(&mut hs)?;

    let core_len = snapshot_payload_len(&ks)?;
    let grid_len = grid_checkpoint_len(&grid)?;
    let eqs_len = eqs_checkpoint_len(&es)?;
    let htn_len = htn_checkpoint_len(&hs)?;
    let total_env_len = SectionWriter::envelope_len(4, core_len + grid_len + eqs_len + htn_len)?;
    let mut env = vec![0u8; total_env_len];
    let mut sw = SectionWriter::new(&mut env, KRISIXCP_MAGIC, 4)?;
    sw.push_with(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |out| encode_snapshot_payload(&ks, out),
    )?;
    sw.push_with(
        SectionKind::SPATIAL_GRID,
        SPATIAL_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |out| encode_grid_checkpoint(&grid, out),
    )?;
    sw.push_with(
        SectionKind::SPATIAL_EQS,
        SPATIAL_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |out| encode_eqs_checkpoint(&es, out),
    )?;
    sw.push_with(
        SectionKind::HTN_PLANNER,
        HTN_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |out| encode_htn_checkpoint(&hs, out),
    )?;
    let cp_bytes = sw.finish()?;

    let mut k2 = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 8, 16))?;
    let mut g2 = ChunkedGridField::new_owned(GridConfig {
        layout_skew: FieldLayoutSkew(1024),
        ..local_grid_cfg
    })?;
    let mut e2 = EqsPool::new_owned(4, 2)?;
    let mut es2 = e2.alloc_snapshot();
    let mut h2 = HtnPlanner::new_owned(&htn_dom, h_lim, AgentId(1))?;
    let mut ks2 = k2.alloc_snapshot();
    let mut hs2 = h2.alloc_snapshot();
    let cp_view = EnvelopeView::parse_with_support(cp_bytes, &limits, |k, v| {
        matches!(
            (k, v),
            (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION)
                | (SectionKind::SPATIAL_EQS, SPATIAL_SCHEMA_VERSION)
                | (SectionKind::HTN_PLANNER, HTN_SCHEMA_VERSION)
        )
    })?;
    assert_eq!(cp_view.header().magic, KRISIXCP_MAGIC);
    decode_eqs_checkpoint_into(
        cp_view
            .section(SectionKind::SPATIAL_EQS)
            .ok_or("missing EQS")?,
        &mut es2,
    )?;
    decode_snapshot_payload_into(
        cp_view.section(SectionKind::CORE).ok_or("missing CORE")?,
        &mut ks2,
    )?;
    decode_htn_checkpoint_into(
        cp_view
            .section(SectionKind::HTN_PLANNER)
            .ok_or("missing HTN_PLANNER")?,
        &mut hs2,
    )?;
    let pk2 = k2.prepare_restore(&ks2)?;
    let pg2 = prepare_grid_wire_restore(
        &g2,
        cp_view
            .section(SectionKind::SPATIAL_GRID)
            .ok_or("missing SPATIAL_GRID")?,
    )?;
    let pe2 = e2.prepare_restore(&es2)?;
    let ph2 = h2.prepare_restore(&hs2)?;
    k2.publish_restore(pk2);
    publish_grid_wire_restore(&mut g2, pg2);
    e2.publish_restore(pe2);
    h2.publish_restore(ph2);

    assert_eq!(
        k2.read_slot(AgentId(1), leader),
        Some(SlotValue::Bool(true))
    );
    assert_eq!(ks2.canonical_digest(), Some(kernel.canonical_digest()));
    assert_eq!(ks2.intent_digest(), Some(k2.intent_digest()));
    assert_eq!(k2.canonical_digest(), kernel.canonical_digest());
    assert_eq!(g2.canonical_digest(), grid.canonical_digest());
    assert_eq!(e2.canonical_digest(), eqs.canonical_digest());
    let results = eqs
        .ready_results_for_stamp(qid, graph.source_stamp())
        .ok_or("query not ready")?;
    assert_eq!(results.len(), 2);
    assert_eq!(
        e2.ready_results_for_stamp(qid, graph.source_stamp()),
        Some(results)
    );
    assert_eq!(h2.canonical_digest(), htn.canonical_digest());

    let sample = *trace
        .0
        .iter()
        .find(|ev| matches!(ev.detail, TraceDetail::QuotaGranted { .. }))
        .ok_or("missing quota trace")?;
    let hydrated = symbols.hydrate_trace(sample);
    assert_eq!(hydrated.action_name.as_deref(), Some("take_cover"));
    assert_eq!(hydrated.pool_name.as_deref(), Some("cover"));
    println!("ECS INTEGRATION EXAMPLE PASSED:");
    println!(
        "  agents={} live_leases={} continuous_updates={} dedup_effects={} settled_effects={} cp_bytes={}",
        ecs.agents.len(),
        kernel.live_leases(),
        continuous_updates,
        fired_edges,
        settled_effects,
        cp_bytes.len()
    );
    println!("  hydrated_trace: {}", hydrated.summary);
    println!(
        "  restored_core_digest={:02x?}",
        &k2.canonical_digest()[..8]
    );

    // Also smoke-verify the sandbox library scenarios (`12-unit causal squad` + `10k RTS`).
    let squad = krisix_sandbox::run_sandbox_scenario(krisix_sandbox::SQUAD_AGENT_COUNT, 12, 16);
    let rts = krisix_sandbox::run_sandbox_scenario(10_000, 2, 0);
    println!(
        "  sandbox_12_squad: tick={} leases={} core_digest=0x{:016x} grid_digest=0x{:016x} traces={}",
        squad.tick,
        squad.live_leases,
        squad.core_digest_prefix,
        squad.grid_digest_prefix,
        squad.trace_lines.len()
    );
    println!(
        "  sandbox_10k_rts:  tick={} agents={} core_digest=0x{:016x}",
        rts.tick, rts.live_agents, rts.core_digest_prefix
    );
    Ok(())
}
