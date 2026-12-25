//! Minimal single-component `KrisixAgent` Host / ECS Integration Example (`ADR-0010 L7`).
//!
//! Demonstrates clean zero-ECS-coupling host integration:
//! - Single lightweight component (`KrisixAgent { id, phase }`) stored in any ECS or world array.
//! - Offline-cooked `KRISIXBN v1` asset loaded & bound into `Kernel` + `ChunkedGridField` + `HtnPlanner`.
//! - Full `plan_tick -> run_batch -> commit_tick` + `EqsPool` + `HtnPlanner` joint commit barrier.
//! - Portable `KRISIXCP v1` save/load + `DebugSymbolTable` trace hydration.
#![forbid(unsafe_code)]

use krisix::{
    brain::{ActionDeliveryPolicy, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{IntentEvent, ResourceMask, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
    snapshot::SnapshotContract,
    tick::{Tick, TickDelta},
    wire::{EnvelopeView, KRISIXCP_MAGIC, SectionFlags, SectionKind, SectionWriter, WireLimits},
    wire_codec::{
        CORE_SCHEMA_VERSION, decode_brain_payload_owned, decode_snapshot_payload_into,
        encode_snapshot_payload, snapshot_payload_len,
    },
    world::{Candidate, CandidateBatch, TraceEvent, TraceSink, WorldView},
};
use krisix_cook::{
    BundleExtras,
    builder::{ActionDraft, BrainBuilder},
    cook_bundle, extract_debug_symbols,
    htn_builder::{HtnDomainBuilder, PrimitiveDraft},
};
use krisix_htn::{
    EffectType, PlannerLimits,
    domain::{FactEffect, FactEffectOp, TaskId},
    planner::{HtnPlanner, StepCommitOutcome},
    wire_section::{
        HTN_SCHEMA_VERSION, decode_domain_payload_owned, decode_htn_checkpoint_into,
        encode_htn_checkpoint, htn_checkpoint_len,
    },
};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, GridConfig},
    wire_section::{
        SPATIAL_SCHEMA_VERSION, decode_grid_config, encode_grid_checkpoint, grid_checkpoint_len,
        prepare_grid_wire_restore, publish_grid_wire_restore,
    },
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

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
        NormalizedScore::try_new(if base > 1.0 { 1.0 } else { base })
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

fn main() {
    let _guard = DeterministicFpGuard::enter();

    // 1. Offline cooking phase -> emit a unified `KRISIXBN v1` bundle with optional debug symbols.
    let mut b = BrainBuilder::new(1, 1);
    let cover_pool = b.add_quota_pool("cover", 1, true);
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
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, take_cover);
    let built_core = b.build().unwrap();

    let mut hb = HtnDomainBuilder::new();
    let f_moved = hb.add_int_fact("moves", 0);
    let h_root = hb.add_compound("squad_order");
    let h_step = hb.add_primitive(
        "move_to_cover",
        PrimitiveDraft::new(ActionId(0))
            .target(TargetKey::Slot(SlotId(1)))
            .effect(FactEffect {
                key: f_moved.0,
                op: FactEffectOp::AddInt(1),
                effect_type: EffectType::PlanAndExecute,
            }),
    );
    hb.add_method(h_root, [], [h_step]).unwrap();
    let built_htn = hb.build().unwrap();

    let grid_cfg = GridConfig {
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
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 32,
    };
    let bundle = cook_bundle(
        &built_core,
        BundleExtras {
            spatial_grid: Some(&grid_cfg),
            htn_domain: Some(&built_htn),
            include_symbols: true,
            _marker: core::marker::PhantomData,
        },
    )
    .unwrap();

    // 2. Runtime load phase -> decode `KRISIXBN v1` bundle with local `FieldLayoutSkew(256)`!
    let limits = WireLimits::default();
    let view = EnvelopeView::parse_with_support(&bundle.0, &limits, |k, v| {
        matches!(
            (k, v),
            (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION)
                | (SectionKind::HTN_DOMAIN, HTN_SCHEMA_VERSION)
        )
    })
    .unwrap();
    let brain = decode_brain_payload_owned(view.section(SectionKind::CORE).unwrap()).unwrap();
    let local_grid_cfg = decode_grid_config(
        view.section(SectionKind::SPATIAL_GRID).unwrap(),
        FieldLayoutSkew(256),
        32,
    )
    .unwrap();
    let htn_dom =
        decode_domain_payload_owned(view.section(SectionKind::HTN_DOMAIN).unwrap()).unwrap();
    let symbols = extract_debug_symbols(&bundle.0, &limits).unwrap().unwrap();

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

    let mut kernel = Kernel::new_owned(&brain, KernelConfig::uniform(8, 16)).unwrap();
    for a in &ecs.agents {
        kernel.spawn_agent(a.id, a.phase).unwrap();
    }
    let mut grid = ChunkedGridField::new_owned(local_grid_cfg).unwrap();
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
        UtilityValue::try_new(6.0).unwrap(),
    )
    .unwrap();
    let graph = TacticalGraphField::new_owned(
        GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::DirtyEvent,
            diffusion: 0.4,
            decay: 0.05,
        },
        &[TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))],
        &[0, 1, 2],
        &[1, 0],
        &[NormalizedScore::ONE, NormalizedScore::ONE],
    )
    .unwrap();
    let mut eqs = EqsPool::new_owned(4, 2).unwrap();
    let _qid = eqs
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            graph.revision(),
            Tick(0),
        )
        .unwrap();
    let h_lim = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 32,
        max_plan_steps: 4,
        max_undo_entries: 8,
    };
    let mut htn = HtnPlanner::new_owned(&htn_dom, h_lim, AgentId(1)).unwrap();
    htn.begin_plan(TaskId(0), Tick(0), TickDelta(5), false)
        .unwrap();

    let mut batch = BatchOutput::new_owned(32, 32, true);
    let mut trace = VecTrace(Vec::new());
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];

    // 4. Tick loop: joint step + joint atomic commit + pure-data intent consumption!
    for t in 0..4u64 {
        ecs.tick = t;
        let _ = grid.step_slice(Tick(t), 32, SimdMode::Auto).unwrap();
        let _ = eqs
            .step_queries(
                Tick(t),
                4,
                &graph,
                |_, _| Some(UtilityValue::try_new(0.8).unwrap()),
                &mut wakes,
            )
            .unwrap();
        let _ = htn.step_plan(Tick(t), 8);

        let plan = kernel
            .plan_tick(&ecs, Tick(t), 8, &mut trace, None)
            .unwrap();
        batch.clear(trace.is_enabled());
        kernel
            .run_batch(
                &plan,
                0..plan.work_count,
                &ecs,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
            )
            .unwrap();

        // Joint Stage 5 atomic barrier (`prepare all -> publish all`)!
        let pk = kernel
            .prepare_commit(&plan, core::slice::from_ref(&batch))
            .unwrap();
        let pg = grid.prepare_commit(Tick(t)).unwrap();
        let ph = htn
            .prepare_commit(Tick(t), StepCommitOutcome::None)
            .unwrap();
        let _rep = kernel.publish_commit(pk, core::slice::from_ref(&batch), &mut trace, None);
        grid.publish_commit(pg);
        htn.publish_commit(ph);

        // Apply pure-data intents back to host ECS components!
        for ev in kernel.committed_events() {
            if let IntentEvent::Enter(slot, _) = ev
                && let Some(a) = ecs.agents.iter_mut().find(|a| a.id == slot.key.agent)
            {
                a.x += 0.5;
                a.y += 0.25;
            }
        }
    }

    // 5. Save & restore portable `KRISIXCP v1` checkpoint across `FieldLayoutSkew(256) -> FieldLayoutSkew(1024)`!
    let mut ks = kernel.alloc_snapshot().unwrap();
    let mut hs = htn.alloc_snapshot();
    kernel.capture(&mut ks).unwrap();
    htn.capture(&mut hs).unwrap();
    let mut p_core = vec![0u8; snapshot_payload_len(&ks).unwrap()];
    encode_snapshot_payload(&ks, &mut p_core).unwrap();
    let mut p_grid = vec![0u8; grid_checkpoint_len(&grid).unwrap()];
    encode_grid_checkpoint(&grid, &mut p_grid).unwrap();
    let mut p_htn = vec![0u8; htn_checkpoint_len(&hs).unwrap()];
    encode_htn_checkpoint(&hs, &mut p_htn).unwrap();

    let mut env = vec![0u8; 16 + 3 * 24 + p_core.len() + p_grid.len() + p_htn.len()];
    let mut sw = SectionWriter::new(&mut env, KRISIXCP_MAGIC, 3).unwrap();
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
        SectionKind::HTN_PLANNER,
        HTN_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        &p_htn,
    )
    .unwrap();
    let cp_bytes = sw.finish().unwrap().to_vec();

    let mut k2 = Kernel::new_owned(&brain, KernelConfig::uniform(8, 16)).unwrap();
    let mut g2 = ChunkedGridField::new_owned(GridConfig {
        layout_skew: FieldLayoutSkew(1024),
        ..local_grid_cfg
    })
    .unwrap();
    let mut h2 = HtnPlanner::new_owned(&htn_dom, h_lim, AgentId(1)).unwrap();
    let mut ks2 = k2.alloc_snapshot().unwrap();
    let mut hs2 = h2.alloc_snapshot();
    let cp_view = EnvelopeView::parse_with_support(&cp_bytes, &limits, |k, v| {
        matches!(
            (k, v),
            (SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION)
                | (SectionKind::HTN_PLANNER, HTN_SCHEMA_VERSION)
        )
    })
    .unwrap();
    decode_snapshot_payload_into(cp_view.section(SectionKind::CORE).unwrap(), &mut ks2).unwrap();
    decode_htn_checkpoint_into(cp_view.section(SectionKind::HTN_PLANNER).unwrap(), &mut hs2)
        .unwrap();
    let pk2 = k2.prepare_restore(&ks2).unwrap();
    let pg2 = prepare_grid_wire_restore(&g2, cp_view.section(SectionKind::SPATIAL_GRID).unwrap())
        .unwrap();
    let ph2 = h2.prepare_restore(&hs2).unwrap();
    k2.publish_restore(&ks2, pk2);
    publish_grid_wire_restore(&mut g2, pg2);
    h2.publish_restore(&hs2, ph2);

    assert_eq!(k2.canonical_digest(), kernel.canonical_digest());
    assert_eq!(g2.canonical_digest(), grid.canonical_digest());
    assert_eq!(h2.canonical_digest(), htn.canonical_digest());

    // 6. Hydrate trace sample using optional `DebugSymbolTable`!
    let sample = trace.0.first().copied().unwrap();
    let hydrated = symbols.hydrate_trace(
        sample,
        kernel.agent_scope(sample.agent).map(|(s, _)| s),
        Some(ActionId(0)),
    );
    println!("ECS INTEGRATION EXAMPLE PASSED:");
    println!(
        "  agents={} live_leases={} cp_bytes={}",
        ecs.agents.len(),
        kernel.live_leases(),
        cp_bytes.len()
    );
    println!("  hydrated_trace: {}", hydrated.summary);
    println!(
        "  restored_core_digest={:02x?}",
        &k2.canonical_digest()[..8]
    );

    // Also smoke-verify the sandbox library scenarios (`32-agent squad` + `10k RTS`).
    let squad = krisix_sandbox::run_sandbox_scenario(32, 6, 12);
    let rts = krisix_sandbox::run_sandbox_scenario(10_000, 2, 0);
    println!(
        "  sandbox_32_squad: tick={} leases={} core_digest=0x{:016x} traces={}",
        squad.tick,
        squad.live_leases,
        squad.core_digest_prefix,
        squad.trace_lines.len()
    );
    println!(
        "  sandbox_10k_rts:  tick={} agents={} core_digest=0x{:016x}",
        rts.tick, rts.live_agents, rts.core_digest_prefix
    );
}
