//! Compile-time `Send + Sync + 'static` lock-in and host ergonomics contracts across all 5 crates.
#![forbid(unsafe_code)]

use core::hash::{Hash, Hasher};
use core::num::NonZeroU16;
use std::sync::Arc;

use krisix::{
    error::KrisixError,
    prelude::*,
    wire::WireLimits,
    wire_codec::{
        apply_core_delta_envelope_into, apply_core_delta_into, decode_brain_payload_owned,
        decode_snapshot_payload_into, encode_brain_payload_owned, encode_core_delta_envelope_owned,
        encode_core_delta_owned, encode_snapshot_payload_owned,
    },
};
use krisix_cook::{prelude::*, validate::CookDiagnostics};
use krisix_crowd::prelude::*;
use krisix_htn::{
    prelude::*,
    wire_section::{
        decode_domain_payload_owned, decode_htn_checkpoint_into, decode_htn_planner_set_count,
        decode_htn_planner_set_into, encode_domain_payload_owned, encode_htn_checkpoint_owned,
        encode_htn_planner_set_owned,
    },
};
use krisix_spatial::{
    prelude::*,
    wire_section::{
        decode_eqs_checkpoint_into, decode_graph_checkpoint_into, decode_grid_config,
        encode_eqs_checkpoint_owned, encode_flow_checkpoint_owned, encode_graph_checkpoint_owned,
        encode_grid_checkpoint_owned, encode_grid_config_owned, encode_grid_delta_owned,
        restore_flow_wire, restore_grid_delta, restore_grid_wire,
    },
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

fn assert_send_sync_static<T: Send + Sync + 'static>() {}

#[test]
fn all_owned_runtime_and_cook_types_are_send_sync_static() {
    // krisix core
    assert_send_sync_static::<CompiledBrain<'static>>();
    assert_send_sync_static::<Kernel<'static, 'static>>();
    assert_send_sync_static::<KrisixSnapshot<'static>>();
    assert_send_sync_static::<BatchOutput<'static>>();

    // krisix-spatial
    assert_send_sync_static::<GridConfig>();
    assert_send_sync_static::<ChunkedGridField<'static>>();
    assert_send_sync_static::<GridSnapshot<'static>>();
    assert_send_sync_static::<FlowConfig>();
    assert_send_sync_static::<FlowField<'static>>();
    assert_send_sync_static::<FlowFieldSnapshot<'static>>();
    assert_send_sync_static::<GraphConfig>();
    assert_send_sync_static::<TacticalGraphField<'static>>();
    assert_send_sync_static::<GraphSnapshot<'static>>();
    assert_send_sync_static::<EqsPool<'static>>();
    assert_send_sync_static::<EqsSnapshot<'static>>();

    // krisix-htn
    assert_send_sync_static::<CompiledDomain<'static>>();
    assert_send_sync_static::<HtnPlanner<'static, 'static>>();
    assert_send_sync_static::<HtnSnapshot<'static>>();

    // krisix-crowd
    assert_send_sync_static::<CompiledCrowdConfig<'static>>();
    assert_send_sync_static::<CrowdConfigRef<'static>>();
    assert_send_sync_static::<CrowdWorld<'static>>();
    assert_send_sync_static::<CrowdSnapshot<'static>>();
    assert_send_sync_static::<CrowdBatchOutput<'static>>();

    // krisix-cook
    assert_send_sync_static::<BuiltBrain>();
    assert_send_sync_static::<BuiltHtnDomain>();
    assert_send_sync_static::<BuiltCrowdConfig>();
    assert_send_sync_static::<CookedBundle>();
    assert_send_sync_static::<DecodedBundle>();
    assert_send_sync_static::<DebugSymbolTable>();
    assert_send_sync_static::<ExtractedSymbols>();
    assert_send_sync_static::<CookDiagnostics>();
}

fn build_demo_assets() -> (BuiltBrain, GridConfig, BuiltHtnDomain, BuiltCrowdConfig) {
    let mut brain_b = BrainBuilder::new(2, 1);
    let root = brain_b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let advance = brain_b.add_action(
        "advance",
        ActionDraft::new(ChannelId(0))
            .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
    );
    let hold = brain_b.add_action(
        "hold",
        ActionDraft::new(ChannelId(0)).consideration(
            InputSource::Agent(InputKey(1)),
            ResponseCurve::linear(
                NormalizedScore::try_new(0.2).unwrap(),
                NormalizedScore::try_new(0.9).unwrap(),
            ),
        ),
    );
    brain_b.scope_action(root, advance);
    brain_b.scope_action(root, hold);
    let built_brain = brain_b.build().unwrap();

    let mut grid_cfg = GridConfig {
        chunks_x: 1,
        chunks_y: 1,
        chunk_size: 4,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::DirtyEvent,
        diffusion: 0.25,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 1,
        max_portals: 2,
    };
    grid_cfg.tile_pool_pages = grid_cfg.min_tile_pool_pages().unwrap() + 4;

    let mut htn_b = HtnDomainBuilder::new();
    let ready = htn_b.add_bool_fact("ready", false);
    htn_b.add_primitive(
        "advance_step",
        PrimitiveDraft::new(advance.0).effect(FactEffect {
            key: ready.0,
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanAndExecute,
        }),
    );
    let built_htn = htn_b.build().unwrap();

    let mut crowd_b = CrowdConfigBuilder::new();
    let charge = crowd_b.add_action(
        "charge",
        CrowdActionDraft::new()
            .priority(2)
            .consideration(InputKey(0), ResponseCurve::identity()),
    );
    let archer = crowd_b.add_archetype("archer");
    crowd_b.archetype_action(archer, charge);
    let built_crowd = crowd_b.build().unwrap();

    (built_brain, grid_cfg, built_htn, built_crowd)
}

#[test]
fn compiled_assets_and_decoded_bundle_support_clone_and_ownership_transfer() {
    let _fp = DeterministicFpGuard::enter();
    let (built_brain, grid_cfg, built_htn, built_crowd) = build_demo_assets();

    let cooked = cook_bundle(
        &built_brain,
        BundleExtras::new()
            .with_spatial_grid(&grid_cfg)
            .with_htn_domain(&built_htn)
            .with_crowd_config(&built_crowd)
            .with_symbols(true),
    )
    .unwrap();

    // CookedBundle standard conversions & Clone.
    let cooked_clone = cooked.clone();
    assert_eq!(cooked.as_bytes(), cooked.as_ref());
    assert_eq!(cooked.as_bytes(), cooked_clone.as_bytes());
    let raw_bytes: Vec<u8> = cooked_clone.into_bytes();
    assert_eq!(raw_bytes.as_slice(), cooked.as_bytes());
    let via_from: Vec<u8> = Vec::from(cooked.clone());
    assert_eq!(via_from, raw_bytes);

    let decoded = decode_bundle(
        cooked.as_ref(),
        &WireLimits::default(),
        DecodeOptions::new().with_spatial(FieldLayoutSkew(0), grid_cfg.tile_pool_pages),
    )
    .unwrap();
    let decoded_clone = decoded.clone();
    assert_eq!(decoded.brain.hash(), decoded_clone.brain.hash());
    assert_eq!(decoded.spatial_grid, decoded_clone.spatial_grid);
    assert_eq!(
        decoded.htn_domain.as_ref().unwrap().hash(),
        decoded_clone.htn_domain.as_ref().unwrap().hash()
    );
    assert_eq!(
        decoded.crowd_config.as_ref().unwrap().config_hash(),
        decoded_clone.crowd_config.as_ref().unwrap().config_hash()
    );
    assert_eq!(decoded.symbols, decoded_clone.symbols);

    // BuiltHtnDomain Clone + into_domain + into_parts -> Arc::new -> HtnPlanner::new_shared.
    let htn_clone = built_htn.clone();
    let expected_htn_hash = htn_clone.domain().hash();
    let (dom_from_parts, fact_names, task_names) = htn_clone.into_parts();
    assert_eq!(dom_from_parts.hash(), expected_htn_hash);
    assert!(fact_names.values().any(|n| n == "ready"));
    assert!(task_names.values().any(|n| n == "advance_step"));

    let shared_domain = Arc::new(built_htn.into_domain());
    let domain_clone = (*shared_domain).clone();
    assert_eq!(domain_clone.hash(), expected_htn_hash);
    let limits = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 16,
        max_plan_steps: 4,
        max_undo_entries: 16,
    };
    let planner = HtnPlanner::new_shared(Arc::clone(&shared_domain), limits, AgentId(1)).unwrap();
    assert_eq!(planner.agent(), AgentId(1));

    // BuiltCrowdConfig Clone + into_config + into_parts -> Arc::new -> CrowdWorld::new_shared.
    let crowd_clone = built_crowd.clone();
    let expected_crowd_hash = crowd_clone.config_hash();
    let (cfg_from_parts, arch_names, act_names) = crowd_clone.into_parts();
    assert_eq!(cfg_from_parts.config_hash(), expected_crowd_hash);
    assert!(arch_names.values().any(|n| n == "archer"));
    assert!(act_names.values().any(|n| n == "charge"));

    let shared_crowd = Arc::new(built_crowd.into_config());
    let crowd_cfg_clone = (*shared_crowd).clone();
    assert_eq!(crowd_cfg_clone.config_hash(), expected_crowd_hash);
    let crowd_world =
        CrowdWorld::new_shared(Arc::clone(&shared_crowd), CrowdWorldConfig::new(64, 4, 4)).unwrap();
    assert_eq!(crowd_world.live_count(), 0);
}

#[test]
fn crowd_world_view_from_krisix_error_and_group_orders_and_restore() {
    let _fp = DeterministicFpGuard::enter();
    let (_, _, _, built_crowd) = build_demo_assets();
    let shared = Arc::new(built_crowd.into_config());

    struct ErgonomicCrowdView(f32);
    impl CrowdWorldView for ErgonomicCrowdView {
        fn read_unit_input(
            &self,
            _unit: CrowdUnitId,
            _group: CrowdGroup,
            _input: InputKey,
        ) -> Result<NormalizedScore, CrowdError> {
            // Exercises `From<KrisixError> for CrowdError` via `?`.
            Ok(NormalizedScore::try_new(self.0)?)
        }
    }

    let mut world =
        CrowdWorld::new_shared(Arc::clone(&shared), CrowdWorldConfig::new(64, 4, 4)).unwrap();
    world
        .spawn_unit(
            CrowdUnitId(10),
            CrowdGroup::Regiment(AgentId(7)),
            CrowdArchetypeId(0),
        )
        .unwrap();
    let order = CrowdGroupOrder {
        action: CrowdActionId(0),
        priority: 3,
        utility: UtilityValue::try_new(0.8).unwrap(),
    };
    world.set_group_order(AgentId(7), order).unwrap();
    assert_eq!(world.group_orders(), &[(AgentId(7), order)]);

    let mut snap = world.alloc_snapshot().unwrap();
    world.capture_with_digest(&mut snap).unwrap();
    let before_digest = world.canonical_digest();
    let state_wire = encode_crowd_state_owned(&world).unwrap();
    let cfg_wire = encode_crowd_config_owned(&shared).unwrap();
    let decoded_cfg = decode_crowd_config_owned(&cfg_wire).unwrap();
    assert_eq!(decoded_cfg.config_hash(), shared.config_hash());

    let mut out = world.alloc_batch_output(world.page_count());

    // Invalid raw score propagates KrisixError::InvalidInput -> CrowdError::InvalidInput via `?`.
    let bad = world.tick_all(&ErgonomicCrowdView(1.5), Tick(0), SimdMode::Auto, &mut out);
    assert_eq!(bad.unwrap_err(), CrowdError::InvalidInput);

    // Valid tick changes state, then both local `restore` and wire `restore_crowd_wire` match.
    world
        .tick_all(&ErgonomicCrowdView(0.75), Tick(0), SimdMode::Auto, &mut out)
        .unwrap();
    assert_eq!(
        world.unit_state(CrowdUnitId(10)).unwrap().active_action,
        Some(CrowdActionId(0))
    );
    assert_ne!(world.canonical_digest(), before_digest);

    world.restore(&snap).unwrap();
    assert_eq!(world.canonical_digest(), before_digest);
    assert_eq!(
        world.unit_state(CrowdUnitId(10)).unwrap().active_action,
        None
    );

    world
        .tick_all(&ErgonomicCrowdView(0.75), Tick(1), SimdMode::Auto, &mut out)
        .unwrap();
    assert_ne!(world.canonical_digest(), before_digest);

    restore_crowd_wire(&mut world, &state_wire).unwrap();
    assert_eq!(world.canonical_digest(), before_digest);
    assert_eq!(world.group_orders(), &[(AgentId(7), order)]);

    world.recycle(&mut snap);
}

#[test]
fn flow_field_single_runtime_commit_restore_accessors_and_wire_roundtrip() {
    let _fp = DeterministicFpGuard::enter();
    let mut cfg = FlowConfig {
        chunk_size: 4,
        chunks_x: 1,
        chunks_y: 1,
        floors: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        max_goals: 4,
        max_portals: 4,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 1,
    };
    cfg.tile_pool_pages = cfg.min_tile_pool_pages().unwrap() + 4;
    let mut flow = FlowField::new_owned(cfg).unwrap();

    let wall = CellKey {
        chunk_x: 0,
        chunk_y: 0,
        floor: 0,
        local_x: 1,
        local_y: 1,
    };
    let goal = CellKey {
        chunk_x: 0,
        chunk_y: 0,
        floor: 1,
        local_x: 3,
        local_y: 3,
    };
    let portal = FlowPortal {
        from: CellKey {
            chunk_x: 0,
            chunk_y: 0,
            floor: 0,
            local_x: 0,
            local_y: 0,
        },
        to: CellKey {
            chunk_x: 0,
            chunk_y: 0,
            floor: 1,
            local_x: 0,
            local_y: 0,
        },
        cost: NonZeroU16::new(2).unwrap(),
    };
    flow.set_traversal_cost(wall, 0).unwrap();
    flow.set_goal(goal).unwrap();
    flow.add_portal(portal).unwrap();

    assert!(!flow.is_open(wall));
    assert!(flow.is_open(goal));
    assert_eq!(flow.goals().collect::<Vec<_>>(), vec![goal]);
    assert_eq!(flow.portals().collect::<Vec<_>>(), vec![portal]);

    let mut snap = flow.alloc_snapshot().unwrap();
    flow.capture_with_digest(&mut snap).unwrap();
    let digest_before = flow.canonical_digest();
    let wire_before = encode_flow_checkpoint_owned(&flow).unwrap();

    flow.step_slice(Tick(0), 256).unwrap();
    assert!(flow.commit(Tick(1)).unwrap());
    let digest_after = flow.canonical_digest();
    assert_ne!(digest_after, digest_before);

    // Local single-runtime restore.
    flow.restore(&snap).unwrap();
    assert_eq!(flow.canonical_digest(), digest_before);

    // Advance again, then single-runtime wire restore.
    flow.step_slice(Tick(0), 256).unwrap();
    assert!(flow.commit(Tick(1)).unwrap());
    assert_eq!(flow.canonical_digest(), digest_after);

    restore_flow_wire(&mut flow, &wire_before).unwrap();
    assert_eq!(flow.canonical_digest(), digest_before);

    flow.recycle(&mut snap);
}

#[test]
fn owned_wire_helpers_and_single_runtime_restores_across_all_crates() {
    let _fp = DeterministicFpGuard::enter();
    let (built_brain, grid_cfg, built_htn, _) = build_demo_assets();

    // 1. Core owned wire helpers (brain payload, snapshot payload, core delta & delta envelope).
    let brain_payload = encode_brain_payload_owned(&built_brain.brain).unwrap();
    let decoded_brain = decode_brain_payload_owned(&brain_payload).unwrap();
    assert_eq!(decoded_brain.hash(), built_brain.brain.hash());
    let cloned_brain = decoded_brain.clone();
    assert_eq!(cloned_brain.hash(), built_brain.brain.hash());

    struct FixedCoreWorld(f32);
    impl WorldView for FixedCoreWorld {
        fn read_input(
            &self,
            _agent: AgentId,
            _target: TargetKey,
            _input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            NormalizedScore::try_new(self.0)
        }
        fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
            CandidateBatch(&[])
        }
    }

    let shared_brain = Arc::new(built_brain.brain);
    let mut kernel = Kernel::new_shared(
        Arc::clone(&shared_brain),
        KernelConfig::for_brain(&shared_brain, 4, 2),
    )
    .unwrap();
    kernel.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();

    let mut snap0 = kernel.alloc_snapshot().unwrap();
    kernel.capture(&mut snap0).unwrap();
    let snap0_payload = encode_snapshot_payload_owned(&snap0).unwrap();
    let mut snap0_decoded = kernel.alloc_snapshot().unwrap();
    decode_snapshot_payload_into(&snap0_payload, &mut snap0_decoded).unwrap();
    assert_eq!(snap0_decoded.canonical_digest(), snap0.canonical_digest());

    let mut batch = kernel.alloc_batch_output(false);
    let mut trace = NoopTrace;
    kernel
        .tick_all(
            &FixedCoreWorld(0.8),
            Tick(0),
            4,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();
    let mut snap1 = kernel.alloc_snapshot().unwrap();
    kernel.capture(&mut snap1).unwrap();

    let delta_payload = encode_core_delta_owned(&snap0, &snap1).unwrap();
    let mut applied_raw = kernel.alloc_snapshot().unwrap();
    apply_core_delta_into(&snap0, &delta_payload, &mut applied_raw).unwrap();
    assert_eq!(applied_raw.canonical_digest(), snap1.canonical_digest());

    let delta_env = encode_core_delta_envelope_owned(&snap0, &snap1).unwrap();
    let mut applied_env = kernel.alloc_snapshot().unwrap();
    apply_core_delta_envelope_into(&snap0, &delta_env, &WireLimits::default(), &mut applied_env)
        .unwrap();
    assert_eq!(applied_env.canonical_digest(), snap1.canonical_digest());

    // 2. Spatial owned wire helpers (grid config, grid checkpoint/delta + restore_grid_*, graph, eqs).
    let cfg_bytes = encode_grid_config_owned(&grid_cfg).unwrap();
    let decoded_cfg =
        decode_grid_config(&cfg_bytes, grid_cfg.layout_skew, grid_cfg.tile_pool_pages).unwrap();
    assert_eq!(decoded_cfg, grid_cfg);

    let mut grid = ChunkedGridField::new_owned(grid_cfg).unwrap();
    let c0 = CellKey {
        chunk_x: 0,
        chunk_y: 0,
        floor: 0,
        local_x: 1,
        local_y: 1,
    };
    grid.set_cell(0, c0, UtilityValue::ONE).unwrap();
    grid.mark_dirty();
    let mut g_snap0 = grid.alloc_snapshot().unwrap();
    grid.capture_with_digest(&mut g_snap0).unwrap();
    let grid_cp0 = encode_grid_checkpoint_owned(&grid).unwrap();
    let digest_g0 = grid.canonical_digest();

    grid.step_slice(Tick(0), 64, SimdMode::Auto).unwrap();
    grid.commit(Tick(1)).unwrap();
    let digest_g1 = grid.canonical_digest();
    assert_ne!(digest_g1, digest_g0);
    let grid_delta01 = encode_grid_delta_owned(&g_snap0, &grid).unwrap();

    restore_grid_wire(&mut grid, &grid_cp0).unwrap();
    assert_eq!(grid.canonical_digest(), digest_g0);

    restore_grid_delta(&mut grid, &grid_delta01).unwrap();
    assert_eq!(grid.canonical_digest(), digest_g1);
    grid.recycle(&mut g_snap0);

    let nodes = [TargetKey::Entity(1), TargetKey::Entity(2)];
    let graph_cfg = GraphConfig {
        layers: 1,
        update_policy: UpdatePolicy::DirtyEvent,
        diffusion: 0.2,
        decay: 0.05,
    };
    let graph = TacticalGraphField::new_owned(
        graph_cfg,
        &nodes,
        &[0, 1, 2],
        &[1, 0],
        &[NormalizedScore::ONE, NormalizedScore::ONE],
    )
    .unwrap();
    let mut graph_snap = graph.alloc_snapshot();
    graph.capture(&mut graph_snap).unwrap();
    let graph_bytes = encode_graph_checkpoint_owned(&graph_snap).unwrap();
    let mut graph_snap_dec = graph.alloc_snapshot();
    decode_graph_checkpoint_into(&graph_bytes, &mut graph_snap_dec).unwrap();
    assert_eq!(graph_snap_dec.canonical_digest(), graph.canonical_digest());

    let eqs = EqsPool::new_owned(4, 2).unwrap();
    let mut eqs_snap = eqs.alloc_snapshot();
    eqs.capture(&mut eqs_snap).unwrap();
    let eqs_bytes = encode_eqs_checkpoint_owned(&eqs_snap).unwrap();
    let mut eqs_snap_dec = eqs.alloc_snapshot();
    decode_eqs_checkpoint_into(&eqs_bytes, &mut eqs_snap_dec).unwrap();
    assert_eq!(eqs_snap_dec.canonical_digest(), eqs.canonical_digest());

    // 3. HTN owned wire helpers (domain payload, single planner checkpoint, planner set).
    let dom = built_htn.into_domain();
    let dom_bytes = encode_domain_payload_owned(&dom).unwrap();
    let dom_dec = decode_domain_payload_owned(&dom_bytes).unwrap();
    assert_eq!(dom_dec.hash(), dom.hash());

    let limits = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 16,
        max_plan_steps: 4,
        max_undo_entries: 16,
    };
    let planner = HtnPlanner::new_owned(&dom, limits, AgentId(42)).unwrap();
    let mut htn_snap = planner.alloc_snapshot();
    planner.capture(&mut htn_snap).unwrap();
    let htn_bytes = encode_htn_checkpoint_owned(&htn_snap).unwrap();
    let mut htn_snap_dec = planner.alloc_snapshot();
    decode_htn_checkpoint_into(&htn_bytes, &mut htn_snap_dec).unwrap();
    assert_eq!(htn_snap_dec.canonical_digest(), planner.canonical_digest());

    let set_bytes = encode_htn_planner_set_owned(&[&htn_snap]).unwrap();
    assert_eq!(decode_htn_planner_set_count(&set_bytes).unwrap(), 1);
    let mut set_slot = planner.alloc_snapshot();
    let mut slots = [&mut set_slot];
    let decoded_count = decode_htn_planner_set_into(&set_bytes, &mut slots).unwrap();
    assert_eq!(decoded_count, 1);
    assert_eq!(set_slot.canonical_digest(), planner.canonical_digest());
}

#[test]
fn value_types_implement_hash_consistently() {
    struct FnvHasher(u64);
    impl Hasher for FnvHasher {
        fn finish(&self) -> u64 {
            self.0
        }
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 ^= u64::from(b);
                self.0 = self.0.wrapping_mul(0x1000_0000_01b3);
            }
        }
    }
    fn hash_of<T: Hash>(value: &T) -> u64 {
        let mut h = FnvHasher(0xcbf2_9ce4_8422_2325);
        value.hash(&mut h);
        h.finish()
    }

    let c0 = CellKey {
        chunk_x: 0,
        chunk_y: 0,
        floor: 0,
        local_x: 0,
        local_y: 0,
    };
    let c1 = CellKey {
        chunk_x: 0,
        chunk_y: 0,
        floor: 1,
        local_x: 1,
        local_y: 1,
    };

    assert_ne!(hash_of(&FlowDir::N), hash_of(&FlowDir::S));
    assert_ne!(
        hash_of(&FlowNext::Step(FlowDir::E)),
        hash_of(&FlowNext::Goal)
    );
    let p = FlowPortal {
        from: c0,
        to: c1,
        cost: NonZeroU16::new(3).unwrap(),
    };
    assert_eq!(hash_of(&p), hash_of(&p));
    assert_ne!(hash_of(&FlowStatus::Clean), hash_of(&FlowStatus::Dirty));
    assert_ne!(hash_of(&FieldRevision(1)), hash_of(&FieldRevision(2)));
    let stamp = SourceStamp {
        source_id: FieldSourceId(9),
        revision: FieldRevision(3),
    };
    assert_eq!(hash_of(&stamp), hash_of(&stamp));
    assert_ne!(
        hash_of(&UpdatePolicy::EveryTick),
        hash_of(&UpdatePolicy::DirtyEvent)
    );
    assert_ne!(hash_of(&FieldLayoutSkew(0)), hash_of(&FieldLayoutSkew(64)));
    assert_ne!(hash_of(&EqsStatus::Ready), hash_of(&EqsStatus::Stale));

    assert_ne!(
        hash_of(&FactValue::Bool(true)),
        hash_of(&FactValue::Integer(1))
    );
    assert_ne!(hash_of(&FactKind::Score), hash_of(&FactKind::Target));
    assert_ne!(
        hash_of(&EffectType::PlanOnly),
        hash_of(&EffectType::PlanAndExecute)
    );
    let limits = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 16,
        max_plan_steps: 4,
        max_undo_entries: 16,
    };
    assert_eq!(hash_of(&limits), hash_of(&limits));
    assert_ne!(hash_of(&PlanOutcome::Ready), hash_of(&PlanOutcome::NoPlan));
}
