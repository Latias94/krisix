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
    assert_send_sync_static::<CallbackEpochTable<'static>>();
    assert_send_sync_static::<EffectDeliveryReconciler<'static>>();
    assert_send_sync_static::<AgentExplanation>();
    assert_send_sync_static::<BundleDocument>();
    assert_send_sync_static::<CompiledAuthoring>();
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
        layer_params: Default::default(),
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
    assert!(Arc::ptr_eq(
        decoded.symbols.as_ref().unwrap(),
        decoded_clone.symbols.as_ref().unwrap()
    ));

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

    let mut snap = world.alloc_snapshot();
    world.capture_with_digest(&mut snap).unwrap();
    let before_digest = world.canonical_digest();
    let state_wire = encode_crowd_checkpoint_owned(&world).unwrap();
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

    world.recycle(&mut snap).unwrap();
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
    assert_eq!(
        flow.goals(),
        &[krisix_spatial::flow::FlowGoal {
            cell: goal,
            base_cost: 0
        }]
    );
    assert_eq!(flow.portals().collect::<Vec<_>>(), vec![portal]);

    let mut snap = flow.alloc_snapshot();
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

    flow.recycle(&mut snap).unwrap();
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

    let mut snap0 = kernel.alloc_snapshot();
    kernel.capture_with_digest(&mut snap0).unwrap();
    let snap0_payload = encode_snapshot_payload_owned(&snap0).unwrap();
    let mut snap0_decoded = kernel.alloc_snapshot();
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
    let mut snap1 = kernel.alloc_snapshot();
    kernel.capture_with_digest(&mut snap1).unwrap();

    let delta_payload = encode_core_delta_owned(&snap0, &snap1).unwrap();
    let mut applied_raw = kernel.alloc_snapshot();
    apply_core_delta_into(&snap0, &delta_payload, &mut applied_raw).unwrap();
    assert_eq!(applied_raw.canonical_digest(), snap1.canonical_digest());

    let delta_env = encode_core_delta_envelope_owned(&snap0, &snap1).unwrap();
    let mut applied_env = kernel.alloc_snapshot();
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
    let mut g_snap0 = grid.alloc_snapshot();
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
    grid.recycle(&mut g_snap0).unwrap();

    let nodes = [TargetKey::Entity(1), TargetKey::Entity(2)];
    let graph_cfg = GraphConfig {
        layer_params: Default::default(),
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
    assert_eq!(
        graph_snap_dec.canonical_digest(),
        Some(graph.canonical_digest())
    );

    let eqs = EqsPool::new_owned(4, 2).unwrap();
    let mut eqs_snap = eqs.alloc_snapshot();
    eqs.capture(&mut eqs_snap).unwrap();
    let eqs_bytes = encode_eqs_checkpoint_owned(&eqs_snap).unwrap();
    let mut eqs_snap_dec = eqs.alloc_snapshot();
    decode_eqs_checkpoint_into(&eqs_bytes, &mut eqs_snap_dec).unwrap();
    assert_eq!(
        eqs_snap_dec.canonical_digest(),
        Some(eqs.canonical_digest())
    );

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
    assert_eq!(
        htn_snap_dec.canonical_digest(),
        Some(planner.canonical_digest())
    );

    let set_bytes = encode_htn_planner_set_owned(&[&htn_snap]).unwrap();
    assert_eq!(decode_htn_planner_set_count(&set_bytes).unwrap(), 1);
    let mut set_slot = planner.alloc_snapshot();
    let mut slots = [&mut set_slot];
    let decoded_count = decode_htn_planner_set_into(&set_bytes, &mut slots).unwrap();
    assert_eq!(decoded_count, 1);
    assert_eq!(
        set_slot.canonical_digest(),
        Some(planner.canonical_digest())
    );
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

fn cover_graph() -> TacticalGraphField<'static> {
    graph_with_targets([9, 7, 8].map(|i| TargetKey::Slot(SlotId(i))))
}

fn graph_with_targets(targets: [TargetKey; 3]) -> TacticalGraphField<'static> {
    TacticalGraphField::new_owned(
        GraphConfig {
            layers: 1,
            update_policy: UpdatePolicy::DirtyEvent,
            diffusion: 0.2,
            decay: 0.05,
            layer_params: Default::default(),
        },
        &targets,
        &[0, 0, 0, 0],
        &[],
        &[],
    )
    .unwrap()
}

#[test]
fn snapshot_lifecycle_and_restore_tokens_across_seven_runtimes() {
    let _guard = DeterministicFpGuard::enter();
    let (brain, grid_cfg, domain, crowd_config) = build_demo_assets();
    let mut kernel =
        Kernel::new_owned(&brain.brain, KernelConfig::for_brain(&brain.brain, 2, 2)).unwrap();
    let mut grid = ChunkedGridField::new_owned(grid_cfg).unwrap();
    let cell = grid.local_to_cell(0, 0, 0).unwrap();
    let mut flow = FlowField::new_owned(FlowConfig {
        chunk_size: 4,
        chunks_x: 1,
        chunks_y: 1,
        floors: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        max_goals: 2,
        max_portals: 0,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 8,
    })
    .unwrap();
    let mut graph = cover_graph();
    let mut eqs = EqsPool::new_owned(2, 2).unwrap();
    let mut planner = HtnPlanner::new_owned(
        domain.domain(),
        PlannerLimits {
            max_depth: 4,
            max_frames: 8,
            max_facts: 4,
            max_expansions: 16,
            max_plan_steps: 4,
            max_undo_entries: 16,
        },
        AgentId(1),
    )
    .unwrap();
    let mut crowd = CrowdWorld::new_shared(
        Arc::new(crowd_config.into_config()),
        CrowdWorldConfig::new(16, 2, 4),
    )
    .unwrap();

    macro_rules! check {
        (release $runtime:ident, $snap:ident, shared) => {
            $runtime.recycle(&mut $snap).unwrap()
        };
        (release $runtime:ident, $snap:ident, local) => {
            $snap.mark_recycled()
        };
        ($runtime:ident, $ty:ident, $capture:ident, $storage:ident, $mutation:expr) => {{
            const fn valid(s: &$ty<'_>) -> bool {
                s.is_valid()
            }
            let owner = &$runtime;
            let mut snapshot: $ty<'static> = owner.alloc_snapshot();
            assert!(!valid(&snapshot));
            assert_eq!(snapshot.canonical_digest(), None);
            let original = owner.canonical_digest();
            $runtime.$capture(&mut snapshot).unwrap();
            assert!(valid(&snapshot));
            assert_eq!(snapshot.canonical_digest(), Some(original));

            // Wasm aborts on panic. Native builds also verify stale publication fails.
            #[cfg(panic = "unwind")]
            let stale = $runtime.prepare_restore(&snapshot).unwrap();
            $mutation;
            let changed = $runtime.canonical_digest();
            assert_ne!(changed, original);
            #[cfg(panic = "unwind")]
            {
                let rejected = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
                    $runtime.publish_restore(stale);
                }));
                assert!(rejected.is_err(), "{} published stale state", stringify!($runtime));
                assert_eq!($runtime.canonical_digest(), changed);
            }
            let prepared = $runtime.prepare_restore(&snapshot).unwrap();
            assert_eq!(prepared.canonical_digest(), snapshot.canonical_digest());
            $runtime.publish_restore(prepared);
            assert_eq!($runtime.canonical_digest(), original);
            check!(release $runtime, snapshot, $storage);
            assert!(!valid(&snapshot));
            assert_eq!(snapshot.canonical_digest(), None);
            assert!($runtime.prepare_restore(&snapshot).is_err());
        }};
    }
    check!(
        kernel,
        KrisixSnapshot,
        capture_with_digest,
        local,
        kernel.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap()
    );
    check!(
        grid,
        GridSnapshot,
        capture_with_digest,
        shared,
        grid.set_cell(0, cell, UtilityValue::ONE).unwrap()
    );
    check!(
        flow,
        FlowFieldSnapshot,
        capture_with_digest,
        shared,
        flow.set_weighted_goal(cell, 4).unwrap()
    );
    check!(
        graph,
        GraphSnapshot,
        capture,
        local,
        graph.set_node_value(0, 0, UtilityValue::ONE).unwrap()
    );
    check!(
        eqs,
        EqsSnapshot,
        capture,
        local,
        eqs.submit(EqsRequest::default(), graph.source_stamp(), Tick(0))
            .unwrap()
    );
    check!(
        planner,
        HtnSnapshot,
        capture,
        local,
        planner.set_fact(FactKey(0), FactValue::Bool(true)).unwrap()
    );
    check!(
        crowd,
        CrowdSnapshot,
        capture_with_digest,
        shared,
        crowd
            .spawn_unit(CrowdUnitId(1), CrowdGroup::Independent, CrowdArchetypeId(0))
            .unwrap()
    );
}

#[test]
fn positioned_finalists_stay_distinct_but_compete_with_the_bare_entity() {
    use krisix_oracle::{
        adapter::{MapWorld, assert_matches_reference, to_ref_brain},
        m1_ref::RefKernel,
    };
    let _guard = DeterministicFpGuard::enter();
    let [a, b] = [1, 2].map(|floor| {
        TargetKey::positioned(
            CellKey {
                chunk_x: -3,
                chunk_y: 0,
                floor,
                local_x: 8,
                local_y: 1,
            },
            42,
        )
    });
    let entity = TargetKey::Entity(42);
    let graph = graph_with_targets([a, b, entity]);
    let mut eqs = EqsPool::new_owned(1, 3).unwrap();
    let stamp = graph.source_stamp();
    let id = eqs
        .submit(
            EqsRequest {
                agent: AgentId(1),
                top_k: 3,
                timeout: TickDelta(5),
                ..Default::default()
            },
            stamp,
            Tick(0),
        )
        .unwrap();
    eqs.step_queries(Tick(0), 3, &graph, |_, _| Some(UtilityValue::ONE), &mut [])
        .unwrap();
    let mut snapshot = eqs.alloc_snapshot();
    eqs.capture(&mut snapshot).unwrap();
    let wire = encode_eqs_checkpoint_owned(&snapshot).unwrap();
    decode_eqs_checkpoint_into(&wire, &mut snapshot).unwrap();
    let token = eqs.prepare_restore(&snapshot).unwrap();
    eqs.publish_restore(token);
    let mut builder = BrainBuilder::new(1, 1);
    let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let pool = builder.add_quota_pool("enemy", 1, QuotaKeying::ByTarget);
    let aim = builder.add_action(
        "aim",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .quota(pool, TickDelta(4)),
    );
    builder.scope_action(root, aim);
    let built = builder.build().unwrap();
    let dual = krisix::brain::ActionDef {
        quota_bindings: QuotaBindings::from_pair(PoolId(0), PoolId(1)).unwrap(),
        ..built.brain.actions()[0]
    };
    let mut out = [ActionProposal::default(); 3];
    assert!(
        reservation_proposals_into(
            &eqs,
            id,
            Tick(1),
            stamp,
            AgentId(1),
            &dual,
            QuotaKeying::ByTarget,
            |_| false,
            |_| true,
            3,
            &mut out
        )
        .is_err()
    );
    assert_eq!(
        reservation_proposals_into(
            &eqs,
            id,
            Tick(1),
            stamp,
            AgentId(1),
            &dual,
            [QuotaKeying::ByTarget, QuotaKeying::ByVantageCell],
            |_| false,
            |_| true,
            3,
            &mut out
        ),
        Ok(2)
    );
    assert_eq!([out[0].target, out[1].target], [a, b]);
    for keying in [
        QuotaKeying::ByTarget,
        QuotaKeying::ByGroupAndTarget,
        QuotaKeying::ByTargetSlot,
        QuotaKeying::ByGroupAndSlot,
    ] {
        let mut out = [ActionProposal::default(); 3];
        let n = reservation_proposals_into(
            &eqs,
            id,
            Tick(1),
            stamp,
            AgentId(1),
            &built.brain.actions()[0],
            keying,
            |_| false,
            |_| true,
            3,
            &mut out,
        )
        .unwrap();
        if matches!(
            keying,
            QuotaKeying::ByTarget | QuotaKeying::ByGroupAndTarget
        ) {
            assert_eq!(n, 3);
            assert_eq!(out.map(|p| p.target), [entity, a, b]);
        } else {
            assert_eq!(n, 0);
        }
    }
    let mut k =
        Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 3, 3)).unwrap();
    let mut reference = RefKernel::new(to_ref_brain(&built.brain), 3);
    let agents = [AgentId(1), AgentId(2), AgentId(3)];
    let mut world = MapWorld::default();
    for (agent, target) in agents.into_iter().zip([a, b, entity]) {
        reference.spawn(agent.0, 0, 1);
        k.spawn_agent(agent, PhaseSlot(0)).unwrap();
        world.set_candidates(agent, aim.0, &[target]);
    }
    let mut batch = k.alloc_batch_output(false);
    let report = k
        .tick_all(
            &world,
            Tick(1),
            3,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
    assert_eq!((report.quotas_granted, report.quotas_denied), (1, 2));
    assert_eq!(k.committed_slots()[0].target, a);
    let expected = reference.step_tick(&world.to_ref_world(), 1, 3).unwrap();
    assert_matches_reference(&k, &agents, 0, &expected, "positioned reservation");
}

#[test]
fn ranked_cover_falls_back_in_one_commit_and_matches_intent_stage() {
    let _guard = DeterministicFpGuard::enter();
    let mut builder = BrainBuilder::new(1, 1);
    let root = builder.add_scope("defend", None, UnhandledCompletionPolicy::Stay);
    let pool = builder.add_quota_pool("cover", 1, QuotaKeying::ByTargetSlot);
    let cover = builder.add_action(
        "reserve",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .quota(pool, TickDelta(4)),
    );
    builder.scope_action(root, cover);
    let built = builder.build().unwrap();
    let mut cfg = KernelConfig::for_brain(&built.brain, 3, 3);
    cfg.max_external_proposals = 9;
    let mut kernel = Kernel::new_owned(&built.brain, cfg).unwrap();
    let graph = cover_graph();
    let stamp = graph.source_stamp();
    let mut eqs = EqsPool::new_owned(3, 3).unwrap();
    use krisix_oracle::{
        adapter::{assert_matches_reference, to_ref_brain, to_ref_target},
        m1_ref::{RefExternalProposal, RefKernel},
    };
    let mut reference = RefKernel::new(to_ref_brain(&built.brain), 3);
    let agents = [AgentId(1), AgentId(2), AgentId(3)];
    let queries = agents.map(|agent| {
        reference.spawn(agent.0, 0, 1);
        kernel.spawn_agent(agent, PhaseSlot(0)).unwrap();
        eqs.submit(
            EqsRequest {
                agent,
                top_k: 3,
                timeout: TickDelta(4),
                query_tag: 77,
                ..Default::default()
            },
            stamp,
            Tick(0),
        )
        .unwrap()
    });
    let (evaluated, _) = eqs
        .step_queries(
            Tick(0),
            9,
            &graph,
            |ctx, target| {
                assert_eq!((ctx.source, ctx.query_tag), (stamp, 77));
                assert_eq!(ctx.query, queries[ctx.agent.0 as usize - 1]);
                let TargetKey::Slot(slot) = target else {
                    panic!()
                };
                UtilityValue::try_new((10 - slot.0) as f32).ok()
            },
            &mut [ExtensionMandatoryItem::default(); 3],
        )
        .unwrap();
    assert_eq!(evaluated, 9);
    // Reverse submission order makes admission order observable on ties.
    for (agent, query) in agents.into_iter().zip(queries).rev() {
        assert!(eqs.ready_results(query, Tick(0)).is_none());
        let mut proposals = [ActionProposal::default(); 3];
        let n = reservation_proposals_into(
            &eqs,
            query,
            Tick(1),
            stamp,
            agent,
            &built.brain.actions()[0],
            built.brain.quota_pools()[0].keying,
            |_| false,
            |_| true,
            3,
            &mut proposals,
        )
        .unwrap();
        assert_eq!(n, 3);
        assert_eq!(
            proposals.map(|p| p.target),
            [7, 8, 9].map(|i| TargetKey::Slot(SlotId(i)))
        );
        kernel.push_external_proposals(&proposals[..n]).unwrap();
        for p in proposals {
            reference
                .push_external_proposal(RefExternalProposal {
                    agent: p.agent.0,
                    channel: p.channel.0,
                    action: p.action.0,
                    target: to_ref_target(p.target),
                    priority: p.priority,
                    resources: p.resources.0,
                    utility: p.utility.get(),
                    quota_pools: [p.quota_bindings.first(), p.quota_bindings.second()]
                        .map(|p| p.map(|id| id.0)),
                    quota_lease_ticks: p.quota_lease_ticks.0,
                })
                .unwrap();
        }
    }
    let world = krisix_oracle::adapter::MapWorld::default();
    let plan = kernel.plan_tick(&world, Tick(1), 3, true).unwrap();
    let mut batch = kernel.alloc_batch_output(false);
    kernel
        .run_batch(
            &plan,
            0..plan.work_count,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
    let prepared = kernel.prepare_commit(&plan, &[batch]).unwrap();
    for (id, slot) in agents.into_iter().zip(7..=9) {
        let verdict = kernel
            .prepared_verdict(&prepared, id, ChannelId(0))
            .unwrap()
            .unwrap();
        assert_eq!(verdict.scope, root.0);
        assert_eq!(verdict.outcome, VerdictOutcome::Accepted);
        assert!(verdict.is_accepted());
        assert_eq!(verdict.utility.get(), (10 - slot) as f32);
        assert_eq!(
            (verdict.action, verdict.target),
            (cover.0, TargetKey::Slot(SlotId(slot)))
        );
    }
    let mut entries = [StageDigestEntry {
        step_index: 0,
        stage_id: StageId::FreezeValidate,
        digest: [0; 32],
    }; StageDigestBuffer::STAGES_PER_TICK];
    let mut digests = StageDigestBuffer::new(&mut entries);
    kernel.publish_commit(prepared, &mut NoopTrace, Some(&mut digests));
    let expected = reference.step_tick(&world.to_ref_world(), 1, 3).unwrap();
    assert_matches_reference(
        &kernel,
        &agents,
        0,
        &expected,
        "ranked reservation fallback",
    );
    assert_eq!(kernel.live_leases(), 3);
    for (id, slot) in agents.into_iter().zip(7..=9) {
        let active = kernel.active_execution(id, ChannelId(0)).unwrap();
        assert_eq!(
            (active.action, active.target),
            (cover.0, TargetKey::Slot(SlotId(slot)))
        );
    }
    let published = digests.as_slice()[StageId::IntentPublication.as_u8() as usize];
    assert_eq!(published.stage_id, StageId::IntentPublication);
    assert_eq!(published.digest, kernel.intent_digest());
    let mut snap = kernel.alloc_snapshot();
    assert_eq!(snap.intent_digest(), None);
    kernel.capture(&mut snap).unwrap();
    assert_eq!(snap.canonical_digest(), None);
    assert_eq!(snap.intent_digest(), Some(published.digest));
    snap.mark_recycled();
    assert_eq!(snap.intent_digest(), None);
}

fn commander_document() -> BundleDocument {
    serde_json::from_str(r#"{
        "include_symbols": true,
        "brain": {
            "schema_version": 1, "num_channels": 2, "default_cadence_period": 1,
            "root_scope": "assemble",
            "channels": {"0":"movement", "1":"orders"},
            "resource_bits": {"0":"legs", "1":"radio"},
            "quota_pools": [
                {"name":"positions", "capacity":1, "keying":"ByTarget"},
                {"name":"commanders", "capacity":1, "keying":"ByGroup"}
            ],
            "persistent_slots": [
                {"name":"ready_units", "initial":{"Int":0}},
                {"name":"confidence", "initial":{"Score":0.0}}
            ],
            "scopes": [
                {"name":"assemble"},
                {"name":"advance", "parent":"assemble", "actions":["occupy","signal"]}
            ],
            "transitions": [{"from":"assemble", "to":"advance",
                "trigger":{"OnSlotCompare":{"slot":"ready_units", "op":"Ge", "expected":{"Int":2}}},
                "slot_writes":[{"slot":"confidence", "op":{"Set":{"Score":0.75}}}]
            }],
            "actions": [
                {"name":"occupy", "channel":"movement", "resources":["legs"], "targeted":true,
                 "quota_pool":"positions", "quota_lease_ticks":5},
                {"name":"signal", "channel":"orders", "resources":["radio"],
                 "quota_pool":"commanders", "quota_lease_ticks":5,
                 "considerations":[{"source":{"Slot":"confidence"}, "curve":{"Linear":{"y0":0.0,"y1":1.0}}}]}
            ]
        },
        "htn": {
            "facts":[
                {"name":"strength", "kind":"Integer", "default":{"Integer":2}},
                {"name":"required", "kind":"Integer", "default":{"Integer":1}}
            ],
            "tasks":[
                {"name":"deploy", "kind":{"Compound":{"methods":[{
                    "preconditions":[{"CompareFacts":{"lhs":"strength","op":"Ge","rhs":"required"}}],
                    "exec_conditions":[{"CompareFacts":{"lhs":"strength","op":"Ge","rhs":"required"}}],
                    "subtasks":["move"]
                }]}}},
                {"name":"move", "kind":{"Primitive":{"action":"occupy", "target":{"Entity":42}}}}
            ]
        },
        "crowd": {
            "inputs":{"0":"morale"},
            "actions":[{"name":"rally", "considerations":[{"input":"morale", "curve":{"Linear":{"y0":0.0,"y1":1.0}}}]}],
            "archetypes":[{"name":"infantry", "actions":["rally"]}]
        }
    }"#).unwrap()
}

#[derive(Default)]
struct CommanderTrace(Vec<TraceEvent>);
impl TraceSink for CommanderTrace {
    fn is_enabled(&self) -> bool {
        true
    }
    fn record(&mut self, event: TraceEvent) {
        self.0.push(event);
    }
}

#[test]
fn authored_commander_consumes_next_frame_crowd_feedback_and_reloads_live() {
    use krisix_oracle::{
        adapter::{MapWorld, assert_matches_reference, to_ref_brain},
        m1_ref::{RefKernel, RefSlotVal},
    };
    struct Rally;
    impl CrowdWorldView for Rally {
        fn read_unit_input(
            &self,
            _: CrowdUnitId,
            _: CrowdGroup,
            input: InputKey,
        ) -> Result<NormalizedScore, CrowdError> {
            assert_eq!(input, InputKey(0));
            Ok(NormalizedScore::ONE)
        }
    }
    let _guard = DeterministicFpGuard::enter();
    let source = commander_document();
    let mut doc: BundleDocument =
        serde_json::from_slice(&serde_json::to_vec(&source).unwrap()).unwrap();
    assert_eq!(doc, source);
    let compiled = doc.compile().unwrap();
    assert_eq!(compiled.cooked, source.compile().unwrap().cooked);
    let assets = decode_bundle(
        compiled.cooked.as_ref(),
        &WireLimits::default(),
        DecodeOptions::new(),
    )
    .unwrap();
    let symbols = assets.symbols.unwrap();
    let brain = Arc::new(assets.brain);
    assert_eq!(brain.quota_pools()[0].keying, QuotaKeying::ByTarget);
    assert_eq!(brain.quota_pools()[1].keying, QuotaKeying::ByGroup);
    let agent = AgentId(7);
    let mut kernel =
        Kernel::new_shared(brain.clone(), KernelConfig::for_brain(&brain, 1, 2)).unwrap();
    kernel.spawn_agent(agent, PhaseSlot(0)).unwrap();
    kernel.set_agent_group(agent, GroupId(11)).unwrap();
    let mut reference = RefKernel::new(to_ref_brain(&brain), 2);
    reference.spawn(agent.0, 0, 1);
    reference.agents.get_mut(&agent.0).unwrap().group = 11;
    let domain = assets.htn_domain.unwrap();
    assert_eq!(domain.methods()[0].exec_cond_len, 1);
    let mut planner = HtnPlanner::new_owned(
        &domain,
        PlannerLimits {
            max_depth: 4,
            max_frames: 8,
            max_facts: 4,
            max_expansions: 16,
            max_plan_steps: 4,
            max_undo_entries: 16,
        },
        agent,
    )
    .unwrap();
    planner
        .begin_plan(TaskId(0), Tick(0), TickDelta(6), ReplanMode::Replace)
        .unwrap();
    assert_eq!(planner.step_plan(Tick(0), 16).0, PlanOutcome::Ready);
    let mut crowd = CrowdWorld::new_shared(
        Arc::new(assets.crowd_config.unwrap()),
        CrowdWorldConfig::new(8, 2, 2),
    )
    .unwrap();
    for id in [1, 2] {
        crowd
            .spawn_unit(
                CrowdUnitId(id),
                CrowdGroup::Regiment(agent),
                CrowdArchetypeId(0),
            )
            .unwrap();
    }
    let mut soldiers = crowd.alloc_batch_output(1);
    let world = MapWorld::default();
    let mut batch = kernel.alloc_batch_output(true);
    let mut trace = CommanderTrace::default();
    let mut counts = [CrowdActionCount::default(); 2];
    for frame in 0..=1 {
        if frame == 1 {
            assert_eq!(crowd.action_counts_into(&mut counts).unwrap(), 1);
            assert_eq!(
                (counts[0].group, counts[0].action, counts[0].count),
                (CrowdGroup::Regiment(agent), Some(CrowdActionId(0)), 2)
            );
            let ready = counts[0].count as i32;
            kernel
                .set_agent_slots(
                    agent,
                    &[SlotUpdate {
                        key: SlotKey::Persistent(0),
                        value: SlotValue::Int(ready),
                    }],
                )
                .unwrap();
            reference.agents.get_mut(&agent.0).unwrap().persistent[0] = RefSlotVal::Int(ready);
        }
        let now = Tick(frame);
        let plan = kernel.plan_tick(&world, now, 1, false).unwrap();
        batch.clear(true);
        kernel
            .run_batch(
                &plan,
                0..plan.work_count,
                &world,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
            )
            .unwrap();
        let core = kernel
            .prepare_commit(&plan, core::slice::from_ref(&batch))
            .unwrap();
        let htn = planner
            .prepare_commit(
                now,
                resolve_step_commit_outcome(&kernel, &core, &planner, None).unwrap(),
            )
            .unwrap();
        let units = crowd.plan_tick(now).unwrap();
        crowd
            .run_batch(
                &units,
                0..units.page_count,
                &Rally,
                SimdMode::Auto,
                &mut soldiers,
            )
            .unwrap();
        let outputs = core::slice::from_ref(&soldiers);
        let group = crowd.prepare_commit(&units, outputs).unwrap();
        kernel.publish_commit(core, &mut trace, None);
        planner.publish_commit(htn);
        crowd.publish_commit(group, outputs);
        let expected = reference
            .step_tick(&world.to_ref_world(), frame, 1)
            .unwrap();
        assert_matches_reference(&kernel, &[agent], 0, &expected, "commander feedback");
        assert_eq!(kernel.agent_scope(agent).unwrap().0, ScopeId(frame as u16));
        if frame == 0 {
            assert!(kernel.committed_slots().is_empty());
            assert!(planner.current_step().is_none());
        }
    }
    let explained = kernel
        .explain_agent_scoring(agent, &world, Tick(2))
        .unwrap();
    let row = explained
        .candidates
        .iter()
        .find(|r| r.action == ActionId(1))
        .unwrap();
    assert_eq!(row.final_utility.get(), 0.75);
    let axis = explained.considerations_for(row)[0];
    assert_eq!(
        axis.source,
        InputSource::Slot {
            key: SlotKey::Persistent(1)
        }
    );
    assert_eq!(axis.raw_input, Some(0.75));
    let step = planner.current_step().unwrap();
    assert_eq!(step.target, TargetKey::Entity(42));
    let proposal = planner
        .propose_current_step(&brain.actions()[0], UtilityValue::ONE, false)
        .unwrap()
        .unwrap();
    kernel.push_external_proposal(proposal).unwrap();
    let plan = kernel.plan_tick(&world, Tick(2), 1, false).unwrap();
    batch.clear(true);
    kernel
        .run_batch(
            &plan,
            0..plan.work_count,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
    let core = kernel.prepare_commit(&plan, &[batch]).unwrap();
    let outcome = resolve_step_commit_outcome(&kernel, &core, &planner, Some(step)).unwrap();
    let StepCommitOutcome::AcceptedInFlight(key) = outcome else {
        panic!("expected HTN acceptance")
    };
    let htn = planner.prepare_commit(Tick(2), outcome).unwrap();
    kernel.publish_commit(core, &mut trace, None);
    planner.publish_commit(htn);
    assert_eq!(planner.active_step_key(), Some(key));
    let hydrated: Vec<_> = trace
        .0
        .into_iter()
        .map(|event| symbols.hydrate_trace(event))
        .collect();
    assert!(
        hydrated
            .iter()
            .any(|t| t.from_scope_name.as_deref() == Some("assemble")
                && t.scope_name.as_deref() == Some("advance"))
    );
    assert!(
        hydrated
            .iter()
            .any(|t| t.action_name.as_deref() == Some("occupy")
                && t.channel_name.as_deref() == Some("movement")
                && t.pool_name.as_deref() == Some("positions"))
    );
    let leases = kernel.active_leases().collect::<Vec<_>>();
    assert_eq!(leases.len(), 2);
    assert!(
        leases
            .iter()
            .any(|l| l.key.target == TargetKey::Entity(42) && l.key.group.is_none())
    );
    assert!(
        leases
            .iter()
            .any(|l| l.key.group == Some(GroupId(11)) && l.key.target == TargetKey::None)
    );
    let slots = kernel.committed_slots().to_vec();
    let scope = kernel.agent_scope(agent);
    doc.brain.actions[1].weight = 0.5;
    let replacement = doc.compile().unwrap().built_brain.brain;
    assert_eq!(
        classify_brain_compatibility(&brain, &replacement),
        AssetCompatibility::ParametersOnly
    );
    kernel.try_hot_reload_brain(Arc::new(replacement)).unwrap();
    assert_eq!(kernel.agent_scope(agent), scope);
    assert_eq!(kernel.committed_slots(), slots);
    assert_eq!(kernel.active_leases().collect::<Vec<_>>(), leases);
    assert_eq!(
        kernel.read_slot(agent, SlotKey::Persistent(0)),
        Some(SlotValue::Int(2))
    );
    kernel.validate_feedback(key).unwrap();
    let after = kernel
        .explain_agent_scoring(agent, &world, Tick(3))
        .unwrap();
    assert_eq!(
        after
            .candidates
            .iter()
            .find(|r| r.action == ActionId(1))
            .unwrap()
            .final_utility
            .get(),
        0.375
    );
    let changed = planner
        .set_facts(&[FactUpdate {
            key: FactKey(0),
            value: FactValue::Integer(0),
        }])
        .unwrap();
    assert!(changed.executing_conditions_failed);
}

#[test]
fn dual_reservations_with_group_inputs_match_independent_reference() {
    use krisix_oracle::{
        adapter::{MapWorld, assert_matches_reference, to_ref_brain},
        m1_ref::{RefKernel, RefSlotVal},
    };
    let _guard = DeterministicFpGuard::enter();
    let mut builder = BrainBuilder::new(1, 1);
    let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let enabled = builder.add_group_slot("enabled", SlotValue::Bool(false));
    let enemy = builder.add_quota_pool("enemy", 1, QuotaKeying::ByTarget);
    let cell = builder.add_quota_pool("cell", 1, QuotaKeying::ByGroupAndVantageCell);
    let cooldown = builder.add_cooldown_group("reload");
    let aim = builder.add_action(
        "aim",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .quota_pools(cell, enemy, TickDelta(3))
            .cooldown_group(cooldown)
            .cooldown(TickDelta(2))
            .consideration(enabled.as_input(), ResponseCurve::identity()),
    );
    let wait = builder.add_action(
        "wait",
        ActionDraft::new(ChannelId(0))
            .cooldown_group(cooldown)
            .consideration(enabled.as_input(), ResponseCurve::identity()),
    );
    builder.scope_action(root, aim);
    builder.scope_action(root, wait);
    let built = builder.build().unwrap();
    let mut k =
        Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 3, 4)).unwrap();
    let mut reference = RefKernel::new(to_ref_brain(&built.brain), 4);
    let agents = [AgentId(1), AgentId(2), AgentId(3)];
    let mut world = MapWorld::default();
    for (agent, (floor, target)) in agents.into_iter().zip([(1, 10), (1, 20), (2, 20)]) {
        reference.spawn(agent.0, 0, 1);
        k.spawn_agent(agent, PhaseSlot(0)).unwrap();
        let cell = CellKey {
            chunk_x: 0,
            chunk_y: 0,
            local_x: 1,
            local_y: 1,
            floor,
        };
        world.set_candidates(agent, aim.0, &[TargetKey::positioned(cell, target)]);
    }
    k.register_group(GroupId(0)).unwrap();
    let mut batch = k.alloc_batch_output(false);
    for time in [0, 1, 2, 5, 6, 7] {
        let on = time != 0;
        k.set_group_slots(
            GroupId(0),
            &[SlotUpdate {
                key: enabled.key(),
                value: SlotValue::Bool(on),
            }],
        )
        .unwrap();
        reference.groups.insert(0, vec![RefSlotVal::Bool(on)]);
        k.tick_all(
            &world,
            Tick(time),
            3,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
        let expected = reference.step_tick(&world.to_ref_world(), time, 3).unwrap();
        assert_matches_reference(&k, &agents, 0, &expected, "dual quota and group state");
        if time == 1 {
            assert_eq!(k.live_leases(), 4);
        }
    }
}

fn compare_external_rounds(
    brain: &CompiledBrain<'_>,
    capacity: usize,
    rounds: &[&[(u64, ActionHandle)]],
) -> Vec<ActionId> {
    use krisix_oracle::{
        adapter::{MapWorld, assert_matches_reference, to_ref_brain},
        m1_ref::{RefExternalProposal, RefKernel, RefTarget},
    };
    let mut k = Kernel::new_owned(brain, KernelConfig::for_brain(brain, 2, capacity)).unwrap();
    let mut reference = RefKernel::new(to_ref_brain(brain), capacity);
    let agents = [AgentId(1), AgentId(2)];
    for id in agents {
        k.spawn_agent(id, PhaseSlot(0)).unwrap();
        reference.spawn(id.0, 0, 1);
    }
    let world = MapWorld::default();
    let mut batch = k.alloc_batch_output(false);
    for (time, round) in rounds.iter().enumerate() {
        for &(agent, action) in *round {
            let d = brain.actions()[usize::from(action.0.0)];
            k.push_external_proposal(ActionProposal {
                agent: AgentId(agent),
                channel: d.channel,
                action: d.id,
                priority: d.priority,
                resources: d.resources,
                utility: UtilityValue::ONE,
                quota_bindings: d.quota_bindings,
                quota_lease_ticks: d.quota_lease_ticks,
                ..Default::default()
            })
            .unwrap();
            reference
                .push_external_proposal(RefExternalProposal {
                    agent,
                    channel: d.channel.0,
                    action: d.id.0,
                    target: RefTarget::None,
                    priority: d.priority,
                    resources: d.resources.0,
                    utility: 1.0,
                    quota_pools: [d.quota_bindings.first(), d.quota_bindings.second()]
                        .map(|id| id.map(|i| i.0)),
                    quota_lease_ticks: d.quota_lease_ticks.0,
                })
                .unwrap();
        }
        k.tick_all(
            &world,
            Tick(time as u64),
            0,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
        let expected = reference
            .step_tick(&world.to_ref_world(), time as u64, 0)
            .unwrap();
        assert_matches_reference(&k, &agents, 0, &expected, "external arbitration");
        for agent in agents {
            for pool in brain.quota_pools() {
                let age = reference.agents[&agent.0].waiting_ages[usize::from(pool.id.0)];
                assert_eq!(k.agent_waiting_age(agent, pool.id), Some(age));
            }
        }
    }
    k.committed_slots()
        .iter()
        .filter(|s| s.key.agent == agents[0])
        .map(|s| s.action)
        .collect()
}

#[test]
fn shared_cooldown_preemption_and_retry_match_reference() {
    let _guard = DeterministicFpGuard::enter();
    for (priority, quota, capacity, x_wins) in [
        (4, false, 1, true),
        (2, false, 1, false),
        (4, true, 0, false),
        (4, true, 1, true),
    ] {
        let mut b = BrainBuilder::new(2, 1);
        let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
        let g = b.add_cooldown_group("swap");
        let a = b.add_action(
            "active",
            ActionDraft::new(ChannelId(0))
                .resources(ResourceMask(1))
                .cooldown_group(g)
                .cooldown(TickDelta(5)),
        );
        let mut x = ActionDraft::new(ChannelId(0))
            .priority(priority)
            .resources(ResourceMask(1));
        if quota {
            x = x.quota(
                b.add_quota_pool("limit", 1, QuotaKeying::Global),
                TickDelta(3),
            );
        }
        let x = b.add_action("replace", x);
        let sibling = b.add_action(
            "sibling",
            ActionDraft::new(ChannelId(1))
                .priority(3)
                .resources(ResourceMask(2))
                .cooldown_group(g),
        );
        for id in [a, x, sibling] {
            b.scope_action(root, id);
        }
        let actions = compare_external_rounds(
            &b.build().unwrap().brain,
            capacity,
            &[&[(1, a)], &[(1, x), (1, sibling)]],
        );
        assert_eq!(
            actions,
            if x_wins {
                vec![x.0]
            } else {
                vec![a.0, sibling.0]
            }
        );
    }
}

#[test]
fn independent_denied_dual_request_retries_after_other_channel_releases_p() {
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(2, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let [p, q, r] = ["P", "Q", "R"].map(|name| b.add_quota_pool(name, 1, QuotaKeying::Global));
    let ticks = TickDelta(5);
    let ch0 = ActionDraft::new(ChannelId(0));
    let a = b.add_action("hold p", ch0.clone().quota(p, ticks));
    let other = b.add_action("hold q", ch0.clone().quota(q, ticks));
    let pq = b.add_action("pq", ch0.clone().priority(4).quota_pools(p, q, ticks));
    let release = b.add_action("release", ch0.priority(1));
    let pr = b.add_action(
        "pr",
        ActionDraft::new(ChannelId(1))
            .priority(3)
            .quota_pools(p, r, ticks),
    );
    for id in [a, other, pq, release, pr] {
        b.scope_action(root, id);
    }
    let actions = compare_external_rounds(
        &b.build().unwrap().brain,
        3,
        &[&[(1, a), (2, other)], &[(1, pq), (1, pr), (1, release)]],
    );
    assert_eq!(actions, [release.0, pr.0]);
}
