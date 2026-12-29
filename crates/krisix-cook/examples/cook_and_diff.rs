//! End-to-end offline authoring, multi-error diagnostics, portable `CookedBundle`
//! round-trip, joint `KRISIXCP v2` checkpointing, and structural desync diffing.
//!
//! Run with:
//! ```sh
//! cargo run -p krisix-cook --all-features --example cook_and_diff
//! ```

use krisix::prelude::*;
use krisix::wire::{KRISIXCP_MAGIC, SectionFlags, SectionKind, SectionWriter, WireLimits};
use krisix::wire_codec::{CORE_SCHEMA_VERSION, encode_snapshot_payload, snapshot_payload_len};
use krisix_cook::prelude::*;
use krisix_crowd::prelude::*;
use krisix_crowd::wire_section::{crowd_state_payload_len, encode_crowd_state_payload};
use krisix_spatial::prelude::*;
use krisix_spatial::wire_section::{
    SPATIAL_SCHEMA_VERSION, encode_grid_checkpoint, grid_checkpoint_len,
};

struct FlatWorld(f32);

impl WorldView for FlatWorld {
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

struct FlatCrowd(f32);

impl CrowdWorldView for FlatCrowd {
    fn read_unit_input(
        &self,
        _unit: CrowdUnitId,
        _group: CrowdGroup,
        _input: InputKey,
    ) -> Result<NormalizedScore, CrowdError> {
        Ok(NormalizedScore::try_new(self.0)?)
    }
}

fn encode_joint_checkpoint(
    core_snap: &KrisixSnapshot<'_>,
    grid: &ChunkedGridField<'_>,
    crowd: &CrowdWorld<'_>,
) -> Result<Vec<u8>, Box<dyn core::error::Error>> {
    let payload_len = snapshot_payload_len(core_snap)?
        + grid_checkpoint_len(grid)?
        + crowd_state_payload_len(crowd)?;
    let total = SectionWriter::envelope_len(3, payload_len)?;
    let mut buf = vec![0u8; total];
    let mut writer = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 3)?;
    writer.push_with(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |out| encode_snapshot_payload(core_snap, out),
    )?;
    writer.push_with(
        SectionKind::SPATIAL_GRID,
        SPATIAL_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |out| encode_grid_checkpoint(grid, out),
    )?;
    writer.push_with(
        SectionKind::CROWD_STATE,
        CROWD_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |out| encode_crowd_state_payload(crowd, out),
    )?;
    let len = writer.finish()?.len();
    buf.truncate(len);
    Ok(buf)
}

fn main() -> Result<(), Box<dyn core::error::Error>> {
    let _fp = DeterministicFpGuard::enter();

    // 1. Author Core brain + Crowd config + Spatial grid config offline.
    let mut bb = BrainBuilder::new(1, 1);
    let root = bb.add_scope("skirmish", None, UnhandledCompletionPolicy::Stay);
    bb.name_channel(ChannelId(0), "movement");
    bb.name_resource_bit(0, "legs");
    bb.add_input_name(InputKey(0), "advance_score");
    let hold = bb.add_action(
        "hold_line",
        ActionDraft::new(ChannelId(0))
            .priority(10)
            .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
    );
    let advance = bb.add_action(
        "advance",
        ActionDraft::new(ChannelId(0))
            .resources(ResourceMask(1))
            .priority(20)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Step {
                    threshold: NormalizedScore::try_new(0.5)?,
                    below: NormalizedScore::ZERO,
                    above: NormalizedScore::ONE,
                },
            ),
    );
    bb.scope_action(root, hold);
    bb.scope_action(root, advance);
    assert!(bb.diagnose().is_empty());
    let built_brain = bb.build()?;

    let mut cb = CrowdConfigBuilder::new();
    let march = cb.add_action(
        "march",
        CrowdActionDraft::new()
            .priority(5)
            .consideration(InputKey(0), ResponseCurve::identity()),
    );
    let spear = cb.add_archetype("spearman");
    cb.archetype_action(spear, march);
    assert!(cb.diagnose().is_empty());
    let built_crowd = cb.build()?;

    let mut grid_cfg = GridConfig {
        chunks_x: 1,
        chunks_y: 1,
        chunk_size: 8,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        layer_params: [None; krisix_spatial::MAX_LAYERS],
        diffusion: 0.25,
        decay: 0.05,
        max_portals: 4,
        update_policy: UpdatePolicy::DirtyEvent,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 4,
    };
    grid_cfg.layer_params[0] = Some(krisix_spatial::LayerDiffusion {
        diffusion: 0.2,
        decay: 0.1,
    });
    grid_cfg.tile_pool_pages = grid_cfg.min_tile_pool_pages()? + 4;

    // 2. Cross-asset diagnostics + single-pass CookedBundle encode/decode.
    let extras = BundleExtras::new()
        .with_spatial_grid(&grid_cfg)
        .with_crowd_config(&built_crowd)
        .with_symbols(true);
    let diags = diagnose_bundle(&built_brain, &extras);
    assert!(!diags.has_errors());

    let bundle = cook_bundle(&built_brain, extras)?;
    let limits = WireLimits::default();
    let decode_opts =
        DecodeOptions::new().with_spatial(FieldLayoutSkew(0), grid_cfg.tile_pool_pages);
    let decoded = decode_bundle(bundle.as_bytes(), &limits, decode_opts)?;
    let names = decoded.symbols.as_ref().expect("requested debug symbols");
    assert_eq!(names.crowd_actions[&march.0.0], "march");
    println!(
        "cooked KRISIXBN v2 bundle: {} bytes (Core + SpatialGrid + CrowdConfig + DebugSymbols)",
        bundle.as_bytes().len(),
    );

    // 3. Run two peers that diverge by a single input and pinpoint every field via diff_checkpoints.
    let run_peer =
        |agent_score: f32, crowd_score: f32| -> Result<Vec<u8>, Box<dyn core::error::Error>> {
            let mut kernel = Kernel::new_owned(
                &decoded.brain,
                KernelConfig::for_brain(&decoded.brain, 8, 2),
            )?;
            kernel.spawn_agent(AgentId(1), PhaseSlot(0))?;
            let mut batch = kernel.alloc_batch_output(false);
            let mut trace = NoopTrace;
            kernel.tick_all(
                &FlatWorld(agent_score),
                Tick(0),
                8,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )?;
            let mut core_snap = kernel.alloc_snapshot();
            kernel.capture(&mut core_snap)?;

            let mut local_grid_cfg = decoded.spatial_grid.unwrap();
            local_grid_cfg.tile_pool_pages = local_grid_cfg.min_tile_pool_pages()? + 4;
            let grid = ChunkedGridField::new_owned(local_grid_cfg)?;

            let crowd_cfg = decoded.crowd_config.as_ref().unwrap();
            let mut crowd = CrowdWorld::new_owned(crowd_cfg, CrowdWorldConfig::new(16, 2, 2))?;
            crowd.spawn_unit(
                CrowdUnitId(1),
                CrowdGroup::Regiment(AgentId(1)),
                CrowdArchetypeId(0),
            )?;
            let mut c_out = crowd.alloc_batch_output(crowd.page_count());
            crowd.tick_all(&FlatCrowd(crowd_score), Tick(0), SimdMode::Auto, &mut c_out)?;

            encode_joint_checkpoint(&core_snap, &grid, &crowd)
        };

    let left_cp = run_peer(0.35, 0.40)?;
    let right_cp = run_peer(0.80, 0.40)?;

    // Provenance-bound diff_options() automatically hydrates Core names & grid coordinates.
    let diff_opts = decoded.diff_options()?;
    let report = diff_checkpoints(
        &left_cp,
        &right_cp,
        &limits,
        decoded.symbols.as_ref(),
        diff_opts,
    )?;
    assert!(!report.identical);
    println!("structural desync diff report:");
    println!("{report}");
    Ok(())
}
