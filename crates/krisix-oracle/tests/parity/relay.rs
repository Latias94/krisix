//! The receiver has only the producer's packet and the deterministic host input schedule.
use super::{wire_fixture as fixture, *};
use krisix::{
    brain::{SlotWrite, SlotWriteOp, TransitionTrigger},
    identity::SlotId,
    intent::{ActionFeedback, TaskStatus},
    scheduler::{AgentEvent, ExtensionMandatoryItem},
    snapshot::{KrisixSnapshot, SnapshotContract},
    tick::TickDelta,
    wire::{KRISIXCP_MAGIC, KRISIXDL_MAGIC, SectionKind, WireLimits},
    wire_codec::{apply_core_delta_into, decode_snapshot_payload_into},
};
use krisix_cook::{BundleExtras, DecodeOptions, DecodedBundle, cook_bundle, decode_bundle};
use krisix_htn::{
    FactKey, FactValue, PlanOutcome,
    domain::TaskId,
    planner::{HtnPlanner, StepCommitOutcome},
    wire_section::{decode_htn_planner_set_into, encode_htn_planner_set, htn_planner_set_len},
};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, FloorPortal, GridConfig, GridSnapshot},
    wire_section::{
        decode_eqs_checkpoint_into, decode_graph_checkpoint_into, encode_eqs_checkpoint,
        encode_graph_checkpoint, eqs_checkpoint_len, graph_checkpoint_len,
        prepare_grid_delta_restore, prepare_grid_wire_restore, publish_grid_delta_restore,
        publish_grid_wire_restore,
    },
};
use std::{collections::BTreeMap, fs, path::Path};

const FILES: [&str; 3] = [
    "bundle.krisixbn",
    "checkpoint_t12.krisixcp",
    "delta_t12_to_t16.krisixdl",
];
const KEYS: [&str; 7] = ["core", "grid", "graph", "eqs", "htn_1", "htn_2", "htn_3"];
const PAGES: usize = 256;
const AGENTS: [AgentId; 3] = [AgentId(1), AgentId(2), AgentId(3)];

type Manifest = BTreeMap<String, blake3::Hash>;
pub(super) struct Packet {
    files: [Vec<u8>; 3],
    manifest: Manifest,
}

impl Packet {
    pub(super) fn read(dir: &Path) -> Self {
        let mut manifest = Manifest::new();
        for line in fs::read_to_string(dir.join("manifest.txt"))
            .unwrap()
            .lines()
        {
            let (key, hex) = line.split_once('=').unwrap();
            let hash = blake3::Hash::from_hex(hex).unwrap();
            assert!(
                manifest.insert(key.to_owned(), hash).is_none(),
                "duplicate {key}"
            );
        }
        Self {
            files: FILES.map(|name| fs::read(dir.join(name)).unwrap()),
            manifest,
        }
    }

    pub(super) fn write(&self, dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        for (name, bytes) in FILES.into_iter().zip(&self.files) {
            fs::write(dir.join(name), bytes).unwrap();
        }
        let lines: String = self
            .manifest
            .iter()
            .map(|(key, hash)| format!("{key}={hash}\n"))
            .collect();
        fs::write(dir.join("manifest.txt"), lines).unwrap();
    }

    pub(super) fn produce() -> Self {
        let (mut builder, idle, combat) = fixture::rich_core_builder();
        builder.add_transition(
            combat,
            idle,
            1,
            10,
            TransitionTrigger::OnEvent(7),
            &[SlotWrite {
                persistent: true,
                slot_index: 0,
                op: SlotWriteOp::AddInt(1),
            }],
        );
        let brain = builder.build().unwrap();
        let domain = fixture::build_rich_htn_domain();
        let config = GridConfig {
            chunk_size: 4,
            chunks_x: 4,
            chunks_y: 4,
            floors: 2,
            layers: 2,
            origin_chunk_x: 0,
            origin_chunk_y: 0,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.55,
            decay: 0.05,
            layout_skew: FieldLayoutSkew(0),
            max_portals: 2,
            tile_pool_pages: PAGES,
        };
        let bundle = cook_bundle(
            &brain,
            BundleExtras::new()
                .with_spatial_grid(&config)
                .with_htn_domain(&domain)
                .with_symbols(true),
        )
        .unwrap()
        .0;
        let assets = decode(&bundle, FieldLayoutSkew(0));
        let mut world = World::new(&assets);
        world.seed();
        world.advance(0..12, SimdMode::Auto);
        let t12 = world.digests();
        let base = world.snapshot();
        let mut tiles = world.grid.alloc_snapshot().unwrap();
        world.grid.capture_with_digest(&mut tiles).unwrap();
        let checkpoint = world.encode(&base, None);
        let leases: Vec<_> = world.core.active_leases().collect();
        let slot = world.core.agent_persistent_slot(AgentId(2), 0);
        world.advance(12..16, SimdMode::Auto);
        assert_ne!(slot, world.core.agent_persistent_slot(AgentId(2), 0));
        assert_ne!(leases, world.core.active_leases().collect::<Vec<_>>());
        let t16 = world.digests();
        let delta = world.encode(&world.snapshot(), Some((&base, &tiles)));
        world.grid.try_recycle(&mut tiles).unwrap();
        world.advance(16..66, SimdMode::Auto);
        let t66 = world.digests();
        let files = [bundle, checkpoint, delta];
        let mut manifest = Manifest::new();
        for (name, bytes) in FILES.into_iter().zip(&files) {
            manifest.insert(name.to_owned(), blake3::hash(bytes));
        }
        for (i, name) in KEYS.into_iter().enumerate() {
            assert_ne!(t12[i], t16[i], "unchanged {name} in delta");
            assert_ne!(t16[i], t66[i], "unchanged {name} after continuation");
            for (tick, digests) in [(12, &t12), (16, &t16), (66, &t66)] {
                manifest.insert(format!("t{tick}.{name}"), digests[i].into());
            }
        }
        Self { files, manifest }
    }

    pub(super) fn verify(&self, modes: &[SimdMode]) {
        assert_eq!(self.manifest.len(), FILES.len() + 3 * KEYS.len());
        for (name, bytes) in FILES.into_iter().zip(&self.files) {
            assert_eq!(blake3::hash(bytes), self.manifest[name], "{name}");
        }
        let [bundle, checkpoint, delta] = &self.files;
        let assets = decode(bundle, FieldLayoutSkew(7));
        for &mode in modes {
            let mut world = World::new(&assets);
            for tick in [12, 16, 66] {
                match tick {
                    12 => world.restore(checkpoint, None),
                    16 => world.restore(delta, Some(&world.snapshot())),
                    _ => world.advance(16..66, mode),
                }
                for (name, digest) in KEYS.into_iter().zip(world.digests()) {
                    let key = format!("t{tick}.{name}");
                    assert_eq!(&digest, self.manifest[&key].as_bytes(), "{mode:?} {key}");
                }
            }
            eprintln!(
                "{mode:?} ({:?}): all 21 state digests matched",
                SimdLevel::resolve(mode)
            );
        }
    }
}

fn decode(bytes: &[u8], skew: FieldLayoutSkew) -> DecodedBundle {
    let assets = decode_bundle(
        bytes,
        &WireLimits::default(),
        DecodeOptions::new().with_spatial(skew, PAGES),
    )
    .unwrap();
    assert!(assets.symbols.is_some());
    assert_eq!(assets.spatial_grid.unwrap().layout_skew, skew);
    assets
}

struct World<'a> {
    core: Kernel<'a, 'static>,
    grid: ChunkedGridField<'static>,
    graph: TacticalGraphField<'static>,
    eqs: EqsPool<'static>,
    planners: [HtnPlanner<'a, 'static>; 3],
}

impl<'a> World<'a> {
    fn new(assets: &'a DecodedBundle) -> Self {
        let domain = assets.htn_domain.as_ref().unwrap();
        let nodes = [1, 2, 3].map(|s| TargetKey::Slot(SlotId(s)));
        let weights = [0.8, 0.8, 0.5, 0.5].map(|v| NormalizedScore::try_new(v).unwrap());
        let graph = TacticalGraphField::new_owned(
            GraphConfig {
                layers: 2,
                update_policy: UpdatePolicy::EveryTick,
                diffusion: 0.4,
                decay: 0.05,
            },
            &nodes,
            &[0, 1, 3, 4],
            &[1, 0, 2, 1],
            &weights,
        )
        .unwrap();
        Self {
            core: Kernel::new_owned(&assets.brain, KernelConfig::for_brain(&assets.brain, 3, 8))
                .unwrap(),
            grid: ChunkedGridField::new_owned(assets.spatial_grid.unwrap()).unwrap(),
            graph,
            eqs: EqsPool::new_owned(3, 2).unwrap(),
            planners: AGENTS.map(|id| HtnPlanner::new_owned(domain, fixture::LIMITS, id).unwrap()),
        }
    }

    fn seed(&mut self) {
        for id in AGENTS {
            self.core.spawn_agent(id, PhaseSlot(id.0 as u32)).unwrap();
        }
        for floor in 0..2 {
            self.grid
                .set_wall(self.grid.local_to_cell(floor, 2, 3).unwrap(), true)
                .unwrap();
            self.grid
                .add_portal(FloorPortal {
                    from: self.grid.local_to_cell(floor, 1, 1).unwrap(),
                    to: self.grid.local_to_cell(1 - floor, 1, 1).unwrap(),
                    weight: NormalizedScore::try_new(0.75).unwrap(),
                })
                .unwrap();
        }
        self.graph
            .set_node_value(0, 0, UtilityValue::try_new(6.5).unwrap())
            .unwrap();
    }

    fn advance(&mut self, ticks: core::ops::Range<u64>, mode: SimdMode) {
        let mut batch = self.core.alloc_batch_output(false);
        for t in ticks {
            let now = Tick(t);
            if t % 6 == 2 {
                self.core
                    .push_event(AgentEvent {
                        agent: AgentId(2),
                        event_code: 7,
                    })
                    .unwrap();
            }
            if t % 4 == 0 {
                let cell = self.grid.local_to_cell(0, 1, 1).unwrap();
                self.grid
                    .splat_stamp(0, cell, 0, UtilityValue::try_new(1.25).unwrap())
                    .unwrap();
            }
            self.grid.step_slice(now, u32::MAX, mode).unwrap();
            self.graph.step_slice(now, 3).unwrap();
            let agent = AGENTS[(t % 3) as usize];
            self.eqs.cancel_agent_queries(agent);
            self.eqs
                .submit(
                    EqsRequest {
                        agent,
                        top_k: 2,
                        timeout: TickDelta(8),
                        restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                    },
                    self.graph.source_stamp(),
                    now,
                )
                .unwrap();
            let mut wakes = [ExtensionMandatoryItem { agent, tag: 0 }; 3];
            let graph = &self.graph;
            let (_, n) = self
                .eqs
                .step_queries(
                    now,
                    5,
                    graph,
                    |_, target| graph.sample_target(0, target).map(|s| s.value),
                    &mut wakes,
                )
                .unwrap();
            for &wake in &wakes[..n] {
                self.core.push_extension_mandatory(wake).unwrap();
            }
            for p in &mut self.planners {
                plan_step(p, &mut self.core, now);
            }
            let plan = self
                .core
                .plan_tick(&fixture::StaticWorld, now, 3, &mut NoopTrace, None)
                .unwrap();
            self.core
                .run_batch(
                    &plan,
                    0..plan.work_count,
                    &fixture::StaticWorld,
                    mode,
                    ScoringMode::Pruned,
                    &mut batch,
                )
                .unwrap();
            let batches = core::slice::from_ref(&batch);
            let prepared = self.core.prepare_commit(&plan, batches).unwrap();
            let htn = self.planners.each_ref().map(|p| {
                let outcome = if let Some(key) = p.active_step_key() {
                    StepCommitOutcome::StepCompleted(key)
                } else if let Some(step) = p.current_step() {
                    let action = &self.core.brain().actions()[usize::from(step.action.0)];
                    let verdict = self
                        .core
                        .prepared_verdict(&prepared, p.agent(), action.channel)
                        .unwrap();
                    if let Some(key) = verdict.and_then(|v| {
                        (v.accepted && (v.action, v.target) == (step.action, step.target))
                            .then_some(v.feedback_key)
                            .flatten()
                    }) {
                        StepCommitOutcome::AcceptedInFlight(key)
                    } else {
                        StepCommitOutcome::Rejected
                    }
                } else {
                    StepCommitOutcome::None
                };
                p.prepare_commit(now, outcome).unwrap()
            });
            // Snapshot t+1 includes spatial work completed at t, before any t+1 inputs.
            let grid = self.grid.prepare_commit(Tick(t + 1)).unwrap();
            let graph = self.graph.prepare_commit(Tick(t + 1)).unwrap();
            self.core
                .publish_commit(prepared, batches, &mut NoopTrace, None);
            for (p, token) in self.planners.iter_mut().zip(htn) {
                p.publish_commit(token);
            }
            self.grid.publish_commit(grid);
            self.graph.publish_commit(graph);
        }
    }

    fn digests(&self) -> [[u8; 32]; 7] {
        assert!(self.core.live_leases() > 0);
        assert!(
            AGENTS
                .iter()
                .any(|&id| self.core.active_execution(id, ChannelId(1)).is_some())
        );
        let [a, b, c] = self.planners.each_ref().map(HtnPlanner::canonical_digest);
        [
            self.core.canonical_digest(),
            self.grid.canonical_digest(),
            self.graph.canonical_digest(),
            self.eqs.canonical_digest(),
            a,
            b,
            c,
        ]
    }

    fn snapshot(&self) -> KrisixSnapshot<'static> {
        let mut snap = self.core.alloc_snapshot().unwrap();
        self.core.capture(&mut snap).unwrap();
        snap
    }

    fn encode(
        &self,
        core: &KrisixSnapshot<'_>,
        base: Option<(&KrisixSnapshot<'_>, &GridSnapshot<'_>)>,
    ) -> Vec<u8> {
        let magic = if base.is_some() {
            KRISIXDL_MAGIC
        } else {
            KRISIXCP_MAGIC
        };
        let (core, grid) = fixture::core_grid_payloads(core, &self.grid, base);
        let mut graph = self.graph.alloc_snapshot();
        self.graph.capture(&mut graph).unwrap();
        let mut g = vec![0; graph_checkpoint_len(&graph).unwrap()];
        encode_graph_checkpoint(&graph, &mut g).unwrap();
        let mut eqs = self.eqs.alloc_snapshot();
        self.eqs.capture(&mut eqs).unwrap();
        let mut e = vec![0; eqs_checkpoint_len(&eqs).unwrap()];
        encode_eqs_checkpoint(&eqs, &mut e).unwrap();
        let snaps = self.planners.each_ref().map(|p| {
            let mut s = p.alloc_snapshot();
            p.capture(&mut s).unwrap();
            s
        });
        let mut h = vec![0; htn_planner_set_len(&snaps.each_ref()).unwrap()];
        encode_htn_planner_set(&snaps.each_ref(), &mut h).unwrap();
        fixture::envelope(
            magic,
            &[
                (SectionKind::CORE, &core),
                (SectionKind::SPATIAL_GRID, &grid),
                (SectionKind::SPATIAL_GRAPH, &g),
                (SectionKind::SPATIAL_EQS, &e),
                (SectionKind::HTN_PLANNER_SET, &h),
            ],
        )
    }

    fn restore(&mut self, bytes: &[u8], base: Option<&KrisixSnapshot<'_>>) {
        let magic = if base.is_some() {
            KRISIXDL_MAGIC
        } else {
            KRISIXCP_MAGIC
        };
        let view = fixture::parse(bytes, magic, 5);
        let section = |kind| view.section(kind).unwrap();
        let mut core = self.core.alloc_snapshot().unwrap();
        let mut graph = self.graph.alloc_snapshot();
        let mut eqs = self.eqs.alloc_snapshot();
        let mut snaps = self.planners.each_ref().map(HtnPlanner::alloc_snapshot);
        if let Some(base) = base {
            apply_core_delta_into(base, section(SectionKind::CORE), &mut core).unwrap();
        } else {
            decode_snapshot_payload_into(section(SectionKind::CORE), &mut core).unwrap();
        }
        decode_graph_checkpoint_into(section(SectionKind::SPATIAL_GRAPH), &mut graph).unwrap();
        decode_eqs_checkpoint_into(section(SectionKind::SPATIAL_EQS), &mut eqs).unwrap();
        assert_eq!(
            decode_htn_planner_set_into(
                section(SectionKind::HTN_PLANNER_SET),
                &mut snaps.each_mut()
            ),
            Ok(AGENTS.len())
        );

        let pk = self.core.prepare_restore(&core).unwrap();
        let pg = self.graph.prepare_restore(&graph).unwrap();
        let pe = self.eqs.prepare_restore(&eqs).unwrap();
        let ph: [_; 3] =
            core::array::from_fn(|i| self.planners[i].prepare_restore(&snaps[i]).unwrap());
        // Prepare the last participant before publishing any of the seven states.
        let payload = section(SectionKind::SPATIAL_GRID);
        if base.is_some() {
            let token = prepare_grid_delta_restore(&self.grid, payload).unwrap();
            publish_grid_delta_restore(&mut self.grid, token);
        } else {
            let token = prepare_grid_wire_restore(&self.grid, payload).unwrap();
            publish_grid_wire_restore(&mut self.grid, token);
        }
        self.core.publish_restore(pk);
        self.graph.publish_restore(pg);
        self.eqs.publish_restore(pe);
        for (p, token) in self.planners.iter_mut().zip(ph) {
            p.publish_restore(token);
        }
    }
}

// Each agent has a distinct cover target, ammo count and search budget. The host
// completes accepted steps on the next tick using only checkpointed execution IDs.
fn plan_step(p: &mut HtnPlanner<'_, '_>, kernel: &mut Kernel<'_, '_>, now: Tick) {
    let id = p.agent().0;
    if !p.is_search_active() && !p.has_staged_plan() && p.current_step().is_none() {
        if p.is_awaiting_pause_continuation() {
            p.begin_resume_pause(now, TickDelta(10)).unwrap();
        } else {
            p.set_fact(FactKey(1), FactValue::Integer((now.0 + id + 3) as i32))
                .unwrap();
            p.set_fact(
                FactKey(3),
                FactValue::Target(TargetKey::Slot(SlotId(id as u32))),
            )
            .unwrap();
            p.begin_plan(TaskId(0), now, TickDelta(10), false).unwrap();
        }
    }
    if p.is_search_active() {
        let (outcome, _) = p.step_plan(now, id as u32);
        assert!(
            matches!(
                outcome,
                PlanOutcome::BudgetExhausted | PlanOutcome::Ready | PlanOutcome::Pending
            ),
            "{outcome:?}"
        );
    }

    if let Some(step) = p.current_step() {
        let action = &kernel.brain().actions()[usize::from(step.action.0)];
        if let Some(key) = p.active_step_key() {
            let exec = kernel.active_execution(p.agent(), action.channel).unwrap();
            assert_eq!((exec.action, exec.target), (step.action, step.target));
            assert_eq!(exec.feedback_key(p.agent(), action.channel), key);
            kernel
                .push_feedback(ActionFeedback {
                    key,
                    status: TaskStatus::Success,
                })
                .unwrap();
        } else {
            let proposal = p
                .propose_current_step(action, UtilityValue::try_new(2.0).unwrap(), false)
                .unwrap()
                .unwrap();
            kernel.push_external_proposal(proposal).unwrap();
        }
    }
}
