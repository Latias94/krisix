//! Joint tick, snapshot and wire operations shared by the relay and stateful oracle.
#![forbid(unsafe_code)]

use super::wire_fixture as fixture;
use krisix::{
    brain::{SlotWrite, SlotWriteOp, TransitionTrigger},
    iaus::ScoringMode,
    identity::{AgentId, PhaseSlot, SlotId, TargetKey},
    intent::{ActionFeedback, TaskStatus},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
    snapshot::{KrisixSnapshot, SnapshotContract},
    tick::{Tick, TickDelta},
    wire::{KRISIXCP_MAGIC, KRISIXDL_MAGIC, SectionKind, WireLimits},
    wire_codec::{apply_core_delta_into, decode_snapshot_payload_into},
    world::NoopTrace,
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
    eqs::EqsPool,
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, FloorPortal, GridConfig, GridSnapshot},
    wire_section::{
        decode_eqs_checkpoint_into, decode_graph_checkpoint_into, encode_eqs_checkpoint,
        encode_graph_checkpoint, eqs_checkpoint_len, graph_checkpoint_len,
        prepare_grid_delta_restore, prepare_grid_wire_restore, publish_grid_delta_restore,
        publish_grid_wire_restore,
    },
};
use verim::simd::SimdMode;

pub(crate) const AGENTS: [AgentId; 3] = [AgentId(1), AgentId(2), AgentId(3)];

pub(crate) fn bundle(chunks: u16, pages: usize) -> Vec<u8> {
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
        chunks_x: chunks,
        chunks_y: chunks,
        floors: 2,
        layers: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.55,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: pages,
    };
    cook_bundle(
        &brain,
        BundleExtras::new()
            .with_spatial_grid(&config)
            .with_htn_domain(&domain)
            .with_symbols(true),
    )
    .unwrap()
    .0
}

pub(crate) fn decode(bytes: &[u8], skew: FieldLayoutSkew, pages: usize) -> DecodedBundle {
    let assets = decode_bundle(
        bytes,
        &WireLimits::default(),
        DecodeOptions::new().with_spatial(skew, pages),
    )
    .unwrap();
    assert!(assets.symbols.is_some());
    assert_eq!(assets.spatial_grid.unwrap().layout_skew, skew);
    assets
}

pub(crate) struct World<'a> {
    pub(crate) core: Kernel<'a, 'static>,
    pub(crate) grid: ChunkedGridField<'static>,
    pub(crate) graph: TacticalGraphField<'static>,
    pub(crate) eqs: EqsPool<'static>,
    pub(crate) planners: [HtnPlanner<'a, 'static>; 3],
}

impl<'a> World<'a> {
    pub(crate) fn new(assets: &'a DecodedBundle, max_agents: usize, max_leases: usize) -> Self {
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
            core: Kernel::new_owned(
                &assets.brain,
                KernelConfig::for_brain(&assets.brain, max_agents, max_leases),
            )
            .unwrap(),
            grid: ChunkedGridField::new_owned(assets.spatial_grid.unwrap()).unwrap(),
            graph,
            eqs: EqsPool::new_owned(3, 2).unwrap(),
            planners: AGENTS.map(|id| HtnPlanner::new_owned(domain, fixture::LIMITS, id).unwrap()),
        }
    }

    pub(crate) fn seed(&mut self) {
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

    pub(crate) fn step_queries(&mut self, now: Tick, budget: u32) {
        let mut wakes = [ExtensionMandatoryItem::default(); 3];
        let graph = &self.graph;
        let (_, n) = self
            .eqs
            .step_queries(
                now,
                budget,
                graph,
                |_, target| graph.sample_target(0, target).map(|s| s.value),
                &mut wakes,
            )
            .unwrap();
        for &wake in &wakes[..n] {
            self.core.push_extension_mandatory(wake).unwrap();
        }
    }

    pub(crate) fn commit_tick(
        &mut self,
        now: Tick,
        mode: SimdMode,
        optional_budget: u32,
        plan_budgets: [u32; 3],
        batch: &mut BatchOutput<'_>,
    ) {
        for (p, budget) in self.planners.iter_mut().zip(plan_budgets) {
            plan_step(p, &mut self.core, now, budget);
        }
        let plan = self
            .core
            .plan_tick(
                &fixture::StaticWorld,
                now,
                optional_budget,
                &mut NoopTrace,
                None,
            )
            .unwrap();
        self.core
            .run_batch(
                &plan,
                0..plan.work_count,
                &fixture::StaticWorld,
                mode,
                ScoringMode::Pruned,
                batch,
            )
            .unwrap();
        let batches = core::slice::from_ref(batch);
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
        let grid = self.grid.prepare_commit(Tick(now.0 + 1)).unwrap();
        let graph = self.graph.prepare_commit(Tick(now.0 + 1)).unwrap();
        self.core
            .publish_commit(prepared, batches, &mut NoopTrace, None);
        for (p, token) in self.planners.iter_mut().zip(htn) {
            p.publish_commit(token);
        }
        self.grid.publish_commit(grid);
        self.graph.publish_commit(graph);
    }

    pub(crate) fn digests(&self) -> [[u8; 32]; 7] {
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

    pub(crate) fn snapshot(&self) -> KrisixSnapshot<'static> {
        let mut snap = self.core.alloc_snapshot().unwrap();
        self.core.capture(&mut snap).unwrap();
        snap
    }

    pub(crate) fn encode(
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

    pub(crate) fn restore(&mut self, bytes: &[u8], base: Option<&KrisixSnapshot<'_>>) {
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
fn plan_step(p: &mut HtnPlanner<'_, '_>, kernel: &mut Kernel<'_, '_>, now: Tick, budget: u32) {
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
        let (outcome, _) = p.step_plan(now, budget);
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
