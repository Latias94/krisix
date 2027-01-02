//! Freeze host decisions, including exact feedback keys, before rewinding each window.
#![forbid(unsafe_code)]

use super::integrated_world::{World, bundle, decode};
use krisix::{
    identity::{AgentId, ChannelId, PhaseSlot},
    intent::{ActionFeedback, TaskStatus},
    pipeline::BatchOutput,
    scheduler::{AgentEvent, AgentInvalidation},
    score::UtilityValue,
    tick::{Tick, TickDelta},
};
use krisix_oracle::adapter::SplitMix64;
use krisix_spatial::{
    EqsQueryId, FieldLayoutSkew,
    eqs::{EqsRequest, EqsRestartPolicy},
    reservation::propose_reservation_from_eqs,
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

// Two floors, two layers, four chunks each. Only enough pages for the live
// front/back and one fully diverged snapshot. Two portals per layer follow the cells.
const PAGES: usize = 2 * 2 * 4 * 2 * 2;
const CELLS: u32 = 2 * 2 * 8 * 8;
const WINDOW: u64 = 10;
type Handles = [Option<EqsQueryId>; 3];

#[derive(Clone, Copy)]
enum HostInput {
    Spawn(AgentId),
    Despawn(AgentId),
    Sleep(AgentId, bool),
    Event(AgentId),
    Feedback(ActionFeedback),
    Invalidate(AgentInvalidation),
}

#[derive(Clone, Copy)]
enum GridEdit {
    Splat,
    Wall(bool),
    Shift(i32),
    None,
}

struct Frame {
    now: Tick,
    host: HostInput,
    edit: GridEdit,
    floor: usize,
    row: usize,
    col: usize,
    value: UtilityValue,
    grid_budget: u32,
    node: usize,
    graph_budget: u32,
    query_slot: usize,
    resubmit: bool,
    query_budget: u32,
    plan_budgets: [u32; 3],
    optional_budget: u32,
}

impl Frame {
    fn draw(world: &World<'_>, rng: &mut SplitMix64, now: Tick) -> Self {
        // Planners own 1..=3, queries belong to 4..=6 and 9..=12 churn.
        let agent = AgentId(4 + rng.next_u64() % 5);
        let channel = ChannelId(rng.next_usize(2) as u8);
        let host = match rng.next_usize(6) {
            0 => {
                let guest = AgentId(9 + rng.next_u64() % 4);
                if world.core.contains_agent(guest) {
                    HostInput::Despawn(guest)
                } else {
                    HostInput::Spawn(guest)
                }
            }
            1 => HostInput::Sleep(agent, !world.core.is_agent_sleeping(agent).unwrap()),
            2 => HostInput::Invalidate(AgentInvalidation {
                agent,
                channel: Some(channel),
            }),
            3 | 4 => world.core.active_execution(agent, channel).map_or(
                HostInput::Event(agent),
                |exec| {
                    HostInput::Feedback(ActionFeedback {
                        key: exec.feedback_key(agent, channel),
                        status: [TaskStatus::Success, TaskStatus::Failure][rng.next_usize(2)],
                    })
                },
            ),
            _ => HostInput::Event(agent),
        };
        let edit = match rng.next_usize(6) {
            0 => GridEdit::Splat,
            1 => GridEdit::Wall(rng.next_usize(2) == 0),
            // Both origins include the portal endpoints in chunk (0, 0).
            2 => GridEdit::Shift(if world.grid.origin_chunk().0 == 0 {
                -1
            } else {
                1
            }),
            _ => GridEdit::None,
        };
        Self {
            now,
            host,
            edit,
            floor: rng.next_usize(2),
            row: rng.next_usize(8),
            col: rng.next_usize(8),
            value: UtilityValue::try_new(1.0 + rng.next_score()).unwrap(),
            grid_budget: [19, 73, CELLS + 1, u32::MAX][rng.next_usize(4)],
            node: rng.next_usize(5),
            graph_budget: rng.next_usize(10) as u32,
            query_slot: rng.next_usize(3),
            resubmit: rng.next_usize(4) != 0,
            query_budget: rng.next_usize(10) as u32,
            plan_budgets: core::array::from_fn(|_| 1 + rng.next_usize(3) as u32),
            optional_budget: rng.next_usize(13) as u32,
        }
    }

    fn apply_host(&self, w: &mut World<'_>) {
        let core = &mut w.core;
        match self.host {
            HostInput::Spawn(id) => core.spawn_agent(id, PhaseSlot(self.now.0 as u32)).unwrap(),
            HostInput::Despawn(id) => {
                core.despawn_agent(id).unwrap();
                assert!(!core.contains_agent(id));
                assert!(core.active_leases().all(|l| l.owner.agent != id));
            }
            HostInput::Sleep(id, sleep) => {
                core.set_agent_sleep(id, sleep).unwrap();
                assert_eq!(core.is_agent_sleeping(id), Some(sleep));
            }
            HostInput::Event(agent) => core
                .push_event(AgentEvent {
                    agent,
                    event_code: 7,
                })
                .unwrap(),
            HostInput::Feedback(f) => {
                core.validate_feedback(f).unwrap();
                core.push_feedback(f).unwrap();
            }
            HostInput::Invalidate(inv) => core.push_invalidation(inv).unwrap(),
        }
    }

    fn advance(
        &self,
        w: &mut World<'_>,
        handles: &mut Handles,
        batch: &mut BatchOutput<'_>,
        mode: SimdMode,
    ) -> bool {
        self.apply_host(w);
        let grid = &mut w.grid;
        let cell = grid.local_to_cell(self.floor, self.row, self.col).unwrap();
        match self.edit {
            GridEdit::Splat => grid.splat_stamp(0, cell, 2, self.value).unwrap(),
            GridEdit::Wall(block) => grid.set_wall(cell, block).unwrap(),
            GridEdit::Shift(dx) => grid.shift_origin(dx, 0).unwrap(),
            GridEdit::None => {}
        }
        let work = grid.step_slice(self.now, self.grid_budget, mode).unwrap();
        assert!(work <= self.grid_budget);
        if self.node < w.graph.node_count() {
            w.graph.set_node_value(0, self.node, self.value).unwrap();
        }
        w.graph.step_slice(self.now, self.graph_budget).unwrap();
        let agent = AgentId(4 + self.query_slot as u64);
        let handle = &mut handles[self.query_slot];
        assert_eq!(
            w.eqs.cancel_agent_queries(agent),
            usize::from(handle.take().is_some())
        );
        let stamp = w.graph.source_stamp();
        if self.resubmit {
            *handle = Some(
                w.eqs
                    .submit(
                        EqsRequest {
                            query_tag: 0,
                            generator: Default::default(),
                            agent,
                            top_k: 2,
                            timeout: TickDelta(5),
                            restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                        },
                        stamp,
                        self.now,
                    )
                    .unwrap(),
            );
        }
        w.step_queries(self.now, self.query_budget);
        let mut proposed = false;
        for (slot, handle) in handles.iter().enumerate() {
            let Some(id) = *handle else { continue };
            let owner = AgentId(4 + slot as u64);
            let incumbent = w.core.active_execution(owner, ChannelId(0));
            if let Some(proposal) = propose_reservation_from_eqs(
                &w.eqs,
                id,
                self.now,
                stamp,
                owner,
                &w.core.brain().actions()[0],
                krisix::brain::QuotaKeying::ByTargetSlot,
                |s| incumbent.is_some_and(|e| e.target == s),
                |target| w.graph.sample_target(0, target).is_some(),
            )
            .unwrap()
            {
                w.core.push_external_proposal(proposal).unwrap();
                proposed = true;
            }
        }
        w.commit_tick(
            self.now,
            mode,
            self.optional_budget,
            self.plan_budgets,
            batch,
        );
        check_laws(w);
        proposed
    }
}

fn check_laws(w: &World<'_>) {
    let grid = &w.grid;
    assert_eq!(
        grid.allocated_pages() + grid.free_pages(),
        grid.total_pages()
    );
    let core = &w.core;
    assert!((8..=12).contains(&core.live_agent_ids().len()));
    assert!(core.live_leases() <= core.config().max_leases);
    let mut owners = 0;
    for agent in core.live_agent_ids() {
        for channel in [ChannelId(0), ChannelId(1)] {
            let Some(exec) = core.active_execution(agent, channel) else {
                continue;
            };
            let action = &core.brain().actions()[usize::from(exec.action.0)];
            assert!(
                exec.lease_ids[action.quota_bindings.len()..]
                    .iter()
                    .all(|&id| id == 0)
            );
            for (j, pool) in action.quota_bindings.iter().enumerate() {
                let lease = core
                    .active_leases()
                    .find(|l| l.lease_id == exec.lease_ids[j])
                    .unwrap();
                assert!(lease.active && lease.lease_id != 0);
                assert_eq!(lease.owner, exec.feedback_key(agent, channel));
                assert_eq!(lease.key.pool, pool);
                assert_eq!(exec.target, lease.key.target);
                assert_eq!(core.active_lease_count(lease.key), 1);
                owners += 1;
            }
        }
    }
    assert_eq!(owners, core.live_leases());
    assert_eq!(owners, core.active_leases().len());
}

#[test]
fn five_subsystem_stateful_sequence_fuzz_with_deltas_and_rollbacks() {
    let _guard = DeterministicFpGuard::enter();
    let assets = decode(&bundle(2, PAGES), FieldLayoutSkew(3), PAGES);
    for seed in [0, 0x1234_5678, 0xc0ff_ee42, u64::MAX] {
        let mut rng = SplitMix64::new(seed);
        let mut w = World::new(&assets, 12, 3);
        w.seed();
        for id in 4..=8 {
            w.core
                .spawn_agent(AgentId(id), PhaseSlot(id as u32))
                .unwrap();
        }
        let mut batch = w.core.alloc_batch_output(false);
        let mut tiles = w.grid.alloc_snapshot();
        let mut handles = [None; 3];
        let mut saw_portal = false;
        let mut saw_reservation = false;
        let mut saw_in_flight = [false; 3];
        for start in (0..80).step_by(WINDOW as usize) {
            let before = w.digests();
            let base = w.snapshot();
            w.grid.capture_with_digest(&mut tiles).unwrap();
            let cp = w.encode(&base, None);
            let mut replay_handles = handles;
            let mut history = Vec::with_capacity(WINDOW as usize);
            for t in start..start + WINDOW {
                let frame = Frame::draw(&w, &mut rng, Tick(t));
                saw_reservation |= frame.advance(&mut w, &mut handles, &mut batch, SimdMode::Auto);
                saw_portal |= w.grid.portal_cursor() != 0;
                for (seen, p) in saw_in_flight.iter_mut().zip(&w.planners) {
                    *seen |= p.active_step_key().is_some();
                }
                history.push((frame, w.digests()));
            }
            let delta = w.encode(&w.snapshot(), Some((&base, &tiles)));
            w.grid.recycle(&mut tiles).unwrap();
            assert_eq!(w.grid.retained_snapshot_pages(), 0);
            w.restore(&cp, None);
            check_laws(&w);
            assert_eq!(w.digests(), before, "seed={seed} checkpoint={start}");
            for (frame, expected) in &history {
                frame.advance(&mut w, &mut replay_handles, &mut batch, SimdMode::Scalar4);
                assert_eq!(w.grid.retained_snapshot_pages(), 0);
                assert_eq!(w.digests(), *expected, "seed={seed} replay={:?}", frame.now);
            }
            assert_eq!(replay_handles, handles);
            // Continue the next window from decoded delta state, including sliced work.
            w.restore(&cp, None);
            w.restore(&delta, Some(&base));
            check_laws(&w);
            assert_eq!(w.grid.retained_snapshot_pages(), 0);
            assert_eq!(
                w.digests(),
                history.last().unwrap().1,
                "seed={seed} delta from {start}"
            );
        }
        assert!(saw_portal, "seed={seed}");
        assert!(saw_reservation, "seed={seed}");
        assert_eq!(saw_in_flight, [true; 3], "seed={seed}");
    }
}
