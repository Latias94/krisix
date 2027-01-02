//! Task D. One reactive decision per agent per tick, with interruptions and recovery.
use bonsai_bt::{
    Action, BT, Event, Failure, Running, Select, Sequence, Success, UpdateArgs, WaitForever, While,
};
use krisix::{
    brain::{CompareOp, CompiledBrain, InputSource, ResponseCurve, TransitionTrigger},
    error::KrisixError,
    identity::{ActionId, AgentId, InputKey, TargetKey},
    intent::UnhandledCompletionPolicy::Stay,
    score::{NormalizedScore, UtilityValue},
    tick::TickDelta,
    world::WorldView,
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};

use super::{CHANNEL, Population, Samples, agent, counted};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Act {
    Attack,
    Guard,
    Patrol,
    Heal,
}
use Act::*;

#[derive(Clone, Copy, Default)]
struct Sensors {
    hp: u8,
    contact: bool,
    opening: bool,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Outcome {
    hp: u8,
    hits: u32,
    blocks: u32,
    distance: u32,
}

impl Outcome {
    fn observe(&mut self, phase: usize) -> Sensors {
        // Every other cycle the first critical hit also coincides with losing contact.
        let phase_in_cycle = phase % 16;
        if matches!(phase_in_cycle, 2 | 14) {
            self.hp = 10;
        }
        Sensors {
            hp: self.hp,
            contact: phase % 32 != 2 && phase_in_cycle < 12,
            opening: matches!(phase_in_cycle, 0 | 3..=5 | 9..=11),
        }
    }

    fn apply(&mut self, action: Act) {
        match action {
            Attack => self.hits += 1,
            Guard => self.blocks += 1,
            Patrol => self.distance += 1,
            Heal => self.hp = 100,
        }
    }
}

const HEALTH: InputKey = InputKey(0);
const CONTACT: InputKey = InputKey(1);
const OPENING: InputKey = InputKey(2);

struct World(Vec<Sensors>);
impl WorldView for World {
    fn read_input(
        &self,
        id: AgentId,
        _: TargetKey,
        key: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let s = self.0[id.0 as usize - 1];
        NormalizedScore::try_new(match key {
            HEALTH => f32::from(s.hp) / 100.0,
            CONTACT => f32::from(s.contact),
            OPENING => f32::from(s.opening),
            _ => return Err(KrisixError::InvalidInput),
        })
    }
}

fn brain() -> CompiledBrain<'static> {
    let mut b = BrainBuilder::new(1, 1);
    let field = b.add_scope("field", None, Stay);
    let combat = b.add_scope("combat", Some(field), Stay);
    let patrol = b.add_scope("patrol", Some(field), Stay);
    let emergency = b.add_scope("emergency", None, Stay);
    b.set_root_scope(combat);
    let threshold = |input, op| TransitionTrigger::OnInputThreshold {
        input,
        op,
        threshold: NormalizedScore::try_new(0.5).unwrap(),
    };
    // Both field children inherit the emergency interrupt. Healing takes one tick.
    b.add_transition(
        field,
        emergency,
        1,
        100,
        threshold(HEALTH, CompareOp::Lt),
        &[],
    );
    for from in [combat, emergency] {
        b.add_transition(from, patrol, 0, 1, threshold(CONTACT, CompareOp::Lt), &[]);
    }
    for from in [patrol, emergency] {
        b.add_transition(from, combat, 0, 1, threshold(CONTACT, CompareOp::Ge), &[]);
    }
    // Attack remains viable while locked, but loses to Guard without an opening.
    let attack = ActionDraft::new(CHANNEL)
        .priority(10)
        .min_commit(TickDelta(3))
        .cooldown(TickDelta(3))
        .consideration(
            InputSource::Agent(OPENING),
            ResponseCurve::Linear {
                y0: NormalizedScore::try_new(0.25).unwrap(),
                y1: NormalizedScore::ONE,
            },
        );
    let guard = ActionDraft::new(CHANNEL)
        .priority(10)
        .weight(UtilityValue::try_new(0.5).unwrap());
    for (scope, act, draft) in [
        (combat, Attack, attack),
        (combat, Guard, guard),
        (patrol, Patrol, ActionDraft::new(CHANNEL)),
        (emergency, Heal, ActionDraft::new(CHANNEL).priority(100)),
    ] {
        let handle = b.add_action(&format!("{act:?}"), draft);
        assert_eq!(handle.0, ActionId(act as u16));
        b.scope_action(scope, handle);
    }
    b.build().unwrap().brain
}

#[derive(Clone, Copy)]
enum Node {
    Critical,
    Contact,
    CanAttack,
    Commit(Act),
}

#[derive(Default)]
struct Blackboard {
    active: Option<Act>,
    hold_until: u64,
    ready_at: u64,
}

type Tree = BT<Node, Blackboard>;

fn trees(agents: usize) -> Vec<Tree> {
    use Node::*;
    let choose = Select(vec![
        Sequence(vec![Action(Critical), Action(Commit(Heal))]),
        Sequence(vec![
            Action(Contact),
            Select(vec![
                Sequence(vec![Action(CanAttack), Action(Commit(Attack))]),
                Action(Commit(Guard)),
            ]),
        ]),
        Action(Commit(Patrol)),
    ])
    .memory(false);
    let behavior = While(Box::new(WaitForever), vec![choose]);
    (0..agents)
        .map(|_| BT::new(behavior.clone(), Blackboard::default()))
        .collect()
}

fn tick_trees(trees: &mut [Tree], world: &World, tick: u64) {
    let event: Event = UpdateArgs { dt: 1.0 }.into();
    for (tree, s) in trees.iter_mut().zip(&world.0) {
        let status = tree
            .tick(&event, &mut |args, bb| {
                let pass = match *args.action {
                    Node::Critical => s.hp < 50,
                    Node::Contact => s.contact,
                    Node::CanAttack => tick >= bb.ready_at && (s.opening || tick < bb.hold_until),
                    Node::Commit(action) => {
                        if bb.active != Some(action) {
                            if bb.active == Some(Attack) {
                                bb.ready_at = tick + 3;
                                bb.hold_until = 0;
                            }
                            if action == Attack {
                                bb.hold_until = tick + 3;
                            }
                            bb.active = Some(action);
                        }
                        return (Running, 0.0);
                    }
                };
                (if pass { Success } else { Failure }, args.dt)
            })
            .unwrap()
            .0;
        assert_eq!(status, Running);
    }
}

// Independent specification: count remaining frames instead of using absolute
// deadlines, scope transitions or a tree. The exit frame spends one cooldown tick.
#[derive(Clone, Copy, Default)]
struct Judge {
    firing: bool,
    burst: u8,
    cooling: u8,
}

impl Judge {
    fn step(&mut self, s: Sensors) -> Act {
        let next = if s.hp < 50 {
            Heal
        } else if !s.contact {
            Patrol
        } else if self.burst > 0 || (self.cooling == 0 && s.opening) {
            Attack
        } else {
            Guard
        };
        if self.firing && next != Attack {
            self.cooling = 3;
            self.burst = 0;
        } else if !self.firing && next == Attack {
            self.burst = 3;
        }
        self.firing = next == Attack;
        self.cooling = self.cooling.saturating_sub(1);
        self.burst = self.burst.saturating_sub(1);
        next
    }
}

pub(super) fn run(agents: usize, ticks: usize, samples: bool) {
    let (brain, cook) = counted(brain);
    let (mut population, spawn) = counted(|| Population::new(&brain, agents, 0));
    let (mut trees, build) = counted(|| trees(agents));
    let mut kernel_time = Samples::default();
    let mut bt_time = Samples::default();
    let mut world = World(vec![Sensors::default(); agents]);
    let mut judges = vec![Judge::default(); agents];
    let mut outcomes = vec![
        [Outcome {
            hp: 100,
            ..Outcome::default()
        }; 3];
        agents
    ];
    for frame in 0..ticks {
        let tick = frame as u64;
        for (i, [reference, kernel, bt]) in outcomes.iter_mut().enumerate() {
            let phase = frame + i;
            world.0[i] = reference.observe(phase);
            kernel.observe(phase);
            bt.observe(phase);
        }
        kernel_time.measure(|| population.tick(&world, tick));
        bt_time.measure(|| tick_trees(&mut trees, &world, tick));
        for (i, [reference, kernel, bt]) in outcomes.iter_mut().enumerate() {
            let expected = judges[i].step(world.0[i]);
            let exec = population.execution(i).expect("missing committed action");
            assert_eq!(exec.target, TargetKey::None);
            let actual = [Attack, Guard, Patrol, Heal][usize::from(exec.action.0)];
            let bb = trees[i].blackboard();
            let selected = bb.active.expect("missing tree action");
            if expected == Attack {
                assert_eq!(
                    exec.commit_until.0, bb.hold_until,
                    "hold tick={tick} agent={i}"
                );
                assert_eq!(
                    bb.hold_until.saturating_sub(tick + 1),
                    u64::from(judges[i].burst)
                );
            }
            let ready = population
                .kernel
                .agent_cooldown(agent(i), ActionId(Attack as u16))
                .unwrap()
                .0;
            assert_eq!(ready, bb.ready_at, "cooldown tick={tick} agent={i}");
            assert_eq!(ready.saturating_sub(tick + 1), u64::from(judges[i].cooling));
            reference.apply(expected);
            kernel.apply(actual);
            bt.apply(selected);
            assert_eq!(
                (actual, *kernel),
                (expected, *reference),
                "Kernel tick={tick} agent={i}"
            );
            assert_eq!(
                (selected, *bt),
                (expected, *reference),
                "BT tick={tick} agent={i}"
            );
        }
    }
    if cfg!(test) {
        return;
    }
    println!(
        "[Task D: {agents} agents x {ticks} ticks reactive hierarchy] common_judge=PASS ({} exact actions, cooldowns + outcomes per adapter)",
        agents * ticks
    );
    kernel_time.report(
        "D",
        "krisix_kernel",
        "krisix StateScope + IAUS Kernel",
        cook + spawn,
        0,
        samples,
    );
    bt_time.report("D", "bonsai_bt", "bonsai-bt 0.14.0 BT", build, 0, samples);
}

#[cfg(test)]
mod tests {
    use super::*;
    use verim::fp_guard::DeterministicFpGuard;

    #[test]
    fn preempt_continue_cool_down_and_recover() {
        let _guard = DeterministicFpGuard::enter();
        let mut judge = Judge::default();
        let mut outcome = Outcome {
            hp: 100,
            ..Outcome::default()
        };
        let cycle = [
            Attack, Attack, Heal, Guard, Guard, Attack, Attack, Attack, Guard, Guard, Guard,
            Attack, Patrol, Patrol, Heal, Patrol,
        ];
        for (phase, want) in cycle.into_iter().enumerate() {
            assert_eq!(judge.step(outcome.observe(phase)), want, "phase={phase}");
            outcome.apply(want);
        }
        run(512, 64, false);
    }
}
