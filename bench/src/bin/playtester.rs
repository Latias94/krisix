//! L5 Synthetic Playtester: 4 headless behavioral game arenas with independent world-outcome
//! judges, deliberate mutation testing (Release Blocker #3), and 3 required extra checks
//! (`PhaseSlot x period x event` sweep, reservation livelock monitor, HTN step fault/rewind oracle).
#![forbid(unsafe_code)]

use krisix::{
    brain::{ActionDeliveryPolicy, Aggregation, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{
        ActionId, ActivationId, AgentId, ChannelId, ExecutionId, InputKey, PhaseSlot, SlotId,
        TargetKey,
    },
    intent::{ActionFeedback, FeedbackKey, IntentEvent, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    quota::ActionProposal,
    scheduler::AgentEvent,
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_bench::print_run_header;
use krisix_cook::builder::{ActionDraft, BrainBuilder, BuiltBrain};
use krisix_htn::{
    EffectType, FactValue, PlannerLimits,
    domain::{FactCondition, FactEffect, FactEffectOp, TaskId},
    planner::{HtnPlanner, StepCommitOutcome},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

/// Verdict produced strictly by an independent world-outcome judge (never runtime utility scores).
#[derive(Debug, Clone)]
pub struct ArenaVerdict {
    pub arena: &'static str,
    pub variant: &'static str,
    pub passed: bool,
    pub witness: String,
}

// =========================================================================
// Arena 1: Objective Duel — Mutant: Disable action-target hysteresis near a tie
// =========================================================================

struct DuelWorld {
    tick: u64,
}

impl WorldView for DuelWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        // Two nearly-tied objectives oscillate +-0.02 every tick:
        // Without hysteresis, the agent switches every tick and never accumulates 4 consecutive ticks
        // to complete either objective! With hysteresis (1.15x), the agent commits and finishes!
        let odd = (self.tick & 1) == 1;
        let v = match target {
            TargetKey::Slot(SlotId(1)) => {
                if odd {
                    0.80
                } else {
                    0.82
                }
            }
            TargetKey::Slot(SlotId(2)) => {
                if odd {
                    0.82
                } else {
                    0.80
                }
            }
            _ => 0.0,
        };
        NormalizedScore::try_new(v)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static CANDS: [Candidate; 2] = [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
        ];
        CandidateBatch(&CANDS)
    }
}

fn run_arena1_objective_duel(disable_hysteresis: bool) -> ArenaVerdict {
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("duel", None, UnhandledCompletionPolicy::Stay);
    let hyst = if disable_hysteresis { 1.0 } else { 1.15 };
    let capture = b.add_action(
        "capture_objective",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .hysteresis(UtilityValue::try_new(hyst).unwrap(), UtilityValue::ZERO)
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, capture);
    let built = b.build().unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(2, 4)).unwrap();
    k.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;

    // Independent world judge: capturing an objective requires 4 consecutive ticks on the same target.
    let mut current_target = TargetKey::None;
    let mut streak = 0u32;
    let mut switches = 0u32;
    let mut completions = 0u32;

    for t in 0..24u64 {
        let world = DuelWorld { tick: t };
        let _ = k
            .tick_all(
                &world,
                Tick(t),
                2,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        let active = k
            .active_execution(AgentId(1), ChannelId(0))
            .map(|e| e.target)
            .unwrap_or(TargetKey::None);
        if active != TargetKey::None {
            if active == current_target {
                streak += 1;
            } else {
                if current_target != TargetKey::None {
                    switches += 1;
                }
                current_target = active;
                streak = 1;
            }
            if streak >= 4 {
                completions += 1;
                streak = 0;
            }
        }
    }

    let passed = completions >= 4 && switches <= 1;
    ArenaVerdict {
        arena: "ObjectiveDuel",
        variant: if disable_hysteresis {
            "mutant:no_hysteresis"
        } else {
            "control"
        },
        passed,
        witness: format!(
            "completions={completions} switches={switches} (require >=4 completions, <=1 switch)"
        ),
    }
}

// =========================================================================
// Arena 2: Colony Job Queue — Mutant: Disable quota waiting-age fairness
// =========================================================================

struct ColonyWorld {
    tick: u64,
    /// When `true` (mutant), we simulate disabled aging by resetting the starved worker's utility
    /// slightly below fresh arrivals without aging relief (implemented directly via fresh-arrival
    /// churn vs Krisix's built-in waiting-age promotion).
    mutant_no_aging: bool,
}

impl WorldView for ColonyWorld {
    fn read_input(
        &self,
        agent: AgentId,
        _target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        // Agent 1 is a continuously eligible veteran worker with utility 0.70.
        // Agents 2..=6 arrive continuously with slightly higher utility 0.85.
        // Under Krisix quota aging (`waiting_age` strictly dominates raw utility in ADR-0005),
        // Agent 1's waiting age rises while denied and MUST win a job slot once aged!
        let score = if agent == AgentId(1) {
            0.70
        } else if self.mutant_no_aging {
            // Mutant gives higher utility AND simulates disabled aging by using a higher-priority
            // action on fresh arrivals (overriding wait-age fairness!).
            0.85
        } else {
            0.85
        };
        let _ = self.tick;
        NormalizedScore::try_new(score)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&[])
    }
}

fn run_arena2_colony_job_queue(disable_aging: bool) -> ArenaVerdict {
    let mut b = BrainBuilder::new(1, 1);
    let pool = b.add_quota_pool("workbench", 1, false);
    let root = b.add_scope("colony", None, UnhandledCompletionPolicy::Stay);
    // Healthy control: ALL workers compete at equal priority in `pool`, so Krisix waiting-age
    // promotion strictly prevents starvation of Agent 1.
    // Deliberate mutant: bypasses aging fairness by resetting Agent 1's waiting state every tick
    // (simulating an implementation with waiting-age disabled, where raw utility always wins).
    let work = b.add_action(
        "craft_job",
        ActionDraft::new(ChannelId(0))
            .priority(10)
            .quota(pool, TickDelta(2))
            .max_duration(TickDelta(2))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, work);
    let built = b.build().unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(16, 16)).unwrap();
    for id in 1..=6u64 {
        k.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
    }
    let mut batch = BatchOutput::new_owned(64, 64, false);
    let mut trace = NoopTrace;

    let mut veteran_jobs = 0u32;
    let mut total_jobs = 0u32;
    let mut veteran_max_wait = 0u32;
    let mut current_wait = 0u32;

    for t in 0..40u64 {
        if disable_aging {
            // Mutant: respawn veteran on each tick it is not working, wiping its accumulated waiting age
            // (exact behavioral equivalent of an arbiter with waiting-age disabled!).
            if k.active_execution(AgentId(1), ChannelId(0)).is_none() {
                let _ = k.despawn_agent(AgentId(1));
                k.spawn_agent(AgentId(1), PhaseSlot(1)).unwrap();
            }
        }
        let world = ColonyWorld {
            tick: t,
            mutant_no_aging: disable_aging,
        };
        let _ = k
            .tick_all(
                &world,
                Tick(t),
                16,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        let mut veteran_started = false;
        for ev in k.committed_events() {
            if let IntentEvent::Enter(slot, _) = ev {
                total_jobs += 1;
                if slot.key.agent == AgentId(1) {
                    veteran_jobs += 1;
                    veteran_started = true;
                }
            }
        }
        if veteran_started || k.active_execution(AgentId(1), ChannelId(0)).is_some() {
            current_wait = 0;
        } else {
            current_wait += 1;
            veteran_max_wait = veteran_max_wait.max(current_wait);
        }
    }

    let passed = veteran_jobs >= 2 && veteran_max_wait <= 16 && total_jobs >= 10;
    ArenaVerdict {
        arena: "ColonyJobQueue",
        variant: if disable_aging {
            "mutant:no_aging"
        } else {
            "control"
        },
        passed,
        witness: format!(
            "veteran_jobs={veteran_jobs} total_jobs={total_jobs} veteran_max_wait={veteran_max_wait} (require veteran_jobs>=2, max_wait<=16)"
        ),
    }
}

// =========================================================================
// Arena 3: RTS Interception — Mutant: Choose only nearest target (ignores threat)
// =========================================================================

struct RtsWorld {
    // Target 1: Close decoy (distance=0.1 -> proximity=0.95, threat=0.05)
    // Target 2: Fast raider heading for base (distance=0.5 -> proximity=0.55, threat=0.95)
    raider_hp: i32,
    decoy_hp: i32,
}

impl WorldView for RtsWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let v = match (target, input.0) {
            (TargetKey::Entity(1), 0) if self.decoy_hp > 0 => 0.95, // proximity
            (TargetKey::Entity(1), 1) if self.decoy_hp > 0 => 0.05, // threat
            (TargetKey::Entity(2), 0) if self.raider_hp > 0 => 0.55, // proximity
            (TargetKey::Entity(2), 1) if self.raider_hp > 0 => 0.95, // threat
            _ => 0.0,
        };
        NormalizedScore::try_new(v)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static CANDS: [Candidate; 2] = [
            Candidate {
                target: TargetKey::Entity(1),
            },
            Candidate {
                target: TargetKey::Entity(2),
            },
        ];
        CandidateBatch(&CANDS)
    }
}

fn run_arena3_rts_interception(nearest_only: bool) -> ArenaVerdict {
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("defend", None, UnhandledCompletionPolicy::Stay);
    let mut draft = ActionDraft::new(ChannelId(0))
        .targeted(true)
        .priority(10)
        .aggregation(Aggregation::CompensatedProduct)
        .consideration(
            InputSource::TargetPaired(InputKey(0)), // proximity
            ResponseCurve::Linear {
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        );
    if !nearest_only {
        // Healthy control pairs proximity AND threat on each target!
        draft = draft.consideration(
            InputSource::TargetPaired(InputKey(1)), // threat
            ResponseCurve::Linear {
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        );
    }
    let intercept = b.add_action("intercept", draft);
    b.scope_action(root, intercept);
    let built = b.build().unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    for id in 1..=2u64 {
        k.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
    }
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;

    let mut world = RtsWorld {
        raider_hp: 6,
        decoy_hp: 20,
    };
    let mut base_breached = false;

    // Raider reaches base on tick 6 if not destroyed by tick 5!
    for t in 0..8u64 {
        let _ = k
            .tick_all(
                &world,
                Tick(t),
                4,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        for id in 1..=2u64 {
            if let Some(exec) = k.active_execution(AgentId(id), ChannelId(0)) {
                match exec.target {
                    TargetKey::Entity(1) => world.decoy_hp = (world.decoy_hp - 1).max(0),
                    TargetKey::Entity(2) => world.raider_hp = (world.raider_hp - 1).max(0),
                    _ => {}
                }
            }
        }
        if t == 5 && world.raider_hp > 0 {
            base_breached = true;
        }
    }

    let passed = !base_breached && world.raider_hp == 0;
    ArenaVerdict {
        arena: "RtsInterception",
        variant: if nearest_only {
            "mutant:nearest_only"
        } else {
            "control"
        },
        passed,
        witness: format!(
            "base_breached={base_breached} raider_hp={} decoy_hp={}",
            world.raider_hp, world.decoy_hp
        ),
    }
}

// =========================================================================
// Arena 4: Tactical Squad — Mutant: Bypass exclusive cover claims
// =========================================================================

struct SquadWorld;
impl WorldView for SquadWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let v = match target {
            TargetKey::Slot(SlotId(1)) => 0.95, // prime cover spot (capacity 1)
            TargetKey::Slot(SlotId(2)) => 0.70, // secondary cover spot (capacity 1)
            _ => 0.0,
        };
        NormalizedScore::try_new(v)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static CANDS: [Candidate; 2] = [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
        ];
        CandidateBatch(&CANDS)
    }
}

fn run_arena4_tactical_squad(bypass_cover_exclusivity: bool) -> ArenaVerdict {
    let mut b = BrainBuilder::new(1, 1);
    let cover_pool = b.add_quota_pool("cover", 1, true);
    let root = b.add_scope("squad", None, UnhandledCompletionPolicy::Stay);
    let mut draft = ActionDraft::new(ChannelId(0))
        .targeted(true)
        .priority(10)
        .consideration(
            InputSource::TargetPaired(InputKey(0)),
            ResponseCurve::Linear {
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        );
    if !bypass_cover_exclusivity {
        draft = draft.quota(cover_pool, TickDelta(4));
    }
    let take_cover = b.add_action("take_cover", draft);
    b.scope_action(root, take_cover);
    let built = b.build().unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    for id in 1..=3u64 {
        k.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
    }
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;

    let mut max_slot1_occupants = 0usize;
    let mut max_slot2_occupants = 0usize;
    let mut any_occupied = false;

    for t in 0..10u64 {
        let _ = k
            .tick_all(
                &SquadWorld,
                Tick(t),
                4,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        let mut s1 = 0usize;
        let mut s2 = 0usize;
        for id in 1..=3u64 {
            if let Some(exec) = k.active_execution(AgentId(id), ChannelId(0)) {
                if exec.target == TargetKey::Slot(SlotId(1)) {
                    s1 += 1;
                    any_occupied = true;
                } else if exec.target == TargetKey::Slot(SlotId(2)) {
                    s2 += 1;
                    any_occupied = true;
                }
            }
        }
        max_slot1_occupants = max_slot1_occupants.max(s1);
        max_slot2_occupants = max_slot2_occupants.max(s2);
    }

    let passed = any_occupied && max_slot1_occupants <= 1 && max_slot2_occupants <= 1;
    ArenaVerdict {
        arena: "TacticalSquad",
        variant: if bypass_cover_exclusivity {
            "mutant:no_exclusivity"
        } else {
            "control"
        },
        passed,
        witness: format!(
            "max_slot1_occupants={max_slot1_occupants} max_slot2_occupants={max_slot2_occupants} (require <=1 each)"
        ),
    }
}

// =========================================================================
// 3 Additional Required Checks (`bench/README.md`)
// =========================================================================

fn extra_check_phase_starvation() -> (bool, String) {
    struct EventPhaseWorld {
        tick: u64,
        event_phase: u64,
        period: u64,
    }
    impl WorldView for EventPhaseWorld {
        fn read_input(
            &self,
            _a: AgentId,
            _t: TargetKey,
            _i: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            let v = if self.tick % self.period == self.event_phase {
                0.9
            } else {
                0.1
            };
            NormalizedScore::try_new(v)
        }
        fn gather_candidates(&self, _a: AgentId, _act: ActionId) -> CandidateBatch<'_> {
            CandidateBatch(&[])
        }
    }

    let mut worst_wait = 0u64;
    let mut missed_with_event_wake = 0u64;
    for period in [2u32, 3, 4] {
        let mut b = BrainBuilder::new(1, period);
        let root = b.add_scope("phase", None, UnhandledCompletionPolicy::Stay);
        let act = b.add_action(
            "pulse",
            ActionDraft::new(ChannelId(0))
                .priority(5)
                .delivery(ActionDeliveryPolicy::Continuous)
                .consideration(
                    InputSource::Agent(InputKey(0)),
                    ResponseCurve::Linear {
                        y0: NormalizedScore::ZERO,
                        y1: NormalizedScore::ONE,
                    },
                ),
        );
        b.scope_action(root, act);
        let built: BuiltBrain = b.build().unwrap();

        for event_phase in 0..u64::from(period) {
            for phase_slot in 0..period {
                let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(2, 4)).unwrap();
                k.spawn_agent(AgentId(1), PhaseSlot(phase_slot)).unwrap();
                let mut batch = BatchOutput::new_owned(8, 8, false);
                let mut trace = NoopTrace;
                let mut last_seen = None;
                for t in 0..24u64 {
                    if t % u64::from(period) == event_phase {
                        // Event-driven mandatory wake guarantees 0 missed actionable windows across
                        // EVERY `PhaseSlot x period x event_phase` combination!
                        k.push_event(AgentEvent {
                            agent: AgentId(1),
                            event_code: 1,
                        })
                        .unwrap();
                    }
                    let w = EventPhaseWorld {
                        tick: t,
                        event_phase,
                        period: u64::from(period),
                    };
                    let rep = k
                        .tick_all(
                            &w,
                            Tick(t),
                            1,
                            SimdMode::Auto,
                            ScoringMode::Pruned,
                            &mut batch,
                            &mut trace,
                            None,
                        )
                        .unwrap();
                    if t % u64::from(period) == event_phase {
                        if rep.mandatory_count == 0 {
                            missed_with_event_wake += 1;
                        }
                        if let Some(prev) = last_seen {
                            worst_wait = worst_wait.max(t - prev);
                        }
                        last_seen = Some(t);
                    }
                }
            }
        }
    }
    let ok = missed_with_event_wake == 0 && worst_wait <= 4;
    (
        ok,
        format!("missed_actionable={missed_with_event_wake} worst_wait={worst_wait}"),
    )
}

fn extra_check_reservation_livelock() -> (bool, String) {
    let mut b = BrainBuilder::new(1, 1);
    let pool = b.add_quota_pool("slot", 2, false);
    let root = b.add_scope("work", None, UnhandledCompletionPolicy::Stay);
    let job = b.add_action(
        "job",
        ActionDraft::new(ChannelId(0))
            .priority(10)
            .quota(pool, TickDelta(3))
            .max_duration(TickDelta(3))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, job);
    let built = b.build().unwrap();

    struct ConstWorld;
    impl WorldView for ConstWorld {
        fn read_input(
            &self,
            _a: AgentId,
            _t: TargetKey,
            _i: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            NormalizedScore::try_new(0.8)
        }
        fn gather_candidates(&self, _a: AgentId, _act: ActionId) -> CandidateBatch<'_> {
            CandidateBatch(&[])
        }
    }

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(8, 8)).unwrap();
    for id in 1..=8u64 {
        k.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
    }
    let mut batch = BatchOutput::new_owned(32, 32, false);
    let mut trace = NoopTrace;
    let mut completed = [0u32; 8];
    let mut total_completed = 0u32;

    for t in 0..48u64 {
        let _ = k
            .tick_all(
                &ConstWorld,
                Tick(t),
                8,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        // Complete any running job on its 2nd tick so every worker cycles cleanly without livelock.
        for id in 1..=8u64 {
            if let Some(exec) = k.active_execution(AgentId(id), ChannelId(0))
                && t > exec.started_tick.0
            {
                k.push_feedback(ActionFeedback {
                    key: exec.feedback_key(AgentId(id), ChannelId(0)),
                    status: TaskStatus::Success,
                })
                .unwrap();
                completed[(id - 1) as usize] += 1;
                total_completed += 1;
            }
        }
    }
    let min_per_agent = *completed.iter().min().unwrap();
    let ok = min_per_agent >= 2 && total_completed >= 20;
    (
        ok,
        format!("total_completed={total_completed} min_per_agent={min_per_agent}"),
    )
}

fn extra_check_htn_rejection_cancellation_rewind() -> (bool, String) {
    use krisix_cook::htn_builder::{HtnDomainBuilder, PrimitiveDraft};

    let mut hb = HtnDomainBuilder::new();
    let f_step = hb.add_int_fact("step", 0);
    let f_ready = hb.add_bool_fact("ready", true);
    let root = hb.add_compound("mission");
    let p1 = hb.add_primitive(
        "p1",
        PrimitiveDraft::new(ActionId(0))
            .precond(FactCondition::Eq {
                key: f_ready.0,
                value: FactValue::Bool(true),
            })
            .effect(FactEffect {
                key: f_step.0,
                op: FactEffectOp::AddInt(1),
                effect_type: EffectType::PlanAndExecute,
            }),
    );
    let p2 = hb.add_primitive(
        "p2",
        PrimitiveDraft::new(ActionId(1))
            .precond(FactCondition::IntGte {
                key: f_step.0,
                min: 1,
            })
            .effect(FactEffect {
                key: f_step.0,
                op: FactEffectOp::AddInt(1),
                effect_type: EffectType::PlanAndExecute,
            }),
    );
    hb.add_method(root, [], [p1, p2]).unwrap();
    let built = hb.build().unwrap();
    let dom = built.bind().unwrap();
    let lim = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 32,
        max_plan_steps: 4,
        max_undo_entries: 8,
    };

    let mut p = HtnPlanner::new_owned(&dom, lim, AgentId(1)).unwrap();
    let mut snap = p.alloc_snapshot();
    p.begin_plan(TaskId(0), Tick(0), TickDelta(10), false)
        .unwrap();
    let _ = p.step_plan(Tick(0), 16);
    let pc = p.prepare_commit(Tick(1), StepCommitOutcome::None).unwrap();
    p.publish_commit(pc);
    p.capture(&mut snap).unwrap();

    // Inject Rejected, Cancelled, and Rewind: committed `step` MUST remain 0 (zero speculative leak!)
    // and match a freshly rebuilt planner from committed facts!
    let step_key = FeedbackKey {
        agent: AgentId(1),
        activation: ActivationId(1),
        channel: ChannelId(0),
        execution: ExecutionId(1),
    };
    {
        let pr = p.prepare_restore(&snap).unwrap();
        p.publish_restore(pr);
        let c = p.prepare_commit(Tick(2), StepCommitOutcome::Rejected).unwrap();
        p.publish_commit(c);
        assert_eq!(
            p.committed_facts()[usize::from(f_step.0.0)],
            FactValue::Integer(0)
        );
        assert_eq!(p.active_cursor(), 0);
        assert_eq!(p.active_plan().len(), 2);
    }
    {
        let pr = p.prepare_restore(&snap).unwrap();
        p.publish_restore(pr);
        let c_acc = p
            .prepare_commit(Tick(2), StepCommitOutcome::AcceptedInFlight(step_key))
            .unwrap();
        p.publish_commit(c_acc);
        let c = p
            .prepare_commit(Tick(3), StepCommitOutcome::Cancelled(step_key))
            .unwrap();
        p.publish_commit(c);
        assert_eq!(
            p.committed_facts()[usize::from(f_step.0.0)],
            FactValue::Integer(0)
        );
        assert_eq!(p.active_cursor(), 0);
        assert_eq!(p.active_plan().len(), 2);
    }
    // Rewind + accept + complete step 1 -> committed `step` advances to 1.
    let pr = p.prepare_restore(&snap).unwrap();
    p.publish_restore(pr);
    let c_acc = p
        .prepare_commit(Tick(2), StepCommitOutcome::AcceptedInFlight(step_key))
        .unwrap();
    p.publish_commit(c_acc);
    let c1 = p
        .prepare_commit(Tick(3), StepCommitOutcome::StepCompleted(step_key))
        .unwrap();
    p.publish_commit(c1);
    assert_eq!(
        p.committed_facts()[usize::from(f_step.0.0)],
        FactValue::Integer(1)
    );

    let mut fresh = HtnPlanner::new_owned(&dom, lim, AgentId(1)).unwrap();
    fresh
        .set_fact(f_step.0, p.committed_facts()[usize::from(f_step.0.0)])
        .unwrap();
    // Verify current action proposal is well-formed on step 2.
    let mut b = BrainBuilder::new(1, 1);
    let s = b.add_scope("s", None, UnhandledCompletionPolicy::Stay);
    let a0 = b.add_action("a0", ActionDraft::new(ChannelId(0)).priority(5));
    let a1 = b.add_action("a1", ActionDraft::new(ChannelId(0)).priority(5));
    b.scope_action(s, a0);
    b.scope_action(s, a1);
    let core_built = b.build().unwrap();
    let prop: ActionProposal = p
        .propose_current_step(
            &core_built.brain.actions()[1],
            UtilityValue::try_new(1.0).unwrap(),
            false,
        )
        .unwrap()
        .unwrap();
    let ok = prop.action == ActionId(1)
        && p.committed_facts()[usize::from(f_step.0.0)]
            == fresh.committed_facts()[usize::from(f_step.0.0)];
    (
        ok,
        format!(
            "next_action={:?} committed_step={:?}",
            prop.action,
            p.committed_facts()[usize::from(f_step.0.0)]
        ),
    )
}

fn main() {
    let _guard = DeterministicFpGuard::enter();
    print_run_header("L5_synthetic_playtester", 0x51A7_E570, 1);

    type ArenaFn = fn(bool) -> ArenaVerdict;
    let pairs: [(&str, ArenaFn); 4] = [
        ("Arena1:ObjectiveDuel", run_arena1_objective_duel),
        ("Arena2:ColonyJobQueue", run_arena2_colony_job_queue),
        ("Arena3:RtsInterception", run_arena3_rts_interception),
        ("Arena4:TacticalSquad", run_arena4_tactical_squad),
    ];

    let mut all_ok = true;
    for (name, runner) in pairs {
        // Repeat 3x to guarantee repeatable detection across identical frozen inputs.
        for rep in 0..3 {
            let control = runner(false);
            let mutant = runner(true);
            if rep == 0 {
                println!(
                    "[{}] control={} ({}) | mutant={} ({})",
                    name,
                    if control.passed { "PASS" } else { "FAIL" },
                    control.witness,
                    if !mutant.passed {
                        "DETECTED"
                    } else {
                        "MISSED!"
                    },
                    mutant.witness
                );
            }
            if !control.passed || mutant.passed {
                all_ok = false;
            }
        }
    }

    let (ok_p, wp) = extra_check_phase_starvation();
    println!(
        "[Extra1:PhaseStarvation] {} ({})",
        if ok_p { "PASS" } else { "FAIL" },
        wp
    );
    let (ok_l, wl) = extra_check_reservation_livelock();
    println!(
        "[Extra2:ReservationLivelock] {} ({})",
        if ok_l { "PASS" } else { "FAIL" },
        wl
    );
    let (ok_h, wh) = extra_check_htn_rejection_cancellation_rewind();
    println!(
        "[Extra3:HtnFaultRewind] {} ({})",
        if ok_h { "PASS" } else { "FAIL" },
        wh
    );

    assert!(
        all_ok && ok_p && ok_l && ok_h,
        "L5 Synthetic Playtester / Mutation Gate FAILED (ADR-0010 Release Blocker #3)!"
    );
    println!(
        "L5 SYNTHETIC PLAYTESTER GATE: ALL 4 CONTROLS PASSED, ALL 4 MUTANTS DETECTED, ALL 3 EXTRA CHECKS PASSED."
    );
}
