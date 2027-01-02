//! L5 Synthetic Playtester: 4 headless behavioral game arenas with independent world-outcome
//! judges, deliberate mutation testing (Release Blocker #3), and 3 required extra checks
//! (`PhaseSlot x period x event` sweep, reservation livelock monitor, HTN step fault/rewind oracle).
#![forbid(unsafe_code)]

use krisix::{
    brain::{ActionDeliveryPolicy, Aggregation, InputSource, QuotaKeying, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{ActionFeedback, ExitReason, IntentEvent, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::{AgentEvent, AgentInvalidation},
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_bench::print_run_header;
use krisix_cook::builder::{ActionDraft, BrainBuilder, BuiltBrain};
use krisix_htn::{
    EffectType, FactValue, PlanOutcome, PlannerLimits,
    domain::{FactCondition, FactEffect, FactEffectOp},
    planner::{HtnPlanner, ReplanMode, StepCommitOutcome},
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
    arrival: AgentId,
    veteran_wait: u32,
    age_weight: f32,
}

impl WorldView for ColonyWorld {
    fn read_input(
        &self,
        agent: AgentId,
        _: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let score = if agent == AgentId(1) {
            0.70 + self.age_weight * self.veteran_wait.min(4) as f32
        } else if agent == self.arrival {
            0.85
        } else {
            return Ok(NormalizedScore::ZERO);
        };
        // Core orders priority before waiting age before utility. Map the same
        // score bands to job priorities in both runs so native age cannot mask the mutant.
        let band = if score > 0.85 {
            2
        } else if score == 0.85 {
            1
        } else {
            0
        };
        NormalizedScore::try_new(if input.0 == band { score } else { 0.0 })
    }
}

fn run_arena2_colony_job_queue(disable_aging: bool) -> ArenaVerdict {
    let mut b = BrainBuilder::new(1, 1);
    let pool = b.add_quota_pool("workbench", 1, QuotaKeying::Global);
    let root = b.add_scope("colony", None, UnhandledCompletionPolicy::Stay);
    for band in 0..3 {
        let work = b.add_action(
            &format!("craft_job_{band}"),
            ActionDraft::new(ChannelId(0))
                .priority(10 + band)
                .quota(pool, TickDelta(1))
                .max_duration(TickDelta(1))
                .consideration(
                    InputSource::Agent(InputKey(band)),
                    ResponseCurve::Linear {
                        y0: NormalizedScore::ZERO,
                        y1: NormalizedScore::ONE,
                    },
                ),
        );
        b.scope_action(root, work);
    }
    let built = b.build().unwrap();

    let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(16, 16)).unwrap();
    for id in 1..=6u64 {
        k.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
    }
    let mut batch = BatchOutput::new_owned(64, 64, false);
    let mut trace = NoopTrace;

    let mut veteran_jobs = 0u32;
    let mut total_jobs = 0u32;
    let mut settled = 0;
    let mut veteran_max_wait = 0u32;
    let mut current_wait = 0u32;

    for t in 0..40u64 {
        let world = ColonyWorld {
            arrival: AgentId(2 + t % 5),
            veteran_wait: current_wait,
            age_weight: if disable_aging { 0.0 } else { 0.045 },
        };
        k.tick_all(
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
        settled += k
            .committed_events()
            .iter()
            .filter(|e| matches!(e, IntentEvent::Exit(_, ExitReason::Success)))
            .count();
        assert_eq!(k.live_leases(), 1);
        let [slot] = k.committed_slots() else {
            panic!("expected one workbench occupant")
        };
        let key = slot.key;
        assert!(key.agent == AgentId(1) || key.agent == world.arrival);
        assert!(
            k.committed_events()
                .iter()
                .any(|ev| matches!(ev, IntentEvent::Enter(s, _) if s.key == key))
        );
        k.push_feedback(ActionFeedback {
            key,
            status: TaskStatus::Success,
        })
        .unwrap();
        total_jobs += 1;
        if key.agent == AgentId(1) {
            veteran_jobs += 1;
            current_wait = 0;
        } else {
            current_wait += 1;
            veteran_max_wait = veteran_max_wait.max(current_wait);
        }
    }

    assert_eq!(
        total_jobs, 40,
        "one job must start on every tick in both runs"
    );
    // The final job settles just beyond the 40-tick observation window.
    assert_eq!(settled, 39);
    let passed = veteran_jobs >= 2 && veteran_max_wait <= 16;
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
    let cover_pool = b.add_quota_pool("cover", 1, QuotaKeying::ByTargetSlot);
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
    let pool = b.add_quota_pool("slot", 2, QuotaKeying::Global);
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

    const MISSION: [(ActionId, TargetKey); 2] = [
        (ActionId(0), TargetKey::Slot(SlotId(7))),
        (ActionId(1), TargetKey::Slot(SlotId(9))),
    ];
    let agent = AgentId(1);
    let channel = ChannelId(0);
    let mut b = BrainBuilder::new(1, 1);
    let scope = b.add_scope("mission", None, UnhandledCompletionPolicy::Stay);
    for name in ["collect", "deliver", "interrupt"] {
        let action = b.add_action(
            name,
            ActionDraft::new(channel)
                .targeted(true)
                .priority(if name == "interrupt" { 10 } else { 5 }),
        );
        b.scope_action(scope, action);
    }
    let core = b.build().unwrap();
    let mut k = Kernel::new_owned(&core.brain, KernelConfig::uniform(2, 4)).unwrap();
    k.spawn_agent(agent, PhaseSlot(0)).unwrap();
    let mut batch = k.alloc_batch_output(false);
    // Only external proposals have targets in this world.
    struct EmptyWorld;
    impl WorldView for EmptyWorld {
        fn read_input(
            &self,
            _: AgentId,
            _: TargetKey,
            _: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            Ok(NormalizedScore::ZERO)
        }
    }
    let mut tick_core = |k: &mut Kernel<'_, '_>, tick| {
        let report = k
            .tick_all(
                &EmptyWorld,
                tick,
                0,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut NoopTrace,
                None,
            )
            .unwrap();
        assert_eq!(report.stale_feedback_count, 0);
    };

    let mut hb = HtnDomainBuilder::new();
    let f_step = hb.add_int_fact("step", 0);
    let f_ready = hb.add_bool_fact("ready", true);
    let root = hb.add_compound("mission");
    let steps = MISSION.map(|(action, target)| {
        hb.add_primitive(
            format!("step_{}", action.0),
            PrimitiveDraft::new(action)
                .target(target)
                .precond(FactCondition::Eq {
                    key: f_ready.0,
                    value: FactValue::Bool(true),
                })
                .effect(FactEffect {
                    key: f_step.0,
                    op: FactEffectOp::AddInt(1),
                    effect_type: EffectType::PlanAndExecute,
                }),
        )
    });
    // Decompose only the unfinished suffix when starting from confirmed facts.
    for i in 0..steps.len() {
        hb.add_method(
            root,
            [FactCondition::Eq {
                key: f_step.0,
                value: FactValue::Integer(i as i32),
            }],
            steps[i..].iter().copied(),
        )
        .unwrap();
    }
    let built = hb.build().unwrap();
    let dom = built.domain();
    let lim = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 32,
        max_plan_steps: 4,
        max_undo_entries: 8,
    };

    let plan = |p: &mut HtnPlanner<'_, '_>| {
        p.begin_plan(root.0, Tick(0), TickDelta(10), ReplanMode::Replace)
            .unwrap();
        let (outcome, wake) = p.step_plan(Tick(0), 16);
        assert!(wake.is_none());
        p.commit(Tick(1), StepCommitOutcome::None).unwrap();
        outcome
    };
    let check = |p: &HtnPlanner<'_, '_>, completed: &[(ActionId, TargetKey)]| {
        let count = completed.len();
        assert_eq!(completed, &MISSION[..count]);
        let facts = [FactValue::Integer(count as i32), FactValue::Bool(true)];
        let next = MISSION.get(count).copied();
        assert_eq!(p.committed_facts(), facts);
        assert_eq!(p.current_step().map(|s| (s.action, s.target)), next);
        assert_eq!(p.active_plan_remaining().len(), MISSION.len() - count);
        assert!(p.active_step_key().is_none());
        let mut fresh = HtnPlanner::new_owned(dom, lim, agent).unwrap();
        fresh.set_fact(f_step.0, facts[0]).unwrap();
        fresh.set_fact(f_ready.0, facts[1]).unwrap();
        assert_eq!(
            plan(&mut fresh),
            if next.is_some() {
                PlanOutcome::Ready
            } else {
                PlanOutcome::NoPlan
            }
        );
        assert_eq!(fresh.current_step(), p.current_step());
    };
    let mut p = HtnPlanner::new_owned(dom, lim, agent).unwrap();
    assert_eq!(plan(&mut p), PlanOutcome::Ready);
    let mut snap = p.alloc_snapshot();
    let mut core_snap = k.alloc_snapshot();
    let mut completed = Vec::new();
    for (i, expected) in MISSION.into_iter().enumerate() {
        check(&p, &completed);
        let t = 2 + 5 * i as u64;
        let proposal = p
            .propose_current_step(
                &core.brain.actions()[i],
                UtilityValue::try_new(1.0).unwrap(),
                false,
            )
            .unwrap()
            .unwrap();
        assert_eq!((proposal.action, proposal.target), expected);
        k.push_external_proposal(proposal).unwrap();
        k.push_external_proposal(krisix::quota::ActionProposal {
            action: ActionId(2),
            priority: 10,
            ..proposal
        })
        .unwrap();
        tick_core(&mut k, Tick(t));
        let blocker = k.active_execution(agent, channel).unwrap();
        assert_eq!(blocker.action, ActionId(2));
        p.commit(Tick(t), StepCommitOutcome::Rejected).unwrap();
        check(&p, &completed);
        k.push_feedback(ActionFeedback {
            key: blocker.feedback_key(agent, channel),
            status: TaskStatus::Failure,
        })
        .unwrap();
        let anchor_len = completed.len();
        for attempt in 0..3 {
            let start = if attempt == 0 { t + 1 } else { t + 3 };
            k.push_external_proposal(proposal).unwrap();
            tick_core(&mut k, Tick(start));
            let exec = k.active_execution(agent, channel).unwrap();
            let pair = (exec.action, exec.target);
            assert_eq!(pair, expected);
            let key = exec.feedback_key(agent, channel);
            p.commit(Tick(start), StepCommitOutcome::AcceptedInFlight(key))
                .unwrap();
            let end = Tick(start + 1);
            if attempt == 0 {
                k.push_invalidation(AgentInvalidation {
                    agent,
                    channel: Some(channel),
                })
                .unwrap();
                tick_core(&mut k, end);
                assert!(
                    k.committed_events()
                        .contains(&IntentEvent::Exit(key, ExitReason::Invalidated))
                );
                p.commit(end, StepCommitOutcome::Cancelled(key)).unwrap();
                check(&p, &completed);
                k.capture(&mut core_snap).unwrap();
                p.capture(&mut snap).unwrap();
                continue;
            }
            k.push_feedback(ActionFeedback {
                key,
                status: TaskStatus::Success,
            })
            .unwrap();
            tick_core(&mut k, end);
            assert!(
                k.committed_events()
                    .contains(&IntentEvent::Exit(key, ExitReason::Success))
            );
            completed.push(pair);
            p.commit(end, StepCommitOutcome::StepCompleted(key))
                .unwrap();
            check(&p, &completed);
            if attempt == 1 {
                let pk = k.prepare_restore(&core_snap).unwrap();
                let ph = p.prepare_restore_with_kernel(&snap, &pk).unwrap();
                k.publish_restore(pk);
                p.publish_restore(ph);
                completed.truncate(anchor_len);
                check(&p, &completed);
            }
        }
    }
    (
        completed == MISSION,
        format!("rejections=2 cancellations=2 rewinds=2 confirmed={completed:?}"),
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
