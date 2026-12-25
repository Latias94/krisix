//! M3 Bounded Total-Order HTN qualification suite + 4 headless behavioral arenas (ADR-0007..0009).
#![forbid(unsafe_code)]

use core::cmp::Ordering;

use krisix::{
    brain::{ActionDeliveryPolicy, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{
        ActionId, ActivationId, AgentId, CellKey, ChannelId, ExecutionId, InputKey, PhaseSlot,
        SlotId, TargetKey,
    },
    intent::{ActionFeedback, FeedbackKey, ResourceMask, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
    snapshot::SnapshotContract,
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use krisix_htn::{
    EffectType, FactKey, FactKind, FactValue, HtnError, PlanOutcome, PlannerLimits,
    domain::{
        CompiledDomain, DomainSpec, FactCondition, FactDef, FactEffect, FactEffectOp, MethodDef,
        TaskDef, TaskId,
    },
    mtr::{
        compare_mtr, is_strictly_better_mtr, is_strictly_better_mtr_for_pause,
        mtr_prefix_cannot_beat,
    },
    planner::{
        HtnPlanner, HtnSnapshot, PlanStep, PlannerBuffers, PlannerRequirements, SearchFrame,
        StackTask, StepCommitOutcome, UndoEntry,
    },
};
use krisix_oracle::{
    adapter::SplitMix64,
    m3_ref::{
        RefCond, RefEff, RefFact, RefMethod, RefStep, RefTarget, RefTask, ref_plan_exhaustive,
    },
};
use krisix_spatial::{
    CandidateSource, FieldLayoutSkew, SourceStamp, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy},
    grid::{ChunkedGridField, GridConfig},
    reservation::propose_reservation_from_eqs,
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

struct EmptyWorld;
impl WorldView for EmptyWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        _target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        Ok(NormalizedScore::ZERO)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&[] as &[Candidate])
    }
}

fn default_limits(max_facts: u32) -> PlannerLimits {
    PlannerLimits {
        max_depth: 8,
        max_frames: 32,
        max_facts,
        max_expansions: 256,
        max_plan_steps: 16,
        max_undo_entries: 64,
    }
}

fn test_step_key(agent: AgentId, exec: u64) -> FeedbackKey {
    FeedbackKey {
        agent,
        channel: ChannelId(0),
        execution: ExecutionId(exec),
        activation: ActivationId(1),
    }
}

fn accept_and_complete_step(planner: &mut HtnPlanner<'_, '_>, tick: Tick, exec: u64) {
    let key = test_step_key(planner.agent(), exec);
    let p_in = planner
        .prepare_commit(tick, StepCommitOutcome::AcceptedInFlight(key))
        .unwrap();
    planner.publish_commit(p_in);
    let p_done = planner
        .prepare_commit(tick, StepCommitOutcome::StepCompleted(key))
        .unwrap();
    planner.publish_commit(p_done);
}

fn finish_and_publish(
    planner: &mut HtnPlanner<'_, '_>,
    start_tick: Tick,
    slice_budget: u32,
) -> (PlanOutcome, Tick) {
    let mut t = start_tick;
    loop {
        let (out, wake) = planner.step_plan(t, slice_budget);
        assert!(wake.is_none());
        match out {
            PlanOutcome::BudgetExhausted => {
                t = Tick(t.0 + 1);
            }
            PlanOutcome::Ready | PlanOutcome::Pending => {
                // Verify F+1 visibility: on completion tick `t`, staged plan MUST NOT publish!
                let p_same = planner.prepare_commit(t, StepCommitOutcome::None).unwrap();
                planner.publish_commit(p_same);
                assert!(planner.has_staged_plan());

                let next_t = Tick(t.0 + 1);
                let p_next = planner
                    .prepare_commit(next_t, StepCommitOutcome::None)
                    .unwrap();
                planner.publish_commit(p_next);
                assert!(!planner.has_staged_plan());
                return (out, next_t);
            }
            other => return (other, t),
        }
    }
}

fn to_ref_target(tk: TargetKey) -> RefTarget {
    match tk {
        TargetKey::None => RefTarget::None,
        TargetKey::Entity(e) => RefTarget::Entity(e),
        TargetKey::Cell(c) => RefTarget::Cell(c.chunk_x, c.chunk_y, c.floor, c.local_x, c.local_y),
        TargetKey::Slot(s) => RefTarget::Slot(s.0),
    }
}

fn to_ref_fact(fv: FactValue) -> RefFact {
    match fv {
        FactValue::Bool(b) => RefFact::Bool(b),
        FactValue::Integer(i) => RefFact::Int(i),
        FactValue::Score(s) => RefFact::ScoreBits(s.to_bits()),
        FactValue::Target(t) => RefFact::Target(to_ref_target(t)),
    }
}

/// Build a paired production `CompiledDomain` and completely independent `Vec<RefTask>` for
/// exhaustive small-domain differential testing.
fn build_tactical_pair() -> (CompiledDomain<'static>, Vec<RefTask>) {
    // Facts:
    // 0: has_ammo (Bool)
    // 1: ammo_count (Integer)
    // 2: in_cover (Bool)
    // 3: enemy_visible (Bool)
    // 4: health (Score)
    // 5: target_enemy (Target)
    // 6: planned_prep (Bool) -> PlanOnly shadow flag
    let facts = [
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(true),
        },
        FactDef {
            kind: FactKind::Integer,
            default: FactValue::Integer(2),
        },
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(true),
        },
        FactDef {
            kind: FactKind::Score,
            default: FactValue::Score(NormalizedScore::try_new(0.8).unwrap()),
        },
        FactDef {
            kind: FactKind::Target,
            default: FactValue::Target(TargetKey::Entity(99)),
        },
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
    ];

    let low_hp = NormalizedScore::try_new(0.35).unwrap();
    let ok_hp = NormalizedScore::try_new(0.4).unwrap();
    let conditions = [
        // 0: health <= 0.35
        FactCondition::ScoreLte {
            key: FactKey(4),
            max: low_hp,
        },
        // 1: in_cover == false
        FactCondition::Eq {
            key: FactKey(2),
            value: FactValue::Bool(false),
        },
        // 2: enemy_visible == true
        FactCondition::Eq {
            key: FactKey(3),
            value: FactValue::Bool(true),
        },
        // 3: ammo_count >= 1
        FactCondition::IntGte {
            key: FactKey(1),
            min: 1,
        },
        // 4: health >= 0.4
        FactCondition::ScoreGte {
            key: FactKey(4),
            min: ok_hp,
        },
        // 5: planned_prep == true
        FactCondition::Eq {
            key: FactKey(6),
            value: FactValue::Bool(true),
        },
        // 6: ammo_count >= 2 (triggers backtracking when ammo == 1!)
        FactCondition::IntGte {
            key: FactKey(1),
            min: 2,
        },
        // 7: has_ammo == true
        FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Bool(true),
        },
    ];

    let effects = [
        // 0: in_cover = true (PlanAndExecute)
        FactEffect {
            key: FactKey(2),
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanAndExecute,
        },
        // 1: planned_prep = true (PlanOnly)
        FactEffect {
            key: FactKey(6),
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanOnly,
        },
        // 2: ammo_count -= 1 (PlanAndExecute)
        FactEffect {
            key: FactKey(1),
            op: FactEffectOp::AddInt(-1),
            effect_type: EffectType::PlanAndExecute,
        },
        // 3: ammo_count += 3 (PlanAndExecute)
        FactEffect {
            key: FactKey(1),
            op: FactEffectOp::AddInt(3),
            effect_type: EffectType::PlanAndExecute,
        },
        // 4: has_ammo = true (PlanAndExecute)
        FactEffect {
            key: FactKey(0),
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanAndExecute,
        },
        // 5: in_cover = true (PlanOnly — used in dead-end branch to verify undo!)
        FactEffect {
            key: FactKey(2),
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanOnly,
        },
    ];

    // Tasks:
    // 0: Root (Compound):
    //    m0: if health <= 0.35 -> [TakeCover(3), Heal(4)]
    //    m1: if enemy_visible -> [EngageSub(1)]
    //    m2: fallback -> [Patrol(7)]
    // 1: EngageSub (Compound):
    //    m0 (burst — backtracks if ammo < 2!): [PrepAim(5), BurstFire(6)]
    //    m1 (single shot): [ReloadIfNeeded(2), SingleFire(8)]
    // 2: ReloadIfNeeded (Compound):
    //    m0: if ammo >= 1 -> [] (empty no-op method!)
    //    m1: -> [Reload(9)]
    // 3: TakeCover (Prim, action 1, target Slot(1), eff: in_cover=true)
    // 4: Heal (Prim, action 2, target None, precond: in_cover==true -> wait, let's use cond 4? No, no precond)
    // 5: PrepAim (Prim, action 3, target None, eff: planned_prep=true (PlanOnly), in_cover=true (PlanOnly))
    // 6: BurstFire (Prim, action 4, target_fact=5, precond: [planned_prep==true, ammo>=2], eff: ammo-=1)
    // 7: Patrol (Prim, action 5, target None)
    // 8: SingleFire (Prim, action 6, target_fact=5, precond: [ammo>=1, has_ammo==true], eff: ammo-=1)
    // 9: Reload (Prim, action 7, target None, eff: ammo+=3, has_ammo=true)
    let methods = [
        // Root (0..3)
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 1,
            subtask_start: 0,
            subtask_len: 2,
        },
        MethodDef {
            method_index: 1,
            precond_start: 2,
            precond_len: 1,
            subtask_start: 2,
            subtask_len: 1,
        },
        MethodDef {
            method_index: 2,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 3,
            subtask_len: 1,
        },
        // EngageSub (3..5)
        MethodDef {
            method_index: 0,
            precond_start: 4,
            precond_len: 1,
            subtask_start: 4,
            subtask_len: 2,
        },
        MethodDef {
            method_index: 1,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 6,
            subtask_len: 2,
        },
        // ReloadIfNeeded (5..7)
        MethodDef {
            method_index: 0,
            precond_start: 3,
            precond_len: 1,
            subtask_start: 8,
            subtask_len: 0,
        },
        MethodDef {
            method_index: 1,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 8,
            subtask_len: 1,
        },
    ];
    let subtasks = [
        TaskId(3),
        TaskId(4), // 0..2
        TaskId(1), // 2..3
        TaskId(7), // 3..4
        TaskId(5),
        TaskId(6), // 4..6
        TaskId(2),
        TaskId(8), // 6..8
        TaskId(9), // 8..9
    ];
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 3,
        },
        TaskDef::Compound {
            method_start: 3,
            method_len: 2,
        },
        TaskDef::Compound {
            method_start: 5,
            method_len: 2,
        },
        TaskDef::Primitive {
            action: ActionId(1),
            default_target: TargetKey::Slot(SlotId(1)),
            target_fact: None,
            precond_start: 1,
            precond_len: 1,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 1,
        },
        TaskDef::Primitive {
            action: ActionId(2),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 0,
        },
        TaskDef::Primitive {
            action: ActionId(3),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 1,
            effect_len: 1,
        },
        TaskDef::Primitive {
            action: ActionId(4),
            default_target: TargetKey::None,
            target_fact: Some(FactKey(5)),
            precond_start: 5,
            precond_len: 2,
            exec_cond_start: 2,
            exec_cond_len: 1,
            effect_start: 2,
            effect_len: 1,
        },
        TaskDef::Primitive {
            action: ActionId(5),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 0,
        },
        TaskDef::Primitive {
            action: ActionId(6),
            default_target: TargetKey::None,
            target_fact: Some(FactKey(5)),
            precond_start: 3,
            precond_len: 1,
            exec_cond_start: 2,
            exec_cond_len: 1,
            effect_start: 2,
            effect_len: 1,
        },
        TaskDef::Primitive {
            action: ActionId(7),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 3,
            effect_len: 2,
        },
    ];

    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &effects,
    })
    .unwrap();

    // Independent pure-std reference mirror (zero shared code!).
    let ref_tasks = vec![
        RefTask::Compound(vec![
            RefMethod {
                index: 0,
                preconds: vec![RefCond::ScoreLte(4, low_hp.to_bits())],
                subtasks: vec![3, 4],
            },
            RefMethod {
                index: 1,
                preconds: vec![RefCond::Eq(3, RefFact::Bool(true))],
                subtasks: vec![1],
            },
            RefMethod {
                index: 2,
                preconds: vec![],
                subtasks: vec![7],
            },
        ]),
        RefTask::Compound(vec![
            RefMethod {
                index: 0,
                preconds: vec![RefCond::ScoreGte(4, ok_hp.to_bits())],
                subtasks: vec![5, 6],
            },
            RefMethod {
                index: 1,
                preconds: vec![],
                subtasks: vec![2, 8],
            },
        ]),
        RefTask::Compound(vec![
            RefMethod {
                index: 0,
                preconds: vec![RefCond::IntGte(1, 1)],
                subtasks: vec![],
            },
            RefMethod {
                index: 1,
                preconds: vec![],
                subtasks: vec![9],
            },
        ]),
        RefTask::Primitive {
            action: 1,
            default_target: RefTarget::Slot(1),
            target_fact: None,
            preconds: vec![RefCond::Eq(2, RefFact::Bool(false))],
            effects: vec![RefEff::Set(2, RefFact::Bool(true))],
        },
        RefTask::Primitive {
            action: 2,
            default_target: RefTarget::None,
            target_fact: None,
            preconds: vec![],
            effects: vec![],
        },
        RefTask::Primitive {
            action: 3,
            default_target: RefTarget::None,
            target_fact: None,
            preconds: vec![],
            effects: vec![RefEff::Set(6, RefFact::Bool(true))],
        },
        RefTask::Primitive {
            action: 4,
            default_target: RefTarget::None,
            target_fact: Some(5),
            preconds: vec![RefCond::Eq(6, RefFact::Bool(true)), RefCond::IntGte(1, 2)],
            effects: vec![RefEff::AddInt(1, -1)],
        },
        RefTask::Primitive {
            action: 5,
            default_target: RefTarget::None,
            target_fact: None,
            preconds: vec![],
            effects: vec![],
        },
        RefTask::Primitive {
            action: 6,
            default_target: RefTarget::None,
            target_fact: Some(5),
            preconds: vec![RefCond::IntGte(1, 1)],
            effects: vec![RefEff::AddInt(1, -1)],
        },
        RefTask::Primitive {
            action: 7,
            default_target: RefTarget::None,
            target_fact: None,
            preconds: vec![],
            effects: vec![RefEff::AddInt(1, 3), RefEff::Set(0, RefFact::Bool(true))],
        },
    ];

    (domain, ref_tasks)
}

#[test]
fn small_domain_exhaustive_reference_agreement_across_randomized_facts_and_slicing() {
    let _guard = DeterministicFpGuard::enter();
    let (domain, ref_tasks) = build_tactical_pair();
    let limits = default_limits(16);
    let mut rng = SplitMix64::new(0x000A_3DF5_1234);

    for case in 0..60u64 {
        let has_ammo = (rng.next_u64() & 1) == 1;
        let ammo_count = (rng.next_u64() % 4) as i32;
        let in_cover = (rng.next_u64() & 1) == 1;
        let enemy_visible = (rng.next_u64() & 1) == 1;
        let hp = NormalizedScore::try_new(((rng.next_u64() % 101) as f32) / 100.0).unwrap();
        let enemy = TargetKey::Entity(100 + (rng.next_u64() % 5));

        let init_facts = [
            FactValue::Bool(has_ammo),
            FactValue::Integer(ammo_count),
            FactValue::Bool(in_cover),
            FactValue::Bool(enemy_visible),
            FactValue::Score(hp),
            FactValue::Target(enemy),
            FactValue::Bool(false),
        ];
        let ref_facts: Vec<RefFact> = init_facts.iter().copied().map(to_ref_fact).collect();
        let expected = ref_plan_exhaustive(&ref_tasks, 0, &ref_facts, limits.max_depth, None);

        let mut base_digest = None;
        for slice_budget in [1u32, 2, 3, 5, 100] {
            let mut planner = HtnPlanner::new_owned(&domain, limits, AgentId(case + 1)).unwrap();
            for (k, &v) in init_facts.iter().enumerate() {
                planner.set_fact(FactKey(k as u16), v).unwrap();
            }
            planner
                .begin_plan(TaskId(0), Tick(0), TickDelta(200), false)
                .unwrap();
            let (outcome, _) = finish_and_publish(&mut planner, Tick(0), slice_budget);

            match &expected {
                Some(exp) => {
                    assert_eq!(
                        outcome,
                        PlanOutcome::Ready,
                        "case={case} slice={slice_budget}"
                    );
                    let got_steps: Vec<RefStep> = planner
                        .active_plan()
                        .iter()
                        .map(|s| RefStep {
                            task: usize::from(s.task.0),
                            action: s.action.0,
                            target: to_ref_target(s.target),
                        })
                        .collect();
                    assert_eq!(got_steps, exp.steps, "case={case} slice={slice_budget}");
                    assert_eq!(planner.active_mtr(), exp.mtr.as_slice());
                }
                None => {
                    assert_eq!(
                        outcome,
                        PlanOutcome::NoPlan,
                        "case={case} slice={slice_budget}"
                    );
                    assert!(planner.active_plan().is_empty());
                }
            }
            let d = planner.canonical_digest();
            if let Some(prev) = base_digest {
                assert_eq!(d, prev, "digest differed by slice_budget={slice_budget}");
            } else {
                base_digest = Some(d);
            }
        }
    }
}

#[test]
fn backtrack_undo_stack_never_leaks_shadow_facts() {
    let _guard = DeterministicFpGuard::enter();
    // Fact 0: counter (Int=10), Fact 1: flag (Bool=false).
    // Method 0: [MutateBoth (counter+=5, flag=true), AlwaysFail (requires counter==999)]
    // Method 1: [VerifyClean (requires counter==10 AND flag==false)]
    let facts = [
        FactDef {
            kind: FactKind::Integer,
            default: FactValue::Integer(10),
        },
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
    ];
    let conditions = [
        FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Integer(999),
        },
        FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Integer(10),
        },
        FactCondition::Eq {
            key: FactKey(1),
            value: FactValue::Bool(false),
        },
    ];
    let effects = [
        FactEffect {
            key: FactKey(0),
            op: FactEffectOp::AddInt(5),
            effect_type: EffectType::PlanOnly,
        },
        FactEffect {
            key: FactKey(1),
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanAndExecute,
        },
    ];
    let methods = [
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 0,
            subtask_len: 2,
        },
        MethodDef {
            method_index: 1,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 2,
            subtask_len: 1,
        },
    ];
    let subtasks = [TaskId(1), TaskId(2), TaskId(3)];
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 2,
        },
        TaskDef::Primitive {
            action: ActionId(1),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 2,
        },
        TaskDef::Primitive {
            action: ActionId(2),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 1,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 0,
        },
        TaskDef::Primitive {
            action: ActionId(3),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 1,
            precond_len: 2,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 0,
        },
    ];
    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &effects,
    })
    .unwrap();

    let mut planner = HtnPlanner::new_owned(&domain, default_limits(4), AgentId(1)).unwrap();
    planner
        .begin_plan(TaskId(0), Tick(0), TickDelta(20), false)
        .unwrap();
    let (out, _) = finish_and_publish(&mut planner, Tick(0), 2);
    assert_eq!(out, PlanOutcome::Ready);
    assert_eq!(planner.active_plan().len(), 1);
    assert_eq!(planner.active_plan()[0].action, ActionId(3));
    assert_eq!(planner.active_mtr(), &[1]);
    // Committed facts untouched by planning!
    assert_eq!(planner.fact(FactKey(0)), Some(FactValue::Integer(10)));
    assert_eq!(planner.fact(FactKey(1)), Some(FactValue::Bool(false)));
}

#[test]
fn mtr_strict_lexicographic_ordering_and_replan_no_thrash() {
    let _guard = DeterministicFpGuard::enter();
    assert_eq!(compare_mtr(&[0, 1], &[0, 2]), Ordering::Less);
    assert_eq!(compare_mtr(&[0], &[0, 0]), Ordering::Less);
    assert_eq!(compare_mtr(&[0, 1], &[0, 1]), Ordering::Equal);
    assert!(!is_strictly_better_mtr(&[0, 1], &[0, 1]));
    assert!(is_strictly_better_mtr(&[0], &[0, 0]));
    assert!(mtr_prefix_cannot_beat(&[0, 1], &[0, 1]));
    assert!(mtr_prefix_cannot_beat(&[1], &[0, 5]));
    assert!(!mtr_prefix_cannot_beat(&[0], &[0, 1]));

    let (domain, _) = build_tactical_pair();
    let mut planner = HtnPlanner::new_owned(&domain, default_limits(16), AgentId(1)).unwrap();
    // Start with enemy_visible=true, health=0.8, ammo=1 -> chooses MTR [1, 1, 0] (SingleFire).
    planner.set_fact(FactKey(1), FactValue::Integer(1)).unwrap();
    planner
        .begin_plan(TaskId(0), Tick(0), TickDelta(20), false)
        .unwrap();
    let (out, t1) = finish_and_publish(&mut planner, Tick(0), 50);
    assert_eq!(out, PlanOutcome::Ready);
    assert_eq!(planner.active_mtr(), &[1, 1, 0]);

    // Strict replan with unchanged facts -> equal MTR [1, 1, 0] is NOT strictly better -> NoPlan,
    // incumbent plan remains undisturbed!
    planner
        .begin_plan(TaskId(0), t1, TickDelta(20), true)
        .unwrap();
    let (replan_eq, t2) = finish_and_publish(&mut planner, t1, 50);
    assert_eq!(replan_eq, PlanOutcome::NoPlan);
    assert_eq!(planner.active_mtr(), &[1, 1, 0]);

    // Now ammo increases to 3 -> BurstFire MTR [1, 0] < [1, 1, 0] strictly beats incumbent!
    planner.set_fact(FactKey(1), FactValue::Integer(3)).unwrap();
    planner
        .begin_plan(TaskId(0), t2, TickDelta(20), true)
        .unwrap();
    let (replan_better, _) = finish_and_publish(&mut planner, t2, 50);
    assert_eq!(replan_better, PlanOutcome::Ready);
    assert_eq!(planner.active_mtr(), &[1, 0]);
}

#[test]
fn cumulative_expansion_precedence_cyclic_bounds_and_capacity_vs_no_plan() {
    let _guard = DeterministicFpGuard::enter();
    // Cyclic domain: Task 0 (Compound) has 2 methods: m0 -> [Task 0, Task 0], m1 -> [Task 0].
    let facts = [FactDef {
        kind: FactKind::Bool,
        default: FactValue::Bool(false),
    }];
    let methods = [
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 0,
            subtask_len: 2,
        },
        MethodDef {
            method_index: 1,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 0,
            subtask_len: 1,
        },
    ];
    let subtasks = [TaskId(0), TaskId(0)];
    let tasks = [TaskDef::Compound {
        method_start: 0,
        method_len: 2,
    }];
    let cyclic = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &[],
        effects: &[],
    })
    .unwrap();

    // Case A: `max_expansions = 5`, slice 1 spends 3, slice 2 spends 2 -> hits `5 == max_expansions`
    // AND `slice_remaining == 0` simultaneously -> MUST report `ExpansionLimitReached`, NOT `BudgetExhausted`!
    let lim = PlannerLimits {
        max_depth: 10,
        max_frames: 16,
        max_facts: 4,
        max_expansions: 5,
        max_plan_steps: 8,
        max_undo_entries: 8,
    };
    let mut p = HtnPlanner::new_owned(&cyclic, lim, AgentId(1)).unwrap();
    p.begin_plan(TaskId(0), Tick(0), TickDelta(50), false)
        .unwrap();
    let (o1, _) = p.step_plan(Tick(0), 3);
    assert_eq!(o1, PlanOutcome::BudgetExhausted);
    assert_eq!(p.expansions_used(), 3);
    let (o2, _) = p.step_plan(Tick(1), 2);
    assert_eq!(o2, PlanOutcome::ExpansionLimitReached);
    assert_eq!(p.expansions_used(), 5);
    assert!(!p.is_search_active());

    // Calling step_plan again without a fresh `begin_plan` does NOT reset cumulative counter!
    let (o3, _) = p.step_plan(Tick(2), 10);
    assert_eq!(o3, PlanOutcome::ExpansionLimitReached);
    assert_eq!(p.expansions_used(), 5);

    // Case B: `max_frames = 1` distinguishes `CapacityExceeded` from exhaustive `NoPlan`!
    let tiny_frames = PlannerLimits {
        max_depth: 5,
        max_frames: 1,
        max_facts: 4,
        max_expansions: 100,
        max_plan_steps: 8,
        max_undo_entries: 8,
    };
    let mut p_cap = HtnPlanner::new_owned(&cyclic, tiny_frames, AgentId(2)).unwrap();
    p_cap
        .begin_plan(TaskId(0), Tick(0), TickDelta(50), false)
        .unwrap();
    let (oc, _) = p_cap.step_plan(Tick(0), 100);
    assert_eq!(oc, PlanOutcome::CapacityExceeded);

    // Case C: Single-branch cycle bounded by `max_depth = 3` terminates cleanly with `NoPlan`!
    let one_m = [MethodDef {
        method_index: 0,
        precond_start: 0,
        precond_len: 0,
        subtask_start: 0,
        subtask_len: 1,
    }];
    let one_cycle = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &[TaskDef::Compound {
            method_start: 0,
            method_len: 1,
        }],
        methods: &one_m,
        subtasks: &[TaskId(0)],
        conditions: &[],
        effects: &[],
    })
    .unwrap();
    let mut p_cyc = HtnPlanner::new_owned(&one_cycle, default_limits(4), AgentId(3)).unwrap();
    p_cyc
        .begin_plan(TaskId(0), Tick(0), TickDelta(50), false)
        .unwrap();
    let (o_cyc, _) = p_cyc.step_plan(Tick(0), 100);
    assert_eq!(o_cyc, PlanOutcome::NoPlan);
}

#[test]
fn pause_plan_continuation_resumes_from_new_committed_facts() {
    let _guard = DeterministicFpGuard::enter();
    // Fact 0: threat_high (Bool=false), Fact 1: scouted (Bool=false).
    // Root(0) -> [Scout(2), PausePlan(3), React(1)]
    // React(1): m0 if threat_high -> [Retreat(4)], m1 -> [Advance(5)]
    let facts = [
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
    ];
    let conditions = [FactCondition::Eq {
        key: FactKey(0),
        value: FactValue::Bool(true),
    }];
    let effects = [FactEffect {
        key: FactKey(1),
        op: FactEffectOp::Set(FactValue::Bool(true)),
        effect_type: EffectType::PlanAndExecute,
    }];
    let methods = [
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 0,
            subtask_len: 3,
        },
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 1,
            subtask_start: 3,
            subtask_len: 1,
        },
        MethodDef {
            method_index: 1,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 4,
            subtask_len: 1,
        },
    ];
    let subtasks = [TaskId(2), TaskId(3), TaskId(1), TaskId(4), TaskId(5)];
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 1,
        },
        TaskDef::Compound {
            method_start: 1,
            method_len: 2,
        },
        TaskDef::Primitive {
            action: ActionId(10),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 1,
        },
        TaskDef::PausePlan,
        TaskDef::Primitive {
            action: ActionId(20),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 0,
        },
        TaskDef::Primitive {
            action: ActionId(30),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 0,
        },
    ];
    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &effects,
    })
    .unwrap();

    let mut planner = HtnPlanner::new_owned(&domain, default_limits(4), AgentId(1)).unwrap();
    planner
        .begin_plan(TaskId(0), Tick(0), TickDelta(20), false)
        .unwrap();
    let (out, t1) = finish_and_publish(&mut planner, Tick(0), 20);
    assert_eq!(out, PlanOutcome::Pending);
    assert_eq!(planner.active_plan().len(), 1);
    assert_eq!(planner.active_plan()[0].action, ActionId(10));
    assert!(!planner.is_awaiting_pause_continuation());

    // Complete Scout -> applies `scouted = true`, reaches PausePlan continuation!
    accept_and_complete_step(&mut planner, Tick(t1.0 + 1), 1);
    assert_eq!(planner.fact(FactKey(1)), Some(FactValue::Bool(true)));
    assert!(planner.is_awaiting_pause_continuation());

    // Host observes `threat_high = true` after scouting -> resuming chooses Retreat(20)!
    planner.set_fact(FactKey(0), FactValue::Bool(true)).unwrap();
    let t2 = Tick(t1.0 + 2);
    planner.begin_resume_pause(t2, TickDelta(20)).unwrap();
    let (out2, _) = finish_and_publish(&mut planner, t2, 20);
    assert_eq!(out2, PlanOutcome::Ready);
    assert_eq!(planner.active_plan().len(), 1);
    assert_eq!(planner.active_plan()[0].action, ActionId(20));
}

#[test]
fn zero_speculative_poisoning_forced_rejection_at_every_step_and_exec_invalidation() {
    let _guard = DeterministicFpGuard::enter();
    // Build a 3-step sequential plan where EVERY step has a PlanAndExecute counter increment
    // AND an ExecutingCondition (`abort_flag == false`), all competing for an exclusive Core slot!
    let mut bb = BrainBuilder::new(1, 1);
    let slot_pool = bb.add_quota_pool("exclusive_op", 1, true);
    let root_s = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let a0 = bb.add_action(
        "step0",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(5)
            .resources(ResourceMask(1))
            .quota(slot_pool, TickDelta(3))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let a1 = bb.add_action(
        "step1",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(5)
            .resources(ResourceMask(1))
            .quota(slot_pool, TickDelta(3))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let a2 = bb.add_action(
        "step2",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(5)
            .resources(ResourceMask(1))
            .quota(slot_pool, TickDelta(3))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let blocker = bb.add_action(
        "blocker_high_prio",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(50) // strictly outranks HTN steps -> forces arbitration rejection!
            .resources(ResourceMask(1))
            .quota(slot_pool, TickDelta(1))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    for a in [a0, a1, a2, blocker] {
        bb.scope_action(root_s, a);
    }
    let built = bb.build().unwrap();

    // HTN domain: fact 0 = progress (Int=0), fact 1 = ok_to_run (Bool=true).
    let facts = [
        FactDef {
            kind: FactKind::Integer,
            default: FactValue::Integer(0),
        },
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(true),
        },
    ];
    let conditions = [FactCondition::Eq {
        key: FactKey(1),
        value: FactValue::Bool(true),
    }];
    let effects = [FactEffect {
        key: FactKey(0),
        op: FactEffectOp::AddInt(1),
        effect_type: EffectType::PlanAndExecute,
    }];
    let methods = [MethodDef {
        method_index: 0,
        precond_start: 0,
        precond_len: 0,
        subtask_start: 0,
        subtask_len: 3,
    }];
    let subtasks = [TaskId(1), TaskId(2), TaskId(3)];
    let mk_prim = |act: ActionId| TaskDef::Primitive {
        action: act,
        default_target: TargetKey::Slot(SlotId(7)),
        target_fact: None,
        precond_start: 0,
        precond_len: 0,
        exec_cond_start: 0,
        exec_cond_len: 1,
        effect_start: 0,
        effect_len: 1,
    };
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 1,
        },
        mk_prim(a0.0),
        mk_prim(a1.0),
        mk_prim(a2.0),
    ];
    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &effects,
    })
    .unwrap();

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    kernel.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap(); // blocker
    kernel.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap(); // HTN agent
    let mut batches = [BatchOutput::new_owned(16, 16, false)];
    let mut trace = NoopTrace;

    let mut planner = HtnPlanner::new_owned(&domain, default_limits(4), AgentId(2)).unwrap();
    planner
        .begin_plan(TaskId(0), Tick(0), TickDelta(20), false)
        .unwrap();
    let (out, mut tick) = finish_and_publish(&mut planner, Tick(0), 20);
    assert_eq!(out, PlanOutcome::Ready);
    assert_eq!(planner.active_plan().len(), 3);

    // Force arbitration rejection at EVERY step (0, 1, 2) before letting it succeed!
    for expected_step in 0..3usize {
        let step = planner.current_step().unwrap();
        let action_def = &built.brain.actions()[usize::from(step.action.0)];
        let prop_htn = planner
            .propose_current_step(action_def, UtilityValue::try_new(0.9).unwrap(), false)
            .unwrap()
            .unwrap();
        // High-priority blocker claims the exact same Slot(7)!
        let blocker_def = &built.brain.actions()[usize::from(blocker.0.0)];
        let prop_block = krisix::quota::ActionProposal {
            agent: AgentId(1),
            channel: blocker_def.channel,
            action: blocker_def.id,
            target: TargetKey::Slot(SlotId(7)),
            priority: blocker_def.priority,
            resources: blocker_def.resources,
            utility: UtilityValue::try_new(1.0).unwrap(),
            is_incumbent: false,
            quota_pool: blocker_def.quota_pool,
            quota_lease_ticks: blocker_def.quota_lease_ticks,
        };
        kernel.push_external_proposal(prop_block).unwrap();
        kernel.push_external_proposal(prop_htn).unwrap();

        let plan = kernel
            .plan_tick(&EmptyWorld, tick, 0, &mut trace, None)
            .unwrap();
        batches[0].clear(false);
        kernel
            .run_batch(
                &plan,
                0..plan.work_count,
                &EmptyWorld,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batches[0],
            )
            .unwrap();
        let pk = kernel.prepare_commit(&plan, &batches).unwrap();
        let _ = kernel.publish_commit(pk, &batches, &mut trace, None);

        // Core rejected Agent 2!
        assert!(kernel.active_execution(AgentId(2), ChannelId(0)).is_none());
        let ph = planner
            .prepare_commit(tick, StepCommitOutcome::Rejected)
            .unwrap();
        planner.publish_commit(ph);

        // ZERO SPECULATIVE POISONING: cursor, committed facts, and active MTR are IDENTICAL!
        assert_eq!(planner.last_outcome(), Some(PlanOutcome::Rejected));
        assert_eq!(planner.active_cursor(), expected_step);
        assert_eq!(
            planner.fact(FactKey(0)),
            Some(FactValue::Integer(expected_step as i32))
        );
        assert_eq!(planner.active_mtr(), &[0]);

        // Compare against a freshly rebuilt planner from committed facts: MUST choose the same next step!
        let mut rebuilt = HtnPlanner::new_owned(&domain, default_limits(4), AgentId(2)).unwrap();
        for (k, &v) in planner.committed_facts().iter().enumerate() {
            rebuilt.set_fact(FactKey(k as u16), v).unwrap();
        }
        rebuilt
            .begin_plan(TaskId(0), tick, TickDelta(20), false)
            .unwrap();
        let _ = finish_and_publish(&mut rebuilt, tick, 20);
        assert_eq!(rebuilt.active_plan()[expected_step], step);

        // Next tick (blocker's 1-tick lease expired): HTN step now wins and completes!
        tick = Tick(tick.0 + 1);
        kernel.push_external_proposal(prop_htn).unwrap();
        let plan2 = kernel
            .plan_tick(&EmptyWorld, tick, 0, &mut trace, None)
            .unwrap();
        batches[0].clear(false);
        kernel
            .run_batch(
                &plan2,
                0..plan2.work_count,
                &EmptyWorld,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batches[0],
            )
            .unwrap();
        let pk2 = kernel.prepare_commit(&plan2, &batches).unwrap();
        let accepted_key = kernel
            .prepared_verdict(&pk2, AgentId(2), ChannelId(0))
            .unwrap()
            .unwrap()
            .feedback_key
            .unwrap();
        let ph_in = planner
            .prepare_commit(tick, StepCommitOutcome::AcceptedInFlight(accepted_key))
            .unwrap();
        let _ = kernel.publish_commit(pk2, &batches, &mut trace, None);
        planner.publish_commit(ph_in);
        let live = kernel.active_execution(AgentId(2), ChannelId(0)).unwrap();
        assert_eq!(live.action, step.action);
        assert_eq!(live.feedback_key(AgentId(2), ChannelId(0)), accepted_key);
        // Settle completion feedback on next tick.
        kernel
            .push_feedback(ActionFeedback {
                key: accepted_key,
                status: TaskStatus::Success,
            })
            .unwrap();
        let ph_done = planner
            .prepare_commit(tick, StepCommitOutcome::StepCompleted(accepted_key))
            .unwrap();
        planner.publish_commit(ph_done);
        assert_eq!(
            planner.fact(FactKey(0)),
            Some(FactValue::Integer((expected_step + 1) as i32))
        );
        tick = Tick(tick.0 + 1);
    }

    // Now test ExecutingConditions invalidation + mandatory timeout at zero slice budget!
    planner
        .begin_plan(TaskId(0), tick, TickDelta(3), false)
        .unwrap();
    // Zero slice budget at deadline terminates cleanly (`Invalidated`, NOT resumable `BudgetExhausted`)
    // and emits mandatory wake!
    let (out_to, wake) = planner.step_plan(Tick(tick.0 + 3), 0);
    assert_eq!(out_to, PlanOutcome::Invalidated);
    assert!(!planner.is_search_active());
    assert_eq!(wake.unwrap().agent, AgentId(2));
    assert_eq!(wake.unwrap().tag, 0);

    // Replan, publish, then flip `ok_to_run = false` -> `ExecutingConditions` invalidates plan!
    let t_re = Tick(tick.0 + 4);
    planner
        .begin_plan(TaskId(0), t_re, TickDelta(10), false)
        .unwrap();
    let (_, t_pub) = finish_and_publish(&mut planner, t_re, 20);
    planner
        .set_fact(FactKey(1), FactValue::Bool(false))
        .unwrap();
    assert!(!planner.executing_conditions_hold());
    assert!(
        planner
            .propose_current_step(
                &built.brain.actions()[0],
                UtilityValue::try_new(0.8).unwrap(),
                false
            )
            .unwrap()
            .is_none()
    );
    let pinv = planner
        .prepare_commit(Tick(t_pub.0 + 1), StepCommitOutcome::None)
        .unwrap();
    planner.publish_commit(pinv);
    assert_eq!(planner.last_outcome(), Some(PlanOutcome::Invalidated));
    assert!(planner.active_plan().is_empty());
}

#[test]
fn joint_core_spatial_htn_transaction_failure_injection_and_rollback_chaos() {
    let _guard = DeterministicFpGuard::enter();
    let (domain, _) = build_tactical_pair();

    let mut bb = BrainBuilder::new(1, 1);
    let pool = bb.add_quota_pool("cover", 1, true);
    let root_s = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    // ID 0 is a competing EQS reservation. IDs 1..=7 follow the tactical domain.
    for (i, name) in [
        "reserve", "cover", "heal", "aim", "burst", "patrol", "single", "reload",
    ]
    .iter()
    .enumerate()
    {
        let mut draft = ActionDraft::new(ChannelId(0))
            .priority(if i == 0 { 20 } else { 10 })
            .resources(ResourceMask(1))
            .targeted(matches!(i, 0 | 1 | 4 | 6))
            .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity());
        if i <= 1 {
            draft = draft.quota(pool, TickDelta(3));
        }
        let action = bb.add_action(name, draft);
        assert_eq!(action.0, ActionId(i as u16));
        bb.scope_action(root_s, action);
    }
    let built = bb.build().unwrap();
    let reservation = &built.brain.actions()[0];

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    kernel.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    let gcfg = GridConfig {
        chunk_size: 4,
        chunks_x: 2,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
        layout_skew: FieldLayoutSkew(32),
        max_portals: 0,
        tile_pool_pages: 96,
    };
    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    let mut eqs = EqsPool::new_owned(4, 2).unwrap();
    let mut htn = HtnPlanner::new_owned(&domain, default_limits(16), AgentId(1)).unwrap();

    // Inject HTN restore failure -> ZERO subsystems mutated!
    let mut ks = kernel.alloc_snapshot().unwrap();
    let mut gs = grid.alloc_snapshot().unwrap();
    let mut es = eqs.alloc_snapshot();
    let mut hs = htn.alloc_snapshot();
    let bad_hs = htn.alloc_snapshot();
    kernel.capture(&mut ks).unwrap();
    grid.capture(&mut gs).unwrap();
    eqs.capture(&mut es).unwrap();
    htn.capture(&mut hs).unwrap();
    // `bad_hs` is uncaptured (`!bad_hs.is_valid()`), triggering HTN prepare_restore failure.
    assert!(!bad_hs.is_valid());

    htn.set_fact(FactKey(1), FactValue::Integer(9)).unwrap();
    let live_d = (
        kernel.canonical_digest(),
        grid.canonical_digest(),
        eqs.canonical_digest(),
        htn.canonical_digest(),
    );
    let fail_res = (|| -> Result<(), &'static str> {
        let pk = kernel.prepare_restore(&ks).map_err(|_| "core")?;
        let pg = grid.prepare_restore(&gs).map_err(|_| "grid")?;
        let pe = eqs.prepare_restore(&es).map_err(|_| "eqs")?;
        let ph = htn.prepare_restore(&bad_hs).map_err(|_| "htn")?;
        kernel.publish_restore(pk);
        grid.publish_restore(pg);
        eqs.publish_restore(pe);
        htn.publish_restore(ph);
        Ok(())
    })();
    assert_eq!(fail_res, Err("htn"));
    assert_eq!(
        (
            kernel.canonical_digest(),
            grid.canonical_digest(),
            eqs.canonical_digest(),
            htn.canonical_digest()
        ),
        live_d
    );
    grid.recycle(&mut gs);

    // 100-tick 4-subsystem nested 1..=6 frame rollback chaos!
    let mut k_ring: Vec<_> = (0..16).map(|_| kernel.alloc_snapshot().unwrap()).collect();
    let mut g_ring: Vec<_> = (0..16).map(|_| grid.alloc_snapshot().unwrap()).collect();
    let mut e_ring: Vec<_> = (0..16).map(|_| eqs.alloc_snapshot()).collect();
    let mut h_ring: Vec<_> = (0..16).map(|_| htn.alloc_snapshot()).collect();
    let mut d_ring = vec![([0u8; 32], [0u8; 32], [0u8; 32], [0u8; 32]); 16];

    let mut batches = [BatchOutput::new_owned(16, 16, false)];
    let mut trace = NoopTrace;
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];
    let cover_slots = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    struct Src<'a>(SourceStamp, &'a [TargetKey]);
    impl CandidateSource for Src<'_> {
        fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
            (self.0, self.1)
        }
    }

    let mut rng = SplitMix64::new(0xA3_9999_7777);
    let mut cur_tick = 0u64;
    let mut oldest_valid = 0u64;
    let mut query = None;
    let mut query_ring = [None; 16];
    let mut cover_submitted = false;
    let (mut submitted, mut accepted, mut rejected, mut completed, mut ready, mut rollbacks) =
        (0, 0, 0, 0, 0, 0);
    for _step in 0..100u64 {
        let slot = (cur_tick as usize) % 16;
        kernel.capture(&mut k_ring[slot]).unwrap();
        grid.capture(&mut g_ring[slot]).unwrap();
        eqs.capture(&mut e_ring[slot]).unwrap();
        query_ring[slot] = query;
        htn.capture(&mut h_ring[slot]).unwrap();
        d_ring[slot] = (
            kernel.canonical_digest(),
            grid.canonical_digest(),
            eqs.canonical_digest(),
            htn.canonical_digest(),
        );
        if cur_tick >= 16 {
            oldest_valid = oldest_valid.max(cur_tick - 15);
        }

        // Spatial step -> host projects health/ammo -> HTN sliced plan -> Core commit!
        let _ = grid.step_slice(Tick(cur_tick), 16, SimdMode::Auto).unwrap();
        let src = Src(grid.source_stamp(), &cover_slots);
        let now = Tick(cur_tick);
        let agent = AgentId(1);
        let channel = ChannelId(0);
        if query.is_none() {
            query = Some(
                eqs.submit(
                    EqsRequest {
                        agent,
                        top_k: 2,
                        restart_policy: EqsRestartPolicy::FailOnChange,
                        timeout: TickDelta(4),
                    },
                    src.0,
                    now,
                )
                .unwrap(),
            );
        }
        let (_, wake_count) = eqs
            .step_queries(now, 4, &src, |_, _| Some(UtilityValue::ONE), &mut wakes)
            .unwrap();
        for &wake in &wakes[..wake_count] {
            kernel.push_extension_mandatory(wake).unwrap();
        }
        let id = query.unwrap();
        let mut competitor = None;
        match eqs.status_at_stamp(id, now, src.0).unwrap() {
            krisix_spatial::EqsStatus::InProgress => (),
            status => {
                if status == krisix_spatial::EqsStatus::Ready {
                    competitor = propose_reservation_from_eqs(
                        &eqs,
                        id,
                        now,
                        src.0,
                        agent,
                        reservation,
                        |_| false,
                        |_| true,
                    )
                    .unwrap();
                    assert!(competitor.is_some());
                    ready += 1;
                }
                assert!(eqs.release(id));
                query = None;
            }
        }
        if !htn.is_search_active() && !htn.has_staged_plan() && htn.active_plan().is_empty() {
            let low = (rng.next_u64() & 1) == 0;
            htn.set_fact(
                FactKey(4),
                FactValue::Score(NormalizedScore::try_new(if low { 0.2 } else { 0.8 }).unwrap()),
            )
            .unwrap();
            htn.set_fact(FactKey(2), FactValue::Bool(false)).unwrap();
            htn.begin_plan(TaskId(0), Tick(cur_tick), TickDelta(10), false)
                .unwrap();
        }
        let (_, wake_opt) = htn.step_plan(Tick(cur_tick), 2);
        if let Some(w) = wake_opt {
            kernel.push_extension_mandatory(w).unwrap();
        }
        let active_key = htn.active_step_key();
        if let Some(exec) = kernel.active_execution(agent, channel) {
            if let Some(key) = active_key {
                let step = htn.current_step().unwrap();
                assert_eq!((exec.action, exec.target), (step.action, step.target));
                assert_eq!(exec.feedback_key(agent, channel), key);
            } else {
                assert_eq!(exec.action, reservation.id);
            }
            kernel
                .push_feedback(ActionFeedback {
                    key: exec.feedback_key(agent, channel),
                    status: TaskStatus::Success,
                })
                .unwrap();
        } else {
            assert!(active_key.is_none());
        }
        let mut proposed = None;
        if active_key.is_none()
            && let Some(step) = htn.current_step()
        {
            let def = &built.brain.actions()[usize::from(step.action.0)];
            let prop = htn
                .propose_current_step(def, UtilityValue::try_new(0.9).unwrap(), false)
                .unwrap()
                .unwrap();
            kernel.push_external_proposal(prop).unwrap();
            proposed = Some(prop);
            cover_submitted |= prop.action == ActionId(1);
            submitted += 1;
            if let Some(other) = competitor {
                kernel.push_external_proposal(other).unwrap();
            }
        }
        let plan = kernel
            .plan_tick(&EmptyWorld, Tick(cur_tick), 4, &mut trace, None)
            .unwrap();
        assert_eq!(plan.stale_feedback_count, 0);
        batches[0].clear(false);
        kernel
            .run_batch(
                &plan,
                0..plan.work_count,
                &EmptyWorld,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batches[0],
            )
            .unwrap();
        let pk = kernel.prepare_commit(&plan, &batches).unwrap();
        let pg = grid.prepare_commit(Tick(cur_tick)).unwrap();
        let step_outcome = if let Some(prop) = proposed {
            let verdict = kernel
                .prepared_verdict(&pk, agent, channel)
                .unwrap()
                .unwrap();
            if verdict.accepted && (verdict.action, verdict.target) == (prop.action, prop.target) {
                accepted += 1;
                StepCommitOutcome::AcceptedInFlight(verdict.feedback_key.unwrap())
            } else {
                let winner = competitor.unwrap();
                assert!(verdict.accepted);
                assert_eq!(
                    (verdict.action, verdict.target),
                    (winner.action, winner.target)
                );
                rejected += 1;
                StepCommitOutcome::Rejected
            }
        } else if let Some(key) = active_key {
            completed += 1;
            StepCommitOutcome::StepCompleted(key)
        } else {
            StepCommitOutcome::None
        };
        let ph = htn.prepare_commit(Tick(cur_tick), step_outcome).unwrap();
        let _ = kernel.publish_commit(pk, &batches, &mut trace, None);
        grid.publish_commit(pg);
        htn.publish_commit(ph);
        cur_tick += 1;

        let max_back = cur_tick.saturating_sub(oldest_valid).min(6);
        if max_back >= 1 && (rng.next_u64() % 6) == 0 {
            let back = (rng.next_u64() % max_back) + 1;
            let target_tick = cur_tick - back;
            let rslot = (target_tick as usize) % 16;
            let rpk = kernel.prepare_restore(&k_ring[rslot]).unwrap();
            let rpg = grid.prepare_restore(&g_ring[rslot]).unwrap();
            let rpe = eqs.prepare_restore(&e_ring[rslot]).unwrap();
            let rph = htn.prepare_restore(&h_ring[rslot]).unwrap();
            kernel.publish_restore(rpk);
            grid.publish_restore(rpg);
            eqs.publish_restore(rpe);
            htn.publish_restore(rph);
            query = query_ring[rslot];
            rollbacks += 1;
            assert_eq!(
                (
                    kernel.canonical_digest(),
                    grid.canonical_digest(),
                    eqs.canonical_digest(),
                    htn.canonical_digest()
                ),
                d_ring[rslot]
            );
            cur_tick = target_tick;
        }
    }
    if let Some(id) = query {
        assert!(eqs.release(id));
    }
    assert_eq!(eqs.active_count(), 0);
    assert!(cover_submitted);
    assert_eq!(submitted, accepted + rejected);
    assert!(
        submitted > 0 && accepted > 0 && rejected > 0 && completed > 0,
        "submitted={submitted} accepted={accepted} rejected={rejected} completed={completed}"
    );
    assert!(
        ready > 0 && rollbacks > 0,
        "ready={ready} rollbacks={rollbacks}"
    );
    for s in &mut g_ring {
        grid.recycle(s);
    }
}

#[test]
fn no_std_from_buffers_matches_owned_bit_exact() {
    let _guard = DeterministicFpGuard::enter();
    let (domain, _) = build_tactical_pair();
    let lim = default_limits(16);
    let req = PlannerRequirements::compute(&domain, lim).unwrap();

    let mut cf = vec![FactValue::Bool(true); req.facts + 3];
    let mut sf = vec![FactValue::Bool(true); req.facts + 3];
    let mut us = vec![UndoEntry::default(); req.undo_entries + 2];
    let mut fr = vec![SearchFrame::default(); req.frames + 2];
    let mut fp = vec![StackTask::default(); req.frame_task_pool + 2];
    let mut ts = vec![StackTask::default(); req.task_stack + 2];
    let mut wp = vec![PlanStep::default(); req.plan_steps + 2];
    let mut wm = vec![99u16; req.mtr_len + 2];
    let mut sp = vec![PlanStep::default(); req.plan_steps + 2];
    let mut sm = vec![99u16; req.mtr_len + 2];
    let mut spt = vec![StackTask::default(); req.task_stack + 2];
    let mut ap = vec![PlanStep::default(); req.plan_steps + 2];
    let mut am = vec![99u16; req.mtr_len + 2];
    let mut apt = vec![StackTask::default(); req.task_stack + 2];

    let mut b_htn = HtnPlanner::from_buffers(
        &domain,
        lim,
        AgentId(42),
        PlannerBuffers {
            committed_facts: &mut cf,
            shadow_facts: &mut sf,
            undo_stack: &mut us,
            frames: &mut fr,
            frame_task_pool: &mut fp,
            task_stack: &mut ts,
            working_plan: &mut wp,
            working_mtr: &mut wm,
            staged_plan: &mut sp,
            staged_mtr: &mut sm,
            staged_pause_tail: &mut spt,
            active_plan: &mut ap,
            active_mtr: &mut am,
            active_pause_tail: &mut apt,
        },
    )
    .unwrap();
    let mut o_htn = HtnPlanner::new_owned(&domain, lim, AgentId(42)).unwrap();
    assert_eq!(b_htn.canonical_digest(), o_htn.canonical_digest());

    // Also test borrowed HtnSnapshot::from_buffers!
    let mut scf = vec![FactValue::default(); req.facts];
    let mut ssf = vec![FactValue::default(); req.facts];
    let mut sus = vec![UndoEntry::default(); req.undo_entries];
    let mut sfr = vec![SearchFrame::default(); req.frames];
    let mut sfp = vec![StackTask::default(); req.frame_task_pool];
    let mut sts = vec![StackTask::default(); req.task_stack];
    let mut swp = vec![PlanStep::default(); req.plan_steps];
    let mut swm = vec![0u16; req.mtr_len];
    let mut ssp = vec![PlanStep::default(); req.plan_steps];
    let mut ssm = vec![0u16; req.mtr_len];
    let mut sspt = vec![StackTask::default(); req.task_stack];
    let mut sap = vec![PlanStep::default(); req.plan_steps];
    let mut sam = vec![0u16; req.mtr_len];
    let mut sapt = vec![StackTask::default(); req.task_stack];
    let mut b_snap = HtnSnapshot::from_buffers(
        &domain,
        lim,
        PlannerBuffers {
            committed_facts: &mut scf,
            shadow_facts: &mut ssf,
            undo_stack: &mut sus,
            frames: &mut sfr,
            frame_task_pool: &mut sfp,
            task_stack: &mut sts,
            working_plan: &mut swp,
            working_mtr: &mut swm,
            staged_plan: &mut ssp,
            staged_mtr: &mut ssm,
            staged_pause_tail: &mut sspt,
            active_plan: &mut sap,
            active_mtr: &mut sam,
            active_pause_tail: &mut sapt,
        },
    )
    .unwrap();

    b_htn
        .begin_plan(TaskId(0), Tick(0), TickDelta(10), false)
        .unwrap();
    o_htn
        .begin_plan(TaskId(0), Tick(0), TickDelta(10), false)
        .unwrap();
    let _ = finish_and_publish(&mut b_htn, Tick(0), 3);
    let _ = finish_and_publish(&mut o_htn, Tick(0), 100);
    assert_eq!(b_htn.canonical_digest(), o_htn.canonical_digest());

    b_htn.capture(&mut b_snap).unwrap();
    let prep = b_htn.prepare_restore(&b_snap).unwrap();
    b_htn.publish_restore(prep);
    assert_eq!(b_htn.canonical_digest(), o_htn.canonical_digest());
}

// ===== FOUR HEADLESS BEHAVIORAL ARENAS (M3 EXIT EVIDENCE) =====

#[test]
fn headless_arena_1_tactical_squad_cover_exclusivity_and_progress() {
    let _guard = DeterministicFpGuard::enter();
    let mut bb = BrainBuilder::new(1, 1);
    let cover_pool = bb.add_quota_pool("cover", 1, true);
    let root = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let take_cover = bb.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(1))
            .quota(cover_pool, TickDelta(4))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    bb.scope_action(root, take_cover);
    let built = bb.build().unwrap();
    let act_def = &built.brain.actions()[0];

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(6, 12)).unwrap();
    for i in 1..=6u64 {
        kernel.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
    }
    let gcfg = GridConfig {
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
        max_portals: 0,
        tile_pool_pages: 16,
    };
    let mut grid = ChunkedGridField::new_owned(gcfg).unwrap();
    grid.set_cell(
        0,
        CellKey {
            chunk_x: 0,
            chunk_y: 0,
            floor: 0,
            local_x: 0,
            local_y: 0,
        },
        UtilityValue::try_new(10.0).unwrap(),
    )
    .unwrap();
    let mut eqs = EqsPool::new_owned(6, 3).unwrap();
    let cover_slots = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
    ];
    struct CoverSrc<'a>(SourceStamp, &'a [TargetKey]);
    impl CandidateSource for CoverSrc<'_> {
        fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
            (self.0, self.1)
        }
    }

    let mut qids = Vec::new();
    for i in 1..=6u64 {
        qids.push(
            eqs.submit(
                EqsRequest {
                    agent: AgentId(i),
                    top_k: 3,
                    restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 4 },
                    timeout: TickDelta(20),
                },
                grid.source_stamp(),
                Tick(0),
            )
            .unwrap(),
        );
    }
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 6];
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;
    let mut grants_per_agent = [0u32; 6];

    for t in 0..24u64 {
        let src = CoverSrc(grid.source_stamp(), &cover_slots);
        let _ = eqs
            .step_queries(
                Tick(t),
                24,
                &src,
                |ag, tk| {
                    let s = match tk {
                        TargetKey::Slot(SlotId(id)) => {
                            0.4 + (((ag.0 + u64::from(id)) % 3) as f32) * 0.2
                        }
                        _ => 0.0,
                    };
                    UtilityValue::try_new(s).ok()
                },
                &mut wakes,
            )
            .unwrap();
        for (idx, &qid) in qids.iter().enumerate() {
            let aid = AgentId(idx as u64 + 1);
            if kernel.active_execution(aid, ChannelId(0)).is_none()
                && let Some(prop) = propose_reservation_from_eqs(
                    &eqs,
                    qid,
                    Tick(t),
                    grid.source_stamp(),
                    aid,
                    act_def,
                    |_| false,
                    |_| true,
                )
                .unwrap()
            {
                let _ = kernel.push_external_proposal(prop);
            }
        }
        let _ = kernel
            .tick_all(
                &EmptyWorld,
                Tick(t),
                0,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();

        // Judge invariant: ZERO dual-occupied cover slots on ANY tick!
        let mut occupied = [0u32; 4];
        for (i, grant) in grants_per_agent.iter_mut().enumerate() {
            if let Some(ex) = kernel.active_execution(AgentId(i as u64 + 1), ChannelId(0)) {
                *grant += 1;
                if let TargetKey::Slot(SlotId(s)) = ex.target {
                    occupied[s as usize] += 1;
                    assert!(
                        occupied[s as usize] <= 1,
                        "tick {t}: dual occupancy on cover slot {s}"
                    );
                }
            }
        }
    }
    assert!(
        grants_per_agent.iter().filter(|&&g| g > 0).count() >= 3,
        "squad failed to utilize available cover slots: {grants_per_agent:?}"
    );
}

#[test]
fn headless_arena_2_priority_survival_interrupt_without_htn_effect_leak() {
    let _guard = DeterministicFpGuard::enter();
    let (domain, _) = build_tactical_pair();
    let mut planner = HtnPlanner::new_owned(&domain, default_limits(16), AgentId(1)).unwrap();
    // Start healthy patrol/engage plan (health = 0.8, ammo = 2 -> BurstFire MTR [1, 0]).
    planner
        .begin_plan(TaskId(0), Tick(0), TickDelta(10), false)
        .unwrap();
    let (_, t1) = finish_and_publish(&mut planner, Tick(0), 50);
    assert_eq!(planner.active_mtr(), &[1, 0]);

    // Sudden hazard drops health to 0.2 -> strict MTR replan switches to [0] (TakeCover + Heal)
    // WITHOUT leaking BurstFire's `ammo -= 1` into committed_facts!
    planner
        .set_fact(
            FactKey(4),
            FactValue::Score(NormalizedScore::try_new(0.2).unwrap()),
        )
        .unwrap();
    planner
        .begin_plan(TaskId(0), t1, TickDelta(10), true)
        .unwrap();
    let (out, _) = finish_and_publish(&mut planner, t1, 50);
    assert_eq!(out, PlanOutcome::Ready);
    assert_eq!(planner.active_mtr(), &[0]);
    assert_eq!(planner.active_plan()[0].action, ActionId(1)); // TakeCover!
    assert_eq!(planner.fact(FactKey(1)), Some(FactValue::Integer(2))); // Ammo untouched!
}

#[test]
fn headless_arena_3_shared_station_quota_fairness_zero_starvation() {
    let _guard = DeterministicFpGuard::enter();
    let mut bb = BrainBuilder::new(1, 1);
    let station_pool = bb.add_quota_pool("ammo_station", 2, false); // 2 shared stations for 6 agents
    let root = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let resupply = bb.add_action(
        "resupply",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .resources(ResourceMask(1))
            .quota(station_pool, TickDelta(2))
            .max_duration(TickDelta(2))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    bb.scope_action(root, resupply);
    let built = bb.build().unwrap();

    struct NeedWorld;
    impl WorldView for NeedWorld {
        fn read_input(
            &self,
            _agent: AgentId,
            _target: TargetKey,
            _input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            Ok(NormalizedScore::ONE)
        }
        fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
            CandidateBatch(&[] as &[Candidate])
        }
    }

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(6, 12)).unwrap();
    for i in 1..=6u64 {
        kernel.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
    }
    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;
    let mut served = [0u32; 6];

    for t in 0..30u64 {
        let _ = kernel
            .tick_all(
                &NeedWorld,
                Tick(t),
                6,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        let mut active_now = 0u32;
        for (i, slot) in served.iter_mut().enumerate() {
            if kernel
                .active_execution(AgentId(i as u64 + 1), ChannelId(0))
                .is_some()
            {
                active_now += 1;
                *slot += 1;
            }
        }
        assert!(
            active_now <= 2,
            "tick {t}: exceeded station quota capacity 2!"
        );
    }
    // Aging fairness ensures EVERY agent gets served (zero starvation)!
    for (i, &count) in served.iter().enumerate() {
        assert!(count > 0, "agent {} starved at shared station!", i + 1);
    }
}

#[test]
fn headless_arena_4_multi_phase_pause_plan_recon_branches_accurately() {
    let _guard = DeterministicFpGuard::enter();
    // Run the exact PausePlan domain across both outcomes (`threat_high = true` vs `false`)
    // and confirm distinct accurate post-recon decisions.
    let facts = [
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
    ];
    let conditions = [FactCondition::Eq {
        key: FactKey(0),
        value: FactValue::Bool(true),
    }];
    let methods = [
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 0,
            subtask_len: 3,
        },
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 1,
            subtask_start: 3,
            subtask_len: 1,
        },
        MethodDef {
            method_index: 1,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 4,
            subtask_len: 1,
        },
    ];
    let subtasks = [TaskId(2), TaskId(3), TaskId(1), TaskId(4), TaskId(5)];
    let mk_p = |id: u16| TaskDef::Primitive {
        action: ActionId(id),
        default_target: TargetKey::None,
        target_fact: None,
        precond_start: 0,
        precond_len: 0,
        exec_cond_start: 0,
        exec_cond_len: 0,
        effect_start: 0,
        effect_len: 0,
    };
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 1,
        },
        TaskDef::Compound {
            method_start: 1,
            method_len: 2,
        },
        mk_p(1),
        TaskDef::PausePlan,
        mk_p(2), // Retreat
        mk_p(3), // Strike
    ];
    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &[],
    })
    .unwrap();

    for (threat_after_recon, expected_action) in [(true, ActionId(2)), (false, ActionId(3))] {
        let mut p = HtnPlanner::new_owned(&domain, default_limits(4), AgentId(1)).unwrap();
        p.begin_plan(TaskId(0), Tick(0), TickDelta(10), false)
            .unwrap();
        let (o1, t1) = finish_and_publish(&mut p, Tick(0), 10);
        assert_eq!(o1, PlanOutcome::Pending);
        accept_and_complete_step(&mut p, Tick(t1.0 + 1), 1);
        assert!(p.is_awaiting_pause_continuation());
        p.set_fact(FactKey(0), FactValue::Bool(threat_after_recon))
            .unwrap();
        p.begin_resume_pause(Tick(t1.0 + 2), TickDelta(10)).unwrap();
        let (o2, _) = finish_and_publish(&mut p, Tick(t1.0 + 2), 10);
        assert_eq!(o2, PlanOutcome::Ready);
        assert_eq!(p.active_plan()[0].action, expected_action);
    }
}

// ===== M3 ADVERSARIAL AUDIT REGRESSION LOCKS (P0-1..P2-9) =====

#[test]
fn audit_lock_mid_search_active_completion_clears_strict_mtr_guard() {
    let _guard = DeterministicFpGuard::enter();
    let (domain, _) = build_tactical_pair();
    let mut planner = HtnPlanner::new_owned(&domain, default_limits(16), AgentId(1)).unwrap();

    // Publish an initial plan with MTR [1, 1, 0] (SingleFire, 1 step).
    planner.set_fact(FactKey(1), FactValue::Integer(1)).unwrap();
    planner
        .begin_plan(TaskId(0), Tick(0), TickDelta(20), false)
        .unwrap();
    let (_, t1) = finish_and_publish(&mut planner, Tick(0), 50);
    assert_eq!(planner.active_mtr(), &[1, 1, 0]);
    assert_eq!(planner.active_plan().len(), 1);

    // Start strict-MTR replan and pause after 1 expansion.
    planner.set_fact(FactKey(1), FactValue::Integer(3)).unwrap();
    planner
        .begin_plan(TaskId(0), t1, TickDelta(20), true)
        .unwrap();
    let (o_slice, _) = planner.step_plan(t1, 1);
    assert_eq!(o_slice, PlanOutcome::BudgetExhausted);
    assert!(planner.is_search_active());

    // Mid-search: active plan completes -> `has_active_plan` becomes false AND `search_strict_mtr` MUST clear!
    accept_and_complete_step(&mut planner, t1, 1);
    assert!(planner.active_plan().is_empty());

    // Resuming the paused search MUST succeed (NOT prune everything against `&[]` into spurious NoPlan)!
    let (o_done, _) = finish_and_publish(&mut planner, Tick(t1.0 + 1), 50);
    assert_eq!(o_done, PlanOutcome::Ready);
    assert_eq!(planner.active_mtr(), &[1, 0]);
}

#[test]
fn audit_lock_pause_plan_resume_preserves_root_mtr_prevents_thrash_and_keeps_full_frames() {
    let _guard = DeterministicFpGuard::enter();
    // P0-2 + P1-3 + P2-7:
    // Root(0): m0 (if emergency) -> [Escape(5)], m1 -> [Sub1(1)]
    // Sub1(1): m0 -> [Scout(3), PausePlan(4), Sub2(2)]
    // Sub2(2): m0 -> [Retreat(6)]
    // With `max_frames = 2`, Phase 1 uses BOTH frames (`Root -> Sub1`), pauses with `active_mtr = [1, 0]`.
    // Phase 2 (`begin_resume_pause`) MUST NOT hit spurious `CapacityExceeded` expanding `Sub2`!
    // And after Phase 2 publishes `[Retreat]`, a routine strict-MTR replan from `Root` MUST NOT thrash!
    let facts = [FactDef {
        kind: FactKind::Bool,
        default: FactValue::Bool(false),
    }];
    let conditions = [FactCondition::Eq {
        key: FactKey(0),
        value: FactValue::Bool(true),
    }];
    let methods = [
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 1,
            subtask_start: 0,
            subtask_len: 1,
        },
        MethodDef {
            method_index: 1,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 1,
            subtask_len: 1,
        },
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 2,
            subtask_len: 3,
        },
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 5,
            subtask_len: 1,
        },
    ];
    let subtasks = [
        TaskId(5),
        TaskId(1),
        TaskId(3),
        TaskId(4),
        TaskId(2),
        TaskId(6),
    ];
    let mk_p = |a: u16| TaskDef::Primitive {
        action: ActionId(a),
        default_target: TargetKey::None,
        target_fact: None,
        precond_start: 0,
        precond_len: 0,
        exec_cond_start: 0,
        exec_cond_len: 0,
        effect_start: 0,
        effect_len: 0,
    };
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 2,
        },
        TaskDef::Compound {
            method_start: 2,
            method_len: 1,
        },
        TaskDef::Compound {
            method_start: 3,
            method_len: 1,
        },
        mk_p(10),
        TaskDef::PausePlan,
        mk_p(99),
        mk_p(20),
    ];
    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &[],
    })
    .unwrap();

    // Tight `max_frames = 2`!
    let lim = PlannerLimits {
        max_depth: 6,
        max_frames: 2,
        max_facts: 2,
        max_expansions: 64,
        max_plan_steps: 4,
        max_undo_entries: 4,
    };
    assert!(!is_strictly_better_mtr_for_pause(&[1], &[1, 0]));
    assert!(is_strictly_better_mtr_for_pause(&[0], &[1, 0]));

    let mut p = HtnPlanner::new_owned(&domain, lim, AgentId(7)).unwrap();
    p.begin_plan(TaskId(0), Tick(0), TickDelta(20), false)
        .unwrap();
    let (o1, t1) = finish_and_publish(&mut p, Tick(0), 20);
    assert_eq!(o1, PlanOutcome::Pending);
    assert_eq!(p.active_mtr(), &[1, 0]);

    // Complete Scout -> resume PausePlan -> MUST succeed (no spurious CapacityExceeded) & preserve root MTR [1, 0]!
    accept_and_complete_step(&mut p, Tick(t1.0 + 1), 1);
    let t2 = Tick(t1.0 + 2);
    p.begin_resume_pause(t2, TickDelta(10)).unwrap();
    let (o2, t3) = finish_and_publish(&mut p, t2, 20);
    assert_eq!(o2, PlanOutcome::Ready);
    assert_eq!(p.active_plan()[0].action, ActionId(20));
    assert_eq!(p.active_mtr(), &[1, 0]);

    // Routine strict-MTR replan while Retreat executes (facts unchanged) -> MUST NOT thrash back to Scout!
    p.begin_plan(TaskId(0), t3, TickDelta(10), true).unwrap();
    let (o_thrash, t4) = finish_and_publish(&mut p, t3, 20);
    assert_eq!(o_thrash, PlanOutcome::NoPlan);
    assert_eq!(p.active_plan()[0].action, ActionId(20));

    // Emergency flips true -> Root.m0 ([0] < [1, 0]) cleanly interrupts Retreat!
    p.set_fact(FactKey(0), FactValue::Bool(true)).unwrap();
    p.begin_plan(TaskId(0), t4, TickDelta(10), true).unwrap();
    let (o_emerg, _) = finish_and_publish(&mut p, t4, 20);
    assert_eq!(o_emerg, PlanOutcome::Ready);
    assert_eq!(p.active_plan()[0].action, ActionId(99));
    assert_eq!(p.active_mtr(), &[0]);
}

#[test]
fn audit_lock_strict_mtr_replan_ne_intlte_cell_and_cancelled_in_flight_outcomes() {
    let _guard = DeterministicFpGuard::enter();
    // Tests `FactCondition::Ne`, `FactCondition::IntLte`, `TargetKey::Cell`, `AcceptedInFlight`,
    // `Cancelled`, fact-sensitive rebuilt planner check, AND randomized strict-MTR oracle agreement!
    let cell_a = TargetKey::Cell(CellKey {
        chunk_x: 1,
        chunk_y: -2,
        floor: 0,
        local_x: 3,
        local_y: 1,
    });
    let facts = [
        FactDef {
            kind: FactKind::Integer,
            default: FactValue::Integer(0),
        },
        FactDef {
            kind: FactKind::Target,
            default: FactValue::Target(cell_a),
        },
    ];
    let conditions = [
        // 0: step_count <= 0
        FactCondition::IntLte {
            key: FactKey(0),
            max: 0,
        },
        // 1: target != TargetKey::None
        FactCondition::Ne {
            key: FactKey(1),
            value: FactValue::Target(TargetKey::None),
        },
        // 2: step_count == 1
        FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Integer(1),
        },
    ];
    let effects = [FactEffect {
        key: FactKey(0),
        op: FactEffectOp::AddInt(1),
        effect_type: EffectType::PlanAndExecute,
    }];
    let methods = [
        // m0: when step_count <= 0 && target != None -> [Step0(1), Step1(2)]
        MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 2,
            subtask_start: 0,
            subtask_len: 2,
        },
        // m1: when step_count == 1 -> [Step1(2)]
        MethodDef {
            method_index: 1,
            precond_start: 2,
            precond_len: 1,
            subtask_start: 1,
            subtask_len: 1,
        },
    ];
    let subtasks = [TaskId(1), TaskId(2)];
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 2,
        },
        TaskDef::Primitive {
            action: ActionId(1),
            default_target: TargetKey::None,
            target_fact: Some(FactKey(1)),
            precond_start: 0,
            precond_len: 1,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 1,
        },
        TaskDef::Primitive {
            action: ActionId(2),
            default_target: TargetKey::None,
            target_fact: Some(FactKey(1)),
            precond_start: 2,
            precond_len: 1,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 1,
        },
    ];
    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &effects,
    })
    .unwrap();

    let ref_tasks = vec![
        RefTask::Compound(vec![
            RefMethod {
                index: 0,
                preconds: vec![
                    RefCond::IntLte(0, 0),
                    RefCond::Ne(1, RefFact::Target(RefTarget::None)),
                ],
                subtasks: vec![1, 2],
            },
            RefMethod {
                index: 1,
                preconds: vec![RefCond::Eq(0, RefFact::Int(1))],
                subtasks: vec![2],
            },
        ]),
        RefTask::Primitive {
            action: 1,
            default_target: RefTarget::None,
            target_fact: Some(1),
            preconds: vec![RefCond::IntLte(0, 0)],
            effects: vec![RefEff::AddInt(0, 1)],
        },
        RefTask::Primitive {
            action: 2,
            default_target: RefTarget::None,
            target_fact: Some(1),
            preconds: vec![RefCond::Eq(0, RefFact::Int(1))],
            effects: vec![RefEff::AddInt(0, 1)],
        },
    ];

    let mut p = HtnPlanner::new_owned(&domain, default_limits(4), AgentId(1)).unwrap();
    p.begin_plan(TaskId(0), Tick(0), TickDelta(10), false)
        .unwrap();
    let (out, t1) = finish_and_publish(&mut p, Tick(0), 20);
    assert_eq!(out, PlanOutcome::Ready);
    let exp = ref_plan_exhaustive(
        &ref_tasks,
        0,
        &[RefFact::Int(0), to_ref_fact(FactValue::Target(cell_a))],
        8,
        None,
    )
    .unwrap();
    assert_eq!(p.active_plan().len(), exp.steps.len());
    assert_eq!(p.active_plan()[0].target, cell_a);

    // AcceptedInFlight -> marks in-flight WITHOUT advancing cursor or mutating committed_facts!
    let step_key = test_step_key(AgentId(1), 1);
    let p_in = p
        .prepare_commit(t1, StepCommitOutcome::AcceptedInFlight(step_key))
        .unwrap();
    p.publish_commit(p_in);
    assert!(p.is_active_step_in_flight());
    assert_eq!(p.active_step_key(), Some(step_key));
    assert_eq!(p.active_cursor(), 0);
    assert_eq!(p.fact(FactKey(0)), Some(FactValue::Integer(0)));

    // Cancelled -> clears in-flight WITHOUT advancing cursor or mutating committed_facts!
    let p_can = p
        .prepare_commit(Tick(t1.0 + 1), StepCommitOutcome::Cancelled(step_key))
        .unwrap();
    p.publish_commit(p_can);
    assert!(!p.is_active_step_in_flight());
    assert_eq!(p.active_step_key(), None);
    assert_eq!(p.active_cursor(), 0);
    assert_eq!(p.fact(FactKey(0)), Some(FactValue::Integer(0)));

    // Fact-sensitive rebuilt planner check: if Fact 0 had been poisoned to 1, rebuilt would choose
    // m1 `[Step1]` instead of m0 `[Step0, Step1]`!
    let mut rebuilt = HtnPlanner::new_owned(&domain, default_limits(4), AgentId(1)).unwrap();
    rebuilt
        .set_fact(FactKey(0), p.fact(FactKey(0)).unwrap())
        .unwrap();
    rebuilt
        .begin_plan(TaskId(0), Tick(t1.0 + 2), TickDelta(10), false)
        .unwrap();
    let _ = finish_and_publish(&mut rebuilt, Tick(t1.0 + 2), 20);
    assert_eq!(rebuilt.active_plan()[0].action, ActionId(1));

    // Also verify strict-MTR replanning differential vs exhaustive oracle on tactical pair!
    let (tac_dom, tac_ref) = build_tactical_pair();
    let mut rng = SplitMix64::new(0x0003_BEEF_CAFE);
    for case in 0..30u64 {
        let ammo = (rng.next_u64() % 4) as i32;
        let hp = NormalizedScore::try_new(((rng.next_u64() % 101) as f32) / 100.0).unwrap();
        let vis = (rng.next_u64() & 1) == 1;
        let init = [
            FactValue::Bool(true),
            FactValue::Integer(ammo),
            FactValue::Bool(false),
            FactValue::Bool(vis),
            FactValue::Score(hp),
            FactValue::Target(TargetKey::Entity(42)),
            FactValue::Bool(false),
        ];
        let rf: Vec<RefFact> = init.iter().copied().map(to_ref_fact).collect();
        // Establish incumbent [1, 1, 0] (SingleFire) first, then run strict replan!
        let mut pl =
            HtnPlanner::new_owned(&tac_dom, default_limits(16), AgentId(case + 1)).unwrap();
        pl.set_fact(FactKey(1), FactValue::Integer(1)).unwrap();
        pl.begin_plan(TaskId(0), Tick(0), TickDelta(20), false)
            .unwrap();
        let (_, t_inc) = finish_and_publish(&mut pl, Tick(0), 50);
        assert_eq!(pl.active_mtr(), &[1, 1, 0]);
        for (k, &v) in init.iter().enumerate() {
            pl.set_fact(FactKey(k as u16), v).unwrap();
        }
        pl.begin_plan(TaskId(0), t_inc, TickDelta(20), true)
            .unwrap();
        let (o_rep, _) = finish_and_publish(&mut pl, t_inc, 3);
        let exp_rep = ref_plan_exhaustive(&tac_ref, 0, &rf, 8, Some(&[1, 1, 0]));
        match exp_rep {
            Some(e) => {
                assert_eq!(o_rep, PlanOutcome::Ready, "case={case}");
                assert_eq!(pl.active_mtr(), e.mtr.as_slice());
            }
            None => {
                assert_eq!(o_rep, PlanOutcome::NoPlan, "case={case}");
                assert_eq!(pl.active_mtr(), &[1, 1, 0]);
            }
        }
    }
}

#[test]
fn audit_lock_negative_validation_and_set_fact_epoch_invalidation() {
    let _guard = DeterministicFpGuard::enter();
    // 1. Invalid domain bindings (empty facts, fact default kind mismatch, OOB subtask, bad method_index).
    assert_eq!(
        CompiledDomain::bind_owned(DomainSpec {
            facts: &[],
            tasks: &[TaskDef::PausePlan],
            methods: &[],
            subtasks: &[],
            conditions: &[],
            effects: &[],
        })
        .unwrap_err(),
        HtnError::InvalidDomain
    );
    assert_eq!(
        CompiledDomain::bind_owned(DomainSpec {
            facts: &[FactDef {
                kind: FactKind::Bool,
                default: FactValue::Integer(1),
            }],
            tasks: &[TaskDef::PausePlan],
            methods: &[],
            subtasks: &[],
            conditions: &[],
            effects: &[],
        })
        .unwrap_err(),
        HtnError::InvalidFact
    );
    assert_eq!(
        CompiledDomain::bind_owned(DomainSpec {
            facts: &[FactDef {
                kind: FactKind::Bool,
                default: FactValue::Bool(false),
            }],
            tasks: &[TaskDef::PausePlan],
            methods: &[],
            subtasks: &[TaskId(99)], // unreferenced OOB subtask rejected (P2-8)!
            conditions: &[],
            effects: &[],
        })
        .unwrap_err(),
        HtnError::InvalidDomain
    );

    // 2. Invalid PlannerLimits (zero field) rejected!
    let mut bad_lim = default_limits(4);
    bad_lim.max_undo_entries = 0;
    assert_eq!(bad_lim.validate(), Err(HtnError::InvalidLimits));

    // 3. `set_fact` type mismatch rejected + `set_fact` bumps commit_epoch (P1-5)!
    let (domain, _) = build_tactical_pair();
    let mut p = HtnPlanner::new_owned(&domain, default_limits(16), AgentId(1)).unwrap();
    assert_eq!(
        p.set_fact(FactKey(0), FactValue::Integer(5)),
        Err(HtnError::InvalidFact)
    );
    assert_eq!(
        p.begin_plan(TaskId(99), Tick(0), TickDelta(5), false),
        Err(HtnError::InvalidDomain)
    );
    assert_eq!(
        p.begin_resume_pause(Tick(0), TickDelta(5)),
        Err(HtnError::InvalidDomain)
    );

    // `eval_conditions` OOB returns `false` safely without panicking (P2-8)!
    assert!(!domain.eval_conditions(u32::MAX, 1, p.committed_facts()));

    // Verify `propose_current_step` rejects zero `quota_lease_ticks` when `quota_pool.is_some()` (P2-8)!
    p.begin_plan(TaskId(0), Tick(0), TickDelta(20), false)
        .unwrap();
    let _ = finish_and_publish(&mut p, Tick(0), 50);
    let step = p.current_step().unwrap();
    let mut bb = BrainBuilder::new(1, 1);
    let qp = bb.add_quota_pool("q", 1, false);
    let sc = bb.add_scope("r", None, UnhandledCompletionPolicy::Stay);
    let act = bb.add_action(
        "a",
        ActionDraft::new(ChannelId(0))
            .quota(qp, TickDelta(1))
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    bb.scope_action(sc, act);
    let built = bb.build().unwrap();
    let mut bad_def = built.brain.actions()[0];
    bad_def.id = step.action;
    bad_def.quota_lease_ticks = TickDelta(0); // INVALID!
    assert_eq!(
        p.propose_current_step(&bad_def, UtilityValue::ONE, false),
        Err(HtnError::InvalidDomain)
    );

    // Verify `capture` on idle planner passes strict `prepare_restore` (P2-6 zero dead search state)!
    let mut snap = p.alloc_snapshot();
    p.capture(&mut snap).unwrap();
    let rp = p.prepare_restore(&snap).unwrap();
    p.publish_restore(rp);
}

#[test]
#[should_panic(expected = "stale PreparedHtnCommit token")]
fn audit_lock_set_fact_invalidates_prepared_commit_token() {
    let _guard = DeterministicFpGuard::enter();
    let (domain, _) = build_tactical_pair();
    let mut p = HtnPlanner::new_owned(&domain, default_limits(16), AgentId(1)).unwrap();
    let prep = p.prepare_commit(Tick(0), StepCommitOutcome::None).unwrap();
    p.set_fact(FactKey(0), FactValue::Bool(false)).unwrap();
    p.publish_commit(prep);
}
