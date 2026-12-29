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
        HtnPlanner, HtnSnapshot, PlanStep, PlannerBuffers, PlannerRequirements, ReplanMode,
        SearchFrame, StackTask, StepCommitOutcome, UndoEntry,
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
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 0,
            precond_len: 1,
            subtask_start: 0,
            subtask_len: 2,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 1,
            precond_start: 2,
            precond_len: 1,
            subtask_start: 2,
            subtask_len: 1,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 2,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 3,
            subtask_len: 1,
        },
        // EngageSub (3..5)
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 4,
            precond_len: 1,
            subtask_start: 4,
            subtask_len: 2,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 1,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 6,
            subtask_len: 2,
        },
        // ReloadIfNeeded (5..7)
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 3,
            precond_len: 1,
            subtask_start: 8,
            subtask_len: 0,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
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

mod m3_execution;
mod m3_pause_and_replan;
mod m3_planner;
mod m3_rollback_and_buffers;
