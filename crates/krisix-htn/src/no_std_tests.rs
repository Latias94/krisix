//! Pure `#![no_std]` (zero `alloc`) end-to-end HTN planner & `HTN_PLANNER_SET` roundtrip tests.

use crate::{
    EffectType, FactKey, FactKind, FactValue, PlanOutcome, PlannerLimits,
    domain::{
        CompiledDomain, DomainSpec, FactCondition, FactDef, FactEffect, FactEffectOp, MethodDef,
        TaskDef, TaskId,
    },
    planner::{
        HtnPlanner, HtnSnapshot, PlanStep, PlannerBuffers, PlannerRequirements, SearchFrame,
        StackTask, StepCommitOutcome, UndoEntry,
    },
    wire_section::{decode_htn_planner_set_into, encode_htn_planner_set, htn_planner_set_len},
};
use krisix::{
    identity::{ActionId, ActivationId, AgentId, ChannelId, ExecutionId, SlotId, TargetKey},
    intent::FeedbackKey,
    tick::{Tick, TickDelta},
};
use verim::fp_guard::DeterministicFpGuard;

#[test]
fn pure_no_std_htn_planner_and_planner_set_roundtrip() {
    let _guard = DeterministicFpGuard::enter();

    let facts = [FactDef {
        kind: FactKind::Integer,
        default: FactValue::Integer(0),
    }];
    let conditions = [FactCondition::IntGte {
        key: FactKey(0),
        min: 0,
    }];
    let effects = [FactEffect {
        key: FactKey(0),
        op: FactEffectOp::AddInt(1),
        effect_type: EffectType::PlanAndExecute,
    }];
    let methods = [MethodDef {
        method_index: 0,
        precond_start: 0,
        precond_len: 1,
        subtask_start: 0,
        subtask_len: 1,
    }];
    let subtasks = [TaskId(1)];
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 1,
        },
        TaskDef::Primitive {
            action: ActionId(0),
            default_target: TargetKey::Slot(SlotId(1)),
            target_fact: None,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 1,
        },
    ];
    let domain = CompiledDomain::bind(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &effects,
    })
    .unwrap();

    let limits = PlannerLimits {
        max_depth: 2,
        max_frames: 4,
        max_facts: 2,
        max_expansions: 16,
        max_plan_steps: 4,
        max_undo_entries: 4,
    };
    let req = PlannerRequirements::compute(&domain, limits).unwrap();
    assert!(req.frame_task_pool <= 32 && req.task_stack <= 8);

    macro_rules! stack_planner {
        ($name:ident, $agent:expr) => {
            let mut cf = [FactValue::default(); 2];
            let mut sf = [FactValue::default(); 2];
            let mut us = [UndoEntry::default(); 4];
            let mut fr = [SearchFrame::default(); 4];
            let mut fp = [StackTask::default(); 32];
            let mut ts = [StackTask::default(); 8];
            let mut wp = [PlanStep::default(); 4];
            let mut wm = [0u16; 4];
            let mut sp = [PlanStep::default(); 4];
            let mut sm = [0u16; 4];
            let mut spt = [StackTask::default(); 8];
            let mut ap = [PlanStep::default(); 4];
            let mut am = [0u16; 4];
            let mut apt = [StackTask::default(); 8];
            let mut $name = HtnPlanner::from_buffers(
                &domain,
                limits,
                $agent,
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
        };
    }

    macro_rules! stack_htn_snap {
        ($name:ident) => {
            let mut cf = [FactValue::default(); 2];
            let mut sf = [FactValue::default(); 2];
            let mut us = [UndoEntry::default(); 4];
            let mut fr = [SearchFrame::default(); 4];
            let mut fp = [StackTask::default(); 32];
            let mut ts = [StackTask::default(); 8];
            let mut wp = [PlanStep::default(); 4];
            let mut wm = [0u16; 4];
            let mut sp = [PlanStep::default(); 4];
            let mut sm = [0u16; 4];
            let mut spt = [StackTask::default(); 8];
            let mut ap = [PlanStep::default(); 4];
            let mut am = [0u16; 4];
            let mut apt = [StackTask::default(); 8];
            let mut $name = HtnSnapshot::from_buffers(
                &domain,
                limits,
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
        };
    }

    stack_planner!(p1, AgentId(1));
    stack_planner!(p2, AgentId(2));
    stack_htn_snap!(s1);
    stack_htn_snap!(s2);
    stack_htn_snap!(d1);
    stack_htn_snap!(d2);

    p1.begin_plan(TaskId(0), Tick(0), TickDelta(8), false)
        .unwrap();
    assert_eq!(p1.step_plan(Tick(0), 1).0, PlanOutcome::BudgetExhausted);
    assert_eq!(p1.step_plan(Tick(1), 8).0, PlanOutcome::Ready);
    p1.commit(Tick(2), StepCommitOutcome::None).unwrap();
    let key1 = FeedbackKey {
        agent: AgentId(1),
        activation: ActivationId(1),
        channel: ChannelId(0),
        execution: ExecutionId(1),
    };
    p1.commit(Tick(2), StepCommitOutcome::AcceptedInFlight(key1))
        .unwrap();
    assert!(p1.is_active_step_in_flight());

    p2.begin_plan(TaskId(0), Tick(0), TickDelta(8), false)
        .unwrap();
    assert_eq!(p2.step_plan(Tick(0), 8).0, PlanOutcome::Ready);
    p2.commit(Tick(1), StepCommitOutcome::None).unwrap();
    let key2 = FeedbackKey {
        agent: AgentId(2),
        activation: ActivationId(1),
        channel: ChannelId(0),
        execution: ExecutionId(2),
    };
    p2.commit(Tick(1), StepCommitOutcome::AcceptedInFlight(key2))
        .unwrap();
    p2.commit(Tick(2), StepCommitOutcome::StepCompleted(key2))
        .unwrap();
    assert_eq!(p2.fact(FactKey(0)), Some(FactValue::Integer(1)));

    p1.capture(&mut s1).unwrap();
    p2.capture(&mut s2).unwrap();

    // Encode HTN_PLANNER_SET into a stack buffer and decode back with zero alloc!
    let snaps = [&s1, &s2];
    let need = htn_planner_set_len(&snaps).unwrap();
    let mut wire = [0u8; 2048];
    assert!(need <= wire.len());
    let written = encode_htn_planner_set(&snaps, &mut wire[..need]).unwrap();
    assert_eq!(written, need);

    let mut dsts = [&mut d1, &mut d2];
    assert_eq!(
        decode_htn_planner_set_into(&wire[..written], &mut dsts),
        Ok(2)
    );

    let dig1 = p1.canonical_digest();
    let dig2 = p2.canonical_digest();
    p1.set_fact(FactKey(0), FactValue::Integer(99)).unwrap();
    p2.set_fact(FactKey(0), FactValue::Integer(88)).unwrap();
    p1.restore(&d1).unwrap();
    p2.restore(&d2).unwrap();
    assert_eq!(p1.canonical_digest(), dig1);
    assert_eq!(p2.canonical_digest(), dig2);
    assert_eq!(p1.active_step_key(), Some(key1));
    assert_eq!(p2.fact(FactKey(0)), Some(FactValue::Integer(1)));
}
