use alloc::vec;
use krisix::{
    brain::{ActionDef, ActionDeliveryPolicy, Aggregation, IndexRange},
    identity::{ActionId, AgentId, ChannelId, TargetKey},
    intent::ResourceMask,
    score::UtilityValue,
    tick::{Tick, TickDelta},
};

use crate::{domain::FactDef, prelude::*, wire_section::*};

const FACTS: &[FactDef] = &[FactDef {
    kind: FactKind::Bool,
    default: FactValue::Bool(true),
}];
const LIMITS: PlannerLimits = PlannerLimits {
    max_depth: 4,
    max_frames: 8,
    max_facts: 1,
    max_expansions: 16,
    max_plan_steps: 4,
    max_undo_entries: 4,
};

fn method(len: u16) -> MethodDef {
    MethodDef {
        method_index: 0,
        precond_start: 0,
        precond_len: 0,
        subtask_start: 0,
        subtask_len: len,
    }
}

#[test]
fn shared_method_and_subtask_ranges_are_validated_once() {
    const N: u16 = 4096;
    let tasks = vec![
        TaskDef::Compound {
            method_start: 0,
            method_len: N
        };
        usize::from(N)
    ];
    let subtasks = vec![TaskId(0); usize::from(N)];
    let mut methods = vec![method(N); usize::from(N)];
    for (index, m) in methods.iter_mut().enumerate() {
        m.method_index = index as u16;
    }
    let bind = |methods: &[MethodDef]| {
        CompiledDomain::bind(DomainSpec {
            facts: FACTS,
            tasks: &tasks,
            methods,
            subtasks: &subtasks,
            conditions: &[],
            effects: &[],
        })
        .map(|d| d.max_method_subtasks())
    };
    assert_eq!(bind(&methods), Ok(usize::from(N)));
    methods[2].method_index = 0;
    assert_eq!(bind(&methods), Err(HtnError::InvalidDomain));
    for m in &mut methods[3..] {
        m.method_index -= 2;
    }
    assert_eq!(bind(&methods), Err(HtnError::InvalidDomain));
}

// Task 1 clears the condition required by itself and task 2. Task 3 is an
// unconditional replacement. Task 4 splits a plan into a paused prefix and tail.
fn domain(subtasks: &[TaskId]) -> CompiledDomain<'static> {
    let primitive = |id| TaskDef::Primitive {
        action: ActionId(id),
        default_target: TargetKey::None,
        target_fact: None,
        precond_start: 0,
        precond_len: 0,
        exec_cond_start: 0,
        exec_cond_len: u16::from(id != 3),
        effect_start: 0,
        effect_len: u16::from(id == 1),
    };
    CompiledDomain::bind_owned(DomainSpec {
        facts: FACTS,
        tasks: &[
            TaskDef::Compound {
                method_start: 0,
                method_len: 1,
            },
            primitive(1),
            primitive(2),
            primitive(3),
            TaskDef::PausePlan,
        ],
        methods: &[method(subtasks.len() as u16)],
        subtasks,
        conditions: &[FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Bool(true),
        }],
        effects: &[FactEffect {
            key: FactKey(0),
            op: FactEffectOp::Set(FactValue::Bool(false)),
            effect_type: EffectType::PlanAndExecute,
        }],
    })
    .unwrap()
}

fn published<'d>(domain: &'d CompiledDomain<'d>) -> HtnPlanner<'d, 'static> {
    let mut p = HtnPlanner::new_owned(domain, LIMITS, AgentId(7)).unwrap();
    p.begin_plan(TaskId(0), Tick(0), TickDelta(10), false)
        .unwrap();
    assert!(matches!(
        p.step_plan(Tick(0), 16).0,
        PlanOutcome::Ready | PlanOutcome::Pending
    ));
    p.commit(Tick(1), StepCommitOutcome::None).unwrap();
    p
}

#[test]
fn cancelling_pause_resume_leaves_restorable_scratch() {
    let d = domain(&[TaskId(4), TaskId(1)]);
    let mut p = published(&d);
    p.begin_resume_pause(Tick(2), TickDelta(10)).unwrap();
    p.cancel_plan();
    let mut snap = p.alloc_snapshot();
    p.capture(&mut snap).unwrap();
    p.restore(&snap).unwrap();
    assert!(!p.is_search_active());
    assert_eq!(p.canonical_digest(), snap.canonical_digest());
}

#[test]
fn completion_checks_the_successor_against_committed_effects() {
    let d = domain(&[TaskId(1), TaskId(2)]);
    let mut p = published(&d);
    p.commit(Tick(2), StepCommitOutcome::StepCompleted).unwrap();
    assert_eq!(p.fact(FactKey(0)), Some(FactValue::Bool(false)));
    assert!(p.active_plan().is_empty());
    assert_eq!(p.last_outcome(), Some(PlanOutcome::Invalidated));
}

#[test]
fn invalidation_survives_wire_restore_until_core_settlement() {
    use StepCommitOutcome::{AcceptedInFlight, Cancelled, Rejected, StepCompleted};
    let d = domain(&[TaskId(1), TaskId(2)]);
    let action = ActionDef {
        id: ActionId(1),
        channel: ChannelId(0),
        priority: 0,
        resources: ResourceMask::NONE,
        targeted: false,
        aggregation: Aggregation::Product,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::new(0, 1),
        min_commit_ticks: TickDelta(0),
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_pool: None,
        quota_lease_ticks: TickDelta(0),
        delivery: ActionDeliveryPolicy::Continuous,
    };
    for outcome in [StepCommitOutcome::None, AcceptedInFlight] {
        let mut p = published(&d);
        p.commit(Tick(2), AcceptedInFlight).unwrap();
        p.begin_plan(TaskId(3), Tick(2), TickDelta(10), false)
            .unwrap();
        assert_eq!(p.step_plan(Tick(2), 16).0, PlanOutcome::Ready);
        p.set_fact(FactKey(0), FactValue::Bool(false)).unwrap();
        p.commit(Tick(3), outcome).unwrap();
        assert_eq!(p.last_outcome(), Some(PlanOutcome::Invalidated));
        p.set_fact(FactKey(0), FactValue::Bool(true)).unwrap();
        let mut snap = p.alloc_snapshot();
        p.capture(&mut snap).unwrap();
        let mut bytes = vec![0; htn_checkpoint_len(&snap).unwrap()];
        encode_htn_checkpoint(&snap, &mut bytes).unwrap();
        decode_htn_checkpoint_into(&bytes, &mut snap).unwrap();
        for settlement in [StepCompleted, Cancelled, Rejected] {
            p.cancel_plan();
            p.restore(&snap).unwrap();
            p.commit(Tick(4), StepCommitOutcome::None).unwrap();
            assert!(p.has_staged_plan() && p.is_step_in_flight());
            assert_eq!(p.current_step().unwrap().task, TaskId(1));
            assert!(
                p.propose_current_step(&action, UtilityValue::ONE, true)
                    .unwrap()
                    .is_none()
            );
            p.commit(Tick(5), settlement).unwrap();
            assert!(!p.has_staged_plan() && !p.is_step_in_flight());
            assert_eq!(p.current_step().unwrap().task, TaskId(3));
            assert_eq!(
                p.fact(FactKey(0)),
                Some(FactValue::Bool(settlement != StepCompleted))
            );
        }
    }
}

#[test]
fn reject_invalid_checkpoint_structure_before_marking_valid() {
    let d = domain(&[TaskId(1), TaskId(2)]);
    let mut p = published(&d);
    let mut snap = p.alloc_snapshot();
    let mut dst = p.alloc_snapshot();
    let mut reject = |snap: &HtnSnapshot<'_>| {
        let mut bytes = vec![0; htn_checkpoint_len(snap).unwrap()];
        encode_htn_checkpoint(snap, &mut bytes).unwrap();
        assert!(decode_htn_checkpoint_into(&bytes, &mut dst).is_err());
        assert!(!dst.is_valid());
    };
    p.capture(&mut snap).unwrap();
    snap.active_cursor = snap.active_plan_len + 1;
    reject(&snap);
    p.capture(&mut snap).unwrap();
    snap.active_plan[0].target = TargetKey::Entity(5);
    reject(&snap);
    p.begin_plan(TaskId(0), Tick(2), TickDelta(5), false)
        .unwrap();
    p.step_plan(Tick(2), 1);
    p.capture(&mut snap).unwrap();
    assert_eq!(snap.frame_len, 1);
    snap.working_mtr[0] = u16::MAX;
    reject(&snap);
    p.capture(&mut snap).unwrap();
    snap.has_staged_plan = true;
    reject(&snap);
    p.step_plan(Tick(3), 8);
    p.capture(&mut snap).unwrap();
    snap.staged_preserves_active_mtr = true;
    reject(&snap);
}

#[test]
#[should_panic(expected = "foreign HTN token")]
fn commit_tokens_cannot_cross_identical_planners() {
    let d = domain(&[TaskId(1)]);
    let a = published(&d);
    let mut b = published(&d);
    assert_eq!(a.canonical_digest(), b.canonical_digest());
    b.publish_commit(
        a.prepare_commit(Tick(2), StepCommitOutcome::StepCompleted)
            .unwrap(),
    );
}

#[test]
#[should_panic(expected = "foreign HTN token")]
fn restore_tokens_cannot_cross_identical_planners() {
    let d = domain(&[TaskId(1)]);
    let a = published(&d);
    let mut b = published(&d);
    let mut snap = a.alloc_snapshot();
    a.capture(&mut snap).unwrap();
    let token = a.prepare_restore(&snap).unwrap();
    b.publish_restore(&snap, token);
}
