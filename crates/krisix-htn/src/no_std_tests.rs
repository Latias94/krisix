//! Pure `#![no_std]` (zero `alloc`) end-to-end HTN planner & `HTN_PLANNER_SET` roundtrip tests.

use crate::{
    EffectType, FactKey, FactKind, FactValue, PlanOutcome, PlannerLimits,
    domain::{
        CompiledDomain, DomainSpec, FactCondition, FactDef, FactEffect, FactEffectOp, MethodDef,
        TaskDef, TaskId,
    },
    planner::{
        FactUpdate, HtnPlanner, HtnSnapshot, HtnTraceEvent, HtnTraceSink, PlanStep, PlannerBuffers,
        PlannerRequirements, ReplanMode, SearchFrame, StackTask, StepCommitOutcome, UndoEntry,
    },
    wire_section::{
        HtnPlannerSetView, decode_htn_checkpoint_into, decode_htn_planner_set_into,
        encode_htn_planner_set, htn_planner_set_len,
    },
};
use krisix::{
    identity::{ActionId, ActivationId, AgentId, ChannelId, ExecutionId, SlotId, TargetKey},
    intent::FeedbackKey,
    tick::{Tick, TickDelta},
};
use verim::fp_guard::DeterministicFpGuard;

const LIMITS: PlannerLimits = PlannerLimits {
    max_depth: 2,
    max_frames: 4,
    max_facts: 2,
    max_expansions: 16,
    max_plan_steps: 4,
    max_undo_entries: 4,
};

macro_rules! stack_buffers {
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
        let $name = PlannerBuffers {
            committed_facts: &mut cf,
            shadow_facts: &mut sf,
            undo_stack: &mut us,
            frames: &mut fr,
            frame_task_pool: &mut fp,
            task_stack: &mut ts,
            working_monitors: &mut [0; 10],
            working_plan: &mut wp,
            working_mtr: &mut wm,
            staged_monitors: &mut [0; 10],
            staged_plan: &mut sp,
            staged_mtr: &mut sm,
            staged_pause_tail: &mut spt,
            active_monitors: &mut [0; 10],
            active_plan: &mut ap,
            active_mtr: &mut am,
            active_pause_tail: &mut apt,
        };
    };
}

macro_rules! stack_planner {
    ($name:ident, $domain:expr, $agent:expr) => {
        stack_buffers!(buffers);
        let mut $name = HtnPlanner::from_buffers($domain, LIMITS, $agent, buffers).unwrap();
    };
}

macro_rules! stack_htn_snap {
    ($name:ident, $domain:expr) => {
        stack_buffers!(buffers);
        let mut $name = HtnSnapshot::from_buffers($domain, LIMITS, buffers).unwrap();
    };
}

fn monitored_domain() -> CompiledDomain<'static> {
    const FACTS: [FactDef; 1] = [FactDef {
        kind: FactKind::Integer,
        default: FactValue::Integer(0),
    }];
    const CONDITIONS: [FactCondition; 1] = [FactCondition::IntGte {
        key: FactKey(0),
        min: 0,
    }];
    const EFFECTS: [FactEffect; 1] = [FactEffect {
        key: FactKey(0),
        op: FactEffectOp::AddInt(1),
        effect_type: EffectType::PlanAndExecute,
    }];
    const METHODS: [MethodDef; 1] = [MethodDef {
        method_index: 0,
        precond_start: 0,
        precond_len: 1,
        exec_cond_start: 0,
        exec_cond_len: 1,
        subtask_start: 0,
        subtask_len: 1,
    }];
    const TASKS: [TaskDef; 2] = [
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
    CompiledDomain::bind(DomainSpec {
        facts: &FACTS,
        tasks: &TASKS,
        methods: &METHODS,
        subtasks: &[TaskId(1)],
        conditions: &CONDITIONS,
        effects: &EFFECTS,
    })
    .unwrap()
}

#[test]
fn borrowed_storage_clears_only_the_required_monitor_slots() {
    let domain = monitored_domain();
    let req = PlannerRequirements::compute(&domain, LIMITS).unwrap();
    for snapshot in [false, true] {
        let mut dirty = [[42; 11]; 3];
        let [working, staged, active] = &mut dirty;
        stack_buffers!(buffers);
        let buffers = PlannerBuffers {
            working_monitors: working,
            staged_monitors: staged,
            active_monitors: active,
            ..buffers
        };
        if snapshot {
            HtnSnapshot::from_buffers(&domain, LIMITS, buffers).unwrap();
        } else {
            HtnPlanner::from_buffers(&domain, LIMITS, AgentId(1), buffers).unwrap();
        }
        for slots in dirty {
            let (used, spare) = slots.split_at(req.monitor_slots);
            assert!(used.iter().all(|&m| m == crate::planner::NO_MONITOR));
            assert_eq!(spare, &[42]);
        }
    }
}

#[cfg(feature = "alloc")]
#[test]
fn owned_snapshot_outlives_borrowed_planner_buffers() {
    let domain = monitored_domain();
    let slot = {
        stack_planner!(planner, &domain, AgentId(1));
        planner
            .begin_plan(TaskId(0), Tick(0), TickDelta(8), ReplanMode::Replace)
            .unwrap();
        assert_eq!(planner.step_plan(Tick(0), 8).0, PlanOutcome::Ready);
        let mut slot = planner.alloc_snapshot();
        planner.capture(&mut slot).unwrap();
        slot
    };
    stack_planner!(restored, &domain, AgentId(1));
    restored.restore(&slot).unwrap();
    assert_eq!(Some(restored.canonical_digest()), slot.canonical_digest());
}

#[test]
fn pure_no_std_htn_planner_and_planner_set_roundtrip() {
    let _guard = DeterministicFpGuard::enter();
    let domain = monitored_domain();

    let req = PlannerRequirements::compute(&domain, LIMITS).unwrap();
    assert_eq!(req.monitor_slots, 10);
    stack_buffers!(small);
    let small = PlannerBuffers {
        working_monitors: &mut [0; 9],
        ..small
    };
    assert!(matches!(
        HtnPlanner::from_buffers(&domain, LIMITS, AgentId(1), small),
        Err(crate::HtnError::InvalidLimits)
    ));
    assert!(req.frame_task_pool <= 32 && req.task_stack <= 8);

    stack_planner!(p1, &domain, AgentId(1));
    stack_planner!(p2, &domain, AgentId(2));
    stack_htn_snap!(s1, &domain);
    stack_htn_snap!(s2, &domain);
    stack_htn_snap!(d1, &domain);
    stack_htn_snap!(d2, &domain);

    p1.begin_plan(TaskId(0), Tick(0), TickDelta(8), ReplanMode::Replace)
        .unwrap();
    struct Disabled;
    impl HtnTraceSink for Disabled {
        fn is_enabled(&self) -> bool {
            false
        }
        fn record(&mut self, _: HtnTraceEvent) {
            panic!("disabled sink was called")
        }
    }
    assert_eq!(
        p1.step_plan_traced(Tick(0), 1, &mut Disabled).0,
        PlanOutcome::BudgetExhausted
    );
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

    p2.begin_plan(TaskId(0), Tick(0), TickDelta(8), ReplanMode::Replace)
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
    let report = p1
        .set_facts(&[FactUpdate {
            key: FactKey(0),
            value: FactValue::Integer(-1),
        }])
        .unwrap();
    assert_eq!(report.changed, 1);
    assert!(report.executing_conditions_failed && p1.facts_dirty_since_plan());
    p1.commit(Tick(3), StepCommitOutcome::None).unwrap();
    assert!(p1.is_active_step_invalidated());
    assert!(p2.facts_dirty_since_plan());
    d1.mark_recycled();
    assert_eq!(d1.canonical_digest(), None);
    p1.capture(&mut d1).unwrap();
    assert_eq!(d1.canonical_digest(), Some(p1.canonical_digest()));
    assert_eq!(p2.fact(FactKey(0)), Some(FactValue::Integer(1)));
}

#[test]
fn route_mixed_domains_to_stack_slots_without_roster_order() {
    let _guard = DeterministicFpGuard::enter();
    let facts = [FactDef {
        kind: FactKind::Bool,
        default: FactValue::Bool(false),
    }];
    let spec = DomainSpec {
        facts: &facts,
        tasks: &[TaskDef::PausePlan],
        methods: &[],
        subtasks: &[],
        conditions: &[],
        effects: &[],
    };
    let paused = CompiledDomain::bind(spec).unwrap();
    let first = MethodDef {
        method_index: 0,
        precond_start: 0,
        precond_len: 1,
        exec_cond_start: 0,
        exec_cond_len: 0,
        subtask_start: 0,
        subtask_len: 1,
    };
    let methods = [
        first,
        MethodDef {
            method_index: 1,
            precond_len: 0,
            ..first
        },
    ];
    let branching = CompiledDomain::bind(DomainSpec {
        tasks: &[
            TaskDef::Compound {
                method_start: 0,
                method_len: 2,
            },
            TaskDef::PausePlan,
        ],
        methods: &methods,
        subtasks: &[TaskId(1)],
        conditions: &[FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Bool(true),
        }],
        ..spec
    })
    .unwrap();
    stack_planner!(p1, &paused, AgentId(2));
    stack_planner!(p2, &branching, AgentId(9));
    stack_planner!(p3, &paused, AgentId(33));
    stack_htn_snap!(s1, &paused);
    stack_htn_snap!(s2, &branching);
    stack_htn_snap!(s3, &paused);
    p1.begin_plan(TaskId(0), Tick(0), TickDelta(8), ReplanMode::Replace)
        .unwrap();
    assert_eq!(p1.step_plan(Tick(0), 1).0, PlanOutcome::Pending);
    p2.begin_plan(TaskId(0), Tick(0), TickDelta(8), ReplanMode::Replace)
        .unwrap();
    assert_eq!(p2.step_plan(Tick(0), 1).0, PlanOutcome::BudgetExhausted);
    p3.set_fact(FactKey(0), FactValue::Bool(true)).unwrap();
    p1.capture(&mut s1).unwrap();
    p2.capture(&mut s2).unwrap();
    p3.capture(&mut s3).unwrap();
    let mut wire = [0u8; 1024];
    let n = encode_htn_planner_set(&[&s1, &s2, &s3], &mut wire).unwrap();
    stack_htn_snap!(d3, &paused);
    stack_htn_snap!(d1, &paused);
    stack_htn_snap!(d2, &branching);
    let view = HtnPlannerSetView::parse(&wire[..n]).unwrap();
    assert_eq!(view.len(), 3);
    assert!(!view.is_empty());
    assert!(view.iter().map(|entry| entry.agent.0).eq([2, 9, 33]));
    for entry in view.iter() {
        let dst = match entry.agent.0 {
            33 if entry.domain_hash == paused.hash() => &mut d3,
            2 if entry.domain_hash == paused.hash() => &mut d1,
            9 if entry.domain_hash == branching.hash() => &mut d2,
            _ => panic!("unexpected roster entry"),
        };
        decode_htn_checkpoint_into(entry.payload, dst).unwrap();
    }
    assert_eq!(d1.canonical_digest(), Some(p1.canonical_digest()));
    assert_eq!(d2.canonical_digest(), Some(p2.canonical_digest()));
    assert_eq!(d3.canonical_digest(), Some(p3.canonical_digest()));
    p2.cancel_plan();
    p2.restore(&d2).unwrap();
    assert_eq!(p2.step_plan(Tick(0), 1).0, PlanOutcome::BudgetExhausted);
    assert_eq!(p2.step_plan(Tick(0), 1).0, PlanOutcome::Pending);
    assert!(HtnPlannerSetView::parse(&wire[..n - 1]).is_err());
    assert!(HtnPlannerSetView::parse(&wire[..n + 1]).is_err());
    wire[4] ^= 1;
    assert!(HtnPlannerSetView::parse(&wire[..n]).is_err());
    wire[4] ^= 1;
    // Swap two complete, variable-sized records.
    let mut iter = HtnPlannerSetView::parse(&wire[..n]).unwrap().iter();
    let a = 4 + iter.next().unwrap().payload.len();
    let b = 4 + iter.next().unwrap().payload.len();
    wire[36..36 + a + b].rotate_left(a);
    assert!(matches!(
        HtnPlannerSetView::parse(&wire[..n]),
        Err(crate::HtnError::Wire(krisix::wire::WireError::Unsorted))
    ));
}

#[test]
fn htn_target_layout_baselines() {
    assert_eq!(core::mem::size_of::<crate::FactValue>(), 24);
    assert_eq!(core::mem::size_of::<crate::planner::PlanStep>(), 32);
}

#[test]
fn borrowed_preview_and_finish_preserve_execution_and_timeout_barriers() {
    let domain = monitored_domain();
    stack_planner!(p, &domain, AgentId(1));
    stack_buffers!(buffers);
    let mut scratch =
        crate::prelude::PreviewBuffers::from_buffers(&domain, LIMITS, buffers).unwrap();
    p.begin_plan(TaskId(0), Tick(0), TickDelta(2), ReplanMode::Replace)
        .unwrap();
    assert_eq!(p.finish_slices(Tick(0), 16).0, PlanOutcome::Ready);
    p.commit(Tick(1), StepCommitOutcome::None).unwrap();
    let key = FeedbackKey {
        agent: p.agent(),
        activation: ActivationId(1),
        channel: ChannelId(0),
        execution: ExecutionId(1),
    };
    p.commit(Tick(1), StepCommitOutcome::AcceptedInFlight(key))
        .unwrap();
    p.begin_plan(TaskId(0), Tick(1), TickDelta(2), ReplanMode::Replace)
        .unwrap();
    assert_eq!(p.finish_slices(Tick(1), 16).0, PlanOutcome::Ready);
    let before = p.canonical_digest();
    let mut steps = [PlanStep::default(); 4];
    let r = p
        .preview_plan_into(TaskId(0), 16, &mut scratch, &mut steps)
        .unwrap();
    assert_eq!(&steps[..r.steps_written], p.active_plan());
    assert_eq!(p.canonical_digest(), before);
    p.commit(Tick(2), StepCommitOutcome::None).unwrap();
    assert_eq!(p.active_step_key(), Some(key));
    assert!(p.has_staged_plan());
    assert_eq!(p.fact(FactKey(0)), Some(FactValue::Integer(0)));
    p.commit(Tick(3), StepCommitOutcome::StepCompleted(key))
        .unwrap();
    assert_eq!(p.fact(FactKey(0)), Some(FactValue::Integer(1)));
    p.begin_plan(TaskId(0), Tick(3), TickDelta(1), ReplanMode::Replace)
        .unwrap();
    let (outcome, wake) = p.finish_slices(Tick(4), 0);
    assert_eq!(outcome, PlanOutcome::Invalidated);
    assert_eq!(wake.unwrap().agent, p.agent());
}

#[test]
fn borrowed_preview_ignores_a_plan_only_target_in_suspended_search() {
    let [first, second] = [1, 2].map(|local_x| {
        TargetKey::positioned(
            krisix::identity::CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x,
                local_y: 0,
            },
            42,
        )
    });
    let facts = [FactDef {
        kind: FactKind::Target,
        default: FactValue::Target(first),
    }];
    let effects = [FactEffect {
        key: FactKey(0),
        op: FactEffectOp::Set(FactValue::Target(second)),
        effect_type: EffectType::PlanOnly,
    }];
    let domain = CompiledDomain::bind(DomainSpec {
        facts: &facts,
        effects: &effects,
        conditions: &[],
        subtasks: &[TaskId(1), TaskId(1)],
        tasks: &[
            TaskDef::Compound {
                method_start: 0,
                method_len: 1,
            },
            TaskDef::Primitive {
                action: ActionId(0),
                default_target: TargetKey::None,
                target_fact: Some(FactKey(0)),
                precond_start: 0,
                precond_len: 0,
                exec_cond_start: 0,
                exec_cond_len: 0,
                effect_start: 0,
                effect_len: 1,
            },
        ],
        methods: &[MethodDef {
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            subtask_start: 0,
            subtask_len: 2,
        }],
    })
    .unwrap();
    stack_planner!(p, &domain, AgentId(1));
    stack_buffers!(buffers);
    let mut scratch =
        crate::prelude::PreviewBuffers::from_buffers(&domain, LIMITS, buffers).unwrap();
    p.begin_plan(TaskId(0), Tick(0), TickDelta(2), ReplanMode::Replace)
        .unwrap();
    assert_eq!(p.finish_slices(Tick(0), 2).0, PlanOutcome::BudgetExhausted);
    let before = p.canonical_digest();
    let mut steps = [PlanStep::default()];
    let report = p
        .preview_plan_into(TaskId(1), 1, &mut scratch, &mut steps)
        .unwrap();
    assert_eq!(report.outcome, PlanOutcome::Ready);
    assert_eq!(steps[0].target, first);
    assert_eq!(p.canonical_digest(), before);
    assert_eq!(p.finish_slices(Tick(0), 1).0, PlanOutcome::Ready);
    assert_eq!(p.staged_plan().unwrap()[1].target, second);
    assert_eq!(p.fact(FactKey(0)), Some(FactValue::Target(first)));
}
