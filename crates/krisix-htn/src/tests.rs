use alloc::vec;
use krisix::{
    brain::{ActionDef, ActionDeliveryPolicy, Aggregation, IndexRange},
    identity::{ActionId, ActivationId, AgentId, ChannelId, ExecutionId, TargetKey},
    intent::{FeedbackKey, ResourceMask},
    score::UtilityValue,
    tick::{Tick, TickDelta},
};

use crate::{
    domain::FactDef,
    planner::StepCommitOutcome::{AcceptedInFlight, Cancelled, Rejected, StepCompleted},
    prelude::*,
    wire_section::*,
};

const KEY: FeedbackKey = FeedbackKey {
    agent: AgentId(7),
    activation: ActivationId(11),
    channel: ChannelId(3),
    execution: ExecutionId(23),
};

const INVALID_KEYS: [FeedbackKey; 3] = [
    FeedbackKey {
        agent: AgentId(8),
        ..KEY
    },
    FeedbackKey {
        activation: ActivationId(0),
        ..KEY
    },
    FeedbackKey {
        execution: ExecutionId(0),
        ..KEY
    },
];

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
fn duplicate_completion_cannot_execute_the_successor() {
    let d = domain(&[TaskId(3), TaskId(1)]);
    let mut p = published(&d);
    p.commit(Tick(2), AcceptedInFlight(KEY)).unwrap();
    p.commit(Tick(3), StepCompleted(KEY)).unwrap();
    assert_eq!(p.active_step_key(), None);
    assert_eq!(p.current_step().unwrap().task, TaskId(1));
    let next = FeedbackKey {
        execution: ExecutionId(24),
        ..KEY
    };
    let reject_duplicate = |p: &mut HtnPlanner<'_, '_>, tick| {
        let before = p.canonical_digest();
        assert_eq!(
            p.commit(Tick(tick), StepCompleted(KEY)),
            Err(HtnError::InvalidSettlement)
        );
        assert_eq!(p.canonical_digest(), before);
        assert_eq!(p.active_cursor(), 1);
        assert_eq!(p.fact(FactKey(0)), Some(FactValue::Bool(true)));
    };
    reject_duplicate(&mut p, 4);
    p.commit(Tick(4), AcceptedInFlight(next)).unwrap();
    reject_duplicate(&mut p, 5);
    p.commit(Tick(5), StepCompleted(next)).unwrap();
    assert_eq!(p.fact(FactKey(0)), Some(FactValue::Bool(false)));
}

#[test]
fn settlement_requires_the_exact_in_flight_execution() {
    let d = domain(&[TaskId(1)]);
    let mut p = published(&d);
    let idle = p.canonical_digest();
    for outcome in INVALID_KEYS
        .map(AcceptedInFlight)
        .into_iter()
        .chain([StepCompleted(KEY), Cancelled(KEY)])
    {
        assert_eq!(p.commit(Tick(2), outcome), Err(HtnError::InvalidSettlement));
        assert_eq!(p.canonical_digest(), idle);
    }
    p.commit(Tick(2), AcceptedInFlight(KEY)).unwrap();
    let running = p.canonical_digest();
    assert_ne!(idle, running);
    p.commit(Tick(3), AcceptedInFlight(KEY)).unwrap();
    assert_eq!(p.active_step_key(), Some(KEY));
    assert_eq!(p.canonical_digest(), running);
    for other in [
        FeedbackKey {
            agent: AgentId(8),
            ..KEY
        },
        FeedbackKey {
            activation: ActivationId(12),
            ..KEY
        },
        FeedbackKey {
            channel: ChannelId(4),
            ..KEY
        },
        FeedbackKey {
            execution: ExecutionId(24),
            ..KEY
        },
    ] {
        for outcome in [
            AcceptedInFlight(other),
            StepCompleted(other),
            Cancelled(other),
        ] {
            assert_eq!(p.commit(Tick(4), outcome), Err(HtnError::InvalidSettlement));
            assert_eq!(p.canonical_digest(), running);
        }
    }
    assert_eq!(
        p.commit(Tick(4), Rejected),
        Err(HtnError::InvalidSettlement)
    );
    assert_eq!(p.canonical_digest(), running);
    p.commit(Tick(4), Cancelled(KEY)).unwrap();
    assert_eq!(p.canonical_digest(), idle);
    p.commit(Tick(5), Rejected).unwrap();
    assert_eq!(p.last_outcome(), Some(PlanOutcome::Rejected));
    assert_eq!(p.active_cursor(), 0);
    assert_eq!(p.active_mtr(), &[0]);
    assert_eq!(p.fact(FactKey(0)), Some(FactValue::Bool(true)));
    p.cancel_plan();
    assert_eq!(
        p.commit(Tick(6), AcceptedInFlight(KEY)),
        Err(HtnError::InvalidSettlement)
    );
}

#[test]
fn completion_checks_the_successor_against_committed_effects() {
    let d = domain(&[TaskId(1), TaskId(2)]);
    let mut p = published(&d);
    p.commit(Tick(2), AcceptedInFlight(KEY)).unwrap();
    p.commit(Tick(3), StepCompleted(KEY)).unwrap();
    assert_eq!(p.fact(FactKey(0)), Some(FactValue::Bool(false)));
    assert!(p.active_plan().is_empty());
    assert_eq!(p.last_outcome(), Some(PlanOutcome::Invalidated));
}

#[test]
fn invalidation_survives_wire_restore_until_core_settlement() {
    let d = domain(&[TaskId(1), TaskId(2)]);
    let action = ActionDef {
        id: ActionId(1),
        channel: KEY.channel,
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
    for outcome in [StepCommitOutcome::None, AcceptedInFlight(KEY)] {
        let mut p = published(&d);
        p.commit(Tick(2), AcceptedInFlight(KEY)).unwrap();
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
        for settlement in [StepCompleted(KEY), Cancelled(KEY)] {
            p.cancel_plan();
            p.restore(&snap).unwrap();
            p.commit(Tick(4), StepCommitOutcome::None).unwrap();
            assert!(p.has_staged_plan() && p.is_active_step_in_flight());
            assert_eq!(p.current_step().unwrap().task, TaskId(1));
            assert!(
                p.propose_current_step(&action, UtilityValue::ONE, true)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(p.active_step_key(), Some(KEY));
            assert_eq!(
                p.commit(Tick(5), Rejected),
                Err(HtnError::InvalidSettlement)
            );
            p.commit(Tick(5), settlement).unwrap();
            assert!(!p.has_staged_plan() && !p.is_active_step_in_flight());
            assert_eq!(p.current_step().unwrap().task, TaskId(3));
            assert_eq!(
                p.fact(FactKey(0)),
                Some(FactValue::Bool(settlement != StepCompleted(KEY)))
            );
        }
    }
}

#[test]
fn snapshot_requires_a_valid_execution_for_a_current_step() {
    let d = domain(&[TaskId(1), TaskId(4), TaskId(3)]);
    let mut p = published(&d);
    let mut snap = p.alloc_snapshot();
    p.capture(&mut snap).unwrap();
    for key in INVALID_KEYS {
        snap.active_step_key = Some(key);
        assert_eq!(snap.validate_structure(), Err(HtnError::InvalidDomain));
        assert!(p.prepare_restore(&snap).is_err());
    }
    snap.active_step_key = None;
    snap.active_invalidated_awaiting_settlement = true;
    assert_eq!(snap.validate_structure(), Err(HtnError::InvalidDomain));

    p.commit(Tick(2), AcceptedInFlight(KEY)).unwrap();
    p.commit(Tick(3), StepCompleted(KEY)).unwrap();
    assert!(p.is_awaiting_pause_continuation());
    p.capture(&mut snap).unwrap();
    snap.active_step_key = Some(KEY);
    assert_eq!(snap.validate_structure(), Err(HtnError::InvalidDomain));
    p.cancel_plan();
    p.capture(&mut snap).unwrap();
    snap.active_step_key = Some(KEY);
    assert_eq!(snap.validate_structure(), Err(HtnError::InvalidDomain));
}

#[test]
fn planner_and_set_wire_bind_the_complete_execution_key() {
    let d = domain(&[TaskId(1)]);
    let mut p = published(&d);
    let mut snap = p.alloc_snapshot();
    let mut dst = p.alloc_snapshot();
    // This fixture has a 98-byte header, one boolean fact and a 12-byte active plan prefix.
    const TAG: usize = 98 + 2 + 12;
    const ENTRY: usize = 4 + 32 + 4; // count, set digest, entry length
    p.capture(&mut snap).unwrap();
    let mut idle = vec![0; htn_checkpoint_len(&snap).unwrap()];
    encode_htn_checkpoint(&snap, &mut idle).unwrap();
    assert_eq!(idle[TAG], 0);

    p.commit(Tick(2), AcceptedInFlight(KEY)).unwrap();
    p.capture(&mut snap).unwrap();
    let mut bytes = vec![0; htn_checkpoint_len(&snap).unwrap()];
    let mut set = vec![0; htn_planner_set_len(&[&snap]).unwrap()];
    assert_eq!(
        encode_htn_checkpoint(&snap, &mut bytes),
        Ok(idle.len() + 25)
    );
    encode_htn_planner_set(&[&snap], &mut set).unwrap();
    assert_eq!(&set[ENTRY..], bytes);
    let key = &bytes[TAG..TAG + 26];
    assert_eq!(key[0], 1);
    assert_eq!(key[1..9], KEY.agent.0.to_le_bytes());
    assert_eq!(key[9..17], KEY.activation.0.to_le_bytes());
    assert_eq!(key[17], KEY.channel.0);
    assert_eq!(key[18..26], KEY.execution.0.to_le_bytes());

    // Invalid tag, foreign agent, zero IDs, then valid fields with stale digests.
    for (offset, value) in [(0, 2), (1, 8), (9, 0), (18, 0), (9, 12), (17, 4), (18, 24)] {
        let mut bad = bytes.clone();
        bad[TAG + offset] = value;
        set[ENTRY..].copy_from_slice(&bad);
        decode_htn_checkpoint_into(&bytes, &mut dst).unwrap();
        assert_eq!(dst.active_step_key, Some(KEY));
        assert!(decode_htn_checkpoint_into(&bad, &mut dst).is_err());
        assert!(!dst.is_valid());
        assert!(decode_htn_planner_set_into(&set, &mut [&mut dst]).is_err());
        assert!(!dst.is_valid());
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
    b.publish_commit(a.prepare_commit(Tick(2), AcceptedInFlight(KEY)).unwrap());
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
    b.publish_restore(token);
}

#[test]
fn planner_set_restores_mixed_agents_and_next_ticks() {
    let d = domain(&[TaskId(4), TaskId(3)]);
    let fresh =
        || [0, 7, 99, u64::MAX].map(|id| HtnPlanner::new_owned(&d, LIMITS, AgentId(id)).unwrap());
    let mut planners = fresh();
    for (p, root) in planners.iter_mut().zip([3, 0, 1, 0]) {
        p.begin_plan(TaskId(root), Tick(0), TickDelta(10), false)
            .unwrap();
    }
    for p in &mut planners[..3] {
        p.step_plan(Tick(0), 16);
        p.commit(Tick(1), StepCommitOutcome::None).unwrap();
    }
    assert_eq!(planners[0].current_step().unwrap().task, TaskId(3));
    assert!(planners[1].is_awaiting_pause_continuation());
    let invalidated_key = FeedbackKey {
        agent: planners[2].agent(),
        ..KEY
    };
    planners[2]
        .commit(Tick(2), AcceptedInFlight(invalidated_key))
        .unwrap();
    planners[2]
        .set_fact(FactKey(0), FactValue::Bool(false))
        .unwrap();
    planners[2]
        .commit(Tick(3), StepCommitOutcome::None)
        .unwrap();
    assert_eq!(
        planners[3].step_plan(Tick(3), 1).0,
        PlanOutcome::BudgetExhausted
    );
    let snaps = planners.each_ref().map(|p| {
        let mut snap = p.alloc_snapshot();
        p.capture(&mut snap).unwrap();
        snap
    });
    assert!(snaps[2].active_invalidated_awaiting_settlement);
    assert!(snaps[3].search_active);
    let mut bytes = vec![0; htn_planner_set_len(&snaps.each_ref()).unwrap()];
    assert_eq!(
        encode_htn_planner_set(&snaps.each_ref(), &mut bytes),
        Ok(bytes.len())
    );
    assert_eq!(decode_htn_planner_set_count(&bytes), Ok(4));
    let mut restored = fresh();
    let mut slots = restored.each_ref().map(|p| p.alloc_snapshot());
    assert_eq!(
        decode_htn_planner_set_into(&bytes, &mut slots.each_mut()),
        Ok(4)
    );
    for (p, slot) in restored.iter_mut().zip(&slots) {
        p.restore(slot).unwrap();
    }
    assert_eq!(restored[2].active_step_key(), Some(invalidated_key));
    let digests = |ps: &[HtnPlanner<'_, '_>; 4]| ps.each_ref().map(|p| p.canonical_digest());
    assert_eq!(digests(&planners), digests(&restored));
    for tick in 4..=6 {
        for ps in [&mut planners, &mut restored] {
            for p in ps {
                if p.is_awaiting_pause_continuation() {
                    p.begin_resume_pause(Tick(tick), TickDelta(10)).unwrap();
                }
                if p.is_search_active() {
                    p.step_plan(Tick(tick), 16);
                }
                let outcome = match p.active_step_key() {
                    Some(key) if key == invalidated_key => Cancelled(key),
                    Some(key) => StepCompleted(key),
                    None if p.current_step().is_some() => AcceptedInFlight(FeedbackKey {
                        agent: p.agent(),
                        execution: ExecutionId(tick),
                        ..KEY
                    }),
                    None => StepCommitOutcome::None,
                };
                p.commit(Tick(tick), outcome).unwrap();
            }
        }
        assert_eq!(digests(&planners), digests(&restored));
    }
}

#[test]
fn planner_set_rejects_noncanonical_order_and_invalidates_every_slot() {
    use krisix::snapshot::CanonicalHasher;
    let d = domain(&[TaskId(1)]);
    let mut slots = [1, 2, 3].map(|id| {
        let p = HtnPlanner::new_owned(&d, LIMITS, AgentId(id)).unwrap();
        let mut snap = p.alloc_snapshot();
        p.capture(&mut snap).unwrap();
        snap
    });
    let mut bytes = vec![0; htn_planner_set_len(&slots.each_ref()).unwrap()];
    encode_htn_planner_set(&slots.each_ref(), &mut bytes).unwrap();
    assert_eq!(
        decode_htn_planner_set_into(&bytes, &mut slots.each_mut()[..2]),
        Err(HtnError::CapacityExceeded)
    );
    let stride = 4 + htn_checkpoint_len(&slots[0]).unwrap();
    for order in [[1, 0, 2], [0, 0, 2]] {
        let mut bad = bytes.clone();
        let snaps = order.map(|i| &slots[i]);
        assert!(htn_planner_set_len(&snaps).is_err());
        assert!(encode_htn_planner_set(&snaps, &mut bad).is_err());
        // Build otherwise intact entries with a matching digest for the invalid order.
        let mut h = CanonicalHasher::new(b"krisix.htn.planner_set.v1");
        h.update(&3u64.to_le_bytes());
        for (entry, snap) in bad[36..].chunks_exact_mut(stride).zip(snaps) {
            entry[..4].copy_from_slice(&((stride - 4) as u32).to_le_bytes());
            encode_htn_checkpoint(snap, &mut entry[4..]).unwrap();
            h.update(&snap.agent.0.to_le_bytes());
            h.update(&snap.canonical_digest());
        }
        bad[4..36].copy_from_slice(&h.finalize());
        assert!(decode_htn_planner_set_into(&bad, &mut slots.each_mut()).is_err());
        assert!(slots.iter().all(|s| !s.is_valid()));
        decode_htn_planner_set_into(&bytes, &mut slots.each_mut()).unwrap();
    }
    // Flip a valid boolean fact in the middle planner, leaving both digest headers intact.
    for offset in [4, 36 + stride, 36 + stride + 4 + 99, bytes.len()] {
        let mut bad = bytes.clone();
        if offset == bytes.len() {
            bad.push(0);
        } else {
            bad[offset] ^= 1;
        }
        assert!(decode_htn_planner_set_into(&bad, &mut slots.each_mut()).is_err());
        assert!(slots.iter().all(|s| !s.is_valid()));
        decode_htn_planner_set_into(&bytes, &mut slots.each_mut()).unwrap();
    }
    let mut empty = [0; 36];
    assert_eq!(encode_htn_planner_set(&[], &mut empty), Ok(36));
    assert_eq!(
        decode_htn_planner_set_into(&empty, &mut slots.each_mut()),
        Ok(0)
    );
    assert!(slots.iter().all(|s| s.is_valid()));
    empty[..4].copy_from_slice(&65536u32.to_le_bytes());
    assert!(decode_htn_planner_set_count(&empty).is_err());
    assert!(decode_htn_planner_set_into(&empty, &mut slots.each_mut()).is_err());
}
