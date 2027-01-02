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
        exec_cond_start: 0,
        exec_cond_len: 0,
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
    p.begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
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
    assert_eq!(p.canonical_digest(), snap.canonical_digest().unwrap());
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
        cooldown_group: None,
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_bindings: krisix::quota::QuotaBindings::NONE,
        quota_lease_ticks: TickDelta(0),
        delivery: ActionDeliveryPolicy::Continuous,
    };
    for outcome in [StepCommitOutcome::None, AcceptedInFlight(KEY)] {
        let mut p = published(&d);
        p.commit(Tick(2), AcceptedInFlight(KEY)).unwrap();
        p.begin_plan(TaskId(3), Tick(2), TickDelta(10), ReplanMode::Replace)
            .unwrap();
        assert_eq!(p.step_plan(Tick(2), 16).0, PlanOutcome::Ready);
        assert!(!p.has_pending_preemption(Tick(2)));
        assert!(p.has_pending_preemption(Tick(3)));
        assert_eq!(p.staged_plan().unwrap()[0].task, TaskId(3));
        assert_eq!(p.staged_mtr(), Some([].as_slice()));
        assert!(!p.prepare_commit(Tick(3), outcome).unwrap().will_publish());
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
            assert!(p.is_active_step_invalidated());
            assert!(
                p.prepare_commit(Tick(5), settlement)
                    .unwrap()
                    .will_publish()
            );
            p.commit(Tick(5), settlement).unwrap();
            assert!(!p.is_active_step_invalidated());
            assert_eq!(p.staged_plan(), None);
            assert_eq!(p.staged_mtr(), None);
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
    // This fixture has a 98-byte header, one boolean fact, a dirty flag and a 12-byte active plan prefix.
    const TAG: usize = 98 + 2 + 1 + 12;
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
    p.begin_plan(TaskId(0), Tick(2), TickDelta(5), ReplanMode::Replace)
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
        p.begin_plan(TaskId(root), Tick(0), TickDelta(10), ReplanMode::Replace)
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
            h.update(&snap.canonical_digest().unwrap());
        }
        bad[4..36].copy_from_slice(&h.finalize());
        assert!(matches!(
            HtnPlannerSetView::parse(&bad),
            Err(HtnError::Wire(krisix::wire::WireError::Unsorted))
        ));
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
    let view = HtnPlannerSetView::parse(&empty).unwrap();
    assert!(view.is_empty());
    assert_eq!(view.iter().next(), None);
    empty[..4].copy_from_slice(&65536u32.to_le_bytes());
    assert!(HtnPlannerSetView::parse(&empty).is_err());
    assert!(decode_htn_planner_set_count(&empty).is_err());
    assert!(decode_htn_planner_set_into(&empty, &mut slots.each_mut()).is_err());
}

fn search<'d>(d: &'d CompiledDomain<'d>, limits: PlannerLimits) -> HtnPlanner<'d, 'static> {
    let mut p = HtnPlanner::new_owned(d, limits, KEY.agent).unwrap();
    p.begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
        .unwrap();
    p
}

// Keep the simulation clock fixed so the F+1 publication tick is identical.
fn finish_search(p: &mut HtnPlanner<'_, '_>, slice: u32) -> (PlanOutcome, [u8; 32]) {
    loop {
        let before = p.expansions_used();
        let (outcome, wake) = p.step_plan(Tick(0), slice);
        assert!(wake.is_none());
        assert!(p.expansions_used() - before <= slice);
        if outcome == PlanOutcome::BudgetExhausted {
            assert_eq!(p.expansions_used() - before, slice);
            assert!(p.is_search_active());
            continue;
        }
        assert!(!p.is_search_active());
        let digest = p.canonical_digest();
        p.commit(Tick(1), StepCommitOutcome::None).unwrap();
        return (outcome, digest);
    }
}

fn check_slices<'d>(
    d: &'d CompiledDomain<'d>,
    limits: PlannerLimits,
    expected: PlanOutcome,
) -> HtnPlanner<'d, 'static> {
    let mut reference = search(d, limits);
    let result = finish_search(&mut reference, 1000);
    assert_eq!(result.0, expected);
    for slice in [1, 2, 3, 7, u32::MAX] {
        let mut p = search(d, limits);
        assert_eq!(finish_search(&mut p, slice), result);
        assert_eq!(p.expansions_used(), reference.expansions_used());
        assert_eq!(p.active_plan(), reference.active_plan());
        assert_eq!(p.active_mtr(), reference.active_mtr());
        assert_eq!(p.canonical_digest(), reference.canonical_digest());
    }
    reference
}

fn primitive(id: u16, precond_len: u16, effect_start: u32, effect_len: u16) -> TaskDef {
    TaskDef::Primitive {
        action: ActionId(id),
        default_target: TargetKey::None,
        target_fact: None,
        precond_start: 0,
        precond_len,
        exec_cond_start: 0,
        exec_cond_len: 0,
        effect_start,
        effect_len,
    }
}

fn trial_domain() -> CompiledDomain<'static> {
    let mut methods = [method(1); 129];
    for (i, m) in methods.iter_mut().enumerate() {
        m.method_index = i as u16;
        m.precond_len = u16::from(i != 128);
    }
    CompiledDomain::bind_owned(DomainSpec {
        facts: FACTS,
        tasks: &[
            TaskDef::Compound {
                method_start: 0,
                method_len: 129,
            },
            primitive(1, 0, 0, 0),
        ],
        methods: &methods,
        subtasks: &[TaskId(1)],
        conditions: &[FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Bool(false),
        }],
        effects: &[],
    })
    .unwrap()
}

#[test]
fn each_method_trial_spends_one_unit_and_resumes_at_the_next_offset() {
    use crate::planner::SearchPhase;
    let d = trial_domain();
    let limits = PlannerLimits {
        max_expansions: 130,
        ..LIMITS
    };
    let reference = check_slices(&d, limits, PlanOutcome::Ready);
    assert_eq!(reference.expansions_used(), 130);
    assert_eq!(reference.active_mtr(), &[128]);
    assert_eq!(reference.active_plan()[0].task, TaskId(1));

    let mut p = search(&d, limits);
    let mut slot = p.alloc_snapshot();
    for offset in 1..=128 {
        assert_eq!(p.step_plan(Tick(0), 1).0, PlanOutcome::BudgetExhausted);
        assert_eq!(p.expansions_used(), u32::from(offset));
        p.capture(&mut slot).unwrap();
        assert_eq!(slot.search_phase, SearchPhase::TryMethod);
        assert_eq!(slot.frames[0].next_method_offset, offset);
        assert_eq!(slot.working_mtr_len, 0);
        if offset == 64 {
            let mut bytes = vec![0; htn_checkpoint_len(&slot).unwrap()];
            encode_htn_checkpoint(&slot, &mut bytes).unwrap();
            p.cancel_plan();
            p.capture(&mut slot).unwrap();
            decode_htn_checkpoint_into(&bytes, &mut slot).unwrap();
            p.restore(&slot).unwrap();
        }
    }
    assert_eq!(finish_search(&mut p, 1).0, PlanOutcome::Ready);
    assert_eq!(p.canonical_digest(), reference.canonical_digest());
    for cap in [1, 7, 64, 128, 129] {
        let limited = check_slices(
            &d,
            PlannerLimits {
                max_expansions: cap,
                ..limits
            },
            PlanOutcome::ExpansionLimitReached,
        );
        assert_eq!(limited.expansions_used(), cap);
    }

    // With an incumbent at method zero all methods match, but MTR prunes each one.
    let mut p = search(&d, limits);
    p.set_fact(FactKey(0), FactValue::Bool(false)).unwrap();
    p.begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
        .unwrap();
    assert_eq!(finish_search(&mut p, 2).0, PlanOutcome::Ready);
    assert_eq!(p.active_mtr(), &[0]);
    p.begin_plan(
        TaskId(0),
        Tick(1),
        TickDelta(10),
        ReplanMode::StrictlyBetter,
    )
    .unwrap();
    assert_eq!(p.step_plan(Tick(1), 128).0, PlanOutcome::BudgetExhausted);
    assert_eq!(p.step_plan(Tick(1), 1).0, PlanOutcome::NoPlan);
    assert_eq!(p.expansions_used(), 129);
}

fn rollback_domain() -> CompiledDomain<'static> {
    let compound = |method_start, method_len| TaskDef::Compound {
        method_start,
        method_len,
    };
    let mut effects = [FactEffect {
        key: FactKey(0),
        op: FactEffectOp::Set(FactValue::Bool(false)),
        effect_type: EffectType::PlanOnly,
    }; 26];
    effects[0].op = FactEffectOp::Set(FactValue::Bool(true));
    // Root saves a prefix effect and a pending sibling. Its child tries a nested
    // branch that writes 25 effects, fails, and must unwind before the fallback.
    CompiledDomain::bind_owned(DomainSpec {
        facts: FACTS,
        tasks: &[
            compound(0, 1),
            primitive(1, 0, 0, 1),
            compound(1, 2),
            compound(3, 1),
            primitive(4, 0, 1, 25),
            primitive(5, 1, 0, 0),
        ],
        methods: &[
            method(3),
            MethodDef {
                subtask_start: 3,
                ..method(1)
            },
            MethodDef {
                method_index: 1,
                subtask_start: 2,
                ..method(1)
            },
            MethodDef {
                subtask_start: 4,
                ..method(2)
            },
        ],
        subtasks: &[
            TaskId(1),
            TaskId(2),
            TaskId(5),
            TaskId(3),
            TaskId(4),
            TaskId(5),
        ],
        conditions: &[FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Bool(true),
        }],
        effects: &effects,
    })
    .unwrap()
}

const ROLLBACK_LIMITS: PlannerLimits = PlannerLimits {
    max_undo_entries: 26,
    ..LIMITS
};

#[test]
fn backtracking_slices_undo_and_frames_and_survives_every_checkpoint() {
    use crate::planner::SearchPhase;
    let d = rollback_domain();
    let reference = check_slices(&d, ROLLBACK_LIMITS, PlanOutcome::Ready);
    assert_eq!(reference.expansions_used(), 14);
    assert_eq!(reference.active_mtr(), &[0, 1]);
    assert!(
        reference
            .active_plan()
            .iter()
            .map(|s| s.task.0)
            .eq([1, 5, 5])
    );
    let mut p = search(&d, ROLLBACK_LIMITS);
    let mut snap = p.alloc_snapshot();
    let mut dst = p.alloc_snapshot();
    for unit in 1..14 {
        assert_eq!(p.step_plan(Tick(0), 1).0, PlanOutcome::BudgetExhausted);
        p.capture(&mut snap).unwrap();
        if (6..=10).contains(&unit) {
            assert_eq!(snap.search_phase, SearchPhase::Backtrack);
            assert_eq!(snap.undo_len, [26, 18, 10, 2, 1][unit - 6]);
            assert_eq!(snap.frame_len, if unit < 10 { 3 } else { 2 });
        } else if unit == 11 {
            assert_eq!(snap.search_phase, SearchPhase::TryMethod);
            assert_eq!(snap.task_stack_len, 1);
        }
        let mut wire = vec![0; htn_planner_set_len(&[&snap]).unwrap()];
        encode_htn_planner_set(&[&snap], &mut wire).unwrap();
        decode_htn_planner_set_into(&wire, &mut [&mut dst]).unwrap();
        p = search(&d, ROLLBACK_LIMITS);
        p.restore(&dst).unwrap();
        assert_eq!(p.canonical_digest(), snap.canonical_digest().unwrap());
    }
    assert_eq!(finish_search(&mut p, 1).0, PlanOutcome::Ready);
    assert_eq!(p.canonical_digest(), reference.canonical_digest());
    for cap in 6..=13 {
        check_slices(
            &d,
            PlannerLimits {
                max_expansions: cap,
                ..ROLLBACK_LIMITS
            },
            PlanOutcome::ExpansionLimitReached,
        );
    }
    check_slices(&d, LIMITS, PlanOutcome::CapacityExceeded);
    check_slices(
        &d,
        PlannerLimits {
            max_depth: 1,
            ..ROLLBACK_LIMITS
        },
        PlanOutcome::NoPlan,
    );
    check_slices(
        &domain(&[TaskId(1), TaskId(4), TaskId(3)]),
        LIMITS,
        PlanOutcome::Pending,
    );
}

#[test]
fn restore_rejects_invalid_phases_and_undo_marks() {
    use crate::planner::SearchPhase;
    let d = rollback_domain();
    let mut p = search(&d, ROLLBACK_LIMITS);
    let mut snap = p.alloc_snapshot();
    let mut dst = p.alloc_snapshot();
    assert_eq!(p.step_plan(Tick(0), 7).0, PlanOutcome::BudgetExhausted);
    p.capture(&mut snap).unwrap();
    let mut wire = vec![0; htn_checkpoint_len(&snap).unwrap()];
    encode_htn_checkpoint(&snap, &mut wire).unwrap();
    // Fixed header, one boolean, dirty flag, absent active/staged plans, search flag and count.
    const PHASE: usize = 98 + 2 + 1 + 2 + 1 + 4;
    assert_eq!(wire[PHASE], 2);
    // Root, flags, deadline, shadow fact, undo count and entries, frame count,
    // two earlier frames (one saved sibling), then three u16 fields.
    let mark = PHASE + 1 + 12 + 2 + 4 + 4 * snap.undo_len + 4 + 22 + 26 + 6;
    assert_eq!(&wire[mark..mark + 4], &1u32.to_le_bytes());
    for (offset, value) in [(PHASE, 3), (PHASE, 0), (PHASE, 1), (mark, 2), (mark, 255)] {
        let mut bad = wire.clone();
        bad[offset] = value;
        assert!(decode_htn_checkpoint_into(&bad, &mut dst).is_err());
        assert!(!dst.is_valid());
    }
    for phase in [SearchPhase::Decompose, SearchPhase::TryMethod] {
        snap.search_phase = phase;
        assert!(snap.validate_structure().is_err());
        assert!(p.prepare_restore(&snap).is_err());
    }
    snap.search_phase = SearchPhase::Backtrack;
    for mark in [0, 2, u32::MAX] {
        snap.frames[2].undo_mark = mark;
        assert!(snap.validate_structure().is_err());
        assert!(p.prepare_restore(&snap).is_err());
    }
    p.cancel_plan();
    p.capture(&mut snap).unwrap();
    snap.search_phase = SearchPhase::Backtrack;
    assert!(p.prepare_restore(&snap).is_err());
}

#[test]
fn planner_set_view_binds_mixed_domain_headers_and_borrows_exact_records() {
    let a = trial_domain();
    let b = rollback_domain();
    let limits = PlannerLimits {
        max_expansions: 256,
        ..ROLLBACK_LIMITS
    };
    let roster = [(77, &b, 7), (4, &a, 62), (91, &a, 130)];
    let snaps = roster.map(|(id, d, units)| {
        let mut p = HtnPlanner::new_owned(d, limits, AgentId(id)).unwrap();
        p.begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
            .unwrap();
        p.step_plan(Tick(0), units);
        let mut snap = p.alloc_snapshot();
        p.capture(&mut snap).unwrap();
        snap
    });
    let ordered = [&snaps[1], &snaps[0], &snaps[2]];
    let mut wire = vec![0; htn_planner_set_len(&ordered).unwrap()];
    encode_htn_planner_set(&ordered, &mut wire).unwrap();
    let view = HtnPlannerSetView::parse(&wire).unwrap();
    let mut dsts = roster.map(|(_, d, _)| HtnSnapshot::new_owned(d, limits).unwrap());
    let mut pos = 36;
    assert_eq!(view.iter().len(), 3);
    for (entry, source) in view.iter().zip(ordered) {
        let i = roster
            .iter()
            .position(|&(id, d, _)| entry.agent == AgentId(id) && entry.domain_hash == d.hash())
            .unwrap();
        pos += 4;
        let end = pos + htn_checkpoint_len(source).unwrap();
        assert!(core::ptr::eq(entry.payload, &wire[pos..end]));
        pos = end;
        decode_htn_checkpoint_into(entry.payload, &mut dsts[i]).unwrap();
    }
    assert_eq!(pos, wire.len());
    for (dst, src) in dsts.iter().zip(&snaps) {
        assert!(dst.is_valid());
        assert_eq!(dst.canonical_digest(), src.canonical_digest());
    }
    // Includes domain hashes, agent IDs, lengths, both digest levels and bodies.
    for i in 0..wire.len() {
        wire[i] ^= 1;
        assert!(HtnPlannerSetView::parse(&wire).is_err(), "byte {i}");
        wire[i] ^= 1;
        assert!(HtnPlannerSetView::parse(&wire[..i]).is_err(), "prefix {i}");
    }
    wire.push(0);
    assert!(HtnPlannerSetView::parse(&wire).is_err());
}

#[test]
fn shared_arc_planner_is_static_and_bit_exact_with_borrowed() {
    extern crate alloc;
    use alloc::sync::Arc;

    let domain = Arc::new(trial_domain());
    let limits = PlannerLimits {
        max_expansions: 128,
        ..ROLLBACK_LIMITS
    };
    let mut owned = HtnPlanner::new_owned(&domain, limits, AgentId(7)).unwrap();
    let mut shared: HtnPlanner<'static, 'static> =
        HtnPlanner::new_shared(Arc::clone(&domain), limits, AgentId(7)).unwrap();
    assert_eq!(shared.domain().hash(), domain.hash());

    owned
        .begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
        .unwrap();
    shared
        .begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
        .unwrap();
    assert_eq!(owned.step_plan(Tick(0), 64), shared.step_plan(Tick(0), 64));
    assert_eq!(owned.canonical_digest(), shared.canonical_digest());
    let mut snap = shared.alloc_snapshot();
    shared.capture(&mut snap).unwrap();
    assert_eq!(snap.canonical_digest().unwrap(), owned.canonical_digest());
}

#[test]
fn restore_rejects_mismatched_undo_key_and_oob_active_or_staged_mtr() {
    let d = CompiledDomain::bind(DomainSpec {
        facts: &[
            FactDef {
                kind: FactKind::Bool,
                default: FactValue::Bool(false),
            },
            FactDef {
                kind: FactKind::Bool,
                default: FactValue::Bool(false),
            },
        ],
        tasks: &[
            TaskDef::Compound {
                method_start: 0,
                method_len: 1,
            },
            TaskDef::Primitive {
                action: ActionId(0),
                default_target: TargetKey::None,
                target_fact: None,
                precond_start: 0,
                precond_len: 0,
                exec_cond_start: 0,
                exec_cond_len: 0,
                effect_start: 0,
                effect_len: 1,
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
                effect_len: 0,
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
        subtasks: &[TaskId(1), TaskId(2)],
        conditions: &[],
        effects: &[FactEffect {
            key: FactKey(0),
            op: FactEffectOp::Set(FactValue::Bool(true)),
            effect_type: EffectType::PlanAndExecute,
        }],
    })
    .unwrap();

    // 1. Mid-search snapshot with tampered `undo_stack[0].key` (FactKey(1) instead of FactKey(0)).
    let mut p = HtnPlanner::new_owned(
        &d,
        PlannerLimits {
            max_facts: 2,
            ..LIMITS
        },
        AgentId(1),
    )
    .unwrap();
    p.begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
        .unwrap();
    // Step 1 expands Compound(0); Step 2 executes Primitive(1) logging UndoEntry for FactKey(0).
    assert_eq!(p.step_plan(Tick(0), 2).0, PlanOutcome::BudgetExhausted);
    let mut mid_snap = p.alloc_snapshot();
    p.capture(&mut mid_snap).unwrap();
    assert_eq!(mid_snap.undo_len, 1);
    mid_snap.undo_stack[0].key = FactKey(1);
    assert_eq!(
        p.prepare_restore(&mid_snap).unwrap_err(),
        HtnError::InvalidFact
    );

    // 2. Staged/active snapshot with out-of-range MTR method index (`u16::MAX`).
    assert_eq!(p.step_plan(Tick(0), 4).0, PlanOutcome::Ready);
    let mut staged_snap = p.alloc_snapshot();
    p.capture(&mut staged_snap).unwrap();
    assert!(staged_snap.staged_mtr_len > 0);
    staged_snap.staged_mtr[0] = u16::MAX;
    assert_eq!(
        p.prepare_restore(&staged_snap).unwrap_err(),
        HtnError::InvalidDomain
    );

    p.commit(Tick(1), StepCommitOutcome::None).unwrap();
    let mut active_snap = p.alloc_snapshot();
    p.capture(&mut active_snap).unwrap();
    assert!(active_snap.active_mtr_len > 0);
    active_snap.active_mtr[0] = u16::MAX;
    assert_eq!(
        p.prepare_restore(&active_snap).unwrap_err(),
        HtnError::InvalidDomain
    );
}

mod upgrade;
