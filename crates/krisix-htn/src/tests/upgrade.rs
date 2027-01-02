use super::*;
use alloc::vec::Vec;
use krisix::prelude::*;

struct World;
impl WorldView for World {
    fn read_input(
        &self,
        _: AgentId,
        _: TargetKey,
        _: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        Ok(NormalizedScore::ONE)
    }
}

fn settlement_brain() -> CompiledBrain<'static> {
    settlement_brain_with_target(false)
}

fn settlement_brain_with_target(targeted: bool) -> CompiledBrain<'static> {
    use krisix::brain::{BrainSpec, ScopeDef};
    const fn action(id: u16, priority: u16) -> ActionDef {
        ActionDef {
            id: ActionId(id),
            channel: ChannelId(0),
            priority,
            resources: ResourceMask::NONE,
            targeted: false,
            aggregation: Aggregation::Product,
            weight: UtilityValue::ONE,
            hysteresis_multiplier: UtilityValue::ONE,
            hysteresis_additive: UtilityValue::ZERO,
            considerations: IndexRange::new(0, 0),
            min_commit_ticks: TickDelta(0),
            cooldown_group: None,
            cooldown_ticks: TickDelta(0),
            max_duration_ticks: None,
            quota_bindings: krisix::quota::QuotaBindings::NONE,
            quota_lease_ticks: TickDelta(0),
            delivery: ActionDeliveryPolicy::Continuous,
        }
    }
    const ACTIONS: [ActionDef; 2] = [action(0, 1), action(1, 2)];
    const TARGETED: [ActionDef; 2] = [
        ActionDef {
            targeted: true,
            ..ACTIONS[0]
        },
        ACTIONS[1],
    ];
    const SCOPES: [ScopeDef; 1] = [ScopeDef {
        id: ScopeId(0),
        parent: None,
        depth: 0,
        actions: IndexRange::new(0, 2),
        transitions: IndexRange::new(0, 0),
        unhandled_completion: UnhandledCompletionPolicy::Stay,
        failure_target: None,
    }];
    CompiledBrain::bind(BrainSpec {
        num_channels: 1,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: &SCOPES,
        scope_actions: &[ActionId(0), ActionId(1)],
        actions: if targeted { &TARGETED } else { &ACTIONS },
        considerations: &[],
        lut_table: &[],
        transitions: &[],
        slot_writes: &[],
        transient_slots: &[],
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &[],
        quota_pools: &[],
    })
    .unwrap()
}

#[test]
fn idle_settlement_validates_the_token_without_requiring_a_live_agent() {
    let _guard = DeterministicFpGuard::enter();
    let brain = settlement_brain();
    let d = domain(&[TaskId(1)]);
    let p = HtnPlanner::new_owned(&d, LIMITS, KEY.agent).unwrap();
    let mut k = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 1, 1)).unwrap();
    let plan = k.plan_tick(&World, Tick(0), 0, false).unwrap();
    let stale = k.prepare_commit(&plan, &[]).unwrap();
    let valid = k.prepare_commit(&plan, &[]).unwrap();
    assert_eq!(
        p.resolve_step_commit_outcome(&k, &valid, None),
        Ok(StepCommitOutcome::None)
    );
    assert_eq!(
        p.resolve_step_commit_outcome(&k, &stale, None),
        Err(HtnError::Core(KrisixError::InvalidInput))
    );
    let foreign = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 1, 1)).unwrap();
    assert_eq!(
        p.resolve_step_commit_outcome(&foreign, &valid, None),
        Err(HtnError::Core(KrisixError::InvalidInput))
    );
}

#[test]
fn despawned_execution_cannot_continue_without_a_prepared_exit() {
    let _guard = DeterministicFpGuard::enter();
    let brain = settlement_brain();
    let d = domain(&[TaskId(1)]);
    let mut p = published(&d);
    let mut k = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 1, 1)).unwrap();
    k.spawn_agent(p.agent(), PhaseSlot(0)).unwrap();
    let mut batch = k.alloc_batch_output(false);
    k.tick_all(
        &World,
        Tick(0),
        1,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut NoopTrace,
        None,
    )
    .unwrap();
    let exec = k.active_execution(p.agent(), ChannelId(0)).unwrap();
    assert_eq!(exec.action, p.current_step().unwrap().action);
    let key = exec.feedback_key(p.agent(), ChannelId(0));
    p.commit(Tick(2), AcceptedInFlight(key)).unwrap();
    k.despawn_agent(p.agent()).unwrap();
    let plan = k.plan_tick(&World, Tick(1), 0, false).unwrap();
    let prepared = k.prepare_commit(&plan, &[]).unwrap();
    assert_eq!(k.prepared_exit(&prepared, key), Ok(None));
    assert_eq!(
        p.resolve_step_commit_outcome(&k, &prepared, None),
        Err(HtnError::InvalidSettlement)
    );
}

#[test]
fn handshake_matches_the_pair_and_tracks_the_exact_execution() {
    use core::error::Error;
    let _guard = DeterministicFpGuard::enter();
    let brain = settlement_brain();
    let single_step = |id, target| {
        let mut task = primitive(id, 0, 0, 0);
        if let TaskDef::Primitive { default_target, .. } = &mut task {
            *default_target = target;
        }
        CompiledDomain::bind_owned(DomainSpec {
            facts: FACTS,
            tasks: &[task],
            methods: &[],
            subtasks: &[],
            conditions: &[],
            effects: &[],
        })
        .unwrap()
    };
    let d = single_step(0, TargetKey::None);
    let mut p = published(&d);
    let mut k = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 1, 1)).unwrap();
    k.spawn_agent(p.agent(), PhaseSlot(0)).unwrap();
    let mut batch = k.alloc_batch_output(false);
    let plan = k.plan_tick(&World, Tick(0), 0, false).unwrap();
    k.run_batch(
        &plan,
        0..plan.work_count,
        &World,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    let proposed = p.current_step().unwrap();
    let proposal = p
        .propose_current_step(&brain.actions()[0], UtilityValue::ONE, false)
        .unwrap()
        .unwrap();
    k.push_external_proposal(proposal).unwrap();
    let prep = k
        .prepare_commit(&plan, core::slice::from_ref(&batch))
        .unwrap();
    assert_eq!(
        p.resolve_step_commit_outcome(&k, &prep, None),
        Ok(StepCommitOutcome::None)
    );
    let wrong_task = PlanStep {
        task: TaskId(1),
        ..proposed
    };
    assert_eq!(
        p.resolve_step_commit_outcome(&k, &prep, Some(wrong_task)),
        Err(HtnError::InvalidSettlement)
    );
    for (id, target, expected) in [
        (0, TargetKey::Entity(1), Ok(Rejected)),
        (1, TargetKey::None, Ok(Rejected)),
        (99, TargetKey::None, Err(HtnError::InvalidDomain)),
    ] {
        let other_domain = single_step(id, target);
        let other = published(&other_domain);
        let step = other.current_step();
        assert_eq!(
            p.resolve_step_commit_outcome(&k, &prep, step),
            Err(HtnError::InvalidSettlement)
        );
        assert_eq!(other.resolve_step_commit_outcome(&k, &prep, step), expected);
    }
    let result = resolve_step_commit_outcome(&k, &prep, &p, Some(proposed)).unwrap();
    let AcceptedInFlight(key) = result else {
        panic!("expected accepted step")
    };
    let htn = p.prepare_commit(Tick(2), result).unwrap();
    let _ = k.publish_commit(prep, &mut NoopTrace, None);
    p.publish_commit(htn);
    assert_eq!(
        k.active_execution(p.agent(), ChannelId(0))
            .unwrap()
            .feedback_key(p.agent(), ChannelId(0)),
        key
    );
    let plan = k.plan_tick(&World, Tick(1), 0, false).unwrap();
    batch.clear(false);
    k.run_batch(
        &plan,
        0..plan.work_count,
        &World,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    let renewal = k
        .prepare_commit(&plan, core::slice::from_ref(&batch))
        .unwrap();
    assert_eq!(
        p.resolve_step_commit_outcome(&k, &renewal, Some(proposed)),
        Err(HtnError::InvalidSettlement)
    );
    assert_eq!(
        p.resolve_step_commit_outcome(&k, &renewal, None),
        Ok(StepCommitOutcome::None)
    );
    k.push_external_proposal(ActionProposal {
        action: ActionId(1),
        priority: 2,
        ..proposal
    })
    .unwrap();
    let interrupt = k
        .prepare_commit(&plan, core::slice::from_ref(&batch))
        .unwrap();
    assert_eq!(
        p.resolve_step_commit_outcome(&k, &interrupt, None),
        Ok(Cancelled(key))
    );
    let err = p
        .resolve_step_commit_outcome(&k, &renewal, None)
        .unwrap_err();
    assert_eq!(err, HtnError::Core(KrisixError::InvalidInput));
    assert_eq!(
        err.source().unwrap().downcast_ref::<KrisixError>(),
        Some(&KrisixError::InvalidInput)
    );
    assert!(alloc::format!("{err}").contains("core error"));
    k.clear_pending_external_proposals();
    let clean = k
        .prepare_commit(&plan, core::slice::from_ref(&batch))
        .unwrap();
    let _ = k.publish_commit(clean, &mut NoopTrace, None);
    k.push_feedback(ActionFeedback {
        key,
        status: TaskStatus::Success,
    })
    .unwrap();
    let plan = k.plan_tick(&World, Tick(2), 1, false).unwrap();
    batch.clear(false);
    k.run_batch(
        &plan,
        0..plan.work_count,
        &World,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    let done = k.prepare_commit(&plan, &[batch]).unwrap();
    assert_eq!(
        p.resolve_step_commit_outcome(&k, &done, None),
        Ok(StepCompleted(key))
    );
}

#[test]
fn mixed_positioned_branches_cannot_restore_or_settle_the_same_feedback_key() {
    let _guard = DeterministicFpGuard::enter();
    let brain = settlement_brain_with_target(true);
    let mut task = primitive(0, 0, 0, 0);
    if let TaskDef::Primitive { target_fact, .. } = &mut task {
        *target_fact = Some(FactKey(0));
    }
    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &[fact(FactValue::Target(TargetKey::None))],
        tasks: &[task],
        methods: &[],
        subtasks: &[],
        conditions: &[],
        effects: &[],
    })
    .unwrap();
    let branch = |local_x| {
        let target = TargetKey::positioned(
            CellKey {
                chunk_x: -1,
                chunk_y: 2,
                floor: 3,
                local_x,
                local_y: 5,
            },
            42,
        );
        let mut p = HtnPlanner::new_owned(&domain, LIMITS, AgentId(7)).unwrap();
        p.set_fact(FactKey(0), FactValue::Target(target)).unwrap();
        p.begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
            .unwrap();
        assert_eq!(p.step_plan(Tick(0), 16).0, PlanOutcome::Ready);
        p.commit(Tick(1), StepCommitOutcome::None).unwrap();
        let mut k = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 1, 1)).unwrap();
        k.spawn_agent(p.agent(), PhaseSlot(0)).unwrap();
        let plan = k.plan_tick(&World, Tick(2), 0, false).unwrap();
        k.push_external_proposal(
            p.propose_current_step(&brain.actions()[0], UtilityValue::ONE, false)
                .unwrap()
                .unwrap(),
        )
        .unwrap();
        let core = k.prepare_commit(&plan, &[]).unwrap();
        let outcome = p
            .resolve_step_commit_outcome(&k, &core, p.current_step())
            .unwrap();
        let htn = p.prepare_commit(Tick(2), outcome).unwrap();
        let _ = k.publish_commit(core, &mut NoopTrace, None);
        p.publish_commit(htn);
        assert_eq!(p.verify_active_step_binding(&k), Ok(()));
        (k, p)
    };
    let (mut k, a) = branch(1);
    let (_, b) = branch(2);
    let key = a.active_step_key().unwrap();
    assert_eq!(b.active_step_key(), Some(key));
    assert_eq!(
        b.verify_active_step_binding(&k),
        Err(HtnError::InvalidSettlement)
    );
    let mut ks = k.alloc_snapshot();
    k.capture(&mut ks).unwrap();
    let mut hs = b.alloc_snapshot();
    b.capture(&mut hs).unwrap();
    let restore = k.prepare_restore(&ks).unwrap();
    assert!(a.prepare_restore(&hs).is_ok());
    assert_eq!(
        a.prepare_restore_with_kernel(&hs, &restore).unwrap_err(),
        HtnError::InvalidSettlement
    );
    a.capture(&mut hs).unwrap();
    assert!(b.prepare_restore_with_kernel(&hs, &restore).is_ok());
    for status in [None, Some(TaskStatus::Success)] {
        if let Some(status) = status {
            k.push_feedback(ActionFeedback { key, status }).unwrap();
        }
        let plan = k.plan_tick(&World, Tick(3), 0, false).unwrap();
        let mut batch = k.alloc_batch_output(false);
        k.run_batch(
            &plan,
            0..plan.work_count,
            &World,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
        let core = k.prepare_commit(&plan, &[batch]).unwrap();
        assert_eq!(
            b.resolve_step_commit_outcome(&k, &core, None),
            Err(HtnError::InvalidSettlement)
        );
        assert_eq!(
            a.resolve_step_commit_outcome(&k, &core, None),
            Ok(if status.is_some() {
                StepCompleted(key)
            } else {
                StepCommitOutcome::None
            })
        );
    }
}

fn fact(default: FactValue) -> FactDef {
    FactDef {
        kind: default.kind(),
        default,
    }
}
fn update(index: u16, value: FactValue) -> FactUpdate {
    FactUpdate {
        key: FactKey(index),
        value,
    }
}
fn effect(index: u16, op: FactEffectOp) -> FactEffect {
    FactEffect {
        key: FactKey(index),
        op,
        effect_type: EffectType::PlanAndExecute,
    }
}
fn roundtrip_domain(spec: DomainSpec<'_>) -> CompiledDomain<'static> {
    let domain = CompiledDomain::bind(spec).unwrap();
    let bytes = encode_domain_payload_owned(&domain).unwrap();
    let decoded = decode_domain_payload_owned(&bytes).unwrap();
    assert_eq!(decoded.hash(), domain.hash());
    assert_eq!(decoded.methods(), spec.methods);
    assert_eq!(decoded.effects(), spec.effects);
    assert_eq!(decoded.conditions(), spec.conditions);
    assert_eq!(encode_domain_payload_owned(&decoded).unwrap(), bytes);
    decoded
}

fn roundtrip(p: &mut HtnPlanner<'_, 'static>) {
    let mut slot = p.alloc_snapshot();
    let digest = p.canonical_digest();
    p.capture(&mut slot).unwrap();
    let wire = encode_htn_planner_set_owned(&[&slot]).unwrap();
    slot.mark_recycled();
    assert!(!slot.is_valid());
    assert_eq!(slot.canonical_digest(), None);
    assert!(htn_checkpoint_len(&slot).is_err());
    assert!(p.prepare_restore(&slot).is_err());
    p.cancel_plan();
    assert_eq!(decode_htn_planner_set_into(&wire, &mut [&mut slot]), Ok(1));
    assert!(slot.is_valid());
    let token = p.prepare_restore(&slot).unwrap();
    assert_eq!(token.canonical_digest(), Some(digest));
    p.publish_restore(token);
    assert_eq!(p.canonical_digest(), digest);
}

#[test]
fn comparison_matrix_and_effect_bind_errors() {
    use FactCompareOp::*;
    use FactValue::*;
    let _guard = DeterministicFpGuard::enter();
    assert_eq!(HTN_SCHEMA_VERSION, 1);
    let values = [
        (Bool(false), Bool(true)),
        (Integer(-9), Integer(5)),
        (Score(NormalizedScore::ZERO), Score(NormalizedScore::ONE)),
        (Target(TargetKey::None), Target(TargetKey::Entity(42))),
    ];
    for (a, b) in values {
        let defs = [
            fact(a),
            fact(b),
            fact(if a.kind() == FactKind::Bool {
                Integer(0)
            } else {
                Bool(false)
            }),
        ];
        let spec = DomainSpec {
            facts: &defs,
            tasks: &[TaskDef::PausePlan],
            methods: &[],
            subtasks: &[],
            conditions: &[],
            effects: &[],
        };
        let cmp = |lhs, rhs, op| FactCondition::CompareFacts {
            lhs: FactKey(lhs),
            rhs: FactKey(rhs),
            op,
        };
        for (op, expected) in [
            (Eq, [false, true, false]),
            (Ne, [true, false, true]),
            (Lt, [true, false, false]),
            (Le, [true, true, false]),
            (Gt, [false, false, true]),
            (Ge, [false, true, true]),
        ] {
            let cond = cmp(0, 1, op);
            let conds = [cond];
            let trial = DomainSpec {
                conditions: &conds,
                ..spec
            };
            if !matches!(op, Eq | Ne) && matches!(a, Bool(_) | Target(_)) {
                assert_eq!(
                    CompiledDomain::bind(trial).unwrap_err(),
                    HtnError::InvalidFact
                );
            } else {
                roundtrip_domain(trial);
                assert_eq!(
                    [[a, b], [a, a], [b, a]].map(|facts| cond.evaluate(&facts)),
                    expected
                );
            }
        }
        for cond in [cmp(0, 2, Eq), cmp(0, 3, Ne), cmp(4, 0, Eq)] {
            assert_eq!(
                CompiledDomain::bind(DomainSpec {
                    conditions: &[cond],
                    ..spec
                })
                .unwrap_err(),
                HtnError::InvalidFact
            );
        }
        let copy = effect(0, FactEffectOp::CopyFact(FactKey(1)));
        roundtrip_domain(DomainSpec {
            effects: &[copy],
            ..spec
        });
        assert_eq!(copy.apply_to_facts(&[a, b]), Some(b));
        for bad in [
            effect(0, FactEffectOp::CopyFact(FactKey(2))),
            effect(0, FactEffectOp::CopyFact(FactKey(3))),
            effect(4, copy.op),
            effect(0, FactEffectOp::AddScore(f32::NAN)),
            effect(0, FactEffectOp::AddScore(f32::INFINITY)),
            effect(0, FactEffectOp::AddScore(f32::NEG_INFINITY)),
        ] {
            assert_eq!(
                CompiledDomain::bind(DomainSpec {
                    effects: &[bad],
                    ..spec
                })
                .unwrap_err(),
                HtnError::InvalidFact
            );
        }
        if a.kind() != FactKind::Score {
            assert_eq!(
                CompiledDomain::bind(DomainSpec {
                    effects: &[effect(0, FactEffectOp::AddScore(0.25))],
                    ..spec
                })
                .unwrap_err(),
                HtnError::InvalidFact
            );
            for c in [
                FactCondition::ScoreGt(FactKey(0), NormalizedScore::ZERO),
                FactCondition::ScoreLt(FactKey(0), NormalizedScore::ONE),
            ] {
                assert_eq!(
                    CompiledDomain::bind(DomainSpec {
                        conditions: &[c],
                        ..spec
                    })
                    .unwrap_err(),
                    HtnError::InvalidFact
                );
            }
        }
    }
}

#[test]
fn score_effects_read_in_order_in_shadow_and_on_completion() {
    let _guard = DeterministicFpGuard::enter();
    let score = |v| FactValue::Score(NormalizedScore::try_new(v).unwrap());
    let half = NormalizedScore::try_new(0.5).unwrap();
    let conds = [
        FactCondition::ScoreGt(FactKey(0), half),
        FactCondition::ScoreLt(FactKey(1), half),
        FactCondition::CompareFacts {
            lhs: FactKey(0),
            rhs: FactKey(1),
            op: FactCompareOp::Gt,
        },
    ];
    for c in &conds {
        assert!(!c.evaluate(&[score(0.5); 2]));
    }
    let effects = [
        effect(0, FactEffectOp::AddScore(1.0)),
        effect(1, FactEffectOp::CopyFact(FactKey(0))),
        effect(1, FactEffectOp::AddScore(-0.75)),
    ];
    let d = roundtrip_domain(DomainSpec {
        facts: &[fact(score(0.5)), fact(score(0.5))],
        tasks: &[
            TaskDef::Compound {
                method_start: 0,
                method_len: 1,
            },
            primitive(1, 0, 0, 3),
            primitive(2, 3, 0, 0),
        ],
        methods: &[method(2)],
        subtasks: &[TaskId(1), TaskId(2)],
        conditions: &conds,
        effects: &effects,
    });
    let mut p = search(
        &d,
        PlannerLimits {
            max_facts: 2,
            ..LIMITS
        },
    );
    assert_eq!(p.step_plan(Tick(0), 2).0, PlanOutcome::BudgetExhausted);
    roundtrip(&mut p);
    assert_eq!(p.step_plan(Tick(0), 1).0, PlanOutcome::Ready);
    p.commit(Tick(1), StepCommitOutcome::None).unwrap();
    p.commit(Tick(2), Rejected).unwrap();
    assert_eq!(p.committed_facts(), &[score(0.5); 2]);
    assert!(!p.facts_dirty_since_plan());
    p.commit(Tick(3), AcceptedInFlight(KEY)).unwrap();
    p.commit(Tick(4), StepCompleted(KEY)).unwrap();
    assert_eq!(p.committed_facts(), &[score(1.0), score(0.25)]);
    assert!(p.facts_dirty_since_plan());
    for (delta, expected) in [
        (-2.0, 0.0),
        (-0.0, 0.0),
        (f32::from_bits(1), 0.0),
        (f32::MIN_POSITIVE, f32::MIN_POSITIVE),
    ] {
        let op = effect(0, FactEffectOp::AddScore(delta));
        assert_eq!(op.apply(score(0.0)), Some(score(expected)));
        roundtrip_domain(DomainSpec {
            effects: &[op],
            tasks: &[TaskDef::PausePlan],
            methods: &[],
            subtasks: &[],
            ..d.as_spec()
        });
    }
}

#[test]
fn nested_monitors_survive_slices_and_pause_without_leaking_to_siblings() {
    let methods = [
        MethodDef {
            exec_cond_len: 1,
            ..method(2)
        },
        MethodDef {
            exec_cond_start: 1,
            exec_cond_len: 1,
            subtask_start: 2,
            ..method(3)
        },
    ];
    let tasks = [
        TaskDef::Compound {
            method_start: 0,
            method_len: 1,
        },
        TaskDef::Compound {
            method_start: 1,
            method_len: 1,
        },
        primitive(2, 0, 0, 0),
        TaskDef::PausePlan,
    ];
    let spec = DomainSpec {
        facts: &[FACTS[0]; 2],
        tasks: &tasks,
        methods: &methods,
        subtasks: &[TaskId(1), TaskId(2), TaskId(2), TaskId(3), TaskId(2)],
        conditions: &[
            FactCondition::Eq {
                key: FactKey(0),
                value: FactValue::Bool(true),
            },
            FactCondition::Eq {
                key: FactKey(1),
                value: FactValue::Bool(true),
            },
        ],
        effects: &[],
    };
    let d = roundtrip_domain(spec);
    let mut other = methods;
    other[1].exec_cond_start = 0;
    assert_ne!(
        d.hash(),
        CompiledDomain::bind(DomainSpec {
            methods: &other,
            ..spec
        })
        .unwrap()
        .hash()
    );
    other[1].exec_cond_start = u32::MAX;
    assert_eq!(
        CompiledDomain::bind(DomainSpec {
            methods: &other,
            ..spec
        })
        .unwrap_err(),
        HtnError::InvalidDomain
    );
    let mut p = search(
        &d,
        PlannerLimits {
            max_facts: 2,
            ..LIMITS
        },
    );
    for _ in 0..3 {
        assert_eq!(p.step_plan(Tick(0), 1).0, PlanOutcome::BudgetExhausted);
        roundtrip(&mut p);
    }
    assert_eq!(p.step_plan(Tick(0), 1).0, PlanOutcome::Pending);
    roundtrip(&mut p);
    assert_eq!(p.staged_mtr(), Some([0, 0].as_slice()));
    p.commit(Tick(1), StepCommitOutcome::None).unwrap();
    for tick in [2, 6] {
        roundtrip(&mut p);
        for key in [0, 1] {
            assert!(
                p.set_facts(&[update(key, FactValue::Bool(false))])
                    .unwrap()
                    .executing_conditions_failed
            );
            assert_eq!(p.set_fact(FactKey(key), FactValue::Bool(true)), Ok(true));
            assert!(p.executing_conditions_hold());
        }
        p.commit(Tick(tick), AcceptedInFlight(KEY)).unwrap();
        p.commit(Tick(tick + 1), StepCompleted(KEY)).unwrap();
        if tick == 2 {
            p.begin_resume_pause(Tick(4), TickDelta(10)).unwrap();
            assert!(!p.facts_dirty_since_plan());
            roundtrip(&mut p);
            assert_eq!(p.step_plan(Tick(4), 8).0, PlanOutcome::Ready);
            roundtrip(&mut p);
            p.commit(Tick(5), StepCommitOutcome::None).unwrap();
        }
    }
    assert_eq!(p.current_step().unwrap().task, TaskId(2));
    p.set_fact(FactKey(1), FactValue::Bool(false)).unwrap();
    assert!(!p.is_step_valid(0));
    assert!(p.is_step_valid(1));
    assert!(!p.is_step_valid(2));
    assert!(p.executing_conditions_hold());
    p.set_fact(FactKey(0), FactValue::Bool(false)).unwrap();
    assert!(!p.executing_conditions_hold());
    p.commit(Tick(8), StepCommitOutcome::None).unwrap();
    assert_eq!(p.last_outcome(), Some(PlanOutcome::Invalidated));
}

#[test]
fn atomic_projection_reports_changes_and_preserves_snapshotted_inputs() {
    let target = |id| FactValue::Target(TargetKey::Entity(id));
    let mut task = primitive(0, 0, 0, 0);
    if let TaskDef::Primitive {
        target_fact,
        exec_cond_len,
        ..
    } = &mut task
    {
        *target_fact = Some(FactKey(1));
        *exec_cond_len = 1;
    }
    let d = CompiledDomain::bind_owned(DomainSpec {
        facts: &[FACTS[0], fact(target(7))],
        tasks: &[task, TaskDef::PausePlan],
        methods: &[],
        subtasks: &[],
        conditions: &[FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Bool(true),
        }],
        effects: &[],
    })
    .unwrap();
    let mut p = search(
        &d,
        PlannerLimits {
            max_facts: 2,
            ..LIMITS
        },
    );
    finish_search(&mut p, 1);
    let before = p.canonical_digest();
    assert_eq!(
        p.begin_plan(TaskId(1), Tick(2), TickDelta(5), ReplanMode::StrictlyBetter),
        Err(HtnError::InvalidDomain)
    );
    let token = p.prepare_commit(Tick(2), StepCommitOutcome::None).unwrap();
    let off = update(0, FactValue::Bool(false));
    let on = update(0, FactValue::Bool(true));
    for invalid in [update(1, off.value), update(2, target(8))] {
        assert_eq!(p.set_facts(&[off, invalid]), Err(HtnError::InvalidFact));
    }
    assert_eq!(p.set_fact(on.key, on.value), Ok(false));
    assert_eq!(
        p.set_facts(&[off, on]).unwrap(),
        FactChangeReport::default()
    );
    assert_eq!(p.canonical_digest(), before);
    p.publish_commit(token);
    p.begin_plan(TaskId(0), Tick(3), TickDelta(8), ReplanMode::Replace)
        .unwrap();
    assert!(!p.facts_dirty_since_plan());
    let changes = [off, update(1, target(8)), update(1, target(9))];
    assert_eq!(
        p.set_facts(&changes).unwrap(),
        FactChangeReport {
            changed: 2,
            executing_conditions_failed: true,
            active_target_changed: true,
            search_inputs_changed: true
        }
    );
    assert_eq!(
        p.set_facts(&changes).unwrap(),
        FactChangeReport {
            executing_conditions_failed: true,
            ..Default::default()
        }
    );
    roundtrip(&mut p);
    assert!(p.facts_dirty_since_plan());
    assert_eq!(p.fact(FactKey(1)), Some(target(9)));
    p.step_plan(Tick(3), 1);
    assert_eq!(p.staged_plan().unwrap()[0].target, TargetKey::Entity(7));
    p.begin_plan(TaskId(0), Tick(4), TickDelta(8), ReplanMode::Replace)
        .unwrap();
    assert!(!p.facts_dirty_since_plan());
    p.step_plan(Tick(4), 1);
    assert_eq!(p.staged_plan().unwrap()[0].target, TargetKey::Entity(9));
}

#[test]
fn dirty_bit_alone_changes_digest_and_noop_preserves_restore() {
    let d = domain(&[TaskId(1)]);
    let mut p = published(&d);
    let mut slot = p.alloc_snapshot();
    assert_eq!(slot.canonical_digest(), None);
    p.capture(&mut slot).unwrap();
    let before = p.canonical_digest();
    let prepared = p.prepare_restore(&slot).unwrap();
    assert_eq!(p.set_fact(FactKey(0), FactValue::Bool(true)), Ok(false));
    p.publish_restore(prepared);
    assert_eq!(before, p.canonical_digest());
    for value in [false, true] {
        assert_eq!(p.set_fact(FactKey(0), FactValue::Bool(value)), Ok(true));
    }
    assert_ne!(p.canonical_digest(), before);
    p.restore(&slot).unwrap();
    assert!(!p.facts_dirty_since_plan());
}

#[test]
#[should_panic(expected = "stale PreparedHtnRestore token")]
fn restore_rejects_intervening_projection() {
    let d = domain(&[TaskId(1)]);
    let mut p = published(&d);
    let mut slot = p.alloc_snapshot();
    p.capture(&mut slot).unwrap();
    let prepared = p.prepare_restore(&slot).unwrap();
    p.set_facts(&[update(0, FactValue::Bool(false))]).unwrap();
    p.publish_restore(prepared);
}

#[test]
#[should_panic(expected = "stale PreparedHtnRestore token")]
fn restore_rejects_intervening_unfinished_slice() {
    let d = domain(&[TaskId(1)]);
    let mut p = search(&d, LIMITS);
    let mut slot = p.alloc_snapshot();
    p.capture(&mut slot).unwrap();
    let prepared = p.prepare_restore(&slot).unwrap();
    assert_eq!(p.step_plan(Tick(0), 1).0, PlanOutcome::BudgetExhausted);
    p.publish_restore(prepared);
}

#[derive(Default)]
struct Trace(Vec<HtnTraceEvent>);
impl HtnTraceSink for Trace {
    fn is_enabled(&self) -> bool {
        true
    }
    fn record(&mut self, event: HtnTraceEvent) {
        self.0.push(event);
    }
}

#[test]
fn traced_slices_have_identical_wire_bytes_and_exact_failure_events() {
    use HtnTraceEvent::*;
    let tick = Tick(1);
    for (d, limits) in [
        (rollback_domain(), ROLLBACK_LIMITS),
        (
            trial_domain(),
            PlannerLimits {
                max_expansions: 130,
                ..LIMITS
            },
        ),
    ] {
        let mut traced = search(&d, limits);
        let mut silent = search(&d, limits);
        let mut trace = Trace::default();
        let mut slot = traced.alloc_snapshot();
        while silent.is_search_active() {
            let result = silent.step_plan(tick, 1);
            assert_eq!(
                traced.step_plan_traced(tick, 1, &mut trace as &mut dyn HtnTraceSink),
                result
            );
            assert_eq!(
                trace.0.last(),
                Some(&Finished {
                    tick,
                    outcome: result.0
                })
            );
            assert_eq!(silent.canonical_digest(), traced.canonical_digest());
            silent.capture(&mut slot).unwrap();
            let bytes = encode_htn_checkpoint_owned(&slot).unwrap();
            traced.capture(&mut slot).unwrap();
            assert_eq!(bytes, encode_htn_checkpoint_owned(&slot).unwrap());
        }
        if limits == ROLLBACK_LIMITS {
            assert!(trace.0.contains(&Backtracked { tick, depth: 2 }));
        } else {
            assert_eq!(
                trace.0[..3],
                [
                    TaskDecomposed {
                        tick,
                        task: TaskId(0),
                        depth: 0
                    },
                    PreconditionFailed {
                        tick,
                        method: 0,
                        cond_index: 0,
                        actual: FactValue::Bool(true)
                    },
                    Finished {
                        tick,
                        outcome: PlanOutcome::BudgetExhausted
                    }
                ]
            );
            assert!(trace.0.contains(&MethodSelected {
                tick,
                task: TaskId(0),
                method: 128
            }));
        }
    }
}

#[test]
fn trace_distinguishes_storage_depth_and_mtr_pruning() {
    use HtnTraceEvent::*;
    let tick = Tick(1);
    let d = domain(&[TaskId(1), TaskId(1)]);
    let nested = domain(&[TaskId(0)]);
    for (domain, limits, resource) in [
        (
            &d,
            PlannerLimits {
                max_plan_steps: 1,
                ..LIMITS
            },
            HtnCapacityKind::PlanSteps,
        ),
        (
            &d,
            PlannerLimits {
                max_undo_entries: 1,
                ..LIMITS
            },
            HtnCapacityKind::UndoEntries,
        ),
        (
            &nested,
            PlannerLimits {
                max_frames: 1,
                ..LIMITS
            },
            HtnCapacityKind::Frames,
        ),
    ] {
        let mut trace = Trace::default();
        let mut p = search(domain, limits);
        assert_eq!(
            p.step_plan_traced(tick, 16, &mut trace).0,
            PlanOutcome::CapacityExceeded
        );
        assert!(trace.0.ends_with(&[
            CapacityHit { tick, resource },
            Finished {
                tick,
                outcome: PlanOutcome::CapacityExceeded
            }
        ]));
    }
    let mut trace = Trace::default();
    let mut p = search(&nested, LIMITS);
    assert_eq!(
        p.step_plan_traced(tick, 16, &mut trace).0,
        PlanOutcome::NoPlan
    );
    assert!(trace.0.contains(&DepthLimitHit {
        tick,
        task: TaskId(0)
    }));
    let mut p = published(&d);
    p.begin_plan(TaskId(0), tick, TickDelta(3), ReplanMode::StrictlyBetter)
        .unwrap();
    trace.0.clear();
    assert_eq!(
        p.step_plan_traced(tick, 1, &mut trace).0,
        PlanOutcome::NoPlan
    );
    assert_eq!(
        trace.0[1],
        MtrPruned {
            tick,
            task: TaskId(0),
            method: 0
        }
    );
}

#[test]
fn retrying_a_descendant_after_a_sibling_failure_restores_ancestor_monitors() {
    use crate::planner::{NO_MONITOR, SearchPhase};
    use FactValue::Bool;

    let [a, b, x, p0, p1, q, pause] = [1, 2, 3, 4, 5, 6, 7].map(TaskId);
    let (enabled, ready) = (FactKey(0), FactKey(1));
    let compound = |method_start, method_len| TaskDef::Compound {
        method_start,
        method_len,
    };
    // B overwrites A's depth before Q fails. On resume, A is inherited from
    // the pause continuation and has no frame in the new search.
    for paused in [false, true] {
        let d = roundtrip_domain(DomainSpec {
            facts: &[fact(Bool(true)), fact(Bool(false))],
            tasks: &[
                compound(0, 1), // Root -> A, B
                compound(1, 1), // A -> [PausePlan,] X
                compound(2, 1), // B -> Q
                compound(3, 2), // X -> P0 or P1
                primitive(p0.0, 0, 0, 0),
                primitive(p1.0, 0, 0, 1),
                primitive(q.0, 1, 0, 0),
                TaskDef::PausePlan,
            ],
            methods: &[
                method(2),
                MethodDef {
                    exec_cond_start: 1,
                    exec_cond_len: 1,
                    subtask_start: if paused { 2 } else { 3 },
                    ..method(if paused { 2 } else { 1 })
                },
                MethodDef {
                    subtask_start: 4,
                    ..method(1)
                },
                MethodDef {
                    subtask_start: 5,
                    ..method(1)
                },
                MethodDef {
                    method_index: 1,
                    subtask_start: 6,
                    ..method(1)
                },
            ],
            subtasks: &[a, b, pause, x, q, p0, p1],
            conditions: &[
                FactCondition::Eq {
                    key: ready,
                    value: Bool(true),
                },
                FactCondition::Eq {
                    key: enabled,
                    value: Bool(true),
                },
            ],
            effects: &[effect(ready.0, FactEffectOp::Set(Bool(true)))],
        });
        let limits = PlannerLimits {
            max_facts: 2,
            ..LIMITS
        };
        let run = |budget, restore| {
            let mut p = search(&d, limits);
            let mut slot = p.alloc_snapshot();
            let tick = if paused {
                while p.step_plan(Tick(0), budget).0 == PlanOutcome::BudgetExhausted {}
                assert_eq!(p.last_outcome(), Some(PlanOutcome::Pending));
                p.commit(Tick(1), StepCommitOutcome::None).unwrap();
                p.begin_resume_pause(Tick(2), TickDelta(10)).unwrap();
                Tick(2)
            } else {
                Tick(0)
            };
            let mut restored = false;
            while p.step_plan(tick, budget).0 == PlanOutcome::BudgetExhausted {
                if restore && !restored {
                    p.capture(&mut slot).unwrap();
                    if slot.search_phase == SearchPhase::TryMethod {
                        let frame = slot.frames[slot.frame_len - 1];
                        assert_eq!((frame.compound_task, frame.next_method_offset), (x, 1));
                        p = HtnPlanner::new_owned(&d, limits, KEY.agent).unwrap();
                        p.restore(&slot).unwrap();
                        restored = true;
                    }
                }
            }
            assert_eq!(restored, restore);
            assert_eq!(p.last_outcome(), Some(PlanOutcome::Ready));
            p.commit(Tick(tick.0 + 1), StepCommitOutcome::None).unwrap();
            assert!(p.active_plan().iter().map(|s| s.task).eq([p1, q]));
            p.capture(&mut slot).unwrap();
            assert_eq!(slot.active_monitors.path(0), &[NO_MONITOR, 1]);
            assert!(slot.active_monitors.path(1).is_empty());
            let result = (
                p.canonical_digest(),
                encode_htn_checkpoint_owned(&slot).unwrap(),
            );
            assert!(p.executing_conditions_hold());
            p.set_fact(enabled, Bool(false)).unwrap();
            assert!(!p.is_step_valid(0));
            assert!(p.is_step_valid(1));
            p.commit(Tick(tick.0 + 2), StepCommitOutcome::None).unwrap();
            assert_eq!(p.last_outcome(), Some(PlanOutcome::Invalidated));
            result
        };
        let full = run(u32::MAX, false);
        assert_eq!(run(1, false), full);
        assert_eq!(run(1, true), full);
    }
}

#[test]
fn resumed_backtrack_replaces_abandoned_monitors_and_keeps_root_mtr() {
    // The first branch produces a primitive and then fails. Its monitor must
    // disappear when the alternative reuses the same plan row.
    let d = roundtrip_domain(DomainSpec {
        facts: FACTS,
        tasks: &[
            TaskDef::Compound {
                method_start: 0,
                method_len: 1,
            },
            TaskDef::PausePlan,
            TaskDef::Compound {
                method_start: 1,
                method_len: 2,
            },
            primitive(3, 0, 0, 0),
            primitive(4, 1, 0, 0),
        ],
        methods: &[
            method(2),
            MethodDef {
                subtask_start: 2,
                exec_cond_len: 1,
                ..method(2)
            },
            MethodDef {
                method_index: 1,
                subtask_start: 2,
                exec_cond_start: 1,
                exec_cond_len: 1,
                ..method(1)
            },
        ],
        subtasks: &[TaskId(1), TaskId(2), TaskId(3), TaskId(4)],
        conditions: &[
            FactCondition::Eq {
                key: FactKey(0),
                value: FactValue::Bool(false),
            },
            FactCondition::Eq {
                key: FactKey(0),
                value: FactValue::Bool(true),
            },
        ],
        effects: &[],
    });
    let mut p = published(&d);
    p.begin_resume_pause(Tick(2), TickDelta(8)).unwrap();
    while p.is_search_active() {
        p.step_plan(Tick(2), 1);
        roundtrip(&mut p);
    }
    assert_eq!(p.staged_mtr(), Some([1].as_slice()));
    p.commit(Tick(3), StepCommitOutcome::None).unwrap();
    assert_eq!(p.active_mtr(), &[0]);
    assert_eq!(p.active_plan().len(), 1);
    assert!(p.executing_conditions_hold());
    let mut slot = p.alloc_snapshot();
    p.capture(&mut slot).unwrap();
    assert_eq!(slot.active_monitors.path(0), &[u32::MAX, 2]);
    slot.active_monitors.row_mut(0)[1] = 1;
    assert!(slot.validate_digest().is_err());
    slot.active_monitors.row_mut(0)[1] = 99;
    assert!(slot.validate_structure().is_err());
    p.set_fact(FactKey(0), FactValue::Bool(false)).unwrap();
    assert!(!p.executing_conditions_hold());
}

#[test]
fn duplicate_projections_across_bitmap_boundaries_are_atomic() {
    for size in [64, 65, 1024, 1025, u16::MAX] {
        let facts = vec![FACTS[0]; usize::from(size)];
        let domain = CompiledDomain::bind(DomainSpec {
            facts: &facts,
            tasks: &[TaskDef::PausePlan],
            methods: &[],
            subtasks: &[],
            conditions: &[],
            effects: &[],
        })
        .unwrap();
        let mut p = search(
            &domain,
            PlannerLimits {
                max_facts: u32::from(size),
                ..LIMITS
            },
        );
        let last = update(size - 1, FactValue::Bool(false));
        let first = update(0, FactValue::Bool(false));
        let report = p
            .set_facts(&[first, last, update(0, FactValue::Bool(true)), last])
            .unwrap();
        assert_eq!(report.changed, 1);
        assert_eq!(p.fact(first.key), Some(FactValue::Bool(true)));
        assert_eq!(p.fact(last.key), Some(last.value));
    }
}

#[test]
fn trace_reports_absolute_method_and_relative_condition_from_shadow_facts() {
    let d = CompiledDomain::bind_owned(DomainSpec {
        facts: &[fact(FactValue::Integer(1)), fact(FactValue::Integer(2))],
        tasks: &[
            TaskDef::Compound {
                method_start: 0,
                method_len: 1,
            },
            primitive(1, 0, 0, 1),
            TaskDef::Compound {
                method_start: 1,
                method_len: 1,
            },
        ],
        methods: &[
            method(2),
            MethodDef {
                precond_start: 1,
                precond_len: 2,
                ..method(0)
            },
        ],
        subtasks: &[TaskId(1), TaskId(2)],
        conditions: &[
            FactCondition::IntLte {
                key: FactKey(0),
                max: 0,
            },
            FactCondition::IntGte {
                key: FactKey(1),
                min: 1,
            },
            FactCondition::CompareFacts {
                lhs: FactKey(0),
                rhs: FactKey(1),
                op: FactCompareOp::Lt,
            },
        ],
        effects: &[effect(0, FactEffectOp::AddInt(3))],
    })
    .unwrap();
    let mut p = search(
        &d,
        PlannerLimits {
            max_facts: 2,
            ..LIMITS
        },
    );
    let mut trace = Trace::default();
    assert_eq!(
        p.step_plan_traced(Tick(2), 16, &mut trace).0,
        PlanOutcome::NoPlan
    );
    assert_eq!(
        trace.0[4],
        HtnTraceEvent::PreconditionFailed {
            tick: Tick(2),
            method: 1,
            cond_index: 1,
            actual: FactValue::Integer(4)
        }
    );
    assert_eq!(p.fact(FactKey(0)), Some(FactValue::Integer(1)));
}
