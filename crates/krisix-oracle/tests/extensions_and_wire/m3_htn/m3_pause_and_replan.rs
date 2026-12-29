#![forbid(unsafe_code)]

use super::*;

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
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 0,
            subtask_len: 3,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 0,
            precond_len: 1,
            subtask_start: 3,
            subtask_len: 1,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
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
        .begin_plan(TaskId(0), Tick(0), TickDelta(20), ReplanMode::Replace)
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

// ===== M3 ADVERSARIAL AUDIT REGRESSION LOCKS (P0-1..P2-9) =====

#[test]
fn audit_lock_mid_search_active_completion_clears_strict_mtr_guard() {
    let _guard = DeterministicFpGuard::enter();
    let (domain, _) = build_tactical_pair();
    let mut planner = HtnPlanner::new_owned(&domain, default_limits(16), AgentId(1)).unwrap();

    // Publish an initial plan with MTR [1, 1, 0] (SingleFire, 1 step).
    planner.set_fact(FactKey(1), FactValue::Integer(1)).unwrap();
    planner
        .begin_plan(TaskId(0), Tick(0), TickDelta(20), ReplanMode::Replace)
        .unwrap();
    let (_, t1) = finish_and_publish(&mut planner, Tick(0), 50);
    assert_eq!(planner.active_mtr(), &[1, 1, 0]);
    assert_eq!(planner.active_plan().len(), 1);

    // Start strict-MTR replan and pause after 1 expansion.
    planner.set_fact(FactKey(1), FactValue::Integer(3)).unwrap();
    planner
        .begin_plan(TaskId(0), t1, TickDelta(20), ReplanMode::StrictlyBetter)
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
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 0,
            precond_len: 1,
            subtask_start: 0,
            subtask_len: 1,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 1,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 1,
            subtask_len: 1,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 2,
            subtask_len: 3,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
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
    p.begin_plan(TaskId(0), Tick(0), TickDelta(20), ReplanMode::Replace)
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
    p.begin_plan(TaskId(0), t3, TickDelta(10), ReplanMode::StrictlyBetter)
        .unwrap();
    let (o_thrash, t4) = finish_and_publish(&mut p, t3, 20);
    assert_eq!(o_thrash, PlanOutcome::NoPlan);
    assert_eq!(p.active_plan()[0].action, ActionId(20));

    // Emergency flips true -> Root.m0 ([0] < [1, 0]) cleanly interrupts Retreat!
    p.set_fact(FactKey(0), FactValue::Bool(true)).unwrap();
    p.begin_plan(TaskId(0), t4, TickDelta(10), ReplanMode::StrictlyBetter)
        .unwrap();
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
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 0,
            precond_len: 2,
            subtask_start: 0,
            subtask_len: 2,
        },
        // m1: when step_count == 1 -> [Step1(2)]
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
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
    p.begin_plan(TaskId(0), Tick(0), TickDelta(10), ReplanMode::Replace)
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
        .begin_plan(
            TaskId(0),
            Tick(t1.0 + 2),
            TickDelta(10),
            ReplanMode::Replace,
        )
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
        pl.begin_plan(TaskId(0), Tick(0), TickDelta(20), ReplanMode::Replace)
            .unwrap();
        let (_, t_inc) = finish_and_publish(&mut pl, Tick(0), 50);
        assert_eq!(pl.active_mtr(), &[1, 1, 0]);
        for (k, &v) in init.iter().enumerate() {
            pl.set_fact(FactKey(k as u16), v).unwrap();
        }
        pl.begin_plan(TaskId(0), t_inc, TickDelta(20), ReplanMode::StrictlyBetter)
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
