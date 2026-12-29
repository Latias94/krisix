#![forbid(unsafe_code)]

use super::*;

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
                .begin_plan(TaskId(0), Tick(0), TickDelta(200), ReplanMode::Replace)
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
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 0,
            subtask_len: 2,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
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
        .begin_plan(TaskId(0), Tick(0), TickDelta(20), ReplanMode::Replace)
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
        .begin_plan(TaskId(0), Tick(0), TickDelta(20), ReplanMode::Replace)
        .unwrap();
    let (out, t1) = finish_and_publish(&mut planner, Tick(0), 50);
    assert_eq!(out, PlanOutcome::Ready);
    assert_eq!(planner.active_mtr(), &[1, 1, 0]);

    // Strict replan with unchanged facts -> equal MTR [1, 1, 0] is NOT strictly better -> NoPlan,
    // incumbent plan remains undisturbed!
    planner
        .begin_plan(TaskId(0), t1, TickDelta(20), ReplanMode::StrictlyBetter)
        .unwrap();
    let (replan_eq, t2) = finish_and_publish(&mut planner, t1, 50);
    assert_eq!(replan_eq, PlanOutcome::NoPlan);
    assert_eq!(planner.active_mtr(), &[1, 1, 0]);

    // Now ammo increases to 3 -> BurstFire MTR [1, 0] < [1, 1, 0] strictly beats incumbent!
    planner.set_fact(FactKey(1), FactValue::Integer(3)).unwrap();
    planner
        .begin_plan(TaskId(0), t2, TickDelta(20), ReplanMode::StrictlyBetter)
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
            exec_cond_start: 0,
            exec_cond_len: 0,
            method_index: 0,
            precond_start: 0,
            precond_len: 0,
            subtask_start: 0,
            subtask_len: 2,
        },
        MethodDef {
            exec_cond_start: 0,
            exec_cond_len: 0,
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
    p.begin_plan(TaskId(0), Tick(0), TickDelta(50), ReplanMode::Replace)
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
        .begin_plan(TaskId(0), Tick(0), TickDelta(50), ReplanMode::Replace)
        .unwrap();
    let (oc, _) = p_cap.step_plan(Tick(0), 100);
    assert_eq!(oc, PlanOutcome::CapacityExceeded);

    // Case C: Single-branch cycle bounded by `max_depth = 3` terminates cleanly with `NoPlan`!
    let one_m = [MethodDef {
        exec_cond_start: 0,
        exec_cond_len: 0,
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
        .begin_plan(TaskId(0), Tick(0), TickDelta(50), ReplanMode::Replace)
        .unwrap();
    let (o_cyc, _) = p_cyc.step_plan(Tick(0), 100);
    assert_eq!(o_cyc, PlanOutcome::NoPlan);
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
        p.begin_plan(TaskId(99), Tick(0), TickDelta(5), ReplanMode::Replace),
        Err(HtnError::InvalidDomain)
    );
    assert_eq!(
        p.begin_resume_pause(Tick(0), TickDelta(5)),
        Err(HtnError::InvalidDomain)
    );

    // `eval_conditions` OOB returns `false` safely without panicking (P2-8)!
    assert!(!domain.eval_conditions(u32::MAX, 1, p.committed_facts()));

    // Verify `propose_current_step` rejects zero `quota_lease_ticks` when `quota_pool.is_some()` (P2-8)!
    p.begin_plan(TaskId(0), Tick(0), TickDelta(20), ReplanMode::Replace)
        .unwrap();
    let _ = finish_and_publish(&mut p, Tick(0), 50);
    let step = p.current_step().unwrap();
    let mut bb = BrainBuilder::new(1, 1);
    let qp = bb.add_quota_pool("q", 1, krisix::brain::QuotaKeying::Global);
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
