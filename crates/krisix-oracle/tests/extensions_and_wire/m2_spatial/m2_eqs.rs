#![forbid(unsafe_code)]

use super::*;

#[test]
fn eqs_sliced_matches_exhaustive_reference_and_enforces_f_plus_one() {
    let _guard = DeterministicFpGuard::enter();
    let candidates: Vec<TargetKey> = (1..=37).map(|i| TargetKey::Slot(SlotId(i))).collect();
    let scorer = |_agent: AgentId, target: TargetKey| -> Option<UtilityValue> {
        let TargetKey::Slot(SlotId(id)) = target else {
            return None;
        };
        if id % 7 == 0 {
            return Some(UtilityValue::ZERO);
        }
        let bucket = (id % 5) as f32 * 0.25 + 0.1;
        UtilityValue::try_new(bucket).ok()
    };
    let expected = ref_eqs_top_k(&candidates, 5, |t| {
        scorer(AgentId(1), t).map(UtilityValue::to_bits)
    });
    assert_eq!(expected.len(), 5);

    for budget in [1u32, 2, 3, 7, 13, 100] {
        let mut pool = EqsPool::new_owned(4, 5).unwrap();
        let src = SliceSource {
            stamp: test_stamp(4),
            items: &candidates,
        };
        let qid = pool
            .submit(
                EqsRequest {
                    query_tag: 0,
                    generator: Default::default(),
                    agent: AgentId(1),
                    top_k: 5,
                    restart_policy: EqsRestartPolicy::FailOnChange,
                    timeout: TickDelta(60),
                },
                src.stamp,
                Tick(0),
            )
            .unwrap();
        let mut wakes = [ExtensionMandatoryItem {
            agent: AgentId(0),
            tag: 0,
        }; 4];
        let mut tick = Tick(0);
        let finish_tick = loop {
            let _ = pool
                .step_queries(
                    tick,
                    budget,
                    &src,
                    |ctx, t| scorer(ctx.agent, t),
                    &mut wakes,
                )
                .unwrap();
            if pool.query_state(qid).unwrap().status == EqsStatus::Ready {
                assert_eq!(pool.status_at(qid, tick), Some(EqsStatus::InProgress));
                assert!(pool.ready_results(qid, tick).is_none());
                break tick;
            }
            tick = Tick(tick.0 + 1);
            assert!(tick.0 < 60);
        };
        let visible_tick = Tick(finish_tick.0 + 1);
        assert_eq!(pool.status_at(qid, visible_tick), Some(EqsStatus::Ready));
        let got: Vec<(TargetKey, u32)> = pool
            .ready_results(qid, visible_tick)
            .unwrap()
            .iter()
            .map(|r| (r.target, r.score.to_bits()))
            .collect();
        assert_eq!(got, expected, "budget={budget}");
    }
}

#[test]
fn eqs_revision_churn_preserves_deadline_and_terminates_stale() {
    let _guard = DeterministicFpGuard::enter();
    let candidates: Vec<TargetKey> = (1..=20).map(|i| TargetKey::Slot(SlotId(i))).collect();
    let mut pool = EqsPool::new_owned(4, 4).unwrap();
    let q_restart = pool
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 3,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                timeout: TickDelta(10),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    let q_fail = pool
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(2),
                top_k: 3,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(10),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();

    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];

    for step in 1..=4u64 {
        if step == 1 || step == 3 {
            let id = if step == 1 { q_fail } else { q_restart };
            assert_eq!(pool.status_at(id, Tick(step)), Some(EqsStatus::InProgress));
            assert_eq!(
                pool.status_at_stamp(id, Tick(step), test_stamp(step)),
                Some(EqsStatus::Stale)
            );
        }
        let src = SliceSource {
            stamp: test_stamp(step),
            items: &candidates,
        };
        let _ = pool
            .step_queries(
                Tick(step),
                3,
                &src,
                |_, _| Some(UtilityValue::try_new(1.0).unwrap()),
                &mut wakes,
            )
            .unwrap();
        assert_eq!(pool.query_state(q_restart).unwrap().deadline, Tick(10));
        if step == 1 {
            assert_eq!(pool.status_at(q_fail, Tick(step)), Some(EqsStatus::Stale));
            assert_eq!(pool.query_state(q_restart).unwrap().restarts_used, 1);
            assert_eq!(
                pool.status_at(q_restart, Tick(step)),
                Some(EqsStatus::InProgress)
            );
        } else if step == 2 {
            assert_eq!(pool.query_state(q_restart).unwrap().restarts_used, 2);
            assert_eq!(
                pool.status_at(q_restart, Tick(step)),
                Some(EqsStatus::InProgress)
            );
        } else if step == 3 {
            assert_eq!(
                pool.status_at(q_restart, Tick(step)),
                Some(EqsStatus::Stale)
            );
        }
    }
}

#[test]
fn eqs_mandatory_deadline_wakes_at_zero_budget_and_fails_closed() {
    let _guard = DeterministicFpGuard::enter();
    let candidates = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let src = SliceSource {
        stamp: test_stamp(0),
        items: &candidates,
    };
    let mut pool = EqsPool::new_owned(4, 2).unwrap();
    let q1 = pool
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(7),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(3),
            },
            src.stamp,
            Tick(0),
        )
        .unwrap();
    let q2 = pool
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(9),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(3),
            },
            src.stamp,
            Tick(0),
        )
        .unwrap();

    let digest_before = pool.canonical_digest();
    let mut tiny = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 1];
    assert_eq!(
        pool.step_queries(Tick(3), 0, &src, |_, _| None, &mut tiny),
        Err(SpatialError::CapacityExceeded)
    );
    assert_eq!(pool.canonical_digest(), digest_before);
    assert_eq!(pool.status_at(q1, Tick(3)), Some(EqsStatus::Stale));

    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 2];
    let (scored, wake_count) = pool
        .step_queries(Tick(3), 0, &src, |_, _| None, &mut wakes)
        .unwrap();
    assert_eq!(scored, 0);
    assert_eq!(wake_count, 2);
    assert_eq!(wakes[0].agent, AgentId(7));
    assert_eq!(wakes[1].agent, AgentId(9));
    assert_eq!(pool.status_at(q1, Tick(3)), Some(EqsStatus::Stale));
    assert_eq!(pool.status_at(q2, Tick(3)), Some(EqsStatus::Stale));
}

#[test]
fn eqs_revalidation_and_cover_reservation_reject_stale_and_enforce_exclusivity() {
    let _guard = DeterministicFpGuard::enter();
    let mut builder = BrainBuilder::new(1, 1);
    let cover_pool =
        builder.add_quota_pool("cover_slots", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let take_cover = builder.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(1))
            .quota(cover_pool, TickDelta(5))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    builder.scope_action(root, take_cover);
    let built = builder.build().unwrap();
    let action_def = &built.brain.actions()[0];

    let mut eqs = EqsPool::new_owned(4, 3).unwrap();
    let candidates = [
        TargetKey::Slot(SlotId(10)),
        TargetKey::Slot(SlotId(11)),
        TargetKey::Slot(SlotId(12)),
    ];
    let src = SliceSource {
        stamp: test_stamp(1),
        items: &candidates,
    };
    let q_a = eqs
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 3,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            src.stamp,
            Tick(0),
        )
        .unwrap();
    let q_b = eqs
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(2),
                top_k: 3,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            src.stamp,
            Tick(0),
        )
        .unwrap();
    let q_stale = eqs
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(3),
                top_k: 3,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(1),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();

    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 4];
    let _ = eqs
        .step_queries(
            Tick(0),
            100,
            &src,
            |_a, t| match t {
                TargetKey::Slot(SlotId(10)) => Some(UtilityValue::try_new(0.95).unwrap()),
                TargetKey::Slot(SlotId(11)) => Some(UtilityValue::try_new(0.80).unwrap()),
                TargetKey::Slot(SlotId(12)) => Some(UtilityValue::try_new(0.60).unwrap()),
                _ => None,
            },
            &mut wakes,
        )
        .unwrap();

    // At Tick(0), Ready queries are STILL invisible -> no reservation proposals!
    assert!(
        propose_reservation_from_eqs(
            &eqs,
            q_a,
            Tick(0),
            src.stamp,
            AgentId(1),
            action_def,
            krisix::brain::QuotaKeying::ByTargetSlot,
            |_| false,
            |_| true,
        )
        .unwrap()
        .is_none()
    );

    // P0-7: Wrong agent ownership is rejected!
    assert_eq!(
        propose_reservation_from_eqs(
            &eqs,
            q_a,
            Tick(1),
            src.stamp,
            AgentId(2),
            action_def,
            krisix::brain::QuotaKeying::ByTargetSlot,
            |_| false,
            |_| true,
        ),
        Err(SpatialError::InvalidField)
    );

    // P0-7: Superseded SourceStamp or past-deadline Ready query NEVER grants a reservation!
    assert!(
        propose_reservation_from_eqs(
            &eqs,
            q_a,
            Tick(1),
            test_stamp(2),
            AgentId(1),
            action_def,
            krisix::brain::QuotaKeying::ByTargetSlot,
            |_| false,
            |_| true,
        )
        .unwrap()
        .is_none()
    );
    assert!(
        propose_reservation_from_eqs(
            &eqs,
            q_a,
            Tick(6), // deadline = Tick(5) -> expired!
            src.stamp,
            AgentId(1),
            action_def,
            krisix::brain::QuotaKeying::ByTargetSlot,
            |_| false,
            |_| true,
        )
        .unwrap()
        .is_none()
    );

    assert_eq!(eqs.status_at(q_stale, Tick(1)), Some(EqsStatus::Stale));
    assert!(
        propose_reservation_from_eqs(
            &eqs,
            q_stale,
            Tick(1),
            src.stamp,
            AgentId(3),
            action_def,
            krisix::brain::QuotaKeying::ByTargetSlot,
            |_| false,
            |_| true,
        )
        .unwrap()
        .is_none()
    );

    // Agent 1's #1 finalist Slot(10) is invalidated -> falls back to #2 Slot(11)!
    let prop_a = propose_reservation_from_eqs(
        &eqs,
        q_a,
        Tick(1),
        src.stamp,
        AgentId(1),
        action_def,
        krisix::brain::QuotaKeying::ByTargetSlot,
        |_| false,
        |t| t != TargetKey::Slot(SlotId(10)),
    )
    .unwrap()
    .unwrap();
    assert_eq!(prop_a.target, TargetKey::Slot(SlotId(11)));

    let prop_b = propose_reservation_from_eqs(
        &eqs,
        q_b,
        Tick(1),
        src.stamp,
        AgentId(2),
        action_def,
        krisix::brain::QuotaKeying::ByTargetSlot,
        |_| false,
        |t| t != TargetKey::Slot(SlotId(10)),
    )
    .unwrap()
    .unwrap();
    assert_eq!(prop_b.target, TargetKey::Slot(SlotId(11)));

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(4, 8)).unwrap();
    kernel.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    kernel.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
    kernel.push_external_proposal(prop_a).unwrap();
    kernel.push_external_proposal(prop_b).unwrap();

    let mut batch = BatchOutput::new_owned(16, 16, false);
    let mut trace = NoopTrace;
    let _ = kernel
        .tick_all(
            &EmptyWorld,
            Tick(1),
            0,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut trace,
            None,
        )
        .unwrap();

    let a1 = kernel.active_execution(AgentId(1), ChannelId(0));
    let a2 = kernel.active_execution(AgentId(2), ChannelId(0));
    assert!(a1.is_some() && a2.is_none());
    assert_eq!(a1.unwrap().target, TargetKey::Slot(SlotId(11)));
}

#[test]
fn audit_lock_eqs_policy_digest_dedup_and_fair_budget_prevent_hol_starvation() {
    let _guard = DeterministicFpGuard::enter();
    // P0-5 #5: Different `EqsRestartPolicy` produces distinct `canonical_digest`!
    let mut p1 = EqsPool::new_owned(2, 2).unwrap();
    let mut p2 = EqsPool::new_owned(2, 2).unwrap();
    let _ = p1
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    let _ = p2
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                timeout: TickDelta(5),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    assert_ne!(p1.canonical_digest(), p2.canonical_digest());

    // P1-4: Duplicate `TargetKey` in CandidateSource never occupies 2 Top-K slots!
    let dup_cands = [
        TargetKey::Slot(SlotId(5)),
        TargetKey::Slot(SlotId(5)),
        TargetKey::Slot(SlotId(6)),
    ];
    let src_dup = SliceSource {
        stamp: test_stamp(0),
        items: &dup_cands,
    };
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 2];
    let mut q_pool = EqsPool::new_owned(2, 2).unwrap();
    let q_id = q_pool
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    let mut seen = 0u32;
    let _ = q_pool
        .step_queries(
            Tick(0),
            10,
            &src_dup,
            |_, t| {
                seen += 1;
                match t {
                    TargetKey::Slot(SlotId(5)) => {
                        UtilityValue::try_new(if seen == 1 { 0.4 } else { 0.9 }).ok()
                    }
                    TargetKey::Slot(SlotId(6)) => UtilityValue::try_new(0.5).ok(),
                    _ => None,
                }
            },
            &mut wakes,
        )
        .unwrap();
    let res = q_pool.ready_results(q_id, Tick(1)).unwrap();
    assert_eq!(res.len(), 2);
    assert_eq!(res[0].target, TargetKey::Slot(SlotId(5)));
    assert_eq!(res[0].score.to_bits(), 0.9_f32.to_bits());
    assert_eq!(res[1].target, TargetKey::Slot(SlotId(6)));

    // P1-5: Fair budget sharing prevents lowest-ID query from starving higher-ID queries!
    let many_cands: Vec<TargetKey> = (1..=20).map(|i| TargetKey::Slot(SlotId(i))).collect();
    let src_many = SliceSource {
        stamp: test_stamp(0),
        items: &many_cands,
    };
    let mut fair_pool = EqsPool::new_owned(4, 2).unwrap();
    let qa = fair_pool
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(20),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    let qb = fair_pool
        .submit(
            EqsRequest {
                query_tag: 0,
                generator: Default::default(),
                agent: AgentId(2),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(20),
            },
            test_stamp(0),
            Tick(0),
        )
        .unwrap();
    let _ = fair_pool
        .step_queries(
            Tick(0),
            6,
            &src_many,
            |_, _| Some(UtilityValue::try_new(1.0).unwrap()),
            &mut wakes,
        )
        .unwrap();
    assert_eq!(fair_pool.query_state(qa).unwrap().cursor, 3);
    assert_eq!(fair_pool.query_state(qb).unwrap().cursor, 3);
}
