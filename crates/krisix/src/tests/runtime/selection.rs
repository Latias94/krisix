use super::*;
use crate::iaus::{TopKBuffer, select_softmax_q24, softmax_draw_u32};

fn utility(x: f32) -> UtilityValue {
    UtilityValue::try_new(x).unwrap()
}

#[test]
fn reducer_replaces_a_duplicate_only_when_it_improves() {
    let mut scratch = [ScoredCandidate::default(); 3];
    let mut top = TopKBuffer::new(&mut scratch);
    for (id, u) in [
        (1, 3.),
        (2, 1.),
        (2, 0.5),
        (3, 2.),
        (2, 4.),
        (4, 1.5),
        (3, 5.),
    ] {
        top.insert(ScoredCandidate {
            target: TargetKey::Entity(id),
            utility: utility(u),
            ..Default::default()
        });
    }
    assert_eq!(top.threshold(), Some(utility(3.)));
    assert_eq!(scratch.map(|c| c.target), [3, 2, 1].map(TargetKey::Entity));
    assert!(select_softmax_q24(&[], UtilityValue::ONE, NormalizedScore::ONE, 0).is_none());
    for k in [0, 17, u8::MAX] {
        assert_eq!(
            SelectionPolicy::TopKFallback { k }.validate(),
            Err(KrisixError::InvalidInput)
        );
        assert_eq!(
            SelectionPolicy::TopKSoftmax {
                k,
                temperature: utility(1.),
                min_score_ratio: NormalizedScore::ONE,
                seed: 0,
                resample_incumbent: false
            }
            .validate(),
            Err(KrisixError::InvalidInput)
        );
    }
}

#[test]
fn overlay_binding_rejects_missing_wrong_and_hot_reloaded_scales() {
    let _guard = DeterministicFpGuard::enter();
    let make = |weight| {
        let actions = [ActionDef {
            targeted: true,
            weight,
            ..action(0, 0, 1, 0, None)
        }];
        upgrade::owned(
            &CompiledBrain::bind(BrainSpec {
                actions: &actions,
                scope_actions: &IDS[..1],
                ..spec(&ROOT, &[])
            })
            .unwrap(),
        )
    };
    let brain = make(UtilityValue::ONE);
    assert_eq!(
        ActionWeightOverlay::new(&brain, &[]).unwrap_err(),
        KrisixError::InvalidInput
    );
    let zero = ActionWeightOverlay::new(&brain, &[UtilityValue::ZERO]).unwrap();
    let one = ActionWeightOverlay::new(&brain, &[UtilityValue::ONE]).unwrap();
    let config = KernelConfig::for_brain(&brain, 1, 0);
    let mut k = Kernel::new_shared(brain.clone(), config).unwrap();
    k.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    let mut batch = k.alloc_batch_output(true);
    let options = TickOptions {
        overlay: Some(&zero),
        ..Default::default()
    };
    let plan = k
        .plan_tick_with_options(&EMPTY, Tick(0), 1, true, options)
        .unwrap();
    assert_ne!(plan.overlay_hash(), None);
    assert_eq!(
        k.run_batch(
            &plan,
            0..1,
            &EMPTY,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch
        ),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(
        k.run_batch_with_overlay(
            &plan,
            0..0,
            &EMPTY,
            SimdMode::Auto,
            ScoringMode::Pruned,
            Some(&one),
            &mut batch
        ),
        Err(KrisixError::InvalidInput)
    );
    struct Disabled;
    impl WorldView for Disabled {
        fn read_input(
            &self,
            _: AgentId,
            _: TargetKey,
            _: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            panic!("disabled input")
        }
        fn gather_candidates(&self, _: AgentId, _: ActionId) -> CandidateBatch<'_> {
            panic!("disabled enumeration")
        }
    }
    for mode in [ScoringMode::Exhaustive, ScoringMode::Pruned] {
        k.run_batch_with_overlay(
            &plan,
            0..1,
            &Disabled,
            SimdMode::Auto,
            mode,
            Some(&zero),
            &mut batch,
        )
        .unwrap();
        assert!(batch.proposals().is_empty());
    }
    k.explain_agent_scoring_with_options(
        AGENT,
        &Disabled,
        Tick(0),
        SelectionPolicy::ArgMax,
        Some(&zero),
    )
    .unwrap();
    k.commit_tick(&plan, &[batch], &mut NoopTrace, None)
        .unwrap();
    k.try_hot_reload_brain(make(utility(2.))).unwrap();
    assert_eq!(
        k.plan_tick_with_options(&EMPTY, Tick(1), 1, false, options),
        Err(KrisixError::InvalidBrain)
    );
    let mut out = [ScoredCandidate::default()];
    assert_eq!(
        k.score_agent_top_k_into(
            AGENT,
            ChannelId(0),
            &Disabled,
            Tick(1),
            SimdMode::Auto,
            ScoringMode::Pruned,
            Some(&zero),
            &mut out
        ),
        Err(KrisixError::InvalidBrain)
    );
}

#[test]
fn softmax_resamples_only_after_a_staged_exit_unless_requested() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [ActionDef {
        targeted: true,
        ..action(0, 0, 1, 0, None)
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let targets = [1, 2].map(|id| Candidate {
        target: TargetKey::Entity(id),
    });
    let world = World(&targets);
    let mut k = kernel(&brain, 0);
    tick(&mut k, 0, 1, &world);
    let channel = ChannelId(0);
    let seed = (0..100)
        .find(|&seed| softmax_draw_u32(seed, Tick(1), AGENT, channel, ScopeId(0)) >= (1 << 31))
        .unwrap();
    let mut batch = k.alloc_batch_output(false);
    for (resample, exit, expected) in [(false, false, 1), (true, false, 2), (false, true, 2)] {
        if exit {
            k.push_invalidation(AgentInvalidation {
                agent: AGENT,
                channel: Some(channel),
            })
            .unwrap();
        }
        let selection = SelectionPolicy::TopKSoftmax {
            k: 2,
            temperature: UtilityValue::ONE,
            min_score_ratio: NormalizedScore::ZERO,
            seed,
            resample_incumbent: resample,
        };
        let plan = k
            .plan_tick_with_options(
                &world,
                Tick(1),
                1,
                true,
                TickOptions {
                    selection,
                    ..Default::default()
                },
            )
            .unwrap();
        let mut out = [ScoredCandidate::default(); 2];
        assert_eq!(
            k.score_planned_agent_top_k_into(
                &plan,
                AGENT,
                channel,
                &world,
                SimdMode::Auto,
                ScoringMode::Pruned,
                None,
                &mut out
            ),
            Ok(2)
        );
        assert_eq!(out[0].is_incumbent, !exit);
        k.run_batch(
            &plan,
            0..1,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
        assert_eq!(batch.proposals().len(), 1);
        assert_eq!(batch.proposals()[0].target, TargetKey::Entity(expected));
        if !exit {
            let why = k
                .explain_agent_scoring_with_options(AGENT, &world, Tick(1), selection, None)
                .unwrap();
            assert_eq!(
                why.candidates[0].selection_probability.get(),
                if resample { 0.5 } else { 1.0 }
            );
        } else {
            k.commit_tick(&plan, core::slice::from_ref(&batch), &mut NoopTrace, None)
                .unwrap();
            assert_eq!(
                k.active_execution(AGENT, channel).unwrap().target,
                TargetKey::Entity(2)
            );
        }
    }
}

#[test]
fn fallback_respects_utility_within_channel_and_indivisible_masks_across_channels() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [
        ActionDef {
            weight: utility(2.),
            ..action(0, 0, 2, 3, None)
        },
        action(1, 0, 9, 4, None),
        action(2, 1, 5, 2, None),
        action(3, 2, 1, 1, None),
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 4),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 3,
        actions: &actions,
        scope_actions: &IDS,
        ..spec(&scopes, &[])
    })
    .unwrap();
    for (scale, expected) in [
        (UtilityValue::ZERO, [Some(0), None, None]),
        (UtilityValue::ONE, [Some(1), Some(2), Some(3)]),
    ] {
        let mut k = kernel(&brain, 0);
        let scales = [
            UtilityValue::ONE,
            UtilityValue::ONE,
            scale,
            UtilityValue::ONE,
        ];
        let weights = ActionWeightOverlay::new(&brain, &scales).unwrap();
        let overlay = Some(&weights);
        let plan = k
            .plan_tick_with_options(
                &EMPTY,
                Tick(0),
                1,
                false,
                TickOptions {
                    selection: SelectionPolicy::TopKFallback { k: 2 },
                    overlay,
                    ..Default::default()
                },
            )
            .unwrap();
        let why = k
            .explain_agent_scoring_with_options(AGENT, &EMPTY, Tick(0), plan.selection(), overlay)
            .unwrap();
        assert_eq!(why.candidates[0].rank, Some(0));
        assert_eq!(why.candidates[1].rank, Some(1));
        assert!(
            why.candidates
                .iter()
                .all(|c| c.selection_probability == NormalizedScore::ZERO)
        );
        let mut batch = k.alloc_batch_output_with_top_k(2, false).unwrap();
        k.run_batch_with_overlay(
            &plan,
            0..1,
            &EMPTY,
            SimdMode::Auto,
            ScoringMode::Pruned,
            overlay,
            &mut batch,
        )
        .unwrap();
        k.commit_tick(&plan, &[batch], &mut NoopTrace, None)
            .unwrap();
        assert_eq!(
            [0, 1, 2].map(|c| k.active_execution(AGENT, ChannelId(c)).map(|e| e.action.0)),
            expected
        );
    }
}

#[test]
fn incumbent_ceiling_uses_scaled_base_before_hysteresis_and_honors_cooldown() {
    let _guard = DeterministicFpGuard::enter();
    let axes = [crate::brain::ConsiderationDef {
        source: InputSource::TargetPaired(InputKey(0)),
        domain_min: NormalizedScore::ZERO,
        domain_max: NormalizedScore::ONE,
        curve: ResponseCurve::identity(),
    }; 2];
    let actions = [
        action(0, 0, 1, 0, None),
        ActionDef {
            targeted: true,
            weight: utility(2.),
            hysteresis_multiplier: utility(2.),
            hysteresis_additive: utility(0.25),
            min_commit_ticks: TickDelta(2),
            cooldown_ticks: TickDelta(3),
            aggregation: Aggregation::CompensatedProduct,
            considerations: IndexRange::new(0, 2),
            ..action(1, 0, 1, 0, None)
        },
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 2),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..2],
        considerations: &axes,
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    let targets = [1, 2, 3, 4, 5].map(|i| Candidate {
        target: TargetKey::Entity(i),
    });
    let world = World(&targets);
    tick(&mut k, 0, 1, &world);
    let scales = [UtilityValue::ONE, utility(0.25)];
    let overlay = ActionWeightOverlay::new(&brain, &scales).unwrap();
    let mut out = [ScoredCandidate::default(); 2];
    for mode in [ScoringMode::Pruned, ScoringMode::Exhaustive] {
        for (time, size, count) in [(1, 2, 1), (2, 1, 1), (2, 2, 2)] {
            assert_eq!(
                k.score_agent_top_k_into(
                    AGENT,
                    ChannelId(0),
                    &world,
                    Tick(time),
                    SimdMode::Auto,
                    mode,
                    Some(&overlay),
                    &mut out[..size]
                ),
                Ok(count)
            );
            assert!(out[0].is_incumbent);
            assert_eq!(out[0].utility, utility(1.25));
        }
    }
    k.push_invalidation(AgentInvalidation {
        agent: AGENT,
        channel: None,
    })
    .unwrap();
    let plan = k
        .plan_tick_with_options(
            &world,
            Tick(2),
            0,
            false,
            TickOptions {
                overlay: Some(&overlay),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        k.score_planned_agent_top_k_into(
            &plan,
            AGENT,
            ChannelId(0),
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            Some(&overlay),
            &mut out
        ),
        Ok(1)
    );
    assert_eq!(out[0].action, ActionId(0));
}

#[test]
fn unrelated_runner_up_keeps_high_priority_claim_when_a_lease_is_freed() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [POOL, PoolId(1)].map(|id| QuotaPoolDef {
        id,
        capacity: 1,
        keying: QuotaKeying::Global,
    });
    let actions = [
        action(0, 0, 10, 1, Some(POOL)),
        action(1, 0, 9, 1, Some(PoolId(1))),
        action(2, 0, 8, 1, None),
        action(3, 1, 7, 2, None),
        action(4, 1, 6, 4, None),
        action(5, 0, 1, 1, Some(POOL)),
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 6),
        ..ROOT[0]
    }];
    let ids = actions.map(|a| a.id);
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 2,
        quota_pools: &pools,
        actions: &actions,
        scope_actions: &ids,
        ..spec(&scopes, &[])
    })
    .unwrap();
    for runner_up in [false, true] {
        let mut k = kernel(&brain, 2);
        for i in 2..=4 {
            k.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
        }
        let claim = |agent, i: usize| ActionProposal {
            agent: AgentId(agent),
            ..proposal(actions[i])
        };
        k.push_external_proposal(claim(1, 0)).unwrap();
        k.push_external_proposal(claim(2, 1)).unwrap();
        tick(&mut k, 0, 0, &EMPTY);
        for (agent, i) in [(1, 1), (1, 2), (3, 0), (3, 3), (4, 5)] {
            k.push_external_proposal(claim(agent, i)).unwrap();
        }
        if runner_up {
            k.push_external_proposal(claim(3, 4)).unwrap();
        }
        let plan = k
            .plan_tick_with_options(
                &EMPTY,
                Tick(1),
                0,
                false,
                TickOptions {
                    selection: SelectionPolicy::TopKFallback { k: 2 },
                    ..Default::default()
                },
            )
            .unwrap();
        let report = k.commit_tick(&plan, &[], &mut NoopTrace, None).unwrap();
        assert_eq!(report.quotas_denied, 4);
        assert_eq!(
            k.active_execution(AGENT, ChannelId(0)).unwrap().action,
            ActionId(2)
        );
        assert_eq!(
            k.active_execution(AgentId(3), ChannelId(0)).unwrap().action,
            ActionId(0)
        );
        assert_eq!(
            k.active_execution(AgentId(3), ChannelId(1)).unwrap().action,
            ActionId(3)
        );
        assert!(k.active_execution(AgentId(4), ChannelId(0)).is_none());
    }
}

#[test]
fn external_priority_competes_with_iaus_heads_and_denials_keep_attempt_order() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keying: QuotaKeying::Global,
    }];
    let actions = [
        ActionDef {
            weight: utility(3.),
            ..action(0, 0, 4, 0, Some(POOL))
        },
        ActionDef {
            weight: utility(2.),
            ..action(1, 0, 9, 0, Some(POOL))
        },
        ActionDef {
            targeted: true,
            ..action(2, 0, 6, 0, Some(POOL))
        },
        ActionDef {
            targeted: true,
            ..action(3, 0, 1, 0, Some(POOL))
        },
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 4),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        quota_pools: &pools,
        actions: &actions,
        scope_actions: &IDS,
        ..spec(&scopes, &[])
    })
    .unwrap();
    for selection in [
        SelectionPolicy::ArgMax,
        SelectionPolicy::TopKFallback { k: 1 },
        SelectionPolicy::TopKFallback { k: 2 },
    ] {
        for (budget, external, expected) in [(0, true, 2), (1, true, 2), (1, false, 0)] {
            for full in [false, true] {
                let mut k = kernel(&brain, 1);
                if full {
                    k.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
                    k.push_external_proposal(ActionProposal {
                        agent: AgentId(2),
                        ..proposal(actions[0])
                    })
                    .unwrap();
                    tick(&mut k, 0, 0, &EMPTY);
                }
                if external {
                    for (i, value) in [(3, 10.), (2, 0.5)] {
                        k.push_external_proposal(ActionProposal {
                            target: TargetKey::Entity(7),
                            utility: utility(value),
                            ..proposal(actions[i])
                        })
                        .unwrap();
                    }
                }
                let mut batch = k.alloc_batch_output_with_top_k(2, false).unwrap();
                let plan = k
                    .plan_tick_with_options(
                        &EMPTY,
                        Tick(1),
                        budget,
                        false,
                        TickOptions {
                            selection,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                k.run_batch(
                    &plan,
                    0..plan.work_count,
                    &EMPTY,
                    SimdMode::Auto,
                    ScoringMode::Pruned,
                    &mut batch,
                )
                .unwrap();
                assert_eq!(
                    batch.proposals().first().map(|p| p.agent),
                    (budget != 0).then_some(AGENT)
                );
                let prep = k.prepare_commit(&plan, &[batch]).unwrap();
                let verdict = k
                    .prepared_verdict(&prep, AGENT, ChannelId(0))
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    (verdict.action, verdict.is_accepted()),
                    (ActionId(expected), !full),
                    "{selection:?}, budget={budget}, external={external}"
                );
                k.publish_commit(prep, &mut NoopTrace, None);
                assert_eq!(
                    k.active_execution(AGENT, ChannelId(0)).map(|e| e.action),
                    (!full).then_some(ActionId(expected))
                );
            }
        }
    }
}

#[test]
fn retry_compares_the_promoted_iaus_head_against_other_channels() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keying: QuotaKeying::Global,
    }];
    let actions = [
        ActionDef {
            weight: utility(2.),
            ..action(0, 0, 1, 1, Some(POOL))
        },
        action(1, 0, 9, 2, None),
        action(2, 1, 5, 2, None),
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 3),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 2,
        actions: &actions,
        scope_actions: &IDS[..3],
        quota_pools: &pools,
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 1);
    k.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
    k.push_external_proposal(ActionProposal {
        agent: AgentId(2),
        ..proposal(actions[0])
    })
    .unwrap();
    tick(&mut k, 0, 0, &EMPTY);
    let mut batch = k.alloc_batch_output_with_top_k(2, false).unwrap();
    let plan = k
        .plan_tick_with_options(
            &EMPTY,
            Tick(1),
            1,
            false,
            TickOptions {
                selection: SelectionPolicy::TopKFallback { k: 2 },
                ..Default::default()
            },
        )
        .unwrap();
    k.run_batch(
        &plan,
        0..1,
        &EMPTY,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    let prep = k.prepare_commit(&plan, &[batch]).unwrap();
    let verdict = k
        .prepared_verdict(&prep, AGENT, ChannelId(0))
        .unwrap()
        .unwrap();
    assert!(verdict.is_accepted());
    assert_eq!(verdict.action, ActionId(1));
    assert!(
        !k.prepared_verdict(&prep, AGENT, ChannelId(1))
            .unwrap()
            .unwrap()
            .is_accepted()
    );
}
