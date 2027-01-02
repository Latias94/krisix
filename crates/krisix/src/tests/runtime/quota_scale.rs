use super::*;
use alloc::vec::Vec;

// Give the forged snapshot a matching digest so a digest mismatch cannot mask a
// missing invariant check.
fn reject_forgery(k: &mut Kernel<'_, 'static>, forge: impl FnOnce(&mut KrisixSnapshot<'_>)) {
    let mut original = k.alloc_snapshot();
    let mut forged = k.alloc_snapshot();
    k.capture_with_digest(&mut original).unwrap();
    k.capture_with_digest(&mut forged).unwrap();
    forge(&mut forged);
    forged.canonical_digest = Some(forged.compute_canonical_digest());
    assert_eq!(
        k.prepare_restore(&forged).unwrap_err(),
        KrisixError::RestoreFailed
    );
    assert_eq!(k.canonical_digest(), original.canonical_digest().unwrap());
}

#[test]
fn restore_counts_shared_leases_and_spilled_keys_and_execution_ids() {
    let _guard = DeterministicFpGuard::enter();
    const N: usize = 1024;
    for keyed in [false, true] {
        let pools = [
            QuotaPoolDef {
                id: POOL,
                capacity: if keyed { 1 } else { N as u32 },
                keying: if keyed {
                    QuotaKeying::ByTargetSlot
                } else {
                    QuotaKeying::Global
                },
            },
            QuotaPoolDef {
                id: PoolId(1),
                capacity: 1,
                keying: QuotaKeying::Global,
            },
        ];
        let actions = [
            ActionDef {
                targeted: keyed,
                ..action(0, 0, 1, 0, Some(POOL))
            },
            action(1, 0, 1, 0, Some(PoolId(1))),
        ];
        let scopes = [ScopeDef {
            actions: IndexRange::new(0, 2),
            ..ROOT[0]
        }];
        let brain = CompiledBrain::bind(BrainSpec {
            actions: &actions,
            quota_pools: &pools,
            scope_actions: &IDS[..2],
            ..spec(&scopes, &[])
        })
        .unwrap();
        let mut k =
            Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, N + 1, N + 1)).unwrap();
        for i in 0..=N {
            let agent = AgentId(i as u64);
            k.spawn_agent(agent, PhaseSlot(0)).unwrap();
            k.push_external_proposal(ActionProposal {
                agent,
                target: if keyed && i < N {
                    TargetKey::Slot(SlotId((i as u32) << 16))
                } else {
                    TargetKey::None
                },
                ..proposal(actions[usize::from(i == N)])
            })
            .unwrap();
        }
        assert_eq!(tick(&mut k, 0, 0, &EMPTY).quotas_granted as usize, N + 1);
        assert_eq!(k.active_leases().filter(|l| l.key.pool == POOL).count(), N);
        reject_forgery(&mut k, |s| {
            // Move the spare pool's only lease onto an already full key.
            s.leases[N].key = s.leases[0].key;
            let first = s.channels[0].unwrap();
            let last = s.channels[N].as_mut().unwrap();
            last.action = first.action;
            last.target = first.target;
        });
        reject_forgery(&mut k, |s| {
            let duplicate = s.channels[0].unwrap().execution_id;
            s.channels[N].as_mut().unwrap().execution_id = duplicate;
            s.leases[N].owner.execution = duplicate;
        });
    }
}

#[test]
fn restore_checks_exact_commit_window_deadline_and_tick_overflow() {
    let _guard = DeterministicFpGuard::enter();
    for duration in [None, Some(TickDelta(7))] {
        let actions = [ActionDef {
            min_commit_ticks: TickDelta(2),
            max_duration_ticks: duration,
            ..action(0, 0, 1, 0, None)
        }];
        let brain = CompiledBrain::bind(BrainSpec {
            actions: &actions,
            scope_actions: &IDS[..1],
            ..spec(&ROOT, &[])
        })
        .unwrap();
        let mut k = kernel(&brain, 0);
        tick(&mut k, 10, 1, &EMPTY);
        reject_forgery(&mut k, |s| {
            s.channels[0].as_mut().unwrap().commit_until = Tick(13)
        });
        reject_forgery(&mut k, |s| {
            s.channels[0].as_mut().unwrap().deadline = Some(Tick(18))
        });
        reject_forgery(&mut k, |s| {
            let exec = s.channels[0].as_mut().unwrap();
            exec.started_tick = Tick(u64::MAX - if duration.is_some() { 2 } else { 1 });
            exec.commit_until = Tick(u64::MAX);
            exec.deadline = None;
        });
    }
}

#[test]
fn mass_expiry_compacts_survivors_and_orders_reverse_grants() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 300,
        keying: QuotaKeying::Global,
    }];
    let actions = [ActionDef {
        targeted: true,
        ..action(0, 0, 1, 0, Some(POOL))
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        quota_pools: &pools,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let config = KernelConfig::for_brain(&brain, 300, 300);
    let mut k = Kernel::new_owned(&brain, config).unwrap();
    let claim = |id| ActionProposal {
        agent: AgentId(id),
        target: TargetKey::Entity(id),
        utility: UtilityValue::try_new(id as f32).unwrap(),
        ..proposal(actions[0])
    };
    for id in 1..=300 {
        k.spawn_agent(AgentId(id), PhaseSlot(0)).unwrap();
        k.push_external_proposal(claim(id)).unwrap();
    }
    assert_eq!(tick(&mut k, 0, 0, &EMPTY).quotas_granted, 300);
    for id in (10..=300).step_by(10) {
        k.push_external_proposal(claim(id)).unwrap();
    }
    assert_eq!(tick(&mut k, 1, 0, &EMPTY).quotas_renewed, 30);
    let mut before = k.alloc_snapshot();
    k.capture_with_digest(&mut before).unwrap();
    let mut peer = Kernel::new_owned(&brain, config).unwrap();
    peer.restore(&before).unwrap();
    for id in 1..=150 {
        if id % 10 != 0 {
            k.push_external_proposal(claim(id)).unwrap();
        }
    }
    // Reverse the same candidate set on the peer.
    for id in (1..=150).rev().filter(|id| id % 10 != 0) {
        peer.push_external_proposal(claim(id)).unwrap();
    }
    let report = tick(&mut k, 5, 0, &EMPTY);
    assert_eq!(report, tick(&mut peer, 5, 0, &EMPTY));
    assert_eq!(
        (report.quotas_granted, report.event_count),
        (135, 270 + 135)
    );
    assert!(
        k.active_leases()
            .map(|l| l.lease_id)
            .eq((1..=300).step_by(10).chain(301..=435))
    );
    assert!(
        k.active_leases()
            .skip(30)
            .map(|l| l.owner.agent.0)
            .eq((1..=150).rev().filter(|id| id % 10 != 0))
    );
    assert_eq!(k.canonical_digest(), peer.canonical_digest());
    k.capture_with_digest(&mut before).unwrap();
    peer.restore(&before).unwrap();
    assert_eq!(k.canonical_digest(), peer.canonical_digest());
    assert_eq!(tick(&mut k, 6, 0, &EMPTY).event_count, 30);
    assert_eq!(k.live_leases(), 135);
}

#[test]
fn saturated_retries_match_naive_rounds_through_a_fallback_release() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [POOL, PoolId(1)].map(|id| QuotaPoolDef {
        id,
        capacity: 1,
        keying: QuotaKeying::Global,
    });
    let actions = [
        action(0, 0, 3, 0, Some(POOL)),
        action(1, 0, 3, 0, Some(PoolId(1))),
        action(2, 0, 1, 0, None),
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 3),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        quota_pools: &pools,
        scope_actions: &IDS[..3],
        ..spec(&scopes, &[])
    })
    .unwrap();
    for release_after in [1, 4, 7, 8] {
        let config = KernelConfig {
            max_external_proposals: 530,
            ..KernelConfig::for_brain(&brain, 66, 2)
        };
        let mut k = Kernel::new_owned(&brain, config).unwrap();
        for i in 1..=66 {
            k.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
        }
        for (id, a) in [(65, 0), (66, 1)] {
            k.push_external_proposal(ActionProposal {
                agent: AgentId(id),
                ..proposal(actions[a])
            })
            .unwrap();
        }
        tick(&mut k, 0, 0, &EMPTY);
        // Agent 65 holds pool 0 and loses to the owner of pool 1 until its fallback.
        for _ in 0..release_after {
            k.push_external_proposal(ActionProposal {
                agent: AgentId(65),
                ..proposal(actions[1])
            })
            .unwrap();
        }
        k.push_external_proposal(ActionProposal {
            agent: AgentId(65),
            ..proposal(actions[2])
        })
        .unwrap();
        for i in (1..=64).rev() {
            for rank in 1..=8 {
                k.push_external_proposal(ActionProposal {
                    agent: AgentId(i),
                    utility: UtilityValue::try_new(rank as f32).unwrap(),
                    ..proposal(actions[0])
                })
                .unwrap();
            }
        }

        let plan = k.plan_tick(&EMPTY, Tick(1), 0, true).unwrap();
        let reference = k.prepare_commit_naive(&plan, &[]).unwrap();
        let expected: Vec<_> = k.prepared_verdicts(&reference).unwrap().collect();
        let fast = k.prepare_commit(&plan, &[]).unwrap();
        assert!(k.prepared_verdicts(&fast).unwrap().eq(expected));
        assert_eq!(fast.stage3_digest, reference.stage3_digest);
        assert_eq!(fast.stage4_digest, reference.stage4_digest);
        assert_eq!(fast.quotas_denied, reference.quotas_denied);
        assert_eq!(fast.quotas_granted, reference.quotas_granted);
        assert_eq!(fast.quotas_renewed, reference.quotas_renewed);
        assert!(fast.prepare_gen - reference.prepare_gen <= 2);
        let report = k.publish_commit(fast, &mut NoopTrace, None);
        // Even at `release_after == 8`, agents 1..=64 keep their last Provisional request
        // because they have no blocked fallback left, so Agent 1 still wins the freed Pool 0.
        assert_eq!(report.quotas_granted, 1);
        let expected_denied = if release_after < 8 {
            512 + release_after - (8 - release_after)
        } else {
            512 + 8 + 63
        };
        assert_eq!(report.quotas_denied, expected_denied);
        assert_eq!(
            k.active_execution(AgentId(65), ChannelId(0))
                .unwrap()
                .action,
            ActionId(2)
        );
        assert_eq!(
            k.active_leases()
                .find(|l| l.key.pool == POOL)
                .map(|l| l.owner.agent),
            Some(AGENT)
        );
        assert_eq!(k.agent_waiting_age(AgentId(2), POOL), Some(1));
    }
}

#[test]
fn single_request_agent_beats_duplicate_lower_priority_after_cross_pool_release() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [
        QuotaPoolDef {
            id: PoolId(0),
            capacity: 1,
            keying: QuotaKeying::Global,
        },
        QuotaPoolDef {
            id: PoolId(1),
            capacity: 1,
            keying: QuotaKeying::Global,
        },
    ];
    let actions = [
        // 0: high-prio Pool 0
        action(0, 0, 20, 0, Some(PoolId(0))),
        // 1: low-prio Pool 0
        action(1, 0, 10, 0, Some(PoolId(0))),
        // 2: high-prio Pool 1
        action(2, 0, 20, 0, Some(PoolId(1))),
        // 3: low-prio non-quota fallback
        action(3, 0, 5, 0, None),
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 4),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        quota_pools: &pools,
        scope_actions: &IDS[..4],
        ..spec(&scopes, &[])
    })
    .unwrap();

    for include_d in [true, false] {
        let config = KernelConfig {
            max_external_proposals: 16,
            ..KernelConfig::for_brain(&brain, 4, 2)
        };
        let mut k = Kernel::new_owned(&brain, config).unwrap();
        for id in 1..=4 {
            k.spawn_agent(AgentId(id), PhaseSlot(0)).unwrap();
        }
        // Tick 0: Agent 1 holds Pool 0, Agent 2 holds Pool 1.
        k.push_external_proposal(ActionProposal {
            agent: AgentId(1),
            ..proposal(actions[0])
        })
        .unwrap();
        k.push_external_proposal(ActionProposal {
            agent: AgentId(2),
            ..proposal(actions[2])
        })
        .unwrap();
        tick(&mut k, 0, 0, &EMPTY);

        // Tick 1: Agent 1 requests Pool 1 + fallback (releasing Pool 0);
        // Agent 3 submits ONE high-prio Pool 0 request;
        // Agent 4 optionally submits TWO low-prio Pool 0 requests.
        k.push_external_proposal(ActionProposal {
            agent: AgentId(1),
            ..proposal(actions[2])
        })
        .unwrap();
        k.push_external_proposal(ActionProposal {
            agent: AgentId(1),
            ..proposal(actions[3])
        })
        .unwrap();
        k.push_external_proposal(ActionProposal {
            agent: AgentId(3),
            ..proposal(actions[0])
        })
        .unwrap();
        if include_d {
            for u in [2.0_f32, 1.0_f32] {
                k.push_external_proposal(ActionProposal {
                    agent: AgentId(4),
                    utility: UtilityValue::try_new(u).unwrap(),
                    ..proposal(actions[1])
                })
                .unwrap();
            }
        }

        let plan = k.plan_tick(&EMPTY, Tick(1), 0, true).unwrap();
        let naive = k.prepare_commit_naive(&plan, &[]).unwrap();
        let fast = k.prepare_commit(&plan, &[]).unwrap();
        assert_eq!(fast.stage4_digest, naive.stage4_digest);
        assert_eq!(fast.quotas_granted, naive.quotas_granted);
        assert_eq!(fast.quotas_denied, naive.quotas_denied);
        let report = k.publish_commit(fast, &mut NoopTrace, None);
        assert_eq!(report.quotas_granted, 1);
        assert_eq!(
            k.active_leases()
                .find(|l| l.key.pool == PoolId(0))
                .map(|l| l.owner.agent),
            Some(AgentId(3)),
            "high-prio single-request Agent 3 must win released Pool 0 (include_d={include_d})"
        );
    }
}

#[test]
fn zero_trace_capacity_preserves_proposals() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [action(0, 0, 1, 0, None)];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    let plan = k.plan_tick(&EMPTY, Tick(0), 1, false).unwrap();
    let mut batch = BatchOutput::new_owned(1, 0, true);
    k.run_batch(
        &plan,
        0..plan.work_count,
        &EMPTY,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    assert_eq!(batch.dropped_traces(), 1);
    assert!(batch.is_trace_truncated());
    assert_eq!(batch.proposals().len(), 1);
    k.prepare_commit(&plan, &[batch]).unwrap();
}

#[test]
fn batch_trace_overflow_counts_only_enabled_events_and_resets() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [action(0, 0, 1, 0, None)];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    for i in 2..=4 {
        k.spawn_agent(AgentId(i), PhaseSlot(0)).unwrap();
    }
    let plan = k.plan_tick(&EMPTY, Tick(0), 4, false).unwrap();
    let mut batch = BatchOutput::new_owned(4, 1, true);
    for (enabled, count, dropped) in [(true, 4, 3), (true, 1, 0), (false, 4, 0)] {
        batch.clear(enabled);
        assert_eq!(batch.dropped_traces(), 0);
        assert!(!batch.is_trace_truncated());
        k.run_batch(
            &plan,
            0..count,
            &EMPTY,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
        )
        .unwrap();
        assert_eq!(batch.dropped_traces(), dropped);
        assert_eq!(batch.is_trace_truncated(), dropped != 0);
    }
}

#[test]
fn one_contender_cannot_force_a_global_round_per_duplicate() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keying: QuotaKeying::Global,
    }];
    let actions = [ActionDef {
        targeted: true,
        ..action(0, 0, 1, 0, Some(POOL))
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        quota_pools: &pools,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = Kernel::new_owned(
        &brain,
        KernelConfig {
            max_external_proposals: 1025,
            ..KernelConfig::for_brain(&brain, 2, 1)
        },
    )
    .unwrap();
    for id in [AGENT, AgentId(2)] {
        k.spawn_agent(id, PhaseSlot(0)).unwrap();
    }
    let claim = |agent, target| ActionProposal {
        agent,
        target: TargetKey::Entity(target),
        ..proposal(actions[0])
    };
    k.push_external_proposal(claim(AgentId(2), 0)).unwrap();
    tick(&mut k, 0, 0, &EMPTY);
    // The holder retargets on the same pool. The replacement cannot create capacity.
    k.push_external_proposal(claim(AgentId(2), 1)).unwrap();
    for id in 0..1024 {
        k.push_external_proposal(claim(AGENT, id)).unwrap();
    }
    let plan = k.plan_tick(&EMPTY, Tick(1), 0, false).unwrap();
    let first = k.prepare_commit(&plan, &[]).unwrap();
    let second = k.prepare_commit(&plan, &[]).unwrap();
    assert_eq!(second.prepare_gen, first.prepare_gen + 1);
    let report = k.publish_commit(second, &mut NoopTrace, None);
    assert_eq!((report.quotas_denied, report.quotas_granted), (1024, 1));
    assert_eq!(k.active_leases().next().unwrap().owner.agent, AgentId(2));
    assert_eq!(k.agent_waiting_age(AGENT, POOL), Some(1));
}

#[test]
fn stable_denial_probes_preserve_blocked_resource_traces() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keying: QuotaKeying::Global,
    }];
    let actions = [
        ActionDef {
            min_commit_ticks: TickDelta(4),
            ..action(0, 0, 2, 0, None)
        },
        action(1, 0, 3, 1, Some(POOL)),
        action(2, 0, 1, 1, None),
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 3),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        quota_pools: &pools,
        scope_actions: &IDS[..3],
        ..spec(&scopes, &[])
    })
    .unwrap();
    let run = |fast: bool, advance_peer: bool| {
        let mut k = kernel(&brain, 0);
        k.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
        k.push_external_proposal(proposal(actions[0])).unwrap();
        tick(&mut k, 0, 0, &EMPTY);
        // The lower proposal loses on resources. In isolation it loses on the commit lock.
        k.push_external_proposals(&[proposal(actions[1]), proposal(actions[2])])
            .unwrap();
        if advance_peer {
            let peer = ActionProposal {
                agent: AgentId(2),
                ..proposal(actions[1])
            };
            k.push_external_proposals(&[peer, peer]).unwrap();
        }
        let plan = k.plan_tick(&EMPTY, Tick(1), 0, true).unwrap();
        let prep = if fast {
            k.prepare_commit(&plan, &[])
        } else {
            k.prepare_commit_naive(&plan, &[])
        }
        .unwrap();
        let mut log = diagnostics::Log::default();
        k.publish_commit(prep, &mut log, None);
        log.0
    };
    for peer in [false, true] {
        let expected = run(false, peer);
        assert!(expected.iter().any(|e| matches!(
            e.detail,
            TraceDetail::LocalBlocked {
                conflict_mask: ResourceMask(1),
                ..
            }
        )));
        assert_eq!(run(true, peer), expected, "peer={peer}");
    }
}
