use super::*;
use crate::{
    brain::{ConsiderationDef, SlotDef},
    wire_codec::*,
};
use alloc::{sync::Arc, vec::Vec};

pub(super) fn owned(brain: &CompiledBrain<'_>) -> Arc<CompiledBrain<'static>> {
    let bytes = encode_brain_envelope_owned(brain).unwrap();
    let decoded = decode_brain_envelope_owned(&bytes, &WireLimits::DEFAULT).unwrap();
    assert_eq!(brain.hash(), decoded.hash());
    Arc::new(decoded)
}

#[test]
fn six_quota_partitions_round_trip_and_reject_overbooked_lazy_state() {
    use QuotaKeying::*;
    let _guard = DeterministicFpGuard::enter();
    let slot = TargetKey::Slot(SlotId(17));
    let other = TargetKey::Slot(SlotId(18));
    let entity = TargetKey::Entity(u64::MAX);
    let [a, b] = [1, 2].map(|local_x| {
        TargetKey::positioned(
            CellKey {
                chunk_x: -1,
                chunk_y: 3,
                floor: 0,
                local_x,
                local_y: 4,
            },
            u64::MAX,
        )
    });
    for (keying, targets, expected) in [
        (Global, [slot, slot, other, other], 1),
        (ByTargetSlot, [slot, slot, other, other], 2),
        (ByTarget, [entity, entity, other, other], 2),
        (ByTarget, [a, b, entity, entity], 1),
        (ByGroupAndTarget, [a, entity, b, b], 2),
        (ByGroup, [slot, slot, other, other], 2),
        (ByGroupAndTarget, [entity, entity, other, other], 4),
        (ByGroupAndSlot, [slot, slot, other, other], 4),
    ] {
        let pools = [QuotaPoolDef {
            id: POOL,
            capacity: 1,
            keying,
        }];
        let actions = [ActionDef {
            targeted: true,
            ..action(0, 0, 1, 0, Some(POOL))
        }];
        let brain = owned(
            &CompiledBrain::bind(BrainSpec {
                actions: &actions,
                scope_actions: &IDS[..1],
                quota_pools: &pools,
                ..spec(&ROOT, &[])
            })
            .unwrap(),
        );
        assert_eq!(brain.quota_pools(), pools);
        let mut k = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 4, 4)).unwrap();
        let mut base = k.alloc_snapshot();
        k.capture(&mut base).unwrap();
        for (i, target) in targets.into_iter().enumerate() {
            let agent = AgentId(i as u64 + 1);
            let group = GroupId((i % 2) as u32);
            k.spawn_agent_with_options(
                agent,
                SpawnOptions {
                    group,
                    cadence_period: Some(3),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(k.agent_cadence_period(agent), Some(3));
            k.push_external_proposal(ActionProposal {
                agent,
                target,
                ..proposal(actions[0])
            })
            .unwrap();
        }
        let report = tick(&mut k, 0, 0, &EMPTY);
        assert_eq!(report.quotas_granted, expected, "{keying:?}");
        let grouped = matches!(keying, ByGroup | ByGroupAndTarget | ByGroupAndSlot);
        let leases = k.active_leases().collect::<Vec<_>>();
        for l in &leases {
            let i = l.owner.agent.0 as usize - 1;
            assert_eq!(l.key.group, grouped.then_some(GroupId((i % 2) as u32)));
            assert_eq!(
                l.key.target,
                if matches!(keying, Global | ByGroup) {
                    TargetKey::None
                } else {
                    targets[i].quota_subject()
                }
            );
            assert_eq!(k.lease_by_id(l.lease_id), Some(*l));
        }
        assert_eq!(k.lease_by_id(0), None);
        assert_eq!(k.set_agent_group(AGENT, GroupId(5)).is_err(), grouped);
        let mut snap = k.alloc_snapshot();
        k.capture(&mut snap).unwrap();
        assert!(snap.is_valid());
        assert_eq!(snap.agent_count(), 4);
        assert_eq!(snap.lease_count(), expected as usize);
        assert_eq!(snap.canonical_digest(), None);
        assert_eq!(k.prepare_restore(&snap).unwrap().canonical_digest(), None);
        assert_eq!(snap.committed_events(), Some(k.committed_events()));
        assert_eq!(
            snap.committed_slots().unwrap().collect::<Vec<_>>(),
            k.committed_slots()
        );
        assert_eq!(snap.intent_digest(), Some(k.intent_digest()));
        let mut dst = k.alloc_snapshot();
        let cp = encode_core_checkpoint_owned(&snap).unwrap();
        let delta = encode_core_delta_envelope_owned(&base, &snap).unwrap();
        for is_delta in [false, true] {
            if is_delta {
                apply_core_delta_envelope_into(&base, &delta, &WireLimits::DEFAULT, &mut dst)
                    .unwrap();
            } else {
                decode_core_checkpoint_into(&cp, &WireLimits::DEFAULT, &mut dst).unwrap();
            }
            assert_eq!(dst.canonical_digest(), Some(k.canonical_digest()));
            assert_eq!(dst.intent_digest(), snap.intent_digest());
            k.validate_snapshot(&dst).unwrap();
            k.restore(&dst).unwrap();
            assert_eq!(k.active_leases().collect::<Vec<_>>(), leases);
            assert_eq!(
                k.agent_group(AGENT),
                Some(GroupId(if grouped { 0 } else { 5 }))
            );
            dst.mark_recycled();
            assert!(!dst.is_valid());
            assert_eq!(dst.canonical_digest(), None);
            assert_eq!(dst.brain_hash(), [0; 32]);
            assert_eq!(dst.min_next_tick(), Tick(0));
            assert_eq!((dst.agent_count(), dst.lease_count()), (0, 0));
            assert!(dst.committed_slots().is_none() && dst.committed_events().is_none());
        }
        if grouped {
            snap.agents[1].group = GroupId(0);
            snap.leases[1].key.group = Some(GroupId(0));
            assert_eq!(k.validate_snapshot(&snap), Err(KrisixError::RestoreFailed));
        }
    }
}

#[test]
fn positioned_replacement_credits_its_lease_only_after_lock_and_cooldown_checks() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keying: QuotaKeying::ByTarget,
    }];
    let [a, b] = [1, 2].map(|floor| {
        TargetKey::positioned(
            CellKey {
                chunk_x: -1,
                chunk_y: 3,
                floor,
                local_x: 2,
                local_y: 4,
            },
            42,
        )
    });
    for cooldown in [0, 4] {
        let actions = [ActionDef {
            targeted: true,
            min_commit_ticks: TickDelta(2),
            cooldown_ticks: TickDelta(cooldown),
            ..action(0, 0, 1, 0, Some(POOL))
        }];
        let brain = CompiledBrain::bind(BrainSpec {
            quota_pools: &pools,
            actions: &actions,
            scope_actions: &IDS[..1],
            ..spec(&ROOT, &[])
        })
        .unwrap();
        let mut k = kernel(&brain, 1);
        tick(&mut k, 0, 1, &World(&[Candidate { target: a }]));
        let first = k.committed_slots()[0];
        assert_eq!(first.target, a);
        let lease = k.active_leases().next().unwrap();
        assert_eq!(lease.key.target, TargetKey::Entity(42));
        let candidates = [Candidate { target: b }];
        tick(&mut k, 1, 1, &World(&candidates));
        assert_eq!(k.committed_slots(), &[first]);
        let report = tick(&mut k, 2, 1, &World(&candidates));
        if cooldown != 0 {
            assert_eq!(k.committed_slots(), &[first]);
            assert_eq!(k.active_leases().next(), Some(lease));
            continue;
        }
        let next = k.committed_slots()[0];
        assert_eq!(next.target, b);
        assert_ne!(next.key.execution, first.key.execution);
        assert_eq!(
            (
                report.quotas_granted,
                report.quotas_renewed,
                report.quotas_denied
            ),
            (1, 0, 0)
        );
        let replacement = k.active_leases().next().unwrap();
        assert_eq!(replacement.key, lease.key);
        assert_ne!(replacement.lease_id, lease.lease_id);
        assert_eq!(replacement.owner, next.key);
        let mut snap = k.alloc_snapshot();
        k.capture(&mut snap).unwrap();
        k.validate_snapshot(&snap).unwrap();
        snap.leases[0].key.target = b;
        assert_eq!(k.validate_snapshot(&snap), Err(KrisixError::RestoreFailed));
    }
}

pub(super) fn axis(source: InputSource) -> ConsiderationDef {
    ConsiderationDef {
        source,
        domain_min: NormalizedScore::ZERO,
        domain_max: NormalizedScore::ONE,
        curve: ResponseCurve::Linear {
            y0: NormalizedScore::ZERO,
            y1: NormalizedScore::ONE,
        },
    }
}

#[test]
fn bind_rejects_target_paired_input_on_untargeted_action() {
    let actions = [ActionDef {
        targeted: false,
        considerations: IndexRange::new(0, 1),
        ..action(0, 0, 1, 0, None)
    }];
    let axes = [axis(InputSource::TargetPaired(InputKey(0)))];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        considerations: &axes,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    });
    assert_eq!(brain.unwrap_err(), KrisixError::InvalidBrain);
}

#[test]
fn compare_and_score_staged_slots_and_preview_enter_in_new_scope() {
    let _guard = DeterministicFpGuard::enter();
    let counter = SlotKey::Persistent(0);
    let score = SlotKey::Persistent(1);
    let flag = SlotKey::Transient(0);
    let half = NormalizedScore::try_new(0.5).unwrap();
    let slots = [
        SlotDef {
            initial: SlotValue::Int(-3),
        },
        SlotDef {
            initial: SlotValue::Score(NormalizedScore::ZERO),
        },
    ];
    let transient = [SlotDef {
        initial: SlotValue::Bool(false),
    }];
    let scopes = [
        scope(0, 0, 1),
        ScopeDef {
            actions: IndexRange::new(0, 1),
            ..scope(1, 1, 1)
        },
    ];
    let actions = [ActionDef {
        delivery: ActionDeliveryPolicy::DeduplicatedEdge,
        considerations: IndexRange::new(0, 2),
        ..action(0, 0, 1, 0, None)
    }];
    let considerations = [
        axis(InputSource::Slot { key: score }),
        axis(InputSource::Slot { key: flag }),
    ];
    let writes = [
        SlotWrite {
            key: score,
            op: SlotWriteOp::Set(SlotValue::Score(half)),
        },
        SlotWrite {
            key: flag,
            op: SlotWriteOp::Set(SlotValue::Bool(true)),
        },
    ];
    let edges = [
        TransitionDef {
            trigger: TransitionTrigger::OnSlotCompare {
                key: counter,
                op: CompareOp::Lt,
                expected: SlotValue::Int(-1),
            },
            slot_writes: IndexRange::new(0, 2),
            ..edge(0, 1)
        },
        TransitionDef {
            trigger: TransitionTrigger::OnSlotCompare {
                key: score,
                op: CompareOp::Ge,
                expected: SlotValue::Score(half),
            },
            ..edge(1, 0)
        },
    ];
    let bp = BrainSpec {
        actions: &actions,
        considerations: &considerations,
        scope_actions: &IDS[..1],
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &slots,
        transient_slots: &transient,
        slot_writes: &writes,
        ..spec(&scopes, &edges)
    };
    for key in [counter, SlotKey::Transient(1)] {
        let bad = [axis(InputSource::Slot { key }), considerations[1]];
        assert_eq!(
            CompiledBrain::bind(BrainSpec {
                considerations: &bad,
                ..bp
            })
            .unwrap_err(),
            KrisixError::InvalidBrain
        );
    }
    for (key, expected) in [
        (flag, SlotValue::Bool(false)),
        (score, SlotValue::Int(1)),
        (SlotKey::Persistent(2), SlotValue::Int(0)),
    ] {
        let bad = [
            TransitionDef {
                trigger: TransitionTrigger::OnSlotCompare {
                    key,
                    op: CompareOp::Gt,
                    expected,
                },
                ..edges[0]
            },
            edges[1],
        ];
        assert_eq!(
            CompiledBrain::bind(BrainSpec {
                transitions: &bad,
                ..bp
            })
            .unwrap_err(),
            KrisixError::InvalidBrain
        );
    }
    let brain = owned(&CompiledBrain::bind(bp).unwrap());
    let mut k = kernel(&brain, 0);
    assert_eq!(
        k.spawn_agent_in_scope(AgentId(2), PhaseSlot(1), ScopeId(9)),
        Err(KrisixError::InvalidInput)
    );
    k.spawn_agent_in_scope(AgentId(2), PhaseSlot(1), ScopeId(1))
        .unwrap();
    assert_eq!(k.agent_scope(AgentId(2)).unwrap().0, ScopeId(1));
    let change = SlotUpdate {
        key: flag,
        value: SlotValue::Bool(true),
    };
    let before = k.canonical_digest();
    assert!(
        k.set_agent_slots(
            AGENT,
            &[
                change,
                SlotUpdate {
                    key: score,
                    value: SlotValue::Int(1)
                }
            ]
        )
        .is_err()
    );
    assert_eq!(k.canonical_digest(), before);
    let stale = k.plan_tick(&EMPTY, Tick(0), 1, false).unwrap();
    k.set_agent_slots(AGENT, &[change]).unwrap();
    assert_eq!(k.read_slot(AGENT, flag), Some(change.value));
    assert!(k.prepare_commit(&stale, &[]).is_err());
    let plan = k.plan_tick(&EMPTY, Tick(0), 1, false).unwrap();
    let before_query = k.canonical_digest();
    let mut ranked = [crate::iaus::ScoredCandidate::default(); 2];
    assert_eq!(
        k.score_agent_top_k_into(
            AGENT,
            ChannelId(0),
            &EMPTY,
            Tick(0),
            SimdMode::Auto,
            ScoringMode::Pruned,
            None,
            &mut ranked
        ),
        Ok(0)
    );
    assert_eq!(
        k.score_planned_agent_top_k_into(
            &plan,
            AGENT,
            ChannelId(0),
            &EMPTY,
            SimdMode::Auto,
            ScoringMode::Pruned,
            None,
            &mut ranked
        ),
        Ok(1)
    );
    assert_eq!(ranked[0].utility, UtilityValue::from(half));
    assert_eq!(
        k.score_planned_agent_top_k_into(
            &stale,
            AGENT,
            ChannelId(0),
            &EMPTY,
            SimdMode::Auto,
            ScoringMode::Pruned,
            None,
            &mut ranked
        ),
        Err(KrisixError::InvalidInput)
    );
    let disabled = [UtilityValue::ZERO];
    let overlay = crate::iaus::ActionWeightOverlay::new(&brain, &disabled).unwrap();
    let mut page = [TargetKey::None; 1];
    assert_eq!(
        crate::iaus::score_scope_top_k_into(
            &brain,
            ScopeId(1),
            ChannelId(0),
            AGENT,
            &EMPTY,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut page,
            None,
            Some(&overlay),
            &mut ranked
        ),
        Err(KrisixError::InvalidInput)
    );
    let lookup = |key| {
        Ok(if key == flag {
            SlotValue::Bool(true)
        } else {
            SlotValue::Score(half)
        })
    };
    for wrong in [SlotValue::Bool(true), SlotValue::Score(half)] {
        assert_eq!(
            crate::iaus::score_scope_top_k_into(
                &brain,
                ScopeId(1),
                ChannelId(0),
                AGENT,
                &EMPTY,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut page,
                Some(&|_| Ok(wrong)),
                Some(&overlay),
                &mut ranked
            ),
            Err(KrisixError::InvalidInput)
        );
    }
    assert_eq!(
        crate::iaus::score_scope_top_k_into(
            &brain,
            ScopeId(1),
            ChannelId(0),
            AGENT,
            &EMPTY,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut page,
            Some(&lookup),
            None,
            &mut ranked
        ),
        Ok(1)
    );
    assert_eq!(ranked[0].utility, UtilityValue::from(half));
    assert_eq!(k.canonical_digest(), before_query);
    let mut out = k.alloc_batch_output(true);
    k.run_batch(
        &plan,
        0..plan.work_count,
        &EMPTY,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut out,
    )
    .unwrap();
    let prep = k.prepare_commit(&plan, &[out]).unwrap();
    let verdict = k
        .prepared_verdict(&prep, AGENT, ChannelId(0))
        .unwrap()
        .unwrap();
    assert_eq!(k.agent_scope(AGENT).unwrap().0, ScopeId(0));
    assert_eq!(verdict.scope, ScopeId(1));
    assert_eq!(k.prepared_scope(&prep, AGENT), Ok(Some(ScopeId(1))));
    assert_eq!(verdict.utility, UtilityValue::from(half));
    let enters = k.prepared_enters(&prep).unwrap().collect::<Vec<_>>();
    assert_eq!(enters.len(), 1);
    assert_eq!(
        enters[0].1,
        EffectDelivery::DeduplicatedEdge {
            effect_id: EffectId::from_edge(Tick(0), AGENT, ScopeId(1), IDS[0], TargetKey::None, 0)
        }
    );
    let mut trace = super::diagnostics::Log::default();
    k.publish_commit(prep, &mut trace, None);
    assert!(trace.0.iter().any(|e| matches!(
        e.detail,
        TraceDetail::ScopeTransition {
            from: ScopeId(0),
            to: ScopeId(1)
        }
    )));
    assert_eq!(
        k.committed_events(),
        &[IntentEvent::Enter(enters[0].0, enters[0].1)]
    );
    assert_eq!(
        k.explain_agent_scoring(AGENT, &EMPTY, Tick(1))
            .unwrap()
            .candidates[0]
            .final_utility,
        verdict.utility
    );
    tick(&mut k, 1, 2, &EMPTY);
    assert_eq!(k.agent_scope(AGENT).unwrap().0, ScopeId(0));
    assert_eq!(k.read_slot(AGENT, flag), Some(SlotValue::Bool(false)));
}

fn lease_brain(ticks: u32) -> Arc<CompiledBrain<'static>> {
    let actions = [ActionDef {
        quota_lease_ticks: TickDelta(ticks),
        ..action(0, 0, 1, 0, Some(POOL))
    }];
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keying: QuotaKeying::Global,
    }];
    owned(
        &CompiledBrain::bind(BrainSpec {
            actions: &actions,
            quota_pools: &pools,
            scope_actions: &IDS[..1],
            ..spec(&ROOT, &[])
        })
        .unwrap(),
    )
}

fn kernel_with_live_lease() -> Kernel<'static, 'static> {
    let brain = lease_brain(5);
    let config = KernelConfig::for_brain(&brain, 1, 1);
    let mut k = Kernel::new_shared(brain, config).unwrap();
    k.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    tick(&mut k, 7, 1, &EMPTY);
    tick(&mut k, 8, 0, &EMPTY); // Keep the original lease without renewing it.
    assert_eq!(k.active_leases().next().unwrap().expires_at, Tick(12));
    k
}

#[test]
fn reload_rejects_lease_beyond_new_bound_without_mutation() {
    let _guard = DeterministicFpGuard::enter();
    let mut k = kernel_with_live_lease();
    let before = k.canonical_digest();
    let exec = k.active_execution(AGENT, ChannelId(0)).unwrap();
    let leases = k.active_leases().collect::<Vec<_>>();
    assert_eq!(
        k.try_hot_reload_brain(lease_brain(3)),
        Err(KrisixError::InvalidBrain)
    );
    assert_eq!(k.canonical_digest(), before);
    let after = k.active_execution(AGENT, ChannelId(0)).unwrap();
    assert_eq!(after, exec);
    assert_eq!(after.lease_slots[0], exec.lease_slots[0]);
    assert_eq!(k.active_leases().collect::<Vec<_>>(), leases);
}

#[test]
fn reload_accepts_lease_at_new_bound_and_restores_immediately() {
    let _guard = DeterministicFpGuard::enter();
    let mut k = kernel_with_live_lease();
    let exec = k.active_execution(AGENT, ChannelId(0)).unwrap();
    let leases = k.active_leases().collect::<Vec<_>>();
    let replacement = lease_brain(4);
    k.try_hot_reload_brain(replacement.clone()).unwrap();
    assert_eq!(k.brain().hash(), replacement.hash());
    let digest = k.canonical_digest();
    let mut snap = k.alloc_snapshot();
    k.capture_with_digest(&mut snap).unwrap();
    k.validate_snapshot(&snap).unwrap();
    k.restore(&snap).unwrap();
    assert_eq!(snap.canonical_digest(), Some(digest));
    assert_eq!(k.canonical_digest(), digest);
    assert_eq!(k.active_execution(AGENT, ChannelId(0)), Some(exec));
    assert_eq!(k.active_leases().collect::<Vec<_>>(), leases);
    let mut restored = k.alloc_snapshot();
    k.capture_with_digest(&mut restored).unwrap();
    assert_eq!(
        encode_core_checkpoint_owned(&restored).unwrap(),
        encode_core_checkpoint_owned(&snap).unwrap()
    );
}

#[test]
fn reload_is_atomic_and_rebuilds_live_deadlines_and_masks() {
    let _guard = DeterministicFpGuard::enter();
    let build = |capacity, keying, mask, priority, scope_len| {
        let actions = [
            ActionDef {
                max_duration_ticks: Some(TickDelta(priority as u32)),
                min_commit_ticks: TickDelta(priority as u32),
                ..action(0, 0, priority, mask, Some(POOL))
            },
            action(1, 1, 1, 2, None),
        ];
        let scopes = [ScopeDef {
            actions: IndexRange::new(0, scope_len),
            ..ROOT[0]
        }];
        let pools = [QuotaPoolDef {
            id: POOL,
            capacity,
            keying,
        }];
        owned(
            &CompiledBrain::bind(BrainSpec {
                num_channels: 2,
                actions: &actions,
                scope_actions: &IDS[..2],
                quota_pools: &pools,
                ..spec(&scopes, &[])
            })
            .unwrap(),
        )
    };
    let original = build(2, QuotaKeying::Global, 1, 4, 2);
    let mut k =
        Kernel::new_shared(original.clone(), KernelConfig::for_brain(&original, 2, 2)).unwrap();
    for id in 1..=2 {
        k.spawn_agent(AgentId(id), PhaseSlot(0)).unwrap();
    }
    tick(&mut k, 0, 2, &EMPTY);
    let before = k.canonical_digest();
    assert_eq!(k.live_leases(), 2);
    for bad in [
        build(1, QuotaKeying::Global, 1, 4, 2),
        build(2, QuotaKeying::ByGroup, 1, 4, 2),
        build(2, QuotaKeying::Global, 2, 4, 2),
        build(2, QuotaKeying::Global, 1, 4, 1),
    ] {
        assert_eq!(k.try_hot_reload_brain(bad), Err(KrisixError::InvalidBrain));
        assert_eq!(k.canonical_digest(), before);
    }
    let stale = k.plan_tick(&EMPTY, Tick(1), 0, false).unwrap();
    k.try_hot_reload_brain(build(2, QuotaKeying::Global, 4, 2, 2))
        .unwrap();
    assert!(k.prepare_commit(&stale, &[]).is_err());
    let e = k.active_execution(AGENT, ChannelId(0)).unwrap();
    assert_eq!(
        (e.priority, e.resources, e.commit_until, e.deadline),
        (2, ResourceMask(4), Tick(2), Some(Tick(2)))
    );
    assert_eq!(k.committed_continuous_slots().count(), 4);
    assert_eq!(k.committed_slots()[0].resources, ResourceMask(4));
    let mut snap = k.alloc_snapshot();
    k.capture_with_digest(&mut snap).unwrap();
    k.validate_snapshot(&snap).unwrap();
    tick(&mut k, 2, 0, &EMPTY);
    assert!(k.committed_events().contains(&IntentEvent::Exit(
        e.feedback_key(AGENT, ChannelId(0)),
        ExitReason::Invalidated
    )));
    let replacement = k.active_execution(AGENT, ChannelId(0)).unwrap();
    assert_ne!(replacement.execution_id, e.execution_id);
    assert_eq!(replacement.deadline, Some(Tick(4)));
    assert_eq!(k.lease_by_id(e.lease_ids[0]), None);
    assert_eq!(
        k.lease_by_id(replacement.lease_ids[0]).unwrap().owner,
        replacement.feedback_key(AGENT, ChannelId(0))
    );
}

#[test]
#[should_panic(expected = "kernel mutated after prepare_restore")]
fn prepared_restore_expires_on_async_push() {
    let scopes = [scope(0, 0, 0)];
    let brain = CompiledBrain::bind(spec(&scopes, &[])).unwrap();
    let mut k = kernel(&brain, 0);
    let mut snap = k.alloc_snapshot();
    k.capture(&mut snap).unwrap();
    let prepared = k.prepare_restore(&snap).unwrap();
    k.push_event(AgentEvent {
        agent: AGENT,
        event_code: 0,
    })
    .unwrap();
    k.publish_restore(prepared);
}

#[test]
fn proposal_batch_rejects_bad_suffix_without_enqueuing_prefix() {
    let actions = [action(0, 0, 1, 0, None)];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    let p = proposal(actions[0]);
    let before = k.canonical_digest();
    assert_eq!(
        k.push_external_proposals(&[p, ActionProposal { priority: 17, ..p }]),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(k.pending_external_proposals_len(), 0);
    assert_eq!(before, k.canonical_digest());
    k.push_external_proposals(&[p, p]).unwrap();
    assert_eq!(
        k.push_external_proposals(&[p, p, p]),
        Err(KrisixError::CapacityExceeded)
    );
    assert_eq!(k.pending_external_proposals_len(), 2);
}

#[test]
fn reloading_transient_defaults_commutes_with_restore_until_next_activation() {
    let _guard = DeterministicFpGuard::enter();
    let key = SlotKey::Transient(0);
    let build = |initial| {
        let scopes = [scope(0, 0, 1), scope(1, 1, 0)];
        let edges = [TransitionDef {
            trigger: TransitionTrigger::OnSlotEquals {
                key,
                expected: SlotValue::Bool(false),
            },
            ..edge(0, 1)
        }];
        let slots = [SlotDef {
            initial: SlotValue::Bool(initial),
        }];
        owned(
            &CompiledBrain::bind(BrainSpec {
                transient_slots: &slots,
                ..spec(&scopes, &edges)
            })
            .unwrap(),
        )
    };
    let brain = build(false);
    let config = KernelConfig::for_brain(&brain, 1, 0);
    let mut live = Kernel::new_shared(brain.clone(), config).unwrap();
    let mut restored = Kernel::new_shared(brain, config).unwrap();
    live.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    let mut snap = live.alloc_snapshot();
    live.capture(&mut snap).unwrap();
    restored.restore(&snap).unwrap();
    let next = build(true);
    for k in [&mut live, &mut restored] {
        k.try_hot_reload_brain(next.clone()).unwrap();
        assert_eq!(k.read_slot(AGENT, key), Some(SlotValue::Bool(false)));
        tick(k, 0, 1, &EMPTY);
        assert_eq!(k.agent_scope(AGENT).unwrap().0, ScopeId(1));
        assert_eq!(k.read_slot(AGENT, key), Some(SlotValue::Bool(true)));
    }
    assert_eq!(live.canonical_digest(), restored.canonical_digest());
}
