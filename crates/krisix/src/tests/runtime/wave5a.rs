use super::*;
use crate::{brain::SlotDef, wire_codec::*};

const CELL_POOL: PoolId = PoolId(1);
fn positioned(x: u16, enemy: u64) -> TargetKey {
    TargetKey::positioned(
        CellKey {
            chunk_x: 0,
            chunk_y: 0,
            local_x: x,
            local_y: 0,
            floor: 0,
        },
        enemy,
    )
}
fn dual() -> ActionDef {
    ActionDef {
        targeted: true,
        quota_bindings: QuotaBindings::from_pair(CELL_POOL, POOL).unwrap(),
        ..action(0, 0, 2, 1, Some(POOL))
    }
}
const POOLS: [QuotaPoolDef; 2] = [
    QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keying: QuotaKeying::ByTarget,
    },
    QuotaPoolDef {
        id: CELL_POOL,
        capacity: 1,
        keying: QuotaKeying::ByVantageCell,
    },
];
fn request(k: &mut Kernel<'_, '_>, id: u64, x: u16, enemy: u64) {
    k.push_external_proposal(ActionProposal {
        agent: AgentId(id),
        target: positioned(x, enemy),
        ..proposal(dual())
    })
    .unwrap();
}
#[test]
fn normalized_bindings_and_nonempty_target_intersection() {
    assert_eq!(size_of::<TargetKey>(), 24);
    assert_eq!(size_of::<ActionProposal>(), 56);
    assert_eq!(size_of::<QuotaBindings>(), 4);
    assert_eq!(dual().quota_bindings.as_array(), [0, 1]);
    assert!(QuotaBindings::from_pair(POOL, POOL).is_err());
    assert!(QuotaBindings::from_slice(&[POOL, CELL_POOL, PoolId(2)]).is_err());
    for words in [[0, 0], [1, 0], [u16::MAX, 1]] {
        assert!(QuotaBindings::from_raw_pair(words).is_err());
    }
    let mut pools = POOLS;
    pools[0].keying = QuotaKeying::ByTargetSlot;
    assert!(
        CompiledBrain::bind(BrainSpec {
            actions: &[dual()],
            scope_actions: &IDS[..1],
            quota_pools: &pools,
            ..spec(&ROOT, &[])
        })
        .is_err()
    );
}
#[test]
fn atomic_vantage_moves_expiry_ages_and_restore() {
    let _guard = DeterministicFpGuard::enter();
    let brain = upgrade::owned(
        &CompiledBrain::bind(BrainSpec {
            actions: &[dual()],
            scope_actions: &IDS[..1],
            quota_pools: &POOLS,
            ..spec(&ROOT, &[])
        })
        .unwrap(),
    );
    let mut k = kernel(&brain, 4);
    for id in 2..=3 {
        k.spawn_agent(AgentId(id), PhaseSlot(0)).unwrap();
    }
    let mut base = k.alloc_snapshot();
    k.capture(&mut base).unwrap();
    request(&mut k, 1, 1, 10);
    request(&mut k, 2, 1, 20);
    tick(&mut k, 0, 0, &EMPTY);
    let first = k.active_execution(AGENT, ChannelId(0)).unwrap();
    assert_eq!(first.lease_ids, [1, 2]);
    assert_eq!(k.live_leases(), 2);
    assert_eq!(k.agent_waiting_age(AgentId(2), POOL), Some(0));
    assert_eq!(k.agent_waiting_age(AgentId(2), CELL_POOL), Some(1));
    request(&mut k, 1, 2, 10);
    request(&mut k, 3, 1, 30);
    tick(&mut k, 1, 0, &EMPTY);
    let moved = k.active_execution(AGENT, ChannelId(0)).unwrap();
    assert_ne!(moved.execution_id, first.execution_id);
    assert_eq!(moved.lease_ids, [3, 4]);
    assert_eq!(
        k.active_execution(AgentId(3), ChannelId(0))
            .unwrap()
            .lease_ids,
        [5, 6]
    );
    assert_eq!(k.lease_by_id(3).unwrap().key.target, TargetKey::Entity(10));
    assert_eq!(
        k.lease_by_id(4).unwrap().key.target,
        TargetKey::Cell(positioned(2, 10).cell().unwrap())
    );
    request(&mut k, 1, 1, 10);
    request(&mut k, 2, 3, 20);
    tick(&mut k, 2, 0, &EMPTY);
    assert_eq!(k.active_execution(AGENT, ChannelId(0)), Some(moved));
    assert_eq!(k.agent_waiting_age(AgentId(2), POOL), Some(1));
    assert_eq!(k.agent_waiting_age(AgentId(2), CELL_POOL), Some(2));
    let mut snap = k.alloc_snapshot();
    k.capture(&mut snap).unwrap();
    let bytes = encode_core_checkpoint_owned(&snap).unwrap();
    let dl = encode_core_delta_envelope_owned(&base, &snap).unwrap();
    let mut dst = k.alloc_snapshot();
    for delta in [false, true] {
        if delta {
            apply_core_delta_envelope_into(&base, &dl, &WireLimits::DEFAULT, &mut dst).unwrap();
        } else {
            decode_core_checkpoint_into(&bytes, &WireLimits::DEFAULT, &mut dst).unwrap();
        }
        k.restore(&dst).unwrap();
        assert_eq!(k.active_execution(AGENT, ChannelId(0)), Some(moved));
        tick(&mut k, 6, 0, &EMPTY);
        assert_eq!(k.live_leases(), 0);
        assert!(k.committed_slots().is_empty());
    }
    for ids in [[0, 4], [3, 0], [3, 3], [4, 3], [3, 6]] {
        snap.channels[0].as_mut().unwrap().lease_ids = ids;
        assert_eq!(k.validate_snapshot(&snap), Err(KrisixError::RestoreFailed));
    }
}
#[test]
fn dual_top_k_denial_falls_back_to_unleased_action() {
    let _guard = DeterministicFpGuard::enter();
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 2),
        ..ROOT[0]
    }];
    let actions = [dual(), action(1, 0, 1, 0, None)];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..2],
        quota_pools: &POOLS,
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 1);
    let candidates = [Candidate {
        target: positioned(1, 2),
    }];
    let world = World(&candidates);
    let plan = k
        .plan_tick_with_options(
            &world,
            Tick(0),
            1,
            false,
            TickOptions {
                selection: SelectionPolicy::TopKFallback { k: 2 },
                ..Default::default()
            },
        )
        .unwrap();
    let mut batch = k.alloc_batch_output_with_top_k(2, false).unwrap();
    k.run_batch(
        &plan,
        0..1,
        &world,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    k.commit_tick(&plan, &[batch], &mut NoopTrace, None)
        .unwrap();
    assert_eq!(k.committed_slots()[0].action, ActionId(1));
    assert_eq!(k.live_leases(), 0);
    for id in [POOL, CELL_POOL] {
        assert_eq!(k.agent_waiting_age(AGENT, id), Some(1));
    }
}
#[test]
fn group_rows_remap_and_only_group_data_changes_in_delta() {
    let _guard = DeterministicFpGuard::enter();
    let slots = [
        SlotDef {
            initial: SlotValue::Bool(false),
        },
        SlotDef {
            initial: SlotValue::Int(0),
        },
    ];
    let group = GroupId(5);
    let key = SlotKey::Group(0);
    let values = [
        SlotUpdate {
            key,
            value: SlotValue::Bool(true),
        },
        SlotUpdate {
            key: SlotKey::Group(1),
            value: SlotValue::Int(3),
        },
    ];
    let axes = [upgrade::axis(InputSource::Slot { key })];
    let actions = [ActionDef {
        considerations: IndexRange::new(0, 1),
        ..action(0, 0, 1, 0, None)
    }];
    let scopes = [
        scope(0, 0, 1),
        ScopeDef {
            id: ScopeId(1),
            ..ROOT[0]
        },
    ];
    let edges = [TransitionDef {
        trigger: TransitionTrigger::OnSlotCompare {
            key: SlotKey::Group(1),
            op: CompareOp::Ge,
            expected: SlotValue::Int(3),
        },
        ..edge(0, 1)
    }];
    let make = |defs: &[SlotDef]| {
        upgrade::owned(
            &CompiledBrain::bind(BrainSpec {
                actions: &actions,
                scope_actions: &IDS[..1],
                group_slots: defs,
                considerations: &axes,
                ..spec(&scopes, &edges)
            })
            .unwrap(),
        )
    };
    let brain = make(&slots);
    let mut out = [ScoredCandidate::default()];
    let score = |value, out: &mut [ScoredCandidate]| {
        crate::iaus::score_scope_top_k_into(
            &brain,
            ScopeId(1),
            ChannelId(0),
            AGENT,
            &EMPTY,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut [],
            Some(&|_| Ok(value)),
            None,
            out,
        )
    };
    assert!(score(SlotValue::Int(1), &mut out).is_err());
    assert_eq!(score(SlotValue::Bool(true), &mut out), Ok(1));
    let mut k = Kernel::new_shared(brain.clone(), KernelConfig::for_brain(&brain, 2, 0)).unwrap();
    k.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    k.set_agent_group(AGENT, group).unwrap();
    assert_eq!(k.read_group_slot(group, key), Ok(SlotValue::Bool(false)));
    k.register_group(group).unwrap();
    assert!(k.unregister_group(group).is_err());
    let plan = k.plan_tick(&EMPTY, Tick(0), 1, false).unwrap();
    assert_eq!(plan.work_count, 1);
    let mut batch = k.alloc_batch_output(false);
    k.run_batch(
        &plan,
        0..plan.work_count,
        &EMPTY,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    assert!(
        k.set_group_slots(
            group,
            &[
                values[0],
                SlotUpdate {
                    key,
                    value: SlotValue::Int(1)
                }
            ]
        )
        .is_err()
    );
    assert_eq!(k.read_slot(AGENT, key), Some(SlotValue::Bool(false)));
    let mut base = k.alloc_snapshot();
    k.capture(&mut base).unwrap();
    k.prepare_commit(&plan, core::slice::from_ref(&batch))
        .unwrap();
    k.set_group_slots(group, &values).unwrap();
    assert_eq!(
        k.prepare_commit(&plan, &[batch]).unwrap_err(),
        KrisixError::InvalidInput
    );
    let mut target = k.alloc_snapshot();
    k.capture(&mut target).unwrap();
    let mut bytes = alloc::vec![0;core_delta_len(&base,&target).unwrap()];
    encode_core_delta(&base, &target, &mut bytes).unwrap();
    assert_eq!(bytes[169], 1 << 7);
    let mut dst = k.alloc_snapshot();
    apply_core_delta_into(&base, &bytes, &mut dst).unwrap();
    k.restore(&dst).unwrap();
    tick(&mut k, 0, 1, &EMPTY);
    assert_eq!(k.agent_scope(AGENT).unwrap().0, ScopeId(1));
    assert_eq!(k.committed_slots().len(), 1);
    k.register_group(GroupId(1)).unwrap();
    assert_eq!(k.read_slot(AGENT, key), Some(SlotValue::Bool(true)));
    k.unregister_group(GroupId(1)).unwrap();
    tick(&mut k, 1, 1, &EMPTY);
    assert_eq!(k.committed_slots().len(), 1);
    target.group_stride -= 1;
    assert!(core_delta_len(&base, &target).is_err());
    assert!(encode_core_delta(&base, &target, &mut bytes).is_err());
    target.group_stride = base.group_stride;
    target.group_count = target.group_ids.len() + 1;
    assert!(core_delta_len(&base, &target).is_err());
    let mut changed = slots;
    changed[1].initial = SlotValue::Int(1);
    assert!(k.try_hot_reload_brain(make(&changed)).is_err());
    let writes = [SlotWrite {
        key,
        op: SlotWriteOp::Set(SlotValue::Bool(true)),
    }];
    assert!(
        CompiledBrain::bind(BrainSpec {
            group_slots: &slots,
            slot_writes: &writes,
            ..spec(&[scope(0, 0, 0)], &[])
        })
        .is_err()
    );
}
#[test]
fn shared_cooldown_blocks_replacement_and_stage_one_reentry() {
    let _guard = DeterministicFpGuard::enter();
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 3),
        ..ROOT[0]
    }];
    let mut actions = [
        action(0, 0, 1, 1, None),
        action(1, 0, 2, 1, None),
        action(2, 1, 3, 1, None),
    ];
    for a in &mut actions {
        a.cooldown_group = Some(CooldownGroupId(0));
    }
    actions[0].cooldown_ticks = TickDelta(5);
    let brain = upgrade::owned(
        &CompiledBrain::bind(BrainSpec {
            num_channels: 2,
            num_cooldown_groups: 1,
            scope_actions: &IDS[..3],
            actions: &actions,
            ..spec(&scopes, &[])
        })
        .unwrap(),
    );
    let mut k = kernel(&brain, 0);
    k.push_external_proposal(proposal(actions[0])).unwrap();
    tick(&mut k, 0, 0, &EMPTY);
    for a in &actions[1..] {
        k.push_external_proposal(proposal(*a)).unwrap();
    }
    tick(&mut k, 1, 1, &EMPTY);
    assert_eq!(k.committed_slots()[0].action, IDS[0]);
    let mut out = [ScoredCandidate::default(); 3];
    assert_eq!(
        k.score_agent_top_k_into(
            AGENT,
            ChannelId(1),
            &EMPTY,
            Tick(2),
            SimdMode::Auto,
            ScoringMode::Pruned,
            None,
            &mut out
        ),
        Ok(0)
    );
    k.push_feedback(ActionFeedback {
        key: k.committed_slots()[0].key,
        status: TaskStatus::Success,
    })
    .unwrap();
    k.push_external_proposal(proposal(actions[2])).unwrap();
    let plan = k.plan_tick(&EMPTY, Tick(2), 1, false).unwrap();
    assert_eq!(
        k.score_planned_agent_top_k_into(
            &plan,
            AGENT,
            ChannelId(1),
            &EMPTY,
            SimdMode::Auto,
            ScoringMode::Pruned,
            None,
            &mut out
        ),
        Ok(0)
    );
    tick(&mut k, 2, 1, &EMPTY);
    assert!(k.committed_slots().is_empty());
    let mut saved = k.alloc_snapshot();
    k.capture(&mut saved).unwrap();
    let mut restored = kernel(&brain, 0);
    restored.restore(&saved).unwrap();
    for id in &IDS[..3] {
        assert_eq!(restored.agent_cooldown(AGENT, *id), Some(Tick(7)));
    }
    let report = restored
        .explain_agent_scoring(AGENT, &EMPTY, Tick(6))
        .unwrap();
    assert_eq!(report.candidates.len(), 3);
    assert!(
        report
            .candidates
            .iter()
            .all(|row| row.disposition == crate::explain::DecisionDisposition::OnCooldown)
    );
    tick(&mut restored, 6, 1, &EMPTY);
    assert!(restored.committed_slots().is_empty());
    tick(&mut restored, 7, 1, &EMPTY);
    assert_eq!(restored.committed_slots()[0].action, IDS[2]);
}

#[test]
fn shorter_sibling_exit_cannot_shorten_shared_cooldown() {
    let _guard = DeterministicFpGuard::enter();
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 2),
        ..ROOT[0]
    }];
    let mut actions = [action(0, 0, 1, 1, None), action(1, 1, 1, 2, None)];
    for (a, ticks) in actions.iter_mut().zip([10, 1]) {
        a.cooldown_group = Some(CooldownGroupId(0));
        a.cooldown_ticks = TickDelta(ticks);
    }
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 2,
        num_cooldown_groups: 1,
        actions: &actions,
        scope_actions: &IDS[..2],
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    tick(&mut k, 0, 1, &EMPTY);
    assert_eq!(k.committed_slots().len(), 2);
    for now in [1, 2] {
        k.push_feedback(ActionFeedback {
            key: k.committed_slots()[0].key,
            status: TaskStatus::Success,
        })
        .unwrap();
        tick(&mut k, now, 0, &EMPTY);
        assert_eq!(k.agent_cooldown(AGENT, IDS[1]), Some(Tick(11)));
    }
    let mut snap = k.alloc_snapshot();
    k.capture(&mut snap).unwrap();
    assert_eq!(&snap.cooldowns[..2], &[Tick(11), Tick(3)]);
    let mut restored = kernel(&brain, 0);
    restored.restore(&snap).unwrap();
    assert_eq!(restored.agent_cooldown(AGENT, IDS[1]), Some(Tick(11)));
}

#[test]
fn dual_waiting_age_uses_max_and_id_overflow_is_atomic() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [dual()];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        quota_pools: &POOLS,
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 4);
    k.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
    request(&mut k, 1, 1, 10);
    request(&mut k, 2, 1, 10);
    let mut snap = k.alloc_snapshot();
    k.capture(&mut snap).unwrap();
    snap.waiting_ages[..4].copy_from_slice(&[2, 2, 0, 3]);
    snap.next_lease_id = u64::MAX - 1;
    k.restore(&snap).unwrap();
    let before = k.canonical_digest();
    let plan = k.plan_tick(&EMPTY, Tick(0), 0, false).unwrap();
    assert!(matches!(
        k.prepare_commit(&plan, &[]),
        Err(KrisixError::CapacityExceeded)
    ));
    assert_eq!(k.canonical_digest(), before);
    assert_eq!(k.live_leases(), 0);
    snap.next_lease_id = 1;
    k.restore(&snap).unwrap();
    tick(&mut k, 0, 0, &EMPTY);
    assert_eq!(k.committed_slots()[0].key.agent, AgentId(2));
    for p in [POOL, CELL_POOL] {
        assert_eq!(k.agent_waiting_age(AgentId(2), p), Some(0));
        assert_eq!(k.agent_waiting_age(AGENT, p), Some(3));
    }
}

#[test]
fn preemption_credits_a_matching_key_even_when_its_binding_index_changes() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [
        POOLS[0],
        POOLS[1],
        QuotaPoolDef {
            id: PoolId(2),
            capacity: 1,
            keying: QuotaKeying::Global,
        },
    ];
    let actions = [
        dual(),
        ActionDef {
            id: IDS[1],
            quota_bindings: QuotaBindings::from_pair(CELL_POOL, PoolId(2)).unwrap(),
            ..dual()
        },
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 2),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..2],
        quota_pools: &pools,
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 4);
    k.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
    request(&mut k, 1, 1, 10);
    tick(&mut k, 0, 0, &EMPTY);
    k.push_external_proposal(ActionProposal {
        target: positioned(1, 10),
        ..proposal(actions[1])
    })
    .unwrap();
    request(&mut k, 2, 2, 10);
    tick(&mut k, 1, 0, &EMPTY);
    assert_eq!(k.live_leases(), 4);
    assert_eq!(k.lease_by_id(3).unwrap().key.pool, CELL_POOL);
    assert_eq!(k.lease_by_id(5).unwrap().key.target, TargetKey::Entity(10));
    k.despawn_agent(AGENT).unwrap();
    assert_eq!(k.live_leases(), 2);
    assert_eq!(k.despawn_agents(&[AgentId(2)]), Ok(1));
    assert_eq!(k.live_leases(), 0);
}

#[test]
fn shared_cooldown_orders_disjoint_channels_and_replays_refused_claims() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        keying: QuotaKeying::Global,
        ..POOLS[0]
    }];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 3),
        ..ROOT[0]
    }];
    for (x_first, quota, capacity, x_wins) in [
        (true, None, 1, true),
        (false, None, 1, false),
        (true, Some(1), 0, false),
        (true, Some(1), 1, true),
        (false, Some(2), 0, true),
        (false, Some(2), 1, false),
    ] {
        let group = Some(CooldownGroupId(0));
        let actions = [
            ActionDef {
                cooldown_group: group,
                cooldown_ticks: TickDelta(5),
                ..action(0, 0, 1, 1, None)
            },
            action(
                1,
                0,
                if x_first { 4 } else { 2 },
                1,
                (quota == Some(1)).then_some(POOL),
            ),
            ActionDef {
                cooldown_group: group,
                ..action(2, 1, 3, 2, (quota == Some(2)).then_some(POOL))
            },
        ];
        let brain = CompiledBrain::bind(BrainSpec {
            num_channels: 2,
            num_cooldown_groups: 1,
            quota_pools: &pools,
            actions: &actions,
            scope_actions: &IDS[..3],
            ..spec(&scopes, &[])
        })
        .unwrap();
        let mut k = kernel(&brain, capacity);
        k.push_external_proposal(proposal(actions[0])).unwrap();
        tick(&mut k, 0, 0, &EMPTY);
        k.push_external_proposals(&[proposal(actions[1]), proposal(actions[2])])
            .unwrap();
        let report = tick(&mut k, 1, 0, &EMPTY);
        assert_eq!(report.quotas_denied, u32::from(capacity == 0));
        assert_eq!(
            k.active_execution(AGENT, ChannelId(0)).unwrap().action,
            IDS[usize::from(x_wins)]
        );
        assert_eq!(
            k.active_execution(AGENT, ChannelId(1)).map(|e| e.action),
            (!x_wins).then_some(IDS[2])
        );
        assert_eq!(
            k.agent_cooldown(AGENT, IDS[2]),
            Some(Tick(if x_wins { 6 } else { 0 }))
        );
    }
}

#[test]
fn mixed_lease_pressure_ages_only_the_blocking_pool() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [dual()];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        quota_pools: &POOLS,
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 2);
    k.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
    request(&mut k, 1, 1, 10);
    request(&mut k, 2, 1, 20);
    tick(&mut k, 0, 0, &EMPTY);
    assert_eq!(k.agent_waiting_age(AgentId(2), POOL), Some(0));
    assert_eq!(k.agent_waiting_age(AgentId(2), CELL_POOL), Some(1));
}

#[test]
fn historical_enter_checks_secondary_pool_after_despawn() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [dual()];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        quota_pools: &POOLS,
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 2);
    request(&mut k, 1, 1, 10);
    tick(&mut k, 0, 0, &EMPTY);
    k.despawn_agent(AGENT).unwrap();
    let mut snap = k.alloc_snapshot();
    k.capture(&mut snap).unwrap();
    k.restore(&snap).unwrap();
    let IntentEvent::Enter(slot, _) = &mut snap.committed_events[0] else {
        panic!()
    };
    slot.target = TargetKey::Entity(10);
    snap.canonical_digest = Some(snap.compute_canonical_digest());
    assert_eq!(k.restore(&snap), Err(KrisixError::RestoreFailed));
}
