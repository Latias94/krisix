use super::*;
use crate::{
    brain::QuotaPoolDef,
    pipeline::TickCommitReport,
    wire_codec::{decode_core_checkpoint_into, encode_core_checkpoint_owned},
};

const AGENT: AgentId = AgentId(1);
const POOL: PoolId = PoolId(0);
const ROOT: [ScopeDef; 1] = [ScopeDef {
    actions: IndexRange::new(0, 1),
    ..scope(0, 0, 0)
}];
const IDS: [ActionId; 4] = [ActionId(0), ActionId(1), ActionId(2), ActionId(3)];

struct World<'a>(&'a [Candidate]);
impl WorldView for World<'_> {
    fn read_input(
        &self,
        _: AgentId,
        _: TargetKey,
        _: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        Ok(NormalizedScore::ONE)
    }
    fn gather_candidates(&self, _: AgentId, _: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(self.0)
    }
}
const EMPTY: World<'static> = World(&[]);

fn action(id: u16, channel: u8, priority: u16, mask: u32, quota_pool: Option<PoolId>) -> ActionDef {
    ActionDef {
        id: ActionId(id),
        channel: ChannelId(channel),
        priority,
        resources: ResourceMask(mask),
        targeted: false,
        aggregation: Aggregation::Product,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::new(0, 0),
        min_commit_ticks: TickDelta(0),
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_pool,
        quota_lease_ticks: TickDelta(if quota_pool.is_some() { 5 } else { 0 }),
        delivery: ActionDeliveryPolicy::Continuous,
    }
}
fn proposal(a: ActionDef) -> ActionProposal {
    ActionProposal {
        agent: AGENT,
        action: a.id,
        channel: a.channel,
        priority: a.priority,
        resources: a.resources,
        quota_pool: a.quota_pool,
        quota_lease_ticks: a.quota_lease_ticks,
        utility: UtilityValue::ONE,
        ..ActionProposal::default()
    }
}
fn kernel<'a>(brain: &'a CompiledBrain<'a>, leases: usize) -> Kernel<'a, 'static> {
    let mut k = Kernel::new_owned(brain, KernelConfig::for_brain(brain, 4, leases)).unwrap();
    k.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    k
}
fn tick(k: &mut Kernel<'_, '_>, time: u64, budget: u32, world: &World<'_>) -> TickCommitReport {
    let mut batch = k.alloc_batch_output(false);
    k.tick_all(
        world,
        Tick(time),
        budget,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut NoopTrace,
        None,
    )
    .unwrap()
}

#[test]
fn quota_denials_unblock_same_channel_fallback_and_sibling_renewal() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [
        QuotaPoolDef {
            id: POOL,
            capacity: 1,
            keyed_by_target_slot: false,
        },
        QuotaPoolDef {
            id: PoolId(1),
            capacity: 1,
            keyed_by_target_slot: false,
        },
    ];
    let actions = [
        action(0, 0, 20, 1, Some(POOL)),
        action(1, 0, 10, 2, None),
        action(2, 1, 5, 1, Some(PoolId(1))),
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 3),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 2,
        quota_pools: &pools,
        actions: &actions,
        scope_actions: &IDS[..3],
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 2);
    k.spawn_agent(AgentId(2), PhaseSlot(0)).unwrap();
    k.push_external_proposal(ActionProposal {
        agent: AgentId(2),
        ..proposal(actions[0])
    })
    .unwrap();
    k.push_external_proposal(proposal(actions[2])).unwrap();
    tick(&mut k, 0, 0, &EMPTY);
    let sibling = k.active_execution(AGENT, ChannelId(1)).unwrap();
    for &a in actions.iter().rev() {
        k.push_external_proposal(proposal(a)).unwrap();
    }
    let plan = k
        .plan_tick(&EMPTY, Tick(1), 0, &mut NoopTrace, None)
        .unwrap();
    let prep = k.prepare_commit(&plan, &[]).unwrap();
    let verdict = k
        .prepared_verdict(&prep, AGENT, ChannelId(0))
        .unwrap()
        .unwrap();
    assert!(verdict.accepted);
    assert_eq!(verdict.action, ActionId(1));
    let report = k.publish_commit(prep, &[], &mut NoopTrace, None);
    assert_eq!((report.quotas_denied, report.quotas_renewed), (1, 1));
    assert_eq!(k.active_execution(AGENT, ChannelId(1)), Some(sibling));
    assert!(
        k.active_leases()
            .any(|l| l.lease_id == sibling.lease_id && l.expires_at == Tick(6))
    );
    assert_eq!(k.agent_waiting_age(AGENT, POOL), Some(1));
}

#[test]
fn pool_age_changes_once_per_agent_and_ignores_renewals() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keyed_by_target_slot: false,
    }];
    let actions = [
        action(0, 0, 1, 0, Some(POOL)),
        action(1, 1, 2, 0, Some(POOL)),
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 2),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 2,
        quota_pools: &pools,
        actions: &actions,
        scope_actions: &IDS[..2],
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
    let contested = tick(&mut k, 1, 2, &EMPTY);
    assert_eq!((contested.quotas_denied, contested.quotas_renewed), (3, 1));
    assert_eq!(k.agent_waiting_age(AGENT, POOL), Some(1));
    k.despawn_agent(AgentId(2)).unwrap();
    let mixed = tick(&mut k, 2, 1, &EMPTY);
    assert_eq!((mixed.quotas_granted, mixed.quotas_denied), (1, 1));
    assert_eq!(k.agent_waiting_age(AGENT, POOL), Some(1));
    let renewed = tick(&mut k, 3, 1, &EMPTY);
    assert_eq!((renewed.quotas_renewed, renewed.quotas_denied), (1, 1));
    assert_eq!(k.agent_waiting_age(AGENT, POOL), Some(2));
}

#[test]
fn slot_pool_filters_entities_and_cooldown_forbids_retargeting() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keyed_by_target_slot: true,
    }];
    let actions = [ActionDef {
        targeted: true,
        cooldown_ticks: TickDelta(4),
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
    let original = TargetKey::Slot(SlotId(2));
    let other = TargetKey::Slot(SlotId(1));
    let world = World(&[
        Candidate {
            target: TargetKey::Entity(1),
        },
        Candidate { target: original },
    ]);
    tick(&mut k, 0, 1, &world);
    let exec = k.active_execution(AGENT, ChannelId(0)).unwrap();
    assert_eq!(exec.target, original);
    k.push_external_proposal(ActionProposal {
        target: other,
        is_incumbent: true,
        ..proposal(actions[0])
    })
    .unwrap();
    tick(&mut k, 1, 1, &World(&[Candidate { target: other }]));
    assert_eq!(k.active_execution(AGENT, ChannelId(0)), Some(exec));
    assert_eq!(tick(&mut k, 2, 1, &world).quotas_renewed, 1);
}

#[test]
fn sleep_wake_despawn_and_saturating_exit() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [ActionDef {
        cooldown_ticks: TickDelta(10),
        ..action(0, 0, 1, 0, None)
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    k.set_agent_sleep(AGENT, true).unwrap();
    let inv = AgentInvalidation {
        agent: AGENT,
        channel: Some(ChannelId(1)),
    };
    assert_eq!(k.push_invalidation(inv), Err(KrisixError::InvalidInput));
    k.push_external_proposal(proposal(actions[0])).unwrap();
    tick(&mut k, 0, 0, &EMPTY);
    assert!(k.committed_slots().is_empty());
    let event = AgentEvent {
        agent: AGENT,
        event_code: 42,
    };
    k.push_event(event).unwrap();
    k.push_external_proposal(proposal(actions[0])).unwrap();
    tick(&mut k, 1, 0, &EMPTY);
    assert_eq!(k.is_agent_sleeping(AGENT), Some(false));
    let key = k.committed_slots()[0].key;
    k.push_event(event).unwrap();
    k.push_invalidation(AgentInvalidation {
        channel: None,
        ..inv
    })
    .unwrap();
    k.push_extension_mandatory(ExtensionMandatoryItem {
        agent: AGENT,
        tag: 0,
    })
    .unwrap();
    k.push_external_proposal(proposal(actions[0])).unwrap();
    k.push_feedback(ActionFeedback {
        key,
        status: TaskStatus::Failure,
    })
    .unwrap();
    k.despawn_agent(AGENT).unwrap();
    assert!(k.committed_slots().is_empty());
    assert_eq!(
        k.pending_events_len()
            + k.pending_invalidations_len()
            + k.pending_extension_mandatory_len()
            + k.pending_external_proposals_len(),
        0
    );
    k.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    assert_eq!(tick(&mut k, 2, 1, &EMPTY).stale_feedback_count, 1);
    k.push_invalidation(AgentInvalidation {
        channel: None,
        ..inv
    })
    .unwrap();
    tick(&mut k, u64::MAX - 1, 1, &EMPTY);
    assert_eq!(k.agent_cooldown(AGENT, ActionId(0)), Some(Tick(u64::MAX)));
    assert!(k.committed_slots().is_empty());
    assert_eq!(
        k.plan_tick(&EMPTY, Tick(u64::MAX), 1, &mut NoopTrace, None),
        Err(KrisixError::InvalidInput)
    );
}

#[test]
fn checkpoint_roundtrip_and_config_binding() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [action(0, 0, 1, 0, None)];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 2);
    k.push_external_proposal(proposal(actions[0])).unwrap();
    let mut snap = k.alloc_snapshot().unwrap();
    k.capture_snapshot(&mut snap).unwrap();
    let bytes = encode_core_checkpoint_owned(&snap).unwrap();
    decode_core_checkpoint_into(&bytes, &WireLimits::default(), &mut snap).unwrap();
    let mut peer = kernel(&brain, 2);
    peer.restore_snapshot(&snap).unwrap();
    assert_eq!(peer.canonical_digest(), k.canonical_digest());
    for change_leases in [false, true] {
        let mut config = k.config();
        if change_leases {
            config.max_leases += 1;
        } else {
            config.mandatory.max_feedback += 1;
        }
        let mut other = Kernel::new_owned(&brain, config).unwrap();
        other.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
        other.push_external_proposal(proposal(actions[0])).unwrap();
        assert_ne!(k.canonical_digest(), other.canonical_digest());
        assert_eq!(
            other.prepare_restore(&snap).unwrap_err(),
            KrisixError::RestoreFailed
        );
    }
}

#[test]
#[should_panic(expected = "assertion")]
fn restore_token_is_kernel_specific() {
    let _guard = DeterministicFpGuard::enter();
    let scopes = [scope(0, 0, 0)];
    let brain = CompiledBrain::bind(spec(&scopes, &[])).unwrap();
    let k = kernel(&brain, 0);
    let mut peer = kernel(&brain, 0);
    let mut snap = k.alloc_snapshot().unwrap();
    k.capture_snapshot(&mut snap).unwrap();
    let prepared = k.prepare_restore(&snap).unwrap();
    peer.publish_restore(prepared);
}

#[derive(Default)]
struct Trace(alloc::vec::Vec<StageId>);
impl TraceSink for Trace {
    fn is_enabled(&self) -> bool {
        true
    }
    fn record(&mut self, event: TraceEvent) {
        self.0.push(event.stage_id);
    }
}

#[test]
fn publish_alone_emits_observations_and_filters_foreign_batches() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [action(0, 0, 1, 0, None)];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    let mut peer = kernel(&brain, 0);
    let mut trace = Trace::default();
    let mut entries = [StageDigestEntry {
        step_index: 0,
        stage_id: StageId::FreezeValidate,
        digest: [0; 32],
    }; 7];
    let mut digests = StageDigestBuffer::new(&mut entries);
    let plan = k
        .plan_tick(&EMPTY, Tick(0), 1, &mut trace, Some(&mut digests))
        .unwrap();
    let other = peer
        .plan_tick(&EMPTY, Tick(0), 1, &mut trace, Some(&mut digests))
        .unwrap();
    let run = |k: &Kernel<'_, '_>, plan: &TickPlan, out: &mut BatchOutput<'_>| {
        k.run_batch(plan, 0..1, &EMPTY, SimdMode::Auto, ScoringMode::Pruned, out)
    };
    let mut bad = BatchOutput::new_owned(0, 0, true);
    assert_eq!(run(&k, &plan, &mut bad), Err(KrisixError::CapacityExceeded));
    assert_eq!(
        k.prepare_commit(&plan, &[bad]).unwrap_err(),
        KrisixError::InvalidInput
    );
    let mut foreign = peer.alloc_batch_output(true);
    run(&peer, &other, &mut foreign).unwrap();
    assert_eq!(
        k.prepare_commit(&plan, core::slice::from_ref(&foreign))
            .unwrap_err(),
        KrisixError::InvalidInput
    );
    let mut batch = k.alloc_batch_output(true);
    assert_eq!(run(&k, &other, &mut batch), Err(KrisixError::InvalidInput));
    run(&k, &plan, &mut batch).unwrap();
    assert_eq!(
        k.prepare_commit(&other, core::slice::from_ref(&batch))
            .unwrap_err(),
        KrisixError::InvalidInput
    );
    let stale = k
        .prepare_commit(&plan, core::slice::from_ref(&batch))
        .unwrap();
    assert!(peer.prepared_verdicts(&stale).is_err());
    k.clear_pending_external_proposals();
    assert!(k.prepared_verdicts(&stale).is_err());
    let prepared = k
        .prepare_commit(&plan, core::slice::from_ref(&batch))
        .unwrap();
    assert!(trace.0.is_empty() && digests.as_slice().is_empty());
    k.publish_commit(prepared, &[foreign, batch], &mut trace, Some(&mut digests));
    assert_eq!(
        trace.0,
        [
            StageId::MandatoryInvalidations,
            StageId::ReadOnlyProposals,
            StageId::AtomicCommit
        ]
    );
    assert_eq!(digests.as_slice().len(), 7);
    assert_eq!(digests.dropped(), 0);
    for (i, e) in digests.as_slice().iter().enumerate() {
        assert_eq!(e.stage_id.as_u8(), i as u8);
    }
}

#[test]
fn event_survives_always_hop_and_conditional_cannot_shadow_settlement() {
    let _guard = DeterministicFpGuard::enter();
    let scopes = [
        scope(0, 0, 1),
        scope(1, 1, 1),
        scope(2, 2, 1),
        scope(3, 3, 2),
        scope(4, 5, 0),
    ];
    let condition = TransitionTrigger::OnInputThreshold {
        input: InputKey(0),
        op: CompareOp::Ge,
        threshold: NormalizedScore::ONE,
    };
    let edges = [
        edge(0, 1),
        TransitionDef {
            trigger: TransitionTrigger::OnEvent(7),
            ..edge(1, 2)
        },
        TransitionDef {
            trigger: condition,
            ..edge(2, 3)
        },
        TransitionDef {
            trigger: condition,
            priority: 1,
            ..edge(3, 0)
        },
        edge(3, 4),
    ];
    let brain = CompiledBrain::bind(spec(&scopes, &edges)).unwrap();
    let mut k = kernel(&brain, 0);
    k.push_event(AgentEvent {
        agent: AGENT,
        event_code: 7,
    })
    .unwrap();
    tick(&mut k, 0, 0, &EMPTY);
    assert_eq!(k.agent_scope(AGENT), Some((ScopeId(4), ActivationId(5))));
}

#[test]
fn completion_settles_before_a_higher_priority_event() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [action(0, 0, 1, 0, None)];
    let scopes = [
        ScopeDef {
            actions: IndexRange::new(0, 1),
            ..scope(0, 0, 1)
        },
        scope(1, 1, 2),
        scope(2, 3, 0),
        scope(3, 3, 0),
    ];
    let edges = [
        TransitionDef {
            trigger: TransitionTrigger::OnCompletion {
                channel: ChannelId(0),
                action: None,
                status: CompletionMatch::Success,
            },
            ..edge(0, 1)
        },
        edge(1, 2),
        TransitionDef {
            trigger: TransitionTrigger::OnEvent(7),
            priority: 10,
            ..edge(1, 3)
        },
    ];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&scopes, &edges)
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    tick(&mut k, 0, 1, &EMPTY);
    k.push_feedback(ActionFeedback {
        key: k.committed_slots()[0].key,
        status: TaskStatus::Success,
    })
    .unwrap();
    k.push_event(AgentEvent {
        agent: AGENT,
        event_code: 7,
    })
    .unwrap();
    tick(&mut k, 1, 0, &EMPTY);
    assert_eq!(k.agent_scope(AGENT), Some((ScopeId(2), ActivationId(3))));
}

#[test]
fn external_incumbent_claim_is_derived_from_the_live_pair() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [action(0, 0, 1, 0, None), action(1, 0, 1, 0, None)];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 2),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..2],
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    k.push_external_proposal(proposal(actions[1])).unwrap();
    tick(&mut k, 0, 0, &EMPTY);
    let original = k.active_execution(AGENT, ChannelId(0)).unwrap();
    k.push_external_proposal(ActionProposal {
        is_incumbent: true,
        ..proposal(actions[0])
    })
    .unwrap();
    k.push_external_proposal(proposal(actions[1])).unwrap();
    assert_eq!(tick(&mut k, 1, 0, &EMPTY).event_count, 0);
    assert_eq!(k.active_execution(AGENT, ChannelId(0)), Some(original));
}

#[test]
fn prepared_verdict_exposes_exact_feedback_key_for_new_and_renewed_winners() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [action(0, 0, 1, 0, None)];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 1),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    let mut batch = k.alloc_batch_output(false);
    let mut trace = NoopTrace;

    // Tick 0: fresh execution gets pre-assigned key matching published active_execution.
    let plan0 = k.plan_tick(&EMPTY, Tick(0), 1, &mut trace, None).unwrap();
    k.run_batch(
        &plan0,
        0..plan0.work_count,
        &EMPTY,
        SimdMode::Scalar4,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    let prep0 = k.prepare_commit(&plan0, &[batch]).unwrap();
    let verdict0 = k
        .prepared_verdict(&prep0, AGENT, ChannelId(0))
        .unwrap()
        .unwrap();
    assert!(verdict0.accepted && !verdict0.is_same_pair_renewal);
    let key0 = verdict0
        .feedback_key
        .expect("accepted winner has pre-assigned key");
    let mut batch_holder = k.alloc_batch_output(false);
    let _ = k.publish_commit(prep0, &[], &mut trace, None);
    let live0 = k.active_execution(AGENT, ChannelId(0)).unwrap();
    assert_eq!(key0, live0.feedback_key(AGENT, ChannelId(0)));

    // Tick 1: same-pair renewal exposes the exact incumbent FeedbackKey.
    let plan1 = k.plan_tick(&EMPTY, Tick(1), 1, &mut trace, None).unwrap();
    k.run_batch(
        &plan1,
        0..plan1.work_count,
        &EMPTY,
        SimdMode::Scalar4,
        ScoringMode::Pruned,
        &mut batch_holder,
    )
    .unwrap();
    let prep1 = k.prepare_commit(&plan1, &[batch_holder]).unwrap();
    let verdict1 = k
        .prepared_verdict(&prep1, AGENT, ChannelId(0))
        .unwrap()
        .unwrap();
    assert!(verdict1.accepted && verdict1.is_same_pair_renewal);
    assert_eq!(verdict1.feedback_key, Some(key0));
    let _ = k.publish_commit(prep1, &[], &mut trace, None);
    assert_eq!(
        k.active_execution(AGENT, ChannelId(0))
            .unwrap()
            .feedback_key(AGENT, ChannelId(0)),
        key0
    );
}

#[test]
fn legal_queued_events_above_sixteen_never_wedge_kernel() {
    let _guard = DeterministicFpGuard::enter();
    let scopes = [scope(0, 0, 1), scope(1, 1, 1)];
    let edges = [
        TransitionDef {
            trigger: TransitionTrigger::OnEvent(9),
            priority: 10,
            ..edge(0, 1)
        },
        TransitionDef {
            trigger: TransitionTrigger::OnEvent(9),
            priority: 10,
            ..edge(1, 0)
        },
    ];
    let brain = CompiledBrain::bind(spec(&scopes, &edges)).unwrap();
    let mut cfg = KernelConfig::for_brain(&brain, 2, 2);
    cfg.mandatory.max_events_and_invalidations = 25;
    let mut k = Kernel::new_owned(&brain, cfg).unwrap();
    k.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    for _ in 0..25 {
        k.push_event(AgentEvent {
            agent: AGENT,
            event_code: 9,
        })
        .unwrap();
    }
    tick(&mut k, 0, 0, &EMPTY);
    // 25 alternating ping-pong transitions: 0 -> 1 -> 0 ... -> 1, activation advances by 25.
    assert_eq!(k.agent_scope(AGENT), Some((ScopeId(1), ActivationId(26))));
    assert_eq!(k.pending_events_len(), 0);
}

#[test]
fn per_agent_arbitration_sort_matches_global_order_across_four_channels_and_reversed_batches() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [
        ActionDef {
            weight: UtilityValue::try_new(0.4).unwrap(),
            ..action(0, 0, 1, 0, None)
        },
        ActionDef {
            weight: UtilityValue::try_new(1.2).unwrap(),
            ..action(1, 1, 4, 0, None)
        },
        ActionDef {
            weight: UtilityValue::try_new(0.9).unwrap(),
            ..action(2, 2, 2, 0, None)
        },
        ActionDef {
            weight: UtilityValue::try_new(1.5).unwrap(),
            ..action(3, 3, 3, 0, None)
        },
    ];
    let scope_actions = [ActionId(0), ActionId(1), ActionId(2), ActionId(3)];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 4),
        ..scope(0, 0, 0)
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 4,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: &scopes,
        scope_actions: &scope_actions,
        actions: &actions,
        considerations: &[],
        lut_table: &[],
        transitions: &[],
        slot_writes: &[],
        transient_slots: &[],
        persistent_slots: &[],
        quota_pools: &[],
    })
    .unwrap();

    let run_case = |reverse_batches: bool, add_out_of_order_external: bool| {
        let mut cfg = KernelConfig::uniform(12, 32);
        cfg.max_external_proposals = 16;
        let mut k = Kernel::new_owned(&brain, cfg).unwrap();
        for id in 1..=12u64 {
            k.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
        }
        if add_out_of_order_external {
            for &aid in &[10u64, 2, 7] {
                k.push_external_proposal(ActionProposal {
                    agent: AgentId(aid),
                    channel: ChannelId(0),
                    action: ActionId(0),
                    target: TargetKey::None,
                    priority: 1,
                    resources: ResourceMask(0),
                    utility: UtilityValue::try_new(2.0).unwrap(),
                    is_incumbent: false,
                    quota_pool: None,
                    quota_lease_ticks: TickDelta(0),
                })
                .unwrap();
            }
        }
        let mut trace = NoopTrace;
        let plan = k.plan_tick(&EMPTY, Tick(0), 12, &mut trace, None).unwrap();
        let mut batches = [
            k.alloc_batch_output(false),
            k.alloc_batch_output(false),
            k.alloc_batch_output(false),
        ];
        for (wi, batch) in batches.iter_mut().enumerate() {
            k.run_batch(
                &plan,
                plan.worker_range(wi, 3),
                &EMPTY,
                SimdMode::Auto,
                ScoringMode::Pruned,
                batch,
            )
            .unwrap();
        }
        if reverse_batches {
            batches.reverse();
        }
        let prepared = k.prepare_commit(&plan, &batches).unwrap();
        let _ = k.publish_commit(prepared, &batches, &mut trace, None);
        (
            k.canonical_digest(),
            k.committed_slots().to_vec(),
            k.committed_events().to_vec(),
        )
    };

    let (d_ord, s_ord, e_ord) = run_case(false, false);
    let (d_rev, s_rev, e_rev) = run_case(true, false);
    assert_eq!(d_ord, d_rev);
    assert_eq!(s_ord, s_rev);
    assert_eq!(e_ord, e_rev);
    assert_eq!(s_ord.len(), 12 * 4);

    let (d_ext_ord, s_ext_ord, e_ext_ord) = run_case(false, true);
    let (d_ext_rev, s_ext_rev, e_ext_rev) = run_case(true, true);
    assert_eq!(d_ext_ord, d_ext_rev);
    assert_eq!(s_ext_ord, s_ext_rev);
    assert_eq!(e_ext_ord, e_ext_rev);
}

#[test]
fn shared_arc_kernel_is_static_and_bit_exact_with_borrowed() {
    extern crate alloc;
    use alloc::sync::Arc;

    let _guard = DeterministicFpGuard::enter();
    let actions = [action(0, 0, 10, 0b01, None), action(1, 1, 5, 0b10, None)];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 2),
        ..ROOT[0]
    }];
    let brain = Arc::new(
        CompiledBrain::bind_owned(crate::brain::OwnedBrainSpec {
            num_channels: 2,
            root_scope: ScopeId(0),
            default_cadence_period: 1,
            scopes: scopes.into(),
            scope_actions: IDS[..2].into(),
            actions: actions.into(),
            considerations: [].into(),
            lut_table: [].into(),
            transitions: [].into(),
            slot_writes: [].into(),
            transient_slots: [].into(),
            persistent_slots: [].into(),
            quota_pools: [].into(),
        })
        .unwrap(),
    );
    let cfg = KernelConfig::for_brain(&brain, 4, 4);
    let mut borrowed = Kernel::new_owned(&brain, cfg).unwrap();
    let mut shared: Kernel<'static, 'static> = Kernel::new_shared(Arc::clone(&brain), cfg).unwrap();
    assert_eq!(shared.brain().hash(), brain.hash());

    borrowed.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    shared.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    tick(&mut borrowed, 0, 4, &EMPTY);
    tick(&mut shared, 0, 4, &EMPTY);

    assert_eq!(borrowed.canonical_digest(), shared.canonical_digest());
    assert_eq!(borrowed.committed_slots(), shared.committed_slots());
    assert_eq!(borrowed.committed_events(), shared.committed_events());

    let mut snap = shared.alloc_snapshot().unwrap();
    shared.capture_snapshot(&mut snap).unwrap();
    assert_eq!(snap.canonical_digest(), borrowed.canonical_digest());
}

#[test]
fn set_agent_cadence_updates_lod_and_preserves_state() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [action(0, 0, 10, 0, None)];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 1,
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 1);
    assert_eq!(k.agent_cadence_period(AGENT), Some(1));
    assert_eq!(k.agent_cadence_period(AgentId(99)), None);
    assert_eq!(
        k.set_agent_cadence(AGENT, 0),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(
        k.set_agent_cadence(AgentId(99), 4),
        Err(KrisixError::InvalidInput)
    );

    // Run tick 0 to install an execution, then lower LOD to period 4.
    tick(&mut k, 0, 4, &EMPTY);
    let exec_before = k.active_execution(AGENT, ChannelId(0)).unwrap();
    k.set_agent_cadence(AGENT, 4).unwrap();
    assert_eq!(k.agent_cadence_period(AGENT), Some(4));
    assert_eq!(k.active_execution(AGENT, ChannelId(0)), Some(exec_before));

    // Tick 1..=3 do not match `phase_slot(0) % 4 == 0`; tick 4 evaluates again.
    for t in 1..=3 {
        let rep = tick(&mut k, t, 4, &EMPTY);
        assert_eq!(
            rep.optional_count, 0,
            "tick {t} should skip cadence=4 agent"
        );
    }
    let rep4 = tick(&mut k, 4, 4, &EMPTY);
    assert_eq!(rep4.optional_count, 1);

    // Promote back to period 1 and verify tick 5 evaluates immediately.
    k.set_agent_cadence(AGENT, 1).unwrap();
    assert_eq!(k.agent_cadence_period(AGENT), Some(1));
    let rep5 = tick(&mut k, 5, 4, &EMPTY);
    assert_eq!(rep5.optional_count, 1);
}

#[test]
fn prepared_exit_reports_stage1_cross_channel_preemption_and_renewal() {
    let _guard = DeterministicFpGuard::enter();
    struct SelectiveWorld;
    impl WorldView for SelectiveWorld {
        fn read_input(
            &self,
            _: AgentId,
            _: TargetKey,
            input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            Ok(if input == InputKey(99) {
                NormalizedScore::ZERO
            } else {
                NormalizedScore::ONE
            })
        }
    }

    let considerations = [crate::brain::ConsiderationDef {
        source: InputSource::Agent(InputKey(99)),
        domain_min: NormalizedScore::ZERO,
        domain_max: NormalizedScore::ONE,
        curve: ResponseCurve::identity(),
    }];
    let mut ch0_timed = action(0, 0, 10, 0b01, None);
    ch0_timed.max_duration_ticks = Some(TickDelta(2));
    let mut ch1_conflict = action(1, 1, 20, 0b01, None);
    ch1_conflict.considerations = IndexRange::new(0, 1);
    let ch1_low = action(2, 1, 5, 0b10, None);
    let actions = [ch0_timed, ch1_conflict, ch1_low];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 3),
        ..ROOT[0]
    }];
    let scope_actions = [ActionId(0), ActionId(1), ActionId(2)];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 2,
        actions: &actions,
        considerations: &considerations,
        scope_actions: &scope_actions,
        ..spec(&scopes, &[])
    })
    .unwrap();

    // 1. Start ch0_timed (mask 0b01, max_duration=2) and ch1_low (mask 0b10) on tick 0.
    let mut k = kernel(&brain, 2);
    let mut batch = k.alloc_batch_output(false);
    let mut trace = NoopTrace;
    k.tick_all(
        &SelectiveWorld,
        Tick(0),
        4,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )
    .unwrap();
    let key0 = k
        .active_execution(AGENT, ChannelId(0))
        .unwrap()
        .feedback_key(AGENT, ChannelId(0));
    let key1 = k
        .active_execution(AGENT, ChannelId(1))
        .unwrap()
        .feedback_key(AGENT, ChannelId(1));

    // 2. Tick 1: same-pair renewal -> `prepared_exit` returns `Ok(None)` for both live keys.
    let plan1 = k
        .plan_tick(&SelectiveWorld, Tick(1), 4, &mut trace, None)
        .unwrap();
    batch.clear(false);
    k.run_batch(
        &plan1,
        0..plan1.work_count,
        &SelectiveWorld,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    let pk1 = k
        .prepare_commit(&plan1, core::slice::from_ref(&batch))
        .unwrap();
    assert_eq!(k.prepared_exit(&pk1, key0).unwrap(), None);
    assert_eq!(k.prepared_exit(&pk1, key1).unwrap(), None);

    // 3. Cross-channel `ResourceMask` preemption: inject ch1_conflict (prio 20, mask 0b01) on ch1
    //    which preempts BOTH ch0_timed (via mask 0b01) and ch1_low (same channel) BEFORE publish!
    k.push_external_proposal(proposal(ch1_conflict)).unwrap();
    let pk1_preempt = k
        .prepare_commit(&plan1, core::slice::from_ref(&batch))
        .unwrap();
    assert_eq!(
        k.prepared_exit(&pk1_preempt, key0).unwrap(),
        Some(ExitReason::Preempted)
    );
    assert_eq!(
        k.prepared_exit(&pk1_preempt, key1).unwrap(),
        Some(ExitReason::Preempted)
    );
    // Stale prepared commit token is rejected.
    assert_eq!(k.prepared_exit(&pk1, key0), Err(KrisixError::InvalidInput));
    // Abandon the external proposal and publish the normal renewal on tick 1 instead.
    k.clear_pending_external_proposals();
    let pk1_clean = k
        .prepare_commit(&plan1, core::slice::from_ref(&batch))
        .unwrap();
    let _ = k.publish_commit(pk1_clean, core::slice::from_ref(&batch), &mut trace, None);

    // 4. Tick 2: `ch0_timed` hits Stage 1 `max_duration_ticks` timeout, and `key1` receives
    //    Stage 0 `TaskStatus::Success` feedback — both observed via `prepared_exit` before publish!
    k.push_feedback(ActionFeedback {
        key: key1,
        status: TaskStatus::Success,
    })
    .unwrap();
    let plan2 = k
        .plan_tick(&SelectiveWorld, Tick(2), 0, &mut trace, None)
        .unwrap();
    batch.clear(false);
    k.run_batch(
        &plan2,
        0..plan2.work_count,
        &SelectiveWorld,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
    )
    .unwrap();
    let pk2 = k
        .prepare_commit(&plan2, core::slice::from_ref(&batch))
        .unwrap();
    assert_eq!(
        k.prepared_exit(&pk2, key0).unwrap(),
        Some(ExitReason::Invalidated)
    );
    assert_eq!(
        k.prepared_exit(&pk2, key1).unwrap(),
        Some(ExitReason::Success)
    );
    let _ = k.publish_commit(pk2, core::slice::from_ref(&batch), &mut trace, None);
    assert!(
        k.committed_events()
            .contains(&IntentEvent::Exit(key0, ExitReason::Invalidated))
    );
    assert!(
        k.committed_events()
            .contains(&IntentEvent::Exit(key1, ExitReason::Success))
    );
}

mod delta;
mod quota_scale;
