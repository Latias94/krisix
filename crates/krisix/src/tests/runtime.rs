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
    let candidates = [
        Candidate {
            target: TargetKey::Entity(1),
        },
        Candidate { target: original },
    ];
    let world = World(&candidates);
    tick(&mut k, 0, 1, &world);
    let exec = k.active_execution(AGENT, ChannelId(0)).unwrap();
    assert_eq!(exec.target, original);
    k.push_external_proposal(ActionProposal {
        target: other,
        is_incumbent: true,
        ..proposal(actions[0])
    })
    .unwrap();
    let other_candidates = [Candidate { target: other }];
    tick(&mut k, 1, 1, &World(&other_candidates));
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

#[test]
fn pre_and_post_trigger_always_chains_reset_hop_budget_and_reserve_capacity() {
    let _guard = DeterministicFpGuard::enter();
    // Case A: 9 Always edges S0->...->S9 + OnEvent(7) S9->S0 -> runs 9 + 1 + 9 = 19 staged transitions.
    let mut scopes = alloc::vec::Vec::new();
    let mut edges = alloc::vec::Vec::new();
    for i in 0u16..10 {
        scopes.push(ScopeDef {
            transitions: IndexRange::new(i as u32, 1),
            ..scope(i, 0, 0)
        });
        if i < 9 {
            edges.push(edge(i, i + 1));
        } else {
            edges.push(TransitionDef {
                trigger: TransitionTrigger::OnEvent(7),
                ..edge(9, 0)
            });
        }
    }
    let brain = CompiledBrain::bind(spec(&scopes, &edges)).unwrap();
    let mut k = kernel(&brain, 0);
    k.push_event(AgentEvent {
        agent: AGENT,
        event_code: 7,
    })
    .unwrap();
    tick(&mut k, 0, 0, &EMPTY);
    assert_eq!(k.agent_scope(AGENT), Some((ScopeId(9), ActivationId(20))));

    // Case B: 16 Always edges S0->...->S16 + OnInputThreshold S16->S0 + queued AgentEvent (has_event == false).
    let mut scopes_b = alloc::vec::Vec::new();
    let mut edges_b = alloc::vec::Vec::new();
    for i in 0u16..17 {
        scopes_b.push(ScopeDef {
            transitions: IndexRange::new(i as u32, 1),
            ..scope(i, 0, 0)
        });
        if i < 16 {
            edges_b.push(edge(i, i + 1));
        } else {
            edges_b.push(TransitionDef {
                trigger: TransitionTrigger::OnInputThreshold {
                    input: InputKey(0),
                    op: CompareOp::Ge,
                    threshold: NormalizedScore::ZERO,
                },
                ..edge(16, 0)
            });
        }
    }
    let brain_b = CompiledBrain::bind(spec(&scopes_b, &edges_b)).unwrap();
    let mut kb = kernel(&brain_b, 0);
    kb.push_event(AgentEvent {
        agent: AGENT,
        event_code: 99,
    })
    .unwrap();
    tick(&mut kb, 0, 0, &EMPTY);
    // Stage 1D runs 16 Always hops S0->S16; Stage 1G runs OnInputThreshold S16->S0 + 16 Always hops -> S16.
    assert_eq!(kb.agent_scope(AGENT), Some((ScopeId(16), ActivationId(34))));
}

#[test]
fn on_completion_rejects_mismatched_action_channel() {
    let _guard = DeterministicFpGuard::enter();
    let actions = [action(0, 1, 1, 0, None)];
    let scopes = [
        ScopeDef {
            actions: IndexRange::new(0, 1),
            transitions: IndexRange::new(0, 1),
            ..scope(0, 0, 0)
        },
        scope(1, 0, 0),
    ];
    let edges = [TransitionDef {
        trigger: TransitionTrigger::OnCompletion {
            channel: ChannelId(0),
            action: Some(ActionId(0)),
            status: CompletionMatch::Success,
        },
        ..edge(0, 1)
    }];
    let err = CompiledBrain::bind(BrainSpec {
        num_channels: 2,
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&scopes, &edges)
    })
    .unwrap_err();
    assert_eq!(err, KrisixError::InvalidBrain);
}

#[test]
fn recycled_snapshot_accepts_different_brain_with_matching_capacity() {
    let _guard = DeterministicFpGuard::enter();
    let acts_a = [action(0, 0, 1, 0, None)];
    let scopes_a = [ScopeDef {
        actions: IndexRange::new(0, 1),
        ..ROOT[0]
    }];
    let brain_a = CompiledBrain::bind(BrainSpec {
        num_channels: 1,
        actions: &acts_a,
        scope_actions: &IDS[..1],
        ..spec(&scopes_a, &[])
    })
    .unwrap();
    let acts_b = [action(0, 0, 1, 0, None)];
    let scopes_b = [ScopeDef {
        actions: IndexRange::new(0, 1),
        ..ROOT[0]
    }];
    let brain_b = CompiledBrain::bind(BrainSpec {
        num_channels: 2,
        actions: &acts_b,
        scope_actions: &IDS[..1],
        ..spec(&scopes_b, &[])
    })
    .unwrap();

    let mut kb = Kernel::new_owned(&brain_b, KernelConfig::for_brain(&brain_b, 4, 2)).unwrap();
    kb.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    tick(&mut kb, 0, 1, &EMPTY);
    let mut snap_b = kb.alloc_snapshot().unwrap();
    kb.capture_snapshot(&mut snap_b).unwrap();
    let mut wire = alloc::vec![0u8; 4096];
    let encoded_b = crate::wire_codec::encode_core_checkpoint(&snap_b, &mut wire)
        .unwrap()
        .to_vec();

    let mut ka = Kernel::new_owned(&brain_a, KernelConfig::for_brain(&brain_a, 4, 2)).unwrap();
    ka.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    // Allocate a slot sized for brain B, capture brain A into it, recycle it, then decode brain B into it.
    let mut shared_slot = kb.alloc_snapshot().unwrap();
    ka.capture_snapshot(&mut shared_slot).unwrap();
    shared_slot.mark_recycled();
    let view = crate::wire::EnvelopeView::parse_with_limits(
        &encoded_b,
        &crate::wire::WireLimits::default(),
    )
    .unwrap();
    let (_, payload) = view.section_entry(crate::wire::SectionKind::CORE).unwrap();
    crate::wire_codec::decode_snapshot_payload_into(payload, &mut shared_slot).unwrap();
    assert_eq!(shared_slot.canonical_digest(), snap_b.canonical_digest());
}

#[test]
fn snapshot_requirements_rejects_unrepresentable_layout() {
    let _guard = DeterministicFpGuard::enter();
    let scopes = [scope(0, 0, 0)];
    let brain = CompiledBrain::bind(spec(&scopes, &[])).unwrap();
    let err = crate::snapshot::SnapshotRequirements::compute(
        &brain,
        0,
        usize::MAX,
        MandatoryLimits::default(),
        0,
        0,
    )
    .unwrap_err();
    assert_eq!(err, KrisixError::CapacityExceeded);
}

#[test]
fn restore_rejects_out_of_scope_future_tick_expired_lease_and_mismatched_committed_event() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keyed_by_target_slot: false,
    }];
    let actions = [ActionDef {
        delivery: ActionDeliveryPolicy::DeferredUntilSettlement,
        max_duration_ticks: Some(TickDelta(2)),
        ..action(0, 0, 1, 0, Some(POOL))
    }];
    let scopes = [
        ScopeDef {
            actions: IndexRange::new(0, 1),
            ..scope(0, 0, 0)
        },
        scope(1, 0, 0),
    ];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        quota_pools: &pools,
        scope_actions: &IDS[..1],
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 2);
    tick(&mut k, 0, 1, &EMPTY);
    let mut base = k.alloc_snapshot().unwrap();
    k.capture_snapshot(&mut base).unwrap();

    // Helper: recompute canonical_digest on a tampered snapshot so only semantic checks can reject it.
    let recompute = |k: &Kernel<'_, '_>, s: &mut crate::snapshot::KrisixSnapshot<'_>| {
        let mut h = crate::snapshot::CanonicalHasher::new(b"kernel.state.v1");
        let mut cfg_h = crate::snapshot::CanonicalHasher::new(b"kernel.config.v1");
        cfg_h.update(&s.max_leases.to_le_bytes());
        cfg_h.update(&s.mandatory.max_feedback.to_le_bytes());
        cfg_h.update(&s.mandatory.max_events_and_invalidations.to_le_bytes());
        cfg_h.update(&s.mandatory.max_due_deadlines.to_le_bytes());
        cfg_h.update(&s.mandatory.max_expiring_leases.to_le_bytes());
        cfg_h.update(&s.mandatory.max_extension_mandatory.to_le_bytes());
        h.update(&s.brain_hash);
        h.update(&cfg_h.finalize());
        h.update(&s.min_next_tick.0.to_le_bytes());
        h.update(&s.next_activation_id.to_le_bytes());
        h.update(&s.next_execution_id.to_le_bytes());
        h.update(&s.next_lease_id.to_le_bytes());
        h.update(&(s.agent_count as u64).to_le_bytes());
        let a = s.agents[0];
        h.update(&a.id.0.to_le_bytes());
        h.update(&a.phase_slot.0.to_le_bytes());
        h.update(&a.cadence_period.to_le_bytes());
        h.update(&a.active_scope.0.to_le_bytes());
        h.update(&a.activation_id.0.to_le_bytes());
        h.update(&a.last_optional_tick.to_le_bytes());
        h.update(&[u8::from(a.sleeping)]);
        let exec = s.channels[0].unwrap();
        h.update(&[1]);
        h.update(&exec.execution_id.0.to_le_bytes());
        h.update(&exec.activation_id.0.to_le_bytes());
        h.update(&exec.action.0.to_le_bytes());
        h.update_target_key(exec.target);
        h.update(&exec.resources.0.to_le_bytes());
        h.update(&exec.priority.to_le_bytes());
        h.update(&exec.started_tick.0.to_le_bytes());
        h.update(&exec.commit_until.0.to_le_bytes());
        match exec.deadline {
            None => h.update(&[0]),
            Some(d) => {
                h.update(&[1]);
                h.update(&d.0.to_le_bytes());
            }
        }
        h.update(&exec.lease_id.to_le_bytes());
        h.update(&s.cooldowns[0].0.to_le_bytes());
        h.update(&s.waiting_ages[0].to_le_bytes());
        h.update(&(s.lease_count as u64).to_le_bytes());
        let lease = s.leases[0];
        h.update(&lease.lease_id.to_le_bytes());
        h.update(&lease.key.pool.0.to_le_bytes());
        h.update(&[0]);
        h.update(&lease.owner.agent.0.to_le_bytes());
        h.update(&lease.owner.activation.0.to_le_bytes());
        h.update(&[lease.owner.channel.0]);
        h.update(&lease.owner.execution.0.to_le_bytes());
        h.update(&lease.expires_at.0.to_le_bytes());
        for _ in 0..5 {
            h.update(&0u64.to_le_bytes());
        }
        h.update(&(s.committed_events_len as u64).to_le_bytes());
        for ev in &s.committed_events[..s.committed_events_len] {
            if let IntentEvent::Enter(slot, delivery) = *ev {
                h.update(&[0]);
                h.update(&slot.key.agent.0.to_le_bytes());
                h.update(&slot.key.activation.0.to_le_bytes());
                h.update(&[slot.key.channel.0]);
                h.update(&slot.key.execution.0.to_le_bytes());
                h.update(&slot.action.0.to_le_bytes());
                h.update_target_key(slot.target);
                h.update(&slot.resources.0.to_le_bytes());
                match delivery {
                    EffectDelivery::Continuous => h.update(&[0]),
                    EffectDelivery::DeduplicatedEdge { effect_id } => {
                        h.update(&[1]);
                        h.update(&effect_id.0.to_le_bytes());
                    }
                    EffectDelivery::DeferredUntilSettlement => h.update(&[2]),
                }
            }
        }
        s.canonical_digest = h.finalize();
        let _ = k;
    };

    // 1. Out-of-scope active execution (active_scope = ScopeId(1) has no actions).
    let mut bad_scope = k.alloc_snapshot().unwrap();
    k.capture_snapshot(&mut bad_scope).unwrap();
    bad_scope.agents[0].active_scope = ScopeId(1);
    recompute(&k, &mut bad_scope);
    assert_eq!(
        k.prepare_restore(&bad_scope).unwrap_err(),
        KrisixError::RestoreFailed
    );

    // 2. Future started_tick >= min_next_tick.
    let mut bad_future = k.alloc_snapshot().unwrap();
    k.capture_snapshot(&mut bad_future).unwrap();
    if let Some(ref mut e) = bad_future.channels[0] {
        e.started_tick = Tick(100);
        e.commit_until = Tick(100);
        e.deadline = Some(Tick(102));
    }
    recompute(&k, &mut bad_future);
    assert_eq!(
        k.prepare_restore(&bad_future).unwrap_err(),
        KrisixError::RestoreFailed
    );

    // 3. Lease expires_at beyond legal upper bound (`(min_next_tick - 1) + quota_lease_ticks`).
    let mut bad_lease = k.alloc_snapshot().unwrap();
    k.capture_snapshot(&mut bad_lease).unwrap();
    bad_lease.leases[0].expires_at = Tick(999);
    recompute(&k, &mut bad_lease);
    assert_eq!(
        k.prepare_restore(&bad_lease).unwrap_err(),
        KrisixError::RestoreFailed
    );

    // 4. Mismatched committed_events delivery policy.
    let mut bad_event = k.alloc_snapshot().unwrap();
    k.capture_snapshot(&mut bad_event).unwrap();
    if let IntentEvent::Enter(slot, _) = bad_event.committed_events[0] {
        bad_event.committed_events[0] = IntentEvent::Enter(slot, EffectDelivery::Continuous);
    }
    recompute(&k, &mut bad_event);
    assert_eq!(
        k.prepare_restore(&bad_event).unwrap_err(),
        KrisixError::RestoreFailed
    );

    // Original untampered snapshot still restores cleanly.
    let prep = k.prepare_restore(&base).unwrap();
    k.publish_restore(prep);
}

#[test]
fn despawn_agents_matches_sequential_despawn_and_preserves_plan_on_error_or_empty() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 16,
        keyed_by_target_slot: false,
    }];
    let actions = [ActionDef {
        max_duration_ticks: Some(TickDelta(5)),
        ..action(0, 0, 10, 0, Some(POOL))
    }];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 1),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        quota_pools: &pools,
        scope_actions: &IDS[..1],
        ..spec(&scopes, &[])
    })
    .unwrap();
    let cfg = KernelConfig::for_brain(&brain, 12, 12);
    let mut seq = Kernel::new_owned(&brain, cfg).unwrap();
    let mut batch_k = Kernel::new_owned(&brain, cfg).unwrap();

    for id in 1..=10 {
        seq.spawn_agent(AgentId(id), PhaseSlot((id % 3) as u32))
            .unwrap();
        batch_k
            .spawn_agent(AgentId(id), PhaseSlot((id % 3) as u32))
            .unwrap();
    }
    seq.set_agent_sleep(AgentId(9), true).unwrap();
    batch_k.set_agent_sleep(AgentId(9), true).unwrap();
    tick(&mut seq, 0, 10, &EMPTY);
    tick(&mut batch_k, 0, 10, &EMPTY);

    // Verify empty slice and error inputs keep an active TickPlan & committed state untouched.
    let mut trace = NoopTrace;
    let plan = batch_k
        .plan_tick(&EMPTY, Tick(1), 4, &mut trace, None)
        .unwrap();
    let digest_before = batch_k.canonical_digest();
    assert_eq!(batch_k.despawn_agents(&[]), Ok(0));
    assert_eq!(
        batch_k.despawn_agents(&[AgentId(2), AgentId(999)]),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(
        batch_k.despawn_agents(&[AgentId(3), AgentId(3)]),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(batch_k.canonical_digest(), digest_before);
    // Plan created before failed/empty despawn_agents is STILL valid and committable!
    let mut out = batch_k.alloc_batch_output(false);
    batch_k
        .run_batch(
            &plan,
            0..plan.work_count,
            &EMPTY,
            SimdMode::Scalar4,
            ScoringMode::Pruned,
            &mut out,
        )
        .unwrap();
    let prep = batch_k
        .prepare_commit(&plan, core::slice::from_ref(&out))
        .unwrap();
    let rep = batch_k.publish_commit(prep, core::slice::from_ref(&out), &mut trace, None);
    // Renewal-only tick hit the Stage 6 `expected_events == 0` fast path!
    assert_eq!(rep.event_count, 0);
    tick(&mut seq, 1, 4, &EMPTY);
    assert_eq!(batch_k.canonical_digest(), seq.canonical_digest());

    // Queue events, invalidations, feedback, and external proposals before batch despawn.
    for id in [2u64, 5, 8, 10] {
        let ev = AgentEvent {
            agent: AgentId(id),
            event_code: 42,
        };
        seq.push_event(ev).unwrap();
        batch_k.push_event(ev).unwrap();
    }
    let fb_removed = ActionFeedback {
        key: seq.committed_slots()[1].key,
        status: TaskStatus::Success,
    };
    seq.push_feedback(fb_removed).unwrap();
    batch_k.push_feedback(fb_removed).unwrap();

    // Unsorted scatter across low & tail slots (including sleeping Agent 9 surviving into low slot).
    let victims = [AgentId(10), AgentId(2), AgentId(8), AgentId(1), AgentId(5)];
    for &v in &victims {
        seq.despawn_agent(v).unwrap();
    }
    assert_eq!(batch_k.despawn_agents(&victims), Ok(victims.len()));
    assert_eq!(batch_k.canonical_digest(), seq.canonical_digest());
    assert_eq!(batch_k.live_agents(), seq.live_agents());
    assert_eq!(batch_k.live_leases(), seq.live_leases());
    assert_eq!(batch_k.committed_slots(), seq.committed_slots());

    // Subsequent ticks stay bit-exact across deadline expiry, sleep bitset, and stale feedback.
    for t in 2..=7 {
        tick(&mut seq, t, 5, &EMPTY);
        tick(&mut batch_k, t, 5, &EMPTY);
        assert_eq!(batch_k.canonical_digest(), seq.canonical_digest());
    }
}

#[test]
fn cross_action_agent_input_cache_reads_once_per_agent_and_stays_lazy() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    let _guard = DeterministicFpGuard::enter();

    struct SharedAxisWorld {
        reads: AtomicUsize,
    }
    impl WorldView for SharedAxisWorld {
        fn read_input(
            &self,
            _agent: AgentId,
            target: TargetKey,
            input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            assert_eq!(target, TargetKey::None);
            if input == InputKey(0) {
                self.reads.fetch_add(1, Ordering::Relaxed);
                return NormalizedScore::try_new(0.75);
            }
            Err(KrisixError::InvalidInput)
        }
    }

    let considerations = [crate::brain::ConsiderationDef {
        source: InputSource::Agent(InputKey(0)),
        domain_min: NormalizedScore::ZERO,
        domain_max: NormalizedScore::ONE,
        curve: ResponseCurve::identity(),
    }];
    let actions = [
        ActionDef {
            considerations: IndexRange::new(0, 1),
            ..action(0, 0, 10, 0, None)
        },
        ActionDef {
            considerations: IndexRange::new(0, 1),
            ..action(1, 0, 10, 0, None)
        },
        ActionDef {
            considerations: IndexRange::new(0, 1),
            ..action(2, 1, 10, 0, None)
        },
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 3),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 2,
        actions: &actions,
        considerations: &considerations,
        scope_actions: &IDS[..3],
        ..spec(&scopes, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 0);
    let world = SharedAxisWorld {
        reads: AtomicUsize::new(0),
    };
    let mut out = k.alloc_batch_output(false);
    let mut trace = NoopTrace;
    k.tick_all(
        &world,
        Tick(0),
        1,
        SimdMode::Scalar4,
        ScoringMode::Exhaustive,
        &mut out,
        &mut trace,
        None,
    )
    .unwrap();
    // Three actions across two channels all shared `InputSource::Agent(InputKey(0))`: read ONCE!
    assert_eq!(world.reads.load(Ordering::Relaxed), 1);
}

#[test]
fn intent_digest_matches_snapshot_wire_and_stays_domain_separated() {
    use crate::{
        pipeline::StageDigestBuffer,
        snapshot::{StageDigestEntry, StageId},
    };

    let _guard = DeterministicFpGuard::enter();
    let actions = [
        ActionDef {
            delivery: ActionDeliveryPolicy::Continuous,
            ..action(0, 0, 10, 0b01, None)
        },
        ActionDef {
            delivery: ActionDeliveryPolicy::DeduplicatedEdge,
            ..action(1, 1, 10, 0b10, None)
        },
        ActionDef {
            delivery: ActionDeliveryPolicy::DeferredUntilSettlement,
            ..action(2, 2, 10, 0b100, None)
        },
    ];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 3),
        ..ROOT[0]
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 3,
        actions: &actions,
        scope_actions: &IDS[..3],
        ..spec(&scopes, &[])
    })
    .unwrap();
    let cfg = KernelConfig::for_brain(&brain, 4, 0);

    // 1. Empty kernel and uncaptured / recycled snapshot contracts.
    let mut k_a = Kernel::new_owned(&brain, cfg).unwrap();
    let mut snap = k_a.alloc_snapshot().unwrap();
    assert_eq!(snap.intent_digest(), None);
    let empty_intent = k_a.intent_digest();
    assert_ne!(empty_intent, k_a.canonical_digest());
    k_a.capture_snapshot(&mut snap).unwrap();
    assert_eq!(snap.intent_digest(), Some(empty_intent));
    snap.mark_recycled();
    assert_eq!(snap.intent_digest(), None);

    // 2. Two kernels with identical logical state but reversed dense `AgentIdx` physical layouts
    //    (swap_remove puts AgentId(20) at dense 0 and AgentId(10) at dense 1 in `k_a`, while
    //    `restore_snapshot` into `k_b` lays them out in canonical dense order) and TraceOff vs
    //    TraceOn produce bit-identical intent digests.
    k_a.spawn_agent(AgentId(99), PhaseSlot(0)).unwrap();
    k_a.spawn_agent(AgentId(10), PhaseSlot(0)).unwrap();
    k_a.spawn_agent(AgentId(20), PhaseSlot(0)).unwrap();
    k_a.despawn_agent(AgentId(99)).unwrap();

    let mut pre_tick_snap = k_a.alloc_snapshot().unwrap();
    k_a.capture_snapshot(&mut pre_tick_snap).unwrap();
    let mut k_b = Kernel::new_owned(&brain, cfg).unwrap();
    k_b.restore_snapshot(&pre_tick_snap).unwrap();

    struct CountingTrace(usize);
    impl TraceSink for CountingTrace {
        fn is_enabled(&self) -> bool {
            true
        }
        fn record(&mut self, _: TraceEvent) {
            self.0 += 1;
        }
    }

    let mut stage_entries = [StageDigestEntry {
        step_index: 0,
        stage_id: StageId::FreezeValidate,
        digest: [0; 32],
    }; StageDigestBuffer::STAGES_PER_TICK];
    let mut digests = StageDigestBuffer::new(&mut stage_entries);
    let mut batch_a = k_a.alloc_batch_output(false);
    k_a.tick_all(
        &EMPTY,
        Tick(0),
        4,
        SimdMode::Scalar4,
        ScoringMode::Pruned,
        &mut batch_a,
        &mut NoopTrace,
        Some(&mut digests),
    )
    .unwrap();
    assert!(!digests.is_truncated());

    let mut trace_b = CountingTrace(0);
    let mut batch_b = k_b.alloc_batch_output(true);
    k_b.tick_all(
        &EMPTY,
        Tick(0),
        4,
        SimdMode::Scalar4,
        ScoringMode::Pruned,
        &mut batch_b,
        &mut trace_b,
        None,
    )
    .unwrap();
    assert!(trace_b.0 > 0);

    let intent_t0 = k_a.intent_digest();
    assert_eq!(intent_t0, k_b.intent_digest());
    assert_ne!(intent_t0, empty_intent);
    assert_ne!(intent_t0, k_a.canonical_digest());
    let stage6 = digests
        .as_slice()
        .iter()
        .find(|e| e.stage_id == StageId::IntentPublication)
        .unwrap();
    assert_ne!(intent_t0, stage6.digest);

    // 3. Queuing host inputs before the next commit changes `canonical_digest()` but leaves
    //    the already-committed `intent_digest()` untouched.
    let full_before_queue = k_a.canonical_digest();
    k_a.push_event(AgentEvent {
        agent: AgentId(10),
        event_code: 7,
    })
    .unwrap();
    assert_ne!(k_a.canonical_digest(), full_before_queue);
    assert_eq!(k_a.intent_digest(), intent_t0);

    // 4. Snapshot capture, Wire v1 checkpoint round-trip, and restore preserve `intent_digest()`.
    k_a.capture_snapshot(&mut snap).unwrap();
    assert_eq!(snap.intent_digest(), Some(intent_t0));
    let wire_bytes = encode_core_checkpoint_owned(&snap).unwrap();
    let mut decoded_snap = k_a.alloc_snapshot().unwrap();
    decode_core_checkpoint_into(&wire_bytes, &WireLimits::default(), &mut decoded_snap).unwrap();
    assert_eq!(decoded_snap.intent_digest(), Some(intent_t0));

    let mut peer = Kernel::new_owned(&brain, cfg).unwrap();
    peer.restore_snapshot(&decoded_snap).unwrap();
    assert_eq!(peer.intent_digest(), intent_t0);

    // 5. Commit an Exit event (invalidation) and verify both slots + events contribute.
    k_a.push_invalidation(AgentInvalidation {
        agent: AgentId(10),
        channel: Some(ChannelId(1)),
    })
    .unwrap();
    tick(&mut k_a, 1, 0, &EMPTY);
    assert!(
        k_a.committed_events()
            .iter()
            .any(|e| matches!(e, IntentEvent::Exit(_, ExitReason::Invalidated)))
    );
    let intent_t1 = k_a.intent_digest();
    assert_ne!(intent_t1, intent_t0);
    k_a.capture_snapshot(&mut snap).unwrap();
    assert_eq!(snap.intent_digest(), Some(intent_t1));

    // Despawning updates committed_slots while keeping kernel & snapshot bit-identical.
    k_a.despawn_agent(AgentId(20)).unwrap();
    let intent_after_despawn = k_a.intent_digest();
    assert_ne!(intent_after_despawn, intent_t1);
    k_a.capture_snapshot(&mut snap).unwrap();
    assert_eq!(snap.intent_digest(), Some(intent_after_despawn));

    // 6. Snapshot tamper detection: mutating an event changes the digest, and unsorted AgentIds
    //    fail closed with `None`.
    let mut mutated_ev = k_a.alloc_snapshot().unwrap();
    k_b.capture_snapshot(&mut mutated_ev).unwrap();
    let base_b_digest = mutated_ev.intent_digest().unwrap();
    assert_eq!(base_b_digest, intent_t0);
    let edge_idx = mutated_ev.committed_events[..mutated_ev.committed_events_len]
        .iter()
        .position(|e| {
            matches!(
                e,
                IntentEvent::Enter(_, EffectDelivery::DeduplicatedEdge { .. })
            )
        })
        .unwrap();
    if let IntentEvent::Enter(slot, EffectDelivery::DeduplicatedEdge { effect_id }) =
        mutated_ev.committed_events[edge_idx]
    {
        mutated_ev.committed_events[edge_idx] = IntentEvent::Enter(
            slot,
            EffectDelivery::DeduplicatedEdge {
                effect_id: EffectId(effect_id.0.wrapping_add(1)),
            },
        );
    }
    assert_ne!(mutated_ev.intent_digest().unwrap(), base_b_digest);

    mutated_ev.agents.swap(0, 1);
    assert_eq!(mutated_ev.intent_digest(), None);
}

mod delta;
mod quota_scale;
