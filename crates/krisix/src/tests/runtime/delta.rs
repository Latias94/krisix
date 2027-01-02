use super::*;
use crate::{brain::SlotDef, wire_codec::*};
use alloc::{vec, vec::Vec};

const FLAGS: usize = 3 * 32 + 1 + 4 * 4 + 4 * 8 + 6 * 4;
const EMPTY_LEN: usize = FLAGS + 1 + 2 * 4;

fn capture(k: &Kernel<'_, 'static>) -> KrisixSnapshot<'static> {
    let mut snap = k.alloc_snapshot();
    k.capture_with_digest(&mut snap).unwrap();
    snap
}

fn delta(base: &KrisixSnapshot<'_>, target: &KrisixSnapshot<'_>) -> Vec<u8> {
    let mut bytes = vec![0; core_delta_len(base, target).unwrap()];
    assert_eq!(encode_core_delta(base, target, &mut bytes), Ok(bytes.len()));
    bytes
}

fn advance(k: &mut Kernel<'_, '_>, time: u64, batch: &mut BatchOutput<'_>) {
    k.tick_all(
        &EMPTY,
        Tick(time),
        16,
        SimdMode::Auto,
        ScoringMode::Pruned,
        batch,
        &mut NoopTrace,
        None,
    )
    .unwrap();
}

#[test]
fn sparse_delta_preserves_all_queues_and_ten_tick_trajectory() {
    let _guard = DeterministicFpGuard::enter();
    let scopes = [
        ScopeDef {
            transitions: IndexRange::new(0, 1),
            ..ROOT[0]
        },
        ScopeDef {
            id: ScopeId(1),
            ..ROOT[0]
        },
    ];
    let edges = [TransitionDef {
        trigger: TransitionTrigger::OnEvent(7),
        slot_writes: IndexRange::new(0, 2),
        ..edge(0, 1)
    }];
    let slots = [SlotDef {
        initial: SlotValue::Int(0),
    }];
    let writes = [false, true].map(|persistent| SlotWrite {
        key: if persistent {
            SlotKey::Persistent(0)
        } else {
            SlotKey::Transient(0)
        },
        op: SlotWriteOp::AddInt(17),
    });
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 16,
        keying: QuotaKeying::Global,
    }];
    let actions = [action(0, 0, 1, 1, Some(POOL))];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        quota_pools: &pools,
        transient_slots: &slots,
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &slots,
        slot_writes: &writes,
        ..spec(&scopes, &edges)
    })
    .unwrap();
    let config = KernelConfig::for_brain(&brain, 256, 16);
    let mut live = Kernel::new_owned(&brain, config).unwrap();
    let mut peer = Kernel::new_owned(&brain, config).unwrap();
    let mut batch = live.alloc_batch_output(false);
    for id in (1..=256).rev() {
        live.spawn_agent(AgentId(id), PhaseSlot(id as u32)).unwrap();
        if id > 16 {
            live.set_agent_sleep(AgentId(id), true).unwrap();
        }
    }
    for time in 1..=4 {
        advance(&mut live, time, &mut batch);
    }
    let base = capture(&live);
    assert_eq!(base.lease_count, 16);
    assert_eq!(base.agents.iter().filter(|a| a.sleeping).count(), 240);
    for (old, new) in [(2, 0), (14, u64::MAX)] {
        live.despawn_agent(AgentId(old)).unwrap();
        live.spawn_agent(AgentId(new), PhaseSlot(0)).unwrap();
    }
    for time in 5..=7 {
        advance(&mut live, time, &mut batch);
    }
    live.push_event(AgentEvent {
        agent: AGENT,
        event_code: 7,
    })
    .unwrap();
    advance(&mut live, 8, &mut batch);
    assert_eq!(
        live.agent_transient_slot(AGENT, 0),
        Some(SlotValue::Int(17))
    );
    assert_eq!(
        live.agent_persistent_slot(AGENT, 0),
        Some(SlotValue::Int(17))
    );
    live.push_feedback(ActionFeedback {
        key: live.committed_slots()[0].key,
        status: TaskStatus::Success,
    })
    .unwrap();
    live.push_event(AgentEvent {
        agent: AgentId(4),
        event_code: 7,
    })
    .unwrap();
    live.push_invalidation(AgentInvalidation {
        agent: AgentId(5),
        channel: Some(ChannelId(0)),
    })
    .unwrap();
    live.push_extension_mandatory(ExtensionMandatoryItem {
        agent: AgentId(6),
        tag: 22,
    })
    .unwrap();
    live.push_external_proposal(proposal(actions[0])).unwrap();
    let target = capture(&live);
    assert!(target.next_lease_id > base.next_lease_id);
    let bytes = delta(&base, &target);
    let full = encode_core_checkpoint_owned(&target).unwrap();
    assert!(
        bytes.len() < full.len() / 4,
        "delta {} full {}",
        bytes.len(),
        full.len()
    );
    assert_eq!(bytes[FLAGS], 0x7f);
    assert_eq!(&bytes[FLAGS + 1..FLAGS + 5], &2u32.to_le_bytes());
    assert_eq!(&bytes[FLAGS + 21..FLAGS + 25], &16u32.to_le_bytes());
    let mut dst = peer.alloc_snapshot();
    apply_core_delta_into(&base, &bytes, &mut dst).unwrap();
    assert_eq!(encode_core_checkpoint_owned(&dst).unwrap(), full);
    peer.restore(&dst).unwrap();
    assert_eq!(peer.canonical_digest(), live.canonical_digest());
    for time in 9..=18 {
        advance(&mut live, time, &mut batch);
        advance(&mut peer, time, &mut batch);
        assert_eq!(
            peer.canonical_digest(),
            live.canonical_digest(),
            "tick {time}"
        );
        assert_eq!(peer.committed_events(), live.committed_events());
        assert_eq!(peer.committed_slots(), live.committed_slots());
    }
    // Inherit every nonempty array from a reconstructed checkpoint, including leases.
    let zero = delta(&target, &dst);
    assert_eq!(zero.len(), EMPTY_LEN);
    apply_core_delta_into(&target, &zero, &mut dst).unwrap();
    assert_eq!(encode_core_checkpoint_owned(&dst).unwrap(), full);
    peer.restore(&dst).unwrap();
    assert_eq!(peer.canonical_digest(), target.canonical_digest().unwrap());
}

#[test]
fn delta_rejects_corruption_and_preserves_spawn_despawn_activation_counters() {
    let _guard = DeterministicFpGuard::enter();
    let scopes = [scope(0, 0, 0)];
    let brain = CompiledBrain::bind(spec(&scopes, &[])).unwrap();
    let mut k = kernel(&brain, 0);
    let base = capture(&k);
    k.spawn_agent(AgentId(9), PhaseSlot(0)).unwrap();
    let target = capture(&k);
    let mut bytes = delta(&base, &target);
    let mut dst = capture(&k);
    assert_eq!(
        apply_core_delta_into(&target, &bytes, &mut dst),
        Err(KrisixError::Wire(WireError::InvalidFlags))
    );
    assert!(!dst.is_valid());
    // A bit flip in an otherwise legal group passes framing but fails BLAKE3.
    bytes[EMPTY_LEN + 8] ^= 1;
    apply_core_delta_into(&base, &bytes, &mut dst).unwrap();
    assert_eq!(
        k.prepare_restore(&dst).unwrap_err(),
        KrisixError::RestoreFailed
    );
    // Spawn followed by despawn advances `next_activation_id` with zero live delta agents:
    // delta encodes `next_activation_id` explicitly and restores bit-exactly!
    k.despawn_agent(AgentId(9)).unwrap();
    let gap = capture(&k);
    assert_ne!(gap.canonical_digest(), base.canonical_digest());
    let gap_bytes = delta(&base, &gap);
    assert_eq!(gap_bytes.len(), EMPTY_LEN);
    apply_core_delta_into(&base, &gap_bytes, &mut dst).unwrap();
    k.restore(&dst).unwrap();
    assert_eq!(k.canonical_digest(), gap.canonical_digest().unwrap());
}

#[test]
fn delta_checks_auxiliary_capacity_for_both_inherited_and_replaced_queues() {
    let _guard = DeterministicFpGuard::enter();
    let scopes = [scope(0, 0, 0)];
    let brain = CompiledBrain::bind(spec(&scopes, &[])).unwrap();
    let mut k = kernel(&brain, 0);
    let empty = capture(&k);
    k.push_event(AgentEvent {
        agent: AGENT,
        event_code: 7,
    })
    .unwrap();
    let queued = capture(&k);
    let mut req = KernelRequirements::compute(&brain, k.config())
        .unwrap()
        .snapshot;
    req.max_events_and_invalidations = 0;
    let mut dst = KrisixSnapshot::new_owned(req);
    for (base, flags) in [(&empty, 0x04), (&queued, 0)] {
        let bytes = delta(base, &queued);
        assert_eq!(bytes[FLAGS], flags);
        k.restore(&empty).unwrap();
        k.capture_with_digest(&mut dst).unwrap();
        assert_eq!(
            apply_core_delta_into(base, &bytes, &mut dst),
            Err(KrisixError::CapacityExceeded)
        );
        assert!(!dst.is_valid());
    }
    let clear = delta(&queued, &empty);
    assert_eq!(clear[FLAGS], 0x04);
    apply_core_delta_into(&queued, &clear, &mut dst).unwrap();
    k.restore(&dst).unwrap();
    assert_eq!(k.canonical_digest(), empty.canonical_digest().unwrap());
}

#[test]
fn delta_detects_isolated_row_changes_and_ignores_lease_placement() {
    let _guard = DeterministicFpGuard::enter();
    let pools = [QuotaPoolDef {
        id: POOL,
        capacity: 1,
        keying: QuotaKeying::Global,
    }];
    let actions = [action(0, 0, 1, 1, Some(POOL))];
    let slots = [SlotDef {
        initial: SlotValue::Int(0),
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        quota_pools: &pools,
        transient_slots: &slots,
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &slots,
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = kernel(&brain, 1);
    tick(&mut k, 0, 1, &EMPTY);
    let base = capture(&k);
    let mut target = capture(&k);
    let mut dst = k.alloc_snapshot();
    target.channels[0].as_mut().unwrap().lease_slots[0] = 123;
    assert_eq!(delta(&base, &target), delta(&base, &base));
    for edit in 0..6 {
        k.capture_with_digest(&mut target).unwrap();
        match edit {
            0 => target.agents[0].sleeping = true,
            1 => target.channels[0].as_mut().unwrap().started_tick = Tick(1),
            2 => target.cooldowns[0] = Tick(4),
            3 => target.transient_slots[0] = SlotValue::Int(-4),
            4 => target.persistent_slots[0] = SlotValue::Int(2),
            _ => target.waiting_ages[0] = 42,
        }
        let bytes = delta(&base, &target);
        assert_eq!(bytes[FLAGS], 0);
        assert_eq!(&bytes[EMPTY_LEN - 4..EMPTY_LEN], &1u32.to_le_bytes());
        apply_core_delta_into(&base, &bytes, &mut dst).unwrap();
        assert_eq!(
            encode_core_checkpoint_owned(&dst).unwrap(),
            encode_core_checkpoint_owned(&target).unwrap()
        );
    }
}
