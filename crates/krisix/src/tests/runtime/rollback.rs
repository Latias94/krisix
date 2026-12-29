use super::*;
#[test]
fn callback_survives_restore_but_abandoned_registration_cannot_alias_replay() {
    let _guard = DeterministicFpGuard::enter();
    fn static_table<T: Send + Sync + 'static>() {}
    static_table::<CallbackEpochTable<'static>>();
    static_table::<EffectDeliveryReconciler<'static>>();
    let actions = [action(0, 0, 1, 0, None)];
    let brain = CompiledBrain::bind(BrainSpec {
        actions: &actions,
        scope_actions: &IDS[..1],
        ..spec(&ROOT, &[])
    })
    .unwrap();
    let mut k = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 1, 0)).unwrap();
    k.spawn_agent(AGENT, PhaseSlot(0)).unwrap();
    tick(&mut k, 0, 1, &EMPTY);
    let key = k.committed_slots()[0].key;
    let mut snap = k.alloc_snapshot();
    k.capture(&mut snap).unwrap();
    let mut table = CallbackEpochTable::new_owned(2);
    let survivor = table.register(Tick(0), key).unwrap();
    let replace = |k: &mut Kernel<'_, '_>| {
        k.push_invalidation(AgentInvalidation {
            agent: AGENT,
            channel: None,
        })
        .unwrap();
        tick(k, 1, 1, &EMPTY);
        k.committed_slots()[0].key
    };
    let suffix = replace(&mut k);
    let abandoned = table.register(Tick(1), suffix).unwrap();
    assert_eq!(
        table.register(Tick(1), key),
        Err(KrisixError::CapacityExceeded)
    );
    k.restore(&snap).unwrap();
    let digest = k.canonical_digest();
    assert_eq!(
        table.on_restore(Tick(1), |key| k.validate_feedback(key).is_ok()),
        Ok(HostBranchEpoch(1))
    );
    assert_eq!(k.canonical_digest(), digest);
    assert_eq!(
        table.validate_callback(survivor.registration, &k),
        Some(key)
    );
    assert_eq!(table.len(), 1);
    assert_eq!(replace(&mut k), suffix);
    assert_eq!(
        table.admit_into(abandoned.registration, TaskStatus::Success, &mut k),
        Ok(false)
    );
    assert_eq!(table.validate_callback(survivor.registration, &k), None);
    let replay = table.register(Tick(1), suffix).unwrap();
    assert!(replay.registration > abandoned.registration);
    assert_eq!(
        table.admit_into(replay.registration, TaskStatus::Running, &mut k),
        Ok(true)
    );
    assert_eq!(
        table.admit_into(replay.registration, TaskStatus::Failure, &mut k),
        Err(KrisixError::MandatoryOverload)
    );
    assert_eq!(
        table.validate_callback(replay.registration, &k),
        Some(suffix)
    );
    tick(&mut k, 2, 0, &EMPTY);
    assert_eq!(
        table.admit_into(replay.registration, TaskStatus::Success, &mut k),
        Ok(true)
    );
    assert!(!table.close(replay.registration));
    assert!(table.close(survivor.registration));
    assert!(table.is_empty());
}
