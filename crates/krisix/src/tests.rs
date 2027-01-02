use crate::{
    brain::{BrainSpec, IndexRange, ScopeDef, TransitionDef},
    pipeline::MAX_STAGED_TRANSITIONS_PER_TICK,
    prelude::*,
    state::ActiveExecution,
};

const fn scope(id: u16, start: u32, len: u32) -> ScopeDef {
    ScopeDef {
        id: ScopeId(id),
        parent: None,
        depth: 0,
        actions: IndexRange::new(0, 0),
        transitions: IndexRange::new(start, len),
        unhandled_completion: UnhandledCompletionPolicy::Stay,
        failure_target: None,
    }
}

fn edge(from: u16, to: u16) -> TransitionDef {
    TransitionDef {
        from: ScopeId(from),
        to: ScopeId(to),
        tier: 0,
        priority: 0,
        declaration_order: 0,
        trigger: TransitionTrigger::Always,
        slot_writes: IndexRange::new(0, 0),
    }
}

fn spec<'a>(scopes: &'a [ScopeDef], transitions: &'a [TransitionDef]) -> BrainSpec<'a> {
    BrainSpec {
        num_channels: 1,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes,
        transitions,
        scope_actions: &[],
        actions: &[],
        considerations: &[],
        lut_table: &[],
        slot_writes: &[],
        transient_slots: &[],
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &[],
        quota_pools: &[],
    }
}

#[test]
fn always_chain_counts_previously_verified_suffix() {
    const N: usize = MAX_STAGED_TRANSITIONS_PER_TICK + 1;
    // Reverse the chain so the terminal and all shorter suffixes are visited first.
    let scopes: [_; N + 1] =
        core::array::from_fn(|i| scope(i as u16, i.saturating_sub(1) as u32, u32::from(i != 0)));
    let edges: [_; N] = core::array::from_fn(|i| edge(i as u16 + 1, i as u16));
    CompiledBrain::bind(spec(&scopes[..N], &edges[..N - 1])).unwrap();
    assert_eq!(
        CompiledBrain::bind(spec(&scopes, &edges)).unwrap_err(),
        KrisixError::InvalidBrain
    );
}

#[test]
fn always_cycle_depends_on_inherited_priority_and_depth() {
    let scopes = [
        scope(0, 0, 1),
        ScopeDef {
            parent: Some(ScopeId(0)),
            depth: 1,
            ..scope(1, 1, 1)
        },
        scope(2, 2, 0),
    ];
    let mut edges = [edge(0, 1), edge(1, 2)];
    CompiledBrain::bind(spec(&scopes, &edges)).unwrap();
    edges[0].priority = 1;
    assert_eq!(
        CompiledBrain::bind(spec(&scopes, &edges)).unwrap_err(),
        KrisixError::InvalidBrain
    );
    let cycle = [edge(0, 1), edge(1, 0)];
    assert_eq!(
        CompiledBrain::bind(spec(&scopes, &cycle)).unwrap_err(),
        KrisixError::InvalidBrain
    );
}

#[test]
fn execution_equality_ignores_only_physical_lease_placement() {
    let exec = ActiveExecution {
        execution_id: ExecutionId(1),
        activation_id: ActivationId(2),
        action: ActionId(3),
        target: TargetKey::Entity(4),
        resources: ResourceMask(5),
        priority: 6,
        started_tick: Tick(7),
        commit_until: Tick(8),
        deadline: Some(Tick(9)),
        lease_slots: [0, 0],
        lease_ids: [10, 0],
    };
    assert_eq!(
        exec,
        ActiveExecution {
            lease_slots: [42, 0],
            ..exec
        }
    );
    assert_ne!(
        exec,
        ActiveExecution {
            lease_ids: [11, 0],
            ..exec
        }
    );
    assert_ne!(
        exec,
        ActiveExecution {
            target: TargetKey::Entity(5),
            ..exec
        }
    );
    assert_ne!(
        exec,
        ActiveExecution {
            deadline: None,
            ..exec
        }
    );
}

#[test]
fn requirements_reject_reserved_indices_and_unrepresentable_merged_count() {
    let scopes = [scope(0, 0, 0)];
    let brain = CompiledBrain::bind(spec(&scopes, &[])).unwrap();
    let max = u32::MAX as usize;
    for (max_agents, max_leases, max_external_proposals) in [(max, 0, 0), (1, max, 0), (1, 0, max)]
    {
        let config = KernelConfig {
            max_agents,
            max_groups: 0,
            max_leases,
            max_external_proposals,
            mandatory: MandatoryLimits::default(),
        };
        assert_eq!(
            KernelRequirements::compute(&brain, config),
            Err(KrisixError::CapacityExceeded)
        );
    }
}

#[cfg(feature = "alloc")]
mod runtime;

mod delta;
mod no_std;
mod primitives;

#[test]
fn borrowed_effect_reconciliation_preserves_ledger_and_orders_settlement() {
    use EdgeOverflowPolicy::*;
    let slot = IntentSlot::default();
    let edge = |n| {
        IntentEvent::Enter(
            slot,
            EffectDelivery::DeduplicatedEdge {
                effect_id: EffectId(n),
            },
        )
    };
    let deferred = |n| {
        IntentEvent::Enter(
            IntentSlot {
                action: ActionId(n),
                ..slot
            },
            EffectDelivery::DeferredUntilSettlement,
        )
    };
    for policy in [EvictOldest, SuppressNew] {
        let mut ledger = [LedgerEntry::default(); 1];
        let mut pending = [DeferredEntry::default(); 2];
        let mut r = EffectDeliveryReconciler::from_buffers(&mut ledger, &mut pending, policy);
        let report = r.ingest_tick(
            Tick(2),
            &[edge(1), edge(1), deferred(2), deferred(3), deferred(4)],
            |_, id| assert_eq!(id, EffectId(1)),
        );
        assert_eq!(
            report,
            ReconcileTickReport {
                fired_edges: 1,
                deduplicated_edges: 1,
                queued_deferred: 2,
                overflowed_deferred: 1,
                ..Default::default()
            }
        );
        r.on_rollback(Tick(2));
        assert_eq!((r.ledger_len(), r.deferred_len()), (1, 0));
        let report = r.ingest_tick(
            Tick(2),
            &[edge(1), edge(2), deferred(5), deferred(6)],
            |_, id| assert_eq!(id, EffectId(2)),
        );
        assert_eq!(report.deduplicated_edges, 1);
        assert_eq!(report.fired_edges, usize::from(policy == EvictOldest));
        assert_eq!(r.total_evicted_edges(), usize::from(policy == EvictOldest));
        assert_eq!(
            r.total_suppressed_edges(),
            usize::from(policy == SuppressNew)
        );
        assert_eq!(r.advance_settlement(Tick(1), |_, _| panic!()), Ok(0));
        assert_eq!(
            r.advance_settlement(Tick(0), |_, _| panic!()),
            Err(KrisixError::InvalidInput)
        );
        let mut expected = 5;
        assert_eq!(
            r.advance_settlement(Tick(2), |tick, s| {
                assert_eq!((tick, s.action), (Tick(2), ActionId(expected)));
                expected += 1;
            }),
            Ok(2)
        );
        assert_eq!(expected, 7);
        assert_eq!(r.settled_watermark(), Some(Tick(2)));
        assert_eq!((r.ledger_len(), r.deferred_len()), (0, 0));
        assert_eq!(
            r.ingest_tick(Tick(2), &[deferred(2)], |_, _| panic!())
                .queued_deferred,
            0
        );
    }
    let mut zero = EffectDeliveryReconciler::from_buffers(&mut [], &mut [], EvictOldest);
    assert_eq!(
        zero.ingest_tick(Tick(1), &[edge(1)], |_, _| panic!())
            .suppressed_edges,
        1
    );
    let mut entries = [None; 1];
    let mut callbacks = CallbackEpochTable::from_buffers(&mut entries);
    assert_eq!(callbacks.capacity(), 1);
    callbacks.register(Tick(0), slot.key).unwrap();
    callbacks.on_restore(Tick(1), |_| false).unwrap();
    assert!(callbacks.is_empty());
}

#[test]
fn default_candidate_pages_and_wire_limits() {
    struct Host;
    impl WorldView for Host {
        fn read_input(
            &self,
            _: AgentId,
            _: TargetKey,
            _: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            unreachable!()
        }
        fn gather_candidates(&self, _: AgentId, _: ActionId) -> CandidateBatch<'_> {
            CandidateBatch(&[
                Candidate {
                    target: TargetKey::Entity(1),
                },
                Candidate {
                    target: TargetKey::Entity(2),
                },
            ])
        }
    }
    let page = |start, out: &mut [TargetKey]| {
        Host.gather_candidates_into(AgentId(0), ActionId(0), start, out)
    };
    assert_eq!(page(0, &mut []), Err(KrisixError::CapacityExceeded));
    assert_eq!(page(2, &mut []), Ok(CandidatePage::default()));
    let mut out = [TargetKey::None];
    assert_eq!(
        page(0, &mut out),
        Ok(CandidatePage {
            written: 1,
            next: Some(1)
        })
    );
    assert_eq!(out[0], TargetKey::Entity(1));
    assert_eq!(
        page(1, &mut out),
        Ok(CandidatePage {
            written: 1,
            next: None
        })
    );
    assert_eq!(out[0], TargetKey::Entity(2));
    const LIMITS: WireLimits = WireLimits::new(64 << 20, 1024, 32 << 20);
    assert_eq!(LIMITS, WireLimits::DEFAULT);
    assert_eq!(LIMITS, WireLimits::default());
    assert_eq!(crate::wire_codec::CORE_SCHEMA_VERSION, 1);
}

#[test]
fn effect_edges_match_original_field_framing() {
    // Captured from the original v1 field-by-field target encoding.
    let golden = [
        0x21cb_cb19_772f_235a,
        0x2eab_1f7c_b663_fd51,
        0x28b3_f315_06c7_085f,
        0x6405_bb59_9476_df93,
    ];
    let targets = [
        TargetKey::None,
        TargetKey::Entity(9),
        TargetKey::Cell(CellKey {
            chunk_x: -2,
            chunk_y: 3,
            floor: 4,
            local_x: 5,
            local_y: 6,
        }),
        TargetKey::Slot(SlotId(7)),
    ];
    for (target, expected) in targets.into_iter().zip(golden) {
        assert_eq!(
            EffectId::from_edge(Tick(1), AgentId(2), ScopeId(3), ActionId(4), target, 8),
            EffectId(expected)
        );
    }
}
