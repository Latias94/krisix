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
        lease_slot: 0,
        lease_id: 10,
    };
    assert_eq!(
        exec,
        ActiveExecution {
            lease_slot: 42,
            ..exec
        }
    );
    assert_ne!(
        exec,
        ActiveExecution {
            lease_id: 11,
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
