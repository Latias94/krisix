//! Lowering a `BrainBuilder` into a validated flat [krisix::brain::CompiledBrain].

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use krisix::brain::{
    ActionDef, CompiledBrain, ConsiderationDef, IndexRange, OwnedBrainSpec, QuotaPoolDef, ScopeDef,
    SlotWrite, TransitionDef,
};

#[cfg(feature = "alloc")]
use crate::{
    CookError,
    builder::{BrainBuilder, BuiltBrain, TransitionDraft},
    validate::map_bind_error,
};

#[cfg(feature = "alloc")]
pub(crate) fn lower_builder(builder: BrainBuilder) -> Result<BuiltBrain, CookError> {
    if builder.overflowed {
        return Err(CookError::CapacityExceeded);
    }
    if builder.invalid_handle {
        return Err(CookError::InvalidHandle);
    }
    if builder.duplicate_binding {
        return Err(CookError::DuplicateBinding);
    }
    let root_scope = builder.root_scope.ok_or(CookError::InvalidBrain)?;
    let scope_count = builder.scopes.len();

    // Compute exact scope depths before consuming drafts.
    let depths = builder
        .scopes
        .iter()
        .map(|scope| scope_depth(&builder, scope))
        .collect::<Result<Vec<_>, _>>()?;

    // Flatten considerations per action.
    let mut considerations: Vec<ConsiderationDef> = Vec::new();
    let mut actions: Vec<ActionDef> = Vec::with_capacity(builder.actions.len());
    for (idx, draft) in builder.actions.into_iter().enumerate() {
        let range = table_range(considerations.len(), draft.considerations.len())?;
        considerations.extend(draft.considerations);
        actions.push(ActionDef {
            id: krisix::identity::ActionId(idx as u16),
            channel: draft.channel,
            priority: draft.priority,
            resources: draft.resources,
            targeted: draft.targeted,
            aggregation: draft.aggregation,
            weight: draft.weight,
            hysteresis_multiplier: draft.hysteresis_multiplier,
            hysteresis_additive: draft.hysteresis_additive,
            considerations: range,
            min_commit_ticks: draft.min_commit_ticks,
            cooldown_ticks: draft.cooldown_ticks,
            max_duration_ticks: draft.max_duration_ticks,
            quota_bindings: match (draft.quota_pool, draft.secondary_quota_pool) {
                (Some(a), Some(b)) => krisix::quota::QuotaBindings::from_pair(a, b)
                    .map_err(|_| CookError::InvalidBrain)?,
                (pool, None) => krisix::quota::QuotaBindings::from_single(pool),
                _ => return Err(CookError::InvalidBrain),
            },
            cooldown_group: draft.cooldown_group,
            quota_lease_ticks: draft.quota_lease_ticks,
            delivery: draft.delivery,
        });
    }

    // Flatten scopes, scope_actions, transitions, and slot_writes.
    let mut scope_actions = Vec::new();
    let mut transitions = Vec::new();
    let mut slot_writes: Vec<SlotWrite> = Vec::new();
    let mut scopes = Vec::with_capacity(scope_count);

    for (idx, draft) in builder.scopes.into_iter().enumerate() {
        let action_range = table_range(scope_actions.len(), draft.actions.len())?;
        scope_actions.extend(draft.actions);
        let transition_range = table_range(transitions.len(), draft.transitions.len())?;
        for tr in draft.transitions {
            let range = table_range(slot_writes.len(), tr.slot_writes.len())?;
            transitions.push(tr.definition(range));
            slot_writes.extend(tr.slot_writes);
        }

        scopes.push(ScopeDef {
            id: draft.id,
            parent: draft.parent,
            depth: depths[idx],
            actions: action_range,
            transitions: transition_range,
            unhandled_completion: draft.unhandled_completion,
            failure_target: draft.failure_target,
        });
    }

    let quota_pools: Vec<QuotaPoolDef> = builder
        .quota_pools
        .into_iter()
        .map(|p| QuotaPoolDef {
            id: p.id,
            capacity: p.capacity,
            keying: p.keying,
        })
        .collect();

    let owned = OwnedBrainSpec {
        num_channels: builder.num_channels,
        root_scope,
        default_cadence_period: builder.default_cadence_period,
        scopes: scopes.into_boxed_slice(),
        scope_actions: scope_actions.into_boxed_slice(),
        actions: actions.into_boxed_slice(),
        considerations: considerations.into_boxed_slice(),
        lut_table: builder.lut_table.into_boxed_slice(),
        transitions: transitions.into_boxed_slice(),
        slot_writes: slot_writes.into_boxed_slice(),
        transient_slots: builder.transient_slots.into_boxed_slice(),
        persistent_slots: builder.persistent_slots.into_boxed_slice(),
        group_slots: builder.group_slots.into_boxed_slice(),
        num_cooldown_groups: builder.num_cooldown_groups,
        quota_pools: quota_pools.into_boxed_slice(),
    };

    // Self-validate through core's runtime bind gate so cooked brains cannot fail at runtime.
    let brain = CompiledBrain::bind_owned(owned).map_err(map_bind_error)?;
    Ok(BuiltBrain {
        brain,
        symbols: builder.symbols,
    })
}

#[cfg(feature = "alloc")]
pub(crate) fn scope_depth(
    builder: &BrainBuilder,
    scope: &crate::builder::ScopeDraft,
) -> Result<u16, CookError> {
    let mut cursor = scope.parent;
    let mut depth = 0u16;
    while let Some(pid) = cursor {
        depth += 1;
        if usize::from(depth) >= krisix::brain::MAX_SCOPE_DEPTH
            || usize::from(depth) >= builder.scopes.len()
        {
            return Err(CookError::InvalidBrain);
        }
        cursor = builder
            .scopes
            .get(usize::from(pid.0))
            .ok_or(CookError::InvalidHandle)?
            .parent;
    }
    Ok(depth)
}

#[cfg(feature = "alloc")]
impl TransitionDraft {
    pub(crate) fn definition(&self, slot_writes: IndexRange) -> TransitionDef {
        TransitionDef {
            from: self.from,
            to: self.to,
            tier: self.tier,
            priority: self.priority,
            declaration_order: self.declaration_order,
            trigger: self.trigger,
            slot_writes,
        }
    }
}

#[cfg(feature = "alloc")]
pub(crate) fn table_range(offset: usize, count: usize) -> Result<IndexRange, CookError> {
    let start = u32::try_from(offset).map_err(|_| CookError::CapacityExceeded)?;
    let len = u32::try_from(count).map_err(|_| CookError::CapacityExceeded)?;
    start.checked_add(len).ok_or(CookError::CapacityExceeded)?;
    Ok(IndexRange::new(start, len))
}
