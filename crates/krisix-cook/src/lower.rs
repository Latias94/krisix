//! Lowering a [crate::builder::BrainBuilder] into a validated flat [krisix::brain::CompiledBrain].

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
    builder::{BrainBuilder, BuiltBrain},
    validate::map_bind_error,
};

#[cfg(feature = "alloc")]
pub(crate) fn lower_builder(builder: BrainBuilder) -> Result<BuiltBrain, CookError> {
    if builder.overflowed {
        return Err(CookError::CapacityExceeded);
    }
    if builder.invalid_handle {
        return Err(CookError::InvalidBrain);
    }
    let root_scope = builder.root_scope.ok_or(CookError::InvalidBrain)?;
    let scope_count = builder.scopes.len();

    // Flatten considerations per action.
    let mut considerations: Vec<ConsiderationDef> = Vec::new();
    let mut actions: Vec<ActionDef> = Vec::with_capacity(builder.actions.len());
    for (idx, draft) in builder.actions.into_iter().enumerate() {
        let start = u32::try_from(considerations.len()).map_err(|_| CookError::CapacityExceeded)?;
        let len =
            u32::try_from(draft.considerations.len()).map_err(|_| CookError::CapacityExceeded)?;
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
            considerations: IndexRange::new(start, len),
            min_commit_ticks: draft.min_commit_ticks,
            cooldown_ticks: draft.cooldown_ticks,
            max_duration_ticks: draft.max_duration_ticks,
            quota_pool: draft.quota_pool,
            quota_lease_ticks: draft.quota_lease_ticks,
            delivery: draft.delivery,
        });
    }

    // Compute exact scope depths before consuming drafts.
    let mut depths: Vec<u16> = Vec::with_capacity(scope_count);
    for scope in &builder.scopes {
        let mut cursor = scope.parent;
        let mut depth = 0u16;
        while let Some(pid) = cursor {
            depth = depth.checked_add(1).ok_or(CookError::InvalidBrain)?;
            if usize::from(depth) > krisix::brain::MAX_SCOPE_DEPTH
                || usize::from(depth) > scope_count
            {
                return Err(CookError::InvalidBrain);
            }
            let parent = builder
                .scopes
                .get(usize::from(pid.0))
                .ok_or(CookError::InvalidBrain)?;
            cursor = parent.parent;
        }
        depths.push(depth);
    }

    // Flatten scopes, scope_actions, transitions, and slot_writes.
    let mut scope_actions = Vec::new();
    let mut transitions = Vec::new();
    let mut slot_writes: Vec<SlotWrite> = Vec::new();
    let mut scopes = Vec::with_capacity(scope_count);

    for (idx, draft) in builder.scopes.into_iter().enumerate() {
        let act_start =
            u32::try_from(scope_actions.len()).map_err(|_| CookError::CapacityExceeded)?;
        let act_len =
            u32::try_from(draft.actions.len()).map_err(|_| CookError::CapacityExceeded)?;
        scope_actions.extend(draft.actions);

        let tr_start = u32::try_from(transitions.len()).map_err(|_| CookError::CapacityExceeded)?;
        let tr_len =
            u32::try_from(draft.transitions.len()).map_err(|_| CookError::CapacityExceeded)?;
        for tr in draft.transitions {
            let sw_start =
                u32::try_from(slot_writes.len()).map_err(|_| CookError::CapacityExceeded)?;
            let sw_len =
                u32::try_from(tr.slot_writes.len()).map_err(|_| CookError::CapacityExceeded)?;
            slot_writes.extend(tr.slot_writes);
            transitions.push(TransitionDef {
                from: tr.from,
                to: tr.to,
                tier: tr.tier,
                priority: tr.priority,
                declaration_order: tr.declaration_order,
                trigger: tr.trigger,
                slot_writes: IndexRange::new(sw_start, sw_len),
            });
        }

        scopes.push(ScopeDef {
            id: draft.id,
            parent: draft.parent,
            depth: depths[idx],
            actions: IndexRange::new(act_start, act_len),
            transitions: IndexRange::new(tr_start, tr_len),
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
            keyed_by_target_slot: p.keyed_by_target_slot,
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
        quota_pools: quota_pools.into_boxed_slice(),
    };

    // Self-validate through core's runtime bind gate so cooked brains cannot fail at runtime.
    let brain = CompiledBrain::bind_owned(owned).map_err(map_bind_error)?;
    Ok(BuiltBrain {
        brain,
        symbols: builder.symbols,
    })
}
