//! Static compatibility checks. Live execution and capacity checks remain in the kernel.
use krisix::brain::{CompiledBrain, SlotDef};

/// Required host action after comparing two compiled assets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssetCompatibility {
    /// Same canonical asset hashes and debug symbols.
    Unchanged,
    /// Only debug symbols differ.
    SymbolsOnly,
    /// Eligible for the kernel's live-state checks.
    ParametersOnly,
    /// Incompatible Core layout or changed extension assets.
    RebuildRequired,
}

/// Mirror the structural gate in Kernel::try_hot_reload_brain, independent of live state.
pub fn classify_brain_compatibility(
    old: &CompiledBrain<'_>,
    new: &CompiledBrain<'_>,
) -> AssetCompatibility {
    if old.hash() == new.hash() {
        return AssetCompatibility::Unchanged;
    }
    let kinds_match = |a: &[SlotDef], b: &[SlotDef]| {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.initial.same_kind(b.initial))
    };
    if old.num_channels() == new.num_channels()
        && old
            .scopes()
            .iter()
            .map(|s| (s.parent, s.depth))
            .eq(new.scopes().iter().map(|s| (s.parent, s.depth)))
        && old.actions().len() == new.actions().len()
        && old.actions().iter().zip(new.actions()).all(|(a, b)| {
            a.id == b.id
                && a.channel == b.channel
                && a.targeted == b.targeted
                && a.quota_bindings == b.quota_bindings
                && a.cooldown_group == b.cooldown_group
                && a.delivery == b.delivery
        })
        && old
            .quota_pools()
            .iter()
            .map(|p| p.keying)
            .eq(new.quota_pools().iter().map(|p| p.keying))
        && kinds_match(old.transient_slots(), new.transient_slots())
        && old.group_slots() == new.group_slots()
        && old.num_cooldown_groups() == new.num_cooldown_groups()
        && kinds_match(old.persistent_slots(), new.persistent_slots())
    {
        AssetCompatibility::ParametersOnly
    } else {
        AssetCompatibility::RebuildRequired
    }
}

/// Extension assets have no Core hot-reload path. Ignore physical grid layout options.
#[cfg(feature = "alloc")]
pub fn classify_bundle_compatibility(
    old: &crate::DecodedBundle,
    new: &crate::DecodedBundle,
) -> AssetCompatibility {
    #[cfg(feature = "spatial")]
    if old.spatial_grid.as_ref().map(|g| g.logical_config_hash())
        != new.spatial_grid.as_ref().map(|g| g.logical_config_hash())
    {
        return AssetCompatibility::RebuildRequired;
    }
    #[cfg(feature = "htn")]
    if old.htn_domain.as_ref().map(|h| h.hash()) != new.htn_domain.as_ref().map(|h| h.hash()) {
        return AssetCompatibility::RebuildRequired;
    }
    #[cfg(feature = "crowd")]
    if old.crowd_config.as_ref().map(|c| c.config_hash())
        != new.crowd_config.as_ref().map(|c| c.config_hash())
    {
        return AssetCompatibility::RebuildRequired;
    }
    match classify_brain_compatibility(&old.brain, &new.brain) {
        AssetCompatibility::Unchanged if old.symbols != new.symbols => {
            AssetCompatibility::SymbolsOnly
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_brain_compatibility_needs_no_allocator() {
        use krisix::{
            brain::{BrainSpec, ScopeDef, SlotValue},
            identity::ScopeId,
            intent::UnhandledCompletionPolicy,
        };
        let scopes = [ScopeDef {
            id: ScopeId(0),
            depth: 0,
            parent: None,
            actions: Default::default(),
            transitions: Default::default(),
            unhandled_completion: UnhandledCompletionPolicy::Stay,
            failure_target: None,
        }];
        let bind = |channels, slots| {
            CompiledBrain::bind(BrainSpec {
                num_channels: channels,
                default_cadence_period: 1,
                root_scope: ScopeId(0),
                scopes: &scopes,
                scope_actions: &[],
                actions: &[],
                considerations: &[],
                lut_table: &[],
                transitions: &[],
                slot_writes: &[],
                transient_slots: &[],
                group_slots: &[],
                num_cooldown_groups: 0,
                persistent_slots: slots,
                quota_pools: &[],
            })
            .unwrap()
        };
        let base = bind(
            1,
            &[SlotDef {
                initial: SlotValue::Int(1),
            }],
        );
        let tuning = bind(
            1,
            &[SlotDef {
                initial: SlotValue::Int(2),
            }],
        );
        let different = bind(
            1,
            &[SlotDef {
                initial: SlotValue::Bool(true),
            }],
        );
        assert_eq!(
            classify_brain_compatibility(&base, &base),
            AssetCompatibility::Unchanged
        );
        assert_eq!(
            classify_brain_compatibility(&base, &tuning),
            AssetCompatibility::ParametersOnly
        );
        assert_eq!(
            classify_brain_compatibility(&base, &different),
            AssetCompatibility::RebuildRequired
        );
        assert_eq!(
            classify_brain_compatibility(&bind(1, &[]), &bind(2, &[])),
            AssetCompatibility::RebuildRequired
        );
    }
}
