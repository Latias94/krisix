//! Ergonomic typed offline builder for compiled Krisix brains.

#[cfg(feature = "alloc")]
use alloc::{string::String, vec::Vec};

#[cfg(feature = "alloc")]
use krisix::{
    brain::{
        ActionDeliveryPolicy, Aggregation, CompiledBrain, ConsiderationDef, InputSource,
        ResponseCurve, SlotDef, SlotValue, SlotWrite, TransitionTrigger,
    },
    identity::{ActionId, ChannelId, PoolId, ScopeId},
    intent::{ResourceMask, UnhandledCompletionPolicy},
    score::{NormalizedScore, UtilityValue},
    tick::TickDelta,
};

#[cfg(feature = "alloc")]
use crate::{CookError, lower::lower_builder, symbols::DebugSymbolTable, validate};

/// Strongly typed handle to a scope declared in a [BrainBuilder].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScopeHandle(pub ScopeId);

/// Strongly typed handle to an action declared in a [BrainBuilder].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActionHandle(pub ActionId);

/// Strongly typed handle to a quota pool declared in a [BrainBuilder].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PoolHandle(pub PoolId);

/// Strongly typed handle to a transient slot (auto-reset on every scope entry).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TransientSlotHandle(pub u16);

/// Strongly typed handle to a persistent slot (preserved across scope entries).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PersistentSlotHandle(pub u16);

/// Handle to a pre-baked lookup table registered in a [BrainBuilder].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LutHandle {
    /// Offset in the brain's flat LUT table.
    pub offset: u32,
    /// Number of samples.
    pub len: u16,
}

#[cfg(feature = "alloc")]
impl LutHandle {
    /// Convert this handle into a [ResponseCurve::BakedLut].
    pub const fn as_curve(self) -> ResponseCurve {
        ResponseCurve::BakedLut {
            offset: self.offset,
            len: self.len,
        }
    }
}

/// Fluent specification of one action prior to lowering.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct ActionDraft {
    pub(crate) channel: ChannelId,
    pub(crate) priority: u16,
    pub(crate) resources: ResourceMask,
    pub(crate) targeted: bool,
    pub(crate) aggregation: Aggregation,
    pub(crate) weight: UtilityValue,
    pub(crate) hysteresis_multiplier: UtilityValue,
    pub(crate) hysteresis_additive: UtilityValue,
    pub(crate) considerations: Vec<ConsiderationDef>,
    pub(crate) min_commit_ticks: TickDelta,
    pub(crate) cooldown_ticks: TickDelta,
    pub(crate) max_duration_ticks: Option<TickDelta>,
    pub(crate) quota_pool: Option<PoolId>,
    pub(crate) quota_lease_ticks: TickDelta,
    pub(crate) delivery: ActionDeliveryPolicy,
}

#[cfg(feature = "alloc")]
impl ActionDraft {
    /// Start an untargeted action draft on `channel` with unit weight and product aggregation.
    pub fn new(channel: ChannelId) -> Self {
        Self {
            channel,
            priority: 0,
            resources: ResourceMask(0),
            targeted: false,
            aggregation: Aggregation::Product,
            weight: UtilityValue::ONE,
            hysteresis_multiplier: UtilityValue::ONE,
            hysteresis_additive: UtilityValue::ZERO,
            considerations: Vec::new(),
            min_commit_ticks: TickDelta(0),
            cooldown_ticks: TickDelta(0),
            max_duration_ticks: None,
            quota_pool: None,
            quota_lease_ticks: TickDelta(0),
            delivery: ActionDeliveryPolicy::Continuous,
        }
    }

    /// Set action priority.
    pub fn priority(mut self, priority: u16) -> Self {
        self.priority = priority;
        self
    }

    /// Set indivisible per-agent local resource mask.
    pub fn resources(mut self, mask: ResourceMask) -> Self {
        self.resources = mask;
        self
    }

    /// Mark whether this action pairs with candidates from `WorldView::gather_candidates`.
    pub fn targeted(mut self, targeted: bool) -> Self {
        self.targeted = targeted;
        self
    }

    /// Set consideration aggregation rule.
    pub fn aggregation(mut self, aggregation: Aggregation) -> Self {
        self.aggregation = aggregation;
        self
    }

    /// Set multiplicative utility weight.
    pub fn weight(mut self, weight: UtilityValue) -> Self {
        self.weight = weight;
        self
    }

    /// Set incumbent hysteresis multiplier (`>= 1.0`) and additive bonus (`>= 0.0`).
    pub fn hysteresis(mut self, multiplier: UtilityValue, additive: UtilityValue) -> Self {
        self.hysteresis_multiplier = multiplier;
        self.hysteresis_additive = additive;
        self
    }

    /// Append a consideration axis over the full `[0, 1]` domain.
    pub fn consideration(mut self, source: InputSource, curve: ResponseCurve) -> Self {
        self.considerations.push(ConsiderationDef {
            source,
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve,
        });
        self
    }

    /// Append a consideration axis with a custom `[domain_min, domain_max]` clamp window.
    pub fn consideration_window(
        mut self,
        source: InputSource,
        domain_min: NormalizedScore,
        domain_max: NormalizedScore,
        curve: ResponseCurve,
    ) -> Self {
        self.considerations.push(ConsiderationDef {
            source,
            domain_min,
            domain_max,
            curve,
        });
        self
    }

    /// Set minimum commit ticks before equal-or-lower priority preemption.
    pub fn min_commit(mut self, ticks: TickDelta) -> Self {
        self.min_commit_ticks = ticks;
        self
    }

    /// Set post-exit cooldown ticks.
    pub fn cooldown(mut self, ticks: TickDelta) -> Self {
        self.cooldown_ticks = ticks;
        self
    }

    /// Set absolute execution deadline duration (`>= 1`).
    pub fn max_duration(mut self, ticks: TickDelta) -> Self {
        self.max_duration_ticks = Some(ticks);
        self
    }

    /// Require a lease from `pool` for `lease_ticks` (`>= 1`).
    pub fn quota(mut self, pool: PoolHandle, lease_ticks: TickDelta) -> Self {
        self.quota_pool = Some(pool.0);
        self.quota_lease_ticks = lease_ticks;
        self
    }

    /// Set committed intent delivery semantics.
    pub fn delivery(mut self, delivery: ActionDeliveryPolicy) -> Self {
        self.delivery = delivery;
        self
    }
}

#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub(crate) struct ScopeDraft {
    pub id: ScopeId,
    pub parent: Option<ScopeId>,
    pub unhandled_completion: UnhandledCompletionPolicy,
    pub failure_target: Option<ScopeId>,
    pub actions: Vec<ActionId>,
    pub transitions: Vec<TransitionDraft>,
}

#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub(crate) struct TransitionDraft {
    pub from: ScopeId,
    pub to: ScopeId,
    pub tier: u8,
    pub priority: u16,
    pub declaration_order: u16,
    pub trigger: TransitionTrigger,
    pub slot_writes: Vec<SlotWrite>,
}

#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PoolDraft {
    pub id: PoolId,
    pub capacity: u32,
    pub keyed_by_target_slot: bool,
}

/// Validated compiled brain paired with its offline debug symbols.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct BuiltBrain {
    /// Runtime-bound flat compiled brain.
    pub brain: CompiledBrain<'static>,
    /// Offline human-readable names for scopes, actions, pools, and slots.
    pub symbols: DebugSymbolTable,
}

/// Offline builder for authoring Krisix brains with typed handles and static checks.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct BrainBuilder {
    pub(crate) num_channels: u8,
    pub(crate) default_cadence_period: u32,
    pub(crate) root_scope: Option<ScopeId>,
    pub(crate) scopes: Vec<ScopeDraft>,
    pub(crate) actions: Vec<ActionDraft>,
    pub(crate) lut_table: Vec<NormalizedScore>,
    pub(crate) transient_slots: Vec<SlotDef>,
    pub(crate) persistent_slots: Vec<SlotDef>,
    pub(crate) quota_pools: Vec<PoolDraft>,
    pub(crate) symbols: DebugSymbolTable,
    pub(crate) overflowed: bool,
    pub(crate) invalid_handle: bool,
}

#[cfg(feature = "alloc")]
impl BrainBuilder {
    /// Create a new brain builder with `num_channels` orthogonal channels and `default_cadence_period`.
    pub fn new(num_channels: u8, default_cadence_period: u32) -> Self {
        Self {
            num_channels,
            default_cadence_period,
            root_scope: None,
            scopes: Vec::new(),
            actions: Vec::new(),
            lut_table: Vec::new(),
            transient_slots: Vec::new(),
            persistent_slots: Vec::new(),
            quota_pools: Vec::new(),
            symbols: DebugSymbolTable::default(),
            overflowed: false,
            invalid_handle: false,
        }
    }

    /// Register a human-readable debug name for an input axis (`SectionKind::DEBUG_SYMBOLS`).
    pub fn add_input_name(&mut self, key: krisix::identity::InputKey, name: &str) {
        self.symbols.inputs.insert(key, String::from(name));
    }

    /// Register a global shared quota pool (`capacity = 1` for exclusive slots, `N` for tokens).
    pub fn add_quota_pool(
        &mut self,
        name: &str,
        capacity: u32,
        keyed_by_target_slot: bool,
    ) -> PoolHandle {
        if self.quota_pools.len() >= usize::from(u16::MAX) {
            self.overflowed = true;
            return PoolHandle(PoolId(u16::MAX));
        }
        let id = PoolId(self.quota_pools.len() as u16);
        self.quota_pools.push(PoolDraft {
            id,
            capacity,
            keyed_by_target_slot,
        });
        self.symbols.quota_pools.insert(id, String::from(name));
        PoolHandle(id)
    }

    /// Declare a generation-stamped transient slot reset on every scope entry.
    pub fn add_transient_slot(&mut self, name: &str, initial: SlotValue) -> TransientSlotHandle {
        if self.transient_slots.len() >= usize::from(u16::MAX) {
            self.overflowed = true;
            return TransientSlotHandle(u16::MAX);
        }
        let idx = self.transient_slots.len() as u16;
        self.transient_slots.push(SlotDef { initial });
        self.symbols.transient_slots.insert(idx, String::from(name));
        TransientSlotHandle(idx)
    }

    /// Declare a persistent slot retained across scope entries.
    pub fn add_persistent_slot(&mut self, name: &str, initial: SlotValue) -> PersistentSlotHandle {
        if self.persistent_slots.len() >= usize::from(u16::MAX) {
            self.overflowed = true;
            return PersistentSlotHandle(u16::MAX);
        }
        let idx = self.persistent_slots.len() as u16;
        self.persistent_slots.push(SlotDef { initial });
        self.symbols
            .persistent_slots
            .insert(idx, String::from(name));
        PersistentSlotHandle(idx)
    }

    /// Register a validated lookup table (at least 2 samples).
    pub fn add_lut(&mut self, samples: &[NormalizedScore]) -> Result<LutHandle, CookError> {
        if samples.len() < 2 || samples.len() > usize::from(u16::MAX) {
            return Err(CookError::InvalidBrain);
        }
        let offset =
            u32::try_from(self.lut_table.len()).map_err(|_| CookError::CapacityExceeded)?;
        self.lut_table.extend_from_slice(samples);
        Ok(LutHandle {
            offset,
            len: samples.len() as u16,
        })
    }

    /// Register a lookup table and statically enforce monotonicity.
    pub fn add_monotonic_lut(
        &mut self,
        samples: &[NormalizedScore],
    ) -> Result<LutHandle, CookError> {
        validate::validate_monotonic_lut(samples)?;
        self.add_lut(samples)
    }

    /// Register a new action and return its typed handle.
    pub fn add_action(&mut self, name: &str, draft: ActionDraft) -> ActionHandle {
        if self.actions.len() >= usize::from(u16::MAX) {
            self.overflowed = true;
            return ActionHandle(ActionId(u16::MAX));
        }
        let id = ActionId(self.actions.len() as u16);
        self.actions.push(draft);
        self.symbols.actions.insert(id, String::from(name));
        ActionHandle(id)
    }

    /// Register a new `StateScope`. The first declared scope becomes the default root scope.
    pub fn add_scope(
        &mut self,
        name: &str,
        parent: Option<ScopeHandle>,
        unhandled_completion: UnhandledCompletionPolicy,
    ) -> ScopeHandle {
        if self.scopes.len() >= usize::from(u16::MAX) {
            self.overflowed = true;
            return ScopeHandle(ScopeId(u16::MAX));
        }
        let id = ScopeId(self.scopes.len() as u16);
        if self.root_scope.is_none() {
            self.root_scope = Some(id);
        }
        self.scopes.push(ScopeDraft {
            id,
            parent: parent.map(|p| p.0),
            unhandled_completion,
            failure_target: None,
            actions: Vec::new(),
            transitions: Vec::new(),
        });
        self.symbols.scopes.insert(id, String::from(name));
        ScopeHandle(id)
    }

    /// Explicitly select the root scope entered on agent spawn.
    pub fn set_root_scope(&mut self, scope: ScopeHandle) {
        self.root_scope = Some(scope.0);
    }

    /// Set the explicit destination scope used by `UnhandledCompletionPolicy::FailScope`.
    pub fn set_failure_target(&mut self, scope: ScopeHandle, target: ScopeHandle) {
        if let Some(s) = self.scopes.get_mut(usize::from(scope.0.0)) {
            s.failure_target = Some(target.0);
        } else {
            self.invalid_handle = true;
        }
    }

    /// Attach an eligible action to `scope`.
    pub fn scope_action(&mut self, scope: ScopeHandle, action: ActionHandle) {
        if let Some(s) = self.scopes.get_mut(usize::from(scope.0.0)) {
            s.actions.push(action.0);
        } else {
            self.invalid_handle = true;
        }
    }

    /// Attach a priority-ordered transition leaving `from` and entering `to`.
    pub fn add_transition(
        &mut self,
        from: ScopeHandle,
        to: ScopeHandle,
        tier: u8,
        priority: u16,
        trigger: TransitionTrigger,
        slot_writes: &[SlotWrite],
    ) {
        if let Some(s) = self.scopes.get_mut(usize::from(from.0.0)) {
            if s.transitions.len() >= usize::from(u16::MAX) {
                self.overflowed = true;
                return;
            }
            let declaration_order = s.transitions.len() as u16;
            s.transitions.push(TransitionDraft {
                from: from.0,
                to: to.0,
                tier,
                priority,
                declaration_order,
                trigger,
                slot_writes: slot_writes.to_vec(),
            });
        } else {
            self.invalid_handle = true;
        }
    }

    /// Lower, statically validate, and bind this builder into a runtime-ready [BuiltBrain].
    pub fn build(self) -> Result<BuiltBrain, CookError> {
        lower_builder(self)
    }
}
