//! Flat compiled brain definitions, semantic validation, and canonical identity.

pub use crate::quota::QuotaBindings;
use crate::{
    buf::RoBuf,
    error::KrisixError,
    identity::{
        ActionId, ChannelId, CooldownGroupId, InputKey, PoolId, ProbeKind, ScopeId, TargetKey,
    },
    intent::{ResourceMask, UnhandledCompletionPolicy},
    score::{NormalizedScore, UtilityValue},
    snapshot::CanonicalHasher,
    tick::TickDelta,
};

/// Maximum supported orthogonal action channels per brain.
pub const MAX_CHANNELS: u8 = 32;

/// Maximum supported scope nesting depth for stack-safe `#![no_std]` traversal.
pub const MAX_SCOPE_DEPTH: usize = 64;

/// Maximum supported polynomial curve exponent.
pub const MAX_POLY_EXPONENT: u8 = 16;

/// Half-open index range into a flat table inside a [CompiledBrain].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexRange {
    /// Start index in the flat table.
    pub start: u32,
    /// Number of contiguous items.
    pub len: u32,
}

impl IndexRange {
    /// Construct a new range.
    pub const fn new(start: u32, len: u32) -> Self {
        Self { start, len }
    }

    /// Borrow the slice covered by this range if within bounds.
    #[inline]
    pub fn slice<'a, T>(&self, table: &'a [T]) -> Option<&'a [T]> {
        let start = usize::try_from(self.start).ok()?;
        let len = usize::try_from(self.len).ok()?;
        let end = start.checked_add(len)?;
        table.get(start..end)
    }

    /// Validate that this range fits inside `table_len`.
    pub fn check_bounds(&self, table_len: usize) -> Result<(), KrisixError> {
        let start = usize::try_from(self.start).map_err(|_| KrisixError::InvalidBrain)?;
        let len = usize::try_from(self.len).map_err(|_| KrisixError::InvalidBrain)?;
        let end = start.checked_add(len).ok_or(KrisixError::InvalidBrain)?;
        if end > table_len {
            return Err(KrisixError::InvalidBrain);
        }
        Ok(())
    }
}

/// Deterministic value stored in an agent or group slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotValue {
    /// Boolean flag.
    Bool(bool),
    /// Signed 32-bit counter.
    Int(i32),
    /// Canonical score in `[0, 1]`.
    Score(NormalizedScore),
    /// Stable target identity.
    Target(TargetKey),
}

impl SlotValue {
    /// Return whether two slot values share the same discriminant kind.
    pub const fn same_kind(self, other: Self) -> bool {
        matches!(
            (self, other),
            (Self::Bool(_), Self::Bool(_))
                | (Self::Int(_), Self::Int(_))
                | (Self::Score(_), Self::Score(_))
                | (Self::Target(_), Self::Target(_))
        )
    }

    /// Feed canonical encoding into a [CanonicalHasher].
    pub(crate) fn hash_into(self, h: &mut CanonicalHasher) {
        match self {
            Self::Bool(b) => {
                h.update(&[0]);
                h.update(&[u8::from(b)]);
            }
            Self::Int(v) => {
                h.update(&[1]);
                h.update(&v.to_le_bytes());
            }
            Self::Score(s) => {
                h.update(&[2]);
                h.update(&s.to_bits().to_le_bytes());
            }
            Self::Target(t) => {
                h.update(&[3]);
                h.update_target_key(t);
            }
        }
    }
}

/// Declared slot schema entry with its canonical initial value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotDef {
    /// Default value at spawn, scope activation or group registration.
    pub initial: SlotValue,
}

/// Index and lifetime of a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SlotKey {
    /// Reset on activation.
    Transient(u16),
    /// Retained across activations.
    Persistent(u16),
    /// Read-only host group blackboard.
    Group(u16),
}
impl SlotKey {
    pub(crate) fn parts(self) -> (u8, u16) {
        match self {
            Self::Transient(i) => (0, i),
            Self::Persistent(i) => (1, i),
            Self::Group(i) => (2, i),
        }
    }
    fn definition(self, spec: &BrainSpec<'_>) -> Result<SlotDef, KrisixError> {
        match self {
            Self::Transient(i) => spec.transient_slots.get(usize::from(i)),
            Self::Group(i) => spec.group_slots.get(usize::from(i)),
            Self::Persistent(i) => spec.persistent_slots.get(usize::from(i)),
        }
        .copied()
        .ok_or(KrisixError::InvalidBrain)
    }
    fn hash_into(self, h: &mut CanonicalHasher) {
        let (tag, index) = self.parts();
        h.update(&[tag]);
        h.update(&index.to_le_bytes());
    }
}
/// One host assignment in an atomic batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotUpdate {
    /// Destination.
    pub key: SlotKey,
    /// Value matching the declared kind.
    pub value: SlotValue,
}

/// Action-side mutation applied to a slot when a transition fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotWrite {
    /// Destination.
    pub key: SlotKey,
    /// Mutation to apply.
    pub op: SlotWriteOp,
}

/// Deterministic slot mutation operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotWriteOp {
    /// Replace slot value with a constant.
    Set(SlotValue),
    /// Saturating add on an `Int` slot.
    AddInt(i32),
}

/// Policy when a [ProbeKind] observation returns unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnavailableProbePolicy {
    /// Mark the candidate pair ineligible.
    RejectCandidate,
    /// Substitute a deterministic fallback score.
    Fallback(NormalizedScore),
}

/// Observation source read by one IAUS consideration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputSource {
    /// Boolean or score after Stage 1 writes.
    Slot {
        /// Source slot.
        key: SlotKey,
    },
    /// Agent-only input queried with `TargetKey::None`.
    Agent(InputKey),
    /// Target-paired input queried with the candidate's concrete `TargetKey`.
    /// Only targeted actions may use this source.
    TargetPaired(InputKey),
    /// Spatial probe queried via [crate::world::WorldView::spatial_probe].
    SpatialProbe {
        /// Probe operation selector.
        kind: ProbeKind,
        /// Handling when the probe is unavailable.
        on_unavailable: UnavailableProbePolicy,
    },
}

/// Deterministic response curve mapping normalized domain `t in [0, 1]` to `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ResponseCurve {
    /// Exact-endpoint linear interpolation between `y0` and `y1`.
    Linear {
        /// Output at `t == 0.0`.
        y0: NormalizedScore,
        /// Output at `t == 1.0`.
        y1: NormalizedScore,
    },
    /// Threshold step returning `below` for `t < threshold` and `above` otherwise.
    Step {
        /// Split point in `[0, 1]`.
        threshold: NormalizedScore,
        /// Output strictly below `threshold`.
        below: NormalizedScore,
        /// Output at or above `threshold`.
        above: NormalizedScore,
    },
    /// Cubic smoothstep `t^2 * (3 - 2t)` mapped between `y0` and `y1`.
    Smoothstep {
        /// Output at `t == 0.0`.
        y0: NormalizedScore,
        /// Output at `t == 1.0`.
        y1: NormalizedScore,
    },
    /// Monomial `t^exponent` (fixed left-to-right multiplication) mapped between `y0` and `y1`.
    Polynomial {
        /// Positive exponent in `1..=MAX_POLY_EXPONENT`.
        exponent: u8,
        /// Output at `t == 0.0`.
        y0: NormalizedScore,
        /// Output at `t == 1.0`.
        y1: NormalizedScore,
    },
    /// Transcendental-free rational S-curve `g(u) = ((1 + k) * u) / (1 + k * |u|)` for `k >= 0`.
    RationalSigmoid {
        /// Finite nonnegative steepness (`0.0` is linear; higher is steeper around `0.5`).
        k: f32,
        /// Output at `t == 0.0`.
        y0: NormalizedScore,
        /// Output at `t == 1.0`.
        y1: NormalizedScore,
    },
    /// Pre-baked piecewise-linear lookup table stored in [CompiledBrain].
    BakedLut {
        /// Start index in the brain's LUT table.
        offset: u32,
        /// Number of samples (`>= 2`).
        len: u16,
    },
}

impl ResponseCurve {
    /// Identity ramp `f(t) = t` mapping `[0, 1] -> [0, 1]`.
    pub const fn identity() -> Self {
        Self::Linear {
            y0: NormalizedScore::ZERO,
            y1: NormalizedScore::ONE,
        }
    }

    /// Linear ramp mapping `0.0 -> y0` and `1.0 -> y1`.
    pub const fn linear(y0: NormalizedScore, y1: NormalizedScore) -> Self {
        Self::Linear { y0, y1 }
    }

    /// Unit cubic smoothstep mapping `[0, 1] -> [0, 1]`.
    pub const fn smoothstep() -> Self {
        Self::Smoothstep {
            y0: NormalizedScore::ZERO,
            y1: NormalizedScore::ONE,
        }
    }

    /// Unit monomial `t^exponent` mapping `[0, 1] -> [0, 1]`.
    pub const fn polynomial(exponent: u8) -> Self {
        Self::Polynomial {
            exponent,
            y0: NormalizedScore::ZERO,
            y1: NormalizedScore::ONE,
        }
    }
}

/// One authored consideration axis inside an action.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsiderationDef {
    /// Frozen input source.
    pub source: InputSource,
    /// Lower clamp of the input window in `[0, 1]`.
    pub domain_min: NormalizedScore,
    /// Upper clamp of the input window in `[0, 1]` (strictly greater than `domain_min`).
    pub domain_max: NormalizedScore,
    /// Curve evaluated on the normalized window.
    pub curve: ResponseCurve,
}

/// Rule combining consideration scores into an action's base `[0, 1]` score.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Aggregation {
    /// Raw product in fixed authored order.
    Product,
    /// Dave Mark's IAUS make-up compensation preserving exact `[0, 1]` bounds.
    CompensatedProduct,
    /// Minimum score across all considerations.
    Minimum,
}

/// Delivery policy stamped onto committed `IntentEvent::Enter` edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionDeliveryPolicy {
    /// Reconcile continuously with the current slot.
    Continuous,
    /// Emit a deterministic [crate::intent::EffectId] for host deduplication across replay.
    DeduplicatedEdge,
    /// Hold external effects until tick settlement.
    DeferredUntilSettlement,
}

/// Static action definition bound into a [CompiledBrain].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActionDef {
    /// Dense identifier matching index in `actions`.
    pub id: ActionId,
    /// Target orthogonal action channel.
    pub channel: ChannelId,
    /// Priority used in tie-breaking, preemption, and global quota ranking.
    pub priority: u16,
    /// Indivisible per-agent resources required by this action.
    pub resources: ResourceMask,
    /// Whether this action pairs with candidates from `WorldView::gather_candidates`.
    pub targeted: bool,
    /// Consideration aggregator.
    pub aggregation: Aggregation,
    /// Multiplicative weight applied after aggregation.
    pub weight: UtilityValue,
    /// Hysteresis multiplier (`>= 1.0`) applied only when `(action, target)` is live incumbent.
    pub hysteresis_multiplier: UtilityValue,
    /// Additive hysteresis bonus applied only when `(action, target)` is live incumbent.
    pub hysteresis_additive: UtilityValue,
    /// Range into the brain's flat considerations table.
    pub considerations: IndexRange,
    /// Minimum ticks before equal-or-lower priority optional preemption may replace this execution.
    pub min_commit_ticks: TickDelta,
    /// Cooldown ticks applied to this action for the agent after exit.
    pub cooldown_ticks: TickDelta,
    /// Optional absolute execution deadline offset from start tick (`>= 1` when `Some`).
    pub max_duration_ticks: Option<TickDelta>,
    /// Atomic reservations required for commit.
    pub quota_bindings: QuotaBindings,
    /// Shared cooldown domain, if any.
    pub cooldown_group: Option<CooldownGroupId>,
    /// Lease duration in ticks for all bound pools (must be `>= 1`).
    pub quota_lease_ticks: TickDelta,
    /// Delivery semantics reported on `IntentEvent::Enter`.
    pub delivery: ActionDeliveryPolicy,
}

impl ActionDef {
    pub(crate) fn exit_blocks(&self, next: &Self) -> bool {
        self.cooldown_ticks.0 > 0
            && (self.id == next.id
                || self.cooldown_group.is_some() && self.cooldown_group == next.cooldown_group)
    }
}

/// Comparison operator for input and slot thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CompareOp {
    /// Strictly less than threshold.
    Lt,
    /// Less than or equal to threshold.
    Le,
    /// Strictly greater than threshold.
    Gt,
    /// Greater than or equal to threshold.
    Ge,
}

/// Completion outcomes matched by a scope transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionMatch {
    /// Match only `TaskStatus::Success`.
    Success,
    /// Match only `TaskStatus::Failure`.
    Failure,
    /// Match either `Success` or `Failure`.
    AnyTerminal,
}

/// Trigger condition for a [TransitionDef].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionTrigger {
    /// Fire when a live execution on `channel` reports a matching terminal completion.
    OnCompletion {
        /// Channel that completed.
        channel: ChannelId,
        /// Optional action filter (`None` matches any action on `channel`).
        action: Option<ActionId>,
        /// Required terminal status.
        status: CompletionMatch,
    },
    /// Fire when a mandatory host event with this code is submitted for the agent.
    OnEvent(u32),
    /// Fire when an agent-only input satisfies a threshold condition in the frozen world.
    OnInputThreshold {
        /// Agent-only observation key (`TargetKey::None`).
        input: InputKey,
        /// Comparison operator.
        op: CompareOp,
        /// Threshold in `[0, 1]`.
        threshold: NormalizedScore,
    },
    /// Fire when an agent or group slot equals `expected`.
    OnSlotEquals {
        /// Source slot.
        key: SlotKey,
        /// Expected value.
        expected: SlotValue,
    },
    /// Compare an integer or score using its canonical order.
    OnSlotCompare {
        /// Source slot.
        key: SlotKey,
        /// Ordered comparison.
        op: CompareOp,
        /// Threshold of the same kind as the slot.
        expected: SlotValue,
    },
    /// Fire unconditionally (validated acyclic at bind time).
    Always,
}

/// Priority-ordered transition from one scope to another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransitionDef {
    /// Source scope.
    pub from: ScopeId,
    /// Destination scope (may equal `from` for an explicit self-transition).
    pub to: ScopeId,
    /// Coarse priority tier (higher wins).
    pub tier: u8,
    /// Fine priority within tier (higher wins).
    pub priority: u16,
    /// Authored declaration index (smaller wins on ties).
    pub declaration_order: u16,
    /// Condition activating this transition.
    pub trigger: TransitionTrigger,
    /// Range into the brain's flat `slot_writes` table executed atomically on transition.
    pub slot_writes: IndexRange,
}

/// Static state scope definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScopeDef {
    /// Dense identifier matching index in `scopes`.
    pub id: ScopeId,
    /// Optional parent scope in the scope tree.
    pub parent: Option<ScopeId>,
    /// Depth from root (`0` when `parent` is `None`).
    pub depth: u16,
    /// Eligible action list slice in `scope_actions`.
    pub actions: IndexRange,
    /// Outgoing transitions slice in `transitions`.
    pub transitions: IndexRange,
    /// Explicit outcome when a terminal completion matches no transition.
    pub unhandled_completion: UnhandledCompletionPolicy,
    /// Destination scope used by `UnhandledCompletionPolicy::FailScope` (defaults to `parent`).
    pub failure_target: Option<ScopeId>,
}

/// Independent capacity partitions within a quota pool.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum QuotaKeying {
    /// One shared capacity.
    #[default]
    Global,
    /// Per concrete slot.
    ByTargetSlot,
    /// Per nonempty [quota subject](TargetKey::quota_subject).
    ByTarget,
    /// Per agent group.
    ByGroup,
    /// Per group and nonempty [quota subject](TargetKey::quota_subject).
    ByGroupAndTarget,
    /// Per group and concrete slot.
    ByGroupAndSlot,
    /// Per vantage cell.
    ByVantageCell,
    /// Per group and vantage cell.
    ByGroupAndVantageCell,
}
impl QuotaKeying {
    /// Whether the two rules admit at least one common target kind.
    pub fn intersects(self, other: Self) -> bool {
        use QuotaKeying::*;
        !matches!(
            (self, other),
            (
                ByTargetSlot | ByGroupAndSlot,
                ByVantageCell | ByGroupAndVantageCell
            ) | (
                ByVantageCell | ByGroupAndVantageCell,
                ByTargetSlot | ByGroupAndSlot
            )
        )
    }
    /// Whether this target can be partitioned under the pool rule.
    pub const fn accepts_target(self, target: TargetKey) -> bool {
        match self {
            Self::ByVantageCell | Self::ByGroupAndVantageCell => target.cell().is_some(),
            Self::Global | Self::ByGroup => true,
            Self::ByTarget | Self::ByGroupAndTarget => !matches!(target, TargetKey::None),
            Self::ByTargetSlot | Self::ByGroupAndSlot => matches!(target, TargetKey::Slot(_)),
        }
    }
}
/// Static definition of a shared quota pool (ADR-0005).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuotaPoolDef {
    /// Dense identifier matching index in `quota_pools`.
    pub id: PoolId,
    /// Maximum simultaneous live leases (`1` for exclusive slots, `N` for shared tokens).
    pub capacity: u32,
    /// Partition rule.
    pub keying: QuotaKeying,
}

/// Borrowed flat blueprint passed to [CompiledBrain::bind].
#[derive(Debug, Clone, Copy)]
pub struct BrainSpec<'a> {
    /// Number of fixed orthogonal action channels (`1..=MAX_CHANNELS`).
    pub num_channels: u8,
    /// Initial scope assigned to newly spawned agents.
    pub root_scope: ScopeId,
    /// Positive default optional cadence period (`1` evaluates every tick).
    pub default_cadence_period: u32,
    /// Flat scope definitions.
    pub scopes: &'a [ScopeDef],
    /// Flat scope-to-action index list.
    pub scope_actions: &'a [ActionId],
    /// Flat action definitions.
    pub actions: &'a [ActionDef],
    /// Flat consideration definitions.
    pub considerations: &'a [ConsiderationDef],
    /// Flat pre-baked LUT sample table.
    pub lut_table: &'a [NormalizedScore],
    /// Flat transition definitions.
    pub transitions: &'a [TransitionDef],
    /// Flat slot write instructions.
    pub slot_writes: &'a [SlotWrite],
    /// Transient slot declarations (reset on every scope entry).
    pub transient_slots: &'a [SlotDef],
    /// Persistent slot declarations (kept across scope entries).
    pub persistent_slots: &'a [SlotDef],
    /// Host-driven group schema.
    pub group_slots: &'a [SlotDef],
    /// Number of shared cooldown groups.
    pub num_cooldown_groups: u16,
    /// Global quota pool definitions.
    pub quota_pools: &'a [QuotaPoolDef],
}

/// Validated, immutable compiled brain ready for zero-allocation execution.
#[derive(Debug, Clone)]
pub struct CompiledBrain<'a> {
    hash: [u8; 32],
    num_channels: u8,
    root_scope: ScopeId,
    default_cadence_period: u32,
    scopes: RoBuf<'a, ScopeDef>,
    scope_actions: RoBuf<'a, ActionId>,
    actions: RoBuf<'a, ActionDef>,
    considerations: RoBuf<'a, ConsiderationDef>,
    lut_table: RoBuf<'a, NormalizedScore>,
    transitions: RoBuf<'a, TransitionDef>,
    slot_writes: RoBuf<'a, SlotWrite>,
    transient_slots: RoBuf<'a, SlotDef>,
    persistent_slots: RoBuf<'a, SlotDef>,
    /// Host-driven group schema.
    group_slots: RoBuf<'a, SlotDef>,
    /// Number of shared cooldown groups.
    num_cooldown_groups: u16,
    quota_pools: RoBuf<'a, QuotaPoolDef>,
}

/// Owned brain storage available under the `alloc` feature.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct OwnedBrainSpec {
    /// Number of fixed orthogonal action channels (`1..=MAX_CHANNELS`).
    pub num_channels: u8,
    /// Initial scope assigned to newly spawned agents.
    pub root_scope: ScopeId,
    /// Positive default optional cadence period (`1` evaluates every tick).
    pub default_cadence_period: u32,
    /// Flat scope definitions.
    pub scopes: alloc::boxed::Box<[ScopeDef]>,
    /// Flat scope-to-action index list.
    pub scope_actions: alloc::boxed::Box<[ActionId]>,
    /// Flat action definitions.
    pub actions: alloc::boxed::Box<[ActionDef]>,
    /// Flat consideration definitions.
    pub considerations: alloc::boxed::Box<[ConsiderationDef]>,
    /// Flat pre-baked LUT sample table.
    pub lut_table: alloc::boxed::Box<[NormalizedScore]>,
    /// Flat transition definitions.
    pub transitions: alloc::boxed::Box<[TransitionDef]>,
    /// Flat slot write instructions.
    pub slot_writes: alloc::boxed::Box<[SlotWrite]>,
    /// Transient slot declarations.
    pub transient_slots: alloc::boxed::Box<[SlotDef]>,
    /// Persistent slot declarations.
    pub persistent_slots: alloc::boxed::Box<[SlotDef]>,
    /// Host-driven group schema.
    pub group_slots: alloc::boxed::Box<[SlotDef]>,
    /// Number of shared cooldown groups.
    pub num_cooldown_groups: u16,
    /// Global quota pool definitions.
    pub quota_pools: alloc::boxed::Box<[QuotaPoolDef]>,
}

impl<'a> CompiledBrain<'a> {
    /// Validate and bind a borrowed [`BrainSpec`] without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidBrain`] if any scope, action, consideration, LUT range,
    /// transition, slot write, or quota pool violates structural or numeric invariants.
    pub fn bind(spec: BrainSpec<'a>) -> Result<Self, KrisixError> {
        validate_spec(&spec)?;
        let hash = compute_brain_hash(&spec);
        Ok(Self {
            hash,
            num_channels: spec.num_channels,
            root_scope: spec.root_scope,
            default_cadence_period: spec.default_cadence_period,
            scopes: RoBuf::borrowed(spec.scopes),
            scope_actions: RoBuf::borrowed(spec.scope_actions),
            actions: RoBuf::borrowed(spec.actions),
            considerations: RoBuf::borrowed(spec.considerations),
            lut_table: RoBuf::borrowed(spec.lut_table),
            transitions: RoBuf::borrowed(spec.transitions),
            slot_writes: RoBuf::borrowed(spec.slot_writes),
            transient_slots: RoBuf::borrowed(spec.transient_slots),
            persistent_slots: RoBuf::borrowed(spec.persistent_slots),
            group_slots: RoBuf::borrowed(spec.group_slots),
            num_cooldown_groups: spec.num_cooldown_groups,
            quota_pools: RoBuf::borrowed(spec.quota_pools),
        })
    }

    /// Canonical BLAKE3 digest uniquely identifying this compiled brain definition.
    pub const fn hash(&self) -> [u8; 32] {
        self.hash
    }

    /// Number of fixed action channels.
    pub const fn num_channels(&self) -> u8 {
        self.num_channels
    }

    /// Root scope entered on agent spawn.
    pub const fn root_scope(&self) -> ScopeId {
        self.root_scope
    }

    /// Positive default optional cadence period.
    pub const fn default_cadence_period(&self) -> u32 {
        self.default_cadence_period
    }

    /// Bound scope table.
    pub fn scopes(&self) -> &[ScopeDef] {
        &self.scopes
    }

    /// Look up a bound scope by [ScopeId].
    #[inline]
    pub fn scope(&self, id: ScopeId) -> Option<&ScopeDef> {
        self.scopes.get(usize::from(id.0))
    }

    /// Bound scope-action table.
    pub fn scope_actions(&self) -> &[ActionId] {
        &self.scope_actions
    }

    /// Bound action table.
    pub fn actions(&self) -> &[ActionDef] {
        &self.actions
    }

    /// Look up a bound action by [ActionId].
    #[inline]
    pub fn action(&self, id: ActionId) -> Option<&ActionDef> {
        self.actions.get(usize::from(id.0))
    }

    /// Bound consideration table.
    pub fn considerations(&self) -> &[ConsiderationDef] {
        &self.considerations
    }

    /// Bound LUT sample table.
    pub fn lut_table(&self) -> &[NormalizedScore] {
        &self.lut_table
    }

    /// Bound transition table.
    pub fn transitions(&self) -> &[TransitionDef] {
        &self.transitions
    }

    /// Bound slot write table.
    pub fn slot_writes(&self) -> &[SlotWrite] {
        &self.slot_writes
    }

    /// Transient slot declarations.
    pub fn transient_slots(&self) -> &[SlotDef] {
        &self.transient_slots
    }

    /// Host-managed group slot declarations.
    pub fn group_slots(&self) -> &[SlotDef] {
        &self.group_slots
    }
    /// Number of shared cooldown groups.
    pub fn num_cooldown_groups(&self) -> u16 {
        self.num_cooldown_groups
    }
    /// Persistent agent slot schema.
    pub fn persistent_slots(&self) -> &[SlotDef] {
        &self.persistent_slots
    }

    /// Quota pool declarations.
    pub fn quota_pools(&self) -> &[QuotaPoolDef] {
        &self.quota_pools
    }

    /// Look up a bound quota pool by [PoolId].
    #[inline]
    pub fn quota_pool(&self, id: PoolId) -> Option<&QuotaPoolDef> {
        self.quota_pools.get(usize::from(id.0))
    }

    /// Borrow a validated [BrainSpec] view of this brain.
    pub fn as_spec(&self) -> BrainSpec<'_> {
        BrainSpec {
            num_channels: self.num_channels,
            root_scope: self.root_scope,
            default_cadence_period: self.default_cadence_period,
            scopes: &self.scopes,
            scope_actions: &self.scope_actions,
            actions: &self.actions,
            considerations: &self.considerations,
            lut_table: &self.lut_table,
            transitions: &self.transitions,
            slot_writes: &self.slot_writes,
            transient_slots: &self.transient_slots,
            persistent_slots: &self.persistent_slots,
            group_slots: &self.group_slots,
            num_cooldown_groups: self.num_cooldown_groups,
            quota_pools: &self.quota_pools,
        }
    }
}

#[cfg(feature = "alloc")]
impl CompiledBrain<'static> {
    /// Validate and bind an owned [`OwnedBrainSpec`], storing immutable tables in `Arc<[T]>`
    /// for `O(1)` cloning.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidBrain`] if any table violates [`CompiledBrain::bind`]
    /// validation invariants.
    pub fn bind_owned(owned: OwnedBrainSpec) -> Result<Self, KrisixError> {
        let spec = BrainSpec {
            num_channels: owned.num_channels,
            root_scope: owned.root_scope,
            default_cadence_period: owned.default_cadence_period,
            scopes: &owned.scopes,
            scope_actions: &owned.scope_actions,
            actions: &owned.actions,
            considerations: &owned.considerations,
            lut_table: &owned.lut_table,
            transitions: &owned.transitions,
            slot_writes: &owned.slot_writes,
            transient_slots: &owned.transient_slots,
            persistent_slots: &owned.persistent_slots,
            group_slots: &owned.group_slots,
            num_cooldown_groups: owned.num_cooldown_groups,
            quota_pools: &owned.quota_pools,
        };
        validate_spec(&spec)?;
        let hash = compute_brain_hash(&spec);
        Ok(Self {
            hash,
            num_channels: owned.num_channels,
            root_scope: owned.root_scope,
            default_cadence_period: owned.default_cadence_period,
            scopes: RoBuf::owned(owned.scopes),
            scope_actions: RoBuf::owned(owned.scope_actions),
            actions: RoBuf::owned(owned.actions),
            considerations: RoBuf::owned(owned.considerations),
            lut_table: RoBuf::owned(owned.lut_table),
            transitions: RoBuf::owned(owned.transitions),
            slot_writes: RoBuf::owned(owned.slot_writes),
            transient_slots: RoBuf::owned(owned.transient_slots),
            persistent_slots: RoBuf::owned(owned.persistent_slots),
            group_slots: RoBuf::owned(owned.group_slots),
            num_cooldown_groups: owned.num_cooldown_groups,
            quota_pools: RoBuf::owned(owned.quota_pools),
        })
    }
}

impl ConsiderationDef {
    pub(crate) fn validate(&self, lut_len: usize) -> Result<(), KrisixError> {
        if self.domain_min >= self.domain_max {
            return Err(KrisixError::InvalidBrain);
        }
        match self.curve {
            ResponseCurve::Linear { .. }
            | ResponseCurve::Step { .. }
            | ResponseCurve::Smoothstep { .. } => {}
            ResponseCurve::Polynomial { exponent, .. } => {
                if exponent == 0 || exponent > MAX_POLY_EXPONENT {
                    return Err(KrisixError::InvalidBrain);
                }
            }
            ResponseCurve::RationalSigmoid { k, .. } => {
                let Ok(uv) = UtilityValue::try_new(k) else {
                    return Err(KrisixError::InvalidBrain);
                };
                if uv.to_bits() != k.to_bits() {
                    return Err(KrisixError::InvalidBrain);
                }
            }
            ResponseCurve::BakedLut { offset, len } => {
                if len < 2 {
                    return Err(KrisixError::InvalidBrain);
                }
                IndexRange::new(offset, u32::from(len)).check_bounds(lut_len)?;
            }
        }
        Ok(())
    }
}

fn validate_spec(spec: &BrainSpec<'_>) -> Result<(), KrisixError> {
    if spec.num_channels == 0 || spec.num_channels > MAX_CHANNELS {
        return Err(KrisixError::InvalidBrain);
    }
    if spec.default_cadence_period == 0 || spec.scopes.is_empty() {
        return Err(KrisixError::InvalidBrain);
    }
    if usize::from(spec.root_scope.0) >= spec.scopes.len() {
        return Err(KrisixError::InvalidBrain);
    }
    if spec.transitions.len() > u32::MAX as usize
        || spec.scopes.len() > usize::from(u16::MAX)
        || spec.actions.len() > usize::from(u16::MAX)
        || spec.quota_pools.len() > usize::from(u16::MAX)
        || spec.transient_slots.len() > usize::from(u16::MAX)
        || spec.group_slots.len() > usize::from(u16::MAX)
        || spec.persistent_slots.len() > usize::from(u16::MAX)
    {
        return Err(KrisixError::InvalidBrain);
    }

    // Validate quota pools.
    for (idx, pool) in spec.quota_pools.iter().enumerate() {
        if usize::from(pool.id.0) != idx || pool.capacity == 0 {
            return Err(KrisixError::InvalidBrain);
        }
    }

    // Validate considerations and LUT references.
    for c in spec.considerations {
        c.validate(spec.lut_table.len())?;
        if let InputSource::Slot { key } = c.source
            && !matches!(
                key.definition(spec)?.initial,
                SlotValue::Bool(_) | SlotValue::Score(_)
            )
        {
            return Err(KrisixError::InvalidBrain);
        }
    }

    // Validate actions.
    for (idx, action) in spec.actions.iter().enumerate() {
        if usize::from(action.id.0) != idx || action.channel.0 >= spec.num_channels {
            return Err(KrisixError::InvalidBrain);
        }
        if action.hysteresis_multiplier.get() < 1.0 {
            return Err(KrisixError::InvalidBrain);
        }
        if action.max_duration_ticks == Some(TickDelta(0)) {
            return Err(KrisixError::InvalidBrain);
        }
        if action
            .cooldown_group
            .is_some_and(|id| id.0 >= spec.num_cooldown_groups)
            || QuotaBindings::from_raw_pair(action.quota_bindings.as_array()).is_err()
        {
            return Err(KrisixError::InvalidBrain);
        }
        let mut first = None;
        for pool in action.quota_bindings.iter() {
            let Some(pdef) = spec.quota_pools.get(usize::from(pool.0)) else {
                return Err(KrisixError::InvalidBrain);
            };
            if first.is_some_and(|k| !pdef.keying.intersects(k)) {
                return Err(KrisixError::InvalidBrain);
            }
            first = Some(pdef.keying);
            if action.quota_lease_ticks.0 == 0
                || (!pdef.keying.accepts_target(TargetKey::None) && !action.targeted)
            {
                return Err(KrisixError::InvalidBrain);
            }
        }
        let considerations = action
            .considerations
            .slice(spec.considerations)
            .ok_or(KrisixError::InvalidBrain)?;
        if !action.targeted
            && considerations
                .iter()
                .any(|c| matches!(c.source, InputSource::TargetPaired(_)))
        {
            return Err(KrisixError::InvalidBrain);
        }
    }

    // Validate slot writes.
    for write in spec.slot_writes {
        if matches!(write.key, SlotKey::Group(_)) {
            return Err(KrisixError::InvalidBrain);
        }
        let def = write.key.definition(spec)?;
        match write.op {
            SlotWriteOp::Set(val) => {
                if !def.initial.same_kind(val) {
                    return Err(KrisixError::InvalidBrain);
                }
            }
            SlotWriteOp::AddInt(_) => {
                if !matches!(def.initial, SlotValue::Int(_)) {
                    return Err(KrisixError::InvalidBrain);
                }
            }
        }
    }

    // Validate transitions.
    for tr in spec.transitions {
        if usize::from(tr.from.0) >= spec.scopes.len() || usize::from(tr.to.0) >= spec.scopes.len()
        {
            return Err(KrisixError::InvalidBrain);
        }
        tr.slot_writes.check_bounds(spec.slot_writes.len())?;
        match tr.trigger {
            TransitionTrigger::OnCompletion {
                channel, action, ..
            } => {
                if channel.0 >= spec.num_channels {
                    return Err(KrisixError::InvalidBrain);
                }
                if let Some(a) = action {
                    let Some(act_def) = spec.actions.get(usize::from(a.0)) else {
                        return Err(KrisixError::InvalidBrain);
                    };
                    if act_def.channel != channel {
                        return Err(KrisixError::InvalidBrain);
                    }
                }
            }
            TransitionTrigger::OnSlotEquals { key, expected }
            | TransitionTrigger::OnSlotCompare { key, expected, .. } => {
                let def = key.definition(spec)?;
                if matches!(tr.trigger, TransitionTrigger::OnSlotCompare { .. })
                    && !matches!(expected, SlotValue::Int(_) | SlotValue::Score(_))
                {
                    return Err(KrisixError::InvalidBrain);
                }
                if !def.initial.same_kind(expected) {
                    return Err(KrisixError::InvalidBrain);
                }
            }
            TransitionTrigger::OnEvent(_)
            | TransitionTrigger::OnInputThreshold { .. }
            | TransitionTrigger::Always => {}
        }
    }

    // Validate shared scope_actions table once in `O(A)` before per-scope range checks.
    for &aid in spec.scope_actions {
        if usize::from(aid.0) >= spec.actions.len() {
            return Err(KrisixError::InvalidBrain);
        }
    }

    // Validate scopes, parent hierarchy acyclicity, and depth consistency.
    for (idx, scope) in spec.scopes.iter().enumerate() {
        if usize::from(scope.id.0) != idx {
            return Err(KrisixError::InvalidBrain);
        }
        scope.actions.check_bounds(spec.scope_actions.len())?;
        scope.transitions.check_bounds(spec.transitions.len())?;
        let trs = scope
            .transitions
            .slice(spec.transitions)
            .ok_or(KrisixError::InvalidBrain)?;
        if trs.len() > usize::from(u16::MAX) {
            return Err(KrisixError::InvalidBrain);
        }
        for tr in trs {
            if tr.from != scope.id {
                return Err(KrisixError::InvalidBrain);
            }
            if matches!(tr.trigger, TransitionTrigger::Always) && tr.to == tr.from {
                return Err(KrisixError::InvalidBrain);
            }
        }
        if let Some(target) = scope.failure_target
            && usize::from(target.0) >= spec.scopes.len()
        {
            return Err(KrisixError::InvalidBrain);
        }
        if scope.unhandled_completion == UnhandledCompletionPolicy::FailScope
            && scope.failure_target.is_none()
            && scope.parent.is_none()
        {
            return Err(KrisixError::InvalidBrain);
        }
        // Walk parent chain checking acyclicity and exact depth.
        let mut cursor = scope.parent;
        let mut hops: usize = 0;
        while let Some(pid) = cursor {
            hops += 1;
            if hops >= MAX_SCOPE_DEPTH || hops > spec.scopes.len() {
                return Err(KrisixError::InvalidBrain);
            }
            let parent = spec
                .scopes
                .get(usize::from(pid.0))
                .ok_or(KrisixError::InvalidBrain)?;
            cursor = parent.parent;
        }
        if usize::from(scope.depth) != hops {
            return Err(KrisixError::InvalidBrain);
        }
    }

    // Reject zero-time unconditional transition cycles (`Always` edges).
    check_always_acyclic(spec)?;
    Ok(())
}

/// Find the winning direct edge using the same order as runtime selection.
fn direct_always(transitions: &[TransitionDef]) -> Option<usize> {
    transitions
        .iter()
        .enumerate()
        .filter(|(_, tr)| matches!(tr.trigger, TransitionTrigger::Always))
        .max_by(|(_, a), (_, b)| crate::state::cmp_transition(a, 0, b, 0))
        .map(|(offset, _)| offset)
}

/// Validate the effective successor graph, including inherited edges, in O(N + T).
/// Scope IDs span at most 64 groups of 1024. Cache the winner of every list
/// longer than T / 1024. The validated lists are disjoint, so they fit, and
/// even N uncached lookups inspect at most 64T entries per depth and hop.
/// Both hierarchy depth and staged hops have fixed bounds.
fn check_always_acyclic(spec: &BrainSpec<'_>) -> Result<(), KrisixError> {
    use crate::{
        pipeline::MAX_STAGED_TRANSITIONS_PER_TICK,
        state::{bitset_get, bitset_set, cmp_transition},
    };
    const CACHE_SIZE: usize = 1024;
    let mut verified_acyclic = [0u64; 1024];
    let mut has_direct_always = [0u64; 1024];
    let mut owners = [(ScopeId(0), 0u16); CACHE_SIZE];
    let mut count = 0;
    let threshold = spec.transitions.len() / CACHE_SIZE;
    for scope in spec.scopes {
        let list = scope
            .transitions
            .slice(spec.transitions)
            .ok_or(KrisixError::InvalidBrain)?;
        if let Some(offset) = direct_always(list) {
            bitset_set(&mut has_direct_always, usize::from(scope.id.0), true);
            if list.len() > threshold {
                owners[count] = (scope.id, offset as u16);
                count += 1;
            }
        }
    }
    let successor = |start: ScopeId| {
        let mut best: Option<(&TransitionDef, u16)> = None;
        let mut cursor = Some(start);
        while let Some(id) = cursor {
            let index = usize::from(id.0);
            let scope = &spec.scopes[index];
            cursor = scope.parent;
            if !bitset_get(&has_direct_always, index) {
                continue;
            }
            let list = scope.transitions.slice(spec.transitions)?;
            let offset = if list.len() > threshold {
                let pos = owners[..count]
                    .binary_search_by_key(&id, |entry| entry.0)
                    .ok()?;
                usize::from(owners[pos].1)
            } else {
                direct_always(list)?
            };
            let tr = &list[offset];
            if best.is_none_or(|(prev, depth)| cmp_transition(tr, scope.depth, prev, depth).is_gt())
            {
                best = Some((tr, scope.depth));
            }
        }
        best.map(|(tr, _)| tr.to)
    };
    for scope in spec.scopes {
        if bitset_get(&verified_acyclic, usize::from(scope.id.0)) {
            continue;
        }
        // A verified suffix still counts against a new prefix's hop budget.
        // Every cycle necessarily exceeds the bound, even a cycle inherited
        // from a parent that targets a descendant.
        let mut current = scope.id;
        for hops in 0..=MAX_STAGED_TRANSITIONS_PER_TICK {
            bitset_set(&mut verified_acyclic, usize::from(current.0), true);
            let Some(next) = successor(current) else {
                break;
            };
            if hops == MAX_STAGED_TRANSITIONS_PER_TICK {
                return Err(KrisixError::InvalidBrain);
            }
            current = next;
        }
    }
    Ok(())
}

fn compute_brain_hash(spec: &BrainSpec<'_>) -> [u8; 32] {
    let mut h = CanonicalHasher::new(b"brain.spec.v1");
    h.update(&[spec.num_channels]);
    h.update(&spec.root_scope.0.to_le_bytes());
    h.update(&spec.default_cadence_period.to_le_bytes());

    h.update(&(spec.scopes.len() as u64).to_le_bytes());
    for s in spec.scopes {
        h.update(&s.id.0.to_le_bytes());
        match s.parent {
            None => h.update(&[0]),
            Some(p) => {
                h.update(&[1]);
                h.update(&p.0.to_le_bytes());
            }
        }
        h.update(&s.depth.to_le_bytes());
        h.update(&s.actions.start.to_le_bytes());
        h.update(&s.actions.len.to_le_bytes());
        h.update(&s.transitions.start.to_le_bytes());
        h.update(&s.transitions.len.to_le_bytes());
        h.update(&[match s.unhandled_completion {
            UnhandledCompletionPolicy::Stay => 0,
            UnhandledCompletionPolicy::FailScope => 1,
            UnhandledCompletionPolicy::Fault => 2,
        }]);
        match s.failure_target {
            None => h.update(&[0]),
            Some(f) => {
                h.update(&[1]);
                h.update(&f.0.to_le_bytes());
            }
        }
    }

    h.update(&(spec.scope_actions.len() as u64).to_le_bytes());
    for a in spec.scope_actions {
        h.update(&a.0.to_le_bytes());
    }

    h.update(&(spec.actions.len() as u64).to_le_bytes());
    for a in spec.actions {
        h.update(&a.id.0.to_le_bytes());
        h.update(&[a.channel.0]);
        h.update(&a.priority.to_le_bytes());
        h.update(&a.resources.0.to_le_bytes());
        h.update(&[u8::from(a.targeted)]);
        h.update(&[match a.aggregation {
            Aggregation::Product => 0,
            Aggregation::CompensatedProduct => 1,
            Aggregation::Minimum => 2,
        }]);
        h.update(&a.weight.to_bits().to_le_bytes());
        h.update(&a.hysteresis_multiplier.to_bits().to_le_bytes());
        h.update(&a.hysteresis_additive.to_bits().to_le_bytes());
        h.update(&a.considerations.start.to_le_bytes());
        h.update(&a.considerations.len.to_le_bytes());
        h.update(&a.min_commit_ticks.0.to_le_bytes());
        h.update(&a.cooldown_ticks.0.to_le_bytes());
        match a.max_duration_ticks {
            None => h.update(&[0]),
            Some(d) => {
                h.update(&[1]);
                h.update(&d.0.to_le_bytes());
            }
        }
        for word in a.quota_bindings.as_array() {
            h.update(&word.to_le_bytes());
        }
        h.update(&a.cooldown_group.map_or(u16::MAX, |g| g.0).to_le_bytes());
        h.update(&a.quota_lease_ticks.0.to_le_bytes());
        h.update(&[match a.delivery {
            ActionDeliveryPolicy::Continuous => 0,
            ActionDeliveryPolicy::DeduplicatedEdge => 1,
            ActionDeliveryPolicy::DeferredUntilSettlement => 2,
        }]);
    }

    h.update(&(spec.considerations.len() as u64).to_le_bytes());
    for c in spec.considerations {
        match c.source {
            InputSource::Slot { key } => {
                h.update(&[3]);
                key.hash_into(&mut h);
            }
            InputSource::Agent(k) => {
                h.update(&[0]);
                h.update(&k.0.to_le_bytes());
            }
            InputSource::TargetPaired(k) => {
                h.update(&[1]);
                h.update(&k.0.to_le_bytes());
            }
            InputSource::SpatialProbe {
                kind,
                on_unavailable,
            } => {
                h.update(&[2]);
                h.update(&kind.0.to_le_bytes());
                match on_unavailable {
                    UnavailableProbePolicy::RejectCandidate => h.update(&[0]),
                    UnavailableProbePolicy::Fallback(s) => {
                        h.update(&[1]);
                        h.update(&s.to_bits().to_le_bytes());
                    }
                }
            }
        }
        h.update(&c.domain_min.to_bits().to_le_bytes());
        h.update(&c.domain_max.to_bits().to_le_bytes());
        match c.curve {
            ResponseCurve::Linear { y0, y1 } => {
                h.update(&[0]);
                h.update(&y0.to_bits().to_le_bytes());
                h.update(&y1.to_bits().to_le_bytes());
            }
            ResponseCurve::Step {
                threshold,
                below,
                above,
            } => {
                h.update(&[1]);
                h.update(&threshold.to_bits().to_le_bytes());
                h.update(&below.to_bits().to_le_bytes());
                h.update(&above.to_bits().to_le_bytes());
            }
            ResponseCurve::Smoothstep { y0, y1 } => {
                h.update(&[2]);
                h.update(&y0.to_bits().to_le_bytes());
                h.update(&y1.to_bits().to_le_bytes());
            }
            ResponseCurve::Polynomial { exponent, y0, y1 } => {
                h.update(&[3, exponent]);
                h.update(&y0.to_bits().to_le_bytes());
                h.update(&y1.to_bits().to_le_bytes());
            }
            ResponseCurve::RationalSigmoid { k, y0, y1 } => {
                let k_canon = if k == 0.0 { 0.0_f32 } else { k };
                h.update(&[4]);
                h.update(&k_canon.to_bits().to_le_bytes());
                h.update(&y0.to_bits().to_le_bytes());
                h.update(&y1.to_bits().to_le_bytes());
            }
            ResponseCurve::BakedLut { offset, len } => {
                h.update(&[5]);
                h.update(&offset.to_le_bytes());
                h.update(&len.to_le_bytes());
            }
        }
    }

    h.update(&(spec.lut_table.len() as u64).to_le_bytes());
    for s in spec.lut_table {
        h.update(&s.to_bits().to_le_bytes());
    }

    h.update(&(spec.transitions.len() as u64).to_le_bytes());
    for tr in spec.transitions {
        h.update(&tr.from.0.to_le_bytes());
        h.update(&tr.to.0.to_le_bytes());
        h.update(&[tr.tier]);
        h.update(&tr.priority.to_le_bytes());
        h.update(&tr.declaration_order.to_le_bytes());
        match tr.trigger {
            TransitionTrigger::OnCompletion {
                channel,
                action,
                status,
            } => {
                h.update(&[0, channel.0]);
                match action {
                    None => h.update(&[0]),
                    Some(a) => {
                        h.update(&[1]);
                        h.update(&a.0.to_le_bytes());
                    }
                }
                h.update(&[match status {
                    CompletionMatch::Success => 0,
                    CompletionMatch::Failure => 1,
                    CompletionMatch::AnyTerminal => 2,
                }]);
            }
            TransitionTrigger::OnEvent(code) => {
                h.update(&[1]);
                h.update(&code.to_le_bytes());
            }
            TransitionTrigger::OnInputThreshold {
                input,
                op,
                threshold,
            } => {
                h.update(&[2]);
                h.update(&input.0.to_le_bytes());
                h.update(&[match op {
                    CompareOp::Lt => 0,
                    CompareOp::Le => 1,
                    CompareOp::Gt => 2,
                    CompareOp::Ge => 3,
                }]);
                h.update(&threshold.to_bits().to_le_bytes());
            }
            TransitionTrigger::OnSlotEquals { key, expected } => {
                h.update(&[3]);
                key.hash_into(&mut h);
                expected.hash_into(&mut h);
            }
            TransitionTrigger::OnSlotCompare { key, op, expected } => {
                h.update(&[5]);
                key.hash_into(&mut h);
                h.update(&[op as u8]);
                expected.hash_into(&mut h);
            }
            TransitionTrigger::Always => h.update(&[4]),
        }
        h.update(&tr.slot_writes.start.to_le_bytes());
        h.update(&tr.slot_writes.len.to_le_bytes());
    }

    h.update(&(spec.slot_writes.len() as u64).to_le_bytes());
    for w in spec.slot_writes {
        w.key.hash_into(&mut h);
        match w.op {
            SlotWriteOp::Set(v) => {
                h.update(&[0]);
                v.hash_into(&mut h);
            }
            SlotWriteOp::AddInt(d) => {
                h.update(&[1]);
                h.update(&d.to_le_bytes());
            }
        }
    }

    h.update(&(spec.transient_slots.len() as u64).to_le_bytes());
    for s in spec.transient_slots {
        s.initial.hash_into(&mut h);
    }

    h.update(&(spec.persistent_slots.len() as u64).to_le_bytes());
    for s in spec.persistent_slots {
        s.initial.hash_into(&mut h);
    }

    h.update(&spec.num_cooldown_groups.to_le_bytes());
    h.update(&(spec.group_slots.len() as u64).to_le_bytes());
    for s in spec.group_slots {
        s.initial.hash_into(&mut h);
    }
    h.update(&(spec.quota_pools.len() as u64).to_le_bytes());
    for p in spec.quota_pools {
        h.update(&p.id.0.to_le_bytes());
        h.update(&p.capacity.to_le_bytes());
        h.update(&[p.keying as u8]);
    }

    h.finalize()
}
