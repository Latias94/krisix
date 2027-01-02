//! Local `ResourceMask` conflict resolution and global ordered `QuotaPool` arbitration (ADR-0005).

use crate::{
    brain::QuotaKeying,
    error::KrisixError,
    identity::{ActionId, AgentId, AgentIdx, ChannelId, GroupId, PoolId, TargetKey},
    intent::{FeedbackKey, ResourceMask},
    score::UtilityValue,
    tick::{Tick, TickDelta},
};
use core::cmp::Ordering;

/// Up to two distinct global quota pools in ascending ID order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct QuotaBindings([u16; 2]);
impl Default for QuotaBindings {
    fn default() -> Self {
        Self::NONE
    }
}
impl QuotaBindings {
    /// No reservations.
    pub const NONE: Self = Self([u16::MAX; 2]);
    /// Bind one pool. The reserved sentinel denotes absence.
    pub const fn from_single(id: Option<PoolId>) -> Self {
        match id {
            Some(p) => Self([p.0, u16::MAX]),
            None => Self::NONE,
        }
    }
    /// Sort two distinct, non-sentinel pool IDs.
    pub fn from_pair(a: PoolId, b: PoolId) -> Result<Self, KrisixError> {
        if a == b || a.0 == u16::MAX || b.0 == u16::MAX {
            return Err(KrisixError::InvalidInput);
        }
        Ok(Self([a.0.min(b.0), a.0.max(b.0)]))
    }
    /// Normalize up to two distinct pool IDs.
    pub fn from_slice(ids: &[PoolId]) -> Result<Self, KrisixError> {
        match ids {
            [] => Ok(Self::NONE),
            [a] if a.0 != u16::MAX => Ok(Self::from_single(Some(*a))),
            [a, b] => Self::from_pair(*a, *b),
            _ => Err(KrisixError::InvalidInput),
        }
    }
    /// Decode canonical wire words without reordering or accepting gaps.
    pub fn from_raw_pair(raw: [u16; 2]) -> Result<Self, KrisixError> {
        if raw[1] != u16::MAX && raw[0] >= raw[1] {
            return Err(KrisixError::InvalidInput);
        }
        Ok(Self(raw))
    }
    /// Number of required leases.
    pub const fn len(self) -> usize {
        (self.0[0] != u16::MAX) as usize + (self.0[1] != u16::MAX) as usize
    }
    /// Whether no lease is needed.
    pub const fn is_empty(self) -> bool {
        self.0[0] == u16::MAX
    }
    /// First bound pool.
    pub fn first(self) -> Option<PoolId> {
        (!self.is_empty()).then_some(PoolId(self.0[0]))
    }
    /// Second bound pool.
    pub fn second(self) -> Option<PoolId> {
        (self.0[1] != u16::MAX).then_some(PoolId(self.0[1]))
    }
    /// Canonical wire words, padded with u16::MAX.
    pub const fn as_array(self) -> [u16; 2] {
        self.0
    }
    /// Bound pools in canonical order.
    pub fn iter(self) -> impl ExactSizeIterator<Item = PoolId> {
        self.0.into_iter().take(self.len()).map(PoolId)
    }
}

/// Unified lease key covering both exclusive per-`SlotId` slots and shared `PoolId` token pools.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeaseKey {
    /// Owning quota pool.
    pub pool: PoolId,
    /// Group partition, if enabled.
    pub group: Option<GroupId>,
    /// Target partition, or the empty target for shared capacity.
    pub target: TargetKey,
}

/// Authoritative active lease held in the global quota table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaseRecord {
    /// Monotonic simulation-unique lease identifier.
    pub lease_id: u64,
    /// Pool (and optional slot) guarded by this lease.
    pub key: LeaseKey,
    /// Exact owning execution.
    pub owner: FeedbackKey,
    /// Absolute expiration tick (`now >= expires_at` triggers mandatory release).
    pub expires_at: Tick,
    /// Whether this slot in the lease table is occupied.
    pub active: bool,
}

impl Default for LeaseRecord {
    fn default() -> Self {
        Self {
            lease_id: 0,
            key: LeaseKey::default(),
            owner: FeedbackKey {
                agent: AgentId(0),
                activation: crate::identity::ActivationId(0),
                channel: ChannelId(0),
                execution: crate::identity::ExecutionId(0),
            },
            expires_at: Tick(0),
            active: false,
        }
    }
}

/// Action proposal emitted by a read-only worker batch (`run_batch`) or an extension (e.g. M3 HTN).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionProposal {
    /// Stable agent identity.
    pub agent: AgentId,
    /// Target action channel.
    pub channel: ChannelId,
    /// Proposed action.
    pub action: ActionId,
    /// Paired target identity.
    pub target: TargetKey,
    /// Action priority from the compiled brain.
    pub priority: u16,
    /// Indivisible local resources required by this proposal.
    pub resources: ResourceMask,
    /// Effective utility score (post-hysteresis if incumbent).
    pub utility: UtilityValue,
    /// Whether this proposal renews the currently active execution on `channel`.
    pub is_incumbent: bool,
    /// Atomic quota pool requirements.
    pub quota_bindings: QuotaBindings,
    /// Lease duration shared by all bindings.
    pub quota_lease_ticks: TickDelta,
}

impl Default for ActionProposal {
    fn default() -> Self {
        Self {
            agent: AgentId(0),
            channel: ChannelId(0),
            action: ActionId(0),
            target: TargetKey::None,
            priority: 0,
            resources: ResourceMask(0),
            utility: UtilityValue::ZERO,
            is_incumbent: false,
            quota_bindings: QuotaBindings::NONE,
            quota_lease_ticks: TickDelta(0),
        }
    }
}

impl ActionProposal {
    /// Canonical order within one agent for Stage 3 local channel & `ResourceMask` resolution.
    ///
    /// Returns `Ordering::Greater` when `self` ranks higher than `other`.
    #[inline]
    pub fn cmp_local(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| self.utility.cmp(&other.utility))
            .then_with(|| self.is_incumbent.cmp(&other.is_incumbent))
            .then_with(|| other.channel.cmp(&self.channel))
            .then_with(|| other.action.cmp(&self.action))
            .then_with(|| other.target.cmp(&self.target))
    }
}

/// Opaque scratch entry used during Stage 4 global quota arbitration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedQuotaRequest {
    /// Index into the staged local-winner proposal list.
    pub(crate) proposal_index: u32,
    pub(crate) agent_id: AgentId,
    pub(crate) agent_idx: AgentIdx,
    pub(crate) channel: ChannelId,
    pub(crate) action: ActionId,
    pub(crate) target: TargetKey,
    pub(crate) priority: u16,
    pub(crate) waiting_age: u32,
    pub(crate) utility: UtilityValue,
    pub(crate) keys: [LeaseKey; 2],
    pub(crate) count: usize,
    pub(crate) lease_ticks: TickDelta,
    /// True if this proposal is an idempotent renewal by the live owner.
    pub(crate) renewal: bool,
}

impl Default for StagedQuotaRequest {
    fn default() -> Self {
        Self {
            proposal_index: 0,
            agent_id: AgentId(0),
            agent_idx: AgentIdx(0),
            channel: ChannelId(0),
            action: ActionId(0),
            target: TargetKey::None,
            priority: 0,
            waiting_age: 0,
            utility: UtilityValue::ZERO,
            keys: [LeaseKey::default(); 2],
            count: 0,
            lease_ticks: TickDelta(0),
            renewal: false,
        }
    }
}

impl StagedQuotaRequest {
    /// Strict total global arbitration order (ADR-0005):
    /// `Priority DESC -> WaitingAge DESC -> Utility DESC -> AgentId ASC -> ChannelId ASC -> ActionId ASC -> TargetKey ASC`.
    ///
    /// Returns `Ordering::Less` when `self` should be arbitrated BEFORE `other`.
    #[inline]
    pub(crate) fn cmp_arbitration_order(&self, other: &Self) -> Ordering {
        other
            .priority
            .cmp(&self.priority)
            .then_with(|| other.waiting_age.cmp(&self.waiting_age))
            .then_with(|| other.utility.cmp(&self.utility))
            .then_with(|| self.agent_id.cmp(&other.agent_id))
            .then_with(|| self.channel.cmp(&other.channel))
            .then_with(|| self.action.cmp(&other.action))
            .then_with(|| self.target.cmp(&other.target))
    }
}

/// Derive the canonical [LeaseKey] for a quota-backed proposal.
#[inline]
pub(crate) fn lease_key_for_proposal(
    pool: PoolId,
    keying: QuotaKeying,
    agent_group: GroupId,
    target: TargetKey,
) -> Option<LeaseKey> {
    use QuotaKeying::*;
    if !keying.accepts_target(target) {
        return None;
    }
    Some(LeaseKey {
        pool,
        group: matches!(
            keying,
            ByGroup | ByGroupAndTarget | ByGroupAndSlot | ByGroupAndVantageCell
        )
        .then_some(agent_group),
        target: if matches!(keying, Global | ByGroup) {
            TargetKey::None
        } else if matches!(keying, ByVantageCell | ByGroupAndVantageCell) {
            TargetKey::Cell(target.cell()?)
        } else {
            target.quota_subject()
        },
    })
}
