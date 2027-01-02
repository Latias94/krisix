//! Local `ResourceMask` conflict resolution and global ordered `QuotaPool` arbitration (ADR-0005).

use core::cmp::Ordering;

use crate::{
    brain::QuotaKeying,
    identity::{ActionId, AgentId, AgentIdx, ChannelId, GroupId, PoolId, TargetKey},
    intent::{FeedbackKey, ResourceMask},
    score::UtilityValue,
    tick::{Tick, TickDelta},
};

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
    /// Optional quota pool requirement.
    pub quota_pool: Option<PoolId>,
    /// Lease duration when `quota_pool` is `Some`.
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
            quota_pool: None,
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
    pub(crate) key: LeaseKey,
    pub(crate) lease_ticks: TickDelta,
    /// Existing lease slot if this proposal is an idempotent renewal by the live owner.
    pub(crate) renew_slot: Option<u32>,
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
            key: LeaseKey::default(),
            lease_ticks: TickDelta(0),
            renew_slot: None,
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
    keying.accepts_target(target).then_some(LeaseKey {
        pool,
        group: matches!(keying, ByGroup | ByGroupAndTarget | ByGroupAndSlot).then_some(agent_group),
        target: if matches!(keying, Global | ByGroup) {
            TargetKey::None
        } else {
            target.quota_subject()
        },
    })
}
