//! Committed channel state, lifecycle edges and host feedback.

use crate::{
    identity::{ActionId, ActivationId, AgentId, ChannelId, ExecutionId, ScopeId, TargetKey},
    snapshot::CanonicalHasher,
    tick::Tick,
};

/// Replay-stable identity for an effect edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EffectId(pub u64);

impl EffectId {
    /// Identify an edge by its logical origin across replays. Assign ordinals
    /// in committed order within the same tick, agent, scope, action and target.
    /// The host branch epoch and callback registration never enter this hash.
    pub fn from_edge(
        origin_tick: Tick,
        agent: AgentId,
        scope: ScopeId,
        action: ActionId,
        target: TargetKey,
        edge_ordinal: u32,
    ) -> Self {
        let mut h = CanonicalHasher::new(b"effect.edge.v1");
        h.update(&origin_tick.0.to_le_bytes());
        h.update(&agent.0.to_le_bytes());
        h.update(&scope.0.to_le_bytes());
        h.update(&action.0.to_le_bytes());
        match target {
            TargetKey::None => h.update(&[0]),
            TargetKey::Entity(id) => {
                h.update(&[1]);
                h.update(&id.to_le_bytes());
            }
            TargetKey::Cell(cell) => {
                h.update(&[2]);
                h.update(&cell.chunk_x.to_le_bytes());
                h.update(&cell.chunk_y.to_le_bytes());
                h.update(&cell.floor.to_le_bytes());
                h.update(&cell.local_x.to_le_bytes());
                h.update(&cell.local_y.to_le_bytes());
            }
            TargetKey::Slot(id) => {
                h.update(&[3]);
                h.update(&id.0.to_le_bytes());
            }
        }
        h.update(&edge_ordinal.to_le_bytes());
        let mut prefix = [0; 8];
        prefix.copy_from_slice(&h.finalize()[..8]);
        Self(u64::from_le_bytes(prefix))
    }
}

/// Per-agent resources acquired as a unit.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResourceMask(pub u32);

impl ResourceMask {
    /// Empty mask requiring no exclusive per-agent resources.
    pub const NONE: Self = Self(0);

    /// Return `true` when no resource bits are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Return `true` when `self` and `other` share at least one resource bit.
    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Return `true` when `self` includes every resource bit in `other`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl core::ops::BitOr for ResourceMask {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl core::ops::BitOrAssign for ResourceMask {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl core::ops::BitAnd for ResourceMask {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// Host delivery semantics for a committed effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectDelivery {
    /// Reconcile continuously against the current slot.
    Continuous,
    /// Deliver once for this effect identity.
    DeduplicatedEdge {
        /// Key for the host delivery ledger.
        effect_id: EffectId,
    },
    /// Wait for final settlement of this tick.
    DeferredUntilSettlement,
}

/// Simulation identity of a callback destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FeedbackKey {
    /// Host identity.
    pub agent: AgentId,
    /// Owning scope generation.
    pub activation: ActivationId,
    /// Channel accepting this callback.
    pub channel: ChannelId,
    /// Exact action generation.
    pub execution: ExecutionId,
}

/// Current action in one committed channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntentSlot {
    /// Callback destination.
    pub key: FeedbackKey,
    /// Selected action.
    pub action: ActionId,
    /// Selected target.
    pub target: TargetKey,
    /// Granted resources.
    pub resources: ResourceMask,
}

/// Cause of an execution ending.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitReason {
    /// Task reported success.
    Success,
    /// Task reported failure.
    Failure,
    /// A higher priority action took over.
    Preempted,
    /// A mandatory invalidation ended execution.
    Invalidated,
}

/// Committed action edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntentEvent {
    /// New execution and delivery policy.
    Enter(IntentSlot, EffectDelivery),
    /// Terminated execution and cause.
    Exit(FeedbackKey, ExitReason),
}

/// Host task progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStatus {
    /// Still active.
    Running,
    /// Completed successfully.
    Success,
    /// Completed unsuccessfully.
    Failure,
}

/// Feedback after host branch validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionFeedback {
    /// Exact destination.
    pub key: FeedbackKey,
    /// Reported status.
    pub status: TaskStatus,
}

/// Explicit behavior when no transition handles a completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnhandledCompletionPolicy {
    /// Retain the current scope.
    Stay,
    /// Fail the current scope.
    FailScope,
    /// Raise an unhandled completion error.
    Fault,
}
