//! Host-managed snapshots, atomic restore tokens, and canonical digest framing.

use crate::{
    brain::{CompiledBrain, SlotValue},
    buf::MutBuf,
    error::KrisixError,
    identity::{CellKey, SlotId, TargetKey},
    intent::{ActionFeedback, IntentEvent},
    quota::{ActionProposal, LeaseRecord},
    scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem, MandatoryLimits},
    state::{ActiveExecution, AgentHeader},
    tick::Tick,
};

/// Reusable storage for one history slot. The host owns the ring.
pub trait SnapshotContract {
    /// Preallocated snapshot including extension state.
    type Snapshot;

    /// Capture into a recycled slot.
    fn capture(&self, slot: &mut Self::Snapshot) -> Result<(), KrisixError>;

    /// Validate and prepare every component before publishing any changes.
    fn restore(&mut self, slot: &Self::Snapshot) -> Result<(), KrisixError>;

    /// Release retained pages for reuse.
    fn recycle(&mut self, slot: &mut Self::Snapshot);
}

/// Stable stage codes shared by tracing and replay digests (ADR-0003).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum StageId {
    /// Freeze observations and validate feedback.
    FreezeValidate = 0,
    /// Stage mandatory cancellations and releases.
    MandatoryInvalidations = 1,
    /// Gather read-only worker proposals.
    ReadOnlyProposals = 2,
    /// Resolve per-agent channel and mask conflicts.
    ChannelAndResourceArbitration = 3,
    /// Resolve shared leases.
    GlobalQuotaArbitration = 4,
    /// Publish the joint transaction.
    AtomicCommit = 5,
    /// Expose committed intents to the host.
    IntentPublication = 6,
}

impl StageId {
    /// Encode the fixed stage number.
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

impl TryFrom<u8> for StageId {
    type Error = KrisixError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::FreezeValidate),
            1 => Ok(Self::MandatoryInvalidations),
            2 => Ok(Self::ReadOnlyProposals),
            3 => Ok(Self::ChannelAndResourceArbitration),
            4 => Ok(Self::GlobalQuotaArbitration),
            5 => Ok(Self::AtomicCommit),
            6 => Ok(Self::IntentPublication),
            _ => Err(KrisixError::InvalidInput),
        }
    }
}

/// Stage checkpoint for locating the first replay divergence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageDigestEntry {
    /// Absolute step.
    pub step_index: u64,
    /// Stable pipeline stage identifier.
    pub stage_id: StageId,
    /// Canonical BLAKE3 output.
    pub digest: [u8; 32],
}

/// Domain-separated hash of ordered, length-prefixed logical fields.
#[derive(Debug)]
pub struct CanonicalHasher(blake3::Hasher);

impl CanonicalHasher {
    /// Bind the schema and domain before appending fields.
    pub fn new(domain: &[u8]) -> Self {
        let mut h = Self(blake3::Hasher::new());
        h.0.update(b"krisix.canonical.v1\0");
        h.update(domain);
        h
    }

    /// Append one field encoded in canonical order with little-endian numbers.
    pub fn update(&mut self, field: &[u8]) {
        self.0
            .update(&(field.len() as u64).to_le_bytes())
            .update(field);
    }

    /// Feed canonical encoding of a [TargetKey] into a [CanonicalHasher].
    pub fn update_target_key(&mut self, target: TargetKey) {
        match target {
            TargetKey::None => self.update(&[0]),
            TargetKey::Entity(id) => {
                self.update(&[1]);
                self.update(&id.to_le_bytes());
            }
            TargetKey::Cell(CellKey {
                chunk_x,
                chunk_y,
                floor,
                local_x,
                local_y,
            }) => {
                self.update(&[2]);
                self.update(&chunk_x.to_le_bytes());
                self.update(&chunk_y.to_le_bytes());
                self.update(&floor.to_le_bytes());
                self.update(&local_x.to_le_bytes());
                self.update(&local_y.to_le_bytes());
            }
            TargetKey::Slot(SlotId(id)) => {
                self.update(&[3]);
                self.update(&id.to_le_bytes());
            }
        }
    }

    /// Return the digest without consuming the hasher.
    pub fn finalize(&self) -> [u8; 32] {
        *self.0.finalize().as_bytes()
    }
}

/// Exact slice capacities required to construct a borrowed [KrisixSnapshot].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotRequirements {
    /// Maximum live agents.
    pub max_agents: usize,
    /// `max_agents * num_channels`.
    pub channel_slots: usize,
    /// `max_agents * transient_slots.len()`.
    pub transient_slots: usize,
    /// `max_agents * persistent_slots.len()`.
    pub persistent_slots: usize,
    /// `max_agents * actions.len()`.
    pub cooldown_slots: usize,
    /// `max_agents * quota_pools.len()`.
    pub waiting_age_slots: usize,
    /// Maximum simultaneous live global quota leases.
    pub max_leases: usize,
    /// Maximum pending feedback entries.
    pub max_feedback: usize,
    /// Maximum pending events + invalidations.
    pub max_events_and_invalidations: usize,
    /// Maximum pending extension mandatory items.
    pub max_extension_mandatory: usize,
    /// Maximum pending external proposals (e.g., from extensions).
    pub max_external_proposals: usize,
    /// Maximum committed events retained from the last tick.
    pub max_committed_events: usize,
}

impl SnapshotRequirements {
    /// Compute checked storage requirements from brain dimensions and kernel limits.
    pub fn compute(
        brain: &CompiledBrain<'_>,
        max_agents: usize,
        max_leases: usize,
        mandatory: MandatoryLimits,
        max_external_proposals: usize,
        max_committed_events: usize,
    ) -> Result<Self, KrisixError> {
        let ch = usize::from(brain.num_channels());
        let tr = brain.transient_slots().len();
        let pe = brain.persistent_slots().len();
        let ac = brain.actions().len();
        let qp = brain.quota_pools().len();
        let req = Self {
            max_agents,
            channel_slots: max_agents
                .checked_mul(ch)
                .ok_or(KrisixError::CapacityExceeded)?,
            transient_slots: max_agents
                .checked_mul(tr)
                .ok_or(KrisixError::CapacityExceeded)?,
            persistent_slots: max_agents
                .checked_mul(pe)
                .ok_or(KrisixError::CapacityExceeded)?,
            cooldown_slots: max_agents
                .checked_mul(ac)
                .ok_or(KrisixError::CapacityExceeded)?,
            waiting_age_slots: max_agents
                .checked_mul(qp)
                .ok_or(KrisixError::CapacityExceeded)?,
            max_leases,
            max_feedback: mandatory.max_feedback as usize,
            max_events_and_invalidations: mandatory.max_events_and_invalidations as usize,
            max_extension_mandatory: mandatory.max_extension_mandatory as usize,
            max_external_proposals,
            max_committed_events,
        };
        req.check_layouts()?;
        Ok(req)
    }

    fn check_layouts(&self) -> Result<(), KrisixError> {
        fn array<T>(len: usize) -> Result<(), KrisixError> {
            core::alloc::Layout::array::<T>(len)
                .map(|_| ())
                .map_err(|_| KrisixError::CapacityExceeded)
        }
        array::<AgentHeader>(self.max_agents)?;
        array::<Option<ActiveExecution>>(self.channel_slots)?;
        array::<SlotValue>(self.transient_slots.max(self.persistent_slots))?;
        array::<Tick>(self.cooldown_slots)?;
        array::<u32>(self.waiting_age_slots)?;
        array::<LeaseRecord>(self.max_leases)?;
        array::<ActionFeedback>(self.max_feedback)?;
        array::<AgentEvent>(self.max_events_and_invalidations)?;
        array::<AgentInvalidation>(self.max_events_and_invalidations)?;
        array::<ExtensionMandatoryItem>(self.max_extension_mandatory)?;
        array::<ActionProposal>(self.max_external_proposals)?;
        array::<IntentEvent>(self.max_committed_events)
    }
}

/// Caller-supplied borrowed buffers for a `#![no_std]` zero-allocation [KrisixSnapshot].
#[derive(Debug)]
pub struct SnapshotBuffers<'s> {
    /// Agent header storage (`>= max_agents`).
    pub agents: &'s mut [AgentHeader],
    /// Channel execution storage (`>= max_agents * num_channels`).
    pub channels: &'s mut [Option<ActiveExecution>],
    /// Logical transient slot storage (`>= max_agents * transient_slots`).
    pub transient_slots: &'s mut [SlotValue],
    /// Persistent slot storage (`>= max_agents * persistent_slots`).
    pub persistent_slots: &'s mut [SlotValue],
    /// Action cooldown storage (`>= max_agents * actions`).
    pub cooldowns: &'s mut [Tick],
    /// Quota waiting-age storage (`>= max_agents * quota_pools`).
    pub waiting_ages: &'s mut [u32],
    /// Live global quota lease storage (`>= max_leases`).
    pub leases: &'s mut [LeaseRecord],
    /// Pending feedback queue (`>= max_feedback`).
    pub pending_feedback: &'s mut [ActionFeedback],
    /// Pending host events (`>= max_events_and_invalidations`).
    pub pending_events: &'s mut [AgentEvent],
    /// Pending host invalidations (`>= max_events_and_invalidations`).
    pub pending_invalidations: &'s mut [AgentInvalidation],
    /// Pending extension mandatory items (`>= max_extension_mandatory`).
    pub pending_ext_mandatory: &'s mut [ExtensionMandatoryItem],
    /// Pending external proposals (`>= max_external_proposals`).
    pub pending_external_proposals: &'s mut [ActionProposal],
    /// Committed intent events from the captured tick (`>= max_committed_events`).
    pub committed_events: &'s mut [IntentEvent],
}

/// Preallocated reusable snapshot slot holding complete authoritative M1 core state.
///
/// Agents are captured in canonical `AgentId ASC` order independent of dense storage order.
#[derive(Debug)]
pub struct KrisixSnapshot<'s> {
    pub(crate) valid: bool,
    pub(crate) capture_gen: u64,
    pub(crate) brain_hash: [u8; 32],
    pub(crate) max_leases: u32,
    pub(crate) mandatory: MandatoryLimits,
    pub(crate) min_next_tick: Tick,
    pub(crate) next_activation_id: u64,
    pub(crate) next_execution_id: u64,
    pub(crate) next_lease_id: u64,
    pub(crate) num_channels: u8,
    pub(crate) transient_stride: usize,
    pub(crate) persistent_stride: usize,
    pub(crate) cooldown_stride: usize,
    pub(crate) waiting_age_stride: usize,
    pub(crate) agent_count: usize,
    pub(crate) lease_count: usize,
    pub(crate) pending_feedback_len: usize,
    pub(crate) pending_events_len: usize,
    pub(crate) pending_invalidations_len: usize,
    pub(crate) pending_ext_mandatory_len: usize,
    pub(crate) pending_external_proposals_len: usize,
    pub(crate) committed_events_len: usize,
    pub(crate) canonical_digest: [u8; 32],
    pub(crate) agents: MutBuf<'s, AgentHeader>,
    pub(crate) channels: MutBuf<'s, Option<ActiveExecution>>,
    pub(crate) transient_slots: MutBuf<'s, SlotValue>,
    pub(crate) persistent_slots: MutBuf<'s, SlotValue>,
    pub(crate) cooldowns: MutBuf<'s, Tick>,
    pub(crate) waiting_ages: MutBuf<'s, u32>,
    pub(crate) leases: MutBuf<'s, LeaseRecord>,
    pub(crate) pending_feedback: MutBuf<'s, ActionFeedback>,
    pub(crate) pending_events: MutBuf<'s, AgentEvent>,
    pub(crate) pending_invalidations: MutBuf<'s, AgentInvalidation>,
    pub(crate) pending_ext_mandatory: MutBuf<'s, ExtensionMandatoryItem>,
    pub(crate) pending_external_proposals: MutBuf<'s, ActionProposal>,
    pub(crate) committed_events: MutBuf<'s, IntentEvent>,
}

impl<'s> KrisixSnapshot<'s> {
    /// Construct a snapshot slot over caller-provided `#![no_std]` buffers,
    /// slicing each buffer to the exact capacity declared in `req`.
    pub fn from_buffers(
        req: SnapshotRequirements,
        buffers: SnapshotBuffers<'s>,
    ) -> Result<Self, KrisixError> {
        if buffers.agents.len() < req.max_agents
            || buffers.channels.len() < req.channel_slots
            || buffers.transient_slots.len() < req.transient_slots
            || buffers.persistent_slots.len() < req.persistent_slots
            || buffers.cooldowns.len() < req.cooldown_slots
            || buffers.waiting_ages.len() < req.waiting_age_slots
            || buffers.leases.len() < req.max_leases
            || buffers.pending_feedback.len() < req.max_feedback
            || buffers.pending_events.len() < req.max_events_and_invalidations
            || buffers.pending_invalidations.len() < req.max_events_and_invalidations
            || buffers.pending_ext_mandatory.len() < req.max_extension_mandatory
            || buffers.pending_external_proposals.len() < req.max_external_proposals
            || buffers.committed_events.len() < req.max_committed_events
        {
            return Err(KrisixError::CapacityExceeded);
        }
        Ok(Self {
            valid: false,
            capture_gen: 0,
            brain_hash: [0; 32],
            max_leases: 0,
            mandatory: MandatoryLimits::default(),
            min_next_tick: Tick(0),
            next_activation_id: 1,
            next_execution_id: 1,
            next_lease_id: 1,
            num_channels: 0,
            transient_stride: 0,
            persistent_stride: 0,
            cooldown_stride: 0,
            waiting_age_stride: 0,
            agent_count: 0,
            lease_count: 0,
            pending_feedback_len: 0,
            pending_events_len: 0,
            pending_invalidations_len: 0,
            pending_ext_mandatory_len: 0,
            pending_external_proposals_len: 0,
            committed_events_len: 0,
            canonical_digest: [0; 32],
            agents: MutBuf::borrowed(&mut buffers.agents[..req.max_agents]),
            channels: MutBuf::borrowed(&mut buffers.channels[..req.channel_slots]),
            transient_slots: MutBuf::borrowed(&mut buffers.transient_slots[..req.transient_slots]),
            persistent_slots: MutBuf::borrowed(
                &mut buffers.persistent_slots[..req.persistent_slots],
            ),
            cooldowns: MutBuf::borrowed(&mut buffers.cooldowns[..req.cooldown_slots]),
            waiting_ages: MutBuf::borrowed(&mut buffers.waiting_ages[..req.waiting_age_slots]),
            leases: MutBuf::borrowed(&mut buffers.leases[..req.max_leases]),
            pending_feedback: MutBuf::borrowed(&mut buffers.pending_feedback[..req.max_feedback]),
            pending_events: MutBuf::borrowed(
                &mut buffers.pending_events[..req.max_events_and_invalidations],
            ),
            pending_invalidations: MutBuf::borrowed(
                &mut buffers.pending_invalidations[..req.max_events_and_invalidations],
            ),
            pending_ext_mandatory: MutBuf::borrowed(
                &mut buffers.pending_ext_mandatory[..req.max_extension_mandatory],
            ),
            pending_external_proposals: MutBuf::borrowed(
                &mut buffers.pending_external_proposals[..req.max_external_proposals],
            ),
            committed_events: MutBuf::borrowed(
                &mut buffers.committed_events[..req.max_committed_events],
            ),
        })
    }

    /// Return whether this slot currently holds a captured snapshot.
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Return the next expected simulation tick recorded in this snapshot.
    pub const fn min_next_tick(&self) -> Tick {
        self.min_next_tick
    }

    /// Return the bound brain hash recorded in this snapshot.
    pub const fn brain_hash(&self) -> [u8; 32] {
        self.brain_hash
    }

    /// Return the canonical BLAKE3 digest captured with this snapshot.
    pub const fn canonical_digest(&self) -> [u8; 32] {
        self.canonical_digest
    }

    /// Compute the canonical pre-filter BLAKE3 digest of committed intents recorded in this
    /// snapshot (live channel intent slots in `(AgentId ASC, ChannelId ASC)` order plus
    /// `committed_events`) with zero allocations.
    ///
    /// Returns `None` if this slot is uncaptured/recycled (`!self.is_valid()`) or fails internal
    /// bounds or canonical `AgentId ASC` ordering checks. For any valid snapshot captured from a
    /// [`crate::pipeline::Kernel`] or decoded from a valid `KRISIXCP v1` / `KRISIXDL v1` payload,
    /// the returned digest is bit-identical to [`crate::pipeline::Kernel::intent_digest`] and
    /// excludes host-local delivery ledgers, confirmation watermarks, and physical layouts.
    pub fn intent_digest(&self) -> Option<[u8; 32]> {
        if !self.valid {
            return None;
        }
        let num_ch = usize::from(self.num_channels);
        let channel_len = self.agent_count.checked_mul(num_ch)?;
        if self.agent_count > self.agents.len()
            || channel_len > self.channels.len()
            || self.committed_events_len > self.committed_events.len()
        {
            return None;
        }
        let mut slot_count = 0usize;
        for i in 0..self.agent_count {
            let agent = self.agents[i];
            if i > 0 && agent.id <= self.agents[i - 1].id {
                return None;
            }
            let base = i * num_ch;
            for c in 0..num_ch {
                if self.channels[base + c].is_some() {
                    slot_count += 1;
                }
            }
        }
        let mut h = CanonicalHasher::new(crate::pipeline::digest::INTENT_DIGEST_DOMAIN);
        let slots = (0..self.agent_count).flat_map(|i| {
            let agent_id = self.agents[i].id;
            let base = i * num_ch;
            (0..num_ch).filter_map(move |c| {
                self.channels[base + c]
                    .map(|exec| exec.intent_slot(agent_id, crate::identity::ChannelId(c as u8)))
            })
        });
        crate::pipeline::digest::hash_intent_stream(
            slot_count,
            slots,
            &self.committed_events[..self.committed_events_len],
            &mut h,
        );
        Some(h.finalize())
    }

    /// Mark this snapshot slot empty and ready for reuse.
    pub fn mark_recycled(&mut self) {
        self.valid = false;
        self.num_channels = 0;
        self.transient_stride = 0;
        self.persistent_stride = 0;
        self.cooldown_stride = 0;
        self.waiting_age_stride = 0;
        self.agent_count = 0;
        self.lease_count = 0;
        self.pending_feedback_len = 0;
        self.pending_events_len = 0;
        self.pending_invalidations_len = 0;
        self.pending_ext_mandatory_len = 0;
        self.pending_external_proposals_len = 0;
        self.committed_events_len = 0;
    }
}

#[cfg(feature = "alloc")]
impl KrisixSnapshot<'static> {
    /// Preallocate one fixed-capacity owned snapshot slot using `alloc`.
    pub fn new_owned(req: SnapshotRequirements) -> Self {
        let default_fb = ActionFeedback {
            key: crate::intent::FeedbackKey {
                agent: crate::identity::AgentId(0),
                activation: crate::identity::ActivationId(0),
                channel: crate::identity::ChannelId(0),
                execution: crate::identity::ExecutionId(0),
            },
            status: crate::intent::TaskStatus::Running,
        };
        let default_ev = IntentEvent::Exit(default_fb.key, crate::intent::ExitReason::Invalidated);
        Self {
            valid: false,
            capture_gen: 0,
            brain_hash: [0; 32],
            max_leases: 0,
            mandatory: MandatoryLimits::default(),
            min_next_tick: Tick(0),
            next_activation_id: 1,
            next_execution_id: 1,
            next_lease_id: 1,
            num_channels: 0,
            transient_stride: 0,
            persistent_stride: 0,
            cooldown_stride: 0,
            waiting_age_stride: 0,
            agent_count: 0,
            lease_count: 0,
            pending_feedback_len: 0,
            pending_events_len: 0,
            pending_invalidations_len: 0,
            pending_ext_mandatory_len: 0,
            pending_external_proposals_len: 0,
            committed_events_len: 0,
            canonical_digest: [0; 32],
            agents: MutBuf::owned_filled(req.max_agents, AgentHeader::default()),
            channels: MutBuf::owned_filled(req.channel_slots, None),
            transient_slots: MutBuf::owned_filled(req.transient_slots, SlotValue::Bool(false)),
            persistent_slots: MutBuf::owned_filled(req.persistent_slots, SlotValue::Bool(false)),
            cooldowns: MutBuf::owned_filled(req.cooldown_slots, Tick(0)),
            waiting_ages: MutBuf::owned_filled(req.waiting_age_slots, 0),
            leases: MutBuf::owned_filled(req.max_leases, LeaseRecord::default()),
            pending_feedback: MutBuf::owned_filled(req.max_feedback, default_fb),
            pending_events: MutBuf::owned_filled(
                req.max_events_and_invalidations,
                AgentEvent::default(),
            ),
            pending_invalidations: MutBuf::owned_filled(
                req.max_events_and_invalidations,
                AgentInvalidation::default(),
            ),
            pending_ext_mandatory: MutBuf::owned_filled(
                req.max_extension_mandatory,
                ExtensionMandatoryItem::default(),
            ),
            pending_external_proposals: MutBuf::owned_filled(
                req.max_external_proposals,
                ActionProposal::default(),
            ),
            committed_events: MutBuf::owned_filled(req.max_committed_events, default_ev),
        }
    }
}

/// Token proving a snapshot passed full validation and can be infallibly published (ADR-0007).
///
/// Borrows the validated snapshot until [`crate::pipeline::Kernel::publish_restore`] consumes it,
/// making slot/token substitution and mid-barrier snapshot mutation unrepresentable.
#[derive(Debug)]
pub struct PreparedRestore<'a, 'snap> {
    pub(crate) slot: &'a KrisixSnapshot<'snap>,
    pub(crate) instance_id: u64,
    pub(crate) logical_config_hash: [u8; 32],
    pub(crate) capture_gen: u64,
    pub(crate) brain_hash: [u8; 32],
    pub(crate) min_next_tick: Tick,
    pub(crate) agent_count: usize,
    pub(crate) lease_count: usize,
    pub(crate) canonical_digest: [u8; 32],
}

impl PreparedRestore<'_, '_> {
    /// Target minimum next tick validated by this restore token.
    pub const fn min_next_tick(&self) -> Tick {
        self.min_next_tick
    }

    /// Canonical digest recorded inside the validated snapshot.
    pub const fn canonical_digest(&self) -> [u8; 32] {
        self.canonical_digest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domains_and_field_boundaries_are_distinct() {
        let mut a = CanonicalHasher::new(b"a");
        a.update(b"bc");
        let mut b = CanonicalHasher::new(b"ab");
        b.update(b"c");
        let mut c = CanonicalHasher::new(b"a");
        c.update(b"b");
        c.update(b"c");
        assert_ne!(a.finalize(), b.finalize());
        assert_ne!(a.finalize(), c.finalize());
    }
}
