//! Host-managed snapshots, atomic restore tokens, and canonical digest framing.

use crate::{
    brain::{CompiledBrain, SlotValue},
    buf::MutBuf,
    error::KrisixError,
    identity::{CellKey, GroupId, SlotId, TargetKey},
    intent::{ActionFeedback, IntentEvent, IntentSlot},
    quota::{ActionProposal, LeaseRecord},
    scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem, MandatoryLimits},
    state::{ActiveExecution, AgentHeader},
    tick::Tick,
};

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
            })
            | TargetKey::Positioned {
                chunk_x,
                chunk_y,
                floor,
                local_x,
                local_y,
                ..
            } => {
                self.update(&[if target.entity().is_some() { 4 } else { 2 }]);
                self.update(&chunk_x.to_le_bytes());
                self.update(&chunk_y.to_le_bytes());
                self.update(&floor.to_le_bytes());
                self.update(&local_x.to_le_bytes());
                self.update(&local_y.to_le_bytes());
                if let Some(entity) = target.entity() {
                    self.update(&entity.to_le_bytes());
                }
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
    /// Registered group capacity.
    pub max_groups: usize,
    /// Group value capacity.
    pub group_slots: usize,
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
        let groups = if brain.group_slots().is_empty() {
            0
        } else {
            max_agents
        };
        Self::compute_with_groups(
            brain,
            groups,
            max_agents,
            max_leases,
            mandatory,
            max_external_proposals,
            max_committed_events,
        )
    }
    /// Compute storage with an explicit registered group limit.
    pub fn compute_with_groups(
        brain: &CompiledBrain<'_>,
        max_groups: usize,
        max_agents: usize,
        max_leases: usize,
        mandatory: MandatoryLimits,
        max_external_proposals: usize,
        max_committed_events: usize,
    ) -> Result<Self, KrisixError> {
        if max_groups > u32::MAX as usize {
            return Err(KrisixError::CapacityExceeded);
        }
        let ch = usize::from(brain.num_channels());
        let tr = brain.transient_slots().len();
        let pe = brain.persistent_slots().len();
        let ac = brain.actions().len();
        let qp = brain.quota_pools().len();
        let req = Self {
            max_agents,
            max_groups,
            group_slots: max_groups
                .checked_mul(brain.group_slots().len())
                .ok_or(KrisixError::CapacityExceeded)?,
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
        array::<GroupId>(self.max_groups)?;
        array::<SlotValue>(self.group_slots)?;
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
    /// Preallocated group slots.
    pub group_slots: &'s mut [SlotValue],
    /// Preallocated group ids.
    pub group_ids: &'s mut [GroupId],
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
    pub(crate) canonical_digest: Option<[u8; 32]>,
    pub(crate) agents: MutBuf<'s, AgentHeader>,
    pub(crate) channels: MutBuf<'s, Option<ActiveExecution>>,
    pub(crate) transient_slots: MutBuf<'s, SlotValue>,
    pub(crate) persistent_slots: MutBuf<'s, SlotValue>,
    pub(crate) cooldowns: MutBuf<'s, Tick>,
    pub(crate) group_count: usize,
    pub(crate) group_stride: usize,
    pub(crate) group_slots: MutBuf<'s, SlotValue>,
    pub(crate) group_ids: MutBuf<'s, GroupId>,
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
            || buffers.group_ids.len() < req.max_groups
            || buffers.group_slots.len() < req.group_slots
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
            brain_hash: [0; 32],
            max_leases: 0,
            mandatory: MandatoryLimits::default(),
            min_next_tick: Tick(0),
            next_activation_id: 1,
            next_execution_id: 1,
            next_lease_id: 1,
            group_count: 0,
            group_stride: 0,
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
            canonical_digest: None,
            agents: MutBuf::borrowed(&mut buffers.agents[..req.max_agents]),
            channels: MutBuf::borrowed(&mut buffers.channels[..req.channel_slots]),
            transient_slots: MutBuf::borrowed(&mut buffers.transient_slots[..req.transient_slots]),
            persistent_slots: MutBuf::borrowed(
                &mut buffers.persistent_slots[..req.persistent_slots],
            ),
            group_ids: MutBuf::borrowed(&mut buffers.group_ids[..req.max_groups]),
            group_slots: MutBuf::borrowed(&mut buffers.group_slots[..req.group_slots]),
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

    /// Return the stored BLAKE3 digest. Lazy captures have no stored digest.
    /// Validate a wire digest with Kernel::validate_snapshot before trusting it.
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        self.canonical_digest
    }

    /// Number of live agents.
    pub const fn agent_count(&self) -> usize {
        self.agent_count
    }
    /// Number of registered groups.
    pub const fn group_count(&self) -> usize {
        self.group_count
    }
    /// Number of active leases.
    pub const fn lease_count(&self) -> usize {
        self.lease_count
    }
    /// Edges from the last published tick. Validate wire data before use.
    pub fn committed_events(&self) -> Option<&[IntentEvent]> {
        if !self.valid {
            return None;
        }
        self.committed_events.get(..self.committed_events_len)
    }
    /// Live executions at capture in agent and channel order. Validate wire data before use.
    pub fn committed_slots(&self) -> Option<impl Iterator<Item = IntentSlot> + '_> {
        let n = usize::from(self.num_channels);
        if !self.valid
            || n == 0
            || !self
                .agents
                .get(..self.agent_count)?
                .windows(2)
                .all(|p| p[0].id < p[1].id)
        {
            return None;
        }
        Some(
            self.channels
                .get(..self.agent_count.checked_mul(n)?)?
                .iter()
                .enumerate()
                .filter_map(move |(i, e)| {
                    e.map(|exec| {
                        exec.intent_slot(
                            self.agents[i / n].id,
                            crate::identity::ChannelId((i % n) as u8),
                        )
                    })
                }),
        )
    }
    /// Matches Kernel::intent_digest at the same capture boundary. Wire-decoded
    /// snapshots are unauthenticated until Kernel::prepare_restore or validate_snapshot.
    pub fn intent_digest(&self) -> Option<[u8; 32]> {
        let slots = self.committed_slots()?;
        let count = self.channels[..self.agent_count * usize::from(self.num_channels)]
            .iter()
            .flatten()
            .count();
        Some(crate::pipeline::digest::intent_stream_digest(
            self.brain_hash,
            self.min_next_tick,
            count,
            slots,
            self.committed_events()?,
        ))
    }
    pub(crate) fn wire_digest(&self) -> [u8; 32] {
        self.canonical_digest
            .unwrap_or_else(|| self.compute_canonical_digest())
    }
    pub(crate) fn compute_canonical_digest(&self) -> [u8; 32] {
        use crate::pipeline::digest::*;
        let mut h = state_digest(
            self.brain_hash,
            logical_config_hash(self.max_leases, self.mandatory),
            self.min_next_tick,
            self.next_activation_id,
            self.next_execution_id,
            self.next_lease_id,
            self.agent_count,
        );
        for i in 0..self.agent_count {
            let row = |n: usize| i * n..(i + 1) * n;
            hash_agent(&mut h, self.agents[i]);
            for v in self.transient_slots[row(self.transient_stride)]
                .iter()
                .chain(&self.persistent_slots[row(self.persistent_stride)])
            {
                v.hash_into(&mut h);
            }
            for &e in &self.channels[row(usize::from(self.num_channels))] {
                match e {
                    None => h.update(&[0]),
                    Some(exec) => hash_execution(&mut h, exec),
                }
            }
            for cd in &self.cooldowns[row(self.cooldown_stride)] {
                h.update(&cd.0.to_le_bytes());
            }
            for age in &self.waiting_ages[row(self.waiting_age_stride)] {
                h.update(&age.to_le_bytes());
            }
        }
        hash_groups(
            &mut h,
            &self.group_ids[..self.group_count],
            &self.group_slots,
            self.group_stride,
        );
        h.update(&(self.lease_count as u64).to_le_bytes());
        for lease in &self.leases[..self.lease_count] {
            hash_lease(&mut h, lease);
        }
        hash_queues(
            &mut h,
            &self.pending_feedback[..self.pending_feedback_len],
            &self.pending_events[..self.pending_events_len],
            &self.pending_invalidations[..self.pending_invalidations_len],
            &self.pending_ext_mandatory[..self.pending_ext_mandatory_len],
            &self.pending_external_proposals[..self.pending_external_proposals_len],
            &self.committed_events[..self.committed_events_len],
        );
        h.finalize()
    }

    /// Mark this snapshot slot empty and ready for reuse.
    pub fn mark_recycled(&mut self) {
        self.valid = false;
        self.canonical_digest = None;
        self.brain_hash = [0; 32];
        self.min_next_tick = Tick(0);
        self.num_channels = 0;
        self.transient_stride = 0;
        self.persistent_stride = 0;
        self.group_stride = 0;
        self.group_count = 0;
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
            brain_hash: [0; 32],
            max_leases: 0,
            mandatory: MandatoryLimits::default(),
            min_next_tick: Tick(0),
            next_activation_id: 1,
            next_execution_id: 1,
            next_lease_id: 1,
            group_count: 0,
            group_stride: 0,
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
            canonical_digest: None,
            agents: MutBuf::owned_filled(req.max_agents, AgentHeader::default()),
            channels: MutBuf::owned_filled(req.channel_slots, None),
            transient_slots: MutBuf::owned_filled(req.transient_slots, SlotValue::Bool(false)),
            persistent_slots: MutBuf::owned_filled(req.persistent_slots, SlotValue::Bool(false)),
            group_ids: MutBuf::owned_filled(req.max_groups, GroupId(0)),
            group_slots: MutBuf::owned_filled(req.group_slots, SlotValue::Bool(false)),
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
    pub(crate) mutation_epoch: u64,
}

impl PreparedRestore<'_, '_> {
    /// Look up a live execution in the validated snapshot before joint publication.
    pub fn intent_slot(&self, key: crate::intent::FeedbackKey) -> Option<IntentSlot> {
        if key.channel.0 >= self.slot.num_channels {
            return None;
        }
        let index = self.slot.agents[..self.slot.agent_count]
            .binary_search_by_key(&key.agent, |a| a.id)
            .ok()?;
        let flat = index * usize::from(self.slot.num_channels) + usize::from(key.channel.0);
        let slot = self.slot.channels[flat]?.intent_slot(key.agent, key.channel);
        (slot.key == key).then_some(slot)
    }

    /// Target minimum next tick validated by this restore token.
    pub const fn min_next_tick(&self) -> Tick {
        self.slot.min_next_tick
    }

    /// Canonical digest recorded inside the validated snapshot.
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        self.slot.canonical_digest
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
