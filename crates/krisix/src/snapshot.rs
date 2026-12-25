//! Host-managed snapshots and canonical digest framing.

use crate::error::KrisixError;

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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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

    /// Return the digest without consuming the hasher.
    pub fn finalize(&self) -> [u8; 32] {
        *self.0.finalize().as_bytes()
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
