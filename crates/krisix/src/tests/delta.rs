//! Stack-only fixtures exercise the Core codec with default features disabled.
use super::*;
use crate::{state::AgentHeader, wire::KRISIXDL_MAGIC, wire_codec::*};

const FLAGS: usize = 169;
const EMPTY_LEN: usize = 178;
const RECORD: usize = 39 + 1 + 5; // Header, empty channel, score slot.

struct Storage<const N: usize> {
    agents: [AgentHeader; N],
    channels: [Option<ActiveExecution>; N],
    slots: [SlotValue; N],
}

impl<const N: usize> Storage<N> {
    fn new() -> Self {
        Self {
            agents: [AgentHeader::default(); N],
            channels: [None; N],
            slots: [SlotValue::Score(NormalizedScore::ZERO); N],
        }
    }

    fn slot(&mut self) -> KrisixSnapshot<'_> {
        let req = SnapshotRequirements {
            max_agents: N,
            channel_slots: N,
            transient_slots: N,
            persistent_slots: 0,
            max_groups: 0,
            group_slots: 0,
            cooldown_slots: 0,
            waiting_age_slots: 0,
            max_leases: 0,
            max_feedback: 0,
            max_events_and_invalidations: 0,
            max_extension_mandatory: 0,
            max_external_proposals: 0,
            max_committed_events: 0,
        };
        KrisixSnapshot::from_buffers(
            req,
            SnapshotBuffers {
                agents: &mut self.agents,
                channels: &mut self.channels,
                transient_slots: &mut self.slots,
                group_slots: &mut [],
                group_ids: &mut [],
                persistent_slots: &mut [],
                cooldowns: &mut [],
                waiting_ages: &mut [],
                leases: &mut [],
                pending_feedback: &mut [],
                pending_events: &mut [],
                pending_invalidations: &mut [],
                pending_ext_mandatory: &mut [],
                pending_external_proposals: &mut [],
                committed_events: &mut [],
            },
        )
        .unwrap()
    }

    fn snapshot(&mut self, ids: &[u64]) -> KrisixSnapshot<'_> {
        let mut s = self.slot();
        s.valid = true;
        s.num_channels = 1;
        s.transient_stride = 1;
        s.next_activation_id = 2;
        s.agent_count = ids.len();
        for (agent, &id) in s.agents.iter_mut().zip(ids) {
            agent.id = AgentId(id);
            agent.activation_id = ActivationId(1);
        }
        s
    }
}

#[test]
fn unaligned_delta_envelope_and_zero_diff_layout() {
    let mut a = Storage::<2>::new();
    let mut b = Storage::<2>::new();
    let base = a.snapshot(&[0, u64::MAX]);
    let mut dst = b.slot();
    let limits = WireLimits::default();
    assert_eq!(core_delta_len(&base, &base), Ok(EMPTY_LEN));
    let mut buf = [0xff; 1 + 40 + EMPTY_LEN];
    let out = &mut buf[1..];
    assert_eq!(encode_core_delta_envelope(&base, &base, out), Ok(out.len()));
    let view = EnvelopeView::parse_with_limits(out, &limits).unwrap();
    assert_eq!(view.header().magic, KRISIXDL_MAGIC);
    let (entry, payload) = view.section_entry(SectionKind::CORE).unwrap();
    assert_eq!(entry.flags, SectionFlags::REQUIRED);
    assert_eq!(entry.schema_version, CORE_SCHEMA_VERSION);
    assert_eq!(
        &payload[96..113],
        &[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(&payload[FLAGS..], &[0; 9]);
    apply_core_delta_envelope_into(&base, out, &limits, &mut dst).unwrap();
    assert_eq!(&*base.agents, &*dst.agents);
    assert_eq!(
        dst.canonical_digest(),
        Some(base.compute_canonical_digest())
    );
    assert_eq!(
        apply_core_delta_envelope_into(
            &base,
            out,
            &WireLimits {
                max_sections: 0,
                ..limits
            },
            &mut dst
        ),
        Err(WireError::LimitExceeded)
    );
    assert!(!dst.is_valid());
    apply_core_delta_envelope_into(&base, out, &limits, &mut dst).unwrap();
    out[..8].copy_from_slice(&KRISIXCP_MAGIC);
    assert_eq!(
        apply_core_delta_envelope_into(&base, out, &limits, &mut dst),
        Err(WireError::InvalidMagic)
    );
    assert!(!dst.is_valid());
    assert_eq!(buf[0], 0xff);
}

#[test]
fn delta_merge_rejects_malformed_lists_tags_floats_and_lengths() {
    let _guard = DeterministicFpGuard::enter();
    let mut a = Storage::<4>::new();
    let mut b = Storage::<4>::new();
    let mut c = Storage::<4>::new();
    let base = a.snapshot(&[1, 3, 5, 7]);
    let target = b.snapshot(&[2, 4, 5, 7]);
    let mut dst = c.slot();
    const FIRST_REMOVED: usize = FLAGS + 5;
    const FIRST_UPSERT: usize = EMPTY_LEN + 16;
    const LEN: usize = FIRST_UPSERT + 2 * RECORD;
    let mut bytes = [0; LEN];
    assert_eq!(encode_core_delta(&base, &target, &mut bytes), Ok(LEN));
    assert_eq!(
        encode_core_delta(&base, &target, &mut [0; LEN - 1]),
        Err(WireError::OutOfBounds)
    );
    apply_core_delta_into(&base, &bytes, &mut dst).unwrap();
    assert_eq!(&*target.agents, &*dst.agents);
    let mut small = Storage::<3>::new();
    let mut short = small.slot();
    assert_eq!(
        apply_core_delta_into(&base, &bytes, &mut short),
        Err(KrisixError::CapacityExceeded)
    );
    assert!(!short.is_valid());
    let mut reject = |bad: &[u8]| {
        dst.valid = true;
        assert!(apply_core_delta_into(&base, bad, &mut dst).is_err());
        assert!(!dst.is_valid());
    };
    for end in 0..LEN {
        reject(&bytes[..end]);
    }
    let mut trailing = [0; LEN + 1];
    trailing[..LEN].copy_from_slice(&bytes);
    reject(&trailing);
    // Setting a change bit and repeating an unchanged empty queue is noncanonical.
    let mut redundant = [0; LEN + 4];
    redundant[..LEN].copy_from_slice(&bytes);
    redundant[FLAGS] = 0x04;
    reject(&redundant);
    for (offset, value) in [
        (0, 1),
        (32, 1),
        (96, 2),
        (97, 1),
        (FLAGS, 0x80),
        (FIRST_REMOVED, 3),                // Duplicate removal.
        (FIRST_REMOVED, 5),                // Descending removals.
        (FIRST_REMOVED, 0),                // Absent ID.
        (FIRST_UPSERT, 1),                 // Both removed and upserted.
        (FIRST_UPSERT + RECORD, 2),        // Duplicate upsert.
        (FIRST_UPSERT + RECORD, 0),        // Descending upserts.
        (FIRST_UPSERT + RECORD, 5),        // Redundant unchanged upsert.
        (FIRST_UPSERT + 39, 2),            // Unknown channel tag.
        (FIRST_UPSERT + 40, 4),            // Unknown slot tag.
        (FIRST_UPSERT + RECORD - 1, 0x80), // Negative zero.
        (FIRST_UPSERT + RECORD - 4, 1),    // Subnormal.
    ] {
        let mut bad = bytes;
        bad[offset] = value;
        reject(&bad);
    }
}

#[test]
fn delta_validates_snapshot_identity_order_and_strides() {
    let mut a = Storage::<2>::new();
    let mut b = Storage::<2>::new();
    let mut c = Storage::<2>::new();
    let mut base = a.snapshot(&[1, 2]);
    let mut target = b.snapshot(&[1, 2]);
    let mut dst = c.snapshot(&[1, 2]);
    let mut bytes = [0; EMPTY_LEN];
    assert_eq!(encode_core_delta(&base, &target, &mut bytes), Ok(EMPTY_LEN));
    dst.persistent_stride = 1;
    assert_eq!(
        apply_core_delta_into(&base, &bytes, &mut dst),
        Err(KrisixError::CapacityExceeded)
    );
    assert!(!dst.is_valid());
    target.transient_stride = 0;
    assert_eq!(core_delta_len(&base, &target), Err(WireError::InvalidFlags));
    target.transient_stride = 1;
    target.brain_hash[0] ^= 1;
    assert_eq!(
        encode_core_delta(&base, &target, &mut bytes),
        Err(WireError::InvalidFlags)
    );
    target.brain_hash = base.brain_hash;
    target.agents[1].id = AgentId(1);
    assert_eq!(core_delta_len(&base, &target), Err(WireError::Unsorted));
    target.agents[1].id = AgentId(2);
    base.agents.swap(0, 1);
    assert_eq!(
        encode_core_delta(&base, &target, &mut bytes),
        Err(WireError::Unsorted)
    );
    base.mark_recycled();
    assert_eq!(core_delta_len(&base, &target), Err(WireError::InvalidFlags));
    assert_eq!(core_delta_len(&target, &base), Err(WireError::InvalidFlags));
    assert_eq!(
        apply_core_delta_into(&base, &bytes, &mut dst),
        Err(KrisixError::Wire(WireError::InvalidFlags))
    );
    assert!(!dst.is_valid());
}

#[test]
fn delta_merge_handles_every_subset_of_four_ids() {
    fn subset(storage: &mut Storage<4>, mask: u8) -> KrisixSnapshot<'_> {
        let mut ids = [0; 4];
        let mut count = 0;
        for (bit, id) in [0, 1, 1 << 48, u64::MAX].into_iter().enumerate() {
            if mask & (1 << bit) != 0 {
                ids[count] = id;
                count += 1;
            }
        }
        storage.snapshot(&ids[..count])
    }
    let mut a = Storage::new();
    let mut b = Storage::new();
    let mut c = Storage::<4>::new();
    let mut dst = c.slot();
    let mut bytes = [0; EMPTY_LEN + 4 * RECORD];
    for before in 0..16 {
        let base = subset(&mut a, before);
        for after in 0..16 {
            let target = subset(&mut b, after);
            let n = encode_core_delta(&base, &target, &mut bytes).unwrap();
            assert_eq!(
                n,
                EMPTY_LEN
                    + (before & !after).count_ones() as usize * 8
                    + (after & !before).count_ones() as usize * RECORD
            );
            apply_core_delta_into(&base, &bytes[..n], &mut dst).unwrap();
            assert_eq!(dst.agent_count, target.agent_count);
            assert_eq!(
                dst.agents[..dst.agent_count],
                target.agents[..target.agent_count]
            );
        }
    }
}

#[test]
fn checkpoint_and_delta_report_the_same_slot_capacity_errors() {
    let mut a = Storage::<2>::new();
    let mut b = Storage::<2>::new();
    let base = a.snapshot(&[1, 2]);
    let mut dst = b.slot();
    let mut cp = [0; 512];
    let checkpoint = encode_core_checkpoint(&base, &mut cp).unwrap();
    let mut dl = [0; EMPTY_LEN];
    encode_core_delta(&base, &base, &mut dl).unwrap();
    dst.num_channels = 2;
    assert_eq!(
        decode_core_checkpoint_into(checkpoint, &WireLimits::default(), &mut dst),
        Err(KrisixError::CapacityExceeded)
    );
    assert_eq!(
        apply_core_delta_into(&base, &dl, &mut dst),
        Err(KrisixError::CapacityExceeded)
    );
    assert!(!dst.is_valid());
    let empty = SectionWriter::new(&mut cp, KRISIXCP_MAGIC, 0)
        .unwrap()
        .finish()
        .unwrap();
    assert_eq!(
        decode_core_checkpoint_into(empty, &WireLimits::default(), &mut dst),
        Err(KrisixError::Wire(WireError::MissingSection(
            SectionKind::CORE
        )))
    );
    assert_eq!(
        apply_core_delta_into(&base, &[], &mut dst),
        Err(KrisixError::Wire(WireError::OutOfBounds))
    );
}
