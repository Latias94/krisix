use super::*;

fn example(buf: &mut [u8], magic: [u8; 8]) -> &[u8] {
    let mut w = SectionWriter::new(buf, magic, 2).unwrap();
    w.push(SectionKind::CORE, 1, SectionFlags::REQUIRED, b"abc")
        .unwrap();
    w.push(SectionKind(99), 2, SectionFlags::OPTIONAL, b"de")
        .unwrap();
    w.finish().unwrap()
}

fn failure(bytes: &[u8]) -> WireError {
    EnvelopeView::parse_with_limits(bytes, &WireLimits::default()).unwrap_err()
}

#[test]
fn unaligned_all_families() {
    for magic in [KRISIXBN_MAGIC, KRISIXCP_MAGIC, KRISIXDL_MAGIC] {
        let mut data = [0xff; 70];
        let bytes = example(&mut data[1..], magic);
        let view = EnvelopeView::parse_with_limits(bytes, &WireLimits::default()).unwrap();
        assert_eq!(view.header().magic, magic);
        assert_eq!(view.entries().len(), 2);
        assert_eq!(view.section(SectionKind::CORE), Some(&b"abc"[..]));
        assert_eq!(view.section(SectionKind(99)), Some(&b"de"[..]));
        assert_eq!(view.section(SectionKind(2)), None);
        assert_eq!(view.section_entry(SectionKind(2)), None);
        let (entry, payload) = view.section_entry(SectionKind(99)).unwrap();
        assert_eq!(entry.schema_version, 2);
        assert_eq!(payload, b"de");
        for len in 0..bytes.len() {
            assert_eq!(failure(&bytes[..len]), WireError::OutOfBounds);
        }
    }
}

#[test]
fn core_must_be_required_on_write_and_read() {
    for magic in [KRISIXBN_MAGIC, KRISIXCP_MAGIC, KRISIXDL_MAGIC] {
        let mut buf = [0; HEADER + ENTRY];
        let mut writer = SectionWriter::new(&mut buf, magic, 1).unwrap();
        assert_eq!(
            writer.push(SectionKind::CORE, 1, SectionFlags::OPTIONAL, &[]),
            Err(WireError::InvalidFlags)
        );
        writer
            .push(SectionKind::CORE, 1, SectionFlags::REQUIRED, &[])
            .unwrap();
        writer.finish().unwrap();
        buf[HEADER + 6] = 0;
        assert_eq!(failure(&buf), WireError::InvalidFlags);
        assert_eq!(
            EnvelopeView::parse_with_support(&buf, &WireLimits::default(), |_, _| true)
                .unwrap_err(),
            WireError::InvalidFlags
        );
    }
}

#[test]
fn reject_bad_directory() {
    let mut data = [0; 69];
    example(&mut data, KRISIXBN_MAGIC);
    for (index, value, expected) in [
        (0, 0, WireError::InvalidMagic),
        (8, 2, WireError::UnsupportedVersion),
        (10, 1, WireError::InvalidFlags),
        (40, 1, WireError::DuplicateKind),
        (40, 0, WireError::Unsorted),
        (24, 63, WireError::Overlap),
        (48, 66, WireError::Overlap),
        (48, 68, WireError::Overlap),
        (56, 3, WireError::OutOfBounds),
        (46, 2, WireError::InvalidFlags),
        (46, 1, WireError::UnknownRequired(SectionKind(99))),
        (20, 2, WireError::UnknownRequired(SectionKind::CORE)),
    ] {
        let mut bad = data;
        bad[index] = value;
        assert_eq!(failure(&bad), expected);
    }
    data[48..56].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(failure(&data), WireError::Overlap);
    data[48..56].copy_from_slice(&67u64.to_le_bytes());
    data[56..64].copy_from_slice(&u64::MAX.to_le_bytes());
    let limits = WireLimits {
        max_section_bytes: u64::MAX,
        ..WireLimits::default()
    };
    assert_eq!(
        EnvelopeView::parse_with_limits(&data, &limits).unwrap_err(),
        WireError::Overflow
    );
}

#[test]
fn contiguous_sections_and_exact_end_are_required() {
    for magic in [KRISIXBN_MAGIC, KRISIXCP_MAGIC, KRISIXDL_MAGIC] {
        let mut bytes = [0; 70];
        let len = example(&mut bytes, magic).len();
        assert_eq!(failure(&bytes), WireError::OutOfBounds);
        bytes.copy_within(len - 2..len, len - 1);
        bytes[HEADER + ENTRY + 8] += 1;
        assert_eq!(failure(&bytes), WireError::Overlap);
    }
}

#[test]
fn extensions_and_limits() {
    let mut data = [0; 69];
    example(&mut data, KRISIXCP_MAGIC);
    for limits in [
        WireLimits {
            max_sections: 1,
            ..Default::default()
        },
        WireLimits {
            max_bytes: 68,
            ..Default::default()
        },
        WireLimits {
            max_section_bytes: 2,
            ..Default::default()
        },
    ] {
        assert_eq!(
            EnvelopeView::parse_with_limits(&data, &limits).unwrap_err(),
            WireError::LimitExceeded
        );
    }
    data[46] = 1;
    EnvelopeView::parse_with_support(&data, &WireLimits::default(), |k, v| {
        k == SectionKind(99) && v == 2
    })
    .unwrap();
}

#[test]
fn failed_write_is_retryable() {
    let mut data = [0; 41];
    assert_eq!(
        SectionWriter::new(&mut data, KRISIXBN_MAGIC, 1)
            .unwrap()
            .finish(),
        Err(WireError::SectionCount)
    );
    let mut w = SectionWriter::new(&mut data, KRISIXBN_MAGIC, 1).unwrap();
    assert_eq!(
        w.push(SectionKind(101), 1, SectionFlags::OPTIONAL, b"xx"),
        Err(WireError::OutOfBounds)
    );
    w.push(SectionKind::CORE, 1, SectionFlags::REQUIRED, b"a")
        .unwrap();
    assert_eq!(w.finish().unwrap()[40], b'a');
}

#[test]
fn empty_directory_and_zero_length_payloads() {
    let mut buf = [0; 64];
    let empty = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 0)
        .unwrap()
        .finish()
        .unwrap();
    assert_eq!(empty.len(), HEADER);
    let limits = WireLimits::default();
    let view = EnvelopeView::parse_with_limits(empty, &limits).unwrap();
    assert_eq!(view.entries().len(), 0);
    assert_eq!(view.section(SectionKind::CORE), None);

    let mut w = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 2).unwrap();
    w.push(SectionKind::CORE, 1, SectionFlags::REQUIRED, &[])
        .unwrap();
    assert_eq!(
        w.push(SectionKind::CORE, 1, SectionFlags::REQUIRED, &[]),
        Err(WireError::DuplicateKind)
    );
    w.push(SectionKind(101), 1, SectionFlags::OPTIONAL, &[])
        .unwrap();
    assert_eq!(
        w.push(SectionKind(102), 1, SectionFlags::OPTIONAL, &[]),
        Err(WireError::SectionCount)
    );
    let view = EnvelopeView::parse_with_limits(w.finish().unwrap(), &limits).unwrap();
    assert_eq!(view.section(SectionKind::CORE), Some(&[][..]));
    assert_eq!(view.section(SectionKind(101)), Some(&[][..]));
}

#[test]
fn maximum_count_cannot_wrap_to_a_short_directory() {
    let mut buf = [0; HEADER];
    SectionWriter::new(&mut buf, KRISIXBN_MAGIC, 0)
        .unwrap()
        .finish()
        .unwrap();
    buf[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(failure(&buf), WireError::LimitExceeded);
    let limits = WireLimits {
        max_sections: u32::MAX,
        ..Default::default()
    };
    assert!(matches!(
        EnvelopeView::parse_with_limits(&buf, &limits),
        Err(WireError::Overflow | WireError::OutOfBounds)
    ));
}
