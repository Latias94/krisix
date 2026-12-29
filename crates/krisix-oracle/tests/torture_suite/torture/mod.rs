//! Differential checks over structured wire mutations and M1 torture qualification.
#![forbid(unsafe_code)]

mod cross_extension_chaos;
mod m1_torture;
mod stateful_fuzz;

use krisix::wire::*;
use krisix_cook::CookedBundle;
use krisix_oracle::{
    inspect_cooked,
    reference::{self, RefEntry, RefHeader, RefWireError},
};

fn classify(error: WireError) -> RefWireError {
    match error {
        WireError::InvalidMagic => RefWireError::InvalidMagic,
        WireError::UnsupportedVersion => RefWireError::UnsupportedVersion,
        WireError::InvalidFlags => RefWireError::InvalidFlags,
        WireError::LimitExceeded => RefWireError::LimitExceeded,
        WireError::Overflow => RefWireError::Overflow,
        WireError::OutOfBounds => RefWireError::OutOfBounds,
        WireError::DuplicateKind => RefWireError::DuplicateKind,
        WireError::Unsorted => RefWireError::Unsorted,
        WireError::Overlap => RefWireError::Overlap,
        WireError::MissingSection(_) => panic!("decoder-only error during envelope framing"),
        WireError::UnknownRequired(k) => RefWireError::UnknownRequired(k.0),
        WireError::SectionCount => panic!("writer-only error during parsing"),
    }
}

fn production(bytes: &[u8]) -> Result<(RefHeader, Vec<RefEntry<'_>>), RefWireError> {
    let view = EnvelopeView::parse_with_limits(bytes, &WireLimits::default()).map_err(classify)?;
    let header = view.header();
    let entries = view
        .entries()
        .map(|e| {
            let (found, payload) = view.section_entry(e.kind).unwrap();
            assert_eq!(found, e);
            assert_eq!(view.section(e.kind), Some(payload));
            let flags = match e.flags {
                SectionFlags::REQUIRED => 1,
                SectionFlags::OPTIONAL => 0,
                _ => panic!("unrecognized flags"),
            };
            RefEntry {
                kind: e.kind.0,
                schema_version: e.schema_version,
                flags,
                offset: e.offset,
                length: e.length,
                payload,
            }
        })
        .collect();
    Ok((
        RefHeader {
            magic: header.magic,
            version: header.version,
            section_count: header.section_count,
        },
        entries,
    ))
}

fn example(magic: [u8; 8]) -> [u8; 72] {
    let mut buf = [0; 72];
    let mut w = SectionWriter::new(&mut buf, magic, 2).unwrap();
    w.push(
        SectionKind::CORE,
        krisix::wire_codec::CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        b"core",
    )
    .unwrap();
    w.push(SectionKind(42), 3, SectionFlags::OPTIONAL, b"meta")
        .unwrap();
    assert_eq!(w.finish().unwrap().len(), 72);
    buf
}

#[test]
fn cooked_inspection_only_accepts_brains() {
    let bn = CookedBundle(example(KRISIXBN_MAGIC).to_vec());
    let cp = CookedBundle(example(KRISIXCP_MAGIC).to_vec());
    assert!(inspect_cooked(&bn).is_ok());
    assert!(production(&cp.0).is_ok());
    assert!(reference::wire(&cp.0).is_ok());
    assert_eq!(inspect_cooked(&cp), Err(RefWireError::InvalidMagic));
}

#[test]
fn all_576_bit_flips_match_metadata_or_error_category() {
    let buf = example(KRISIXBN_MAGIC);
    for bit in 0..576 {
        let mut mutated = buf;
        mutated[bit / 8] ^= 1 << (bit % 8);
        let asset = CookedBundle(mutated.to_vec());
        assert_eq!(production(&mutated), inspect_cooked(&asset), "bit {bit}");
    }
}

#[test]
fn asymmetric_fields_decode_in_little_endian_order_and_gaps_are_rejected() {
    // Hand-encoded directory with a gap before a 0x0123-byte optional payload.
    let mut data = b"KRISIXCP\x01\0\0\0\x01\0\0\0".to_vec();
    data.extend([0x78, 0x56, 0x34, 0x12, 0xcd, 0xab, 0, 0]);
    data.extend([0x34, 0x02, 0, 0, 0, 0, 0, 0]);
    data.extend([0x23, 0x01, 0, 0, 0, 0, 0, 0]);
    data.resize(0x234, 0xee);
    data.resize(0x234 + 0x123, 0x42);
    assert_eq!(production(&data), Err(RefWireError::Overlap));
    assert_eq!(reference::wire(&data), Err(RefWireError::Overlap));
    data.drain(40..0x234);
    data[24..32].copy_from_slice(&40u64.to_le_bytes());
    let (header, entries) = reference::wire(&data).unwrap();
    assert_eq!(
        entries,
        [RefEntry {
            kind: 0x12345678,
            schema_version: 0xabcd,
            flags: 0,
            offset: 40,
            length: 0x123,
            payload: &[0x42; 0x123]
        }]
    );
    assert_eq!(production(&data), Ok((header, entries)));
    for len in 0..data.len() {
        assert_eq!(
            production(&data[..len]),
            reference::wire(&data[..len]),
            "length {len}"
        );
    }
    for offset in [0x0102_0304_0506_0708_u64, u64::MAX - 1] {
        data[24..32].copy_from_slice(&offset.to_le_bytes());
        assert_eq!(production(&data), reference::wire(&data));
    }
}
