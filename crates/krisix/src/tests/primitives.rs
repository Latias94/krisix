use super::*;
use crate::{
    brain::ConsiderationDef,
    iaus::{eval_consideration_scalar, score_channel_actions},
};

#[test]
fn byte_primitives_roundtrip_and_reject_noncanonical_or_truncated_data() {
    const TARGETS: [TargetKey; 4] = [
        TargetKey::None,
        TargetKey::Entity(u64::MAX),
        TargetKey::Cell(CellKey {
            chunk_x: i32::MIN,
            chunk_y: -5,
            floor: 2,
            local_x: 7,
            local_y: 8,
        }),
        TargetKey::Slot(SlotId(u32::MAX)),
    ];
    fn encode(w: &mut WireWriter<'_>) -> Result<(), WireError> {
        w.u8(17)?;
        w.u16(0x1234)?;
        w.u32(u32::MAX)?;
        w.u64(1 << 60)?;
        w.i32(-99)?;
        w.bool(true)?;
        w.f32_bits(-0.0)?;
        w.f64_bits(f64::from_bits(1))?;
        w.canon_signed_f32(-3.5)?;
        w.canon_nonneg_f32(0.0)?;
        w.hash32(&[31; 32])?;
        for target in TARGETS {
            w.target(target)?;
        }
        w.bytes(b"tail")
    }
    let mut size = WireWriter::sizing();
    encode(&mut size).unwrap();
    let n = size.finish();
    let mut bytes = [0; 160];
    let mut w = WireWriter::new(&mut bytes[1..=n]);
    encode(&mut w).unwrap();
    assert_eq!((w.pos(), w.remaining()), (n, 0));
    assert_eq!(w.u8(42), Err(WireError::OutOfBounds));
    assert_eq!(w.finish(), n);
    assert_eq!(&bytes[2..4], &[0x34, 0x12]);
    let mut r = WireReader::new(&bytes[1..=n]);
    assert_eq!(r.u8(), Ok(17));
    assert_eq!(r.u16(), Ok(0x1234));
    assert_eq!(r.u32(), Ok(u32::MAX));
    assert_eq!(r.u64(), Ok(1 << 60));
    assert_eq!(r.i32(), Ok(-99));
    assert_eq!(r.bool(), Ok(true));
    assert_eq!(r.f32_bits().unwrap().to_bits(), (-0.0f32).to_bits());
    assert_eq!(r.f64_bits().unwrap().to_bits(), 1);
    assert_eq!(r.canon_signed_f32(), Ok(-3.5));
    assert_eq!(r.canon_nonneg_f32(), Ok(0.0));
    assert_eq!(r.hash32(), Ok([31; 32]));
    for target in TARGETS {
        assert_eq!(r.target(), Ok(target));
    }
    assert_eq!(r.finish(), Err(WireError::OutOfBounds));
    assert_eq!(r.take_slice(4), Ok(&b"tail"[..]));
    assert_eq!((r.pos(), r.remaining()), (n, 0));
    assert_eq!(r.u64(), Err(WireError::OutOfBounds));
    assert_eq!(r.bytes(usize::MAX), Err(WireError::Overflow));
    assert_eq!(r.finish(), Ok(()));
    for bad in [-0.0, f32::INFINITY, f32::NAN, f32::from_bits(1)] {
        assert_eq!(
            WireWriter::sizing().canon_signed_f32(bad),
            Err(WireError::InvalidFlags)
        );
        assert_eq!(
            WireReader::new(&bad.to_le_bytes()).canon_signed_f32(),
            Err(WireError::InvalidFlags)
        );
    }
    assert_eq!(
        WireReader::new(&(-1.0f32).to_le_bytes()).canon_nonneg_f32(),
        Err(WireError::InvalidFlags)
    );
    assert_eq!(WireReader::new(&[2]).bool(), Err(WireError::InvalidFlags));
    assert_eq!(WireReader::new(&[4]).target(), Err(WireError::InvalidFlags));
}

#[test]
fn directory_borrows_core_v2_but_decoders_still_require_v1() {
    let mut buf = [0; 64];
    let mut writer = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 1).unwrap();
    writer
        .push(SectionKind::CORE, 2, SectionFlags::REQUIRED, b"core")
        .unwrap();
    let bytes = writer.finish().unwrap();
    let limits = WireLimits::default();
    let mut calls = 0;
    let view = EnvelopeView::parse_directory_with_versions(bytes, &limits, |k| {
        calls += 1;
        k == SectionKind::CORE
    })
    .unwrap();
    assert_eq!(calls, 1);
    let (entry, payload) = view.section_entry(SectionKind::CORE).unwrap();
    assert_eq!(entry.schema_version, 2);
    assert!(core::ptr::eq(payload, &bytes[40..]));
    for result in [
        EnvelopeView::parse_with_limits(bytes, &limits),
        EnvelopeView::parse_with_support(bytes, &limits, |_, _| true),
        EnvelopeView::parse_directory_with_versions(bytes, &limits, |_| false),
    ] {
        assert_eq!(
            result.unwrap_err(),
            WireError::UnknownRequired(SectionKind::CORE)
        );
    }
    buf[24] = 41;
    assert_eq!(
        EnvelopeView::parse_directory_with_versions(&buf[..44], &limits, |_| true).unwrap_err(),
        WireError::Overlap
    );
}

#[test]
fn public_scoring_rejects_bad_action_and_lut_indexes() {
    struct Empty;
    impl WorldView for Empty {
        fn read_input(
            &self,
            _: AgentId,
            _: TargetKey,
            _: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            Ok(NormalizedScore::ZERO)
        }
        fn gather_candidates(&self, _: AgentId, _: ActionId) -> CandidateBatch<'_> {
            CandidateBatch(&[])
        }
    }
    let _fp = DeterministicFpGuard::enter();
    let scopes = [scope(0, 0, 0)];
    let brain = CompiledBrain::bind(spec(&scopes, &[])).unwrap();
    assert_eq!(
        score_channel_actions(
            &brain,
            &[ActionId(u16::MAX)],
            ChannelId(0),
            AgentId(0),
            |_| true,
            None,
            None,
            &Empty,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut []
        ),
        Err(KrisixError::InvalidBrain)
    );
    let lut = [NormalizedScore::ZERO, NormalizedScore::ONE];
    for (offset, len) in [(0, 0), (0, 1), (1, 2), (u32::MAX, 2), (0, 2)] {
        let def = ConsiderationDef {
            source: InputSource::Agent(InputKey(0)),
            domain_min: lut[0],
            domain_max: lut[1],
            curve: ResponseCurve::BakedLut { offset, len },
        };
        assert_eq!(
            eval_consideration_scalar(lut[1], &def, &lut),
            if (offset, len) == (0, 2) {
                Ok(lut[1])
            } else {
                Err(KrisixError::InvalidBrain)
            }
        );
    }
}
