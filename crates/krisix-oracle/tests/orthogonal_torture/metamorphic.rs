use krisix::wire::*;

#[test]
fn address_skew_preserves_logical_sections() {
    for shift in 0..32 {
        let mut buf = [0; 128];
        let mut w = SectionWriter::new(&mut buf[shift..], KRISIXCP_MAGIC, 1).unwrap();
        w.push(SectionKind::CORE, 1, SectionFlags::REQUIRED, b"checkpoint")
            .unwrap();
        let bytes = w.finish().unwrap();
        let (header, entries) = krisix_oracle::reference::wire(bytes).unwrap();
        let view = EnvelopeView::parse_with_limits(bytes, &WireLimits::default()).unwrap();
        assert_eq!(header.magic, KRISIXCP_MAGIC);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].kind, 1);
        assert_eq!(entries[0].payload, b"checkpoint");
        assert_eq!(view.section(SectionKind::CORE), Some(entries[0].payload));
    }
}
