use super::*;
use krisix_oracle::reference::{RefWireError, wire_with_support};

#[test]
fn contiguous_envelope_and_core_schema_are_mandatory_even_with_extension_support() {
    let mut buf = [0; 68];
    let mut writer = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 2).unwrap();
    writer
        .push(SectionKind::CORE, 1, SectionFlags::REQUIRED, b"ab")
        .unwrap();
    writer
        .push(SectionKind::SPATIAL_GRID, 1, SectionFlags::REQUIRED, b"cd")
        .unwrap();
    let good = writer.finish().unwrap();
    let limits = WireLimits::default();
    EnvelopeView::parse_with_support(good, &limits, |_, _| true).unwrap();
    wire_with_support(good, |_, _| true).unwrap();
    let mut gap = good.to_vec();
    gap.insert(66, 0);
    gap[48..56].copy_from_slice(&67u64.to_le_bytes());
    let mut trailer = good.to_vec();
    trailer.push(0);
    let mut schema = good.to_vec();
    schema[20..22].copy_from_slice(&2u16.to_le_bytes());
    for (bytes, expected, reference) in [
        (gap, WireError::Overlap, RefWireError::Overlap),
        (trailer, WireError::OutOfBounds, RefWireError::OutOfBounds),
        (
            schema,
            WireError::UnknownRequired(SectionKind::CORE),
            RefWireError::UnknownRequired(1),
        ),
    ] {
        assert_eq!(
            EnvelopeView::parse_with_support(&bytes, &limits, |_, _| true).unwrap_err(),
            expected
        );
        assert_eq!(
            wire_with_support(&bytes, |_, _| true).unwrap_err(),
            reference
        );
    }
}

#[test]
fn independently_valid_htn_and_core_must_agree_at_cook_and_decode() {
    let built = build_rich_core_brain();
    let limits = WireLimits::default();
    let asset = cook_brain(&built, false).unwrap();
    let core = EnvelopeView::parse_with_limits(&asset.0, &limits)
        .unwrap()
        .section(SectionKind::CORE)
        .unwrap();
    for (action, target) in [
        (ActionId(2), TargetKey::None),
        (ActionId(0), TargetKey::None),
        (ActionId(1), TargetKey::Entity(8)),
        (ActionId(0), TargetKey::Entity(8)),
        (ActionId(0), TargetKey::Slot(SlotId(8))),
    ] {
        let mut hb = HtnDomainBuilder::new();
        hb.add_bool_fact("seen", false);
        hb.add_primitive("step", PrimitiveDraft::new(action).target(target));
        let domain = hb.build().unwrap();
        let htn = domain.encode_wire_payload().unwrap();
        decode_domain_payload_owned(&htn).unwrap();
        // Assemble independently to reach the decoder even when the cooker refuses the pair.
        let mut buf = vec![0; SectionWriter::envelope_len(2, core.len() + htn.len()).unwrap()];
        let mut sw = SectionWriter::new(&mut buf, KRISIXBN_MAGIC, 2).unwrap();
        sw.push(
            SectionKind::CORE,
            CORE_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            core,
        )
        .unwrap();
        sw.push(
            SectionKind::HTN_DOMAIN,
            HTN_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            &htn,
        )
        .unwrap();
        let bytes = sw.finish().unwrap();
        let cooked = cook_bundle(&built, BundleExtras::new().with_htn_domain(&domain));
        let decoded = decode_bundle(bytes, &limits, DecodeOptions::new());
        if matches!(target, TargetKey::Slot(_)) {
            assert_eq!(cooked.unwrap().0, bytes);
            assert!(decoded.unwrap().htn_domain.is_some());
        } else {
            assert_eq!(
                cooked.unwrap_err(),
                CookError::InvalidBrain,
                "{action:?} {target:?}"
            );
            assert_eq!(
                decoded.unwrap_err(),
                CookError::InvalidBrain,
                "{action:?} {target:?}"
            );
        }
    }
}

#[test]
fn missing_trace_symbols_keep_numeric_identifiers() {
    let trace = DebugSymbolTable::default().hydrate_trace(
        TraceEvent {
            tick: Tick(9),
            agent: AgentId(3),
            stage_id: StageId::AtomicCommit,
        },
        Some(krisix::identity::ScopeId(42)),
        Some(ActionId(23)),
    );
    assert!(trace.scope_name.is_none() && trace.action_name.is_none());
    assert!(trace.summary.contains("scope=#42 action=#23"));
}

#[test]
fn builders_reject_item_65536_without_wrapping_handles() {
    let mut brain = BrainBuilder::new(1, 1);
    brain.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let mut htn = HtnDomainBuilder::new();
    htn.add_primitive("step", PrimitiveDraft::new(ActionId(0)));
    for id in 0..u16::MAX {
        assert_eq!(brain.add_transient_slot("", SlotValue::Bool(false)).0, id);
        assert_eq!(htn.add_bool_fact("", false).0, krisix_htn::FactKey(id));
    }
    assert_eq!(
        brain
            .add_transient_slot("overflow", SlotValue::Bool(false))
            .0,
        u16::MAX
    );
    assert_eq!(
        htn.add_bool_fact("overflow", false).0,
        krisix_htn::FactKey(u16::MAX)
    );
    assert_eq!(brain.build().unwrap_err(), CookError::CapacityExceeded);
    assert_eq!(htn.build().unwrap_err(), CookError::CapacityExceeded);
}

#[test]
fn lowering_rejects_deep_scope_chains_before_flattening() {
    let mut brain = BrainBuilder::new(1, 1);
    let mut parent = None;
    for _ in 0..(krisix::brain::MAX_SCOPE_DEPTH * 256) {
        parent = Some(brain.add_scope("", parent, UnhandledCompletionPolicy::Stay));
    }
    assert_eq!(brain.build().unwrap_err(), CookError::InvalidBrain);
}
