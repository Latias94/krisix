//! Cross-crate contracts and exact numeric boundaries.
#![forbid(unsafe_code)]

use krisix::{
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
};
use krisix_oracle::reference;
use verim::fp_guard::DeterministicFpGuard;

mod decisions;
mod doc_recipes;
mod host_ergonomics;
mod hostile_matrix;
mod m1_contracts;

#[test]
fn score_domain_and_canonical_bits() {
    let _guard = DeterministicFpGuard::enter();
    for value in [
        0.0,
        -0.0,
        1.0,
        1.0f32.next_up(),
        1.0f32.next_down(),
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        1e-30,
        1e-20,
        f32::MAX,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert_eq!(
            NormalizedScore::try_new(value)
                .ok()
                .map(|s| s.get().to_bits()),
            reference::score(value).map(f32::to_bits)
        );
        assert_eq!(
            UtilityValue::try_new(value).ok().map(|s| s.get().to_bits()),
            reference::utility(value).map(f32::to_bits)
        );
    }
}

#[test]
fn linear_curve_preserves_both_endpoint_bits_after_validation() {
    let _guard = DeterministicFpGuard::enter();
    for (a, b) in [
        (0.1_f32, 1.0),
        (1.0, 1e-8),
        (1.0, 0.1),
        (1.0, f32::MIN_POSITIVE),
        (1e-30, 1e-20),
        (0.5, 0.5_f32.next_up()),
        (0.5, 0.5_f32.next_down()),
    ] {
        for (t, expected) in [(0.0, a), (1.0, b)] {
            assert_eq!(
                reference::linear_curve(t, a, b).unwrap().to_bits(),
                expected.to_bits()
            );
        }
    }
    for tiny in [-0.0, f32::from_bits(0x007f_ffff)] {
        assert_eq!(
            reference::linear_curve(1.0, 1.0, tiny).unwrap().to_bits(),
            0
        );
        assert_eq!(
            reference::linear_curve(0.0, tiny, 1.0).unwrap().to_bits(),
            0
        );
    }
    assert_eq!(reference::linear_curve(0.0, 0.0, f32::NAN), None);
    assert_eq!(reference::linear_curve(1.0, -1.0, 0.0), None);
    assert_eq!(reference::linear_curve(0.25, 1.0, 0.0), Some(0.75));
}

#[test]
fn checked_deadline_arithmetic() {
    for t in [0, 1, 42, u64::MAX - 1, u64::MAX] {
        for d in [0, 1, 2, u32::MAX] {
            assert_eq!(
                Tick(t).checked_add(TickDelta(d)),
                reference::tick(t, d.into()).map(Tick)
            );
            assert_eq!(
                Tick(t).checked_sub(TickDelta(d)),
                reference::tick(t, -i64::from(d)).map(Tick)
            );
        }
    }
    assert!(Tick(4).is_due(Tick(4)));
    assert!(Tick(4).is_due(Tick(5)));
    assert!(!Tick(4).is_due(Tick(3)));
}

#[test]
fn cook_error_equality_includes_extension_and_inner_variant() {
    use krisix_cook::CookError;
    use krisix_htn::HtnError;
    use krisix_spatial::SpatialError;
    assert_ne!(
        CookError::Spatial(SpatialError::CapacityExceeded),
        CookError::Htn(HtnError::InvalidLimits)
    );
    assert_ne!(
        CookError::Spatial(SpatialError::CapacityExceeded),
        CookError::Spatial(SpatialError::InvalidField)
    );
    assert_ne!(
        CookError::Htn(HtnError::InvalidLimits),
        CookError::Htn(HtnError::InvalidFact)
    );
}

#[test]
fn digest_matches_explicit_framing() {
    let mut h = krisix::snapshot::CanonicalHasher::new(b"test");
    h.update(b"abc");
    let bytes = [
        &b"krisix.canonical.v1\0"[..],
        &4u64.to_le_bytes(),
        b"test",
        &3u64.to_le_bytes(),
        b"abc",
    ]
    .concat();
    assert_eq!(h.finalize(), *blake3::hash(&bytes).as_bytes());
}

#[test]
fn positioned_target_matches_independent_wire_and_hash_fields() {
    use krisix::{snapshot::CanonicalHasher, wire::WireWriter};
    use krisix_oracle::adapter::{from_ref_target, to_ref_target};
    let reference = reference::RefTarget::Positioned(i32::MIN, 3, 4, 5, u16::MAX, u64::MAX);
    let target = from_ref_target(reference);
    assert_eq!(to_ref_target(target), reference);
    let fields = reference.fields();
    let mut bytes = [0; 23];
    WireWriter::new(&mut bytes).target(target).unwrap();
    assert_eq!(bytes.as_slice(), fields.concat());
    let mut expected = b"krisix.canonical.v1\0".to_vec();
    for field in core::iter::once(b"test".to_vec()).chain(fields) {
        expected.extend_from_slice(&(field.len() as u64).to_le_bytes());
        expected.extend(field);
    }
    let mut actual = CanonicalHasher::new(b"test");
    actual.update_target_key(target);
    assert_eq!(actual.finalize(), *blake3::hash(&expected).as_bytes());
}
