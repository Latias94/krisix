//! Local verim backend parity with explicit execution coverage.
#![forbid(unsafe_code)]

use verim::{
    fp_guard::DeterministicFpGuard,
    parity_digest,
    simd::{Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd},
};

struct ExecutedLevel;

impl SimdDispatch for ExecutedLevel {
    type Output = SimdLevel;

    #[inline(always)]
    fn call<S: Simd>(self, _: S) -> SimdLevel {
        S::LEVEL
    }
}

#[test]
fn scalar4_wide4_auto_are_bit_exact() {
    let _guard = DeterministicFpGuard::enter();
    let expected = parity_digest(SimdMode::Scalar4);
    let covered = [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto].map(|mode| {
        let resolved = SimdLevel::resolve(mode);
        let executed = dispatch_simd(resolved, ExecutedLevel);
        assert_eq!(executed, resolved, "{mode:?}");
        assert_eq!(parity_digest(mode), expected, "{mode:?} on {executed:?}");
        eprintln!("{mode:?} -> {executed:?}");
        executed
    });
    assert_eq!(covered[0], SimdLevel::Scalar4);
    assert_eq!(covered[1].lanes(), 4);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    assert_eq!(covered[1], SimdLevel::Neon);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(miri)))]
    assert_eq!(covered[1], SimdLevel::Sse2);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    assert_eq!(covered[1], SimdLevel::Wasm128);
    assert_eq!(covered[2], SimdLevel::detect());
    let names = covered.map(|level| format!("{level:?}"));
    for backend in ["Scalar4", "Sse2", "Avx2", "Neon", "Wasm128"] {
        let status = if names.iter().any(|level| level == backend) {
            "Covered"
        } else {
            "Uncovered"
        };
        eprintln!("{backend} {status}");
    }
}
