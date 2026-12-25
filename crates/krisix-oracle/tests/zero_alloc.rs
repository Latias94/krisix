//! Keep this binary single-test so the global counter isolates one measured region.

use core::{
    alloc::{GlobalAlloc, Layout},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering},
};
use krisix::{score::NormalizedScore, wire::*};
use std::alloc::System;
struct CountingAlloc;
#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;
static CALLS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: All allocation operations forward the original layout and pointer to System.
// Default realloc and alloc_zeroed go through this allocator's alloc method.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: The caller supplies a valid, nonzero layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: System allocated this pointer with the same layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn borrowed_parse_and_score_allocate_nothing() {
    let _guard = verim::fp_guard::DeterministicFpGuard::enter();
    let mut buf = [0; 64];
    let mut w = SectionWriter::new(&mut buf[1..], KRISIXBN_MAGIC, 1).unwrap();
    w.push(SectionKind::CORE, 1, SectionFlags::REQUIRED, b"abc")
        .unwrap();
    let bytes = w.finish().unwrap();
    let before = CALLS.load(Ordering::SeqCst);
    let view = EnvelopeView::parse_with_limits(black_box(bytes), &WireLimits::default()).unwrap();
    black_box(view.section(SectionKind::CORE));
    black_box(NormalizedScore::try_new(black_box(0.5)).unwrap());
    assert!(NormalizedScore::try_new(black_box(f32::NAN)).is_err());
    let after = CALLS.load(Ordering::SeqCst);
    assert_eq!(after - before, 0);
}
