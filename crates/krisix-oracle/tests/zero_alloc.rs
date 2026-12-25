//! Keep this binary single-test so the global counter isolates one measured region (D7 & D8).

use core::{
    alloc::{GlobalAlloc, Layout},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering},
};
use krisix::{
    brain::{ActionDeliveryPolicy, InputSource, ResponseCurve, SlotValue},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{ActionFeedback, ResourceMask, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig, StageDigestBuffer},
    scheduler::{AgentEvent, AgentInvalidation, MandatoryLimits},
    score::{NormalizedScore, UtilityValue},
    snapshot::{SnapshotContract, StageDigestEntry},
    tick::{Tick, TickDelta},
    wire::*,
    world::{Candidate, CandidateBatch, TraceEvent, TraceSink, WorldView},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use std::alloc::System;
use verim::simd::SimdMode;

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

struct ZeroAllocWorld {
    candidates: [Candidate; 4],
}

impl WorldView for ZeroAllocWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let seed = (agent.0.wrapping_mul(31) ^ u64::from(input.0)) as u32;
        let bonus = match target {
            TargetKey::Slot(SlotId(s)) => s * 17,
            TargetKey::Entity(e) => e as u32 * 13,
            _ => 0,
        };
        let raw = (((seed.wrapping_add(bonus)) % 900) + 100) as f32 / 1000.0;
        NormalizedScore::try_new(raw)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&self.candidates)
    }
}

struct CountingTrace(usize);

impl TraceSink for CountingTrace {
    fn is_enabled(&self) -> bool {
        true
    }
    fn record(&mut self, _event: TraceEvent) {
        self.0 += 1;
    }
}

#[test]
fn steady_state_ticks_snapshots_and_error_paths_allocate_nothing() {
    let _guard = verim::fp_guard::DeterministicFpGuard::enter();

    // Cold setup (preallocation happens ONCE before the measured region).
    let mut builder = BrainBuilder::new(2, 1);
    let pool = builder.add_quota_pool("cover", 1, true);
    let _tr = builder.add_transient_slot("t0", SlotValue::Int(0));
    let _pe = builder.add_persistent_slot("p0", SlotValue::Int(0));
    let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Fault);
    let act_cover = builder.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .quota(pool, TickDelta(3))
            .max_duration(TickDelta(5))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(1)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let act_aim = builder.add_action(
        "aim",
        ActionDraft::new(ChannelId(1))
            .priority(5)
            .resources(ResourceMask(0b10))
            .weight(UtilityValue::try_new(0.8).unwrap())
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Smoothstep {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    builder.scope_action(root, act_cover);
    builder.scope_action(root, act_aim);
    let built = builder.build().unwrap();

    let config = KernelConfig {
        max_agents: 8,
        max_leases: 8,
        max_external_proposals: 4,
        mandatory: MandatoryLimits {
            max_feedback: 2,
            max_events_and_invalidations: 2,
            max_due_deadlines: 8,
            max_expiring_leases: 8,
            max_extension_mandatory: 2,
        },
    };
    let mut kernel = Kernel::new_owned(&built.brain, config).unwrap();
    for i in 0..8 {
        kernel
            .spawn_agent(AgentId(i as u64 + 1), PhaseSlot(i as u32))
            .unwrap();
    }
    let mut snap = kernel.alloc_snapshot().unwrap();
    let mut bad_snap = kernel.alloc_snapshot().unwrap();
    let mut batch = BatchOutput::new_owned(32, 64, true);
    let mut digest_entries = [StageDigestEntry {
        step_index: 0,
        stage_id: krisix::snapshot::StageId::FreezeValidate,
        digest: [0; 32],
    }; 16];

    let mut wire_buf = [0u8; 64];
    let mut w = SectionWriter::new(&mut wire_buf[1..], KRISIXBN_MAGIC, 1).unwrap();
    w.push(SectionKind::CORE, 1, SectionFlags::REQUIRED, b"abc")
        .unwrap();
    let wire_bytes = w.finish().unwrap();

    let world = ZeroAllocWorld {
        candidates: [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(3)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(4)),
            },
        ],
    };
    let mut trace = CountingTrace(0);

    // ===== MEASURED HOT REGION: ZERO HEAP ALLOCATIONS PERMITTED =====
    let before = CALLS.load(Ordering::SeqCst);

    // 1. M0 wire parse + score validation.
    let view =
        EnvelopeView::parse_with_limits(black_box(wire_bytes), &WireLimits::default()).unwrap();
    black_box(view.section(SectionKind::CORE));
    black_box(NormalizedScore::try_new(black_box(0.5)).unwrap());
    assert!(NormalizedScore::try_new(black_box(f32::NAN)).is_err());

    // 2. Steady-state multi-tick execution with tracing, stage digests, leases, and deadlines.
    for t in 0..10 {
        let mut db = StageDigestBuffer::new(&mut digest_entries);
        let report = kernel
            .tick_all(
                &world,
                Tick(t),
                8,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                Some(&mut db),
            )
            .unwrap();
        black_box(report.canonical_digest);
        if t == 3 {
            kernel.capture(&mut snap).unwrap();
        }
    }

    // 3. Snapshot capture, restore, and recycle allocate nothing.
    kernel.capture(&mut bad_snap).unwrap();
    bad_snap.set_brain_hash_for_test([0xFF; 32]);
    assert_eq!(kernel.restore(&bad_snap), Err(KrisixError::RestoreFailed));
    kernel.restore(&snap).unwrap();
    kernel.recycle(&mut bad_snap);

    // 4. Error paths (MandatoryOverload, UnhandledCompletion Fault, StaleFeedback) allocate nothing.
    let live = kernel.active_execution(AgentId(1), ChannelId(1)).unwrap();
    let fb = ActionFeedback {
        key: live.feedback_key(AgentId(1), ChannelId(1)),
        status: TaskStatus::Success,
    };
    kernel.push_feedback(fb).unwrap();
    let plan_err = kernel.plan_tick(&world, Tick(4), 8, &mut trace, None);
    assert_eq!(plan_err, Err(KrisixError::UnhandledCompletion));

    // Overflow mandatory feedback queue cleanly.
    kernel.push_feedback(fb).unwrap();
    assert_eq!(
        kernel.push_feedback(fb),
        Err(KrisixError::MandatoryOverload)
    );

    // Overflow mandatory events/invalidations queue cleanly.
    kernel
        .push_event(AgentEvent {
            agent: AgentId(1),
            event_code: 1,
        })
        .unwrap();
    kernel
        .push_invalidation(AgentInvalidation {
            agent: AgentId(1),
            channel: None,
        })
        .unwrap();
    assert_eq!(
        kernel.push_event(AgentEvent {
            agent: AgentId(2),
            event_code: 2,
        }),
        Err(KrisixError::MandatoryOverload)
    );

    let after = CALLS.load(Ordering::SeqCst);
    assert_eq!(
        after - before,
        0,
        "hot path / snapshot / error paths performed {} heap allocations",
        after - before
    );
    assert!(trace.0 > 0);
}
