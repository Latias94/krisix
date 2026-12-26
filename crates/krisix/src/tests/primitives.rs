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

#[test]
fn conservative_prune_threshold_never_false_prunes_across_aggregations_and_extremes() {
    use crate::{
        brain::{ActionDef, ActionDeliveryPolicy, Aggregation, IndexRange},
        iaus::{apply_weight_and_hysteresis, conservative_prune_acc_threshold},
        identity::ChannelId,
        intent::ResourceMask,
        score::{NormalizedScore, UtilityValue},
        tick::TickDelta,
    };
    use verim::math::next_down_f32;

    fn finalize_scalar(acc: f32, aggregation: Aggregation, c_len: usize) -> f32 {
        match aggregation {
            Aggregation::Product | Aggregation::Minimum => acc,
            Aggregation::CompensatedProduct => {
                if c_len <= 1 {
                    acc
                } else {
                    let mod_factor = 1.0 - (1.0 / (c_len as f32));
                    let make_up = (1.0 - acc) * mod_factor;
                    NormalizedScore::clamp_finite(acc + (make_up * acc)).get()
                }
            }
        }
    }

    let weights = [
        0.0_f32,
        f32::MIN_POSITIVE,
        1.0e-30,
        0.25,
        1.0,
        1.35,
        1.0e10,
        1.0e31,
        f32::MAX,
    ];
    let hyst_pairs = [
        (1.0_f32, 0.0_f32),
        (1.5, 0.25),
        (2.0, 10.0),
        (1.0e20, 1.0e20),
    ];
    let min_viables = [
        0.0_f32,
        f32::MIN_POSITIVE,
        1.0e-20,
        0.001,
        0.333_333_34,
        0.5,
        0.999_999_9,
        1.0,
        1.35,
        1.0e31,
        f32::MAX,
    ];
    let c_lens = [1usize, 2, 3, 4, 8, 16, 64, 1024, 2048];
    let aggs = [
        Aggregation::Product,
        Aggregation::Minimum,
        Aggregation::CompensatedProduct,
    ];

    for &agg in &aggs {
        for &c_len in &c_lens {
            for &w in &weights {
                for &(hmul, hadd) in &hyst_pairs {
                    let action = ActionDef {
                        id: ActionId(0),
                        channel: ChannelId(0),
                        priority: 1,
                        resources: ResourceMask(0),
                        targeted: true,
                        aggregation: agg,
                        weight: UtilityValue::try_new(w).unwrap(),
                        hysteresis_multiplier: UtilityValue::try_new(hmul).unwrap(),
                        hysteresis_additive: UtilityValue::try_new(hadd).unwrap(),
                        considerations: IndexRange::new(0, c_len as u32),
                        min_commit_ticks: TickDelta(0),
                        cooldown_ticks: TickDelta(0),
                        max_duration_ticks: None,
                        quota_pool: None,
                        quota_lease_ticks: TickDelta(0),
                        delivery: ActionDeliveryPolicy::Continuous,
                    };
                    for is_inc in [false, true] {
                        for &mv in &min_viables {
                            let min_viable = UtilityValue::try_new(mv).unwrap();
                            let thresh = conservative_prune_acc_threshold(
                                agg, c_len, &action, is_inc, min_viable,
                            );
                            assert!(
                                thresh.is_finite() && (0.0..=1.0).contains(&thresh),
                                "out-of-range thresh={thresh} for agg={agg:?} c_len={c_len} w={w} mv={mv}"
                            );
                            // Soundness invariant: EVERY `acc <= thresh` MUST finish with
                            // `utility == ZERO` or strictly `< min_viable` (never prune ties!).
                            let probe_accs = [
                                0.0_f32,
                                thresh * 0.5,
                                if thresh > 0.0 {
                                    next_down_f32(thresh)
                                } else {
                                    0.0
                                },
                                thresh,
                            ];
                            for acc in probe_accs {
                                if acc < 0.0 || acc > 1.0 {
                                    continue;
                                }
                                let final_s = finalize_scalar(acc, agg, c_len);
                                let u = apply_weight_and_hysteresis(final_s, &action, is_inc);
                                assert!(
                                    u == UtilityValue::ZERO || u < min_viable,
                                    "FALSE PRUNE: agg={agg:?} c_len={c_len} w={w} inc={is_inc} hyst=({hmul},{hadd}) mv={mv} thresh={thresh} acc={acc} final_s={final_s} u={}",
                                    u.get()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn agent_input_hoisting_caches_across_chunks_and_respects_probe_rejection() {
    use crate::{
        brain::{
            ActionDef, ActionDeliveryPolicy, Aggregation, BrainSpec, CompiledBrain, IndexRange,
            InputSource, ResponseCurve, UnavailableProbePolicy,
        },
        iaus::{ScoringMode, score_action_targets},
        identity::{ChannelId, ProbeKind, SlotId},
        intent::ResourceMask,
        score::{NormalizedScore, UtilityValue},
        tick::TickDelta,
        world::{ProbeResult, SpatialProbe, WorldView},
    };
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct CountingWorld {
        agent_reads: AtomicUsize,
        reject_all: bool,
        fail_agent_input: bool,
    }

    impl WorldView for CountingWorld {
        fn read_input(
            &self,
            _agent: AgentId,
            target: TargetKey,
            input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            if input == InputKey(7) {
                assert_eq!(target, TargetKey::None);
                self.agent_reads.fetch_add(1, Ordering::Relaxed);
                if self.fail_agent_input {
                    return Err(KrisixError::InvalidInput);
                }
                return NormalizedScore::try_new(0.8);
            }
            let s = match target {
                TargetKey::Slot(SlotId(id)) => (id as f32) / 12.0,
                _ => 0.1,
            };
            NormalizedScore::try_new(s)
        }

        fn spatial_probe(&self, probe: SpatialProbe) -> ProbeResult {
            if self.reject_all {
                return ProbeResult::Unavailable;
            }
            match probe.target {
                // Reject the entire first 4-lane chunk so chunk 0 must NOT read `InputSource::Agent`.
                TargetKey::Slot(SlotId(id)) if id <= 4 => ProbeResult::Unavailable,
                TargetKey::Slot(SlotId(id)) => {
                    ProbeResult::Sample(NormalizedScore::try_new((id as f32) / 12.0).unwrap())
                }
                _ => ProbeResult::Unavailable,
            }
        }
    }

    let considerations = [
        ConsiderationDef {
            source: InputSource::SpatialProbe {
                kind: ProbeKind(1),
                on_unavailable: UnavailableProbePolicy::RejectCandidate,
            },
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::Linear {
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        },
        ConsiderationDef {
            source: InputSource::Agent(InputKey(7)),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::Polynomial {
                exponent: 2,
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        },
        ConsiderationDef {
            source: InputSource::TargetPaired(InputKey(8)),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::Linear {
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        },
    ];
    let actions = [ActionDef {
        id: ActionId(0),
        channel: ChannelId(0),
        priority: 5,
        resources: ResourceMask(0),
        targeted: true,
        aggregation: Aggregation::CompensatedProduct,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::new(0, 3),
        min_commit_ticks: TickDelta(0),
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_pool: None,
        quota_lease_ticks: TickDelta(0),
        delivery: ActionDeliveryPolicy::Continuous,
    }];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 1),
        ..scope(0, 0, 0)
    }];
    let scope_actions = [ActionId(0)];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 1,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: &scopes,
        scope_actions: &scope_actions,
        actions: &actions,
        considerations: &considerations,
        lut_table: &[],
        transitions: &[],
        slot_writes: &[],
        transient_slots: &[],
        persistent_slots: &[],
        quota_pools: &[],
    })
    .unwrap();

    let targets: [TargetKey; 11] = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
        TargetKey::Slot(SlotId(5)),
        TargetKey::Slot(SlotId(6)),
        TargetKey::Slot(SlotId(7)),
        TargetKey::Slot(SlotId(8)),
        TargetKey::Slot(SlotId(9)),
        TargetKey::Slot(SlotId(10)),
        TargetKey::Slot(SlotId(11)),
    ];

    // 1. Across 11 targets spanning 3 W4 chunks / 2 W8 chunks, `Agent(7)` must be read EXACTLY ONCE
    //    and `Pruned` must match `Exhaustive` bit-for-bit on every SIMD backend.
    let mut reference = None;
    for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
        for scoring in [ScoringMode::Exhaustive, ScoringMode::Pruned] {
            let world = CountingWorld {
                agent_reads: AtomicUsize::new(0),
                reject_all: false,
                fail_agent_input: false,
            };
            let got = score_action_targets(
                &brain,
                &brain.actions()[0],
                AgentId(1),
                &targets,
                None,
                &world,
                mode,
                scoring,
                None,
            )
            .unwrap();
            assert_eq!(
                world.agent_reads.load(Ordering::Relaxed),
                1,
                "Agent input should be read once across all chunks (mode={mode:?}, scoring={scoring:?})"
            );
            assert_eq!(got.unwrap().target, TargetKey::Slot(SlotId(11)));
            match reference {
                None => reference = Some(got),
                Some(exp) => assert_eq!(got, exp, "parity mismatch ({mode:?}, {scoring:?})"),
            }
        }
    }

    // 2. When `SpatialProbe` rejects every lane before `Agent(7)`, `Agent(7)` is never read
    //    (so an invalid `Agent(7)` input does not surface as an error).
    let world_rejected = CountingWorld {
        agent_reads: AtomicUsize::new(0),
        reject_all: true,
        fail_agent_input: true,
    };
    assert_eq!(
        score_action_targets(
            &brain,
            &brain.actions()[0],
            AgentId(1),
            &targets,
            None,
            &world_rejected,
            SimdMode::Auto,
            ScoringMode::Exhaustive,
            None,
        ),
        Ok(None)
    );
    assert_eq!(world_rejected.agent_reads.load(Ordering::Relaxed), 0);

    // 3. When at least one target survives `SpatialProbe`, invalid `Agent(7)` returns `InvalidInput`.
    let world_err = CountingWorld {
        agent_reads: AtomicUsize::new(0),
        reject_all: false,
        fail_agent_input: true,
    };
    assert_eq!(
        score_action_targets(
            &brain,
            &brain.actions()[0],
            AgentId(1),
            &targets,
            None,
            &world_err,
            SimdMode::Auto,
            ScoringMode::Pruned,
            None,
        ),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(world_err.agent_reads.load(Ordering::Relaxed), 1);
}
