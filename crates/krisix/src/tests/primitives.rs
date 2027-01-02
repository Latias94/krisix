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
    assert_eq!(WireReader::new(&[5]).target(), Err(WireError::InvalidFlags));
}

#[test]
fn positioned_wire_v1_preserves_the_full_target() {
    const CELL: CellKey = CellKey {
        chunk_x: -2,
        chunk_y: 3,
        floor: 4,
        local_x: 5,
        local_y: 6,
    };
    const ENTITY: u64 = 0x0807_0605_0403_0201;
    const TARGET: TargetKey = TargetKey::positioned(CELL, ENTITY);
    assert_eq!(TARGET.cell(), TargetKey::Cell(CELL).cell());
    assert_eq!(TARGET.entity(), TargetKey::Entity(ENTITY).entity());
    assert_eq!(TARGET.quota_subject(), TargetKey::Entity(ENTITY));
    let mut bytes = [0; 23];
    WireWriter::new(&mut bytes).target(TARGET).unwrap();
    assert_eq!(
        bytes,
        [
            4, 254, 255, 255, 255, 3, 0, 0, 0, 4, 0, 5, 0, 6, 0, 1, 2, 3, 4, 5, 6, 7, 8
        ]
    );
    assert_eq!(WireReader::new(&bytes).target(), Ok(TARGET));
    for len in 0..bytes.len() {
        assert_eq!(
            WireReader::new(&bytes[..len]).target(),
            Err(WireError::OutOfBounds)
        );
    }
}

#[test]
fn directory_borrows_future_core_but_decoders_require_v1() {
    const FUTURE: u16 = crate::wire_codec::CORE_SCHEMA_VERSION + 1;
    let mut buf = [0; 64];
    let mut writer = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 1).unwrap();
    writer
        .push(SectionKind::CORE, FUTURE, SectionFlags::REQUIRED, b"core")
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
    assert_eq!(entry.schema_version, FUTURE);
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
                        cooldown_group: None,
                        cooldown_ticks: TickDelta(0),
                        max_duration_ticks: None,
                        quota_bindings: crate::quota::QuotaBindings::NONE,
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
        cooldown_group: None,
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_bindings: crate::quota::QuotaBindings::NONE,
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
        group_slots: &[],
        num_cooldown_groups: 0,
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

#[test]
fn batch_input_validation_matches_normalized_score_on_every_edge_bit_pattern() {
    use crate::{
        brain::{
            ActionDef, ActionDeliveryPolicy, Aggregation, BrainSpec, CompiledBrain, IndexRange,
            InputSource, ResponseCurve,
        },
        iaus::{ScoringMode, score_action_targets},
        identity::{ChannelId, SlotId},
        intent::ResourceMask,
        score::{NormalizedScore, UtilityValue},
        tick::TickDelta,
        world::WorldView,
    };

    struct EdgeBatchWorld {
        raw_lane: f32,
        bad_lane_idx: usize,
    }

    impl WorldView for EdgeBatchWorld {
        fn read_input(
            &self,
            _agent: AgentId,
            _target: TargetKey,
            _input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            NormalizedScore::try_new(0.5)
        }

        fn read_input_batch(
            &self,
            _agent: AgentId,
            targets: &[TargetKey],
            _input: InputKey,
            out: &mut [f32],
        ) -> Result<(), KrisixError> {
            if out.len() < targets.len() {
                return Err(KrisixError::CapacityExceeded);
            }
            for (i, dst) in out[..targets.len()].iter_mut().enumerate() {
                *dst = if i == self.bad_lane_idx {
                    self.raw_lane
                } else {
                    0.5
                };
            }
            Ok(())
        }
    }

    let considerations = [ConsiderationDef {
        source: InputSource::TargetPaired(InputKey(0)),
        domain_min: NormalizedScore::ZERO,
        domain_max: NormalizedScore::ONE,
        curve: ResponseCurve::Linear {
            y0: NormalizedScore::ZERO,
            y1: NormalizedScore::ONE,
        },
    }];
    let actions = [ActionDef {
        id: ActionId(0),
        channel: ChannelId(0),
        priority: 1,
        resources: ResourceMask(0),
        targeted: true,
        aggregation: Aggregation::Product,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::new(0, 1),
        min_commit_ticks: TickDelta(0),
        cooldown_group: None,
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_bindings: crate::quota::QuotaBindings::NONE,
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
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &[],
        quota_pools: &[],
    })
    .unwrap();

    // Default `read_input_batch` checks output capacity cleanly.
    struct DefaultOnlyWorld;
    impl WorldView for DefaultOnlyWorld {
        fn read_input(
            &self,
            _agent: AgentId,
            _target: TargetKey,
            _input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            Ok(NormalizedScore::ONE)
        }
    }
    let two_targets = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let mut short_out = [0.0_f32; 1];
    assert_eq!(
        DefaultOnlyWorld.read_input_batch(AgentId(1), &two_targets, InputKey(0), &mut short_out),
        Err(KrisixError::CapacityExceeded)
    );

    let edge_bits: [u32; 18] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // smallest positive subnormal
        0x007F_FFFF, // largest positive subnormal
        f32::MIN_POSITIVE.to_bits(),
        0.5_f32.to_bits(),
        0x3F7F_FFFF, // 1.0.next_down()
        1.0_f32.to_bits(),
        0x3F80_0001, // 1.0.next_up()
        f32::INFINITY.to_bits(),
        0x7FC0_0000, // +qNaN
        0x7F80_0001, // +sNaN
        0x8000_0001, // smallest negative subnormal (must reject!)
        0x807F_FFFF, // largest negative subnormal (must reject!)
        (-f32::MIN_POSITIVE).to_bits(),
        (-1.0_f32).to_bits(),
        f32::NEG_INFINITY.to_bits(),
        0xFFC0_0000, // -qNaN
    ];

    let all_targets = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
        TargetKey::Slot(SlotId(5)),
    ];

    for &bits in &edge_bits {
        let raw = f32::from_bits(bits);
        let expected_valid = NormalizedScore::try_new(raw);
        for chunk_len in [1usize, 3, 4, 5] {
            let bad_idx = chunk_len - 1;
            let world = EdgeBatchWorld {
                raw_lane: raw,
                bad_lane_idx: if bad_idx < 4 { bad_idx } else { 0 },
            };
            let dyn_world: &dyn WorldView = &world;
            for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                for scoring in [ScoringMode::Exhaustive, ScoringMode::Pruned] {
                    let res = score_action_targets(
                        &brain,
                        &brain.actions()[0],
                        AgentId(1),
                        &all_targets[..chunk_len],
                        None,
                        dyn_world,
                        mode,
                        scoring,
                        None,
                    );
                    match expected_valid {
                        Ok(canon) => {
                            let cand = res.expect("valid edge float must be accepted");
                            if chunk_len == 1 {
                                if canon == NormalizedScore::ZERO {
                                    assert_eq!(cand, None, "bits={bits:#010x}");
                                } else {
                                    assert_eq!(
                                        cand.unwrap().utility.to_bits(),
                                        canon.to_bits(),
                                        "bits={bits:#010x}"
                                    );
                                }
                            } else {
                                assert!(cand.is_some());
                            }
                        }
                        Err(err) => {
                            assert_eq!(
                                res,
                                Err(err),
                                "invalid edge float bits={bits:#010x} must fail (len={chunk_len}, mode={mode:?}, scoring={scoring:?})"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn batch_input_and_spatial_probe_batch_match_scalar_and_respect_early_exit_errors() {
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

    struct DualWorld {
        use_batch: bool,
        inject_bad_axis0: bool,
        batch_input_calls: AtomicUsize,
        batch_probe_calls: AtomicUsize,
        scalar_probe_calls: AtomicUsize,
    }

    impl DualWorld {
        fn raw_val(agent: AgentId, target: TargetKey, input: InputKey) -> f32 {
            let tid = match target {
                TargetKey::Slot(SlotId(s)) => u64::from(s),
                _ => 0,
            };
            let mix = agent.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ tid.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ u64::from(input.0).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((mix >> 48) as f32) / 65535.0
        }
    }

    impl WorldView for DualWorld {
        fn read_input(
            &self,
            agent: AgentId,
            target: TargetKey,
            input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            if self.inject_bad_axis0 && input == InputKey(1) && target == TargetKey::Slot(SlotId(2))
            {
                return Err(KrisixError::InvalidInput);
            }
            NormalizedScore::try_new(Self::raw_val(agent, target, input))
        }

        fn read_input_batch(
            &self,
            agent: AgentId,
            targets: &[TargetKey],
            input: InputKey,
            out: &mut [f32],
        ) -> Result<(), KrisixError> {
            if out.len() < targets.len() {
                return Err(KrisixError::CapacityExceeded);
            }
            if !self.use_batch {
                for (dst, &target) in out[..targets.len()].iter_mut().zip(targets.iter()) {
                    *dst = self.read_input(agent, target, input)?.get();
                }
                return Ok(());
            }
            self.batch_input_calls.fetch_add(1, Ordering::Relaxed);
            for (dst, &target) in out[..targets.len()].iter_mut().zip(targets.iter()) {
                *dst = if self.inject_bad_axis0
                    && input == InputKey(1)
                    && target == TargetKey::Slot(SlotId(2))
                {
                    1.25
                } else {
                    Self::raw_val(agent, target, input)
                };
            }
            Ok(())
        }

        fn spatial_probe(&self, probe: SpatialProbe) -> ProbeResult {
            self.scalar_probe_calls.fetch_add(1, Ordering::Relaxed);
            match probe.target {
                // Reject slot 3 so subsequent `TargetPaired` axes skip slot 3 cleanly.
                TargetKey::Slot(SlotId(3)) => ProbeResult::Unavailable,
                TargetKey::Slot(SlotId(s)) => {
                    ProbeResult::Sample(NormalizedScore::try_new((s as f32) / 20.0).unwrap())
                }
                _ => ProbeResult::Unavailable,
            }
        }

        fn spatial_probe_batch(
            &self,
            kind: ProbeKind,
            agent: AgentId,
            targets: &[TargetKey],
            out: &mut [ProbeResult],
        ) -> Result<(), KrisixError> {
            if out.len() < targets.len() {
                return Err(KrisixError::CapacityExceeded);
            }
            if !self.use_batch {
                for (dst, &target) in out[..targets.len()].iter_mut().zip(targets.iter()) {
                    *dst = self.spatial_probe(SpatialProbe {
                        kind,
                        agent,
                        target,
                    });
                }
                return Ok(());
            }
            self.batch_probe_calls.fetch_add(1, Ordering::Relaxed);
            for (dst, &target) in out[..targets.len()].iter_mut().zip(targets.iter()) {
                *dst = match target {
                    TargetKey::Slot(SlotId(3)) => ProbeResult::Unavailable,
                    TargetKey::Slot(SlotId(s)) => {
                        ProbeResult::Sample(NormalizedScore::try_new((s as f32) / 20.0).unwrap())
                    }
                    _ => ProbeResult::Unavailable,
                };
            }
            Ok(())
        }
    }

    let considerations = [
        ConsiderationDef {
            source: InputSource::TargetPaired(InputKey(1)),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::Polynomial {
                exponent: 2,
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        },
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
            source: InputSource::TargetPaired(InputKey(2)),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::Smoothstep {
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
        },
    ];
    let actions = [ActionDef {
        id: ActionId(0),
        channel: ChannelId(0),
        priority: 3,
        resources: ResourceMask(0),
        targeted: true,
        aggregation: Aggregation::CompensatedProduct,
        weight: UtilityValue::try_new(1.25).unwrap(),
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::new(0, 3),
        min_commit_ticks: TickDelta(0),
        cooldown_group: None,
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_bindings: crate::quota::QuotaBindings::NONE,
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
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &[],
        quota_pools: &[],
    })
    .unwrap();

    let targets: [TargetKey; 13] =
        core::array::from_fn(|i| TargetKey::Slot(SlotId((i + 1) as u32)));
    for len in 0..=targets.len() {
        let scalar_world = DualWorld {
            use_batch: false,
            inject_bad_axis0: false,
            batch_input_calls: AtomicUsize::new(0),
            batch_probe_calls: AtomicUsize::new(0),
            scalar_probe_calls: AtomicUsize::new(0),
        };
        let batch_world = DualWorld {
            use_batch: true,
            inject_bad_axis0: false,
            batch_input_calls: AtomicUsize::new(0),
            batch_probe_calls: AtomicUsize::new(0),
            scalar_probe_calls: AtomicUsize::new(0),
        };
        let expected = score_action_targets(
            &brain,
            &brain.actions()[0],
            AgentId(7),
            &targets[..len],
            None,
            &scalar_world,
            SimdMode::Scalar4,
            ScoringMode::Exhaustive,
            None,
        )
        .unwrap();
        for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
            for scoring in [ScoringMode::Exhaustive, ScoringMode::Pruned] {
                let got = score_action_targets(
                    &brain,
                    &brain.actions()[0],
                    AgentId(7),
                    &targets[..len],
                    None,
                    &batch_world,
                    mode,
                    scoring,
                    None,
                )
                .unwrap();
                assert_eq!(
                    got, expected,
                    "len={len}, mode={mode:?}, scoring={scoring:?}"
                );
            }
        }
        if len > 0 {
            assert!(batch_world.batch_input_calls.load(Ordering::Relaxed) > 0);
            assert!(batch_world.batch_probe_calls.load(Ordering::Relaxed) > 0);
        }
    }

    // Even when `Pruned` early-exits right after axis 0 (e.g. high `best` threshold),
    // deferred SIMD validation MUST still surface `Err(InvalidInput)` for axis 0's bad float.
    let bad_world = DualWorld {
        use_batch: true,
        inject_bad_axis0: true,
        batch_input_calls: AtomicUsize::new(0),
        batch_probe_calls: AtomicUsize::new(0),
        scalar_probe_calls: AtomicUsize::new(0),
    };
    let high_best = Some(crate::iaus::ScoredCandidate {
        action: ActionId(0),
        target: TargetKey::Slot(SlotId(99)),
        priority: 3,
        is_incumbent: false,
        utility: UtilityValue::try_new(1.24).unwrap(),
    });
    assert_eq!(
        score_action_targets(
            &brain,
            &brain.actions()[0],
            AgentId(7),
            &targets[..4],
            None,
            &bad_world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            high_best,
        ),
        Err(KrisixError::InvalidInput)
    );

    // Overridden `spatial_probe_batch` must fail closed on undersized `out` slices.
    let mut short = [ProbeResult::Unavailable; 2];
    assert_eq!(
        bad_world.spatial_probe_batch(ProbeKind(0), AgentId(7), &targets[..4], &mut short),
        Err(KrisixError::CapacityExceeded)
    );
}

#[test]
fn local_winner_layout_and_primitive_ergonomics() {
    use crate::{
        pipeline::LocalWinner,
        world::{Candidate, WorldView},
    };

    assert!(
        core::mem::size_of::<LocalWinner>() <= 48,
        "LocalWinner regressed above 48 bytes: {}",
        core::mem::size_of::<LocalWinner>()
    );
    assert_eq!(
        core::mem::size_of::<Candidate>(),
        core::mem::size_of::<TargetKey>()
    );
    assert_eq!(
        core::mem::align_of::<Candidate>(),
        core::mem::align_of::<TargetKey>()
    );

    // `NormalizedScore` / `UtilityValue` conversions and public clamping helpers.
    let ns = NormalizedScore::try_from(0.75_f32).unwrap();
    assert_eq!(UtilityValue::from(ns).to_bits(), ns.to_bits());
    assert_eq!(
        NormalizedScore::try_from(1.5_f32),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(
        UtilityValue::try_from(-0.1_f32),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(NormalizedScore::clamp_finite(2.0), NormalizedScore::ONE);
    assert_eq!(NormalizedScore::clamp_finite(-0.0).to_bits(), 0);
    assert_eq!(
        NormalizedScore::clamp_finite(f32::NAN),
        NormalizedScore::ZERO
    );
    assert_eq!(
        UtilityValue::saturate_nonnegative(f32::INFINITY),
        UtilityValue::MAX
    );
    assert_eq!(UtilityValue::saturate_nonnegative(-5.0), UtilityValue::ZERO);

    // Typed `CompiledBrain` lookup getters.
    let scopes = [scope(0, 0, 0)];
    let actions = [ActionDef {
        id: ActionId(0),
        channel: ChannelId(0),
        targeted: false,
        priority: 1,
        resources: ResourceMask(0),
        considerations: IndexRange::new(0, 0),
        aggregation: Aggregation::Product,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        min_commit_ticks: TickDelta(0),
        max_duration_ticks: None,
        cooldown_group: None,
        cooldown_ticks: TickDelta(0),
        quota_bindings: crate::quota::QuotaBindings::NONE,
        quota_lease_ticks: TickDelta(0),
        delivery: ActionDeliveryPolicy::Continuous,
    }];
    let pools = [crate::brain::QuotaPoolDef {
        id: crate::identity::PoolId(0),
        capacity: 2,
        keying: QuotaKeying::Global,
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 1,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: &scopes,
        scope_actions: &[ActionId(0)],
        actions: &actions,
        considerations: &[],
        lut_table: &[],
        transitions: &[],
        slot_writes: &[],
        transient_slots: &[],
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &[],
        quota_pools: &pools,
    })
    .unwrap();
    assert_eq!(brain.scope(ScopeId(0)).unwrap().id, ScopeId(0));
    assert!(brain.scope(ScopeId(1)).is_none());
    assert_eq!(brain.action(ActionId(0)).unwrap().id, ActionId(0));
    assert!(brain.action(ActionId(1)).is_none());
    assert_eq!(
        brain
            .quota_pool(crate::identity::PoolId(0))
            .unwrap()
            .capacity,
        2
    );
    assert!(brain.quota_pool(crate::identity::PoolId(1)).is_none());

    // Verify `dyn WorldView` object safety still compiles with `spatial_probe_batch -> Result`.
    struct Stub;
    impl WorldView for Stub {
        fn read_input(
            &self,
            _: AgentId,
            _: TargetKey,
            _: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            Ok(NormalizedScore::ZERO)
        }
    }
    let dyn_world: &dyn WorldView = &Stub;
    let mut probes = [ProbeResult::Unavailable; 1];
    assert_eq!(
        dyn_world.spatial_probe_batch(ProbeKind(0), AgentId(1), &[TargetKey::None], &mut probes),
        Ok(())
    );
    assert_eq!(
        dyn_world.spatial_probe_batch(
            ProbeKind(0),
            AgentId(1),
            &[TargetKey::None, TargetKey::None],
            &mut probes,
        ),
        Err(KrisixError::CapacityExceeded)
    );
}

#[test]
fn pruned_reject_candidate_probe_does_not_read_later_target_paired_across_chunk_widths() {
    use crate::{
        brain::{
            ActionDef, ActionDeliveryPolicy, Aggregation, BrainSpec, CompiledBrain, IndexRange,
            InputSource, ResponseCurve, UnavailableProbePolicy,
        },
        iaus::{ScoredCandidate, ScoringMode, score_action_targets},
        identity::{ChannelId, ProbeKind, SlotId},
        intent::ResourceMask,
        score::{NormalizedScore, UtilityValue},
        tick::TickDelta,
        world::{ProbeResult, SpatialProbe, WorldView},
    };

    struct SelectiveProbeWorld;
    impl WorldView for SelectiveProbeWorld {
        fn read_input(
            &self,
            _agent: AgentId,
            target: TargetKey,
            input: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            let TargetKey::Slot(SlotId(id)) = target else {
                return Err(KrisixError::InvalidInput);
            };
            match input {
                InputKey(0) => {
                    if id < 4 {
                        NormalizedScore::try_new(0.25)
                    } else {
                        Ok(NormalizedScore::ONE)
                    }
                }
                InputKey(1) => {
                    if id < 4 {
                        Err(KrisixError::InvalidInput)
                    } else {
                        Ok(NormalizedScore::ONE)
                    }
                }
                _ => Err(KrisixError::InvalidInput),
            }
        }

        fn spatial_probe(&self, probe: SpatialProbe) -> ProbeResult {
            match probe.target {
                TargetKey::Slot(SlotId(id)) if id < 4 => ProbeResult::Unavailable,
                TargetKey::Slot(_) => ProbeResult::Sample(NormalizedScore::ONE),
                _ => ProbeResult::Unavailable,
            }
        }
    }

    let considerations = [
        ConsiderationDef {
            source: InputSource::TargetPaired(InputKey(0)),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::identity(),
        },
        ConsiderationDef {
            source: InputSource::SpatialProbe {
                kind: ProbeKind(1),
                on_unavailable: UnavailableProbePolicy::RejectCandidate,
            },
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::identity(),
        },
        ConsiderationDef {
            source: InputSource::TargetPaired(InputKey(1)),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::identity(),
        },
    ];
    let actions = [ActionDef {
        id: ActionId(0),
        channel: ChannelId(0),
        priority: 10,
        resources: ResourceMask::NONE,
        targeted: true,
        aggregation: Aggregation::Product,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::new(0, 3),
        min_commit_ticks: TickDelta(0),
        cooldown_group: None,
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_bindings: crate::quota::QuotaBindings::NONE,
        quota_lease_ticks: TickDelta(0),
        delivery: ActionDeliveryPolicy::Continuous,
    }];
    let scopes = [ScopeDef {
        actions: IndexRange::new(0, 1),
        ..scope(0, 0, 0)
    }];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 1,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: &scopes,
        scope_actions: &[ActionId(0)],
        actions: &actions,
        considerations: &considerations,
        lut_table: &[],
        transitions: &[],
        slot_writes: &[],
        transient_slots: &[],
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &[],
        quota_pools: &[],
    })
    .unwrap();

    let best_in = Some(ScoredCandidate {
        action: ActionId(1),
        target: TargetKey::Slot(SlotId(99)),
        priority: 10,
        utility: UtilityValue::try_new(0.5).unwrap(),
        is_incumbent: false,
    });
    let all_targets = [
        TargetKey::Slot(SlotId(0)),
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
        TargetKey::Slot(SlotId(5)),
        TargetKey::Slot(SlotId(6)),
        TargetKey::Slot(SlotId(7)),
        TargetKey::Slot(SlotId(8)),
    ];
    for count in [5usize, 8, 9] {
        let targets = &all_targets[..count];
        for simd in [SimdMode::Scalar4, SimdMode::Auto] {
            let pruned = score_action_targets(
                &brain,
                &actions[0],
                AgentId(1),
                targets,
                None,
                &SelectiveProbeWorld,
                simd,
                ScoringMode::Pruned,
                best_in,
            )
            .expect(
                "pruned scoring must not read TargetPaired after partial RejectCandidate probe",
            );
            let exhaustive = score_action_targets(
                &brain,
                &actions[0],
                AgentId(1),
                targets,
                None,
                &SelectiveProbeWorld,
                simd,
                ScoringMode::Exhaustive,
                best_in,
            )
            .expect("exhaustive scoring must succeed");
            assert_eq!(pruned, exhaustive);
            assert_eq!(pruned.unwrap().target, TargetKey::Slot(SlotId(4)));
        }
    }
}

#[test]
fn rational_sigmoid_zero_k_matches_linear_and_guardrails_hold() {
    use crate::{
        brain::{
            ActionDef, ActionDeliveryPolicy, Aggregation, BrainSpec, CompiledBrain, IndexRange,
            InputSource, ResponseCurve,
        },
        iaus::{ScoringMode, eval_consideration_scalar, score_action_targets},
        identity::ChannelId,
        intent::ResourceMask,
        score::{NormalizedScore, UtilityValue},
        tick::TickDelta,
        world::WorldView,
    };

    // Exact 2^-26 (normal IEEE-754 binary32: exp = 127 - 26 = 101 = 0x65 -> 0x3280_0000).
    let tiny = NormalizedScore::try_new(f32::from_bits(0x3280_0000)).unwrap();
    let lin = ConsiderationDef {
        source: InputSource::Agent(InputKey(0)),
        domain_min: NormalizedScore::ZERO,
        domain_max: NormalizedScore::ONE,
        curve: ResponseCurve::Linear {
            y0: NormalizedScore::ZERO,
            y1: NormalizedScore::ONE,
        },
    };
    let sig0 = ConsiderationDef {
        curve: ResponseCurve::RationalSigmoid {
            k: 0.0,
            y0: NormalizedScore::ZERO,
            y1: NormalizedScore::ONE,
        },
        ..lin
    };
    let y_lin = eval_consideration_scalar(tiny, &lin, &[]).unwrap();
    let y_sig = eval_consideration_scalar(tiny, &sig0, &[]).unwrap();
    assert_eq!(y_sig.to_bits(), y_lin.to_bits());
    assert!(y_sig.get() > 0.0);

    // Negative subnormal must be rejected at bit level.
    assert_eq!(
        NormalizedScore::try_new(f32::from_bits(0x8000_0001)),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(
        UtilityValue::try_new(f32::from_bits(0x8000_0001)),
        Err(KrisixError::InvalidInput)
    );
    assert_eq!(NormalizedScore::try_new(-0.0).unwrap().to_bits(), 0);

    // Standalone `score_action_targets` rejects `hysteresis_multiplier < 1.0`.
    let root_scopes = [scope(0, 0, 0)];
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 1,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: &root_scopes,
        scope_actions: &[],
        actions: &[],
        considerations: &[],
        lut_table: &[],
        transitions: &[],
        slot_writes: &[],
        transient_slots: &[],
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &[],
        quota_pools: &[],
    })
    .unwrap();
    let bad_action = ActionDef {
        id: ActionId(0),
        channel: ChannelId(0),
        priority: 1,
        resources: ResourceMask::NONE,
        targeted: false,
        aggregation: Aggregation::Product,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::try_new(0.25).unwrap(),
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::new(0, 0),
        min_commit_ticks: TickDelta(0),
        cooldown_group: None,
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_bindings: crate::quota::QuotaBindings::NONE,
        quota_lease_ticks: TickDelta(0),
        delivery: ActionDeliveryPolicy::Continuous,
    };
    struct Stub;
    impl WorldView for Stub {
        fn read_input(
            &self,
            _: AgentId,
            _: TargetKey,
            _: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            Ok(NormalizedScore::ONE)
        }
    }
    assert_eq!(
        score_action_targets(
            &brain,
            &bad_action,
            AgentId(1),
            &[TargetKey::None],
            None,
            &Stub,
            SimdMode::Scalar4,
            ScoringMode::Pruned,
            None,
        ),
        Err(KrisixError::InvalidBrain)
    );
}

#[test]
fn public_stateless_simd_math_primitives_flush_subnormals_and_match_scalar() {
    use crate::{
        brain::{Aggregation, ResponseCurve},
        iaus::{
            accumulate_axis_simd, apply_weight_and_hysteresis_raw, eval_consideration_scalar,
            eval_consideration_simd, finalize_aggregate_simd, validate_and_canonicalize_batch_simd,
        },
        score::{NormalizedScore, UtilityValue},
    };
    use verim::simd::{MAX_SIMD_LANES, Scalar4Token, Simd};

    let s = Scalar4Token;
    let raw = [
        -0.0_f32,
        f32::MIN_POSITIVE,
        0.5_f32,
        f32::from_bits(0x8000_0001), // negative subnormal -> invalid
    ];
    let (mask, canon) = validate_and_canonicalize_batch_simd(s, s.load_f32s(&raw));
    assert_eq!(s.bitmask(mask) & 0b1111, 0b0111);
    let mut cbuf = [0.0_f32; MAX_SIMD_LANES];
    s.store_f32s(canon, &mut cbuf);
    assert_eq!(cbuf[0].to_bits(), 0);
    assert_eq!(cbuf[1].to_bits(), f32::MIN_POSITIVE.to_bits());
    assert_eq!(cbuf[2], 0.5);
    assert_eq!(cbuf[3].to_bits(), 0);

    // `accumulate_axis_simd` MUST flush binary32 subnormals on every Product multiply (`MIN_POSITIVE * 0.75 -> +0.0`).
    let acc = s.splat_f32(f32::MIN_POSITIVE);
    let y = s.splat_f32(0.75);
    let prod = accumulate_axis_simd(s, acc, y, Aggregation::Product);
    let mut pbuf = [0.0_f32; MAX_SIMD_LANES];
    s.store_f32s(prod, &mut pbuf);
    assert_eq!(pbuf[0].to_bits(), 0);

    // `eval_consideration_simd` validates domain/curve and matches `eval_consideration_scalar`.
    let curve = ResponseCurve::Polynomial {
        exponent: 2,
        y0: NormalizedScore::ZERO,
        y1: NormalizedScore::ONE,
    };
    assert_eq!(
        eval_consideration_simd(
            s,
            s.splat_f32(0.5),
            NormalizedScore::ONE,
            NormalizedScore::ZERO,
            curve,
            &[]
        )
        .unwrap_err(),
        KrisixError::InvalidBrain
    );
    let simd_y = eval_consideration_simd(
        s,
        s.splat_f32(0.5),
        NormalizedScore::ZERO,
        NormalizedScore::ONE,
        curve,
        &[],
    )
    .unwrap();
    let finalized = finalize_aggregate_simd(s, simd_y, Aggregation::CompensatedProduct, 2);
    let mut fbuf = [0.0_f32; MAX_SIMD_LANES];
    s.store_f32s(finalized, &mut fbuf);
    let scalar_y = eval_consideration_scalar(
        NormalizedScore::try_new(0.5).unwrap(),
        &ConsiderationDef {
            source: crate::brain::InputSource::Agent(InputKey(0)),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve,
        },
        &[],
    )
    .unwrap();
    assert_eq!(scalar_y.get(), 0.25);
    // CompensatedProduct(n=2, acc=0.25) = 0.25 + (1 - 0.25) * 0.5 * 0.25 = 0.34375.
    assert_eq!(fbuf[0], 0.34375);

    // Zero veto remains zero even for incumbents.
    assert_eq!(
        apply_weight_and_hysteresis_raw(
            NormalizedScore::ZERO,
            UtilityValue::try_new(10.0).unwrap(),
            UtilityValue::try_new(2.0).unwrap(),
            UtilityValue::try_new(5.0).unwrap(),
            true,
        ),
        UtilityValue::ZERO
    );
    assert_eq!(
        apply_weight_and_hysteresis_raw(
            NormalizedScore::try_new(0.5).unwrap(),
            UtilityValue::try_new(2.0).unwrap(),
            UtilityValue::try_new(1.5).unwrap(),
            UtilityValue::try_new(0.25).unwrap(),
            true,
        ),
        UtilityValue::try_new(1.75).unwrap()
    );
}
