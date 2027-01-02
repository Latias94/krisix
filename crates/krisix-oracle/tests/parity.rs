//! SIMD backend parity and cross-ISA binary checkpoint and delta relay.
#![forbid(unsafe_code)]

use krisix::{
    brain::{Aggregation, InputSource, ResponseCurve},
    iaus::{ScoringMode, score_action_targets},
    identity::{AgentId, ChannelId, InputKey, PhaseSlot, TargetKey},
    intent::UnhandledCompletionPolicy,
    pipeline::{BatchOutput, Kernel, KernelConfig},
    score::{NormalizedScore, UtilityValue},
    tick::Tick,
    world::NoopTrace,
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use krisix_oracle::adapter::{MapWorld, SplitMix64};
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

#[test]
fn m1_iaus_and_kernel_are_bit_exact_across_simd_modes_and_partial_tails() {
    let _guard = DeterministicFpGuard::enter();
    let mut builder = BrainBuilder::new(2, 1);
    let lut = builder
        .add_monotonic_lut(&[
            NormalizedScore::try_new(0.05).unwrap(),
            NormalizedScore::try_new(0.3).unwrap(),
            NormalizedScore::try_new(0.75).unwrap(),
            NormalizedScore::ONE,
        ])
        .unwrap();
    let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);

    let act_a = builder.add_action(
        "attack",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .aggregation(Aggregation::CompensatedProduct)
            .weight(UtilityValue::try_new(1.75).unwrap())
            .consideration_window(
                InputSource::TargetPaired(InputKey(1)),
                NormalizedScore::try_new(0.1).unwrap(),
                NormalizedScore::try_new(0.9).unwrap(),
                ResponseCurve::RationalSigmoid {
                    k: 6.0,
                    y0: NormalizedScore::try_new(0.1).unwrap(),
                    y1: NormalizedScore::ONE,
                },
            )
            .consideration(
                InputSource::TargetPaired(InputKey(2)),
                ResponseCurve::Smoothstep {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            )
            .consideration(InputSource::Agent(InputKey(0)), lut.as_curve()),
    );
    let act_b = builder.add_action(
        "guard",
        ActionDraft::new(ChannelId(1))
            .targeted(true)
            .aggregation(Aggregation::Minimum)
            .consideration(
                InputSource::TargetPaired(InputKey(1)),
                ResponseCurve::Polynomial {
                    exponent: 4,
                    y0: NormalizedScore::try_new(0.05).unwrap(),
                    y1: NormalizedScore::try_new(0.95).unwrap(),
                },
            )
            .consideration(
                InputSource::TargetPaired(InputKey(2)),
                ResponseCurve::Step {
                    threshold: NormalizedScore::try_new(0.4).unwrap(),
                    below: NormalizedScore::try_new(0.2).unwrap(),
                    above: NormalizedScore::try_new(0.9).unwrap(),
                },
            ),
    );
    builder.scope_action(root, act_a);
    builder.scope_action(root, act_b);
    let built = builder.build().unwrap();

    // Test every partial SIMD tail length 0..=23 (covers W4 and W8 tails).
    let mut rng = SplitMix64::new(0xD1_51AD_0001);
    let mut world = MapWorld::default();
    let agent = AgentId(42);
    world.set_input(agent, TargetKey::None, InputKey(0), 0.63);
    let all_targets: Vec<TargetKey> = (0..23).map(|i| TargetKey::Entity(100 + i)).collect();
    for &t in &all_targets {
        world.set_input(agent, t, InputKey(1), rng.next_score());
        world.set_input(agent, t, InputKey(2), rng.next_score());
    }

    for len in 0..=all_targets.len() {
        let slice = &all_targets[..len];
        for action in built.brain.actions() {
            let expected = score_action_targets(
                &built.brain,
                action,
                agent,
                slice,
                None,
                &world,
                SimdMode::Scalar4,
                ScoringMode::Exhaustive,
                None,
            )
            .unwrap();
            for mode in [SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto] {
                for scoring in [ScoringMode::Exhaustive, ScoringMode::Pruned] {
                    let got = score_action_targets(
                        &built.brain,
                        action,
                        agent,
                        slice,
                        None,
                        &world,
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
        }
    }

    // Full 256-agent multi-tick Kernel canonical digest parity across Scalar4 / Wide4 / Auto.
    let agent_count = 256usize;
    let mut k_world = MapWorld::default();
    for i in 0..agent_count {
        let aid = AgentId(i as u64 + 1);
        k_world.set_input(aid, TargetKey::None, InputKey(0), rng.next_score());
        let tlist: Vec<TargetKey> = (0..7)
            .map(|k| TargetKey::Entity((i * 10 + k) as u64))
            .collect();
        k_world.set_candidates(aid, act_a.0, &tlist);
        k_world.set_candidates(aid, act_b.0, &tlist);
        for &t in &tlist {
            k_world.set_input(aid, t, InputKey(1), rng.next_score());
            k_world.set_input(aid, t, InputKey(2), rng.next_score());
        }
    }

    let run_mode = |mode: SimdMode| -> [u8; 32] {
        let mut kernel =
            Kernel::new_owned(&built.brain, KernelConfig::uniform(agent_count, 32)).unwrap();
        for i in 0..agent_count {
            kernel
                .spawn_agent(AgentId(i as u64 + 1), PhaseSlot(i as u32))
                .unwrap();
        }
        let mut batch = BatchOutput::new_owned(agent_count * 2, agent_count * 2, false);
        let mut trace = NoopTrace;
        for t in 0..5 {
            kernel
                .tick_all(
                    &k_world,
                    Tick(t),
                    agent_count as u32,
                    mode,
                    ScoringMode::Pruned,
                    &mut batch,
                    &mut trace,
                    None,
                )
                .unwrap();
        }
        kernel.canonical_digest()
    };

    let d_scalar = run_mode(SimdMode::Scalar4);
    assert_eq!(run_mode(SimdMode::Wide4), d_scalar);
    assert_eq!(run_mode(SimdMode::Auto), d_scalar);
}

#[test]
fn m2_grid_simd_stencil_is_bit_exact_across_modes_and_partial_widths() {
    use krisix::identity::CellKey;
    use krisix_spatial::{
        FieldLayoutSkew, UpdatePolicy,
        grid::{ChunkedGridField, FloorPortal, GridConfig},
    };

    let _guard = DeterministicFpGuard::enter();
    // Test multiple chunk sizes (covers partial SIMD tails across W4 and W8 lanes!).
    for chunk_size in [2u16, 3, 5, 7, 9, 13] {
        let cfg = GridConfig {
            layer_params: Default::default(),
            chunk_size,
            chunks_x: 2,
            chunks_y: 2,
            floors: 2,
            layers: 2,
            origin_chunk_x: 0,
            origin_chunk_y: 0,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.65,
            decay: 0.07,
            layout_skew: FieldLayoutSkew(128),
            max_portals: 2,
            tile_pool_pages: 64,
        };
        let run_grid = |mode: SimdMode| -> [u8; 32] {
            let mut g = ChunkedGridField::new_owned(cfg).unwrap();
            let wall = CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: chunk_size - 1,
                local_y: 0,
            };
            g.set_wall(wall, true).unwrap();
            g.add_portal(FloorPortal {
                from: CellKey {
                    chunk_x: 0,
                    chunk_y: 0,
                    floor: 0,
                    local_x: 0,
                    local_y: 1,
                },
                to: CellKey {
                    chunk_x: 1,
                    chunk_y: 1,
                    floor: 1,
                    local_x: 0,
                    local_y: 0,
                },
                weight: NormalizedScore::try_new(0.7).unwrap(),
            })
            .unwrap();
            g.splat_stamp(
                0,
                CellKey {
                    chunk_x: 0,
                    chunk_y: 0,
                    floor: 0,
                    local_x: 0,
                    local_y: 0,
                },
                chunk_size,
                UtilityValue::try_new(11.25).unwrap(),
            )
            .unwrap();
            g.splat_stamp(
                1,
                CellKey {
                    chunk_x: 1,
                    chunk_y: 0,
                    floor: 1,
                    local_x: 1,
                    local_y: 1,
                },
                3,
                UtilityValue::try_new(1e-36).unwrap(),
            )
            .unwrap();
            for step in 0..5u64 {
                let t = Tick(step * 2);
                let _ = g.step_slice(t, u32::MAX, mode).unwrap();
                let prep = g.prepare_commit(Tick(t.0 + 1)).unwrap();
                g.publish_commit(prep);
            }
            g.canonical_digest()
        };

        let expected = run_grid(SimdMode::Scalar4);
        assert_eq!(
            run_grid(SimdMode::Wide4),
            expected,
            "chunk_size={chunk_size}"
        );
        assert_eq!(
            run_grid(SimdMode::Auto),
            expected,
            "chunk_size={chunk_size}"
        );
    }
}

#[test]
fn m4_portable_wire_v1_roundtrip_is_bit_exact_across_simd_modes_and_isa() {
    use krisix::{
        identity::CellKey,
        wire::{KRISIXCP_MAGIC, SectionFlags, SectionKind, SectionWriter, WireLimits},
        wire_codec::{
            CORE_SCHEMA_VERSION, decode_brain_envelope_owned, decode_snapshot_payload_into,
            encode_snapshot_payload, snapshot_payload_len,
        },
    };
    use krisix_cook::cook_brain;
    use krisix_spatial::{
        FieldLayoutSkew, UpdatePolicy,
        grid::{ChunkedGridField, GridConfig},
        wire_section::{
            SPATIAL_SCHEMA_VERSION, encode_grid_checkpoint, grid_checkpoint_len,
            prepare_grid_wire_restore, publish_grid_wire_restore,
        },
    };

    let _guard = DeterministicFpGuard::enter();
    let mut bb = BrainBuilder::new(1, 1);
    let root = bb.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act = bb.add_action(
        "engage",
        ActionDraft::new(ChannelId(0)).targeted(true).consideration(
            InputSource::TargetPaired(InputKey(1)),
            ResponseCurve::Smoothstep {
                y0: NormalizedScore::try_new(0.1).unwrap(),
                y1: NormalizedScore::ONE,
            },
        ),
    );
    bb.scope_action(root, act);
    let built = bb.build().unwrap();
    let cooked = cook_brain(&built, true).unwrap();
    let decoded_brain = decode_brain_envelope_owned(&cooked.0, &WireLimits::default()).unwrap();
    assert_eq!(decoded_brain.hash(), built.brain.hash());

    let mut world = MapWorld::default();
    let targets = [
        TargetKey::Entity(1),
        TargetKey::Entity(2),
        TargetKey::Entity(3),
    ];
    for i in 1..=8u64 {
        let a = AgentId(i);
        world.set_candidates(a, act.0, &targets);
        for &t in &targets {
            let v = (((i * 13
                + match t {
                    TargetKey::Entity(e) => e * 7,
                    _ => 0,
                })
                % 80)
                + 10) as f32
                / 100.0;
            world.set_input(a, t, InputKey(1), v);
        }
    }

    let run_with_mode = |mode: SimdMode| -> ([u8; 32], [u8; 32], [u8; 32]) {
        let mut k = Kernel::new_owned(&decoded_brain, KernelConfig::uniform(8, 16)).unwrap();
        for i in 1..=8u64 {
            k.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
        }
        let gcfg = GridConfig {
            layer_params: Default::default(),
            chunk_size: 4,
            chunks_x: 2,
            chunks_y: 2,
            floors: 1,
            layers: 1,
            origin_chunk_x: 0,
            origin_chunk_y: 0,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.5,
            decay: 0.05,
            layout_skew: FieldLayoutSkew(0),
            max_portals: 2,
            tile_pool_pages: 32,
        };
        let mut g = ChunkedGridField::new_owned(gcfg).unwrap();
        g.splat_stamp(
            0,
            CellKey {
                chunk_x: 0,
                chunk_y: 0,
                floor: 0,
                local_x: 1,
                local_y: 1,
            },
            3,
            UtilityValue::try_new(8.0).unwrap(),
        )
        .unwrap();
        let mut batch = BatchOutput::new_owned(32, 32, false);
        let mut trace = NoopTrace;
        for t in 0..3u64 {
            let _ = g.step_slice(Tick(t), u32::MAX, mode).unwrap();
            let _ = k
                .tick_all(
                    &world,
                    Tick(t),
                    8,
                    mode,
                    ScoringMode::Pruned,
                    &mut batch,
                    &mut trace,
                    None,
                )
                .unwrap();
            let pg = g.prepare_commit(Tick(t)).unwrap();
            g.publish_commit(pg);
        }

        let mut snap = k.alloc_snapshot();
        k.capture_with_digest(&mut snap).unwrap();
        let mut p_core = vec![0u8; snapshot_payload_len(&snap).unwrap()];
        encode_snapshot_payload(&snap, &mut p_core).unwrap();
        let mut p_grid = vec![0u8; grid_checkpoint_len(&g).unwrap()];
        encode_grid_checkpoint(&g, &mut p_grid).unwrap();
        let mut env = vec![0u8; 16 + 2 * 24 + p_core.len() + p_grid.len()];
        let bytes = {
            let mut sw = SectionWriter::new(&mut env, KRISIXCP_MAGIC, 2).unwrap();
            sw.push(
                SectionKind::CORE,
                CORE_SCHEMA_VERSION,
                SectionFlags::REQUIRED,
                &p_core,
            )
            .unwrap();
            sw.push(
                SectionKind::SPATIAL_GRID,
                SPATIAL_SCHEMA_VERSION,
                SectionFlags::REQUIRED,
                &p_grid,
            )
            .unwrap();
            sw.finish().unwrap().to_vec()
        };
        let wire_hash = *blake3::hash(&bytes).as_bytes();

        let view = krisix::wire::EnvelopeView::parse_with_support(
            &bytes,
            &WireLimits::default(),
            |kind, ver| kind == SectionKind::SPATIAL_GRID && ver == SPATIAL_SCHEMA_VERSION,
        )
        .unwrap();
        let mut k2 = Kernel::new_owned(&decoded_brain, KernelConfig::uniform(8, 16)).unwrap();
        let mut snap2 = k2.alloc_snapshot();
        let (c_entry, c_payload) = view.section_entry(SectionKind::CORE).unwrap();
        assert_eq!(c_entry.flags, SectionFlags::REQUIRED);
        assert_eq!(c_entry.schema_version, CORE_SCHEMA_VERSION);
        decode_snapshot_payload_into(c_payload, &mut snap2).unwrap();
        let pk = k2.prepare_restore(&snap2).unwrap();
        let mut g2 = ChunkedGridField::new_owned(GridConfig {
            layout_skew: FieldLayoutSkew(512),
            ..gcfg
        })
        .unwrap();
        let (g_entry, g_payload) = view.section_entry(SectionKind::SPATIAL_GRID).unwrap();
        assert_eq!(g_entry.flags, SectionFlags::REQUIRED);
        assert_eq!(g_entry.schema_version, SPATIAL_SCHEMA_VERSION);
        let pg = prepare_grid_wire_restore(&g2, g_payload).unwrap();
        k2.publish_restore(pk);
        publish_grid_wire_restore(&mut g2, pg);

        for t in 3..6u64 {
            let _ = g2.step_slice(Tick(t), u32::MAX, mode).unwrap();
            let _ = k2
                .tick_all(
                    &world,
                    Tick(t),
                    8,
                    mode,
                    ScoringMode::Pruned,
                    &mut batch,
                    &mut trace,
                    None,
                )
                .unwrap();
            let p = g2.prepare_commit(Tick(t)).unwrap();
            g2.publish_commit(p);
        }
        (wire_hash, k2.canonical_digest(), g2.canonical_digest())
    };

    let base = run_with_mode(SimdMode::Scalar4);
    assert_eq!(run_with_mode(SimdMode::Wide4), base);
    assert_eq!(run_with_mode(SimdMode::Auto), base);
    for (label, digest, expected) in [
        (
            "M4_CP_WIRE_HASH",
            base.0,
            "f48ad0c1f4415a88c8e4598701a87b37273663f3299e82af736dfc28cf7fb410",
        ),
        (
            "M4_CP_CORE_DIGEST",
            base.1,
            "9ca559e50fe6981265706264c83a1ca194d6c8ea23ddac7e2414b7ecd4d52c18",
        ),
        (
            "M4_CP_GRID_DIGEST",
            base.2,
            "5c69759f6863eab8a153f3055c118ee657dd28e704a59741958577a37f66dc10",
        ),
    ] {
        let actual = blake3::Hash::from(digest);
        eprintln!("{label}={actual}");
        assert_eq!(actual, blake3::Hash::from_hex(expected).unwrap(), "{label}");
    }
}

#[path = "support/integrated_world.rs"]
mod integrated_world;
#[path = "parity/relay.rs"]
mod relay;
#[path = "parity/top_k.rs"]
mod top_k;
#[path = "support/wire.rs"]
mod wire_fixture;

#[test]
fn physical_cross_isa_relay_packet() {
    let _guard = DeterministicFpGuard::enter();
    let emit = std::env::var_os("KRISIX_RELAY_EMIT");
    let verify = std::env::var_os("KRISIX_RELAY_VERIFY");
    assert!(emit.is_none() || verify.is_none(), "choose one relay mode");
    let modes = &[SimdMode::Scalar4, SimdMode::Wide4, SimdMode::Auto];
    if let Some(dir) = verify {
        relay::Packet::read(dir.as_ref()).verify(modes);
    } else {
        let packet = relay::Packet::produce();
        packet.verify(modes);
        if let Some(dir) = emit {
            packet.write(dir.as_ref());
        }
    }
}
