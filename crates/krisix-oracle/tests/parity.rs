//! Local verim and M1 IAUS/Kernel SIMD backend parity with explicit execution coverage (D1).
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
