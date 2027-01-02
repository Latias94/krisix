#![forbid(unsafe_code)]

use core::mem::size_of;

use krisix::{
    brain::{
        Aggregation, BrainSpec, CompiledBrain, ConsiderationDef, InputSource, ResponseCurve,
        SlotValue, SlotWrite, SlotWriteOp, TransitionTrigger,
    },
    error::KrisixError,
    iaus::{ChannelIncumbent, ScoringMode, eval_consideration_scalar, score_action_targets},
    identity::{AgentId, ChannelId, InputKey, ScopeId, TargetKey},
    intent::UnhandledCompletionPolicy,
    pipeline::{BatchOutput, Kernel},
    score::{NormalizedScore, UtilityValue},
    snapshot::KrisixSnapshot,
    tick::TickDelta,
};
use krisix_cook::{
    CookError,
    builder::{ActionDraft, BrainBuilder},
};
use krisix_oracle::{
    adapter::{MapWorld, to_ref_brain, to_ref_target},
    m1_ref::{RefConsideration, RefCurve, RefInputSource, ref_eval_consideration, ref_score_pair},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

#[test]
fn all_six_response_curves_and_domain_windows_match_independent_reference_bit_for_bit() {
    let _guard = DeterministicFpGuard::enter();
    let lut = [
        NormalizedScore::try_new(0.1).unwrap(),
        NormalizedScore::try_new(0.25).unwrap(),
        NormalizedScore::try_new(0.6).unwrap(),
        NormalizedScore::try_new(0.95).unwrap(),
        NormalizedScore::try_new(1.0).unwrap(),
    ];
    let lut_raw: Vec<f32> = lut.iter().map(|s| s.get()).collect();

    let curves: Vec<(ResponseCurve, RefCurve)> = vec![
        (
            ResponseCurve::Linear {
                y0: NormalizedScore::try_new(0.1).unwrap(),
                y1: NormalizedScore::try_new(0.9).unwrap(),
            },
            RefCurve::Linear { y0: 0.1, y1: 0.9 },
        ),
        (
            ResponseCurve::Linear {
                y0: NormalizedScore::ONE,
                y1: NormalizedScore::try_new(1e-8).unwrap(),
            },
            RefCurve::Linear { y0: 1.0, y1: 1e-8 },
        ),
        (
            ResponseCurve::Step {
                threshold: NormalizedScore::try_new(0.5).unwrap(),
                below: NormalizedScore::try_new(0.2).unwrap(),
                above: NormalizedScore::try_new(0.8).unwrap(),
            },
            RefCurve::Step {
                threshold: 0.5,
                below: 0.2,
                above: 0.8,
            },
        ),
        (
            ResponseCurve::Smoothstep {
                y0: NormalizedScore::try_new(0.05).unwrap(),
                y1: NormalizedScore::try_new(0.95).unwrap(),
            },
            RefCurve::Smoothstep { y0: 0.05, y1: 0.95 },
        ),
        (
            ResponseCurve::Polynomial {
                exponent: 3,
                y0: NormalizedScore::ZERO,
                y1: NormalizedScore::ONE,
            },
            RefCurve::Polynomial {
                exponent: 3,
                y0: 0.0,
                y1: 1.0,
            },
        ),
        (
            ResponseCurve::RationalSigmoid {
                k: 0.0,
                y0: NormalizedScore::try_new(0.2).unwrap(),
                y1: NormalizedScore::try_new(0.9).unwrap(),
            },
            RefCurve::RationalSigmoid {
                k: 0.0,
                y0: 0.2,
                y1: 0.9,
            },
        ),
        (
            ResponseCurve::RationalSigmoid {
                k: 8.5,
                y0: NormalizedScore::try_new(0.1).unwrap(),
                y1: NormalizedScore::try_new(1.0).unwrap(),
            },
            RefCurve::RationalSigmoid {
                k: 8.5,
                y0: 0.1,
                y1: 1.0,
            },
        ),
        (
            ResponseCurve::BakedLut { offset: 0, len: 5 },
            RefCurve::BakedLut(lut_raw),
        ),
    ];

    let windows = [(0.0_f32, 1.0_f32), (0.2, 0.8), (0.25, 0.75)];
    let sample_inputs = [
        0.0_f32,
        -0.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        0.1,
        0.2,
        0.25,
        0.333_333_34,
        0.5,
        0.5_f32.next_down(),
        0.5_f32.next_up(),
        0.666_666_7,
        0.75,
        0.8,
        0.999_999_94,
        1.0,
    ];

    for (prod_curve, ref_curve) in &curves {
        for &(lo, hi) in &windows {
            let prod_c = ConsiderationDef {
                source: InputSource::Agent(InputKey(0)),
                domain_min: NormalizedScore::try_new(lo).unwrap(),
                domain_max: NormalizedScore::try_new(hi).unwrap(),
                curve: *prod_curve,
            };
            let ref_c = RefConsideration {
                source: RefInputSource::Agent(0),
                domain_min: lo,
                domain_max: hi,
                curve: ref_curve.clone(),
            };
            for &x in &sample_inputs {
                let input = NormalizedScore::try_new(x).unwrap();
                let actual = eval_consideration_scalar(input, &prod_c, &lut).unwrap();
                let expected = ref_eval_consideration(x, &ref_c);
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "curve={prod_curve:?}, window=({lo}, {hi}), x={x}"
                );
            }
        }
    }
}

#[test]
fn all_three_aggregators_hysteresis_and_zero_veto_match_reference() {
    let _guard = DeterministicFpGuard::enter();
    for agg in [
        Aggregation::Product,
        Aggregation::CompensatedProduct,
        Aggregation::Minimum,
    ] {
        let mut builder = BrainBuilder::new(1, 1);
        let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
        let draft = ActionDraft::new(ChannelId(0))
            .targeted(true)
            .aggregation(agg)
            .weight(UtilityValue::try_new(2.5).unwrap())
            .hysteresis(
                UtilityValue::try_new(1.25).unwrap(),
                UtilityValue::try_new(0.15).unwrap(),
            )
            .consideration(
                InputSource::TargetPaired(InputKey(1)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::ZERO,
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
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::RationalSigmoid {
                    k: 4.0,
                    y0: NormalizedScore::try_new(0.1).unwrap(),
                    y1: NormalizedScore::ONE,
                },
            );
        let act = builder.add_action("attack", draft);
        builder.scope_action(root, act);
        let built = builder.build().unwrap();
        let ref_brain = to_ref_brain(&built.brain);

        let agent = AgentId(7);
        let t1 = TargetKey::Entity(10);
        let t2 = TargetKey::Entity(20);
        let t3_veto = TargetKey::Entity(30);

        let mut world = MapWorld::default();
        world.set_input(agent, TargetKey::None, InputKey(0), 0.7);
        world.set_input(agent, t1, InputKey(1), 0.6);
        world.set_input(agent, t1, InputKey(2), 0.5);
        world.set_input(agent, t2, InputKey(1), 0.6);
        world.set_input(agent, t2, InputKey(2), 0.5_f32.next_up());
        world.set_input(agent, t3_veto, InputKey(1), 0.0);
        world.set_input(agent, t3_veto, InputKey(2), 1.0);
        let rw = world.to_ref_world();

        // 1. Vetoed incumbent (score 0.0) must NEVER be resurrected by additive hysteresis.
        let veto_res = score_action_targets(
            &built.brain,
            &built.brain.actions()[0],
            agent,
            &[t3_veto],
            Some(ChannelIncumbent {
                action: act.0,
                target: t3_veto,
            }),
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            None,
        )
        .unwrap();
        assert_eq!(veto_res, None);
        assert_eq!(
            ref_score_pair(
                &ref_brain.actions[0],
                agent.0,
                to_ref_target(t3_veto),
                true,
                &rw
            ),
            Ok(None)
        );

        // 2. Without incumbency, 1-ULP higher target t2 beats t1.
        let no_inc = score_action_targets(
            &built.brain,
            &built.brain.actions()[0],
            agent,
            &[t1, t2, t3_veto],
            None,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(no_inc.target, t2);
        let exp_t2 = ref_score_pair(
            &ref_brain.actions[0],
            agent.0,
            to_ref_target(t2),
            false,
            &rw,
        )
        .unwrap()
        .unwrap();
        assert_eq!(no_inc.utility.to_bits(), exp_t2.to_bits());

        // 3. When (act, t1) is live incumbent, hysteresis applies ONLY to t1 (NOT to t2!).
        let with_inc = score_action_targets(
            &built.brain,
            &built.brain.actions()[0],
            agent,
            &[t1, t2],
            Some(ChannelIncumbent {
                action: act.0,
                target: t1,
            }),
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(with_inc.target, t1);
        assert!(with_inc.is_incumbent);
        let exp_t1_inc =
            ref_score_pair(&ref_brain.actions[0], agent.0, to_ref_target(t1), true, &rw)
                .unwrap()
                .unwrap();
        assert_eq!(with_inc.utility.to_bits(), exp_t1_inc.to_bits());
    }
}

#[test]
fn bind_and_cook_validation_reject_invalid_graphs_cycles_and_bad_domains() {
    // 1. Zero-time Always self-loop rejected.
    let mut b = BrainBuilder::new(1, 1);
    let s0 = b.add_scope("s0", None, UnhandledCompletionPolicy::Stay);
    b.add_transition(s0, s0, 1, 1, TransitionTrigger::Always, &[]);
    assert_eq!(b.build().unwrap_err(), CookError::InvalidBrain);

    // 2. Zero-time 3-scope Always cycle rejected.
    let mut b = BrainBuilder::new(1, 1);
    let a = b.add_scope("a", None, UnhandledCompletionPolicy::Stay);
    let c = b.add_scope("b", None, UnhandledCompletionPolicy::Stay);
    let d = b.add_scope("c", None, UnhandledCompletionPolicy::Stay);
    b.add_transition(a, c, 1, 1, TransitionTrigger::Always, &[]);
    b.add_transition(c, d, 1, 1, TransitionTrigger::Always, &[]);
    b.add_transition(d, a, 1, 1, TransitionTrigger::Always, &[]);
    assert_eq!(b.build().unwrap_err(), CookError::InvalidBrain);

    // 3. FailScope without parent or explicit failure_target rejected.
    let mut b = BrainBuilder::new(1, 1);
    let _ = b.add_scope("root", None, UnhandledCompletionPolicy::FailScope);
    assert_eq!(b.build().unwrap_err(), CookError::InvalidBrain);

    // 4. Non-monotonic LUT rejected by add_monotonic_lut.
    let mut b = BrainBuilder::new(1, 1);
    let bad_lut = [
        NormalizedScore::try_new(0.2).unwrap(),
        NormalizedScore::try_new(0.8).unwrap(),
        NormalizedScore::try_new(0.4).unwrap(),
    ];
    assert_eq!(b.add_monotonic_lut(&bad_lut), Err(CookError::InvalidBrain));

    // 5. Slot write type mismatch rejected.
    let mut b = BrainBuilder::new(1, 1);
    let flag = b.add_persistent_slot("flag", SlotValue::Bool(false));
    let s0 = b.add_scope("s0", None, UnhandledCompletionPolicy::Stay);
    let s1 = b.add_scope("s1", None, UnhandledCompletionPolicy::Stay);
    b.add_transition(
        s0,
        s1,
        1,
        1,
        TransitionTrigger::OnEvent(1),
        &[SlotWrite {
            key: krisix::brain::SlotKey::Persistent(flag.0),
            op: SlotWriteOp::AddInt(1),
        }],
    );
    assert_eq!(b.build().unwrap_err(), CookError::InvalidBrain);

    // 6. Quota pool with zero lease ticks rejected.
    let mut b = BrainBuilder::new(1, 1);
    let pool = b.add_quota_pool("p", 1, krisix::brain::QuotaKeying::Global);
    let s0 = b.add_scope("s0", None, UnhandledCompletionPolicy::Stay);
    let act = b.add_action(
        "bad",
        ActionDraft::new(ChannelId(0)).quota(pool, TickDelta(0)),
    );
    b.scope_action(s0, act);
    assert_eq!(b.build().unwrap_err(), CookError::InvalidBrain);

    // 7. Empty BrainSpec rejected directly by CompiledBrain::bind.
    let empty_spec = BrainSpec {
        num_channels: 0,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: &[],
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
    };
    assert_eq!(
        CompiledBrain::bind(empty_spec).unwrap_err(),
        KrisixError::InvalidBrain
    );

    // 8. A target-paired input requires a targeted action.
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let action = b.add_action(
        "untargeted",
        ActionDraft::new(ChannelId(0)).consideration(
            InputSource::TargetPaired(InputKey(0)),
            ResponseCurve::identity(),
        ),
    );
    b.scope_action(root, action);
    assert_eq!(b.build().unwrap_err(), CookError::InvalidBrain);
}

#[test]
fn core_runtime_types_fit_comfortably_on_small_debug_stacks() {
    assert!(size_of::<CompiledBrain<'_>>() <= 512);
    assert!(size_of::<KrisixSnapshot<'_>>() <= 1024);
    assert!(size_of::<Kernel<'_, '_>>() <= 2048);
    assert!(size_of::<BatchOutput<'_>>() <= 256);
}
