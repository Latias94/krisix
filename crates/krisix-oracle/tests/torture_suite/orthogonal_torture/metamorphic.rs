#![forbid(unsafe_code)]

use krisix::{
    brain::{Aggregation, InputSource, ResponseCurve},
    iaus::ScoringMode,
    identity::{ActionId, AgentId, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::UnhandledCompletionPolicy,
    pipeline::{BatchOutput, Kernel, KernelConfig},
    score::{NormalizedScore, UtilityValue},
    snapshot::SnapshotContract,
    tick::{Tick, TickDelta},
    world::NoopTrace,
};
use krisix_cook::builder::{ActionDraft, BrainBuilder, BuiltBrain};
use krisix_oracle::adapter::{MapWorld, SplitMix64};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

fn build_meta_brain() -> BuiltBrain {
    let mut b = BrainBuilder::new(2, 3);
    let pool = b.add_quota_pool("cover", 1, true);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    let act0 = b.add_action(
        "cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .aggregation(Aggregation::CompensatedProduct)
            .quota(pool, TickDelta(3))
            .hysteresis(
                UtilityValue::try_new(1.1).unwrap(),
                UtilityValue::try_new(0.05).unwrap(),
            )
            .consideration(
                InputSource::TargetPaired(InputKey(1)),
                ResponseCurve::Smoothstep {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            )
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::try_new(0.2).unwrap(),
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let act1 = b.add_action(
        "watch",
        ActionDraft::new(ChannelId(1))
            .targeted(true)
            .priority(5)
            .consideration(
                InputSource::TargetPaired(InputKey(2)),
                ResponseCurve::RationalSigmoid {
                    k: 4.0,
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    b.scope_action(root, act0);
    b.scope_action(root, act1);
    b.build().unwrap()
}

#[test]
fn canonical_hash_distinguishes_field_split_boundaries() {
    use krisix::snapshot::CanonicalHasher;
    let mut left = CanonicalHasher::new(b"meta");
    left.update(b"alpha");
    left.update(b"beta");

    let mut shifted = CanonicalHasher::new(b"meta");
    shifted.update(b"al");
    shifted.update(b"phabeta");
    assert_ne!(left.finalize(), shifted.finalize());

    let mut joined = CanonicalHasher::new(b"meta");
    joined.update(b"alphabeta");
    assert_ne!(left.finalize(), joined.finalize());

    let mut swapped = CanonicalHasher::new(b"meta");
    swapped.update(b"beta");
    swapped.update(b"alpha");
    assert_ne!(left.finalize(), swapped.finalize());
}

#[test]
fn dense_storage_permutation_and_swap_remove_preserve_exact_canonical_digest() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_meta_brain();
    let ids: Vec<AgentId> = (1..=24).map(|i| AgentId(i * 11)).collect();
    let mut rng = SplitMix64::new(0xAE7A_0001);
    let slots = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
    ];
    let mut world = MapWorld::default();
    for &id in &ids {
        world.set_input(id, TargetKey::None, InputKey(0), rng.next_score());
        world.set_candidates(id, ActionId(0), &slots);
        world.set_candidates(id, ActionId(1), &slots);
        for &sl in &slots {
            world.set_input(id, sl, InputKey(1), rng.next_score());
            world.set_input(id, sl, InputKey(2), rng.next_score());
        }
    }

    let rev: Vec<AgentId> = ids.iter().copied().rev().collect();
    let mut k_asc = Kernel::new_owned(&built.brain, KernelConfig::uniform(64, 32)).unwrap();
    let mut k_rev = Kernel::new_owned(&built.brain, KernelConfig::uniform(64, 32)).unwrap();
    let mut k_comp = Kernel::new_owned(&built.brain, KernelConfig::uniform(64, 32)).unwrap();
    for (idx, (&id_a, &id_r)) in ids.iter().zip(rev.iter()).enumerate() {
        k_asc
            .spawn_agent(id_a, PhaseSlot((id_a.0 % 7) as u32))
            .unwrap();
        k_rev
            .spawn_agent(id_r, PhaseSlot((id_r.0 % 7) as u32))
            .unwrap();
        k_comp
            .spawn_agent(AgentId(800_000 + idx as u64), PhaseSlot(0))
            .unwrap();
        k_comp
            .spawn_agent(id_r, PhaseSlot((id_r.0 % 7) as u32))
            .unwrap();
    }
    for idx in 0..rev.len() {
        k_comp.despawn_agent(AgentId(800_000 + idx as u64)).unwrap();
    }
    // Verify capture+restore compacts dense storage into canonical AgentId ASC order while
    // preserving the exact canonical_digest bit-for-bit!
    let mut snap_rev = k_rev.alloc_snapshot().unwrap();
    let digest_before_compact_restore = k_rev.canonical_digest();
    k_rev.capture(&mut snap_rev).unwrap();
    k_rev.restore(&snap_rev).unwrap();
    assert_eq!(
        k_rev.canonical_digest(),
        digest_before_compact_restore,
        "physical dense reordering via canonical restore must preserve exact canonical_digest"
    );

    let mut batch = BatchOutput::new_owned(128, 128, false);
    let mut trace = NoopTrace;
    for t in 0..10u64 {
        k_asc
            .tick_all(
                &world,
                Tick(t),
                64,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        k_rev
            .tick_all(
                &world,
                Tick(t),
                64,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        k_comp
            .tick_all(
                &world,
                Tick(t),
                64,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        for &id in &ids {
            for c in [ChannelId(0), ChannelId(1)] {
                let a = k_asc.active_execution(id, c).map(|e| (e.action, e.target));
                let r = k_rev.active_execution(id, c).map(|e| (e.action, e.target));
                let b = k_comp.active_execution(id, c).map(|e| (e.action, e.target));
                assert_eq!(
                    a, r,
                    "asc vs rev mismatch at tick {t}, agent {id:?}, ch {c:?}"
                );
                assert_eq!(
                    a, b,
                    "asc vs comp mismatch at tick {t}, agent {id:?}, ch {c:?}"
                );
            }
        }
    }
}

#[test]
fn candidate_order_permutation_and_dominated_candidates_preserve_exact_winners() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_meta_brain();
    let mut rng = SplitMix64::new(0xAE7A_0002);
    let base_slots = [
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
    ];
    let rev_slots = [
        TargetKey::Slot(SlotId(4)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(1)),
    ];
    let dominated = [
        TargetKey::Slot(SlotId(99)),
        TargetKey::Slot(SlotId(1)),
        TargetKey::Slot(SlotId(100)),
        TargetKey::Slot(SlotId(2)),
        TargetKey::Slot(SlotId(3)),
        TargetKey::Slot(SlotId(4)),
    ];

    let mut w_base = MapWorld::default();
    let mut w_rev = MapWorld::default();
    let mut w_dom = MapWorld::default();
    for i in 1..=16u64 {
        let id = AgentId(i);
        let a0 = rng.next_score();
        for w in [&mut w_base, &mut w_rev, &mut w_dom] {
            w.set_input(id, TargetKey::None, InputKey(0), a0);
        }
        w_base.set_candidates(id, ActionId(0), &base_slots);
        w_base.set_candidates(id, ActionId(1), &base_slots);
        w_rev.set_candidates(id, ActionId(0), &rev_slots);
        w_rev.set_candidates(id, ActionId(1), &rev_slots);
        w_dom.set_candidates(id, ActionId(0), &dominated);
        w_dom.set_candidates(id, ActionId(1), &dominated);
        for &sl in &base_slots {
            let s1 = 0.4 + rng.next_score() * 0.6;
            let s2 = 0.4 + rng.next_score() * 0.6;
            for w in [&mut w_base, &mut w_rev, &mut w_dom] {
                w.set_input(id, sl, InputKey(1), s1);
                w.set_input(id, sl, InputKey(2), s2);
            }
        }
        // Strictly dominated candidates with 0.01 scores cannot change winners.
        for dom_sl in [TargetKey::Slot(SlotId(99)), TargetKey::Slot(SlotId(100))] {
            w_dom.set_input(id, dom_sl, InputKey(1), 0.01);
            w_dom.set_input(id, dom_sl, InputKey(2), 0.01);
        }
    }

    let run = |world: &MapWorld, noop_restore: bool| -> [u8; 32] {
        let mut k = Kernel::new_owned(&built.brain, KernelConfig::uniform(16, 32)).unwrap();
        for i in 1..=16u64 {
            k.spawn_agent(AgentId(i), PhaseSlot(i as u32)).unwrap();
        }
        let mut snap = k.alloc_snapshot().unwrap();
        let mut batch = BatchOutput::new_owned(64, 64, false);
        let mut trace = NoopTrace;
        for t in 0..8u64 {
            if noop_restore && t % 2 == 1 {
                k.capture(&mut snap).unwrap();
                k.restore(&snap).unwrap();
            }
            k.tick_all(
                world,
                Tick(t),
                16,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut batch,
                &mut trace,
                None,
            )
            .unwrap();
        }
        k.canonical_digest()
    };

    let d0 = run(&w_base, false);
    assert_eq!(
        run(&w_rev, false),
        d0,
        "candidate enumeration order changed winner"
    );
    assert_eq!(
        run(&w_dom, false),
        d0,
        "strictly dominated candidate changed winner"
    );
    assert_eq!(
        run(&w_base, true),
        d0,
        "mid-run capture+restore changed trajectory"
    );
}

#[test]
fn adding_500_irrelevant_sleeping_agents_leaves_active_trajectories_identical() {
    let _guard = DeterministicFpGuard::enter();
    let built = build_meta_brain();
    let slots = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let mut world = MapWorld::default();
    for i in 1..=10u64 {
        let id = AgentId(i);
        world.set_input(id, TargetKey::None, InputKey(0), 0.7);
        world.set_candidates(id, ActionId(0), &slots);
        world.set_candidates(id, ActionId(1), &slots);
        world.set_input(id, slots[0], InputKey(1), 0.8);
        world.set_input(id, slots[0], InputKey(2), 0.6);
        world.set_input(id, slots[1], InputKey(1), 0.4);
        world.set_input(id, slots[1], InputKey(2), 0.9);
    }

    let mut k_small = Kernel::new_owned(&built.brain, KernelConfig::uniform(16, 16)).unwrap();
    let mut k_large = Kernel::new_owned(&built.brain, KernelConfig::uniform(520, 16)).unwrap();
    for i in 1..=10u64 {
        k_small
            .spawn_agent(AgentId(i), PhaseSlot(i as u32))
            .unwrap();
        k_large
            .spawn_agent(AgentId(i), PhaseSlot(i as u32))
            .unwrap();
    }
    for j in 1000..1500u64 {
        k_large.spawn_agent(AgentId(j), PhaseSlot(0)).unwrap();
        k_large.set_agent_sleep(AgentId(j), true).unwrap();
    }

    let mut b1 = BatchOutput::new_owned(64, 16, false);
    let mut b2 = BatchOutput::new_owned(1040, 16, false);
    let mut trace = NoopTrace;
    for t in 0..6u64 {
        k_small
            .tick_all(
                &world,
                Tick(t),
                10,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut b1,
                &mut trace,
                None,
            )
            .unwrap();
        k_large
            .tick_all(
                &world,
                Tick(t),
                10,
                SimdMode::Auto,
                ScoringMode::Pruned,
                &mut b2,
                &mut trace,
                None,
            )
            .unwrap();
        for i in 1..=10u64 {
            let id = AgentId(i);
            for c in [ChannelId(0), ChannelId(1)] {
                assert_eq!(
                    k_small
                        .active_execution(id, c)
                        .map(|e| (e.action, e.target)),
                    k_large
                        .active_execution(id, c)
                        .map(|e| (e.action, e.target)),
                    "sleeping population perturbed active agent {i} at tick {t}"
                );
            }
        }
    }
}
