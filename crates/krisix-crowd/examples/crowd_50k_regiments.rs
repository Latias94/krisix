//! Total War–scale crowd AI with `CrowdWorld`: multi-worker 1T vs 4T bit-exact parity,
//! F+1 regiment orders, zero-page-copy casualty volleys, and microsecond CoW rollback.
//!
//! Run with:
//! ```sh
//! cargo run -p krisix-crowd --features std --release --example crowd_50k_regiments
//! ```

use krisix::{brain::IndexRange, prelude::*};
use krisix_crowd::prelude::*;

struct BattlefieldInputs {
    regiments: u64,
}

impl CrowdWorldView for BattlefieldInputs {
    fn read_unit_input(
        &self,
        unit: CrowdUnitId,
        group: CrowdGroup,
        input: InputKey,
    ) -> Result<NormalizedScore, CrowdError> {
        let reg = match group {
            CrowdGroup::Regiment(AgentId(r)) => r,
            CrowdGroup::Independent => 0,
        };
        let hash = unit
            .0
            .wrapping_mul(2_654_435_761)
            .wrapping_add(reg.wrapping_mul(37))
            .wrapping_add(u64::from(input.0).wrapping_mul(97));
        let raw = ((hash >> 16) & 0xFF) as f32 / 255.0;
        let biased = match input.0 {
            0 => raw * 0.85,
            1 => (1.0 - raw) * 0.75 + (reg % self.regiments.max(1)) as f32 * 0.001,
            _ => raw * 0.50,
        };
        Ok(NormalizedScore::clamp_finite(biased))
    }
}

fn build_crowd_config() -> Result<CompiledCrowdConfig<'static>, CrowdError> {
    static ARCHETYPES: [CrowdArchetypeDef; 1] = [CrowdArchetypeDef {
        id: CrowdArchetypeId(0),
        actions: IndexRange::new(0, 3),
    }];
    static ARCHETYPE_ACTIONS: [CrowdActionId; 3] =
        [CrowdActionId(0), CrowdActionId(1), CrowdActionId(2)];
    static ACTIONS: [CrowdActionDef; 3] = [
        CrowdActionDef {
            id: CrowdActionId(0), // Hold formation
            priority: 10,
            aggregation: Aggregation::Product,
            weight: UtilityValue::ONE,
            hysteresis_multiplier: UtilityValue::ONE,
            hysteresis_additive: UtilityValue::ZERO,
            considerations: IndexRange::new(0, 2),
            min_commit_ticks: TickDelta(2),
            cooldown_ticks: TickDelta(1),
        },
        CrowdActionDef {
            id: CrowdActionId(1), // Advance / charge
            priority: 20,
            aggregation: Aggregation::Product,
            weight: UtilityValue::ONE,
            hysteresis_multiplier: UtilityValue::ONE,
            hysteresis_additive: UtilityValue::ZERO,
            considerations: IndexRange::new(2, 2),
            min_commit_ticks: TickDelta(2),
            cooldown_ticks: TickDelta(1),
        },
        CrowdActionDef {
            id: CrowdActionId(2), // Rout / fall back
            priority: 30,
            aggregation: Aggregation::Product,
            weight: UtilityValue::ONE,
            hysteresis_multiplier: UtilityValue::ONE,
            hysteresis_additive: UtilityValue::ZERO,
            considerations: IndexRange::new(4, 1),
            min_commit_ticks: TickDelta(3),
            cooldown_ticks: TickDelta(2),
        },
    ];
    static CONSIDERATIONS: [CrowdConsideration; 5] = [
        CrowdConsideration {
            input: InputKey(0),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::identity(),
        },
        CrowdConsideration {
            input: InputKey(1),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::polynomial(2),
        },
        CrowdConsideration {
            input: InputKey(1),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::identity(),
        },
        CrowdConsideration {
            input: InputKey(2),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::smoothstep(),
        },
        CrowdConsideration {
            input: InputKey(2),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::polynomial(3),
        },
    ];

    CompiledCrowdConfig::bind(CrowdConfigSpec {
        archetypes: &ARCHETYPES,
        archetype_actions: &ARCHETYPE_ACTIONS,
        actions: &ACTIONS,
        considerations: &CONSIDERATIONS,
        lut_table: &[],
    })
}

fn format_hex_prefix(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(16);
    for byte in &digest[..8] {
        use core::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn run_parallel_tick(
    world: &mut CrowdWorld<'_>,
    inputs: &BattlefieldInputs,
    tick: Tick,
    workers: usize,
) -> Result<CrowdCommitReport, CrowdError> {
    let plan = world.plan_tick(tick)?;
    let mut outputs: Vec<CrowdBatchOutput<'static>> = (0..workers)
        .map(|w| world.alloc_batch_output(plan.worker_range(w, workers).len()))
        .collect();

    std::thread::scope(|scope| {
        let world_ref: &CrowdWorld<'_> = world;
        let handles: Vec<_> = outputs
            .iter_mut()
            .enumerate()
            .map(|(w, out)| {
                let range = plan.worker_range(w, workers);
                scope.spawn(move || {
                    let _fp = DeterministicFpGuard::enter();
                    world_ref.run_batch(&plan, range, inputs, SimdMode::Auto, out)
                })
            })
            .collect();
        for h in handles {
            h.join().expect("crowd worker panicked")?;
        }
        Ok::<(), CrowdError>(())
    })?;

    let prepared = world.prepare_commit(&plan, &outputs)?;
    let report = world.publish_commit(prepared, &outputs);
    // Drive host animation only after publication. Stable IDs survive slot reuse.
    let transitions = outputs.iter().flat_map(CrowdBatchOutput::transitions);
    assert_eq!(transitions.count(), report.changed_units);
    Ok(report)
}

fn main() -> Result<(), Box<dyn core::error::Error>> {
    let _fp = DeterministicFpGuard::enter();
    let soldiers: u64 = 50_000;
    let regiments: u64 = 40;

    let config = build_crowd_config()?;
    let mut world = CrowdWorld::new_owned(
        &config,
        CrowdWorldConfig::new(soldiers as usize, regiments as usize, 4),
    )?;

    // Spawn soldiers contiguously by regiment for full-width homogeneous SIMD runs.
    let units: Vec<_> = (0..soldiers)
        .map(|i| {
            let reg = (i * regiments) / soldiers;
            (
                CrowdUnitId(i),
                CrowdGroup::Regiment(AgentId(reg)),
                CrowdArchetypeId(0),
            )
        })
        .collect();
    world.spawn_units(&units)?;

    // Project committed F-frame commander orders for half the regiments (effective at F+1).
    let charge_order = CrowdGroupOrder {
        action: CrowdActionId(1),
        priority: 25,
        utility: UtilityValue::try_new(0.92)?,
    };
    let orders: Vec<_> = (0..regiments)
        .step_by(2)
        .map(|reg| (AgentId(reg), charge_order))
        .collect();
    world.set_group_orders(&orders)?;
    // Reserve odd ticks for the distant regiments.
    for reg in (1..regiments).step_by(2) {
        world.set_group_cadence(
            CrowdGroup::Regiment(AgentId(reg)),
            CrowdGroupCadence {
                period: 2,
                phase: 1,
            },
        )?;
    }

    let inputs = BattlefieldInputs { regiments };
    let mut snap = world.alloc_snapshot();
    world.capture(&mut snap)?;

    // 1. Run with 1 worker thread.
    let rep_1t = run_parallel_tick(&mut world, &inputs, Tick(0), 1)?;
    let digest_1t = world.canonical_digest();

    // 2. Microsecond CoW rollback + replay with 4 worker threads.
    let restore = world.prepare_restore(&snap)?;
    world.publish_restore(restore);
    let rep_4t = run_parallel_tick(&mut world, &inputs, Tick(0), 4)?;
    let digest_4t = world.canonical_digest();
    assert_eq!(digest_1t, digest_4t);
    assert_eq!(rep_1t, rep_4t);
    assert_eq!(rep_4t.evaluated_units, soldiers as usize / 2);

    // 3. Retain a snapshot and inflict 250 scattered casualties -> 0 CrowdPage CoW copies.
    world.capture(&mut snap)?;
    let free_before = world.free_pages();
    let casualties: Vec<CrowdUnitId> = (0..250).map(|k| CrowdUnitId(k * 197)).collect();
    world.despawn_units(&casualties)?;
    let asleep = world.set_group_sleep(CrowdGroup::Regiment(AgentId(1)), true);
    let free_after = world.free_pages();
    assert_eq!(free_before, free_after);

    // Feed live and action counts back to commanders for F+1. Include idle units.
    let mut summaries = vec![CrowdGroupSummary::default(); regiments as usize];
    let mut counts = vec![CrowdActionCount::default(); regiments as usize * 4];
    let groups = world.group_summaries_into(&mut summaries)?;
    let buckets = world.action_counts_into(&mut counts)?;
    let awake: usize = summaries[..groups]
        .iter()
        .map(|g| g.awake_count as usize)
        .sum();
    assert_eq!(awake + asleep, world.live_count());
    assert_eq!(
        counts[..buckets]
            .iter()
            .map(|a| a.count as usize)
            .sum::<usize>(),
        world.live_count()
    );
    println!(
        "Commander feedback for {groups} regiments covers {awake} awake units and {buckets} action buckets."
    );

    println!(
        "crowd: {} soldiers / {} regiments | changed={} | 1T == 4T digest={}",
        soldiers,
        regiments,
        rep_4t.changed_units,
        format_hex_prefix(&digest_4t),
    );
    println!(
        "250 scattered casualties with retained snapshot: CoW page copies = {} (free_pages {} -> {}), live={}",
        free_before - free_after,
        free_before,
        free_after,
        world.live_count(),
    );

    world.recycle(&mut snap)?;
    Ok(())
}
