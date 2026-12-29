//! 50,000-soldier `CrowdWorld` WASM SIMD128 browser benchmark with F+1 regiment orders,
//! per-group cadence, and zero-page-copy casualty verification.

use krisix::{brain::IndexRange, prelude::*};
use krisix_crowd::prelude::*;

/// Total soldiers spawned in the browser mass-crowd benchmark (`50,000` across `40` regiments).
pub const CROWD_BENCH_SOLDIERS: u64 = 50_000;
/// Regiment count (`1,250` soldiers per regiment).
pub const CROWD_BENCH_REGIMENTS: u64 = 40;
/// Scattered casualties applied while holding a retained CoW snapshot (proves 0 page copies).
pub const CROWD_BENCH_CASUALTIES: usize = 250;

/// Locked 64-bit digest prefix for 2 ticks of the 50,000-soldier scenario (post-casualties).
/// Verified identical across Scalar4, Neon, Wasm128, and x86_64.
pub const EXPECTED_CROWD_50K_DIGEST: u64 = 0x472f52e5_ac13c792;

/// Summary returned from [`run_crowd_50k_scenario`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrowdBenchResult {
    pub soldiers: u32,
    pub evaluated_units: u32,
    pub changed_units: u32,
    pub casualties: u32,
    pub zero_copy_casualties: bool,
    pub digest: [u8; 32],
    pub digest_prefix: u64,
}

struct BrowserBattlefield {
    regiments: u64,
}

impl CrowdWorldView for BrowserBattlefield {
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

fn build_config() -> CompiledCrowdConfig<'static> {
    static ARCHETYPES: [CrowdArchetypeDef; 1] = [CrowdArchetypeDef {
        id: CrowdArchetypeId(0),
        actions: IndexRange::new(0, 3),
    }];
    static ARCHETYPE_ACTIONS: [CrowdActionId; 3] =
        [CrowdActionId(0), CrowdActionId(1), CrowdActionId(2)];
    static ACTIONS: [CrowdActionDef; 3] = [
        CrowdActionDef {
            id: CrowdActionId(0),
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
            id: CrowdActionId(1),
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
            id: CrowdActionId(2),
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
    .expect("valid static crowd config")
}

/// Run `ticks` of the 50,000-soldier `CrowdWorld` scenario, then verify zero-page-copy
/// scattered casualties while holding a live CoW snapshot.
pub fn run_crowd_50k_scenario(ticks: u64, simd: SimdMode) -> CrowdBenchResult {
    let _fp = DeterministicFpGuard::enter();
    let ticks = ticks.clamp(1, 8);
    let config = build_config();
    let mut world = CrowdWorld::new_owned(
        &config,
        CrowdWorldConfig::new(
            CROWD_BENCH_SOLDIERS as usize,
            CROWD_BENCH_REGIMENTS as usize,
            2,
        ),
    )
    .expect("valid crowd world config");

    let units: Vec<_> = (0..CROWD_BENCH_SOLDIERS)
        .map(|i| {
            let reg = (i * CROWD_BENCH_REGIMENTS) / CROWD_BENCH_SOLDIERS;
            (
                CrowdUnitId(i),
                CrowdGroup::Regiment(AgentId(reg)),
                CrowdArchetypeId(0),
            )
        })
        .collect();
    world.spawn_units(&units).expect("spawn 50k units");

    let charge = CrowdGroupOrder {
        action: CrowdActionId(1),
        priority: 25,
        utility: UtilityValue::try_new(0.92).expect("valid utility"),
    };
    let orders: Vec<_> = (0..CROWD_BENCH_REGIMENTS)
        .step_by(2)
        .map(|r| (AgentId(r), charge))
        .collect();
    world.set_group_orders(&orders).expect("set orders");
    for reg in (1..CROWD_BENCH_REGIMENTS).step_by(2) {
        world
            .set_group_cadence(
                CrowdGroup::Regiment(AgentId(reg)),
                CrowdGroupCadence {
                    period: 2,
                    phase: 1,
                },
            )
            .expect("set cadence");
    }

    let inputs = BrowserBattlefield {
        regiments: CROWD_BENCH_REGIMENTS,
    };
    let mut out = world.alloc_batch_output(world.page_count());
    let mut total_eval = 0usize;
    let mut total_changed = 0usize;
    for t in 0..ticks {
        let rep = world
            .tick_all(&inputs, Tick(t), simd, &mut out)
            .expect("crowd tick");
        total_eval += rep.evaluated_units;
        total_changed += rep.changed_units;
    }

    // Retain a live snapshot and inflict 250 scattered casualties -> 0 CrowdPage CoW copies.
    let mut snap = world.alloc_snapshot();
    world.capture(&mut snap).expect("capture crowd snap");
    let free_before = world.free_pages();
    let casualties: Vec<CrowdUnitId> = (0..CROWD_BENCH_CASUALTIES)
        .map(|k| CrowdUnitId((k as u64) * 197))
        .collect();
    world
        .despawn_units(&casualties)
        .expect("despawn casualties");
    let free_after = world.free_pages();
    world.recycle(&mut snap).expect("recycle crowd snap");

    let digest = world.canonical_digest();
    let digest_prefix = u64::from_le_bytes(digest[..8].try_into().expect("8-byte prefix"));
    CrowdBenchResult {
        soldiers: CROWD_BENCH_SOLDIERS as u32,
        evaluated_units: total_eval as u32,
        changed_units: total_changed as u32,
        casualties: CROWD_BENCH_CASUALTIES as u32,
        zero_copy_casualties: free_before == free_after,
        digest,
        digest_prefix,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crowd_50k_matches_scalar_and_auto_with_zero_copy_casualties() {
        let s = run_crowd_50k_scenario(2, SimdMode::Scalar4);
        let a = run_crowd_50k_scenario(2, SimdMode::Auto);
        assert_eq!(s.digest, a.digest);
        assert!(a.zero_copy_casualties);
        assert_eq!(a.evaluated_units, 75_000);
        assert_eq!(a.digest_prefix, EXPECTED_CROWD_50K_DIGEST);
    }
}
