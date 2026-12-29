//! Complete borrowed workflow, built even when neither optional feature exists.
use crate::*;
use krisix::{brain::IndexRange, prelude::*};
pub(crate) const ARCH: CrowdArchetypeDef = CrowdArchetypeDef {
    id: CrowdArchetypeId(0),
    actions: IndexRange::new(0, 1),
};
pub(crate) const ACTION: CrowdActionDef = CrowdActionDef {
    id: CrowdActionId(0),
    priority: 1,
    aggregation: Aggregation::Product,
    weight: UtilityValue::ONE,
    hysteresis_multiplier: UtilityValue::ONE,
    hysteresis_additive: UtilityValue::ZERO,
    considerations: IndexRange::new(0, 1),
    min_commit_ticks: TickDelta(3),
    cooldown_ticks: TickDelta(2),
};
pub(crate) const AXIS: CrowdConsideration = CrowdConsideration {
    input: InputKey(0),
    domain_min: NormalizedScore::ZERO,
    domain_max: NormalizedScore::ONE,
    curve: ResponseCurve::identity(),
};
pub(crate) struct Full;
impl CrowdWorldView for Full {
    fn read_unit_input(
        &self,
        _: CrowdUnitId,
        _: CrowdGroup,
        _: InputKey,
    ) -> Result<NormalizedScore, CrowdError> {
        Ok(NormalizedScore::ONE)
    }
}

#[test]
fn borrowed_tick_snapshot_and_both_wire_sections() -> Result<(), CrowdError> {
    let _fp = DeterministicFpGuard::enter();
    let tables = CompiledCrowdConfig::bind(CrowdConfigSpec {
        archetypes: &[ARCH],
        archetype_actions: &[CrowdActionId(0)],
        actions: &[ACTION],
        considerations: &[AXIS],
        lut_table: &[],
    })?;
    let mut bytes = [0u8; 256];
    let size = encode_crowd_config_payload(&tables, &mut bytes)?;
    assert_eq!(size, crowd_config_payload_len(&tables)?);
    let mut archetypes = [ARCH];
    let mut ids = [CrowdActionId(42)];
    let mut actions = [ACTION];
    let mut axes = [AXIS];
    let config = decode_crowd_config_payload(
        &bytes[..size],
        CrowdConfigBuffers {
            archetypes: &mut archetypes,
            archetype_actions: &mut ids,
            actions: &mut actions,
            considerations: &mut axes,
            lut_table: &mut [],
        },
    )?;
    assert_eq!(config.config_hash(), tables.config_hash());
    let cfg = CrowdWorldConfig {
        max_units: 3,
        max_group_orders: 1,
        page_pool_slots: 2,
        index_pool_slots: 2,
    };
    let mut pages = core::array::from_fn::<_, 2, _>(|_| CrowdPage::default());
    let mut orders = [Default::default()];
    let mut saved_orders = [Default::default()];
    let mut cadences = [Default::default()];
    let mut saved_cadences = [Default::default()];
    let buffers = CrowdWorldBuffers {
        alive_bits: &mut [!0],
        sleep_bits: &mut [!0],
        unit_pages: &mut [99],
        page_pool: &mut pages,
        page_refs: &mut [0; 2],
        index_pool: &mut [0; 6],
        index_refs: &mut [0; 2],
        group_orders: &mut orders,
        group_cadences: &mut cadences,
        membership_scratch: &mut [0; 3],
    };
    let mut world = CrowdWorld::from_buffers(&config, cfg, buffers)?;
    let saved = CrowdSnapshotBuffers {
        alive_bits: &mut [0],
        sleep_bits: &mut [0],
        unit_pages: &mut [0],
        group_orders: &mut saved_orders,
        group_cadences: &mut saved_cadences,
    };
    let mut snap = CrowdSnapshot::from_buffers(cfg, saved)?;
    let mut decisions = [CrowdDecision::default(); 3];
    let mut out = CrowdBatchOutput::from_buffers(&mut decisions);
    let id = CrowdUnitId(0);
    let group = CrowdGroup::Regiment(AgentId(0));
    let order = CrowdGroupOrder {
        action: CrowdActionId(0),
        priority: 9,
        utility: UtilityValue::ONE,
    };
    world.spawn_units(&[
        (CrowdUnitId(99), CrowdGroup::Independent, ARCH.id),
        (id, group, ARCH.id),
    ])?;
    assert_eq!(CROWD_SCHEMA_VERSION, 1);
    let cadence = CrowdGroupCadence {
        period: 3,
        phase: 1,
    };
    world.set_group_cadence(group, cadence)?;
    world.set_group_orders(&[(AgentId(0), order)])?;
    world.set_units_sleep(&[CrowdUnitId(99)], true)?;
    assert!(!snap.is_valid());
    world.capture_with_digest(&mut snap)?;
    let view: &dyn CrowdWorldView = &Full;
    let skipped = world.tick_all(view, Tick(0), SimdMode::Scalar4, &mut out)?;
    assert_eq!(skipped.evaluated_units, 0);
    assert_eq!(out.transitions().count(), 0);
    let report = world.tick_all(view, Tick(1), SimdMode::Scalar4, &mut out)?;
    assert_eq!((report.changed_units, report.evaluated_units), (1, 1));
    let d = out.transitions().next().unwrap();
    assert_eq!(
        (d.unit, d.group, d.previous, d.current),
        (id, group, None, Some(order.action))
    );
    let mut counts = [CrowdActionCount::default(); 2];
    let mut summaries = [CrowdGroupSummary::default(); 2];
    assert_eq!(world.action_counts_into(&mut counts)?, 2);
    assert_eq!(counts[1].action, Some(order.action));
    assert_eq!(world.group_summaries_into(&mut summaries)?, 2);
    assert_eq!(summaries[0].awake_count, 0);
    assert_eq!(
        world.unit_state(id).unwrap().active_action,
        Some(CrowdActionId(0))
    );
    let digest = world.canonical_digest();
    let n = encode_crowd_state_payload(&world, &mut bytes)?;
    assert_eq!(n, crowd_state_payload_len(&world)?);
    world.despawn_unit(id)?;
    world.clear_all_group_orders();
    world.clear_group_cadence(group);
    let prepared = world.prepare_restore(&snap)?;
    assert_eq!(prepared.canonical_digest(), snap.canonical_digest());
    world.publish_restore(prepared);
    assert_eq!(world.group_cadences(), &[(group, cadence)]);
    assert_eq!(world.unit_state(id).unwrap().active_action, None);
    assert_eq!(world.group_order(AgentId(0)), Some(order));
    assert_eq!(Some(world.canonical_digest()), snap.canonical_digest());
    world.clear_group_cadence(group);
    let prepared = prepare_crowd_wire_restore(&world, &bytes[..n])?;
    publish_crowd_wire_restore(&mut world, prepared);
    assert_eq!(world.group_cadences(), &[(group, cadence)]);
    assert_eq!(world.canonical_digest(), digest);
    assert!(world.unit_state(CrowdUnitId(99)).unwrap().sleeping);
    assert_eq!(world.unit_state(id).unwrap().commit_until, Tick(4));
    world.prepare_restore(&snap)?;
    world.recycle(&mut snap)?;
    world.recycle(&mut snap)?;
    assert!(!snap.is_valid());
    assert_eq!(world.free_pages(), 1);
    Ok(())
}
