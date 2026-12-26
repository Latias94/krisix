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
    let buffers = CrowdWorldBuffers {
        alive_bits: &mut [!0],
        sleep_bits: &mut [!0],
        unit_pages: &mut [99],
        page_pool: &mut pages,
        page_refs: &mut [0; 2],
        index_pool: &mut [0; 6],
        index_refs: &mut [0; 2],
        group_orders: &mut orders,
        membership_scratch: &mut [0; 3],
    };
    let mut world = CrowdWorld::from_buffers(&config, cfg, buffers)?;
    let saved = CrowdSnapshotBuffers {
        alive_bits: &mut [0],
        sleep_bits: &mut [0],
        unit_pages: &mut [0],
        group_orders: &mut saved_orders,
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
    world.set_group_order(AgentId(0), order)?;
    world.set_unit_sleep(CrowdUnitId(99), true)?;
    world.capture_with_digest(&mut snap)?;
    let view: &dyn CrowdWorldView = &Full;
    let report = world.tick_all(view, Tick(2), SimdMode::Scalar4, &mut out)?;
    assert_eq!((report.changed_units, report.evaluated_units), (1, 1));
    assert_eq!(
        world.unit_state(id).unwrap().active_action,
        Some(CrowdActionId(0))
    );
    let digest = world.canonical_digest();
    let n = encode_crowd_state_payload(&world, &mut bytes)?;
    assert_eq!(n, crowd_state_payload_len(&world)?);
    world.despawn_unit(id)?;
    world.clear_group_order(AgentId(0));
    let prepared = world.prepare_restore(&snap)?;
    world.publish_restore(prepared);
    assert_eq!(world.unit_state(id).unwrap().active_action, None);
    assert_eq!(world.group_order(AgentId(0)), Some(order));
    assert_eq!(Some(world.canonical_digest()), snap.canonical_digest());
    let prepared = prepare_crowd_wire_restore(&world, &bytes[..n])?;
    publish_crowd_wire_restore(&mut world, prepared);
    assert_eq!(world.canonical_digest(), digest);
    assert!(world.unit_state(CrowdUnitId(99)).unwrap().sleeping);
    assert_eq!(world.unit_state(id).unwrap().commit_until, Tick(5));
    world.prepare_restore(&snap)?;
    world.try_recycle(&mut snap)?;
    assert_eq!(world.free_pages(), 1);
    Ok(())
}
