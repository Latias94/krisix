//! Checked little-endian payloads for the required CROWD_CONFIG and CROWD_STATE sections.
//! The enclosing Core directory carries the section kind and schema version.
use super::*;
use krisix::{
    brain::{Aggregation, IndexRange, ResponseCurve},
    identity::InputKey,
    score::NormalizedScore,
    snapshot::CanonicalHasher,
    tick::TickDelta,
    wire::{WireError, WireReader, WireWriter},
};

/// Schema for both crowd sections in Wire v1.
pub const CROWD_SCHEMA_VERSION: u16 = 1;

// A record is one canonical hash field and one fixed-width wire record. Only
// internal encoders with a statically known record size use this helper.
fn record<const N: usize>(
    write: impl FnOnce(&mut WireWriter<'_>) -> Result<(), WireError>,
) -> [u8; N] {
    let mut bytes = [0; N];
    let mut w = WireWriter::writing(&mut bytes);
    write(&mut w).expect("fixed record width");
    debug_assert_eq!(w.finish(), N);
    bytes
}

fn curve_fields(curve: ResponseCurve) -> (u8, [u32; 3]) {
    use ResponseCurve::*;
    match curve {
        Linear { y0, y1 } => (0, [y0.to_bits(), y1.to_bits(), 0]),
        Step {
            threshold,
            below,
            above,
        } => (1, [threshold.to_bits(), below.to_bits(), above.to_bits()]),
        Smoothstep { y0, y1 } => (2, [y0.to_bits(), y1.to_bits(), 0]),
        Polynomial { exponent, y0, y1 } => (3, [exponent.into(), y0.to_bits(), y1.to_bits()]),
        RationalSigmoid { k, y0, y1 } => (4, [k.to_bits(), y0.to_bits(), y1.to_bits()]),
        BakedLut { offset, len } => (5, [offset, len.into(), 0]),
    }
}

fn config_records(
    spec: CrowdConfigSpec<'_>,
    mut emit: impl FnMut(&[u8]) -> Result<(), WireError>,
) -> Result<(), WireError> {
    for n in [
        spec.archetypes.len(),
        spec.archetype_actions.len(),
        spec.actions.len(),
        spec.considerations.len(),
        spec.lut_table.len(),
    ] {
        emit(
            &u32::try_from(n)
                .map_err(|_| WireError::Overflow)?
                .to_le_bytes(),
        )?;
    }
    for a in spec.archetypes {
        emit(&record::<10>(|w| {
            w.u16(a.id.0)?;
            w.u32(a.actions.start)?;
            w.u32(a.actions.len)
        }))?;
    }
    for id in spec.archetype_actions {
        emit(&id.0.to_le_bytes())?;
    }
    for a in spec.actions {
        emit(&record::<33>(|w| {
            w.u16(a.id.0)?;
            w.u16(a.priority)?;
            w.u8(match a.aggregation {
                Aggregation::Product => 0,
                Aggregation::CompensatedProduct => 1,
                Aggregation::Minimum => 2,
            })?;
            w.u32(a.weight.to_bits())?;
            w.u32(a.hysteresis_multiplier.to_bits())?;
            w.u32(a.hysteresis_additive.to_bits())?;
            w.u32(a.considerations.start)?;
            w.u32(a.considerations.len)?;
            w.u32(a.min_commit_ticks.0)?;
            w.u32(a.cooldown_ticks.0)
        }))?;
    }
    for c in spec.considerations {
        emit(&record::<23>(|w| {
            w.u16(c.input.0)?;
            w.u32(c.domain_min.to_bits())?;
            w.u32(c.domain_max.to_bits())?;
            let (tag, fields) = curve_fields(c.curve);
            w.u8(tag)?;
            for field in fields {
                w.u32(field)?;
            }
            Ok(())
        }))?;
    }
    for v in spec.lut_table {
        emit(&v.to_bits().to_le_bytes())?;
    }
    Ok(())
}
pub(crate) fn config_hash(spec: CrowdConfigSpec<'_>) -> Result<[u8; 32], CrowdError> {
    let mut h = CanonicalHasher::new(b"crowd.config.v1");
    config_records(spec, |field| {
        h.update(field);
        Ok(())
    })?;
    Ok(h.finalize())
}

fn write_config(
    config: &CompiledCrowdConfig<'_>,
    mut w: WireWriter<'_>,
) -> Result<usize, CrowdError> {
    w.hash32(&config.config_hash())?;
    config_records(config.as_spec(), |field| w.bytes(field))?;
    Ok(w.finish())
}

/// Exact encoded configuration byte length.
pub fn crowd_config_payload_len(config: &CompiledCrowdConfig<'_>) -> Result<usize, CrowdError> {
    write_config(config, WireWriter::sizing())
}

/// Write a Wire v1 configuration payload.
pub fn encode_crowd_config_payload(
    config: &CompiledCrowdConfig<'_>,
    dst: &mut [u8],
) -> Result<usize, CrowdError> {
    write_config(config, WireWriter::writing(dst))
}

/// Caller storage for decoding immutable tables. Contents are scratch on failure.
#[derive(Debug)]
pub struct CrowdConfigBuffers<'a> {
    /// Dense archetypes.
    pub archetypes: &'a mut [CrowdArchetypeDef],
    /// Flattened local action lists.
    pub archetype_actions: &'a mut [CrowdActionId],
    /// Dense actions.
    pub actions: &'a mut [CrowdActionDef],
    /// Flattened axes.
    pub considerations: &'a mut [CrowdConsideration],
    /// Baked samples.
    pub lut_table: &'a mut [NormalizedScore],
}

fn score(r: &mut WireReader<'_>) -> Result<NormalizedScore, CrowdError> {
    NormalizedScore::try_new(r.canon_nonneg_f32()?).map_err(|_| InvalidConfig)
}

fn utility(r: &mut WireReader<'_>) -> Result<UtilityValue, CrowdError> {
    UtilityValue::try_new(r.canon_nonneg_f32()?).map_err(|_| InvalidConfig)
}

fn decode_curve(r: &mut WireReader<'_>) -> Result<ResponseCurve, CrowdError> {
    use ResponseCurve::*;
    let start = r.pos();
    let curve = match r.u8()? {
        0 => Linear {
            y0: score(r)?,
            y1: score(r)?,
        },
        1 => Step {
            threshold: score(r)?,
            below: score(r)?,
            above: score(r)?,
        },
        2 => Smoothstep {
            y0: score(r)?,
            y1: score(r)?,
        },
        3 => Polynomial {
            exponent: u8::try_from(r.u32()?).map_err(|_| InvalidConfig)?,
            y0: score(r)?,
            y1: score(r)?,
        },
        4 => RationalSigmoid {
            k: r.canon_nonneg_f32()?,
            y0: score(r)?,
            y1: score(r)?,
        },
        5 => BakedLut {
            offset: r.u32()?,
            len: u16::try_from(r.u32()?).map_err(|_| InvalidConfig)?,
        },
        _ => return Err(InvalidConfig),
    };
    if r.pos() - start == 9 && r.u32()? != 0 {
        return Err(InvalidConfig);
    }
    Ok(curve)
}

fn config_counts(r: &mut WireReader<'_>) -> Result<[usize; 5], CrowdError> {
    let mut sizes = [0; 5];
    let mut total = 0usize;
    for (n, width) in sizes.iter_mut().zip([10, 2, 33, 23, 4]) {
        *n = r.count()?;
        total = total
            .checked_add(n.checked_mul(width).ok_or(WireError::Overflow)?)
            .ok_or(WireError::Overflow)?;
    }
    if total != r.remaining() {
        return Err(WireError::OutOfBounds.into());
    }
    if [sizes[0], sizes[2]].iter().any(|&n| n == 0 || n > 65536) {
        return Err(InvalidConfig);
    }
    Ok(sizes)
}

fn read_table<T>(
    r: &mut WireReader<'_>,
    dst: &mut [T],
    mut read: impl FnMut(&mut WireReader<'_>) -> Result<T, CrowdError>,
) -> Result<(), CrowdError> {
    for item in dst {
        *item = read(r)?;
    }
    Ok(())
}

fn read_archetype(r: &mut WireReader<'_>) -> Result<CrowdArchetypeDef, CrowdError> {
    Ok(CrowdArchetypeDef {
        id: CrowdArchetypeId(r.u16()?),
        actions: IndexRange::new(r.u32()?, r.u32()?),
    })
}

fn read_action_id(r: &mut WireReader<'_>) -> Result<CrowdActionId, CrowdError> {
    Ok(CrowdActionId(r.u16()?))
}

fn read_action(r: &mut WireReader<'_>) -> Result<CrowdActionDef, CrowdError> {
    Ok(CrowdActionDef {
        id: read_action_id(r)?,
        priority: r.u16()?,
        aggregation: match r.u8()? {
            0 => Aggregation::Product,
            1 => Aggregation::CompensatedProduct,
            2 => Aggregation::Minimum,
            _ => return Err(InvalidConfig),
        },
        weight: utility(r)?,
        hysteresis_multiplier: utility(r)?,
        hysteresis_additive: utility(r)?,
        considerations: IndexRange::new(r.u32()?, r.u32()?),
        min_commit_ticks: TickDelta(r.u32()?),
        cooldown_ticks: TickDelta(r.u32()?),
    })
}

fn read_axis(r: &mut WireReader<'_>) -> Result<CrowdConsideration, CrowdError> {
    Ok(CrowdConsideration {
        input: InputKey(r.u16()?),
        domain_min: score(r)?,
        domain_max: score(r)?,
        curve: decode_curve(r)?,
    })
}

/// Decode, bind and verify a configuration in caller storage.
pub fn decode_crowd_config_payload<'a>(
    payload: &[u8],
    buffers: CrowdConfigBuffers<'a>,
) -> Result<CompiledCrowdConfig<'a>, CrowdError> {
    let mut r = WireReader::new(payload);
    let expected = r.hash32()?;
    let n = config_counts(&mut r)?;
    let archetypes = buffers.archetypes.get_mut(..n[0]).ok_or(CapacityExceeded)?;
    let archetype_actions = buffers
        .archetype_actions
        .get_mut(..n[1])
        .ok_or(CapacityExceeded)?;
    let actions = buffers.actions.get_mut(..n[2]).ok_or(CapacityExceeded)?;
    let considerations = buffers
        .considerations
        .get_mut(..n[3])
        .ok_or(CapacityExceeded)?;
    let lut_table = buffers.lut_table.get_mut(..n[4]).ok_or(CapacityExceeded)?;
    read_table(&mut r, archetypes, read_archetype)?;
    read_table(&mut r, archetype_actions, read_action_id)?;
    read_table(&mut r, actions, read_action)?;
    read_table(&mut r, considerations, read_axis)?;
    read_table(&mut r, lut_table, score)?;
    r.finish()?;
    let config = CompiledCrowdConfig::bind(CrowdConfigSpec {
        archetypes,
        archetype_actions,
        actions,
        considerations,
        lut_table,
    })?;
    if config.config_hash() != expected {
        return Err(InvalidConfig);
    }
    Ok(config)
}

/// Validate the exact payload size before reserving any owned tables.
#[cfg(feature = "alloc")]
pub fn decode_crowd_config_owned(
    payload: &[u8],
) -> Result<CompiledCrowdConfig<'static>, CrowdError> {
    fn table<T>(
        r: &mut WireReader<'_>,
        n: usize,
        read: fn(&mut WireReader<'_>) -> Result<T, CrowdError>,
    ) -> Result<alloc::vec::Vec<T>, CrowdError> {
        let mut v = alloc::vec::Vec::new();
        v.try_reserve_exact(n).map_err(|_| CapacityExceeded)?;
        for _ in 0..n {
            v.push(read(r)?);
        }
        Ok(v)
    }
    let mut r = WireReader::new(payload);
    let expected = r.hash32()?;
    let n = config_counts(&mut r)?;
    let config = CompiledCrowdConfig::bind_owned(OwnedCrowdConfigSpec {
        archetypes: table(&mut r, n[0], read_archetype)?,
        archetype_actions: table(&mut r, n[1], read_action_id)?,
        actions: table(&mut r, n[2], read_action)?,
        considerations: table(&mut r, n[3], read_axis)?,
        lut_table: table(&mut r, n[4], score)?,
    })?;
    r.finish()?;
    if config.config_hash() != expected {
        return Err(InvalidConfig);
    }
    Ok(config)
}

const ORDER_BYTES: usize = 16;
const CADENCE_BYTES: usize = 17;
const UNIT_BYTES: usize = 39;
pub(super) fn state_hasher(
    config: [u8; 32],
    tick: Tick,
    live: usize,
    orders: usize,
    cadences: usize,
) -> CanonicalHasher {
    let mut h = CanonicalHasher::new(b"crowd.state.v1");
    h.update(&config);
    h.update(&tick.0.to_le_bytes());
    h.update(&(live as u32).to_le_bytes());
    h.update(&(orders as u32).to_le_bytes());
    h.update(&(cadences as u32).to_le_bytes());
    h
}
pub(super) fn order_record((id, o): (AgentId, CrowdGroupOrder)) -> [u8; ORDER_BYTES] {
    record(|w| {
        w.u64(id.0)?;
        w.u16(o.action.0)?;
        w.u16(o.priority)?;
        w.u32(o.utility.to_bits())
    })
}
fn write_group(w: &mut WireWriter<'_>, group: CrowdGroup) -> Result<(), WireError> {
    match group {
        CrowdGroup::Independent => {
            w.bool(false)?;
            w.u64(0)
        }
        CrowdGroup::Regiment(id) => {
            w.bool(true)?;
            w.u64(id.0)
        }
    }
}

pub(super) fn cadence_record(
    (group, cadence): (CrowdGroup, CrowdGroupCadence),
) -> [u8; CADENCE_BYTES] {
    record(|w| {
        write_group(w, group)?;
        w.u32(cadence.period)?;
        w.u32(cadence.phase)
    })
}

pub(super) fn unit_record(u: CrowdUnitState) -> [u8; UNIT_BYTES] {
    record(|w| {
        w.u64(u.id.0)?;
        write_group(w, u.group)?;
        w.u16(u.archetype.0)?;
        w.bool(u.sleeping)?;
        w.bool(u.active_action.is_some())?;
        w.u16(u.active_action.unwrap_or_default().0)?;
        w.u64(u.commit_until.0)?;
        w.u64(u.cooldown_until.0)
    })
}

fn read_order(r: &mut WireReader<'_>) -> Result<(AgentId, CrowdGroupOrder), CrowdError> {
    Ok((
        AgentId(r.u64()?),
        CrowdGroupOrder {
            action: read_action_id(r)?,
            priority: r.u16()?,
            utility: utility(r)?,
        },
    ))
}

fn read_group(r: &mut WireReader<'_>) -> Result<CrowdGroup, CrowdError> {
    match (r.bool()?, r.u64()?) {
        (true, n) => Ok(CrowdGroup::Regiment(AgentId(n))),
        (false, 0) => Ok(CrowdGroup::Independent),
        _ => Err(RestoreFailed),
    }
}

fn read_cadence(r: &mut WireReader<'_>) -> Result<(CrowdGroup, CrowdGroupCadence), CrowdError> {
    Ok((
        read_group(r)?,
        CrowdGroupCadence {
            period: r.u32()?,
            phase: r.u32()?,
        },
    ))
}

fn read_unit(r: &mut WireReader<'_>) -> Result<CrowdUnitState, CrowdError> {
    let id = CrowdUnitId(r.u64()?);
    let group = read_group(r)?;
    let archetype = CrowdArchetypeId(r.u16()?);
    let sleeping = r.bool()?;
    let active_action = match (r.bool()?, r.u16()?) {
        (true, n) => Some(CrowdActionId(n)),
        (false, 0) => None,
        _ => return Err(RestoreFailed),
    };
    Ok(CrowdUnitState {
        id,
        group,
        archetype,
        sleeping,
        active_action,
        commit_until: Tick(r.u64()?),
        cooldown_until: Tick(r.u64()?),
    })
}

/// Exact encoded length of the live state, independent of reserved capacity.
pub fn crowd_checkpoint_len(world: &CrowdWorld<'_>) -> Result<usize, CrowdError> {
    let units = world
        .live_count
        .checked_mul(UNIT_BYTES)
        .ok_or(WireError::Overflow)?;
    let cadences = world
        .cadence_count
        .checked_mul(CADENCE_BYTES)
        .ok_or(WireError::Overflow)?;
    world
        .order_count
        .checked_mul(ORDER_BYTES)
        .and_then(|n| n.checked_add(84))
        .and_then(|n| n.checked_add(cadences))
        .and_then(|n| n.checked_add(units))
        .ok_or(WireError::Overflow.into())
}

/// Encode projected orders, group schedules and live units in strict identity order.
pub fn encode_crowd_checkpoint(
    world: &CrowdWorld<'_>,
    dst: &mut [u8],
) -> Result<usize, CrowdError> {
    let mut w = WireWriter::writing(dst);
    w.hash32(&world.config.config_hash())?;
    w.hash32(&world.canonical_digest())?;
    w.u64(world.min_next_tick.0)?;
    w.count(world.live_count)?;
    w.count(world.order_count)?;
    w.count(world.cadence_count)?;
    for &order in &world.group_orders[..world.order_count] {
        w.bytes(&order_record(order))?;
    }
    for &entry in world.group_cadences() {
        w.bytes(&cadence_record(entry))?;
    }
    for u in world.units_by_id() {
        w.bytes(&unit_record(u))?;
    }
    Ok(w.finish())
}

/// Immutable validated state stream bound to the receiving world and pool epoch.
#[derive(Debug)]
pub struct PreparedCrowdWireRestore<'a> {
    records: &'a [u8],
    pool_id: u64,
    epoch: u64,
    tick: Tick,
    live: usize,
    orders: usize,
    cadences: usize,
    digest: [u8; 32],
}

/// Validate a complete checkpoint and preflight dense repacking without mutation or allocation.
pub fn prepare_crowd_wire_restore<'a>(
    world: &CrowdWorld<'_>,
    payload: &'a [u8],
) -> Result<PreparedCrowdWireRestore<'a>, CrowdError> {
    let mut r = WireReader::new(payload);
    let config = r.hash32()?;
    let digest = r.hash32()?;
    let tick = Tick(r.u64()?);
    let live = r.count()?;
    let orders = r.count()?;
    let cadences = r.count()?;
    if config != world.config.config_hash() {
        return Err(RestoreFailed);
    }
    if live > world.cfg.max_units
        || orders > world.cfg.max_group_orders
        || cadences > world.group_cadences.len()
    {
        return Err(CapacityExceeded);
    }
    let records = &payload[r.pos()..];
    let mut h = state_hasher(config, tick, live, orders, cadences);
    let mut prev = None;
    for _ in 0..orders {
        let start = r.pos();
        let (id, o) = read_order(&mut r)?;
        if prev.is_some_and(|p| p >= id) || !world.valid_order(o) {
            return Err(RestoreFailed);
        }
        prev = Some(id);
        h.update(&payload[start..r.pos()]);
    }
    let mut prev = None;
    for _ in 0..cadences {
        let start = r.pos();
        let (group, cadence) = read_cadence(&mut r)?;
        if prev.is_some_and(|p| p >= group) || !cadence.canonical() {
            return Err(RestoreFailed);
        }
        prev = Some(group);
        h.update(&payload[start..r.pos()]);
    }
    let mut last = None;
    for _ in 0..live {
        let start = r.pos();
        let u = read_unit(&mut r)?;
        if last.is_some_and(|p| p >= u.id) || !world.valid_unit(u) {
            return Err(RestoreFailed);
        }
        last = Some(u.id);
        h.update(&payload[start..r.pos()]);
    }
    r.finish()?;
    if h.finalize() != digest {
        return Err(RestoreFailed);
    }
    if live != 0 {
        world.index_available()?;
    }
    let needed = (0..live.div_ceil(PAGE))
        .filter(|&p| world.shared(p))
        .count();
    if needed > world.free_pages() {
        return Err(CapacityExceeded);
    }
    Ok(PreparedCrowdWireRestore {
        records,
        pool_id: world.instance_id,
        epoch: world.pool_epoch,
        tick,
        live,
        orders,
        cadences,
        digest,
    })
}

/// Install a validated checkpoint in ascending ID order. Retained local versions stay valid.
pub fn publish_crowd_wire_restore(
    world: &mut CrowdWorld<'_>,
    prepared: PreparedCrowdWireRestore<'_>,
) {
    assert_eq!(world.instance_id, prepared.pool_id);
    assert_eq!(world.pool_epoch, prepared.epoch);
    let mut r = WireReader::new(prepared.records);
    for order in &mut world.group_orders[..prepared.orders] {
        *order = read_order(&mut r).expect("validated order");
    }
    for entry in &mut world.group_cadences[..prepared.cadences] {
        *entry = read_cadence(&mut r).expect("validated cadence");
    }
    world.alive_bits.fill(0);
    world.sleep_bits.fill(0);
    if prepared.live != 0 {
        let base = world.writable_index(false);
        for s in 0..prepared.live {
            let u = read_unit(&mut r).expect("validated unit");
            world.writable_page(s / PAGE).set(s % PAGE, u);
            world.index_pool[base + s] = s as u32;
            set_bit(&mut world.alive_bits, s, true);
            set_bit(&mut world.sleep_bits, s, u.sleeping);
        }
    }
    world.live_count = prepared.live;
    world.order_count = prepared.orders;
    world.cadence_count = prepared.cadences;
    world.min_next_tick = prepared.tick;
    world.invalidate();
    world.digest = Some(prepared.digest);
}

/// Single-runtime `CROWD_STATE` wire restore convenience (`prepare_crowd_wire_restore` then
/// `publish_crowd_wire_restore`).
pub fn restore_crowd_wire(world: &mut CrowdWorld<'_>, payload: &[u8]) -> Result<(), CrowdError> {
    let prepared = prepare_crowd_wire_restore(world, payload)?;
    publish_crowd_wire_restore(world, prepared);
    Ok(())
}

/// Encode a `CROWD_CONFIG` payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_crowd_config_owned(
    config: &CompiledCrowdConfig<'_>,
) -> Result<alloc::vec::Vec<u8>, CrowdError> {
    let len = crowd_config_payload_len(config)?;
    let mut buf = alloc::vec![0u8; len];
    let written = encode_crowd_config_payload(config, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

/// Encode a `CROWD_STATE` checkpoint payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_crowd_checkpoint_owned(
    world: &CrowdWorld<'_>,
) -> Result<alloc::vec::Vec<u8>, CrowdError> {
    let len = crowd_checkpoint_len(world)?;
    let mut buf = alloc::vec![0u8; len];
    let written = encode_crowd_checkpoint(world, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}
