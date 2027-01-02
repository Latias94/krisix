# `krisix-crowd`

**Deterministic `#![no_std]`, `#![forbid(unsafe_code)]` high-scale mass-crowd AI extension (10k–50k units) for [`krisix`](https://crates.io/crates/krisix).**

`krisix-crowd` depends only on `krisix` and `verim`, with empty default features (`default = []`). It evaluates contiguous `(archetype, group)` runs with full-width cross-unit SIMD, projects committed commander decisions as F+1 regiment orders, and separates top-level `alive_bits`/`sleep_bits` from 256-unit CoW pages so mass casualties trigger **zero** unit-page copies.

[API Reference](https://docs.rs/krisix-crowd) · [Workspace README](https://github.com/Latias94/krisix) · [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md)

## Quickstart

This example uses `alloc` to reserve storage before the first tick. For a fully borrowed simulation, use `CrowdWorld::from_buffers`, `CrowdSnapshot::from_buffers`, and `CrowdBatchOutput::from_buffers`.

```rust
# #[cfg(feature = "alloc")]
# fn main() -> Result<(), krisix_crowd::CrowdError> {
use krisix::{brain::IndexRange, prelude::*};
use krisix_crowd::*;

struct Inputs;
impl CrowdWorldView for Inputs {
    fn read_unit_input(&self, _: CrowdUnitId, _: CrowdGroup, _: InputKey)
        -> Result<NormalizedScore, CrowdError>
    {
        Ok(NormalizedScore::ONE)
    }
}

let _fp = DeterministicFpGuard::enter();
let spec = CrowdConfigSpec {
    archetypes: &[CrowdArchetypeDef {
        id: CrowdArchetypeId(0), actions: IndexRange::new(0, 1),
    }],
    archetype_actions: &[CrowdActionId(0)],
    actions: &[CrowdActionDef {
        id: CrowdActionId(0), priority: 1, aggregation: Aggregation::Product,
        weight: UtilityValue::ONE, hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO, considerations: IndexRange::new(0, 1),
        min_commit_ticks: TickDelta(3), cooldown_ticks: TickDelta(2),
    }],
    considerations: &[CrowdConsideration {
        input: InputKey(0), domain_min: NormalizedScore::ZERO,
        domain_max: NormalizedScore::ONE, curve: ResponseCurve::identity(),
    }],
    lut_table: &[],
};
let config = CompiledCrowdConfig::bind(spec)?;
let mut world = CrowdWorld::new_owned(&config, CrowdWorldConfig::new(256, 1, 8))?;
let mut out = world.alloc_batch_output(world.page_count());
let mut saved = world.alloc_snapshot();
let unit = CrowdUnitId(0);
let group = CrowdGroup::Regiment(AgentId(0));
world.spawn_unit(unit, group, CrowdArchetypeId(0))?;
world.set_group_cadence(group, CrowdGroupCadence { period: 2, phase: 1 })?;
world.capture_with_digest(&mut saved)?;
let skipped = world.tick_all(&Inputs, Tick(0), SimdMode::Auto, &mut out)?;
assert_eq!(skipped.evaluated_units, 0);
world.tick_all(&Inputs, Tick(1), SimdMode::Auto, &mut out)?;
let change = out.transitions().next().unwrap();
assert_eq!((change.unit, change.group), (unit, group));
assert_eq!((change.previous, change.current), (None, Some(CrowdActionId(0))));
let mut counts = [CrowdActionCount::default()];
assert_eq!(world.action_counts_into(&mut counts)?, 1);
assert_eq!(counts[0].count, 1);
let restore = world.prepare_restore(&saved)?;
assert_eq!(restore.canonical_digest(), saved.canonical_digest());
world.publish_restore(restore);
assert_eq!(world.unit_state(unit).unwrap().active_action, None);
world.recycle(&mut saved)?;
# Ok(())
# }
# #[cfg(not(feature = "alloc"))]
# fn main() {}
```

## Host and worker contract

1. Project committed commander decisions from frame F with `set_group_order`
   before `plan_tick` for F+1. An order persists until replaced or cleared.
   `Independent` has no order. Regiment zero and action zero are valid.
2. Freeze the input view for the plan. Scope a `DeterministicFpGuard` on each
   participating thread. Give each of 1 through 16 workers its own
   `plan.worker_range(i, count)` and output. Reserving `range.len() * 256`
   decisions per worker covers complete churn. Only changes are emitted.
3. Call `run_batch` once per range. The batch input callback receives awake
   units from a single archetype and group, in fixed logical blocks of up to
   eight lanes (split across 4-lane or 8-lane SIMD sub-vectors internally so
   multi-error reporting is ISA-invariant). Fill every output lane with a
   normalized score. Both scalar and SIMD paths reuse Core's validated IAUS
   primitives. Each block caches the first 16 distinct `InputKey`s on the
   stack across actions. Additional keys use direct reads. The cache stores raw
   samples so each axis still applies its own curve in authored order.
4. Call `prepare_commit` with complete disjoint coverage in any order. Prepare
   every participating runtime before publishing any of them. Supply the same
   completed outputs to `publish_commit`. Publishing with a stale token or a
   replaced output panics before modifying the world.
5. After publication, iterate `output.transitions()` on each worker output in
   time proportional to changed units. Use `unit` and `group` to route changes
   from `previous` to `current`. Both actions use `None` for idle. Output order
   follows the worker's physical traversal and can change after wire restore.
   Sort by `unit` to compare transitions across worlds. Equality ignores physical slots.

Local actions compete by final utility, priority, incumbency and lowest action
ID. A zero score vetoes a local candidate even with additive hysteresis. An
order can name any configured action and supplies final utility and priority
directly. It receives no additional weight or hysteresis. Both sources obey
the same eligibility rules. While committed, a challenger needs strictly
higher priority than the incumbent's action definition. During cooldown only
the incumbent can compete. If nothing qualifies the unit becomes idle.

Entry sets the commitment deadline. Exiting an action, including a switch or
transition to idle, sets the global cooldown to the current tick plus the old
action's delay. Renewal keeps both deadlines. Sleeping skips evaluation and
retains absolute deadlines.

## Per-tick group weights

Build a `CrowdGroupWeightOverlay` from rows in strictly increasing `CrowdGroup`
order. Each row supplies one scale per compiled action ID. Pass the overlay to
`plan_tick_with_overlay` and every `run_batch_with_overlay` for that tick.
Workers reject mismatched configuration or content hashes. Missing groups
keep their local weights, and a zero scale skips the action before sampling
inputs. Group orders retain their supplied utility. To replay a tick, supply
the same overlay again. Checkpoints omit these host inputs.

## Group schedules and commander feedback

`set_group_cadence` schedules every homogeneous run in a group, including
`Independent`. A run is due when
`(tick.0 % u64::from(cadence.period)) == u64::from(cadence.phase)`.
This matches Core's `phase_matches` for `period > 0` and `phase < period`.
For example, period 3 and phase 1 select ticks 1, 4, 7 and so on. Skipped
runs retain their actions and deadlines and perform no input reads. The default
`(1, 0)` removes an override, as does `clear_group_cadence`.

`set_units_sleep` validates the entire ID list before touching the bitmap.
`set_group_sleep` returns the number of changed bits. Neither copies unit pages.
`set_units_group` preflights IDs and shared page demand together. Changing an
archetype with `set_unit_archetype` keeps the cooldown and clears the action
and commitment only when the new local action list excludes the incumbent.
`set_group_orders` merges an unordered batch atomically, rejecting duplicate
commander IDs. Use `clear_all_group_orders` to remove all projected orders.

For next-frame feedback, pass reusable slices to `action_counts_into` and
`group_summaries_into`. Read the returned prefix in ascending group order,
with idle before action IDs in each group. Both include all live units.
`awake_count` excludes sleepers and includes units skipped by cadence. A short
slice returns `CapacityExceeded` and clears the partial counts.

## Capacity and snapshots

`CrowdWorldConfig::new(max_units, max_group_orders, rollback_ring_slots)`
reserves enough pages for all pages to change in every retained frame.
Adjust `page_pool_slots` and `index_pool_slots` to trade worst-case headroom
for memory. A capacity error leaves authoritative state unchanged.

At 50,000 units the active table has 196 page handles. Each bitmap uses 782
64-bit words. Casualties clear both bits and compact survivors in one pass.
They never copy unit pages. A membership change needs a new index version
only when snapshots share the current one. Spawn uses the lowest vacant
slots in input order. Borrowed worlds need `cfg.scratch_len()` words for the
shared permutation buffer, the larger of `max_units` and `max_group_orders`.
Both borrowed worlds and snapshots need `cfg.cadence_capacity()` group entries,
equal to `max_group_orders.max(1)`.

`capture()` copies the two bitmaps, page handles, sorted orders and cadences, and
retains one index handle without hashing live records (`snapshot.canonical_digest()`
is `None`, and `prepare_restore()` checks ownership, refcounts, bitmaps and group table
invariants in microsecond time). `capture_with_digest()` additionally computes and
stores the canonical BLAKE3 digest (`Some([u8; 32])`), causing `prepare_restore()`
to re-verify every live unit and full digest. Commits keep the canonical digest
lazy until `canonical_digest()`, `capture_with_digest()`, or Wire v1 encoding is
called. Reuse a ring slot by capturing into it again, or call `recycle` before
dropping it. Recycling an empty slot succeeds. A different world returns
`RestoreFailed` for a retained slot and leaves its references intact.

## Wire v1

Use Core's required section flags and `CROWD_SCHEMA_VERSION` (1). Payloads use
little-endian integers, 32-bit counts and canonical binary32 score bits.

| Section | Payload in order |
| --- | --- |
| `CROWD_CONFIG` (9) | 32-byte configuration hash, five table counts, archetypes (10 bytes), action IDs (2), actions (33), considerations (23), LUT samples (4) |
| `CROWD_STATE` (10) | 32-byte configuration hash, 32-byte state digest, minimum next tick (8), unit, order and cadence counts, orders (16 bytes each), cadences (17 bytes each), units (39 bytes each) |

Orders are sorted by commander ID and units by unit ID. Cadences are sorted by
group and store the group tag and ID, then 32-bit period and phase. Only
non-default schedules are accepted. The hash domains are `crowd.config.v1` and
`crowd.state.v1`. Group and action presence use explicit one-byte tags with
zero-filled absent values. Physical slots, page handles, epochs and worker
assignments are excluded. State restore
validates the entire stream and pool headroom before densely packing units in
ID order. The input bytes must remain available until publication.

Run the 50k-soldier example to check worker parity (`1T == 4T`), regiment
feedback and zero-copy casualties.

```sh
cargo run -p krisix-crowd --features std --release --example crowd_50k_regiments
```

## Cargo Features

| Feature | Default | Effect |
| --- | --- | --- |
| `alloc` | off | Enables `new_owned` / `new_shared`, owned snapshots/outputs, and owned config decoding. |
| `std` | off | Implies `alloc` and forwards `verim/std` (runtime remains `#![no_std]`). |

## License

Dual-licensed under either [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
