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
let mut saved = world.alloc_snapshot()?;
let unit = CrowdUnitId(0);
world.spawn_unit(unit, CrowdGroup::Regiment(AgentId(0)), CrowdArchetypeId(0))?;
world.capture(&mut saved)?;
world.tick_all(&Inputs, Tick(0), SimdMode::Auto, &mut out)?;
assert_eq!(world.unit_state(unit).unwrap().active_action, Some(CrowdActionId(0)));
let restore = world.prepare_restore(&saved)?;
world.publish_restore(restore);
assert_eq!(world.unit_state(unit).unwrap().active_action, None);
world.try_recycle(&mut saved)?;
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
   primitives.
4. Call `prepare_commit` with complete disjoint coverage in any order. Prepare
   every participating runtime before publishing any of them. Supply the same
   completed outputs to `publish_commit`. Publishing with a stale token or a
   replaced output panics before modifying the world.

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

## Capacity and snapshots

`CrowdWorldConfig::new(max_units, max_group_orders, rollback_ring_slots)`
reserves enough pages for all pages to change in every retained frame.
Adjust `page_pool_slots` and `index_pool_slots` to trade worst-case headroom
for memory. A capacity error leaves authoritative state unchanged.

At 50,000 units the active table has 196 page handles. Each bitmap uses 782
64-bit words. Casualties clear both bits and compact survivors in one pass.
They never copy unit pages. A membership change needs a new index version
only when snapshots share the current one. Spawn uses the lowest vacant
slots in input order and a reusable `max_units` permutation buffer.

`capture()` copies only the two bitmaps, page handles and sorted orders, and
retains one index handle without hashing live records (`snapshot.canonical_digest()`
is `None`, and `prepare_restore()` checks ownership, refcounts, bitmaps and order
invariants in microsecond time). `capture_with_digest()` additionally computes and
stores the canonical BLAKE3 digest (`Some([u8; 32])`), causing `prepare_restore()`
to re-verify every live unit and full digest. Commits keep the canonical digest
lazy until `canonical_digest()`, `capture_with_digest()`, or Wire v1 encoding is
called. Snapshots keep references in the originating world: reuse a ring slot by
capturing into it again, or call `try_recycle` before dropping it.

## Wire v1

Use Core's required section flags and `CROWD_SCHEMA_VERSION` (1). Payloads use
little-endian integers, 32-bit counts and canonical binary32 score bits.

| Section | Payload in order |
| --- | --- |
| `CROWD_CONFIG` (9) | 32-byte configuration hash, five table counts, archetypes (10 bytes), action IDs (2), actions (33), considerations (23), LUT samples (4) |
| `CROWD_STATE` (10) | 32-byte configuration hash, 32-byte state digest, minimum next tick (8), unit and order counts, orders (16 bytes each), units (39 bytes each) |

Orders are sorted by commander ID and units by unit ID. Group and action
presence use explicit one-byte tags with zero-filled absent values. Physical
slots, page handles, epochs and worker assignments are excluded. State restore
validates the entire stream and pool headroom before densely packing units in
ID order. The input bytes must remain available until publication.

Run the 10k-soldier multi-worker (`1T == 4T`) & zero-copy casualty example from a checkout:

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
