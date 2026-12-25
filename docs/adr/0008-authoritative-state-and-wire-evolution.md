# ADR-0008: Authoritative state and wire evolution

- **Status**: Accepted
- **Date**: 2026-12-25

## Context & Decision Drivers

- Identical visible intents can conceal different lease ages or search
  cursors. Those differences can change a winner on the next tick.
- Local rollback needs bounded capture cost. Portable checkpoints need a
  stable interpretation across machines, alignments and storage layouts.
- A reader must detect an unavailable extension before replacing live state.

## Decision Outcome

### Authoritative inventory

At a committed boundary, preserve every value that can change a future
outcome, its ordering or its visibility under identical future inputs.
Include the following logical state as each subsystem lands.

- **Context.** Tick, brain identity and revision, enabled extensions,
  semantic configuration, limits and any deterministic random stream state.
  Bind immutable definitions by verified identity or include their contents.
- **Identity.** Live `AgentId` membership, `PhaseSlot` assignments, slot
  generations, activation and execution counters, and reuse order wherever
  it affects future identities or tie breaks.
- **Lifecycle.** Active `StateScope`, node progress, activation identities,
  generation-stamped transient and persistent values, pending transitions,
  completion handling and running channel executions.
- **Decisions.** Committed action and target pairs, hysteresis memory,
  cooldowns, resource masks, channel ownership and task statuses.
- **Scheduling.** Cadences, exact sleep bits, absolute deadlines, pending
  wakes, invalidations, mandatory queues and deferred work in logical order.
- **Arbitration.** Quota capacities, grants, owners, renewals, expiry ticks,
  waiting ages, reservations and any ordering state used to resolve ties.
- **Feedback and output.** Pending feedback, accepted keys needed to suppress
  duplicates, active intent slots, undelivered simulation events and the
  state used to generate deterministic effect identities.
- **Spatial.** Logical origin, grid tiles, masks, portals, graph topology,
  samples, field revisions, update phases, dirty work and partial updates.
- **EQS.** Query identities, generations, source revisions, cursors, partial
  Top-K results, restart counts, deadlines, statuses and pending results.
- **HTN.** Facts, shadow changes, undo records, search stack, remaining
  budgets, method traversal records, expected effects, executing conditions,
  paused plans, execution cursors and pending results.
- **Visibility.** Preserve the first eligible tick for staged extension
  results and any pending work that crosses a publication boundary.

Rebuild derived indexes, expiry buckets and caches from logical state with
identical ordering. Exclude addresses, padding, layout skew, batch-local
indices, worker schedules and tracing. The host retains the world input log,
`HostBranchEpoch`, callback bindings and external delivery ledger separately.

Core requires `blake3` for domain-separated canonical digests. Encode logical
values in stable order with explicit field boundaries and canonical floats.
Compare `StageDigestEntry` records by step and stage to locate divergence.

### Two representations

Use preallocated `KrisixSnapshot` storage and tile copy-on-write for frequent
local capture, restore and recycle. The portable `KRISIXCP v1` checkpoint
carries equivalent semantics (including multi-agent `HTN_PLANNER_SET`),
`KRISIXDL v1` carries sparse Core and Grid delta frames over a known base, and
`KRISIXBN v1` carries cooked asset bundles. Each representation must support
the same future trajectory after binding its matching brain, host inputs and
extensions.

### Frozen Wire v1 framing

Wire v1 framing is frozen for `v0.1.0` across `KRISIXBN`, `KRISIXCP`, and
`KRISIXDL`. All integers are little-endian. Offsets below are relative to each
record.

| Header byte | Field | Encoding |
| --- | --- | --- |
| 0 | Magic | 8 ASCII bytes, `KRISIXBN`, `KRISIXCP`, or `KRISIXDL` |
| 8 | Version | `u16` equal to 1 |
| 10 | Reserved | `u16` equal to zero |
| 12 | Section count | `u32` |

The fixed 16-byte header precedes a directory of 24-byte entries.

| Entry byte | Field | Encoding |
| --- | --- | --- |
| 0 | Kind | `u32`, strictly increasing and unique |
| 4 | Schema version | `u16`, scoped to the kind |
| 6 | Flags | `u16`, 1 required or 0 optional |
| 8 | Offset | `u64` byte position from the start of the envelope |
| 16 | Length | `u64` byte count |

Parse borrowed bytes at arbitrary alignment without allocation. Check limits,
integer conversions and arithmetic for `16 + 24 * count` and `offset + length`.
Payloads start at or after the directory end, follow directory order, stay
within the input and never overlap. Validate these bounds even for skipped
sections. Reject duplicate kinds, invalid flags and unknown required kinds.

Mark every section affecting authority as required. Both writer and reader
reject an optional `SectionKind::CORE` with `InvalidFlags`. Use `section_entry`
to check schema and flags alongside the borrowed payload. Readers may skip unknown
optional metadata. Validate the required set and schema support for the
selected brain and extensions before binding. Core owns framing and core
sections. Each extension validates, binds, encodes and restores its sections
through the [joint transaction](0007-extension-transaction-and-restore.md).

M4 requires cross-ISA round trips, historical fixtures, hostile input tests
and identical replay after direct capture and portable restore.

## Consequences & Trade-offs

- **Gains**: Internal SIMD and tile layouts can evolve independently of v1.
- **Costs**: Every new authoritative field needs capture, digest, restore
  and compatibility coverage.

## Considered Options

- **Section directory and local snapshots**: Selected because each path can
  optimize for its own lifetime and ownership requirements.
- **Native memory dumps**: Rejected because padding and pointers vary by host.
- **Portable encoding on every tick**: Rejected because full serialization
  would repeatedly copy unchanged cold data.
