# ADR-0006: Rollback, feedback and effect delivery

- **Status**: Accepted
- **Date**: 2026-12-25

## Context & Decision Drivers

- The host must rewind game state and AI decisions to the same tick.
- Replay can reuse an execution number from an abandoned branch. A late
  callback carrying that number could complete a different action.
- Work started before the rewind point may still be running in the host.
  Discarding every outstanding callback would strand those executions.
- A replayed intent may update motion, trigger a sound or grant a reward.
  Each effect has a different safe delivery point.

## Decision Outcome

### One history owner

The host owns the rollback horizon, input log, settlement frontier and
snapshot ring. It may delegate history to `reelback-core`. M1 requires
three operations on caller-owned `KrisixSnapshot` storage.

1. Capture the committed tick with its execution identities, pending work
   and extension state into a reserved slot.
2. Restore the matching world and AI tick under the host's publication
   barrier. Replay frozen inputs in their original logical order.
3. Recycle a retired slot when all readers release it. Retain shared tiles
   until their last snapshot or live owner releases them.

The host keeps the current history and bindings on a failed restore.
[ADR-0007](0007-extension-transaction-and-restore.md) defines the barrier.
[ADR-0008](0008-authoritative-state-and-wire-evolution.md) defines coverage.

### Two identity domains

Inside the simulation, `FeedbackKey` identifies the intended live execution.
Restore activation and execution counters with the snapshot. Validate each
key against the restored owner and execution before admitting feedback.
Consume a completion once, as part of a successful commit.

Outside the simulation, the host associates callback registrations with a
`HostBranchEpoch`. Keep epochs and host handles outside canonical digests.
On a successful rewind, advance the epoch and reconcile registrations using
their provenance at the restore point.

- Rebind work that survived the rewind to the current epoch. Route its
  genuine callback through that binding, even if it started earlier.
- Retire registrations created on the abandoned suffix. Reject callbacks
  through retired bindings even when replay issues an identical key.
- Give newly issued work fresh registrations. A key match alone cannot
  authorize rebinding an old callback.

For example, a rewind from tick 15 to tick 10 preserves a task still active
at both ticks that began at tick 8. A task started at tick 12 loses its
registration. Replay may issue the same numeric ID at tick 12 again.

### Pure-data delivery

The host interprets `EffectDelivery` on committed intents.

| Variant | Host obligation |
| --- | --- |
| `Continuous` | Reconcile the current desired state on each step and rewind. |
| `DeduplicatedEdge { effect_id }` | Deliver once per logical edge across replay using a host ledger. |
| `DeferredUntilSettlement` | Hold the effect until its tick settles and discard abandoned entries. |

`EffectId::from_edge` hashes `(origin_tick, agent, scope, action, target, edge_ordinal)`
with `CanonicalHasher` in the `effect.edge.v1` domain. Encode each integer as
a separate little-endian field. Encode the target tag as one byte (None 0,
Entity 1, Cell 2, Slot 3), followed by its fields in declaration order.
Interpret the first eight BLAKE3 bytes as a little-endian `u64`.

Assign the `u32` ordinal in committed order among edges sharing the first
five fields. Replay of the same logical edge keeps its identity across
`HostBranchEpoch` changes. A corrected action or target produces a fresh
ledger key. The host retains the ledger across the replay horizon.

## Consequences & Trade-offs

- **Gains**: Replay preserves legal callbacks and prevents duplicate dispatch.
- **Costs**: The host must track registration provenance and retain a ledger.

## Considered Options

- **Simulation keys plus host epochs**: Selected because both replay identity
  and callback provenance can be checked independently.
- **Blanket callback invalidation**: Rejected because surviving work could
  lose its only completion.
- **An internal rollback ring**: Rejected because a second history owner
  could evict a tick the host still needs.
