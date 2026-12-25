# ADR-0004: Scheduler cadence, sleep and deadlines

- **Status**: Accepted
- **Date**: 2026-12-25

## Context & Decision Drivers

- A sleeping agent may lose its target or lease before its next scheduled
  decision. A frame budget must leave room for that wake.
- A large cold population can dominate tick cost if the scheduler visits
  every sleeper to decrement a timer or inspect a lease.
- Hosts vary the worker count and may finish batches in reverse order.
  Replay needs the same work selection under each schedule.

## Decision Outcome

M0 defines admission and time semantics. M1 must separate mandatory work
from optional decisions before it partitions a tick into batches.

### Mandatory admission

Size the mandatory work buffer for simultaneous worst cases across awake
and sleeping agents. Reserve one slot per work item before coalescing wakes.

```text
MandatoryCapacity >= max_feedback + max_events_and_invalidations + max_due_deadlines + max_expiring_leases + max_extension_mandatory
```

Compute the sum with checked arithmetic. Reject a configuration that
cannot cover its declared maximum. Reserve this capacity independently
of the optional budget. Count each feedback record, event and invalidation.
Charge each due execution deadline to `max_due_deadlines`, even for sleeping
agents. Count expiring leases separately. Charge each mandatory EQS or HTN
timeout to `max_extension_mandatory`, including those indexed in a shared
deadline bucket. Each logical obligation belongs to exactly one class.

Coalesce duplicate wake notifications for the same agent only after admission.
An execution timeout, a lease expiry and a query timeout for one sleeper
consume three entries even if one cancellation resolves all three. Ignore
stale registrations only after verifying the generation and current deadline.

If actual mandatory demand exceeds capacity, return `MandatoryOverload`
before publishing state or consuming feedback. With zero optional budget,
all admitted mandatory work still runs on its due tick.

### Optional cadence and exact sleep

For a positive period `K`, stagger optional decisions by comparing
`tick % K` with `PhaseSlot % K`. Keep the slot stable through dense
compaction. Mandatory work bypasses this cadence, including when a
feedback item arrives just after the agent's regular phase.

Maintain an exact `SleepBitset` for sleeping agents. A sleeping agent
skips routine scoring. A matching event or due deadline makes the agent
eligible for the required work even if its optional phase is distant.
Update the sleep bit and its wake registrations in the same transaction.

Represent deadlines as absolute `Tick` values. Compute them with checked
`TickDelta` arithmetic and treat `now >= deadline` as due. A skipped
optional turn therefore cannot extend an execution or a lease.

Index lease expiries by deadline in buckets. Visit due buckets and check
the current lease identity and `expires_at` before staging a release.
A renewal must survive an obsolete bucket entry. Expiry work scales with
due entries, without an O(N) scan of the sleeping population.

### Worker invariance

1. `plan_tick` freezes inputs, admits mandatory items and selects optional
   work in deterministic order using logical work units.
2. `run_batch` processes the assigned items in private output ranges.
   The host can split the same selection across `1..=N` workers.
3. `commit_tick` merges by stable simulation keys and publishes once.
   Worker timing, partition boundaries and SIMD tails have no vote.

D2 must compare one through sixteen workers and reversed completion.
B3 and B4 vary the sleeping population at fixed active demand. B5 combines
all five classes with zero optional work. Sweep event phase against period
and `PhaseSlot` to expose missed opportunities and excessive wait times.

## Consequences & Trade-offs

- **Gains**: Optional load can fall during a busy tick while mandatory
  deadlines and the replay schedule stay predictable.
- **Costs**: The host must supply credible maxima. Wake indexes require
  upkeep during renewal, removal, compaction and restore.

## Considered Options

- **Reserved admission and absolute deadlines**: Selected because the
  worst case is checkable before the simulation starts.
- **One budget for all work**: Rejected because optional scoring could
  exhaust the budget before a cancellation arrives.
- **Per-agent countdowns**: Rejected because they require visiting every
  sleeper or allow skipped turns to stretch a timeout.
