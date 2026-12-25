# ADR-0009: Bounded work and progress guarantees

- **Status**: Accepted
- **Date**: 2026-12-25

## Context & Decision Drivers

- A blocked neighbor sampled as zero creates a false gradient along a wall.
- Frequent world revisions can restart a sliced query indefinitely.
- Planner backtracking can exhaust memory or leak facts from a failed method.
- A wall-clock cutoff changes which work finishes on different machines.

## Decision Outcome

### Account for work explicitly

Reserve the simultaneous worst case before scheduling optional work.

```text
MandatoryCapacity >= max_feedback + max_events_and_invalidations + max_due_deadlines + max_expiring_leases + max_extension_mandatory
```

Count each sleeping execution deadline as core work and each mandatory
EQS or HTN timeout as extension work, once per obligation. Keep lease expiry
separate. Coalesce agent wakes only after charging all items under ADR-0004.
Use deterministic work units and stable traversal order.
Record each continuation and remaining
budget at a slice boundary. A worker's speed cannot grant extra units.

Charge field updates by cells or graph edge visits, EQS by candidates and
bounded probes, and HTN by expansions with bounded fact edits and undo.
Bound each inner loop by configured limits or validated input sizes. Admit
a unit only when its scratch space and budget are available. Resume from
the next unprocessed unit or report a typed limit outcome.

### M2 fields

`ChunkedGridField` and `TacticalGraphField` are concrete structures sharing
`FieldSample`, `FieldRevision` and `CandidateSource`. Use chunk-local cells
and explicit floor portals for 2.5D grids. Store sparse tactical adjacency
in compressed sparse row order. Preserve stable keys across origin rebases.

For the grid's zero-flux Neumann stencil, substitute the center value for
a blocked neighbor. Its difference contribution is exactly zero. A uniform
field remains uniform along a wall and a source cannot diffuse through it.
Test chunk seams and authorized portal transfers against a scalar model.

Schedule `EveryTick` on each tick, `Periodic` at a positive configured
period and `DirtyEvent` when input changes mark work dirty. Publish coherent
revisions so readers can identify the samples used by a query. Retain
unchanged tiles across snapshots and copy a shared tile on first write
(Tile-CoW). A skewed buffer layout may reduce cache conflicts. Keep the
skew out of the wire ABI and require identical results across layouts.

### M2 query progress

Reserve fixed `EqsPool` slots and bounded Top-K storage. A query records its
source revision, candidate cursor, restart allowance and absolute deadline.

1. Visit candidates in stable order. Preserve the partial ranking while
   `InProgress` and break score ties with stable target identities.
2. With `RestartOnChange`, discard obsolete partial results and charge one
   restart on revision change. Preserve the original deadline across retries.
3. Return `Stale` when another restart would exceed the cap or the deadline
   expires before completion. Check expiry even when optional work is scarce.
4. Revalidate a `Ready` result's Top-K candidates against current eligibility
   before commit. Submit valid claims to the common arbiter. A stale result
   cannot grant cover or engagement rights. Report a failed query as `Failed`.

A static input must yield the exhaustive ranking under any legal slicing
with enough total work before expiry. A continuously changing input must
reach a bounded outcome even when a usable ranking is impossible.

### M3 planner progress

Use bounded total-order forward decomposition. `PlannerLimits` caps depth,
expansions and storage for search frames, facts, undo entries and plan steps.
Evaluate methods against shadow facts. Save an undo mark before each branch
and restore it on failure. Keep `PlanOnly` effects local to planning. Stage
`PlanAndExecute` effects for the appropriate committed execution outcome.

Top-level IAUS applies hysteresis to the action and target pair. Within a
selected task, compare static method traversal records (MTR) in strict
lexicographic order. Compare the first unequal method index, then length
when one record is a prefix. Equal records give no strict improvement.

Retain a `PausePlan` continuation for `Pending` work. Before each expansion,
check cumulative `max_expansions` first. Reaching it ends the request with
`ExpansionLimitReached`, even when the slice allowance also runs out.
`BudgetExhausted` pauses a slice and preserves the continuation. Only a new
planning request resets cumulative counters. Account for failed branches and
resumed work. Distinguish storage exhaustion (`CapacityExceeded`) from an
exhaustive `NoPlan`. Bound cyclic domains by depth and cumulative work.
Recheck `ExecutingConditions` and invalidate a plan when assumptions fail.
An arbitration rejection leaves the
execution cursor and expected effects at their committed values.

Heavy results follow [F+1 publication](0007-extension-transaction-and-restore.md).
Compare small domains with exhaustive search and force rejection, cancellation
and rollback at each step to detect speculative state leaks.

## Consequences & Trade-offs

- **Gains**: A query terminates under revision churn. Planner failures remain
  reproducible and capacity requirements can be checked before play.
- **Costs**: Fixed pools require sizing. A valid search may exhaust its budget
  or miss a deadline before finding a result.

## Considered Options

- **Bounded continuations**: Selected because work and pending state can be
  measured, restored and compared across hosts.
- **Unlimited restarts**: Rejected because a moving target can starve a query.
- **Elapsed-time budgets**: Rejected because CPU speed would alter replay.
