# ADR-0007: Extension transactions and atomic restore

- **Status**: Accepted
- **Date**: 2026-12-25

## Context & Decision Drivers

- A planner may propose an action that loses a channel, resource or quota.
  Advancing its cursor would make later steps depend on an unexecuted action.
- A valid core checkpoint can accompany a corrupt spatial or planner section.
  Publishing the core first would expose different ticks to readers.
- Worker completion order must leave the same observations available to
  each decision, including decisions that consume sliced work.

## Decision Outcome

### Acyclic composition

The host composes `krisix-spatial` and `krisix-htn` over `krisix`. Each
extension depends directly on core and `verim` and owns its state and wire
sections. The host projects spatial results into planner facts. This keeps
both extensions independently usable and the published dependency depth
at most two edges, including `krisix-cook`.

Freeze the world and previously published results at the start of frame F.
Workers read that view and write proposals and private scratch. Heavy EQS
and HTN slices completed during F first become visible to consumers at F+1,
even when a worker finishes early. Record pending results and their visibility
boundary so replay sees the same inputs.

An eligible HTN step submits an ordinary `ActionProposal`. Core resolves
channels and per-agent masks before global quotas. The decision for each
proposal drives every participant's prepared state.

### One publication barrier

Use **validate all → prepare all → publish all** for both tick commit and
restore. The host coordinates every enabled participant at the same boundary.

1. **Validate all.** Check identities, revisions, capacities, feedback and
   shared references against one frozen view. For restore, check the tick,
   brain identity, section schemas and required participants together.
2. **Prepare all.** Build the complete next state in reserved storage.
   Resolve references and reserve resources while failure is still safe.
   For restore, stage replacement state and derived indexes separately.
3. **Publish all.** Once every participant is ready, install prepared state
   under exclusive access with infallible operations. Release readers and
   expose intents only after the whole state is visible.

Any validation or preparation error releases staged resources and returns a
typed failure. Preserve the original tick, pending feedback, leases, planner
state, spatial revisions and externally visible output. A retry reads the
same committed inputs. Restore also preserves the old callback bindings
until success, as required by [ADR-0006](0006-rollback-feedback-and-effect-delivery.md).

### Proposal rejection

A losing proposal is a normal arbitration outcome. Publish only the changes
justified by the final outcomes. Discard speculative claims, expected effects
and execution progress for the loser. Keep its committed facts, execution
cursor and method traversal record consistent. A saved search continuation
may describe pending work but cannot imply execution of the rejected step.

For M2 and M3, inject failure at each participant's validation and preparation
boundary. Compare pre- and post-failure digests, queues and emitted intents.
Retry the same tick and compare it with a clean run. Force each planner step
to lose arbitration and compare the next choice with a planner rebuilt from
committed facts. Repeat the failure matrix on joint checkpoint restore at M4.

## Consequences & Trade-offs

- **Gains**: Readers see a consistent tick. A failed restore is retryable.
- **Costs**: Participants reserve staging capacity and heavy results incur
  one frame of visibility latency.

## Considered Options

- **Host-coordinated publication**: Selected because the host knows the full
  participant set and controls reader access.
- **Extension-local commits**: Rejected because a later failure could leave
  an orphan lease or consume feedback twice.
- **Direct HTN access to spatial internals**: Rejected because it couples
  planner correctness to spatial storage and worker timing.
