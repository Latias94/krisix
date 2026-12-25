# ADR-0002: Identity, lifecycle and StateScope

- **Status**: Accepted
- **Date**: 2026-12-25

## Context & Decision Drivers

- Removing an agent can move another agent into its former storage slot.
  Pending feedback still belongs to the original execution.
- Re-entering a state should clear its temporary work while preserving
  explicitly persistent memory, even when the state has the same name.
- Movement and aiming may run together. A completion in one channel needs
  a defined outcome when the active scope has no matching transition.

## Decision Outcome

M0 assigns each identity a lifetime. M1 must preserve these lifetimes
through compaction, cancellation, re-entry and rollback.

| Identity | Owner and lifetime | Use |
| --- | --- | --- |
| `AgentId` | Host, stable for the agent | External references and deterministic ordering |
| `PhaseSlot` | Stable scheduling assignment | Optional cadence across storage moves |
| `AgentIdx` | One batch | Dense lookup within the current batch |
| `ScopeId`, `NodeId` | Cooked brain | Static definitions |
| `ActivationId` | Simulation, one scope entry | Distinguish repeated visits |
| `ExecutionId` | Simulation, one action run | Correlate feedback and cancellation |

Resolve an `AgentId` to the current `AgentIdx` at the batch boundary.
Persist stable keys in snapshots, leases and intents. Reordering dense
storage must preserve both the agent's cadence and its pending work.

Capture the activation and execution counters with simulation state.
Restore them on rewind so replay can reproduce the same identifiers.
The host tracks branch provenance separately to distinguish callbacks
when abandoned and replayed runs reuse a key (ADR-0006).

### Scope entry and exit

Each active agent has one active `StateScope`. Each entry, including
self-transition, starts a fresh activation. Stamp transient slots with
the activation generation. A stale stamp reads as the declared initial
value. Initialize that slot for the current generation on first write.

Persistent slots belong to the agent across scope entries. Keep their
values until an explicit reset or the end of the owning lifetime.
A generation change invalidates only transient values. Guard generation
reuse so an old stamp can never make a retired value visible again.

### Action Channels and completion

A brain declares a fixed set of Action Channels. Each channel has at most
one current execution. Resource arbitration decides which channels can
run together (ADR-0005). A replacement ends the old execution with an
explicit `ExitReason` and starts a new `ExecutionId` on commit.

Validate `ActionFeedback` against the live execution before interpreting
`TaskStatus`. `Running` keeps the execution active. `Success` and `Failure`
route once through the active scope's completion rules. An unmatched
terminal result is an explicit `UnhandledCompletion` case. Apply the
scope's `UnhandledCompletionPolicy`.

| Policy | Outcome |
| --- | --- |
| `Stay` | Finish the execution and keep the current activation. |
| `FailScope` | Route failure through the scope's declared failure path. |
| `Fault` | Report the missing handler as a fault. |

Every return to the root requires a declared transition. Re-entry tests
must distinguish a persistent counter from a transient cursor and reject
late completion of the previous run of the same action.

## Consequences & Trade-offs

- **Gains**: A trace identifies the exact visit and execution that caused
  a transition. Compaction and re-entry preserve unrelated state.
- **Costs**: Snapshots carry counters and slot generations. Authors must
  name concurrent channels and specify completion policies.

## Considered Options

- **One scope with fixed channels**: Selected because each completion has
  one routing context and each running action has a bounded home.
- **SequenceWithMemory**: Rejected because an implicit cursor can resume
  stale work on re-entry. Slot lifetime makes resumption explicit.
- **Nested Parallel**: Rejected because nested joins introduce additional
  completion and cancellation owners beyond the fixed channels.
