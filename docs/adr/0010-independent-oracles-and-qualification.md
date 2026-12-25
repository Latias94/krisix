# ADR-0010: Independent oracles and release qualification

- **Status**: Accepted
- **Date**: 2026-12-25

## Context & Decision Drivers

- Two optimized implementations can reproduce the same scoring defect.
- Individually legal reservations can cycle forever without completing work.
- A fast benchmark can reward skipped mandatory work or stale decisions.
- A supported instruction set may be unavailable on a particular test host.

## Decision Outcome

Adopt seven layers of evidence for the joint v0.1.0 release. M0 establishes
the contracts and oracle skeleton. Later milestones supply executable cases
and M5 assembles the qualification report. The [benchmark contract](../../bench/README.md)
defines workloads, measurements, mutation rules and comparison conditions.

### L1. Contract matrices

Cross curves and aggregators with NaN, infinities, signed zero and one-ULP
ties. Exercise lifecycle boundaries, capacity limits and atomic errors.
Guard large stack values with `size_of` checks for small debug stacks.

### L2. Independent interpretation and metamorphic tests

Keep the scalar reference interpreter in unpublished `krisix-oracle`.
It may allocate and search exhaustively. Share zero decision code with the
runtime. Derive scores, winners, transitions, allocation decisions, field
samples and plans independently. Compare canonical trajectories at every
committed step and identify the first divergent stage.

Use `metamorphic.rs` to permute dense storage, exercise `swap_remove`, add
irrelevant agents, insert strictly dominated candidates, split work budgets,
translate or mirror maps, clear derived caches, capture and restore at any
frame, and vary buffer skew. Compare corresponding outputs after undoing
coordinate changes and projecting away unrelated actors. Align sliced work
at equivalent completion boundaries.

### L3. Permanent regressions

Keep minimized cases in `immune_lockins.rs`. Cover re-entry that clears only
transient state, explicit handling of unhandled completions, atomic claims,
wall gradients, radius overflow, missing utility returns and unequal MTR
lengths. Cover premature checksums on unsettled frames, duplicate dispatch,
surviving callbacks and abandoned-branch identity reuse.

### L4. Stateful generation and shrinking

Use seeded SplitMix64 sequences for lifecycle and rollback model checking.
Fuzz both wire formats and stateful transitions in the isolated `fuzz/`
workspace. Reduce failing sequences with `ddmin` while preserving a valid
reproducer and the original failure class.

| Area | Shrinkable failure classes |
| --- | --- |
| Decisions | `WrongWinner`, `LifecycleDivergence`, `QuotaViolation` |
| Time | `MissedMandatoryWake`, `RollbackMismatch`, `FeedbackABA` |
| Extensions | `FieldLeakage`, `StaleEqsCommit`, `PlannerUndoLeak` |
| Recovery | `BudgetNonTermination`, `WireRestoreMismatch`, `PartialCommit` |

Retain the seed, reduced JSON input and a Rust regression case. Replay the
reduction against the original oracle before promoting it to L3.

### L5. Synthetic Playtester

Run four headless arenas with independent judges. Measure progress from
world outcomes. Disable hysteresis, disable aging, prefer only the nearest
target and bypass cover exclusivity in separate mutants. Require repeatable
detection of each degradation on the same inputs as the healthy control.

### L6. Qualification measurements

Use B1–B12 for behavior and throughput, D1–D11 for determinism, rollback,
allocation and recovery, `soak20k` for drift and `cache_topology.rs` for
layout sensitivity. Establish performance baselines separately from hard
correctness gates. Mark missing ISA evidence `Uncovered`.

### L7. Independent comparisons and visual review

Use `shootout/` for pinned, task-specific comparisons with a common judge.
Use `sandbox/` for browser WASM SIMD128 inspection of the 10,000-unit RTS and
the 12-unit causal tactical squad, a hydrated trace inspector, a minimal
single-component ECS integration example (`ecs_integration`), and the
`krisix_diff` checkpoint diff CLI.
Keep harness dependencies outside the published graph.

### Four release blockers

1. Authoritative state or replay diverges on any supported backend.
2. Extension failure leaves a partial commit, lost feedback, an orphan lease
   or false planner progress.
3. A behavioral judge fails to detect a deliberate degradation reliably.
4. Wire v1 lacks cross-platform restore, compatibility fixtures or validation
   of untrusted input.

## Consequences & Trade-offs

- **Gains**: Independent judgments expose defects that parity alone can miss.
- **Costs**: Separate models, fixtures and hardware coverage need maintenance.

## Considered Options

- **Layered independent evidence**: Selected because each layer tests a
  different way the runtime or the judge can fail.
- **Golden traces alone**: Rejected because a faulty winner can become the
  recorded expectation.
- **A single speed ranking**: Rejected because workloads differ in semantics
  and an incorrect implementation could win by omitting work.
