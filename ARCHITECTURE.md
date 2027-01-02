# Krisix architecture

Krisix is a pure-Rust game AI microkernel. The host owns the world, time,
workers, rollback history and effect delivery. The kernel decides which
executions may advance together across the core decision kernel, spatial
fields/EQS/FlowField, bounded HTN planner, mass-crowd AI, bounded tactical
lookahead search, and offline Wire v1 cooker.

## Package ownership

Depth counts edges along the longest path inside the published DAG (≤ 2).

| Depth | Package | Internal dependencies | Owns |
| --- | --- | --- | --- |
| 0 | `krisix` | None | Identity (`GroupId`, `SlotKey::{Transient, Persistent, Group}`, `CooldownGroupId`, 24 B flat `TargetKey::Positioned`), scores, stateless SIMD IAUS primitives & Top-K `SelectionPolicy` (`ArgMax`, Q24 `TopKSoftmax`, `TopKFallback`), `ActionWeightOverlay`, `DecisionSet` / `tick_agent`, intents, host interfaces (`gather_candidates_into`), 8-mode `QuotaKeying` & dual-pool atomic `QuotaBindings` with vantage/subject projection, host-driven group blackboard, shared cooldown groups, explainability (`explain`), opt-in host rollback reconciliation (`reconcile`), hot-reload, snapshots, Wire v1 framing and the decision pipeline |
| 1 | `krisix-spatial` | Core | Masked 2.5D grids (per-layer diffusion/decay, `clear_layer`, true zero-CoW static layers, region queries including `Cylinder`, typed stamps), sliced 2.5D reverse-Dijkstra `FlowField` (weighted multi-goal, `shift_origin`, smooth gradients, forward bounded `reachable_from_into`), dynamic-weight CSR tactical graphs (`reachable_from_into`), sliced & immediate stateless EQS (`GridCylinder`, resumable cursor, dual budgets) and ranked reservation proposals |
| 1 | `krisix-htn` | Core | Fact projection contracts (`set_facts`, `CompareFacts`/`CopyFact`/`AddScore`), bounded decomposition with method executing monitors, `resolve_step_commit_outcome`, read-only `preview_plan_into`, `finish_slices`, `HtnTraceSink`, joint restore target verification, and plan continuations |
| 1 | `krisix-crowd` | Core | 10k–50k full-width cross-unit SIMD crowd AI with split alive/sleep bitmaps, 256-unit CoW pages, versioned ID index, per-group cadence, `CrowdGroupWeightOverlay`, stable transition streams, commander histograms and F+1 regiment orders |
| 1 | `krisix-search` | Core | Non-recursive, caller-buffered deterministic bounded Beam, Minimax/Alpha-Beta, and Expectimax (`ContinueActor`, `OpponentReply`, `Chance`, `Terminal`) over signed fixed-point `SearchScore`, opt-in PV-safe deterministic transposition table (`tree_search_with_tt_into`), zero-overhead `ActorAction<A>` multi-actor seeding, integer-weighted chance distributions, PV diagnostics, and `iaus` Top-K action seeding |
| 2 | `krisix-cook` | Core plus optional spatial, HTN and crowd | Imperative builders and optional `serde` declarative `BundleDocument` authoring, multi-diagnostic compiler validation/lints, lowering, `CookedBundle` Wire v1 emission, 16-table debug symbols, hot-reload compatibility classification, and structural checkpoint diffing |

The five runtimes share `verim` as an external numerical dependency.
The host projects committed spatial results into HTN facts and committed Core
regiment intents into `CrowdWorld` F+1 group orders. Extensions communicate
strictly through host inputs and core proposals, keeping all four depth-1
crates mutually independent.
The seventh workspace member, `krisix-oracle` (`publish = false`), owns
independent scalar specifications (`m1_ref`, `m2_ref`, `m3_ref`, `flow_ref`,
`crowd_ref`, `reachability_ref`, `search_ref`) and differential integration tests.
Production types belong in test adapters outside the reference interpreter.

Four excluded workspaces maintain separate lockfiles. `bench/` owns
qualification workloads, `shootout/` shared-task comparisons, `fuzz/`
stateful and wire input generation, and `sandbox/` interactive WASM32 integration.
See the [benchmark contract](bench/README.md) for qualification gates.

## One transition per tick

1. **`plan_tick`** freezes the host's `WorldView`, validates feedback against
   live executions and stages mandatory invalidations. Account for every
   feedback item, event, invalidation, due execution deadline, expiring lease
   and mandatory extension timeout before optional decisions.
2. **`run_batch`** evaluates eligible action-target pairs in read-only batches.
   Each worker writes its assigned proposals. Slices of heavy spatial or
   planning work from frame F can contribute results starting at F+1.
3. **`prepare_commit` / `publish_commit`** (or single-participant `commit_tick`) resolves
   channel and resource masks per agent, then global/entity/squad quotas in stable order.
   Multi-subsystem hosts inspect `Kernel::prepared_verdict` and `Kernel::prepared_exit`
   (or `HtnPlanner::resolve_step_commit_outcome`) after `prepare_commit`, validate and prepare
   every participating extension, and publish once. The host receives committed intent slots
   and events. Observational tracing (`TraceDetail`) and on-demand Stage 2 explainability
   (`krisix::explain`) leave that trajectory unchanged.

An unsuccessful transaction preserves the prior world and queued feedback.
A rejected action cannot advance a planner cursor or acquire a lease.
See [ADRs 0002–0007](docs/adr/README.md) for identity and timing semantics.

## History and portable state

The host or `reelback-core` owns one history ring. All seven runtimes expose
uniform snapshot lifecycles (infallible `alloc_snapshot`, `capture`,
`prepare_restore`, `publish_restore`, `restore`; lazy vs. `capture_with_digest`
on Core, Grid, FlowField, and Crowd; fail-closed `recycle` on CoW runtimes).
Restore follows the same joint publication barrier as commit. Opt-in
`krisix::reconcile` (`CallbackEpochTable` and non-blocking `EffectDeliveryReconciler`)
rebinds surviving executions, retires abandoned callbacks, and reconciles
`DeduplicatedEdge` / `DeferredUntilSettlement` effects strictly outside
simulation snapshots and BLAKE3 digests.

Wire v1 (`version = 1`, section `schema_version = 1`) carries `KRISIXBN`,
`KRISIXCP`, and `KRISIXDL` payloads across all sections (`v0.3.0` refreshes the
pre-1.0 Core & 16-table `DEBUG_SYMBOLS` layouts for dual-pool leases, group
blackboards, and shared cooldown groups; re-cook assets on upgrade).
`KRISIXBN` carries cooked `CookedBundle` assets (`CORE`, `SPATIAL_GRID`,
`HTN_DOMAIN`, `CROWD_CONFIG`, and optional 16-table `DEBUG_SYMBOLS`). `KRISIXCP`
carries portable full checkpoints (`CORE`, `SPATIAL_GRID`, `SPATIAL_GRAPH`,
`SPATIAL_EQS`, `HTN_PLANNER`, `HTN_PLANNER_SET`, `SPATIAL_FLOW_FIELD`, and
`CROWD_STATE`), and `KRISIXDL` carries sparse incremental Core and Tile-CoW
Grid deltas. A fixed header precedes a sorted section directory. Core checks
framing and core sections. Extensions own their payload validation, binding,
encoding and restore. Reject unknown required sections and bounds-check
optional sections before skipping them. Offline `krisix_cook::diff::diff_checkpoints`
reports structured field and bit-level differences across all checkpoint
sections. See [ADR-0008](docs/adr/0008-authoritative-state-and-wire-evolution.md)
and [ADR-0011](docs/adr/0011-flow-field-and-crowd-extension.md) for authoritative
state inventories and wire evolution rules.

## Release milestones

| Milestone | Exit evidence |
| --- | --- |
| M0–M5 (`v0.1.0`) | Five published crates (depth ≤ 2), independent scalar reference oracles, 5/5 cross-ISA parity, B1–B14 qualification, L5 playtester, 20k-tick soak, fuzzing, and WASM32 sandbox |
| `v0.2.0` | Refreshed Wire v1 layouts across all sections, 6-mode `QuotaKeying`, `InputSource::Slot` & `OnSlotCompare`, `explain` & `TraceDetail`, `reconcile`, hot-reload, per-layer spatial diffusion & dynamic graph weights, weighted multi-goal `FlowField` + `shift_origin`, local EQS generators & ranked reservations, HTN monitors & `HtnTraceSink`, Crowd stable transitions/cadence/summaries, declarative `serde` authoring, and 7-runtime snapshot symmetry |
| `v0.3.0` | Six-crate DAG (depth ≤ 2) adding Depth-1 `krisix-search` (Beam/Minimax/Expectimax + PV-safe TT `tree_search_with_tt_into` + `ActorAction<A>`), 24-byte flat `TargetKey::Positioned`, dual-pool atomic `QuotaBindings` & 8-mode `QuotaKeying` (`ByVantageCell`/`ByGroupAndVantageCell`), host-driven `SlotKey::Group`, `CooldownGroupId`, `CrowdGroupWeightOverlay`, Stage 2 Top-K reducer (`TopKSoftmax`, `TopKFallback`), `ActionWeightOverlay`, `DecisionSet` & `tick_agent`, immediate stateless EQS, multi-floor `GridCylinder`, `clear_layer` & true zero-CoW static grid layers, forward bounded `FlowField`/`TacticalGraphField::reachable_from_into`, `HtnPlanner::preview_plan_into`, 16-table `DEBUG_SYMBOLS`, paired 500-pair `krisix_eval`, and real `shootout` adapters (`emergent`, `bonsai-bt`) |

Release all six crates together after the [four release blockers](docs/adr/0010-independent-oracles-and-qualification.md)
are clear. Report unexecuted instruction sets as `Uncovered`.
