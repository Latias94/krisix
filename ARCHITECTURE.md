# Krisix architecture

Krisix is a pure-Rust game AI microkernel. The host owns the world, time,
workers, rollback history and effect delivery. The kernel decides which
executions may advance together across the core decision kernel, spatial
fields/EQS, bounded HTN planner, and offline Wire v1 cooker.

## Package ownership

Depth counts edges along the longest path inside the published DAG (≤ 2).

| Depth | Package | Internal dependencies | Owns |
| --- | --- | --- | --- |
| 0 | `krisix` | None | Identity, scores, stateless SIMD IAUS primitives, intents, host interfaces, snapshots, framing and the decision pipeline |
| 1 | `krisix-spatial` | Core | Masked 2.5D grids, sliced 2.5D reverse-Dijkstra `FlowField`, CSR tactical graphs, sliced EQS and reservation proposals |
| 1 | `krisix-htn` | Core | Fact projection contracts, bounded decomposition and plan continuations |
| 1 | `krisix-crowd` | Core | 10k–50k full-width cross-unit SIMD crowd AI with split alive/sleep bitmaps, 256-unit CoW pages, versioned ID index and F+1 regiment orders |
| 2 | `krisix-cook` | Core plus optional spatial, HTN and crowd | Authoring builders, multi-diagnostic compiler validation/lints, lowering, `CookedBundle` Wire v1 emission, debug symbols and structural checkpoint diffing |

The four runtimes share `verim` as an external numerical dependency.
The host projects committed spatial results into HTN facts and committed Core
regiment intents into `CrowdWorld` F+1 group orders. Extensions communicate
strictly through host inputs and core proposals, keeping all three depth-1
crates mutually independent.
The sixth workspace member, `krisix-oracle` (`publish = false`), owns
independent scalar specifications (`m1_ref`, `m2_ref`, `m3_ref`, `flow_ref`,
`crowd_ref`) and differential integration tests.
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
   channel and resource masks per agent, then global quotas in stable order. Multi-subsystem
   hosts inspect `Kernel::prepared_verdict` and `Kernel::prepared_exit` after `prepare_commit`,
   validate and prepare every participating extension, and publish once. The host receives
   committed intent slots and events. Observational tracing leaves that trajectory unchanged.

An unsuccessful transaction preserves the prior world and queued feedback.
A rejected action cannot advance a planner cursor or acquire a lease.
See [ADRs 0002–0007](docs/adr/README.md) for identity and timing semantics.

## History and portable state

The host or `reelback-core` owns one history ring. Hot `KrisixSnapshot`
slots use preallocated storage, while `ChunkedGridField`, `FlowField`, and
`CrowdWorld` use reference-counted copy-on-write snapshots (`capture()` for
microsecond local rollback, `capture_with_digest()` for audited snapshots).
Restore follows the same joint publication barrier as commit. Rebind surviving
executions and retire abandoned host callbacks. Canonical BLAKE3 digests cover
logical state independently of physical storage and callback registration epochs.

`KRISIXBN v1` carries cooked `CookedBundle` assets (`CORE`, `SPATIAL_GRID`,
`HTN_DOMAIN`, `CROWD_CONFIG`, and optional `DEBUG_SYMBOLS`). `KRISIXCP v1`
carries portable full checkpoints (`CORE`, `SPATIAL_GRID`, `SPATIAL_GRAPH`,
`SPATIAL_EQS`, `HTN_PLANNER`, `HTN_PLANNER_SET`, `SPATIAL_FLOW_FIELD`, and
`CROWD_STATE`), and `KRISIXDL v1` carries sparse incremental Core and Tile-CoW
Grid deltas. A fixed header precedes a sorted section directory. Core checks
framing and core sections. Extensions own their payload validation, binding,
encoding and restore. Reject unknown required sections and bounds-check
optional sections before skipping them. Offline `krisix_cook::diff::diff_checkpoints`
reports structured field and bit-level differences across all checkpoint
sections. The [authoritative state inventory and Wire v1 format](docs/adr/0008-authoritative-state-and-wire-evolution.md)
and [FlowField and Crowd extension design](docs/adr/0011-flow-field-and-crowd-extension.md)
are frozen with checked-in compatibility fixtures for `v0.1.0`.

## Path to v0.1.0

| Internal milestone | Exit evidence |
| --- | --- |
| M0 contracts | Five workspace members, ten decisions, boundary checks, framing and independent reference tests |
| M1 core | 10k-agent reference agreement, mandatory admission, zero hot allocation, 1–8 frame replay, branch identity and 1–16 worker parity |
| M2 spatial | Scalar field agreement, wall and origin invariants, slice equivalence and joint rollback |
| M3 HTN | Exhaustive small-domain agreement, bounded resumption, rejection isolation and four headless arenas |
| M4 wire and cook | Builder and asset equivalence, compatibility fixtures, cross-ISA restore and malformed-input coverage |
| M5 qualification | B1–B14, D1–D11, soak and cache reports, handwritten shootout baselines, browser WASM and host ECS demos, independent consumption of each package |

Release all five crates together after the [four release blockers](docs/adr/0010-independent-oracles-and-qualification.md)
are clear. Report unexecuted instruction sets as `Uncovered`.
