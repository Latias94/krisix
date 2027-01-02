# Krisix Host Integration Guide

[English](host-integration.md) | [简体中文](host-integration.zh-CN.md)

This guide walks through integrating `krisix`, `krisix-spatial`, `krisix-htn`, `krisix-crowd`, `krisix-search`, and `krisix-cook` into a game engine, authoritative server, or rollback simulation host. It follows the order you wire a real integration—from choosing crates and cooking assets to running the canonical frame loop, rollback rings, ECS adapters, throughput tuning, and desync debugging.

## Contents

1. [Architecture, Ownership & Integration Tiers](#1-architecture-ownership--integration-tiers)
2. [Asset Pipeline, Declarative Authoring & Hot-Reload](#2-asset-pipeline-declarative-authoring--hot-reload)
3. [Runtime Construction, Capacity Sizing & `#![no_std]` vs `alloc`](#3-runtime-construction-capacity-sizing--no_std-vs-alloc)
4. [Determinism, Multi-Threading & Canonical Frame Lifecycle](#4-determinism-multi-threading--canonical-frame-lifecycle)
5. [Rollback Rings, Callback Retirement & `EffectDelivery`](#5-rollback-rings-callback-retirement--effectdelivery)
6. [Engine Integration Blueprints (ECS / Bevy & Tiered Mass Battles)](#6-engine-integration-blueprints-ecs--bevy--tiered-mass-battles)
7. [High-Throughput & LOD Tuning](#7-high-throughput--lod-tuning)
8. [Portable Checkpoints (`KRISIXCP` / `KRISIXDL`), Cross-ISA Relay & Desync Debugging](#8-portable-checkpoints-krisixcp--krisixdl-cross-isa-relay--desync-debugging)
9. [Production Pre-Flight Checklist](#9-production-pre-flight-checklist)

---

## 1. Architecture, Ownership & Integration Tiers

Krisix is a **decision microkernel**, not a game engine or ECS framework. All five runtime crates (`krisix`, `krisix-spatial`, `krisix-htn`, `krisix-crowd`, `krisix-search`) are `#![no_std]`, `#![forbid(unsafe_code)]`, have empty default features, spawn zero threads, and allocate zero heap memory on hot paths once constructed.

### Responsibility Boundary

| Responsibility | Owner | Notes |
| --- | --- | --- |
| World state, transforms, physics, animation, ECS components | **Host** | Exposed read-only via `WorldView` / `CrowdWorldView` during `plan_tick` and `run_batch`. |
| Thread pool, job scheduler, async I/O, networking | **Host** | Host fans out disjoint `worker_range` slices across `1..=16` threads. |
| Rollback history ring (`reelback-core` or custom) | **Host** | Host owns preallocated snapshot rings and drives joint `prepare_restore -> publish_restore`. |
| Side effects (damage, VFX, audio, RPCs, entity spawns) | **Host** | Driven from committed `IntentSlot`s / `IntentEvent`s via `krisix::reconcile` or custom ledgers. |
| Target-paired IAUS scoring, channel/resource masks, quota leases | **`krisix`** | Single-commit 7-stage deterministic pipeline with canonical BLAKE3 digests. |
| 2.5D influence grids, 2.5D `FlowField`, CSR tactical graphs, sliced EQS | **`krisix-spatial`** | Depth-1 extension; F+1 visibility; refcounted Tile-CoW snapshots. |
| Bounded total-order HTN planning | **`krisix-htn`** | Depth-1 extension; flat undo stack; F+1 visibility; rejection isolation. |
| 10k–50k full-width cross-unit SIMD crowds & F+1 regiment orders | **`krisix-crowd`** | Depth-1 extension; split alive/sleep bitmaps + 256-unit CoW pages (zero page copy on casualties). |
| Bounded tactical lookahead (Beam, Minimax/Alpha-Beta, Expectimax) | **`krisix-search`** | Depth-1 extension; iterative caller-buffered search over signed fixed-point `SearchScore` & `Chance` outcomes. |
| Offline authoring, multi-diagnostic validation/lints, bundles, symbols, checkpoint diffs | **`krisix-cook`** | Depth-2 offline/tool crate; `serde` is isolated here. |

### Choosing Your Integration Tier

| Scenario | Recommended Crates | Typical Scale |
| --- | --- | --- |
| Turn-based tactical RPG, action enemies, arena bots | `krisix` + `krisix-spatial` (+ `krisix-search` for multi-AP lookahead, `krisix-cook` offline) | 10–2,000 agents |
| Squad tactics, stealth, RTS micro with cover & multi-step plans | `krisix` + `krisix-spatial` + `krisix-htn` | 50–1,000 tactical agents + spatial fields |
| Mass battles (*Total War* / *Supreme Commander* scale) | `Kernel` commanders + `FlowField` + `CrowdWorld` soldiers (+ `krisix-htn` as needed) | 40–400 regiments + 10,000–50,000+ soldiers |

### Stable vs. Transient Identifiers

- **Keep across ticks, callbacks, and snapshots**: `AgentId`, `GroupId`, `PhaseSlot`, `ActionId`, `ChannelId`, `ScopeId`, `PoolId`, `SlotKey`, `TargetKey`, `ActivationId`, `ExecutionId`, `lease_id: u64`, `EffectId`, `EqsQueryId`, `CrowdUnitId`, `CrowdGroup`.
- **Discard after every batch**: `AgentIdx` and `TickPlan` work indices are physical indices for one tick only. Never store `AgentIdx` in ECS components, async callbacks, or checkpoints.
- **Always pair `(ActionId, TargetKey)`**: Krisix treats an action and its concrete target as one logical unit for hysteresis, preemption, and execution identity.

---

## 2. Asset Pipeline, Declarative Authoring & Hot-Reload

Author assets offline (in a build script, CLI tool, or editor) using either imperative builders (`BrainBuilder`, `HtnDomainBuilder`, `CrowdConfigBuilder`) or declarative `serde` documents (`authoring::BundleDocument` with the `serde` feature on `krisix-cook`). Run diagnostics, cross-validate all attached extensions, cook into one Wire v1 `KRISIXBN` bundle, and decode in a single pass at runtime:

```rust
use krisix::prelude::*;
use krisix_cook::prelude::*;
use krisix_htn::prelude::*;
use krisix_spatial::prelude::*;

// 1. Offline validation and bundling (or `BundleDocument::compile()` with `serde`):
let extras = BundleExtras::new()
    .with_spatial_grid(&grid_cfg)
    .with_htn_domain(&built_htn)
    // Strip symbols in shipping builds (`false`) to minimize asset size:
    .with_symbols(cfg!(debug_assertions));

let diagnostics = diagnose_bundle(&built_brain, &extras);
assert!(!diagnostics.has_errors());
let cooked = cook_bundle(&built_brain, extras)?;

// 2. Runtime single-pass loading (use `WireLimits::DEFAULT` or a host budget such as 16 MiB):
let decoded = decode_bundle(
    cooked.as_bytes(),
    &WireLimits::DEFAULT,
    DecodeOptions::new().with_spatial(FieldLayoutSkew(0), tile_pool_pages),
)?;
```

### Asset Contracts

- **Declarative `serde` authoring**: Deserialize `authoring::BundleDocument` from JSON, RON, or TOML and call `doc.compile()`. It executes the exact same builders, `diagnose_bundle`, and `cook_bundle` passes. Scopes, actions, slots, facts, tasks, and archetypes link by name (including forward references), while numeric IDs remain compiler-assigned and runtime crates stay `serde`-free.
- **Cross-asset HTN validation**: Both `cook_bundle` and `decode_bundle` verify that every HTN primitive `ActionId` exists in `BuiltBrain`, targeted actions supply a valid `TargetKey` or `FactKind::Target` fact, and untargeted actions omit stray targets. For slot-keyed (`QuotaKeying::ByTargetSlot` / `ByGroupAndSlot`) and vantage-keyed (`ByVantageCell` / `ByGroupAndVantageCell`) quota pools, dynamic target facts must default to compatible target kinds or `TargetKey::None` (and every `Set` / `CopyFact` effect obeys the same constraint). Populate a concrete target before proposing; `propose_current_step` rejects `TargetKey::None`, and `Kernel::push_external_proposal` enforces full multi-pool target compatibility.
- **`O(1)` cloning and ownership handoff**: `CompiledBrain`, `CompiledDomain`, and `CompiledCrowdConfig` back owned tables with `Arc<[T]>`, and `DecodedBundle.symbols` is `Option<Arc<DebugSymbolTable>>`, so `DecodedBundle::clone()` is `O(1)` across every field. When cooking in-process, move tables cleanly into `Arc::new(...)` via `BuiltHtnDomain::into_domain()` and `BuiltCrowdConfig::into_config()` for `new_shared` runtimes.
- **Core-only & `#![no_std]` decoding**: For Core-only bundles without `krisix-cook`, call `krisix::wire_codec::decode_brain_envelope_owned`. In pure `#![no_std]` environments, decode checkpoints directly into caller-owned buffers via `EnvelopeView::parse_with_support` and the decoders in Section 8.
- **16-table debug symbols**: Keep `DEBUG_SYMBOLS` in development and staging builds to hydrate `TraceEvent`, `IntentSlot`, `IntentEvent`, group slots, cooldown groups, and structural checkpoint diffs via `DebugSymbolTable::{hydrate_trace, hydrate_intent_slot, hydrate_intent_event}`. Names never enter simulation digests.

### Live Parameter Hot-Reload

Compare an old and new asset with `classify_brain_compatibility` (or `classify_bundle_compatibility` for bundles) before reloading between ticks. `ParametersOnly` changes—curves, weights, hysteresis, cooldowns, priorities, and quota capacities—reload atomically while preserving live slot values; incompatible live executions, over-capacity pools, or leases exceeding a tightened `quota_lease_ticks` window fail closed with `KrisixError::InvalidBrain` and zero state mutation:

```rust
match classify_brain_compatibility(kernel.brain(), &new_brain) {
    AssetCompatibility::Unchanged | AssetCompatibility::SymbolsOnly => {
        // Keep running; optionally swap the host-side Arc<DebugSymbolTable>.
    }
    AssetCompatibility::ParametersOnly => {
        kernel.try_hot_reload_brain(Arc::new(new_brain))?;
    }
    AssetCompatibility::RebuildRequired => {
        // Rebuild Kernel from the new CompiledBrain at a clean boundary.
    }
}
```

---

## 3. Runtime Construction, Capacity Sizing & `#![no_std]` vs `alloc`

Every runtime reserves all storage up front. Capacity exhaustion always returns a typed error and leaves authoritative state untouched. All `'static` owned runtimes, compiled assets, snapshots, and batch outputs are `Send + Sync + 'static` for direct storage in multi-threaded ECS resources.

### 7-Runtime Construction Matrix

| Runtime | Owned / Shared (`alloc`) | Borrowed (`#![no_std]`) | Buffer Sizing Helper | Snapshot Alloc (`alloc`) |
| --- | --- | --- | --- | --- |
| `Kernel` | `new_owned` / `new_shared(Arc<CompiledBrain>, ..)` | `from_buffers` | `KernelRequirements::compute(&brain, cfg)?` | `kernel.alloc_snapshot()` |
| `ChunkedGridField` | `new_owned(cfg)` | `from_buffers` | `grid_cfg.requirements()?` | `grid.alloc_snapshot()` |
| `FlowField` | `new_owned(cfg)` | `from_buffers` | `flow_cfg.requirements()?` | `flow.alloc_snapshot()` |
| `TacticalGraphField` | `new_owned(cfg, ..)` | `from_buffers` | `graph_cfg.requirements()?` | `graph.alloc_snapshot()` |
| `EqsPool` | `new_owned(max_queries, max_top_k)` | `from_buffers` | `EqsRequirements::compute(max_queries, max_top_k)?` | `eqs.alloc_snapshot()` |
| `HtnPlanner` | `new_owned` / `new_shared(Arc<CompiledDomain>, ..)` | `from_buffers` | `PlannerRequirements::compute(&domain, limits)?` | `planner.alloc_snapshot()` |
| `CrowdWorld` | `new_owned` / `new_shared(Arc<CompiledCrowdConfig>, ..)` | `from_buffers` | `CrowdWorldConfig::{scratch_len, cadence_capacity}` | `crowd.alloc_snapshot()` |

> All seven runtimes expose infallible `alloc_snapshot()` on both owned and borrowed (`from_buffers`) instances when `alloc` is enabled. For `HtnPlanner::from_buffers`, `PlannerRequirements::monitor_slots` sizes the `working_monitors`, `staged_monitors`, and `active_monitors` slices.

### `KernelConfig` and ADR-0004 `MandatoryLimits`

Start from `KernelConfig::for_brain(&brain, max_agents, max_leases)`, then size `MandatoryLimits` for the worst-case simultaneous mandatory burst across all live agents (including sleeping agents):

```text
MandatoryCapacity >=
    max_feedback
  + max_events_and_invalidations
  + max_due_deadlines
  + max_expiring_leases
  + max_extension_mandatory
```

- Mandatory work is always admitted **before** spending the optional cadence budget.
- Check queue pushes and `plan_tick` for `KrisixError::MandatoryOverload`. Failed admission preserves previously queued inputs so the host can retry or shed load cleanly.
- Monitor all five queue watermarks before `plan_tick` via `pending_feedback_len()`, `pending_events_len()`, `pending_invalidations_len()`, `pending_extension_mandatory_len()`, and `pending_external_proposals_len()`.

### CoW Page-Pool Sizing (`Grid`, `FlowField`, `CrowdWorld`)

- **`ChunkedGridField` and `FlowField`**: `cfg.min_tile_pool_pages()?` covers one live front/back buffer pair. Reserve one extra pair per retained rollback snapshot if every tile may change between captures (unchanged tiles share pages copy-on-write):

  ```rust
  cfg.tile_pool_pages = cfg.min_tile_pool_pages()? * (rollback_ring_slots + 1);
  ```

- **`CrowdWorld`**: `CrowdWorldConfig::new(max_units, max_group_orders, rollback_ring_slots)` reserves worst-case 256-unit page and index pool headroom across the ring. Adjust `page_pool_slots` and `index_pool_slots` directly if you want tighter memory bounds.

---

## 4. Determinism, Multi-Threading & Canonical Frame Lifecycle

### Floating-Point Determinism & Worker Fan-Out

Cross-ISA bit-exact parity (`Scalar4`, `Sse2`, `Avx2`, `Neon`, `Wasm128`) rests on two rules:

1. **Scope `DeterministicFpGuard` on every participating thread.**
   Any thread calling `Kernel` (`plan_tick`, `run_batch`, `prepare_commit`, `publish_commit`, `tick_all`, `capture*`, `restore`, `explain_agent_scoring*`), `ChunkedGridField` (`step_slice`, `commit`, `capture*`, `restore`), `FlowField` (`step_slice`, `commit`), `TacticalGraphField::step_slice`, or `CrowdWorld` (`run_batch`, `tick_all`, `capture*`, `restore`) must hold an active guard:

   ```rust
   use krisix::prelude::*;
   use verim::fp_guard::DeterministicFpGuard;

   // Main simulation thread:
   let _fp = DeterministicFpGuard::enter();

   // Preallocate one reusable BatchOutput per worker at startup (zero hot-loop allocs):
   let plan = kernel.plan_tick(&world, tick, optional_budget, digests.is_some())?;
   let num_workers = batches.len();

   // Inside your job system / rayon::scope:
   // batches.par_iter_mut().enumerate().try_for_each(|(worker_idx, batch)| {
   //     let _fp = DeterministicFpGuard::enter();
   //     batch.clear(trace_enabled);
   //     let range = plan.worker_range(worker_idx, num_workers);
   //     kernel.run_batch(&plan, range, &world, SimdMode::Auto, ScoringMode::Pruned, batch)
   // })?;
   ```

2. **Worker-count and merge-order independence.**
   `plan.worker_range(worker_idx, num_workers)` partitions `0..plan.work_count` into contiguous, disjoint ranges (`1..=16` workers). `prepare_commit` validates complete coverage with zero gaps or overlaps regardless of slice order, so 1 worker on one peer and 8 workers on another produce bit-identical intents and BLAKE3 digests. The exact same contract applies to `CrowdWorld::plan_tick -> run_batch -> prepare_commit / publish_commit`.

> **`ScoringMode::Pruned` vs `Exhaustive`**: Pruning can skip axis reads on dominated actions and therefore skip errors on unread axes. Validate host inputs before scoring or run `ScoringMode::Exhaustive` in test suites; with valid inputs both modes select the exact same winner.

### Canonical Frame Lifecycle (Tick `t`)

Heavy spatial, flow, EQS, HTN, and crowd projections follow **F+1 visibility**: work finished during tick `t - 1` publishes at the start of tick `t`, eliminating intra-frame execution-order sensitivity. Capture a clean joint anchor at tick 0 before accepting player or network inputs.

1. **Publish completed F+1 spatial and flow work first.** Prepare every participating spatial field before publishing any of them. A completed pass becomes visible only when `t` exceeds its completion tick; front mutations (`set_wall`, `splat_stamp_ex`, `shift_origin`, `set_origin`, `set_edge_weight`) invalidate staged passes and advance `FieldRevision`.

   ```rust
   if tick.0 > 0 {
       let pg = grid.prepare_commit(tick)?;
       let pgraph = graph.prepare_commit(tick)?;
       let pflow = flow.prepare_commit(tick)?;
       grid.publish_commit(pg);
       graph.publish_commit(pgraph);
       flow.publish_commit(pflow);
   }
   ```

2. **Apply ordered mutations and freeze observations.** Apply deterministic user/network mutations before autonomous stamps (prefer atomic `set_walls_batch`, `set_cells_batch`, `splat_stamps_ex_batch`, `set_traversal_costs_batch`, or `shift_origin` / `set_origin`). Sample spatial fields (`grid.sample`, `grid.top_k_into`, `flow.sample_flow`, `flow.sample_direction_smooth`, `graph.sample_node`) into the frozen `WorldView`, project HTN world facts atomically with `planner.set_facts(&updates)?` (inspect `FactChangeReport` for executing-monitor invalidations or `facts_dirty_since_plan()`), and enqueue feedback, events, and invalidations in sorted `AgentId` order.

3. **Advance sliced EQS & HTN and submit external proposals.** Step `eqs.step_queries_on_grid` / `step_queries_on_graph` (or `step_queries_budgeted` with dual candidate and probe budgets) and `planner.step_plan` (or `step_plan_traced`). Forward returned wakeups to `kernel.push_extension_mandatory`.
   - For **ranked single-tick EQS fallback** (e.g., if cover slot #1 is taken, fall back to #2 in the same commit), verify `eqs.status_at_stamp(query_id, tick, source_stamp) == Some(EqsStatus::Ready)` and submit the ranked prefix via `reservation_proposals_into` + `kernel.push_external_proposals`:

     ```rust
     let mut proposals = [ActionProposal::default(); 3];
     let action_def = brain.action(cover_action).unwrap();
     let pool_def = brain.quota_pool(action_def.quota_pool.unwrap()).unwrap();
     let incumbent = kernel.active_execution(agent, action_def.channel);
     let n = reservation_proposals_into(
         &eqs,
         query_id,
         tick,
         graph.source_stamp(),
         agent,
         action_def,
         pool_def.keying,
         |t| incumbent.is_some_and(|e| e.action == cover_action && e.target == t),
         |t| world.is_cover_still_unblocked(t),
         proposals.len(),
         &mut proposals,
     )?;
     kernel.push_external_proposals(&proposals[..n])?;
     ```

   - For **HTN execution**, submit the current primitive step and record `proposed_step` only after Core accepts it:

     ```rust
     let mut proposed_step = None;
     if let Some(step) = planner.current_step()
         && !planner.is_active_step_in_flight()
         && let Some(action_def) = brain.action(step.action)
         && let Some(proposal) = planner.propose_current_step(action_def, UtilityValue::ONE, false)?
     {
         kernel.push_external_proposal(proposal)?;
         proposed_step = Some(step);
     }
     ```

4. **Evaluate Core (and Crowd) and execute the Joint Commit Barrier.** Run `plan_tick -> run_batch` across workers. Resolve HTN outcomes in one call via `planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed_step)?`—it checks both `kernel.prepared_verdict` (`verdict.is_accepted()` + exact `(action, target)` match) for newly proposed steps and `kernel.prepared_exit` (completion, `max_duration_ticks`, `quota_lease_ticks`, host invalidation, scope transition, and same-/cross-channel `ResourceMask` preemption) for in-flight steps. **Prepare every participant before calling `publish_commit` on any of them:**

   ```rust
   let prepared_k = kernel.prepare_commit(&plan, &batches)?;
   let outcome = planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed_step)?;
   let prepared_h = planner.prepare_commit(tick, outcome)?;
   let prepared_c = crowd.prepare_commit(&crowd_plan, &crowd_batches)?;

   let report = kernel.publish_commit(prepared_k, &mut trace, digests.as_mut());
   planner.publish_commit(prepared_h);
   let crowd_report = crowd.publish_commit(prepared_c, &crowd_batches);
   ```

5. **Apply intents, project F+1 orders, and stage next-tick slices.** Reconcile `kernel.committed_slots()`, `kernel.committed_events()`, and `crowd_batch.transitions()`, then advance deterministic movement and gameplay state. Project committed commander intents to `CrowdWorld::set_group_orders` (and `set_group_cadence`) for tick `t + 1`. Stage `grid.step_slice`, `graph.step_slice`, and `flow.step_slice` with deterministic work budgets (use `u32::MAX` for full-pass single-tick `EveryTick` grids). Capture the clean `t + 1` rollback anchor before accepting new edits.

> **Failure recovery**: Discard unused prepared tokens if any `prepare_commit` fails. Because Core retains queued inputs on failed preparation while earlier step-1/2 spatial work may already have mutated fields, a full tick retry should restore **all** participants and host state from the clean tick anchor before replaying inputs.

---

## 5. Rollback Rings, Callback Retirement & `EffectDelivery`

### Hot CoW Snapshot Rings & Uniform Recycling

Preallocate a ring of `R` snapshot bundles at startup via each runtime's infallible `alloc_snapshot()`. All seven runtimes expose symmetric `capture`, `prepare_restore`, `publish_restore`, and single-participant `restore`:

- **Hot ring (`capture`) vs. audited snapshots (`capture_with_digest`)**: `Kernel`, `ChunkedGridField`, `FlowField`, and `CrowdWorld` skip BLAKE3 hashing in `capture(&mut slot)?` (`canonical_digest()` is `None`; CoW restores run in microseconds). Call `capture_with_digest(&mut slot)?` only when you need an audited digest (Wire v1 `KRISIXDL` delta bases, cross-ISA checks, or debug verification).
- **Recycle CoW snapshots before dropping**: Call fail-closed `grid.recycle(&mut slot.grid)?`, `flow.recycle(&mut slot.flow)?`, and `crowd.recycle(&mut slot.crowd)?` when retiring a ring slot (re-capturing into an already-bound slot from the same pool also recycles its old page references). Non-CoW snapshots (`KrisixSnapshot`, `GraphSnapshot`, `EqsSnapshot`, `HtnSnapshot`) expose `mark_recycled()` to clear metadata.

### Joint Restore Barrier

When rewinding to `restore_tick` (the first tick that will be replayed), validate and prepare **every** participant first, then publish atomically and notify `krisix::reconcile` helpers inside the publish barrier. Both `CallbackEpochTable` and `EffectDeliveryReconciler` are `#![no_std]` and stay strictly outside simulation snapshots and BLAKE3 digests:

```rust
// 1. Validate & prepare EVERY participant before mutating any state:
let pk = kernel.prepare_restore(&slot.core)?;
let pg = grid.prepare_restore(&slot.grid)?;
let pf = flow.prepare_restore(&slot.flow)?;
let pgraph = graph.prepare_restore(&slot.graph)?;
let pe = eqs.prepare_restore(&slot.eqs)?;
// Bind in-flight steps to the exact Core execution, action and target at the rollback point.
let ph = planner.prepare_restore_with_kernel(&slot.htn, &pk)?;
let pc = crowd.prepare_restore(&slot.crowd)?;

// 2. Publish atomically, retire abandoned-branch callbacks, and trim
//    speculative deferred effects (delivered DeduplicatedEdge IDs stay in ledger):
kernel.publish_restore(pk);
grid.publish_restore(pg);
flow.publish_restore(pf);
graph.publish_restore(pgraph);
eqs.publish_restore(pe);
planner.publish_restore(ph);
crowd.publish_restore(pc);
callbacks.on_restore(restore_tick, |key| kernel.validate_feedback(key).is_ok())?;
reconciler.on_rollback(restore_tick);
```

### Retiring Abandoned-Branch Callbacks (`CallbackEpochTable`)

Rewinding from tick 15 to tick 10 restores the kernel's monotonic `activation_id` and `execution_id` counters. A task launched at tick 12 on the abandoned branch and a new execution spawned during replay can produce the **exact same `FeedbackKey`**. Rebinding late async callbacks by key alone would let an abandoned task settle the replayed execution.

1. When launching an async task (animation montage, path request, ability cast), call `callbacks.register(origin_tick, key)?` and pass only its monotonic `RegistrationId` to the async task.
2. Inside the joint restore barrier (only after every `prepare_restore` succeeds), call `callbacks.on_restore(restore_tick, |key| kernel.validate_feedback(key).is_ok())?`. This advances `HostBranchEpoch`, keeps only surviving `origin_tick < restore_tick` entries, and retires every abandoned handle immediately (see [ADR-0006](adr/0006-rollback-feedback-and-effect-delivery.md)).
3. When the callback completes, call `callbacks.admit_into(registration_id, status, &mut kernel)?`. It verifies both the branch epoch and live execution identity, enqueues `ActionFeedback`, and closes terminal registrations automatically (keeping them retryable on `MandatoryOverload`).

### Handling All Three `EffectDelivery` Policies (`EffectDeliveryReconciler`)

Feed each committed tick into `reconciler.ingest_tick(...)` and flush confirmed authoritative writes when netcode advances `confirmed_tick`:

```rust
let rec_report = reconciler.ingest_tick(tick, kernel.committed_events(), |slot, effect_id| {
    host.play_one_shot_vfx_and_audio(slot, effect_id);
});
debug_assert_eq!(rec_report.overflowed_deferred, 0);

if let Some(confirmed_tick) = netcode.confirmed_tick() {
    reconciler.advance_settlement(confirmed_tick, |origin_tick, slot| {
        host.apply_authoritative_settled_effect(origin_tick, slot);
    })?;
}
```

| `EffectDelivery` | Recommended Host Strategy | Examples |
| --- | --- | --- |
| `Continuous` | Each tick, iterate `kernel.committed_continuous_slots()` (or filter `committed_slots()`). Apply once per slot, including the entry tick. | Steering target, aim pose, looping locomotion state, shield-up flag. |
| `DeduplicatedEdge` | Deduplicated by `EffectDeliveryReconciler::ingest_tick` with a bounded ledger and explicit `EdgeOverflowPolicy::{EvictOldest, SuppressNew}`; `advance_settlement` prunes settled IDs. | Muzzle flash, hit-confirm SFX, one-shot projectile VFX, floating popups. |
| `DeferredUntilSettlement` | Queued by `ingest_tick`, trimmed by `on_rollback(restore_tick)`, and flushed in `(tick, publication)` order by `advance_settlement(settled_tick, ...)`. Size `deferred_cap` for the worst-case unsettled window (`overflowed_deferred == 0`) or persist pending items externally with idempotent writes. | Authoritative economy writes, achievements, telemetry, external RPCs. |

> **Never couple delivery-ledger capacity into simulation admission**: A `DeduplicatedEdge` ledger and its confirmation watermark are **host-local presentation state**. `EffectDeliveryReconciler::ingest_tick` is non-blocking (reporting overflow counts in `ReconcileTickReport` without ever failing `publish_commit`) so peers with different confirmation latency never diverge. Use `kernel.intent_digest()` or `snap.intent_digest()` (identical to `StageId::IntentPublication`) to verify canonical pre-filter intents independently of delivery filtering.

---

## 6. Engine Integration Blueprints (ECS / Bevy & Tiered Mass Battles)

### Single-Component ECS / Bevy Adapter

Krisix omits engine-specific dependencies so the same core works in Bevy, custom C++/Rust engines, macroquad, or Godot GDExtension. In Bevy, store `'static` `Arc`-shared runtimes inside a `Resource` and attach a minimal `Copy` component to AI entities:

```rust
use std::sync::Arc;
use bevy::prelude::*;
use krisix::prelude::*;

#[derive(Component, Clone, Copy)]
pub struct KrisixAgent {
    pub id: AgentId,
    pub phase: PhaseSlot,
}

#[derive(Resource)]
pub struct AiRuntime {
    // `'static` ownership via `Arc<CompiledBrain<'static>>` and `Kernel::new_shared`
    // (no `Box::leak`; drop `AiRuntime` to release level memory cleanly).
    pub brain: Arc<CompiledBrain<'static>>,
    pub kernel: Kernel<'static, 'static>,
    pub batch: BatchOutput<'static>,
    pub tick: u64,
    pub trace_enabled: bool,
}

// Per-agent HTN planners can similarly use `HtnPlanner::new_shared(Arc::clone(&domain), ...)`
// directly inside a `'static` ECS Component or table.
//
// Recommended FixedUpdate system order:
// 1. `sync_krisix_spawn_despawn`: sort newly added/removed `KrisixAgent`s by `AgentId`
//    (never rely on ECS archetype or HashMap iteration order).
// 2. `publish_spatial_and_build_view`: publish prior-tick spatial fields, then project
//    positions, health, candidates, and spatial samples into a sorted read-only `WorldView`.
// 3. `step_krisix_runtimes`: enter `DeterministicFpGuard`, step extensions, run
//    `plan_tick -> run_batch -> prepare_commit -> publish_commit`.
// 4. `apply_intents_and_stage_spatial`: reconcile committed intents into ECS components,
//    advance deterministic movement, then stage next-tick `step_slice` work.
```

> **Deterministic despawn pairing**: Whenever despawning an agent, pair `kernel.despawn_agent(id)?` (or atomic `despawn_agents`) with `eqs.cancel_agent_queries(id)` **and** retire/drop that agent's `HtnPlanner` (if any) before stepping queries or reusing `id`. Cancelling EQS queries prevents stale wakeups, and retiring the planner prevents a dangling in-flight `FeedbackKey` (which would cause `resolve_step_commit_outcome` to return `HtnError::InvalidSettlement`).

### Tiered Mass Battles (10,000–50,000+ Units)

Do **not** register 50,000 individual soldiers as `Kernel` agents—each `Kernel` agent carries multi-channel state, cooldowns, blackboards, quota leases, and full-copy rollback snapshots (`~55–150 MB` at 50k agents), and untargeted soldier actions leave horizontal target-SIMD lanes idle. Instead, mirror the hierarchical command model used in *Total War* and *Supreme Commander*:

| Battlefield Tier | Cardinality | Krisix Mapping |
| --- | --- | --- |
| **Army / Theater Commander** | 2–8 armies | `HtnPlanner` + dynamic-weight `TacticalGraphField` + `EqsPool` (0.2–2 Hz strategic orders) |
| **Regiments & Heroes** | 40–400 regiments (`200 × 250 = 50,000` soldiers) | `Kernel` agents with Target-Paired IAUS, `ResourceMask` formation locks, dual-pool 8-mode `QuotaKeying`, host-driven `SlotKey::Group` blackboards, `CooldownGroupId` shared skill cooldowns, dynamic `set_agent_cadence` LOD, and crowd feedback histograms (`action_counts_into` / `group_summaries_into`) |
| **Influence & Siege Navigation** | `256 × 256 × 4` grid + `256 × 256 × 2` flow | `ChunkedGridField` (`with_layer_diffusion`, true zero-CoW static layers, `visit_region` / `top_k_into`, `splat_stamp_ex`) + weighted multi-goal `FlowField` (`set_weighted_goal`, `shift_origin` / `set_origin`, `sample_direction_smooth`, forward `reachable_from_into`) |
| **Mass Individual Soldiers** | 10,000–50,000+ soldiers | `CrowdWorld` evaluating contiguous `(archetype, group)` runs with full-width cross-unit SIMD, per-group `CrowdGroupCadence`, `CrowdGroupWeightOverlay` stance biases, and stable `out.transitions()` streams |

Key mass-battle practices (see [`crates/krisix-crowd/examples/crowd_50k_regiments.rs`](../crates/krisix-crowd/examples/crowd_50k_regiments.rs)):

1. **Contiguous regiment spawning**: Spawn soldiers of the same regiment together so 256-unit `CrowdPage`s form dense homogeneous `(archetype, group)` SIMD runs.
2. **Joint publish before F+1 order projection**: Prepare and publish `Kernel`, `FlowField`, and `CrowdWorld` together for tick `F` (never mutate `CrowdWorld` orders or cadence between `prepare_commit` and `publish_commit`). Only *after* tick `F` publishes, project committed commander intents via `CrowdWorld::set_group_orders` and read `action_counts_into` / `group_summaries_into` back into tick `F+1` regiment observations.
3. **Zero-copy casualties & LOD**: Use `CrowdWorld::despawn_units` for volley casualties and `set_group_sleep` / `set_units_sleep` for distant regiments—both modify only top-level `alive_bits` / `sleep_bits` with **zero** `CrowdPage` CoW copies.

---

## 7. High-Throughput & LOD Tuning

Once your frame loop is functionally green, apply these optional optimizations without breaking cross-ISA determinism:

1. **Batch `WorldView` reads (`read_input_batch` & `spatial_probe_batch`)**:
   Amortize ECS/table lookups once per SIMD chunk (`4` lanes on `Scalar4`/`Sse2`/`Neon`/`Wasm128`, `8` lanes on `Avx2`). Return `Err(KrisixError::CapacityExceeded)` when `out.len() < targets.len()`. Krisix validates `[0.0, 1.0]` finiteness and canonicalizes `-0.0`/subnormals in SIMD automatically. Every written `out[i]` must match `read_input(agent, targets[i], input)` bit-for-bit regardless of `targets.len()` (avoid hardware FMA or non-IEEE approximations). `spatial_probe_batch` runs only when all lanes in a chunk survive earlier axes; once pruned, Krisix falls back to per-lane `spatial_probe` so pruned targets never pay for raycasts.

   ```rust
   impl WorldView for FastWorld {
       fn read_input(
           &self,
           agent: AgentId,
           target: TargetKey,
           input: InputKey,
       ) -> Result<NormalizedScore, KrisixError> {
           NormalizedScore::try_new(self.eval_axis(agent, target, input))
       }

       fn read_input_batch(
           &self,
           agent: AgentId,
           targets: &[TargetKey],
           input: InputKey,
           out: &mut [f32],
       ) -> Result<(), KrisixError> {
           if out.len() < targets.len() {
               return Err(KrisixError::CapacityExceeded);
           }
           let state = self.lookup_agent(agent)?;
           for (dst, &target) in out[..targets.len()].iter_mut().zip(targets) {
               *dst = self.eval_axis_with_state(state, target, input);
           }
           Ok(())
       }
   }
   ```

2. **Stream procedural candidates (`WorldView::gather_candidates_into`)**:
   Avoid staging temporary `Vec<TargetKey>` buffers for spatial or filtered ECS queries by implementing `gather_candidates_into(agent, action, cursor, out) -> Result<CandidatePage, KrisixError>` (`cursor = 0`, strictly increasing `next: Some(next_cursor)`, terminating with `next: None`). Both `run_batch` and `explain_agent_scoring_into` consume pages in identical deterministic order.
3. **Offline action ordering (`BrainBuilder::optimize_scope_action_order`)**:
   Call `builder.optimize_scope_action_order()` before `builder.build()?` to sort each scope's action list by `(channel ASC, weight DESC, incumbent_ceiling DESC, priority DESC, ActionId ASC)`. Strong lower bounds prune dominated actions before `gather_candidates`, and contiguous channels avoid rescanning inside `run_batch`. Because `scope_actions` order enters `brain_hash`, this pass is opt-in.
4. **Blackboard-direct scoring & transitions**:
   Use `InputSource::Slot { key }` (`SlotValue::Bool` or `SlotValue::Score`) and `TransitionTrigger::OnSlotCompare` with `Kernel::{set_agent_slots, read_slot}` to drive considerations and scope transitions directly from committed slots without round-tripping through `WorldView`.
5. **Dynamic AI LOD & squad/target quotas**:
   - Dial update frequency live without despawning via `Kernel::{set_agent_sleep, set_agent_cadence}` (`1 -> 4 -> 16`) and `CrowdWorld::{set_group_cadence, set_group_sleep, set_units_sleep}`.
   - Express entity-, squad-, cover-slot-, and vantage-cell quotas cleanly via `SpawnOptions` (`spawn_agent_with_options`, `set_agent_group`), 8-mode `QuotaKeying` (`Global`, `ByTargetSlot`, `ByTarget`, `ByGroup`, `ByGroupAndTarget`, `ByGroupAndSlot`, `ByVantageCell`, `ByGroupAndVantageCell`), and up to 2 atomic `QuotaBindings` per action (e.g., cover cell + target cap in one all-or-nothing Stage 4 grant).
   - Share squad-level flags once per group via `SlotKey::Group` (`KernelConfig::max_groups`, `register_group` / `set_group_slots`, host-driven only to prevent mid-tick squadmate split-brain), and bind related skills to a shared `CooldownGroupId`.
   - Use `TargetKey::positioned(cell, entity)` for actions with a vantage cell. `ByTarget` and `ByGroupAndTarget` share capacity with the bare entity in the same partition, while `ByVantageCell` and `ByGroupAndVantageCell` key on `cell`. Changing cells starts a new execution, subject to commit locks and cooldowns.
   - For multi-AP turn-based lookahead, pair `krisix-search::tree_search_with_tt_into` (caller-buffered PV-safe deterministic TT) with `ActorAction<A>` / `seed_actor_actions_from_iaus_into` and `TacticalGraphField::reachable_from_into` / `FlowField::reachable_from_into`.

---

## 8. Portable Checkpoints (`KRISIXCP` / `KRISIXDL`), Cross-ISA Relay & Desync Debugging

### 7-Runtime Wire v1 Checkpoint Quick Reference

All seven runtimes share Wire v1 framing (`version = 1`, section `schema_version = 1`) and follow two symmetric patterns: **direct-snapshot runtimes** (`Kernel`, `TacticalGraphField`, `EqsPool`, `HtnPlanner`) encode/decode through a snapshot slot, while **Tile/Page-CoW runtimes** (`ChunkedGridField`, `FlowField`, `CrowdWorld`) encode directly from `&Runtime` and restore via two-phase `prepare_*_wire_restore` + `publish_*_wire_restore` (or single-runtime `restore_*_wire`).

| Runtime (`SectionKind`) | Encode Input | Zero-Alloc Codec (`#![no_std]`) | Owned Encoder (`alloc`) | Restore Path (Joint Barrier / Single) |
| --- | --- | --- | --- | --- |
| `Kernel` (`CORE`) | `&KrisixSnapshot` | `snapshot_payload_len`, `encode_snapshot_payload` | `encode_snapshot_payload_owned`, `encode_core_checkpoint_owned` | `decode_snapshot_payload_into` -> `prepare_restore` + `publish_restore` (`restore`) |
| `ChunkedGridField` (`SPATIAL_GRID`) | `&ChunkedGridField` | `grid_checkpoint_len`, `encode_grid_checkpoint` | `encode_grid_checkpoint_owned` | `prepare_grid_wire_restore` + `publish_grid_wire_restore` (`restore_grid_wire`) |
| `TacticalGraphField` (`SPATIAL_GRAPH`) | `&GraphSnapshot` | `graph_checkpoint_len`, `encode_graph_checkpoint` | `encode_graph_checkpoint_owned` | `decode_graph_checkpoint_into` -> `prepare_restore` + `publish_restore` (`restore`) |
| `EqsPool` (`SPATIAL_EQS`) | `&EqsSnapshot` | `eqs_checkpoint_len`, `encode_eqs_checkpoint` | `encode_eqs_checkpoint_owned` | `decode_eqs_checkpoint_into` -> `prepare_restore` + `publish_restore` (`restore`) |
| `FlowField` (`SPATIAL_FLOW_FIELD`) | `&FlowField` | `flow_checkpoint_len`, `encode_flow_checkpoint` | `encode_flow_checkpoint_owned` | `prepare_flow_wire_restore` + `publish_flow_wire_restore` (`restore_flow_wire`) |
| `HtnPlanner` (`HTN_PLANNER` / `HTN_PLANNER_SET`) | `&HtnSnapshot` (`&[&HtnSnapshot]`) | `htn_checkpoint_len`, `encode_htn_checkpoint` (`encode_htn_planner_set`) | `encode_htn_checkpoint_owned` (`encode_htn_planner_set_owned`) | `decode_htn_checkpoint_into` (`decode_htn_planner_set_into`) -> `prepare_restore` + `publish_restore` (`restore`) |
| `CrowdWorld` (`CROWD_STATE`) | `&CrowdWorld` | `crowd_checkpoint_len`, `encode_crowd_checkpoint` | `encode_crowd_checkpoint_owned` | `prepare_crowd_wire_restore` + `publish_crowd_wire_restore` (`restore_crowd_wire`) |

> Asset payloads provide matching owned helpers (`encode_brain_payload_owned`, `encode_grid_config_owned`, `encode_domain_payload_owned`, `encode_crowd_config_owned`). For high-frequency local rollback rings, keep a preallocated CoW snapshot ring instead of serializing bytes each tick.

### Zero-Copy Envelope Packing (`SectionWriter::push_with`)

Pack every section that influences future decisions with `SectionFlags::REQUIRED` in strictly ascending `SectionKind` order without intermediate `Vec` allocations (see the [ECS example](../sandbox/src/bin/ecs_integration.rs) for a full four-party round trip):

```rust
use krisix::wire::{KRISIXCP_MAGIC, SectionFlags, SectionKind, SectionWriter};
use krisix::wire_codec::{CORE_SCHEMA_VERSION, encode_snapshot_payload, snapshot_payload_len};
use krisix_spatial::wire_section::{
    SPATIAL_SCHEMA_VERSION, encode_grid_checkpoint, grid_checkpoint_len,
};

let total = SectionWriter::envelope_len(
    2,
    snapshot_payload_len(&core_snap)? + grid_checkpoint_len(&grid)?,
)?;
let mut wire_buf = vec![0u8; total];
let mut writer = SectionWriter::new(&mut wire_buf, KRISIXCP_MAGIC, 2)?;
writer.push_with(
    SectionKind::CORE,
    CORE_SCHEMA_VERSION,
    SectionFlags::REQUIRED,
    |out| encode_snapshot_payload(&core_snap, out),
)?;
writer.push_with(
    SectionKind::SPATIAL_GRID,
    SPATIAL_SCHEMA_VERSION,
    SectionFlags::REQUIRED,
    |out| encode_grid_checkpoint(&grid, out),
)?;
let cp_bytes = writer.finish()?;
```

On load, parse with `EnvelopeView::parse_with_support` declaring exact supported `(SectionKind, schema_version)` pairs, verify `cp_view.header().magic == KRISIXCP_MAGIC`, reject any missing required section, prepare all participants, publish together, and verify canonical digests. Peers restoring a `KRISIXCP` must bind the same `CompiledBrain` hash and matching `KernelConfig` capacity/mandatory bounds so post-restore overload semantics match identically.

### Multiple HTN Planners (`HTN_PLANNER_SET`)

Capture planners in strictly ascending `AgentId` order (duplicates and out-of-order IDs fail validation):

```rust
use krisix_htn::wire_section::{
    HTN_SCHEMA_VERSION, decode_htn_planner_set_into, encode_htn_planner_set,
    htn_planner_set_len,
};

let refs = snapshots.each_ref();
let payload_len = htn_planner_set_len(&refs)?;
let written = encode_htn_planner_set(&refs, &mut scratch[..payload_len])?;
writer.push(SectionKind::HTN_PLANNER_SET, HTN_SCHEMA_VERSION,
            SectionFlags::REQUIRED, &scratch[..written])?;

// Receiver (use `decode_htn_planner_set_count` only when sizing dynamic storage):
let count = decode_htn_planner_set_into(payload, &mut slots.each_mut())?;
if count != planners.len() {
    return Err("unexpected planner count".into());
}
```

### Incremental Core & Grid Deltas (`KRISIXDL`)

Keep a `capture_with_digest` base snapshot for Core and Grid (pinned in the same pool until delta encoding finishes, then `grid.recycle(&mut base_grid)?`):

```rust
use krisix::wire::KRISIXDL_MAGIC;
use krisix::wire_codec::{apply_core_delta_into, core_delta_len, encode_core_delta};
use krisix_spatial::wire_section::{
    encode_grid_delta, grid_delta_len, prepare_grid_delta_restore, publish_grid_delta_restore,
};

let size = SectionWriter::envelope_len(
    2,
    core_delta_len(&base_core, &target_core)? + grid_delta_len(&base_grid, &grid)?,
)?;
let mut writer = SectionWriter::new(&mut wire_buf[..size], KRISIXDL_MAGIC, 2)?;
writer.push_with(SectionKind::CORE, CORE_SCHEMA_VERSION, SectionFlags::REQUIRED,
                 |out| encode_core_delta(&base_core, &target_core, out))?;
writer.push_with(SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION, SectionFlags::REQUIRED,
                 |out| encode_grid_delta(&base_grid, &grid, out))?;
let delta_bytes = writer.finish()?;

// Receiver (separate destination slot; also include full Graph/EQS/HTN/Flow/Crowd sections if active):
apply_core_delta_into(&base_core, core_payload, &mut dst)?;
let pk = kernel.prepare_restore(&dst)?;
let pg = prepare_grid_delta_restore(&receiver_grid, grid_payload)?;
kernel.publish_restore(pk);
publish_grid_delta_restore(&mut receiver_grid, pg);
```

### Physical Cross-ISA Relay Verification

[CI](../.github/workflows/ci.yml) relays physical Wire v1 bundles, checkpoints, and deltas across Linux `x86_64`, Windows `x86_64`, 32-bit `wasm32-wasip1 +simd128` under Wasmtime, and macOS `arm64`. Reproduce the 9-digest relay locally via [parity.rs](../crates/krisix-oracle/tests/parity.rs):

```sh
KRISIX_RELAY_EMIT="$PWD/relay-packet" cargo test --locked -p krisix-oracle --test parity -- physical_cross_isa_relay_packet --nocapture
# Copy relay-packet to the target machine/architecture, then:
KRISIX_RELAY_VERIFY="$PWD/relay-packet" cargo test --locked -p krisix-oracle --test parity -- physical_cross_isa_relay_packet --nocapture
```

### Four-Step Desync & Decision Diagnosis Workflow

1. **Detect simulation vs. presentation divergence**: Compare `canonical_digest()` on every active runtime at end-of-tick. Call `kernel.intent_digest()` (or `snap.intent_digest()`) to verify committed pre-filter intents (`committed_slots` + `committed_events`) independently of pending host queues or delivery ledgers.
2. **Explain single-agent scoring on demand**: To inspect *"why did agent X pick action A instead of B?"* without slowing the hot loop, call `kernel.explain_agent_scoring` (or `#![no_std]` `explain_agent_scoring_into`) against the same frozen `WorldView` and `Tick` (reflecting committed state), or pass a bounded `HtnTraceSink` to `planner.step_plan_traced`:

   ```rust
   let explanation = kernel.explain_agent_scoring(agent_id, &world, tick)?;
   for row in &explanation.candidates {
       let axes = &explanation.considerations
           [row.consideration_start..row.consideration_start + row.consideration_len];
       log::debug!(
           "scope={:?} action={:?} target={:?} util={:.3} disposition={:?} axes={}",
           explanation.scope, row.action, row.target, row.final_utility.get(), row.disposition, axes.len()
       );
   }
   ```

3. **Isolate the exact first divergent pipeline stage**: Replay the failing tick window with `record_stage_digests = true` and a `StageDigestBuffer` (`StageDigestBuffer::STAGES_PER_TICK` entries per tick; assert `!buf.is_truncated()`). Compare `StageId::FreezeValidate` through `StageId::IntentPublication`, and enable a `TraceSink` hydrated via `symbols.hydrate_trace(event)` (and `hydrate_intent_event` for committed intent edges). Confirm both peers entered `DeterministicFpGuard`, bound identical asset hashes, and sorted candidate batches identically.
4. **Diff full checkpoints structurally**: Materialize any deltas, then pass `decoded.symbols.as_deref()` and `decoded.diff_options()?` (automatically binding independent Core/HTN/Crowd provenance hashes and grid geometry; add `.with_flow_config(&flow_cfg)?` for 2.5D flow coordinates) to `diff_checkpoints` or the standalone `krisix_diff` CLI:

   ```rust
   use krisix_cook::diff::diff_checkpoints;

   let options = decoded.diff_options()?;
   let report = diff_checkpoints(left_cp, right_cp, &limits, decoded.symbols.as_deref(), options)?;
   print!("{report}");
   ```

   ```sh
   cargo run --manifest-path sandbox/Cargo.toml --bin krisix_diff -- left.krisixcp right.krisixcp --bundle bundle.krisixbn
   ```

---

## 9. Production Pre-Flight Checklist

- [ ] `DeterministicFpGuard::enter()` is scoped on the main simulation thread **and** every worker thread invoking `Kernel`, `ChunkedGridField`, `FlowField`, `TacticalGraphField`, or `CrowdWorld` scoring/stepping APIs.
- [ ] All ECS and network inputs (`spawn_agent`, `despawn_agent`, `push_event`, `push_feedback`, `gather_candidates*`, `set_group_orders`) are sorted by stable keys (`AgentId`, `TargetKey`, `CrowdUnitId`), never by `HashMap` or archetype iteration order.
- [ ] `MandatoryLimits` satisfies the five-class worst-case burst bound (including sleeping agents), and callers handle `MandatoryOverload` without dropping inputs.
- [ ] CoW snapshot pools (`GridConfig::tile_pool_pages`, `FlowConfig::tile_pool_pages`, `CrowdWorldConfig`) reserve headroom for every retained rollback slot, and retired CoW snapshots call `recycle(&mut snap)?` before dropping.
- [ ] Previous-tick spatial/flow results publish before front writes; all tick participants (`Kernel`, `HtnPlanner` via `resolve_step_commit_outcome`, `CrowdWorld`) finish `prepare_commit` before any `publish_commit`; `CrowdWorld::set_group_orders` runs only after tick `F` publishes.
- [ ] Agent despawns pair `kernel.despawn_agent` / `despawn_agents` with `eqs.cancel_agent_queries` and retire/drop any per-agent `HtnPlanner`.
- [ ] EQS queries verify `status_at_stamp(query_id, tick, source.source_stamp()) == Some(EqsStatus::Ready)` before building reservation proposals.
- [ ] Async callbacks route through `CallbackEpochTable` (`register` / `on_restore` / `admit_into`) outside simulation digests, and `EffectDeliveryReconciler` stays decoupled from simulation admission (`overflowed_deferred == 0` for lossless settled writes).
- [ ] Restoring peers bind identical compiled asset hashes and matching `KernelConfig` capacity/mandatory bounds, and include every decision-affecting section with `SectionFlags::REQUIRED`.
- [ ] Shipping builds strip `DEBUG_SYMBOLS` (`BundleExtras::with_symbols(false)`) and keep `krisix-cook` out of runtime binary dependencies if offline assets are pre-cooked.
