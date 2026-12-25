# Krisix Host Integration Best Practices

[English](host-integration.md) | [简体中文](host-integration.zh-CN.md)

This guide covers everything a game engine, server, or rollback simulation host needs to integrate `krisix`, `krisix-spatial`, `krisix-htn`, and `krisix-cook` cleanly and deterministically in production.

---

## 1. Ownership Boundary & Mental Model

Krisix is a **decision microkernel**, not an engine or ECS framework:

| Responsibility | Owner | Notes |
| --- | --- | --- |
| World state, transforms, physics, animation, ECS components | **Host** | Exposed read-only via `WorldView` during `plan_tick` / `run_batch`. |
| Thread pool, job scheduler, async I/O, Tokio | **Host** | Krisix spawns zero threads; host fans out `run_batch` slices. |
| Rollback history ring (`reelback-core` or custom) | **Host** | Host owns snapshot slot rings and drives joint `prepare_restore -> publish_restore`. |
| Side effects (damage, VFX, audio, RPCs, entity spawns) | **Host** | Driven from committed `IntentEvent`s and `IntentSlot`s using `EffectDelivery` policies. |
| Target-paired IAUS scoring, channel/resource masks, quota leases | **`krisix`** | Single-commit 7-stage deterministic pipeline with canonical BLAKE3 digests. |
| 2.5D influence grids, CSR tactical graphs, sliced EQS | **`krisix-spatial`** | Independent depth-1 extension; F+1 visibility; refcounted Tile-CoW snapshots. |
| Bounded total-order HTN planning | **`krisix-htn`** | Independent depth-1 extension; flat undo stack; F+1 visibility; rejection isolation. |
| Offline authoring, cross-asset validation, `KRISIXBN v1` cooking, debug symbols | **`krisix-cook`** | Optional offline/tool crate; isolated `serde` support. |

### Stable vs. Transient Identifiers

- **Keep across ticks and snapshots**: `AgentId`, `PhaseSlot`, `ActionId`, `ChannelId`, `ScopeId`, `PoolId`, `TargetKey`, `ActivationId`, `ExecutionId`, `LeaseId`, `EffectId`, `EqsQueryId`.
- **Discard after every batch**: `AgentIdx` and `TickPlan` work indices are physical indices for one tick only. Never store `AgentIdx` in ECS components, callbacks, or checkpoints.
- **Always pair `(ActionId, TargetKey)`**: Krisix treats an action and its concrete target as one logical unit for hysteresis, preemption, and execution identity.

---

## 2. Floating-Point Determinism & Multi-Threading

Cross-ISA bit-exact parity (`Scalar4`, `Sse2`, `Avx2`, `Neon`, `Wasm128`) depends on two rules:

1. **Scope `DeterministicFpGuard` on every participating thread.**
   Every thread that invokes `Kernel::{plan_tick, run_batch, prepare_commit, publish_commit, tick_all, capture, restore}`, `ChunkedGridField::{step_slice, commit, capture, restore}`, or `TacticalGraphField::step_slice` must hold an active `verim::fp_guard::DeterministicFpGuard`:

   ```rust
   use verim::fp_guard::DeterministicFpGuard;

   // Main simulation thread:
   let _fp_guard = DeterministicFpGuard::enter();
   ```

   When using a thread pool such as Rayon, enter the guard inside each worker task (or scope it per parallel batch closure):

   ```rust
   use krisix::prelude::*;

   // Preallocate one reusable BatchOutput per worker at startup (zero hot-loop allocs):
   // let mut batches: Vec<BatchOutput> = (0..num_workers)
   //     .map(|_| kernel.alloc_batch_output(trace_enabled))
   //     .collect();
   let plan = kernel.plan_tick(&world, tick, optional_budget, &mut trace, digests.as_mut())?;
   let num_workers = batches.len();

   // Inside your parallel_for_each / rayon::scope:
   // batches.par_iter_mut().enumerate().try_for_each(|(worker_idx, batch)| {
   //     let _fp = DeterministicFpGuard::enter();
   //     let range = plan.worker_range(worker_idx, num_workers);
   //     kernel.run_batch(&plan, range, &world, SimdMode::Auto, ScoringMode::Pruned, batch)
   // })?;
   ```

2. **Worker-count and merge-order independence.**
   - `plan.worker_range(worker_idx, num_workers)` divides `0..plan.work_count()` into contiguous, disjoint ranges with exact boundary coverage.
   - `Kernel::prepare_commit(&plan, &batches)` validates that every `BatchOutput` was produced for the current `plan`, completed without error, and that all ranges cover `0..plan.work_count()` with zero overlap and zero gaps—regardless of slice order.
   - Passing 1 worker on one machine and 8 workers on another produces bit-identical committed intents and BLAKE3 digests.

---

## 3. Asset Pipeline (`KRISIXBN v1`), Cross-Validation & Symbol Stripping

Author brains and HTN domains offline (or during asset load) with `krisix-cook`, cross-validate them into one `KRISIXBN v1` bundle, and decode in a single pass:

```rust
use krisix::prelude::*;
use krisix_cook::prelude::*;
use krisix_htn::prelude::*;
use krisix_spatial::prelude::*;

// Offline cooking (build script, CLI tool, or editor):
let cooked = cook_bundle(
    &built_brain,
    BundleExtras::new()
        .with_spatial_grid(&grid_cfg)
        .with_htn_domain(&built_htn)
        // Strip symbols in shipping builds (`false`) to minimize asset size:
        .with_symbols(cfg!(debug_assertions)),
)?;

// Runtime single-pass loading:
let decoded = decode_bundle(
    &cooked.0,
    &WireLimits::default(),
    FieldLayoutSkew(0), // Local cache-skew knob (excluded from digests)
    tile_pool_pages,    // Local snapshot ring capacity (excluded from digests)
)?;
```

### Key Asset Practices

- **Cross-asset HTN validation**: `cook_bundle` verifies that every HTN primitive `ActionId` exists in `BuiltBrain`, that targeted actions supply a valid `TargetKey` or `FactKind::Target` slot, and that untargeted actions do not pass stray targets.
- **Zero-`krisix-cook` runtime deployments**: Shipping binaries that only consume pre-cooked bytes do not need to depend on `krisix-cook` at all—use `krisix::wire_codec::decode_brain_envelope_owned` (with `alloc`) or `EnvelopeView::parse` + borrowed `decode_*` functions in `#![no_std]`.
- **Debug symbol hydration**: Keep `DEBUG_SYMBOLS` in dev/staging builds and hydrate `TraceEvent`, `IntentSlot`, and `IntentEvent` records with `DebugSymbolTable::{hydrate_trace, hydrate_intent_slot, hydrate_intent_event}` for readable logs, overlays, and desync diffs.

---

## 4. Capacity Sizing & Zero-Allocation Setup

All three runtime crates (`krisix`, `krisix-spatial`, `krisix-htn`) allocate **zero** heap memory on hot paths once constructed.

### `KernelConfig` and ADR-0004 `MandatoryLimits`

Start from `KernelConfig::for_brain(&brain, max_agents, max_leases)`, then tune `MandatoryLimits` to hold the worst-case simultaneous mandatory burst across all agents (including sleepers):

```text
MandatoryCapacity >=
    max_feedback
  + max_events_and_invalidations
  + max_due_deadlines
  + max_expiring_leases
  + max_extension_mandatory
```

- Mandatory work is always admitted **before** spending the optional cadence budget.
- If a burst exceeds `MandatoryLimits`, `plan_tick` returns `Err(KrisixError::MandatoryOverload)` atomically while preserving all prior state and queued inputs so the host never loses feedback silently.
- Use `Kernel::pending_feedback_len()`, `pending_events_len()`, `pending_invalidations_len()`, and `pending_external_proposals_len()` to monitor queue watermarks before calling `plan_tick`.

### `GridConfig::tile_pool_pages` Sizing

Call `cfg.min_tile_pool_pages()?` to get the exact baseline pages required for the active front + back buffers, then add snapshot headroom:

```text
tile_pool_pages >= cfg.min_tile_pool_pages()?
                 + (max_dirty_tiles_per_tick * rollback_ring_slots)
```

Unmodified ("cold") tiles remain shared via reference counting across snapshots (`Tile-CoW`); only tiles mutated after a capture consume additional pool pages until the old ring slot is recycled.

### `#![no_std]` Borrowed Mode vs. `alloc` Owned Mode

- **With `features = ["alloc"]`**: Use `Kernel::new_owned`, `kernel.alloc_snapshot()`, `kernel.alloc_batch_output(...)`, `ChunkedGridField::new_owned`, `grid.alloc_snapshot()`, `HtnPlanner::new_owned`, and `HtnSnapshot::new_owned`.
- **Pure `#![no_std]` (`default = []`)**: Call `KernelRequirements::compute(&brain, cfg)?`, `GridConfig::requirements(&cfg)?`, or `HtnRequirements::compute(&domain, limits)?`, carve caller-owned slices out of a static arena, and pass them to `new_in` / `from_buffers`.

---

## 5. Canonical Frame Lifecycle & Joint Commit Barrier

When combining `krisix` with `krisix-spatial` and/or `krisix-htn`, execute every simulation tick in this exact order:

1. **Project committed spatial state (`Revision(F)`)**:
   Sample committed grid/graph layers (`grid.sample(...)`, `graph.sample(...)`) into your world representation and update HTN facts (`planner.set_fact(...)`). Heavy slices started in frame `F` will not become visible until `F+1`.
2. **Submit frame inputs & external proposals**:
   - Push host execution completions (`kernel.push_feedback(...)`), events (`kernel.push_event(...)`), and invalidations (`kernel.push_invalidation(...)`).
   - Submit ready EQS reservations (`propose_reservation_from_eqs(...)`) and active HTN current-step proposals (`planner.propose_current_step(...)`) via `kernel.push_external_proposal(...)`.
3. **(Optional) Pre-slice safety capture for strict single-tick failure recovery**:
   Heavy extension slices (`grid.step_slice`, `graph.step_slice`, `eqs.step_slice`, `htn.step_plan`) mutate internal staged work buffers during frame `F`. If your host treats a mid-tick `prepare_commit` error as recoverable without rewinding a full ring slot, capture a pre-slice hot snapshot before step 4 so all participants can roll back together if any `prepare_commit` fails.
4. **Advance bounded extension slices**:
   Run `grid.step_slice(tick, cell_budget, SimdMode::Auto)?`, `graph.step_slice(...)`, `eqs.step_slice(...)`, and `htn.step_plan(tick, expansion_budget)`.
   Forward any returned `ExtensionMandatoryItem` (such as an EQS or HTN deadline timeout) into `kernel.push_extension_mandatory(item)?` so mandatory admission wakes the owning agent even when `optional_budget == 0`.
5. **Plan and evaluate Core batches**:
   Call `kernel.plan_tick(...)`, fan out `kernel.run_batch(...)` across `1..=16` workers (each holding `DeterministicFpGuard`), and call `let prepared_k = kernel.prepare_commit(&plan, &batches)?;`.
6. **Inspect `prepared_verdict` BEFORE publishing Core**:
   For each HTN-driven agent that submitted a proposal this tick, query:

   ```rust
   let verdict = kernel.prepared_verdict(&prepared_k, agent, channel)?;
   let outcome = match (verdict, planner.current_step()) {
       (Some(v), Some(step)) if v.accepted && v.action == step.action && v.target == step.target => {
           StepCommitOutcome::AcceptedInFlight
       }
       (Some(_), Some(_)) => StepCommitOutcome::Rejected,
       _ => StepCommitOutcome::None,
   };
   // (Or StepCommitOutcome::StepCompleted if the host's feedback completed the in-flight step.)
   let prepared_h = planner.prepare_commit(tick, outcome)?;
   let prepared_g = grid.prepare_commit(tick)?;
   ```

7. **Publish all participants atomically**:
   Only once **every** `prepare_commit` has returned `Ok` do you call the infallible `publish_commit` methods:

   ```rust
   let report = kernel.publish_commit(prepared_k, &batches, &mut trace, digests.as_mut());
   planner.publish_commit(prepared_h);
   grid.publish_commit(prepared_g);
   ```

   If any `prepare_commit` returned `Err`, simply drop the other `Prepared*` tokens—no participant has mutated committed state, and `kernel` preserves pending feedback/events. Note that inputs pushed *after* `plan_tick` froze its counts are preserved automatically for the next tick.
8. **Dispatch committed intents to host gameplay**:
   Iterate `kernel.committed_events()` and `kernel.committed_slots()` to drive movement, combat, animation, and effects.

---

## 6. Rollback Rings (`reelback-core`), Branch Epochs & `EffectDelivery`

### Preallocated History Ring & Tile-CoW Recycling

Allocate a fixed-size ring of `R` snapshot bundles at startup (`kernel.alloc_snapshot()?`, `grid.alloc_snapshot()?`, `HtnSnapshot::new_owned(...)`).

> **Critical for `ChunkedGridField`**: Before capturing into an existing ring slot that already holds an older `GridSnapshot`, call `grid.try_recycle(&mut ring[slot].grid)?` (or `grid.recycle(&mut ring[slot].grid)`). Recycling decrements tile refcounts and returns unreferenced pages to the bounded tile pool—skipping recycle will eventually exhaust `tile_pool_pages` with `SpatialError::CapacityExceeded`.

### Joint Restore Barrier

When rewinding to tick `T`:

```rust
// 1. Validate & prepare EVERY participant before mutating any state:
let pk = kernel.prepare_restore(&slot.core)?;
let pg = grid.prepare_restore(&slot.grid)?;
let ph = planner.prepare_restore(&slot.htn)?;

// 2. Publish all together (infallible):
kernel.publish_restore(&slot.core, pk);
grid.publish_restore(&slot.grid, pg);
planner.publish_restore(&slot.htn, ph);

// 3. Increment host-owned rollback branch epoch (excluded from simulation digests):
host_branch_epoch = host_branch_epoch.wrapping_add(1);
```

### Surviving vs. Abandoned Callbacks

Because Krisix excludes `HostBranchEpoch` from simulation state and digests, the host reconciles asynchronous gameplay callbacks after a rewind using two simple rules:

1. Tag every launched gameplay coroutine / timer / animation callback with `(FeedbackKey, host_branch_epoch)`.
2. When a callback finishes or after a restore:
   - Check `kernel.active_execution(key.agent, key.channel)`:
     - If it still exists with the **same** `(activation, execution)` identity, **rebind** the surviving callback to the new `host_branch_epoch` and deliver its `ActionFeedback` once when it completes.
     - If it no longer exists (or was replaced by a different `ExecutionId`), **retire/drop** the abandoned callback without pushing stale feedback.

### Handling All Three `EffectDelivery` Policies

Every `IntentEvent::Enter { key, action, target, delivery, effect_id }` tells the host how to execute side effects safely under rollback:

| `EffectDelivery` | Recommended Host Strategy | Examples |
| --- | --- | --- |
| `Continuous` | Reconcile each frame directly against `kernel.committed_slots()`. No ledger needed. | Steering target, aim pose, looping locomotion state, shield-up flag. |
| `DeduplicatedEdge` | Maintain a bounded host `EffectId` ledger (`effect_id -> executed_tick`). Fire the side effect only if `effect_id` is absent from the ledger; prune entries older than the rollback window once settled. | Weapon muzzle flash, hit-confirm audio, one-shot projectile VFX, cooldown popups. |
| `DeferredUntilSettlement` | Queue the side effect keyed by `(tick, effect_id)` and execute it only once `tick <= settled_tick` (cannot be rolled back anymore). | Authoritative economy writes, achievements, analytics, external RPCs. |

---

## 7. Single-Component ECS / Bevy Integration Blueprint

Krisix intentionally omits `bevy_ecs` from its published crates so it works equally well in custom C++/Rust engines, macroquad, Godot GDExtension, or Bevy. In Bevy, a thin single-component adapter is all you need:

```rust
// In your game crate (depends on `bevy` and `krisix`):
use bevy::prelude::*;
use krisix::prelude::*;

#[derive(Component, Clone, Copy)]
pub struct KrisixAgent {
    pub id: AgentId,
    pub phase: PhaseSlot,
}

#[derive(Resource)]
pub struct AiRuntime {
    // Store the owned `CompiledBrain<'static>` alongside a self-contained or
    // boxed-leaked/owner-managed `Kernel`, plus reusable `BatchOutput` and snapshot ring.
    pub tick: u64,
    pub trace_enabled: bool,
}

// Recommended FixedUpdate system ordering:
// 1. `sync_krisix_spawn_despawn`: spawn/despawn newly added/removed `KrisixAgent` entities
//    in deterministic `AgentId` order (never iterate `HashMap` directly!).
// 2. `snapshot_world_into_read_view`: copy/project positions, health, targets, and
//    committed spatial readings into a flat sorted `WorldView` mirror.
// 3. `step_krisix_kernel`: enter `DeterministicFpGuard`, step extensions, run
//    `plan_tick -> run_batch -> prepare_commit -> publish_commit`.
// 4. `apply_krisix_intents`: consume `kernel.committed_events()` and
//    `kernel.committed_slots()` into Bevy movement/combat/animation components.
```

> **Tip**: Sort any ECS query output by `KrisixAgent.id` (`AgentId`) before calling `spawn_agent`, `despawn_agent`, `push_event`, or `push_feedback`. Bevy archetype iteration order is physical layout order and must never leak into simulation input ordering.

---

## 8. Portable Checkpoints (`KRISIXCP v1`) & Desync Debugging

### Zero-Copy Checkpoint Encoding with `SectionWriter::push_with`

Use `SectionWriter::push_with` to write `CORE` and extension sections directly into one preallocated `KRISIXCP v1` byte slice without intermediate `Vec` allocations:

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

### Pinpointing Cross-Machine Desyncs

1. Compare `kernel.canonical_digest()` (and `grid.canonical_digest()`, `planner.canonical_digest()`) at the end of each tick.
2. When a divergence occurs, re-run the failing tick window with a `StageDigestBuffer` (allocate `StageDigestBuffer::STAGES_PER_TICK` entries per tick; verify `!buf.is_truncated()`):
   - Compare the 7 per-stage digests (`StageId::FreezeValidate` .. `StageId::PublishIntents`) to identify the **exact first divergent stage**.
   - Enable a `TraceSink` (`TraceOff == TraceOn` guarantees identical decisions) and hydrate events via `DebugSymbolTable` to inspect which agent/action/input diverged.
   - Check that both peers entered `DeterministicFpGuard`, used the same `CompiledBrain` hash, and sorted `WorldView::gather_candidates` identically.

### v0.1.0 Wire v1 Scope Notes

- **Single `HTN_PLANNER` section per checkpoint**: `KRISIXCP v1` enforces unique `SectionKind` entries per envelope, so `SectionKind::HTN_PLANNER` carries one `HtnPlanner` instance in `v0.1.0`. Multi-agent HTN games should either store per-agent planner checkpoints in a host manifest alongside the core checkpoint or wait for `v0.2`'s multi-planner container section.
- **Matching peer `KernelConfig`**: Peers restoring a `KRISIXCP v1` checkpoint must bind the same `CompiledBrain` hash and matching `KernelConfig` capacity/mandatory bounds so post-restore capacity and overload semantics match identically.

---

## 9. Production Pre-Flight Checklist

- [ ] `DeterministicFpGuard::enter()` is scoped on the main simulation thread **and** every worker thread calling `run_batch` or `step_slice`.
- [ ] All ECS/network inputs (`spawn_agent`, `push_event`, `push_feedback`, `gather_candidates`) are fed in canonical deterministic order (sorted by `AgentId` / `TargetKey`).
- [ ] `MandatoryLimits` satisfies the ADR-0004 five-class simultaneous bound including sleepers.
- [ ] `GridConfig::tile_pool_pages` includes headroom above `min_tile_pool_pages()`, and the rollback ring calls `grid.try_recycle` before overwriting old slots.
- [ ] Every HTN / EQS `prepare_commit` uses `kernel.prepared_verdict` before calling any `publish_commit`.
- [ ] Rollback recovery calls `prepare_restore` on **all** participants before `publish_restore`, bumps `HostBranchEpoch`, and reconciles surviving vs. abandoned callbacks.
- [ ] `DeduplicatedEdge` effects are deduplicated by `EffectId`, and `DeferredUntilSettlement` effects wait for `tick <= settled_tick`.
- [ ] Shipping assets strip `DEBUG_SYMBOLS` (`with_symbols(false)`), while dev/CI retains them for trace hydration.
- [ ] Your CI runs `cargo nextest` + cross-ISA digest checks for every target platform you ship.
