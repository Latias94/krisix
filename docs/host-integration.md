# Krisix Host Integration Best Practices

[English](host-integration.md) | [简体中文](host-integration.zh-CN.md)

This guide covers everything a game engine, server, or rollback simulation host needs to integrate `krisix`, `krisix-spatial`, `krisix-htn`, `krisix-crowd`, and `krisix-cook` cleanly and deterministically in production.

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
| 2.5D influence grids, sliced 2.5D `FlowField`, CSR tactical graphs, sliced EQS | **`krisix-spatial`** | Independent depth-1 extension; F+1 visibility; refcounted Tile-CoW snapshots (`capture` / `capture_with_digest`). |
| Bounded total-order HTN planning | **`krisix-htn`** | Independent depth-1 extension; flat undo stack; F+1 visibility; rejection isolation. |
| 10k–50k full-width cross-unit SIMD crowds & F+1 regiment orders | **`krisix-crowd`** | Independent depth-1 extension; split alive/sleep bitmaps + 256-unit CoW pages (zero page copy on casualties). |
| Offline authoring, multi-diagnostic validation/lints, `CookedBundle`, debug symbols, checkpoint diffing | **`krisix-cook`** | Optional offline/tool crate; isolated `serde` support. |

### Stable vs. Transient Identifiers

- **Keep across ticks and snapshots**: `AgentId`, `GroupId`, `PhaseSlot`, `ActionId`, `ChannelId`, `ScopeId`, `PoolId`, `SlotKey`, `TargetKey`, `ActivationId`, `ExecutionId`, `lease_id: u64`, `EffectId`, `EqsQueryId`.
- **Discard after every batch**: `AgentIdx` and `TickPlan` work indices are physical indices for one tick only. Never store `AgentIdx` in ECS components, callbacks, or checkpoints.
- **Always pair `(ActionId, TargetKey)`**: Krisix treats an action and its concrete target as one logical unit for hysteresis, preemption, and execution identity.

---

## 2. Floating-Point Determinism & Multi-Threading

Cross-ISA bit-exact parity (`Scalar4`, `Sse2`, `Avx2`, `Neon`, `Wasm128`) depends on two rules:

1. **Scope `DeterministicFpGuard` on every participating thread.**
   Every thread that invokes `Kernel::{plan_tick, run_batch, prepare_commit, publish_commit, tick_all, capture, capture_with_digest, restore, explain_agent_scoring_into, explain_agent_scoring}`, `ChunkedGridField::{step_slice, commit, capture, restore}`, or `TacticalGraphField::step_slice` must hold an active `verim::fp_guard::DeterministicFpGuard`:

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
   let plan = kernel.plan_tick(&world, tick, optional_budget, digests.is_some())?;
   let num_workers = batches.len();

   // Inside your parallel_for_each / rayon::scope:
   // batches.par_iter_mut().enumerate().try_for_each(|(worker_idx, batch)| {
   //     let _fp = DeterministicFpGuard::enter();
   //     batch.clear(trace_enabled);
   //     let range = plan.worker_range(worker_idx, num_workers);
   //     kernel.run_batch(&plan, range, &world, SimdMode::Auto, ScoringMode::Pruned, batch)
   // })?;
   ```

2. **Worker-count and merge-order independence.**
   - `plan.worker_range(worker_idx, num_workers)` divides `0..plan.work_count` into contiguous, disjoint ranges with exact boundary coverage.
   - `Kernel::prepare_commit(&plan, &batches)` validates that every `BatchOutput` was produced for the current `plan`, completed without error, and that all ranges cover `0..plan.work_count` with zero overlap and zero gaps—regardless of slice order.
   - Passing 1 worker on one machine and 8 workers on another produces bit-identical committed intents and BLAKE3 digests.

`ScoringMode::Pruned` requires valid `WorldView::read_input` results for every eligible action and target pair. Pruning can skip reads and their errors. Validate inputs before scoring or use `ScoringMode::Exhaustive` to exercise every axis during testing. With valid inputs both modes select the same winner.

### High-Throughput `WorldView` Batching & Offline Action Ordering

For high agent counts (e.g. RTS or MMO crowds), three optional, zero-breaking optimizations eliminate per-lane host overhead while preserving bit-exact cross-ISA parity:

1. **Override `WorldView::read_input_batch` and `WorldView::spatial_probe_batch`.**
   - `read_input_batch(&self, agent, targets, input, out: &mut [f32]) -> Result<(), KrisixError>` amortizes per-agent ECS/table lookups once per SIMD chunk (`4` lanes on `Scalar4`/`Sse2`/`Neon`/`Wasm128`, `8` lanes on `Avx2`) and lets straight-line loops auto-vectorize without per-lane `?` early returns. Both batch methods must return `Err(KrisixError::CapacityExceeded)` when `out.len() < targets.len()`. Krisix validates `[0.0, 1.0]` finiteness (rejecting NaN, ±Inf, and negative subnormals) and flushes `-0.0`/subnormals to `+0.0` in SIMD after `read_input_batch`.
   - **Determinism contract**: Every element written to `out[i]` must match `Self::read_input(agent, targets[i], input)` bit-for-bit regardless of `targets.len()`. Avoid hardware FMA or non-IEEE approximations.
   - `spatial_probe_batch(&self, kind, agent, targets, out: &mut [ProbeResult]) -> Result<(), KrisixError>` is invoked automatically when all lanes in a chunk are viable; once earlier axes prune lanes, Krisix falls back to per-lane `spatial_probe` so pruned targets never pay for expensive raycasts or EQS probes.
2. **Call `BrainBuilder::optimize_scope_action_order()` before `build()`.**
   - Takes `&mut self` (invoke as a statement before consuming `builder.build()?`) and sorts each scope's action list by `(channel ASC, weight DESC, incumbent_ceiling DESC, priority DESC, ActionId ASC)`. High-ceiling actions establish strong lower bounds first so zero-axis pruning skips dominated actions before `gather_candidates`, and contiguous per-channel grouping eliminates cross-channel rescanning inside `run_batch`. Because `scope_actions` order is part of `brain_hash`, this pass is opt-in and preserves exact authored hashes when omitted.
3. **Override `WorldView::gather_candidates_into` for streaming or procedural candidates.**
   - When candidate sets are built on the fly (spatial queries, filtered ECS iterators, or large candidate pools without a prebuilt slice), implement `gather_candidates_into(&self, agent: AgentId, action: ActionId, cursor: u32, out: &mut [TargetKey]) -> Result<CandidatePage, KrisixError>` instead of staging temporary vectors. Start at `cursor = 0` and return `CandidatePage { written, next: Some(next_cursor) }` with a strictly increasing `next_cursor` (`next: None` terminates). `run_batch` and `Kernel::explain_agent_scoring_into` consume pages in identical deterministic order.

```rust
impl WorldView for FastWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let raw = self.eval_axis(agent, target, input);
        NormalizedScore::try_new(raw)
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
        let agent_state = self.lookup_agent(agent)?;
        for (dst, &target) in out[..targets.len()].iter_mut().zip(targets.iter()) {
            *dst = self.eval_axis_with_state(agent_state, target, input);
        }
        Ok(())
    }
}

// Offline cook step (call before `.build()`):
builder.optimize_scope_action_order();
let built = builder.build()?;
```

---

## 3. Asset Pipeline (Wire v1 `KRISIXBN`), Declarative Authoring & Hot-Reload

Author brains, HTN domains, and crowd configs offline (or during asset load) with `krisix-cook`—either imperatively via builders or declaratively via optional `serde` `authoring::BundleDocument::compile()`—cross-validate them into one Wire v1 `KRISIXBN` bundle (envelope version 1, section `schema_version = 1`), and decode in a single pass:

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

// Runtime single-pass loading (use `WireLimits::DEFAULT` or a host budget such as 16 MiB):
let decoded = decode_bundle(
    cooked.as_bytes(),
    &WireLimits::DEFAULT,
    DecodeOptions::new().with_spatial(FieldLayoutSkew(0), tile_pool_pages),
)?;
```

### Key Asset Practices

- **Declarative `serde` authoring (`krisix-cook` `serde` feature)**: Deserialize `authoring::BundleDocument` from JSON/RON/TOML and call `doc.compile()` to run the exact same builders, `diagnose_bundle`, and `cook_bundle` pipeline. References resolve by name (including forward scope/subtask links), keeping numeric IDs purely compiler-assigned while runtime crates remain `serde`-free.
- **Cross-asset HTN validation**: `cook_bundle` and `decode_bundle` verify that every HTN primitive `ActionId` exists in `BuiltBrain`, that targeted actions supply a valid `TargetKey` or `FactKind::Target` slot, and that untargeted actions do not pass stray targets. For slot-keyed quota pools (`QuotaKeying::ByTargetSlot` / `ByGroupAndSlot`), the dynamic target fact must default to `TargetKey::Slot(_)` or `TargetKey::None` (and all `Set` effects obey the same rule). Supply a slot before planning because `propose_current_step` rejects an unset target.
- **Live parameter hot-reload**: Call `classify_brain_compatibility` (or `classify_bundle_compatibility` for bundles) to distinguish `Unchanged`, `SymbolsOnly`, `ParametersOnly`, and `RebuildRequired`. For `ParametersOnly` changes (curves, weights, hysteresis, cooldowns, priorities, quota capacities), call `kernel.try_hot_reload_brain(Arc::new(new_brain))?` between ticks; live slot values survive, while incompatible live executions, over-capacity pools, or leases exceeding the tightened `quota_lease_ticks` window fail closed with `KrisixError::InvalidBrain` and zero state mutation:

  ```rust
  match classify_brain_compatibility(kernel.brain(), &new_brain) {
      AssetCompatibility::Unchanged | AssetCompatibility::SymbolsOnly => {
          // Keep running; optionally swap host-side DebugSymbolTable.
      }
      AssetCompatibility::ParametersOnly => {
          kernel.try_hot_reload_brain(Arc::new(new_brain))?;
      }
      AssetCompatibility::RebuildRequired => {
          // Rebuild Kernel from the new CompiledBrain on a clean boundary.
      }
  }
  ```
- **Asset decoding** requires `alloc` for `krisix::wire_codec::decode_brain_*_owned` and `krisix_cook::decode_bundle(bytes, limits, options)`. For Core-only assets use `decode_brain_envelope_owned` without the cooker. For the example above enable `alloc`, `spatial` and `htn` on `krisix-cook`. `DecodeOptions` supplies local layout and pool capacity, both excluded from digests. The compiled runtime assets (`CompiledBrain`, `CompiledDomain`, `CompiledCrowdConfig`) back owned tables with `Arc<[T]>` and `DecodedBundle.symbols` is `Option<Arc<DebugSymbolTable>>`, so `DecodedBundle::clone()` is `O(1)` across all fields (pass `decoded.symbols.as_deref()` to `diff_checkpoints`). When building in-process, move tables directly into `Arc::new(...)` via `BuiltHtnDomain::into_domain()` / `BuiltCrowdConfig::into_config()` for `new_shared` runtimes.
- **Allocation-free checkpoint loading** works in `#![no_std]` with caller-provided storage. `EnvelopeView::parse_with_limits` supports required Core schema 1 (`CORE_SCHEMA_VERSION`). Use `EnvelopeView::parse_with_support` to admit the exact extension kinds and Wire v1 schemas your host can decode. See section 8 for payload decoders.
- **Debug symbol hydration (14 tables)**: Keep `DEBUG_SYMBOLS` in dev/staging builds and hydrate structured `TraceEvent`, `IntentSlot`, and `IntentEvent` records with `DebugSymbolTable::{hydrate_trace, hydrate_intent_slot, hydrate_intent_event}` for readable logs, overlays, and desync diffs.

---

## 4. Capacity Sizing & Zero-Allocation Setup

All four runtime crates (`krisix`, `krisix-spatial`, `krisix-htn`, `krisix-crowd`) allocate **zero** heap memory on hot paths once constructed. All `'static` owned runtimes, compiled assets, snapshots, and batch outputs are `Send + Sync + 'static` for direct storage in multi-threaded ECS resources.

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
- Check each queue push and `plan_tick` for `KrisixError::MandatoryOverload`. Keep rejected inputs in host storage. Failed admission preserves previously queued inputs.
- Use `Kernel::pending_feedback_len()`, `pending_events_len()`, `pending_invalidations_len()`, `pending_extension_mandatory_len()`, and `pending_external_proposals_len()` to monitor all five queue watermarks before calling `plan_tick`.
- For dynamic AI LOD / significance scaling without despawning agents, combine `Kernel::set_agent_sleep(id, sleeping)` with `Kernel::set_agent_cadence(id, period)` (and `agent_cadence_period(id)`) to dial optional update frequency (`1 -> 4 -> 16`) while keeping executions, cooldowns, slots, and leases intact.
- For squad-level or per-target quotas (e.g., max 2 attackers per enemy entity, max 1 flanker per squad, or per-cover slot claims), assign agents via `SpawnOptions` (`spawn_agent_with_options` / `set_agent_group`) and configure each pool's 6-mode `QuotaKeying` (`Global`, `ByTargetSlot`, `ByTarget`, `ByGroup`, `ByGroupAndTarget`, `ByGroupAndSlot`).
- Use `InputSource::Slot { key }` (reading `SlotValue::Bool` or `SlotValue::Score` slots) and `TransitionTrigger::OnSlotCompare` to drive considerations and scope transitions directly from committed agent blackboard slots (`Kernel::set_agent_slots` / `read_slot`) without round-tripping through `WorldView`.

### `GridConfig::tile_pool_pages` Sizing

`cfg.min_tile_pool_pages()?` covers one live front/back pair. If every tile in both buffers can change between captures, reserve one additional pair per retained snapshot. The sandbox has 16 tiles per buffer and eight ring slots, so it reserves `32 * (8 + 1) = 288` pages. Cold tiles share pages until written.

```rust
cfg.tile_pool_pages = cfg.min_tile_pool_pages()? * (rollback_ring_slots + 1);
```

### `#![no_std]` Borrowed Mode vs. `alloc` Owned Mode

- **With `features = ["alloc"]`**: Use `Kernel::new_owned` / `Kernel::new_shared(Arc<CompiledBrain<'static>>, ...)` (for `'static` ECS `Resource` ownership without `Box::leak`), `kernel.alloc_snapshot()`, `kernel.alloc_batch_output(...)`, `ChunkedGridField::new_owned`, `FlowField::new_owned`, `grid.alloc_snapshot()`, `HtnPlanner::new_owned` / `HtnPlanner::new_shared(Arc<CompiledDomain<'static>>, ...)`, `HtnSnapshot::new_owned`, and `CrowdWorld::new_owned` / `CrowdWorld::new_shared(Arc<CompiledCrowdConfig<'static>>, ...)`. All seven runtimes also expose infallible `alloc_snapshot()` on borrowed (`from_buffers`) instances when `alloc` is enabled.
- **Caller-owned buffers** work with empty default features. Size the slices with `KernelRequirements::compute(&brain, kernel_cfg)?`, `grid_cfg.requirements()?`, `krisix_htn::planner::PlannerRequirements::compute(&domain, limits)?` (including `monitor_slots` for `working_monitors`/`staged_monitors`/`active_monitors`), and `CrowdWorldConfig::{scratch_len, cadence_capacity}`. Bind them with `Kernel::from_buffers`, `ChunkedGridField::from_buffers`, `HtnPlanner::from_buffers`, and `CrowdWorld::from_buffers`.

---

## 5. Canonical Frame Lifecycle & Joint Commit Barrier

**Scheme A publishes completed diffusion at the start of the next tick.** Capture a clean joint snapshot at tick 0. A snapshot labeled `t` includes work staged by `t - 1` and precedes any clicks for `t`. Keep ordered inputs separately. If a paused preview edits the grid, restore its clean snapshot before advancing.

1. **Publish spatial work first.** At `tick = Tick(t)`, prepare every participating field before publishing any of them. A completed pass becomes visible only when `t` exceeds its completion tick. Front edits such as `splat_stamp` and `set_wall` invalidate staged diffusion. They also advance `FieldRevision`, so its numeric value can differ from `t`.

   ```rust
   if tick.0 > 0 {
       let pg = grid.prepare_commit(tick)?;
       let graph_commit = graph.prepare_commit(tick)?;
       grid.publish_commit(pg);
       graph.publish_commit(graph_commit);
   }
   ```

2. **Apply ordered mutations and freeze observations.** Apply the tick's user actions before autonomous stamps (using `set_walls_batch`, `set_cells_batch`, or `splat_stamps_ex_batch` for atomic batched edits). Sample `grid.sample(layer, cell)`, `grid.top_k_into(region, ...)`, `graph.sample_node(layer, index)` or `graph.sample_target(layer, target)` into the read-only world and update planner facts atomically via `planner.set_facts(&updates)?` (inspecting `FactChangeReport` for executing monitor invalidations or `facts_dirty_since_plan()`). Queue feedback, events and invalidations.
3. **Advance EQS and HTN.** Run `eqs.step_queries_on_grid(...)` / `eqs.step_queries_on_graph(...)` (or `step_queries_budgeted` with dual candidate and probe budgets) and `planner.step_plan(tick, expansion_budget)` (or `step_plan_traced` with a bounded `HtnTraceSink`). Forward the returned wake prefix and optional planner wake to `kernel.push_extension_mandatory` before planning. EQS enforces F+1 through its read APIs. Check `eqs.status_at_stamp(query_id, tick, graph.source_stamp())` for `Some(EqsStatus::Ready)`. To enable single-tick ranked reservation fallback (e.g., cover slot #1 taken -> agent wins #2 in the same commit), fill a ranked batch with `reservation_proposals_into` and submit it via `kernel.push_external_proposals`:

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
4. **Track the exact HTN step submitted this tick.** Record it only after Core accepts the proposal into its queue.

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

5. **Evaluate Core and prepare the joint decision.** Call `kernel.plan_tick` once, then run `kernel.run_batch` for each worker range. Before publishing, resolve the HTN step outcome in one call with `planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed_step)?`—it checks `kernel.prepared_verdict` (`verdict.is_accepted()` + exact `(action, target)` match) for newly submitted steps and `kernel.prepared_exit` (covering feedback completion, `max_duration_ticks`, `quota_lease_ticks`, host invalidation, scope transition, and same-/cross-channel `ResourceMask` preemption) for in-flight steps, closing the ADR-0007 cancellation barrier with zero 1-tick lag. Prepare every participant before calling `publish_commit` on any of them (`prepare_commit` merges worker traces so `publish_commit` no longer borrows `&batches`).

   ```rust
   let prepared_k = kernel.prepare_commit(&plan, &batches)?;
   let outcome = planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed_step)?;
   let prepared_h = planner.prepare_commit(tick, outcome)?;
   let report = kernel.publish_commit(prepared_k, &mut trace, digests.as_mut());
   planner.publish_commit(prepared_h);
   ```

6. **Advance host state and stage diffusion.** Reconcile `kernel.committed_slots()` and `kernel.committed_events()`, then advance deterministic movement. Run `grid.step_slice(tick, cell_budget, SimdMode::Auto)?` and `graph.step_slice(tick, edge_budget)?` for publication at `t + 1`. For one `EveryTick` update per tick, allow enough work for a full pass. The sandbox uses `u32::MAX` for the grid. A partial pass becomes visible the tick after it finishes. Capture the clean `t + 1` snapshot before accepting new edits.

On failure discard unused prepared tokens. Core retains queued inputs on failed preparation. Earlier spatial publication, edits and sliced work can already have changed state. For a full retry restore **all** participants and host state from the clean anchor and replay inputs once. Keep irreversible effects behind settlement.

---

## 6. Rollback Rings (`reelback-core`), Branch Epochs & `EffectDelivery`

### Preallocated History Ring & Uniform 7-Runtime CoW Recycling

Allocate a fixed-size ring of `R` snapshot bundles at startup—all seven runtimes share infallible `alloc_snapshot()` (`kernel.alloc_snapshot()`, `grid.alloc_snapshot()`, `flow.alloc_snapshot()`, `graph.alloc_snapshot()`, `eqs.alloc_snapshot()`, `planner.alloc_snapshot()`, `crowd.alloc_snapshot()`), `capture`, `prepare_restore`, `publish_restore`, and single-participant `restore`:

> **Fast local rollback vs. audited snapshots**: `Kernel`, `ChunkedGridField`, `FlowField`, and `CrowdWorld` expose two capture modes. Use `capture(&mut slot)?` on the hot rollback ring to skip hashing (`canonical_digest()` is `None`; CoW restores run in microseconds). Use `capture_with_digest(&mut slot)?` only when you need a BLAKE3-verified snapshot (for Wire v1 `KRISIXDL` delta bases, cross-ISA audits, or debug assertions).
>
> Call fail-closed `grid.recycle(&mut ring[slot].grid)?` (and `flow.recycle` / `crowd.recycle`) before dropping a retired CoW snapshot. Capturing into a valid slot from the same pool also recycles its old page references. Retaining unused snapshots can exhaust the pool and return `CapacityExceeded`. Keep host kinematics, ordered inputs, and unsettled effects aligned with the same ring anchors.

### Joint Restore Barrier & Opt-In `krisix::reconcile`

When rewinding to `restore_tick` (the first tick that will be replayed), prepare every participant first, then advance the host callback table (`CallbackEpochTable::on_restore`) and discard speculative deferred effects (`EffectDeliveryReconciler::on_rollback`) inside the publish barrier. Both helpers live in `#![no_std]` `krisix::reconcile` and stay strictly outside simulation snapshots and BLAKE3 digests:

```rust
// 1. Validate & prepare EVERY participant before mutating any state:
let pk = kernel.prepare_restore(&slot.core)?;
let pg = grid.prepare_restore(&slot.grid)?;
let graph_restore = graph.prepare_restore(&slot.graph)?;
let pe = eqs.prepare_restore(&slot.eqs)?;
let ph = planner.prepare_restore(&slot.htn)?;

// 2. Publish atomically, rebind surviving pre-restore callbacks, and discard
//    speculative deferred effects (delivered DeduplicatedEdge IDs stay in ledger):
kernel.publish_restore(pk);
grid.publish_restore(pg);
graph.publish_restore(graph_restore);
eqs.publish_restore(pe);
planner.publish_restore(ph);
callbacks.on_restore(restore_tick, |key| kernel.validate_feedback(key).is_ok())?;
reconciler.on_rollback(restore_tick);
```

### Retiring callbacks at rollback

**D9 counter reuse.** Rewinding from tick 15 to tick 10 restores the activation and execution counters. A task launched at tick 12 on the abandoned branch and a new execution during replay can share the same `(activation_id, execution_id)` and even the entire `FeedbackKey`. Rebinding a late callback by key alone would let the old task settle the new execution.

1. Register each async task via `callbacks.register(origin_tick, key)?` and pass only its monotonic `RegistrationId` to the async task. Keep `CallbackEpochTable` outside snapshots and simulation digests.
2. Inside the joint restore barrier (only after all `prepare_restore` calls succeed), call `callbacks.on_restore(restore_tick, |key| kernel.validate_feedback(key).is_ok())?`. This bumps `HostBranchEpoch`, keeps only surviving `origin_tick < restore_tick` executions, and retires every abandoned-branch handle immediately. See [ADR-0006](adr/0006-rollback-feedback-and-effect-delivery.md).
3. When a callback arrives, call `callbacks.admit_into(registration_id, status, &mut kernel)?`. It verifies both the current branch epoch and live execution identity, queues `ActionFeedback`, and closes terminal registrations automatically (keeping them retryable on `MandatoryOverload`).

### Handling All Three `EffectDelivery` Policies

Use `EffectDeliveryReconciler` (or match `IntentEvent::Enter(slot, delivery)` directly). Feed each tick's committed events to `reconciler.ingest_tick(...)` and release confirmed side effects with `reconciler.advance_settlement(...)`:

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
| `DeduplicatedEdge` | Handled by `EffectDeliveryReconciler::ingest_tick` with a bounded ledger and explicit `EdgeOverflowPolicy::{EvictOldest, SuppressNew}`—never returns an admission error; `advance_settlement` prunes settled IDs. | Weapon muzzle flash, hit-confirm audio, one-shot projectile VFX, cooldown popups. |
| `DeferredUntilSettlement` | Queued by `EffectDeliveryReconciler::ingest_tick` in a bounded buffer, trimmed by `on_rollback(restore_tick)`, and flushed in `(tick, publication)` order by `advance_settlement(settled_tick, ...)`. **Lossless writes**: check `report.overflowed_deferred == 0` (size `deferred_cap` for the worst-case unsettled window) or persist pending settlements externally and apply them idempotently. | Authoritative economy writes, achievements, analytics, external RPCs. |

> **Keep delivery ledgers strictly outside deterministic simulation admission**: A `DeduplicatedEdge` ledger and its confirmation watermark (`settled_tick`) are **host-local presentation state**. `EffectDeliveryReconciler::ingest_tick` is intentionally non-blocking (`ReconcileTickReport` reports evictions/suppressions without ever failing `Kernel::publish_commit`) so peers with slower confirmation latency never diverge. Use `kernel.intent_digest()` / `snap.intent_digest()` (identical to `StageId::IntentPublication`) to verify canonical pre-filter committed intents independently of delivery filtering.

---

## 7. Single-Component ECS / Bevy Integration Blueprint

Krisix intentionally omits `bevy_ecs` from its published crates so it works equally well in custom C++/Rust engines, macroquad, Godot GDExtension, or Bevy. In Bevy, a thin single-component adapter is all you need:

```rust
// In your game crate (depends on `bevy` and `krisix`):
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
    // (no `Box::leak` required; reload levels cleanly by dropping `AiRuntime`).
    pub brain: Arc<CompiledBrain<'static>>,
    pub kernel: Kernel<'static, 'static>,
    pub batch: BatchOutput<'static>,
    pub tick: u64,
    pub trace_enabled: bool,
}

// Per-agent HTN planners can similarly use `HtnPlanner::new_shared(Arc::clone(&domain), ...)`
// directly inside a `'static` ECS Component or table without self-referential lifetimes.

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

When despawning an agent, pair `kernel.despawn_agent(id)?` (or atomic `despawn_agents`) with `eqs.cancel_agent_queries(id)` AND retire/drop that agent's `HtnPlanner` (if any) before stepping queries or reusing the `AgentId`. `EqsPool::cancel_agent_queries` releases all of that agent's query slots and prevents late wakeups, while retiring its planner avoids leaving a dangling in-flight `FeedbackKey` (which causes `resolve_step_commit_outcome` to return `HtnError::InvalidSettlement`). Publish previous spatial work before projecting the Bevy read view, then stage the next pass after movement.

### Large-Scale / Total War Battles (`Kernel` + `FlowField` + `CrowdWorld`, 10,000–50,000+ Units)

Do **not** register 50,000 raw individual soldiers as separate `Kernel` agents—each `Kernel` agent carries full multi-channel state, cooldowns, slots, quota arbitration, and full-copy rollback snapshots (`~55–150 MB` at 50k agents), and untargeted soldier actions leave horizontal target-SIMD lanes idle. Instead, mirror the hierarchical command model used in *Total War* and *Supreme Commander* across Krisix's `v0.2.0` crates:

| Battlefield Tier | Cardinality | Krisix `v0.2.0` Mapping |
| --- | --- | --- |
| **Army / Theater Commander** | 2–8 armies | `HtnPlanner` + dynamic-weight `TacticalGraphField` + `EqsPool` (0.2–2 Hz strategic orders) |
| **Regiments & Heroes** | 40–400 regiments (`200 × 250 = 50,000` soldiers) | `Kernel` agents with Target-Paired IAUS, `ResourceMask` formation locks, `QuotaKeying` squad/siege slots, dynamic `set_agent_cadence` LOD, and next-frame crowd histograms (`action_counts_into` / `group_summaries_into`) |
| **Influence & Siege Navigation** | `256 × 256 × 4` influence + `256 × 256 × 2` siege flow | `ChunkedGridField` (per-layer `with_layer_diffusion`, `visit_region`/`top_k_into`, `splat_stamp_ex`) + weighted multi-goal `FlowField` (`set_weighted_goal`, `shift_origin`, `sample_direction_smooth`, `105.5 µs` mid-slice Tile-CoW restore) |
| **Mass Individual Soldiers** | 10,000–50,000+ soldiers | `krisix-crowd::CrowdWorld` evaluating contiguous `(archetype, group)` runs with full-width cross-unit SIMD, per-group `CrowdGroupCadence`, and stable `out.transitions()` streams (`2.87 ms` at 4T for 50k soldiers, `3.4 µs` CoW restore) |

Recommended frame pipeline for tiered mass battles:

1. **Tick `F` Joint Publish (`Kernel` + `FlowField` + `CrowdWorld`)**: Run 50–200 regiments in `Kernel` sampling `ChunkedGridField::{sample_gradient, sample_batch}`, `FlowField::{sample_flow_batch, sample_direction_smooth}`, and previous-frame `CrowdWorld::{action_counts_into, group_summaries_into}` strength/morale summaries. Prepare **every** participating runtime (`Kernel`, `FlowField`, `CrowdWorld`) before calling `publish_commit` on any of them—never mutate `CrowdWorld` orders or cadence between `prepare_commit` and `publish_commit`!
2. **Post-Publish F+1 Order Projection**: Only **after** every tick `F` participant has finished `publish_commit`, buffer committed commander intents and call `CrowdWorld::set_group_orders` (plus `CrowdWorld::set_group_cadence` for distant-regiment LOD) before calling `CrowdWorld::plan_tick` for tick `F+1`.
3. **Mass Soldiers (`krisix-crowd::CrowdWorld`)**: Spawn soldiers of each regiment contiguously so 256-unit `CrowdPage`s form full-width homogeneous `(archetype, group)` SIMD runs. Fan out `plan.worker_range(w, num_workers)` across `1..=16` threads (entering `DeterministicFpGuard` on every worker), iterate `out.transitions()` for stable `(unit, group, previous, current)` animation/combat triggers, use `CrowdWorld::despawn_units` / `set_group_sleep` for casualties and LOD (**zero** `CrowdPage` CoW copies), and use `capture()` / `prepare_restore` / `recycle` for microsecond local rollback. See [`crates/krisix-crowd/examples/crowd_50k_regiments.rs`](../crates/krisix-crowd/examples/crowd_50k_regiments.rs).

---

## 8. Portable Checkpoints (Wire v1 `KRISIXCP`) & Desync Debugging

### Zero-Copy Checkpoint Encoding with `SectionWriter::push_with`

Use `SectionWriter::push_with` to write `CORE` and extension sections (Wire v1, section `schema_version = 1`) directly into one preallocated `KRISIXCP` byte slice without intermediate `Vec` allocations:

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

The example stores Core and grid only. Add every section that affects future decisions with `SectionFlags::REQUIRED`, in ascending `SectionKind` order. See the [ECS example](../sandbox/src/bin/ecs_integration.rs) for a four-party round trip including a live query.

On load, call `EnvelopeView::parse_with_support` with supported schema versions, check `cp_view.header().magic == KRISIXCP_MAGIC` and reject missing required payloads. With preallocated storage, `decode_snapshot_payload_into`, `decode_eqs_checkpoint_into` and `decode_htn_checkpoint_into` fill snapshots without allocating. Use `prepare_grid_wire_restore`, `prepare_flow_wire_restore`, and `prepare_crowd_wire_restore` when joining multiple participants in one restore barrier; for single-runtime recovery you can use the one-step wrappers `restore_grid_wire`, `restore_grid_delta`, `restore_flow_wire`, and `restore_crowd_wire`. Compare canonical digests after publishing, including `eqs.canonical_digest()`.

### 7-Runtime Wire v1 Checkpoint Quick Reference

All seven runtimes follow two symmetric Wire v1 patterns: **direct-snapshot runtimes** (`Kernel`, `TacticalGraphField`, `EqsPool`, `HtnPlanner`) encode/decode through a snapshot slot, while **Tile/Page-CoW runtimes** (`ChunkedGridField`, `FlowField`, `CrowdWorld`) encode directly from `&Runtime` and restore via two-phase `prepare_*_wire_restore` + `publish_*_wire_restore` (or one-step `restore_*_wire`):

| Runtime (`SectionKind`) | Encode Input | Zero-Alloc Encoder (`#![no_std]`) | Owned Encoder (`alloc`) | Restore Path (Joint Barrier / Single) |
| --- | --- | --- | --- | --- |
| `Kernel` (`CORE`) | `&KrisixSnapshot` | `snapshot_payload_len`, `encode_snapshot_payload` | `encode_snapshot_payload_owned`, `encode_core_checkpoint_owned` | `decode_snapshot_payload_into` -> `prepare_restore` + `publish_restore` (`restore`) |
| `ChunkedGridField` (`SPATIAL_GRID`) | `&ChunkedGridField` | `grid_checkpoint_len`, `encode_grid_checkpoint` | `encode_grid_checkpoint_owned` | `prepare_grid_wire_restore` + `publish_grid_wire_restore` (`restore_grid_wire`) |
| `TacticalGraphField` (`SPATIAL_GRAPH`) | `&GraphSnapshot` | `graph_checkpoint_len`, `encode_graph_checkpoint` | `encode_graph_checkpoint_owned` | `decode_graph_checkpoint_into` -> `prepare_restore` + `publish_restore` (`restore`) |
| `EqsPool` (`SPATIAL_EQS`) | `&EqsSnapshot` | `eqs_checkpoint_len`, `encode_eqs_checkpoint` | `encode_eqs_checkpoint_owned` | `decode_eqs_checkpoint_into` -> `prepare_restore` + `publish_restore` (`restore`) |
| `FlowField` (`SPATIAL_FLOW_FIELD`) | `&FlowField` | `flow_checkpoint_len`, `encode_flow_checkpoint` | `encode_flow_checkpoint_owned` | `prepare_flow_wire_restore` + `publish_flow_wire_restore` (`restore_flow_wire`) |
| `HtnPlanner` (`HTN_PLANNER` / `HTN_PLANNER_SET`) | `&HtnSnapshot` (`&[&HtnSnapshot]`) | `htn_checkpoint_len`, `encode_htn_checkpoint` (`encode_htn_planner_set`) | `encode_htn_checkpoint_owned` (`encode_htn_planner_set_owned`) | `decode_htn_checkpoint_into` (`decode_htn_planner_set_into`) -> `prepare_restore` + `publish_restore` (`restore`) |
| `CrowdWorld` (`CROWD_STATE`) | `&CrowdWorld` | `crowd_checkpoint_len`, `encode_crowd_checkpoint` | `encode_crowd_checkpoint_owned` | `prepare_crowd_wire_restore` + `publish_crowd_wire_restore` (`restore_crowd_wire`) |

### One-Line Owned Wire Encoding (`alloc`) for Save/Net Callbacks

When an engine's save-game or resource-checkpoint hook gives you `&R` (immutable borrow) and expects an owned `Vec<u8>`, use the `encode_*_owned` convenience wrappers instead of sizing and truncating manually: `encode_brain_payload_owned`, `encode_snapshot_payload_owned`, `encode_core_delta_owned`, `encode_core_delta_envelope_owned` (`krisix::wire_codec`), `encode_grid_config_owned`, `encode_grid_checkpoint_owned`, `encode_grid_delta_owned`, `encode_graph_checkpoint_owned`, `encode_eqs_checkpoint_owned`, `encode_flow_checkpoint_owned` (`krisix_spatial::wire_section`), `encode_domain_payload_owned`, `encode_htn_checkpoint_owned`, `encode_htn_planner_set_owned` (`krisix_htn::wire_section`), and `encode_crowd_config_owned`, `encode_crowd_checkpoint_owned` (`krisix_crowd::prelude`). For high-frequency local rollback rings (especially 50k-unit `CrowdWorld` or `256×256` `FlowField`), prefer an internal preallocated CoW snapshot ring (`capture` / `prepare_restore` / `recycle`) over byte serialization.

### Multiple HTN planners in one checkpoint

Capture each planner into a snapshot array in strictly increasing `AgentId` order. Duplicate and out-of-order IDs fail validation. Include one required `SectionKind::HTN_PLANNER_SET` in the directory count and reserve its payload length along with the other sections. The example uses preallocated arrays on both hosts.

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

// Receiver, after validating the envelope and required section.
let count = decode_htn_planner_set_into(payload, &mut slots.each_mut())?;
if count != planners.len() {
    return Err("unexpected planner count".into());
}
```

Use `decode_htn_planner_set_count` only for sizing. Check the decoded count against the expected roster, then call `prepare_restore` for each corresponding planner. Publish only after every participant succeeds.

### Incremental Core and Grid checkpoints (Wire v1 `KRISIXDL`)

Keep the base Core snapshot (`kernel.capture_with_digest(&mut base_core)?`) and call `grid.capture_with_digest(&mut base_grid)?` before advancing. Keep that grid snapshot pinned in the same pool through encoding, then call `grid.recycle(&mut base_grid)?` when history releases it. With preallocated buffers the `#![no_std]` codecs need no heap allocation.

```rust
use krisix::wire::KRISIXDL_MAGIC;
use krisix::wire_codec::{apply_core_delta_into, core_delta_len, encode_core_delta};
use krisix_spatial::wire_section::{
    encode_grid_delta, grid_delta_len, prepare_grid_delta_restore, publish_grid_delta_restore,
};

let size = SectionWriter::envelope_len(2,
    core_delta_len(&base_core, &target_core)? + grid_delta_len(&base_grid, &grid)?)?;
let mut writer = SectionWriter::new(&mut wire_buf[..size], KRISIXDL_MAGIC, 2)?;
writer.push_with(SectionKind::CORE, CORE_SCHEMA_VERSION, SectionFlags::REQUIRED,
                 |out| encode_core_delta(&base_core, &target_core, out))?;
writer.push_with(SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION, SectionFlags::REQUIRED,
                 |out| encode_grid_delta(&base_grid, &grid, out))?;
let bytes = writer.finish()?;

// Receiver, with a separate destination slot and both validated payloads.
apply_core_delta_into(&base_core, core_payload, &mut dst)?;
let pk = kernel.prepare_restore(&dst)?;
let pg = prepare_grid_delta_restore(&receiver_grid, grid_payload)?;
// For a live rewind, retire abandoned registrations under the section 6 barrier.
kernel.publish_restore(pk);
publish_grid_delta_restore(&mut receiver_grid, pg);
```

Check `KRISIXDL_MAGIC`, required kinds and schemas before applying. Core merges into `dst` and verifies the target digest in `prepare_restore`. Grid checks the live base, reconstructed digest and spare Tile-CoW pages during preparation. A mismatched base requires the correct checkpoint. For a five-section world, include full Graph, EQS and planner-set payloads and prepare them before either publish call.

### Physical cross-ISA relay

[CI](../.github/workflows/ci.yml) sends the Linux x86_64 bundle, checkpoint, delta and `manifest.txt` to Windows x86_64, 32-bit `wasm32-wasip1 +simd128` under Wasmtime and optionally macOS arm64. To reproduce the [relay test](../crates/krisix-oracle/tests/parity.rs), run one command per host from the workspace root.

```sh
KRISIX_RELAY_EMIT="$PWD/relay-packet" cargo test --locked -p krisix-oracle --test parity -- physical_cross_isa_relay_packet --nocapture
# Transfer the whole relay-packet directory to the receiver.
KRISIX_RELAY_VERIFY="$PWD/relay-packet" cargo test --locked -p krisix-oracle --test parity -- physical_cross_isa_relay_packet --nocapture
```

The producer uses `FieldLayoutSkew(0)`. The receiver checks the three file hashes and decodes with `FieldLayoutSkew(7)`. It restores tick 12, applies the delta to tick 16 and runs 50 ticks to tick 66. At each boundary it compares nine full 32-byte BLAKE3 digests for Core, Grid, Graph, EQS, FlowField, three HTN planners and Crowd under `Scalar4` and `Auto`. With neither variable set, the test runs in memory and also checks `Wide4`.

### Compiler Diagnostics, Symbol Provenance & Pinpointing Cross-Machine Desyncs

Before shipping or cooking an asset bundle in CI, run `BrainBuilder::diagnose()`, `HtnDomainBuilder::diagnose()`, `CrowdConfigBuilder::diagnose()`, and `krisix_cook::validate::diagnose_bundle(&built, &extras)` to collect all independent structural errors and static lint warnings (`UnreachableScope`, `UnusedAction`, `UnusedQuotaPool`, `CrowdUnusedAction`) in a single pass.

Compare two full Wire v1 `KRISIXCP` snapshots at the same tick (materializing any deltas first). `DecodedBundle::diff_options()` automatically binds independent symbol provenance hashes (`symbols_brain_hash`, `symbols_htn_domain_hash`, `symbols_crowd_config_hash`) and `spatial_grid` geometry; call `.with_flow_config(&flow_cfg)?` for 2.5D flow-field coordinate paths. Enable `spatial`, `htn`, and `crowd` on `krisix-cook` for structural diffs across all sections:

```rust
use krisix_cook::diff::diff_checkpoints;

let options = decoded.diff_options()?;
let report = diff_checkpoints(left_cp, right_cp, &limits, decoded.symbols.as_deref(), options)?;
print!("{report}");
```

You can also run the standalone diff CLI from the `sandbox/` workspace:

```sh
cargo run --manifest-path sandbox/Cargo.toml --bin krisix_diff -- left.krisixcp right.krisixcp --bundle bundle.krisixbn
```

1. Compare `kernel.canonical_digest()` (and `grid.canonical_digest()`, `planner.canonical_digest()`) at the end of each tick. When you want to verify committed pre-filter intent output (`committed_slots` + `committed_events`) independently of queued host inputs or delivery ledgers without allocating a `StageDigestBuffer`, call `kernel.intent_digest()` (or `snap.intent_digest()` on any captured/decoded `KrisixSnapshot`).
2. To inspect *"why did agent X pick action A instead of B?"* on demand without slowing down the hot scoring loop, call the inherent method `kernel.explain_agent_scoring_into(...)` (or `kernel.explain_agent_scoring(...)` with `alloc`) against the same frozen `WorldView` and `Tick` to evaluate **committed-state** Stage 2 scoring (yielding per-candidate `DecisionDisposition` and per-axis `ConsiderationBreakdown`; note that mid-tick Stage 1 scope transitions or slot writes are reflected once committed), or run `planner.step_plan_traced` with a bounded `HtnTraceSink` for HTN backtracking events:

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
3. When a divergence occurs, re-run the failing tick window with a `StageDigestBuffer` (pass `record_stage_digests = true` to `plan_tick`, allocate `StageDigestBuffer::STAGES_PER_TICK` entries per tick, and verify `!buf.is_truncated()`):
   - Compare the 7 per-stage digests (`StageId::FreezeValidate` .. `StageId::IntentPublication`) to identify the **exact first divergent stage**.
   - Enable a `TraceSink`. Structured `TraceEvent { detail: TraceDetail, .. }` records Stages 0–5 directly and hydrates in one call via `symbols.hydrate_trace(event)`. Hydrate committed intent edges separately with `hydrate_intent_event`.
   - Check that both peers entered `DeterministicFpGuard`, used the same `CompiledBrain` hash, and sorted `WorldView::gather_candidates` / `gather_candidates_into` identically.

### v0.2.0 Wire v1 Scope Notes

- **Wire v1 layout refresh**: `v0.2.0` retains `version = 1` framing and `schema_version = 1` across all sections while updating section layouts incompatibly with `v0.1.0`. Re-cook `v0.1.0` assets and checkpoints rather than mixing `v0.1.0` and `v0.2.0` payloads.
- **Matching peer `KernelConfig`**: Peers restoring a `KRISIXCP` checkpoint must bind the same `CompiledBrain` hash and matching `KernelConfig` capacity/mandatory bounds so post-restore capacity and overload semantics match identically.

---

## 9. Production Pre-Flight Checklist

- [ ] `DeterministicFpGuard::enter()` is scoped on the main simulation thread **and** every worker thread calling `run_batch`, `step_slice`, or `Kernel::explain_agent_scoring_into`.
- [ ] All ECS/network inputs (`spawn_agent`, `push_event`, `push_feedback`, `gather_candidates` / `gather_candidates_into`) are fed in canonical deterministic order (sorted by `AgentId` / `TargetKey`).
- [ ] `MandatoryLimits` satisfies the ADR-0004 five-class simultaneous bound including sleepers.
- [ ] `GridConfig::tile_pool_pages` includes headroom above `min_tile_pool_pages()`, and the rollback ring calls `grid.recycle` (plus `flow.recycle` / `crowd.recycle`) before dropping retired CoW snapshots.
- [ ] Publish F+1 spatial results before front edits. Use `planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed_step)?` before joint Core/HTN publication. Revalidate EQS results against the live source stamp.
- [ ] Any overridden `WorldView::read_input_batch` / `spatial_probe_batch` is tested for bit-exact parity against scalar `read_input` / `spatial_probe` across both 4-lane and 8-lane chunk lengths and fails closed on undersized `out` buffers.
- [ ] Rollback recovery calls `prepare_restore` on **all** participants before `publish_restore`, calls `CallbackEpochTable::on_restore` to retire abandoned registrations, and calls `EffectDeliveryReconciler::on_rollback` before replay.
- [ ] `DeduplicatedEdge` effects are deduplicated in a host-local non-blocking ledger (`EffectDeliveryReconciler` or equivalent) decoupled from deterministic simulation admission and fault latches, and `DeferredUntilSettlement` effects wait for `tick <= settled_tick`.
- [ ] Shipping assets strip `DEBUG_SYMBOLS` (`with_symbols(false)`), while dev/CI retains them for trace hydration.
- [ ] Your CI runs `cargo nextest` + cross-ISA digest checks for every target platform you ship.
