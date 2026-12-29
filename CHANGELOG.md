# Changelog

All notable user-visible changes to Krisix are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Krisix adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-29

### Highlights

- **Wire v2 across all five coordinated crates**: Preserves envelope framing `version = 1` (`KRISIXBN`, `KRISIXCP`, `KRISIXDL`) while advancing every section payload (`CORE`, `SPATIAL_*`, `HTN_*`, `CROWD_*`, `DEBUG_SYMBOLS`) to `schema_version = 2` with uniform 7-runtime snapshot lifecycles and full cross-ISA determinism over `verim 0.4`.
- **Expressive squad/entity AI & explainability (`krisix`)**: Adds 6-mode `QuotaKeying` (global, target, group, and slot partitions), blackboard-driven `InputSource::Slot` & `OnSlotCompare`, streaming `WorldView::gather_candidates_into`, ranked reservation fallback, structured `TraceDetail` + on-demand `krisix::explain`, live `try_hot_reload_brain`, and opt-in `#![no_std]` host rollback bookkeeping (`krisix::reconcile`).
- **Richer tactical spatial, HTN & mass-crowd runtimes**: Adds per-layer `(diffusion, decay)`, region queries & typed stamps on `ChunkedGridField`, dynamic `TacticalGraphField` edge weights, weighted multi-goal `FlowField` with `shift_origin` & smooth gradients, context-aware local `EqsPool` generators & dual budgets, HTN `resolve_step_commit_outcome`, method executing monitors & `HtnTraceSink`, and Crowd stable transition streams, per-group cadence & commander histograms.
- **Declarative `serde` authoring & 14-table debug symbols (`krisix-cook`)**: Introduces `authoring::BundleDocument::compile()` behind the isolated `serde` feature, expands `DEBUG_SYMBOLS` to 14 tables across Core/HTN/Crowd, adds hot-reload compatibility classification (`classify_*_compatibility`), and updates `diff_checkpoints` for every Wire v2 field.

### Breaking Changes & Migration Guide (`v0.1.0` -> `v0.2.0`)

- **Wire v2 section schema cutover**: All `KRISIXBN`, `KRISIXCP`, and `KRISIXDL` section payloads now require `schema_version = 2` inside the v1 envelope; re-cook `v0.1.0` bundles and regenerate persisted checkpoints rather than mixing v1 and v2 payloads.
- **`krisix` pipeline & snapshot signatures**: `Kernel::plan_tick(world, tick, optional_budget, record_stage_digests: bool)` now takes a `bool` instead of `&mut trace` and `Option<&mut StageDigestBuffer>`, `Kernel::publish_commit(prepared, &mut trace, digests)` drops the `&batches` parameter (worker traces merge in `prepare_commit`), `Kernel::alloc_snapshot()` is now infallible (returns `KrisixSnapshot<'static>` directly), `Kernel::{capture_snapshot, restore_snapshot}` are unified as `Kernel::{capture, capture_with_digest, restore}`, and `PreparedProposalVerdict` replaces `accepted: bool` with `outcome: VerdictOutcome` (use `verdict.is_accepted()`).
- **Uniform 7-runtime CoW recycling & digest getters**: `ChunkedGridField`, `FlowField`, and `CrowdWorld` replace `try_recycle` with fail-closed `recycle(&mut snap) -> Result<..., ...>`, make `alloc_snapshot()` infallible across all 7 runtimes, and return `Option<[u8; 32]>` from `HtnSnapshot::canonical_digest()` (uniform with Core, Spatial, and Crowd snapshots).
- **`krisix-spatial` struct & EQS updates**: `GridConfig` and `GraphConfig` add `layer_params: [Option<LayerDiffusion>; MAX_LAYERS]`, `FlowField` goals store `FlowGoal { cell, base_cost }`, `EqsRequest` adds `generator: EqsGenerator` and `tag: u32`, EQS scoring closures receive `EqsScoreContext`, and `propose_reservation_from_eqs` is superseded by ranked `reservation_proposals_into` paired with `Kernel::push_external_proposals`.
- **`krisix-htn` & `krisix-crowd` updates**: `MethodDef` adds `exec_cond_start` and `exec_cond_len` (use `0` to disable monitoring) and caller-owned `PlannerBuffers` adds `working_monitors`, `staged_monitors`, and `active_monitors` (sized by `PlannerRequirements::monitor_slots`); `CrowdDecision` now carries `(unit, group, previous, current)` with `CrowdBatchOutput::transitions()`, and `CrowdWorld` borrowed buffers add `cfg.cadence_capacity()` group cadence slots.
- **`krisix-cook` trace hydration & removals**: `DebugSymbolTable::hydrate_trace(event)` now takes a single structured `TraceEvent` (dropping the two `Option` parameters); removed dead types `SnapshotContract`, `CommitReport` alias, `NodeId`, `CoverSlot`, and `EngagementSlot`.

### Added

- **Core (`krisix`)**: Added `GroupId`, `SpawnOptions`, `spawn_agent_in_scope`, `spawn_agent_with_options`, `set_agent_group`, `agent_group`, 6-mode `QuotaKeying` (`Global`, `ByTargetSlot`, `ByTarget`, `ByGroup`, `ByGroupAndTarget`, `ByGroupAndSlot`), generalized `LeaseKey { pool, group, target }`, `lease_by_id`, and `push_external_proposals` for ranked single-tick fallback.
- **Core (`krisix`)**: Added `SlotKey`, `SlotUpdate`, `read_slot`, `set_agent_slots`, `InputSource::Slot`, `TransitionTrigger::OnSlotCompare`, `WorldView::gather_candidates_into` (`CandidatePage`), `committed_continuous_slots`, `prepared_scope`, `prepared_enters`, `validate_snapshot`, and live `Kernel::try_hot_reload_brain`.
- **Core (`krisix`)**: Added zero-allocation pre-filter `Kernel::intent_digest(&self) -> [u8; 32]` and `KrisixSnapshot::intent_digest(&self) -> Option<[u8; 32]>` matching `StageId::IntentPublication` (`brain_hash` + `min_next_tick` + committed slots + events) without requiring a `StageDigestBuffer`, plus `KrisixSnapshot::{committed_events, committed_slots, agent_count, lease_count}` and `WireLimits::DEFAULT` (`const fn new`, `PartialEq`, `Eq`, `Hash`).
- **Core (`krisix`)**: Added structured `TraceDetail` across Stages 0–5 (`TraceOff == TraceOn`), on-demand Stage 2 explainability (`krisix::explain::{explain_agent_scoring_into, explain_agent_scoring}`), and opt-in `#![no_std]` host rollback reconciliation (`krisix::reconcile::{CallbackEpochTable, EffectDeliveryReconciler, EdgeOverflowPolicy}`).
- **Spatial (`krisix-spatial`)**: Added per-layer `LayerDiffusion` overrides (`with_layer_diffusion`) on `ChunkedGridField` and `TacticalGraphField`, `GridRegion` queries (`visit_region`, `top_k_into`, `arg_max_in_region`, `arg_min_in_region`), typed `splat_stamp_ex` / `splat_stamps_ex_batch`, atomic `set_walls_batch` / `set_cells_batch`, `remove_portal`, dynamic `TacticalGraphField::{set_edge_weight, set_directed_edge_weight, neighbors}`, `FlowField::{set_weighted_goal, replace_goals, shift_origin, sample_direction_smooth}` and batch mutators, `EqsPool` `EqsScoreContext`, `EqsGenerator::{FullSource, GridRadius, GraphHops}`, dual `(candidate_budget, probe_budget)` stepping (`step_queries_on_grid`, `step_queries_on_graph`, `step_queries_budgeted`, `step_queries_budgeted_with_scratch`), ranked `reservation_proposals_into`, and `SpatialError::Core`.
- **HTN (`krisix-htn`)**: Added one-call `HtnPlanner::resolve_step_commit_outcome` (and free function), `FactCondition::{ScoreGt, ScoreLt, CompareFacts}`, `FactEffectOp::{CopyFact, AddScore}`, enclosing `MethodDef` executing monitors (`exec_cond_start`/`exec_cond_len`), atomic `set_facts` with `FactChangeReport` and `facts_dirty_since_plan`, `ReplanMode`, `is_active_step_invalidated`, `has_pending_preemption`, `staged_plan`, `staged_mtr`, zero-cost `HtnTraceSink` (`step_plan_traced`), and `HtnError::Core`.
- **Crowd (`krisix-crowd`)**: Added stable `CrowdDecision` `(unit, group, previous, current)` with `transitions()`, next-frame commander summaries (`action_counts_into`, `group_summaries_into`), per-group `CrowdGroupCadence`, atomic bulk controls (`set_units_sleep`, `set_group_sleep`, `set_units_group`, `set_group_orders`, `clear_all_group_orders`, `set_unit_archetype`), and per-chunk 16-entry cross-action stack input caching.
- **Cooker (`krisix-cook`)**: Added declarative `serde` authoring (`authoring::{BundleDocument, BrainDocument, HtnDocument, CrowdDocument}` with `BundleDocument::compile()`), 14-table `DEBUG_SYMBOLS` v2 across Core/HTN/Crowd, `AssetCompatibility` (`classify_brain_compatibility`, `classify_bundle_compatibility`), Wire v2 builder combinators, and full Wire v2 structural `diff_checkpoints` coverage.

### Changed

- **7-runtime snapshot & restore token symmetry**: Unified infallible `alloc_snapshot`, `capture`, `prepare_restore`, `publish_restore`, `restore`, `mark_recycled()`, and `mutation_epoch`/`commit_epoch` staleness guards across `Kernel`, `ChunkedGridField`, `FlowField`, `TacticalGraphField`, `EqsPool`, `HtnPlanner`, and `CrowdWorld`.
- **Documentation**: Updated the bilingual [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md) ([简体中文](https://github.com/Latias94/krisix/blob/main/docs/host-integration.zh-CN.md)) and all crate READMEs for `v0.2.0` APIs, Wire v2, `krisix::reconcile`, explainability, declarative authoring, and hot-reload.

### Fixed

- **`krisix-spatial`**: Fixed `ChunkedGridField::prepare_restore` failing to recompute and verify `slot.canonical_digest` when restoring an audited snapshot captured via `capture_with_digest`.
- **`krisix`**: Fixed `KrisixSnapshot::mark_recycled()` leaving stale metadata (`brain_hash`, cached digest, and counts) populated after recycling.

### Removed

- Removed dead or superseded `v0.1.0` items: `SnapshotContract`, the `CommitReport` type alias, unused `NodeId`, dead `CoverSlot`/`EngagementSlot` placeholders, and duplicate `try_recycle` methods (replaced by fail-closed `recycle`).

### Known Limitations

- **Peer `KernelConfig` parity on restore**: Peers restoring a Wire v2 `KRISIXCP` checkpoint must bind the same `CompiledBrain` hash and matching `KernelConfig` / `MandatoryLimits` bounds for identical post-restore overload semantics.
- **External `shootout/` ecosystem adapters**: Third-party game AI crate adapters in `shootout/` remain `Uncovered` in `v0.2.0`; current comparisons run against handwritten scalar Rust baselines under a shared judge.

## [0.1.0] - 2026-12-26

### Highlights

- **Five coordinated `#![forbid(unsafe_code)]` crates at maximum DAG depth 2**: Ships `krisix` (depth 0), `krisix-spatial`, `krisix-htn`, and `krisix-crowd` (depth 1, all `#![no_std]` with `default = []`), and `krisix-cook` (depth 2, optional `serde`), built on Rust Edition 2024 (`rust-version = "1.88"`), dual `MIT OR Apache-2.0` licensing, and mandatory `verim 0.4` deterministic math.
- **5/5 cross-ISA bit-exact SIMD with 9-digest physical relay**: Verified byte-identical `KRISIXBN v1` / `KRISIXCP v1` / `KRISIXDL v1` wire outputs and all 9 canonical 32-byte BLAKE3 digests (Core, Grid, Graph, EQS, FlowField, 3×HTN, Crowd) across `Scalar4`, `Sse2`, `Avx2` (8-lane), `Neon`, and `Wasm128` on macOS `aarch64`, Windows `x86_64`, and Wasmtime `wasm32-wasip1 +simd128`.
- **Total War–scale crowd AI & 2.5D sliced FlowField**: Adds deterministic 2.5D reverse-Dijkstra `FlowField` (`256×256×2` solve in `40.9 ms`, mid-slice Tile-CoW restore in `105.5 µs` on Apple M4) and `krisix-crowd` (`50,000` soldiers × 4 actions × 3 axes + `200` regiments in `2.87 ms` at 4T, `3.4 µs` CoW restore, and **0** `CrowdPage` CoW copies on 500 scattered casualties).
- **Compiler-grade offline cooker & structural desync diffing**: `krisix-cook` separates authoring, validation, lowering, bundling, and structural checkpoint comparison with multi-error & static-lint diagnostics (`diagnose*`), `brain_hash`-bound `DebugSymbolTable` provenance, and full-section `diff_checkpoints`.

### Added

- **Core decision microkernel (`krisix`)**:
  - Target-paired IAUS horizontal SIMD scoring over mandatory `verim 0.4`, exporting validated stateless SIMD primitives (`krisix::iaus::{validate_and_canonicalize_batch_simd, eval_consideration_simd, accumulate_axis_simd, finalize_aggregate_simd, apply_weight_and_hysteresis_raw}`), six response curves (`Linear`, `Step`, `Smoothstep`, `Polynomial`, `RationalSigmoid`, `BakedLut`), three aggregators (`Product`, `CompensatedProduct`, `Minimum`), stack-allocated cross-action `AgentInputCache`, incumbent hysteresis, conservative SIMD pruning, and per-scope active-channel slicing.
  - Seven-stage single-commit `plan_tick -> run_batch -> prepare_commit / publish_commit` pipeline (`1..=16` worker-count and merge-order independent via `TickPlan::worker_range`), mandatory-before-optional five-class admission with fail-closed `MandatoryOverload`, `O(active)` sleep-bitset scheduling with `set_agent_cadence` / `agent_cadence_period`, indivisible per-agent `ResourceMask` and ordered global `QuotaPool` lease arbitration, atomic batch `Kernel::despawn_agents`, compact `LocalWinner` arbitration scratch, and `O(1)` zero-event commit fast path.
  - Observational tracing (`TraceOff == TraceOn`), canonical BLAKE3 digests, `StageDigestBuffer`, preallocated hot `KrisixSnapshot` capture/restore with joint prepare-then-publish atomicity, `KRISIXBN v1` / `KRISIXCP v1` / `KRISIXDL v1` framing (`SectionKind` `1..=10` + `100`, `SectionWriter::push_with`), and zero-alloc `#![no_std]` Core delta codecs.
- **Host ergonomics & error contracts (`krisix`, extensions, `krisix-cook`)**:
  - `core::fmt::Display` and `core::error::Error` across all six error enums (`KrisixError`, `WireError`, `SpatialError`, `HtnError`, `CrowdError`, `CookError`) plus `From<KrisixError> for CrowdError`, complete `prelude` modules on all five published crates, `Send + Sync + 'static` owned runtimes/snapshots, `O(1)` `Arc<[T]>`-backed `Clone` across `CompiledBrain`, `CompiledDomain`, `CompiledCrowdConfig`, and `DecodedBundle`, and `'static` ownership handoff via `Kernel::new_shared`, `HtnPlanner::new_shared`, `CrowdWorld::new_shared`, `BuiltHtnDomain::into_domain`, `BuiltCrowdConfig::into_config`, and `CookedBundle::{as_bytes, into_bytes}` (`AsRef<[u8]>`, `From<CookedBundle> for Vec<u8>`).
  - One-line `alloc` owned Wire v1 encoders (`encode_*_owned`) and single-runtime convenience methods (`FlowField::{commit, restore, is_open, goals, portals}`, `CrowdWorld::{restore, recycle, group_orders}`, `restore_grid_wire`, `restore_grid_delta`, `restore_flow_wire`, `restore_crowd_wire`), `#[must_use]` leak guards on all Tile/Page-CoW snapshots, and `Hash` across spatial/HTN value enums & keys.
  - Optional high-throughput `WorldView::read_input_batch` and `WorldView::spatial_probe_batch` with deferred SIMD validation, opt-in `BrainBuilder::optimize_scope_action_order`, `Kernel::prepared_verdict` / `prepared_verdicts` / `prepared_exit` joint commit/cancel barriers, typed `CompiledBrain::{action, scope, quota_pool}` lookups, `NormalizedScore` / `UtilityValue` clamping helpers, `KernelConfig::for_brain`, `Kernel::alloc_batch_output`, and `GridConfig::min_tile_pool_pages`.
- **2.5D spatial fields, FlowField, graphs & EQS (`krisix-spatial`)**:
  - Masked 2.5D chunked influence grids (`ChunkedGridField`) with chunk-direct SIMD Neumann diffusion, cross-floor portals, `sample_gradient`, `sample_batch`, atomic `splat_stamps_batch`, refcounted Tile-CoW snapshots (`capture()` for microsecond local rollback; `capture_with_digest()` for audited BLAKE3 snapshots), and `#![no_std]` `KRISIXDL v1` sparse grid deltas.
  - Deterministic 2.5D sliced reverse-Dijkstra `FlowField` with exact integer cardinal/diagonal (`10`/`14`) weights, diagonal corner-cut prevention, directed cross-floor `FlowPortal`s, strict F+1 publication, resumable lazy-digest Tile-CoW frontier snapshots, and `SPATIAL_FLOW_FIELD` Wire v1 codecs.
  - Sparse CSR tactical graphs (`TacticalGraphField`) and bounded sliced F+1 environment query pools (`EqsPool`) bound to logical `SourceStamp` with `FieldLayoutSkew`-invariant digests.
- **Bounded HTN planner (`krisix-htn`)**:
  - Deterministic total-order HTN decomposition (`HtnPlanner`) with a flat caller-bounded undo stack, fixed-budget sliced execution, F+1 visibility publication, atomic `StepCommitOutcome` continuation with full rejection isolation, and `HTN_DOMAIN` / `HTN_PLANNER` / `HTN_PLANNER_SET` Wire v1 codecs.
- **Mass-crowd AI (`krisix-crowd`)**:
  - Depth-1 `#![no_std]` data-oriented `CrowdWorld` reusing Core's stateless SIMD IAUS primitives across contiguous homogeneous `(archetype, group)` runs (`1..=16` workers, fixed 8-lane logical input blocks for ISA-invariant multi-error ordering).
  - Split top-level `alive_bits`/`sleep_bits` + 256-unit CoW `CrowdPage` storage (zero data-page CoW copies on mass `despawn_units` casualties), versioned refcounted `slots_by_id` index pool, `CrowdGroup::{Independent, Regiment(AgentId)}` with F+1 `CrowdGroupOrder` competition, microsecond lazy-digest `capture()` / `capture_with_digest()` / `prepare_restore`, and `CROWD_CONFIG` / `CROWD_STATE` Wire v1 codecs.
- **Compiler-grade offline cooker & diffing (`krisix-cook`)**:
  - Pass-separated `BrainBuilder`, `HtnDomainBuilder` (`BuiltHtnDomain` wrapping `CompiledDomain<'static>`), and `CrowdConfigBuilder` (`BuiltCrowdConfig` wrapping `CompiledCrowdConfig<'static>`), with single-pass multi-error & static-lint diagnostics (`BrainBuilder::diagnose`, `HtnDomainBuilder::diagnose`, `CrowdConfigBuilder::diagnose`, `diagnose_bundle`).
  - Unified `CookedBundle` (`cook_bundle` / `decode_bundle` with `#[non_exhaustive]` `BundleExtras`, `DecodeOptions`, and `DecodedBundle::diff_options`), provenance-bound `extract_debug_symbols_with_hash`, structural checkpoint diffing across every section including `SPATIAL_FLOW_FIELD` and `CROWD_STATE` (`diff_checkpoints` + `krisix_diff` CLI), and isolated optional `serde` support.
- **Examples, bilingual documentation & interactive WASM sandbox**:
  - Five standalone runnable crate examples (`hello_kernel`, `spatial_flow_field`, `htn_tactical_plan`, `crowd_50k_regiments`, `cook_and_diff`), full `docs.rs` `doc_cfg` metadata, bilingual English & Simplified Chinese `README` and Host Integration Guides, real-simulation showcase recordings, and an interactive bilingual WASM32 SIMD128 browser sandbox.

### Verification

- **Cross-ISA & `no_std` test matrix**: Verified `327/327` CI `nextest` + `38/38` pure `#![no_std]` tests on both Apple Silicon `aarch64` (`Scalar4`, `Neon`) and Windows 11 `x86_64` (`Scalar4`, `Sse2`, `Avx2`), plus `281/281` executed tests across all 9 `wasm32-wasip1 +simd128` binaries under Wasmtime (`Scalar4`, `Wasm128`).
- **Physical 9-digest cross-ISA relay & zero-alloc gates**: Verified **27/27** bit-exact 32-byte state digests across physical ARM64 → Windows AVX2 and ARM64 → Wasmtime SIMD128 relays, 3/3 unchanged frozen M4 Wire v1 hashes, **0** steady-state heap allocations across all four runtime crates (`zero_alloc.rs`), five independent zero-dependency pure-scalar reference oracles (`m1_ref`, `m2_ref`, `m3_ref`, `flow_ref`, `crowd_ref`), `13/13` doctests, `5/5` runnable examples, `0` rustdoc/clippy warnings, B1–B14 benchmarks, L5 playtester (`4/4` controls, `4/4` mutants), and 20,000-tick zero-drift soak (`soak20k`).

### Known Limitations

- **Peer `KernelConfig` parity on restore**: Peers restoring `KRISIXCP v1` must bind the same `CompiledBrain` hash and matching `KernelConfig` / `MandatoryLimits` bounds for identical post-restore overload semantics.
- **External `shootout/` ecosystem adapters**: Third-party game AI crate adapters in `shootout/` remain `Uncovered` in `v0.1.0`; current comparisons run against handwritten scalar Rust baselines under a shared judge.
