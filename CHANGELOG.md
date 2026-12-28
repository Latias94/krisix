# Changelog

All notable user-visible changes to Krisix are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Krisix adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Pre-filter intent digest helpers (`krisix`)**: Added zero-allocation `#![no_std]` `Kernel::intent_digest(&self) -> [u8; 32]` and `KrisixSnapshot::intent_digest(&self) -> Option<[u8; 32]>` hashing canonical committed intents (`committed_slots` in `(AgentId ASC, ChannelId ASC)` order plus `committed_events`) under domain `kernel.intent.v1`, sharing the canonical field encoder with `StageId::IntentPublication` without requiring a `StageDigestBuffer` or modifying Wire v1.

### Documentation

- Clarified in the bilingual Host Integration Guides (`docs/host-integration.md`, `docs/host-integration.zh-CN.md`) that host `DeduplicatedEdge` delivery ledgers and confirmation watermarks are presentation-layer state and must stay decoupled from deterministic simulation admission and fault latches.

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
