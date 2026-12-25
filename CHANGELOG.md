# Changelog

All notable user-visible changes to Krisix are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Krisix adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- **Workspace and Runtime Contracts**: Shipped four coordinated crates (`krisix`, `krisix-spatial`, `krisix-htn`, `krisix-cook`) with `#![forbid(unsafe_code)]`, Rust 2024 edition (`rust-version = "1.88"`), dual `MIT OR Apache-2.0` licensing, and `#![no_std]` with empty `default = []` features on all three runtime crates.
- **`krisix` Core Decision Kernel**: Implemented target-paired IAUS horizontal SIMD scoring over mandatory `verim` (`Linear`, `Step`, `Smoothstep`, `Polynomial`, `RationalSigmoid`, and `BakedLut` curves; `Product`, `CompensatedProduct`, and `Minimum` aggregations; incumbent hysteresis and provably conservative pruning), hierarchical scopes with generation-stamped transient/persistent slots, and the seven-stage single-commit `plan_tick -> run_batch -> prepare_commit / publish_commit` pipeline.
- **`krisix` Concurrency, Quotas, and Snapshots**: Added `1..=16` worker-count and merge-order independent batch evaluation, mandatory-before-optional five-class admission with atomic fail-closed `MandatoryOverload`, `O(active)` sleep-bitset scheduling, indivisible per-agent `ResourceMask` and ordered global `QuotaPool` lease arbitration, observational tracing (`TraceOff == TraceOn`), canonical BLAKE3 state digests, and preallocated `KrisixSnapshot` capture/restore with joint prepare-then-publish atomicity.
- **`krisix-spatial` Fields and EQS**: Implemented masked 2.5D chunked influence grids with chunk-direct SIMD Neumann diffusion, cross-floor portals, `O(1)` tile copy-on-write snapshots (`ChunkedGridField`), CSR tactical graphs (`TacticalGraphField`), sliced F+1 environment query pools (`EqsPool`), and `FieldLayoutSkew`-invariant canonical digests.
- **`krisix-htn` Bounded Planner**: Implemented deterministic total-order HTN decomposition (`HtnPlanner`) with a flat caller-bounded undo stack, fixed-budget sliced execution, F+1 visibility publication, atomic `StepCommitOutcome` continuation, and full plan-state rollback isolation on rejected or cancelled steps.
- **Wire v1 (`KRISIXBN v1` & `KRISIXCP v1`) and `krisix-cook`**: Frozen portable binary codecs for cooked brain/extension asset bundles and full cross-ISA simulation checkpoints with strict upfront capacity/DoS bounds, streaming BLAKE3 digest verification, `BrainBuilder` and `HtnDomainBuilder` authoring APIs, optional `DebugSymbolTable` hydration, and optional `serde` support isolated in `krisix-cook`.
- **Cross-ISA Determinism and Qualification**: Verified bit-exact `KRISIXCP v1` wire hashes and canonical state digests across all five `verim` SIMD backends (`Scalar4`, `Sse2`, `Avx2`, `Neon`, and `Wasm128`) on macOS `aarch64`, Windows `x86_64`, and `wasm32-wasip1` (`wasmtime -W simd=y`), backed by independent reference oracles (`krisix-oracle`) and isolated `bench/`, `shootout/`, `fuzz/`, and `sandbox/` verification workspaces.
