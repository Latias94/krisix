# Krisix contributor guide

## Verification

Run from the workspace root with Rust 1.88 or newer, cargo-nextest,
Python 3.9 or newer and the wasm32-unknown-unknown target installed.

```sh
python3 ci/check_boundaries.py --self-test
python3 ci/check_boundaries.py
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo nextest run --workspace --all-features
cargo nextest run --workspace --profile fast
cargo test --workspace --doc --all-features
cargo check --target wasm32-unknown-unknown -p krisix --no-default-features
cargo check --target wasm32-unknown-unknown -p krisix-spatial --no-default-features
cargo check --target wasm32-unknown-unknown -p krisix-htn --no-default-features
cargo check --target wasm32-unknown-unknown -p krisix-crowd --no-default-features
cargo check --target wasm32-unknown-unknown -p krisix-search --no-default-features
RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown -p krisix -p krisix-crowd --no-default-features
```

Use the fast profile during iteration. Run the full matrix for integration.
WASM checks verify compilation. Count only executed backends for parity.

## Repository contracts

- Ship six crates together at `v0.3.0`. Keep `krisix` at depth zero and
  all four runtime extensions (`krisix-spatial`, `krisix-htn`, `krisix-crowd`,
  `krisix-search`) directly above it at depth one. Only `krisix-cook` (depth two)
  may depend on multiple extensions. The unpublished `krisix-oracle` tests all
  six from outside that DAG.
- All six use `#![forbid(unsafe_code)]`. Keep the allocator exception in
  the oracle's standalone counting test. Keep reference logic independent.
- Build the five runtime crates with `#![no_std]` and empty defaults.
  Reserve storage before ticking. Capacity failures return typed errors.
  Keep ECS, Tokio and thread pools in the host and Serde in the cooker.
  Use stable key order for runtime data instead of HashMap or HashSet.
- Use mandatory `verim` for deterministic math and five-backend SIMD.
  The host scopes a `DeterministicFpGuard` per participating thread.
  Preserve axis order, canonical zero and software subnormal handling.
- Treat `AgentId` and `PhaseSlot` as stable. Discard `AgentIdx` after each
  batch. Compare and retain the complete action and target pair.
- Keep `plan_tick -> run_batch -> commit_tick` a single-commit pipeline.
  Workers only propose. Resolve channels and masks before global quotas.
  Admit all mandatory work before spending the optional cadence budget.
- Commit and restore together across extensions. Validate all, prepare all,
  then publish all. Failed preparation preserves state and pending feedback.
  Heavy sliced results first become visible in the next frame.
- Keep history in the host. Hash canonical logical fields with pure BLAKE3.
  Host branch epochs and physical layouts stay outside simulation digests.
  Require every wire section that influences future decisions.

## Release sequence

M0–M5 qualified `v0.1.0` across core, spatial, HTN, crowd, wire, and cook.
`v0.2.0` refreshes the Wire v1 section layouts (`schema_version = 1`), adds
explainability, declarative `serde` authoring, host reconciliation, and
cross-extension parity.
`v0.3.0` adds 24-byte flat `TargetKey::Positioned`, dual-pool atomic
`QuotaBindings` & 8-mode `QuotaKeying`, host-driven `SlotKey::Group`
blackboards, shared `CooldownGroupId`s, `CrowdGroupWeightOverlay`, Stage 2
Top-K ranking (`TopKSoftmax`, `TopKFallback`), `ActionWeightOverlay`,
`DecisionSet`, immediate spatial/HTN queries, forward bounded `FlowField` &
`TacticalGraphField` reachability, true zero-CoW static grid layers, the
depth-1 `krisix-search` lookahead crate (with PV-safe TT & `ActorAction`),
16-table `DEBUG_SYMBOLS`, paired `krisix_eval`, and real `shootout` adapters.
Keep benchmark, comparison, fuzz and sandbox workspaces isolated.

## Architecture map

| Change area | Read first |
| --- | --- |
| Ownership, data flow and milestone exits | [Architecture](ARCHITECTURE.md) |
| Accepted decisions and replacement procedure | [ADR index](docs/adr/README.md) |
| Workloads, mutation tests and parity | [Qualification contract](bench/README.md) |
| Dependency closure and source boundaries | [Boundary gate](ci/check_boundaries.py) |
| Deterministic operations and collections | [Clippy policy](clippy.toml) |
| Licenses, sources and feature bans | [Dependency policy](deny.toml) |
| Timeouts and test concurrency | [Nextest profiles](.config/nextest.toml) |
