# ADR-0011: Flow Field and High-Scale Crowd Extension (`v0.1.0` Final Form)

- **Status**: Accepted
- **Date**: 2026-12-26
- **Supersedes**: Crate-count table in [ADR-0001](0001-crate-boundaries-and-verim-determinism.md) (all determinism, `#![no_std]`, `#![forbid(unsafe_code)]`, and `verim` contracts remain unchanged)

## Context

`krisix` (`Kernel`) provides a rich 7-stage, multi-channel, resource-mask, global-quota, and hierarchical `StateScope` decision microkernel tailored to `100–2,000` tactical commanders/squads/regiments per tick. Large-scale RTS and grand-tactics simulations (e.g., 200 regiments commanding `10,000–50,000` individual soldiers navigating destructible 2.5D siege maps) require two additional deterministic building blocks that do not fit comfortably inside either per-agent Core arbitration or diffusive scalar grids:

1. **Deterministic 2.5D Sliced Flow Fields** (`FlowField` in `krisix-spatial`): exact integer reverse-Dijkstra shortest-path integration across multi-floor chunked grids and weighted portals (`FlowPortal`), with strict per-tick work-unit budgets, F+1 visibility, and Tile-CoW snapshots preserving mid-slice logical search frontiers.
2. **Deterministic Mass-Crowd Decision Runtime** (`krisix-crowd`): a dedicated depth-1 crate executing full-width cross-unit `verim` SIMD IAUS scoring across `10,000–50,000+` units with single-action commitment, split `alive`/`sleep` bitmaps + 256-unit CoW data pages + versioned canonical ID indexing, F+1 one-way regiment orders projected from `krisix::pipeline::Kernel`, and `1..=16` worker parallelism.

## Decision

1. **Five-Crate Published DAG (Depth ≤ 2 Preserved)**:
   - Depth 0: `krisix` (`#![no_std]`, `default = []`, `#![forbid(unsafe_code)]`) — adds validated stateless SIMD IAUS primitives (`krisix::iaus`), atomic batch `Kernel::despawn_agents`, Stage 6 `expected_events == 0` fast-path, per-agent cross-action `InputSource::Agent` raw caching, and Wire v1 `SectionKind(8..=10)`.
   - Depth 1 (mutually independent): `krisix-spatial`, `krisix-htn`, and `krisix-crowd`. Each depends strictly on `{krisix, verim}` with `#![no_std]`, `default = []`, and `#![forbid(unsafe_code)]`.
   - Depth 2: `krisix-cook` (`std`/`alloc` default, independently optional `{spatial, htn, crowd, serde}` with weak `krisix-crowd?/{alloc,std}` propagation).
   - Unpublished outside DAG: `krisix-oracle` (depends on all five published crates, with independent reference modules `reference.rs`, `m1_ref.rs`, `m2_ref.rs`, `m3_ref.rs`, `flow_ref.rs`, and `crowd_ref.rs`).
2. **Frozen Wire v1 Section Reservations**:
   - `SectionKind::SPATIAL_FLOW_FIELD = SectionKind(8)` (`KRISIXCP v1`, required when present, schema 1).
   - `SectionKind::CROWD_CONFIG = SectionKind(9)` (`KRISIXBN v1`, required when present, schema 1).
   - `SectionKind::CROWD_STATE = SectionKind(10)` (`KRISIXCP v1` / `KRISIXDL v1`, required when present, schema 1).
   - Existing Wire v1 sections `1..=7` and `100` and all checked-in `M4` compatibility fixtures remain 100% unchanged and byte-compatible.
3. **One-Way F+1 Hierarchical Composition**:
   - `krisix-crowd` never imports `krisix-spatial` or `krisix-htn`. The host projects committed `Kernel::committed_slots()` intents into `CrowdWorld::set_group_order` (`CrowdGroup::Regiment(AgentId)`) and supplies flow/grid readings through the read-only `CrowdWorldView` trait.
   - `krisix-crowd` participates in the exact ADR-0007 joint `prepare_commit` / `publish_commit` and `prepare_restore` / `publish_restore` barrier alongside Core, Spatial, and HTN.

## Consequences

- All five crates ship together under unified version `0.1.0` in strict DAG order (`krisix` → `{krisix-spatial, krisix-htn, krisix-crowd}` → `krisix-cook`).
- Hosts that do not need mass-crowd simulation pay zero compile-time or binary-size cost because `krisix-crowd` is an isolated depth-1 crate and an opt-in `krisix-cook` feature.
- Cross-ISA 5-backend parity (`Scalar4`, `Sse2`, `Avx2`, `Neon`, `Wasm128`) and zero-hot-path-allocation contracts apply uniformly to `FlowField` and `CrowdWorld`.
