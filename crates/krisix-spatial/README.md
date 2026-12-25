# `krisix-spatial`

Bounded `#![no_std]`, `#![forbid(unsafe_code)]` spatial influence fields and sliced Environment Query System (EQS) for [`krisix`](https://crates.io/crates/krisix).

## Highlights

- **2.5D chunked influence grids** (`ChunkedGridField`) with chunk-direct SIMD Neumann diffusion over `verim 0.3`, multi-floor portals, and refcounted Tile-CoW snapshots (zero cold-tile pixel copying).
- **CSR tactical graphs** (`TacticalGraphField`) for waypoint/region influence propagation and deterministic candidate enumeration.
- **Sliced F+1 EQS pool** (`EqsPool`) bound to logical `SourceStamp` (`FieldSourceId` + `FieldRevision`) with fixed per-tick evaluation budgets, canonical `EqsQueryId` ordering, and restart/revalidation policies.
- **Wire v1 sections** for portable spatial configs, cross-ISA checkpoints, and sparse `KRISIXDL v1` grid deltas, excluding physical `FieldLayoutSkew` and pool topology from canonical digests.

See the [workspace README](https://github.com/Latias94/krisix) and [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md) for full examples and integration contracts.

## License

Licensed under either of [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
