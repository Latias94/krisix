# `krisix-spatial`

Bounded `#![no_std]`, `#![forbid(unsafe_code)]` spatial influence fields and sliced Environment Query System (EQS) for [`krisix`](https://crates.io/crates/krisix).

## Highlights

- **2.5D chunked influence grids** (`ChunkedGridField`) with masked Neumann diffusion over `verim` SIMD, multi-floor portals, and `O(1)` tile copy-on-write snapshots.
- **CSR tactical graphs** (`TacticalGraphField`) for waypoint/region influence propagation and deterministic candidate enumeration.
- **Sliced F+1 EQS pool** (`EqsPool`) with fixed per-tick evaluation budgets, canonical `EqsQueryId` ordering, and restart/revalidation policies.
- **Wire v1 sections** for portable spatial configs and cross-ISA checkpoint capture/restore, excluding physical `FieldLayoutSkew` and pool topology from canonical digests.

See the [workspace README](https://github.com/Latias94/krisix) for full examples and integration contracts.

## License

Licensed under either of [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
