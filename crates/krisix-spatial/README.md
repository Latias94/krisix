# `krisix-spatial`

Bounded `#![no_std]`, `#![forbid(unsafe_code)]` spatial influence fields and sliced Environment Query System (EQS) for [`krisix`](https://crates.io/crates/krisix).

## Highlights

- **2.5D chunked influence grids** (`ChunkedGridField`) with chunk-direct SIMD Neumann diffusion over `verim 0.3`, multi-floor portals, and refcounted Tile-CoW snapshots (zero cold-tile pixel copying).
- **Sliced flow fields** (`FlowField`) with exact reverse Dijkstra, weighted terrain, directed portals, and resumable search across floors.
- **CSR tactical graphs** (`TacticalGraphField`) for waypoint/region influence propagation and deterministic candidate enumeration.
- **Sliced F+1 EQS pool** (`EqsPool`) bound to logical `SourceStamp` (`FieldSourceId` + `FieldRevision`) with fixed per-tick evaluation budgets, canonical `EqsQueryId` ordering, and restart/revalidation policies.
- **Wire v1 sections** for portable spatial configs, cross-ISA checkpoints, and sparse `KRISIXDL v1` grid deltas, excluding physical `FieldLayoutSkew` and pool topology from canonical digests.

See the [workspace README](https://github.com/Latias94/krisix) and [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md) for full examples and integration contracts.

## Sampling and stamping influence

`sample_gradient` returns signed east-minus-west and south-minus-north differences. Walls and map edges clamp to the center value. Portals are excluded. `sample_batch` preserves scalar sampling order and leaves short outputs untouched. `splat_stamps_batch` validates all centers and reserves capacity for distinct shared tiles before writing. Positive stamps that reach open cells advance the field revision once per batch.

## Flow field integration

1. Size caller storage with `FlowConfig::requirements()` and construct `FlowField::from_buffers`. The `alloc` feature also provides `new_owned`. A fresh field is clean with unit terrain and no reachable cells.
2. Use `set_goal`, `set_traversal_cost` and `add_portal` to edit the topology. Zero blocks a cell. Cardinal and diagonal steps cost 10 and 14 times the destination weight respectively. Both corners must be open for a diagonal. Portals charge their own positive cost. Ties favor the lowest row-major successor index across floors, then a grid step.
3. Call `step_slice(tick, budget)` until `StagedForNextTick`. Each heap pop includes up to eight grid relaxations and costs one unit. Each incoming portal costs another unit. A zero budget does nothing. The first positive slice after a change also initializes all back cells and seeds passable goals. Account for this setup separately when planning frame time.
4. Include `prepare_commit` and `publish_commit` in the host barrier. Results completed at tick T become eligible at T+1. `sample_flow` and `sample_flow_batch` keep returning the previous front and its topology revision until publication.

Reserve two pages per tile for live data. While retaining a snapshot, allow up to one additional page per shared back tile for search and one per overwritten shared tile for wire restore. Recycle each captured slot through its originating field. Snapshots retain both page tables and save the logical frontier, including a partially visited portal group. Restoration rebuilds the indexed heap in ascending cell order.

The `SPATIAL_FLOW_FIELD` checkpoint (kind 8, schema 1) stores logical indices, costs and search state. Page handles, heap positions, local padding and pool size stay outside the payload and digest. Use `prepare_flow_wire_restore` to validate a borrowed payload before `publish_flow_wire_restore` installs it directly into the local pool.

## License

Licensed under either of [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
