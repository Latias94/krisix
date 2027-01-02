# `krisix-spatial`

**Bounded `#![no_std]`, `#![forbid(unsafe_code)]` 2.5D influence grids, sliced reverse-Dijkstra flow fields, CSR tactical graphs, and F+1 EQS for [`krisix`](https://crates.io/crates/krisix).**

`krisix-spatial` is a depth-1 runtime extension that stays strictly independent of `krisix-htn` and `krisix-crowd`: the host projects committed spatial readings into world inputs or planner facts and submits reservation proposals back to `krisix::pipeline::Kernel`.

[API Reference](https://docs.rs/krisix-spatial) · [Workspace README](https://github.com/Latias94/krisix) · [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md)

## Quickstart

```toml
[dependencies]
krisix = { version = "0.3", features = ["alloc"] }
krisix-spatial = { version = "0.3", features = ["alloc"] }
verim = "0.4"
```

```rust
use core::num::NonZeroU16;
use krisix::identity::CellKey;
use krisix::tick::Tick;
use krisix_spatial::prelude::*;
use verim::fp_guard::DeterministicFpGuard;

fn cell(x: u16, y: u16, floor: u16) -> CellKey {
    CellKey { chunk_x: 0, chunk_y: 0, local_x: x, local_y: y, floor }
}

fn main() -> Result<(), SpatialError> {
    let _fp = DeterministicFpGuard::enter();

    let mut cfg = FlowConfig {
        chunk_size: 8,
        chunks_x: 1,
        chunks_y: 1,
        floors: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        max_goals: 4,
        max_portals: 4,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 4,
    };
    cfg.tile_pool_pages = cfg.min_tile_pool_pages()? + 8;
    let mut flow = FlowField::new_owned(cfg)?;

    for y in 0..8 {
        flow.set_traversal_cost(cell(4, y, 0), 0)?;
    }
    flow.set_weighted_goal(cell(6, 4, 1), 5)?;
    flow.add_portal(FlowPortal {
        from: cell(2, 2, 0),
        to: cell(2, 2, 1),
        cost: NonZeroU16::new(20).unwrap(),
    })?;

    // Slice reverse-Dijkstra under a fixed work budget and publish at F+1.
    let rep = flow.step_slice(Tick(0), 256)?;
    assert_eq!(rep.status, FlowStatus::StagedForNextTick);
    let prepared = flow.prepare_commit(Tick(1))?;
    assert!(prepared.will_publish());
    assert!(flow.publish_commit(prepared));

    let sample = flow.sample_flow(cell(1, 4, 0)).unwrap();
    assert_ne!(sample.cost, FLOW_UNREACHABLE);

    // Lazy Tile-CoW restore skips hashing cold tiles.
    let mut snap = flow.alloc_snapshot();
    flow.capture(&mut snap)?;
    let digest = flow.canonical_digest();
    flow.set_traversal_cost(cell(4, 4, 0), 1)?;
    let restore = flow.prepare_restore(&snap)?;
    assert_eq!(restore.canonical_digest(), None);
    flow.publish_restore(restore);
    assert_eq!(flow.canonical_digest(), digest);
    flow.recycle(&mut snap)?;
    Ok(())
}
```

Run the combined Grid + FlowField breach/rollback example from a checkout:

```sh
cargo run -p krisix-spatial --features alloc --example spatial_flow_field
```

## Influence and navigation

Initialize `GridConfig::layer_params` and `GraphConfig::layer_params` with
`[None; MAX_LAYERS]`. Each layer inherits the global rates unless overridden
with `with_layer_diffusion(layer, diffusion, decay)`. Both rates must be finite
and in the inclusive unit interval. Grid portals use the same rates as the stencil.

`visit_region` traverses one floor in ascending `CellKey` order. Rectangle corners
must be in bounds. Manhattan and disk radii clip to the current window. Use
`top_k_into` for utility rankings or `arg_max_in_region` and `arg_min_in_region`
for signed expressions. All three use the smallest key to resolve ties.

```rust
use krisix_spatial::prelude::*;
use verim::fp_guard::DeterministicFpGuard;

fn main() -> Result<(), SpatialError> {
    let _fp = DeterministicFpGuard::enter();
    let cfg = GridConfig { layers: 2, chunk_size: 8, tile_pool_pages: 8,
        diffusion: 0.25, ..GridConfig::default() }.with_layer_diffusion(1, 0.0, 0.0);
    let mut grid = ChunkedGridField::new_owned(cfg)?;
    let center = grid.local_to_cell(0, 3, 3).unwrap();
    let cover = grid.local_to_cell(0, 3, 5).unwrap();
    grid.set_cells_batch(1, &[(cover, 4.0)])?;
    grid.splat_stamp_ex(StampSpec {
        layer: 0, center, radius: 2, strength: 1.0, shape: StampShape::Disk,
        falloff: StampFalloff::Quadratic, blend: StampBlend::Add,
    })?;
    let area = GridRegion::Disk { center, radius: 3 };
    let best = grid.arg_max_in_region(area, true, |c| {
        Some(grid.sample(1, c)?.value.get() - 2.0 * grid.sample(0, c)?.value.get())
    })?;
    assert_eq!(best.unwrap().0, cover);
    Ok(())
}
```

`set_walls_batch`, `set_cells_batch` and `splat_stamps_ex_batch` validate the entire
batch and check shared tile capacity before writing. Edits run in input order.
Stamps support Manhattan, disk, square and cone footprints, constant, linear
and quadratic falloff, and add, maximum, replacement and subtraction blends.
Static layers configured with `diffusion == 0.0` and `decay == 0.0` skip
physical back-page writes, portal writes, CoW preflight charges and swap steps
while preserving logical back views in digests and Wire v1 checkpoints; call
`clear_layer` to reset a single layer cleanly and `GridRegion::Cylinder` for
multi-floor disks.

`FlowField` integrates reverse Dijkstra with cardinal and diagonal costs of 10
and 14 times the destination weight. Walls prevent corner cutting. A weighted
goal adds its base cost to the route. `replace_goals` rejects duplicate locations.
`sample_direction_smooth` normalizes the downhill gradient over legal grid steps.
Use `sample_flow` to identify directed portal exits and `reachable_from_into` for
forward bounded movement-point reachability with caller-owned `ReachableScratch`.
Both `ChunkedGridField` and `FlowField` expose relative `shift_origin(delta_chunks_x, delta_chunks_y)`
and absolute `set_origin(origin_chunk_x, origin_chunk_y)`. On `FlowField`, origin changes
keep overlapping terrain, goals and links, open new cells at cost one, advance
the field revision, and clear paths until the new solve publishes.

## Local queries and reservations

`TacticalGraphField::neighbors` borrows a CSR row and its current weights.
`set_edge_weight` uses a row-relative offset. `set_directed_edge_weight` takes
two node indices. Setting a weight to zero closes the edge and invalidates
staged diffusion. The graph's source ID remains stable across weight edits.
Call `TacticalGraphField::reachable_from_into` with a caller-supplied edge-cost
callback (supporting CSR parallel edges via row offset) and `GraphReachableScratch`
for forward bounded graph reachability.

`EqsRequest::default()` selects `FullSource` with tag zero. Use `GridRadius`,
multi-floor `GridCylinder` (with an O(1)-resumable cursor), or `GraphHops` for
sliced queries via `step_queries_on_grid`, `step_queries_on_graph`, and
`step_queries_budgeted[_with_scratch]`, or call stateless `evaluate_top_k_into`
and `evaluate_slice_top_k_into` for turn-based synchronous Top-K queries without
breaking F+1 authoritative publication. Scorers receive `EqsScoreContext` with
the query ID, agent, current source stamp and host tag. `step_queries_budgeted`
charges one candidate per call and one probe only for `Score` or `ProbeDenied`.
Scoring stops when either budget runs out. Mandatory timeouts still run with
zero budget. A disk whose center leaves the grid window becomes stale without
interrupting other queries. The inline BFS queue holds 1,024 reached nodes; pass
a preallocated `u32` slice for larger neighborhoods. Use `finish_slices` when a
turn-based host wants bounded synchronous completion before committing.

Results become visible on the following tick. Pass the action's pool keying
and a live eligibility callback to `reservation_proposals_into`. Submit the returned
prefix to `Kernel::push_external_proposals` as one ranked batch. The kernel owns
quota arbitration.

## Snapshots and Wire v1

With `alloc`, each runtime's `alloc_snapshot()` returns a reusable slot,
including on runtimes constructed with `from_buffers`.
Grid and Flow retain shared pages. Release them with `recycle(&mut slot)?` on the
owning field. Lazy captures have no cached digest. `capture_with_digest` enables
independent verification during restore. Graph and EQS copy into fixed buffers
and support `mark_recycled()`. Always publish prepared restores before mutating
the runtime again.

Use section schema 1 for `SPATIAL_GRID` (including deltas), `SPATIAL_GRAPH`,
`SPATIAL_EQS` and `SPATIAL_FLOW_FIELD`. The host checks each section schema inside the v1 envelope.
Borrowed graph snapshots require one `NormalizedScore` per CSR edge. Flow runtime
and snapshot goal buffers hold `FlowGoal` entries. Physical page handles, layout
skew, scratch queues and mutation epochs stay outside logical digests.

## Cargo Features

| Feature | Default | Effect |
| --- | --- | --- |
| `alloc` | off | Enables `new_owned` field/pool/snapshot constructors and owned Wire v1 encoding helpers. |
| `std` | off | Implies `alloc` and forwards `verim/std` (runtime remains `#![no_std]`). |

## License

Dual-licensed under either [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
