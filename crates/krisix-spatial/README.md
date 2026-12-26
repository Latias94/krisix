# `krisix-spatial`

**Bounded `#![no_std]`, `#![forbid(unsafe_code)]` 2.5D influence grids, sliced reverse-Dijkstra flow fields, CSR tactical graphs, and F+1 EQS for [`krisix`](https://crates.io/crates/krisix).**

`krisix-spatial` is a depth-1 runtime extension that stays strictly independent of `krisix-htn` and `krisix-crowd`: the host projects committed spatial readings into world inputs or planner facts and submits reservation proposals back to `krisix::pipeline::Kernel`.

[API Reference](https://docs.rs/krisix-spatial) · [Workspace README](https://github.com/Latias94/krisix) · [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md)

## Quickstart

```toml
[dependencies]
krisix = { version = "0.1", features = ["alloc"] }
krisix-spatial = { version = "0.1", features = ["alloc"] }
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
    flow.set_goal(cell(6, 4, 1))?;
    flow.add_portal(FlowPortal {
        from: cell(2, 2, 0),
        to: cell(2, 2, 1),
        cost: NonZeroU16::new(20).unwrap(),
    })?;

    // Slice reverse-Dijkstra under a fixed work budget and publish at F+1.
    let rep = flow.step_slice(Tick(0), 256)?;
    assert_eq!(rep.status, FlowStatus::StagedForNextTick);
    let prepared = flow.prepare_commit(Tick(1))?;
    assert!(flow.publish_commit(prepared));

    let sample = flow.sample_flow(cell(1, 4, 0)).unwrap();
    assert_ne!(sample.cost, FLOW_UNREACHABLE);

    // Lazy-digest Tile-CoW snapshot restores in microseconds without re-hashing cold tiles.
    let mut snap = flow.alloc_snapshot()?;
    flow.capture(&mut snap)?;
    let digest = flow.canonical_digest();
    flow.set_traversal_cost(cell(4, 4, 0), 1)?;
    let restore = flow.prepare_restore(&snap)?;
    flow.publish_restore(restore);
    assert_eq!(flow.canonical_digest(), digest);
    flow.try_recycle(&mut snap)?;
    Ok(())
}
```

Run the combined Grid + FlowField breach/rollback example from a checkout:

```sh
cargo run -p krisix-spatial --features alloc --example spatial_flow_field
```

## Components & Contracts

- **`ChunkedGridField`**: Masked 2.5D chunked influence grids with chunk-direct SIMD Neumann diffusion over `verim 0.4`, multi-floor portals, `sample_gradient` (signed east-minus-west and south-minus-north differences clamping walls/edges to center), `sample_batch`, atomic `splat_stamps_batch`, and refcounted Tile-CoW snapshots (`capture()` for microsecond local rollback; `capture_with_digest()` for audited BLAKE3 snapshots).
- **`FlowField`**: Deterministic 2.5D sliced reverse-Dijkstra navigation with exact integer weights (`10`/`14` × destination weight for cardinal/diagonal steps with corner-cut prevention), positive directed `FlowPortal`s, deterministic tie-breaking by lowest row-major successor index across floors, strict F+1 publication, resumable Tile-CoW frontier snapshots, and `SPATIAL_FLOW_FIELD` (kind 8, schema 1) Wire v1 codecs.
- **`TacticalGraphField`**: Sparse CSR tactical graphs with wall/closed-node masking, bounded slicing, F+1 visibility, and rollback snapshots.
- **`EqsPool`**: Bounded sliced F+1 environment query pool bound to logical `SourceStamp` (`FieldSourceId` + `FieldRevision`) with canonical `EqsQueryId` ordering and restart/revalidation policies.
- **Wire v1**: Portable `SPATIAL_GRID`, `SPATIAL_GRAPH`, `SPATIAL_EQS`, `SPATIAL_FLOW_FIELD` checkpoints and sparse `KRISIXDL v1` grid deltas, excluding `FieldLayoutSkew` and local pool sizes from digests.

## Cargo Features

| Feature | Default | Effect |
| --- | --- | --- |
| `alloc` | off | Enables `new_owned` field/pool/snapshot constructors and owned Wire v1 decode helpers. |
| `std` | off | Implies `alloc` and forwards `verim/std` (runtime remains `#![no_std]`). |

## License

Dual-licensed under either [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
