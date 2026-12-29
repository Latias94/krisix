//! 2.5D masked influence grid (`ChunkedGridField`) + sliced reverse-Dijkstra
//! `FlowField` with multi-floor portals, wall breach, and Tile-CoW rollback.
//!
//! Run with:
//! ```sh
//! cargo run -p krisix-spatial --features alloc --example spatial_flow_field
//! ```

use core::num::NonZeroU16;

use krisix::identity::CellKey;
use krisix::tick::Tick;
use krisix_spatial::prelude::*;
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

fn cell(x: u16, y: u16, floor: u16) -> CellKey {
    CellKey {
        chunk_x: 0,
        chunk_y: 0,
        local_x: x,
        local_y: y,
        floor,
    }
}

fn format_hex_prefix(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(16);
    for byte in &digest[..8] {
        use core::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn main() -> Result<(), Box<dyn core::error::Error>> {
    let _fp = DeterministicFpGuard::enter();

    // 1. 2.5D masked influence grid: splat danger and read finite-difference gradient.
    let mut grid_cfg = GridConfig {
        chunks_x: 1,
        chunks_y: 1,
        chunk_size: 8,
        floors: 2,
        layers: 2,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        diffusion: 0.25,
        decay: 0.05,
        layer_params: [None; MAX_LAYERS],
        max_portals: 4,
        update_policy: UpdatePolicy::DirtyEvent,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 4,
    }
    .with_layer_diffusion(1, 0.0, 0.0);
    grid_cfg.tile_pool_pages = grid_cfg.min_tile_pool_pages()? + 4;
    let mut grid = ChunkedGridField::new_owned(grid_cfg)?;
    grid.splat_stamp_ex(StampSpec {
        layer: 0,
        center: cell(5, 4, 0),
        radius: 2,
        strength: 4.0,
        shape: StampShape::Disk,
        falloff: StampFalloff::Quadratic,
        blend: StampBlend::Add,
    })?;
    grid.set_cells_batch(1, &[(cell(2, 4, 0), 1.0), (cell(4, 4, 0), 2.0)])?;
    grid.step_slice(Tick(0), 256, SimdMode::Auto)?;
    let pg = grid.prepare_commit(Tick(1))?;
    assert!(pg.will_publish());
    grid.publish_commit(pg);
    let area = GridRegion::Disk {
        center: cell(3, 4, 0),
        radius: 2,
    };
    let cover = grid.arg_max_in_region(area, true, |c| {
        Some(grid.sample(1, c)?.value.get() - 2.0 * grid.sample(0, c)?.value.get())
    })?;
    println!("Best local cover {cover:?}");
    let grad = grid.sample_gradient(0, cell(3, 4, 0)).unwrap_or((0.0, 0.0));
    println!(
        "grid tick 1: danger(3,4)={:.3} gradient=({:.3}, {:.3}) digest={}",
        grid.sample(0, cell(3, 4, 0)).map_or(0.0, |v| v.value.get()),
        grad.0,
        grad.1,
        format_hex_prefix(&grid.canonical_digest()),
    );

    // 2. 2.5D sliced reverse-Dijkstra FlowField across 2 floors with a wall & stairwell portal.
    let mut flow_cfg = FlowConfig {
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
    flow_cfg.tile_pool_pages = flow_cfg.min_tile_pool_pages()? + 8;
    let mut flow = FlowField::new_owned(flow_cfg)?;

    // Build a fortress wall along x = 4 on floor 0, leaving only a stairwell portal at (2, 2).
    let wall = core::array::from_fn::<_, 8, _>(|y| (cell(4, y as u16, 0), 0));
    flow.set_traversal_costs_batch(&wall)?;
    flow.set_goal(cell(6, 4, 1))?;
    flow.add_portal(FlowPortal {
        from: cell(2, 2, 0),
        to: cell(2, 2, 1),
        cost: NonZeroU16::new(20).unwrap(),
    })?;

    // Advance under a fixed work budget per frame until StagedForNextTick, then publish at F+1.
    let mut tick = 0u64;
    loop {
        let rep = flow.step_slice(Tick(tick), 24)?;
        if rep.status == FlowStatus::StagedForNextTick {
            let pf = flow.prepare_commit(Tick(tick + 1))?;
            flow.publish_commit(pf);
            break;
        }
        tick += 1;
    }

    let start = cell(1, 4, 0);
    let before_breach = flow.sample_flow(start).unwrap();
    let digest_before = flow.canonical_digest();
    println!(
        "flow published (intact wall): cost={} next={:?} digest={}",
        before_breach.cost,
        before_breach.next,
        format_hex_prefix(&digest_before),
    );

    // Capture a lazy CoW snapshot, breach the wall, then rewind cleanly.
    let mut snap = flow.alloc_snapshot();
    flow.capture(&mut snap)?;

    // Breach wall at (4, 4, 0) and add a lower-floor goal right behind the breach.
    flow.set_traversal_cost(cell(4, 4, 0), 1)?;
    flow.set_weighted_goal(cell(6, 4, 0), 5)?;
    flow.step_slice(Tick(tick + 2), 256)?;
    let pf = flow.prepare_commit(Tick(tick + 3))?;
    flow.publish_commit(pf);
    let after_breach = flow.sample_flow(start).unwrap();
    println!(
        "flow published (wall breached): cost={} next={:?} (shorter route!)",
        after_breach.cost, after_breach.next,
    );
    assert!(after_breach.cost < before_breach.cost);
    println!("Smooth direction {:?}", flow.sample_direction_smooth(start));

    // Atomic Tile-CoW rollback restores exact pre-breach routing & digest.
    let restore = flow.prepare_restore(&snap)?;
    flow.publish_restore(restore);
    assert_eq!(flow.canonical_digest(), digest_before);
    assert_eq!(flow.sample_flow(start).unwrap().cost, before_breach.cost);
    println!(
        "Tile-CoW rewind restored pre-breach digest 0-bit exact: {}",
        format_hex_prefix(&flow.canonical_digest()),
    );

    flow.recycle(&mut snap)?;

    // Scroll the active window via relative `shift_origin` and jump back with absolute `set_origin`.
    flow.shift_origin(1, 0)?;
    assert_eq!(flow.origin_chunk(), (1, 0));
    flow.set_origin(0, 0)?;
    assert_eq!(flow.origin_chunk(), (0, 0));
    println!(
        "scrolling window origin verified: shift_origin(1, 0) -> set_origin(0, 0) = {:?}",
        flow.origin_chunk(),
    );
    Ok(())
}
