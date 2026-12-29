//! Interactive 2.5D Siege `FlowField` sandbox session (2 floors, stairwell portals,
//! destructible fortress wall, mud terrain, weighted multi-goal, smooth gradients,
//! and real Tile-CoW snapshot rollback).

use core::num::NonZeroU16;

use krisix::{identity::CellKey, tick::Tick};
use krisix_spatial::prelude::*;
use verim::fp_guard::DeterministicFpGuard;

/// Grid dimension (`4` chunks × `4` cells = `16 × 16` per floor, `2` floors).
pub const FLOW_DIM: usize = 16;
/// Cells per floor (`256`).
pub const FLOW_FLOOR_CELLS: usize = FLOW_DIM * FLOW_DIM;
/// Visual siege marchers navigating across both floors.
pub const FLOW_MARCHER_COUNT: usize = 24;

/// Stairwell portal 1: Ground `(3, 3, f0)` <-> Battlements `(3, 3, f1)` (west tower stairs).
pub const PORTAL_WEST: (u16, u16) = (3, 3);
/// Stairwell portal 2: Battlements `(12, 12, f1)` <-> Ground `(12, 12, f0)` (east keep stairs).
pub const PORTAL_EAST: (u16, u16) = (12, 12);

/// Default primary keep goal on Floor 0.
pub const DEFAULT_GOAL_F0: (u16, u16) = (13, 8);
/// Optional secondary tower goal on Floor 1 (base cost = 18).
pub const SECONDARY_GOAL_F1: (u16, u16) = (12, 3);

fn cell_at(origin: (i32, i32), floor: u16, gx: u16, gy: u16) -> CellKey {
    CellKey {
        chunk_x: origin.0 + i32::from(gx / 4),
        chunk_y: origin.1 + i32::from(gy / 4),
        floor,
        local_x: gx % 4,
        local_y: gy % 4,
    }
}

#[derive(Debug, Clone, Copy)]
struct Marcher {
    x_milli: i32,
    y_milli: i32,
    floor: u16,
    reached: bool,
}

/// Interactive 2.5D Siege `FlowField` session for the browser sandbox.
pub struct SiegeFlowSession {
    flow: FlowField<'static>,
    snapshot: FlowFieldSnapshot<'static>,
    has_snapshot: bool,
    snapshot_digest: [u8; 32],
    tick: u64,
    active_floor: u16,
    primary_goal: (u16, u16, u16), // (gx, gy, floor)
    secondary_goal_enabled: bool,
    restore_status: u32, // 0=none, 1=match, 2=mismatch
    marchers: [Marcher; FLOW_MARCHER_COUNT],
    // Flat exports for zero-copy WASM reading:
    pub terrain: [u8; FLOW_FLOOR_CELLS],
    pub costs: [u32; FLOW_FLOOR_CELLS],
    pub vectors: [f32; FLOW_FLOOR_CELLS * 2],
    pub kinds: [u8; FLOW_FLOOR_CELLS],
    pub marchers_flat: [u32; FLOW_MARCHER_COUNT * 4],
    /// `[active_floor, topo_rev, field_rev, reachable, goals, portals, has_snap, restore_status, origin_x_bits, origin_y_bits, gate_open, secondary_goal]`
    pub summary: [u32; 12],
    pub digest: [u8; 32],
}

impl Default for SiegeFlowSession {
    fn default() -> Self {
        Self::new()
    }
}

impl SiegeFlowSession {
    /// Construct the default intact-wall 2-floor fortress siege arena.
    pub fn new() -> Self {
        let _fp = DeterministicFpGuard::enter();
        let mut cfg = FlowConfig {
            chunk_size: 4,
            chunks_x: 4,
            chunks_y: 4,
            floors: 2,
            origin_chunk_x: 0,
            origin_chunk_y: 0,
            max_goals: 4,
            max_portals: 8,
            layout_skew: FieldLayoutSkew(0),
            tile_pool_pages: 1,
        };
        cfg.tile_pool_pages = cfg.min_tile_pool_pages().expect("min pages") * 4;
        let flow = FlowField::new_owned(cfg).expect("valid flow field");
        let snapshot = flow.alloc_snapshot();
        let mut s = Self {
            flow,
            snapshot,
            has_snapshot: false,
            snapshot_digest: [0; 32],
            tick: 0,
            active_floor: 0,
            primary_goal: (DEFAULT_GOAL_F0.0, DEFAULT_GOAL_F0.1, 0),
            secondary_goal_enabled: false,
            restore_status: 0,
            marchers: Self::spawn_marchers(),
            terrain: [1; FLOW_FLOOR_CELLS],
            costs: [u32::MAX; FLOW_FLOOR_CELLS],
            vectors: [0.0; FLOW_FLOOR_CELLS * 2],
            kinds: [0; FLOW_FLOOR_CELLS],
            marchers_flat: [0; FLOW_MARCHER_COUNT * 4],
            summary: [0; 12],
            digest: [0; 32],
        };
        s.build_fortress_layout(false, false);
        // Capture initial intact-wall snapshot automatically so one-click rollback works immediately!
        s.capture_snapshot();
        s
    }

    fn spawn_marchers() -> [Marcher; FLOW_MARCHER_COUNT] {
        let mut out = [Marcher {
            x_milli: 1500,
            y_milli: 1500,
            floor: 0,
            reached: false,
        }; FLOW_MARCHER_COUNT];
        for (i, m) in out.iter_mut().enumerate() {
            let col = (i % 3) as i32;
            let row = (i / 3) as i32;
            m.x_milli = 1_500 + col * 1_600;
            m.y_milli = 1_500 + row * 1_850;
            m.floor = 0;
            m.reached = false;
        }
        out
    }

    fn is_portal_cell(floor: u16, gx: u16, gy: u16) -> bool {
        (floor <= 1) && ((gx, gy) == PORTAL_WEST || (gx, gy) == PORTAL_EAST)
    }

    fn is_goal_cell(&self, floor: u16, gx: u16, gy: u16) -> bool {
        self.primary_goal == (gx, gy, floor)
            || (self.secondary_goal_enabled && floor == 1 && (gx, gy) == SECONDARY_GOAL_F1)
    }

    fn build_fortress_layout(&mut self, breach_gate: bool, weighted_multi_goal: bool) {
        let _fp = DeterministicFpGuard::enter();
        let origin = self.flow.origin_chunk();
        let _ = self.flow.clear_goals();
        let _ = self.flow.clear_portals();

        // Reset both floors to open ground (cost 1).
        let mut updates = Vec::with_capacity(FLOW_FLOOR_CELLS * 2);
        for floor in 0..2u16 {
            for gy in 0..FLOW_DIM as u16 {
                for gx in 0..FLOW_DIM as u16 {
                    updates.push((cell_at(origin, floor, gx, gy), 1u8));
                }
            }
        }
        let _ = self.flow.set_traversal_costs_batch(&updates);

        // Floor 0 curtain wall along x = 8 (intact blocks Ground route, forcing 2.5D stairwell detour!).
        let mut walls = Vec::new();
        for gy in 0..FLOW_DIM as u16 {
            if breach_gate && (gy == 7 || gy == 8) {
                continue;
            }
            walls.push((cell_at(origin, 0, 8, gy), 0u8));
        }
        // Inner bastion flanks on Floor 0 to make routes visually dramatic.
        for gx in 10..=14u16 {
            walls.push((cell_at(origin, 0, gx, 4), 0u8));
            walls.push((cell_at(origin, 0, gx, 11), 0u8));
        }
        // Floor 1 battlements: stone bridge connecting west tower (3,3) -> east keep stairs (12,12),
        // with central courtyard hole blocked out on Floor 1!
        for gy in 5..=10u16 {
            for gx in 5..=10u16 {
                walls.push((cell_at(origin, 1, gx, gy), 0u8));
            }
        }
        // Mud moat patches on Floor 0 western approach (cost = 3 -> arrows bend smoothly around!).
        for gy in 6..=11u16 {
            for gx in 5..=6u16 {
                walls.push((cell_at(origin, 0, gx, gy), 3u8));
            }
        }
        let _ = self.flow.set_traversal_costs_batch(&walls);

        // Directed 2.5D stairwell portals connecting Ground (f0) and Battlements (f1).
        let stair_cost = NonZeroU16::new(18).expect("nonzero");
        let _ = self.flow.add_portal(FlowPortal {
            from: cell_at(origin, 0, PORTAL_WEST.0, PORTAL_WEST.1),
            to: cell_at(origin, 1, PORTAL_WEST.0, PORTAL_WEST.1),
            cost: stair_cost,
        });
        let _ = self.flow.add_portal(FlowPortal {
            from: cell_at(origin, 1, PORTAL_WEST.0, PORTAL_WEST.1),
            to: cell_at(origin, 0, PORTAL_WEST.0, PORTAL_WEST.1),
            cost: stair_cost,
        });
        let _ = self.flow.add_portal(FlowPortal {
            from: cell_at(origin, 1, PORTAL_EAST.0, PORTAL_EAST.1),
            to: cell_at(origin, 0, PORTAL_EAST.0, PORTAL_EAST.1),
            cost: stair_cost,
        });
        let _ = self.flow.add_portal(FlowPortal {
            from: cell_at(origin, 0, PORTAL_EAST.0, PORTAL_EAST.1),
            to: cell_at(origin, 1, PORTAL_EAST.0, PORTAL_EAST.1),
            cost: stair_cost,
        });

        self.primary_goal = (DEFAULT_GOAL_F0.0, DEFAULT_GOAL_F0.1, 0);
        self.secondary_goal_enabled = weighted_multi_goal;
        self.sync_goals();
        self.solve_and_publish();
        self.marchers = Self::spawn_marchers();
        self.restore_status = 0;
        self.refresh_exports();
    }

    fn sync_goals(&mut self) {
        let origin = self.flow.origin_chunk();
        let mut goals = vec![FlowGoal {
            cell: cell_at(
                origin,
                self.primary_goal.2,
                self.primary_goal.0,
                self.primary_goal.1,
            ),
            base_cost: 0,
        }];
        if self.secondary_goal_enabled {
            let sec = cell_at(origin, 1, SECONDARY_GOAL_F1.0, SECONDARY_GOAL_F1.1);
            if sec != goals[0].cell {
                goals.push(FlowGoal {
                    cell: sec,
                    base_cost: 18,
                });
            }
        }
        let _ = self.flow.replace_goals(&goals);
    }

    fn solve_and_publish(&mut self) {
        let _fp = DeterministicFpGuard::enter();
        self.tick = self.tick.saturating_add(1);
        let _ = self.flow.step_slice(Tick(self.tick), u32::MAX);
        self.tick = self.tick.saturating_add(1);
        let _ = self.flow.commit(Tick(self.tick));
    }

    /// Switch the viewed floor (`0` = Ground, `1` = Battlements).
    pub fn set_floor(&mut self, floor: u32) {
        self.active_floor = if floor >= 1 { 1 } else { 0 };
        self.refresh_exports();
    }

    /// Toggle a stone wall (`cost = 0`) vs open ground (`cost = 1`) on the active floor.
    pub fn toggle_wall(&mut self, gx: u32, gy: u32) {
        if gx >= FLOW_DIM as u32 || gy >= FLOW_DIM as u32 {
            return;
        }
        let (gx, gy) = (gx as u16, gy as u16);
        if Self::is_portal_cell(self.active_floor, gx, gy)
            || self.is_goal_cell(self.active_floor, gx, gy)
        {
            return;
        }
        let origin = self.flow.origin_chunk();
        let c = cell_at(origin, self.active_floor, gx, gy);
        let cur = self.flow.traversal_cost(c).unwrap_or(1);
        let next = if cur == 0 { 1 } else { 0 };
        if self.flow.set_traversal_cost(c, next).is_ok() {
            self.restore_status = 0;
            self.solve_and_publish();
            self.refresh_exports();
        }
    }

    /// Toggle slow mud terrain (`cost = 3`) vs normal ground (`cost = 1`) on the active floor.
    pub fn toggle_mud(&mut self, gx: u32, gy: u32) {
        if gx >= FLOW_DIM as u32 || gy >= FLOW_DIM as u32 {
            return;
        }
        let (gx, gy) = (gx as u16, gy as u16);
        if Self::is_portal_cell(self.active_floor, gx, gy)
            || self.is_goal_cell(self.active_floor, gx, gy)
        {
            return;
        }
        let origin = self.flow.origin_chunk();
        let c = cell_at(origin, self.active_floor, gx, gy);
        let cur = self.flow.traversal_cost(c).unwrap_or(1);
        let next = if cur == 3 { 1 } else { 3 };
        if self.flow.set_traversal_cost(c, next).is_ok() {
            self.restore_status = 0;
            self.solve_and_publish();
            self.refresh_exports();
        }
    }

    /// Relocate the primary siege goal to `(gx, gy)` on the active floor (opening the cell if walled).
    pub fn set_goal(&mut self, gx: u32, gy: u32) {
        if gx >= FLOW_DIM as u32 || gy >= FLOW_DIM as u32 {
            return;
        }
        let (gx, gy) = (gx as u16, gy as u16);
        if Self::is_portal_cell(self.active_floor, gx, gy) {
            return;
        }
        let origin = self.flow.origin_chunk();
        let c = cell_at(origin, self.active_floor, gx, gy);
        if self.flow.traversal_cost(c) == Some(0) {
            let _ = self.flow.set_traversal_cost(c, 1);
        }
        self.primary_goal = (gx, gy, self.active_floor);
        self.sync_goals();
        self.restore_status = 0;
        self.solve_and_publish();
        self.refresh_exports();
    }

    /// Apply a preset: `0` = Intact Wall (Stairwell Detour), `1` = Breach Main Gate,
    /// `2` = Weighted Multi-Goal Siege (Keep + Tower), `3` = Relative `shift_origin(1,0)` + `set_origin(0,0)`.
    pub fn apply_preset(&mut self, preset: u32) {
        match preset {
            0 => self.build_fortress_layout(false, false),
            1 => {
                // Breach main gate at x=8, y=7..=8 without wiping the saved intact-wall snapshot!
                let origin = self.flow.origin_chunk();
                let _ = self.flow.set_traversal_costs_batch(&[
                    (cell_at(origin, 0, 8, 7), 1),
                    (cell_at(origin, 0, 8, 8), 1),
                ]);
                self.restore_status = 0;
                self.solve_and_publish();
                self.marchers = Self::spawn_marchers();
                self.refresh_exports();
            }
            2 => {
                self.secondary_goal_enabled = !self.secondary_goal_enabled;
                self.sync_goals();
                self.restore_status = 0;
                self.solve_and_publish();
                self.refresh_exports();
            }
            _ => {
                // Demonstrate relative `shift_origin` and absolute `set_origin` round-trip.
                let _ = self.flow.shift_origin(1, 0);
                let _ = self.flow.set_origin(0, 0);
                self.build_fortress_layout(false, self.secondary_goal_enabled);
            }
        }
    }

    /// Capture an audited Tile-CoW `FlowFieldSnapshot` (`capture_with_digest`).
    pub fn capture_snapshot(&mut self) -> u32 {
        let _fp = DeterministicFpGuard::enter();
        if self.flow.capture_with_digest(&mut self.snapshot).is_ok() {
            self.has_snapshot = true;
            self.snapshot_digest = self.flow.canonical_digest();
            self.restore_status = 0;
            self.refresh_exports();
            1
        } else {
            0
        }
    }

    /// Restore the captured Tile-CoW snapshot and verify exact 32-byte BLAKE3 digest parity.
    pub fn restore_snapshot(&mut self) -> u32 {
        let _fp = DeterministicFpGuard::enter();
        if !self.has_snapshot {
            self.restore_status = 0;
            return 0;
        }
        let ok = match self.flow.prepare_restore(&self.snapshot) {
            Ok(prep) => {
                let verified = prep.canonical_digest() == Some(self.snapshot_digest);
                self.flow.publish_restore(prep);
                verified && self.flow.canonical_digest() == self.snapshot_digest
            }
            Err(_) => false,
        };
        self.restore_status = if ok { 1 } else { 2 };
        // Sync primary_goal metadata back from restored flow goals.
        if let Some(first) = self.flow.goals().first() {
            let origin = self.flow.origin_chunk();
            let gx = ((first.cell.chunk_x - origin.0) * 4 + i32::from(first.cell.local_x)) as u16;
            let gy = ((first.cell.chunk_y - origin.1) * 4 + i32::from(first.cell.local_y)) as u16;
            self.primary_goal = (gx, gy, first.cell.floor);
        }
        self.secondary_goal_enabled = self.flow.goals().len() > 1;
        self.marchers = Self::spawn_marchers();
        self.refresh_exports();
        self.restore_status
    }

    /// Advance the 24 visual siege marchers deterministically along `sample_direction_smooth`
    /// and `FlowNext::Portal` across both floors.
    pub fn step_marchers(&mut self) {
        let _fp = DeterministicFpGuard::enter();
        let origin = self.flow.origin_chunk();
        let mut all_done = true;
        for m in &mut self.marchers {
            if m.reached {
                continue;
            }
            let gx = (m.x_milli / 1000).clamp(0, (FLOW_DIM - 1) as i32) as u16;
            let gy = (m.y_milli / 1000).clamp(0, (FLOW_DIM - 1) as i32) as u16;
            let c = cell_at(origin, m.floor, gx, gy);
            let Some(sample) = self.flow.sample_flow(c) else {
                continue;
            };
            match sample.next {
                FlowNext::Goal => {
                    m.reached = true;
                }
                FlowNext::Unreachable => {}
                FlowNext::Portal(dst) => {
                    m.floor = dst.floor;
                    let dx = (dst.chunk_x - origin.0) * 4 + i32::from(dst.local_x);
                    let dy = (dst.chunk_y - origin.1) * 4 + i32::from(dst.local_y);
                    m.x_milli = dx * 1000 + 500;
                    m.y_milli = dy * 1000 + 500;
                    all_done = false;
                }
                FlowNext::Step(dir) => {
                    let (vx, vy) = self.flow.sample_direction_smooth(c).unwrap_or_else(|| {
                        let (dx, dy) = dir.delta();
                        (dx as f32, dy as f32)
                    });
                    let step = if self.flow.traversal_cost(c) == Some(3) {
                        220.0
                    } else {
                        440.0
                    };
                    let nx =
                        (m.x_milli + (vx * step) as i32).clamp(300, (FLOW_DIM as i32) * 1000 - 300);
                    let ny =
                        (m.y_milli + (vy * step) as i32).clamp(300, (FLOW_DIM as i32) * 1000 - 300);
                    let ngx = (nx / 1000).clamp(0, (FLOW_DIM - 1) as i32) as u16;
                    let ngy = (ny / 1000).clamp(0, (FLOW_DIM - 1) as i32) as u16;
                    if self.flow.is_open(cell_at(origin, m.floor, ngx, ngy)) {
                        m.x_milli = nx;
                        m.y_milli = ny;
                    } else {
                        // Fall back to exact cardinal/diagonal grid step center so units never clip corners.
                        let (ddx, ddy) = dir.delta();
                        m.x_milli =
                            ((i32::from(gx) + ddx).clamp(0, (FLOW_DIM - 1) as i32)) * 1000 + 500;
                        m.y_milli =
                            ((i32::from(gy) + ddy).clamp(0, (FLOW_DIM - 1) as i32)) * 1000 + 500;
                    }
                    all_done = false;
                }
            }
        }
        if all_done {
            self.marchers = Self::spawn_marchers();
        }
        self.refresh_marcher_export();
    }

    fn refresh_marcher_export(&mut self) {
        for (i, m) in self.marchers.iter().enumerate() {
            let b = i * 4;
            self.marchers_flat[b] = m.x_milli.max(0) as u32;
            self.marchers_flat[b + 1] = m.y_milli.max(0) as u32;
            self.marchers_flat[b + 2] = u32::from(m.floor);
            self.marchers_flat[b + 3] = u32::from(m.reached);
        }
    }

    fn refresh_exports(&mut self) {
        let origin = self.flow.origin_chunk();
        let mut reachable = 0u32;
        for gy in 0..FLOW_DIM as u16 {
            for gx in 0..FLOW_DIM as u16 {
                let idx = usize::from(gy) * FLOW_DIM + usize::from(gx);
                let c = cell_at(origin, self.active_floor, gx, gy);
                self.terrain[idx] = self.flow.traversal_cost(c).unwrap_or(0);
                if let Some(sample) = self.flow.sample_flow(c) {
                    self.costs[idx] = sample.cost.min(u64::from(u32::MAX)) as u32;
                    self.kinds[idx] = match sample.next {
                        FlowNext::Unreachable => 0,
                        FlowNext::Goal => {
                            reachable += 1;
                            1
                        }
                        FlowNext::Step(_) => {
                            reachable += 1;
                            2
                        }
                        FlowNext::Portal(_) => {
                            reachable += 1;
                            3
                        }
                    };
                    let (vx, vy) = self.flow.sample_direction_smooth(c).unwrap_or((0.0, 0.0));
                    self.vectors[idx * 2] = vx;
                    self.vectors[idx * 2 + 1] = vy;
                } else {
                    self.costs[idx] = u32::MAX;
                    self.kinds[idx] = 0;
                    self.vectors[idx * 2] = 0.0;
                    self.vectors[idx * 2 + 1] = 0.0;
                }
            }
        }
        let gate_open = u32::from(
            self.flow.traversal_cost(cell_at(origin, 0, 8, 7)) != Some(0)
                || self.flow.traversal_cost(cell_at(origin, 0, 8, 8)) != Some(0),
        );
        self.digest = self.flow.canonical_digest();
        self.summary = [
            u32::from(self.active_floor),
            self.flow.topology_revision().0 as u32,
            self.flow.revision().0 as u32,
            reachable,
            self.flow.goals().len() as u32,
            self.flow.portals().len() as u32,
            u32::from(self.has_snapshot),
            self.restore_status,
            origin.0 as u32,
            origin.1 as u32,
            gate_open,
            u32::from(self.secondary_goal_enabled),
        ];
        self.refresh_marcher_export();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn siege_flow_breach_reroutes_and_cow_restore_matches_digest() {
        let mut s = SiegeFlowSession::new();
        let intact_digest = s.digest;
        let west_idx = 8 * FLOW_DIM + 2;
        let intact_cost = s.costs[west_idx];
        assert!(
            intact_cost < u32::MAX,
            "west yard must reach keep via stairwell"
        );

        // Breach main gate -> dramatically shorter ground route!
        s.apply_preset(1);
        assert_ne!(s.digest, intact_digest);
        assert!(s.costs[west_idx] < intact_cost);

        // Tile-CoW snapshot restore returns exact pre-breach digest & cost.
        assert_eq!(s.restore_snapshot(), 1);
        assert_eq!(s.digest, intact_digest);
        assert_eq!(s.costs[west_idx], intact_cost);

        // Stepping marchers moves them across the stairwell portal without panicking.
        for _ in 0..40 {
            s.step_marchers();
        }
    }
}
