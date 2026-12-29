//! Flat, forward-edge Bellman relaxation for weighted, multi-floor grids.
#![forbid(unsafe_code)]

/// Compass headings in screen coordinates (north decreases y).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefFlowDir {
    /// North.
    N,
    /// Northeast.
    NE,
    /// East.
    E,
    /// Southeast.
    SE,
    /// South.
    S,
    /// Southwest.
    SW,
    /// West.
    W,
    /// Northwest.
    NW,
}

/// First move on the canonical shortest route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefFlowNext {
    /// Wall or disconnected cell.
    Unreachable,
    /// Passable goal.
    Goal,
    /// Adjacent grid move.
    Step(RefFlowDir),
    /// Directed jump to a logical index.
    Portal(usize),
}

/// Directed, fixed-price link.
#[derive(Debug, Clone, Copy)]
pub struct RefFlowPortal {
    /// Source index.
    pub from: usize,
    /// Destination index.
    pub to: usize,
    /// Positive traversal price.
    pub cost: u16,
}

/// Converged result for one cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefFlowCell {
    /// Remaining cost, or the maximum integer for unreachable cells.
    pub cost: u64,
    /// Canonical successor.
    pub next: RefFlowNext,
}

/// Logical input tables, indexed by (floor * height + y) * width + x.
#[derive(Debug, Clone)]
pub struct RefFlowSolver {
    /// Columns per floor.
    pub width: usize,
    /// Rows per floor.
    pub height: usize,
    /// Floor count.
    pub floors: usize,
    /// Entry weights, with zero denoting a wall.
    pub terrain: Vec<u8>,
    /// Goal indices and stopping costs, including any blocked goals.
    pub goals: Vec<(usize, u32)>,
    /// Directed links, in arbitrary order.
    pub portals: Vec<RefFlowPortal>,
}

impl RefFlowSolver {
    /// Recompute from scratch until no outgoing edge improves a label.
    pub fn solve(&self) -> Vec<RefFlowCell> {
        use RefFlowDir::*;
        let (w, h) = (self.width, self.height);
        let n = w * h * self.floors;
        assert_eq!(n, self.terrain.len());
        let mut edges = vec![Vec::new(); n];
        for (u, out) in edges.iter_mut().enumerate() {
            if self.terrain[u] == 0 {
                continue;
            }
            let (x, y, base) = (u % w, u / w % h, u / (w * h) * (w * h));
            for (dir, dx, dy) in [
                (N, 0, -1),
                (NE, 1, -1),
                (E, 1, 0),
                (SE, 1, 1),
                (S, 0, 1),
                (SW, -1, 1),
                (W, -1, 0),
                (NW, -1, -1),
            ] {
                let (Some(a), Some(b)) = (x.checked_add_signed(dx), y.checked_add_signed(dy))
                else {
                    continue;
                };
                if a >= w || b >= h {
                    continue;
                }
                let v = base + b * w + a;
                let diag = a != x && b != y;
                if self.terrain[v] == 0
                    || (diag
                        && (self.terrain[base + y * w + a] == 0
                            || self.terrain[base + b * w + x] == 0))
                {
                    continue;
                }
                let price = u64::from(self.terrain[v]) * if diag { 14 } else { 10 };
                out.push((v, price, RefFlowNext::Step(dir)));
            }
        }
        for &RefFlowPortal { from, to, cost } in &self.portals {
            assert!(cost > 0);
            if self.terrain[from] != 0 && self.terrain[to] != 0 {
                edges[from].push((to, u64::from(cost), RefFlowNext::Portal(to)));
            }
        }
        let mut cells = vec![
            RefFlowCell {
                cost: u64::MAX,
                next: RefFlowNext::Unreachable
            };
            n
        ];
        for &(g, base) in &self.goals {
            if self.terrain[g] != 0 {
                cells[g] = RefFlowCell {
                    cost: u64::from(base),
                    next: RefFlowNext::Goal,
                };
            }
        }
        loop {
            let mut changed = false;
            for (u, out) in edges.iter().enumerate() {
                if cells[u].cost == 0 {
                    continue;
                }
                // Reconsider all ties even when only a successor's distance changed.
                let best = out
                    .iter()
                    .filter_map(|&(v, price, next)| {
                        let cost = cells[v].cost.saturating_add(price);
                        (cost != u64::MAX).then_some((
                            (cost, v, matches!(next, RefFlowNext::Portal(_))),
                            RefFlowCell { cost, next },
                        ))
                    })
                    .min_by_key(|&(rank, _)| rank);
                if let Some((_, cell)) = best
                    && cell.cost <= cells[u].cost
                {
                    changed |= cells[u] != cell;
                    cells[u] = cell;
                }
            }
            if !changed {
                return cells;
            }
        }
    }
}
