//! Independent pure-`std` scalar reference implementations for M2 spatial fields & EQS.
//!
//! Shares ZERO production types or algorithms with `krisix` or `krisix-spatial` (no chunking,
//! no Tile-CoW, no SIMD dispatch, no CSR arrays, no incremental sliced Top-K).
#![forbid(unsafe_code)]

/// Independent 2.5D cell coordinates `(chunk_x, chunk_y, floor, local_x, local_y)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RefCell {
    /// Logical chunk X.
    pub chunk_x: i32,
    /// Logical chunk Y.
    pub chunk_y: i32,
    /// Elevation floor index.
    pub floor: u16,
    /// Local X inside chunk.
    pub local_x: u16,
    /// Local Y inside chunk.
    pub local_y: u16,
}

/// Independent directed 2.5D floor portal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefPortal {
    /// Source cell.
    pub from: RefCell,
    /// Destination cell.
    pub to: RefCell,
    /// Coupling weight in `[0, 1]`.
    pub weight: f32,
}

/// Independent geometry & physics config for [RefGrid].
#[derive(Debug, Clone)]
pub struct RefGridConfig {
    /// Cells per chunk side.
    pub chunk_size: usize,
    /// Chunks along X.
    pub chunks_x: usize,
    /// Chunks along Y.
    pub chunks_y: usize,
    /// Elevation floors.
    pub floors: usize,
    /// Influence layers.
    pub layers: usize,
    /// Initial logical chunk X origin.
    pub origin_chunk_x: i32,
    /// Initial logical chunk Y origin.
    pub origin_chunk_y: i32,
    /// Effective (diffusion, decay) pair per layer.
    pub layer_params: Vec<(f32, f32)>,
}

#[inline]
fn ref_canon_nonneg(x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 || (x.to_bits() & 0x7F80_0000) == 0 {
        0.0
    } else if x >= f32::MAX || x.is_infinite() {
        f32::MAX
    } else if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// Flat unchunked reference 2.5D grid using pure scalar Rust arithmetic.
#[derive(Debug, Clone)]
pub struct RefGrid {
    /// Cells per chunk side.
    pub chunk_size: usize,
    /// Chunks along X.
    pub chunks_x: usize,
    /// Chunks along Y.
    pub chunks_y: usize,
    /// Discrete 2.5D floor count.
    pub floors: usize,
    /// Independent influence layer count.
    pub layers: usize,
    /// Logical origin chunk X.
    pub origin_chunk_x: i32,
    /// Logical origin chunk Y.
    pub origin_chunk_y: i32,
    /// Effective (diffusion, decay) pair per layer.
    pub layer_params: Vec<(f32, f32)>,
    /// Open-cell mask (`true` = passable).
    pub open: Vec<bool>,
    /// Flat `(layer, floor, gy, gx)` values.
    pub values: Vec<f32>,
    /// Canonically sorted 2.5D portals.
    pub portals: Vec<RefPortal>,
}

impl RefGrid {
    /// Create a zeroed open reference grid matching `cfg`.
    pub fn new(cfg: RefGridConfig) -> Self {
        let width = cfg.chunks_x * cfg.chunk_size;
        let height = cfg.chunks_y * cfg.chunk_size;
        Self {
            chunk_size: cfg.chunk_size,
            chunks_x: cfg.chunks_x,
            chunks_y: cfg.chunks_y,
            floors: cfg.floors,
            layers: cfg.layers,
            origin_chunk_x: cfg.origin_chunk_x,
            origin_chunk_y: cfg.origin_chunk_y,
            layer_params: cfg.layer_params,
            open: vec![true; cfg.floors * width * height],
            values: vec![0.0_f32; cfg.layers * cfg.floors * width * height],
            portals: Vec::new(),
        }
    }

    /// Total width in cells.
    pub fn width(&self) -> usize {
        self.chunks_x * self.chunk_size
    }

    /// Total height in cells.
    pub fn height(&self) -> usize {
        self.chunks_y * self.chunk_size
    }

    fn cell_to_local(&self, cell: RefCell) -> Option<(usize, usize, usize)> {
        if usize::from(cell.floor) >= self.floors
            || usize::from(cell.local_x) >= self.chunk_size
            || usize::from(cell.local_y) >= self.chunk_size
        {
            return None;
        }
        let rcx = cell.chunk_x.checked_sub(self.origin_chunk_x)?;
        let rcy = cell.chunk_y.checked_sub(self.origin_chunk_y)?;
        if rcx < 0 || rcy < 0 || (rcx as usize) >= self.chunks_x || (rcy as usize) >= self.chunks_y
        {
            return None;
        }
        Some((
            usize::from(cell.floor),
            (rcy as usize) * self.chunk_size + usize::from(cell.local_y),
            (rcx as usize) * self.chunk_size + usize::from(cell.local_x),
        ))
    }

    fn mask_idx(&self, floor: usize, gy: usize, gx: usize) -> usize {
        (floor * self.height() + gy) * self.width() + gx
    }

    fn val_idx(&self, layer: usize, floor: usize, gy: usize, gx: usize) -> usize {
        ((layer * self.floors + floor) * self.height() + gy) * self.width() + gx
    }

    /// Mark a cell as blocked (wall) or open.
    pub fn set_wall(&mut self, cell: RefCell, blocked: bool) {
        if let Some((f, gy, gx)) = self.cell_to_local(cell) {
            let mi = self.mask_idx(f, gy, gx);
            self.open[mi] = !blocked;
            if blocked {
                for l in 0..self.layers {
                    let vi = self.val_idx(l, f, gy, gx);
                    self.values[vi] = 0.0;
                }
            }
        }
    }

    /// Write an influence value into one open cell.
    pub fn set_cell(&mut self, layer: u8, cell: RefCell, val: f32) {
        if let Some((f, gy, gx)) = self.cell_to_local(cell)
            && self.open[self.mask_idx(f, gy, gx)]
        {
            let vi = self.val_idx(usize::from(layer), f, gy, gx);
            self.values[vi] = ref_canon_nonneg(val);
        }
    }

    /// Register a directed 2.5D portal.
    pub fn add_portal(&mut self, portal: RefPortal) {
        self.portals.push(portal);
        self.portals.sort_by(|a, b| {
            a.to.cmp(&b.to)
                .then_with(|| a.from.cmp(&b.from))
                .then_with(|| a.weight.to_bits().cmp(&b.weight.to_bits()))
        });
    }

    /// Splat a Manhattan-radius linear falloff stamp into open cells.
    pub fn splat_stamp(&mut self, layer: u8, center: RefCell, radius: u16, intensity: f32) {
        let Some((f, cy, cx)) = self.cell_to_local(center) else {
            return;
        };
        if intensity == 0.0 {
            return;
        }
        let r = usize::from(radius);
        let inv_r = if r == 0 {
            0.0_f32
        } else {
            1.0_f32 / ((r as f32) + 1.0_f32)
        };
        for gy in 0..self.height() {
            for gx in 0..self.width() {
                if !self.open[self.mask_idx(f, gy, gx)] {
                    continue;
                }
                let dist = gy.abs_diff(cy).saturating_add(gx.abs_diff(cx));
                if dist > r {
                    continue;
                }
                let falloff = if r == 0 {
                    1.0_f32
                } else {
                    1.0_f32 - ((dist as f32) * inv_r)
                };
                let add = ref_canon_nonneg(intensity * falloff);
                let vi = self.val_idx(usize::from(layer), f, gy, gx);
                self.values[vi] = ref_canon_nonneg(self.values[vi] + add);
            }
        }
    }

    /// Rebase the logical chunk origin preserving overlapping `RefCell` values.
    pub fn shift_origin(&mut self, dx_chunks: i32, dy_chunks: i32) {
        let new_ox = self
            .origin_chunk_x
            .checked_add(dx_chunks)
            .expect("origin_chunk_x overflow");
        let new_oy = self
            .origin_chunk_y
            .checked_add(dy_chunks)
            .expect("origin_chunk_y overflow");
        let w = self.width();
        let h = self.height();
        let dx_cells = i64::from(dx_chunks) * (self.chunk_size as i64);
        let dy_cells = i64::from(dy_chunks) * (self.chunk_size as i64);
        let mut next_open = vec![true; self.open.len()];
        let mut next_vals = vec![0.0_f32; self.values.len()];

        for f in 0..self.floors {
            for gy in 0..h {
                let oy = (gy as i64) + dy_cells;
                for gx in 0..w {
                    let ox = (gx as i64) + dx_cells;
                    if ox >= 0 && oy >= 0 && ox < w as i64 && oy < h as i64 {
                        next_open[self.mask_idx(f, gy, gx)] =
                            self.open[self.mask_idx(f, oy as usize, ox as usize)];
                        for l in 0..self.layers {
                            next_vals[self.val_idx(l, f, gy, gx)] =
                                self.values[self.val_idx(l, f, oy as usize, ox as usize)];
                        }
                    }
                }
            }
        }
        self.open = next_open;
        self.values = next_vals;
        self.origin_chunk_x = new_ox;
        self.origin_chunk_y = new_oy;
        let cx = self.chunks_x;
        let cy = self.chunks_y;
        let fl = self.floors;
        let cs = self.chunk_size;
        self.portals.retain(|p| {
            let ok = |c: RefCell| {
                usize::from(c.floor) < fl
                    && usize::from(c.local_x) < cs
                    && usize::from(c.local_y) < cs
                    && c.chunk_x
                        .checked_sub(new_ox)
                        .is_some_and(|v| v >= 0 && (v as usize) < cx)
                    && c.chunk_y
                        .checked_sub(new_oy)
                        .is_some_and(|v| v >= 0 && (v as usize) < cy)
            };
            ok(p.from) && ok(p.to)
        });
    }

    /// Execute one full synchronous zero-flux Neumann diffusion + portal step.
    pub fn step_one(&mut self) {
        let w = self.width();
        let h = self.height();
        let mut next = vec![0.0_f32; self.values.len()];

        for l in 0..self.layers {
            let (diff, decay) = self.layer_params[l];
            let diff = ref_canon_nonneg(diff);
            let keep = 1.0 - diff;
            let retain = 1.0 - ref_canon_nonneg(decay);
            for f in 0..self.floors {
                for gy in 0..h {
                    let yn = gy.saturating_sub(1);
                    let ys = (gy + 1).min(h - 1);
                    for gx in 0..w {
                        if !self.open[self.mask_idx(f, gy, gx)] {
                            next[self.val_idx(l, f, gy, gx)] = 0.0;
                            continue;
                        }
                        let xw = gx.saturating_sub(1);
                        let xe = (gx + 1).min(w - 1);
                        let c = self.values[self.val_idx(l, f, gy, gx)];
                        let read_nb = |ny: usize, nx: usize| -> f32 {
                            if self.open[self.mask_idx(f, ny, nx)] {
                                self.values[self.val_idx(l, f, ny, nx)]
                            } else {
                                c
                            }
                        };
                        let n = read_nb(yn, gx);
                        let s = read_nb(ys, gx);
                        let we = read_nb(gy, xw);
                        let ea = read_nb(gy, xe);
                        let avg =
                            ((n * 0.25_f32) + (s * 0.25_f32)) + ((ea * 0.25_f32) + (we * 0.25_f32));
                        let blended = if [n, s, we, ea] == [c; 4] {
                            c
                        } else {
                            (c * keep) + (avg * diff)
                        };
                        let decayed = ref_canon_nonneg(blended) * retain;
                        next[self.val_idx(l, f, gy, gx)] = ref_canon_nonneg(decayed);
                    }
                }
            }
            let mut portal_flux: std::collections::BTreeMap<usize, f64> =
                std::collections::BTreeMap::new();
            for p in &self.portals {
                let (Some((ff, fy, fx)), Some((tf, ty, tx))) =
                    (self.cell_to_local(p.from), self.cell_to_local(p.to))
                else {
                    continue;
                };
                if !self.open[self.mask_idx(ff, fy, fx)] || !self.open[self.mask_idx(tf, ty, tx)] {
                    continue;
                }
                let src_v = self.values[self.val_idx(l, ff, fy, fx)];
                let dst_v = self.values[self.val_idx(l, tf, ty, tx)];
                let delta = ((src_v - dst_v) * (p.weight * diff)) * 0.25_f32;
                let dst_i = self.val_idx(l, tf, ty, tx);
                *portal_flux.entry(dst_i).or_insert(0.0_f64) += f64::from(delta * retain);
            }
            for (dst_i, net) in portal_flux {
                next[dst_i] = ref_canon_nonneg((f64::from(next[dst_i]) + net) as f32);
            }
        }
        self.values = next;
    }

    /// Read the influence value of `cell` on `layer`.
    pub fn sample(&self, layer: u8, cell: RefCell) -> Option<f32> {
        let (f, gy, gx) = self.cell_to_local(cell)?;
        Some(self.values[self.val_idx(usize::from(layer), f, gy, gx)])
    }
}

/// Independent adjacency-list reference for sparse CSR `TacticalGraphField`.
#[derive(Debug, Clone)]
pub struct RefGraph {
    /// Influence layer count.
    pub layers: usize,
    /// Effective (diffusion, decay) pair per layer.
    pub layer_params: Vec<(f32, f32)>,
    /// Outgoing weighted adjacency lists.
    pub adj: Vec<Vec<(usize, f32)>>,
    /// Open-node mask.
    pub open: Vec<bool>,
    /// Current per-layer node values.
    pub values: Vec<Vec<f32>>,
}

impl RefGraph {
    /// Create a zeroed open reference graph.
    pub fn new(
        layers: usize,
        node_count: usize,
        diffusion: f32,
        decay: f32,
        adj: Vec<Vec<(usize, f32)>>,
    ) -> Self {
        Self {
            layers,
            layer_params: vec![(diffusion, decay); layers],
            adj,
            open: vec![true; node_count],
            values: vec![vec![0.0_f32; node_count]; layers],
        }
    }

    /// Execute one full synchronous zero-flux difference-form graph diffusion step.
    pub fn step_one(&mut self) {
        let mut next = vec![vec![0.0_f32; self.open.len()]; self.layers];
        for l in 0..self.layers {
            let (diffusion, decay) = self.layer_params[l];
            let diffusion = ref_canon_nonneg(diffusion);
            let retain = 1.0 - ref_canon_nonneg(decay);
            for u in 0..self.open.len() {
                if !self.open[u] {
                    next[l][u] = 0.0;
                    continue;
                }
                let c = self.values[l][u];
                let mut w_sum = 0.0_f64;
                let mut val_sum = 0.0_f64;
                let mut any_diff = false;
                for &(nb, w) in &self.adj[u] {
                    let w = f64::from(ref_canon_nonneg(w));
                    let eff_nb = if self.open[nb] {
                        let nb_val = self.values[l][nb];
                        any_diff |= nb_val.to_bits() != c.to_bits();
                        nb_val
                    } else {
                        c
                    };
                    w_sum += w;
                    val_sum += f64::from(eff_nb) * w;
                }
                let blended = if !any_diff || w_sum == 0.0 || diffusion == 0.0 {
                    c
                } else {
                    let avg = val_sum / w_sum;
                    let diff = f64::from(diffusion);
                    let blended = f64::from(c) * (1.0 - diff) + avg * diff;
                    if blended >= f64::from(f32::MAX) {
                        f32::MAX
                    } else {
                        blended as f32
                    }
                };
                next[l][u] = ref_canon_nonneg(blended * retain);
            }
        }
        self.values = next;
    }
}

/// Independent single-shot exhaustive Top-K oracle for EQS ranking verification (deduplicating keys).
pub fn ref_eqs_top_k<K: Ord + Copy>(
    candidates: &[K],
    top_k: usize,
    mut score: impl FnMut(K) -> Option<u32>,
) -> Vec<(K, u32)> {
    let mut best_by_key: std::collections::BTreeMap<K, u32> = std::collections::BTreeMap::new();
    for &t in candidates {
        if let Some(s) = score(t)
            && s > 0
        {
            best_by_key
                .entry(t)
                .and_modify(|cur| {
                    if s > *cur {
                        *cur = s;
                    }
                })
                .or_insert(s);
        }
    }
    let mut ranked: Vec<(K, u32)> = best_by_key.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(top_k);
    ranked
}
