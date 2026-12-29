use super::{
    CellKey, ChunkedGridField, FREE_PAGE_BIT, SpatialError, UtilityValue, canon_nonneg_f32,
    canon_signed_f32,
};
use verim::math::sqrt_f64;

/// Footprint and distance metric for a stamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StampShape {
    /// Sum of axis distances.
    Manhattan,
    /// Euclidean distance.
    Disk,
    /// Maximum axis distance.
    Square,
    /// Disk sector including its center. The direction need not be normalized.
    Cone {
        /// Column component.
        dir_x: f32,
        /// Row component.
        dir_y: f32,
        /// Inclusive angular threshold in [-1, 1].
        cos_half_angle: f32,
    },
}
/// Strength profile within a stamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StampFalloff {
    /// One minus distance divided by radius plus one.
    Linear,
    /// Uniform across the footprint.
    Constant,
    /// Square of the linear attenuation factor.
    Quadratic,
}
/// Combine a stamp with existing influence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StampBlend {
    /// Saturating sum.
    Add,
    /// Keep the greater value.
    Max,
    /// Overwrite the existing value.
    Replace,
    /// Subtract, clamping at zero.
    Sub,
}
/// One bounded edit on the committed front.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StampSpec {
    /// Influence layer.
    pub layer: u8,
    /// In-bounds origin.
    pub center: CellKey,
    /// Inclusive radius in cells.
    pub radius: u16,
    /// Finite nonnegative amplitude.
    pub strength: f32,
    /// Footprint.
    pub shape: StampShape,
    /// Distance attenuation.
    pub falloff: StampFalloff,
    /// Combination rule.
    pub blend: StampBlend,
}

impl StampSpec {
    fn validate(self, grid: &ChunkedGridField<'_>) -> Result<(), SpatialError> {
        if self.layer >= grid.config.layers
            || grid.cell_to_local(self.center).is_none()
            || UtilityValue::try_new(self.strength).is_err()
        {
            return Err(SpatialError::InvalidField);
        }
        if let StampShape::Cone {
            dir_x,
            dir_y,
            cos_half_angle,
        } = self.shape
            && (!dir_x.is_finite()
                || !dir_y.is_finite()
                || !(-1.0..=1.0).contains(&cos_half_angle)
                || (canon_signed_f32(dir_x) == 0.0 && canon_signed_f32(dir_y) == 0.0))
        {
            return Err(SpatialError::InvalidField);
        }
        Ok(())
    }

    fn cells(
        self,
        grid: &ChunkedGridField<'_>,
        y: usize,
        x: usize,
    ) -> impl Iterator<Item = (usize, usize, f32)> + use<> {
        let r = usize::from(self.radius);
        let xmax = grid.config.width() - 1;
        let inv = 1.0 / (f32::from(self.radius) + 1.0);
        let strength = canon_nonneg_f32(self.strength);
        let cone = if let StampShape::Cone {
            dir_x,
            dir_y,
            cos_half_angle,
        } = self.shape
        {
            let a = f64::from(canon_signed_f32(dir_x));
            let b = f64::from(canon_signed_f32(dir_y));
            let c = f64::from(canon_signed_f32(cos_half_angle));
            Some((a, b, a * a + b * b, c))
        } else {
            None
        };
        (y.saturating_sub(r)..=(y + r).min(grid.config.height() - 1)).flat_map(move |gy| {
            let dy = y.abs_diff(gy);
            let reach = if self.shape == StampShape::Manhattan {
                r - dy
            } else {
                r
            };
            (x.saturating_sub(reach)..=(x + reach).min(xmax)).filter_map(move |gx| {
                let dx = x.abs_diff(gx);
                let dist = match self.shape {
                    StampShape::Manhattan => (dx + dy) as f32,
                    StampShape::Square => dx.max(dy) as f32,
                    StampShape::Disk | StampShape::Cone { .. } => {
                        let d2 = (dx as u64).pow(2) + (dy as u64).pow(2);
                        if d2 > (r as u64).pow(2) {
                            return None;
                        }
                        if let Some((a, b, dir2, c)) = cone
                            && d2 != 0
                        {
                            let dx_s = gx as f64 - x as f64;
                            let dy_s = gy as f64 - y as f64;
                            let dot = a * dx_s + b * dy_s;
                            let bound = (dir2 * d2 as f64) * (c * c);
                            let inside = if c >= 0.0 {
                                dot >= 0.0 && dot * dot >= bound
                            } else {
                                dot >= 0.0 || dot * dot <= bound
                            };
                            if !inside {
                                return None;
                            }
                        }
                        sqrt_f64(d2 as f64) as f32
                    }
                };
                let t = 1.0 - dist * inv;
                let scale = match self.falloff {
                    StampFalloff::Constant => 1.0,
                    StampFalloff::Linear => t,
                    StampFalloff::Quadratic => t * t,
                };
                Some((gy, gx, canon_nonneg_f32(strength * scale)))
            })
        })
    }
}

enum Pass {
    Count { needed: usize, writes: bool },
    Unmark,
    Apply,
}

impl ChunkedGridField<'_> {
    // Only internal, prevalidated edits enter this pass. Use the reserved handle bit to
    // count shared tiles once. Replay the footprint to clear marks before any error.
    fn batch(
        &mut self,
        force: bool,
        mut edits: impl FnMut(&mut Self, &mut Pass),
    ) -> Result<(), SpatialError> {
        let mut count = Pass::Count {
            needed: 0,
            writes: force,
        };
        edits(self, &mut count);
        let Pass::Count { needed, writes } = count else {
            unreachable!()
        };
        if !writes {
            return Ok(());
        }
        if needed > 0 {
            edits(self, &mut Pass::Unmark);
        }
        if needed > self.free_pages() {
            return Err(SpatialError::CapacityExceeded);
        }
        let next = self.revision.checked_next()?;
        edits(self, &mut Pass::Apply);
        self.on_front_mutated(next);
        Ok(())
    }

    fn edit(
        &mut self,
        pass: &mut Pass,
        layer: u8,
        (f, y, x): (usize, usize, usize),
        value: f32,
        blend: StampBlend,
    ) {
        let layer = usize::from(layer);
        let (tile, _) = self.tile_and_local(layer, f, y, x);
        let p = &mut self.front_pages[tile];
        match pass {
            Pass::Count { needed, writes } => {
                *writes = true;
                if *p & FREE_PAGE_BIT == 0 && self.page_refs[*p as usize] > 1 {
                    *p |= FREE_PAGE_BIT;
                    *needed += 1;
                }
            }
            Pass::Unmark => *p &= !FREE_PAGE_BIT,
            Pass::Apply => {
                let old = self.read_front_cell(layer, f, y, x);
                let next = match blend {
                    StampBlend::Add => old + value,
                    StampBlend::Sub => old - value,
                    StampBlend::Max if old > value => old,
                    _ => value,
                };
                self.write_front_cell(layer, f, y, x, canon_nonneg_f32(next))
                    .expect("preflight reserved every shared tile");
            }
        }
    }

    /// Apply wall changes in order, clearing blocked cells across all layers atomically.
    pub fn set_walls_batch(&mut self, updates: &[(CellKey, bool)]) -> Result<(), SpatialError> {
        if updates
            .iter()
            .any(|&(c, _)| self.cell_to_local(c).is_none())
        {
            return Err(SpatialError::InvalidField);
        }
        self.batch(!updates.is_empty(), |grid, pass| {
            for &(cell, blocked) in updates {
                let loc = grid.cell_to_local(cell).expect("prevalidated cell");
                if blocked {
                    for layer in 0..grid.config.layers {
                        grid.edit(pass, layer, loc, 0.0, StampBlend::Replace);
                    }
                }
                if matches!(pass, Pass::Apply) {
                    let i = grid.mask_index(loc.0, loc.1, loc.2);
                    grid.open_mask[i] = u8::from(!blocked);
                }
            }
        })
    }

    /// Atomically overwrite open cells, in input order, with finite nonnegative values.
    pub fn set_cells_batch(
        &mut self,
        layer: u8,
        updates: &[(CellKey, f32)],
    ) -> Result<(), SpatialError> {
        if layer >= self.config.layers
            || updates
                .iter()
                .any(|&(c, v)| self.cell_to_local(c).is_none() || UtilityValue::try_new(v).is_err())
        {
            return Err(SpatialError::InvalidField);
        }
        self.batch(false, |grid, pass| {
            for &(c, v) in updates {
                if grid.is_open(c) {
                    grid.edit(
                        pass,
                        layer,
                        grid.cell_to_local(c).expect("prevalidated cell"),
                        v,
                        StampBlend::Replace,
                    );
                }
            }
        })
    }

    /// Remove a directed portal if present.
    pub fn remove_portal(&mut self, from: CellKey, to: CellKey) -> Result<bool, SpatialError> {
        if self.cell_to_local(from).is_none() || self.cell_to_local(to).is_none() || from == to {
            return Err(SpatialError::InvalidField);
        }
        let Ok(i) = self
            .portals_slice()
            .binary_search_by_key(&(to, from), |p| (p.to, p.from))
        else {
            return Ok(false);
        };
        let next = self.revision.checked_next()?;
        self.portals.copy_within(i + 1..self.portal_count, i);
        self.portal_count -= 1;
        self.on_front_mutated(next);
        Ok(true)
    }

    /// Apply one stamp, clipping the footprint to open cells on the center floor.
    pub fn splat_stamp_ex(&mut self, spec: StampSpec) -> Result<(), SpatialError> {
        self.splat_stamps_ex_batch(&[spec])
    }

    /// Validate and apply all stamps in input order with one revision change.
    pub fn splat_stamps_ex_batch(&mut self, specs: &[StampSpec]) -> Result<(), SpatialError> {
        self.stamps(specs.iter().copied(), false)
    }

    pub(super) fn splat_many(
        &mut self,
        layer: u8,
        stamps: &[(CellKey, u16, UtilityValue)],
        single: bool,
    ) -> Result<(), SpatialError> {
        if layer >= self.config.layers {
            return Err(SpatialError::InvalidField);
        }
        self.stamps(
            stamps.iter().map(|&(center, radius, v)| StampSpec {
                center,
                radius,
                layer,
                strength: v.get(),
                shape: StampShape::Manhattan,
                falloff: StampFalloff::Linear,
                blend: StampBlend::Add,
            }),
            single,
        )
    }

    fn stamps(
        &mut self,
        specs: impl Iterator<Item = StampSpec> + Clone,
        single: bool,
    ) -> Result<(), SpatialError> {
        for spec in specs.clone() {
            spec.validate(self)?;
        }
        let specs =
            specs.filter(|s| s.blend == StampBlend::Replace || canon_nonneg_f32(s.strength) > 0.0);
        self.batch(single && specs.clone().next().is_some(), |grid, pass| {
            for spec in specs.clone() {
                let (f, y, x) = grid.cell_to_local(spec.center).expect("prevalidated cell");
                for (gy, gx, value) in spec.cells(grid, y, x) {
                    if grid.open_mask[grid.mask_index(f, gy, gx)] != 0 {
                        grid.edit(pass, spec.layer, (f, gy, gx), value, spec.blend);
                    }
                }
            }
        })
    }
}
