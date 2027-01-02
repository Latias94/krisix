use super::{CellKey, ChunkedGridField, SpatialError, TargetKey, UtilityValue, canon_signed_f32};
use crate::eqs::EqsResult;

/// Inclusive grid region. Circular bounds are clipped to the current window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridRegion {
    /// Axis-aligned rectangle with both corners inside the window.
    Rect {
        /// Minimum column and row.
        min: CellKey,
        /// Maximum column and row.
        max: CellKey,
    },
    /// Diamond measured in cardinal steps.
    Manhattan {
        /// In-bounds origin.
        center: CellKey,
        /// Maximum Manhattan distance.
        radius: u16,
    },
    /// Identical disks visited in ascending floor order.
    Cylinder {
        /// In-bounds origin supplying the horizontal coordinates.
        center: CellKey,
        /// Maximum Euclidean distance on each floor.
        radius: u16,
        /// First included floor.
        floor_min: u16,
        /// Last included floor.
        floor_max: u16,
    },
    /// Euclidean disk.
    Disk {
        /// In-bounds origin.
        center: CellKey,
        /// Maximum Euclidean distance.
        radius: u16,
    },
}

impl ChunkedGridField<'_> {
    pub(crate) fn region_cells(
        &self,
        region: GridRegion,
        open_only: bool,
    ) -> Result<impl Iterator<Item = CellKey> + '_, SpatialError> {
        self.region_cells_from(region, open_only, None)
    }

    // A continuation points directly at the next matching cell, even across
    // masked gaps. Reconstruct only the enclosing ranges, never their prefix.
    pub(crate) fn region_cells_from(
        &self,
        region: GridRegion,
        open_only: bool,
        resume: Option<CellKey>,
    ) -> Result<impl Iterator<Item = CellKey> + '_, SpatialError> {
        let local = |c| self.cell_to_local(c).ok_or(SpatialError::InvalidField);
        let (first, last, x0, y0, x1, y1, center) = match region {
            GridRegion::Rect { min, max } => {
                let (f, y, x) = local(min)?;
                let (g, b, a) = local(max)?;
                if f != g || x > a || y > b {
                    return Err(SpatialError::InvalidField);
                }
                (f, f, x, y, a, b, None)
            }
            GridRegion::Disk { center, radius }
            | GridRegion::Manhattan { center, radius }
            | GridRegion::Cylinder { center, radius, .. } => {
                let (f, y, x) = local(center)?;
                let (first, last) = if let GridRegion::Cylinder {
                    floor_min,
                    floor_max,
                    ..
                } = region
                {
                    if floor_min > floor_max || floor_max >= self.config.floors {
                        return Err(SpatialError::InvalidField);
                    }
                    (usize::from(floor_min), usize::from(floor_max))
                } else {
                    (f, f)
                };
                let r = usize::from(radius);
                (
                    first,
                    last,
                    x.saturating_sub(r),
                    y.saturating_sub(r),
                    x.saturating_add(r).min(self.config.width() - 1),
                    y.saturating_add(r).min(self.config.height() - 1),
                    Some((x, y, u64::from(radius))),
                )
            }
        };
        let matches = move |floor, y: usize, x: usize| {
            if let Some((a, b, r)) = center {
                let (dx, dy) = (x.abs_diff(a) as u64, y.abs_diff(b) as u64);
                // Both deltas are clipped to the u16 radius before squaring.
                let distance_ok = if matches!(region, GridRegion::Manhattan { .. }) {
                    dx + dy <= r
                } else {
                    dx * dx + dy * dy <= r * r
                };
                if !distance_ok {
                    return false;
                }
            }
            !open_only || self.open_mask[self.mask_index(floor, y, x)] != 0
        };
        let (f0, sy, sx) = resume.map(local).transpose()?.unwrap_or((first, y0, x0));
        if resume.is_some()
            && (!(first..=last).contains(&f0)
                || !(x0..=x1).contains(&sx)
                || !(y0..=y1).contains(&sy)
                || !matches(f0, sy, sx))
        {
            return Err(SpatialError::InvalidField);
        }
        let cs = usize::from(self.config.chunk_size);
        Ok((f0..=last).flat_map(move |floor| {
            let cx0 = if floor == f0 { sx / cs } else { x0 / cs };
            (cx0..=x1 / cs).flat_map(move |cx| {
                let first_col = floor == f0 && cx == cx0;
                let cy0 = if first_col { sy / cs } else { y0 / cs };
                (cy0..=y1 / cs).flat_map(move |cy| {
                    let first_chunk = first_col && cy == cy0;
                    let start_x = if first_chunk { sx } else { x0.max(cx * cs) };
                    (start_x..=x1.min((cx + 1) * cs - 1)).flat_map(move |x| {
                        let start_y = if first_chunk && x == sx {
                            sy
                        } else {
                            y0.max(cy * cs)
                        };
                        (start_y..=y1.min((cy + 1) * cs - 1)).filter_map(move |y| {
                            if matches(floor, y, x) {
                                self.local_to_cell(floor, y, x)
                            } else {
                                None
                            }
                        })
                    })
                })
            })
        }))
    }

    /// Visit matching cells in floor order, then ascending logical key order, optionally excluding walls.
    pub fn visit_region(
        &self,
        region: GridRegion,
        open_only: bool,
        visit: impl FnMut(CellKey),
    ) -> Result<(), SpatialError> {
        self.region_cells(region, open_only)?.for_each(visit);
        Ok(())
    }

    /// Rank scored cells by descending utility, then ascending key. None excludes a cell.
    pub fn top_k_into(
        &self,
        region: GridRegion,
        open_only: bool,
        mut score: impl FnMut(CellKey) -> Option<UtilityValue>,
        out: &mut [EqsResult],
    ) -> Result<usize, SpatialError> {
        let mut len = 0;
        for cell in self.region_cells(region, open_only)? {
            let Some(score) = score(cell) else { continue };
            let item = EqsResult {
                target: TargetKey::Cell(cell),
                score,
            };
            let pos = out[..len].partition_point(|v| v.cmp_best_first(&item).is_lt());
            if pos < out.len() {
                len = (len + 1).min(out.len());
                out.copy_within(pos..len - 1, pos + 1);
                out[pos] = item;
            }
        }
        Ok(len)
    }

    /// Greatest finite signed evaluation, breaking ties by ascending key.
    pub fn arg_max_in_region(
        &self,
        region: GridRegion,
        open_only: bool,
        eval: impl FnMut(CellKey) -> Option<f32>,
    ) -> Result<Option<(CellKey, f32)>, SpatialError> {
        self.extreme(region, open_only, eval, |a, b| a > b)
    }

    /// Least finite signed evaluation, breaking ties by ascending key.
    pub fn arg_min_in_region(
        &self,
        region: GridRegion,
        open_only: bool,
        eval: impl FnMut(CellKey) -> Option<f32>,
    ) -> Result<Option<(CellKey, f32)>, SpatialError> {
        self.extreme(region, open_only, eval, |a, b| a < b)
    }

    fn extreme(
        &self,
        region: GridRegion,
        open_only: bool,
        mut eval: impl FnMut(CellKey) -> Option<f32>,
        better: impl Fn(f32, f32) -> bool,
    ) -> Result<Option<(CellKey, f32)>, SpatialError> {
        let mut best = None;
        for cell in self.region_cells(region, open_only)? {
            let Some(v) = eval(cell) else { continue };
            if !v.is_finite() {
                return Err(SpatialError::InvalidField);
            }
            let v = canon_signed_f32(v);
            if best
                .is_none_or(|(prev_cell, prev)| better(v, prev) || (v == prev && cell < prev_cell))
            {
                best = Some((cell, v));
            }
        }
        Ok(best)
    }
}
