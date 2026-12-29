use super::{CellKey, ChunkedGridField, SpatialError, TargetKey, UtilityValue, canon_signed_f32};
use crate::eqs::EqsResult;

/// Inclusive region on one floor. Circular bounds are clipped to the current window.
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
        let local = |c| self.cell_to_local(c).ok_or(SpatialError::InvalidField);
        let (floor, x0, y0, x1, y1, center) = match region {
            GridRegion::Rect { min, max } => {
                let (f, y, x) = local(min)?;
                let (g, b, a) = local(max)?;
                if f != g || x > a || y > b {
                    return Err(SpatialError::InvalidField);
                }
                (f, x, y, a, b, None)
            }
            GridRegion::Disk { center, radius } | GridRegion::Manhattan { center, radius } => {
                let (f, y, x) = local(center)?;
                let r = usize::from(radius);
                (
                    f,
                    x.saturating_sub(r),
                    y.saturating_sub(r),
                    (x + r).min(self.config.width() - 1),
                    (y + r).min(self.config.height() - 1),
                    Some((x, y, r)),
                )
            }
        };
        // CellKey order is chunk x, chunk y, floor, local x, local y.
        let cs = usize::from(self.config.chunk_size);
        Ok((x0 / cs..=x1 / cs).flat_map(move |cx| {
            (y0 / cs..=y1 / cs).flat_map(move |cy| {
                (x0.max(cx * cs)..=x1.min((cx + 1) * cs - 1)).flat_map(move |x| {
                    (y0.max(cy * cs)..=y1.min((cy + 1) * cs - 1)).filter_map(move |y| {
                        if let Some((a, b, r)) = center {
                            let (dx, dy) = (x.abs_diff(a) as u64, y.abs_diff(b) as u64);
                            let outside = if matches!(region, GridRegion::Disk { .. }) {
                                dx * dx + dy * dy > (r as u64).pow(2)
                            } else {
                                dx + dy > r as u64
                            };
                            if outside {
                                return None;
                            }
                        }
                        if open_only && self.open_mask[self.mask_index(floor, y, x)] == 0 {
                            return None;
                        }
                        self.local_to_cell(floor, y, x)
                    })
                })
            })
        }))
    }

    /// Visit matching cells in ascending logical key order, optionally excluding walls.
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
            if best.is_none_or(|(_, prev)| better(v, prev)) {
                best = Some((cell, v));
            }
        }
        Ok(best)
    }
}
