//! Spatial v1 uses interleaved grid values and separate graph value arrays.
use super::*;
use krisix_spatial::{FieldLayoutSkew, UpdatePolicy, grid::GridConfig, wire_section};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Geometry {
    hash: [u8; 32],
    width: usize,
    height: usize,
    per_layer: usize,
}

impl DiffOptions {
    /// Resolve local grid coordinates when both checkpoint hashes match this
    /// logical configuration. Physical page counts and layout skew are ignored.
    pub fn with_grid_config(mut self, cfg: &GridConfig) -> Result<Self, CookError> {
        cfg.validate_logical()?;
        // Mirror grid::compute_grid_config_hash. Origin belongs to checkpoint
        // metadata and may have shifted since the bundle was authored.
        let mut h = CanonicalHasher::new(b"spatial.grid.cfg.v1");
        for n in [cfg.chunk_size, cfg.chunks_x, cfg.chunks_y, cfg.floors] {
            h.update(&n.to_le_bytes());
        }
        h.update(&[cfg.layers]);
        h.update(&(cfg.max_portals as u64).to_le_bytes());
        match cfg.update_policy {
            UpdatePolicy::EveryTick => h.update(&[0]),
            UpdatePolicy::Periodic { period } => {
                h.update(&[1]);
                h.update(&period.to_le_bytes());
            }
            UpdatePolicy::DirtyEvent => h.update(&[2]),
        }
        for n in [cfg.diffusion, cfg.decay] {
            let bits = if n.is_normal() { n.to_bits() } else { 0 };
            h.update(&bits.to_le_bytes());
        }
        self.grid = Some(Geometry {
            hash: h.finalize(),
            width: cfg.width(),
            height: cfg.height(),
            per_layer: cfg.total_cells_per_layer()?,
        });
        Ok(self)
    }

    /// Read just the optional logical grid configuration from a KRISIXBN bundle.
    pub fn with_grid_bundle(self, bytes: &[u8], limits: &WireLimits) -> Result<Self, CookError> {
        let view = EnvelopeView::parse_with_support(bytes, limits, |_, _| true)?;
        if view.header().magic != krisix::wire::KRISIXBN_MAGIC {
            return Err(WireError::InvalidMagic.into());
        }
        let Some((e, payload)) = view.section_entry(Kind::SPATIAL_GRID) else {
            return Ok(self);
        };
        if e.schema_version != wire_section::SPATIAL_SCHEMA_VERSION {
            return Err(WireError::UnsupportedVersion.into());
        }
        // The decoder validates a local page budget, but allocates no pages.
        let cfg =
            wire_section::decode_grid_config(payload, FieldLayoutSkew(0), u32::MAX as usize - 1)?;
        self.with_grid_config(&cfg)
    }
}

struct Position {
    geometry: Option<Geometry>,
    per_layer: Option<usize>,
    index: usize,
    wall: bool,
}
impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(stride) = self.per_layer else {
            return write!(f, "linear={}", self.index);
        };
        if !self.wall {
            write!(f, "layer={},", self.index / stride)?;
        }
        let i = self.index % stride;
        if let Some(g) = self.geometry {
            write!(
                f,
                "floor={},y={},x={}",
                i / g.width / g.height,
                (i / g.width) % g.height,
                i % g.width
            )
        } else {
            write!(f, "linear={i}")
        }
    }
}

impl Walk<'_, '_> {
    pub(super) fn grid(&mut self) -> ResultWire {
        let hashes = self.field("config_hash", Reader::digest)?;
        self.field("canonical_digest", Reader::digest)?;
        self.field("revision", Reader::u64)?;
        self.field("origin.x", Reader::i32)?;
        self.field("origin.y", Reader::i32)?;
        self.field("dirty", Reader::flag)?;
        self.field("slice_in_progress", Reader::flag)?;
        self.field("has_staged_commit", Reader::flag)?;
        self.field("slice_cursor", Reader::u64)?;
        self.field("staged_completed_tick", Reader::u64)?;
        let masks = self.count("mask_len")?;
        let per_layer = (masks[0] != 0 && masks[0] == masks[1]).then_some(masks[0]);
        let geometry = self
            .options
            .grid
            .filter(|g| hashes == [Some(Digest(g.hash)); 2] && per_layer == Some(g.per_layer));
        let pos = |index, wall| Position {
            geometry,
            per_layer,
            index,
            wall,
        };
        for i in 0..self.extent(masks) {
            self.branch(masks.map(|n| i < n), |w| {
                w.field(format_args!("wall[{}]", pos(i, true)), |r| Ok(!r.flag()?))?;
                Ok(())
            })?;
        }
        let front = self.count("total_cells")?;
        let back = self.count("back_count")?;
        if (0..2).any(|i| back[i] > front[i]) {
            return Err(WireError::InvalidFlags);
        }
        for i in 0..self.extent(front) {
            for (name, counts) in [("front", front), ("back", back)] {
                self.branch(counts.map(|n| i < n), |w| {
                    w.field(format_args!("{name}[{}]", pos(i, false)), Reader::float)?;
                    Ok(())
                })?;
            }
        }
        let portals = self.count("portal_count")?;
        self.indexed("portal", portals, |w| {
            w.field("from", Reader::cell)?;
            w.field("to", Reader::cell)?;
            w.field("weight", Reader::float)?;
            Ok(())
        })
    }
    pub(super) fn graph(&mut self) -> ResultWire {
        self.field("topology_hash", Reader::digest)?;
        self.field("canonical_digest", Reader::digest)?;
        self.field("revision", Reader::u64)?;
        self.field("dirty", Reader::flag)?;
        self.field("slice_in_progress", Reader::flag)?;
        self.field("slice_cursor", Reader::u64)?;
        self.field("slice_edge_cursor", Reader::u64)?;
        self.field("slice_w_sum", Reader::float)?;
        self.field("slice_diff_acc", Reader::float)?;
        self.field("has_staged_commit", Reader::flag)?;
        self.field("staged_completed_tick", Reader::u64)?;
        let nodes = self.count("node_count")?;
        self.sequence("open_nodes", nodes, Reader::flag)?;
        let front = self.count("val_count")?;
        let back = self.count("back_count")?;
        self.sequence("front", front, Reader::float)?;
        self.sequence("back", back, Reader::float)
    }
    pub(super) fn eqs(&mut self) -> ResultWire {
        self.field("canonical_digest", Reader::digest)?;
        self.field("max_queries", Reader::u32)?;
        self.field("max_top_k", Reader::u32)?;
        self.field("next_query_id", Reader::u64)?;
        self.field("round_robin_after_id", Reader::u64)?;
        let counts = self.count("active_count")?;
        self.keyed("query", "EqsQueryId", counts, Reader::u64, |w| {
            w.read(Reader::u64)?;
            w.field("agent", Reader::u64)?;
            w.field("status", |r| {
                r.label(&["InProgress", "Ready", "Stale", "Failed"])
            })?;
            w.field("source_revision", Reader::u64)?;
            w.field("cursor", Reader::u64)?;
            w.field("top_k_cap", Reader::u16)?;
            let k = w
                .field("top_k_len", Reader::u16)?
                .map(|v| usize::from(v.unwrap_or_default()));
            w.field("restarts_used", Reader::u16)?;
            let policy = w.field("restart_policy", |r| {
                r.label(&["RestartOnChange", "FailOnChange"])
            })?;
            w.branch(policy.map(|p| p == Some("RestartOnChange")), |w| {
                w.field("max_restarts", Reader::u16)?;
                Ok(())
            })?;
            w.field("deadline", Reader::u64)?;
            w.field("completed_at_tick", Reader::u64)?;
            w.indexed("top_k", k, |w| {
                w.field("target", Reader::target)?;
                w.field("score", Reader::float)?;
                Ok(())
            })
        })
    }
}
