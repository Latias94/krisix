//! Spatial v1 uses interleaved grid values and separate graph value arrays.
use super::*;
use krisix::identity::CellKey;
use krisix_spatial::{FieldLayoutSkew, grid::GridConfig, wire_section};

fn float64(r: &mut Reader<'_>) -> ResultWire<Float64> {
    r.u64().map(Float64)
}

fn cell(r: &mut Reader<'_>) -> ResultWire<CellKey> {
    Ok(CellKey {
        chunk_x: r.i32()?,
        chunk_y: r.i32()?,
        floor: r.u16()?,
        local_x: r.u16()?,
        local_y: r.u16()?,
    })
}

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
        let hash = cfg.logical_config_hash()?;
        self.grid = Some(Geometry {
            hash,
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
    show_layer: bool,
}
impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(stride) = self.per_layer else {
            return write!(f, "linear={}", self.index);
        };
        if self.show_layer {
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

impl Walk<'_, '_, '_> {
    pub(super) fn grid(&mut self) -> ResultWire {
        let hashes = self.field("config_hash", digest)?;
        self.field("canonical_digest", digest)?;
        self.field("revision", Reader::u64)?;
        self.field("origin.x", Reader::i32)?;
        self.field("origin.y", Reader::i32)?;
        self.field("dirty", Reader::bool)?;
        let slice = self.field("slice_in_progress", Reader::bool)?;
        self.field("has_staged_commit", Reader::bool)?;
        let cursor = self.field("slice_cursor", Reader::u64)?;
        self.field("staged_completed_tick", Reader::u64)?;
        let masks = self.count("mask_len")?;
        let per_layer = (masks[0] != 0 && masks[0] == masks[1]).then_some(masks[0]);
        let geometry = self
            .options
            .grid
            .filter(|g| hashes == [Some(Digest(g.hash)); 2] && per_layer == Some(g.per_layer));
        let pos = |index, show_layer| Position {
            geometry,
            per_layer,
            index,
            show_layer,
        };
        for i in 0..self.extent(masks) {
            self.branch(masks.map(|n| i < n), |w| {
                w.field(format_args!("wall[{}]", pos(i, false)), |r| Ok(!r.bool()?))?;
                Ok(())
            })?;
        }
        let front = self.count("total_cells")?;
        let back = self.count("back_count")?;
        if (0..2).any(|i| back[i] > front[i]) {
            return Err(WireError::InvalidFlags);
        }
        let in_portals =
            core::array::from_fn(|i| slice[i] == Some(true) && cursor[i] == Some(front[i] as u64));
        self.branch(in_portals, |w| {
            w.field("portal_cursor", Reader::u64)?;
            w.field("portal_net", float64)?;
            Ok(())
        })?;
        for i in 0..self.extent(front) {
            for (name, counts) in [("front", front), ("back", back)] {
                self.branch(counts.map(|n| i < n), |w| {
                    w.field(format_args!("{name}[{}]", pos(i, true)), float)?;
                    Ok(())
                })?;
            }
        }
        let portals = self.count("portal_count")?;
        self.indexed("portal", portals, |w| {
            w.field("from", cell)?;
            w.field("to", cell)?;
            w.field("weight", float)?;
            Ok(())
        })
    }
    pub(super) fn graph(&mut self) -> ResultWire {
        self.field("topology_hash", digest)?;
        self.field("canonical_digest", digest)?;
        self.field("revision", Reader::u64)?;
        self.field("dirty", Reader::bool)?;
        self.field("slice_in_progress", Reader::bool)?;
        self.field("slice_cursor", Reader::u64)?;
        self.field("slice_edge_cursor", Reader::u64)?;
        self.field("slice_w_sum", float64)?;
        self.field("slice_val_sum", float64)?;
        self.field("slice_any_diff", Reader::bool)?;
        self.field("has_staged_commit", Reader::bool)?;
        self.field("staged_completed_tick", Reader::u64)?;
        let nodes = self.count("node_count")?;
        self.sequence("open_nodes", nodes, Reader::bool)?;
        self.indexed("layer_params", [krisix_spatial::MAX_LAYERS; 2], |w| {
            let overrides = w.field("override", Reader::bool)?;
            w.branch(present(overrides), |w| {
                w.field("diffusion", float)?;
                w.field("decay", float)?;
                Ok(())
            })
        })?;
        let edges = self.count("edge_count")?;
        self.sequence("edge_weights", edges, float)?;
        let front = self.count("val_count")?;
        let back = self.count("back_count")?;
        self.sequence("front", front, float)?;
        self.sequence("back", back, float)
    }
    pub(super) fn eqs(&mut self) -> ResultWire {
        self.field("canonical_digest", digest)?;
        self.field("max_queries", Reader::u32)?;
        self.field("max_top_k", Reader::u32)?;
        self.field("next_query_id", Reader::u64)?;
        self.field("round_robin_after_id", Reader::u64)?;
        let counts = self.count("active_count")?;
        self.keyed("query", "EqsQueryId", counts, Reader::u64, |w| {
            w.read(Reader::u64)?;
            w.field("agent", Reader::u64)?;
            w.field("query_tag", Reader::u32)?;
            let generator = w.field("generator", |r| {
                label(
                    r,
                    &["FullSource", "GridRadius", "GraphHops", "GridCylinder"],
                )
            })?;
            w.branch(generator.map(|g| g == Some("GridRadius")), |w| {
                w.field("generator.center", cell)?;
                w.field("generator.radius", Reader::u16)?;
                w.field("generator.open_only", Reader::bool)?;
                Ok(())
            })?;
            w.branch(generator.map(|g| g == Some("GridCylinder")), |w| {
                w.field("generator.center", cell)?;
                w.field("generator.radius", Reader::u16)?;
                w.field("generator.floor_min", Reader::u16)?;
                w.field("generator.floor_max", Reader::u16)?;
                Ok(())
            })?;
            w.branch(generator.map(|g| g == Some("GraphHops")), |w| {
                w.field("generator.root_node", Reader::u32)?;
                w.field("generator.max_hops", Reader::u16)?;
                Ok(())
            })?;
            let status = w.field("status", |r| {
                label(r, &["InProgress", "Ready", "Stale", "Failed"])
            })?;
            w.field("source_id", Reader::u64)?;
            w.field("source_revision", Reader::u64)?;
            // The high bit signals a grid continuation following the count.
            let cursor = w.read(Reader::u64)?;
            const NEXT: u64 = 1 << 63;
            w.compare(
                "cursor",
                cursor.map(|v| v.map(|raw| raw & !NEXT)),
                |out, _, count| write!(out, "{count}"),
            );
            w.branch(cursor.map(|v| v.is_some_and(|raw| raw & NEXT != 0)), |w| {
                w.field("next_cell", cell)?;
                Ok(())
            })?;
            w.field("top_k_cap", Reader::u16)?;
            let k = w
                .field("top_k_len", Reader::u16)?
                .map(|v| usize::from(v.unwrap_or_default()));
            w.field("restarts_used", Reader::u16)?;
            let policy = w.field("restart_policy", |r| {
                label(r, &["RestartOnChange", "FailOnChange"])
            })?;
            w.branch(policy.map(|p| p == Some("RestartOnChange")), |w| {
                w.field("max_restarts", Reader::u16)?;
                Ok(())
            })?;
            w.field("deadline", Reader::u64)?;
            w.field("completed_at_tick", Reader::u64)?;
            w.branch(status.map(|s| s == Some("Ready")), |w| {
                w.field("visible", Reader::bool)?;
                Ok(())
            })?;
            w.indexed("top_k", k, |w| {
                w.field("target", Reader::target)?;
                w.field("score", float)?;
                Ok(())
            })
        })
    }
}

impl DiffOptions {
    /// Resolve flow cell coordinates when both checkpoints match this logical configuration.
    pub fn with_flow_config(
        mut self,
        cfg: &krisix_spatial::flow::FlowConfig,
    ) -> Result<Self, CookError> {
        self.flow = Some(Geometry {
            hash: cfg.logical_config_hash()?,
            width: cfg.width(),
            height: cfg.height(),
            per_layer: cfg.total_cells()?,
        });
        Ok(self)
    }
}

impl Walk<'_, '_, '_> {
    pub(super) fn flow(&mut self) -> ResultWire {
        let hashes = self.field("config_hash", digest)?;
        self.field("canonical_digest", digest)?;
        self.field("topology_revision", Reader::u64)?;
        self.field("published_topology_revision", Reader::u64)?;
        self.field("field_revision", Reader::u64)?;
        let status = self.field("status", |r| {
            label(r, &["Clean", "Dirty", "Searching", "StagedForNextTick"])
        })?;
        self.field("staged_completed_tick", Reader::u64)?;
        self.field("active_cell", Reader::u32)?;
        self.field("incoming_cursor", Reader::u16)?;
        let goals = self
            .field("goal_count", Reader::u16)?
            .map(|n| usize::from(n.unwrap_or_default()));
        let portals = self
            .field("portal_count", Reader::u16)?
            .map(|n| usize::from(n.unwrap_or_default()));
        self.field("origin.x", Reader::i32)?;
        self.field("origin.y", Reader::i32)?;
        self.indexed("goal", goals, |w| {
            w.field("cell", Reader::u32)?;
            w.field("base_cost", Reader::u32)?;
            Ok(())
        })?;
        self.indexed("portal", portals, |w| {
            w.field("from", Reader::u32)?;
            w.field("to", Reader::u32)?;
            w.field("cost", Reader::u16)?;
            Ok(())
        })?;
        // No cell count on the wire. Each side can independently carry a continuation.
        let mut cells = [0; 2];
        let mut back = [0; 2];
        for i in 0..2 {
            if !self.enabled[i] {
                continue;
            }
            let has_back = matches!(status[i], Some("Searching" | "StagedForNextTick"));
            let width = if has_back { 28 } else { 14 };
            let remaining = self.inputs[i].len();
            // `FlowConfig::validate_logical` guarantees `chunk_size >= 2` -> at least 4 cells.
            if remaining < 4 * width || !remaining.is_multiple_of(width) {
                return Err(WireError::OutOfBounds);
            }
            cells[i] = remaining / width;
            if has_back {
                back[i] = cells[i];
            }
        }
        let geometry = self
            .options
            .flow
            .filter(|g| hashes == [Some(Digest(g.hash)); 2] && cells == [g.per_layer; 2]);
        let position = |index| Position {
            geometry,
            per_layer: geometry.map(|g| g.per_layer),
            index,
            show_layer: false,
        };
        for i in 0..self.extent(cells) {
            self.branch(cells.map(|n| i < n), |w| {
                w.field(format_args!("terrain[{}]", position(i)), Reader::u8)?;
                Ok(())
            })?;
        }
        for i in 0..self.extent(back) {
            self.branch(back.map(|n| i < n), |w| {
                w.field(format_args!("search[{}]", position(i)), |r| {
                    label(r, &["Unseen", "Open", "Settled"])
                })?;
                Ok(())
            })?;
        }
        for (name, counts) in [("front", cells), ("back", back)] {
            for i in 0..self.extent(counts) {
                self.branch(counts.map(|n| i < n), |w| {
                    let pos = position(i);
                    w.field(format_args!("{name}[{pos}].cost"), Reader::u64)?;
                    w.field(format_args!("{name}[{pos}].succ"), Reader::u32)?;
                    w.field(format_args!("{name}[{pos}].kind"), |r| {
                        label(
                            r,
                            &[
                                "N",
                                "NE",
                                "E",
                                "SE",
                                "S",
                                "SW",
                                "W",
                                "NW",
                                "Portal",
                                "Goal",
                                "Unreachable",
                            ],
                        )
                    })?;
                    Ok(())
                })?;
            }
        }
        Ok(())
    }
}
