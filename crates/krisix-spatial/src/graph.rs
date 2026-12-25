//! Sparse Compressed Sparse Row (CSR) `TacticalGraphField` sharing `FieldSample`,
//! `FieldRevision`, and `CandidateSource` with `ChunkedGridField`.

use krisix::{
    identity::TargetKey,
    score::{NormalizedScore, UtilityValue},
    snapshot::CanonicalHasher,
    tick::Tick,
};
use verim::math::canonicalize_zero_f32;

use crate::{CandidateSource, FieldRevision, FieldSample, SpatialError, UpdatePolicy, buf::MutBuf};

#[inline(always)]
pub(crate) fn canon_nonneg_f32(x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 || (x.to_bits() & 0x7F80_0000) == 0 {
        0.0
    } else if x >= f32::MAX || x.is_infinite() {
        f32::MAX
    } else {
        canonicalize_zero_f32(x)
    }
}

#[inline(always)]
pub(crate) fn canon_signed_f32(x: f32) -> f32 {
    if x.is_nan() || x == 0.0 || (x.to_bits() & 0x7F80_0000) == 0 {
        0.0
    } else if x.is_infinite() {
        if x.is_sign_positive() {
            f32::MAX
        } else {
            -f32::MAX
        }
    } else {
        canonicalize_zero_f32(x)
    }
}

/// Static configuration of a sparse [TacticalGraphField].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphConfig {
    /// Number of independent influence layers (`1..=16`).
    pub layers: u8,
    /// Update scheduling policy.
    pub update_policy: UpdatePolicy,
    /// Diffusion coupling rate in `[0.0, 1.0]`.
    pub diffusion: f32,
    /// Per-step decay rate in `[0.0, 1.0]`.
    pub decay: f32,
}

/// Exact buffer lengths for pure `#![no_std]` [TacticalGraphField::from_buffers].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphRequirements {
    /// Length for `nodes`, `node_order`, and `open_nodes` (`node_count`).
    pub nodes: usize,
    /// Length for `row_offsets` (`node_count + 1`).
    pub row_offsets: usize,
    /// Length for `col_indices` and `edge_weights` (`edge_count`).
    pub edges: usize,
    /// Length for `front_values` and `back_values` (`layers * node_count`).
    pub values: usize,
}

/// Caller-supplied mutable slices for `#![no_std]` [TacticalGraphField::from_buffers].
#[derive(Debug)]
pub struct GraphBuffers<'s> {
    /// Storage for node [TargetKey] identities.
    pub nodes: &'s mut [TargetKey],
    /// Sorted node index lookup table (`requirements.nodes`) for `O(log N)` target sampling.
    pub node_order: &'s mut [u32],
    /// Storage for CSR row offsets.
    pub row_offsets: &'s mut [u32],
    /// Storage for CSR neighbor indices.
    pub col_indices: &'s mut [u32],
    /// Storage for CSR edge weights.
    pub edge_weights: &'s mut [NormalizedScore],
    /// Open-node mask (`1` = open, `0` = blocked).
    pub open_nodes: &'s mut [u8],
    /// Live readable front layer values.
    pub front_values: &'s mut [f32],
    /// Staged back layer values.
    pub back_values: &'s mut [f32],
}

/// Caller-supplied mutable slices for `#![no_std]` [GraphSnapshot::from_buffers].
#[derive(Debug)]
pub struct GraphSnapshotBuffers<'s> {
    /// Front layer values (`requirements.values`).
    pub front_values: &'s mut [f32],
    /// Back layer values (`requirements.values`).
    pub back_values: &'s mut [f32],
    /// Open-node mask (`requirements.nodes`).
    pub open_nodes: &'s mut [u8],
}

impl GraphConfig {
    /// Validate numerical parameters and cadence.
    pub fn validate(&self) -> Result<(), SpatialError> {
        if self.layers == 0 || self.layers > 16 {
            return Err(SpatialError::InvalidField);
        }
        if !self.diffusion.is_finite()
            || !(0.0..=1.0).contains(&self.diffusion)
            || !self.decay.is_finite()
            || !(0.0..=1.0).contains(&self.decay)
        {
            return Err(SpatialError::InvalidField);
        }
        if let UpdatePolicy::Periodic { period } = self.update_policy
            && period == 0
        {
            return Err(SpatialError::InvalidField);
        }
        Ok(())
    }

    fn canonicalized(mut self) -> Self {
        self.diffusion = canon_nonneg_f32(self.diffusion);
        self.decay = canon_nonneg_f32(self.decay);
        self
    }

    /// Compute exact buffer lengths for `#![no_std]` construction.
    pub fn requirements(
        &self,
        node_count: usize,
        edge_count: usize,
    ) -> Result<GraphRequirements, SpatialError> {
        self.validate()?;
        if node_count == 0 || node_count > u32::MAX as usize {
            return Err(SpatialError::InvalidField);
        }
        let values = usize::from(self.layers)
            .checked_mul(node_count)
            .ok_or(SpatialError::CapacityExceeded)?;
        let row_offsets = node_count
            .checked_add(1)
            .ok_or(SpatialError::CapacityExceeded)?;
        crate::buf::check_layout::<TargetKey>(node_count)?;
        crate::buf::check_layout::<u32>(node_count)?;
        crate::buf::check_layout::<u8>(node_count)?;
        crate::buf::check_layout::<u32>(row_offsets)?;
        crate::buf::check_layout::<u32>(edge_count)?;
        crate::buf::check_layout::<NormalizedScore>(edge_count)?;
        crate::buf::check_layout::<f32>(values)?;
        Ok(GraphRequirements {
            nodes: node_count,
            row_offsets,
            edges: edge_count,
            values,
        })
    }
}

/// Reusable snapshot slot for [TacticalGraphField].
#[derive(Debug)]
pub struct GraphSnapshot<'s> {
    pub(crate) valid: bool,
    pub(crate) capture_gen: u64,
    pub(crate) topology_hash: [u8; 32],
    pub(crate) revision: FieldRevision,
    pub(crate) dirty: bool,
    pub(crate) slice_in_progress: bool,
    pub(crate) slice_cursor: usize,
    pub(crate) slice_edge_cursor: usize,
    pub(crate) slice_w_sum: f32,
    pub(crate) slice_diff_acc: f32,
    pub(crate) has_staged_commit: bool,
    pub(crate) staged_completed_tick: u64,
    pub(crate) canonical_digest: [u8; 32],
    pub(crate) front_values: MutBuf<'s, f32>,
    pub(crate) back_values: MutBuf<'s, f32>,
    pub(crate) open_nodes: MutBuf<'s, u8>,
}

impl<'s> GraphSnapshot<'s> {
    /// Construct a `#![no_std]` reusable [GraphSnapshot] from caller-owned slices.
    pub fn from_buffers(
        config: GraphConfig,
        node_count: usize,
        buffers: GraphSnapshotBuffers<'s>,
    ) -> Result<Self, SpatialError> {
        let req = config.requirements(node_count, 0)?;
        if buffers.front_values.len() < req.values
            || buffers.back_values.len() < req.values
            || buffers.open_nodes.len() < req.nodes
        {
            return Err(SpatialError::CapacityExceeded);
        }
        let fv = &mut buffers.front_values[..req.values];
        fv.fill(0.0_f32);
        let bv = &mut buffers.back_values[..req.values];
        bv.fill(0.0_f32);
        let on = &mut buffers.open_nodes[..req.nodes];
        on.fill(1u8);
        Ok(Self {
            valid: false,
            capture_gen: 0,
            topology_hash: [0; 32],
            revision: FieldRevision(0),
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            slice_edge_cursor: 0,
            slice_w_sum: 0.0,
            slice_diff_acc: 0.0,
            has_staged_commit: false,
            staged_completed_tick: u64::MAX,
            canonical_digest: [0; 32],
            front_values: MutBuf::borrowed(fv),
            back_values: MutBuf::borrowed(bv),
            open_nodes: MutBuf::borrowed(on),
        })
    }

    /// Whether this snapshot holds captured state.
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Captured canonical digest.
    pub const fn canonical_digest(&self) -> [u8; 32] {
        self.canonical_digest
    }
}

#[cfg(feature = "alloc")]
impl GraphSnapshot<'static> {
    /// Allocate a fixed-capacity owned [GraphSnapshot] for `config` and `node_count`.
    pub fn new_owned(config: GraphConfig, node_count: usize) -> Result<Self, SpatialError> {
        let req = config.requirements(node_count, 0)?;
        Ok(Self {
            valid: false,
            capture_gen: 0,
            topology_hash: [0; 32],
            revision: FieldRevision(0),
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            slice_edge_cursor: 0,
            slice_w_sum: 0.0,
            slice_diff_acc: 0.0,
            has_staged_commit: false,
            staged_completed_tick: u64::MAX,
            canonical_digest: [0; 32],
            front_values: MutBuf::owned_filled(req.values, 0.0_f32),
            back_values: MutBuf::owned_filled(req.values, 0.0_f32),
            open_nodes: MutBuf::owned_filled(req.nodes, 1u8),
        })
    }
}

/// Validated prepare token for infallible graph commit publication (ADR-0007).
#[derive(Debug)]
pub struct PreparedGraphCommit {
    instance_id: u64,
    pub(crate) commit_epoch: u64,
    pub(crate) publish_staged: bool,
    pub(crate) next_revision: FieldRevision,
}

/// Validated restore token for infallible graph restore (ADR-0007).
#[derive(Debug)]
pub struct PreparedGraphRestore {
    instance_id: u64,
    snapshot_digest: [u8; 32],
    pub(crate) capture_gen: u64,
    pub(crate) topology_hash: [u8; 32],
    pub(crate) revision: FieldRevision,
}

/// Sparse CSR tactical influence graph for nav-nodes, rooms, lanes, and chokepoints.
#[derive(Debug)]
pub struct TacticalGraphField<'s> {
    instance_id: u64,
    config: GraphConfig,
    topology_hash: [u8; 32],
    node_count: usize,
    revision: FieldRevision,
    dirty: bool,
    slice_in_progress: bool,
    slice_cursor: usize,
    slice_edge_cursor: usize,
    slice_w_sum: f32,
    slice_diff_acc: f32,
    has_staged_commit: bool,
    staged_completed_tick: u64,
    commit_epoch: u64,

    nodes: MutBuf<'s, TargetKey>,
    node_order: MutBuf<'s, u32>,
    row_offsets: MutBuf<'s, u32>,
    col_indices: MutBuf<'s, u32>,
    edge_weights: MutBuf<'s, NormalizedScore>,
    open_nodes: MutBuf<'s, u8>,
    front_values: MutBuf<'s, f32>,
    back_values: MutBuf<'s, f32>,
}

fn validate_and_index_nodes(
    nodes: &[TargetKey],
    row_offsets: &[u32],
    col_indices: &[u32],
    edge_weights: &[NormalizedScore],
    node_order: &mut [u32],
) -> Result<(), SpatialError> {
    let n = nodes.len();
    if n == 0
        || n > u32::MAX as usize
        || row_offsets.len() != n + 1
        || col_indices.len() != edge_weights.len()
        || row_offsets[0] != 0
        || row_offsets[n] as usize != col_indices.len()
    {
        return Err(SpatialError::InvalidField);
    }
    for w in row_offsets.windows(2) {
        if w[0] > w[1] {
            return Err(SpatialError::InvalidField);
        }
    }
    for &c in col_indices {
        if (c as usize) >= n {
            return Err(SpatialError::InvalidField);
        }
    }
    for (i, slot) in node_order.iter_mut().enumerate().take(n) {
        *slot = i as u32;
    }
    node_order[..n].sort_unstable_by(|&a, &b| nodes[a as usize].cmp(&nodes[b as usize]));
    for w in node_order[..n].windows(2) {
        if nodes[w[0] as usize] == nodes[w[1] as usize] {
            return Err(SpatialError::InvalidField);
        }
    }
    Ok(())
}

#[cfg(feature = "alloc")]
impl TacticalGraphField<'static> {
    /// Validate a CSR topology (rejecting duplicate `TargetKey`s) and allocate fixed-capacity storage.
    pub fn new_owned(
        config: GraphConfig,
        nodes: &[TargetKey],
        row_offsets: &[u32],
        col_indices: &[u32],
        edge_weights: &[NormalizedScore],
    ) -> Result<Self, SpatialError> {
        config.validate()?;
        let config = config.canonicalized();
        let req = config.requirements(nodes.len(), col_indices.len())?;
        let mut node_order = MutBuf::owned_filled(req.nodes, 0u32);
        validate_and_index_nodes(
            nodes,
            row_offsets,
            col_indices,
            edge_weights,
            &mut node_order,
        )?;

        let topology_hash =
            compute_topology_hash(&config, nodes, row_offsets, col_indices, edge_weights);

        let mut nodes_buf = MutBuf::owned_filled(req.nodes, TargetKey::None);
        nodes_buf.copy_from_slice(nodes);
        let mut ro_buf = MutBuf::owned_filled(req.row_offsets, 0u32);
        ro_buf.copy_from_slice(row_offsets);
        let mut ci_buf = MutBuf::owned_filled(req.edges, 0u32);
        ci_buf.copy_from_slice(col_indices);
        let mut ew_buf = MutBuf::owned_filled(req.edges, NormalizedScore::ZERO);
        ew_buf.copy_from_slice(edge_weights);

        Ok(Self {
            config,
            topology_hash,
            node_count: req.nodes,
            revision: FieldRevision(0),
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            slice_edge_cursor: 0,
            slice_w_sum: 0.0,
            slice_diff_acc: 0.0,
            has_staged_commit: false,
            staged_completed_tick: u64::MAX,
            instance_id: crate::next_instance_id(),
            commit_epoch: 1,
            nodes: nodes_buf,
            node_order,
            row_offsets: ro_buf,
            col_indices: ci_buf,
            edge_weights: ew_buf,
            open_nodes: MutBuf::owned_filled(req.nodes, 1u8),
            front_values: MutBuf::owned_filled(req.values, 0.0_f32),
            back_values: MutBuf::owned_filled(req.values, 0.0_f32),
        })
    }

    /// Allocate a matching reusable [GraphSnapshot].
    pub fn alloc_snapshot(&self) -> GraphSnapshot<'static> {
        GraphSnapshot {
            valid: false,
            capture_gen: 0,
            topology_hash: [0; 32],
            revision: FieldRevision(0),
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            slice_edge_cursor: 0,
            slice_w_sum: 0.0,
            slice_diff_acc: 0.0,
            has_staged_commit: false,
            staged_completed_tick: u64::MAX,
            canonical_digest: [0; 32],
            front_values: MutBuf::owned_filled(self.front_values.len(), 0.0_f32),
            back_values: MutBuf::owned_filled(self.back_values.len(), 0.0_f32),
            open_nodes: MutBuf::owned_filled(self.node_count, 1u8),
        }
    }
}

impl<'s> TacticalGraphField<'s> {
    /// Construct a pure `#![no_std]` zero-`alloc` [TacticalGraphField] from caller-owned slices.
    pub fn from_buffers(
        config: GraphConfig,
        nodes: &[TargetKey],
        row_offsets: &[u32],
        col_indices: &[u32],
        edge_weights: &[NormalizedScore],
        buffers: GraphBuffers<'s>,
    ) -> Result<Self, SpatialError> {
        config.validate()?;
        let config = config.canonicalized();
        let req = config.requirements(nodes.len(), col_indices.len())?;
        if buffers.nodes.len() < req.nodes
            || buffers.node_order.len() < req.nodes
            || buffers.row_offsets.len() < req.row_offsets
            || buffers.col_indices.len() < req.edges
            || buffers.edge_weights.len() < req.edges
            || buffers.open_nodes.len() < req.nodes
            || buffers.front_values.len() < req.values
            || buffers.back_values.len() < req.values
        {
            return Err(SpatialError::CapacityExceeded);
        }
        let no_s = &mut buffers.node_order[..req.nodes];
        validate_and_index_nodes(nodes, row_offsets, col_indices, edge_weights, no_s)?;

        let topology_hash =
            compute_topology_hash(&config, nodes, row_offsets, col_indices, edge_weights);

        let nodes_s = &mut buffers.nodes[..req.nodes];
        nodes_s.copy_from_slice(nodes);
        let ro_s = &mut buffers.row_offsets[..req.row_offsets];
        ro_s.copy_from_slice(row_offsets);
        let ci_s = &mut buffers.col_indices[..req.edges];
        ci_s.copy_from_slice(col_indices);
        let ew_s = &mut buffers.edge_weights[..req.edges];
        ew_s.copy_from_slice(edge_weights);
        let on_s = &mut buffers.open_nodes[..req.nodes];
        on_s.fill(1u8);
        let fv_s = &mut buffers.front_values[..req.values];
        fv_s.fill(0.0_f32);
        let bv_s = &mut buffers.back_values[..req.values];
        bv_s.fill(0.0_f32);

        Ok(Self {
            config,
            topology_hash,
            node_count: req.nodes,
            revision: FieldRevision(0),
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            slice_edge_cursor: 0,
            slice_w_sum: 0.0,
            slice_diff_acc: 0.0,
            has_staged_commit: false,
            staged_completed_tick: u64::MAX,
            instance_id: crate::next_instance_id(),
            commit_epoch: 1,
            nodes: MutBuf::borrowed(nodes_s),
            node_order: MutBuf::borrowed(no_s),
            row_offsets: MutBuf::borrowed(ro_s),
            col_indices: MutBuf::borrowed(ci_s),
            edge_weights: MutBuf::borrowed(ew_s),
            open_nodes: MutBuf::borrowed(on_s),
            front_values: MutBuf::borrowed(fv_s),
            back_values: MutBuf::borrowed(bv_s),
        })
    }

    /// Current committed revision.
    pub const fn revision(&self) -> FieldRevision {
        self.revision
    }

    /// Number of nodes in the CSR graph.
    pub const fn node_count(&self) -> usize {
        self.node_count
    }

    /// Mark dirty for [UpdatePolicy::DirtyEvent].
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Open or block a node (blocked nodes stay zero and reflect zero flux to open neighbors).
    ///
    /// Invalidates any in-flight/staged diffusion slice and bumps [FieldRevision].
    pub fn set_node_blocked(
        &mut self,
        node_index: usize,
        blocked: bool,
    ) -> Result<(), SpatialError> {
        if node_index >= self.node_count {
            return Err(SpatialError::InvalidField);
        }
        self.open_nodes[node_index] = u8::from(!blocked);
        if blocked {
            for layer in 0..usize::from(self.config.layers) {
                self.front_values[layer * self.node_count + node_index] = 0.0;
            }
        }
        self.on_front_mutated();
        Ok(())
    }

    /// Set a node's influence on `layer`.
    ///
    /// Invalidates any in-flight/staged diffusion slice and bumps [FieldRevision].
    pub fn set_node_value(
        &mut self,
        layer: u8,
        node_index: usize,
        value: UtilityValue,
    ) -> Result<(), SpatialError> {
        if layer >= self.config.layers || node_index >= self.node_count {
            return Err(SpatialError::InvalidField);
        }
        if self.open_nodes[node_index] == 0 {
            return Ok(());
        }
        self.front_values[usize::from(layer) * self.node_count + node_index] =
            canon_nonneg_f32(value.get());
        self.on_front_mutated();
        Ok(())
    }

    /// Sample a node by index.
    pub fn sample_node(&self, layer: u8, node_index: usize) -> Option<FieldSample> {
        if layer >= self.config.layers || node_index >= self.node_count {
            return None;
        }
        let raw = self.front_values[usize::from(layer) * self.node_count + node_index];
        let value = UtilityValue::try_new(canon_nonneg_f32(raw)).ok()?;
        Some(FieldSample {
            revision: self.revision,
            value,
        })
    }

    /// Sample a node by its stable [TargetKey] in `O(log N)` time.
    pub fn sample_target(&self, layer: u8, target: TargetKey) -> Option<FieldSample> {
        let pos = self
            .node_order
            .binary_search_by(|&idx| self.nodes[idx as usize].cmp(&target))
            .ok()?;
        let idx = self.node_order[pos] as usize;
        self.sample_node(layer, idx)
    }

    /// Advance zero-flux difference-form CSR diffusion charging strict deterministic work units.
    ///
    /// Never exceeds `max_edge_visits` even on high-degree hub nodes (intra-node edge slicing).
    /// Staged updates become visible at `F+1` via `prepare_commit` / `publish_commit`.
    pub fn step_slice(&mut self, tick: Tick, max_edge_visits: u32) -> Result<u32, SpatialError> {
        if max_edge_visits == 0 || self.has_staged_commit {
            return Ok(0);
        }
        let should_run = self.slice_in_progress
            || match self.config.update_policy {
                UpdatePolicy::EveryTick => true,
                UpdatePolicy::Periodic { period } => tick.0.is_multiple_of(u64::from(period)),
                UpdatePolicy::DirtyEvent => self.dirty,
            };
        if !should_run {
            return Ok(0);
        }
        if !self.slice_in_progress {
            self.slice_in_progress = true;
            self.slice_cursor = 0;
            self.slice_edge_cursor = 0;
            self.slice_w_sum = 0.0;
            self.slice_diff_acc = 0.0;
            self.dirty = false;
        }

        let layers = usize::from(self.config.layers);
        let total_nodes = layers * self.node_count;
        let mut budget_left = max_edge_visits;
        let mut spent = 0u32;
        let diff = self.config.diffusion;
        let retain = 1.0_f32 - self.config.decay;

        while self.slice_cursor < total_nodes && budget_left > 0 {
            let layer = self.slice_cursor / self.node_count;
            let u = self.slice_cursor % self.node_count;
            let start = self.row_offsets[u] as usize;
            let end = self.row_offsets[u + 1] as usize;
            let base = layer * self.node_count;

            if self.open_nodes[u] == 0 {
                self.back_values[base + u] = 0.0;
                self.slice_cursor += 1;
                self.slice_edge_cursor = 0;
                self.slice_w_sum = 0.0;
                self.slice_diff_acc = 0.0;
                budget_left -= 1;
                spent += 1;
                continue;
            }

            let c = self.front_values[base + u];
            let deg = end - start;
            if deg == 0 {
                self.back_values[base + u] = canon_nonneg_f32(c * retain);
                self.slice_cursor += 1;
                self.slice_edge_cursor = 0;
                self.slice_w_sum = 0.0;
                self.slice_diff_acc = 0.0;
                budget_left -= 1;
                spent += 1;
                continue;
            }

            let edge_rem = deg - self.slice_edge_cursor;
            let take = edge_rem.min(budget_left as usize);
            for k in 0..take {
                let e = start + self.slice_edge_cursor + k;
                let nb = self.col_indices[e] as usize;
                let w = self.edge_weights[e].get();
                self.slice_w_sum = canon_nonneg_f32(self.slice_w_sum + w);
                if self.open_nodes[nb] != 0 {
                    // Difference-form flux: zero-flux on uniform fields (`nb_val - c == 0.0`)
                    // and blocked neighbors (`c - c == 0.0`) with zero ULP drift!
                    let nb_val = self.front_values[base + nb];
                    self.slice_diff_acc = canon_signed_f32(self.slice_diff_acc + (nb_val - c) * w);
                }
            }
            self.slice_edge_cursor += take;
            budget_left -= take as u32;
            spent += take as u32;

            if self.slice_edge_cursor >= deg {
                let blended = if self.slice_w_sum > 0.0 && diff > 0.0 {
                    let flux = (self.slice_diff_acc / self.slice_w_sum) * diff;
                    if flux.is_finite() {
                        c + flux
                    } else if flux.is_sign_positive() {
                        f32::MAX
                    } else {
                        0.0
                    }
                } else {
                    c
                };
                self.back_values[base + u] = canon_nonneg_f32(canon_nonneg_f32(blended) * retain);
                self.slice_cursor += 1;
                self.slice_edge_cursor = 0;
                self.slice_w_sum = 0.0;
                self.slice_diff_acc = 0.0;
            }
        }

        if self.slice_cursor >= total_nodes {
            self.slice_in_progress = false;
            self.slice_cursor = 0;
            self.slice_edge_cursor = 0;
            self.slice_w_sum = 0.0;
            self.slice_diff_acc = 0.0;
            self.has_staged_commit = true;
            self.staged_completed_tick = tick.0;
            self.commit_epoch = self.commit_epoch.wrapping_add(1);
        }

        Ok(spent)
    }

    /// Validate phase of joint commit (ADR-0007). Publishes staged updates once `tick > completed_tick`.
    pub fn prepare_commit(&self, tick: Tick) -> Result<PreparedGraphCommit, SpatialError> {
        let publish_staged = self.has_staged_commit && tick.0 > self.staged_completed_tick;
        let next_revision = if publish_staged {
            FieldRevision(self.revision.0.saturating_add(1))
        } else {
            self.revision
        };
        Ok(PreparedGraphCommit {
            instance_id: self.instance_id,
            commit_epoch: self.commit_epoch,
            publish_staged,
            next_revision,
        })
    }

    /// Infallible publish phase of joint commit (ADR-0007).
    ///
    /// # Panics
    ///
    /// Panics if `prepared` is stale.
    pub fn publish_commit(&mut self, prepared: PreparedGraphCommit) {
        assert_eq!(
            prepared.instance_id, self.instance_id,
            "foreign graph token"
        );
        assert_eq!(
            prepared.commit_epoch, self.commit_epoch,
            "stale PreparedGraphCommit token"
        );
        if prepared.publish_staged {
            assert!(self.has_staged_commit, "staged graph commit missing");
            core::mem::swap(&mut self.front_values, &mut self.back_values);
            self.revision = prepared.next_revision;
            self.has_staged_commit = false;
            self.staged_completed_tick = u64::MAX;
            self.commit_epoch = self.commit_epoch.wrapping_add(1);
        }
    }

    /// Return the static [GraphConfig] bound to this field.
    pub const fn config(&self) -> GraphConfig {
        self.config
    }

    /// Return whether `node_idx` is currently open (`false` if blocked or out of bounds).
    pub fn is_node_open(&self, node_idx: usize) -> bool {
        self.open_nodes.get(node_idx).copied().unwrap_or(0) != 0
    }

    /// Convenience standalone commit (`prepare_commit` + `publish_commit`).
    pub fn commit(&mut self, tick: Tick) -> Result<FieldRevision, SpatialError> {
        let prepared = self.prepare_commit(tick)?;
        let rev = prepared.next_revision;
        self.publish_commit(prepared);
        Ok(rev)
    }

    /// Convenience standalone restore (`prepare_restore` + `publish_restore`).
    pub fn restore(&mut self, slot: &GraphSnapshot<'_>) -> Result<(), SpatialError> {
        let prepared = self.prepare_restore(slot)?;
        self.publish_restore(slot, prepared);
        Ok(())
    }

    /// Capture authoritative state into a matching-dimension `slot`.
    pub fn capture(&self, slot: &mut GraphSnapshot<'_>) -> Result<(), SpatialError> {
        if slot.front_values.len() != self.front_values.len()
            || slot.back_values.len() != self.back_values.len()
            || slot.open_nodes.len() != self.node_count
        {
            return Err(SpatialError::CapacityExceeded);
        }
        slot.front_values.copy_from_slice(&self.front_values);
        slot.back_values.copy_from_slice(&self.back_values);
        slot.open_nodes.copy_from_slice(&self.open_nodes);
        slot.capture_gen = slot.capture_gen.wrapping_add(1).max(1);
        slot.topology_hash = self.topology_hash;
        slot.revision = self.revision;
        slot.dirty = self.dirty;
        slot.slice_in_progress = self.slice_in_progress;
        slot.slice_cursor = self.slice_cursor;
        slot.slice_edge_cursor = self.slice_edge_cursor;
        slot.slice_w_sum = self.slice_w_sum;
        slot.slice_diff_acc = self.slice_diff_acc;
        slot.has_staged_commit = self.has_staged_commit;
        slot.staged_completed_tick = self.staged_completed_tick;
        slot.canonical_digest = self.canonical_digest();
        slot.valid = true;
        Ok(())
    }

    /// Validate phase of joint atomic restore.
    pub fn prepare_restore(
        &self,
        slot: &GraphSnapshot<'_>,
    ) -> Result<PreparedGraphRestore, SpatialError> {
        let total_nodes = usize::from(self.config.layers) * self.node_count;
        if !slot.valid
            || slot.topology_hash != self.topology_hash
            || slot.front_values.len() < self.front_values.len()
            || slot.back_values.len() < self.back_values.len()
            || slot.open_nodes.len() < self.node_count
            || (slot.slice_in_progress && slot.has_staged_commit)
            || (!slot.has_staged_commit && slot.staged_completed_tick != u64::MAX)
        {
            return Err(SpatialError::InvalidField);
        }
        for &m in &slot.open_nodes[..self.node_count] {
            if m > 1 {
                return Err(SpatialError::InvalidField);
            }
        }
        if slot.slice_in_progress {
            if slot.slice_cursor >= total_nodes {
                return Err(SpatialError::InvalidField);
            }
            if slot.slice_w_sum.to_bits() != canon_nonneg_f32(slot.slice_w_sum).to_bits()
                || slot.slice_diff_acc.to_bits() != canon_signed_f32(slot.slice_diff_acc).to_bits()
            {
                return Err(SpatialError::InvalidField);
            }
            let u = slot.slice_cursor % self.node_count;
            let deg = (self.row_offsets[u + 1] - self.row_offsets[u]) as usize;
            if slot.open_nodes[u] == 0 || deg == 0 {
                if slot.slice_edge_cursor != 0
                    || slot.slice_w_sum.to_bits() != 0
                    || slot.slice_diff_acc.to_bits() != 0
                {
                    return Err(SpatialError::InvalidField);
                }
            } else if slot.slice_edge_cursor >= deg {
                return Err(SpatialError::InvalidField);
            }
        } else if slot.slice_cursor != 0
            || slot.slice_edge_cursor != 0
            || slot.slice_w_sum.to_bits() != 0
            || slot.slice_diff_acc.to_bits() != 0
        {
            return Err(SpatialError::InvalidField);
        }

        // Validate every cell float bit pattern + zero-on-blocked invariant AND recompute
        // canonical BLAKE3 digest with zero allocation!
        let mut h = CanonicalHasher::new(b"spatial.graph.v1");
        h.update(&slot.topology_hash);
        h.update(&slot.revision.0.to_le_bytes());
        h.update(&[
            u8::from(slot.dirty),
            u8::from(slot.slice_in_progress),
            u8::from(slot.has_staged_commit),
        ]);
        if slot.slice_in_progress {
            h.update(&(slot.slice_cursor as u64).to_le_bytes());
            h.update(&(slot.slice_edge_cursor as u64).to_le_bytes());
            h.update(&canon_nonneg_f32(slot.slice_w_sum).to_bits().to_le_bytes());
            h.update(
                &canon_signed_f32(slot.slice_diff_acc)
                    .to_bits()
                    .to_le_bytes(),
            );
        }
        if slot.has_staged_commit {
            h.update(&slot.staged_completed_tick.to_le_bytes());
        }
        h.update(&slot.open_nodes[..self.node_count]);

        for (idx, &v) in slot.front_values[..total_nodes].iter().enumerate() {
            let cv = canon_nonneg_f32(v);
            if v.to_bits() != cv.to_bits() {
                return Err(SpatialError::InvalidField);
            }
            if slot.open_nodes[idx % self.node_count] == 0 && cv.to_bits() != 0 {
                return Err(SpatialError::InvalidField);
            }
            h.update(&cv.to_bits().to_le_bytes());
        }
        let back_count = if slot.has_staged_commit {
            total_nodes
        } else if slot.slice_in_progress {
            slot.slice_cursor
        } else {
            0
        };
        for (idx, &v) in slot.back_values[..back_count].iter().enumerate() {
            let cv = canon_nonneg_f32(v);
            if v.to_bits() != cv.to_bits() {
                return Err(SpatialError::InvalidField);
            }
            if slot.open_nodes[idx % self.node_count] == 0 && cv.to_bits() != 0 {
                return Err(SpatialError::InvalidField);
            }
            h.update(&cv.to_bits().to_le_bytes());
        }
        if h.finalize() != slot.canonical_digest {
            return Err(SpatialError::InvalidField);
        }

        Ok(PreparedGraphRestore {
            instance_id: self.instance_id,
            snapshot_digest: slot.canonical_digest,
            capture_gen: slot.capture_gen,
            topology_hash: slot.topology_hash,
            revision: slot.revision,
        })
    }

    /// Infallible publish phase of joint atomic restore.
    pub fn publish_restore(&mut self, slot: &GraphSnapshot<'_>, prepared: PreparedGraphRestore) {
        assert!(slot.valid, "invalid GraphSnapshot");
        assert_eq!(
            prepared.instance_id, self.instance_id,
            "foreign graph token"
        );
        assert_eq!(
            prepared.snapshot_digest, slot.canonical_digest,
            "snapshot digest changed"
        );
        assert_eq!(prepared.topology_hash, slot.topology_hash);
        assert_eq!(
            prepared.capture_gen, slot.capture_gen,
            "GraphSnapshot mutated after prepare_restore"
        );
        assert_eq!(prepared.topology_hash, self.topology_hash);
        assert_eq!(prepared.revision, slot.revision);

        let front_len = self.front_values.len();
        let back_len = self.back_values.len();
        self.front_values
            .copy_from_slice(&slot.front_values[..front_len]);
        self.back_values
            .copy_from_slice(&slot.back_values[..back_len]);
        self.open_nodes
            .copy_from_slice(&slot.open_nodes[..self.node_count]);
        self.revision = slot.revision;
        self.dirty = slot.dirty;
        self.slice_in_progress = slot.slice_in_progress;
        self.slice_cursor = slot.slice_cursor;
        self.slice_edge_cursor = slot.slice_edge_cursor;
        self.slice_w_sum = slot.slice_w_sum;
        self.slice_diff_acc = slot.slice_diff_acc;
        self.has_staged_commit = slot.has_staged_commit;
        self.staged_completed_tick = slot.staged_completed_tick;
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
    }

    /// Canonical BLAKE3 digest of all authoritative CSR graph state.
    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"spatial.graph.v1");
        h.update(&self.topology_hash);
        h.update(&self.revision.0.to_le_bytes());
        h.update(&[
            u8::from(self.dirty),
            u8::from(self.slice_in_progress),
            u8::from(self.has_staged_commit),
        ]);
        if self.slice_in_progress {
            h.update(&(self.slice_cursor as u64).to_le_bytes());
            h.update(&(self.slice_edge_cursor as u64).to_le_bytes());
            h.update(&canon_nonneg_f32(self.slice_w_sum).to_bits().to_le_bytes());
            h.update(
                &canon_signed_f32(self.slice_diff_acc)
                    .to_bits()
                    .to_le_bytes(),
            );
        }
        if self.has_staged_commit {
            h.update(&self.staged_completed_tick.to_le_bytes());
        }
        h.update(&self.open_nodes);
        for &v in self.front_values.iter() {
            h.update(&canon_nonneg_f32(v).to_bits().to_le_bytes());
        }
        if self.has_staged_commit {
            for &v in self.back_values.iter() {
                h.update(&canon_nonneg_f32(v).to_bits().to_le_bytes());
            }
        } else if self.slice_in_progress {
            for &v in &self.back_values[..self.slice_cursor] {
                h.update(&canon_nonneg_f32(v).to_bits().to_le_bytes());
            }
        }
        h.finalize()
    }

    #[inline]
    fn on_front_mutated(&mut self) {
        self.slice_in_progress = false;
        self.slice_cursor = 0;
        self.slice_edge_cursor = 0;
        self.slice_w_sum = 0.0;
        self.slice_diff_acc = 0.0;
        self.has_staged_commit = false;
        self.staged_completed_tick = u64::MAX;
        self.dirty = true;
        self.revision = FieldRevision(self.revision.0.saturating_add(1));
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
    }
}

impl CandidateSource for TacticalGraphField<'_> {
    fn candidates(&self) -> (FieldRevision, &[TargetKey]) {
        (self.revision, &self.nodes)
    }
}

fn compute_topology_hash(
    cfg: &GraphConfig,
    nodes: &[TargetKey],
    row_offsets: &[u32],
    col_indices: &[u32],
    edge_weights: &[NormalizedScore],
) -> [u8; 32] {
    let mut h = CanonicalHasher::new(b"spatial.graph.topo.v1");
    h.update(&[cfg.layers]);
    match cfg.update_policy {
        UpdatePolicy::EveryTick => h.update(&[0]),
        UpdatePolicy::Periodic { period } => {
            h.update(&[1]);
            h.update(&period.to_le_bytes());
        }
        UpdatePolicy::DirtyEvent => h.update(&[2]),
    }
    h.update(&canon_nonneg_f32(cfg.diffusion).to_bits().to_le_bytes());
    h.update(&canon_nonneg_f32(cfg.decay).to_bits().to_le_bytes());
    h.update(&(nodes.len() as u64).to_le_bytes());
    for &tk in nodes {
        crate::hash_target_key(tk, &mut h);
    }
    for &ro in row_offsets {
        h.update(&ro.to_le_bytes());
    }
    for &ci in col_indices {
        h.update(&ci.to_le_bytes());
    }
    for &w in edge_weights {
        h.update(&w.to_bits().to_le_bytes());
    }
    h.finalize()
}
