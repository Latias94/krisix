//! Sparse Compressed Sparse Row (CSR) `TacticalGraphField` sharing `FieldSample`,
//! `FieldRevision`, and `CandidateSource` with `ChunkedGridField`.

use core::num::NonZeroU32;
use krisix::{
    identity::TargetKey,
    score::{NormalizedScore, UtilityValue},
    snapshot::CanonicalHasher,
    tick::Tick,
};
use verim::math::canonicalize_zero_f32;

use crate::{
    CandidateSource, FieldRevision, FieldSample, FieldSourceId, LayerDiffusion, MAX_LAYERS,
    SourceStamp, SpatialError, UpdatePolicy,
    buf::MutBuf,
    frontier::{Frontier, NONE},
};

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

// The smallest nonzero product of two canonical f32 inputs is normal in f64.
pub(crate) fn canon_nonneg_f64(x: f64) -> f64 {
    if x.is_normal() && x.is_sign_positive() {
        x
    } else {
        0.0
    }
}

pub(crate) fn validate_edge_state(
    cursor: usize,
    weight: f64,
    value: f64,
    any_diff: bool,
) -> Result<(), SpatialError> {
    if weight.to_bits() != canon_nonneg_f64(weight).to_bits()
        || value.to_bits() != canon_nonneg_f64(value).to_bits()
        || (cursor == 0 && (weight != 0.0 || value != 0.0 || any_diff))
    {
        return Err(SpatialError::InvalidField);
    }
    Ok(())
}

fn hash_edge_state(
    h: &mut CanonicalHasher,
    cursor: usize,
    weight: f64,
    value: f64,
    any_diff: bool,
) {
    h.update(&(cursor as u64).to_le_bytes());
    h.update(&canon_nonneg_f64(weight).to_le_bytes());
    h.update(&canon_nonneg_f64(value).to_le_bytes());
    h.update(&[u8::from(any_diff)]);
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
    /// Optional overrides indexed by layer. Initialize with `[None; MAX_LAYERS]`.
    pub layer_params: [Option<LayerDiffusion>; 16],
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

/// A node in a forward movement query, including the start.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct ReachableNode {
    /// Index in the graph's CSR node table.
    pub node_index: u32,
    /// Stable target associated with this node.
    pub target: TargetKey,
    /// Minimum movement cost from the start.
    pub cost: u32,
}

/// Result of a bounded forward graph query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphReachableReport {
    /// Length of the output prefix in (cost, target) order.
    pub written: usize,
    /// At least one additional node was reachable within the budget.
    pub truncated: bool,
    /// Field revision observed by the query.
    pub revision: FieldRevision,
}

/// Required storage for [GraphReachableScratch].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphReachableScratchRequirements {
    /// Entries required in each of the three buffers.
    pub nodes: usize,
}

/// Reusable forward search workspace independent of graph diffusion.
#[derive(Debug)]
pub struct GraphReachableScratch<'s> {
    distances: MutBuf<'s, u64>,
    heap: MutBuf<'s, u32>,
    positions: MutBuf<'s, u32>,
}

impl<'s> GraphReachableScratch<'s> {
    /// Borrow arrays whose lengths are checked by [TacticalGraphField::reachable_from_into].
    pub fn from_buffers(
        distances: &'s mut [u64],
        heap: &'s mut [u32],
        positions: &'s mut [u32],
    ) -> Self {
        Self {
            distances: MutBuf::borrowed(distances),
            heap: MutBuf::borrowed(heap),
            positions: MutBuf::borrowed(positions),
        }
    }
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
    /// One weight per CSR edge, in row order.
    pub edge_weights: &'s mut [NormalizedScore],
    /// Front layer values (`requirements.values`).
    pub front_values: &'s mut [f32],
    /// Back layer values (`requirements.values`).
    pub back_values: &'s mut [f32],
    /// Open-node mask (`requirements.nodes`).
    pub open_nodes: &'s mut [u8],
}

impl Default for GraphConfig {
    fn default() -> Self {
        Self {
            layers: 1,
            update_policy: UpdatePolicy::EveryTick,
            diffusion: 0.0,
            decay: 0.0,
            layer_params: [None; MAX_LAYERS],
        }
    }
}

impl GraphConfig {
    /// Set an override. An out-of-range layer makes validation fail.
    #[must_use]
    pub fn with_layer_diffusion(mut self, layer: u8, diffusion: f32, decay: f32) -> Self {
        if let Some(entry) = self.layer_params.get_mut(usize::from(layer)) {
            *entry = Some(LayerDiffusion { diffusion, decay });
        } else {
            self.layers = 0;
        }
        self
    }

    /// Resolve the rates for a layer, falling back to the field defaults.
    pub fn layer_diffusion(&self, layer: u8) -> LayerDiffusion {
        self.layer_params
            .get(usize::from(layer))
            .copied()
            .flatten()
            .unwrap_or(LayerDiffusion {
                diffusion: self.diffusion,
                decay: self.decay,
            })
    }

    /// Hash canonical layer parameters and cadence independently of topology and weights.
    pub fn logical_config_hash(&self) -> Result<[u8; 32], SpatialError> {
        self.validate()?;
        let mut h = CanonicalHasher::new(b"spatial.graph.cfg.v1");
        h.update(&[self.layers]);
        match self.update_policy {
            UpdatePolicy::EveryTick => h.update(&[0]),
            UpdatePolicy::Periodic { period } => {
                h.update(&[1]);
                h.update(&period.to_le_bytes());
            }
            UpdatePolicy::DirtyEvent => h.update(&[2]),
        }
        h.update(&canon_nonneg_f32(self.diffusion).to_bits().to_le_bytes());
        h.update(&canon_nonneg_f32(self.decay).to_bits().to_le_bytes());
        crate::hash_layers(self.layer_params, &mut h);
        Ok(h.finalize())
    }

    /// Validate numerical parameters and cadence.
    pub fn validate(&self) -> Result<(), SpatialError> {
        if self.layers == 0 || usize::from(self.layers) > MAX_LAYERS {
            return Err(SpatialError::InvalidField);
        }
        crate::validate_layers(self.layers, &self.layer_params)?;
        if NormalizedScore::try_new(self.diffusion).is_err()
            || NormalizedScore::try_new(self.decay).is_err()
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
        self.layer_params = crate::canonical_layers(self.layer_params);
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
    pub(crate) edge_weights: MutBuf<'s, NormalizedScore>,
    pub(crate) layer_params: crate::LayerParams,
    pub(crate) valid: bool,
    pub(crate) topology_hash: [u8; 32],
    pub(crate) revision: FieldRevision,
    pub(crate) dirty: bool,
    pub(crate) slice_in_progress: bool,
    pub(crate) slice_cursor: usize,
    pub(crate) slice_edge_cursor: usize,
    pub(crate) slice_w_sum: f64,
    pub(crate) slice_val_sum: f64,
    pub(crate) slice_any_diff: bool,
    pub(crate) has_staged_commit: bool,
    pub(crate) staged_completed_tick: u64,
    pub(crate) canonical_digest: Option<[u8; 32]>,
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
        let req = config.requirements(node_count, buffers.edge_weights.len())?;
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
            layer_params: crate::canonical_layers(config.layer_params),
            edge_weights: MutBuf::borrowed(buffers.edge_weights),
            topology_hash: [0; 32],
            revision: FieldRevision(0),
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            slice_edge_cursor: 0,
            slice_w_sum: 0.0,
            slice_val_sum: 0.0,
            slice_any_diff: false,
            has_staged_commit: false,
            staged_completed_tick: u64::MAX,
            canonical_digest: None,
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
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        if self.valid {
            self.canonical_digest
        } else {
            None
        }
    }

    /// Invalidate the capture while preserving its reusable storage.
    pub fn mark_recycled(&mut self) {
        self.valid = false;
        self.canonical_digest = None;
        self.topology_hash = [0; 32];
        self.revision = FieldRevision(0);
        self.layer_params = [None; MAX_LAYERS];
        self.dirty = false;
        self.slice_in_progress = false;
        self.slice_cursor = 0;
        self.slice_edge_cursor = 0;
        self.slice_w_sum = 0.0;
        self.slice_val_sum = 0.0;
        self.slice_any_diff = false;
        self.has_staged_commit = false;
        self.staged_completed_tick = u64::MAX;
    }
}

#[cfg(feature = "alloc")]
impl GraphSnapshot<'static> {
    /// Allocate a fixed-capacity owned [GraphSnapshot] for the given node and edge counts.
    pub fn new_owned(
        config: GraphConfig,
        node_count: usize,
        edge_count: usize,
    ) -> Result<Self, SpatialError> {
        let req = config.requirements(node_count, edge_count)?;
        Ok(Self {
            valid: false,
            layer_params: crate::canonical_layers(config.layer_params),
            edge_weights: MutBuf::owned_filled(req.edges, NormalizedScore::ZERO),
            topology_hash: [0; 32],
            revision: FieldRevision(0),
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            slice_edge_cursor: 0,
            slice_w_sum: 0.0,
            slice_val_sum: 0.0,
            slice_any_diff: false,
            has_staged_commit: false,
            staged_completed_tick: u64::MAX,
            canonical_digest: None,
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
pub struct PreparedGraphRestore<'a, 'snap> {
    instance_id: u64,
    mutation_epoch: u64,
    slot: &'a GraphSnapshot<'snap>,
}

impl PreparedGraphRestore<'_, '_> {
    /// Digest of the validated snapshot, absent for a lazy capture.
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        self.slot.canonical_digest()
    }
}

impl PreparedGraphCommit {
    /// Whether publication will make a staged result visible.
    pub const fn will_publish(&self) -> bool {
        self.publish_staged
    }
}

/// Sparse CSR tactical influence graph for nav-nodes, rooms, lanes, and chokepoints.
#[derive(Debug)]
pub struct TacticalGraphField<'s> {
    mutation_epoch: u64,
    instance_id: u64,
    config: GraphConfig,
    topology_hash: [u8; 32],
    node_count: usize,
    source_id: FieldSourceId,
    revision: FieldRevision,
    dirty: bool,
    slice_in_progress: bool,
    slice_cursor: usize,
    slice_edge_cursor: usize,
    slice_w_sum: f64,
    slice_val_sum: f64,
    slice_any_diff: bool,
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
    /// Validate a CSR topology (rejecting duplicate [`TargetKey`]s) and allocate fixed-capacity
    /// storage.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::InvalidField`] if `config` or CSR topology invariants are invalid
    /// (including duplicate node keys, out-of-range offsets/columns, or non-finite weights).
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

        let topology_hash = compute_topology_hash(&config, nodes, row_offsets, col_indices);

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
            source_id: FieldSourceId::derive(b"spatial.source.graph.v1", &topology_hash),
            node_count: req.nodes,
            revision: FieldRevision(0),
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            slice_edge_cursor: 0,
            slice_w_sum: 0.0,
            slice_val_sum: 0.0,
            slice_any_diff: false,
            has_staged_commit: false,
            staged_completed_tick: u64::MAX,
            instance_id: crate::next_instance_id(),
            mutation_epoch: 1,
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
}

impl<'s> TacticalGraphField<'s> {
    #[cfg(feature = "alloc")]
    /// Allocate a matching reusable [GraphSnapshot].
    pub fn alloc_snapshot(&self) -> GraphSnapshot<'static> {
        GraphSnapshot::new_owned(self.config, self.node_count, self.edge_weights.len())
            .expect("validated graph dimensions")
    }

    fn changed(&mut self) {
        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
    }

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

        let topology_hash = compute_topology_hash(&config, nodes, row_offsets, col_indices);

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
            source_id: FieldSourceId::derive(b"spatial.source.graph.v1", &topology_hash),
            node_count: req.nodes,
            revision: FieldRevision(0),
            dirty: false,
            slice_in_progress: false,
            slice_cursor: 0,
            slice_edge_cursor: 0,
            slice_w_sum: 0.0,
            slice_val_sum: 0.0,
            slice_any_diff: false,
            has_staged_commit: false,
            staged_completed_tick: u64::MAX,
            instance_id: crate::next_instance_id(),
            mutation_epoch: 1,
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

    /// Logical EQS identity, derived from the graph topology hash by default.
    pub const fn source_id(&self) -> FieldSourceId {
        self.source_id
    }

    /// Identity and committed revision for EQS submission and revalidation.
    pub const fn source_stamp(&self) -> SourceStamp {
        SourceStamp {
            source_id: self.source_id,
            revision: self.revision,
        }
    }

    /// Bind a stable host ID before submitting queries. Use distinct IDs for independent
    /// fields with identical defaults and repeat this binding when loading a checkpoint.
    pub fn with_source_id(mut self, id: FieldSourceId) -> Self {
        self.changed();
        self.source_id = id;
        self
    }

    /// Number of nodes in the CSR graph.
    pub const fn node_count(&self) -> usize {
        self.node_count
    }

    /// Mark dirty for [UpdatePolicy::DirtyEvent].
    pub fn mark_dirty(&mut self) {
        self.changed();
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
        let next_revision = self.revision.checked_next()?;
        self.open_nodes[node_index] = u8::from(!blocked);
        if blocked {
            for layer in 0..usize::from(self.config.layers) {
                self.front_values[layer * self.node_count + node_index] = 0.0;
            }
        }
        self.on_front_mutated(next_revision);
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
        let next_revision = self.revision.checked_next()?;
        self.front_values[usize::from(layer) * self.node_count + node_index] =
            canon_nonneg_f32(value.get());
        self.on_front_mutated(next_revision);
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

    /// Resolve a stable target to its CSR row.
    pub fn target_to_node_index(&self, target: TargetKey) -> Option<usize> {
        let pos = self
            .node_order
            .binary_search_by_key(&target, |&i| self.nodes[i as usize])
            .ok()?;
        Some(self.node_order[pos] as usize)
    }

    /// Look up the stable target for a CSR row.
    pub fn node_key(&self, index: usize) -> Option<TargetKey> {
        self.nodes.get(index).copied()
    }

    /// Borrow parallel neighbor indices and weights, including closed edges.
    pub fn neighbors(&self, index: usize) -> Option<(&[u32], &[NormalizedScore])> {
        let start = *self.row_offsets.get(index)? as usize;
        let end = *self.row_offsets.get(index + 1)? as usize;
        Some((
            &self.col_indices[start..end],
            &self.edge_weights[start..end],
        ))
    }

    /// Set a row-relative edge weight. Zero closes the edge.
    pub fn set_edge_weight(
        &mut self,
        node_index: usize,
        edge_offset: usize,
        weight: NormalizedScore,
    ) -> Result<(), SpatialError> {
        let (_, weights) = self
            .neighbors(node_index)
            .ok_or(SpatialError::InvalidField)?;
        if edge_offset >= weights.len() {
            return Err(SpatialError::InvalidField);
        }
        let next = self.revision.checked_next()?;
        self.edge_weights[self.row_offsets[node_index] as usize + edge_offset] = weight;
        self.on_front_mutated(next);
        Ok(())
    }

    /// Update the first edge from one node to another in CSR order.
    pub fn set_directed_edge_weight(
        &mut self,
        from: usize,
        to: usize,
        weight: NormalizedScore,
    ) -> Result<(), SpatialError> {
        let offset = self
            .neighbors(from)
            .and_then(|(nodes, _)| nodes.iter().position(|&v| v as usize == to))
            .ok_or(SpatialError::InvalidField)?;
        self.set_edge_weight(from, offset, weight)
    }

    /// Sample a node by its stable [TargetKey] in `O(log N)` time.
    pub fn sample_target(&self, layer: u8, target: TargetKey) -> Option<FieldSample> {
        let idx = self.target_to_node_index(target)?;
        self.sample_node(layer, idx)
    }

    /// Advance zero-flux weighted CSR diffusion charging strict deterministic work units.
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
        self.changed();
        if !self.slice_in_progress {
            self.slice_in_progress = true;
            self.slice_cursor = 0;
            self.reset_edges();
            self.dirty = false;
        }

        let layers = usize::from(self.config.layers);
        let total_nodes = layers * self.node_count;
        let mut budget_left = max_edge_visits;
        let mut spent = 0u32;

        while self.slice_cursor < total_nodes && budget_left > 0 {
            let layer = self.slice_cursor / self.node_count;
            let LayerDiffusion {
                diffusion: diff,
                decay,
            } = self.config.layer_diffusion(layer as u8);
            let retain = 1.0 - decay;
            let u = self.slice_cursor % self.node_count;
            let start = self.row_offsets[u] as usize;
            let end = self.row_offsets[u + 1] as usize;
            let base = layer * self.node_count;

            let c = self.front_values[base + u];
            let deg = end - start;
            if self.open_nodes[u] == 0 || deg == 0 {
                // Blocked nodes already have zero front values and cannot have partial edges.
                self.back_values[base + u] = canon_nonneg_f32(c * retain);
                self.slice_cursor += 1;
                budget_left -= 1;
                spent += 1;
                continue;
            }

            let edge_rem = deg - self.slice_edge_cursor;
            let take = edge_rem.min(budget_left as usize);
            for k in 0..take {
                let e = start + self.slice_edge_cursor + k;
                let nb = self.col_indices[e] as usize;
                let w = f64::from(self.edge_weights[e].get());
                // Reflect closed neighbors at the center. Widen before multiplying so even
                // a full CSR row of maximum finite influences fits without saturation.
                let eff_nb = if self.open_nodes[nb] != 0 {
                    let nb_val = self.front_values[base + nb];
                    self.slice_any_diff |= w > 0.0 && nb_val.to_bits() != c.to_bits();
                    nb_val
                } else {
                    c
                };
                self.slice_w_sum += w;
                self.slice_val_sum += f64::from(eff_nb) * w;
            }
            self.slice_edge_cursor += take;
            budget_left -= take as u32;
            spent += take as u32;

            if self.slice_edge_cursor >= deg {
                let blended = if !self.slice_any_diff || self.slice_w_sum == 0.0 || diff == 0.0 {
                    c
                } else {
                    let avg = self.slice_val_sum / self.slice_w_sum;
                    let diff = f64::from(diff);
                    let blended = f64::from(c) * (1.0 - diff) + avg * diff;
                    // Nonnegative inputs and coefficients give a nonnegative result.
                    if blended >= f64::from(f32::MAX) {
                        f32::MAX
                    } else {
                        blended as f32
                    }
                };
                self.back_values[base + u] = canon_nonneg_f32(blended * retain);
                self.slice_cursor += 1;
                self.reset_edges();
            }
        }

        if self.slice_cursor >= total_nodes {
            self.slice_in_progress = false;
            self.slice_cursor = 0;
            self.reset_edges();
            self.has_staged_commit = true;
            self.staged_completed_tick = tick.0;
            self.commit_epoch = self.commit_epoch.wrapping_add(1);
        }

        Ok(spent)
    }

    /// Validate phase of joint commit (ADR-0007). Publishes staged updates once `tick > completed_tick`.
    ///
    /// # Errors
    ///
    /// Returns [`SpatialError::RevisionOverflow`] if advancing [`FieldRevision`] would overflow `u64`.
    pub fn prepare_commit(&self, tick: Tick) -> Result<PreparedGraphCommit, SpatialError> {
        let publish_staged = self.has_staged_commit && tick.0 > self.staged_completed_tick;
        let next_revision = if publish_staged {
            self.revision.checked_next()?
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
            self.changed();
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

    /// Array sizes for a forward graph query.
    pub const fn reachable_scratch_requirements(&self) -> GraphReachableScratchRequirements {
        GraphReachableScratchRequirements {
            nodes: self.node_count,
        }
    }

    /// Allocate reusable storage for forward queries on this graph.
    #[cfg(feature = "alloc")]
    pub fn alloc_reachable_scratch(&self) -> GraphReachableScratch<'static> {
        GraphReachableScratch {
            distances: MutBuf::owned_filled(self.node_count, u64::MAX),
            heap: MutBuf::owned_filled(self.node_count, 0),
            positions: MutBuf::owned_filled(self.node_count, NONE),
        }
    }

    /// Write the lowest (cost, target) prefix within the inclusive movement budget.
    /// The open start node costs zero. For each open, nonzero-coupling edge,
    /// `edge_cost(from, row_offset, to, coupling)` supplies a positive movement
    /// cost or `None` to skip it. Offsets are zero-based within the original CSR row.
    ///
    /// Returns [SpatialError::InvalidField] for an invalid or blocked start and
    /// [SpatialError::CapacityExceeded] if any scratch array is too short.
    pub fn reachable_from_into(
        &self,
        start_node: usize,
        max_cost: u32,
        mut edge_cost: impl FnMut(u32, u32, u32, NormalizedScore) -> Option<NonZeroU32>,
        scratch: &mut GraphReachableScratch<'_>,
        out: &mut [ReachableNode],
    ) -> Result<GraphReachableReport, SpatialError> {
        if !self.is_node_open(start_node) {
            return Err(SpatialError::InvalidField);
        }
        let GraphReachableScratch {
            distances,
            heap,
            positions,
        } = scratch;
        let n = self.node_count;
        if distances.len() < n || heap.len() < n || positions.len() < n {
            return Err(SpatialError::CapacityExceeded);
        }
        distances[..n].fill(u64::MAX);
        positions[..n].fill(NONE);
        distances[start_node] = 0;
        heap[0] = start_node as u32;
        positions[start_node] = 0;
        let mut len = 1;
        let mut written = 0;
        while len != 0 && written < out.len() {
            let from = Frontier {
                heap,
                positions,
                len: &mut len,
                key: |i| (distances[i as usize], self.nodes[i as usize]),
            }
            .pop();
            let u = from as usize;
            let cost = distances[u];
            out[written] = ReachableNode {
                node_index: from,
                target: self.nodes[u],
                cost: cost as u32,
            };
            written += 1;
            // Positive costs settle all predecessors before any tied destination.
            // Relax the final output row too, so truncation is exact.
            let first = self.row_offsets[u];
            for edge in first..self.row_offsets[u + 1] {
                let to = self.col_indices[edge as usize];
                let coupling = self.edge_weights[edge as usize];
                if !self.is_node_open(to as usize) || coupling == NormalizedScore::ZERO {
                    continue;
                }
                let Some(price) = edge_cost(from, edge - first, to, coupling) else {
                    continue;
                };
                let next = cost + u64::from(price.get());
                if next <= u64::from(max_cost) && next < distances[to as usize] {
                    distances[to as usize] = next;
                    Frontier {
                        heap,
                        positions,
                        len: &mut len,
                        key: |i| (distances[i as usize], self.nodes[i as usize]),
                    }
                    .upsert(to);
                }
            }
        }
        Ok(GraphReachableReport {
            written,
            truncated: len != 0,
            revision: self.revision,
        })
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
        self.publish_restore(prepared);
        Ok(())
    }

    /// Capture authoritative state into a matching-dimension `slot`.
    pub fn capture(&self, slot: &mut GraphSnapshot<'_>) -> Result<(), SpatialError> {
        if slot.front_values.len() != self.front_values.len()
            || slot.back_values.len() != self.back_values.len()
            || slot.open_nodes.len() != self.node_count
            || slot.edge_weights.len() != self.edge_weights.len()
        {
            return Err(SpatialError::CapacityExceeded);
        }
        slot.front_values.copy_from_slice(&self.front_values);
        slot.back_values.copy_from_slice(&self.back_values);
        slot.open_nodes.copy_from_slice(&self.open_nodes);
        slot.topology_hash = self.topology_hash;
        slot.layer_params = self.config.layer_params;
        slot.edge_weights.copy_from_slice(&self.edge_weights);
        slot.revision = self.revision;
        slot.dirty = self.dirty;
        slot.slice_in_progress = self.slice_in_progress;
        slot.slice_cursor = self.slice_cursor;
        slot.slice_edge_cursor = self.slice_edge_cursor;
        slot.slice_w_sum = self.slice_w_sum;
        slot.slice_val_sum = self.slice_val_sum;
        slot.slice_any_diff = self.slice_any_diff;
        slot.has_staged_commit = self.has_staged_commit;
        slot.staged_completed_tick = self.staged_completed_tick;
        slot.canonical_digest = Some(self.canonical_digest());
        slot.valid = true;
        Ok(())
    }

    /// Validate phase of joint atomic restore.
    pub fn prepare_restore<'a, 'snap>(
        &self,
        slot: &'a GraphSnapshot<'snap>,
    ) -> Result<PreparedGraphRestore<'a, 'snap>, SpatialError> {
        let total_nodes = usize::from(self.config.layers) * self.node_count;
        if !slot.valid
            || slot.topology_hash != self.topology_hash
            || slot.layer_params != self.config.layer_params
            || slot.front_values.len() != self.front_values.len()
            || slot.back_values.len() != self.back_values.len()
            || slot.open_nodes.len() != self.node_count
            || slot.edge_weights.len() != self.edge_weights.len()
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
        validate_edge_state(
            slot.slice_edge_cursor,
            slot.slice_w_sum,
            slot.slice_val_sum,
            slot.slice_any_diff,
        )?;
        if slot.slice_in_progress {
            if slot.slice_cursor >= total_nodes {
                return Err(SpatialError::InvalidField);
            }
            let layer = slot.slice_cursor / self.node_count;
            let u = slot.slice_cursor % self.node_count;
            let start = self.row_offsets[u] as usize;
            let deg = (self.row_offsets[u + 1] - self.row_offsets[u]) as usize;
            if slot.slice_edge_cursor != 0 {
                if slot.open_nodes[u] == 0 || slot.slice_edge_cursor >= deg {
                    return Err(SpatialError::InvalidField);
                }
                // Recompute the exact partial CSR-edge accumulators over `0..slice_edge_cursor`
                // so a tampered mid-row checkpoint with matching digest cannot poison diffusion.
                let base = layer * self.node_count;
                let c = slot.front_values[base + u];
                let mut exp_w = 0.0_f64;
                let mut exp_val = 0.0_f64;
                let mut exp_diff = false;
                for k in 0..slot.slice_edge_cursor {
                    let e = start + k;
                    let nb = self.col_indices[e] as usize;
                    let w = f64::from(slot.edge_weights[e].get());
                    let eff_nb = if slot.open_nodes[nb] != 0 {
                        let nb_val = slot.front_values[base + nb];
                        exp_diff |= w > 0.0 && nb_val.to_bits() != c.to_bits();
                        nb_val
                    } else {
                        c
                    };
                    exp_w += w;
                    exp_val += f64::from(eff_nb) * w;
                }
                if slot.slice_w_sum.to_bits() != exp_w.to_bits()
                    || slot.slice_val_sum.to_bits() != exp_val.to_bits()
                    || slot.slice_any_diff != exp_diff
                {
                    return Err(SpatialError::InvalidField);
                }
            }
        } else if slot.slice_cursor != 0 || slot.slice_edge_cursor != 0 {
            return Err(SpatialError::InvalidField);
        }

        // Validate every cell float bit pattern + zero-on-blocked invariant AND recompute
        // canonical BLAKE3 digest with zero allocation!
        let mut h = CanonicalHasher::new(b"spatial.graph.v1");
        h.update(&slot.topology_hash);
        for w in slot.edge_weights.iter() {
            h.update(&w.to_bits().to_le_bytes());
        }
        h.update(&slot.revision.0.to_le_bytes());
        h.update(&[
            u8::from(slot.dirty),
            u8::from(slot.slice_in_progress),
            u8::from(slot.has_staged_commit),
        ]);
        if slot.slice_in_progress {
            h.update(&(slot.slice_cursor as u64).to_le_bytes());
            hash_edge_state(
                &mut h,
                slot.slice_edge_cursor,
                slot.slice_w_sum,
                slot.slice_val_sum,
                slot.slice_any_diff,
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
        if Some(h.finalize()) != slot.canonical_digest {
            return Err(SpatialError::InvalidField);
        }

        Ok(PreparedGraphRestore {
            instance_id: self.instance_id,
            mutation_epoch: self.mutation_epoch,
            slot,
        })
    }

    /// Publish the validated snapshot. Panics after an intervening mutation or if prepared for another instance.
    pub fn publish_restore(&mut self, prepared: PreparedGraphRestore<'_, '_>) {
        assert_eq!(
            prepared.instance_id, self.instance_id,
            "foreign graph token"
        );
        assert_eq!(
            prepared.mutation_epoch, self.mutation_epoch,
            "stale PreparedGraphRestore"
        );
        self.changed();
        let slot = prepared.slot;
        let front_len = self.front_values.len();
        let back_len = self.back_values.len();
        self.front_values
            .copy_from_slice(&slot.front_values[..front_len]);
        self.back_values
            .copy_from_slice(&slot.back_values[..back_len]);
        self.open_nodes
            .copy_from_slice(&slot.open_nodes[..self.node_count]);
        self.edge_weights.copy_from_slice(&slot.edge_weights);
        self.revision = slot.revision;
        self.dirty = slot.dirty;
        self.slice_in_progress = slot.slice_in_progress;
        self.slice_cursor = slot.slice_cursor;
        self.slice_edge_cursor = slot.slice_edge_cursor;
        self.slice_w_sum = slot.slice_w_sum;
        self.slice_val_sum = slot.slice_val_sum;
        self.slice_any_diff = slot.slice_any_diff;
        self.has_staged_commit = slot.has_staged_commit;
        self.staged_completed_tick = slot.staged_completed_tick;
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
    }

    /// Canonical BLAKE3 digest of all authoritative CSR graph state.
    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"spatial.graph.v1");
        h.update(&self.topology_hash);
        for w in self.edge_weights.iter() {
            h.update(&w.to_bits().to_le_bytes());
        }
        h.update(&self.revision.0.to_le_bytes());
        h.update(&[
            u8::from(self.dirty),
            u8::from(self.slice_in_progress),
            u8::from(self.has_staged_commit),
        ]);
        if self.slice_in_progress {
            h.update(&(self.slice_cursor as u64).to_le_bytes());
            hash_edge_state(
                &mut h,
                self.slice_edge_cursor,
                self.slice_w_sum,
                self.slice_val_sum,
                self.slice_any_diff,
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

    fn reset_edges(&mut self) {
        self.slice_edge_cursor = 0;
        self.slice_w_sum = 0.0;
        self.slice_val_sum = 0.0;
        self.slice_any_diff = false;
    }

    #[inline]
    fn on_front_mutated(&mut self, next_revision: FieldRevision) {
        self.changed();
        self.slice_in_progress = false;
        self.slice_cursor = 0;
        self.reset_edges();
        self.has_staged_commit = false;
        self.staged_completed_tick = u64::MAX;
        self.dirty = true;
        self.revision = next_revision;
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
    }
}

impl CandidateSource for TacticalGraphField<'_> {
    fn as_graph(&self) -> Option<&TacticalGraphField<'_>> {
        Some(self)
    }
    fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
        (self.source_stamp(), &self.nodes)
    }
}

fn compute_topology_hash(
    cfg: &GraphConfig,
    nodes: &[TargetKey],
    row_offsets: &[u32],
    col_indices: &[u32],
) -> [u8; 32] {
    let mut h = CanonicalHasher::new(b"spatial.graph.topo.v1");
    h.update(&cfg.logical_config_hash().expect("validated configuration"));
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
    h.finalize()
}
