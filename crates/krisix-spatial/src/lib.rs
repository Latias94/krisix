//! Bounded deterministic spatial fields, tactical graphs, and sliced EQS queries for Krisix.
//!
//! `krisix-spatial` is a depth-1 runtime extension above [`krisix`]. It stays strictly independent
//! of `krisix-htn`: the host projects committed spatial readings into world inputs or planner facts
//! and submits reservation proposals back to `krisix::pipeline::Kernel`.
//!
//! # Components
//!
//! - [`grid::ChunkedGridField`]: Masked 2.5D chunked influence grid with cross-floor portals,
//!   chunk-direct SIMD Neumann diffusion (bit-exact across all five `verim` backends),
//!   [`grid::ChunkedGridField::sample_gradient`] / [`grid::ChunkedGridField::sample_batch`] /
//!   atomic [`grid::ChunkedGridField::splat_stamps_batch`], F+1 slice publication, and refcounted
//!   Tile-CoW [`grid::GridSnapshot`] (`capture()` for microsecond local rollback;
//!   `capture_with_digest()` for audited BLAKE3 snapshots).
//! - [`flow::FlowField`]: Deterministic 2.5D sliced reverse-Dijkstra navigation field with exact
//!   integer weights, corner-cut prevention, positive cross-floor portals, F+1 publication, and
//!   lazy-digest Tile-CoW [`flow::FlowFieldSnapshot`] rollback.
//! - [`graph::TacticalGraphField`]: Sparse CSR tactical graph field with wall/closed-node masking,
//!   bounded slicing, F+1 visibility, and [`graph::GraphSnapshot`] capture/restore.
//! - [`eqs::EqsPool`]: Bounded sliced environment query pool with revision/deadline tracking,
//!   deterministic Top-K revalidation, and [`eqs::EqsSnapshot`] capture/restore.
//! - [`reservation`]: Helpers that turn spatial slots or EQS results into core [`krisix::quota::ActionProposal`]s.
//! - [`wire_section`]: Frozen Wire v1 `SPATIAL_GRID`, `SPATIAL_GRAPH`, `SPATIAL_EQS`, and
//!   `SPATIAL_FLOW_FIELD` codecs, including single-runtime [`wire_section::restore_grid_wire`],
//!   [`wire_section::restore_grid_delta`], and [`wire_section::restore_flow_wire`].
//!
//! # Feature Flags
//!
//! | Feature | Default | Effect |
//! | --- | --- | --- |
//! | `alloc` | off | Enables `new_owned` `Send + Sync + 'static` field/pool/snapshot constructors and one-line [`wire_section`] `encode_*_owned` helpers. |
//! | `std` | off | Implies `alloc` (runtime remains `#![no_std]`). |
//!
//! # Quick Example (2.5D Diffusion, F+1 Commit & Tile-CoW Snapshot)
//!
//! ```rust
//! # #[cfg(feature = "alloc")]
//! # fn main() -> Result<(), krisix_spatial::SpatialError> {
//! use krisix::identity::CellKey;
//! use krisix::score::UtilityValue;
//! use krisix::tick::Tick;
//! use krisix_spatial::prelude::*;
//! use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};
//!
//! let _fp = DeterministicFpGuard::enter();
//!
//! let mut cfg = GridConfig {
//!     chunks_x: 2,
//!     chunks_y: 2,
//!     chunk_size: 8,
//!     floors: 1,
//!     layers: 1,
//!     origin_chunk_x: 0,
//!     origin_chunk_y: 0,
//!     update_policy: UpdatePolicy::DirtyEvent,
//!     diffusion: 0.25,
//!     decay: 0.05,
//!     layer_params: [None; MAX_LAYERS],
//!     layout_skew: FieldLayoutSkew(0),
//!     tile_pool_pages: 1,
//!     max_portals: 4,
//! };
//! // Reserve minimum required pages plus headroom for snapshot Tile-CoW.
//! cfg.tile_pool_pages = cfg.min_tile_pool_pages()? + 8;
//! let mut grid = ChunkedGridField::new_owned(cfg)?;
//! let center = CellKey {
//!     chunk_x: 0,
//!     chunk_y: 0,
//!     floor: 0,
//!     local_x: 4,
//!     local_y: 4,
//! };
//! grid.set_cell(0, center, UtilityValue::ONE)?;
//! grid.mark_dirty();
//! let region = GridRegion::Disk { center, radius: 2 };
//! let best = grid.arg_max_in_region(region, true, |cell| Some(grid.sample(0, cell)?.value.get()))?;
//! assert_eq!(best, Some((center, 1.0)));
//!
//! // Heavy diffusion work sliced on frame 0 becomes visible on frame 1 commit (F+1).
//! let work = grid.step_slice(Tick(0), 256, SimdMode::Auto)?;
//! assert!(work > 0);
//! let rev_f1 = grid.commit(Tick(1))?;
//! assert!(rev_f1.0 >= 1);
//!
//! // Refcounted Tile-CoW snapshot shares cold tiles and restores bit-exactly.
//! let mut snap = grid.alloc_snapshot();
//! grid.capture_with_digest(&mut snap)?;
//! let digest_f1 = grid.canonical_digest();
//!
//! grid.mark_dirty();
//! grid.step_slice(Tick(1), 256, SimdMode::Auto)?;
//! grid.commit(Tick(2))?;
//! assert_ne!(grid.canonical_digest(), digest_f1);
//!
//! let restore = grid.prepare_restore(&snap)?;
//! assert_eq!(restore.canonical_digest(), Some(digest_f1));
//! grid.publish_restore(restore);
//! assert_eq!(grid.canonical_digest(), digest_f1);
//! grid.recycle(&mut snap)?;
//! Ok(())
//! # }
//! # #[cfg(not(feature = "alloc"))]
//! # fn main() {}
//! ```
#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(all(doctest, feature = "alloc"), doc = include_str!("../README.md"))]

#[cfg(feature = "alloc")]
extern crate alloc;

mod buf;

use krisix::{
    error::KrisixError,
    identity::{CellKey, TargetKey},
    score::{NormalizedScore, UtilityValue},
    snapshot::CanonicalHasher,
    wire::WireError,
};

/// Maximum number of independently simulated influence layers.
pub const MAX_LAYERS: usize = 16;

// Keep `GridConfig`/`GraphConfig` array fields using literal `16` in sync with `MAX_LAYERS`
// (named const lengths in public struct fields trigger a rustc 1.88 MIR borrowck ICE on
// downstream disjoint closure captures with `..cfg`).
const _: () = assert!(MAX_LAYERS == 16);

/// Per-layer override for the field's global rates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerDiffusion {
    /// Coupling in the inclusive unit interval.
    pub diffusion: f32,
    /// Fraction lost per step in the inclusive unit interval.
    pub decay: f32,
}

type LayerParams = [Option<LayerDiffusion>; 16];

fn validate_layers(layers: u8, params: &LayerParams) -> Result<(), SpatialError> {
    for (i, entry) in params.iter().enumerate() {
        if let Some(p) = entry
            && (i >= usize::from(layers)
                || NormalizedScore::try_new(p.diffusion).is_err()
                || NormalizedScore::try_new(p.decay).is_err())
        {
            return Err(SpatialError::InvalidField);
        }
    }
    Ok(())
}

fn canonical_layers(mut params: LayerParams) -> LayerParams {
    for p in params.iter_mut().flatten() {
        p.diffusion = grid::canon_nonneg_f32(p.diffusion);
        p.decay = grid::canon_nonneg_f32(p.decay);
    }
    params
}

fn hash_layers(params: LayerParams, h: &mut CanonicalHasher) {
    for entry in canonical_layers(params) {
        h.update(&[u8::from(entry.is_some())]);
        if let Some(p) = entry {
            h.update(&p.diffusion.to_le_bytes());
            h.update(&p.decay.to_le_bytes());
        }
    }
}

/// Progress toward a staged update. No publication is performed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceFinishReport {
    /// Work charged by this call.
    pub work_used: u32,
    /// The update is staged or no work was due.
    pub completed: bool,
}

/// Logical version of the committed field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldRevision(pub u64);

impl FieldRevision {
    fn checked_next(self) -> Result<Self, SpatialError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(SpatialError::RevisionOverflow)
    }
}

/// Stable logical identity shared by a field and its EQS queries across replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldSourceId(pub u64);

impl FieldSourceId {
    fn derive(domain: &[u8], hash: &[u8; 32]) -> Self {
        let mut h = CanonicalHasher::new(domain);
        h.update(hash);
        let mut bytes = [0; 8];
        bytes.copy_from_slice(&h.finalize()[..8]);
        Self(u64::from_le_bytes(bytes))
    }
}

/// Identifies the candidate enumeration used to score a query.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SourceStamp {
    /// Logical field identity.
    pub source_id: FieldSourceId,
    /// Committed revision of this field.
    pub revision: FieldRevision,
}

/// A sample at a logical grid or graph location.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldSample {
    /// Source revision.
    pub revision: FieldRevision,
    /// Nonnegative influence.
    pub value: UtilityValue,
}

/// Stable enumeration shared by grid and graph queries.
pub trait CandidateSource {
    /// Borrow targets from a single field revision in canonical order.
    fn candidates(&self) -> (SourceStamp, &[TargetKey]);
    /// Optional grid geometry for local radius queries.
    fn as_grid(&self) -> Option<&grid::ChunkedGridField<'_>> {
        None
    }
    /// Optional CSR topology for hop-limited queries.
    fn as_graph(&self) -> Option<&graph::TacticalGraphField<'_>> {
        None
    }
}

/// When the field requests an update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UpdatePolicy {
    /// Advance each simulation step.
    EveryTick,
    /// Advance at a fixed cadence.
    Periodic {
        /// Positive interval in ticks, checked when binding.
        period: u32,
    },
    /// Advance on an explicit dirty event.
    DirtyEvent,
}

/// Physical buffer displacement in bytes, excluded from wire and digests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FieldLayoutSkew(pub u32);

/// Replayable query handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EqsQueryId(pub u64);

/// Lifecycle of a sliced environment query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EqsStatus {
    /// Awaiting more work.
    InProgress = 0,
    /// Results available for revalidation.
    Ready = 1,
    /// Revision or deadline expired.
    Stale = 2,
    /// Query could not produce a result.
    Failed = 3,
}

/// Fallible spatial operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialError {
    /// Error reported by the core runtime.
    Core(KrisixError),
    /// Query pool or field storage is full.
    CapacityExceeded,
    /// Geometry or cadence failed validation.
    InvalidField,
    /// Advancing this field would reuse an exhausted revision.
    RevisionOverflow,
    /// Section failed validation.
    Wire(WireError),
}

impl From<KrisixError> for SpatialError {
    fn from(e: KrisixError) -> Self {
        Self::Core(e)
    }
}

impl From<WireError> for SpatialError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

impl core::fmt::Display for SpatialError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Core(e) => write!(f, "krisix-spatial core error: {e}"),
            Self::CapacityExceeded => f.write_str("krisix-spatial preallocated capacity exceeded"),
            Self::InvalidField => f.write_str("krisix-spatial invalid field or geometry"),
            Self::RevisionOverflow => f.write_str("krisix-spatial field revision overflow"),
            Self::Wire(e) => write!(f, "krisix-spatial wire error: {e}"),
        }
    }
}

impl core::error::Error for SpatialError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Wire(e) => Some(e),
            Self::Core(e) => Some(e),
            _ => None,
        }
    }
}

pub mod eqs;
pub mod flow;
pub(crate) mod frontier;
pub mod graph;
pub mod grid;
pub mod reservation;
pub mod wire_section;

/// Commonly imported types for integrating `krisix-spatial`.
pub mod prelude {
    pub use crate::{
        CandidateSource, EqsQueryId, EqsStatus, FieldLayoutSkew, FieldRevision, FieldSample,
        FieldSourceId, LayerDiffusion, MAX_LAYERS, SliceFinishReport, SourceStamp, SpatialError,
        UpdatePolicy,
        eqs::{
            EqsBuffers, EqsCandidateVerdict, EqsGenerator, EqsImmediateReport, EqsPool,
            EqsQuerySlot, EqsRequest, EqsRequirements, EqsRestartPolicy, EqsResult,
            EqsScoreContext, EqsSnapshot, EqsSnapshotBuffers, PreparedEqsRestore,
            evaluate_slice_top_k_into, evaluate_top_k_into,
        },
        flow::{
            FLOW_PORTAL_NONE, FLOW_UNREACHABLE, FlowCell, FlowConfig, FlowDir, FlowField,
            FlowFieldBuffers, FlowFieldRequirements, FlowFieldSnapshot, FlowFieldSnapshotBuffers,
            FlowGoal, FlowLink, FlowNext, FlowPortal, FlowSample, FlowStatus, FlowStepReport,
            PreparedFlowCommit, PreparedFlowRestore, ReachableCell, ReachableReport,
            ReachableRequirements, ReachableScratch,
        },
        graph::{
            GraphBuffers, GraphConfig, GraphReachableReport, GraphReachableScratch,
            GraphReachableScratchRequirements, GraphRequirements, GraphSnapshot,
            GraphSnapshotBuffers, PreparedGraphCommit, PreparedGraphRestore, ReachableNode,
            TacticalGraphField,
        },
        grid::{
            ChunkedGridField, FloorPortal, GridBuffers, GridConfig, GridRegion, GridRequirements,
            GridSnapshot, GridSnapshotBuffers, PreparedGridCommit, PreparedGridRestore, StampBlend,
            StampFalloff, StampShape, StampSpec,
        },
        reservation::{
            build_slot_reservation_proposal, propose_reservation_from_eqs,
            reservation_proposals_into,
        },
    };
}

// Local transaction identity never enters logical state or wire data.
fn next_instance_id() -> u64 {
    use core::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn hash_cell_key(c: CellKey, h: &mut CanonicalHasher) {
    h.update(&c.chunk_x.to_le_bytes());
    h.update(&c.chunk_y.to_le_bytes());
    h.update(&c.floor.to_le_bytes());
    h.update(&c.local_x.to_le_bytes());
    h.update(&c.local_y.to_le_bytes());
}

fn hash_target_key(tk: TargetKey, h: &mut CanonicalHasher) {
    h.update_target_key(tk);
}

#[cfg(test)]
mod no_std_tests;

#[cfg(all(test, feature = "alloc"))]
mod tests;
