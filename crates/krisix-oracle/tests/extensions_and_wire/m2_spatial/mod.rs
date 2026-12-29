//! M2 Spatial Fields & EQS qualification suite + adversarial audit regression locks (ADR-0007..0009).
#![forbid(unsafe_code)]

use krisix::{
    brain::{ActionDeliveryPolicy, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::{ResourceMask, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use krisix_oracle::{
    adapter::SplitMix64,
    m2_ref::{RefCell, RefGraph, RefGrid, RefGridConfig, RefPortal, ref_eqs_top_k},
};
use krisix_spatial::{
    CandidateSource, EqsStatus, FieldLayoutSkew, FieldRevision, FieldSourceId, SourceStamp,
    SpatialError, UpdatePolicy,
    eqs::{
        EqsBuffers, EqsPool, EqsQuerySlot, EqsRequest, EqsRequirements, EqsRestartPolicy,
        EqsResult, EqsSnapshot, EqsSnapshotBuffers,
    },
    graph::{GraphBuffers, GraphConfig, GraphSnapshot, GraphSnapshotBuffers, TacticalGraphField},
    grid::{
        ChunkedGridField, FloorPortal, GridBuffers, GridConfig, GridSnapshot, GridSnapshotBuffers,
    },
    reservation::propose_reservation_from_eqs,
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

fn cell(cx: i32, cy: i32, floor: u16, lx: u16, ly: u16) -> CellKey {
    CellKey {
        chunk_x: cx,
        chunk_y: cy,
        floor,
        local_x: lx,
        local_y: ly,
    }
}

fn rcell(c: CellKey) -> RefCell {
    RefCell {
        chunk_x: c.chunk_x,
        chunk_y: c.chunk_y,
        floor: c.floor,
        local_x: c.local_x,
        local_y: c.local_y,
    }
}

fn rcfg(c: GridConfig) -> RefGridConfig {
    RefGridConfig {
        chunk_size: usize::from(c.chunk_size),
        chunks_x: usize::from(c.chunks_x),
        chunks_y: usize::from(c.chunks_y),
        floors: usize::from(c.floors),
        layers: usize::from(c.layers),
        origin_chunk_x: c.origin_chunk_x,
        origin_chunk_y: c.origin_chunk_y,
        layer_params: c.layer_params[..usize::from(c.layers)]
            .iter()
            .map(|p| p.map_or((c.diffusion, c.decay), |l| (l.diffusion, l.decay)))
            .collect(),
    }
}

fn rportal(p: FloorPortal) -> RefPortal {
    RefPortal {
        from: rcell(p.from),
        to: rcell(p.to),
        weight: p.weight.get(),
    }
}

fn step_and_commit_grid(
    field: &mut ChunkedGridField<'_>,
    tick: Tick,
    slice_budget: u32,
    mode: SimdMode,
) -> Tick {
    let mut cur = tick;
    loop {
        let _ = field.step_slice(cur, slice_budget, mode).unwrap();
        let prep = field.prepare_commit(cur).unwrap();
        let rev_before = field.revision();
        field.publish_commit(prep);
        if field.revision() != rev_before {
            return cur;
        }
        cur = Tick(cur.0 + 1);
        let prep2 = field.prepare_commit(cur).unwrap();
        field.publish_commit(prep2);
        if field.revision() != rev_before {
            return cur;
        }
    }
}

const TEST_SOURCE: FieldSourceId = FieldSourceId(0x511C_E001);

const fn test_stamp(rev: u64) -> SourceStamp {
    SourceStamp {
        source_id: TEST_SOURCE,
        revision: FieldRevision(rev),
    }
}

struct SliceSource<'a> {
    stamp: SourceStamp,
    items: &'a [TargetKey],
}

impl CandidateSource for SliceSource<'_> {
    fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
        (self.stamp, self.items)
    }
}

struct EmptyWorld;
impl WorldView for EmptyWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        _target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        Ok(NormalizedScore::ZERO)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&[] as &[Candidate])
    }
}

mod m2_cow_and_rollback;
mod m2_eqs;
mod m2_graph_and_buffers;
mod m2_grid;
