//! Frozen host inputs and observational tracing.

use crate::{
    error::KrisixError,
    identity::{ActionId, AgentId, InputKey, ProbeKind, TargetKey},
    score::NormalizedScore,
    snapshot::StageId,
    tick::Tick,
};

/// A potential target whose axes are read through [WorldView::read_input].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// Stable target identity.
    pub target: TargetKey,
}

/// Bounded, host-owned candidates in stable order.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct CandidateBatch<'a>(pub &'a [Candidate]);

/// Read-only probe in the frozen world.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct SpatialProbe {
    /// Observation to request for this agent and target.
    pub kind: ProbeKind,
    /// Observer.
    pub agent: AgentId,
    /// Subject of the observation.
    pub target: TargetKey,
}

/// Probe availability is distinct from a measured zero.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ProbeResult {
    /// No observation is available.
    Unavailable,
    /// Frozen observation.
    Sample(NormalizedScore),
}

/// Stable for the duration of a tick, including all worker batches.
pub trait WorldView {
    /// Read one frozen axis or report a missing value. Use [TargetKey::None]
    /// for agent-only inputs and the candidate's concrete target for paired inputs.
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError>;

    /// Borrow a stable candidate set.
    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch::default()
    }

    /// Read an optional spatial observation.
    fn spatial_probe(&self, _probe: SpatialProbe) -> ProbeResult {
        ProbeResult::Unavailable
    }
}

/// Diagnostic event outside authoritative state.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct TraceEvent {
    /// Simulation step.
    pub tick: Tick,
    /// Subject of this event.
    pub agent: AgentId,
    /// Stable pipeline stage.
    pub stage_id: StageId,
}

/// Observations cannot affect arbitration.
pub trait TraceSink {
    /// Whether to construct trace events.
    fn is_enabled(&self) -> bool;

    /// Observe one event.
    fn record(&mut self, event: TraceEvent);
}

/// Tracing disabled.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopTrace;

impl TraceSink for NoopTrace {
    fn is_enabled(&self) -> bool {
        false
    }
    fn record(&mut self, _event: TraceEvent) {}
}
