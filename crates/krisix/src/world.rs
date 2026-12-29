//! Frozen host inputs and observational tracing.

use crate::{
    error::KrisixError,
    identity::{
        ActionId, AgentId, ChannelId, ExecutionId, InputKey, PoolId, ProbeKind, ScopeId, TargetKey,
    },
    intent::{ExitReason, ResourceMask},
    score::{NormalizedScore, UtilityValue},
    snapshot::StageId,
    tick::Tick,
};

/// A potential target whose axes are read through [WorldView::read_input].
#[repr(transparent)]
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

/// Progress in a stable candidate stream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CandidatePage {
    /// Number of valid entries at the start of the output buffer.
    pub written: usize,
    /// Strictly increasing continuation cursor, or end of stream.
    pub next: Option<u32>,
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

    /// Read one target-paired input axis for a contiguous chunk of candidates into `out`.
    ///
    /// Implementations must populate `out[..targets.len()]` with finite values in `[0.0, 1.0]`
    /// matching [Self::read_input] bit-for-bit on every element, independent of `targets.len()`
    /// (which varies between 4-lane and 8-lane SIMD backends). Avoid hardware FMA or non-IEEE
    /// approximations. The runtime validates finiteness and `[0.0, 1.0]` bounds (rejecting
    /// negative subnormals and NaNs with [KrisixError::InvalidInput]) and flushes `-0.0` and
    /// positive binary32 subnormals to `+0.0` in SIMD after the call.
    ///
    /// The default implementation delegates element-by-element to [Self::read_input]. Override
    /// this method in high-throughput hosts to amortize per-agent lookups and fill `out` with
    /// straight-line SIMD or auto-vectorized arithmetic without per-lane early-return branches.
    #[inline]
    fn read_input_batch(
        &self,
        agent: AgentId,
        targets: &[TargetKey],
        input: InputKey,
        out: &mut [f32],
    ) -> Result<(), KrisixError> {
        if out.len() < targets.len() {
            return Err(KrisixError::CapacityExceeded);
        }
        for (slot, &target) in out.iter_mut().zip(targets.iter()) {
            *slot = self.read_input(agent, target, input)?.get();
        }
        Ok(())
    }

    /// Borrow a stable candidate set.
    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch::default()
    }

    /// Fill a page of target keys. Start at zero and advance on every non-final page.
    fn gather_candidates_into(
        &self,
        agent: AgentId,
        action: ActionId,
        cursor: u32,
        out: &mut [TargetKey],
    ) -> Result<CandidatePage, KrisixError> {
        let slice = self.gather_candidates(agent, action).0;
        let start = cursor as usize;
        if start >= slice.len() {
            return Ok(CandidatePage::default());
        }
        if out.is_empty() {
            return Err(KrisixError::CapacityExceeded);
        }
        let written = (slice.len() - start).min(out.len());
        let end = start + written;
        let next = u32::try_from(end).map_err(|_| KrisixError::CapacityExceeded)?;
        for (dst, c) in out.iter_mut().zip(&slice[start..end]) {
            *dst = c.target;
        }
        Ok(CandidatePage {
            written,
            next: (end < slice.len()).then_some(next),
        })
    }
    /// Read an optional spatial observation.
    fn spatial_probe(&self, _probe: SpatialProbe) -> ProbeResult {
        ProbeResult::Unavailable
    }

    /// Read an optional spatial observation for a contiguous chunk of candidates into `out`.
    ///
    /// Implementations must populate `out[..targets.len()]` matching [Self::spatial_probe]
    /// element-for-element regardless of `targets.len()`, returning [KrisixError::CapacityExceeded]
    /// if `out.len() < targets.len()`. The default implementation delegates to
    /// [Self::spatial_probe].
    #[inline]
    fn spatial_probe_batch(
        &self,
        kind: ProbeKind,
        agent: AgentId,
        targets: &[TargetKey],
        out: &mut [ProbeResult],
    ) -> Result<(), KrisixError> {
        if out.len() < targets.len() {
            return Err(KrisixError::CapacityExceeded);
        }
        for (slot, &target) in out.iter_mut().zip(targets.iter()) {
            *slot = self.spatial_probe(SpatialProbe {
                kind,
                agent,
                target,
            });
        }
        Ok(())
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
    /// Observed decision.
    pub detail: TraceDetail,
}

/// Stage-specific trace data, excluded from simulation hashes.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum TraceDetail {
    /// Feedback failed live execution validation.
    StaleFeedback {
        /// Channel.
        channel: ChannelId,
        /// Execution.
        execution: ExecutionId,
    },
    /// Mandatory work admitted.
    MandatoryScheduled,
    /// Mandatory execution termination.
    MandatoryExit {
        /// Channel.
        channel: ChannelId,
        /// Action.
        action: ActionId,
        /// Reason.
        reason: ExitReason,
    },
    /// Scope activation changed.
    ScopeTransition {
        /// From.
        from: ScopeId,
        /// To.
        to: ScopeId,
    },
    /// Highest-ranked pair on this channel.
    ProposalWon {
        /// Channel.
        channel: ChannelId,
        /// Action.
        action: ActionId,
        /// Target.
        target: TargetKey,
        /// Utility.
        utility: UtilityValue,
    },
    /// Passed local arbitration.
    LocalWinner {
        /// Channel.
        channel: ChannelId,
        /// Action.
        action: ActionId,
        /// Target.
        target: TargetKey,
        /// Utility.
        utility: UtilityValue,
    },
    /// Blocked by local constraints.
    LocalBlocked {
        /// Channel.
        channel: ChannelId,
        /// Action.
        action: ActionId,
        /// Target.
        target: TargetKey,
        /// Conflict mask.
        conflict_mask: ResourceMask,
    },
    /// New lease assigned.
    QuotaGranted {
        /// Pool.
        pool: PoolId,
        /// Channel.
        channel: ChannelId,
        /// Action.
        action: ActionId,
        /// Lease id.
        lease_id: u64,
    },
    /// Existing lease extended.
    QuotaRenewed {
        /// Pool.
        pool: PoolId,
        /// Channel.
        channel: ChannelId,
        /// Action.
        action: ActionId,
        /// Lease id.
        lease_id: u64,
    },
    /// Capacity denied at the recorded waiting age.
    QuotaDenied {
        /// Pool.
        pool: PoolId,
        /// Channel.
        channel: ChannelId,
        /// Action.
        action: ActionId,
        /// Waiting age.
        waiting_age: u32,
    },
    /// State published.
    AtomicCommit,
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
