//! Deterministic game AI decision kernel and wire contracts.
#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

mod buf;

pub mod brain;
pub mod error;
pub mod iaus;
pub mod identity;
pub mod intent;
pub mod pipeline;
pub mod quota;
pub mod scheduler;
pub mod score;
pub mod snapshot;
pub mod state;
pub mod tick;
pub mod wire;
pub mod wire_codec;
pub mod world;

/// Commonly imported types for integrating `krisix` in host game loops.
pub mod prelude {
    pub use crate::{
        brain::{
            ActionDef, ActionDeliveryPolicy, Aggregation, CompiledBrain, InputSource,
            ResponseCurve, SlotValue, SlotWrite, TransitionTrigger,
        },
        error::KrisixError,
        iaus::ScoringMode,
        identity::{
            ActionId, ActivationId, AgentId, CellKey, ChannelId, ExecutionId, InputKey, PhaseSlot,
            PoolId, ProbeKind, ScopeId, SlotId, TargetKey,
        },
        intent::{
            ActionFeedback, EffectDelivery, EffectId, ExitReason, FeedbackKey, IntentEvent,
            IntentSlot, ResourceMask, TaskStatus, UnhandledCompletionPolicy,
        },
        pipeline::{
            BatchOutput, Kernel, KernelConfig, PreparedCommit, PreparedProposalVerdict,
            StageDigestBuffer, TickCommitReport, TickPlan,
        },
        quota::{ActionProposal, LeaseKey, LeaseRecord},
        scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem, MandatoryLimits},
        score::{NormalizedScore, UtilityValue},
        snapshot::{KrisixSnapshot, SnapshotContract, StageDigestEntry, StageId},
        tick::{Tick, TickDelta},
        wire::{
            EnvelopeView, KRISIXBN_MAGIC, KRISIXCP_MAGIC, SectionFlags, SectionKind, SectionWriter,
            WireError, WireLimits,
        },
        world::{
            Candidate, CandidateBatch, NoopTrace, ProbeResult, SpatialProbe, TraceEvent, TraceSink,
            WorldView,
        },
    };
    pub use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};
}
