//! Deterministic game AI decision kernel and Wire v1 framing contracts.
//!
//! `krisix` is the depth-0 microkernel of the Krisix workspace. It separates **decision
//! arbitration** from the host game loop: the host owns world state, ECS storage, thread pools,
//! rollback history rings, and effect execution, while `krisix` deterministically scores
//! target-paired IAUS actions, resolves per-agent channels and indivisible [`intent::ResourceMask`]
//! conflicts, arbitrates global [`quota`] leases, and publishes committed intents through one
//! atomic [`pipeline::Kernel`] commit barrier.
//!
//! # Guarantees
//!
//! - `#![no_std]` with empty `default = []` and `#![forbid(unsafe_code)]`.
//! - Caller-owned slice construction ([`pipeline::Kernel::from_buffers`]) or `alloc`-backed owned /
//!   `Arc`-shared `'static` constructors (`Kernel::new_owned`, `Kernel::new_shared`), with `O(1)`
//!   `Arc`-backed [`brain::CompiledBrain`] cloning, `Send + Sync + 'static` owned runtimes, and
//!   zero hot-loop heap allocations after reservation.
//! - Mandatory `verim` deterministic arithmetic and five-backend SIMD parity (`Scalar4`, `Sse2`,
//!   `Avx2`, `Neon`, `Wasm128`). Scope a [`verim::fp_guard::DeterministicFpGuard`] on every thread
//!   that evaluates scoring or snapshots.
//! - Single-commit 7-stage pipeline: [`pipeline::Kernel::plan_tick`] -> [`pipeline::Kernel::run_batch`]
//!   -> [`pipeline::Kernel::prepare_commit`] / [`pipeline::Kernel::publish_commit`] (or
//!   single-threaded [`pipeline::Kernel::tick_all`]), worker-count and merge-order independent
//!   across `1..=16` workers, atomic batch [`pipeline::Kernel::despawn_agents`], stateless reusable
//!   SIMD IAUS primitives in [`iaus`], `TraceOff == TraceOn` observational tracing, and canonical
//!   BLAKE3 digests.
//! - Companion crates: `krisix-spatial` (2.5D influence grids, sliced reverse-Dijkstra flow fields,
//!   tactical graphs, EQS), `krisix-htn` (bounded total-order HTN planner), `krisix-crowd`
//!   (10k–50k full-width SIMD crowd AI), and `krisix-cook` (offline builders, multi-diagnostics,
//!   `KRISIXBN` bundling, and structural checkpoint diffing).
//!
//! # Feature Flags
//!
//! | Feature | Default | Effect |
//! | --- | --- | --- |
//! | `alloc` | off | Enables `Kernel::new_owned`, `Kernel::new_shared`, `CompiledBrain::bind_owned`, `Kernel::alloc_snapshot`, `Kernel::alloc_batch_output`, and owned [`wire_codec`] encode/decode helpers (`encode_*_owned`, `decode_*_owned`). |
//! | `std` | off | Implies `alloc` (runtime remains `#![no_std]`). |
//!
//! # Quick Example (`#![no_std]` + `alloc`)
//!
//! Offline authored brains are typically built with `krisix-cook` (`BrainBuilder`), or bound
//! directly from flat tables via [`brain::CompiledBrain::bind`]:
//!
//! ```rust
//! # #[cfg(feature = "alloc")]
//! # fn main() -> Result<(), krisix::error::KrisixError> {
//! use krisix::brain::{
//!     ActionDef, BrainSpec, CompiledBrain, ConsiderationDef, IndexRange, ScopeDef,
//! };
//! use krisix::prelude::*;
//!
//! let _fp = DeterministicFpGuard::enter();
//!
//! let considerations = [ConsiderationDef {
//!     source: InputSource::TargetPaired(InputKey(0)),
//!     domain_min: NormalizedScore::ZERO,
//!     domain_max: NormalizedScore::ONE,
//!     curve: ResponseCurve::polynomial(2),
//! }];
//! let actions = [ActionDef {
//!     id: ActionId(0),
//!     channel: ChannelId(0),
//!     priority: 10,
//!     resources: ResourceMask::NONE,
//!     targeted: true,
//!     aggregation: Aggregation::Product,
//!     weight: UtilityValue::ONE,
//!     hysteresis_multiplier: UtilityValue::ONE,
//!     hysteresis_additive: UtilityValue::ZERO,
//!     considerations: IndexRange::new(0, 1),
//!     min_commit_ticks: TickDelta(0),
//!     cooldown_group: None,
//!     cooldown_ticks: TickDelta(0),
//!     max_duration_ticks: None,
//!     quota_bindings: krisix::quota::QuotaBindings::NONE,
//!     quota_lease_ticks: TickDelta(0),
//!     delivery: ActionDeliveryPolicy::Continuous,
//! }];
//! let scope_actions = [ActionId(0)];
//! let scopes = [ScopeDef {
//!     id: ScopeId(0),
//!     parent: None,
//!     depth: 0,
//!     actions: IndexRange::new(0, 1),
//!     transitions: IndexRange::new(0, 0),
//!     unhandled_completion: UnhandledCompletionPolicy::Stay,
//!     failure_target: None,
//! }];
//! let brain = CompiledBrain::bind(BrainSpec {
//!     num_channels: 1,
//!     root_scope: ScopeId(0),
//!     default_cadence_period: 1,
//!     scopes: &scopes,
//!     scope_actions: &scope_actions,
//!     actions: &actions,
//!     considerations: &considerations,
//!     lut_table: &[],
//!     transitions: &[],
//!     slot_writes: &[],
//!     transient_slots: &[],
//!     group_slots: &[],
//!     num_cooldown_groups: 0,
//!     persistent_slots: &[],
//!     quota_pools: &[],
//! })?;
//!
//! struct DemoWorld;
//! impl WorldView for DemoWorld {
//!     fn read_input(
//!         &self,
//!         _agent: AgentId,
//!         target: TargetKey,
//!         _input: InputKey,
//!     ) -> Result<NormalizedScore, KrisixError> {
//!         let raw = match target {
//!             TargetKey::Slot(SlotId(1)) => 0.85,
//!             _ => 0.30,
//!         };
//!         NormalizedScore::try_new(raw)
//!     }
//!     fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
//!         static TARGETS: [Candidate; 2] = [
//!             Candidate { target: TargetKey::Slot(SlotId(1)) },
//!             Candidate { target: TargetKey::Slot(SlotId(2)) },
//!         ];
//!         CandidateBatch(&TARGETS)
//!     }
//! }
//!
//! let mut kernel = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 8, 4))?;
//! kernel.spawn_agent(AgentId(1), PhaseSlot(0))?;
//!
//! // Capture a pre-tick hot snapshot, advance one tick, and verify winner + canonical digest.
//! let mut snap = kernel.alloc_snapshot();
//! kernel.capture_with_digest(&mut snap)?;
//! let mut batch = kernel.alloc_batch_output(false);
//! let mut trace = NoopTrace;
//! let report = kernel.tick_all(
//!     &DemoWorld,
//!     Tick(0),
//!     8,
//!     SimdMode::Auto,
//!     ScoringMode::Pruned,
//!     &mut batch,
//!     &mut trace,
//!     None,
//! )?;
//! assert_eq!(report.event_count, 1);
//! let exec = kernel.active_execution(AgentId(1), ChannelId(0)).unwrap();
//! assert_eq!(exec.target, TargetKey::Slot(SlotId(1)));
//!
//! // Joint prepare-then-publish rollback restores exact pre-tick canonical digest.
//! let digest_before = snap.canonical_digest().unwrap();
//! let prepared = kernel.prepare_restore(&snap)?;
//! kernel.publish_restore(prepared);
//! assert_eq!(kernel.canonical_digest(), digest_before);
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

#[cfg(test)]
mod tests;

pub mod brain;
pub mod error;
pub mod explain;
pub mod iaus;
pub mod identity;
pub mod intent;
pub mod pipeline;
pub mod quota;
pub mod reconcile;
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
            ActionDef, ActionDeliveryPolicy, Aggregation, CompareOp, CompiledBrain,
            CompletionMatch, InputSource, QuotaKeying, ResponseCurve, SlotKey, SlotUpdate,
            SlotValue, SlotWrite, SlotWriteOp, TransitionTrigger, UnavailableProbePolicy,
        },
        error::KrisixError,
        explain::*,
        iaus::{ActionWeightOverlay, MAX_TOP_K, ScoredCandidate, ScoringMode, SelectionPolicy},
        identity::{
            ActionId, ActivationId, AgentId, CellKey, ChannelId, CooldownGroupId, ExecutionId,
            GroupId, InputKey, PhaseSlot, PoolId, ProbeKind, ScopeId, SlotId, TargetKey,
        },
        intent::{
            ActionFeedback, EffectDelivery, EffectId, ExitReason, FeedbackKey, IntentEvent,
            IntentSlot, ResourceMask, TaskStatus, UnhandledCompletionPolicy,
        },
        pipeline::{
            BatchOutput, BatchRequirements, DecisionSet, Kernel, KernelBuffers, KernelConfig,
            KernelRequirements, PreparedCommit, PreparedProposalVerdict, SpawnOptions,
            StageDigestBuffer, TickCommitReport, TickOptions, TickPlan, VerdictOutcome,
        },
        quota::{ActionProposal, LeaseKey, LeaseRecord, QuotaBindings},
        reconcile::*,
        scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem, MandatoryLimits},
        score::{NormalizedScore, UtilityValue},
        snapshot::{
            KrisixSnapshot, PreparedRestore, SnapshotBuffers, SnapshotRequirements,
            StageDigestEntry, StageId,
        },
        state::ActiveExecution,
        tick::{Tick, TickDelta},
        wire::{
            EnvelopeView, KRISIXBN_MAGIC, KRISIXCP_MAGIC, KRISIXDL_MAGIC, SectionFlags,
            SectionKind, SectionWriter, WireError, WireLimits, WireReader, WireWriter,
        },
        world::{
            Candidate, CandidateBatch, CandidatePage, NoopTrace, ProbeResult, SpatialProbe,
            TraceDetail, TraceEvent, TraceSink, WorldView,
        },
    };
    pub use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};
}
