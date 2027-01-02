//! Bounded total-order hierarchical task network (HTN) planner for Krisix.
//!
//! `krisix-htn` is a depth-1 runtime extension above [`krisix`]. It decomposes high-level compound
//! tasks into ordered core actions using caller-bounded flat tables and a reversible undo stack
//! (zero recursion, zero hot-loop heap allocations).
//!
//! # Execution & Transaction Contract
//!
//! - **F+1 visibility**: Sliced search work (`step_plan`) stages a candidate plan during frame `F`;
//!   the new plan becomes visible at frame `F+1` via [`planner::HtnPlanner::prepare_commit`] /
//!   [`planner::HtnPlanner::publish_commit`] (or [`planner::HtnPlanner::commit`]).
//! - **Joint arbitration**: Proposals emitted by [`planner::HtnPlanner::propose_current_step`]
//!   enter `krisix::pipeline::Kernel::push_external_proposal`. After `Kernel::prepare_commit`,
//!   call [planner::resolve_step_commit_outcome] and pass the resulting [`planner::StepCommitOutcome`] to
//!   `HtnPlanner::prepare_commit` before publishing both together.
//! - **Execution identity**: Pass Core's [`FeedbackKey`](krisix::intent::FeedbackKey) on acceptance.
//!   Only completion or cancellation with that same key can settle the in-flight step.
//! - **Rejection isolation**: When Core rejects a proposed step (`StepCommitOutcome::Rejected`),
//!   the active cursor does not advance and `PlanAndExecute` effects are never applied.
//! - **Wire v1**: [`wire_section`] supports `HTN_DOMAIN`, `HTN_PLANNER`, and `HTN_PLANNER_SET`,
//!   with zero-alloc `#![no_std]` codecs and `alloc` `encode_*_owned` / `decode_*_owned` helpers.
//!
//! # Feature Flags
//!
//! | Feature | Default | Effect |
//! | --- | --- | --- |
//! | `alloc` | off | Enables `HtnPlanner::new_owned`, `HtnPlanner::new_shared` (`Arc`-backed `Send + Sync + 'static`), `O(1)` [`domain::CompiledDomain`] cloning, owned snapshots, and owned [`wire_section`] encode/decode helpers. |
//! | `std` | off | Implies `alloc` (runtime remains `#![no_std]`). |
//!
//! # Quick Example (Bounded Plan, F+1 Commit & Rejection Isolation)
//!
//! ```rust
//! # #[cfg(feature = "alloc")]
//! # fn main() -> Result<(), krisix_htn::HtnError> {
//! use krisix::identity::{ActionId, AgentId, TargetKey};
//! use krisix::tick::{Tick, TickDelta};
//! use krisix_htn::domain::FactDef;
//! use krisix_htn::prelude::*;
//!
//! let facts = [FactDef {
//!     kind: FactKind::Bool,
//!     default: FactValue::Bool(false),
//! }];
//! let effects = [FactEffect {
//!     key: FactKey(0),
//!     op: FactEffectOp::Set(FactValue::Bool(true)),
//!     effect_type: EffectType::PlanAndExecute,
//! }];
//! let tasks = [TaskDef::Primitive {
//!     action: ActionId(0),
//!     default_target: TargetKey::None,
//!     target_fact: None,
//!     precond_start: 0,
//!     precond_len: 0,
//!     exec_cond_start: 0,
//!     exec_cond_len: 0,
//!     effect_start: 0,
//!     effect_len: 1,
//! }];
//! let domain = CompiledDomain::bind(DomainSpec {
//!     facts: &facts,
//!     tasks: &tasks,
//!     methods: &[],
//!     subtasks: &[],
//!     conditions: &[],
//!     effects: &effects,
//! })?;
//!
//! let limits = PlannerLimits {
//!     max_depth: 4,
//!     max_frames: 8,
//!     max_facts: 4,
//!     max_expansions: 16,
//!     max_plan_steps: 4,
//!     max_undo_entries: 16,
//! };
//! let mut planner = HtnPlanner::new_owned(&domain, limits, AgentId(1))?;
//!
//! // Slice decomposition during frame 0, then publish on frame 1 (F+1).
//! planner.begin_plan(TaskId(0), Tick(0), TickDelta(4), ReplanMode::Replace)?;
//! assert_eq!(planner.step_plan(Tick(0), 8).0, PlanOutcome::Ready);
//! planner.commit(Tick(1), StepCommitOutcome::None)?;
//! assert_eq!(planner.active_plan_remaining().len(), 1);
//!
//! // If Core arbitration rejects the proposed step, committed facts remain untouched.
//! planner.commit(Tick(2), StepCommitOutcome::Rejected)?;
//! assert_eq!(planner.fact(FactKey(0)), Some(FactValue::Bool(false)));
//! assert_eq!(planner.last_outcome(), Some(PlanOutcome::Rejected));
//!
//! // A retry starts a specific execution. Restore it before processing its completion.
//! use krisix::identity::{ActivationId, ChannelId, ExecutionId};
//! use krisix::intent::FeedbackKey;
//! let key = FeedbackKey {
//!     agent: planner.agent(),
//!     activation: ActivationId(1),
//!     channel: ChannelId(0),
//!     execution: ExecutionId(1),
//! };
//! planner.commit(Tick(3), StepCommitOutcome::AcceptedInFlight(key))?;
//! let mut slot = planner.alloc_snapshot();
//! planner.capture(&mut slot)?;
//! assert_eq!(slot.canonical_digest(), Some(planner.canonical_digest()));
//! planner.cancel_plan();
//! let prepared = planner.prepare_restore(&slot)?;
//! assert_eq!(prepared.canonical_digest(), slot.canonical_digest());
//! planner.publish_restore(prepared);
//! slot.mark_recycled();
//! assert_eq!(slot.canonical_digest(), None);
//! assert_eq!(planner.active_step_key(), Some(key));
//! planner.commit(Tick(4), StepCommitOutcome::StepCompleted(key))?;
//! assert_eq!(planner.fact(FactKey(0)), Some(FactValue::Bool(true)));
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

use krisix::{error::KrisixError, identity::TargetKey, score::NormalizedScore, wire::WireError};

/// Index in the bound fact schema.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FactKey(pub u16);

/// Value projected by the host or staged in shadow facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FactValue {
    /// Predicate.
    Bool(bool),
    /// Discrete counter.
    Integer(i32),
    /// Canonical observation.
    Score(NormalizedScore),
    /// Stable reference to a target.
    Target(TargetKey),
}

impl Default for FactValue {
    fn default() -> Self {
        Self::Bool(false)
    }
}

/// Static schema type of one fact slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FactKind {
    /// Boolean predicate.
    Bool = 0,
    /// Signed 32-bit integer counter.
    Integer = 1,
    /// Canonical `[0, 1]` score.
    Score = 2,
    /// Stable [TargetKey] handle.
    Target = 3,
}

impl FactValue {
    /// Return the static [FactKind] of this value.
    #[inline]
    pub const fn kind(self) -> FactKind {
        match self {
            Self::Bool(_) => FactKind::Bool,
            Self::Integer(_) => FactKind::Integer,
            Self::Score(_) => FactKind::Score,
            Self::Target(_) => FactKind::Target,
        }
    }
}

/// Visibility of a planner effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EffectType {
    /// Update only shadow facts.
    PlanOnly = 0,
    /// Also stage an expected effect for committed execution.
    PlanAndExecute = 1,
}

/// Hard limits per planning request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PlannerLimits {
    /// Maximum task nesting.
    pub max_depth: u16,
    /// Number of simultaneously retained search frames.
    pub max_frames: u32,
    /// Number of shadow fact slots.
    pub max_facts: u32,
    /// Total expansions across slices. Only a new request resets this counter.
    pub max_expansions: u32,
    /// Maximum primitive steps in a plan.
    pub max_plan_steps: u32,
    /// Capacity for reversible fact changes.
    pub max_undo_entries: u32,
}

/// Result of planning or arbitration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PlanOutcome {
    /// A candidate plan is available.
    Ready = 0,
    /// Work paused at a `PausePlan` continuation.
    Pending = 1,
    /// All alternatives failed.
    NoPlan = 2,
    /// Arbitration declined the proposal.
    Rejected = 3,
    /// The slice allowance ran out. Resume with the same cumulative counters.
    BudgetExhausted = 4,
    /// The cumulative expansion cap ended this request. A new request is required.
    ExpansionLimitReached = 5,
    /// Reserved storage ran out.
    CapacityExceeded = 6,
    /// Executing conditions ceased to hold.
    Invalidated = 7,
}

impl PlannerLimits {
    /// Validate that all structural limits are usable (`> 0`).
    pub const fn validate(&self) -> Result<(), HtnError> {
        if self.max_depth == 0
            || self.max_frames == 0
            || self.max_facts == 0
            || self.max_expansions == 0
            || self.max_plan_steps == 0
            || self.max_undo_entries == 0
        {
            Err(HtnError::InvalidLimits)
        } else {
            Ok(())
        }
    }

    /// Check before the next expansion. The cumulative cap takes precedence
    /// when the request and its current slice run out together.
    pub const fn check_expansion(
        &self,
        expanded: u32,
        slice_remaining: u32,
    ) -> Result<(), PlanOutcome> {
        if expanded >= self.max_expansions {
            Err(PlanOutcome::ExpansionLimitReached)
        } else if slice_remaining == 0 {
            Err(PlanOutcome::BudgetExhausted)
        } else {
            Ok(())
        }
    }
}

/// Invalid planner inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HtnError {
    /// Core rejected a prepared transaction query.
    Core(KrisixError),
    /// Inconsistent domain or task binding.
    InvalidDomain,
    /// Fact type or key mismatch.
    InvalidFact,
    /// The reported step outcome conflicts with the current step or its execution identity.
    InvalidSettlement,
    /// Unusable planner limits.
    InvalidLimits,
    /// Insufficient destination slots for a planner set.
    CapacityExceeded,
    /// Domain or checkpoint framing error.
    Wire(WireError),
}

impl From<KrisixError> for HtnError {
    fn from(e: KrisixError) -> Self {
        Self::Core(e)
    }
}

impl From<WireError> for HtnError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

impl core::fmt::Display for HtnError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDomain => f.write_str("krisix-htn invalid domain or task binding"),
            Self::InvalidFact => f.write_str("krisix-htn fact key or type mismatch"),
            Self::InvalidSettlement => f.write_str("krisix-htn invalid step settlement"),
            Self::InvalidLimits => f.write_str("krisix-htn invalid or exceeded planner limits"),
            Self::CapacityExceeded => f.write_str("krisix-htn insufficient snapshot capacity"),
            Self::Core(e) => write!(f, "krisix-htn core error: {e}"),
            Self::Wire(e) => write!(f, "krisix-htn wire error: {e}"),
        }
    }
}

impl core::error::Error for HtnError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Core(e) => Some(e),
            Self::Wire(e) => Some(e),
            _ => None,
        }
    }
}

pub mod domain;
pub mod mtr;
pub mod planner;
pub mod wire_section;

pub use planner::resolve_step_commit_outcome;

/// Commonly imported types for integrating `krisix-htn`.
pub mod prelude {
    pub use crate::{
        EffectType, FactKey, FactKind, FactValue, HtnError, PlanOutcome, PlannerLimits,
        domain::{
            CompiledDomain, DomainSpec, FactCompareOp, FactCondition, FactDef, FactEffect,
            FactEffectOp, MethodDef, TaskDef, TaskId,
        },
        planner::{
            FactChangeReport, FactUpdate, HtnCapacityKind, HtnPlanner, HtnSnapshot, HtnTraceEvent,
            HtnTraceSink, NoopHtnTrace, PlanPreviewReport, PlanStep, PlannerBuffers,
            PlannerRequirements, PreparedHtnCommit, PreparedHtnRestore, PreviewBuffers, ReplanMode,
            StepCommitOutcome, resolve_step_commit_outcome,
        },
        wire_section::{HtnPlannerSetEntry, HtnPlannerSetIter, HtnPlannerSetView},
    };
}

#[cfg(test)]
mod no_std_tests;

#[cfg(all(test, feature = "alloc"))]
mod tests;
