//! Bounded hierarchical task planning contracts for Krisix.
#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

mod buf;

use krisix::{identity::TargetKey, score::NormalizedScore, wire::WireError};

/// Index in the bound fact schema.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FactKey(pub u16);

/// Value projected by the host or staged in shadow facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EffectType {
    /// Update only shadow facts.
    PlanOnly = 0,
    /// Also stage an expected effect for committed execution.
    PlanAndExecute = 1,
}

/// Hard limits per planning request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// Inconsistent domain or task binding.
    InvalidDomain,
    /// Fact type or key mismatch.
    InvalidFact,
    /// Unusable planner limits.
    InvalidLimits,
    /// Domain or checkpoint framing error.
    Wire(WireError),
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
            Self::InvalidLimits => f.write_str("krisix-htn invalid or exceeded planner limits"),
            Self::Wire(e) => write!(f, "krisix-htn wire error: {e}"),
        }
    }
}

impl core::error::Error for HtnError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Wire(e) => Some(e),
            _ => None,
        }
    }
}

pub mod domain;
pub mod mtr;
pub mod planner;
pub mod wire_section;

/// Commonly imported types for integrating `krisix-htn`.
pub mod prelude {
    pub use crate::{
        EffectType, FactKey, FactKind, FactValue, HtnError, PlanOutcome, PlannerLimits,
        domain::{
            CompiledDomain, DomainSpec, FactCondition, FactEffect, FactEffectOp, MethodDef,
            TaskDef, TaskId,
        },
        planner::{HtnPlanner, HtnSnapshot, PlanStep, StepCommitOutcome},
    };
}
