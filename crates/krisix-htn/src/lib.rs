//! Bounded hierarchical task planning contracts for Krisix.
#![no_std]
#![forbid(unsafe_code)]

use krisix::{identity::TargetKey, score::NormalizedScore, wire::WireError};

/// Index in the bound fact schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FactKey(pub u16);

/// Value projected by the host or staged in shadow facts.
#[derive(Clone, Copy, Debug, PartialEq)]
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

/// Visibility of a planner effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectType {
    /// Update only shadow facts.
    PlanOnly,
    /// Also stage an expected effect for execution.
    PlanAndExecute,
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
pub enum PlanOutcome {
    /// A candidate plan is available.
    Ready,
    /// Work paused at a continuation.
    Pending,
    /// All alternatives failed.
    NoPlan,
    /// Arbitration declined the proposal.
    Rejected,
    /// The slice allowance ran out. Resume with the same cumulative counters.
    BudgetExhausted,
    /// The cumulative expansion cap ended this request. A new request is required.
    ExpansionLimitReached,
    /// Reserved storage ran out.
    CapacityExceeded,
    /// Executing conditions ceased to hold.
    Invalidated,
}

impl PlannerLimits {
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

pub mod domain;
pub mod mtr;
pub mod planner;
pub mod wire_section;
