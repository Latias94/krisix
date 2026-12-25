//! Stable labels for differential reduction.

/// Preserve this class while shrinking a reproducer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FailureClass {
    /// Incorrect action or target.
    WrongWinner,
    /// Scope or execution mismatch.
    LifecycleDivergence,
    /// Capacity or lease violation.
    QuotaViolation,
    /// Required wake omitted.
    MissedMandatoryWake,
    /// Replay diverged.
    RollbackMismatch,
    /// Stale callback accepted or live callback lost.
    FeedbackABA,
    /// Influence crossed a closed boundary.
    FieldLeakage,
    /// Expired query published.
    StaleEqsCommit,
    /// Rejected branch left changes.
    PlannerUndoLeak,
    /// Work failed to terminate within bounds.
    BudgetNonTermination,
    /// Portable restore changed logical state.
    WireRestoreMismatch,
    /// Transaction published only some participants.
    PartialCommit,
}
