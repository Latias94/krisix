//! Recoverable kernel errors.

use crate::wire::WireError;

/// A failed operation leaves the committed state intact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KrisixError {
    /// A preallocated buffer or pool is full.
    CapacityExceeded,
    /// Brain validation failed.
    InvalidBrain,
    /// Input falls outside the declared domain.
    InvalidInput,
    /// Invalid portable envelope.
    Wire(WireError),
    /// Joint snapshot preparation failed.
    RestoreFailed,
    /// Mandatory work exceeds reserved capacity.
    MandatoryOverload,
    /// The active scope cannot handle a completion.
    UnhandledCompletion,
    /// The execution no longer accepts this feedback.
    StaleFeedback,
}

impl From<WireError> for KrisixError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}
