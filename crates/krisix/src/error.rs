//! Recoverable kernel errors.

use core::fmt;

use crate::wire::WireError;

/// A failed operation leaves the committed state intact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KrisixError {
    /// A preallocated buffer or pool is full.
    CapacityExceeded,
    /// No live agent has the supplied stable identifier.
    UnknownAgent,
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

impl fmt::Display for KrisixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CapacityExceeded => f.write_str("krisix preallocated capacity exceeded"),
            Self::UnknownAgent => f.write_str("krisix unknown agent"),
            Self::InvalidBrain => f.write_str("krisix brain validation failed"),
            Self::InvalidInput => f.write_str("krisix input outside declared domain"),
            Self::Wire(e) => write!(f, "krisix wire envelope error: {e}"),
            Self::RestoreFailed => f.write_str("krisix snapshot or checkpoint restore failed"),
            Self::MandatoryOverload => {
                f.write_str("krisix mandatory admission exceeded reserved capacity")
            }
            Self::UnhandledCompletion => {
                f.write_str("krisix active scope faulted on unhandled task completion")
            }
            Self::StaleFeedback => {
                f.write_str("krisix action feedback does not match a live execution")
            }
        }
    }
}

impl core::error::Error for KrisixError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Wire(e) => Some(e),
            _ => None,
        }
    }
}
