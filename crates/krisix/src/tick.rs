//! Absolute simulation time and bounded offsets.

/// Absolute simulation step.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tick(pub u64);

/// Relative number of steps.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TickDelta(pub u32);

impl Tick {
    /// Move forward without wrapping.
    pub fn checked_add(self, delta: TickDelta) -> Option<Self> {
        self.0.checked_add(u64::from(delta.0)).map(Self)
    }

    /// Move backward without wrapping.
    pub fn checked_sub(self, delta: TickDelta) -> Option<Self> {
        self.0.checked_sub(u64::from(delta.0)).map(Self)
    }

    /// Whether this deadline has been reached at `now`.
    pub const fn is_due(self, now: Self) -> bool {
        self.0 <= now.0
    }
}
