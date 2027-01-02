//! Stable identities and batch-local addressing.

/// Stable host identity, independent of storage order.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct AgentId(pub u64);

/// Dense index valid only in one planned batch.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct AgentIdx(pub u32);

/// Stable phase for optional cadence.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PhaseSlot(pub u32);

/// Replayable generation of a scope activation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ActivationId(pub u64);

/// Replayable generation of an action execution.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ExecutionId(pub u64);

/// Action in the bound brain.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ActionId(pub u16);

/// Independent observation axis in the bound input schema.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct InputKey(pub u16);

/// Spatial query operation in the host's probe schema.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ProbeKind(pub u16);

/// Fixed action channel.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ChannelId(pub u8);

/// Scope in the bound brain.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ScopeId(pub u16);

/// Stable host group for partitioning quotas.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct GroupId(pub u32);

/// Exclusive reservation slot.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct SlotId(pub u32);

/// Shared quota pool.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PoolId(pub u16);

/// Logical cell coordinates independent of physical tile layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellKey {
    /// Horizontal chunk.
    pub chunk_x: i32,
    /// Vertical chunk.
    pub chunk_y: i32,
    /// Discrete elevation.
    pub floor: u16,
    /// Column within the chunk.
    pub local_x: u16,
    /// Row within the chunk.
    pub local_y: u16,
}

/// Target paired with an action. Declaration order breaks ties across kinds.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetKey {
    /// Untargeted action.
    #[default]
    None,
    /// Stable world entity.
    Entity(u64),
    /// Logical field cell.
    Cell(CellKey),
    /// Reservable slot.
    Slot(SlotId),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_key_layout_baseline_is_24_bytes() {
        assert_eq!(core::mem::size_of::<CellKey>(), 16);
        assert_eq!(core::mem::size_of::<TargetKey>(), 24);
    }
}
