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

/// A shared cooldown domain within a brain.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct CooldownGroupId(pub u16);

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
    /// Positioned action: act from a logical 2.5D cell toward a stable world entity.
    Positioned {
        /// Horizontal chunk of the vantage cell.
        chunk_x: i32,
        /// Vertical chunk of the vantage cell.
        chunk_y: i32,
        /// Discrete elevation of the vantage cell.
        floor: u16,
        /// Column within the chunk.
        local_x: u16,
        /// Row within the chunk.
        local_y: u16,
        /// Stable world entity targeted from that vantage cell.
        entity: u64,
    },
}

impl TargetKey {
    /// Pair a vantage cell with a stable entity without embedding cell padding.
    pub const fn positioned(cell: CellKey, entity: u64) -> Self {
        Self::Positioned {
            chunk_x: cell.chunk_x,
            chunk_y: cell.chunk_y,
            floor: cell.floor,
            local_x: cell.local_x,
            local_y: cell.local_y,
            entity,
        }
    }

    /// Logical cell or vantage cell, if present.
    pub const fn cell(self) -> Option<CellKey> {
        match self {
            Self::Cell(cell) => Some(cell),
            Self::Positioned {
                chunk_x,
                chunk_y,
                floor,
                local_x,
                local_y,
                ..
            } => Some(CellKey {
                chunk_x,
                chunk_y,
                floor,
                local_x,
                local_y,
            }),
            _ => None,
        }
    }

    /// Stable world entity, if present.
    pub const fn entity(self) -> Option<u64> {
        match self {
            Self::Entity(entity) | Self::Positioned { entity, .. } => Some(entity),
            _ => None,
        }
    }

    /// Partition target-keyed quotas by entity across all vantage cells.
    /// Execution identity always uses the original target.
    pub const fn quota_subject(self) -> Self {
        match self {
            Self::Positioned { entity, .. } => Self::Entity(entity),
            _ => self,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_layout_baselines() {
        assert_eq!(core::mem::size_of::<CellKey>(), 16);
        assert_eq!(core::mem::size_of::<TargetKey>(), 24);
        assert_eq!(core::mem::size_of::<crate::brain::SlotValue>(), 24);
        assert_eq!(core::mem::size_of::<crate::iaus::ScoredCandidate>(), 40);
        assert_eq!(core::mem::size_of::<crate::quota::ActionProposal>(), 56);
        assert_eq!(core::mem::size_of::<crate::intent::IntentSlot>(), 64);
    }
}
