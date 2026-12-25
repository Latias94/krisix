//! Cover and engagement mutual-exclusion proposals bridged into Core's single-commit `QuotaPool`.

use krisix::{
    brain::ActionDef,
    identity::{AgentId, CellKey, SlotId, TargetKey},
    quota::ActionProposal,
    score::{NormalizedScore, UtilityValue},
    tick::Tick,
};

use crate::{EqsQueryId, EqsStatus, FieldRevision, SpatialError, eqs::EqsPool};

/// Tactical cover position backed by a core exclusive reservation `SlotId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoverSlot {
    /// Core exclusive reservation key (`capacity = 1` per slot in a `keyed_by_target_slot` pool).
    pub slot_id: SlotId,
    /// Authoritative logical grid cell where this cover resides.
    pub cell: CellKey,
    /// Intrinsic cover quality in `[0, 1]`.
    pub protection: NormalizedScore,
}

/// Tactical melee or ranged engagement sector slot around a target entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngagementSlot {
    /// Core exclusive reservation key.
    pub slot_id: SlotId,
    /// Stable world entity being engaged.
    pub target_entity: u64,
    /// Discrete angular sector index around the target.
    pub sector: u16,
}

fn validate_reservation_action(action: &ActionDef) -> Result<(), SpatialError> {
    if !action.targeted || action.quota_pool.is_none() || action.quota_lease_ticks.0 == 0 {
        return Err(SpatialError::InvalidField);
    }
    Ok(())
}

/// Build an ordinary core [ActionProposal] claiming an exclusive reservation `SlotId`.
///
/// The proposal enters `krisix::Kernel::push_external_proposal` so Core's single-commit
/// `QuotaPool` (`capacity = 1`, `keyed_by_target_slot = true`) guarantees strict mutual exclusion
/// without any extension-side split-brain lock table (ADR-0005, ADR-0007).
pub fn build_slot_reservation_proposal(
    agent: AgentId,
    action_def: &ActionDef,
    slot_id: SlotId,
    utility: UtilityValue,
    is_incumbent: bool,
) -> Result<ActionProposal, SpatialError> {
    validate_reservation_action(action_def)?;
    if utility == UtilityValue::ZERO {
        return Err(SpatialError::InvalidField);
    }
    Ok(ActionProposal {
        agent,
        channel: action_def.channel,
        action: action_def.id,
        target: TargetKey::Slot(slot_id),
        priority: action_def.priority,
        resources: action_def.resources,
        utility,
        is_incumbent,
        quota_pool: action_def.quota_pool,
        quota_lease_ticks: action_def.quota_lease_ticks,
    })
}

/// Revalidate a visible, unexpired, revision-fresh `Ready` EQS query's Top-K finalists and convert
/// the highest-ranked still-valid `TargetKey::Slot` finalist into a core reservation [ActionProposal].
///
/// Enforces ADR-0009:
/// - A `Stale`, `InProgress`, `Failed`, expired, or revision-superseded query NEVER grants a reservation.
/// - Query ownership (`state.agent == agent`) is strictly verified.
#[allow(clippy::too_many_arguments)]
pub fn propose_reservation_from_eqs(
    pool: &EqsPool<'_>,
    query_id: EqsQueryId,
    now: Tick,
    current_revision: FieldRevision,
    agent: AgentId,
    action_def: &ActionDef,
    is_incumbent: impl Fn(SlotId) -> bool,
    mut is_still_valid: impl FnMut(TargetKey) -> bool,
) -> Result<Option<ActionProposal>, SpatialError> {
    validate_reservation_action(action_def)?;
    let Some(state) = pool.query_state(query_id) else {
        return Ok(None);
    };
    if state.agent != agent {
        return Err(SpatialError::InvalidField);
    }
    match pool.status_at_revision(query_id, now, current_revision) {
        Some(EqsStatus::Ready) => {}
        Some(EqsStatus::InProgress | EqsStatus::Stale | EqsStatus::Failed) | None => {
            return Ok(None);
        }
    }
    let Some(best) = pool.revalidate_best(query_id, now, current_revision, |t| {
        matches!(t, TargetKey::Slot(_)) && is_still_valid(t)
    }) else {
        return Ok(None);
    };
    let TargetKey::Slot(slot_id) = best.target else {
        return Err(SpatialError::InvalidField);
    };
    build_slot_reservation_proposal(
        agent,
        action_def,
        slot_id,
        best.score,
        is_incumbent(slot_id),
    )
    .map(Some)
}
