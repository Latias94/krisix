//! Bridge ranked EQS results to the core quota pool.
use crate::{EqsQueryId, SourceStamp, SpatialError, eqs::EqsPool};
use krisix::{
    brain::{ActionDef, QuotaKeying},
    identity::{AgentId, SlotId, TargetKey},
    quota::ActionProposal,
    score::UtilityValue,
    tick::Tick,
};

/// Keying rules in binding order. Supply a pair for dual reservations.
#[derive(Debug, Clone, Copy)]
pub struct ReservationKeying(QuotaKeying, Option<QuotaKeying>);
impl From<QuotaKeying> for ReservationKeying {
    fn from(k: QuotaKeying) -> Self {
        Self(k, None)
    }
}
impl From<[QuotaKeying; 2]> for ReservationKeying {
    fn from([a, b]: [QuotaKeying; 2]) -> Self {
        Self(a, Some(b))
    }
}

fn validate_reservation_action(action: &ActionDef) -> Result<(), SpatialError> {
    if !action.targeted || action.quota_bindings.is_empty() || action.quota_lease_ticks.0 == 0 {
        return Err(SpatialError::InvalidField);
    }
    Ok(())
}

/// Build a reservation for a concrete slot.
/// `Kernel::push_external_proposal` checks the target kind against every bound
/// pool's `QuotaKeying`. EQS also performs this check in `reservation_proposals_into`.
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
    Ok(build_proposal(
        agent,
        action_def,
        TargetKey::Slot(slot_id),
        utility,
        is_incumbent,
    ))
}

fn build_proposal(
    agent: AgentId,
    action_def: &ActionDef,
    target: TargetKey,
    utility: UtilityValue,
    is_incumbent: bool,
) -> ActionProposal {
    ActionProposal {
        agent,
        channel: action_def.channel,
        action: action_def.id,
        target,
        priority: action_def.priority,
        resources: action_def.resources,
        utility,
        is_incumbent,
        quota_bindings: action_def.quota_bindings,
        quota_lease_ticks: action_def.quota_lease_ticks,
    }
}

/// Convert the best eligible finalist into a reservation for all bound pools.
/// Pass the keying rules in ascending pool ID order and check live target eligibility in the callback.
#[allow(clippy::too_many_arguments)]
pub fn propose_reservation_from_eqs(
    pool: &EqsPool<'_>,
    query_id: EqsQueryId,
    now: Tick,
    source_stamp: SourceStamp,
    agent: AgentId,
    action_def: &ActionDef,
    keying: impl Into<ReservationKeying>,
    is_incumbent: impl Fn(TargetKey) -> bool,
    is_still_valid: impl FnMut(TargetKey) -> bool,
) -> Result<Option<ActionProposal>, SpatialError> {
    let mut out = [ActionProposal::default()];
    let n = reservation_proposals_into(
        pool,
        query_id,
        now,
        source_stamp,
        agent,
        action_def,
        keying,
        is_incumbent,
        is_still_valid,
        1,
        &mut out,
    )?;
    Ok((n != 0).then_some(out[0]))
}

/// Write ranked, distinct fallback proposals for one targeted action and agent.
/// Supply a single keying or an array of both keyings in binding order.
/// Submit the returned prefix together via the kernel's external proposal batch.
/// The output must fit the requested maximum. Expired or superseded queries yield zero.
#[allow(clippy::too_many_arguments)]
pub fn reservation_proposals_into(
    pool: &EqsPool<'_>,
    query_id: EqsQueryId,
    now: Tick,
    source_stamp: SourceStamp,
    agent: AgentId,
    action_def: &ActionDef,
    keying: impl Into<ReservationKeying>,
    is_incumbent: impl Fn(TargetKey) -> bool,
    mut is_still_valid: impl FnMut(TargetKey) -> bool,
    max_proposals: usize,
    out: &mut [ActionProposal],
) -> Result<usize, SpatialError> {
    validate_reservation_action(action_def)?;
    let keying = keying.into();
    if keying.1.is_some() != action_def.quota_bindings.second().is_some() {
        return Err(SpatialError::InvalidField);
    }
    if out.len() < max_proposals {
        return Err(SpatialError::CapacityExceeded);
    }
    let Some(state) = pool.query_state(query_id) else {
        return Ok(0);
    };
    if state.agent != agent {
        return Err(SpatialError::InvalidField);
    }
    if state.source_stamp() != source_stamp {
        return Ok(0);
    }
    let Some(results) = pool.ready_results(query_id, now) else {
        return Ok(0);
    };
    let mut written = 0;
    for result in results {
        if written == max_proposals {
            break;
        }
        let target = result.target;
        if target == TargetKey::None
            || !keying.0.accepts_target(target)
            || keying.1.is_some_and(|k| !k.accepts_target(target))
            || out[..written].iter().any(|p| p.target == target)
            || !is_still_valid(target)
        {
            continue;
        }
        out[written] = build_proposal(
            agent,
            action_def,
            target,
            result.score,
            is_incumbent(target),
        );
        written += 1;
    }
    Ok(written)
}
