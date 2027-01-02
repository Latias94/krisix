use crate::model::{RankedAction, SearchError, SearchScore};
use krisix::{iaus::score_scope_top_k_into, prelude::*};

/// Merge one IAUS channel's Top-K with setup moves outside the cutoff.
/// `ranked.len()` specifies K (1 through 16). Pass `&[]` for no extra moves.
/// Equal action and target pairs retain their largest prior. The returned prefix
/// is ordered by descending prior and ascending pair, with no second K cutoff.
/// `out` must fit every distinct pair, even when a setup prior is low.
/// Capacity failure leaves the contents of the output slice unchanged.
#[allow(clippy::too_many_arguments)]
pub fn seed_actions_from_iaus_into<W: WorldView + ?Sized>(
    brain: &CompiledBrain<'_>,
    scope: ScopeId,
    channel: ChannelId,
    agent: AgentId,
    world: &W,
    simd_mode: SimdMode,
    scoring_mode: ScoringMode,
    target_scratch: &mut [TargetKey],
    slots: Option<&dyn Fn(SlotKey) -> Result<SlotValue, KrisixError>>,
    overlay: Option<&ActionWeightOverlay<'_>>,
    ranked: &mut [ScoredCandidate],
    scale: i32,
    setup: &[RankedAction<(ActionId, TargetKey)>],
    out: &mut [RankedAction<(ActionId, TargetKey)>],
) -> Result<usize, SearchError> {
    let n = score_scope_top_k_into(
        brain,
        scope,
        channel,
        agent,
        world,
        simd_mode,
        scoring_mode,
        target_scratch,
        slots,
        overlay,
        ranked,
    )?;
    let seeds = ranked[..n].iter().map(|c| RankedAction {
        action: (c.action, c.target),
        prior: SearchScore::from_utility(c.utility, scale),
    });
    // Top-K pairs are unique. Only scan for setup duplicates if the upper bound
    // exceeds capacity, before publishing any entries to the caller.
    if n > out.len() {
        return Err(SearchError::CapacityExceeded);
    }
    if setup.len() > out.len() - n {
        let mut required = n;
        for (i, entry) in setup.iter().enumerate() {
            if !seeds
                .clone()
                .chain(setup[..i].iter().copied())
                .any(|e| e.action == entry.action)
            {
                required += 1;
                if required > out.len() {
                    return Err(SearchError::CapacityExceeded);
                }
            }
        }
    }
    let mut len = 0;
    for entry in seeds.chain(setup.iter().copied()) {
        if let Some(old) = out[..len].iter_mut().find(|e| e.action == entry.action) {
            old.prior = old.prior.max(entry.prior);
        } else {
            *out.get_mut(len).ok_or(SearchError::CapacityExceeded)? = entry;
            len += 1;
        }
    }
    out[..len].sort_unstable();
    Ok(len)
}
