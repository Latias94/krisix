use crate::model::{ActorAction, RankedAction, SearchError, SearchScore};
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
    merge(seeds, setup, out, |action| action)
}

/// Seed one allied actor with the same ordering and atomic capacity checks as
/// [seed_actions_from_iaus_into]. Setup pairs also belong to this actor. Append
/// each actor's prefix to a separate part of the model's candidate slice.
#[allow(clippy::too_many_arguments)]
pub fn seed_actor_actions_from_iaus_into<W: WorldView + ?Sized>(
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
    out: &mut [RankedAction<ActorAction<(ActionId, TargetKey)>>],
) -> Result<usize, SearchError> {
    // Only the IAUS prefix is bounded by K. Merge arbitrarily many setup
    // moves directly into the attributed output after checking capacity.
    let mut pairs = [RankedAction::default(); MAX_TOP_K];
    let n = seed_actions_from_iaus_into(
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
        scale,
        &[],
        &mut pairs,
    )?;
    merge(pairs[..n].iter().copied(), setup, out, |action| {
        ActorAction {
            actor: agent,
            action,
        }
    })
}

fn merge<A: Copy + Ord>(
    seeds: impl ExactSizeIterator<Item = RankedAction<(ActionId, TargetKey)>> + Clone,
    setup: &[RankedAction<(ActionId, TargetKey)>],
    out: &mut [RankedAction<A>],
    wrap: impl Fn((ActionId, TargetKey)) -> A,
) -> Result<usize, SearchError> {
    let n = seeds.len();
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
    for (slot, seed) in out.iter_mut().zip(seeds) {
        *slot = RankedAction {
            action: wrap(seed.action),
            prior: seed.prior,
        };
    }
    let mut len = n;
    for entry in setup {
        let action = wrap(entry.action);
        if let Some(old) = out[..len].iter_mut().find(|e| e.action == action) {
            old.prior = old.prior.max(entry.prior);
        } else {
            out[len] = RankedAction {
                action,
                prior: entry.prior,
            };
            len += 1;
        }
    }
    out[..len].sort_unstable();
    Ok(len)
}
