use crate::model::*;

/// Element counts for [BeamSearchBuffers].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BeamSearchRequirements {
    /// Two frontiers and a staging state.
    pub states: usize,
    /// Sorted frontier indices.
    pub entries: usize,
    /// Reusable host action page.
    pub actions: usize,
    /// One complete distribution.
    pub outcomes: usize,
    /// Full paths for comparisons, staging and the best finished line.
    pub paths: usize,
    /// Staged and selected distributions.
    pub breakdowns: usize,
}
impl BeamSearchRequirements {
    /// Size storage for up to `chance_width` outcomes at a single chance action.
    pub fn new(budget: SearchBudget, chance_width: usize) -> Result<Self, SearchError> {
        budget.validate()?;
        let entries = 2 * usize::from(budget.beam_width);
        Ok(Self {
            states: entries + 1,
            entries,
            actions: usize::from(budget.max_actions_per_node),
            outcomes: chance_width,
            paths: (entries + 2) * usize::from(budget.max_depth),
            breakdowns: chance_width
                .checked_mul(2)
                .ok_or(SearchError::CapacityExceeded)?,
        })
    }
}
/// Opaque beam index. Initialize with [Default].
#[derive(Clone, Copy, Debug, Default)]
pub struct BeamEntry {
    slot: usize,
    score: SearchScore,
}
/// Reusable beam storage. See [BeamSearchRequirements] for element counts.
#[derive(Debug)]
pub struct BeamSearchBuffers<'s, M: TacticalSearchModel> {
    /// Initialized writable snapshots.
    pub states: &'s mut [M::State],
    /// Two ranked frontiers.
    pub entries: &'s mut [BeamEntry],
    /// Candidate page.
    pub actions: &'s mut [RankedAction<M::Action>],
    /// Scratch for all outcomes of one action.
    pub outcomes: &'s mut [ChanceOutcome<M::ChanceKey>],
    /// Full action sequences.
    pub paths: &'s mut [PvStep<M::Action>],
    /// Outcome diagnostics scratch.
    pub breakdowns: &'s mut [ChanceBreakdown<M::ChanceKey>],
}

fn better<A: Ord>(
    score: SearchScore,
    path: &[PvStep<A>],
    other: SearchScore,
    previous: &[PvStep<A>],
) -> bool {
    score > other
        || (score == other
            && path
                .iter()
                .map(|s| &s.action)
                .lt(previous.iter().map(|s| &s.action)))
}

/// Retain the best K continuing states per ply by immediate evaluation, breaking
/// ties by the entire ascending action sequence. Finished lines compete separately.
/// A chance action ends the line at the exact weighted evaluation of all immediate
/// outcomes (floor division). Use [crate::tree_search_into] for further contingent
/// play or opponent decisions. A continuing actor outcome marks this horizon
/// incomplete. Opponent moves and nested chance outcomes are invalid in a beam.
/// Width or depth truncation marks the result incomplete, as does exhausting work.
pub fn beam_search_into<M: TacticalSearchModel>(
    model: &M,
    root: &M::State,
    budget: SearchBudget,
    b: &mut BeamSearchBuffers<'_, M>,
    pv: &mut PvLine<'_, M::Action, M::ChanceKey>,
) -> Result<SearchResult<M::Action>, SearchError> {
    let c = b.outcomes.len();
    let r = BeamSearchRequirements::new(budget, c)?;
    if b.states.len() < r.states
        || b.entries.len() < r.entries
        || b.actions.len() < r.actions
        || b.paths.len() < r.paths
        || b.breakdowns.len() < r.breakdowns
    {
        return Err(SearchError::CapacityExceeded);
    }
    pv.write(&[], &[]);
    let mut result = SearchResult::new();
    if !result.admit(budget, false) {
        result.best_score = model.evaluate(root);
        return Ok(result);
    }
    let d = usize::from(budget.max_depth);
    let w = usize::from(budget.beam_width);
    let (paths, tail) = b.paths.split_at_mut(r.entries * d);
    let (best, candidate) = tail.split_at_mut(d);
    let (saved, pending) = b.breakdowns.split_at_mut(c);
    let mut best_len = 0;
    let mut branches = 0;
    let mut count = 1;
    b.entries[0] = BeamEntry::default();
    'search: for ply in 0..d {
        let current = (ply % 2) * w;
        let target = w - current;
        let mut kept = 0;
        for index in current..current + count {
            let parent = b.entries[index];
            let row = parent.slot * d;
            candidate[..ply].copy_from_slice(&paths[row..row + ply]);
            let state = if ply == 0 {
                root
            } else {
                &b.states[parent.slot]
            };
            let n = generate(model, state, ply, &mut b.actions[..r.actions])?;
            if n == 0
                && ply > 0
                && (best_len == 0
                    || better(
                        parent.score,
                        &candidate[..ply],
                        result.best_score,
                        &best[..best_len],
                    ))
            {
                best_len = ply;
                best[..ply].copy_from_slice(&candidate[..ply]);
                branches = 0;
                result.best_score = parent.score;
            }
            for entry in &b.actions[..n] {
                if !result.admit(budget, false) {
                    break 'search;
                }
                let (frontiers, staging) = b.states.split_at_mut(r.entries);
                let state = if ply == 0 {
                    root
                } else {
                    &frontiers[parent.slot]
                };
                let next = &mut staging[0];
                let action = entry.action;
                let kind = model.apply_action(state, action, next)?;
                let (score, records) = match kind {
                    StepKind::Chance => {
                        if !result.available(budget, true) {
                            break 'search;
                        }
                        let mut dist = Distribution::generate(model, state, action, b.outcomes)?;
                        for (i, &outcome) in b.outcomes[..dist.len].iter().enumerate() {
                            if !result.admit(budget, true) {
                                break 'search;
                            }
                            match model.apply_chance_outcome(state, action, outcome.key, next)? {
                                StepKind::Terminal => {}
                                StepKind::ContinueActor => result.status = SearchStatus::Incomplete,
                                StepKind::Chance | StepKind::OpponentReply => {
                                    return Err(SearchError::InvalidInput);
                                }
                            }
                            pending[i] = dist.add(outcome, model.evaluate(next));
                        }
                        (dist.score(), dist.len)
                    }
                    StepKind::OpponentReply => return Err(SearchError::InvalidInput),
                    _ => (model.evaluate(next), 0),
                };
                candidate[ply] = PvStep {
                    action,
                    resulting_score: score,
                    step_kind: kind,
                };
                let len = ply + 1;
                if kind != StepKind::ContinueActor || len == d {
                    if kind == StepKind::ContinueActor {
                        result.status = SearchStatus::Incomplete;
                    }
                    if best_len == 0
                        || better(
                            score,
                            &candidate[..len],
                            result.best_score,
                            &best[..best_len],
                        )
                    {
                        best_len = len;
                        best[..len].copy_from_slice(&candidate[..len]);
                        branches = records;
                        saved[..records].copy_from_slice(&pending[..records]);
                        result.best_score = score;
                    }
                    continue;
                }
                // Move only indices when ranking. Reuse the evicted snapshot slot.
                let frontier = &mut b.entries[target..target + w];
                let pos = frontier[..kept].partition_point(|e| {
                    let start = e.slot * d;
                    better(
                        e.score,
                        &paths[start..start + len],
                        score,
                        &candidate[..len],
                    )
                });
                let slot = if kept == w {
                    result.status = SearchStatus::Incomplete;
                    if pos == w {
                        continue;
                    }
                    frontier[w - 1].slot
                } else {
                    kept += 1;
                    target + kept - 1
                };
                frontier[pos..kept].rotate_right(1);
                frontier[pos] = BeamEntry { score, slot };
                core::mem::swap(&mut frontiers[slot], next);
                paths[slot * d..slot * d + len].copy_from_slice(&candidate[..len]);
            }
        }
        if kept == 0 {
            break;
        }
        count = kept;
    }
    if best_len == 0 {
        result.best_score = model.evaluate(root);
    } else {
        result.best_action = Some(best[0].action);
        for step in &mut best[..best_len] {
            step.resulting_score = result.best_score;
        }
        pv.write(&best[..best_len], &saved[..branches]);
    }
    Ok(result)
}
