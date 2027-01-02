use crate::model::*;

/// Number of elements required in each [TreeSearchBuffers] slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeSearchRequirements {
    /// Child snapshots. The root is borrowed separately.
    pub states: usize,
    /// Decision and leaf frames.
    pub frames: usize,
    /// Per-ply ranked candidate storage.
    pub actions: usize,
    /// Per-ply distributions.
    pub outcomes: usize,
    /// Scratch variation rows independent of output capacity.
    pub paths: usize,
    /// Pending and selected outcome records.
    pub breakdowns: usize,
}
impl TreeSearchRequirements {
    /// Reserve room for `chance_width` outcomes per action, independent of work budgets.
    pub fn new(budget: SearchBudget, chance_width: usize) -> Result<Self, SearchError> {
        budget.validate()?;
        let d = usize::from(budget.max_depth);
        let outcomes = d
            .checked_mul(chance_width)
            .ok_or(SearchError::CapacityExceeded)?;
        Ok(Self {
            states: d,
            frames: d + 1,
            actions: d * usize::from(budget.max_actions_per_node),
            outcomes,
            paths: d * d,
            breakdowns: outcomes
                .checked_mul(2)
                .ok_or(SearchError::CapacityExceeded)?,
        })
    }
}

/// One opaque iterative DFS frame. Initialize with [Default].
#[derive(Clone, Copy, Debug, Default)]
pub struct TreeFrame {
    min: bool,
    alpha: SearchScore,
    beta: SearchScore,
    count: usize,
    cursor: usize,
    kind: StepKind,
    dist: Distribution,
    branch: usize,
    score: SearchScore,
    path_len: usize,
    breakdown_len: usize,
}
impl TreeFrame {
    fn consider(&mut self, score: SearchScore) -> bool {
        self.cursor += 1;
        let improves = if self.min {
            score < self.score
        } else {
            score > self.score
        };
        if self.path_len != 0 && !improves {
            return false;
        }
        self.score = score;
        if self.min {
            self.beta = self.beta.min(score);
        } else {
            self.alpha = self.alpha.max(score);
        }
        if self.alpha >= self.beta {
            self.cursor = self.count;
        }
        true
    }
}

/// Reusable DFS scratch. See [TreeSearchRequirements] for element counts.
#[derive(Debug)]
pub struct TreeSearchBuffers<'s, M: TacticalSearchModel> {
    /// Initialized writable child states.
    pub states: &'s mut [M::State],
    /// Explicit stack.
    pub frames: &'s mut [TreeFrame],
    /// Candidate rows.
    pub actions: &'s mut [RankedAction<M::Action>],
    /// The engine uses `outcomes.len() / max_depth` slots per distribution.
    pub outcomes: &'s mut [ChanceOutcome<M::ChanceKey>],
    /// Principal variation scratch.
    pub paths: &'s mut [PvStep<M::Action>],
    /// Distribution diagnostics scratch.
    pub breakdowns: &'s mut [ChanceBreakdown<M::ChanceKey>],
}

/// Iterative minimax and expectimax. Equal scores keep the first canonical action.
/// Each outcome starts with a fresh alpha-beta window. Only complete distributions
/// are backed up, using floor division of the i128 weighted sum. The line follows
/// the greatest key after a chance move and reports all branches of its first roll.
///
/// A nonterminal depth cutoff evaluates the horizon and marks the result incomplete.
/// Running out of nodes or outcomes discards the in-flight root action entirely.
pub fn tree_search_into<M: TacticalSearchModel>(
    model: &M,
    root: &M::State,
    budget: SearchBudget,
    b: &mut TreeSearchBuffers<'_, M>,
    pv: &mut PvLine<'_, M::Action, M::ChanceKey>,
) -> Result<SearchResult<M::Action>, SearchError> {
    let d = usize::from(budget.max_depth);
    let a = usize::from(budget.max_actions_per_node);
    let c = b
        .outcomes
        .len()
        .checked_div(d)
        .ok_or(SearchError::InvalidBudget)?;
    let r = TreeSearchRequirements::new(budget, c)?;
    if b.states.len() < r.states
        || b.frames.len() < r.frames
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
    let (selected, pending) = b.breakdowns.split_at_mut(r.outcomes);
    let mut ply = 0;
    b.frames[0] = TreeFrame {
        alpha: SearchScore::MIN,
        beta: SearchScore::MAX,
        count: generate(model, root, 0, &mut b.actions[..a])?,
        ..TreeFrame::default()
    };
    loop {
        let frame = &mut b.frames[ply];
        if frame.cursor == frame.count {
            if ply == 0 {
                break;
            }
            // Return one finished child to its parent. A pending chance action
            // stays at the same cursor until the last outcome has returned.
            let child = *frame;
            ply -= 1;
            let parent = &mut b.frames[ply];
            let action = b.actions[ply * a + parent.cursor].action;
            let chance = parent.kind == StepKind::Chance;
            let score = if chance {
                let i = ply * c + parent.branch;
                pending[i] = parent.dist.add(b.outcomes[i], child.score);
                parent.branch += 1;
                if parent.branch < parent.dist.len {
                    continue;
                }
                parent.branch = 0;
                parent.dist.score()
            } else {
                child.score
            };
            if parent.consider(score) {
                let row = ply * d;
                parent.path_len = 1 + child.path_len;
                b.paths[row] = PvStep {
                    action,
                    resulting_score: score,
                    step_kind: parent.kind,
                };
                b.paths
                    .copy_within(row + d..row + d + child.path_len, row + 1);
                let start = ply * c;
                parent.breakdown_len = if chance {
                    let range = start..start + parent.dist.len;
                    selected[range.clone()].copy_from_slice(&pending[range]);
                    parent.dist.len
                } else {
                    selected.copy_within(start + c..start + c + child.breakdown_len, start);
                    child.breakdown_len
                };
            }
            continue;
        }
        let (before, after) = b.states.split_at_mut(ply);
        let state = before.last().unwrap_or(root);
        let next = &mut after[0];
        let action = b.actions[ply * a + frame.cursor].action;
        if frame.branch == 0 {
            if !result.admit(budget, false) {
                break;
            }
            frame.kind = model.apply_action(state, action, next)?;
            if frame.kind == StepKind::Chance {
                if !result.available(budget, true) {
                    break;
                }
                frame.dist = Distribution::generate(
                    model,
                    state,
                    action,
                    &mut b.outcomes[ply * c..(ply + 1) * c],
                )?;
            }
        }
        let (kind, alpha, beta) = if frame.kind == StepKind::Chance {
            if !result.admit(budget, true) {
                break;
            }
            let key = b.outcomes[ply * c + frame.branch].key;
            let kind = model.apply_chance_outcome(state, action, key, next)?;
            if kind == StepKind::Chance {
                return Err(SearchError::InvalidInput);
            }
            (kind, SearchScore::MIN, SearchScore::MAX)
        } else {
            (frame.kind, frame.alpha, frame.beta)
        };
        ply += 1;
        let mut child = TreeFrame {
            alpha,
            beta,
            min: kind == StepKind::OpponentReply,
            ..TreeFrame::default()
        };
        if kind != StepKind::Terminal {
            if ply == d {
                result.status = SearchStatus::Incomplete;
            } else {
                child.count = generate(model, next, ply, &mut b.actions[ply * a..(ply + 1) * a])?;
            }
        }
        if child.count == 0 {
            child.score = model.evaluate(next);
        }
        b.frames[ply] = child;
    }
    let root_frame = b.frames[0];
    if root_frame.path_len == 0 {
        result.best_score = model.evaluate(root);
    } else {
        result.best_score = root_frame.score;
        result.best_action = Some(b.paths[0].action);
        pv.write(
            &b.paths[..root_frame.path_len],
            &selected[..root_frame.breakdown_len],
        );
    }
    Ok(result)
}
