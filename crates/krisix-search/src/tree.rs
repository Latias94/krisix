use crate::{model::*, tt::*};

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
    node: Option<TtNodeKind>,
    orig_alpha: SearchScore,
    orig_beta: SearchScore,
    horizon_truncated: bool,
    work: SubtreeWork,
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
    fn enter(kind: StepKind, alpha: SearchScore, beta: SearchScore) -> Self {
        Self {
            node: match kind {
                StepKind::ContinueActor => Some(TtNodeKind::Max),
                StepKind::OpponentReply => Some(TtNodeKind::Min),
                _ => None,
            },
            alpha,
            beta,
            orig_alpha: alpha,
            orig_beta: beta,
            ..Self::default()
        }
    }

    fn minimizing(&self) -> bool {
        self.node == Some(TtNodeKind::Min)
    }

    fn account(&mut self, child: SubtreeWork) {
        let incumbent = (self.path_len != 0).then_some((self.minimizing(), self.score));
        self.work
            .add_child(child, self.kind == StepKind::Chance, incumbent);
    }

    fn entry<K>(&self, key: K, hash: u64, kind: TtNodeKind, depth_remaining: u8) -> TtEntry<K> {
        let bound = if self.score <= self.orig_alpha {
            TtBound::Upper
        } else if self.score >= self.orig_beta {
            TtBound::Lower
        } else {
            TtBound::Exact
        };
        TtEntry {
            key: Some(key),
            hash,
            depth_remaining,
            kind,
            bound,
            score: self.score,
            occupied: true,
            work: self.work,
        }
    }

    fn try_cutoff<A, K>(
        &mut self,
        entry: &TtEntry<K>,
        budget: &mut SearchBudget,
        result: &mut SearchResult<A>,
    ) -> bool {
        if (entry.work.nodes == 0 && entry.work.outcomes == 0)
            || self.kind == StepKind::Chance
            || self.path_len == 0
            || !entry.cannot_improve(self.minimizing(), self.score)
            || !entry.work.applies(self.alpha, self.beta)
            || entry.work.nodes > budget.max_nodes - result.nodes
            || entry.work.outcomes > budget.max_chance_expansions - result.chance_expansions
        {
            return false;
        }
        // The action has been admitted. Reserve its descendants' work without
        // replacing the incumbent, its line or its breakdown.
        budget.max_nodes -= entry.work.nodes;
        budget.max_chance_expansions -= entry.work.outcomes;
        self.account(entry.work);
        self.cursor += 1;
        result.tt_stats.cutoffs += 1;
        true
    }

    fn consider(&mut self, score: SearchScore, cached: bool) -> bool {
        self.cursor += 1;
        let improves = if self.minimizing() {
            score < self.score
        } else {
            score > self.score
        };
        if self.path_len != 0 && !improves {
            return false;
        }
        self.score = score;
        if self.minimizing() {
            self.beta = self.beta.min(score);
        } else {
            self.alpha = self.alpha.max(score);
        }
        if cached && self.cursor < self.count {
            self.work
                .decision(self.minimizing(), score, self.alpha >= self.beta);
        }
        if self.alpha >= self.beta {
            self.cursor = self.count;
        }
        true
    }
}

/// Reusable DFS scratch. See [TreeSearchRequirements] for element counts.
#[derive(Debug)]
pub struct TreeSearchBuffers<'s, M: TacticalSearchModel + ?Sized> {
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
    search(
        model,
        root,
        StepKind::ContinueActor,
        budget,
        |_| None::<((), u64)>,
        &mut [],
        b,
        pv,
    )
}

/// Search with a per-call direct-mapped transposition table. Pass
/// [StepKind::ContinueActor] for the usual maximizing root or [StepKind::OpponentReply]
/// to minimize. A terminal root evaluates immediately. A chance root is invalid.
///
/// Provide a nonempty power-of-two slice, cleared on entry. Equal keys must imply
/// identical future transitions, generation and evaluation at the same ply and
/// player. The hash only selects a slot. Return None to omit a state. Keep the
/// callback pure as it may run both on entry and on completion.
///
/// Only proven non-improving alternatives can be skipped. Skipped work still
/// consumes its logical budget, while the result counts actual visits.
#[allow(clippy::too_many_arguments)]
pub fn tree_search_with_tt_into<M, K>(
    model: &M,
    root: &M::State,
    root_kind: StepKind,
    budget: SearchBudget,
    key_fn: impl Fn(&M::State) -> Option<(K, u64)>,
    tt: &mut [TtEntry<K>],
    buffers: &mut TreeSearchBuffers<'_, M>,
    pv: &mut PvLine<'_, M::Action, M::ChanceKey>,
) -> Result<SearchResult<M::Action>, SearchError>
where
    M: TacticalSearchModel + ?Sized,
    K: Copy + Eq,
{
    if !tt.len().is_power_of_two() {
        return Err(SearchError::InvalidBudget);
    }
    tt.fill(TtEntry::EMPTY);
    if root_kind == StepKind::Chance {
        return Err(SearchError::InvalidInput);
    }
    search(model, root, root_kind, budget, key_fn, tt, buffers, pv)
}

#[allow(clippy::too_many_arguments)]
fn search<M: TacticalSearchModel + ?Sized, K: Copy + Eq>(
    model: &M,
    root: &M::State,
    root_kind: StepKind,
    mut budget: SearchBudget,
    key_fn: impl Fn(&M::State) -> Option<(K, u64)>,
    tt: &mut [TtEntry<K>],
    b: &mut TreeSearchBuffers<'_, M>,
    pv: &mut PvLine<'_, M::Action, M::ChanceKey>,
) -> Result<SearchResult<M::Action>, SearchError> {
    let cached = !tt.is_empty();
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
    if !result.admit(budget, false) || root_kind == StepKind::Terminal {
        result.best_score = model.evaluate(root);
        return Ok(result);
    }
    let (selected, pending) = b.breakdowns.split_at_mut(r.outcomes);
    let mut ply = 0;
    b.frames[0] = TreeFrame::enter(root_kind, SearchScore::MIN, SearchScore::MAX);
    b.frames[0].count = generate(model, root, 0, &mut b.actions[..a])?;
    if b.frames[0].count == 0 {
        b.frames[0].score = model.evaluate(root);
    }
    loop {
        let frame = &mut b.frames[ply];
        if frame.cursor == frame.count {
            // Exhaustion breaks the DFS immediately, so interrupted frames and
            // partial distributions can never reach this publication point.
            if cached
                && !frame.horizon_truncated
                && let Some(kind) = frame.node
                && let Some((key, hash)) = key_fn(b.states[..ply].last().unwrap_or(root))
            {
                tt[(hash as usize) & (tt.len() - 1)] =
                    frame.entry(key, hash, kind, (d - ply) as u8);
                result.tt_stats.stores += 1;
            }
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
            if cached {
                parent.horizon_truncated |= child.horizon_truncated;
                parent.account(child.work);
            }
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
            if cached && chance {
                parent.work.nodes += 1; // The action itself, once per distribution.
            }
            if parent.consider(score, cached) {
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
        let mut child = TreeFrame::enter(kind, alpha, beta);
        if cached
            && ply + 1 < d
            && let Some(node) = child.node
            && let Some((key, hash)) = key_fn(next)
        {
            result.tt_stats.probes += 1;
            let entry = &tt[(hash as usize) & (tt.len() - 1)];
            if entry.occupied
                && entry.key == Some(key)
                && entry.kind == node
                && usize::from(entry.depth_remaining) == d - ply - 1
            {
                result.tt_stats.hits += 1;
                if ply != 0 && frame.try_cutoff(entry, &mut budget, &mut result) {
                    continue;
                }
            }
        }
        ply += 1;
        if kind != StepKind::Terminal {
            if ply == d {
                child.horizon_truncated = true;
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
        result.best_score = if root_frame.count == 0 {
            root_frame.score
        } else {
            model.evaluate(root)
        };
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
