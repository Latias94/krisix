use crate::tt::TtStats;
use core::{cmp::Ordering, fmt};
use krisix::prelude::{AgentId, KrisixError, UtilityValue};

/// Invalid input or insufficient preallocated storage. Logical exhaustion is a [SearchStatus].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchError {
    /// Invalid depth, action capacity, width or transposition table length.
    InvalidBudget,
    /// A caller buffer cannot hold the requested data.
    CapacityExceeded,
    /// Empty distribution, zero weight or weight overflow.
    InvalidChanceWeights,
    /// Invalid scalar, duplicate chance key or unsupported transition.
    InvalidInput,
    /// Core IAUS query failed.
    Core(KrisixError),
}
impl From<KrisixError> for SearchError {
    fn from(value: KrisixError) -> Self {
        Self::Core(value)
    }
}
impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidBudget => "invalid search budget",
            Self::CapacityExceeded => "search capacity exceeded",
            Self::InvalidChanceWeights => "invalid chance weights",
            Self::InvalidInput => "invalid search input",
            Self::Core(error) => return write!(f, "search core error: {error}"),
        })
    }
}
impl core::error::Error for SearchError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        if let Self::Core(error) = self {
            Some(error)
        } else {
            None
        }
    }
}

/// Signed fixed-point utility in host-defined units, always relative to the root player.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SearchScore(pub i64);
impl SearchScore {
    /// Smallest representable score.
    pub const MIN: Self = Self(i64::MIN);
    /// Largest representable score.
    pub const MAX: Self = Self(i64::MAX);
    /// Neutral utility.
    pub const ZERO: Self = Self(0);
    /// Negation-safe negative sentinel. The engine also accepts the full i64 range.
    pub const NEG_INF: Self = Self(i64::MIN + 1);
    /// Positive sentinel.
    pub const POS_INF: Self = Self::MAX;

    /// Reject nonfinite inputs, flush binary32 subnormals, multiply in binary32,
    /// round toward negative infinity and saturate to i64. Scope a
    /// `DeterministicFpGuard` on each host thread doing floating-point work.
    pub fn from_f32_scaled(value: f32, scale: i32) -> Result<Self, SearchError> {
        if !value.is_finite() {
            return Err(SearchError::InvalidInput);
        }
        Ok(Self::scaled(value, scale))
    }
    /// Convert a finite IAUS utility with the same rounding and saturation.
    pub fn from_utility(u: UtilityValue, scale: i32) -> Self {
        Self::scaled(u.get(), scale)
    }
    fn scaled(value: f32, scale: i32) -> Self {
        if value.to_bits() & 0x7f80_0000 == 0 {
            return Self::ZERO;
        }
        Self(verim::math::floor_f32(value * scale as f32) as i64)
    }
}

/// Control after one host transition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepKind {
    /// Maximize root utility with the next action.
    ContinueActor,
    /// Minimize root utility with the next action.
    OpponentReply,
    /// Resolve a distribution for this action before advancing the ply.
    Chance,
    /// Evaluate immediately.
    #[default]
    Terminal,
}

/// A move attributed to one member of an allied team. Use as the model's
/// action type to keep identical moves by different actors distinct.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActorAction<A> {
    /// Stable identity of the acting unit.
    pub actor: AgentId,
    /// The complete host move, including any target.
    pub action: A,
}

/// A legal action and its move-ordering heuristic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankedAction<A> {
    /// Stable action identity, including its target.
    pub action: A,
    /// Larger values expand first. Equal priors use ascending action order.
    pub prior: SearchScore,
}
impl<A: Ord> Ord for RankedAction<A> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .prior
            .cmp(&self.prior)
            .then_with(|| self.action.cmp(&other.action))
    }
}
impl<A: Ord> PartialOrd for RankedAction<A> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// One member of a finite distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChanceOutcome<K> {
    /// Unique key within the distribution.
    pub key: K,
    /// Positive relative frequency.
    pub weight: u32,
}
/// Logical limits for one invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchBudget {
    /// Number of actions along a path, including opponent moves.
    pub max_depth: u8,
    /// Host candidate buffer length at each decision.
    pub max_actions_per_node: u16,
    /// Count the root, each applied action and each applied chance outcome.
    pub max_nodes: u32,
    /// Maximum number of individual outcomes applied across all actions.
    pub max_chance_expansions: u32,
    /// Maximum continuing states per beam layer. Must be positive for both engines.
    pub beam_width: u16,
}
impl SearchBudget {
    pub(crate) fn validate(self) -> Result<(), SearchError> {
        if self.max_depth == 0 || self.max_actions_per_node == 0 || self.beam_width == 0 {
            return Err(SearchError::InvalidBudget);
        }
        Ok(())
    }
}
/// Whether logical limits prevented any required expansion.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchStatus {
    /// All required branches resolved, including sound minimax cutoffs.
    #[default]
    Complete,
    /// A node, depth, chance or beam limit restricted exploration.
    Incomplete,
}
/// The selected action and deterministic work counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchResult<A> {
    /// Absent if no action finished or the root had no actions.
    pub best_action: Option<A>,
    /// Backed-up value, or the root evaluation when no action finished.
    pub best_score: SearchScore,
    /// Coverage of the search.
    pub status: SearchStatus,
    /// Nodes admitted, including the root.
    pub nodes: u32,
    /// Applied chance outcomes.
    pub chance_expansions: u32,
    /// Transposition counters, all zero for searches without a table.
    pub tt_stats: TtStats,
}
impl<A> SearchResult<A> {
    pub(crate) fn new() -> Self {
        Self {
            best_action: None,
            best_score: SearchScore::ZERO,
            status: SearchStatus::Complete,
            nodes: 0,
            chance_expansions: 0,
            tt_stats: TtStats::default(),
        }
    }
    pub(crate) fn available(&mut self, budget: SearchBudget, chance: bool) -> bool {
        if self.nodes == budget.max_nodes
            || (chance && self.chance_expansions == budget.max_chance_expansions)
        {
            self.status = SearchStatus::Incomplete;
            return false;
        }
        true
    }
    pub(crate) fn admit(&mut self, budget: SearchBudget, chance: bool) -> bool {
        if !self.available(budget, chance) {
            return false;
        }
        self.nodes += 1;
        self.chance_expansions += u32::from(chance);
        true
    }
}

/// Pure host callbacks. Overwrite each output completely, even on repeated searches.
/// The engine never clones a state. Return [SearchError::CapacityExceeded] if a
/// generated set does not fit. Silently omitting candidates invalidates coverage.
pub trait TacticalSearchModel {
    /// Host simulation snapshot or scratch slot.
    type State;
    /// Stable action identity.
    type Action: Copy + Ord + fmt::Debug;
    /// Stable outcome identity.
    type ChanceKey: Copy + Ord + fmt::Debug;
    /// Fill a prefix with legal candidates at zero-based `ply` and return its length.
    fn generate_actions(
        &self,
        state: &Self::State,
        ply: u8,
        out: &mut [RankedAction<Self::Action>],
    ) -> Result<usize, SearchError>;
    /// Apply an action to `next`. For chance actions the engine ignores `next`
    /// and passes the original state and action to both chance callbacks.
    fn apply_action(
        &self,
        state: &Self::State,
        action: Self::Action,
        next: &mut Self::State,
    ) -> Result<StepKind, SearchError>;
    /// Enumerate the complete distribution, including rare outcomes.
    fn generate_chance_outcomes(
        &self,
        state: &Self::State,
        action: Self::Action,
        out: &mut [ChanceOutcome<Self::ChanceKey>],
    ) -> Result<usize, SearchError> {
        let _ = (state, action, out);
        Err(SearchError::InvalidChanceWeights)
    }
    /// Resolve an outcome into a decision or terminal state. Represent multiple
    /// random draws within one action by a joint key.
    fn apply_chance_outcome(
        &self,
        state: &Self::State,
        action: Self::Action,
        outcome: Self::ChanceKey,
        next: &mut Self::State,
    ) -> Result<StepKind, SearchError> {
        let _ = (state, action, outcome, next);
        Err(SearchError::InvalidChanceWeights)
    }
    /// Higher scores favor the root actor.
    fn evaluate(&self, state: &Self::State) -> SearchScore;
}

/// A principal variation step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PvStep<A> {
    /// Chosen move.
    pub action: A,
    /// Backed-up score of this action.
    pub resulting_score: SearchScore,
    /// Transition returned by the host for the move.
    pub step_kind: StepKind,
}
/// One exact branch of the first chance action along the selected line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChanceBreakdown<K> {
    /// Host outcome identity.
    pub key: K,
    /// Relative frequency of this outcome.
    pub weight: u32,
    /// Sum across the full distribution, even if diagnostics were truncated.
    pub total_weight: u64,
    /// Child value before weighting.
    pub branch_score: SearchScore,
}
/// Optional caller-owned diagnostics. Each output prefix truncates independently.
#[derive(Debug)]
pub struct PvLine<'s, A, K> {
    steps: &'s mut [PvStep<A>],
    chance: &'s mut [ChanceBreakdown<K>],
    len: usize,
    branches: usize,
}
impl<A: Copy, K: Copy> Default for PvLine<'_, A, K> {
    fn default() -> Self {
        Self::new(&mut [], &mut [])
    }
}
impl<'s, A: Copy, K: Copy> PvLine<'s, A, K> {
    /// Provide either or both buffers. Empty slices disable diagnostics.
    pub fn new(steps: &'s mut [PvStep<A>], chance: &'s mut [ChanceBreakdown<K>]) -> Self {
        Self {
            steps,
            chance,
            len: 0,
            branches: 0,
        }
    }
    /// Visible action prefix.
    pub fn steps(&self) -> &[PvStep<A>] {
        &self.steps[..self.len.min(self.steps.len())]
    }
    /// Visible outcomes, in ascending key order.
    pub fn chance(&self) -> &[ChanceBreakdown<K>] {
        &self.chance[..self.branches.min(self.chance.len())]
    }
    /// Whether either supplied slice omitted records.
    pub fn truncated(&self) -> bool {
        self.len > self.steps.len() || self.branches > self.chance.len()
    }
    pub(crate) fn write(&mut self, steps: &[PvStep<A>], branches: &[ChanceBreakdown<K>]) {
        self.len = steps.len();
        self.branches = branches.len();
        let n = self.steps().len();
        let k = self.chance().len();
        self.steps[..n].copy_from_slice(&steps[..n]);
        self.chance[..k].copy_from_slice(&branches[..k]);
    }
}

pub(crate) fn rank<A: Copy + Ord>(entries: &mut [RankedAction<A>]) -> usize {
    use core::cmp::Reverse;
    entries.sort_unstable_by_key(|e| (e.action, Reverse(e.prior)));
    let mut len = 0;
    for i in 0..entries.len() {
        if len == 0 || entries[len - 1].action != entries[i].action {
            entries[len] = entries[i];
            len += 1;
        }
    }
    entries[..len].sort_unstable();
    len
}
pub(crate) fn generate<M: TacticalSearchModel + ?Sized>(
    model: &M,
    state: &M::State,
    ply: usize,
    entries: &mut [RankedAction<M::Action>],
) -> Result<usize, SearchError> {
    let n = model.generate_actions(state, ply as u8, entries)?;
    Ok(rank(
        entries.get_mut(..n).ok_or(SearchError::CapacityExceeded)?,
    ))
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Distribution {
    pub len: usize,
    pub total: u64,
    sum: i128,
}
impl Distribution {
    pub fn generate<M: TacticalSearchModel + ?Sized>(
        model: &M,
        state: &M::State,
        action: M::Action,
        out: &mut [ChanceOutcome<M::ChanceKey>],
    ) -> Result<Self, SearchError> {
        let len = model.generate_chance_outcomes(state, action, out)?;
        let entries = out.get_mut(..len).ok_or(SearchError::CapacityExceeded)?;
        if len == 0 {
            return Err(SearchError::InvalidChanceWeights);
        }
        entries.sort_unstable_by_key(|o| o.key);
        let mut total = 0u64;
        let mut prev = None;
        for o in entries {
            if o.weight == 0 {
                return Err(SearchError::InvalidChanceWeights);
            }
            if prev == Some(o.key) {
                return Err(SearchError::InvalidInput);
            }
            prev = Some(o.key);
            total = total
                .checked_add(u64::from(o.weight))
                .ok_or(SearchError::InvalidChanceWeights)?;
        }
        Ok(Self { len, total, sum: 0 })
    }
    pub fn add<K>(&mut self, o: ChanceOutcome<K>, score: SearchScore) -> ChanceBreakdown<K> {
        // Every partial sum fits: i64 bounds times at most u64::MAX total weight.
        self.sum += i128::from(score.0) * i128::from(o.weight);
        ChanceBreakdown {
            key: o.key,
            weight: o.weight,
            total_weight: self.total,
            branch_score: score,
        }
    }
    pub fn score(self) -> SearchScore {
        SearchScore(self.sum.div_euclid(i128::from(self.total)) as i64)
    }
}
