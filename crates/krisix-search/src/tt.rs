use crate::SearchScore;

/// Relation of the backed-up score to the true minimax value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtBound {
    /// The stored value is exact.
    Exact,
    /// The value is at least the stored score.
    Lower,
    /// The value is at most the stored score.
    Upper,
}

/// Player controlling a cached decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtNodeKind {
    /// Maximizes root utility.
    Max,
    /// Minimizes root utility.
    Min,
}

/// One direct-mapped slot. Initialize caller storage with [Self::EMPTY].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TtEntry<K> {
    /// Full state identity. Empty slots need no sentinel or Default bound on K.
    pub key: Option<K>,
    /// Host hash used only to select the slot.
    pub hash: u64,
    /// Remaining action plies at entry.
    pub depth_remaining: u8,
    /// Player at this decision.
    pub kind: TtNodeKind,
    /// Classification against the original window.
    pub bound: TtBound,
    /// Backed-up score in root units.
    pub score: SearchScore,
    /// Whether a completed decision has populated this slot.
    pub occupied: bool,
    pub(crate) work: SubtreeWork,
}
impl<K> TtEntry<K> {
    /// Vacant slot for any key type.
    pub const EMPTY: Self = Self {
        key: None,
        hash: 0,
        depth_remaining: 0,
        kind: TtNodeKind::Max,
        bound: TtBound::Exact,
        score: SearchScore::ZERO,
        occupied: false,
        work: SubtreeWork::EMPTY,
    };

    pub(crate) fn cannot_improve(&self, minimizing: bool, best: SearchScore) -> bool {
        if minimizing {
            matches!(self.bound, TtBound::Exact | TtBound::Lower) && self.score >= best
        } else {
            matches!(self.bound, TtBound::Exact | TtBound::Upper) && self.score <= best
        }
    }
}
impl<K> Default for TtEntry<K> {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// Per-invocation transposition diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TtStats {
    /// Keyed decisions looked up.
    pub probes: u32,
    /// Occupied slots matching key, player and remaining depth.
    pub hits: u32,
    /// Non-improving candidates skipped.
    pub cutoffs: u32,
    /// Completed decisions written, including replacements.
    pub stores: u32,
}

// A different alpha-beta window can change the number of visited descendants.
// Record the inclusive ranges that reproduce every cutoff and continuation so
// a hit can debit exactly the same logical budgets as an uncached traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SubtreeWork {
    pub nodes: u32,
    pub outcomes: u32,
    alpha_min: SearchScore,
    alpha_max: SearchScore,
    beta_min: SearchScore,
    beta_max: SearchScore,
}
impl Default for SubtreeWork {
    fn default() -> Self {
        Self::EMPTY
    }
}
impl SubtreeWork {
    const EMPTY: Self = Self {
        nodes: 0,
        outcomes: 0,
        alpha_min: SearchScore::MIN,
        alpha_max: SearchScore::MAX,
        beta_min: SearchScore::MIN,
        beta_max: SearchScore::MAX,
    };

    pub fn applies(self, alpha: SearchScore, beta: SearchScore) -> bool {
        (self.alpha_min..=self.alpha_max).contains(&alpha)
            && (self.beta_min..=self.beta_max).contains(&beta)
    }

    // Called only if siblings remain. A Min node stops at score <= alpha,
    // a Max node at score >= beta. Strict continuations cannot overflow here.
    pub fn decision(&mut self, min: bool, score: SearchScore, stop: bool) {
        match (min, stop) {
            (true, true) => self.alpha_min = self.alpha_min.max(score),
            (true, false) => self.alpha_max = self.alpha_max.min(SearchScore(score.0 - 1)),
            (false, true) => self.beta_max = self.beta_max.min(score),
            (false, false) => self.beta_min = self.beta_min.max(SearchScore(score.0 + 1)),
        }
    }

    pub fn add_child(&mut self, child: Self, chance: bool, incumbent: Option<(bool, SearchScore)>) {
        self.nodes += child.nodes + 1;
        self.outcomes += child.outcomes + u32::from(chance);
        if chance {
            // Each outcome starts with a fresh window.
            return;
        }
        // Max passes max(alpha, incumbent), Min passes min(beta, incumbent).
        // A constraint already satisfied by the incumbent is independent of input.
        if !matches!(incumbent, Some((false, best)) if best >= child.alpha_min) {
            self.alpha_min = self.alpha_min.max(child.alpha_min);
        }
        if !matches!(incumbent, Some((true, best)) if best <= child.beta_max) {
            self.beta_max = self.beta_max.min(child.beta_max);
        }
        self.alpha_max = self.alpha_max.min(child.alpha_max);
        self.beta_min = self.beta_min.max(child.beta_min);
    }
}
