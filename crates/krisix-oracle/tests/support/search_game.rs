use krisix_oracle::search_ref::{Node, Node::*};
use krisix_search::prelude::*;

pub struct Game<'a> {
    pub nodes: &'a [Node],
    pub reverse: bool,
}
impl Game<'_> {
    fn check_edge(&self, parent: usize, action: usize) {
        let (Max(_, moves) | Min(moves)) = self.nodes[parent] else {
            panic!("invalid parent {parent}")
        };
        assert!(
            moves.iter().any(|&(a, _)| a == action),
            "unexpected edge {parent} -> {action}"
        );
    }
    fn write(&self, index: usize, next: &mut usize) -> StepKind {
        *next = index;
        match self.nodes[index] {
            Max(..) => StepKind::ContinueActor,
            Min(_) => StepKind::OpponentReply,
            Roll(_) => StepKind::Chance,
            Leaf(_) => StepKind::Terminal,
        }
    }
    fn fill<T: Copy, U>(
        &self,
        items: &[T],
        out: &mut [U],
        convert: impl Fn(T) -> U,
    ) -> Result<usize, SearchError> {
        let slots = out
            .get_mut(..items.len())
            .ok_or(SearchError::CapacityExceeded)?;
        for (slot, &item) in slots.iter_mut().zip(items) {
            *slot = convert(item);
        }
        if self.reverse {
            slots.reverse();
        }
        Ok(items.len())
    }
}
impl TacticalSearchModel for Game<'_> {
    type State = usize;
    type Action = usize;
    type ChanceKey = usize;
    fn generate_actions(
        &self,
        state: &usize,
        _: u8,
        out: &mut [RankedAction<usize>],
    ) -> Result<usize, SearchError> {
        let (Max(_, moves) | Min(moves)) = self.nodes[*state] else {
            panic!("not a decision")
        };
        self.fill(moves, out, |(action, prior)| RankedAction {
            action,
            prior: SearchScore(prior),
        })
    }
    fn apply_action(
        &self,
        state: &usize,
        action: usize,
        next: &mut usize,
    ) -> Result<StepKind, SearchError> {
        self.check_edge(*state, action);
        Ok(self.write(action, next))
    }
    fn generate_chance_outcomes(
        &self,
        state: &usize,
        action: usize,
        out: &mut [ChanceOutcome<usize>],
    ) -> Result<usize, SearchError> {
        self.check_edge(*state, action);
        let Roll(items) = self.nodes[action] else {
            panic!("not a distribution")
        };
        self.fill(items, out, |(key, weight)| ChanceOutcome { key, weight })
    }
    fn apply_chance_outcome(
        &self,
        state: &usize,
        action: usize,
        key: usize,
        next: &mut usize,
    ) -> Result<StepKind, SearchError> {
        self.check_edge(*state, action);
        let Roll(items) = self.nodes[action] else {
            panic!("not a distribution")
        };
        assert!(items.iter().any(|&(k, _)| k == key));
        Ok(self.write(key, next))
    }
    fn evaluate(&self, state: &usize) -> SearchScore {
        match self.nodes[*state] {
            Max(v, _) | Leaf(v) => SearchScore(v),
            _ => panic!("unexpected horizon"),
        }
    }
}
