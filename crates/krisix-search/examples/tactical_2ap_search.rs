//! Two action points, one flammable tile and an enemy guarding the flank.
#![forbid(unsafe_code)]
use krisix_search::prelude::*;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Move {
    #[default]
    DirectSlash,
    PourOil,
    FireArrow,
    ExposedFlank,
    Hold,
    Counter,
}
#[derive(Clone, Copy, Debug, Default)]
struct Turn {
    ap: u8,
    oil: bool,
    exposed: bool,
    utility: i64,
}
struct Encounter;
impl TacticalSearchModel for Encounter {
    type State = Turn;
    type Action = Move;
    type ChanceKey = bool;
    fn generate_actions(
        &self,
        state: &Turn,
        _: u8,
        out: &mut [RankedAction<Move>],
    ) -> Result<usize, SearchError> {
        use Move::*;
        let moves: &[(Move, i64)] = match (state.ap, state.oil, state.exposed) {
            (_, _, true) => &[(Hold, 0), (Counter, 100)],
            (2, _, _) => &[(DirectSlash, 40), (PourOil, 5)],
            (1, true, _) => &[(DirectSlash, 40), (FireArrow, 90)],
            (1, false, _) => &[(DirectSlash, 40), (ExposedFlank, 110)],
            _ => &[],
        };
        if moves.len() > out.len() {
            return Err(SearchError::CapacityExceeded);
        }
        for (slot, &(action, prior)) in out.iter_mut().zip(moves) {
            *slot = RankedAction {
                action,
                prior: SearchScore(prior),
            };
        }
        Ok(moves.len())
    }
    fn apply_action(
        &self,
        state: &Turn,
        action: Move,
        next: &mut Turn,
    ) -> Result<StepKind, SearchError> {
        use Move::*;
        *next = *state;
        match action {
            DirectSlash => next.utility += 40,
            PourOil => {
                next.oil = true;
                next.utility += 5;
            }
            FireArrow => return Ok(StepKind::Chance),
            ExposedFlank => {
                next.utility += 110;
                next.exposed = true;
            }
            Hold => return Ok(StepKind::Terminal),
            Counter => {
                next.utility -= 100;
                return Ok(StepKind::Terminal);
            }
        }
        next.ap -= 1;
        Ok(if next.exposed {
            StepKind::OpponentReply
        } else if next.ap > 0 {
            StepKind::ContinueActor
        } else {
            StepKind::Terminal
        })
    }
    fn generate_chance_outcomes(
        &self,
        _: &Turn,
        _: Move,
        out: &mut [ChanceOutcome<bool>],
    ) -> Result<usize, SearchError> {
        let slots = out.get_mut(..2).ok_or(SearchError::CapacityExceeded)?;
        slots.copy_from_slice(&[
            ChanceOutcome {
                key: true,
                weight: 3,
            },
            ChanceOutcome {
                key: false,
                weight: 1,
            },
        ]);
        Ok(2)
    }
    fn apply_chance_outcome(
        &self,
        state: &Turn,
        _: Move,
        hit: bool,
        next: &mut Turn,
    ) -> Result<StepKind, SearchError> {
        *next = *state;
        next.ap -= 1;
        if hit {
            next.utility += 120;
        }
        Ok(StepKind::Terminal)
    }
    fn evaluate(&self, state: &Turn) -> SearchScore {
        SearchScore(state.utility)
    }
}
fn main() -> Result<(), SearchError> {
    let budget = SearchBudget {
        max_depth: 3,
        max_actions_per_node: 2,
        max_nodes: 32,
        max_chance_expansions: 2,
        beam_width: 2,
    };
    let root = Turn {
        ap: 2,
        ..Turn::default()
    };
    let mut engine =
        TreeSearchEngine::<Encounter>::new(budget, 2, Turn::default, Move::DirectSlash, false)?;
    let mut steps = [PvStep::default(); 3];
    let mut chance = [ChanceBreakdown::default(); 2];
    let mut pv = PvLine::new(&mut steps, &mut chance);
    let result = tree_search_into(&Encounter, &root, budget, &mut engine.buffers(), &mut pv)?;
    assert_eq!(result.status, SearchStatus::Complete);
    assert_eq!(result.best_score, SearchScore(95));
    assert_eq!(result.best_action, Some(Move::PourOil));
    assert_eq!(pv.steps()[1].action, Move::FireArrow);
    println!(
        "DirectSlash gives 40 now and 80 after two slashes. ExposedFlank invites a counter (150 - 100 = 50)."
    );
    println!(
        "PourOil gives 5 now. Best line ({:?}) scores {}",
        result.status, result.best_score.0
    );
    for (i, step) in pv.steps().iter().enumerate() {
        println!(
            "AP{} {:?} -> {:?}, value {}",
            i + 1,
            step.action,
            step.step_kind,
            step.resulting_score.0
        );
    }
    for branch in pv.chance() {
        println!(
            "  {} {}/{} -> {}",
            if branch.key { "hit" } else { "miss" },
            branch.weight,
            branch.total_weight,
            branch.branch_score.0
        );
    }
    Ok(())
}
