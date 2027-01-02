use crate::prelude::*;
use krisix::prelude::{DeterministicFpGuard, UtilityValue};

#[test]
fn signed_floor_conversion_saturates_and_flushes_only_subnormals() {
    let _guard = DeterministicFpGuard::enter();
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            SearchScore::from_f32_scaled(v, 1),
            Err(SearchError::InvalidInput)
        );
    }
    for (v, s, want) in [
        (-0.0, 1, 0),
        (-f32::from_bits(1), 1, 0),
        (-f32::MIN_POSITIVE, 1, -1),
        (-1.25, 2, -3),
        (1.25, 2, 2),
        (f32::MAX, -2, i64::MIN),
    ] {
        assert_eq!(SearchScore::from_f32_scaled(v, s), Ok(SearchScore(want)));
    }
    assert_eq!(
        SearchScore::from_utility(UtilityValue::MAX, 2),
        SearchScore::MAX
    );
    assert_eq!(
        SearchScore::from_utility(UtilityValue::ONE, 100),
        SearchScore(100)
    );
    assert_eq!(-SearchScore::NEG_INF.0, SearchScore::POS_INF.0);
}
const BUDGET: SearchBudget = SearchBudget {
    max_depth: 1,
    max_actions_per_node: 1,
    max_nodes: 4,
    max_chance_expansions: 2,
    beam_width: 1,
};

#[test]
fn invalid_limits_and_storage_overflow_are_typed() {
    for bad in [
        SearchBudget {
            max_depth: 0,
            ..BUDGET
        },
        SearchBudget {
            max_actions_per_node: 0,
            ..BUDGET
        },
        SearchBudget {
            beam_width: 0,
            ..BUDGET
        },
    ] {
        assert_eq!(
            TreeSearchRequirements::new(bad, 0),
            Err(SearchError::InvalidBudget)
        );
        assert_eq!(
            BeamSearchRequirements::new(bad, 0),
            Err(SearchError::InvalidBudget)
        );
    }
    assert_eq!(
        TreeSearchRequirements::new(BUDGET, usize::MAX),
        Err(SearchError::CapacityExceeded)
    );
    assert_eq!(
        BeamSearchRequirements::new(BUDGET, usize::MAX),
        Err(SearchError::CapacityExceeded)
    );
}

struct Roll(&'static [(u8, u32)]);
impl TacticalSearchModel for Roll {
    type State = u8;
    type Action = ();
    type ChanceKey = u8;
    fn generate_actions(
        &self,
        _: &u8,
        _: u8,
        out: &mut [RankedAction<()>],
    ) -> Result<usize, SearchError> {
        out[0] = RankedAction::default();
        Ok(1)
    }
    fn apply_action(&self, _: &u8, _: (), _: &mut u8) -> Result<StepKind, SearchError> {
        Ok(StepKind::Chance)
    }
    fn generate_chance_outcomes(
        &self,
        _: &u8,
        _: (),
        out: &mut [ChanceOutcome<u8>],
    ) -> Result<usize, SearchError> {
        for (o, &(key, weight)) in out.iter_mut().zip(self.0) {
            *o = ChanceOutcome { key, weight };
        }
        Ok(self.0.len())
    }
    fn apply_chance_outcome(
        &self,
        _: &u8,
        _: (),
        outcome: u8,
        next: &mut u8,
    ) -> Result<StepKind, SearchError> {
        *next = outcome;
        Ok(StepKind::Terminal)
    }
    fn evaluate(&self, state: &u8) -> SearchScore {
        SearchScore(i64::from(*state))
    }
}
#[test]
fn borrowed_engines_validate_full_distribution_and_reuse_scratch() {
    let mut tree = TreeSearchBuffers::<Roll> {
        states: &mut [0],
        frames: &mut [TreeFrame::default(); 2],
        actions: &mut [RankedAction::default()],
        outcomes: &mut [ChanceOutcome::default(); 2],
        paths: &mut [PvStep::default()],
        breakdowns: &mut [ChanceBreakdown::default(); 4],
    };
    let mut beam = BeamSearchBuffers::<Roll> {
        states: &mut [0; 3],
        entries: &mut [BeamEntry::default(); 2],
        actions: &mut [RankedAction::default()],
        outcomes: &mut [ChanceOutcome::default(); 2],
        paths: &mut [PvStep::default(); 4],
        breakdowns: &mut [ChanceBreakdown::default(); 4],
    };
    let mut steps = [PvStep::default()];
    let mut chance = [ChanceBreakdown::default(); 2];
    let mut pv = PvLine::new(&mut steps, &mut chance);
    for (model, error) in [
        (Roll(&[]), SearchError::InvalidChanceWeights),
        (Roll(&[(1, 1), (2, 0)]), SearchError::InvalidChanceWeights),
        (Roll(&[(1, 2), (1, 1)]), SearchError::InvalidInput),
        (
            Roll(&[(1, 1), (2, 1), (3, 1)]),
            SearchError::CapacityExceeded,
        ),
    ] {
        assert_eq!(
            tree_search_into(&model, &0, BUDGET, &mut tree, &mut pv),
            Err(error)
        );
        assert_eq!(
            beam_search_into(&model, &0, BUDGET, &mut beam, &mut pv),
            Err(error)
        );
    }
    for _ in 0..3 {
        let good = Roll(&[(5, 1), (1, 3)]);
        let result = tree_search_into(&good, &0, BUDGET, &mut tree, &mut pv).unwrap();
        assert_eq!(result.best_score, SearchScore(2));
        assert_eq!(result.status, SearchStatus::Complete);
        assert_eq!(pv.chance()[0].key, 1);
        assert_eq!(
            beam_search_into(&good, &0, BUDGET, &mut beam, &mut pv),
            Ok(result)
        );
        assert_eq!(pv.chance().len(), 2);
        let stopped = SearchBudget {
            max_chance_expansions: 0,
            ..BUDGET
        };
        let result = tree_search_into(&good, &0, stopped, &mut tree, &mut pv).unwrap();
        assert_eq!(result.status, SearchStatus::Incomplete);
        assert_eq!(result.best_action, None);
        assert_eq!(
            beam_search_into(&good, &0, stopped, &mut beam, &mut pv),
            Ok(result)
        );
        assert!(pv.chance().is_empty() && pv.steps().is_empty());
    }
    tree.frames = &mut [];
    beam.entries = &mut [];
    assert_eq!(
        tree_search_into(&Roll(&[]), &0, BUDGET, &mut tree, &mut pv),
        Err(SearchError::CapacityExceeded)
    );
    assert_eq!(
        beam_search_into(&Roll(&[]), &0, BUDGET, &mut beam, &mut pv),
        Err(SearchError::CapacityExceeded)
    );
}

#[test]
fn borrowed_table_accepts_non_default_keys_and_clears_between_calls() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Key(u8);
    let model = Roll(&[(5, 1), (1, 3)]);
    type Model = dyn TacticalSearchModel<State = u8, Action = (), ChanceKey = u8>;
    let model: &Model = &model;
    let mut tree = TreeSearchBuffers::<Model> {
        states: &mut [0],
        frames: &mut [TreeFrame::default(); 2],
        actions: &mut [RankedAction::default()],
        outcomes: &mut [ChanceOutcome::default(); 2],
        paths: &mut [PvStep::default()],
        breakdowns: &mut [ChanceBreakdown::default(); 4],
    };
    let mut slots = [TtEntry::<Key>::EMPTY; 4];
    let mut steps = [PvStep::default()];
    let mut chance = [ChanceBreakdown::default(); 2];
    let mut pv = PvLine::new(&mut steps, &mut chance);
    let mut search = |kind, len, budget| {
        tree_search_with_tt_into(
            model,
            &3,
            kind,
            budget,
            |s| Some((Key(*s), u64::from(*s))),
            &mut slots[..len],
            &mut tree,
            &mut pv,
        )
    };
    for len in [0, 3] {
        assert_eq!(
            search(StepKind::ContinueActor, len, BUDGET),
            Err(SearchError::InvalidBudget)
        );
    }
    assert_eq!(
        search(StepKind::Chance, 4, BUDGET),
        Err(SearchError::InvalidInput)
    );
    let r = search(StepKind::OpponentReply, 4, BUDGET).unwrap();
    assert_eq!(
        r.tt_stats,
        TtStats {
            stores: 1,
            ..TtStats::default()
        }
    );
    assert_eq!(r.best_score, SearchScore(2));
    assert_eq!(pv.chance().len(), 2);
    assert_eq!(slots[3].kind, TtNodeKind::Min);
    assert_eq!(slots[3].key, Some(Key(3)));
    assert_eq!(slots[3].bound, TtBound::Exact);
    let stopped = tree_search_with_tt_into(
        model,
        &3,
        StepKind::ContinueActor,
        SearchBudget {
            max_nodes: 0,
            ..BUDGET
        },
        |_| None,
        &mut slots,
        &mut tree,
        &mut pv,
    )
    .unwrap();
    assert_eq!(stopped.status, SearchStatus::Incomplete);
    assert_eq!(slots, [TtEntry::EMPTY; 4]);
    assert!(pv.steps().is_empty() && pv.chance().is_empty());
}
