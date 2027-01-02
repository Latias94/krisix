//! Independent exhaustive evaluation of small decision graphs, with a public API adapter.
#![forbid(unsafe_code)]

mod reference {
    use Node::*;
    use core::cmp::Reverse;

    // Edge labels are destination indices. Decision edges carry ordering priors.
    #[derive(Clone, Copy)]
    pub enum Node {
        Max(i64, &'static [(usize, i64)]),
        Min(&'static [(usize, i64)]),
        Roll(&'static [(usize, u32)]),
        Leaf(i64),
    }
    pub fn solve(graph: &[Node], index: usize) -> (Option<usize>, i64) {
        match graph[index] {
            Leaf(value) => (None, value),
            Roll(outcomes) => {
                let mut numerator = 0i128;
                let mut denominator = 0i128;
                for &(child, weight) in outcomes {
                    numerator += i128::from(solve(graph, child).1) * i128::from(weight);
                    denominator += i128::from(weight);
                }
                (None, numerator.div_euclid(denominator) as i64)
            }
            Max(_, moves) | Min(moves) => {
                let maximizing = matches!(graph[index], Max(..));
                let (action, _, value) = moves
                    .iter()
                    .map(|&(a, p)| (a, p, solve(graph, a).1))
                    .min_by_key(|&(a, p, v)| {
                        (
                            if maximizing {
                                -i128::from(v)
                            } else {
                                i128::from(v)
                            },
                            Reverse(p),
                            a,
                        )
                    })
                    .unwrap();
                (Some(action), value)
            }
        }
    }
}
use krisix_search::prelude::*;
use reference::{Node, Node::*, solve};

struct Game<'a> {
    nodes: &'a [Node],
    reverse: bool,
}
impl Game<'_> {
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
        _: &usize,
        action: usize,
        next: &mut usize,
    ) -> Result<StepKind, SearchError> {
        Ok(self.write(action, next))
    }
    fn generate_chance_outcomes(
        &self,
        state: &usize,
        action: usize,
        out: &mut [ChanceOutcome<usize>],
    ) -> Result<usize, SearchError> {
        assert!(matches!(self.nodes[*state], Max(..) | Min(_)));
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
        assert!(matches!(self.nodes[*state], Max(..) | Min(_)));
        assert!(matches!(self.nodes[action], Roll(_)));
        Ok(self.write(key, next))
    }
    fn evaluate(&self, state: &usize) -> SearchScore {
        match self.nodes[*state] {
            Max(v, _) | Leaf(v) => SearchScore(v),
            _ => panic!("unexpected horizon"),
        }
    }
}
const LIMIT: SearchBudget = SearchBudget {
    max_depth: 5,
    max_actions_per_node: 6,
    max_nodes: 512,
    max_chance_expansions: 128,
    beam_width: 3,
};
#[derive(Debug, PartialEq, Eq)]
struct Run {
    result: SearchResult<usize>,
    steps: Vec<PvStep<usize>>,
    chance: Vec<ChanceBreakdown<usize>>,
    truncated: bool,
}
fn run(nodes: &[Node], beam: bool, reverse: bool, budget: SearchBudget, cap: usize) -> Run {
    let game = Game { nodes, reverse };
    let mut steps = vec![PvStep::default(); cap];
    let mut branches = vec![ChanceBreakdown::default(); cap];
    let mut pv = PvLine::new(&mut steps, &mut branches);
    let result = if beam {
        let mut engine = BeamSearchEngine::new(budget, 4, || 0, 0, 0).unwrap();
        beam_search_into(&game, &0, budget, &mut engine.buffers(), &mut pv)
    } else {
        let mut engine = TreeSearchEngine::new(budget, 4, || 0, 0, 0).unwrap();
        tree_search_into(&game, &0, budget, &mut engine.buffers(), &mut pv)
    }
    .unwrap();
    Run {
        result,
        steps: pv.steps().to_vec(),
        chance: pv.chance().to_vec(),
        truncated: pv.truncated(),
    }
}
fn parity(graph: &[Node], beam: bool) -> Run {
    let expected = solve(graph, 0);
    let actual = run(graph, beam, false, LIMIT, 5);
    assert_eq!(actual, run(graph, beam, true, LIMIT, 5));
    assert_eq!(actual.result.status, SearchStatus::Complete);
    assert_eq!(
        (actual.result.best_action, actual.result.best_score.0),
        expected
    );
    assert!(!actual.truncated);
    actual
}
const COMBO: &[Node] = &[
    Max(0, &[(2, 5), (1, 40), (2, -1)]),
    Max(40, &[(3, 40)]),
    Max(5, &[(4, 0), (5, 1)]),
    Leaf(80),
    Roll(&[(7, 3), (6, 1)]),
    Leaf(45),
    Leaf(5),
    Leaf(125),
];
#[test]
fn low_prior_combo_beats_greedy_in_both_engines() {
    for beam in [true, false] {
        let r = parity(COMBO, beam);
        assert_eq!(r.result.best_score, SearchScore(95));
        assert_eq!(r.steps.iter().map(|s| s.action).collect::<Vec<_>>(), [2, 4]);
        assert_eq!(
            r.chance
                .iter()
                .map(|b| (b.key, b.weight, b.total_weight, b.branch_score.0))
                .collect::<Vec<_>>(),
            [(6, 1, 4, 5), (7, 3, 4, 125)]
        );
    }
    let narrow = run(
        COMBO,
        true,
        false,
        SearchBudget {
            beam_width: 1,
            ..LIMIT
        },
        5,
    );
    assert_eq!(narrow.result.status, SearchStatus::Incomplete);
    assert_eq!(narrow.result.best_action, Some(1));
}
#[test]
fn pv_prefix_never_changes_the_decision_or_work() {
    for beam in [true, false] {
        let full = parity(COMBO, beam);
        for cap in 0..2 {
            let short = run(COMBO, beam, true, LIMIT, cap);
            assert_eq!(short.result, full.result);
            assert_eq!(short.steps, full.steps[..cap]);
            assert_eq!(short.chance, full.chance[..cap]);
            assert!(short.truncated);
        }
    }
}
#[test]
fn counter_threat_prunes_only_proven_losers() {
    let graph = [
        Max(0, &[(1, 10), (2, 5)]),
        Leaf(40),
        Min(&[(3, 1), (4, 0)]),
        Leaf(-10),
        Leaf(99),
    ];
    let r = parity(&graph, false);
    assert_eq!(r.result.nodes, 4);
    assert_eq!(r.result.best_action, Some(1));
}
#[test]
fn chance_resets_window_before_opponent_reply_and_floors_negative_values() {
    // The incumbent -4 would incorrectly cut the first reply at -5 instead of -11.
    let graph = [
        Max(0, &[(1, 99), (2, 1)]),
        Leaf(-4),
        Max(0, &[(3, 1)]),
        Roll(&[(5, 3), (4, 1)]),
        Min(&[(6, 2), (7, 1)]),
        Min(&[(8, 0), (9, 1)]),
        Leaf(-5),
        Leaf(-11),
        Leaf(0),
        Leaf(6),
    ];
    let r = parity(&graph, false);
    assert_eq!(r.result.best_score, SearchScore(-3));
    assert_eq!(r.chance[0].branch_score, SearchScore(-11));
    assert_eq!(
        r.steps.iter().map(|s| s.action).collect::<Vec<_>>(),
        [2, 3, 8]
    );
}
#[test]
fn large_weights_extremes_and_nested_random_decisions() {
    let mut graph = [
        Max(0, &[(1, 1), (2, 2), (3, 3)]),
        Roll(&[(4, u32::MAX), (5, u32::MAX - 1)]),
        Min(&[(6, 1), (7, 3)]),
        Leaf(0),
        Max(0, &[(8, 0), (9, 2)]),
        Min(&[(10, 0), (11, 0)]),
        Max(0, &[(9, 1), (10, 2)]),
        Leaf(0),
        Roll(&[(10, 1), (11, 3)]),
        Leaf(0),
        Leaf(0),
        Leaf(0),
    ];
    for a in [i64::MIN, -31, -1, 0, 1, 13, i64::MAX] {
        for b in [i64::MIN, -41, 0, 20, i64::MAX] {
            for c in [i64::MIN, -9, 0, 11, i64::MAX] {
                graph[3] = Leaf(a);
                graph[7] = Leaf(b);
                graph[9] = Leaf(c);
                graph[10] = Leaf(b);
                graph[11] = Leaf(a);
                parity(&graph, false);
            }
        }
    }
    let extremes = [
        Max(0, &[(1, 0)]),
        Roll(&[(2, u32::MAX), (3, u32::MAX)]),
        Leaf(i64::MIN),
        Leaf(i64::MAX),
    ];
    let r = parity(&extremes, false);
    assert_eq!(r.result.best_score, SearchScore(-1));
    assert_eq!(r.chance[0].total_weight, 2 * u64::from(u32::MAX));
}
#[test]
fn interrupted_roll_does_not_publish_a_partial_expectation() {
    let graph = [
        Max(0, &[(1, 2), (2, 1)]),
        Leaf(10),
        Roll(&[(3, 10), (4, 1)]),
        Leaf(100),
        Leaf(-10),
    ];
    for beam in [true, false] {
        for budget in [
            SearchBudget {
                max_nodes: 4,
                ..LIMIT
            },
            SearchBudget {
                max_chance_expansions: 1,
                ..LIMIT
            },
        ] {
            let r = run(&graph, beam, true, budget, 5);
            assert_eq!(r.result.status, SearchStatus::Incomplete);
            assert_eq!(r.result.chance_expansions, 1);
            assert_eq!((r.result.best_action, r.result.best_score.0), (Some(1), 10));
            assert!(r.chance.is_empty());
            assert_eq!(r.steps.len(), 1);
        }
        let no_work = run(
            &graph,
            beam,
            false,
            SearchBudget {
                max_nodes: 0,
                ..LIMIT
            },
            5,
        );
        assert_eq!(no_work.result.status, SearchStatus::Incomplete);
        assert_eq!(no_work.result.best_action, None);
        let shallow = run(
            COMBO,
            beam,
            false,
            SearchBudget {
                max_depth: 1,
                ..LIMIT
            },
            5,
        );
        assert_eq!(shallow.result.status, SearchStatus::Incomplete);
        assert_eq!(shallow.result.best_score, SearchScore(40));
    }
}
#[test]
fn beam_ties_use_whole_path_even_when_diagnostics_are_disabled() {
    let graph = [
        Max(0, &[(2, 10), (1, 1)]),
        Max(10, &[(4, 0)]),
        Max(10, &[(3, 0)]),
        Leaf(90),
        Leaf(90),
    ];
    for width in [1, 2] {
        let r = run(
            &graph,
            true,
            false,
            SearchBudget {
                beam_width: width,
                ..LIMIT
            },
            0,
        );
        assert_eq!(r.result.best_action, Some(1));
    }
    let tied = [Max(0, &[(1, 0), (2, 2), (1, 3), (2, 1)]), Leaf(9), Leaf(9)];
    assert_eq!(parity(&tied, false).result.nodes, 3);
}

#[test]
fn iaus_top_k_keeps_positioned_targets_and_low_prior_setup() {
    use krisix::prelude::*;
    use krisix_cook::builder::{ActionDraft, BrainBuilder};
    use krisix_oracle::adapter::MapWorld;
    let _guard = DeterministicFpGuard::enter();
    let mut b = BrainBuilder::new(1, 1);
    let scope = b.add_scope("turn", None, UnhandledCompletionPolicy::Stay);
    let channel = ChannelId(0);
    let agent = AgentId(1);
    let mut world = MapWorld::default();
    let cell = CellKey {
        chunk_x: 0,
        chunk_y: 0,
        floor: 0,
        local_x: 0,
        local_y: 0,
    };
    let first = TargetKey::positioned(cell, 42);
    let second = TargetKey::positioned(CellKey { local_x: 1, ..cell }, 42);
    for name in ["slash", "oil"] {
        let action = b.add_action(
            name,
            ActionDraft::new(channel).targeted(true).consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::identity(),
            ),
        );
        b.scope_action(scope, action);
        world.set_candidates(agent, action.0, &[second, first, second]);
    }
    world.set_input(agent, first, InputKey(0), 1.0);
    world.set_input(agent, second, InputKey(0), 0.75);
    let brain = b.build().unwrap().brain;
    let weights = [UtilityValue::try_new(2.0).unwrap(), UtilityValue::ONE];
    let overlay = ActionWeightOverlay::new(&brain, &weights).unwrap();
    let entry = |id, target, p| RankedAction {
        action: (ActionId(id), target),
        prior: SearchScore(p),
    };
    let extra = [
        entry(1, first, 5),
        entry(0, second, 180),
        entry(1, first, 1),
        entry(0, first, 1),
    ];
    let seed = |scope, out: &mut [RankedAction<(ActionId, TargetKey)>]| {
        seed_actions_from_iaus_into(
            &brain,
            scope,
            channel,
            agent,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut [TargetKey::None],
            None,
            Some(&overlay),
            &mut [ScoredCandidate::default(); 2],
            100,
            &extra,
            out,
        )
    };
    let mut out = [RankedAction::default(); 3];
    assert_eq!(seed(scope.0, &mut out), Ok(3));
    assert_eq!(
        out,
        [
            entry(0, first, 200),
            entry(0, second, 180),
            entry(1, first, 5)
        ]
    );
    assert_eq!(
        seed(scope.0, &mut out[..2]),
        Err(SearchError::CapacityExceeded)
    );
    assert_eq!(
        seed(ScopeId(9), &mut out),
        Err(SearchError::Core(KrisixError::InvalidInput))
    );
}

#[test]
fn three_ply_beam_evicts_and_reuses_slots_across_both_frontiers() {
    let graph = [
        Max(0, &[(1, 9), (2, 8), (3, 7)]),
        Max(1, &[(4, 0)]),
        Max(3, &[(5, 0), (6, 0)]),
        Max(2, &[(7, 0), (8, 0)]),
        Max(0, &[(9, 0)]),
        Max(5, &[(10, 0)]),
        Max(1, &[(11, 0)]),
        Max(4, &[(12, 0)]),
        Max(6, &[(13, 0)]),
        Leaf(99),
        Leaf(20),
        Leaf(80),
        Leaf(70),
        Leaf(25),
    ];
    let budget = SearchBudget {
        beam_width: 2,
        ..LIMIT
    };
    let narrow = run(&graph, true, false, budget, 5);
    assert_eq!(narrow, run(&graph, true, true, budget, 5));
    assert_eq!(narrow.result.status, SearchStatus::Incomplete);
    assert_eq!(narrow.result.best_score, SearchScore(25));
    assert_eq!(
        narrow.steps.iter().map(|s| s.action).collect::<Vec<_>>(),
        [3, 8, 13]
    );
    let wide = run(
        &graph,
        true,
        false,
        SearchBudget {
            beam_width: 5,
            ..LIMIT
        },
        5,
    );
    assert_eq!(wide.result.status, SearchStatus::Complete);
    assert_eq!(
        (wide.result.best_action, wide.result.best_score.0),
        solve(&graph, 0)
    );
}

#[test]
fn full_u8_depth_stays_iterative_with_reused_engines() {
    let budget = SearchBudget {
        max_depth: u8::MAX,
        max_nodes: 256,
        ..LIMIT
    };
    let game = Game {
        nodes: &[Max(3, &[(0, 0)])],
        reverse: false,
    };
    let mut tree = TreeSearchEngine::new(budget, 0, || 0, 0, 0).unwrap();
    let mut beam = BeamSearchEngine::new(budget, 0, || 0, 0, 0).unwrap();
    let mut steps = [PvStep::default(); 255];
    let mut pv = PvLine::new(&mut steps, &mut []);
    for _ in 0..2 {
        let r = tree.search(&game, &0, &mut pv).unwrap();
        assert_eq!(r.status, SearchStatus::Incomplete);
        assert_eq!(r.nodes, 256);
        assert_eq!(pv.steps().len(), 255);
        assert_eq!(beam.search(&game, &0, &mut pv), Ok(r));
        assert_eq!(pv.steps().len(), 255);
    }
}
