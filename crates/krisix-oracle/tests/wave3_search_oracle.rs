//! Independent exhaustive evaluation of small decision graphs, with a public API adapter.
#![forbid(unsafe_code)]

use krisix_oracle::search_ref::{Node, Node::*, solve};
use krisix_search::prelude::*;

#[path = "support/search_game.rs"]
mod search_game;
use search_game::Game;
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
    let seed = |scope, setup: &[_], out: &mut [RankedAction<(ActionId, TargetKey)>]| {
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
            setup,
            out,
        )
    };
    let mut out = [RankedAction::default(); 3];
    assert_eq!(seed(scope.0, &[], &mut out), Ok(2));
    assert_eq!(&out[..2], &[entry(0, first, 200), entry(0, second, 150)]);
    for prior in [1, 180] {
        assert_eq!(
            seed(scope.0, &[entry(0, second, prior)], &mut out[..2]),
            Ok(2)
        );
        assert_eq!(out[1], entry(0, second, prior.max(150)));
    }
    assert_eq!(seed(scope.0, &extra, &mut out), Ok(3));
    assert_eq!(
        out,
        [
            entry(0, first, 200),
            entry(0, second, 180),
            entry(1, first, 5)
        ]
    );
    out.fill(entry(9, first, -7));
    let before = out;
    assert_eq!(
        seed(scope.0, &extra, &mut out[..2]),
        Err(SearchError::CapacityExceeded)
    );
    assert_eq!(out, before);
    assert_eq!(
        seed(ScopeId(9), &extra, &mut out),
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

#[test]
fn beam_chance_horizon_distinguishes_actor_from_unsupported_steps() {
    let mut graph = [
        Max(0, &[(1, 0)]),
        Roll(&[(2, 1)]),
        Max(7, &[(3, 0)]),
        Leaf(99),
    ];
    let result = run(&graph, true, false, LIMIT, 4).result;
    assert_eq!(
        (result.status, result.best_score),
        (SearchStatus::Incomplete, SearchScore(7))
    );
    assert_eq!(parity(&graph, false).result.best_score, SearchScore(99));
    for unsupported in [Min(&[(3, 0)]), Roll(&[(3, 1)])] {
        let mut engine = BeamSearchEngine::new(LIMIT, 4, || 0, 0, 0).unwrap();
        graph[2] = unsupported;
        let game = Game {
            nodes: &graph,
            reverse: false,
        };
        assert_eq!(
            engine.search(&game, &0, &mut PvLine::new(&mut [], &mut [])),
            Err(SearchError::InvalidInput)
        );
    }
}

#[test]
fn chance_budget_is_shared_across_distributions() {
    let graph = [
        Max(0, &[(1, 9), (2, 1)]),
        Roll(&[(3, 1), (4, 1)]),
        Roll(&[(5, 1), (6, 1)]),
        Leaf(6),
        Leaf(10),
        Leaf(100),
        Leaf(0),
    ];
    for beam in [true, false] {
        for reverse in [true, false] {
            for (max_chance_expansions, status, action, score) in [
                (3, SearchStatus::Incomplete, 1, 8),
                (4, SearchStatus::Complete, 2, 50),
            ] {
                let r = run(
                    &graph,
                    beam,
                    reverse,
                    SearchBudget {
                        max_chance_expansions,
                        ..LIMIT
                    },
                    5,
                );
                assert_eq!(r.result.chance_expansions, max_chance_expansions);
                assert_eq!(
                    (r.result.status, r.result.best_action, r.result.best_score.0),
                    (status, Some(action), score)
                );
                assert_eq!(r.chance.len(), 2);
            }
        }
    }
}

#[test]
fn sibling_rolls_require_the_exact_parent_in_every_transition_callback() {
    // Each action is legal at exactly one parent. The adapter checks this on
    // application, distribution generation and each outcome, even after slot reuse.
    let graph = [
        Max(0, &[(1, 9), (2, 1)]),
        Max(20, &[(3, 0)]),
        Max(10, &[(4, 0)]),
        Roll(&[(5, 1), (6, 1)]),
        Roll(&[(7, 1), (8, 1)]),
        Leaf(1),
        Leaf(3),
        Leaf(7),
        Leaf(9),
    ];
    for beam in [true, false] {
        let r = parity(&graph, beam);
        assert_eq!(r.result.best_action, Some(2));
        assert_eq!(r.result.chance_expansions, 4);
    }
}

fn run_tt(graph: &[Node], budget: SearchBudget, tt: &mut [TtEntry<usize>], mask: u64) -> Run {
    let game = Game {
        nodes: graph,
        reverse: true,
    };
    let mut engine = TreeSearchEngine::new(budget, 4, || 0, 0, 0).unwrap();
    let mut steps = [PvStep::default(); 5];
    let mut branches = [ChanceBreakdown::default(); 4];
    let mut pv = PvLine::new(&mut steps, &mut branches);
    let result = tree_search_with_tt_into(
        &game,
        &0,
        StepKind::ContinueActor,
        budget,
        |&s| Some((s, s as u64 & mask)),
        tt,
        &mut engine.buffers(),
        &mut pv,
    )
    .unwrap();
    Run {
        result,
        steps: pv.steps().to_vec(),
        chance: pv.chance().to_vec(),
        truncated: pv.truncated(),
    }
}

#[track_caller]
fn same_decision(actual: &Run, plain: &Run) {
    assert_eq!(actual.result.best_action, plain.result.best_action);
    assert_eq!(actual.result.best_score, plain.result.best_score);
    assert_eq!(actual.result.status, plain.result.status);
    assert_eq!(actual.steps, plain.steps);
    assert_eq!(actual.chance, plain.chance);
    assert_eq!(actual.truncated, plain.truncated);
    assert!(actual.result.nodes <= plain.result.nodes);
    assert!(actual.result.chance_expansions <= plain.result.chance_expansions);
    let stats = actual.result.tt_stats;
    assert!(stats.cutoffs <= stats.hits && stats.hits <= stats.probes);
    assert_eq!(
        stats.cutoffs > 0,
        actual.result.nodes < plain.result.nodes
            || actual.result.chance_expansions < plain.result.chance_expansions
    );
}

fn check_reference(graph: &[Node], actual: &Run) {
    let expected = krisix_oracle::search_ref::variation(graph, 0);
    assert_eq!(actual.result.status, SearchStatus::Complete);
    assert_eq!(
        (actual.result.best_action, actual.result.best_score.0),
        solve(graph, 0)
    );
    assert!(!actual.truncated);
    let steps: Vec<_> = expected
        .steps
        .into_iter()
        .map(|(action, value)| PvStep {
            action,
            resulting_score: SearchScore(value),
            step_kind: match graph[action] {
                Max(..) => StepKind::ContinueActor,
                Min(_) => StepKind::OpponentReply,
                Roll(_) => StepKind::Chance,
                Leaf(_) => StepKind::Terminal,
            },
        })
        .collect();
    assert_eq!(actual.steps, steps);
    let branches: Vec<_> = actual
        .chance
        .iter()
        .map(|b| (b.key, b.weight, b.total_weight, b.branch_score.0))
        .collect();
    assert_eq!(branches, expected.chance);
}

// Draw from static adjacency rows so the public adapter and the independent
// solver see precisely the same DAG without leaking per-case allocations.
fn random_dag(mut seed: u64) -> [Node; 21] {
    const fn rows(b: usize) -> [[(usize, i64); 3]; 4] {
        [
            [(b, 0), (b + 1, 0), (b + 2, 0)],
            [(b + 1, -2), (b, 4), (b + 3, 4)],
            [(b + 3, 6), (b + 1, 1), (b + 2, 6)],
            [(b + 2, 1), (b + 3, 0), (b, -1)],
        ]
    }
    const ROWS: [[[(usize, i64); 3]; 4]; 5] = [rows(1), rows(5), rows(9), rows(13), rows(17)];
    const VALUES: [i64; 8] = [i64::MIN, i64::MAX, -27, -1, 0, 0, 1, 31];
    let mut draw = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as usize
    };
    let mut graph = [Leaf(0); 21];
    graph[0] = Max(0, &ROWS[0][draw() % 4]);
    for (index, node) in graph.iter_mut().enumerate().take(17).skip(1) {
        let moves = &ROWS[index.div_ceil(4)][draw() % 4];
        *node = if draw() & 1 == 0 {
            Max(0, moves)
        } else {
            Min(moves)
        };
    }
    graph[4] = Roll(&[(7, 3), (5, 2), (6, 1)]);
    graph[8] = Roll(&[(9, u32::MAX), (11, u32::MAX - 1)]);
    graph[12] = Roll(&[(15, 2), (13, 1)]);
    graph[16] = Roll(&[(19, 9), (17, 1), (18, 3)]);
    for leaf in &mut graph[17..] {
        *leaf = Leaf(VALUES[draw() % VALUES.len()]);
    }
    graph
}

#[test]
fn transposing_dags_match_exhaustive_scores_lines_and_distributions() {
    let budget = SearchBudget {
        max_nodes: 20_000,
        max_chance_expansions: 10_000,
        ..LIMIT
    };
    let mut saved = [0; 3];
    let mut table = [TtEntry::EMPTY; 256];
    for seed in 0..128 {
        let graph = random_dag(seed);
        let plain = run(&graph, false, false, budget, 5);
        check_reference(&graph, &plain);
        for (i, size) in [4, 16, 256].into_iter().enumerate() {
            let tt = &mut table[..size];
            let cached = run_tt(&graph, budget, tt, u64::MAX);
            same_decision(&cached, &plain);
            saved[i] += plain.result.nodes - cached.result.nodes;
            // All keys share the same hash. A hash-only lookup would be unsound.
            same_decision(&run_tt(&graph, budget, tt, 0), &plain);
        }
        for limit in [
            SearchBudget {
                max_nodes: plain.result.nodes - 1,
                ..budget
            },
            SearchBudget {
                max_chance_expansions: plain.result.chance_expansions.saturating_sub(1),
                ..budget
            },
        ] {
            let plain = run(&graph, false, false, limit, 5);
            same_decision(&run_tt(&graph, limit, &mut table, u64::MAX), &plain);
        }
    }
    assert!(saved.into_iter().all(|nodes| nodes > 0));
}

#[test]
fn incomplete_distributions_and_horizons_never_publish_ancestors() {
    let graph = [
        Max(0, &[(1, 3), (2, 2), (3, 1)]),
        Max(0, &[(4, 0)]),
        Max(0, &[(5, 0)]),
        Max(0, &[(4, 2), (5, 1)]),
        Leaf(10),
        Max(2, &[(6, 0)]),
        Roll(&[(7, 1), (8, 1)]),
        Leaf(-8),
        Leaf(42),
    ];
    let mut table = [TtEntry::EMPTY; 16];
    let full = run_tt(&graph, LIMIT, &mut table, u64::MAX);
    check_reference(&graph, &full);
    assert!(table[0].occupied && table[5].occupied);
    for budget in [
        SearchBudget {
            max_depth: 2,
            ..LIMIT
        },
        SearchBudget {
            max_nodes: 7,
            ..LIMIT
        },
        SearchBudget {
            max_chance_expansions: 1,
            ..LIMIT
        },
    ] {
        let cached = run_tt(&graph, budget, &mut table, u64::MAX);
        same_decision(&cached, &run(&graph, false, false, budget, 5));
        assert_eq!(cached.result.status, SearchStatus::Incomplete);
        assert_eq!(cached.result.tt_stats.hits, 0);
        assert_eq!(cached.result.tt_stats.stores, 1);
        assert!(table[1].occupied);
        for i in [0, 2, 3, 5] {
            assert_eq!(table[i], TtEntry::EMPTY);
        }
    }
}

#[test]
fn allied_shield_break_and_finish_keep_both_actors_on_the_same_target() {
    use krisix::prelude::*;
    use krisix_cook::builder::{ActionDraft, BrainBuilder};
    use krisix_oracle::adapter::MapWorld;

    type Move = ActorAction<(ActionId, TargetKey)>;
    struct Allies([RankedAction<Move>; 2]);
    impl TacticalSearchModel for Allies {
        type State = (Option<AgentId>, i64);
        type Action = Move;
        type ChanceKey = ();
        fn generate_actions(
            &self,
            state: &Self::State,
            ply: u8,
            out: &mut [RankedAction<Move>],
        ) -> Result<usize, SearchError> {
            if ply == 2 {
                return Ok(0);
            }
            let mut n = 0;
            for candidate in self.0 {
                if Some(candidate.action.actor) != state.0 {
                    *out.get_mut(n).ok_or(SearchError::CapacityExceeded)? = candidate;
                    n += 1;
                }
            }
            Ok(n)
        }
        fn apply_action(
            &self,
            state: &Self::State,
            action: Move,
            next: &mut Self::State,
        ) -> Result<StepKind, SearchError> {
            // The finisher deals only chip damage while the shield is up.
            let damage = match (state.0, action.actor) {
                (_, AgentId(1)) => 5,
                (Some(AgentId(1)), AgentId(2)) => 95,
                _ => 20,
            };
            *next = (Some(action.actor), state.1 + damage);
            Ok(StepKind::ContinueActor)
        }
        fn evaluate(&self, state: &Self::State) -> SearchScore {
            SearchScore(state.1)
        }
    }

    let _guard = DeterministicFpGuard::enter();
    let mut builder = BrainBuilder::new(1, 1);
    let scope = builder.add_scope("turn", None, UnhandledCompletionPolicy::Stay);
    let channel = ChannelId(0);
    let attack = builder.add_action(
        "attack",
        ActionDraft::new(channel).targeted(true).consideration(
            InputSource::TargetPaired(InputKey(0)),
            ResponseCurve::identity(),
        ),
    );
    builder.scope_action(scope, attack);
    let target = TargetKey::Entity(42);
    let mut world = MapWorld::default();
    for (actor, utility) in [(AgentId(1), 0.25), (AgentId(2), 1.0)] {
        world.set_candidates(actor, attack.0, &[target]);
        world.set_input(actor, target, InputKey(0), utility);
    }
    let brain = builder.build().unwrap().brain;
    let seed = |actor, setup: &[_], out: &mut [_]| {
        seed_actor_actions_from_iaus_into(
            &brain,
            scope.0,
            channel,
            actor,
            &world,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut [TargetKey::None],
            None,
            None,
            &mut [ScoredCandidate::default()],
            100,
            setup,
            out,
        )
    };
    let mut moves = [RankedAction::default(); 2];
    assert_eq!(seed(AgentId(1), &[], &mut moves[..1]), Ok(1));
    assert_eq!(seed(AgentId(2), &[], &mut moves[1..]), Ok(1));
    assert_eq!(moves[0].action.action, moves[1].action.action);
    assert!(moves[0].prior < moves[1].prior);
    let before = moves;
    let extra = RankedAction {
        action: (ActionId(9), target),
        prior: SearchScore(5),
    };
    assert_eq!(
        seed(AgentId(2), &[extra], &mut moves[..1]),
        Err(SearchError::CapacityExceeded)
    );
    assert_eq!(moves, before);
    let mut engine = TreeSearchEngine::new(LIMIT, 0, || (None, 0), Move::default(), ()).unwrap();
    let mut steps = [PvStep::default(); 2];
    let mut pv = PvLine::new(&mut steps, &mut []);
    let result = engine
        .search_with_tt(
            &Allies(moves),
            &(None, 0),
            StepKind::ContinueActor,
            |&state| Some((state, 0)),
            &mut [TtEntry::EMPTY; 4],
            &mut pv,
        )
        .unwrap();
    assert_eq!(result.status, SearchStatus::Complete);
    assert_eq!(result.best_score, SearchScore(100));
    assert_eq!(result.best_action, Some(moves[0].action));
    assert_eq!(pv.steps().len(), 2);
    for (step, actor) in pv.steps().iter().zip([AgentId(1), AgentId(2)]) {
        assert_eq!(
            step.action,
            ActorAction {
                actor,
                action: (attack.0, target)
            }
        );
        assert_eq!(step.step_kind, StepKind::ContinueActor);
    }
}

#[test]
fn both_one_sided_bounds_cut_only_losing_siblings() {
    let mut tt = [TtEntry::EMPTY; 16];
    for (first, second, shared, a, b, bound) in [
        (
            Max(0, &[(3, 1), (4, 0)]),
            Max(0, &[(7, 1), (4, 0)]),
            Min(&[(5, 1), (6, 0)]),
            12,
            14,
            TtBound::Upper,
        ),
        (
            Min(&[(3, 1), (4, 0)]),
            Min(&[(7, 1), (4, 0)]),
            Max(0, &[(5, 1), (6, 0)]),
            -12,
            -10,
            TtBound::Lower,
        ),
    ] {
        let graph = [
            Max(0, &[(1, 1), (2, 0)]),
            first,
            second,
            Leaf(a),
            shared,
            Leaf(0),
            Leaf(1),
            Leaf(b),
        ];
        let cached = run_tt(&graph, LIMIT, &mut tt, u64::MAX);
        check_reference(&graph, &cached);
        same_decision(&cached, &run(&graph, false, false, LIMIT, 5));
        assert_eq!(tt[4].bound, bound);
        assert_eq!(tt[4].depth_remaining, LIMIT.max_depth - 2);
        assert_eq!(cached.result.tt_stats.cutoffs, 1);
    }
}

#[test]
fn chance_outcome_hit_still_supplies_the_winning_continuation() {
    let graph = [
        Max(0, &[(2, 1), (3, 0)]),
        Leaf(25),
        Max(0, &[(4, 0)]),
        Roll(&[(2, 1), (1, 1)]),
        Leaf(5),
    ];
    let cached = run_tt(&graph, LIMIT, &mut [TtEntry::EMPTY; 4], u64::MAX);
    check_reference(&graph, &cached);
    assert_eq!(cached.result.tt_stats.hits, 1);
    assert_eq!(cached.result.tt_stats.cutoffs, 0);
    assert_eq!(cached.steps[1].action, 4);
}

#[test]
fn equal_keys_require_the_same_player_and_remaining_depth() {
    let graph = [
        Max(0, &[(1, 1), (2, 0)]),
        Max(0, &[(4, 0)]),
        Max(0, &[(6, 2), (5, 1), (3, 0)]),
        Max(0, &[(6, 1), (5, 0)]),
        Max(0, &[(7, 0)]),
        Min(&[(7, 0)]),
        Leaf(9),
        Leaf(1),
    ];
    let game = Game {
        nodes: &graph,
        reverse: false,
    };
    let mut engine = TreeSearchEngine::new(LIMIT, 0, || 0, 0, 0).unwrap();
    let r = engine
        .search_with_tt(
            &game,
            &0,
            StepKind::ContinueActor,
            |&s| matches!(s, 4 | 5).then_some(((), 0)),
            &mut [TtEntry::EMPTY],
            &mut PvLine::default(),
        )
        .unwrap();
    assert_eq!(r.tt_stats.probes, 3);
    assert_eq!(r.tt_stats.stores, 3);
    assert_eq!(r.tt_stats.hits, 0);
}

#[test]
fn skipping_a_roll_preserves_every_node_and_outcome_budget_boundary() {
    let graph = [
        Max(0, &[(1, 2), (2, 1), (3, 0)]),
        Max(0, &[(4, 0)]),
        Max(0, &[(5, 1), (4, 0)]),
        Max(0, &[(6, 0)]),
        Max(0, &[(7, 0)]),
        Leaf(12),
        Roll(&[(8, 1), (9, 2)]),
        Roll(&[(8, 2), (9, 1)]),
        Leaf(-10),
        Leaf(40),
    ];
    let mut tt = [TtEntry::EMPTY; 16];
    let full = run_tt(&graph, LIMIT, &mut tt, u64::MAX);
    check_reference(&graph, &full);
    assert_eq!(full.result.tt_stats.cutoffs, 1);
    assert_eq!(full.result.chance_expansions, 4);
    let plain = run(&graph, false, false, LIMIT, 5);
    for max_nodes in 0..=plain.result.nodes {
        for max_chance_expansions in 0..=plain.result.chance_expansions {
            let budget = SearchBudget {
                max_nodes,
                max_chance_expansions,
                ..LIMIT
            };
            same_decision(
                &run_tt(&graph, budget, &mut tt, u64::MAX),
                &run(&graph, false, false, budget, 5),
            );
        }
    }
}

#[test]
fn converging_root_actions_hit_without_cutting_off_the_second_line() {
    // Both root choices lead to the same logical position and legal moves.
    let position = Max(0, &[(3, 1), (4, 0)]);
    for (shared, cutoffs) in [(Max(0, &[(5, 0)]), 1), (Max(1, &[]), 0)] {
        let graph = [
            Max(0, &[(1, 1), (2, 0)]),
            position,
            position,
            Leaf(4),
            shared,
            Leaf(1),
        ];
        let game = Game {
            nodes: &graph,
            reverse: false,
        };
        let mut engine = TreeSearchEngine::new(LIMIT, 0, || 0, 0, 0).unwrap();
        let mut steps = [PvStep::default(); 5];
        let mut pv = PvLine::new(&mut steps, &mut []);
        let result = engine
            .search_with_tt(
                &game,
                &0,
                StepKind::ContinueActor,
                |&s| {
                    let key = if s == 2 { 1 } else { s };
                    Some((key, key as u64))
                },
                &mut [TtEntry::EMPTY; 8],
                &mut pv,
            )
            .unwrap();
        assert_eq!(result.tt_stats.hits, 2);
        assert_eq!(result.tt_stats.cutoffs, cutoffs);
        let cached = Run {
            result,
            steps: pv.steps().to_vec(),
            chance: vec![],
            truncated: pv.truncated(),
        };
        same_decision(&cached, &run(&graph, false, false, LIMIT, 5));
    }
}

#[test]
fn horizon_leaves_never_request_a_table_key() {
    let game = Game {
        nodes: &[Max(0, &[(1, 0)]), Max(3, &[])],
        reverse: false,
    };
    let budget = SearchBudget {
        max_depth: 1,
        ..LIMIT
    };
    let mut engine = TreeSearchEngine::new(budget, 0, || 0, 0, 0).unwrap();
    let result = engine
        .search_with_tt(
            &game,
            &0,
            StepKind::ContinueActor,
            |_: &usize| -> Option<(usize, u64)> { panic!("truncated tree") },
            &mut [TtEntry::EMPTY],
            &mut PvLine::default(),
        )
        .unwrap();
    assert_eq!(result.tt_stats.probes, 0);
}
