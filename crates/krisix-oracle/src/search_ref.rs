//! Scalar minimax and expectation oracle for small graphs.
use Node::*;
use core::cmp::Reverse;

// Edge labels are destination indices. Decision edges carry ordering priors.
/// Finite game graph with child indices as edge labels.
#[derive(Debug, Clone, Copy)]
pub enum Node {
    /// Actor horizon value and moves with priors.
    Max(i64, &'static [(usize, i64)]),
    /// Opponent moves with priors.
    Min(&'static [(usize, i64)]),
    /// Weighted outcomes.
    Roll(&'static [(usize, u32)]),
    /// Terminal value.
    Leaf(i64),
}

/// Exhaustively evaluate a finite acyclic graph, flooring each expectation.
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

/// Selected actions and values, plus (key, weight, total weight, value) for
/// the first distribution along the line.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Variation {
    /// One move per decision, following the greatest outcome key after a roll.
    pub steps: Vec<(usize, i64)>,
    /// Exact branch scores in ascending key order.
    pub chance: Vec<(usize, u32, u64, i64)>,
}

/// Reconstruct diagnostics by solving each selected subgame independently.
pub fn variation(graph: &[Node], mut index: usize) -> Variation {
    let mut line = Variation::default();
    while let (Some(action), score) = solve(graph, index) {
        line.steps.push((action, score));
        index = match graph[action] {
            Roll(outcomes) => {
                if line.chance.is_empty() {
                    let total = outcomes.iter().map(|&(_, w)| u64::from(w)).sum();
                    for &(key, weight) in outcomes {
                        line.chance.push((key, weight, total, solve(graph, key).1));
                    }
                    line.chance.sort_unstable();
                }
                outcomes.iter().map(|&(key, _)| key).max().unwrap()
            }
            _ => action,
        };
    }
    line
}
