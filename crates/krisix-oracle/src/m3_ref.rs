//! Independent pure-`std` recursive state-cloning reference HTN planner for M3 differential tests.
//!
//! Deliberately uses naive recursive DFS with full `Vec<RefFact>` cloning per branch (no frame
//! stack, no undo stack, no slicing) and ZERO production types from `krisix` or `krisix-htn`.
#![forbid(unsafe_code)]

use core::cmp::Ordering;

/// Independent reference target identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RefTarget {
    /// No target.
    None,
    /// Entity ID.
    Entity(u64),
    /// Grid cell `(chunk_x, chunk_y, floor, local_x, local_y)`.
    Cell(i32, i32, u16, u16, u16),
    /// Slot ID.
    Slot(u32),
}

/// Independent reference fact value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefFact {
    /// Boolean predicate.
    Bool(bool),
    /// Signed integer.
    Int(i32),
    /// Score stored as canonical IEEE bits.
    ScoreBits(u32),
    /// Target reference.
    Target(RefTarget),
}

/// Independent reference condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefCond {
    /// Exact equality.
    Eq(usize, RefFact),
    /// Inequality.
    Ne(usize, RefFact),
    /// Integer `>= min`.
    IntGte(usize, i32),
    /// Integer `<= max`.
    IntLte(usize, i32),
    /// Score bits `>= min_bits` (valid for canonical nonnegative `[0, 1]` f32 bits).
    ScoreGte(usize, u32),
    /// Score bits `<= max_bits`.
    ScoreLte(usize, u32),
}

impl RefCond {
    fn holds(self, facts: &[RefFact]) -> bool {
        match self {
            Self::Eq(k, v) => facts.get(k).is_some_and(|&cur| cur == v),
            Self::Ne(k, v) => facts.get(k).is_some_and(|&cur| cur != v),
            Self::IntGte(k, min) => matches!(facts.get(k), Some(&RefFact::Int(v)) if v >= min),
            Self::IntLte(k, max) => matches!(facts.get(k), Some(&RefFact::Int(v)) if v <= max),
            Self::ScoreGte(k, min) => {
                matches!(facts.get(k), Some(&RefFact::ScoreBits(v)) if v >= min)
            }
            Self::ScoreLte(k, max) => {
                matches!(facts.get(k), Some(&RefFact::ScoreBits(v)) if v <= max)
            }
        }
    }
}

/// Independent reference effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefEff {
    /// Overwrite fact slot.
    Set(usize, RefFact),
    /// Saturating integer add.
    AddInt(usize, i32),
}

impl RefEff {
    fn apply(self, facts: &mut [RefFact]) {
        match self {
            Self::Set(k, v) => facts[k] = v,
            Self::AddInt(k, d) => {
                if let RefFact::Int(v) = facts[k] {
                    facts[k] = RefFact::Int(v.saturating_add(d));
                }
            }
        }
    }
}

/// Independent reference compound method.
#[derive(Clone, Debug)]
pub struct RefMethod {
    /// Static index within its compound task.
    pub index: u16,
    /// Preconditions.
    pub preconds: Vec<RefCond>,
    /// Left-to-right subtasks.
    pub subtasks: Vec<usize>,
}

/// Independent reference task.
#[derive(Clone, Debug)]
pub enum RefTask {
    /// Compound task with static priority-ordered methods.
    Compound(Vec<RefMethod>),
    /// Primitive task.
    Primitive {
        /// Raw action ID.
        action: u16,
        /// Default target.
        default_target: RefTarget,
        /// Optional dynamic target fact index.
        target_fact: Option<usize>,
        /// Preconditions.
        preconds: Vec<RefCond>,
        /// Effects (both PlanOnly and PlanAndExecute modify planning state).
        effects: Vec<RefEff>,
    },
    /// Continuation boundary.
    PausePlan,
}

/// Independent planned step `(task_idx, action_id, target)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefStep {
    /// Task index.
    pub task: usize,
    /// Action ID.
    pub action: u16,
    /// Resolved target.
    pub target: RefTarget,
}

/// Output of the independent recursive exhaustive HTN oracle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefPlanOutput {
    /// Planned primitive steps (prefix up to `PausePlan` if `paused`).
    pub steps: Vec<RefStep>,
    /// Static MTR recorded for this plan.
    pub mtr: Vec<u16>,
    /// Whether planning paused at a `PausePlan` marker.
    pub paused: bool,
}

/// Independent strict lexicographic MTR comparison.
pub fn ref_cmp_mtr(a: &[u16], b: &[u16]) -> Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let ord = x.cmp(y);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

/// Exhaustive naive recursive DFS total-order HTN planner with full fact cloning per branch.
pub fn ref_plan_exhaustive(
    tasks: &[RefTask],
    root: usize,
    initial_facts: &[RefFact],
    max_depth: u16,
    incumbent_mtr: Option<&[u16]>,
) -> Option<RefPlanOutput> {
    fn dfs(
        tasks: &[RefTask],
        remaining: &[(usize, u16)],
        facts: Vec<RefFact>,
        plan: Vec<RefStep>,
        mtr: Vec<u16>,
        max_depth: u16,
        incumbent_mtr: Option<&[u16]>,
    ) -> Option<RefPlanOutput> {
        let Some((&(task_idx, depth), rest)) = remaining.split_first() else {
            if let Some(inc) = incumbent_mtr
                && ref_cmp_mtr(&mtr, inc) != Ordering::Less
            {
                return None;
            }
            return Some(RefPlanOutput {
                steps: plan,
                mtr,
                paused: false,
            });
        };
        match &tasks[task_idx] {
            RefTask::PausePlan => {
                if let Some(inc) = incumbent_mtr {
                    let strictly_better_at_idx = mtr
                        .iter()
                        .zip(inc.iter())
                        .find_map(|(a, b)| (a != b).then_some(a < b))
                        .unwrap_or(false);
                    if !strictly_better_at_idx {
                        return None;
                    }
                }
                Some(RefPlanOutput {
                    steps: plan,
                    mtr,
                    paused: true,
                })
            }
            RefTask::Primitive {
                action,
                default_target,
                target_fact,
                preconds,
                effects,
            } => {
                if !preconds.iter().all(|c| c.holds(&facts)) {
                    return None;
                }
                let target = match target_fact {
                    Some(fk) => match facts[*fk] {
                        RefFact::Target(t) => t,
                        _ => return None,
                    },
                    None => *default_target,
                };
                let mut next_facts = facts;
                for &e in effects {
                    e.apply(&mut next_facts);
                }
                let mut next_plan = plan;
                next_plan.push(RefStep {
                    task: task_idx,
                    action: *action,
                    target,
                });
                dfs(
                    tasks,
                    rest,
                    next_facts,
                    next_plan,
                    mtr,
                    max_depth,
                    incumbent_mtr,
                )
            }
            RefTask::Compound(methods) => {
                if depth >= max_depth {
                    return None;
                }
                for m in methods {
                    if !m.preconds.iter().all(|c| c.holds(&facts)) {
                        continue;
                    }
                    let mut next_mtr = mtr.clone();
                    next_mtr.push(m.index);
                    let mut next_rem: Vec<(usize, u16)> =
                        m.subtasks.iter().map(|&st| (st, depth + 1)).collect();
                    next_rem.extend_from_slice(rest);
                    if let Some(found) = dfs(
                        tasks,
                        &next_rem,
                        facts.clone(),
                        plan.clone(),
                        next_mtr,
                        max_depth,
                        incumbent_mtr,
                    ) {
                        return Some(found);
                    }
                }
                None
            }
        }
    }

    dfs(
        tasks,
        &[(root, 0)],
        initial_facts.to_vec(),
        Vec::new(),
        Vec::new(),
        max_depth,
        incumbent_mtr,
    )
}
