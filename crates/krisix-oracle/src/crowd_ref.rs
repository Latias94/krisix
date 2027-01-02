//! A scalar crowd interpreter over logical identities and ordinary ordered maps.
#![forbid(unsafe_code)]

use crate::m1_ref::{RefAgg, RefConsideration, RefInputSource, ref_eval_consideration};
use core::cmp::Reverse;
use std::collections::BTreeMap;

/// A regiment numbered zero is distinct from an independent unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RefCrowdGroup {
    /// No projected order.
    Independent,
    /// Stable regiment identity.
    Regiment(u64),
}

/// One changed unit, independent of its physical storage location.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefCrowdDecision {
    /// Stable unit ID.
    pub unit: u64,
    /// Group at evaluation.
    pub group: RefCrowdGroup,
    /// Old action.
    pub previous: Option<u16>,
    /// New action.
    pub current: Option<u16>,
}

/// Complete logical state of one soldier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefCrowdUnit {
    /// Stable unit identity.
    pub id: u64,
    /// Membership for order lookup.
    pub group: RefCrowdGroup,
    /// Local action list index.
    pub archetype: u16,
    /// Currently running behavior, including action zero.
    pub active_action: Option<u16>,
    /// Exclusive commitment deadline.
    pub commit_until: u64,
    /// Exclusive restart deadline.
    pub cooldown_until: u64,
    /// Sleeping units retain their complete state.
    pub sleeping: bool,
}

/// A pre-scored order. Its priority applies only to this competition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefGroupOrder {
    /// Action index.
    pub action: u16,
    /// Tie and preemption priority.
    pub priority: u16,
    /// Final utility.
    pub utility: f32,
}

/// Local scoring and transition rules for a single action.
#[derive(Debug, Clone)]
pub struct RefCrowdAction {
    /// Local tie and preemption priority.
    pub priority: u16,
    /// Authored axes in evaluation order, using agent input keys.
    pub axes: Vec<RefConsideration>,
    /// Axis reduction.
    pub aggregation: RefAgg,
    /// Base multiplier.
    pub weight: f32,
    /// Incumbent multiplier.
    pub hysteresis_mul: f32,
    /// Incumbent additive bonus.
    pub hysteresis_add: f32,
    /// Commitment duration on entry.
    pub min_commit_ticks: u32,
    /// Cooldown duration on exit.
    pub cooldown_ticks: u32,
}

fn flush(x: f32) -> f32 {
    if x.to_bits() & 0x7f80_0000 == 0 {
        0.0
    } else {
        x
    }
}

fn utility(x: f32) -> f32 {
    if x >= f32::MAX {
        f32::MAX
    } else if x > 0.0 {
        flush(x)
    } else {
        0.0
    }
}

impl RefCrowdAction {
    /// Score a local candidate. The scalar decision oracle supplies all six curve shapes.
    pub fn score(&self, incumbent: bool, input: impl FnMut(u16) -> f32) -> f32 {
        self.scaled_score(incumbent, 1.0, input)
    }
    fn scaled_score(&self, incumbent: bool, scale: f32, mut input: impl FnMut(u16) -> f32) -> f32 {
        let weight = utility(self.weight * scale);
        if weight == 0.0 {
            return 0.0;
        }
        let mut acc = 1.0;
        for axis in &self.axes {
            let RefInputSource::Agent(key) = axis.source else {
                panic!("expected unit input")
            };
            let y = ref_eval_consideration(flush(input(key)), axis);
            acc = match self.aggregation {
                RefAgg::Minimum => {
                    if acc < y {
                        acc
                    } else {
                        y
                    }
                }
                _ => flush(acc * y),
            };
        }
        if self.aggregation == RefAgg::CompensatedProduct && self.axes.len() > 1 {
            let factor = 1.0 - 1.0 / self.axes.len() as f32;
            acc = flush(acc + ((1.0 - acc) * factor) * acc);
            if acc > 1.0 {
                acc = 1.0;
            }
        }
        let base = utility(acc * weight);
        if incumbent && base != 0.0 {
            utility(utility(base * self.hysteresis_mul) + self.hysteresis_add)
        } else {
            base
        }
    }
}

/// Unbounded scalar world for valid configurations and representable deadlines.
#[derive(Debug, Clone, Default)]
pub struct RefCrowdWorld {
    /// All live units in stable identity order.
    pub units: BTreeMap<u64, RefCrowdUnit>,
    /// Projected orders by regiment.
    pub orders: BTreeMap<u64, RefGroupOrder>,
    /// Non-default (period, phase) schedules by group.
    pub group_cadences: BTreeMap<RefCrowdGroup, (u32, u32)>,
    /// Action definitions indexed by ID.
    pub actions: Vec<RefCrowdAction>,
    /// Local action IDs per archetype.
    pub archetypes: Vec<Vec<u16>>,
}

impl RefCrowdWorld {
    /// Insert a fresh, awake unit.
    pub fn spawn(&mut self, id: u64, group: RefCrowdGroup, archetype: u16) {
        assert!(!self.units.contains_key(&id));
        self.units.insert(
            id,
            RefCrowdUnit {
                id,
                group,
                archetype,
                active_action: None,
                commit_until: 0,
                cooldown_until: 0,
                sleeping: false,
            },
        );
    }

    /// Remove one live unit.
    pub fn despawn(&mut self, id: u64) {
        assert!(self.units.remove(&id).is_some());
    }

    /// Suspend or resume scoring.
    pub fn set_sleep(&mut self, id: u64, sleeping: bool) {
        self.units.get_mut(&id).unwrap().sleeping = sleeping;
    }

    /// Change membership without resetting timers.
    pub fn set_group(&mut self, id: u64, group: RefCrowdGroup) {
        self.units.get_mut(&id).unwrap().group = group;
    }

    /// Install or replace a projected order.
    pub fn set_group_order(&mut self, id: u64, order: RefGroupOrder) {
        self.orders.insert(id, order);
    }

    /// Remove a projected order.
    pub fn clear_group_order(&mut self, id: u64) {
        self.orders.remove(&id);
    }

    /// Install a valid schedule or restore every-tick evaluation with (1, 0).
    pub fn set_group_cadence(&mut self, group: RefCrowdGroup, period: u32, phase: u32) {
        assert!(phase < period);
        if period == 1 {
            self.group_cadences.remove(&group);
        } else {
            self.group_cadences.insert(group, (period, phase));
        }
    }

    /// Evaluate awake units in due groups and return the number of transitions.
    pub fn tick(&mut self, now: u64, input: impl FnMut(u64, RefCrowdGroup, u16) -> f32) -> usize {
        self.tick_decisions(now, input).len()
    }

    /// Compute logical transitions in stable unit order.
    pub fn tick_decisions(
        &mut self,
        now: u64,
        input: impl FnMut(u64, RefCrowdGroup, u16) -> f32,
    ) -> Vec<RefCrowdDecision> {
        self.tick_with_overlay(now, &BTreeMap::new(), input)
    }
    /// Apply local action scales for this tick only, before hysteresis.
    pub fn tick_with_overlay(
        &mut self,
        now: u64,
        overlay: &BTreeMap<RefCrowdGroup, Vec<f32>>,
        mut input: impl FnMut(u64, RefCrowdGroup, u16) -> f32,
    ) -> Vec<RefCrowdDecision> {
        let mut changed = Vec::new();
        for u in self.units.values_mut().filter(|u| !u.sleeping) {
            if let Some(&(period, phase)) = self.group_cadences.get(&u.group)
                && now % u64::from(period) != u64::from(phase)
            {
                continue;
            }
            let old = u.active_action.map(|id| &self.actions[id as usize]);
            let order = match u.group {
                RefCrowdGroup::Independent => None,
                RefCrowdGroup::Regiment(id) => self.orders.get(&id).copied(),
            };
            let local = self.archetypes[u.archetype as usize].iter().map(|&action| {
                let a = &self.actions[action as usize];
                RefGroupOrder {
                    action,
                    priority: a.priority,
                    utility: a.scaled_score(
                        Some(action) == u.active_action,
                        overlay
                            .get(&u.group)
                            .map_or(1.0, |row| row[usize::from(action)]),
                        |k| input(u.id, u.group, k),
                    ),
                }
            });
            // Positive finite floats sort by their unsigned bit representation.
            let winner =
                local
                    .chain(order)
                    .filter_map(|c| {
                        let renewal = Some(c.action) == u.active_action;
                        let locked =
                            now < u.commit_until && c.priority <= old.map_or(0, |a| a.priority);
                        let value = utility(c.utility);
                        (value > 0.0 && (renewal || (now >= u.cooldown_until && !locked)))
                            .then_some((value.to_bits(), c.priority, renewal, Reverse(c.action)))
                    })
                    .max()
                    .map(|(_, _, _, Reverse(id))| id);
            if winner == u.active_action {
                continue;
            }
            changed.push(RefCrowdDecision {
                unit: u.id,
                group: u.group,
                previous: u.active_action,
                current: winner,
            });
            if let Some(a) = old {
                u.cooldown_until = u.cooldown_until.max(now + u64::from(a.cooldown_ticks));
            }
            u.active_action = winner;
            u.commit_until = winner.map_or(0, |id| {
                now + u64::from(self.actions[id as usize].min_commit_ticks)
            });
        }
        changed
    }
}
