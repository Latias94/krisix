use super::{CookDiagnostics, DiagnosticCode as Code};
use crate::{
    builder::{BrainBuilder, ScopeDraft, TransitionDraft},
    lower::scope_depth,
};
use Code::InvalidBrainStructure as Invalid;
use alloc::{format, vec, vec::Vec};
use krisix::{
    brain::{
        InputSource, MAX_CHANNELS, QuotaKeying, SlotKey, SlotValue, SlotWriteOp, TransitionTrigger,
    },
    identity::{ActionId, ScopeId},
    intent::UnhandledCompletionPolicy,
    score::UtilityValue,
    tick::TickDelta,
};

impl BrainBuilder {
    /// Collect independent structural errors and reachability warnings in declaration order.
    pub fn diagnose(&self) -> CookDiagnostics {
        let mut out = self.handle_errors.clone();
        if self.overflowed {
            out.error(Code::CapacityExceeded, "brain", "Builder table overflow");
        }
        if self.root_scope.is_none() {
            out.error(Code::MissingRootScope, "brain", "Declare a root scope");
        }
        if !(1..=MAX_CHANNELS).contains(&self.num_channels) {
            out.error(
                Invalid,
                "num_channels",
                format!("Expected 1..={MAX_CHANNELS}"),
            );
        }
        if self.default_cadence_period == 0 {
            out.error(
                Invalid,
                "default_cadence_period",
                "Cadence must be positive",
            );
        }
        for &(scope, action) in &self.duplicates {
            out.error(
                Code::DuplicateScopeAction,
                &self.symbols.scopes[&scope],
                format!(
                    "Action '{}' is attached more than once",
                    self.symbols.actions[&action]
                ),
            );
        }
        let mut used = vec![false; self.actions.len()];
        let reachable = self.reachable();
        for (i, scope) in self.scopes.iter().enumerate() {
            let name = &self.symbols.scopes[&scope.id];
            if !reachable[i] {
                out.warn(Code::UnreachableScope, name, "No path from the root scope");
            }
            if scope_depth(self, scope).is_err() {
                out.error(
                    Invalid,
                    name,
                    "Invalid parent, parent cycle or excessive scope depth",
                );
            }
            if scope.unhandled_completion == UnhandledCompletionPolicy::FailScope
                && scope.failure_target.is_none()
                && scope.parent.is_none()
            {
                out.error(
                    Invalid,
                    name,
                    "FailScope requires a parent or failure target",
                );
            }
            for id in &scope.actions {
                used[usize::from(id.0)] = true;
            }
            for tr in &scope.transitions {
                self.check_transition(scope, tr, &mut out);
            }
        }
        self.check_actions(&used, &mut out);
        self.check_always(&mut out);
        out
    }

    fn reachable(&self) -> Vec<bool> {
        let mut seen = vec![false; self.scopes.len()];
        let mut stack: Vec<ScopeId> = self.root_scope.into_iter().collect();
        while let Some(id) = stack.pop() {
            let i = usize::from(id.0);
            if i >= seen.len() || seen[i] {
                continue;
            }
            seen[i] = true;
            let s = &self.scopes[i];
            // At runtime `select_best_transition` walks `s` and every ancestor via `.parent`,
            // while entering a parent scope never enters child scopes automatically.
            let mut cursor = Some(s.id);
            let mut hops = 0usize;
            while let Some(cur) = cursor {
                let ci = usize::from(cur.0);
                if ci >= self.scopes.len() || hops >= krisix::brain::MAX_SCOPE_DEPTH {
                    break;
                }
                let anc = &self.scopes[ci];
                stack.extend(anc.transitions.iter().map(|tr| tr.to));
                cursor = anc.parent;
                hops += 1;
            }
            if s.unhandled_completion == UnhandledCompletionPolicy::FailScope {
                stack.extend(s.failure_target.or(s.parent));
            }
        }
        seen
    }

    fn check_actions(&self, used: &[bool], out: &mut CookDiagnostics) {
        let mut pools = vec![false; self.quota_pools.len()];
        for (i, a) in self.actions.iter().enumerate() {
            let name = &self.symbols.actions[&ActionId(i as u16)];
            if !used[i] {
                out.warn(
                    Code::UnusedAction,
                    name,
                    "Action is not attached to a scope",
                );
            }
            if a.channel.0 >= self.num_channels {
                out.error(Invalid, name, "Channel is out of range");
            }
            if a.hysteresis_multiplier < UtilityValue::ONE {
                out.error(Invalid, name, "Hysteresis multiplier must be at least one");
            }
            if a.max_duration_ticks == Some(TickDelta(0)) {
                out.error(Invalid, name, "Maximum duration must be positive");
            }
            if a.cooldown_group
                .is_some_and(|g| g.0 >= self.num_cooldown_groups)
            {
                out.error(Invalid, name, "Unknown cooldown group");
            }
            if a.secondary_quota_pool.is_some()
                && (a.quota_pool.is_none() || a.quota_pool == a.secondary_quota_pool)
            {
                out.error(
                    Invalid,
                    name,
                    "Secondary quota requires a distinct primary pool",
                );
            }
            let mut first = None;
            for id in [a.quota_pool, a.secondary_quota_pool].into_iter().flatten() {
                if a.quota_lease_ticks.0 == 0 {
                    out.error(Invalid, name, "Quota lease must be positive");
                }
                let index = usize::from(id.0);
                if let Some(pool) = self.quota_pools.get(index) {
                    pools[index] = true;
                    if first.is_some_and(|k| !pool.keying.intersects(k)) {
                        out.error(Invalid, name, "Quota pools have no common target kind");
                    }
                    first = Some(pool.keying);
                    if !matches!(pool.keying, QuotaKeying::Global | QuotaKeying::ByGroup)
                        && !a.targeted
                    {
                        out.error(
                            Invalid,
                            name,
                            "Target-keyed quota requires a targeted action",
                        );
                    }
                }
            }
            for (index, c) in a.considerations.iter().enumerate() {
                if !a.targeted && matches!(c.source, InputSource::TargetPaired(_)) {
                    out.error(
                        Invalid,
                        name,
                        format!("consideration[{index}] uses TargetPaired, which requires a targeted action"),
                    );
                }
                if let InputSource::Slot { key } = c.source
                    && !matches!(
                        self.initial(key),
                        Some(SlotValue::Bool(_) | SlotValue::Score(_))
                    )
                {
                    out.error(
                        Invalid,
                        name,
                        format!("consideration[{index}] requires a Bool or Score slot"),
                    );
                }
                if krisix::iaus::eval_consideration_scalar(c.domain_min, c, &self.lut_table)
                    .is_err()
                {
                    out.error(
                        Invalid,
                        name,
                        format!("Invalid consideration[{index}] domain, curve or LUT range"),
                    );
                }
            }
        }
        for (pool, used) in self.quota_pools.iter().zip(pools) {
            let name = &self.symbols.quota_pools[&pool.id];
            if !used {
                out.warn(Code::UnusedQuotaPool, name, "No action uses this pool");
            }
            if pool.capacity == 0 {
                out.error(Invalid, name, "Quota capacity must be positive");
            }
        }
    }

    fn initial(&self, key: SlotKey) -> Option<SlotValue> {
        match key {
            SlotKey::Group(i) => self.group_slots.get(usize::from(i)),
            SlotKey::Persistent(i) => self.persistent_slots.get(usize::from(i)),
            SlotKey::Transient(i) => self.transient_slots.get(usize::from(i)),
        }
        .map(|s| s.initial)
    }
    fn check_transition(
        &self,
        scope: &ScopeDraft,
        tr: &TransitionDraft,
        out: &mut CookDiagnostics,
    ) {
        let subject = format!(
            "{} transition[{}]",
            self.symbols.scopes[&scope.id], tr.declaration_order
        );
        if tr.from != scope.id || usize::from(tr.to.0) >= self.scopes.len() {
            out.error(Invalid, &subject, "Invalid transition endpoint");
        }
        match tr.trigger {
            TransitionTrigger::Always if tr.to == tr.from => {
                out.error(Invalid, &subject, "Unconditional self-transition")
            }
            TransitionTrigger::OnCompletion {
                channel, action, ..
            } => {
                if channel.0 >= self.num_channels
                    || action.is_some_and(|id| {
                        self.actions
                            .get(usize::from(id.0))
                            .is_none_or(|a| a.channel != channel)
                    })
                {
                    out.error(Invalid, &subject, "Invalid completion channel or action");
                }
            }
            TransitionTrigger::OnSlotEquals { key, expected }
            | TransitionTrigger::OnSlotCompare { key, expected, .. }
                if self.initial(key).is_none_or(|v| !v.same_kind(expected))
                    || (matches!(tr.trigger, TransitionTrigger::OnSlotCompare { .. })
                        && !matches!(expected, SlotValue::Int(_) | SlotValue::Score(_))) =>
            {
                out.error(Invalid, &subject, "Unknown slot or incompatible comparison")
            }
            _ => {}
        }
        for (i, w) in tr.slot_writes.iter().enumerate() {
            let expected = match w.op {
                SlotWriteOp::Set(value) => value,
                SlotWriteOp::AddInt(_) => SlotValue::Int(0),
            };
            if matches!(w.key, SlotKey::Group(_))
                || self.initial(w.key).is_none_or(|v| !v.same_kind(expected))
            {
                out.error(Invalid, &subject, format!("Invalid slot write[{i}]"));
            }
        }
    }
}

impl BrainBuilder {
    fn check_always(&self, out: &mut CookDiagnostics) {
        use krisix::{brain::IndexRange, state::cmp_transition};
        // Core's private MAX_STAGED_TRANSITIONS_PER_TICK, checked against bind in tests.
        const MAX_HOPS: usize = 16;
        let direct: Vec<_> = self
            .scopes
            .iter()
            .map(|s| {
                s.transitions
                    .iter()
                    .filter(|tr| {
                        matches!(tr.trigger, TransitionTrigger::Always) && tr.to != tr.from
                    })
                    .map(|tr| tr.definition(IndexRange::new(0, 0)))
                    .max_by(|a, b| cmp_transition(a, 0, b, 0))
            })
            .collect();
        if direct.iter().all(Option::is_none) {
            return;
        }
        // Resolve inherited winners once. Invalid parent chains are diagnosed separately.
        let next: Vec<_> = self
            .scopes
            .iter()
            .map(|s| {
                let depth = scope_depth(self, s).ok()?;
                let ancestors =
                    core::iter::successors(Some(s), |s| self.scopes.get(usize::from(s.parent?.0)));
                ancestors
                    .zip((0..=depth).rev())
                    .filter_map(|(s, d)| direct[usize::from(s.id.0)].map(|tr| (tr, d)))
                    .max_by(|(a, da), (b, db)| cmp_transition(a, *da, b, *db))
                    .map(|(tr, _)| tr.to)
            })
            .collect();
        for scope in &self.scopes {
            let mut id = scope.id;
            for hops in 0..=MAX_HOPS {
                let Some(&Some(target)) = next.get(usize::from(id.0)) else {
                    break;
                };
                if hops == MAX_HOPS {
                    out.error(
                        Invalid,
                        &self.symbols.scopes[&scope.id],
                        "Always cycle or transition chain longer than 16 hops",
                    );
                    break;
                }
                id = target;
            }
        }
    }
}
