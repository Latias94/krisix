//! Flat compiled total-order HTN domain and typed fact schema binding.

use krisix::{
    identity::{ActionId, TargetKey},
    score::NormalizedScore,
    snapshot::CanonicalHasher,
};

use crate::{EffectType, FactKey, FactKind, FactValue, HtnError, buf::RoBuf};

/// Stable index of a task inside a [CompiledDomain].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u16);

/// Schema entry for one fact slot in `0..fact_count`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactDef {
    /// Static type of this fact.
    pub kind: FactKind,
    /// Initial default value (must match `kind`).
    pub default: FactValue,
}

/// Comparison between two slots of the same fact kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FactCompareOp {
    /// Equal.
    Eq = 0,
    /// Unequal.
    Ne = 1,
    /// Less than.
    Lt = 2,
    /// Less than or equal.
    Le = 3,
    /// Greater than.
    Gt = 4,
    /// Greater than or equal.
    Ge = 5,
}

impl FactCompareOp {
    fn compare(self, lhs: FactValue, rhs: FactValue) -> bool {
        if lhs.kind() != rhs.kind() {
            return false;
        }
        let order = match (lhs, rhs) {
            (FactValue::Integer(a), FactValue::Integer(b)) => Some(a.cmp(&b)),
            (FactValue::Score(a), FactValue::Score(b)) => Some(a.cmp(&b)),
            _ => None,
        };
        match self {
            Self::Eq => lhs == rhs,
            Self::Ne => lhs != rhs,
            Self::Lt => order.is_some_and(core::cmp::Ordering::is_lt),
            Self::Le => order.is_some_and(core::cmp::Ordering::is_le),
            Self::Gt => order.is_some_and(core::cmp::Ordering::is_gt),
            Self::Ge => order.is_some_and(core::cmp::Ordering::is_ge),
        }
    }
}

/// Typed predicate evaluated against shadow facts (preconditions) or committed facts (executing conditions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactCondition {
    /// `facts[key] == value`.
    Eq {
        /// Fact slot.
        key: FactKey,
        /// Expected value.
        value: FactValue,
    },
    /// `facts[key] != value`.
    Ne {
        /// Fact slot.
        key: FactKey,
        /// Disallowed value.
        value: FactValue,
    },
    /// `facts[key] >= min` (for `FactKind::Integer`).
    IntGte {
        /// Integer fact slot.
        key: FactKey,
        /// Inclusive lower bound.
        min: i32,
    },
    /// `facts[key] <= max` (for `FactKind::Integer`).
    IntLte {
        /// Integer fact slot.
        key: FactKey,
        /// Inclusive upper bound.
        max: i32,
    },
    /// `facts[key] >= min` (for `FactKind::Score`).
    ScoreGte {
        /// Score fact slot.
        key: FactKey,
        /// Inclusive lower bound.
        min: NormalizedScore,
    },
    /// `facts[key] <= max` (for `FactKind::Score`).
    ScoreLte {
        /// Score fact slot.
        key: FactKey,
        /// Inclusive upper bound.
        max: NormalizedScore,
    },
    /// Strict lower bound on a score.
    ScoreGt(FactKey, NormalizedScore),
    /// Strict upper bound on a score.
    ScoreLt(FactKey, NormalizedScore),
    /// Compare two facts. Only integers and scores support ordering.
    CompareFacts {
        /// Left operand.
        lhs: FactKey,
        /// Right operand.
        rhs: FactKey,
        /// Predicate.
        op: FactCompareOp,
    },
}

impl FactCondition {
    pub(crate) fn key(self) -> FactKey {
        match self {
            Self::Eq { key, .. }
            | Self::Ne { key, .. }
            | Self::IntGte { key, .. }
            | Self::IntLte { key, .. }
            | Self::ScoreGte { key, .. }
            | Self::ScoreLte { key, .. }
            | Self::ScoreGt(key, _)
            | Self::ScoreLt(key, _)
            | Self::CompareFacts { lhs: key, .. } => key,
        }
    }

    /// Evaluate this condition against `facts` (assumes bind-time type validation succeeded).
    #[inline]
    pub fn evaluate(self, facts: &[FactValue]) -> bool {
        match self {
            Self::ScoreGt(key, min) => {
                matches!(facts.get(usize::from(key.0)), Some(&FactValue::Score(v)) if v > min)
            }
            Self::ScoreLt(key, max) => {
                matches!(facts.get(usize::from(key.0)), Some(&FactValue::Score(v)) if v < max)
            }
            Self::CompareFacts { lhs, rhs, op } => facts
                .get(usize::from(lhs.0))
                .zip(facts.get(usize::from(rhs.0)))
                .is_some_and(|(&a, &b)| op.compare(a, b)),
            Self::Eq { key, value } => facts
                .get(usize::from(key.0))
                .is_some_and(|&cur| cur == value),
            Self::Ne { key, value } => facts
                .get(usize::from(key.0))
                .is_some_and(|&cur| cur != value),
            Self::IntGte { key, min } => {
                matches!(facts.get(usize::from(key.0)), Some(&FactValue::Integer(v)) if v >= min)
            }
            Self::IntLte { key, max } => {
                matches!(facts.get(usize::from(key.0)), Some(&FactValue::Integer(v)) if v <= max)
            }
            Self::ScoreGte { key, min } => {
                matches!(facts.get(usize::from(key.0)), Some(&FactValue::Score(v)) if v >= min)
            }
            Self::ScoreLte { key, max } => {
                matches!(facts.get(usize::from(key.0)), Some(&FactValue::Score(v)) if v <= max)
            }
        }
    }
}

/// Deterministic fact mutation applied during planning (`PlanOnly`) or planning + committed execution (`PlanAndExecute`).
#[derive(Clone, Copy, Debug)]
pub enum FactEffectOp {
    /// Overwrite fact with a constant typed value.
    Set(FactValue),
    /// Saturating integer addition (`FactKind::Integer`).
    AddInt(i32),
    /// Read the source from the same fact table as the destination.
    CopyFact(FactKey),
    /// Add a finite signed delta and clamp the resulting score to the unit interval.
    AddScore(f32),
}

pub(crate) fn score_delta(delta: f32) -> f32 {
    verim::math::flush_subnormal_f32_eps(delta, f32::MIN_POSITIVE)
}

// Use the wire representation for equality, including unbound NaN payloads.
impl PartialEq for FactEffectOp {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Set(a), Self::Set(b)) => a == b,
            (Self::AddInt(a), Self::AddInt(b)) => a == b,
            (Self::CopyFact(a), Self::CopyFact(b)) => a == b,
            (Self::AddScore(a), Self::AddScore(b)) => {
                score_delta(a).to_bits() == score_delta(b).to_bits()
            }
            _ => false,
        }
    }
}
impl Eq for FactEffectOp {}

/// One typed effect belonging to a primitive task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactEffect {
    /// Target fact key.
    pub key: FactKey,
    /// Mutation operation.
    pub op: FactEffectOp,
    /// Whether this effect applies only to shadow facts or also on committed execution.
    pub effect_type: EffectType,
}

impl FactEffect {
    /// Evaluate in table order, including reads from earlier effects.
    pub fn apply_to_facts(self, facts: &[FactValue]) -> Option<FactValue> {
        let current = *facts.get(usize::from(self.key.0))?;
        if let FactEffectOp::CopyFact(source) = self.op {
            let value = *facts.get(usize::from(source.0))?;
            return (current.kind() == value.kind()).then_some(value);
        }
        self.apply(current)
    }

    /// Compute the next value given `current` (pure deterministic transform).
    #[inline]
    /// Copy operations require [Self::apply_to_facts] and return None here.
    pub fn apply(self, current: FactValue) -> Option<FactValue> {
        match (self.op, current) {
            (FactEffectOp::AddScore(delta), FactValue::Score(cur)) if delta.is_finite() => {
                Some(FactValue::Score(NormalizedScore::clamp_finite(
                    cur.get() + score_delta(delta),
                )))
            }
            (FactEffectOp::Set(v), cur) if v.kind() == cur.kind() => Some(v),
            (FactEffectOp::AddInt(delta), FactValue::Integer(cur)) => {
                Some(FactValue::Integer(cur.saturating_add(delta)))
            }
            _ => None,
        }
    }
}

/// One static decomposition method of a compound task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MethodDef {
    /// Static priority index within its owning compound task (`0..method_len`, recorded in MTR).
    pub method_index: u16,
    /// Range in `domain.conditions` checked before selecting this method.
    pub precond_start: u32,
    /// Number of method preconditions.
    pub precond_len: u16,
    /// First condition monitored for every descendant primitive.
    pub exec_cond_start: u32,
    /// Number of inherited executing conditions.
    pub exec_cond_len: u16,
    /// Range in `domain.subtasks` expanded in left-to-right total order.
    pub subtask_start: u32,
    /// Number of subtasks in this method.
    pub subtask_len: u16,
}

/// Definition of one task in a [CompiledDomain].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskDef {
    /// Compound task decomposed by trying methods `method_start..method_start + method_len` in order.
    Compound {
        /// Start index in `domain.methods`.
        method_start: u32,
        /// Number of methods.
        method_len: u16,
    },
    /// Primitive task bound to a Core [ActionId] with preconditions, executing conditions, and effects.
    Primitive {
        /// Core action proposed during single-commit arbitration.
        action: ActionId,
        /// Fallback target if `target_fact` is `None`.
        default_target: TargetKey,
        /// Optional `FactKind::Target` slot resolving the runtime target dynamically.
        target_fact: Option<FactKey>,
        /// Start index in `domain.conditions` checked during planning.
        precond_start: u32,
        /// Number of planning preconditions.
        precond_len: u16,
        /// Start index in `domain.conditions` rechecked while executing (`ExecutingConditions`).
        exec_cond_start: u32,
        /// Number of executing conditions.
        exec_cond_len: u16,
        /// Start index in `domain.effects`.
        effect_start: u32,
        /// Number of effects.
        effect_len: u16,
    },
    /// Explicit `PausePlan` continuation boundary (ADR-0009).
    PausePlan,
}

/// Borrowed raw specification for constructing a validated [CompiledDomain].
#[derive(Debug, Clone, Copy)]
pub struct DomainSpec<'a> {
    /// Fact schema definitions (`0..facts.len()`).
    pub facts: &'a [FactDef],
    /// Flat task table (`TaskId(0..tasks.len())`).
    pub tasks: &'a [TaskDef],
    /// Flat method table referenced by compound tasks.
    pub methods: &'a [MethodDef],
    /// Flat subtask ID pool referenced by methods.
    pub subtasks: &'a [TaskId],
    /// Flat condition pool referenced by methods and primitive tasks.
    pub conditions: &'a [FactCondition],
    /// Flat effect pool referenced by primitive tasks.
    pub effects: &'a [FactEffect],
}

/// Validated, immutable flat HTN domain supporting both borrowed `#![no_std]` and owned `alloc` forms.
#[derive(Debug, Clone)]
pub struct CompiledDomain<'a> {
    facts: RoBuf<'a, FactDef>,
    tasks: RoBuf<'a, TaskDef>,
    methods: RoBuf<'a, MethodDef>,
    subtasks: RoBuf<'a, TaskId>,
    conditions: RoBuf<'a, FactCondition>,
    effects: RoBuf<'a, FactEffect>,
    max_method_subtasks: usize,
    hash: [u8; 32],
}

impl<'a> CompiledDomain<'a> {
    /// Validate and bind a borrowed `#![no_std]` [`CompiledDomain`].
    ///
    /// # Errors
    ///
    /// Returns [`HtnError::InvalidDomain`] if any task, method, subtask, condition, or effect
    /// index or type violates domain schema invariants.
    pub fn bind(spec: DomainSpec<'a>) -> Result<Self, HtnError> {
        let max_method_subtasks = validate_spec(&spec)?;
        let hash = compute_domain_hash(&spec);
        Ok(Self {
            facts: RoBuf::borrowed(spec.facts),
            tasks: RoBuf::borrowed(spec.tasks),
            methods: RoBuf::borrowed(spec.methods),
            subtasks: RoBuf::borrowed(spec.subtasks),
            conditions: RoBuf::borrowed(spec.conditions),
            effects: RoBuf::borrowed(spec.effects),
            max_method_subtasks,
            hash,
        })
    }

    /// Borrow fact schema definitions.
    pub fn facts(&self) -> &[FactDef] {
        &self.facts
    }

    /// Borrow all tables as a [DomainSpec] view.
    pub fn as_spec(&self) -> DomainSpec<'_> {
        DomainSpec {
            facts: &self.facts,
            tasks: &self.tasks,
            methods: &self.methods,
            subtasks: &self.subtasks,
            conditions: &self.conditions,
            effects: &self.effects,
        }
    }

    /// Borrow task definitions.
    pub fn tasks(&self) -> &[TaskDef] {
        &self.tasks
    }

    #[cfg(feature = "alloc")]
    pub(crate) fn snapshot_tasks(&self) -> RoBuf<'static, TaskDef> {
        match &self.tasks {
            RoBuf::Owned(tasks) => RoBuf::Owned(tasks.clone()),
            RoBuf::Borrowed(tasks) => RoBuf::owned_from_slice(tasks),
        }
    }

    #[cfg(feature = "alloc")]
    pub(crate) fn snapshot_methods(&self) -> RoBuf<'static, MethodDef> {
        match &self.methods {
            RoBuf::Owned(methods) => RoBuf::Owned(methods.clone()),
            RoBuf::Borrowed(methods) => RoBuf::owned_from_slice(methods),
        }
    }

    /// Borrow method definitions.
    pub fn methods(&self) -> &[MethodDef] {
        &self.methods
    }

    /// Borrow flat subtask pool.
    pub fn subtasks(&self) -> &[TaskId] {
        &self.subtasks
    }

    /// Borrow flat condition pool.
    pub fn conditions(&self) -> &[FactCondition] {
        &self.conditions
    }

    /// Borrow flat effect pool.
    pub fn effects(&self) -> &[FactEffect] {
        &self.effects
    }

    /// Maximum subtask count across all methods in this domain (`>= 1`).
    pub const fn max_method_subtasks(&self) -> usize {
        self.max_method_subtasks
    }

    /// Canonical BLAKE3 domain identity digest.
    pub const fn hash(&self) -> [u8; 32] {
        self.hash
    }

    /// Fetch a task by [TaskId].
    pub fn task(&self, id: TaskId) -> Option<TaskDef> {
        self.tasks.get(usize::from(id.0)).copied()
    }

    /// Evaluate a slice range in `self.conditions` against `facts` (bounds-checked).
    pub fn eval_conditions(&self, start: u32, len: u16, facts: &[FactValue]) -> bool {
        let s = start as usize;
        let Some(e) = s.checked_add(usize::from(len)) else {
            return false;
        };
        let Some(slice) = self.conditions.get(s..e) else {
            return false;
        };
        slice.iter().all(|c| c.evaluate(facts))
    }
}

#[cfg(feature = "alloc")]
impl CompiledDomain<'static> {
    /// Validate and allocate an owned [`CompiledDomain`], storing immutable tables in `Arc<[T]>`
    /// for `O(1)` cloning.
    ///
    /// # Errors
    ///
    /// Returns [`HtnError::InvalidDomain`] if any table violates [`CompiledDomain::bind`]
    /// invariants.
    pub fn bind_owned(spec: DomainSpec<'_>) -> Result<Self, HtnError> {
        let max_method_subtasks = validate_spec(&spec)?;
        let hash = compute_domain_hash(&spec);
        Ok(Self {
            facts: RoBuf::owned_from_slice(spec.facts),
            tasks: RoBuf::owned_from_slice(spec.tasks),
            methods: RoBuf::owned_from_slice(spec.methods),
            subtasks: RoBuf::owned_from_slice(spec.subtasks),
            conditions: RoBuf::owned_from_slice(spec.conditions),
            effects: RoBuf::owned_from_slice(spec.effects),
            max_method_subtasks,
            hash,
        })
    }
}

fn check_range(start: u32, len: u16, total: usize) -> Result<(), HtnError> {
    let s = start as usize;
    let l = usize::from(len);
    match s.checked_add(l) {
        Some(end) if end <= total => Ok(()),
        _ => Err(HtnError::InvalidDomain),
    }
}

fn validate_condition(cond: FactCondition, facts: &[FactDef]) -> Result<(), HtnError> {
    let kind = facts
        .get(usize::from(cond.key().0))
        .ok_or(HtnError::InvalidFact)?
        .kind;
    let valid = match cond {
        FactCondition::Eq { value, .. } | FactCondition::Ne { value, .. } => kind == value.kind(),
        FactCondition::IntGte { .. } | FactCondition::IntLte { .. } => kind == FactKind::Integer,
        FactCondition::ScoreGte { .. }
        | FactCondition::ScoreLte { .. }
        | FactCondition::ScoreGt(..)
        | FactCondition::ScoreLt(..) => kind == FactKind::Score,
        FactCondition::CompareFacts { rhs, op, .. } => {
            facts
                .get(usize::from(rhs.0))
                .is_some_and(|r| r.kind == kind)
                && (matches!(op, FactCompareOp::Eq | FactCompareOp::Ne)
                    || matches!(kind, FactKind::Integer | FactKind::Score))
        }
    };
    valid.then_some(()).ok_or(HtnError::InvalidFact)
}

fn validate_effect(eff: FactEffect, facts: &[FactDef]) -> Result<(), HtnError> {
    let kind = facts
        .get(usize::from(eff.key.0))
        .ok_or(HtnError::InvalidFact)?
        .kind;
    let valid = match eff.op {
        FactEffectOp::Set(v) => v.kind() == kind,
        FactEffectOp::AddInt(_) => kind == FactKind::Integer,
        FactEffectOp::CopyFact(key) => facts
            .get(usize::from(key.0))
            .is_some_and(|src| src.kind == kind),
        FactEffectOp::AddScore(delta) => kind == FactKind::Score && delta.is_finite(),
    };
    valid.then_some(()).ok_or(HtnError::InvalidFact)
}

fn validate_spec(spec: &DomainSpec<'_>) -> Result<usize, HtnError> {
    if spec.methods.len() > u32::MAX as usize
        || spec.facts.is_empty()
        || spec.facts.len() > usize::from(u16::MAX)
        || spec.tasks.is_empty()
        || spec.tasks.len() > usize::from(u16::MAX)
    {
        return Err(HtnError::InvalidDomain);
    }
    for f in spec.facts {
        if f.default.kind() != f.kind {
            return Err(HtnError::InvalidFact);
        }
    }
    for &c in spec.conditions {
        validate_condition(c, spec.facts)?;
    }
    for &e in spec.effects {
        validate_effect(e, spec.facts)?;
    }
    for &sub in spec.subtasks {
        if usize::from(sub.0) >= spec.tasks.len() {
            return Err(HtnError::InvalidDomain);
        }
    }
    let mut max_subtasks = 1usize;
    for (i, m) in spec.methods.iter().enumerate() {
        if m.method_index != 0
            && (i == 0 || spec.methods[i - 1].method_index.checked_add(1) != Some(m.method_index))
        {
            return Err(HtnError::InvalidDomain);
        }
        max_subtasks = max_subtasks.max(usize::from(m.subtask_len));
        check_range(m.precond_start, m.precond_len, spec.conditions.len())?;
        check_range(m.exec_cond_start, m.exec_cond_len, spec.conditions.len())?;
        check_range(m.subtask_start, m.subtask_len, spec.subtasks.len())?;
    }

    for &t in spec.tasks {
        match t {
            TaskDef::Compound {
                method_start,
                method_len,
            } => {
                check_range(method_start, method_len, spec.methods.len())?;
                let ms = method_start as usize;
                let ml = usize::from(method_len);
                // Runs only increment or reset. An interior reset makes the last index too small.
                if ml != 0
                    && (spec.methods[ms].method_index != 0
                        || usize::from(spec.methods[ms + ml - 1].method_index) != ml - 1)
                {
                    return Err(HtnError::InvalidDomain);
                }
            }
            TaskDef::Primitive {
                target_fact,
                precond_start,
                precond_len,
                exec_cond_start,
                exec_cond_len,
                effect_start,
                effect_len,
                ..
            } => {
                if let Some(fk) = target_fact {
                    let def = spec
                        .facts
                        .get(usize::from(fk.0))
                        .ok_or(HtnError::InvalidFact)?;
                    if def.kind != FactKind::Target {
                        return Err(HtnError::InvalidFact);
                    }
                }
                check_range(precond_start, precond_len, spec.conditions.len())?;
                check_range(exec_cond_start, exec_cond_len, spec.conditions.len())?;
                check_range(effect_start, effect_len, spec.effects.len())?;
            }
            TaskDef::PausePlan => {}
        }
    }
    Ok(max_subtasks)
}

fn hash_target_key(tk: TargetKey, h: &mut CanonicalHasher) {
    h.update_target_key(tk);
}

pub(crate) fn hash_fact_value(v: FactValue, h: &mut CanonicalHasher) {
    match v {
        FactValue::Bool(b) => {
            h.update(&[0, u8::from(b)]);
        }
        FactValue::Integer(i) => {
            h.update(&[1]);
            h.update(&i.to_le_bytes());
        }
        FactValue::Score(s) => {
            h.update(&[2]);
            h.update(&s.to_bits().to_le_bytes());
        }
        FactValue::Target(t) => {
            h.update(&[3]);
            hash_target_key(t, h);
        }
    }
}

fn compute_domain_hash(spec: &DomainSpec<'_>) -> [u8; 32] {
    let mut h = CanonicalHasher::new(b"htn.domain.v2");
    h.update(&(spec.facts.len() as u64).to_le_bytes());
    for f in spec.facts {
        h.update(&[f.kind as u8]);
        hash_fact_value(f.default, &mut h);
    }
    h.update(&(spec.tasks.len() as u64).to_le_bytes());
    for t in spec.tasks {
        match *t {
            TaskDef::Compound {
                method_start,
                method_len,
            } => {
                h.update(&[0]);
                h.update(&method_start.to_le_bytes());
                h.update(&method_len.to_le_bytes());
            }
            TaskDef::Primitive {
                action,
                default_target,
                target_fact,
                precond_start,
                precond_len,
                exec_cond_start,
                exec_cond_len,
                effect_start,
                effect_len,
            } => {
                h.update(&[1]);
                h.update(&action.0.to_le_bytes());
                hash_target_key(default_target, &mut h);
                match target_fact {
                    None => h.update(&[0]),
                    Some(fk) => {
                        h.update(&[1]);
                        h.update(&fk.0.to_le_bytes());
                    }
                }
                h.update(&precond_start.to_le_bytes());
                h.update(&precond_len.to_le_bytes());
                h.update(&exec_cond_start.to_le_bytes());
                h.update(&exec_cond_len.to_le_bytes());
                h.update(&effect_start.to_le_bytes());
                h.update(&effect_len.to_le_bytes());
            }
            TaskDef::PausePlan => h.update(&[2]),
        }
    }
    h.update(&(spec.methods.len() as u64).to_le_bytes());
    for m in spec.methods {
        h.update(&m.method_index.to_le_bytes());
        h.update(&m.precond_start.to_le_bytes());
        h.update(&m.precond_len.to_le_bytes());
        h.update(&m.exec_cond_start.to_le_bytes());
        h.update(&m.exec_cond_len.to_le_bytes());
        h.update(&m.subtask_start.to_le_bytes());
        h.update(&m.subtask_len.to_le_bytes());
    }
    h.update(&(spec.subtasks.len() as u64).to_le_bytes());
    for st in spec.subtasks {
        h.update(&st.0.to_le_bytes());
    }
    h.update(&(spec.conditions.len() as u64).to_le_bytes());
    for c in spec.conditions {
        match *c {
            FactCondition::ScoreGt(key, v) | FactCondition::ScoreLt(key, v) => {
                h.update(&[if matches!(c, FactCondition::ScoreGt(..)) {
                    6
                } else {
                    7
                }]);
                h.update(&key.0.to_le_bytes());
                h.update(&v.to_bits().to_le_bytes());
            }
            FactCondition::CompareFacts { lhs, rhs, op } => {
                h.update(&[8]);
                h.update(&lhs.0.to_le_bytes());
                h.update(&rhs.0.to_le_bytes());
                h.update(&[op as u8]);
            }
            FactCondition::Eq { key, value } => {
                h.update(&[0]);
                h.update(&key.0.to_le_bytes());
                hash_fact_value(value, &mut h);
            }
            FactCondition::Ne { key, value } => {
                h.update(&[1]);
                h.update(&key.0.to_le_bytes());
                hash_fact_value(value, &mut h);
            }
            FactCondition::IntGte { key, min } => {
                h.update(&[2]);
                h.update(&key.0.to_le_bytes());
                h.update(&min.to_le_bytes());
            }
            FactCondition::IntLte { key, max } => {
                h.update(&[3]);
                h.update(&key.0.to_le_bytes());
                h.update(&max.to_le_bytes());
            }
            FactCondition::ScoreGte { key, min } => {
                h.update(&[4]);
                h.update(&key.0.to_le_bytes());
                h.update(&min.to_bits().to_le_bytes());
            }
            FactCondition::ScoreLte { key, max } => {
                h.update(&[5]);
                h.update(&key.0.to_le_bytes());
                h.update(&max.to_bits().to_le_bytes());
            }
        }
    }
    h.update(&(spec.effects.len() as u64).to_le_bytes());
    for e in spec.effects {
        h.update(&e.key.0.to_le_bytes());
        h.update(&[e.effect_type as u8]);
        match e.op {
            FactEffectOp::CopyFact(key) => {
                h.update(&[2]);
                h.update(&key.0.to_le_bytes());
            }
            FactEffectOp::AddScore(delta) => {
                h.update(&[3]);
                h.update(&score_delta(delta).to_bits().to_le_bytes());
            }
            FactEffectOp::Set(v) => {
                h.update(&[0]);
                hash_fact_value(v, &mut h);
            }
            FactEffectOp::AddInt(d) => {
                h.update(&[1]);
                h.update(&d.to_le_bytes());
            }
        }
    }
    h.finalize()
}
