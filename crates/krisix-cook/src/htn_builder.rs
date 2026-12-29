//! Typed offline HTN domain builder producing validated flat specs and `SectionKind::HTN_DOMAIN` payloads.

use alloc::{collections::BTreeMap, string::String, vec, vec::Vec};

use krisix::{
    identity::{ActionId, TargetKey},
    score::NormalizedScore,
};
use krisix_htn::{
    FactKey, FactKind, FactValue,
    domain::{
        CompiledDomain, DomainSpec, FactCompareOp, FactCondition, FactDef, FactEffect,
        FactEffectOp, MethodDef, TaskDef, TaskId,
    },
    wire_section::{domain_payload_len, encode_domain_payload},
};

use crate::{
    CookError,
    validate::{CookDiagnostics, DiagnosticCode as Code},
};

/// Typed fact handle returned by [HtnDomainBuilder].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct FactHandle(pub FactKey);

impl FactHandle {
    /// Test for exact equality.
    pub const fn equals(self, value: FactValue) -> FactCondition {
        FactCondition::Eq { key: self.0, value }
    }
    /// Compare this fact with a second fact.
    pub const fn compare_with(self, other: Self, op: FactCompareOp) -> FactCondition {
        FactCondition::CompareFacts {
            lhs: self.0,
            rhs: other.0,
            op,
        }
    }
    /// Require a score strictly above the threshold.
    pub const fn score_gt(self, min: NormalizedScore) -> FactCondition {
        FactCondition::ScoreGt(self.0, min)
    }
    /// Require a score strictly below the threshold.
    pub const fn score_lt(self, max: NormalizedScore) -> FactCondition {
        FactCondition::ScoreLt(self.0, max)
    }
    /// Construct a plan-and-execute effect. Set effect_type to PlanOnly for shadow-only updates.
    pub const fn effect(self, op: FactEffectOp) -> FactEffect {
        FactEffect {
            key: self.0,
            op,
            effect_type: krisix_htn::EffectType::PlanAndExecute,
        }
    }
    /// Assign a value during planning and execution.
    pub const fn set(self, value: FactValue) -> FactEffect {
        self.effect(FactEffectOp::Set(value))
    }
    /// Copy another fact of the same kind.
    pub const fn copy_from(self, other: Self) -> FactEffect {
        self.effect(FactEffectOp::CopyFact(other.0))
    }
    /// Add to an integer fact.
    pub const fn add_int(self, delta: i32) -> FactEffect {
        self.effect(FactEffectOp::AddInt(delta))
    }
    /// Add a finite delta to a score fact.
    pub const fn add_score(self, delta: f32) -> FactEffect {
        self.effect(FactEffectOp::AddScore(delta))
    }
}

/// Declaration-order method with optional execution monitors.
#[derive(Debug, Clone, Default)]
pub struct MethodDraft {
    /// Planning conditions.
    pub preconds: Vec<FactCondition>,
    /// Conditions monitored during execution.
    pub exec_conds: Vec<FactCondition>,
    /// Ordered decomposition.
    pub subtasks: Vec<TaskHandle>,
}
impl MethodDraft {
    /// Start an empty method.
    pub fn new() -> Self {
        Self::default()
    }
    /// Append a planning condition.
    pub fn precond(mut self, condition: FactCondition) -> Self {
        self.preconds.push(condition);
        self
    }
    /// Append an execution monitor.
    pub fn exec_condition(mut self, condition: FactCondition) -> Self {
        self.exec_conds.push(condition);
        self
    }
    /// Append a task to the decomposition.
    pub fn subtask(mut self, task: TaskHandle) -> Self {
        self.subtasks.push(task);
        self
    }
}

/// Typed task handle returned by [HtnDomainBuilder].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TaskHandle(pub TaskId);

/// Draft storage for one compound task before flattening.
#[derive(Debug, Clone)]
struct CompoundDraft {
    methods: Vec<MethodDraft>,
}

/// Draft storage for one task before flattening.
#[derive(Debug, Clone)]
enum TaskDraft {
    Compound(CompoundDraft),
    Primitive {
        action: ActionId,
        default_target: TargetKey,
        target_fact: Option<FactKey>,
        preconds: Vec<FactCondition>,
        exec_conds: Vec<FactCondition>,
        effects: Vec<FactEffect>,
    },
    PausePlan,
}

/// Owned HTN domain validated by [HtnDomainBuilder::build].
#[derive(Debug, Clone)]
pub struct BuiltHtnDomain {
    pub(crate) domain: CompiledDomain<'static>,
    pub(crate) fact_names: BTreeMap<FactKey, String>,
    pub(crate) task_names: BTreeMap<TaskId, String>,
}

impl BuiltHtnDomain {
    /// Fact definitions.
    pub fn facts(&self) -> &[FactDef] {
        self.domain.facts()
    }

    /// Flattened task definitions.
    pub fn tasks(&self) -> &[TaskDef] {
        self.domain.tasks()
    }

    /// Flattened method definitions.
    pub fn methods(&self) -> &[MethodDef] {
        self.domain.methods()
    }

    /// Flattened subtask pool.
    pub fn subtasks(&self) -> &[TaskId] {
        self.domain.subtasks()
    }

    /// Flattened condition pool.
    pub fn conditions(&self) -> &[FactCondition] {
        self.domain.conditions()
    }

    /// Flattened effect pool.
    pub fn effects(&self) -> &[FactEffect] {
        self.domain.effects()
    }

    /// Authored fact names (offline metadata).
    pub fn fact_names(&self) -> &BTreeMap<FactKey, String> {
        &self.fact_names
    }

    /// Authored task names (offline metadata).
    pub fn task_names(&self) -> &BTreeMap<TaskId, String> {
        &self.task_names
    }

    /// Borrow as a validated runtime [CompiledDomain].
    pub fn domain(&self) -> &CompiledDomain<'static> {
        &self.domain
    }

    /// Consume this built domain and take ownership of the `'static` compiled tables
    /// (for direct wrapping in `Arc::new(...)` with `HtnPlanner::new_shared`).
    pub fn into_domain(self) -> CompiledDomain<'static> {
        self.domain
    }

    /// Consume this built domain into its runtime tables and authoring name maps.
    pub fn into_parts(
        self,
    ) -> (
        CompiledDomain<'static>,
        BTreeMap<FactKey, String>,
        BTreeMap<TaskId, String>,
    ) {
        (self.domain, self.fact_names, self.task_names)
    }
    /// Canonical identity of the compiled tables.
    pub fn hash(&self) -> [u8; 32] {
        self.domain.hash()
    }

    /// Encode this validated domain into a `SectionKind::HTN_DOMAIN` v1 wire payload.
    pub fn encode_wire_payload(&self) -> Result<Vec<u8>, CookError> {
        let len = domain_payload_len(&self.domain)?;
        let mut buf = vec![0u8; len];
        let written = encode_domain_payload(&self.domain, &mut buf)?;
        buf.truncate(written);
        Ok(buf)
    }
}

/// Ergonomic typed builder for authoring bounded total-order HTN domains offline.
#[derive(Debug, Default)]
pub struct HtnDomainBuilder {
    facts: Vec<FactDef>,
    tasks: Vec<TaskDraft>,
    fact_names: BTreeMap<FactKey, String>,
    task_names: BTreeMap<TaskId, String>,
    overflowed: bool,
    invalid_handle: bool,
    handle_errors: CookDiagnostics,
}

/// Fluent draft for authoring a primitive HTN task bound to a Core [ActionId].
#[derive(Debug, Clone)]
pub struct PrimitiveDraft {
    /// Core action proposed when this step executes.
    pub action: ActionId,
    /// Static target used when `target_fact` is `None`.
    pub default_target: TargetKey,
    /// Optional dynamic `FactKind::Target` fact resolving the runtime target.
    pub target_fact: Option<FactHandle>,
    /// Planning preconditions evaluated against shadow facts.
    pub preconds: Vec<FactCondition>,
    /// Executing conditions rechecked against committed facts while running.
    pub exec_conds: Vec<FactCondition>,
    /// Planning (`PlanOnly`) and execution (`PlanAndExecute`) effects.
    pub effects: Vec<FactEffect>,
}

impl PrimitiveDraft {
    /// Create a primitive draft bound to `action` with untargeted defaults.
    pub fn new(action: ActionId) -> Self {
        Self {
            action,
            default_target: TargetKey::None,
            target_fact: None,
            preconds: Vec::new(),
            exec_conds: Vec::new(),
            effects: Vec::new(),
        }
    }

    /// Set a static default target.
    pub fn target(mut self, target: TargetKey) -> Self {
        self.default_target = target;
        self
    }

    /// Resolve target dynamically from a `FactKind::Target` fact.
    pub fn target_fact(mut self, fact: FactHandle) -> Self {
        self.target_fact = Some(fact);
        self
    }

    /// Append a planning precondition.
    pub fn precond(mut self, cond: FactCondition) -> Self {
        self.preconds.push(cond);
        self
    }

    /// Append an executing condition.
    pub fn exec_cond(mut self, cond: FactCondition) -> Self {
        self.exec_conds.push(cond);
        self
    }

    /// Append an effect.
    pub fn effect(mut self, effect: FactEffect) -> Self {
        self.effects.push(effect);
        self
    }
}

impl HtnDomainBuilder {
    /// Create an empty HTN domain builder.
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_fact_key(&mut self) -> Option<FactKey> {
        if self.overflowed || self.facts.len() >= usize::from(u16::MAX) {
            self.overflowed = true;
            return None;
        }
        Some(FactKey(self.facts.len() as u16))
    }

    fn alloc_task_id(&mut self) -> Option<TaskId> {
        if self.overflowed || self.tasks.len() >= usize::from(u16::MAX) {
            self.overflowed = true;
            return None;
        }
        Some(TaskId(self.tasks.len() as u16))
    }

    /// Declare a boolean fact slot.
    pub fn add_bool_fact(&mut self, name: impl Into<String>, default: bool) -> FactHandle {
        let Some(key) = self.alloc_fact_key() else {
            return FactHandle(FactKey(u16::MAX));
        };
        self.facts.push(FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(default),
        });
        self.fact_names.insert(key, name.into());
        FactHandle(key)
    }

    /// Declare an integer fact slot.
    pub fn add_int_fact(&mut self, name: impl Into<String>, default: i32) -> FactHandle {
        let Some(key) = self.alloc_fact_key() else {
            return FactHandle(FactKey(u16::MAX));
        };
        self.facts.push(FactDef {
            kind: FactKind::Integer,
            default: FactValue::Integer(default),
        });
        self.fact_names.insert(key, name.into());
        FactHandle(key)
    }

    /// Declare a score fact slot.
    pub fn add_score_fact(
        &mut self,
        name: impl Into<String>,
        default: NormalizedScore,
    ) -> FactHandle {
        let Some(key) = self.alloc_fact_key() else {
            return FactHandle(FactKey(u16::MAX));
        };
        self.facts.push(FactDef {
            kind: FactKind::Score,
            default: FactValue::Score(default),
        });
        self.fact_names.insert(key, name.into());
        FactHandle(key)
    }

    /// Declare a target fact slot.
    pub fn add_target_fact(&mut self, name: impl Into<String>, default: TargetKey) -> FactHandle {
        let Some(key) = self.alloc_fact_key() else {
            return FactHandle(FactKey(u16::MAX));
        };
        self.facts.push(FactDef {
            kind: FactKind::Target,
            default: FactValue::Target(default),
        });
        self.fact_names.insert(key, name.into());
        FactHandle(key)
    }

    /// Declare a compound task (attach methods afterward via [Self::add_method]).
    pub fn add_compound(&mut self, name: impl Into<String>) -> TaskHandle {
        let Some(id) = self.alloc_task_id() else {
            return TaskHandle(TaskId(u16::MAX));
        };
        self.tasks.push(TaskDraft::Compound(CompoundDraft {
            methods: Vec::new(),
        }));
        self.task_names.insert(id, name.into());
        TaskHandle(id)
    }

    /// Append a static-priority method to an existing compound task.
    pub fn add_method(
        &mut self,
        compound: TaskHandle,
        preconds: impl Into<Vec<FactCondition>>,
        subtasks: impl IntoIterator<Item = TaskHandle>,
    ) -> Result<(), CookError> {
        self.add_method_draft(
            compound,
            MethodDraft {
                preconds: preconds.into(),
                exec_conds: Vec::new(),
                subtasks: subtasks.into_iter().collect(),
            },
        )
    }
    /// Attach a method and its execution monitors to a compound task.
    pub fn add_method_draft(
        &mut self,
        compound: TaskHandle,
        draft: MethodDraft,
    ) -> Result<(), CookError> {
        let count = self.tasks.len();
        let Some(TaskDraft::Compound(c)) = self.tasks.get_mut(usize::from(compound.0.0)) else {
            self.invalid_handle = true;
            self.handle_errors.error(
                Code::InvalidHandle,
                "method",
                alloc::format!("Expected a compound task, got {:?}", compound.0),
            );
            return Err(CookError::InvalidHandle);
        };

        let mut invalid = false;
        for &TaskHandle(id) in &draft.subtasks {
            if usize::from(id.0) >= count {
                invalid = true;
                self.handle_errors.error(
                    Code::InvalidHandle,
                    &self.task_names[&compound.0],
                    alloc::format!("Unknown subtask {id:?}"),
                );
            }
        }
        if invalid {
            self.invalid_handle = true;
            return Err(CookError::InvalidHandle);
        }
        c.methods.push(draft);
        Ok(())
    }

    /// Declare a primitive task bound to a Core [ActionId].
    pub fn add_primitive(&mut self, name: impl Into<String>, draft: PrimitiveDraft) -> TaskHandle {
        let Some(id) = self.alloc_task_id() else {
            return TaskHandle(TaskId(u16::MAX));
        };
        let name = name.into();
        if let Some(fact) = draft.target_fact
            && usize::from(fact.0.0) >= self.facts.len()
        {
            self.invalid_handle = true;
            self.handle_errors.error(
                Code::InvalidHandle,
                &name,
                alloc::format!("Unknown target fact {:?}", fact.0),
            );
        }
        self.tasks.push(TaskDraft::Primitive {
            action: draft.action,
            default_target: draft.default_target,
            target_fact: draft.target_fact.map(|h| h.0),
            preconds: draft.preconds,
            exec_conds: draft.exec_conds,
            effects: draft.effects,
        });
        self.task_names.insert(id, name);
        TaskHandle(id)
    }

    /// Declare an explicit `PausePlan` continuation boundary task.
    pub fn add_pause_plan(&mut self, name: impl Into<String>) -> TaskHandle {
        let Some(id) = self.alloc_task_id() else {
            return TaskHandle(TaskId(u16::MAX));
        };
        self.tasks.push(TaskDraft::PausePlan);
        self.task_names.insert(id, name.into());
        TaskHandle(id)
    }

    /// Flatten and self-validate through [`CompiledDomain::bind_owned`].
    ///
    /// # Errors
    ///
    /// Returns [`CookError::CapacityExceeded`] on table overflow, [`CookError::InvalidHandle`] if
    /// any fact or task handle was invalid, or [`CookError::Htn`] if runtime domain validation
    /// fails.
    pub fn build(self) -> Result<BuiltHtnDomain, CookError> {
        if self.overflowed {
            return Err(CookError::CapacityExceeded);
        }
        if self.invalid_handle {
            return Err(CookError::InvalidHandle);
        }
        let mut tasks = Vec::with_capacity(self.tasks.len());
        let mut methods = Vec::new();
        let mut subtasks = Vec::new();
        let mut conditions = Vec::new();
        let mut effects = Vec::new();

        for draft in self.tasks {
            match draft {
                TaskDraft::Compound(c) => {
                    let (method_start, method_len) = htn_range(methods.len(), c.methods.len())?;
                    for (idx, method) in c.methods.into_iter().enumerate() {
                        let (precond_start, precond_len) =
                            append(&mut conditions, method.preconds)?;
                        let (exec_cond_start, exec_cond_len) =
                            append(&mut conditions, method.exec_conds)?;
                        let subs = method.subtasks.into_iter().map(|h| h.0).collect();
                        let (subtask_start, subtask_len) = append(&mut subtasks, subs)?;
                        methods.push(MethodDef {
                            method_index: idx as u16,
                            precond_start,
                            precond_len,
                            exec_cond_start,
                            exec_cond_len,
                            subtask_start,
                            subtask_len,
                        });
                    }
                    tasks.push(TaskDef::Compound {
                        method_start,
                        method_len,
                    });
                }
                TaskDraft::Primitive {
                    action,
                    default_target,
                    target_fact,
                    preconds,
                    exec_conds,
                    effects: effs,
                } => {
                    let (precond_start, precond_len) = append(&mut conditions, preconds)?;
                    let (exec_cond_start, exec_cond_len) = append(&mut conditions, exec_conds)?;
                    let (effect_start, effect_len) = append(&mut effects, effs)?;
                    tasks.push(TaskDef::Primitive {
                        action,
                        default_target,
                        target_fact,
                        precond_start,
                        precond_len,
                        exec_cond_start,
                        exec_cond_len,
                        effect_start,
                        effect_len,
                    });
                }
                TaskDraft::PausePlan => tasks.push(TaskDef::PausePlan),
            }
        }

        let domain = CompiledDomain::bind_owned(DomainSpec {
            facts: &self.facts,
            tasks: &tasks,
            methods: &methods,
            subtasks: &subtasks,
            conditions: &conditions,
            effects: &effects,
        })?;
        Ok(BuiltHtnDomain {
            domain,
            fact_names: self.fact_names,
            task_names: self.task_names,
        })
    }
}

impl HtnDomainBuilder {
    /// Check fact types, references and table limits without consuming the drafts.
    pub fn diagnose(&self) -> CookDiagnostics {
        use krisix_htn::domain::FactEffectOp;
        let mut out = self.handle_errors.clone();
        if self.overflowed {
            out.error(Code::CapacityExceeded, "HTN", "Fact or task table overflow");
        }
        if self.facts.is_empty() {
            out.error(Code::HtnInvalidDomain, "facts", "Declare at least one fact");
        }
        if self.tasks.is_empty() {
            out.error(Code::HtnInvalidDomain, "tasks", "Declare at least one task");
        }
        let mut used = vec![false; self.facts.len()];
        for (id, name) in &self.task_names {
            let mut check = |key: FactKey, expected: FactKind| {
                let i = usize::from(key.0);
                if let Some(fact) = self.facts.get(i) {
                    used[i] = true;
                    if fact.kind != expected {
                        out.error(
                            Code::HtnInvalidDomain,
                            name,
                            alloc::format!("Fact '{}' must be {expected:?}", self.fact_names[&key]),
                        );
                    }
                } else {
                    out.error(
                        Code::HtnInvalidDomain,
                        name,
                        alloc::format!("Unknown {key:?}"),
                    );
                }
            };
            let too_long = |len: usize| len > usize::from(u16::MAX);
            let overflow = match &self.tasks[usize::from(id.0)] {
                TaskDraft::Compound(c) => {
                    for method in &c.methods {
                        for cond in method.preconds.iter().chain(&method.exec_conds) {
                            check_condition(*cond, &self.facts, &mut check);
                        }
                    }
                    if c.methods.is_empty() {
                        out.warn(Code::HtnEmptyCompound, name, "Compound task has no methods");
                    }
                    too_long(c.methods.len())
                        || c.methods.iter().any(|m| {
                            too_long(m.preconds.len())
                                || too_long(m.subtasks.len())
                                || too_long(m.exec_conds.len())
                        })
                }
                TaskDraft::Primitive {
                    target_fact,
                    preconds,
                    exec_conds,
                    effects,
                    ..
                } => {
                    if let Some(key) = target_fact
                        && usize::from(key.0) < self.facts.len()
                    {
                        check(*key, FactKind::Target);
                    }
                    for cond in preconds.iter().chain(exec_conds) {
                        check_condition(*cond, &self.facts, &mut check);
                    }
                    for effect in effects {
                        let kind = match effect.op {
                            FactEffectOp::AddInt(_) => FactKind::Integer,
                            FactEffectOp::Set(v) => v.kind(),
                            FactEffectOp::CopyFact(src) => {
                                let kind = fact_kind(&self.facts, effect.key);
                                check(src, kind);
                                kind
                            }
                            FactEffectOp::AddScore(_) => FactKind::Score,
                        };
                        check(effect.key, kind);
                    }
                    [preconds.len(), exec_conds.len(), effects.len()]
                        .into_iter()
                        .any(too_long)
                }
                TaskDraft::PausePlan => false,
            };
            if let TaskDraft::Primitive { effects, .. } = &self.tasks[usize::from(id.0)]
                && effects
                    .iter()
                    .any(|e| matches!(e.op, FactEffectOp::AddScore(d) if !d.is_finite()))
            {
                out.error(Code::HtnInvalidDomain, name, "Score delta must be finite");
            }
            if overflow {
                out.error(Code::CapacityExceeded, name, "Task range exceeds u16");
            }
        }
        for (id, name) in &self.fact_names {
            if !used[usize::from(id.0)] {
                out.warn(Code::HtnUnusedFact, name, "Fact is never referenced");
            }
        }
        out
    }
}
fn htn_range(offset: usize, count: usize) -> Result<(u32, u16), CookError> {
    let range = crate::lower::table_range(offset, count)?;
    let len = u16::try_from(range.len).map_err(|_| CookError::CapacityExceeded)?;
    Ok((range.start, len))
}

fn append<T>(table: &mut Vec<T>, items: Vec<T>) -> Result<(u32, u16), CookError> {
    let range = htn_range(table.len(), items.len())?;
    table.extend(items);
    Ok(range)
}

fn fact_kind(facts: &[FactDef], key: FactKey) -> FactKind {
    facts
        .get(usize::from(key.0))
        .map_or(FactKind::Bool, |f| f.kind)
}
fn check_condition(
    cond: FactCondition,
    facts: &[FactDef],
    check: &mut impl FnMut(FactKey, FactKind),
) {
    use FactCondition::*;
    match cond {
        Eq { key, value } | Ne { key, value } => check(key, value.kind()),
        IntGte { key, .. } | IntLte { key, .. } => check(key, FactKind::Integer),
        ScoreGte { key, .. } | ScoreLte { key, .. } | ScoreGt(key, _) | ScoreLt(key, _) => {
            check(key, FactKind::Score)
        }
        CompareFacts { lhs, rhs, op } => {
            let kind = match (op, fact_kind(facts, lhs)) {
                (FactCompareOp::Eq | FactCompareOp::Ne, k) => k,
                (_, FactKind::Score) => FactKind::Score,
                _ => FactKind::Integer,
            };
            check(lhs, kind);
            check(rhs, kind);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_domain_exposes_lowered_tables_and_names() {
        use krisix_htn::{EffectType, domain::FactEffectOp};

        let mut builder = HtnDomainBuilder::new();
        let ammo = builder.add_int_fact("ammo", 1);
        let root = builder.add_compound("root");
        let condition = FactCondition::IntGte {
            key: ammo.0,
            min: 1,
        };
        let effect = FactEffect {
            key: ammo.0,
            op: FactEffectOp::AddInt(-1),
            effect_type: EffectType::PlanAndExecute,
        };
        let fire = builder.add_primitive("fire", PrimitiveDraft::new(ActionId(0)).effect(effect));
        builder.add_method(root, [condition], [fire]).unwrap();
        let built = builder.build().unwrap();

        assert_eq!(built.facts()[0].default, FactValue::Integer(1));
        assert_eq!(built.tasks().len(), 2);
        assert_eq!(built.methods()[0].subtask_len, 1);
        assert_eq!(built.subtasks(), &[fire.0]);
        assert_eq!(built.conditions(), &[condition]);
        assert_eq!(built.effects(), &[effect]);
        assert_eq!(built.fact_names()[&ammo.0], "ammo");
        assert_eq!(built.task_names()[&fire.0], "fire");
    }
}
