//! Typed offline HTN domain builder producing validated flat specs and `SectionKind::HTN_DOMAIN` payloads.

#[cfg(all(feature = "alloc", feature = "htn"))]
use alloc::{collections::BTreeMap, string::String, vec, vec::Vec};

#[cfg(all(feature = "alloc", feature = "htn"))]
use krisix::{
    identity::{ActionId, TargetKey},
    score::NormalizedScore,
};
#[cfg(all(feature = "alloc", feature = "htn"))]
use krisix_htn::{
    FactKey, FactKind, FactValue,
    domain::{
        CompiledDomain, DomainSpec, FactCondition, FactDef, FactEffect, MethodDef, TaskDef, TaskId,
    },
    wire_section::{domain_payload_len, encode_domain_payload},
};

#[cfg(all(feature = "alloc", feature = "htn"))]
use crate::CookError;

/// Typed fact handle returned by [HtnDomainBuilder].
#[cfg(all(feature = "alloc", feature = "htn"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct FactHandle(pub FactKey);

/// Typed task handle returned by [HtnDomainBuilder].
#[cfg(all(feature = "alloc", feature = "htn"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TaskHandle(pub TaskId);

/// Draft storage for one compound task before flattening.
#[cfg(all(feature = "alloc", feature = "htn"))]
#[derive(Debug, Clone)]
struct CompoundDraft {
    methods: Vec<(Vec<FactCondition>, Vec<TaskId>)>,
}

/// Draft storage for one task before flattening.
#[cfg(all(feature = "alloc", feature = "htn"))]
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
#[cfg(all(feature = "alloc", feature = "htn"))]
#[derive(Debug, Clone)]
pub struct BuiltHtnDomain {
    pub(crate) facts: Vec<FactDef>,
    pub(crate) tasks: Vec<TaskDef>,
    pub(crate) methods: Vec<MethodDef>,
    pub(crate) subtasks: Vec<TaskId>,
    pub(crate) conditions: Vec<FactCondition>,
    pub(crate) effects: Vec<FactEffect>,
    pub(crate) fact_names: BTreeMap<FactKey, String>,
    pub(crate) task_names: BTreeMap<TaskId, String>,
}

#[cfg(all(feature = "alloc", feature = "htn"))]
impl BuiltHtnDomain {
    /// Fact definitions.
    pub fn facts(&self) -> &[FactDef] {
        &self.facts
    }

    /// Flattened task definitions.
    pub fn tasks(&self) -> &[TaskDef] {
        &self.tasks
    }

    /// Flattened method definitions.
    pub fn methods(&self) -> &[MethodDef] {
        &self.methods
    }

    /// Flattened subtask pool.
    pub fn subtasks(&self) -> &[TaskId] {
        &self.subtasks
    }

    /// Flattened condition pool.
    pub fn conditions(&self) -> &[FactCondition] {
        &self.conditions
    }

    /// Flattened effect pool.
    pub fn effects(&self) -> &[FactEffect] {
        &self.effects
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
    pub fn bind(&self) -> Result<CompiledDomain<'_>, CookError> {
        CompiledDomain::bind(DomainSpec {
            facts: &self.facts,
            tasks: &self.tasks,
            methods: &self.methods,
            subtasks: &self.subtasks,
            conditions: &self.conditions,
            effects: &self.effects,
        })
        .map_err(CookError::Htn)
    }

    /// Encode this validated domain into a `SectionKind::HTN_DOMAIN` v1 wire payload.
    pub fn encode_wire_payload(&self) -> Result<Vec<u8>, CookError> {
        let domain = self.bind()?;
        let len = domain_payload_len(&domain).map_err(CookError::Htn)?;
        let mut buf = vec![0u8; len];
        let written = encode_domain_payload(&domain, &mut buf).map_err(CookError::Htn)?;
        buf.truncate(written);
        Ok(buf)
    }
}

/// Ergonomic typed builder for authoring bounded total-order HTN domains offline.
#[cfg(all(feature = "alloc", feature = "htn"))]
#[derive(Debug, Default)]
pub struct HtnDomainBuilder {
    facts: Vec<FactDef>,
    tasks: Vec<TaskDraft>,
    fact_names: BTreeMap<FactKey, String>,
    task_names: BTreeMap<TaskId, String>,
    overflowed: bool,
}

/// Fluent draft for authoring a primitive HTN task bound to a Core [ActionId].
#[cfg(all(feature = "alloc", feature = "htn"))]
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

#[cfg(all(feature = "alloc", feature = "htn"))]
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

#[cfg(all(feature = "alloc", feature = "htn"))]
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
        let Some(TaskDraft::Compound(c)) = self.tasks.get_mut(usize::from(compound.0.0)) else {
            return Err(CookError::Htn(krisix_htn::HtnError::InvalidDomain));
        };
        c.methods
            .push((preconds.into(), subtasks.into_iter().map(|h| h.0).collect()));
        Ok(())
    }

    /// Declare a primitive task bound to a Core [ActionId].
    pub fn add_primitive(&mut self, name: impl Into<String>, draft: PrimitiveDraft) -> TaskHandle {
        let Some(id) = self.alloc_task_id() else {
            return TaskHandle(TaskId(u16::MAX));
        };
        self.tasks.push(TaskDraft::Primitive {
            action: draft.action,
            default_target: draft.default_target,
            target_fact: draft.target_fact.map(|h| h.0),
            preconds: draft.preconds,
            exec_conds: draft.exec_conds,
            effects: draft.effects,
        });
        self.task_names.insert(id, name.into());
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

    /// Flatten and self-validate through `krisix_htn::domain::CompiledDomain::bind`.
    pub fn build(self) -> Result<BuiltHtnDomain, CookError> {
        if self.overflowed {
            return Err(CookError::CapacityExceeded);
        }
        let mut tasks = Vec::with_capacity(self.tasks.len());
        let mut methods = Vec::new();
        let mut subtasks = Vec::new();
        let mut conditions = Vec::new();
        let mut effects = Vec::new();

        for draft in self.tasks {
            match draft {
                TaskDraft::Compound(c) => {
                    let method_start =
                        u32::try_from(methods.len()).map_err(|_| CookError::CapacityExceeded)?;
                    let method_len =
                        u16::try_from(c.methods.len()).map_err(|_| CookError::CapacityExceeded)?;
                    for (idx, (pre, subs)) in c.methods.into_iter().enumerate() {
                        let precond_start = u32::try_from(conditions.len())
                            .map_err(|_| CookError::CapacityExceeded)?;
                        let precond_len =
                            u16::try_from(pre.len()).map_err(|_| CookError::CapacityExceeded)?;
                        conditions.extend(pre);
                        let subtask_start = u32::try_from(subtasks.len())
                            .map_err(|_| CookError::CapacityExceeded)?;
                        let subtask_len =
                            u16::try_from(subs.len()).map_err(|_| CookError::CapacityExceeded)?;
                        subtasks.extend(subs);
                        methods.push(MethodDef {
                            method_index: idx as u16,
                            precond_start,
                            precond_len,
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
                    let precond_start =
                        u32::try_from(conditions.len()).map_err(|_| CookError::CapacityExceeded)?;
                    let precond_len =
                        u16::try_from(preconds.len()).map_err(|_| CookError::CapacityExceeded)?;
                    conditions.extend(preconds);
                    let exec_cond_start =
                        u32::try_from(conditions.len()).map_err(|_| CookError::CapacityExceeded)?;
                    let exec_cond_len =
                        u16::try_from(exec_conds.len()).map_err(|_| CookError::CapacityExceeded)?;
                    conditions.extend(exec_conds);
                    let effect_start =
                        u32::try_from(effects.len()).map_err(|_| CookError::CapacityExceeded)?;
                    let effect_len =
                        u16::try_from(effs.len()).map_err(|_| CookError::CapacityExceeded)?;
                    effects.extend(effs);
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

        let built = BuiltHtnDomain {
            facts: self.facts,
            tasks,
            methods,
            subtasks,
            conditions,
            effects,
            fact_names: self.fact_names,
            task_names: self.task_names,
        };
        let _ = built.bind()?;
        Ok(built)
    }
}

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
