use super::*;
use krisix_htn::{
    EffectType, FactKind, FactValue,
    domain::{FactCompareOp, FactCondition, FactEffect, FactEffectOp},
};
choices!(FactKindDoc, FactKind, Bool, Integer, Score, Target);
choices!(FactCompareOpDoc, FactCompareOp, Eq, Ne, Lt, Le, Gt, Ge);
choices!(EffectTypeDoc, EffectType, PlanAndExecute, PlanOnly);
/// Planning domain resolved against a Core brain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HtnDocument {
    /// Fact declarations.
    pub facts: Vec<FactDoc>,
    /// Task declarations.
    pub tasks: Vec<TaskDoc>,
}
/// Typed fact declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactDoc {
    /// Unique fact name.
    pub name: String,
    /// Required storage type.
    pub kind: FactKindDoc,
    /// Initial literal.
    pub default: FactValueDoc,
}
/// Typed fact literal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum FactValueDoc {
    /// Predicate.
    Bool(bool),
    /// Counter.
    Integer(i32),
    /// Normalized score.
    Score(f32),
    /// Stable target.
    Target(TargetDoc),
}
/// Named task declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskDoc {
    /// Unique task name.
    pub name: String,
    /// Task definition.
    pub kind: TaskKindDoc,
}
/// Task decomposition or primitive action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TaskKindDoc {
    /// Core action.
    Primitive(PrimitiveDoc),
    /// Ordered alternatives.
    Compound {
        /// Methods.
        methods: Vec<MethodDoc>,
    },
    /// Suspend decomposition.
    PausePlan,
}
/// Executable planning step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrimitiveDoc {
    /// Core action name.
    pub action: String,
    /// Static target when no fact is supplied.
    #[serde(default)]
    pub target: TargetDoc,
    /// Dynamic target fact name.
    pub target_fact: Option<String>,
    /// Planning tests.
    #[serde(default)]
    pub preconditions: Vec<FactConditionDoc>,
    /// Execution monitors.
    #[serde(default)]
    pub exec_conditions: Vec<FactConditionDoc>,
    /// Ordered fact updates.
    #[serde(default)]
    pub effects: Vec<FactEffectDoc>,
}
/// Compound task alternative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MethodDoc {
    /// Planning tests.
    #[serde(default)]
    pub preconditions: Vec<FactConditionDoc>,
    /// Execution monitors.
    #[serde(default)]
    pub exec_conditions: Vec<FactConditionDoc>,
    /// Subtask names in execution order.
    pub subtasks: Vec<String>,
}
/// Predicate on one or two named facts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum FactConditionDoc {
    /// Exact equality.
    Eq {
        /// Fact.
        fact: String,
        /// Value.
        value: FactValueDoc,
    },
    /// Inequality.
    Ne {
        /// Fact.
        fact: String,
        /// Value.
        value: FactValueDoc,
    },
    /// Inclusive lower bound.
    IntGte {
        /// Fact.
        fact: String,
        /// Min.
        min: i32,
    },
    /// Inclusive upper bound.
    IntLte {
        /// Fact.
        fact: String,
        /// Max.
        max: i32,
    },
    /// Inclusive lower bound.
    ScoreGte {
        /// Fact.
        fact: String,
        /// Min.
        min: f32,
    },
    /// Inclusive upper bound.
    ScoreLte {
        /// Fact.
        fact: String,
        /// Max.
        max: f32,
    },
    /// Exclusive lower bound.
    ScoreGt {
        /// Fact.
        fact: String,
        /// Min.
        min: f32,
    },
    /// Exclusive upper bound.
    ScoreLt {
        /// Fact.
        fact: String,
        /// Max.
        max: f32,
    },
    /// Compare two facts.
    CompareFacts {
        /// Lhs.
        lhs: String,
        /// Rhs.
        rhs: String,
        /// Op.
        op: FactCompareOpDoc,
    },
}
/// One fact mutation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactEffectDoc {
    /// Destination fact.
    pub fact: String,
    /// Operation.
    pub op: FactEffectOpDoc,
    /// When to apply the update.
    #[serde(default)]
    pub effect_type: EffectTypeDoc,
}
/// Fact mutation operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum FactEffectOpDoc {
    /// Replace value.
    Set(FactValueDoc),
    /// Add integer delta.
    AddInt(i32),
    /// Copy another named fact.
    CopyFact(String),
    /// Add score delta.
    AddScore(f32),
}
impl FactValueDoc {
    fn lower(&self) -> Checked<FactValue> {
        Ok(match *self {
            Self::Bool(v) => FactValue::Bool(v),
            Self::Integer(v) => FactValue::Integer(v),
            Self::Score(v) => {
                FactValue::Score(score_at(v, Code::HtnInvalidDomain, "htn.fact.score")?)
            }
            Self::Target(v) => FactValue::Target(v.into()),
        })
    }
}
impl FactConditionDoc {
    fn lower(&self, facts: &Names<'_, FactHandle>) -> Checked<FactCondition> {
        Ok(match self {
            Self::Eq { fact, value } => facts.get(fact)?.equals(value.lower()?),
            Self::Ne { fact, value } => FactCondition::Ne {
                key: facts.get(fact)?.0,
                value: value.lower()?,
            },
            Self::IntGte { fact, min } => FactCondition::IntGte {
                key: facts.get(fact)?.0,
                min: *min,
            },
            Self::IntLte { fact, max } => FactCondition::IntLte {
                key: facts.get(fact)?.0,
                max: *max,
            },
            Self::ScoreGte { fact, min } => FactCondition::ScoreGte {
                key: facts.get(fact)?.0,
                min: score_at(
                    *min,
                    Code::HtnInvalidDomain,
                    format_args!("htn.conditions[{fact}].min"),
                )?,
            },
            Self::ScoreLte { fact, max } => FactCondition::ScoreLte {
                key: facts.get(fact)?.0,
                max: score_at(
                    *max,
                    Code::HtnInvalidDomain,
                    format_args!("htn.conditions[{fact}].max"),
                )?,
            },
            Self::ScoreGt { fact, min } => facts.get(fact)?.score_gt(score_at(
                *min,
                Code::HtnInvalidDomain,
                format_args!("htn.conditions[{fact}].min"),
            )?),
            Self::ScoreLt { fact, max } => facts.get(fact)?.score_lt(score_at(
                *max,
                Code::HtnInvalidDomain,
                format_args!("htn.conditions[{fact}].max"),
            )?),
            Self::CompareFacts { lhs, rhs, op } => {
                facts.get(lhs)?.compare_with(facts.get(rhs)?, (*op).into())
            }
        })
    }
}
impl FactEffectDoc {
    fn lower(&self, facts: &Names<'_, FactHandle>) -> Checked<FactEffect> {
        let op = match &self.op {
            FactEffectOpDoc::Set(value) => FactEffectOp::Set(value.lower()?),
            FactEffectOpDoc::AddInt(d) => FactEffectOp::AddInt(*d),
            FactEffectOpDoc::CopyFact(src) => FactEffectOp::CopyFact(facts.get(src)?.0),
            FactEffectOpDoc::AddScore(d) => FactEffectOp::AddScore(*d),
        };
        Ok(FactEffect {
            key: facts.get(&self.fact)?.0,
            op,
            effect_type: self.effect_type.into(),
        })
    }
}
impl HtnDocument {
    /// Bind the domain and check action, target and quota contracts against Core.
    pub fn compile(&self, brain: &BuiltBrain) -> Result<BuiltHtnDomain, CookDiagnostics> {
        let domain = self.build(brain, &mut CookDiagnostics::default())?;
        let report = diagnose_bundle(brain, &BundleExtras::new().with_htn_domain(&domain));
        if report.has_errors() {
            Err(report)
        } else {
            Ok(domain)
        }
    }
    pub(super) fn build(
        &self,
        brain: &BuiltBrain,
        report: &mut CookDiagnostics,
    ) -> Checked<BuiltHtnDomain> {
        let mut b = HtnDomainBuilder::new();
        let actions = Names::symbols("Core action", &brain.symbols.actions)?;
        let mut facts = Names::new("fact");
        for f in &self.facts {
            let v = f.default.lower()?;
            if v.kind() != FactKind::from(f.kind) {
                return Err(failure(
                    Code::HtnInvalidDomain,
                    &f.name,
                    "Default does not match declared fact kind",
                ));
            }
            let id = match v {
                FactValue::Bool(v) => b.add_bool_fact(&f.name, v),
                FactValue::Integer(v) => b.add_int_fact(&f.name, v),
                FactValue::Score(v) => b.add_score_fact(&f.name, v),
                FactValue::Target(v) => b.add_target_fact(&f.name, v),
            };
            facts.insert(&f.name, id)?;
        }
        let mut tasks = Names::new("task");
        for t in &self.tasks {
            let id = match &t.kind {
                TaskKindDoc::PausePlan => b.add_pause_plan(&t.name),
                TaskKindDoc::Compound { .. } => b.add_compound(&t.name),
                TaskKindDoc::Primitive(p) => {
                    let action = actions.get(&p.action).map_err(|_| {
                        failure(
                            Code::HtnUnknownAction,
                            &t.name,
                            format!("Unknown Core action '{}'", p.action),
                        )
                    })?;
                    let mut draft = PrimitiveDraft::new(action).target(p.target.into());
                    draft.target_fact = facts.optional(&p.target_fact)?;
                    for c in &p.preconditions {
                        draft = draft.precond(c.lower(&facts)?);
                    }
                    for c in &p.exec_conditions {
                        draft = draft.exec_cond(c.lower(&facts)?);
                    }
                    for e in &p.effects {
                        draft = draft.effect(e.lower(&facts)?);
                    }
                    b.add_primitive(&t.name, draft)
                }
            };
            tasks.insert(&t.name, id)?;
        }
        for t in &self.tasks {
            if let TaskKindDoc::Compound { methods } = &t.kind {
                for m in methods {
                    let mut draft = MethodDraft::new();
                    for c in &m.preconditions {
                        draft = draft.precond(c.lower(&facts)?);
                    }
                    for c in &m.exec_conditions {
                        draft = draft.exec_condition(c.lower(&facts)?);
                    }
                    for n in &m.subtasks {
                        draft = draft.subtask(tasks.get(n)?);
                    }
                    b.add_method_draft(tasks.get(&t.name)?, draft)
                        .map_err(|e| {
                            build_failure(
                                Code::HtnInvalidDomain,
                                &format!("htn.tasks[{}].methods", t.name),
                                e,
                            )
                        })?;
                }
            }
        }
        report.extend(b.diagnose());
        if report.has_errors() {
            return Err(core::mem::take(report));
        }
        b.build()
            .map_err(|e| build_failure(Code::HtnInvalidDomain, "htn", e))
    }
}
