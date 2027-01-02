use super::{CookDiagnostics, DiagnosticCode as Code};
use crate::{CookError, builder::BuiltBrain, htn_builder::BuiltHtnDomain};
use alloc::{format, vec, vec::Vec};
use krisix::{
    brain::{CompiledBrain, QuotaKeying},
    identity::{ActionId, TargetKey},
};
use krisix_htn::{
    FactKey, FactValue,
    domain::{CompiledDomain, FactEffectOp, TaskDef, TaskId},
};

struct Issue {
    code: Code,
    task: TaskId,
    action: ActionId,
    fact: Option<FactKey>,
    effect: Option<usize>,
}

// Scan the flat effect pool independently of potentially overlapping task ranges.
fn check(brain: &CompiledBrain<'_>, domain: &CompiledDomain<'_>, mut emit: impl FnMut(Issue)) {
    // Propagate each independent constraint even if the same fact feeds multiple actions.
    for rule in [QuotaKeying::ByTargetSlot, QuotaKeying::ByVantageCell] {
        let violation = if rule == QuotaKeying::ByTargetSlot {
            Code::HtnSlotQuotaViolation
        } else {
            Code::HtnVantageQuotaViolation
        };
        let valid_default = |index: usize| {
            matches!(domain.facts()[index].default, FactValue::Target(t)
                if t == TargetKey::None || rule.accepts_target(t))
        };
        let mut consumers = vec![None; domain.facts().len()];
        for (i, def) in domain.tasks().iter().enumerate() {
            let TaskDef::Primitive {
                action,
                default_target,
                target_fact,
                ..
            } = *def
            else {
                continue;
            };
            let task = TaskId(i as u16);
            let mut issue = |code| {
                emit(Issue {
                    code,
                    task,
                    action,
                    fact: target_fact,
                    effect: None,
                })
            };
            let Some(a) = brain.actions().get(usize::from(action.0)) else {
                if rule == QuotaKeying::ByTargetSlot {
                    issue(Code::HtnUnknownAction);
                }
                continue;
            };
            let constrained = a.quota_bindings.iter().any(|pool| {
                match brain.quota_pools()[usize::from(pool.0)].keying {
                    QuotaKeying::ByTargetSlot | QuotaKeying::ByGroupAndSlot => {
                        rule == QuotaKeying::ByTargetSlot
                    }
                    QuotaKeying::ByVantageCell | QuotaKeying::ByGroupAndVantageCell => {
                        rule == QuotaKeying::ByVantageCell
                    }
                    _ => false,
                }
            });
            if rule == QuotaKeying::ByTargetSlot
                && a.targeted != (target_fact.is_some() || default_target != TargetKey::None)
            {
                issue(Code::HtnTargetMismatch);
            }
            if !constrained {
                continue;
            }
            if let Some(key) = target_fact {
                // Domain binding guarantees a valid Target fact. None is an unset dynamic value.
                let index = usize::from(key.0);
                consumers[index].get_or_insert((task, action));
                if !valid_default(index) {
                    issue(violation);
                }
            } else if !rule.accepts_target(default_target) {
                issue(violation);
            }
        }
        if consumers.iter().all(Option::is_none) {
            continue;
        }
        // Propagate target requirements backwards through copies, including cycles.
        let mut sources = vec![Vec::new(); consumers.len()];
        for e in domain.effects() {
            if let FactEffectOp::CopyFact(src) = e.op {
                sources[usize::from(e.key.0)].push(usize::from(src.0));
            }
        }
        let mut pending: Vec<_> = consumers
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.map(|pair| (i, pair)))
            .collect();
        while let Some((i, (task, action))) = pending.pop() {
            for &src in &sources[i] {
                if consumers[src].is_none() {
                    consumers[src] = Some((task, action));
                    if !valid_default(src) {
                        emit(Issue {
                            code: violation,
                            task,
                            action,
                            fact: Some(FactKey(src as u16)),
                            effect: None,
                        });
                    }
                    pending.push((src, (task, action)));
                }
            }
        }
        for (index, e) in domain.effects().iter().enumerate() {
            if let Some((task, action)) = consumers[usize::from(e.key.0)]
                && let FactEffectOp::Set(FactValue::Target(target)) = e.op
                && target != TargetKey::None
                && !rule.accepts_target(target)
            {
                emit(Issue {
                    code: violation,
                    task,
                    action,
                    fact: Some(e.key),
                    effect: Some(index),
                });
            }
        }
    }
}

pub(crate) fn validate_htn_against_brain(
    brain: &CompiledBrain<'_>,
    domain: &CompiledDomain<'_>,
) -> Result<(), CookError> {
    let mut result = Ok(());
    check(brain, domain, |_| {
        result = Err(CookError::CrossAssetMismatch)
    });
    result
}

pub(super) fn diagnose(built: &BuiltBrain, dom: &BuiltHtnDomain, report: &mut CookDiagnostics) {
    // Builder-owned effect ranges are disjoint and in task order.
    let mut writers = vec![TaskId(0); dom.effects().len()];
    for (i, t) in dom.tasks().iter().enumerate() {
        if let TaskDef::Primitive {
            effect_start,
            effect_len,
            ..
        } = *t
        {
            writers[effect_start as usize..][..usize::from(effect_len)].fill(TaskId(i as u16));
        }
    }
    check(&built.brain, dom.domain(), |issue| {
        let task = &dom.task_names()[&issue.task];
        let action = built
            .symbols
            .action_name(issue.action)
            .map_or_else(|| format!("{:?}", issue.action), Into::into);
        let target = issue.fact.map_or_else(
            || "static target".into(),
            |key| format!("fact '{}'", dom.fact_names()[&key]),
        );
        let message = match issue.code {
            Code::HtnUnknownAction => format!("Unknown Core action {action}"),
            Code::HtnTargetMismatch => {
                format!("{target} conflicts with targeting for action '{action}'")
            }
            Code::HtnVantageQuotaViolation => format!(
                "{target} must provide a vantage cell for task '{task}' and action '{action}'"
            ),
            _ => format!("{target} must provide a slot for task '{task}' and action '{action}'"),
        };
        let subject = issue.effect.map_or_else(
            || task.clone(),
            |i| format!("{} effect[{i}]", dom.task_names()[&writers[i]]),
        );
        report.error(issue.code, subject, message);
    });
}
