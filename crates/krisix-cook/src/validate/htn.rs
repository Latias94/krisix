use super::{CookDiagnostics, DiagnosticCode as Code};
use crate::{CookError, builder::BuiltBrain, htn_builder::BuiltHtnDomain};
use alloc::{format, vec};
use krisix::{
    brain::CompiledBrain,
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

// Visit the effect pool once, even for decoded domains with overlapping task ranges.
fn check(brain: &CompiledBrain<'_>, domain: &CompiledDomain<'_>, mut emit: impl FnMut(Issue)) {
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
            issue(Code::HtnUnknownAction);
            continue;
        };
        let keyed = a
            .quota_pool
            .is_some_and(|pool| brain.quota_pools()[usize::from(pool.0)].keyed_by_target_slot);
        if a.targeted != (target_fact.is_some() || default_target != TargetKey::None) {
            issue(Code::HtnTargetMismatch);
        }
        if !keyed {
            continue;
        }
        if let Some(key) = target_fact {
            // Domain binding guarantees a valid Target fact. None is an unset dynamic value.
            let index = usize::from(key.0);
            consumers[index].get_or_insert((task, action));
            if !matches!(
                domain.facts()[index].default,
                FactValue::Target(TargetKey::Slot(_) | TargetKey::None)
            ) {
                issue(Code::HtnSlotQuotaViolation);
            }
        } else if !matches!(default_target, TargetKey::Slot(_)) {
            issue(Code::HtnSlotQuotaViolation);
        }
    }
    for (index, e) in domain.effects().iter().enumerate() {
        if let Some((task, action)) = consumers[usize::from(e.key.0)]
            && matches!(
                e.op,
                FactEffectOp::Set(FactValue::Target(TargetKey::Entity(_) | TargetKey::Cell(_)))
            )
        {
            emit(Issue {
                code: Code::HtnSlotQuotaViolation,
                task,
                action,
                fact: Some(e.key),
                effect: Some(index),
            });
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
            _ => format!("{target} must provide a slot for task '{task}' and action '{action}'"),
        };
        let subject = issue.effect.map_or_else(
            || task.clone(),
            |i| format!("{} effect[{i}]", dom.task_names()[&writers[i]]),
        );
        report.error(issue.code, subject, message);
    });
}
