//! Frozen v1 wire section codecs for HTN domains (`KRISIXBN v1`) and planner checkpoints
//! including multi-agent sets (`KRISIXCP v1` and `KRISIXDL v1`, ADR-0007 and ADR-0008).
//!
//! All encoding and checkpoint decoding paths are `#![no_std]` and zero-allocation.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use krisix::{
    identity::{ActionId, ActivationId, AgentId, ChannelId, ExecutionId},
    intent::FeedbackKey,
    score::NormalizedScore,
    snapshot::CanonicalHasher,
    tick::Tick,
    wire::{WireError, WireReader, WireWriter},
};

#[cfg(feature = "alloc")]
use crate::{
    EffectType, FactKind,
    domain::{DomainSpec, FactCompareOp, FactDef, FactEffect, MethodDef},
};
use crate::{
    FactKey, FactValue, HtnError, PlanOutcome, PlannerLimits,
    domain::{
        CompiledDomain, FactCondition, FactEffectOp, TaskDef, TaskId, hash_fact_value, score_delta,
    },
    planner::{
        HtnSnapshot, MonitorPaths, NO_MONITOR, PlanStep, SearchFrame, SearchPhase, StackTask,
        UndoEntry, hash_frame, hash_plan_step, hash_step_key, planner_hasher,
    },
};

/// Frozen HTN wire schema version for `HTN_DOMAIN`, `HTN_PLANNER` and `HTN_PLANNER_SET`.
pub const HTN_SCHEMA_VERSION: u16 = 1;

fn write_fact_value(w: &mut WireWriter<'_>, v: FactValue) -> Result<(), WireError> {
    match v {
        FactValue::Bool(b) => {
            w.u8(0)?;
            w.bool(b)
        }
        FactValue::Integer(i) => {
            w.u8(1)?;
            w.i32(i)
        }
        FactValue::Score(s) => {
            w.u8(2)?;
            w.u32(s.to_bits())
        }
        FactValue::Target(t) => {
            w.u8(3)?;
            w.target(t)
        }
    }
}

fn write_plan_step(w: &mut WireWriter<'_>, s: PlanStep) -> Result<(), WireError> {
    w.u16(s.task.0)?;
    w.u16(s.action.0)?;
    w.target(s.target)
}

fn write_stack_task(w: &mut WireWriter<'_>, st: StackTask) -> Result<(), WireError> {
    w.u16(st.task.0)?;
    w.u16(st.depth)
}

fn hashed_count(r: &mut WireReader<'_>, h: &mut CanonicalHasher) -> Result<usize, HtnError> {
    let n = r.count()?;
    h.update(&(n as u64).to_le_bytes());
    Ok(n)
}

fn hashed_u16(r: &mut WireReader<'_>, h: &mut CanonicalHasher) -> Result<u16, HtnError> {
    let v = r.u16()?;
    h.update(&v.to_le_bytes());
    Ok(v)
}

fn hashed_fact_value(
    r: &mut WireReader<'_>,
    h: &mut CanonicalHasher,
) -> Result<FactValue, HtnError> {
    let v = read_fact_value(r)?;
    hash_fact_value(v, h);
    Ok(v)
}

fn hashed_plan_step(r: &mut WireReader<'_>, h: &mut CanonicalHasher) -> Result<PlanStep, HtnError> {
    let v = read_plan_step(r)?;
    hash_plan_step(v, h);
    Ok(v)
}

fn hashed_stack_task(
    r: &mut WireReader<'_>,
    h: &mut CanonicalHasher,
) -> Result<StackTask, HtnError> {
    let v = read_stack_task(r)?;
    h.update(&v.task.0.to_le_bytes());
    h.update(&v.depth.to_le_bytes());
    Ok(v)
}

fn read_items<T>(
    r: &mut WireReader<'_>,
    len: usize,
    dst: Option<&mut [T]>,
    mut read: impl FnMut(&mut WireReader<'_>) -> Result<T, HtnError>,
) -> Result<(), HtnError> {
    if let Some(dst) = dst {
        for item in dst.get_mut(..len).ok_or(HtnError::InvalidLimits)? {
            *item = read(r)?;
        }
    } else {
        for _ in 0..len {
            read(r)?;
        }
    }
    Ok(())
}

fn read_score(r: &mut WireReader<'_>) -> Result<NormalizedScore, HtnError> {
    let value = r.canon_nonneg_f32().map_err(|err| match err {
        WireError::InvalidFlags => HtnError::InvalidFact,
        other => HtnError::Wire(other),
    })?;
    NormalizedScore::try_new(value).map_err(|_| HtnError::InvalidFact)
}

fn read_fact_value(r: &mut WireReader<'_>) -> Result<FactValue, HtnError> {
    match r.u8()? {
        0 => Ok(FactValue::Bool(r.bool()?)),
        1 => Ok(FactValue::Integer(r.i32()?)),
        2 => Ok(FactValue::Score(read_score(r)?)),
        3 => Ok(FactValue::Target(r.target()?)),
        _ => Err(HtnError::Wire(WireError::InvalidFlags)),
    }
}

fn read_plan_step(r: &mut WireReader<'_>) -> Result<PlanStep, HtnError> {
    Ok(PlanStep {
        task: TaskId(r.u16()?),
        action: ActionId(r.u16()?),
        target: r.target()?,
    })
}

fn read_stack_task(r: &mut WireReader<'_>) -> Result<StackTask, HtnError> {
    Ok(StackTask {
        task: TaskId(r.u16()?),
        depth: r.u16()?,
    })
}

// =========================================================================
// KRISIXBN v1 — CompiledDomain payload codec
// =========================================================================

fn write_domain(domain: &CompiledDomain<'_>, w: &mut WireWriter<'_>) -> Result<(), HtnError> {
    w.hash32(&domain.hash())?;
    let facts = domain.facts();
    w.count(facts.len())?;
    for f in facts {
        w.u8(f.kind as u8)?;
        write_fact_value(w, f.default)?;
    }

    let tasks = domain.tasks();
    w.count(tasks.len())?;
    for t in tasks {
        match *t {
            TaskDef::Compound {
                method_start,
                method_len,
            } => {
                w.u8(0)?;
                w.u32(method_start)?;
                w.u16(method_len)?;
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
                w.u8(1)?;
                w.u16(action.0)?;
                w.target(default_target)?;
                match target_fact {
                    None => w.u8(0)?,
                    Some(fk) => {
                        w.u8(1)?;
                        w.u16(fk.0)?;
                    }
                }
                w.u32(precond_start)?;
                w.u16(precond_len)?;
                w.u32(exec_cond_start)?;
                w.u16(exec_cond_len)?;
                w.u32(effect_start)?;
                w.u16(effect_len)?;
            }
            TaskDef::PausePlan => w.u8(2)?,
        }
    }

    let methods = domain.methods();
    w.count(methods.len())?;
    for m in methods {
        w.u16(m.method_index)?;
        w.u32(m.precond_start)?;
        w.u16(m.precond_len)?;
        w.u32(m.exec_cond_start)?;
        w.u16(m.exec_cond_len)?;
        w.u32(m.subtask_start)?;
        w.u16(m.subtask_len)?;
    }

    let subtasks = domain.subtasks();
    w.count(subtasks.len())?;
    for s in subtasks {
        w.u16(s.0)?;
    }

    let conds = domain.conditions();
    w.count(conds.len())?;
    for c in conds {
        match *c {
            FactCondition::ScoreGt(key, v) | FactCondition::ScoreLt(key, v) => {
                w.u8(if matches!(c, FactCondition::ScoreGt(..)) {
                    6
                } else {
                    7
                })?;
                w.u16(key.0)?;
                w.u32(v.to_bits())?;
            }
            FactCondition::CompareFacts { lhs, rhs, op } => {
                w.u8(8)?;
                w.u16(lhs.0)?;
                w.u16(rhs.0)?;
                w.u8(op as u8)?;
            }
            FactCondition::Eq { key, value } => {
                w.u8(0)?;
                w.u16(key.0)?;
                write_fact_value(w, value)?;
            }
            FactCondition::Ne { key, value } => {
                w.u8(1)?;
                w.u16(key.0)?;
                write_fact_value(w, value)?;
            }
            FactCondition::IntGte { key, min } => {
                w.u8(2)?;
                w.u16(key.0)?;
                w.i32(min)?;
            }
            FactCondition::IntLte { key, max } => {
                w.u8(3)?;
                w.u16(key.0)?;
                w.i32(max)?;
            }
            FactCondition::ScoreGte { key, min } => {
                w.u8(4)?;
                w.u16(key.0)?;
                w.u32(min.to_bits())?;
            }
            FactCondition::ScoreLte { key, max } => {
                w.u8(5)?;
                w.u16(key.0)?;
                w.u32(max.to_bits())?;
            }
        }
    }

    let effects = domain.effects();
    w.count(effects.len())?;
    for e in effects {
        w.u16(e.key.0)?;
        w.u8(e.effect_type as u8)?;
        match e.op {
            FactEffectOp::CopyFact(key) => {
                w.u8(2)?;
                w.u16(key.0)?;
            }
            FactEffectOp::AddScore(delta) => {
                w.u8(3)?;
                w.canon_signed_f32(score_delta(delta))?;
            }
            FactEffectOp::Set(v) => {
                w.u8(0)?;
                write_fact_value(w, v)?;
            }
            FactEffectOp::AddInt(d) => {
                w.u8(1)?;
                w.i32(d)?;
            }
        }
    }
    Ok(())
}

/// Exact encoded byte length of a `SectionKind::HTN_DOMAIN` payload.
pub fn domain_payload_len(domain: &CompiledDomain<'_>) -> Result<usize, HtnError> {
    let mut w = WireWriter::sizing();
    write_domain(domain, &mut w)?;
    Ok(w.finish())
}

/// Encode [CompiledDomain] into `dst` (zero-alloc).
pub fn encode_domain_payload(
    domain: &CompiledDomain<'_>,
    dst: &mut [u8],
) -> Result<usize, HtnError> {
    let mut w = WireWriter::writing(dst);
    write_domain(domain, &mut w)?;
    Ok(w.finish())
}

/// Decode, validate, and bind an owned [CompiledDomain] from a `SectionKind::HTN_DOMAIN` payload.
#[cfg(feature = "alloc")]
pub fn decode_domain_payload_owned(payload: &[u8]) -> Result<CompiledDomain<'static>, HtnError> {
    let mut r = WireReader::new(payload);
    let expected_hash = r.hash32()?;

    let read_len = |r: &mut WireReader<'_>, min_elem: usize| -> Result<usize, HtnError> {
        let count = r.count()?;
        let rem = r.remaining();
        if count.saturating_mul(min_elem) > rem {
            return Err(HtnError::Wire(WireError::OutOfBounds));
        }
        Ok(count)
    };

    const PREALLOC_CAP: usize = 4096;
    let max_u16 = usize::from(u16::MAX);

    let fact_count = read_len(&mut r, 3)?;
    if fact_count == 0 || fact_count > max_u16 {
        return Err(HtnError::InvalidDomain);
    }
    let mut facts = Vec::with_capacity(fact_count.min(PREALLOC_CAP));
    for _ in 0..fact_count {
        let kind = match r.u8()? {
            0 => FactKind::Bool,
            1 => FactKind::Integer,
            2 => FactKind::Score,
            3 => FactKind::Target,
            _ => return Err(HtnError::Wire(WireError::InvalidFlags)),
        };
        let default = read_fact_value(&mut r)?;
        facts.push(FactDef { kind, default });
    }

    let task_count = read_len(&mut r, 1)?;
    if task_count == 0 || task_count > max_u16 {
        return Err(HtnError::InvalidDomain);
    }
    let mut tasks = Vec::with_capacity(task_count.min(PREALLOC_CAP));
    for _ in 0..task_count {
        let td = match r.u8()? {
            0 => TaskDef::Compound {
                method_start: r.u32()?,
                method_len: r.u16()?,
            },
            1 => {
                let action = ActionId(r.u16()?);
                let default_target = r.target()?;
                let target_fact = match r.u8()? {
                    0 => None,
                    1 => Some(FactKey(r.u16()?)),
                    _ => return Err(HtnError::Wire(WireError::InvalidFlags)),
                };
                TaskDef::Primitive {
                    action,
                    default_target,
                    target_fact,
                    precond_start: r.u32()?,
                    precond_len: r.u16()?,
                    exec_cond_start: r.u32()?,
                    exec_cond_len: r.u16()?,
                    effect_start: r.u32()?,
                    effect_len: r.u16()?,
                }
            }
            2 => TaskDef::PausePlan,
            _ => return Err(HtnError::Wire(WireError::InvalidFlags)),
        };
        tasks.push(td);
    }

    let method_count = read_len(&mut r, 20)?;
    let mut methods = Vec::with_capacity(method_count.min(PREALLOC_CAP));
    for _ in 0..method_count {
        methods.push(MethodDef {
            method_index: r.u16()?,
            precond_start: r.u32()?,
            precond_len: r.u16()?,
            exec_cond_start: r.u32()?,
            exec_cond_len: r.u16()?,
            subtask_start: r.u32()?,
            subtask_len: r.u16()?,
        });
    }

    let sub_count = read_len(&mut r, 2)?;
    let mut subtasks = Vec::with_capacity(sub_count.min(PREALLOC_CAP));
    for _ in 0..sub_count {
        subtasks.push(TaskId(r.u16()?));
    }

    let cond_count = read_len(&mut r, 4)?;
    let mut conditions = Vec::with_capacity(cond_count.min(PREALLOC_CAP));
    for _ in 0..cond_count {
        let c = match r.u8()? {
            6 => FactCondition::ScoreGt(FactKey(r.u16()?), read_score(&mut r)?),
            7 => FactCondition::ScoreLt(FactKey(r.u16()?), read_score(&mut r)?),
            8 => FactCondition::CompareFacts {
                lhs: FactKey(r.u16()?),
                rhs: FactKey(r.u16()?),
                op: match r.u8()? {
                    0 => FactCompareOp::Eq,
                    1 => FactCompareOp::Ne,
                    2 => FactCompareOp::Lt,
                    3 => FactCompareOp::Le,
                    4 => FactCompareOp::Gt,
                    5 => FactCompareOp::Ge,
                    _ => return Err(WireError::InvalidFlags.into()),
                },
            },
            0 => FactCondition::Eq {
                key: FactKey(r.u16()?),
                value: read_fact_value(&mut r)?,
            },
            1 => FactCondition::Ne {
                key: FactKey(r.u16()?),
                value: read_fact_value(&mut r)?,
            },
            2 => FactCondition::IntGte {
                key: FactKey(r.u16()?),
                min: r.i32()?,
            },
            3 => FactCondition::IntLte {
                key: FactKey(r.u16()?),
                max: r.i32()?,
            },
            4 => FactCondition::ScoreGte {
                key: FactKey(r.u16()?),
                min: read_score(&mut r)?,
            },
            5 => FactCondition::ScoreLte {
                key: FactKey(r.u16()?),
                max: read_score(&mut r)?,
            },
            _ => return Err(HtnError::Wire(WireError::InvalidFlags)),
        };
        conditions.push(c);
    }

    let eff_count = read_len(&mut r, 5)?;
    let mut effects = Vec::with_capacity(eff_count.min(PREALLOC_CAP));
    for _ in 0..eff_count {
        let key = FactKey(r.u16()?);
        let effect_type = match r.u8()? {
            0 => EffectType::PlanOnly,
            1 => EffectType::PlanAndExecute,
            _ => return Err(HtnError::Wire(WireError::InvalidFlags)),
        };
        let op = match r.u8()? {
            0 => FactEffectOp::Set(read_fact_value(&mut r)?),
            1 => FactEffectOp::AddInt(r.i32()?),
            2 => FactEffectOp::CopyFact(FactKey(r.u16()?)),
            3 => FactEffectOp::AddScore(r.canon_signed_f32()?),
            _ => return Err(HtnError::Wire(WireError::InvalidFlags)),
        };
        effects.push(FactEffect {
            key,
            op,
            effect_type,
        });
    }

    r.finish()?;
    let domain = CompiledDomain::bind_owned(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
        effects: &effects,
    })?;
    if domain.hash() != expected_hash {
        return Err(HtnError::InvalidDomain);
    }
    Ok(domain)
}

// =========================================================================
// KRISIXCP v1 — HtnPlanner portable checkpoint codec (via HtnSnapshot, zero-alloc!)
// =========================================================================

fn write_monitors(
    w: &mut WireWriter<'_>,
    paths: &MonitorPaths<'_>,
    rows: usize,
) -> Result<(), WireError> {
    for row in 0..rows {
        let path = paths.path(row);
        w.u16(path.len() as u16)?;
        for &index in path {
            w.u32(index)?;
        }
    }
    Ok(())
}

fn read_monitors(
    r: &mut WireReader<'_>,
    h: &mut CanonicalHasher,
    mut paths: Option<&mut MonitorPaths<'_>>,
    steps: usize,
    paused: bool,
    limits: PlannerLimits,
) -> Result<(), HtnError> {
    if steps > limits.max_plan_steps as usize {
        return Err(HtnError::InvalidLimits);
    }
    let rows = steps
        .checked_add(usize::from(paused))
        .ok_or(HtnError::InvalidLimits)?;
    for i in 0..rows {
        let len = usize::from(hashed_u16(r, h)?);
        if len > usize::from(limits.max_depth) {
            return Err(HtnError::InvalidLimits);
        }
        let row = if let Some(paths) = paths.as_deref_mut() {
            let row = paths.row_mut(i);
            if len > row.len() {
                return Err(HtnError::InvalidLimits);
            }
            row[len..].fill(NO_MONITOR);
            Some(row)
        } else {
            None
        };
        let mut last = None;
        read_items(r, len, row, |r| {
            let index = r.u32()?;
            last = Some(index);
            h.update(&index.to_le_bytes());
            Ok(index)
        })?;
        if last == Some(NO_MONITOR) {
            return Err(HtnError::InvalidDomain);
        }
    }
    Ok(())
}

fn write_htn_checkpoint(snap: &HtnSnapshot<'_>, w: &mut WireWriter<'_>) -> Result<(), HtnError> {
    if !snap.valid {
        return Err(HtnError::InvalidDomain);
    }
    w.hash32(&snap.domain_hash)?;
    w.hash32(&snap.canonical_digest().ok_or(HtnError::InvalidDomain)?)?;
    w.u64(snap.agent.0)?;
    w.u16(snap.limits.max_depth)?;
    w.u32(snap.limits.max_frames)?;
    w.u32(snap.limits.max_facts)?;
    w.u32(snap.limits.max_expansions)?;
    w.u32(snap.limits.max_plan_steps)?;
    w.u32(snap.limits.max_undo_entries)?;

    let fact_count = snap.committed_facts.len();
    w.count(fact_count)?;
    for &v in snap.committed_facts.iter() {
        write_fact_value(w, v)?;
    }

    w.bool(snap.facts_dirty_since_plan)?;
    // Active plan
    w.bool(snap.has_active_plan)?;
    if snap.has_active_plan {
        w.u16(snap.active_root.0)?;
        w.count(snap.active_plan_len)?;
        w.count(snap.active_cursor)?;
        w.bool(snap.active_is_paused)?;
        w.bool(snap.active_step_key.is_some())?;
        if let Some(key) = snap.active_step_key {
            w.u64(key.agent.0)?;
            w.u64(key.activation.0)?;
            w.u8(key.channel.0)?;
            w.u64(key.execution.0)?;
        }
        w.bool(snap.active_invalidated_awaiting_settlement)?;
        for s in &snap.active_plan[..snap.active_plan_len] {
            write_plan_step(w, *s)?;
        }
        write_monitors(
            w,
            &snap.active_monitors,
            snap.active_plan_len + usize::from(snap.active_is_paused),
        )?;
        w.count(snap.active_mtr_len)?;
        for &m in &snap.active_mtr[..snap.active_mtr_len] {
            w.u16(m)?;
        }
        if snap.active_is_paused {
            w.count(snap.active_pause_tail_len)?;
            for st in &snap.active_pause_tail[..snap.active_pause_tail_len] {
                write_stack_task(w, *st)?;
            }
        }
    }

    // Staged F+1 plan
    w.bool(snap.has_staged_plan)?;
    if snap.has_staged_plan {
        w.u16(snap.staged_root.0)?;
        w.u64(snap.staged_completed_tick)?;
        w.count(snap.staged_plan_len)?;
        w.bool(snap.staged_preserves_active_mtr)?;
        w.bool(snap.staged_is_paused)?;
        for s in &snap.staged_plan[..snap.staged_plan_len] {
            write_plan_step(w, *s)?;
        }
        write_monitors(
            w,
            &snap.staged_monitors,
            snap.staged_plan_len + usize::from(snap.staged_is_paused),
        )?;
        w.count(snap.staged_mtr_len)?;
        for &m in &snap.staged_mtr[..snap.staged_mtr_len] {
            w.u16(m)?;
        }
        if snap.staged_is_paused {
            w.count(snap.staged_pause_tail_len)?;
            for st in &snap.staged_pause_tail[..snap.staged_pause_tail_len] {
                write_stack_task(w, *st)?;
            }
        }
    }

    // Active search continuation
    w.bool(snap.search_active)?;
    w.u32(snap.search_expansions_used)?;
    if snap.search_active {
        w.u8(snap.search_phase as u8)?;
        w.u16(snap.search_root.0)?;
        w.bool(snap.search_strict_mtr)?;
        w.bool(snap.search_is_pause_resume)?;
        w.u64(snap.search_deadline.0)?;
        for &v in snap.shadow_facts.iter() {
            write_fact_value(w, v)?;
        }
        w.count(snap.undo_len)?;
        for u in &snap.undo_stack[..snap.undo_len] {
            w.u16(u.key.0)?;
            write_fact_value(w, u.prev)?;
        }
        let task_cap = snap.task_stack.len();
        w.count(snap.frame_len)?;
        for (fi, f) in snap.frames[..snap.frame_len].iter().enumerate() {
            w.u16(f.compound_task.0)?;
            w.u16(f.next_method_offset)?;
            w.u16(f.depth)?;
            w.u32(f.undo_mark)?;
            w.u32(f.plan_mark)?;
            w.u32(f.mtr_mark)?;
            w.u32(f.saved_tail_len)?;
            let base = fi * task_cap;
            for st in &snap.frame_task_pool[base..base + (f.saved_tail_len as usize)] {
                write_stack_task(w, *st)?;
            }
        }
        w.count(snap.task_stack_len)?;
        for st in &snap.task_stack[..snap.task_stack_len] {
            write_stack_task(w, *st)?;
        }
        w.count(snap.working_plan_len)?;
        for s in &snap.working_plan[..snap.working_plan_len] {
            write_plan_step(w, *s)?;
        }
        write_monitors(w, &snap.working_monitors, snap.working_plan_len)?;
        w.count(snap.working_mtr_len)?;
        for &m in &snap.working_mtr[..snap.working_mtr_len] {
            w.u16(m)?;
        }
    }

    match snap.last_outcome {
        None => w.u8(0)?,
        Some(o) => {
            w.u8(1)?;
            w.u8(o as u8)?;
        }
    }
    Ok(())
}

/// Exact encoded byte length of a `SectionKind::HTN_PLANNER` checkpoint payload.
pub fn htn_checkpoint_len(snap: &HtnSnapshot<'_>) -> Result<usize, HtnError> {
    let mut w = WireWriter::sizing();
    write_htn_checkpoint(snap, &mut w)?;
    Ok(w.finish())
}

/// Encode a captured [HtnSnapshot] into `dst` (zero-alloc).
pub fn encode_htn_checkpoint(snap: &HtnSnapshot<'_>, dst: &mut [u8]) -> Result<usize, HtnError> {
    let mut w = WireWriter::writing(dst);
    write_htn_checkpoint(snap, &mut w)?;
    Ok(w.finish())
}

/// Decode a `SectionKind::HTN_PLANNER` checkpoint payload into `dst` (zero-alloc).
///
/// Fails closed (`dst.valid = false`) on any malformed field or capacity overflow.
/// Caller then runs `planner.prepare_restore(&dst)` followed by `planner.publish_restore(prep)`.
pub fn decode_htn_checkpoint_into(
    payload: &[u8],
    dst: &mut HtnSnapshot<'_>,
) -> Result<(), HtnError> {
    dst.mark_recycled();
    read_checkpoint(payload, Some(dst))
}

fn checkpoint_header(r: &mut WireReader<'_>) -> Result<([u8; 32], [u8; 32], AgentId), HtnError> {
    Ok((r.hash32()?, r.hash32()?, AgentId(r.u64()?)))
}

// A set view has no domain or destination buffers yet. Walk the same fields in
// both cases so a routing header is bound to its complete checkpoint digest.
fn read_checkpoint(payload: &[u8], mut dst: Option<&mut HtnSnapshot<'_>>) -> Result<(), HtnError> {
    let mut r = WireReader::new(payload);
    let (domain_hash, canonical_digest, agent) = checkpoint_header(&mut r)?;
    let limits = PlannerLimits {
        max_depth: r.u16()?,
        max_frames: r.u32()?,
        max_facts: r.u32()?,
        max_expansions: r.u32()?,
        max_plan_steps: r.u32()?,
        max_undo_entries: r.u32()?,
    };
    limits.validate()?;
    let mut h = planner_hasher(&domain_hash, agent, limits);
    let fact_count = r.count()?;
    if let Some(slot) = dst.as_deref_mut() {
        if domain_hash != slot.domain_hash {
            return Err(HtnError::InvalidDomain);
        }
        if limits != slot.limits {
            return Err(HtnError::InvalidLimits);
        }
        if fact_count != slot.committed_facts.len() || fact_count != slot.shadow_facts.len() {
            return Err(HtnError::InvalidFact);
        }
    }
    read_items(
        &mut r,
        fact_count,
        dst.as_deref_mut().map(|d| &mut d.committed_facts[..]),
        |r| hashed_fact_value(r, &mut h),
    )?;

    let facts_dirty_since_plan = r.bool()?;
    h.update(&[u8::from(facts_dirty_since_plan)]);
    // Active plan
    let has_active_plan = r.bool()?;
    h.update(&[u8::from(has_active_plan)]);
    let mut active_root = TaskId(0);
    let mut active_plan_len = 0usize;
    let mut active_cursor = 0usize;
    let mut active_is_paused = false;
    let mut active_step_key = None;
    let mut active_invalidated_awaiting_settlement = false;
    let mut active_mtr_len = 0usize;
    let mut active_pause_tail_len = 0usize;
    if has_active_plan {
        active_root = TaskId(r.u16()?);
        h.update(&active_root.0.to_le_bytes());
        active_plan_len = hashed_count(&mut r, &mut h)?;
        active_cursor = hashed_count(&mut r, &mut h)?;
        active_is_paused = r.bool()?;
        if r.bool()? {
            active_step_key = Some(FeedbackKey {
                agent: AgentId(r.u64()?),
                activation: ActivationId(r.u64()?),
                channel: ChannelId(r.u8()?),
                execution: ExecutionId(r.u64()?),
            });
        }
        active_invalidated_awaiting_settlement = r.bool()?;
        h.update(&[u8::from(active_is_paused)]);
        hash_step_key(active_step_key, &mut h);
        h.update(&[u8::from(active_invalidated_awaiting_settlement)]);
        read_items(
            &mut r,
            active_plan_len,
            dst.as_deref_mut().map(|d| &mut d.active_plan[..]),
            |r| hashed_plan_step(r, &mut h),
        )?;
        read_monitors(
            &mut r,
            &mut h,
            dst.as_deref_mut().map(|d| &mut d.active_monitors),
            active_plan_len,
            active_is_paused,
            limits,
        )?;
        active_mtr_len = hashed_count(&mut r, &mut h)?;
        read_items(
            &mut r,
            active_mtr_len,
            dst.as_deref_mut().map(|d| &mut d.active_mtr[..]),
            |r| hashed_u16(r, &mut h),
        )?;
        if active_is_paused {
            active_pause_tail_len = hashed_count(&mut r, &mut h)?;
            read_items(
                &mut r,
                active_pause_tail_len,
                dst.as_deref_mut().map(|d| &mut d.active_pause_tail[..]),
                |r| hashed_stack_task(r, &mut h),
            )?;
        }
    }

    // Staged plan
    let has_staged_plan = r.bool()?;
    h.update(&[u8::from(has_staged_plan)]);
    let mut staged_root = TaskId(0);
    let mut staged_completed_tick = u64::MAX;
    let mut staged_plan_len = 0usize;
    let mut staged_preserves_active_mtr = false;
    let mut staged_is_paused = false;
    let mut staged_mtr_len = 0usize;
    let mut staged_pause_tail_len = 0usize;
    if has_staged_plan {
        staged_root = TaskId(r.u16()?);
        h.update(&staged_root.0.to_le_bytes());
        staged_completed_tick = r.u64()?;
        h.update(&staged_completed_tick.to_le_bytes());
        staged_plan_len = hashed_count(&mut r, &mut h)?;
        staged_preserves_active_mtr = r.bool()?;
        staged_is_paused = r.bool()?;
        h.update(&[
            u8::from(staged_preserves_active_mtr),
            u8::from(staged_is_paused),
        ]);
        read_items(
            &mut r,
            staged_plan_len,
            dst.as_deref_mut().map(|d| &mut d.staged_plan[..]),
            |r| hashed_plan_step(r, &mut h),
        )?;
        read_monitors(
            &mut r,
            &mut h,
            dst.as_deref_mut().map(|d| &mut d.staged_monitors),
            staged_plan_len,
            staged_is_paused,
            limits,
        )?;
        staged_mtr_len = hashed_count(&mut r, &mut h)?;
        read_items(
            &mut r,
            staged_mtr_len,
            dst.as_deref_mut().map(|d| &mut d.staged_mtr[..]),
            |r| hashed_u16(r, &mut h),
        )?;
        if staged_is_paused {
            staged_pause_tail_len = hashed_count(&mut r, &mut h)?;
            read_items(
                &mut r,
                staged_pause_tail_len,
                dst.as_deref_mut().map(|d| &mut d.staged_pause_tail[..]),
                |r| hashed_stack_task(r, &mut h),
            )?;
        }
    }

    // Active search
    let search_active = r.bool()?;
    h.update(&[u8::from(search_active)]);
    let search_expansions_used = r.u32()?;
    h.update(&search_expansions_used.to_le_bytes());
    let mut search_phase = SearchPhase::Decompose;
    let mut search_root = TaskId(0);
    let mut search_strict_mtr = false;
    let mut search_is_pause_resume = false;
    let mut search_deadline = Tick(0);
    let mut undo_len = 0usize;
    let mut frame_len = 0usize;
    let mut task_stack_len = 0usize;
    let mut working_plan_len = 0usize;
    let mut working_mtr_len = 0usize;
    if search_active {
        search_phase = match r.u8()? {
            0 => SearchPhase::Decompose,
            1 => SearchPhase::TryMethod,
            2 => SearchPhase::Backtrack,
            _ => return Err(WireError::InvalidFlags.into()),
        };
        search_root = TaskId(r.u16()?);
        search_strict_mtr = r.bool()?;
        search_is_pause_resume = r.bool()?;
        search_deadline = Tick(r.u64()?);
        h.update(&[search_phase as u8]);
        h.update(&search_root.0.to_le_bytes());
        h.update(&[
            u8::from(search_strict_mtr),
            u8::from(search_is_pause_resume),
        ]);
        h.update(&search_deadline.0.to_le_bytes());
        read_items(
            &mut r,
            fact_count,
            dst.as_deref_mut().map(|d| &mut d.shadow_facts[..]),
            |r| hashed_fact_value(r, &mut h),
        )?;
        undo_len = hashed_count(&mut r, &mut h)?;
        read_items(
            &mut r,
            undo_len,
            dst.as_deref_mut().map(|d| &mut d.undo_stack[..]),
            |r| {
                let key = FactKey(r.u16()?);
                let prev = read_fact_value(r)?;
                h.update(&key.0.to_le_bytes());
                hash_fact_value(prev, &mut h);
                Ok(UndoEntry { key, prev })
            },
        )?;
        frame_len = hashed_count(&mut r, &mut h)?;
        if dst.as_ref().is_some_and(|d| frame_len > d.frames.len()) {
            return Err(HtnError::InvalidLimits);
        }
        for fi in 0..frame_len {
            let f = SearchFrame {
                compound_task: TaskId(r.u16()?),
                next_method_offset: r.u16()?,
                depth: r.u16()?,
                undo_mark: r.u32()?,
                plan_mark: r.u32()?,
                mtr_mark: r.u32()?,
                saved_tail_len: r.u32()?,
            };
            hash_frame(&f, &mut h);
            let tlen = f.saved_tail_len as usize;
            let tail = if let Some(d) = dst.as_deref_mut() {
                let cap = d.task_stack.len();
                d.frames[fi] = f;
                Some(&mut d.frame_task_pool[fi * cap..(fi + 1) * cap])
            } else {
                None
            };
            read_items(&mut r, tlen, tail, |r| hashed_stack_task(r, &mut h))?;
        }
        task_stack_len = hashed_count(&mut r, &mut h)?;
        read_items(
            &mut r,
            task_stack_len,
            dst.as_deref_mut().map(|d| &mut d.task_stack[..]),
            |r| hashed_stack_task(r, &mut h),
        )?;
        working_plan_len = hashed_count(&mut r, &mut h)?;
        read_items(
            &mut r,
            working_plan_len,
            dst.as_deref_mut().map(|d| &mut d.working_plan[..]),
            |r| hashed_plan_step(r, &mut h),
        )?;
        read_monitors(
            &mut r,
            &mut h,
            dst.as_deref_mut().map(|d| &mut d.working_monitors),
            working_plan_len,
            false,
            limits,
        )?;
        working_mtr_len = hashed_count(&mut r, &mut h)?;
        read_items(
            &mut r,
            working_mtr_len,
            dst.as_deref_mut().map(|d| &mut d.working_mtr[..]),
            |r| hashed_u16(r, &mut h),
        )?;
    }

    let last_outcome = match r.u8()? {
        0 => None,
        1 => Some(match r.u8()? {
            0 => PlanOutcome::Ready,
            1 => PlanOutcome::Pending,
            2 => PlanOutcome::NoPlan,
            3 => PlanOutcome::Rejected,
            4 => PlanOutcome::BudgetExhausted,
            5 => PlanOutcome::ExpansionLimitReached,
            6 => PlanOutcome::CapacityExceeded,
            7 => PlanOutcome::Invalidated,
            _ => return Err(HtnError::Wire(WireError::InvalidFlags)),
        }),
        _ => return Err(HtnError::Wire(WireError::InvalidFlags)),
    };

    r.finish()?;

    match last_outcome {
        None => h.update(&[0]),
        Some(o) => h.update(&[1, o as u8]),
    }
    if h.finalize() != canonical_digest {
        return Err(HtnError::InvalidDomain);
    }
    let Some(dst) = dst else { return Ok(()) };
    if !search_active {
        dst.shadow_facts.copy_from_slice(&dst.committed_facts);
    }
    dst.domain_hash = domain_hash;
    dst.canonical_digest = Some(canonical_digest);
    dst.agent = agent;
    dst.facts_dirty_since_plan = facts_dirty_since_plan;
    dst.search_active = search_active;
    dst.search_phase = search_phase;
    dst.search_root = search_root;
    dst.search_strict_mtr = search_strict_mtr;
    dst.search_is_pause_resume = search_is_pause_resume;
    dst.search_deadline = search_deadline;
    dst.search_expansions_used = search_expansions_used;
    dst.undo_len = undo_len;
    dst.frame_len = frame_len;
    dst.task_stack_len = task_stack_len;
    dst.working_plan_len = working_plan_len;
    dst.working_mtr_len = working_mtr_len;
    dst.has_staged_plan = has_staged_plan;
    dst.staged_root = staged_root;
    dst.staged_completed_tick = staged_completed_tick;
    dst.staged_plan_len = staged_plan_len;
    dst.staged_mtr_len = staged_mtr_len;
    dst.staged_preserves_active_mtr = staged_preserves_active_mtr;
    dst.staged_is_paused = staged_is_paused;
    dst.staged_pause_tail_len = staged_pause_tail_len;
    dst.has_active_plan = has_active_plan;
    dst.active_root = active_root;
    dst.active_plan_len = active_plan_len;
    dst.active_cursor = active_cursor;
    dst.active_mtr_len = active_mtr_len;
    dst.active_is_paused = active_is_paused;
    dst.active_pause_tail_len = active_pause_tail_len;
    dst.active_step_key = active_step_key;
    dst.active_invalidated_awaiting_settlement = active_invalidated_awaiting_settlement;
    dst.last_outcome = last_outcome;
    dst.validate_structure()?;
    dst.valid = true;
    Ok(())
}

// HTN_PLANNER_SET embeds the single-planner payload without any extra padding.
fn planner_set_count(count: usize) -> Result<u16, HtnError> {
    u16::try_from(count).map_err(|_| WireError::LimitExceeded.into())
}

fn planner_set_hasher(count: usize) -> CanonicalHasher {
    let mut h = CanonicalHasher::new(b"krisix.htn.planner_set.v1");
    h.update(&(count as u64).to_le_bytes());
    h
}

fn hash_planner_entry(
    h: &mut CanonicalHasher,
    previous: &mut Option<AgentId>,
    agent: AgentId,
    digest: &[u8; 32],
) -> Result<(), HtnError> {
    if previous.is_some_and(|id| id >= agent) {
        return Err(WireError::Unsorted.into());
    }
    *previous = Some(agent);
    h.update(&agent.0.to_le_bytes());
    h.update(digest);
    Ok(())
}

fn write_planner_set(
    snaps: &[&HtnSnapshot<'_>],
    mut out: Option<&mut [u8]>,
) -> Result<usize, HtnError> {
    let count = planner_set_count(snaps.len())?;
    let mut h = planner_set_hasher(snaps.len());
    let mut previous = None;
    let mut header = out
        .as_deref_mut()
        .map_or_else(WireWriter::sizing, WireWriter::writing);
    header.u32(u32::from(count))?;
    header.hash32(&[0; 32])?;
    let mut offset = header.finish();
    for snap in snaps {
        hash_planner_entry(
            &mut h,
            &mut previous,
            snap.agent,
            &snap.canonical_digest().ok_or(HtnError::InvalidDomain)?,
        )?;
        // Reserve the length, then backfill it after encoding the checkpoint once.
        let mut entry = out.as_deref_mut().map_or_else(WireWriter::sizing, |dst| {
            WireWriter::writing(&mut dst[offset..])
        });
        entry.u32(0)?;
        write_htn_checkpoint(snap, &mut entry)?;
        let written = entry.finish();
        let len = u32::try_from(written - 4).map_err(|_| WireError::Overflow)?;
        if let Some(dst) = out.as_deref_mut() {
            WireWriter::writing(&mut dst[offset..]).u32(len)?;
        }
        offset = offset.checked_add(written).ok_or(WireError::Overflow)?;
    }
    if let Some(dst) = out {
        WireWriter::writing(&mut dst[4..]).hash32(&h.finalize())?;
    }
    Ok(offset)
}

/// Exact payload size for up to 65,535 snapshots ordered by strictly increasing agent ID.
pub fn htn_planner_set_len(snaps: &[&HtnSnapshot<'_>]) -> Result<usize, HtnError> {
    write_planner_set(snaps, None)
}

/// Encode a canonical HTN_PLANNER_SET without sorting or allocating scratch space.
pub fn encode_htn_planner_set(
    snaps: &[&HtnSnapshot<'_>],
    out: &mut [u8],
) -> Result<usize, HtnError> {
    write_planner_set(snaps, Some(out))
}

fn read_set_count(r: &mut WireReader<'_>) -> Result<usize, HtnError> {
    Ok(usize::from(planner_set_count(r.count()?)?))
}

/// Read the bounded planner count from the header. Entries are verified during decode.
pub fn decode_htn_planner_set_count(payload: &[u8]) -> Result<usize, HtnError> {
    let mut r = WireReader::new(payload);
    let count = read_set_count(&mut r)?;
    r.hash32()?;
    Ok(count)
}

/// Zero-allocation header and borrowed payload view for one entry in `HTN_PLANNER_SET`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HtnPlannerSetEntry<'a> {
    /// Owning agent ID decoded from the entry header.
    pub agent: AgentId,
    /// Domain hash bound to this planner record.
    pub domain_hash: [u8; 32],
    /// Complete `HTN_PLANNER` v1 payload slice for [decode_htn_checkpoint_into].
    pub payload: &'a [u8],
}

fn read_entry<'a>(r: &mut WireReader<'a>) -> Result<(HtnPlannerSetEntry<'a>, [u8; 32]), HtnError> {
    let len = r.count()?;
    let payload = r.bytes(len)?;
    let (domain_hash, digest, agent) = checkpoint_header(&mut WireReader::new(payload))?;
    Ok((
        HtnPlannerSetEntry {
            agent,
            domain_hash,
            payload,
        },
        digest,
    ))
}

/// Validated zero-allocation view over an `HTN_PLANNER_SET` v1 payload.
#[derive(Debug, Clone, Copy)]
pub struct HtnPlannerSetView<'a> {
    entries: &'a [u8],
    count: usize,
}

impl<'a> HtnPlannerSetView<'a> {
    /// Verify framing, strict agent order, each checkpoint digest and the set digest.
    /// Route entries to matching slots with [decode_htn_checkpoint_into] for domain
    /// and capacity checks before preparing a restore.
    pub fn parse(payload: &'a [u8]) -> Result<Self, HtnError> {
        let mut r = WireReader::new(payload);
        let count = read_set_count(&mut r)?;
        let expected = r.hash32()?;
        let entries = &payload[r.pos()..];
        let mut h = planner_set_hasher(count);
        let mut previous = None;
        for _ in 0..count {
            let (entry, digest) = read_entry(&mut r)?;
            hash_planner_entry(&mut h, &mut previous, entry.agent, &digest)?;
            read_checkpoint(entry.payload, None)?;
        }
        r.finish()?;
        if h.finalize() != expected {
            return Err(HtnError::InvalidDomain);
        }
        Ok(Self { entries, count })
    }

    /// Number of planners in the validated set.
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Whether this set has no planners.
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Walk borrowed records in ascending agent order.
    pub fn iter(&self) -> HtnPlannerSetIter<'a> {
        HtnPlannerSetIter {
            entries: self.entries,
            remaining: self.count,
        }
    }
}

/// Iterator over a validated [HtnPlannerSetView].
#[derive(Debug, Clone)]
pub struct HtnPlannerSetIter<'a> {
    entries: &'a [u8],
    remaining: usize,
}

impl<'a> Iterator for HtnPlannerSetIter<'a> {
    type Item = HtnPlannerSetEntry<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let mut reader = WireReader::new(self.entries);
        let (entry, _) = read_entry(&mut reader).expect("immutable validated planner set");
        self.entries = &self.entries[reader.pos()..];
        self.remaining -= 1;
        Some(entry)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for HtnPlannerSetIter<'_> {}
impl core::iter::FusedIterator for HtnPlannerSetIter<'_> {}

/// Decode a planner set into preallocated slots in agent order. Any entry or integrity
/// failure invalidates the entire declared set. Extra destination slots are untouched.
pub fn decode_htn_planner_set_into(
    payload: &[u8],
    dsts: &mut [&mut HtnSnapshot<'_>],
) -> Result<usize, HtnError> {
    // Identify slots even when the digest or subsequent framing is malformed.
    let count = read_set_count(&mut WireReader::new(payload))?;
    let slots = dsts.get_mut(..count).ok_or(HtnError::CapacityExceeded)?;
    let result = HtnPlannerSetView::parse(payload).and_then(|view| {
        for (entry, slot) in view.iter().zip(slots.iter_mut()) {
            decode_htn_checkpoint_into(entry.payload, slot)?;
        }
        Ok(count)
    });
    if result.is_err() {
        for slot in slots {
            slot.mark_recycled();
        }
    }
    result
}

/// Encode an `HTN_DOMAIN` payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_domain_payload_owned(domain: &CompiledDomain<'_>) -> Result<Vec<u8>, HtnError> {
    let len = domain_payload_len(domain)?;
    let mut buf = alloc::vec![0u8; len];
    let written = encode_domain_payload(domain, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

/// Encode a single-planner `HTN_PLANNER` checkpoint payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_htn_checkpoint_owned(snap: &HtnSnapshot<'_>) -> Result<Vec<u8>, HtnError> {
    let len = htn_checkpoint_len(snap)?;
    let mut buf = alloc::vec![0u8; len];
    let written = encode_htn_checkpoint(snap, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

/// Encode a multi-agent `HTN_PLANNER_SET` checkpoint payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_htn_planner_set_owned(snaps: &[&HtnSnapshot<'_>]) -> Result<Vec<u8>, HtnError> {
    let len = htn_planner_set_len(snaps)?;
    let mut buf = alloc::vec![0u8; len];
    let written = encode_htn_planner_set(snaps, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fact_errors_distinguish_invalid_scores_from_bad_framing() {
        for value in [-0.0, f32::from_bits(1), 2.0, f32::INFINITY, f32::NAN] {
            assert_eq!(
                read_score(&mut WireReader::new(&value.to_le_bytes())),
                Err(HtnError::InvalidFact)
            );
        }
        assert_eq!(
            read_fact_value(&mut WireReader::new(&[2, 0, 0, 0])),
            Err(HtnError::Wire(WireError::OutOfBounds))
        );
        assert_eq!(
            read_fact_value(&mut WireReader::new(&[0, 2])),
            Err(HtnError::Wire(WireError::InvalidFlags))
        );
    }
}
