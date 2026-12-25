//! Bounded total-order forward-decomposition HTN planner with reversible shadow facts,
//! `PausePlan` continuations, strict MTR comparison, F+1 publication, and zero speculative
//! poisoning on Core arbitration rejection (ADR-0007, ADR-0008, ADR-0009).

use core::{
    alloc::Layout,
    sync::atomic::{AtomicU64, Ordering},
};

use krisix::{
    brain::ActionDef,
    identity::{AgentId, TargetKey},
    quota::ActionProposal,
    scheduler::ExtensionMandatoryItem,
    score::UtilityValue,
    snapshot::CanonicalHasher,
    tick::{Tick, TickDelta},
};

use crate::{
    EffectType, FactKey, FactValue, HtnError, PlanOutcome, PlannerLimits,
    buf::{MutBuf, RoBuf},
    domain::{CompiledDomain, TaskDef, TaskId, hash_fact_value},
    mtr::{is_strictly_better_mtr, is_strictly_better_mtr_for_pause, mtr_prefix_cannot_beat},
};

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// One executable primitive step emitted into a committed or staged plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanStep {
    /// Primitive task ID inside the bound domain.
    pub task: TaskId,
    /// Core action ID bound to this primitive task.
    pub action: krisix::identity::ActionId,
    /// Resolved target at decomposition time (either static `default_target` or from `target_fact`).
    pub target: TargetKey,
}

impl Default for PlanStep {
    fn default() -> Self {
        Self {
            task: TaskId(0),
            action: krisix::identity::ActionId(0),
            target: TargetKey::None,
        }
    }
}

/// One pending task on the explicit non-recursive decomposition stack.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StackTask {
    /// Task to expand or execute next.
    pub task: TaskId,
    /// Current compound nesting depth (`0..=limits.max_depth`).
    pub depth: u16,
}

/// One reversible fact edit stored on the fixed-capacity undo stack.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UndoEntry {
    /// Fact slot overwritten in `shadow_facts`.
    pub key: FactKey,
    /// Previous value restored on backtrack.
    pub prev: FactValue,
}

/// One choice point saved on the explicit backtracking stack.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchFrame {
    /// Compound task being expanded at this choice point.
    pub compound_task: TaskId,
    /// Next untried method offset in `0..=method_len`.
    pub next_method_offset: u16,
    /// Nesting depth of `compound_task`.
    pub depth: u16,
    /// Saved length of `undo_stack` before trying a method.
    pub undo_mark: u32,
    /// Saved length of `working_plan` before trying a method.
    pub plan_mark: u32,
    /// Saved length of `working_mtr` before trying a method.
    pub mtr_mark: u32,
    /// Number of saved remaining tasks in this frame's slice of `frame_task_pool`.
    pub saved_tail_len: u32,
}

/// Core arbitration settlement passed by the host into `HtnPlanner::prepare_commit` (ADR-0007).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepCommitOutcome {
    /// No step completed or rejected this tick (idle or step still in flight).
    None,
    /// Core accepted and started/continued the step (still executing, not yet completed).
    AcceptedInFlight,
    /// The active step finished executing: advance cursor and apply `PlanAndExecute` effects.
    StepCompleted,
    /// Core arbitration declined the proposed step (lost channel/mask/quota).
    ///
    /// Strictly leaves `plan_cursor`, `committed_facts`, and `active_mtr` unchanged.
    Rejected,
    /// Execution was cancelled before completion (no cursor advance, no `PlanAndExecute` effects).
    Cancelled,
}

/// Exact buffer lengths for pure `#![no_std]` [HtnPlanner::from_buffers] and [HtnSnapshot::from_buffers].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannerRequirements {
    /// Number of fact slots (`domain.facts().len()`).
    pub facts: usize,
    /// Maximum primitive steps (`limits.max_plan_steps`).
    pub plan_steps: usize,
    /// Maximum MTR entries (`limits.max_frames`).
    pub mtr_len: usize,
    /// Maximum active task stack entries (`max_depth * max_method_subtasks + 1`).
    pub task_stack: usize,
    /// Maximum choice frames (`limits.max_frames`).
    pub frames: usize,
    /// Total saved tail pool entries (`limits.max_frames * task_stack`).
    pub frame_task_pool: usize,
    /// Maximum reversible undo entries (`limits.max_undo_entries`).
    pub undo_entries: usize,
}

impl PlannerRequirements {
    /// Validate `domain` against `limits` and compute exact buffer lengths.
    pub fn compute(domain: &CompiledDomain<'_>, limits: PlannerLimits) -> Result<Self, HtnError> {
        limits.validate()?;
        let facts = domain.facts().len();
        if facts > limits.max_facts as usize {
            return Err(HtnError::InvalidLimits);
        }
        let max_sub = domain.max_method_subtasks().max(1);
        let task_stack = usize::from(limits.max_depth)
            .checked_mul(max_sub)
            .and_then(|v| v.checked_add(1))
            .ok_or(HtnError::InvalidLimits)?;
        let frames = limits.max_frames as usize;
        let frame_task_pool = frames
            .checked_mul(task_stack)
            .ok_or(HtnError::InvalidLimits)?;
        if Layout::array::<FactValue>(facts).is_err()
            || Layout::array::<PlanStep>(limits.max_plan_steps as usize).is_err()
            || Layout::array::<u16>(frames).is_err()
            || Layout::array::<StackTask>(task_stack).is_err()
            || Layout::array::<StackTask>(frame_task_pool).is_err()
            || Layout::array::<SearchFrame>(frames).is_err()
            || Layout::array::<UndoEntry>(limits.max_undo_entries as usize).is_err()
        {
            return Err(HtnError::InvalidLimits);
        }
        Ok(Self {
            facts,
            plan_steps: limits.max_plan_steps as usize,
            mtr_len: frames,
            task_stack,
            frames,
            frame_task_pool,
            undo_entries: limits.max_undo_entries as usize,
        })
    }
}

/// Caller-supplied mutable slices for pure `#![no_std]` [HtnPlanner::from_buffers] and [HtnSnapshot::from_buffers].
#[derive(Debug)]
pub struct PlannerBuffers<'s> {
    /// Committed world facts (`req.facts`).
    pub committed_facts: &'s mut [FactValue],
    /// Working shadow facts (`req.facts`).
    pub shadow_facts: &'s mut [FactValue],
    /// Reversible undo stack (`req.undo_entries`).
    pub undo_stack: &'s mut [UndoEntry],
    /// Explicit search choice frames (`req.frames`).
    pub frames: &'s mut [SearchFrame],
    /// Per-frame saved task tails (`req.frame_task_pool`).
    pub frame_task_pool: &'s mut [StackTask],
    /// Active non-recursive task stack (`req.task_stack`).
    pub task_stack: &'s mut [StackTask],
    /// Working candidate plan buffer (`req.plan_steps`).
    pub working_plan: &'s mut [PlanStep],
    /// Working candidate MTR buffer (`req.mtr_len`).
    pub working_mtr: &'s mut [u16],
    /// Staged F+1 plan buffer (`req.plan_steps`).
    pub staged_plan: &'s mut [PlanStep],
    /// Staged F+1 MTR buffer (`req.mtr_len`).
    pub staged_mtr: &'s mut [u16],
    /// Staged F+1 `PausePlan` continuation tail (`req.task_stack`).
    pub staged_pause_tail: &'s mut [StackTask],
    /// Currently published active plan (`req.plan_steps`).
    pub active_plan: &'s mut [PlanStep],
    /// Currently published active MTR (`req.mtr_len`).
    pub active_mtr: &'s mut [u16],
    /// Currently published `PausePlan` continuation tail (`req.task_stack`).
    pub active_pause_tail: &'s mut [StackTask],
}

/// Reusable fixed-capacity snapshot slot for [HtnPlanner].
#[derive(Debug)]
pub struct HtnSnapshot<'s> {
    // Local schema for checking decoded primitive bindings.
    tasks: RoBuf<'s, TaskDef>,
    pub(crate) valid: bool,
    pub(crate) capture_gen: u64,
    pub(crate) domain_hash: [u8; 32],
    pub(crate) limits: PlannerLimits,
    pub(crate) agent: AgentId,
    pub(crate) canonical_digest: [u8; 32],

    // Scalar planner state:
    pub(crate) search_active: bool,
    pub(crate) search_root: TaskId,
    pub(crate) search_strict_mtr: bool,
    pub(crate) search_is_pause_resume: bool,
    pub(crate) search_deadline: Tick,
    pub(crate) search_expansions_used: u32,
    pub(crate) undo_len: usize,
    pub(crate) frame_len: usize,
    pub(crate) task_stack_len: usize,
    pub(crate) working_plan_len: usize,
    pub(crate) working_mtr_len: usize,

    pub(crate) has_staged_plan: bool,
    pub(crate) staged_root: TaskId,
    pub(crate) staged_completed_tick: u64,
    pub(crate) staged_plan_len: usize,
    pub(crate) staged_mtr_len: usize,
    pub(crate) staged_preserves_active_mtr: bool,
    pub(crate) staged_is_paused: bool,
    pub(crate) staged_pause_tail_len: usize,

    pub(crate) has_active_plan: bool,
    pub(crate) active_root: TaskId,
    pub(crate) active_plan_len: usize,
    pub(crate) active_cursor: usize,
    pub(crate) active_mtr_len: usize,
    pub(crate) active_is_paused: bool,
    pub(crate) active_pause_tail_len: usize,
    pub(crate) active_step_in_flight: bool,
    pub(crate) active_invalidated_awaiting_settlement: bool,
    pub(crate) last_outcome: Option<PlanOutcome>,

    // Fixed-capacity array buffers:
    pub(crate) committed_facts: MutBuf<'s, FactValue>,
    pub(crate) shadow_facts: MutBuf<'s, FactValue>,
    pub(crate) undo_stack: MutBuf<'s, UndoEntry>,
    pub(crate) frames: MutBuf<'s, SearchFrame>,
    pub(crate) frame_task_pool: MutBuf<'s, StackTask>,
    pub(crate) task_stack: MutBuf<'s, StackTask>,
    pub(crate) working_plan: MutBuf<'s, PlanStep>,
    pub(crate) working_mtr: MutBuf<'s, u16>,
    pub(crate) staged_plan: MutBuf<'s, PlanStep>,
    pub(crate) staged_mtr: MutBuf<'s, u16>,
    pub(crate) staged_pause_tail: MutBuf<'s, StackTask>,
    pub(crate) active_plan: MutBuf<'s, PlanStep>,
    pub(crate) active_mtr: MutBuf<'s, u16>,
    pub(crate) active_pause_tail: MutBuf<'s, StackTask>,
}

impl<'s> HtnSnapshot<'s> {
    pub(crate) fn validate_digest(&self) -> Result<(), HtnError> {
        // Recompute exact streaming `htn.planner.v1` canonical BLAKE3 digest with zero allocation!
        let mut h = CanonicalHasher::new(b"htn.planner.v1");
        h.update(&self.domain_hash);
        h.update(&self.agent.0.to_le_bytes());
        h.update(&self.limits.max_depth.to_le_bytes());
        h.update(&self.limits.max_frames.to_le_bytes());
        h.update(&self.limits.max_facts.to_le_bytes());
        h.update(&self.limits.max_expansions.to_le_bytes());
        h.update(&self.limits.max_plan_steps.to_le_bytes());
        h.update(&self.limits.max_undo_entries.to_le_bytes());

        for &v in &self.committed_facts[..] {
            hash_fact_value(v, &mut h);
        }

        h.update(&[u8::from(self.has_active_plan)]);
        if self.has_active_plan {
            h.update(&self.active_root.0.to_le_bytes());
            h.update(&(self.active_plan_len as u64).to_le_bytes());
            h.update(&(self.active_cursor as u64).to_le_bytes());
            h.update(&[
                u8::from(self.active_is_paused),
                u8::from(self.active_step_in_flight),
                u8::from(self.active_invalidated_awaiting_settlement),
            ]);
            for s in &self.active_plan[..self.active_plan_len] {
                hash_plan_step(*s, &mut h);
            }
            h.update(&(self.active_mtr_len as u64).to_le_bytes());
            for &m in &self.active_mtr[..self.active_mtr_len] {
                h.update(&m.to_le_bytes());
            }
            if self.active_is_paused {
                h.update(&(self.active_pause_tail_len as u64).to_le_bytes());
                for st in &self.active_pause_tail[..self.active_pause_tail_len] {
                    h.update(&st.task.0.to_le_bytes());
                    h.update(&st.depth.to_le_bytes());
                }
            }
        }

        h.update(&[u8::from(self.has_staged_plan)]);
        if self.has_staged_plan {
            h.update(&self.staged_root.0.to_le_bytes());
            h.update(&self.staged_completed_tick.to_le_bytes());
            h.update(&(self.staged_plan_len as u64).to_le_bytes());
            h.update(&[
                u8::from(self.staged_preserves_active_mtr),
                u8::from(self.staged_is_paused),
            ]);
            for s in &self.staged_plan[..self.staged_plan_len] {
                hash_plan_step(*s, &mut h);
            }
            h.update(&(self.staged_mtr_len as u64).to_le_bytes());
            for &m in &self.staged_mtr[..self.staged_mtr_len] {
                h.update(&m.to_le_bytes());
            }
            if self.staged_is_paused {
                h.update(&(self.staged_pause_tail_len as u64).to_le_bytes());
                for st in &self.staged_pause_tail[..self.staged_pause_tail_len] {
                    h.update(&st.task.0.to_le_bytes());
                    h.update(&st.depth.to_le_bytes());
                }
            }
        }

        h.update(&[u8::from(self.search_active)]);
        h.update(&self.search_expansions_used.to_le_bytes());
        if self.search_active {
            h.update(&self.search_root.0.to_le_bytes());
            h.update(&[
                u8::from(self.search_strict_mtr),
                u8::from(self.search_is_pause_resume),
            ]);
            h.update(&self.search_deadline.0.to_le_bytes());
            for &v in &self.shadow_facts[..] {
                hash_fact_value(v, &mut h);
            }
            h.update(&(self.undo_len as u64).to_le_bytes());
            for u in &self.undo_stack[..self.undo_len] {
                h.update(&u.key.0.to_le_bytes());
                hash_fact_value(u.prev, &mut h);
            }
            h.update(&(self.frame_len as u64).to_le_bytes());
            for (fi, f) in self.frames[..self.frame_len].iter().enumerate() {
                h.update(&f.compound_task.0.to_le_bytes());
                h.update(&f.next_method_offset.to_le_bytes());
                h.update(&f.depth.to_le_bytes());
                h.update(&f.undo_mark.to_le_bytes());
                h.update(&f.plan_mark.to_le_bytes());
                h.update(&f.mtr_mark.to_le_bytes());
                h.update(&f.saved_tail_len.to_le_bytes());
                let base = fi * self.task_stack.len();
                for st in &self.frame_task_pool[base..base + (f.saved_tail_len as usize)] {
                    h.update(&st.task.0.to_le_bytes());
                    h.update(&st.depth.to_le_bytes());
                }
            }
            h.update(&(self.task_stack_len as u64).to_le_bytes());
            for st in &self.task_stack[..self.task_stack_len] {
                h.update(&st.task.0.to_le_bytes());
                h.update(&st.depth.to_le_bytes());
            }
            h.update(&(self.working_plan_len as u64).to_le_bytes());
            for s in &self.working_plan[..self.working_plan_len] {
                hash_plan_step(*s, &mut h);
            }
            h.update(&(self.working_mtr_len as u64).to_le_bytes());
            for &m in &self.working_mtr[..self.working_mtr_len] {
                h.update(&m.to_le_bytes());
            }
        }

        match self.last_outcome {
            None => h.update(&[0]),
            Some(o) => h.update(&[1, o as u8]),
        }
        if h.finalize() != self.canonical_digest {
            return Err(HtnError::InvalidDomain);
        }

        Ok(())
    }

    pub(crate) fn validate_structure(&self) -> Result<(), HtnError> {
        let task_count = self.tasks.len();
        // Cross-flag & inactive-length invariants:
        if self.search_expansions_used > self.limits.max_expansions
            || usize::from(self.search_root.0) >= task_count
            || usize::from(self.staged_root.0) >= task_count
            || usize::from(self.active_root.0) >= task_count
            || self.undo_len > self.limits.max_undo_entries as usize
            || self.frame_len > self.limits.max_frames as usize
            || self.active_mtr_len > self.limits.max_frames as usize
            || self.staged_mtr_len > self.limits.max_frames as usize
            || self.working_plan_len > self.limits.max_plan_steps as usize
            || self.staged_plan_len > self.limits.max_plan_steps as usize
            || self.active_plan_len > self.limits.max_plan_steps as usize
            || self.active_cursor > self.active_plan_len
            || (self.active_invalidated_awaiting_settlement && !self.active_step_in_flight)
            || (self.staged_preserves_active_mtr
                && !(self.has_staged_plan
                    && self.has_active_plan
                    && self.active_is_paused
                    && self.active_cursor == self.active_plan_len))
            || (self.search_active && self.has_staged_plan)
            || (self.search_strict_mtr && !self.has_active_plan)
            || (self.search_is_pause_resume
                && (!self.search_active
                    || self.search_strict_mtr
                    || !self.has_active_plan
                    || !self.active_is_paused
                    || self.active_cursor < self.active_plan_len))
            || (!self.search_active
                && (self.undo_len != 0
                    || self.frame_len != 0
                    || self.task_stack_len != 0
                    || self.working_plan_len != 0
                    || self.working_mtr_len != 0))
            || (self.search_active && self.working_mtr_len != self.frame_len)
            || (!self.has_staged_plan
                && (self.staged_plan_len != 0
                    || self.staged_mtr_len != 0
                    || self.staged_is_paused
                    || self.staged_pause_tail_len != 0))
            || (!self.staged_is_paused && self.staged_pause_tail_len != 0)
            || (!self.has_active_plan
                && (self.active_plan_len != 0
                    || self.active_cursor != 0
                    || self.active_mtr_len != 0
                    || self.active_is_paused
                    || self.active_pause_tail_len != 0
                    || self.active_step_in_flight))
            || (!self.active_is_paused && self.active_pause_tail_len != 0)
            || (self.has_active_plan
                && ((self.active_cursor >= self.active_plan_len && !self.active_is_paused)
                    || (self.active_step_in_flight && self.active_cursor >= self.active_plan_len)))
        {
            return Err(HtnError::InvalidDomain);
        }

        // Validate task stack, pause tails, and frame saved tails (task bounds & depth <= max_depth).
        let check_stack = |items: &[StackTask]| -> Result<(), HtnError> {
            for st in items {
                if usize::from(st.task.0) >= task_count || st.depth > self.limits.max_depth {
                    return Err(HtnError::InvalidDomain);
                }
            }
            Ok(())
        };
        check_stack(&self.task_stack[..self.task_stack_len])?;
        check_stack(&self.staged_pause_tail[..self.staged_pause_tail_len])?;
        check_stack(&self.active_pause_tail[..self.active_pause_tail_len])?;

        // Validate search frames: compound task, method offset, depth, monotonic marks, `mtr_mark == fi`.
        let mut prev_undo = 0u32;
        let mut prev_plan = 0u32;
        for (fi, f) in self.frames[..self.frame_len].iter().enumerate() {
            let Some(TaskDef::Compound { method_len, .. }) =
                self.tasks.get(usize::from(f.compound_task.0)).copied()
            else {
                return Err(HtnError::InvalidDomain);
            };
            if f.next_method_offset == 0
                || f.next_method_offset > method_len
                || f.depth >= self.limits.max_depth
                || (f.saved_tail_len as usize) > self.task_stack.len()
                || (f.undo_mark as usize) > self.undo_len
                || (f.plan_mark as usize) > self.working_plan_len
                || (f.mtr_mark as usize) != fi
                || self.working_mtr[fi].checked_add(1) != Some(f.next_method_offset)
                || f.undo_mark < prev_undo
                || f.plan_mark < prev_plan
            {
                return Err(HtnError::InvalidDomain);
            }
            prev_undo = f.undo_mark;
            prev_plan = f.plan_mark;
            let base = fi * self.task_stack.len();
            check_stack(&self.frame_task_pool[base..base + (f.saved_tail_len as usize)])?;
        }

        // Validate PlanSteps bind to valid Primitive tasks with matching ActionIds.
        let check_steps = |steps: &[PlanStep]| -> Result<(), HtnError> {
            for s in steps {
                match self.tasks.get(usize::from(s.task.0)).copied() {
                    Some(TaskDef::Primitive {
                        action,
                        target_fact,
                        default_target,
                        ..
                    }) if action == s.action
                        && (target_fact.is_some() || s.target == default_target) => {}
                    _ => return Err(HtnError::InvalidDomain),
                }
            }
            Ok(())
        };
        check_steps(&self.working_plan[..self.working_plan_len])?;
        check_steps(&self.staged_plan[..self.staged_plan_len])?;
        check_steps(&self.active_plan[..self.active_plan_len])?;

        Ok(())
    }

    /// Construct a reusable [HtnSnapshot] using caller buffers and borrowing the
    /// domain's task table for allocation-free checkpoint validation.
    pub fn from_buffers(
        domain: &'s CompiledDomain<'_>,
        limits: PlannerLimits,
        buffers: PlannerBuffers<'s>,
    ) -> Result<Self, HtnError> {
        let req = PlannerRequirements::compute(domain, limits)?;
        if buffers.committed_facts.len() < req.facts
            || buffers.shadow_facts.len() < req.facts
            || buffers.undo_stack.len() < req.undo_entries
            || buffers.frames.len() < req.frames
            || buffers.frame_task_pool.len() < req.frame_task_pool
            || buffers.task_stack.len() < req.task_stack
            || buffers.working_plan.len() < req.plan_steps
            || buffers.working_mtr.len() < req.mtr_len
            || buffers.staged_plan.len() < req.plan_steps
            || buffers.staged_mtr.len() < req.mtr_len
            || buffers.staged_pause_tail.len() < req.task_stack
            || buffers.active_plan.len() < req.plan_steps
            || buffers.active_mtr.len() < req.mtr_len
            || buffers.active_pause_tail.len() < req.task_stack
        {
            return Err(HtnError::InvalidLimits);
        }
        let cf = &mut buffers.committed_facts[..req.facts];
        cf.fill(FactValue::default());
        let sf = &mut buffers.shadow_facts[..req.facts];
        sf.fill(FactValue::default());
        let us = &mut buffers.undo_stack[..req.undo_entries];
        us.fill(UndoEntry::default());
        let fr = &mut buffers.frames[..req.frames];
        fr.fill(SearchFrame::default());
        let fp = &mut buffers.frame_task_pool[..req.frame_task_pool];
        fp.fill(StackTask::default());
        let ts = &mut buffers.task_stack[..req.task_stack];
        ts.fill(StackTask::default());
        let wp = &mut buffers.working_plan[..req.plan_steps];
        wp.fill(PlanStep::default());
        let wm = &mut buffers.working_mtr[..req.mtr_len];
        wm.fill(0);
        let sp = &mut buffers.staged_plan[..req.plan_steps];
        sp.fill(PlanStep::default());
        let sm = &mut buffers.staged_mtr[..req.mtr_len];
        sm.fill(0);
        let spt = &mut buffers.staged_pause_tail[..req.task_stack];
        spt.fill(StackTask::default());
        let ap = &mut buffers.active_plan[..req.plan_steps];
        ap.fill(PlanStep::default());
        let am = &mut buffers.active_mtr[..req.mtr_len];
        am.fill(0);
        let apt = &mut buffers.active_pause_tail[..req.task_stack];
        apt.fill(StackTask::default());

        Ok(Self {
            valid: false,
            capture_gen: 0,
            tasks: RoBuf::borrowed(domain.tasks()),
            domain_hash: domain.hash(),
            limits,
            agent: AgentId(0),
            canonical_digest: [0; 32],
            search_active: false,
            search_root: TaskId(0),
            search_strict_mtr: false,
            search_is_pause_resume: false,
            search_deadline: Tick(0),
            search_expansions_used: 0,
            undo_len: 0,
            frame_len: 0,
            task_stack_len: 0,
            working_plan_len: 0,
            working_mtr_len: 0,
            has_staged_plan: false,
            staged_root: TaskId(0),
            staged_completed_tick: u64::MAX,
            staged_plan_len: 0,
            staged_mtr_len: 0,
            staged_preserves_active_mtr: false,
            staged_is_paused: false,
            staged_pause_tail_len: 0,
            has_active_plan: false,
            active_root: TaskId(0),
            active_plan_len: 0,
            active_cursor: 0,
            active_mtr_len: 0,
            active_is_paused: false,
            active_pause_tail_len: 0,
            active_step_in_flight: false,
            active_invalidated_awaiting_settlement: false,
            last_outcome: None,
            committed_facts: MutBuf::borrowed(cf),
            shadow_facts: MutBuf::borrowed(sf),
            undo_stack: MutBuf::borrowed(us),
            frames: MutBuf::borrowed(fr),
            frame_task_pool: MutBuf::borrowed(fp),
            task_stack: MutBuf::borrowed(ts),
            working_plan: MutBuf::borrowed(wp),
            working_mtr: MutBuf::borrowed(wm),
            staged_plan: MutBuf::borrowed(sp),
            staged_mtr: MutBuf::borrowed(sm),
            staged_pause_tail: MutBuf::borrowed(spt),
            active_plan: MutBuf::borrowed(ap),
            active_mtr: MutBuf::borrowed(am),
            active_pause_tail: MutBuf::borrowed(apt),
        })
    }

    /// Whether this snapshot holds valid captured state.
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Captured canonical BLAKE3 digest.
    pub const fn canonical_digest(&self) -> [u8; 32] {
        self.canonical_digest
    }
}

#[cfg(feature = "alloc")]
impl HtnSnapshot<'static> {
    /// Allocate a fixed-capacity owned [HtnSnapshot] matching `domain` and `limits`.
    pub fn new_owned(domain: &CompiledDomain<'_>, limits: PlannerLimits) -> Result<Self, HtnError> {
        let req = PlannerRequirements::compute(domain, limits)?;
        Ok(Self::with_requirements(domain, limits, req))
    }

    fn with_requirements(
        domain: &CompiledDomain<'_>,
        limits: PlannerLimits,
        req: PlannerRequirements,
    ) -> Self {
        Self {
            valid: false,
            capture_gen: 0,
            tasks: domain.snapshot_tasks(),
            domain_hash: domain.hash(),
            limits,
            agent: AgentId(0),
            search_active: false,
            search_root: TaskId(0),
            search_strict_mtr: false,
            search_is_pause_resume: false,
            search_deadline: Tick(0),
            search_expansions_used: 0,
            undo_len: 0,
            frame_len: 0,
            task_stack_len: 0,
            working_plan_len: 0,
            working_mtr_len: 0,
            has_staged_plan: false,
            staged_root: TaskId(0),
            staged_completed_tick: u64::MAX,
            staged_plan_len: 0,
            staged_mtr_len: 0,
            staged_preserves_active_mtr: false,
            staged_is_paused: false,
            staged_pause_tail_len: 0,
            has_active_plan: false,
            active_root: TaskId(0),
            active_plan_len: 0,
            active_cursor: 0,
            active_mtr_len: 0,
            active_is_paused: false,
            active_pause_tail_len: 0,
            active_step_in_flight: false,
            active_invalidated_awaiting_settlement: false,
            last_outcome: None,
            canonical_digest: [0; 32],
            committed_facts: MutBuf::owned_filled(req.facts, FactValue::Bool(false)),
            shadow_facts: MutBuf::owned_filled(req.facts, FactValue::Bool(false)),
            undo_stack: MutBuf::owned_filled(req.undo_entries, UndoEntry::default()),
            frames: MutBuf::owned_filled(req.frames, SearchFrame::default()),
            frame_task_pool: MutBuf::owned_filled(req.frame_task_pool, StackTask::default()),
            task_stack: MutBuf::owned_filled(req.task_stack, StackTask::default()),
            working_plan: MutBuf::owned_filled(req.plan_steps, PlanStep::default()),
            working_mtr: MutBuf::owned_filled(req.mtr_len, 0u16),
            staged_plan: MutBuf::owned_filled(req.plan_steps, PlanStep::default()),
            staged_mtr: MutBuf::owned_filled(req.mtr_len, 0u16),
            staged_pause_tail: MutBuf::owned_filled(req.task_stack, StackTask::default()),
            active_plan: MutBuf::owned_filled(req.plan_steps, PlanStep::default()),
            active_mtr: MutBuf::owned_filled(req.mtr_len, 0u16),
            active_pause_tail: MutBuf::owned_filled(req.task_stack, StackTask::default()),
        }
    }
}

/// Validated prepare token for infallible Stage 5 HTN commit publication (ADR-0007).
#[derive(Debug)]
pub struct PreparedHtnCommit {
    instance_id: u64,
    agent: AgentId,
    pub(crate) commit_epoch: u64,
    pub(crate) step_outcome: StepCommitOutcome,
    pub(crate) publish_staged: bool,
    pub(crate) invalidate_active: bool,
}

/// Validated restore token for infallible joint HTN restore (ADR-0007).
#[derive(Debug)]
pub struct PreparedHtnRestore {
    instance_id: u64,
    limits: PlannerLimits,
    pub(crate) capture_gen: u64,
    pub(crate) domain_hash: [u8; 32],
    pub(crate) agent: AgentId,
    pub(crate) canonical_digest: [u8; 32],
}

/// Bounded total-order HTN planner for one agent bound to a [CompiledDomain].
#[derive(Debug)]
pub struct HtnPlanner<'d, 's> {
    domain: &'d CompiledDomain<'d>,
    limits: PlannerLimits,
    req: PlannerRequirements,
    agent: AgentId,

    // In-progress sliced search state:
    search_active: bool,
    search_root: TaskId,
    search_strict_mtr: bool,
    search_is_pause_resume: bool,
    search_deadline: Tick,
    search_expansions_used: u32,
    undo_len: usize,
    frame_len: usize,
    task_stack_len: usize,
    working_plan_len: usize,
    working_mtr_len: usize,

    // Staged F+1 plan (invisible during completion tick F):
    has_staged_plan: bool,
    staged_root: TaskId,
    staged_completed_tick: u64,
    staged_plan_len: usize,
    staged_mtr_len: usize,
    staged_preserves_active_mtr: bool,
    staged_is_paused: bool,
    staged_pause_tail_len: usize,

    // Committed executing plan:
    has_active_plan: bool,
    active_root: TaskId,
    active_plan_len: usize,
    active_cursor: usize,
    active_mtr_len: usize,
    active_is_paused: bool,
    active_pause_tail_len: usize,
    active_step_in_flight: bool,
    active_invalidated_awaiting_settlement: bool,
    last_outcome: Option<PlanOutcome>,

    // Non-digest transaction tokens:
    instance_id: u64,
    commit_epoch: u64,

    // Fixed-capacity preallocated buffers:
    committed_facts: MutBuf<'s, FactValue>,
    shadow_facts: MutBuf<'s, FactValue>,
    undo_stack: MutBuf<'s, UndoEntry>,
    frames: MutBuf<'s, SearchFrame>,
    frame_task_pool: MutBuf<'s, StackTask>,
    task_stack: MutBuf<'s, StackTask>,
    working_plan: MutBuf<'s, PlanStep>,
    working_mtr: MutBuf<'s, u16>,
    staged_plan: MutBuf<'s, PlanStep>,
    staged_mtr: MutBuf<'s, u16>,
    staged_pause_tail: MutBuf<'s, StackTask>,
    active_plan: MutBuf<'s, PlanStep>,
    active_mtr: MutBuf<'s, u16>,
    active_pause_tail: MutBuf<'s, StackTask>,
}

#[cfg(feature = "alloc")]
impl<'d> HtnPlanner<'d, 'static> {
    /// Preallocate a fixed-capacity [HtnPlanner] using `alloc`.
    pub fn new_owned(
        domain: &'d CompiledDomain<'d>,
        limits: PlannerLimits,
        agent: AgentId,
    ) -> Result<Self, HtnError> {
        let req = PlannerRequirements::compute(domain, limits)?;
        let mut committed_facts = MutBuf::owned_filled(req.facts, FactValue::default());
        let mut shadow_facts = MutBuf::owned_filled(req.facts, FactValue::default());
        for (i, f) in domain.facts().iter().enumerate() {
            committed_facts[i] = f.default;
            shadow_facts[i] = f.default;
        }
        Ok(Self {
            domain,
            limits,
            req,
            agent,
            search_active: false,
            search_root: TaskId(0),
            search_strict_mtr: false,
            search_is_pause_resume: false,
            search_deadline: Tick(0),
            search_expansions_used: 0,
            undo_len: 0,
            frame_len: 0,
            task_stack_len: 0,
            working_plan_len: 0,
            working_mtr_len: 0,
            has_staged_plan: false,
            staged_root: TaskId(0),
            staged_completed_tick: u64::MAX,
            staged_plan_len: 0,
            staged_mtr_len: 0,
            staged_preserves_active_mtr: false,
            staged_is_paused: false,
            staged_pause_tail_len: 0,
            has_active_plan: false,
            active_root: TaskId(0),
            active_plan_len: 0,
            active_cursor: 0,
            active_mtr_len: 0,
            active_is_paused: false,
            active_pause_tail_len: 0,
            active_step_in_flight: false,
            active_invalidated_awaiting_settlement: false,
            last_outcome: None,
            instance_id: NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            commit_epoch: 1,
            committed_facts,
            shadow_facts,
            undo_stack: MutBuf::owned_filled(req.undo_entries, UndoEntry::default()),
            frames: MutBuf::owned_filled(req.frames, SearchFrame::default()),
            frame_task_pool: MutBuf::owned_filled(req.frame_task_pool, StackTask::default()),
            task_stack: MutBuf::owned_filled(req.task_stack, StackTask::default()),
            working_plan: MutBuf::owned_filled(req.plan_steps, PlanStep::default()),
            working_mtr: MutBuf::owned_filled(req.mtr_len, 0),
            staged_plan: MutBuf::owned_filled(req.plan_steps, PlanStep::default()),
            staged_mtr: MutBuf::owned_filled(req.mtr_len, 0),
            staged_pause_tail: MutBuf::owned_filled(req.task_stack, StackTask::default()),
            active_plan: MutBuf::owned_filled(req.plan_steps, PlanStep::default()),
            active_mtr: MutBuf::owned_filled(req.mtr_len, 0),
            active_pause_tail: MutBuf::owned_filled(req.task_stack, StackTask::default()),
        })
    }

    /// Allocate a matching reusable [HtnSnapshot].
    pub fn alloc_snapshot(&self) -> HtnSnapshot<'static> {
        HtnSnapshot::with_requirements(self.domain, self.limits, self.req)
    }
}

impl<'d, 's> HtnPlanner<'d, 's> {
    /// Construct a pure `#![no_std]` zero-`alloc` [HtnPlanner] from caller-owned slices.
    pub fn from_buffers(
        domain: &'d CompiledDomain<'d>,
        limits: PlannerLimits,
        agent: AgentId,
        buffers: PlannerBuffers<'s>,
    ) -> Result<Self, HtnError> {
        let req = PlannerRequirements::compute(domain, limits)?;
        if buffers.committed_facts.len() < req.facts
            || buffers.shadow_facts.len() < req.facts
            || buffers.undo_stack.len() < req.undo_entries
            || buffers.frames.len() < req.frames
            || buffers.frame_task_pool.len() < req.frame_task_pool
            || buffers.task_stack.len() < req.task_stack
            || buffers.working_plan.len() < req.plan_steps
            || buffers.working_mtr.len() < req.mtr_len
            || buffers.staged_plan.len() < req.plan_steps
            || buffers.staged_mtr.len() < req.mtr_len
            || buffers.staged_pause_tail.len() < req.task_stack
            || buffers.active_plan.len() < req.plan_steps
            || buffers.active_mtr.len() < req.mtr_len
            || buffers.active_pause_tail.len() < req.task_stack
        {
            return Err(HtnError::InvalidLimits);
        }
        let cf = &mut buffers.committed_facts[..req.facts];
        let sf = &mut buffers.shadow_facts[..req.facts];
        for (i, f) in domain.facts().iter().enumerate() {
            cf[i] = f.default;
            sf[i] = f.default;
        }
        let us = &mut buffers.undo_stack[..req.undo_entries];
        us.fill(UndoEntry::default());
        let fr = &mut buffers.frames[..req.frames];
        fr.fill(SearchFrame::default());
        let fp = &mut buffers.frame_task_pool[..req.frame_task_pool];
        fp.fill(StackTask::default());
        let ts = &mut buffers.task_stack[..req.task_stack];
        ts.fill(StackTask::default());
        let wp = &mut buffers.working_plan[..req.plan_steps];
        wp.fill(PlanStep::default());
        let wm = &mut buffers.working_mtr[..req.mtr_len];
        wm.fill(0);
        let sp = &mut buffers.staged_plan[..req.plan_steps];
        sp.fill(PlanStep::default());
        let sm = &mut buffers.staged_mtr[..req.mtr_len];
        sm.fill(0);
        let spt = &mut buffers.staged_pause_tail[..req.task_stack];
        spt.fill(StackTask::default());
        let ap = &mut buffers.active_plan[..req.plan_steps];
        ap.fill(PlanStep::default());
        let am = &mut buffers.active_mtr[..req.mtr_len];
        am.fill(0);
        let apt = &mut buffers.active_pause_tail[..req.task_stack];
        apt.fill(StackTask::default());

        Ok(Self {
            domain,
            limits,
            req,
            agent,
            search_active: false,
            search_root: TaskId(0),
            search_strict_mtr: false,
            search_is_pause_resume: false,
            search_deadline: Tick(0),
            search_expansions_used: 0,
            undo_len: 0,
            frame_len: 0,
            task_stack_len: 0,
            working_plan_len: 0,
            working_mtr_len: 0,
            has_staged_plan: false,
            staged_root: TaskId(0),
            staged_completed_tick: u64::MAX,
            staged_plan_len: 0,
            staged_mtr_len: 0,
            staged_preserves_active_mtr: false,
            staged_is_paused: false,
            staged_pause_tail_len: 0,
            has_active_plan: false,
            active_root: TaskId(0),
            active_plan_len: 0,
            active_cursor: 0,
            active_mtr_len: 0,
            active_is_paused: false,
            active_pause_tail_len: 0,
            active_step_in_flight: false,
            active_invalidated_awaiting_settlement: false,
            last_outcome: None,
            instance_id: NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            commit_epoch: 1,
            committed_facts: MutBuf::borrowed(cf),
            shadow_facts: MutBuf::borrowed(sf),
            undo_stack: MutBuf::borrowed(us),
            frames: MutBuf::borrowed(fr),
            frame_task_pool: MutBuf::borrowed(fp),
            task_stack: MutBuf::borrowed(ts),
            working_plan: MutBuf::borrowed(wp),
            working_mtr: MutBuf::borrowed(wm),
            staged_plan: MutBuf::borrowed(sp),
            staged_mtr: MutBuf::borrowed(sm),
            staged_pause_tail: MutBuf::borrowed(spt),
            active_plan: MutBuf::borrowed(ap),
            active_mtr: MutBuf::borrowed(am),
            active_pause_tail: MutBuf::borrowed(apt),
        })
    }

    /// Owning agent ID.
    pub const fn agent(&self) -> AgentId {
        self.agent
    }

    /// Planner limits.
    pub const fn limits(&self) -> PlannerLimits {
        self.limits
    }

    /// Read a committed world fact.
    pub fn fact(&self, key: FactKey) -> Option<FactValue> {
        self.committed_facts.get(usize::from(key.0)).copied()
    }

    /// Borrow all committed world facts.
    pub fn committed_facts(&self) -> &[FactValue] {
        &self.committed_facts
    }

    /// Project a host-observed fact into committed world state (type-checked against schema).
    ///
    /// Invalidates any previously prepared [PreparedHtnCommit] token so `ExecutingConditions`
    /// cannot be bypassed across mid-transaction fact mutations.
    pub fn set_fact(&mut self, key: FactKey, value: FactValue) -> Result<(), HtnError> {
        let def = self
            .domain
            .facts()
            .get(usize::from(key.0))
            .ok_or(HtnError::InvalidFact)?;
        if def.kind != value.kind() {
            return Err(HtnError::InvalidFact);
        }
        self.committed_facts[usize::from(key.0)] = value;
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
        Ok(())
    }

    /// Most recent planner/execution outcome.
    pub const fn last_outcome(&self) -> Option<PlanOutcome> {
        self.last_outcome
    }

    /// Cumulative expansions consumed by the current or last planning request.
    pub const fn expansions_used(&self) -> u32 {
        self.search_expansions_used
    }

    /// Whether a sliced search is currently paused in progress.
    pub const fn is_search_active(&self) -> bool {
        self.search_active
    }

    /// Whether a finished search result is staged awaiting `F+1` publication.
    pub const fn has_staged_plan(&self) -> bool {
        self.has_staged_plan
    }

    /// Active committed plan steps (empty when no active plan).
    pub fn active_plan(&self) -> &[PlanStep] {
        if self.has_active_plan {
            &self.active_plan[..self.active_plan_len]
        } else {
            &[]
        }
    }

    /// Active committed root-level MTR (empty when no active plan).
    pub fn active_mtr(&self) -> &[u16] {
        if self.has_active_plan {
            &self.active_mtr[..self.active_mtr_len]
        } else {
            &[]
        }
    }

    /// Current execution cursor inside `active_plan()`.
    pub const fn active_cursor(&self) -> usize {
        self.active_cursor
    }

    /// Whether the active plan is currently marked in-flight in Core.
    pub const fn is_step_in_flight(&self) -> bool {
        self.active_step_in_flight
    }

    /// Borrow the bound [CompiledDomain].
    pub const fn domain(&self) -> &'d CompiledDomain<'d> {
        self.domain
    }

    /// Borrow the remaining unexecuted steps of the active plan (`&active_plan()[active_cursor()..]`).
    pub fn active_plan_remaining(&self) -> &[PlanStep] {
        if !self.has_active_plan || self.active_cursor >= self.active_plan_len {
            return &[];
        }
        &self.active_plan[self.active_cursor..self.active_plan_len]
    }

    /// Explicitly cancel any active plan, staged plan, and in-progress search while preserving
    /// committed facts.
    pub fn cancel_plan(&mut self) {
        self.clear_active_plan();
        self.clear_search_scratch();
        self.clear_staged_plan();
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
    }

    /// Whether the active plan has finished its prefix steps and is idle awaiting
    /// [HtnPlanner::begin_resume_pause] (returns `false` once continuation search is running or
    /// already staged for F+1 publication).
    pub const fn is_awaiting_pause_continuation(&self) -> bool {
        self.has_active_plan
            && self.active_is_paused
            && self.active_cursor >= self.active_plan_len
            && !self.search_active
            && !self.has_staged_plan
    }

    /// Return the current step, including an invalidated step still awaiting Core
    /// settlement. Use [Self::propose_current_step] to check proposal eligibility.
    pub fn current_step(&self) -> Option<PlanStep> {
        if !self.has_active_plan || self.active_cursor >= self.active_plan_len {
            return None;
        }
        Some(self.active_plan[self.active_cursor])
    }

    /// Evaluate the current step's `ExecutingConditions` against `committed_facts` (ADR-0009).
    ///
    /// Returns `true` if no step is active or all executing conditions hold; `false` if invalidated.
    pub fn executing_conditions_hold(&self) -> bool {
        let Some(step) = self.current_step() else {
            return true;
        };
        let Some(TaskDef::Primitive {
            exec_cond_start,
            exec_cond_len,
            ..
        }) = self.domain.task(step.task)
        else {
            return false;
        };
        self.domain
            .eval_conditions(exec_cond_start, exec_cond_len, &self.committed_facts)
    }

    /// Convert the current active plan step into an ordinary Core [ActionProposal] (ADR-0007).
    ///
    /// Returns no proposal for a missing or invalidated step, even if its conditions recover.
    pub fn propose_current_step(
        &self,
        action_def: &ActionDef,
        utility: UtilityValue,
        is_incumbent: bool,
    ) -> Result<Option<ActionProposal>, HtnError> {
        let Some(step) = self.current_step() else {
            return Ok(None);
        };
        if self.active_invalidated_awaiting_settlement || !self.executing_conditions_hold() {
            return Ok(None);
        }
        if action_def.id != step.action
            || utility == UtilityValue::ZERO
            || (action_def.quota_pool.is_some() && action_def.quota_lease_ticks.0 == 0)
        {
            return Err(HtnError::InvalidDomain);
        }
        if action_def.targeted && step.target == TargetKey::None {
            return Err(HtnError::InvalidFact);
        }
        if !action_def.targeted && step.target != TargetKey::None {
            return Err(HtnError::InvalidFact);
        }
        Ok(Some(ActionProposal {
            agent: self.agent,
            channel: action_def.channel,
            action: action_def.id,
            target: step.target,
            priority: action_def.priority,
            resources: action_def.resources,
            utility,
            is_incumbent,
            quota_pool: action_def.quota_pool,
            quota_lease_ticks: action_def.quota_lease_ticks,
        }))
    }

    /// Start a new planning request from `root_task` at `now` with `timeout`.
    ///
    /// Resets cumulative `expansions_used = 0` (only a new request resets cumulative counters!).
    /// When `strict_mtr_replan` is `true` and an active plan exists, only a plan with strictly
    /// lower static MTR is accepted; equal MTRs do not replace.
    pub fn begin_plan(
        &mut self,
        root_task: TaskId,
        now: Tick,
        timeout: TickDelta,
        strict_mtr_replan: bool,
    ) -> Result<(), HtnError> {
        if usize::from(root_task.0) >= self.domain.tasks().len() || timeout.0 == 0 {
            return Err(HtnError::InvalidDomain);
        }
        let deadline = now.checked_add(timeout).ok_or(HtnError::InvalidLimits)?;
        self.shadow_facts.copy_from_slice(&self.committed_facts);
        self.search_active = true;
        self.search_root = root_task;
        self.search_strict_mtr = strict_mtr_replan && self.has_active_plan;
        self.search_is_pause_resume = false;
        self.search_deadline = deadline;
        self.search_expansions_used = 0;
        self.undo_len = 0;
        self.frame_len = 0;
        self.working_plan_len = 0;
        self.working_mtr_len = 0;
        self.task_stack[0] = StackTask {
            task: root_task,
            depth: 0,
        };
        self.task_stack_len = 1;
        self.clear_staged_plan();
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
        Ok(())
    }

    /// Start a new planning request resuming a saved `PausePlan` continuation against current
    /// `committed_facts` once all prefix steps before `PausePlan` have completed.
    ///
    /// Preserves the root plan's `active_mtr` and `active_root` wake tag across pause phases,
    /// while giving the resumed search the full `max_frames` / `working_mtr` budget!
    pub fn begin_resume_pause(&mut self, now: Tick, timeout: TickDelta) -> Result<(), HtnError> {
        if !self.is_awaiting_pause_continuation() || timeout.0 == 0 {
            return Err(HtnError::InvalidDomain);
        }
        let deadline = now.checked_add(timeout).ok_or(HtnError::InvalidLimits)?;
        self.shadow_facts.copy_from_slice(&self.committed_facts);
        self.search_active = true;
        self.search_root = self.active_root;
        self.search_strict_mtr = false;
        self.search_is_pause_resume = true;
        self.search_deadline = deadline;
        self.search_expansions_used = 0;
        self.undo_len = 0;
        self.frame_len = 0;
        self.working_plan_len = 0;
        // Fresh working MTR for this resumed phase (keeps `working_mtr_len == frame_len` invariant
        // and preserves the root-level `active_mtr` on publication to prevent `PausePlan` thrash).
        self.working_mtr_len = 0;
        let tlen = self.active_pause_tail_len;
        self.task_stack[..tlen].copy_from_slice(&self.active_pause_tail[..tlen]);
        self.task_stack_len = tlen;
        self.clear_staged_plan();
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
        Ok(())
    }

    /// Advance the active planning request by at most `slice_budget` deterministic expansions.
    ///
    /// 1. Mandatory deadline expiry runs FIRST even when `slice_budget == 0`, terminating the
    ///    request with `(PlanOutcome::Invalidated, Some(ExtensionMandatoryItem))` (clearly
    ///    distinct from a resumable `PlanOutcome::BudgetExhausted` slice pause!).
    /// 2. Before EVERY expansion, calls `PlannerLimits::check_expansion(expanded, slice_remaining)`
    ///    so cumulative `ExpansionLimitReached` strictly takes precedence over `BudgetExhausted`.
    /// 3. Completed plans (`Ready` or `Pending` at `PausePlan`) stage into `staged_plan` and first
    ///    become visible at `F+1` (`tick > staged_completed_tick`) via `prepare_commit` / `publish_commit`.
    pub fn step_plan(
        &mut self,
        now: Tick,
        slice_budget: u32,
    ) -> (PlanOutcome, Option<ExtensionMandatoryItem>) {
        if !self.search_active {
            let outcome = self.last_outcome.unwrap_or(PlanOutcome::NoPlan);
            return (outcome, None);
        }

        // Mandatory planning deadline runs even at `slice_budget == 0`.
        if self.search_deadline.is_due(now) {
            let root = self.search_root;
            self.abort_search(PlanOutcome::Invalidated);
            let wake = ExtensionMandatoryItem {
                agent: self.agent,
                tag: u32::from(root.0),
            };
            return (PlanOutcome::Invalidated, Some(wake));
        }

        let mut slice_remaining = slice_budget;
        loop {
            // 1. Check completion (all remaining tasks decomposed!).
            if self.task_stack_len == 0 {
                if self.search_strict_mtr
                    && !is_strictly_better_mtr(
                        &self.working_mtr[..self.working_mtr_len],
                        &self.active_mtr[..self.active_mtr_len],
                    )
                {
                    match self.backtrack_one() {
                        BacktrackResult::Resumed => continue,
                        BacktrackResult::Exhausted => {
                            self.abort_search(PlanOutcome::NoPlan);
                            return (PlanOutcome::NoPlan, None);
                        }
                        BacktrackResult::CapacityExceeded => {
                            self.abort_search(PlanOutcome::CapacityExceeded);
                            return (PlanOutcome::CapacityExceeded, None);
                        }
                    }
                }
                self.stage_working_plan(now, false);
                self.last_outcome = Some(PlanOutcome::Ready);
                return (PlanOutcome::Ready, None);
            }

            // 2. Enforce expansion caps BEFORE every decomposition step (ADR-0009).
            if let Err(limit_outcome) = self
                .limits
                .check_expansion(self.search_expansions_used, slice_remaining)
            {
                if limit_outcome == PlanOutcome::ExpansionLimitReached {
                    self.abort_search(PlanOutcome::ExpansionLimitReached);
                } else {
                    self.last_outcome = Some(PlanOutcome::BudgetExhausted);
                }
                return (limit_outcome, None);
            }
            self.search_expansions_used += 1;
            slice_remaining -= 1;

            // 3. Pop next task from top of total-order stack.
            self.task_stack_len -= 1;
            let current = self.task_stack[self.task_stack_len];
            let Some(task_def) = self.domain.task(current.task) else {
                self.abort_search(PlanOutcome::NoPlan);
                return (PlanOutcome::NoPlan, None);
            };

            match task_def {
                TaskDef::PausePlan => {
                    // An incomplete `PausePlan` prefix must have a strictly smaller method index
                    // before any divergence to beat an incumbent (never beats a longer matching prefix).
                    if self.search_strict_mtr
                        && !is_strictly_better_mtr_for_pause(
                            &self.working_mtr[..self.working_mtr_len],
                            &self.active_mtr[..self.active_mtr_len],
                        )
                    {
                        match self.backtrack_one() {
                            BacktrackResult::Resumed => continue,
                            BacktrackResult::Exhausted => {
                                self.abort_search(PlanOutcome::NoPlan);
                                return (PlanOutcome::NoPlan, None);
                            }
                            BacktrackResult::CapacityExceeded => {
                                self.abort_search(PlanOutcome::CapacityExceeded);
                                return (PlanOutcome::CapacityExceeded, None);
                            }
                        }
                    }
                    self.stage_working_plan(now, true);
                    self.last_outcome = Some(PlanOutcome::Pending);
                    return (PlanOutcome::Pending, None);
                }

                TaskDef::Primitive {
                    action,
                    default_target,
                    target_fact,
                    precond_start,
                    precond_len,
                    effect_start,
                    effect_len,
                    ..
                } => {
                    if !self
                        .domain
                        .eval_conditions(precond_start, precond_len, &self.shadow_facts)
                    {
                        match self.backtrack_one() {
                            BacktrackResult::Resumed => continue,
                            BacktrackResult::Exhausted => {
                                self.abort_search(PlanOutcome::NoPlan);
                                return (PlanOutcome::NoPlan, None);
                            }
                            BacktrackResult::CapacityExceeded => {
                                self.abort_search(PlanOutcome::CapacityExceeded);
                                return (PlanOutcome::CapacityExceeded, None);
                            }
                        }
                    }
                    if self.working_plan_len >= self.req.plan_steps {
                        self.abort_search(PlanOutcome::CapacityExceeded);
                        return (PlanOutcome::CapacityExceeded, None);
                    }
                    let target = match target_fact {
                        Some(fk) => match self.shadow_facts[usize::from(fk.0)] {
                            FactValue::Target(t) => t,
                            _ => {
                                self.abort_search(PlanOutcome::NoPlan);
                                return (PlanOutcome::NoPlan, None);
                            }
                        },
                        None => default_target,
                    };

                    let es = effect_start as usize;
                    let el = usize::from(effect_len);
                    if self.undo_len + el > self.req.undo_entries {
                        self.abort_search(PlanOutcome::CapacityExceeded);
                        return (PlanOutcome::CapacityExceeded, None);
                    }
                    for eff in &self.domain.effects()[es..es + el] {
                        let k = usize::from(eff.key.0);
                        let prev = self.shadow_facts[k];
                        let Some(next) = eff.apply(prev) else {
                            self.abort_search(PlanOutcome::NoPlan);
                            return (PlanOutcome::NoPlan, None);
                        };
                        self.undo_stack[self.undo_len] = UndoEntry { key: eff.key, prev };
                        self.undo_len += 1;
                        self.shadow_facts[k] = next;
                    }

                    self.working_plan[self.working_plan_len] = PlanStep {
                        task: current.task,
                        action,
                        target,
                    };
                    self.working_plan_len += 1;
                }

                TaskDef::Compound {
                    method_start,
                    method_len,
                } => {
                    if current.depth >= self.limits.max_depth || method_len == 0 {
                        match self.backtrack_one() {
                            BacktrackResult::Resumed => continue,
                            BacktrackResult::Exhausted => {
                                self.abort_search(PlanOutcome::NoPlan);
                                return (PlanOutcome::NoPlan, None);
                            }
                            BacktrackResult::CapacityExceeded => {
                                self.abort_search(PlanOutcome::CapacityExceeded);
                                return (PlanOutcome::CapacityExceeded, None);
                            }
                        }
                    }

                    if self.frame_len >= self.req.frames || self.working_mtr_len >= self.req.mtr_len
                    {
                        self.abort_search(PlanOutcome::CapacityExceeded);
                        return (PlanOutcome::CapacityExceeded, None);
                    }

                    let frame_idx = self.frame_len;
                    let tail_len = self.task_stack_len;
                    let pool_base = frame_idx * self.req.task_stack;
                    self.frame_task_pool[pool_base..pool_base + tail_len]
                        .copy_from_slice(&self.task_stack[..tail_len]);
                    self.frames[frame_idx] = SearchFrame {
                        compound_task: current.task,
                        next_method_offset: 0,
                        depth: current.depth,
                        undo_mark: self.undo_len as u32,
                        plan_mark: self.working_plan_len as u32,
                        mtr_mark: self.working_mtr_len as u32,
                        saved_tail_len: tail_len as u32,
                    };
                    self.frame_len += 1;

                    match self.try_advance_top_frame(method_start, method_len) {
                        AdvanceResult::Pushed => {}
                        AdvanceResult::NoMatch => {
                            self.frame_len -= 1;
                            match self.backtrack_one() {
                                BacktrackResult::Resumed => {}
                                BacktrackResult::Exhausted => {
                                    self.abort_search(PlanOutcome::NoPlan);
                                    return (PlanOutcome::NoPlan, None);
                                }
                                BacktrackResult::CapacityExceeded => {
                                    self.abort_search(PlanOutcome::CapacityExceeded);
                                    return (PlanOutcome::CapacityExceeded, None);
                                }
                            }
                        }
                        AdvanceResult::CapacityExceeded => {
                            self.abort_search(PlanOutcome::CapacityExceeded);
                            return (PlanOutcome::CapacityExceeded, None);
                        }
                    }
                }
            }
        }
    }

    /// Validate phase of joint Stage 5 commit (ADR-0007).
    ///
    /// Rejects `AcceptedInFlight` / `StepCompleted` when no active step exists, and holds any
    /// staged replacement plan until an in-flight active step settles (`StepCompleted`,
    /// `Rejected`, or `Cancelled`).
    pub fn prepare_commit(
        &self,
        tick: Tick,
        step_outcome: StepCommitOutcome,
    ) -> Result<PreparedHtnCommit, HtnError> {
        if matches!(
            step_outcome,
            StepCommitOutcome::AcceptedInFlight | StepCommitOutcome::StepCompleted
        ) && self.current_step().is_none()
        {
            return Err(HtnError::InvalidDomain);
        }
        let still_in_flight = self.has_active_plan
            && match step_outcome {
                StepCommitOutcome::AcceptedInFlight => true,
                StepCommitOutcome::None => self.active_step_in_flight,
                StepCommitOutcome::Rejected
                | StepCommitOutcome::Cancelled
                | StepCommitOutcome::StepCompleted => false,
            };
        let publish_staged =
            self.has_staged_plan && tick.0 > self.staged_completed_tick && !still_in_flight;
        let invalidate_active = !publish_staged
            && self.has_active_plan
            && !matches!(step_outcome, StepCommitOutcome::StepCompleted)
            && !self.executing_conditions_hold();
        Ok(PreparedHtnCommit {
            instance_id: self.instance_id,
            agent: self.agent,
            commit_epoch: self.commit_epoch,
            step_outcome,
            publish_staged,
            invalidate_active,
        })
    }

    /// Convenience standalone commit (`prepare_commit` + `publish_commit`).
    pub fn commit(&mut self, tick: Tick, step_outcome: StepCommitOutcome) -> Result<(), HtnError> {
        let prepared = self.prepare_commit(tick, step_outcome)?;
        self.publish_commit(prepared);
        Ok(())
    }

    /// Convenience standalone restore (`prepare_restore` + `publish_restore`).
    pub fn restore(&mut self, slot: &HtnSnapshot<'_>) -> Result<(), HtnError> {
        let prepared = self.prepare_restore(slot)?;
        self.publish_restore(slot, prepared);
        Ok(())
    }

    /// Infallible publish phase of joint Stage 5 commit (ADR-0007).
    ///
    /// # Panics
    ///
    /// Panics if `prepared` is stale.
    pub fn publish_commit(&mut self, prepared: PreparedHtnCommit) {
        assert_eq!(prepared.instance_id, self.instance_id, "foreign HTN token");
        assert_eq!(prepared.agent, self.agent);
        assert_eq!(
            prepared.commit_epoch, self.commit_epoch,
            "stale PreparedHtnCommit token"
        );

        // 1. Settle current active step outcome BEFORE publishing any replacement staged plan.
        if self.has_active_plan {
            match prepared.step_outcome {
                StepCommitOutcome::None => {}
                StepCommitOutcome::AcceptedInFlight => {
                    self.active_step_in_flight = true;
                }
                StepCommitOutcome::Rejected => {
                    // Strictly preserve cursor, committed facts, and active MTR!
                    self.active_step_in_flight = false;
                    self.last_outcome = Some(PlanOutcome::Rejected);
                }
                StepCommitOutcome::Cancelled => {
                    self.active_step_in_flight = false;
                }
                StepCommitOutcome::StepCompleted => {
                    self.active_step_in_flight = false;
                    if self.active_cursor < self.active_plan_len {
                        let step = self.active_plan[self.active_cursor];
                        self.apply_committed_step_effects(step.task);
                        self.active_cursor += 1;
                        if self.active_cursor >= self.active_plan_len && !self.active_is_paused {
                            self.clear_active_plan();
                        }
                    }
                }
            }
        }

        // Invalidation is sticky until Core settles. Committed effects can also
        // invalidate the successor immediately.
        if self.has_active_plan
            && (self.active_invalidated_awaiting_settlement
                || prepared.invalidate_active
                || (prepared.step_outcome == StepCommitOutcome::StepCompleted
                    && !prepared.publish_staged
                    && !self.executing_conditions_hold()))
        {
            if self.active_step_in_flight {
                self.active_invalidated_awaiting_settlement = true;
            } else {
                self.clear_active_plan();
            }
            self.last_outcome = Some(PlanOutcome::Invalidated);
        }

        // 3. Publish F+1 staged plan (if ready).
        if prepared.publish_staged {
            assert!(self.has_staged_plan, "staged HTN plan missing");
            let plen = self.staged_plan_len;
            let tlen = self.staged_pause_tail_len;
            let becomes_active = plen > 0 || self.staged_is_paused;
            if becomes_active {
                self.active_plan[..plen].copy_from_slice(&self.staged_plan[..plen]);
                self.active_pause_tail[..tlen].copy_from_slice(&self.staged_pause_tail[..tlen]);
                if !self.staged_preserves_active_mtr || !self.has_active_plan {
                    let mlen = self.staged_mtr_len;
                    self.active_mtr[..mlen].copy_from_slice(&self.staged_mtr[..mlen]);
                    self.active_mtr_len = mlen;
                }
                self.active_root = self.staged_root;
                self.active_plan_len = plen;
                self.active_cursor = 0;
                self.active_is_paused = self.staged_is_paused;
                self.active_pause_tail_len = tlen;
                self.active_step_in_flight = false;
                self.has_active_plan = true;
            } else {
                self.clear_active_plan();
            }

            self.clear_staged_plan();
        }

        self.commit_epoch = self.commit_epoch.wrapping_add(1);
    }

    /// Capture complete authoritative planner state into a matching-dimension `slot` (zero heap allocation).
    pub fn capture(&self, slot: &mut HtnSnapshot<'_>) -> Result<(), HtnError> {
        if slot.domain_hash != self.domain.hash() {
            return Err(HtnError::InvalidDomain);
        }
        if slot.committed_facts.len() != self.req.facts
            || slot.shadow_facts.len() != self.req.facts
            || slot.undo_stack.len() < self.req.undo_entries
            || slot.frames.len() < self.req.frames
            || slot.frame_task_pool.len() < self.req.frame_task_pool
            || slot.task_stack.len() != self.req.task_stack
            || slot.working_plan.len() < self.req.plan_steps
            || slot.working_mtr.len() < self.req.mtr_len
            || slot.staged_plan.len() < self.req.plan_steps
            || slot.staged_mtr.len() < self.req.mtr_len
            || slot.staged_pause_tail.len() < self.req.task_stack
            || slot.active_plan.len() < self.req.plan_steps
            || slot.active_mtr.len() < self.req.mtr_len
            || slot.active_pause_tail.len() < self.req.task_stack
        {
            return Err(HtnError::InvalidLimits);
        }
        slot.committed_facts.copy_from_slice(&self.committed_facts);
        slot.shadow_facts.copy_from_slice(&self.shadow_facts);
        slot.undo_stack[..self.undo_len].copy_from_slice(&self.undo_stack[..self.undo_len]);
        slot.frames[..self.frame_len].copy_from_slice(&self.frames[..self.frame_len]);
        let pool_used = self.frame_len * self.req.task_stack;
        slot.frame_task_pool[..pool_used].copy_from_slice(&self.frame_task_pool[..pool_used]);
        slot.task_stack[..self.task_stack_len]
            .copy_from_slice(&self.task_stack[..self.task_stack_len]);
        slot.working_plan[..self.working_plan_len]
            .copy_from_slice(&self.working_plan[..self.working_plan_len]);
        slot.working_mtr[..self.working_mtr_len]
            .copy_from_slice(&self.working_mtr[..self.working_mtr_len]);
        slot.staged_plan[..self.staged_plan_len]
            .copy_from_slice(&self.staged_plan[..self.staged_plan_len]);
        slot.staged_mtr[..self.staged_mtr_len]
            .copy_from_slice(&self.staged_mtr[..self.staged_mtr_len]);
        slot.staged_pause_tail[..self.staged_pause_tail_len]
            .copy_from_slice(&self.staged_pause_tail[..self.staged_pause_tail_len]);
        slot.active_plan[..self.active_plan_len]
            .copy_from_slice(&self.active_plan[..self.active_plan_len]);
        slot.active_mtr[..self.active_mtr_len]
            .copy_from_slice(&self.active_mtr[..self.active_mtr_len]);
        slot.active_pause_tail[..self.active_pause_tail_len]
            .copy_from_slice(&self.active_pause_tail[..self.active_pause_tail_len]);

        slot.capture_gen = slot.capture_gen.wrapping_add(1).max(1);
        slot.limits = self.limits;
        slot.agent = self.agent;
        slot.search_active = self.search_active;
        slot.search_root = self.search_root;
        slot.search_strict_mtr = self.search_strict_mtr;
        slot.search_is_pause_resume = self.search_is_pause_resume;
        slot.search_deadline = self.search_deadline;
        slot.search_expansions_used = self.search_expansions_used;
        slot.undo_len = self.undo_len;
        slot.frame_len = self.frame_len;
        slot.task_stack_len = self.task_stack_len;
        slot.working_plan_len = self.working_plan_len;
        slot.working_mtr_len = self.working_mtr_len;
        slot.has_staged_plan = self.has_staged_plan;
        slot.staged_root = self.staged_root;
        slot.staged_completed_tick = self.staged_completed_tick;
        slot.staged_plan_len = self.staged_plan_len;
        slot.staged_mtr_len = self.staged_mtr_len;
        slot.staged_preserves_active_mtr = self.staged_preserves_active_mtr;
        slot.staged_is_paused = self.staged_is_paused;
        slot.staged_pause_tail_len = self.staged_pause_tail_len;
        slot.has_active_plan = self.has_active_plan;
        slot.active_root = self.active_root;
        slot.active_plan_len = self.active_plan_len;
        slot.active_cursor = self.active_cursor;
        slot.active_mtr_len = self.active_mtr_len;
        slot.active_is_paused = self.active_is_paused;
        slot.active_pause_tail_len = self.active_pause_tail_len;
        slot.active_step_in_flight = self.active_step_in_flight;
        slot.active_invalidated_awaiting_settlement = self.active_invalidated_awaiting_settlement;
        slot.last_outcome = self.last_outcome;
        slot.canonical_digest = self.canonical_digest();
        slot.valid = true;
        Ok(())
    }

    /// Strict validation phase of joint atomic restore (guards against corrupt/wire snapshots).
    pub fn prepare_restore(&self, slot: &HtnSnapshot<'_>) -> Result<PreparedHtnRestore, HtnError> {
        if !slot.valid
            || slot.domain_hash != self.domain.hash()
            || slot.limits != self.limits
            || slot.agent != self.agent
            || slot.committed_facts.len() < self.req.facts
            || slot.shadow_facts.len() < self.req.facts
            || slot.undo_stack.len() < self.req.undo_entries
            || slot.frames.len() < self.req.frames
            || slot.frame_task_pool.len() < self.req.frame_task_pool
            || slot.task_stack.len() != self.req.task_stack
            || slot.working_plan.len() < self.req.plan_steps
            || slot.working_mtr.len() < self.req.mtr_len
            || slot.staged_plan.len() < self.req.plan_steps
            || slot.staged_mtr.len() < self.req.mtr_len
            || slot.staged_pause_tail.len() < self.req.task_stack
            || slot.active_plan.len() < self.req.plan_steps
            || slot.active_mtr.len() < self.req.mtr_len
            || slot.active_pause_tail.len() < self.req.task_stack
            || slot.undo_len > self.req.undo_entries
            || slot.frame_len > self.req.frames
            || slot.task_stack_len > self.req.task_stack
            || slot.working_plan_len > self.req.plan_steps
            || slot.working_mtr_len > self.req.mtr_len
            || slot.staged_plan_len > self.req.plan_steps
            || slot.staged_mtr_len > self.req.mtr_len
            || slot.staged_pause_tail_len > self.req.task_stack
            || slot.active_plan_len > self.req.plan_steps
            || slot.active_mtr_len > self.req.mtr_len
            || slot.active_pause_tail_len > self.req.task_stack
        {
            return Err(HtnError::InvalidDomain);
        }
        slot.validate_structure()?;
        // Validate fact types match bound schema.
        for (i, fdef) in self.domain.facts().iter().enumerate() {
            if slot.committed_facts[i].kind() != fdef.kind
                || slot.shadow_facts[i].kind() != fdef.kind
            {
                return Err(HtnError::InvalidFact);
            }
        }

        // Validate undo entries (key bounds and schema types).
        for u in &slot.undo_stack[..slot.undo_len] {
            let Some(fdef) = self.domain.facts().get(usize::from(u.key.0)) else {
                return Err(HtnError::InvalidFact);
            };
            if u.prev.kind() != fdef.kind {
                return Err(HtnError::InvalidFact);
            }
        }

        slot.validate_digest()?;

        Ok(PreparedHtnRestore {
            instance_id: self.instance_id,
            limits: self.limits,
            capture_gen: slot.capture_gen,
            domain_hash: slot.domain_hash,
            agent: slot.agent,
            canonical_digest: slot.canonical_digest,
        })
    }

    /// Infallible publish phase of joint atomic restore (ADR-0007).
    pub fn publish_restore(&mut self, slot: &HtnSnapshot<'_>, prepared: PreparedHtnRestore) {
        assert!(slot.valid, "invalid HtnSnapshot");
        assert_eq!(prepared.instance_id, self.instance_id, "foreign HTN token");
        assert_eq!(prepared.limits, self.limits);
        assert_eq!(prepared.limits, slot.limits);
        assert_eq!(prepared.domain_hash, slot.domain_hash);
        assert_eq!(prepared.agent, slot.agent);
        assert_eq!(
            prepared.capture_gen, slot.capture_gen,
            "HtnSnapshot mutated after prepare_restore"
        );
        assert_eq!(prepared.domain_hash, self.domain.hash());
        assert_eq!(prepared.agent, self.agent);
        assert_eq!(prepared.canonical_digest, slot.canonical_digest);

        self.committed_facts
            .copy_from_slice(&slot.committed_facts[..self.req.facts]);
        self.shadow_facts
            .copy_from_slice(&slot.shadow_facts[..self.req.facts]);
        self.undo_stack[..slot.undo_len].copy_from_slice(&slot.undo_stack[..slot.undo_len]);
        self.frames[..slot.frame_len].copy_from_slice(&slot.frames[..slot.frame_len]);
        let pool_used = slot.frame_len * self.req.task_stack;
        self.frame_task_pool[..pool_used].copy_from_slice(&slot.frame_task_pool[..pool_used]);
        self.task_stack[..slot.task_stack_len]
            .copy_from_slice(&slot.task_stack[..slot.task_stack_len]);
        self.working_plan[..slot.working_plan_len]
            .copy_from_slice(&slot.working_plan[..slot.working_plan_len]);
        self.working_mtr[..slot.working_mtr_len]
            .copy_from_slice(&slot.working_mtr[..slot.working_mtr_len]);
        self.staged_plan[..slot.staged_plan_len]
            .copy_from_slice(&slot.staged_plan[..slot.staged_plan_len]);
        self.staged_mtr[..slot.staged_mtr_len]
            .copy_from_slice(&slot.staged_mtr[..slot.staged_mtr_len]);
        self.staged_pause_tail[..slot.staged_pause_tail_len]
            .copy_from_slice(&slot.staged_pause_tail[..slot.staged_pause_tail_len]);
        self.active_plan[..slot.active_plan_len]
            .copy_from_slice(&slot.active_plan[..slot.active_plan_len]);
        self.active_mtr[..slot.active_mtr_len]
            .copy_from_slice(&slot.active_mtr[..slot.active_mtr_len]);
        self.active_pause_tail[..slot.active_pause_tail_len]
            .copy_from_slice(&slot.active_pause_tail[..slot.active_pause_tail_len]);

        self.search_active = slot.search_active;
        self.search_root = slot.search_root;
        self.search_strict_mtr = slot.search_strict_mtr;
        self.search_is_pause_resume = slot.search_is_pause_resume;
        self.search_deadline = slot.search_deadline;
        self.search_expansions_used = slot.search_expansions_used;
        self.undo_len = slot.undo_len;
        self.frame_len = slot.frame_len;
        self.task_stack_len = slot.task_stack_len;
        self.working_plan_len = slot.working_plan_len;
        self.working_mtr_len = slot.working_mtr_len;
        self.has_staged_plan = slot.has_staged_plan;
        self.staged_root = slot.staged_root;
        self.staged_completed_tick = slot.staged_completed_tick;
        self.staged_plan_len = slot.staged_plan_len;
        self.staged_mtr_len = slot.staged_mtr_len;
        self.staged_preserves_active_mtr = slot.staged_preserves_active_mtr;
        self.staged_is_paused = slot.staged_is_paused;
        self.staged_pause_tail_len = slot.staged_pause_tail_len;
        self.has_active_plan = slot.has_active_plan;
        self.active_root = slot.active_root;
        self.active_plan_len = slot.active_plan_len;
        self.active_cursor = slot.active_cursor;
        self.active_mtr_len = slot.active_mtr_len;
        self.active_is_paused = slot.active_is_paused;
        self.active_pause_tail_len = slot.active_pause_tail_len;
        self.active_step_in_flight = slot.active_step_in_flight;
        self.active_invalidated_awaiting_settlement = slot.active_invalidated_awaiting_settlement;
        self.last_outcome = slot.last_outcome;
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
    }

    /// Canonical BLAKE3 digest of ALL authoritative planner state (ADR-0008).
    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"htn.planner.v1");
        h.update(&self.domain.hash());
        h.update(&self.agent.0.to_le_bytes());
        h.update(&self.limits.max_depth.to_le_bytes());
        h.update(&self.limits.max_frames.to_le_bytes());
        h.update(&self.limits.max_facts.to_le_bytes());
        h.update(&self.limits.max_expansions.to_le_bytes());
        h.update(&self.limits.max_plan_steps.to_le_bytes());
        h.update(&self.limits.max_undo_entries.to_le_bytes());

        for &v in self.committed_facts.iter() {
            hash_fact_value(v, &mut h);
        }

        h.update(&[u8::from(self.has_active_plan)]);
        if self.has_active_plan {
            h.update(&self.active_root.0.to_le_bytes());
            h.update(&(self.active_plan_len as u64).to_le_bytes());
            h.update(&(self.active_cursor as u64).to_le_bytes());
            h.update(&[
                u8::from(self.active_is_paused),
                u8::from(self.active_step_in_flight),
                u8::from(self.active_invalidated_awaiting_settlement),
            ]);
            for s in &self.active_plan[..self.active_plan_len] {
                hash_plan_step(*s, &mut h);
            }
            h.update(&(self.active_mtr_len as u64).to_le_bytes());
            for &m in &self.active_mtr[..self.active_mtr_len] {
                h.update(&m.to_le_bytes());
            }
            if self.active_is_paused {
                h.update(&(self.active_pause_tail_len as u64).to_le_bytes());
                for st in &self.active_pause_tail[..self.active_pause_tail_len] {
                    h.update(&st.task.0.to_le_bytes());
                    h.update(&st.depth.to_le_bytes());
                }
            }
        }

        h.update(&[u8::from(self.has_staged_plan)]);
        if self.has_staged_plan {
            h.update(&self.staged_root.0.to_le_bytes());
            h.update(&self.staged_completed_tick.to_le_bytes());
            h.update(&(self.staged_plan_len as u64).to_le_bytes());
            h.update(&[
                u8::from(self.staged_preserves_active_mtr),
                u8::from(self.staged_is_paused),
            ]);
            for s in &self.staged_plan[..self.staged_plan_len] {
                hash_plan_step(*s, &mut h);
            }
            h.update(&(self.staged_mtr_len as u64).to_le_bytes());
            for &m in &self.staged_mtr[..self.staged_mtr_len] {
                h.update(&m.to_le_bytes());
            }
            if self.staged_is_paused {
                h.update(&(self.staged_pause_tail_len as u64).to_le_bytes());
                for st in &self.staged_pause_tail[..self.staged_pause_tail_len] {
                    h.update(&st.task.0.to_le_bytes());
                    h.update(&st.depth.to_le_bytes());
                }
            }
        }

        h.update(&[u8::from(self.search_active)]);
        h.update(&self.search_expansions_used.to_le_bytes());
        if self.search_active {
            h.update(&self.search_root.0.to_le_bytes());
            h.update(&[
                u8::from(self.search_strict_mtr),
                u8::from(self.search_is_pause_resume),
            ]);
            h.update(&self.search_deadline.0.to_le_bytes());
            for &v in self.shadow_facts.iter() {
                hash_fact_value(v, &mut h);
            }
            h.update(&(self.undo_len as u64).to_le_bytes());
            for u in &self.undo_stack[..self.undo_len] {
                h.update(&u.key.0.to_le_bytes());
                hash_fact_value(u.prev, &mut h);
            }
            h.update(&(self.frame_len as u64).to_le_bytes());
            for (fi, f) in self.frames[..self.frame_len].iter().enumerate() {
                h.update(&f.compound_task.0.to_le_bytes());
                h.update(&f.next_method_offset.to_le_bytes());
                h.update(&f.depth.to_le_bytes());
                h.update(&f.undo_mark.to_le_bytes());
                h.update(&f.plan_mark.to_le_bytes());
                h.update(&f.mtr_mark.to_le_bytes());
                h.update(&f.saved_tail_len.to_le_bytes());
                let base = fi * self.req.task_stack;
                for st in &self.frame_task_pool[base..base + (f.saved_tail_len as usize)] {
                    h.update(&st.task.0.to_le_bytes());
                    h.update(&st.depth.to_le_bytes());
                }
            }
            h.update(&(self.task_stack_len as u64).to_le_bytes());
            for st in &self.task_stack[..self.task_stack_len] {
                h.update(&st.task.0.to_le_bytes());
                h.update(&st.depth.to_le_bytes());
            }
            h.update(&(self.working_plan_len as u64).to_le_bytes());
            for s in &self.working_plan[..self.working_plan_len] {
                hash_plan_step(*s, &mut h);
            }
            h.update(&(self.working_mtr_len as u64).to_le_bytes());
            for &m in &self.working_mtr[..self.working_mtr_len] {
                h.update(&m.to_le_bytes());
            }
        }

        match self.last_outcome {
            None => h.update(&[0]),
            Some(o) => h.update(&[1, o as u8]),
        }
        h.finalize()
    }

    // ---- Internal search helpers ----

    #[inline]
    fn clear_active_plan(&mut self) {
        self.has_active_plan = false;
        self.active_root = TaskId(0);
        self.active_plan_len = 0;
        self.active_cursor = 0;
        self.active_mtr_len = 0;
        self.active_is_paused = false;
        self.active_pause_tail_len = 0;
        self.active_step_in_flight = false;
        self.active_invalidated_awaiting_settlement = false;
        // A mid-search completion removes the incumbent used for strict MTR comparison.
        self.search_strict_mtr = false;
    }

    fn clear_staged_plan(&mut self) {
        self.has_staged_plan = false;
        self.staged_root = TaskId(0);
        self.staged_completed_tick = u64::MAX;
        self.staged_plan_len = 0;
        self.staged_mtr_len = 0;
        self.staged_preserves_active_mtr = false;
        self.staged_is_paused = false;
        self.staged_pause_tail_len = 0;
    }

    fn clear_search_scratch(&mut self) {
        self.rewind_undo(0);
        self.search_active = false;
        self.search_strict_mtr = false;
        self.search_is_pause_resume = false;
        self.frame_len = 0;
        self.task_stack_len = 0;
        self.working_plan_len = 0;
        self.working_mtr_len = 0;
    }

    fn abort_search(&mut self, outcome: PlanOutcome) {
        self.clear_search_scratch();
        self.last_outcome = Some(outcome);
    }

    fn rewind_undo(&mut self, target_len: usize) {
        while self.undo_len > target_len {
            self.undo_len -= 1;
            let entry = self.undo_stack[self.undo_len];
            self.shadow_facts[usize::from(entry.key.0)] = entry.prev;
        }
    }

    fn stage_working_plan(&mut self, now: Tick, is_paused: bool) {
        let plen = self.working_plan_len;
        let mlen = self.working_mtr_len;
        self.staged_plan[..plen].copy_from_slice(&self.working_plan[..plen]);
        self.staged_mtr[..mlen].copy_from_slice(&self.working_mtr[..mlen]);
        self.staged_root = self.search_root;
        self.staged_plan_len = plen;
        self.staged_mtr_len = mlen;
        self.staged_preserves_active_mtr = self.search_is_pause_resume;
        self.staged_is_paused = is_paused;
        if is_paused {
            let tlen = self.task_stack_len;
            self.staged_pause_tail[..tlen].copy_from_slice(&self.task_stack[..tlen]);
            self.staged_pause_tail_len = tlen;
        } else {
            self.staged_pause_tail_len = 0;
        }
        self.has_staged_plan = true;
        self.staged_completed_tick = now.0;
        // Rewind & zero scratch immediately so idle snapshots carry zero dead search state!
        self.clear_search_scratch();
        self.commit_epoch = self.commit_epoch.wrapping_add(1);
    }

    fn try_advance_top_frame(&mut self, method_start: u32, method_len: u16) -> AdvanceResult {
        let frame_idx = self.frame_len - 1;
        let frame = self.frames[frame_idx];
        let mut offset = frame.next_method_offset;
        let ms = method_start as usize;
        let ml = method_len;

        while offset < ml {
            let method = self.domain.methods()[ms + usize::from(offset)];
            offset += 1;

            if !self.domain.eval_conditions(
                method.precond_start,
                method.precond_len,
                &self.shadow_facts,
            ) {
                continue;
            }

            let mtr_pos = self.working_mtr_len;
            if mtr_pos >= self.req.mtr_len {
                return AdvanceResult::CapacityExceeded;
            }
            self.working_mtr[mtr_pos] = method.method_index;
            self.working_mtr_len = mtr_pos + 1;
            if self.search_strict_mtr
                && mtr_prefix_cannot_beat(
                    &self.working_mtr[..self.working_mtr_len],
                    &self.active_mtr[..self.active_mtr_len],
                )
            {
                self.working_mtr_len = mtr_pos;
                continue;
            }

            let sub_start = method.subtask_start as usize;
            let sub_len = usize::from(method.subtask_len);
            if self.task_stack_len + sub_len > self.req.task_stack {
                self.working_mtr_len = mtr_pos;
                return AdvanceResult::CapacityExceeded;
            }
            let child_depth = frame.depth + 1;
            for k in (0..sub_len).rev() {
                self.task_stack[self.task_stack_len] = StackTask {
                    task: self.domain.subtasks()[sub_start + k],
                    depth: child_depth,
                };
                self.task_stack_len += 1;
            }
            self.frames[frame_idx].next_method_offset = offset;
            return AdvanceResult::Pushed;
        }
        AdvanceResult::NoMatch
    }

    fn backtrack_one(&mut self) -> BacktrackResult {
        while self.frame_len > 0 {
            let frame_idx = self.frame_len - 1;
            let frame = self.frames[frame_idx];

            self.rewind_undo(frame.undo_mark as usize);
            self.working_plan_len = frame.plan_mark as usize;
            self.working_mtr_len = frame.mtr_mark as usize;
            let tail_len = frame.saved_tail_len as usize;
            let pool_base = frame_idx * self.req.task_stack;
            self.task_stack[..tail_len]
                .copy_from_slice(&self.frame_task_pool[pool_base..pool_base + tail_len]);
            self.task_stack_len = tail_len;

            if let Some(TaskDef::Compound {
                method_start,
                method_len,
            }) = self.domain.task(frame.compound_task)
            {
                match self.try_advance_top_frame(method_start, method_len) {
                    AdvanceResult::Pushed => return BacktrackResult::Resumed,
                    AdvanceResult::CapacityExceeded => return BacktrackResult::CapacityExceeded,
                    AdvanceResult::NoMatch => {}
                }
            }
            self.frame_len -= 1;
        }
        BacktrackResult::Exhausted
    }

    fn apply_committed_step_effects(&mut self, task: TaskId) {
        if let Some(TaskDef::Primitive {
            effect_start,
            effect_len,
            ..
        }) = self.domain.task(task)
        {
            let es = effect_start as usize;
            let el = usize::from(effect_len);
            for eff in &self.domain.effects()[es..es + el] {
                if eff.effect_type == EffectType::PlanAndExecute {
                    let k = usize::from(eff.key.0);
                    if let Some(next) = eff.apply(self.committed_facts[k]) {
                        self.committed_facts[k] = next;
                    }
                }
            }
        }
    }
}

enum AdvanceResult {
    Pushed,
    NoMatch,
    CapacityExceeded,
}

enum BacktrackResult {
    Resumed,
    Exhausted,
    CapacityExceeded,
}

fn hash_plan_step(step: PlanStep, h: &mut CanonicalHasher) {
    h.update(&step.task.0.to_le_bytes());
    h.update(&step.action.0.to_le_bytes());
    match step.target {
        TargetKey::None => h.update(&[0]),
        TargetKey::Entity(id) => {
            h.update(&[1]);
            h.update(&id.to_le_bytes());
        }
        TargetKey::Cell(c) => {
            h.update(&[2]);
            h.update(&c.chunk_x.to_le_bytes());
            h.update(&c.chunk_y.to_le_bytes());
            h.update(&c.floor.to_le_bytes());
            h.update(&c.local_x.to_le_bytes());
            h.update(&c.local_y.to_le_bytes());
        }
        TargetKey::Slot(s) => {
            h.update(&[3]);
            h.update(&s.0.to_le_bytes());
        }
    }
}
