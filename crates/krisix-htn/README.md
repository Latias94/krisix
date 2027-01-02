# `krisix-htn`

**Bounded `#![no_std]`, `#![forbid(unsafe_code)]` deterministic total-order Hierarchical Task Network (HTN) planner for [`krisix`](https://crates.io/crates/krisix).**

`krisix-htn` is a depth-1 runtime extension that decomposes compound tasks into ordered core actions using flat caller-bounded tables and a reversible undo stack—zero recursion, zero hot-loop heap allocations, strict F+1 plan publication, and full rejection isolation when Core arbitration preempts an in-flight step.

[API Reference](https://docs.rs/krisix-htn) · [Workspace README](https://github.com/Latias94/krisix) · [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md)

## Quickstart

```toml
[dependencies]
krisix = { version = "0.2", features = ["alloc"] }
krisix-htn = { version = "0.2", features = ["alloc"] }
verim = "0.4"
```

```rust
use krisix::identity::{ActionId, ActivationId, AgentId, ChannelId, ExecutionId, TargetKey};
use krisix::intent::FeedbackKey;
use krisix::tick::{Tick, TickDelta};
use krisix_htn::domain::FactDef;
use krisix_htn::prelude::*;

fn main() -> Result<(), HtnError> {
    let facts = [FactDef { kind: FactKind::Bool, default: FactValue::Bool(false) }];
    let effects = [FactEffect {
        key: FactKey(0),
        op: FactEffectOp::Set(FactValue::Bool(true)),
        effect_type: EffectType::PlanAndExecute,
    }];
    let tasks = [TaskDef::Primitive {
        action: ActionId(0),
        default_target: TargetKey::None,
        target_fact: None,
        precond_start: 0,
        precond_len: 0,
        exec_cond_start: 0,
        exec_cond_len: 0,
        effect_start: 0,
        effect_len: 1,
    }];
    let domain = CompiledDomain::bind(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &[],
        subtasks: &[],
        conditions: &[],
        effects: &effects,
    })?;
    let limits = PlannerLimits {
        max_depth: 4,
        max_frames: 8,
        max_facts: 4,
        max_expansions: 16,
        max_plan_steps: 4,
        max_undo_entries: 16,
    };
    let mut planner = HtnPlanner::new_owned(&domain, limits, AgentId(1))?;

    // Slice planning on frame 0 and publish at frame 1 (F+1 visibility).
    planner.begin_plan(TaskId(0), Tick(0), TickDelta(4), ReplanMode::Replace)?;
    assert_eq!(planner.step_plan(Tick(0), 8).0, PlanOutcome::Ready);
    planner.commit(Tick(1), StepCommitOutcome::None)?;
    assert_eq!(planner.active_plan_remaining().len(), 1);

    // Rejected steps never leak PlanAndExecute effects.
    planner.commit(Tick(2), StepCommitOutcome::Rejected)?;
    assert_eq!(planner.fact(FactKey(0)), Some(FactValue::Bool(false)));

    // Accepted steps settle only on their exact FeedbackKey.
    let key = FeedbackKey {
        agent: AgentId(1),
        activation: ActivationId(1),
        channel: ChannelId(0),
        execution: ExecutionId(1),
    };
    planner.commit(Tick(3), StepCommitOutcome::AcceptedInFlight(key))?;
    planner.commit(Tick(4), StepCommitOutcome::StepCompleted(key))?;
    assert_eq!(planner.fact(FactKey(0)), Some(FactValue::Bool(true)));
    Ok(())
}
```

Run the compound task and rollback example from a checkout.

```sh
cargo run -p krisix-htn --features alloc --example htn_tactical_plan
```

## Host integration

Call `set_facts` to project observations as a batch. The planner checks every key and kind before applying any update. For repeated keys, the last value wins. The report counts distinct slots whose final values changed. Both `set_fact` and `set_facts` preserve prepared tokens on unchanged input.

- `executing_conditions_failed` includes the current primitive and all enclosing method monitors. When an in-flight step is invalidated, `is_active_step_invalidated()` stays true until settlement.
- `active_target_changed` flags a change to the step's dynamic target slot. The proposed action retains the target resolved during decomposition.
- `search_inputs_changed` signals a change during sliced planning. Search continues on its private facts. Starting a new plan or resuming a pause refreshes those facts and clears `facts_dirty_since_plan()`.

Use `ReplanMode::Replace` to switch roots. With an incumbent, `StrictlyBetter` requires the same root and a lower method traversal record (MTR). Inspect candidates through `staged_plan()` and `staged_mtr()`. A result completed on frame F becomes eligible at F+1. When `has_pending_preemption(tick)` is true, an in-flight execution is holding up publication.

### Prepare both runtimes before publishing

Retain the exact `PlanStep` submitted to Core for a new execution. Its task, action and target must match the planner's current step. Only a matching accepted action and target can start the step. Completion applies committed effects. Failure, invalidation and preemption cancel the execution.

Pass `None` to check an existing execution or an idle planner. The planner checks the live execution's feedback key, action and full target before settling any exit. This catches rollback branches that reuse an execution ID for another vantage cell. An idle planner requires a valid `PreparedCommit` even when its agent has no verdict.

```rust
use krisix::prelude::{Kernel, PreparedCommit, Tick};
use krisix_htn::prelude::*;

fn prepare_planner(
    planner: &HtnPlanner<'_, '_>,
    kernel: &Kernel<'_, '_>,
    core_commit: &PreparedCommit,
    proposed: Option<PlanStep>,
    tick: Tick,
) -> Result<PreparedHtnCommit, HtnError> {
    let outcome = planner.resolve_step_commit_outcome(kernel, core_commit, proposed)?;
    planner.prepare_commit(tick, outcome)
}
```

Publish only after all participants prepare successfully. `PreparedHtnCommit::will_publish()` reports whether the staged candidate will become active. A mutation between preparation and publication invalidates the token, including for restores.

For a joint rollback, pass the token from `kernel.prepare_restore(&core_snapshot)` to `planner.prepare_restore_with_kernel(&htn_snapshot, &core_token)`. This verifies the binding against the incoming snapshot before either runtime publishes. Use `verify_active_step_binding(&kernel)` to check the live pair.

### Domain and storage

`CompareFacts` accepts equal kinds. Equality and inequality work for every kind. Ordering works for integers and scores. `ScoreGt` and `ScoreLt` use strict bounds. `CopyFact` reads the current value in effect order. `AddScore` accepts finite signed deltas and clamps results to the unit interval. Scope a `verim::fp_guard::DeterministicFpGuard` on each participating thread.

Set `MethodDef::exec_cond_start` and `exec_cond_len` to the condition range that all descendant steps must maintain, including steps after a pause. Use zero for both fields to disable monitoring. For caller-owned storage, supply `working_monitors`, `staged_monitors` and `active_monitors` in every `PlannerBuffers`. Each requires `PlannerRequirements::monitor_slots` entries of type `u32`. The count is zero without monitors and `(max_plan_steps + 1) * max_depth` otherwise.

### Diagnostics and Wire v1

`step_plan_traced` sends events to a host-owned `HtnTraceSink`. Use a fixed-capacity sink to keep the hot path allocation-free. Method IDs index the domain table. Failed condition indices are relative to the method's preconditions. The reported value is the left operand. `step_plan` uses `NoopHtnTrace`. Tracing leaves canonical digests and wire bytes unchanged.

Use section schema version 1 for `HTN_DOMAIN`, `HTN_PLANNER` and `HTN_PLANNER_SET`. Checkpoints retain inherited monitors, dirty state, in-flight identity and sliced search progress. Sort set entries by ascending `AgentId`. A snapshot's `canonical_digest()` returns `None` before capture, after failed decoding or after `mark_recycled()`.

## Cargo Features

| Feature | Default | Effect |
| --- | --- | --- |
| `alloc` | off | Enables `new_owned` / `new_shared` constructors, `alloc_snapshot()` for both owned and borrowed planners, and owned Wire v1 decode helpers. |
| `std` | off | Implies `alloc` and forwards `verim/std` (runtime remains `#![no_std]`). |

## License

Dual-licensed under either [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
