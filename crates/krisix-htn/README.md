# `krisix-htn`

**Bounded `#![no_std]`, `#![forbid(unsafe_code)]` deterministic total-order Hierarchical Task Network (HTN) planner for [`krisix`](https://crates.io/crates/krisix).**

`krisix-htn` is a depth-1 runtime extension that decomposes compound tasks into ordered core actions using flat caller-bounded tables and a reversible undo stack—zero recursion, zero hot-loop heap allocations, strict F+1 plan publication, and full rejection isolation when Core arbitration preempts an in-flight step.

[API Reference](https://docs.rs/krisix-htn) · [Workspace README](https://github.com/Latias94/krisix) · [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md)

## Quickstart

```toml
[dependencies]
krisix = { version = "0.1", features = ["alloc"] }
krisix-htn = { version = "0.1", features = ["alloc"] }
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
    planner.begin_plan(TaskId(0), Tick(0), TickDelta(4), false)?;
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

Run the compound task + rollback example from a checkout:

```sh
cargo run -p krisix-htn --features alloc --example htn_tactical_plan
```

## Core Contracts

- **Flat undo-stack backtracking**: zero recursion and zero hot-loop allocations under explicit `PlannerLimits` (depth, frames, facts, expansions, plan steps, undo entries).
- **Sliced F+1 publication**: `step_plan` executes under fixed expansion budgets across frames and publishes staged plans atomically on the next frame barrier (`prepare_commit` / `publish_commit`).
- **Atomic Core handshake**: inspect `Kernel::prepared_verdict` / `Kernel::prepared_exit` and feed `StepCommitOutcome` into `HtnPlanner::prepare_commit` before publishing both runtimes together.
- **Wire v1**: portable `HTN_DOMAIN`, single-planner `HTN_PLANNER`, and multi-agent `HTN_PLANNER_SET` containers sorted in ascending `AgentId` order.

## Cargo Features

| Feature | Default | Effect |
| --- | --- | --- |
| `alloc` | off | Enables `new_owned` / `new_shared` constructors, owned snapshots, and owned Wire v1 decode helpers. |
| `std` | off | Implies `alloc` and forwards `verim/std` (runtime remains `#![no_std]`). |

## License

Dual-licensed under either [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
