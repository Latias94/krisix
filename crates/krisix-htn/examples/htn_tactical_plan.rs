//! Bounded total-order HTN planning with F+1 visibility, Core verdict handshake,
//! rejection isolation, and snapshot rollback.
//!
//! Run with:
//! ```sh
//! cargo run -p krisix-htn --features alloc --example htn_tactical_plan
//! ```

use krisix::identity::{ActionId, ActivationId, AgentId, ChannelId, ExecutionId, TargetKey};
use krisix::intent::FeedbackKey;
use krisix::tick::{Tick, TickDelta};
use krisix_htn::domain::FactDef;
use krisix_htn::prelude::*;
use verim::fp_guard::DeterministicFpGuard;

fn format_hex_prefix(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(16);
    for byte in &digest[..8] {
        use core::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn main() -> Result<(), Box<dyn core::error::Error>> {
    let _fp = DeterministicFpGuard::enter();

    // Fact 0: breach_charge_planted (bool).
    // Task 0 (primitive): plant charge -> sets fact 0 = true when executed.
    // Task 1 (primitive): assault_room -> requires fact 0 == true.
    // Task 2 (compound): breach_and_clear -> [Task 0, Task 1].
    // Fact 1 monitors team readiness throughout the method.
    let facts = [
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
        FactDef {
            kind: FactKind::Bool,
            default: FactValue::Bool(false),
        },
    ];
    let conditions = [
        FactCondition::Eq {
            key: FactKey(0),
            value: FactValue::Bool(true),
        },
        FactCondition::Eq {
            key: FactKey(1),
            value: FactValue::Bool(true),
        },
    ];
    let effects = [FactEffect {
        key: FactKey(0),
        op: FactEffectOp::Set(FactValue::Bool(true)),
        effect_type: EffectType::PlanAndExecute,
    }];
    let subtasks = [TaskId(0), TaskId(1)];
    let methods = [MethodDef {
        method_index: 0,
        precond_start: 0,
        precond_len: 0,
        exec_cond_start: 1,
        exec_cond_len: 1,
        subtask_start: 0,
        subtask_len: 2,
    }];
    let tasks = [
        TaskDef::Primitive {
            action: ActionId(10),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 0,
            exec_cond_start: 0,
            exec_cond_len: 0,
            effect_start: 0,
            effect_len: 1,
        },
        TaskDef::Primitive {
            action: ActionId(11),
            default_target: TargetKey::None,
            target_fact: None,
            precond_start: 0,
            precond_len: 1,
            exec_cond_start: 0,
            exec_cond_len: 1,
            effect_start: 0,
            effect_len: 0,
        },
        TaskDef::Compound {
            method_start: 0,
            method_len: 1,
        },
    ];

    let domain = CompiledDomain::bind(DomainSpec {
        facts: &facts,
        tasks: &tasks,
        methods: &methods,
        subtasks: &subtasks,
        conditions: &conditions,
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
    let mut planner = HtnPlanner::new_owned(&domain, limits, AgentId(7))?;

    let report = planner.set_facts(&[FactUpdate {
        key: FactKey(1),
        value: FactValue::Bool(true),
    }])?;
    assert_eq!(report.changed, 1);
    assert!(planner.facts_dirty_since_plan());

    // Slice decomposition during tick 0 under a fixed expansion budget.
    planner.begin_plan(TaskId(2), Tick(0), TickDelta(4), ReplanMode::Replace)?;
    assert!(!planner.facts_dirty_since_plan());
    let (outcome, mandatory) = planner.step_plan(Tick(0), 16);
    println!("tick 0 slice: outcome={outcome:?} mandatory_wakeup={mandatory:?}");
    assert_eq!(outcome, PlanOutcome::Ready);
    // Strict F+1 visibility: staged plan is not active until tick 1 commit.
    assert!(planner.active_plan_remaining().is_empty());

    assert_eq!(planner.staged_mtr(), Some([0].as_slice()));
    let publish = planner.prepare_commit(Tick(1), StepCommitOutcome::None)?;
    assert!(publish.will_publish());
    planner.publish_commit(publish);
    println!(
        "tick 1 publish: active_steps={} first_action={:?}",
        planner.active_plan_remaining().len(),
        planner.active_plan_remaining().first().map(|s| s.action),
    );
    assert_eq!(planner.active_plan_remaining().len(), 2);

    // If Core rejects step 0 (e.g. survival interrupt), PlanAndExecute effects never leak.
    planner.commit(Tick(2), StepCommitOutcome::Rejected)?;
    assert_eq!(planner.fact(FactKey(0)), Some(FactValue::Bool(false)));
    assert_eq!(planner.active_plan_remaining().len(), 2);

    // Core accepts step 0 with a concrete FeedbackKey; capture snapshot before settlement.
    let key0 = FeedbackKey {
        agent: AgentId(7),
        activation: ActivationId(1),
        channel: ChannelId(0),
        execution: ExecutionId(1),
    };
    planner.commit(Tick(3), StepCommitOutcome::AcceptedInFlight(key0))?;
    let mut snap = planner.alloc_snapshot();
    planner.capture(&mut snap)?;

    // Complete step 0 -> fact 0 flips to true and cursor advances to Task 1 (action 11).
    planner.commit(Tick(4), StepCommitOutcome::StepCompleted(key0))?;
    assert_eq!(planner.fact(FactKey(0)), Some(FactValue::Bool(true)));
    assert_eq!(
        planner.active_plan_remaining().first().map(|s| s.action),
        Some(ActionId(11))
    );
    let post_step0 = planner.canonical_digest();
    println!(
        "tick 4 step 0 settled: fact0={:?} next_action={:?} digest={}",
        planner.fact(FactKey(0)),
        planner.active_plan_remaining().first().map(|s| s.action),
        format_hex_prefix(&post_step0),
    );

    // Rewind to tick 3 and replay step 0 completion -> bit-exact digest.
    let restore = planner.prepare_restore(&snap)?;
    assert_eq!(restore.canonical_digest(), snap.canonical_digest());
    planner.publish_restore(restore);
    snap.mark_recycled();
    assert_eq!(planner.fact(FactKey(0)), Some(FactValue::Bool(false)));
    planner.commit(Tick(4), StepCommitOutcome::StepCompleted(key0))?;
    assert_eq!(planner.canonical_digest(), post_step0);
    println!(
        "rewind + replay matched 0-bit exact: {}",
        format_hex_prefix(&planner.canonical_digest()),
    );
    let change = planner.set_facts(&[FactUpdate {
        key: FactKey(1),
        value: FactValue::Bool(false),
    }])?;
    assert!(change.executing_conditions_failed);
    planner.commit(Tick(5), StepCommitOutcome::None)?;
    assert_eq!(planner.last_outcome(), Some(PlanOutcome::Invalidated));
    Ok(())
}
