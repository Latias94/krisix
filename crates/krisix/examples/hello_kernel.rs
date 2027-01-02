//! Minimal deterministic decision tick, scoring diagnostics, and snapshot rollback
//! using `krisix` directly (depth-0 kernel without `krisix-cook`).
//!
//! Run with:
//! ```sh
//! cargo run -p krisix --features alloc --example hello_kernel
//! ```

use krisix::brain::{
    ActionDef, BrainSpec, CompiledBrain, ConsiderationDef, IndexRange, QuotaPoolDef, ScopeDef,
};
use krisix::prelude::*;

struct ArenaWorld {
    threat_at_slot1: f32,
    threat_at_slot2: f32,
}

impl WorldView for ArenaWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let raw = match (target, input.0) {
            (TargetKey::Slot(SlotId(1)), 0) => self.threat_at_slot1,
            (TargetKey::Slot(SlotId(2)), 0) => self.threat_at_slot2,
            _ => 0.10,
        };
        NormalizedScore::try_new(raw)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static SLOTS: [Candidate; 2] = [
            Candidate {
                target: TargetKey::Slot(SlotId(1)),
            },
            Candidate {
                target: TargetKey::Slot(SlotId(2)),
            },
        ];
        CandidateBatch(&SLOTS)
    }
}

fn format_hex_prefix(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(16);
    for byte in &digest[..8] {
        use core::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn main() -> Result<(), Box<dyn core::error::Error>> {
    // Every thread evaluating scoring, snapshots, or wire digests must enter the FP guard.
    let _fp = DeterministicFpGuard::enter();

    // Action 0 claims a cover slot with capacity one per target slot.
    let considerations = [ConsiderationDef {
        source: InputSource::TargetPaired(InputKey(0)),
        domain_min: NormalizedScore::ZERO,
        domain_max: NormalizedScore::ONE,
        curve: ResponseCurve::polynomial(2),
    }];
    let actions = [ActionDef {
        id: ActionId(0),
        channel: ChannelId(0),
        priority: 10,
        resources: ResourceMask(0b01),
        targeted: true,
        aggregation: Aggregation::Product,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::try_new(1.15)?,
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::new(0, 1),
        min_commit_ticks: TickDelta(2),
        cooldown_group: None,
        cooldown_ticks: TickDelta(1),
        max_duration_ticks: None,
        quota_bindings: krisix::quota::QuotaBindings::from_single(Some(PoolId(0))),
        quota_lease_ticks: TickDelta(4),
        delivery: ActionDeliveryPolicy::Continuous,
    }];
    let scopes = [ScopeDef {
        id: ScopeId(0),
        parent: None,
        depth: 0,
        actions: IndexRange::new(0, 1),
        transitions: IndexRange::new(0, 0),
        unhandled_completion: UnhandledCompletionPolicy::Stay,
        failure_target: None,
    }];
    let scope_actions = [ActionId(0)];
    let quota_pools = [QuotaPoolDef {
        id: PoolId(0),
        capacity: 1,
        keying: QuotaKeying::ByTargetSlot,
    }];

    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 1,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: &scopes,
        scope_actions: &scope_actions,
        actions: &actions,
        considerations: &considerations,
        lut_table: &[],
        transitions: &[],
        slot_writes: &[],
        transient_slots: &[],
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &[],
        quota_pools: &quota_pools,
    })?;

    let mut kernel = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 16, 4))?;
    kernel.spawn_agent(AgentId(1), PhaseSlot(0))?;
    kernel.spawn_agent(AgentId(2), PhaseSlot(0))?;

    let mut batch = kernel.alloc_batch_output(false);
    let mut trace = NoopTrace;
    let world = ArenaWorld {
        threat_at_slot1: 0.90,
        threat_at_slot2: 0.45,
    };

    // Inspect pre-arbitration scoring without advancing the kernel.
    let explanation = kernel.explain_agent_scoring(AgentId(1), &world, Tick(0))?;
    let selected = explanation
        .candidates
        .iter()
        .find(|c| c.disposition == DecisionDisposition::Selected)
        .expect("one eligible target wins");
    assert_eq!(selected.target, TargetKey::Slot(SlotId(1)));

    // Capture a preallocated hot snapshot before advancing.
    let mut anchor = kernel.alloc_snapshot();
    kernel.capture(&mut anchor)?;
    assert_eq!(anchor.canonical_digest(), None);
    let anchor_digest = kernel.canonical_digest();

    let report = kernel.tick_all(
        &world,
        Tick(0),
        16,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )?;

    let a1 = kernel.active_execution(AgentId(1), ChannelId(0));
    let a2 = kernel.active_execution(AgentId(2), ChannelId(0));
    let after_digest = kernel.canonical_digest();

    println!(
        "tick 0: events={} | agent#1={:?} | agent#2={:?} | digest={}",
        report.event_count,
        a1.map(|e| (e.action, e.target)),
        a2.map(|e| (e.action, e.target)),
        format_hex_prefix(&after_digest),
    );
    // Capacity-1 quota grants AgentId(1) first; AgentId(2) is cleanly denied.
    assert_eq!(a1.map(|e| e.target), Some(TargetKey::Slot(SlotId(1))));
    assert!(a2.is_none());

    // Rewind via prepare_restore -> publish_restore and replay identically.
    let prepared = kernel.prepare_restore(&anchor)?;
    kernel.publish_restore(prepared);
    assert_eq!(kernel.canonical_digest(), anchor_digest);

    kernel.tick_all(
        &world,
        Tick(0),
        16,
        SimdMode::Scalar4,
        ScoringMode::Exhaustive,
        &mut batch,
        &mut trace,
        None,
    )?;
    assert_eq!(kernel.canonical_digest(), after_digest);
    println!(
        "rewind + Scalar4 Exhaustive replay matched 0-bit exact: {}",
        format_hex_prefix(&kernel.canonical_digest()),
    );
    Ok(())
}
