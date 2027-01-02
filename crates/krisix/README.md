# `krisix`

**Deterministic, `#![no_std]`, `#![forbid(unsafe_code)]` game AI decision microkernel and Wire v1 contracts.**

`krisix` is the depth-0 core of the [Krisix](https://github.com/Latias94/krisix) workspace. It decouples **decision arbitration** from the host game loop: the host owns world state, ECS storage, thread pools, rollback rings, and side-effect execution, while `krisix` deterministically scores target-paired IAUS actions across mandatory `verim 0.4` SIMD (`Scalar4`, `Sse2`, `Avx2`, `Neon`, `Wasm128`), resolves per-agent channels and indivisible `ResourceMask` conflicts, arbitrates global `QuotaPool` leases, and publishes committed intents through one atomic commit barrier.

[API Reference](https://docs.rs/krisix) · [Workspace README](https://github.com/Latias94/krisix) · [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md) · [Live WASM Sandbox](https://latias94.github.io/krisix/)

## Quickstart

Add `krisix` (with `alloc` for owned buffers, or disable default features for fully borrowed `#![no_std]`):

```toml
[dependencies]
krisix = { version = "0.3", features = ["alloc"] }
verim = "0.4"
```

```rust
use krisix::brain::{
    ActionDef, BrainSpec, CompiledBrain, ConsiderationDef, IndexRange, ScopeDef,
};
use krisix::prelude::*;

struct ArenaWorld;

impl WorldView for ArenaWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        target: TargetKey,
        _input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let raw = match target {
            TargetKey::Slot(SlotId(1)) => 0.85,
            _ => 0.30,
        };
        NormalizedScore::try_new(raw)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static SLOTS: [Candidate; 2] = [
            Candidate { target: TargetKey::Slot(SlotId(1)) },
            Candidate { target: TargetKey::Slot(SlotId(2)) },
        ];
        CandidateBatch(&SLOTS)
    }
}

fn main() -> Result<(), KrisixError> {
    let _fp = DeterministicFpGuard::enter();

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
        resources: ResourceMask::NONE,
        targeted: true,
        aggregation: Aggregation::Product,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::new(0, 1),
        min_commit_ticks: TickDelta(0),
        cooldown_group: None,
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_bindings: krisix::quota::QuotaBindings::NONE,
        quota_lease_ticks: TickDelta(0),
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
    let brain = CompiledBrain::bind(BrainSpec {
        num_channels: 1,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: &scopes,
        scope_actions: &[ActionId(0)],
        actions: &actions,
        considerations: &considerations,
        lut_table: &[],
        transitions: &[],
        slot_writes: &[],
        transient_slots: &[],
        group_slots: &[],
        num_cooldown_groups: 0,
        persistent_slots: &[],
        quota_pools: &[],
    })?;

    let mut kernel = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 16, 4))?;
    kernel.spawn_agent(AgentId(1), PhaseSlot(0))?;

    let mut snap = kernel.alloc_snapshot();
    kernel.capture_with_digest(&mut snap)?;
    let mut batch = kernel.alloc_batch_output(false);
    let mut trace = NoopTrace;
    let report = kernel.tick_all(
        &ArenaWorld,
        Tick(0),
        16,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )?;
    assert_eq!(report.event_count, 1);
    assert_eq!(
        kernel.active_execution(AgentId(1), ChannelId(0)).unwrap().target,
        TargetKey::Slot(SlotId(1)),
    );

    // Atomic prepare-then-publish rollback restores exact canonical BLAKE3 digest.
    let prepared = kernel.prepare_restore(&snap)?;
    kernel.publish_restore(prepared);
    assert_eq!(kernel.canonical_digest(), snap.canonical_digest().unwrap());
    Ok(())
}
```

Run the standalone example directly from a checkout:

```sh
cargo run -p krisix --features alloc --example hello_kernel
```

## Core Contracts

- **5/5 cross-ISA bit-exact SIMD**: mandatory `verim 0.4` arithmetic (`DeterministicFpGuard` scoped per thread) plus reusable stateless SIMD IAUS primitives in `krisix::iaus`.
- **Single-commit 7-stage pipeline**: `plan_tick -> run_batch -> prepare_commit / publish_commit` guarantees worker-count and merge-order invariance across `1..=16` workers, mandatory-before-optional admission, atomic `despawn_agents`, and `TraceOff == TraceOn`.
- **Host-owned snapshots & Wire v1**: zero-alloc hot snapshots (`KrisixSnapshot`), portable `KRISIXBN` brains, `KRISIXCP` checkpoints, and `KRISIXDL` sparse deltas with canonical BLAKE3 digests independent of physical memory layout.
- **Companion extensions**: pair with [`krisix-spatial`](https://crates.io/crates/krisix-spatial), [`krisix-htn`](https://crates.io/crates/krisix-htn), [`krisix-crowd`](https://crates.io/crates/krisix-crowd), and [`krisix-cook`](https://crates.io/crates/krisix-cook).

## Reservations, group state and cooldowns

Use `QuotaBindings::from_pair` for an action that needs two simultaneous
leases. Budget two entries in `max_leases` for each such execution. A
`Positioned(cell, entity)` target can reserve the entity with `ByTarget` and
the cell with `ByVantageCell`. Moving to another cell replaces both leases.
Only an exact action and target match renews the existing pair.

Declare shared slots in `BrainSpec::group_slots`. With group slots present,
`KernelConfig::for_brain` reserves one row per possible agent. Use
`with_max_groups` to change this limit or to enable rows with `uniform`.
Register groups and call `set_group_slots` before planning. Members of an
unregistered group read the schema defaults. Transitions may read group
slots but only the host may update them.

Actions with the same `CooldownGroupId` share a deadline per agent across
channels. Each exit contributes its own `cooldown_ticks`. The latest deadline
wins, including after restoring a checkpoint.

## Cargo Features

| Feature | Default | Effect |
| --- | --- | --- |
| `alloc` | off | Enables `Kernel::new_owned`, `Kernel::new_shared`, `alloc_batch_output`, `alloc_snapshot`, and owned Wire v1 helpers. |
| `std` | off | Implies `alloc` and forwards `verim/std` (runtime remains `#![no_std]`). |

## License

Dual-licensed under either [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
