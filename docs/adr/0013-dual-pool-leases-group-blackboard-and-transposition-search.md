# ADR-0013: Dual-Pool Atomic Leases, Group Blackboards, Shared Cooldowns, Zero-CoW Static Grids & Transposition Search (`v0.3.0`)

- **Status**: Accepted
- **Date**: 2027-01-02
- **Supersedes**: Transposition-table deferral clause in [ADR-0012](0012-positioned-targets-topk-selection-and-bounded-search.md) (adds opt-in caller-buffered deterministic TT in `krisix-search`); extends [ADR-0005](0005-resource-masks-and-quota-pool.md), [ADR-0009](0009-bounded-work-and-progress-guarantees.md), and [ADR-0011](0011-flow-field-and-crowd-extension.md). Preserves `#![forbid(unsafe_code)]`, `#![no_std]` (`default = []`), DAG depth ≤ 2, `verim 0.4.2` 5-backend determinism, single monotonic `Tick`, and ADR-0007 F+1 barriers.

## Context

Following the `v0.3.0` tactical RPG & multi-genre baseline (ADR-0012), four remaining high-leverage microkernel & qualification gaps were identified through dual-model adversarial review:

1. **Multi-constraint atomic reservations**: Positioned tactical actions (`TargetKey::Positioned(cover_cell, enemy)`) and colony/squad workflows frequently require atomically reserving *two* orthogonal pools (e.g., exclusive vantage cover cell + target attacker cap) in one all-or-nothing Stage 4 decision.
2. **Squad-shared state, shared cooldown groups & nuanced crowd stance biases**: Copying squad flags into every member each tick wastes host bandwidth; Boss/tactical skill groups share cooldown timers; and 50k-soldier regiments need per-group action weight modulation alongside `CrowdGroupOrder`.
3. **Graph weighted forward reachability, true zero-CoW static grid layers & deterministic search TT**: 4X/road-network games need weighted forward Dijkstra on `TacticalGraphField`, 16-layer `ChunkedGridField`s need zero physical CoW copies on static (`diffusion == 0 && decay == 0`) layers, and 3-ply 2-AP lookahead benefits from a PV-safe caller-buffered transposition table plus zero-overhead multi-actor action wrapping.
4. **Paired balance calibration & real third-party benchmarks**: AI-driven balance loops need a side-swapped 500-pair Monte Carlo harness with paired 95% confidence intervals and structured JSON anomaly dumps, and `shootout/` should compare against real pure-Rust AI crates (`emergent`, `bonsai-bt`) under a common judge.

## Decision

1. **Dual-Pool Atomic Leases (`QuotaBindings([u16; 2])` + Vantage Keying)**:
   - Store up to 2 distinct `PoolId` bindings per `ActionDef` / `ActionProposal` in a compact `QuotaBindings([u16; 2])` (`u16::MAX` sentinel, normalized `PoolId ASC`), preserving `size_of::<TargetKey>() == 24 B` and `size_of::<ActionProposal>() == 56 B`, sharing one `quota_lease_ticks`.
   - Add `QuotaKeying::ByVantageCell` (tag `6`) and `QuotaKeying::ByGroupAndVantageCell` (tag `7`), projecting `target.cell().map(TargetKey::Cell)` and rejecting empty target-kind intersections at compile/bind time (`ByTargetSlot + ByVantageCell`).
   - Stage 4 verifies all bound pool occupancies (accounting for per-key self-released leases across up to `2 * MAX_CHANNELS` slots), total `max_leases`, and ID/deadline arithmetic **before** mutating any lease. `WaitingAge` sorts by `max` across bound pools and increments only actually-blocking pools. Dual-pool rounds bypass single-key `skip_stable_denials`.
2. **Host-Driven Group Blackboard (`SlotKey::Group(u16)`) & Shared Cooldown Groups (`CooldownGroupId`)**:
   - Add `SlotKey::Group(u16)` (three-value tag `0/1/2` in `SlotKey::parts`) backed by a zero-HashMap sorted `GroupId -> row` table (`KernelConfig::max_groups`, explicit `register_group` / `unregister_group` / `set_group_slots`, derived row cached on agents for O(1) scoring). Stage 1 agent `SlotWrite` forbids `SlotKey::Group` to prevent mid-tick squadmate split-brain. Claim bit 7 (`1 << 7`) of `KRISIXDL` flags for group slots.
   - Add optional `ActionDef::cooldown_group: Option<CooldownGroupId>` reusing exiting actions' `cooldown_ticks` over existing per-action absolute deadlines (`effective_ready(a) = max(deadline[b] for b in group(a))`) with a derived `agents * cooldown_groups` cache rebuilt on restore (zero extra authoritative timers). Block same-group re-entry across all Stage 1 exited channels and forbid same-group incumbent preemption when the incumbent triggers cooldown.
3. **`CrowdWorld` `CrowdGroupWeightOverlay`**:
   - Add read-only `CrowdGroupWeightOverlay<'a>` borrowing sorted unique `(CrowdGroup, &[UtilityValue])` rows bound to `config_hash + content_hash` and frozen in `CrowdPlan` (`plan_tick_with_overlay` / `run_batch_with_overlay`). Scales local archetype weights once per `(group, archetype)` run (zero-scale short-circuits evaluation), never scales `CrowdGroupOrder.utility`, and stays outside `CrowdSnapshot` and Wire state.
4. **Opt-In Deterministic TT & Multi-Actor Wrapper in `krisix-search`**:
   - Add `tree_search_with_tt_into` accepting a caller key callback `Fn(&M::State) -> Option<(K, u64)>` (`K: Copy + Eq`) and power-of-2 direct-mapped `&mut [TtEntry<K>]` cleared at start. Save `orig_alpha`/`orig_beta` to classify `Exact`/`Lower`/`Upper`, require exact `(K, Max|Min, depth_remaining)` match, never store incomplete or horizon-truncated frames, and cut off only when a non-root parent already has a completed candidate and the TT entry proves the child cannot beat it (preserving 100% identical scores, `PvLine`, and `ChanceBreakdown` without an extra PV arena).
   - Add zero-overhead `ActorAction<A> { pub actor: AgentId, pub action: A }` + `seed_actor_actions_from_iaus_into` without adding new `StepKind` variants or bloating `PvStep`.
5. **Spatial Graph Reachability & True Zero-CoW Static Grid Layers**:
   - Add `TacticalGraphField::reachable_from_into` taking `edge_cost: impl FnMut(u32, u32, u32, NormalizedScore) -> Option<NonZeroU32>` (supporting CSR parallel edges via edge offset, skipping blocked nodes & zero-coupling edges, sharing the indexed binary heap with `FlowField`).
   - Eliminate physical back-page writes, portal writes, CoW preflight charges, and `publish_commit` swaps on `ChunkedGridField` static layers (`diffusion == 0 && decay == 0`), treating each static layer's logical back view as equal to its own front view in digests, `KRISIXCP`, and `KRISIXDL` while retaining `min_tile_pool_pages = 2 * total_tiles` for `shift_origin`/`set_origin`.
6. **Isolated Evaluation & Third-Party Shootout**:
   - Add `bench/src/bin/krisix_eval.rs` (500 side-swapped pairs = 1,000 matches, paired delta & 95% CI, side-invariant event RNG, structured JSON anomaly report with `explain` + `PvLine`).
   - Add real pure-Rust adapters `emergent = "=1.9.0"` (Task A utility with deterministic tie-break selector) and `bonsai-bt = "=0.14.0"` (`default-features = false`, new Task D reactive behavior) strictly inside `shootout/` under shared world-outcome judges and `CountingAlloc` disclosure.

## Consequences

- `TargetKey` stays 24 B and `ActionProposal` stays 56 B despite dual-pool atomic reservations.
- All six published crates keep `#![forbid(unsafe_code)]`, `#![no_std]` (`default = []`), DAG depth ≤ 2, and `verim 0.4.2` bit-exact 5-backend parity; all evaluation and third-party benchmark crates remain strictly isolated in `bench/` and `shootout/`.
