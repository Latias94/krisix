# Architecture decision records

These eleven decisions define the `v0.1.0` contracts. All eleven are **Accepted**
and implemented across `M0`–`M5`, with `KRISIXBN v1`, `KRISIXCP v1`, and
`KRISIXDL v1` frozen since `M4`.

| ADR | Decision | `v0.1.0` Status & Implementation Notes | Consult when changing |
| --- | --- | --- | --- |
| [0001](0001-crate-boundaries-and-verim-determinism.md) | Crate boundaries and `verim` determinism | Implemented (`verim 0.4`, 5/5 backends verified; crate list expanded by [0011](0011-flow-field-and-crowd-extension.md)) | Runtime dependencies, SIMD or host floating-point setup |
| [0002](0002-identity-lifecycle-and-statescope.md) | Identity, lifecycle and `StateScope` | Implemented (stable handles, generation-stamped slots) | Re-entry, execution identity or channel completion |
| [0003](0003-single-commit-pipeline-and-target-paired-iaus.md) | Single commit and target-paired IAUS | Implemented (7-stage pipeline, pruned SIMD IAUS) | Scoring, pruning, proposal order or intents |
| [0004](0004-scheduler-cadence-sleep-and-deadlines.md) | Scheduler cadence, sleep and deadlines | Implemented (sleep bitset + deterministic `IndexedDeadlineHeap` min-heap for O(due) deadlines/leases) | Mandatory capacity, wake timing or worker partitioning |
| [0005](0005-resource-masks-and-quota-pool.md) | Resource masks and quota pool | Implemented (indivisible masks, ordered leases, self-preempt slot reuse) | Claims, arbitration, renewal or expiry |
| [0006](0006-rollback-feedback-and-effect-delivery.md) | Rollback, feedback and effect delivery | Implemented (`HostBranchEpoch` outside digests, 3 `EffectDelivery` modes) | Callback provenance, replay or settlement |
| [0007](0007-extension-transaction-and-restore.md) | Extension transactions and atomic restore | Implemented (`Kernel::prepared_verdict`, joint prepare-then-publish) | Result visibility, rejection or joint publication |
| [0008](0008-authoritative-state-and-wire-evolution.md) | Authoritative state and wire evolution | Frozen Wire v1 (`KRISIXBN v1` / `KRISIXCP v1` / `KRISIXDL v1` + `HTN_PLANNER_SET`) | Digest coverage, snapshots, sections or compatibility |
| [0009](0009-bounded-work-and-progress-guarantees.md) | Bounded work and progress guarantees | Implemented (chunk-direct SIMD grids, F+1 EQS, flat undo HTN) | Field updates, query restarts or planner limits |
| [0010](0010-independent-oracles-and-qualification.md) | Independent oracles and release qualification | Implemented (`krisix-oracle`, B1–B14, D1–D11, L5 playtester, `soak20k`) | Regression evidence, behavioral checks or release blockers |
| [0011](0011-flow-field-and-crowd-extension.md) | Flow field and high-scale crowd extension | Accepted (`FlowField`, `krisix-crowd` depth-1 crate, `SectionKind(8..=10)`) | 5-crate DAG, flow fields, mass-crowd SIMD or regiment projection |
| [0012](0012-positioned-targets-topk-selection-and-bounded-search.md) | 24-byte positioned targets, Top-K selection, `DecisionSet` and `krisix-search` | Accepted (`v0.3.0` 6-crate DAG, flat 24 B `TargetKey::Positioned`, Q24 `TopKSoftmax`/`TopKFallback`, `ActionWeightOverlay`, `DecisionSet`, forward reachability, `krisix-search`; TT deferral superseded by [0013](0013-dual-pool-leases-group-blackboard-and-transposition-search.md)) | Positioned targets, quota projection, Top-K/Softmax, actor admission or bounded lookahead |
| [0013](0013-dual-pool-leases-group-blackboard-and-transposition-search.md) | Dual-pool atomic leases, group blackboards, shared cooldowns, zero-CoW static grids & deterministic TT | Accepted (`v0.3.0` `QuotaBindings([u16; 2])` + `ByVantageCell`, host-driven `SlotKey::Group`, `CooldownGroupId`, `CrowdGroupWeightOverlay`, PV-safe `tree_search_with_tt_into` & `ActorAction`, `TacticalGraphField::reachable_from_into`, zero-CoW static grid layers, paired eval & real shootout) | Dual-pool leases, group slots, shared cooldowns, crowd weight overlays, search TT or zero-CoW static layers |

See the [qualification contract](../../bench/README.md) for workload and
measurement details, and the [Host Integration Guide](../host-integration.md)
for production wiring patterns. To replace an accepted decision, add a numbered
ADR with `Supersedes: ADR-NNNN`, update the earlier status to `Superseded by
ADR-NNNN` and link the replacement here. Preserve the original rationale.
