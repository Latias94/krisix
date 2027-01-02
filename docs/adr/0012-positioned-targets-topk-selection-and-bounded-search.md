# ADR-0012: 24-Byte Positioned Targets, Top-K Selection, Decision Admission & Bounded Search (`v0.3.0`)

- **Status**: Accepted
- **Date**: 2027-01-02
- **Supersedes**: Crate-count table in [ADR-0011](0011-flow-field-and-crowd-extension.md) (adds Depth-1 `krisix-search` while preserving DAG depth ≤ 2, `#![no_std]`, `#![forbid(unsafe_code)]`, and `verim` determinism); extends [ADR-0003](0003-single-commit-pipeline-and-target-paired-iaus.md), [ADR-0005](0005-resource-masks-and-quota-pool.md), and [ADR-0009](0009-bounded-work-and-progress-guarantees.md). Strictly preserves [ADR-0007](0007-extension-transaction-and-restore.md) F+1 joint publication and single monotonic Core `Tick`.

## Context

Production integration across turn-based tactical RPGs (multi-floor 2.5D 2-AP combat and 1,000-match Monte Carlo balance sweeps) alongside cross-genre audits (ARPG/Boss, Stealth/FPS Squad, Colony Sim, 4X/Grand Strategy, Card/Autobattler, RTS/Crowd) identified four orthogonal capability gaps in `v0.2.0`:

1. **Composite `(cell, entity)` targets without ABI bloat**: Tactical positioning + targeting (`move to cover cell C, act on entity E`) previously forced bit-packing into `TargetKey::Slot(u32)`, destroying `explain` readability and bypassing `QuotaKeying::ByTarget`.
2. **Bounded Stage 2 Top-K ranking, stochastic selection, fallback & runtime overlays**: Strict `K=1` ArgMax scoring could not express deterministic temperature-controlled variety (`TopKSoftmax`), 1-tick Stage 4 quota-contention fallback (`TopKFallback`), or zero-copy runtime action weight modulation (`ActionWeightOverlay`) without cloning `CompiledBrain`s.
3. **Explicit actor admission & zero-mutation synchronous queries**: Turn-based single-actor turns needed to restrict who may originate new executions across *both* Stage 2 IAUS and external proposals (`DecisionSet::Only(AgentId)`), plus zero-mutation immediate queries (`score_scope_top_k_into`, `score_agent_top_k_into`, immediate EQS, forward bounded AP reachability, multi-floor EQS, `clear_layer`, and read-only HTN preview) without violating ADR-0007's F+1 joint barrier or introducing a dual clock.
4. **Opt-in deterministic bounded lookahead (`krisix-search`)**: Multi-AP combos and probabilistic (`Chance`) hit/crit lookahead need a small, `#![no_std]`, caller-buffered game-tree search engine at Depth 1 without polluting Core `krisix`.

## Decision

1. **24-Byte Flat `TargetKey::Positioned` & Quota Subject Projection**:
   - Append flattened `TargetKey::Positioned { chunk_x: i32, chunk_y: i32, floor: u16, local_x: u16, local_y: u16, entity: u64 }` (Wire v1 tag `4`, 23-byte LE payload) with `TargetKey::positioned(CellKey, u64)` and `cell()` / `entity()` accessors. Flattening keeps `size_of::<TargetKey>() == 24` bytes (+0% growth across `SlotValue`, `FactValue`, `ActionProposal`, `EqsResult`, `PlanStep`, `ChunkedGridField::candidate_keys`, and `krisix-crowd` SIMD lanes).
   - Execution identity, incumbent matching, commit locks, `EffectId`, and canonical execution digests retain the full `(action, target)` pair. `QuotaKeying::ByTarget` and `QuotaKeying::ByGroupAndTarget` project `Positioned(_, entity)` to `TargetKey::Entity(entity)` via a single shared `quota_subject()` projection (with self-release lease accounting when an agent moves vantage cells while targeting the same entity).
   - Strengthen the joint Core+HTN restore contract to validate `(FeedbackKey, ActionId, TargetKey)` so mixed rollback branches sharing an execution ID cannot settle mismatched targets.
2. **Unified Top-K Reducer, `SelectionPolicy` & `ActionWeightOverlay`**:
   - Maintain a single-channel bounded Top-K set (`K in 1..=16`, unique `(action, target)` deduplicated across pages/chunks, `K = 1` fast path preserved). Both `ScoringMode::Pruned` and `ScoringMode::Exhaustive` retain up to `K` candidates; pruning uses the K-th ranked lower bound once full.
   - Freeze `SelectionPolicy` (`ArgMax`, `TopKSoftmax { k, temperature, min_score_ratio, seed, resample_incumbent }`, `TopKFallback { k }`) and optional `ActionWeightOverlay` (read-only `&[UtilityValue]` bound to `CompiledBrain::hash()`, folded into all pruning upper bounds before hysteresis) at `plan_tick`.
   - `TopKSoftmax` computes max-shifted `verim::math::exp((u_i - u_max) / T)` with explicit subnormal canonicalization, quantizes weights to Q24 integers, accumulates `u64` prefix sums in descending `ScoredCandidate::cmp_rank` order, maps onto `[0, 2^32]` thresholds, and draws `u32` from domain-separated BLAKE3 `(seed, tick, agent, channel, scope)`. `T = 0` or `K = 1` degenerates strictly to `ArgMax`. Per-channel `TopKSoftmax` emits one winning proposal; `TopKFallback` emits ranked runners-up into Stage 4 `retry_denied_agents`.
   - `CandidateBreakdown` reports `rank: Option<u8>` and quantized `selection_probability`.
3. **Single Monotonic `Tick`, `DecisionSet` & Strict ADR-0007 Synchronous Queries**:
   - Core keeps a single monotonic `Tick` clock (round-based cooldowns and AP counters stay in the host). Freeze `DecisionSet::All | Only(AgentId)` in `TickPlan` to govern all new execution proposals (IAUS and external) uniformly while preserving global five-class mandatory obligation accounting.
   - Keep ADR-0007 F+1 authoritative publication intact: no `*_and_commit_now` shortcuts that bypass joint prepare/publish. Provide stateless zero-mutation synchronous queries (`iaus::score_scope_top_k_into`, `Kernel::score_agent_top_k_into`, `eqs::evaluate_top_k_into`, `eqs::evaluate_slice_top_k_into`, `FlowField::reachable_from_into` forward bounded Dijkstra, `HtnPlanner::preview_plan_into`) plus `GridRegion::Cylinder` / `EqsGenerator::GridCylinder`, `ChunkedGridField::clear_layer`, static-layer stencil skip (preserving back-buffer/CoW/F+1 parity), and bounded `finish_slices` helpers.
4. **Six-Crate Published DAG (Depth ≤ 2) — Adding Depth-1 `krisix-search`**:
   - Depth 0: `krisix`
   - Depth 1 (mutually independent): `krisix-spatial`, `krisix-htn`, `krisix-crowd`, `krisix-search` (depends strictly on `{krisix, verim}`, `#![no_std]`, `default = []`, `#![forbid(unsafe_code)]`)
   - Depth 2: `krisix-cook` (unchanged optional extension surface)
   - `krisix-search` provides fixed caller-buffered deterministic bounded Beam / Minimax / Expectimax search over host `TacticalSearchModel` with `StepKind::{ContinueActor, OpponentReply, Chance, Terminal}`, signed root utility (`SearchScore`), checked integer-weighted `Chance` outcomes, explicit depth/node/chance budgets returning `Complete` or `Incomplete`, Principal Variation (`PvLine`) diagnostics, `iaus` Top-K candidate seeding helper, and no transposition table in `v0.3.0`.

## Consequences

- `TargetKey` stays 24 bytes with zero memory regression on RTS/Crowd workloads while natively modeling positioned `(cell, entity)` actions end-to-end across Core, Spatial, HTN, Wire v1 (tag `4`), and Cooker diff/symbols.
- All six published crates ship together at `v0.3.0` in strict DAG order (`krisix` → `{krisix-spatial, krisix-htn, krisix-crowd, krisix-search}` → `krisix-cook`) under unified `verim 0.4.2` exact-version enforcement in `ci/check_boundaries.py`.
