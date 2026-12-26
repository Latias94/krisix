# Krisix

[English](README.md) | [简体中文](README.zh-CN.md)

A pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, cross-ISA bit-exact deterministic game AI microkernel.

Krisix separates **decision arbitration** from the host game loop: the host owns world state, ECS storage, thread pools, rollback rings, and effect execution, while Krisix deterministically scores target-paired actions, resolves channel/resource conflicts and global quota leases, updates spatial influence fields and EQS queries, and advances bounded HTN plans through one atomic commit barrier.

- **Host Integration Guide**: [English](docs/host-integration.md) | [简体中文](docs/host-integration.zh-CN.md)
- **Interactive WASM SIMD128 Sandbox**: [`sandbox/`](sandbox) (bilingual `EN / 简体中文` causal 12-unit tactical squad with live 2.5D danger heatmap, clickable IAUS decision breakdown, threat flares/walls, real Tile-CoW rollback & replay proof, and Native-vs-WASM128 BLAKE3 parity; published via GitHub Pages on `main`)
- **Architecture & ADRs**: [ARCHITECTURE.md](ARCHITECTURE.md) | [docs/adr/README.md](docs/adr/README.md)

## Key Guarantees

- **Zero `unsafe` & `#![no_std]` by default**: all five published crates use `#![forbid(unsafe_code)]`; all four runtime crates (`krisix`, `krisix-spatial`, `krisix-htn`, `krisix-crowd`) ship `#![no_std]` with `default = []`, caller-owned slice construction, and zero hot-loop heap allocations.
- **5/5 cross-ISA bit-exact SIMD parity**: mandatory `verim 0.3` arithmetic with software subnormal/signed-zero canonicalization and explicit `DeterministicFpGuard` produces bit-identical BLAKE3 canonical state digests and Wire v1 checkpoints across `Scalar4`, `Sse2`, `Avx2`, `Neon`, and `Wasm128`.
- **Single-commit 7-stage pipeline**: `plan_tick -> run_batch -> prepare_commit / publish_commit` guarantees worker-count and merge-order independence (`1..=16` workers), mandatory-before-optional admission, atomic rollback on failure, and `TraceOff == TraceOn`.
- **Joint atomic rollback & refcounted CoW snapshots**: hot snapshots recycle caller-owned memory with reference-counted copy-on-write on 2.5D grids, 2.5D flow fields, and 256-unit crowd pages (`capture()` for microsecond local rollback; `capture_with_digest()` for audited snapshots; split alive/sleep bitmaps yield **zero** crowd page copies on mass casualties), and joint restore validates and prepares every participant before publishing any change.
- **Frozen Wire v1 (`KRISIXBN v1`, `KRISIXCP v1`, & `KRISIXDL v1`)**: portable `CookedBundle` asset envelopes (`CORE`, `SPATIAL_GRID`, `HTN_DOMAIN`, `CROWD_CONFIG`, optional `DEBUG_SYMBOLS`) and cross-ISA simulation checkpoints (`CORE`, `SPATIAL_GRID`, `SPATIAL_GRAPH`, `SPATIAL_EQS`, `HTN_PLANNER_SET`, `SPATIAL_FLOW_FIELD`, `CROWD_STATE`) with strict upfront DoS bounds, streaming BLAKE3 digest verification, and zero physical-layout leakage.
- **Multi-agent & mass-crowd checkpoints.** `SectionKind::HTN_PLANNER_SET` packs planners in ascending `AgentId` order; `SectionKind::SPATIAL_FLOW_FIELD` preserves exact resumable reverse-Dijkstra search frontiers; `SectionKind::CROWD_STATE` packs regiment orders and live soldiers in canonical `CrowdUnitId` order; `#![no_std]` `KRISIXDL v1` codecs encode and restore incremental Core and Tile-CoW Grid checkpoints without allocating.
- **Cross-ISA binary relay.** [CI](.github/workflows/ci.yml) transfers actual Linux x86_64 artifacts to Windows x86_64, Wasmtime SIMD128 and optionally macOS arm64. Receivers check all 9 full 32-byte BLAKE3 digests (Core, Grid, Graph, EQS, FlowField, 3×HTN, Crowd) after restore, delta application and 50 more ticks.
- **Compiler-grade diagnostics & desync diffing.** `krisix-cook` collects multi-error diagnostics and static warnings (`BrainBuilder::diagnose`, `HtnDomainBuilder::diagnose`, `CrowdConfigBuilder::diagnose`, `diagnose_bundle`), binds debug symbol provenance to `brain_hash` (`extract_debug_symbols_with_hash`, `DecodedBundle::diff_options`), and compares full checkpoints structurally across all sections via `krisix_cook::diff::diff_checkpoints` or the `krisix_diff` CLI in `sandbox/`.

## Crate Architecture

Five crates ship together at `v0.1.0` with maximum dependency DAG depth 2:

| Depth | Crate | Runtime Mode | Responsibilities |
| --- | --- | --- | --- |
| 0 | [`krisix`](crates/krisix) | `#![no_std]`, `default = []` | Identity, canonical scores, stateless SIMD IAUS primitives, target-paired IAUS scoring, hierarchical scopes, 7-stage `Kernel`, atomic batch `despawn_agents`, global `QuotaPool` leases, snapshots, Wire v1 codecs |
| 1 | [`krisix-spatial`](crates/krisix-spatial) | `#![no_std]`, `default = []` | Masked 2.5D chunked influence grids (`sample_gradient`, `sample_batch`, `splat_stamps_batch`, Tile-CoW snapshots), deterministic 2.5D sliced reverse-Dijkstra `FlowField`, CSR tactical graphs, sliced F+1 EQS pool, Wire v1 sections |
| 1 | [`krisix-htn`](crates/krisix-htn) | `#![no_std]`, `default = []` | Bounded total-order HTN planner with flat undo stack, F+1 step publication, atomic plan continuation, Wire v1 sections |
| 1 | [`krisix-crowd`](crates/krisix-crowd) | `#![no_std]`, `default = []` | 10k–50k full-width cross-unit SIMD crowd AI (`1..=16` workers), split alive/sleep bitmaps + 256-unit CoW pages (zero page copy on casualties), versioned ID index, F+1 regiment orders, Wire v1 sections |
| 2 | [`krisix-cook`](crates/krisix-cook) | `default = ["std"]` | Fluent `BrainBuilder`, `HtnDomainBuilder`, and `CrowdConfigBuilder`, multi-diagnostic compiler validation & static lints, `CookedBundle` (`cook_bundle` / `decode_bundle`), provenance-bound `DebugSymbolTable`, structural `diff_checkpoints` across all sections, and isolated optional `serde` |

## Quickstart

Add `krisix` (with `alloc` for owned buffers), `krisix-cook`, and `verim` to your `Cargo.toml`:

```toml
[dependencies]
krisix = { version = "0.1.0", features = ["alloc"] }
krisix-cook = "0.1.0"
verim = "0.3"
```

Build a compiled brain, attach a read-only `WorldView`, and run a deterministic tick (all error types implement `Display` and `core::error::Error` for `?` ergonomics):

```rust
use krisix::prelude::*;
use krisix_cook::prelude::*;

struct CombatWorld;

impl WorldView for CombatWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let raw = match (target, input.0) {
            (TargetKey::Slot(SlotId(1)), 0) => 0.85,
            (TargetKey::Slot(SlotId(2)), 0) => 0.40,
            _ => 0.10,
        };
        NormalizedScore::try_new(raw)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static TARGETS: [Candidate; 2] = [
            Candidate { target: TargetKey::Slot(SlotId(1)) },
            Candidate { target: TargetKey::Slot(SlotId(2)) },
        ];
        CandidateBatch(&TARGETS)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _fp = DeterministicFpGuard::enter();

    let mut builder = BrainBuilder::new(1, 1);
    let root = builder.add_scope("combat", None, UnhandledCompletionPolicy::Stay);
    let attack = builder.add_action(
        "attack",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .aggregation(Aggregation::Product)
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::polynomial(2),
            ),
    );
    builder.scope_action(root, attack);
    let built = builder.build()?;

    let mut kernel = Kernel::new_owned(
        &built.brain,
        KernelConfig::for_brain(&built.brain, 64, 16),
    )?;
    kernel.spawn_agent(AgentId(1), PhaseSlot(0))?;

    let mut batch = kernel.alloc_batch_output(false);
    let mut trace = NoopTrace;
    let report = kernel.tick_all(
        &CombatWorld,
        Tick(0),
        64,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )?;

    assert_eq!(report.event_count, 1);
    let exec = kernel.active_execution(AgentId(1), ChannelId(0)).unwrap();
    assert_eq!(exec.action, attack.0);
    assert_eq!(exec.target, TargetKey::Slot(SlotId(1)));
    Ok(())
}
```

For multi-threaded `plan_tick -> run_batch -> prepare_commit / publish_commit`, `'static` `Arc`-backed `Kernel::new_shared` / `HtnPlanner::new_shared`, joint `krisix-spatial` + `krisix-htn` commit and cancellation barriers via `Kernel::prepared_verdict` + `Kernel::prepared_exit`, high-throughput `WorldView::read_input_batch` + `BrainBuilder::optimize_scope_action_order`, large-scale 10k–50k battlefield patterns, `reelback-core` rollback rings, `EffectDelivery` ledgers, and Bevy ECS adapters, see the [Host Integration Guide](docs/host-integration.md).

## Verification & Performance Snapshot

All numbers below were measured in `--release` on a single core of an Apple M4 (macOS `aarch64`, `verim 0.3`, `SimdMode::Auto -> Neon`, `DeterministicFpGuard`), with cross-ISA parity independently executed across macOS `aarch64` (`Scalar4`, `Neon`), Windows `x86_64` (`Scalar4`, `Sse2`, `Avx2`), and `wasm32-wasip1` via `wasmtime -W simd=y` (`Scalar4`, `Wasm128`).

### Cross-ISA Parity (5/5 Executed SIMD Backends)

| Target | Executed Backends | Frozen `KRISIXCP v1` Wire Prefix | Core State Digest Prefix | Grid State Digest Prefix |
| --- | --- | --- | --- | --- |
| macOS `aarch64` | `Scalar4`, `Neon` | `50ae28379a375839` | `f702cd415c468e27` | `2f0721a47d717258` |
| Windows `x86_64` | `Scalar4`, `Sse2`, `Avx2` | `50ae28379a375839` | `f702cd415c468e27` | `2f0721a47d717258` |
| `wasm32-wasip1` (`wasmtime -W simd=y`) | `Scalar4`, `Wasm128` | `50ae28379a375839` | `f702cd415c468e27` | `2f0721a47d717258` |

### Selected Benchmarks & Qualification Gates (Apple M4, 1 Worker, `--release`)

| Workload | Result (p50 / p99) | Hot-Loop Allocs | Baseline / Gate |
| --- | --- | --- | --- |
| B1/B2 Full: 10,000 awake agents × 8 actions × 4 targets × 4 axes (full 7-stage kernel, 1 worker) | `5.44 ms` / `5.64 ms` (`4.72 ms` w/ `optimize_scope_action_order`; `prepare 282 µs` w/ 48 B `LocalWinner`) | `0` | `Pruned == Exhaustive` exact; `read_input_batch` + `optimize_scope_action_order` cuts `run_batch` and skips cross-channel rescans |
| B1/B2 Multi-worker scaling (`1 / 2 / 4 / 8` scoped threads, `10,000` agents) | `5.33` / `3.07` / `2.02` / `1.84 ms` | `0` | `run_batch` scales `~4×` at 8 workers; bit-exact digest parity across all worker counts |
| B3/B4 Full sleep scalability (`active = 200`, `sleepers = 0 / 5k / 20k / 50k`) | `107` / `106` / `106` / `107 µs` | `0` | Flat `O(active)` scaling across 50,000 sleepers |
| B5 Full mandatory-only overload (`10,000` agents, `optional = 0`, `224` mandatory) | `22.8 µs` | `0` | Atomic fail-closed overload preservation |
| B7 Full quota contention (`10,000` workers competing for `16`-capacity pool) | `1.06 ms` / `1.15 ms` | `0` | Frozen occupancy cache + batched denials with aging fairness |
| B8 Full `256 × 256 × 4` open grid diffusion | `300 µs` / `319 µs` | `0` | `Auto (Neon) == Scalar4` bit-exact (`~873 M cells/s`) |
| B11 Full HTN (`32` planners × `64` work units/tick) | `11.3 µs` / `12.0 µs` | `0` | Slice-invariant fine-grained work budgeting, F+1 visibility |
| B12/D5 Full `256`-agent 5-subsystem 8-frame rollback burst (1 restore + 8 ticks + 8 captures) | `4.53 ms` / `4.63 ms` | `0` | Joint capture `p99 = 376 µs`, joint restore `p99 = 409 µs`, bit-exact |
| B13 Full `256 × 256 × 2` (131,072 cells) 2.5D siege `FlowField` | `40.9 ms` min full solve (`8.4 µs` / 1024-sample batch, `105.5 µs` mid-slice restore) | `0` | Exact integer reverse-Dijkstra parity vs `flow_ref`, slice-invariant, F+1 publication |
| B14 Full Total War crowd (`50,000` soldiers × 4 actions × 3 axes + `200` regiments) | `4.32 ms` min (1T) / **`2.87 ms` min (4T)**; `2.4 µs` capture / `3.4 µs` restore; `125.8 µs` 500-casualty despawn | `0` | 1T == 4T bit-exact; **0** `CrowdPage` CoW copies on 500 scattered casualties |
| Shootout Task A: 10,000 agents × 4 actions × 4 targets × 4 axes (full 7-stage kernel + `read_input_batch`) | `2.53 ms` / `2.88 ms` | `0` | 10,000/10,000 exact winners vs handwritten scalar eval-only baseline (`318 µs`, no lifecycle/leases) |
| Shootout Task B: `256 × 256 × 4` masked influence diffusion + snapshot | `366 µs` sweep / `2.50 µs` capture | `0` | Capture 7.0× faster than `Vec::clone` (`17.4 µs`, 8 allocs); exact peak `3.04364` |
| Shootout Task C: 200× backtracking HTN decompositions | `0.08 µs` / `0.17 µs` | `0` | 2.1× faster p50, 6.9× tighter p99 vs recursive `Vec`-cloning baseline (1,800 allocs) |
| L5 Synthetic Playtester (`playtester`) | 4/4 controls PASS, 4/4 mutants DETECTED | — | Plus 3/3 starvation, livelock, and independent HTN fault-rewind oracle gates |
| 20,000-tick churn soak (`soak20k --ticks 20000`, 100 joint 8-frame rollbacks) | `3.17 µs` early -> `2.17 µs` late | `0` | Zero latency creep, zero page leaks (`max_pages = 16/16`, `retained_snapshot_pages = 0`), bit-exact |

## Excluded Verification & Demo Workspaces

Four standalone workspaces live outside the root Cargo lockfile so their dev/benchmark/browser dependencies never taint the five published crates:

- [`bench/`](bench): B1–B14 qualification runner (`krisix_bench`), L5 synthetic playtester (`playtester`), long-horizon zero-alloc soak (`soak20k`), and cache-topology benchmark (`cache_topology`).
- [`shootout/`](shootout): common-judge comparisons against handwritten scalar baselines (external ecosystem crate adapters remain `Uncovered` until pinned in a future milestone).
- [`fuzz/`](fuzz): deterministic 5-harness corpus & mutation fuzzer for `KRISIXBN v1`, `KRISIXCP v1` (with `HTN_PLANNER_SET`), `KRISIXDL v1`, checkpoint diff, and stateful kernel lifecycles.
- [`sandbox/`](sandbox): bilingual (`EN / 简体中文`) interactive WASM32 SIMD128 browser sandbox (12-unit causal tactical squad with live IAUS score inspector, interactive threat flares/walls, real 6-tick Tile-CoW rollback & replay proof, and 10,000-agent RTS burst) plus native `ecs_integration` example with live canonical BLAKE3 parity.

## Known Boundaries (`v0.1.0`)

- **Delta bases.** Both Core and Grid must match the recorded base digests. The relay carries full Graph, EQS and planner-set payloads alongside the two deltas.
- **Peer `KernelConfig` parity on restore**: Peers restoring `KRISIXCP v1` must bind the same `CompiledBrain` hash and matching `KernelConfig` / `MandatoryLimits` bounds.
- **External `shootout/` adapters**: `v0.1.0` benchmarks compare Krisix against transparent handwritten Rust baselines; third-party engine/AI crate adapters are tracked as `Uncovered` for post-`v0.1.0` publication.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
