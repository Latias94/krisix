<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
  <img alt="Krisix" src="docs/assets/logo-dark.svg" width="88">
</picture>

# Krisix

**Deterministic `#![no_std]` game AI microkernel in pure Rust**

Bit-exact cross-ISA decision arbitration, 2.5D influence & flow fields, bounded HTN planning, 50k-soldier crowd AI, and bounded tactical lookahead—with wide SIMD, multithreading, and zero-alloc rollback kept on.

[![CI](https://github.com/Latias94/krisix/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/krisix/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-45efb5)](#license)
[![Rust](https://img.shields.io/badge/Rust-1.88%2B-ffb454)](Cargo.toml)
[![no_std](https://img.shields.io/badge/no__std-default%20%3D%20%5B%5D-38bdf8)](#cargo-features)
[![WASM](https://img.shields.io/badge/WASM-simd128-7965d6)](#cargo-features)
[![unsafe](https://img.shields.io/badge/unsafe-forbid-10b981)](#workspace-architecture)

[**Live WASM Sandbox**](https://latias94.github.io/krisix/) · [**Host Integration Guide**](docs/host-integration.md) · [**Architecture & ADRs**](ARCHITECTURE.md) · [**Benchmarks**](#benchmarks) · [**Examples**](#examples) · [API Reference](https://docs.rs/krisix)

**English** · [简体中文](./README.zh-CN.md)

</div>

| [Tactical Squad · 2.5D Danger & IAUS](crates/krisix/examples/hello_kernel.rs) ([Play live ↗](https://latias94.github.io/krisix/)) | [FlowField · 2.5D Siege & Wall Breach](crates/krisix-spatial/examples/spatial_flow_field.rs) |
| :---: | :---: |
| ![12-unit tactical squad sampling a 2.5D ChunkedGridField danger heatmap with exclusive QuotaPool cover claims and 2-handed 0b11 medkit preemption.](docs/assets/gifs/tactical-squad-iaus.gif) | ![2.5D sliced reverse-Dijkstra FlowField routing around a fortress wall over a portal, snapping through a gate breach at F+1, and rewinding via Tile-CoW.](docs/assets/gifs/flow-field-siege.gif) |
| **[CrowdWorld · Regiments & 0-Copy Casualties](crates/krisix-crowd/examples/crowd_50k_regiments.rs)** | **[Rollback · 6-Tick Tile-CoW 0-Bit Replay](sandbox/src/bin/ecs_integration.rs)** ([Play live ↗](https://latias94.github.io/krisix/)) |
| ![Six 256-soldier regiments executing F+1 CrowdGroupOrder charges and taking real arrow-volley casualties with zero CrowdPage CoW copies.](docs/assets/gifs/crowd-regiments.gif) | ![An alternate flare diverges the BLAKE3 digest; atomic joint Tile-CoW rewind and canonical replay restore an exact 32-byte match.](docs/assets/gifs/rollback-replay.gif) |

All four recordings are rendered directly from Krisix's deterministic runtimes and display live 32-byte canonical BLAKE3 digests verified on every tick.

## Why Krisix?

- **5/5 cross-ISA bit-exact SIMD—kept on during rollback.** Mandatory [`verim 0.4`](https://crates.io/crates/verim) deterministic arithmetic (software subnormal & `-0.0` canonicalization plus explicit `DeterministicFpGuard`) produces bit-identical BLAKE3 digests and Wire v1 checkpoints across `Scalar4`, `Sse2`, `Avx2` (8-lane), `Neon`, and `Wasm128`—verified through 9-digest physical binary relays across architectures.
- **Zero `unsafe`, `#![no_std]` with empty defaults, and zero hot-loop allocations.** All six published crates enforce `#![forbid(unsafe_code)]`; all five runtime crates (`krisix`, `krisix-spatial`, `krisix-htn`, `krisix-crowd`, `krisix-search`) ship `#![no_std]` with `default = []`, caller-owned slice construction (`from_buffers`), optional `alloc`/`std` convenience constructors, no ECS/Tokio/Rayon coupling, and CI-verified zero steady-state allocations.
- **Single-commit 7-stage pipeline for both real-time & turn-based tactics (`1..=16` threads).** `plan_tick -> run_batch -> prepare_commit / publish_commit` guarantees identical outcomes across worker counts and reversed merge orders, supports 24-byte zero-bloat `TargetKey::Positioned`, dual-pool atomic `QuotaBindings` across 8-mode `QuotaKeying` (`ByVantageCell` / `ByGroupAndVantageCell`), host-driven `SlotKey::Group` blackboards, shared `CooldownGroupId`s, Stage 2 Top-K ranking (`ArgMax`, Q24 `TopKSoftmax`, 1-tick `TopKFallback`), zero-copy `ActionWeightOverlay`, `DecisionSet::Only(AgentId)` / `tick_agent`, stateless pure queries, and `TraceOff == TraceOn` alongside on-demand `krisix::explain` rank & probability attribution.
- **Uniform 7-runtime rollback & host reconciliation from tactical squads to 50k-soldier armies.** All seven runtimes share uniform snapshot APIs (`alloc_snapshot`, `capture`, `prepare_restore`, `publish_restore`, `restore`, plus lazy vs. `capture_with_digest` and fail-closed `recycle` on CoW runtimes). Opt-in `krisix::reconcile` provides non-blocking `EffectDeliveryReconciler` and `CallbackEpochTable` outside simulation digests; `CrowdWorld` splits `alive_bits`/`sleep_bits` from 256-unit `CrowdPage`s with per-group `CrowdGroupWeightOverlay` biases and **0** data-page CoW copies on mass casualties (`50,000` soldiers in **`2.87 ms`** at 4T; restore in **`3.4 µs`**).
- **Wire v1 (`KRISIXBN`, `KRISIXCP`, `KRISIXDL`, section `schema_version = 1`).** Portable multi-extension `CookedBundle` asset envelopes (`SectionKind` `1..=10` + `100`), full multi-subsystem checkpoints (`HTN_PLANNER_SET`, `SPATIAL_FLOW_FIELD`, `CROWD_STATE`), and `#![no_std]` sparse Core/Grid deltas enforce upfront DoS caps (`WireLimits::DEFAULT`), streaming BLAKE3 validation, and zero physical-layout leakage (`FieldLayoutSkew`-invariant).
- **Compiler-grade offline cooker, declarative `serde` authoring & hot-reload (`krisix-cook`).** Both imperative builders (`BrainBuilder`, `HtnDomainBuilder`, `CrowdConfigBuilder`) and optional `serde` `authoring::BundleDocument` compile through the same single-pass diagnostics/lints (`diagnose*`), emit 16-table provenance-bound `DEBUG_SYMBOLS`, classify live hot-reload safety (`classify_*_compatibility` + `Kernel::try_hot_reload_brain`), and pinpoint field-level divergence via `diff_checkpoints` or `krisix_diff`.

## 30-second quickstart

Requires Rust **1.88+** (Edition 2024). From a checkout, run any standalone example immediately:

```sh
cargo run -p krisix --features alloc --example hello_kernel
cargo run -p krisix-spatial --features alloc --example spatial_flow_field
cargo run -p krisix-htn --features alloc --example htn_tactical_plan
cargo run -p krisix-crowd --features std --release --example crowd_50k_regiments
cargo run -p krisix-search --features std --example tactical_2ap_search
cargo run -p krisix-cook --all-features --example cook_and_diff
```

To add `krisix` (with `alloc` for owned buffers), `krisix-cook`, and `verim` to a project:

```toml
[dependencies]
krisix = { version = "0.3", features = ["alloc"] }
krisix-cook = "0.3"
verim = "0.4"
```

Author a brain, bind a read-only `WorldView`, and step deterministically (all six error enums implement `Display` and `core::error::Error` for `?` ergonomics):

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

> Integrating into a game engine, Bevy ECS loop, rollback netcode ring (`reelback-core`), or Total War–scale battlefield? Read the single-source [**Host Integration Best Practices**](docs/host-integration.md) for canonical frame order, `Kernel::new_shared` / `HtnPlanner::new_shared` `'static` ownership, joint Core + HTN commit barriers (`resolve_step_commit_outcome`), `krisix::reconcile` callback & delivery ledgers, hot-reload compatibility, and cross-machine desync diagnosis.

## Benchmarks

### Cross-ISA Executed Parity & 9-Digest Physical Relay (Wire v1)

Physical `KRISIXBN` + `KRISIXCP` + `KRISIXDL` (Wire v1, section `schema_version = 1`) packets emitted on `FieldLayoutSkew(0)` are transferred intact and decoded with `FieldLayoutSkew(7)`, checking all **9 full 32-byte BLAKE3 digests** (Core, Grid, Graph, EQS, FlowField, 3×HTN, Crowd) across tick 12 restore, tick 16 delta, and tick 66 replay (**27/27** state digests + 3 wire file hashes):

| Target | Executed Backends | 9-Digest Physical Relay | Frozen `KRISIXCP` v1 Prefix | Core Digest Prefix | Grid Digest Prefix |
| --- | --- | --- | --- | --- | --- |
| macOS `aarch64` | `Scalar4`, `Neon` | **27/27 matched** | `5a7b6992ba08ef3a` | `0bacdc645c5a3c8e` | `2c415f2366e432ec` |
| `wasm32-wasip1` (`wasmtime -W simd=y`) | `Scalar4`, `Wasm128` | **27/27 matched** | `5a7b6992ba08ef3a` | `0bacdc645c5a3c8e` | `2c415f2366e432ec` |
| Windows / Linux `x86_64` | `Scalar4`, `Sse2`, `Avx2` (8-lane) | *Verified in CI `relay-emit` / `relay-verify-native`* | `5a7b6992ba08ef3a` | `0bacdc645c5a3c8e` | `2c415f2366e432ec` |

### Core Kernel, Spatial, HTN & 50k Crowd Workloads

Measured in `--release` on Apple M4 (macOS `aarch64`, `v0.1.0` baseline with `verim 0.3`, `SimdMode::Auto -> Neon`, `DeterministicFpGuard` active). Every workload below sustains **0 hot-loop heap allocations**:

| Workload | Threads | Result | Highlights / Invariant |
| --- | ---: | --- | --- |
| **B1/B2**: `10,000` awake agents × 8 actions × 4 targets × 4 axes | 1T | **5.44 / 5.64 ms** *(p50/p99)* | `4.72 ms` w/ `optimize_scope_action_order`; `prepare 282 µs`; `Pruned == Exhaustive` |
| **B1/B2**: `10,000` awake agents multi-worker scaling | 1 / 2 / 4 / 8T | **5.33 / 3.07 / 2.02 / 1.84 ms** | `~4×` `run_batch` scaling at 8T; bit-exact across all worker counts |
| **B3/B4**: Sleep scalability (`active = 200`, `sleepers = 0..50k`) | 1T | **107 / 106 / 106 / 107 µs** | Flat `O(active)` scaling across 50,000 sleepers |
| **B5**: Mandatory-only overload (`10k` agents, `224` mandatory) | 1T | **22.8 µs** | Atomic fail-closed overload preservation |
| **B7**: Quota contention (`10k` contenders → `16`-slot pool) | 1T | **1.06 / 1.15 ms** *(p50/p99)* | Frozen occupancy cache + batched denials with aging fairness |
| **B8**: `256 × 256 × 4` open 2.5D grid diffusion | 1T | **300 / 319 µs** *(p50/p99)* | `~873 M cells/s`; `Auto (Neon) == Scalar4` bit-exact |
| **B11**: Bounded HTN (`32` planners × `64` work units/tick) | 1T | **11.3 / 12.0 µs** *(p50/p99)* | Slice-invariant flat undo stack, strict F+1 visibility |
| **B12/D5**: `256`-agent 5-subsystem 8-frame rollback burst | 1T | **4.53 / 4.63 ms** *(p50/p99)* | Joint capture `p99 = 376 µs`, restore `p99 = 409 µs`, 0-bit exact |
| **B13**: `256 × 256 × 2` (131,072-cell) 2.5D siege `FlowField` | 1T | **40.9 ms** solve / **8.4 µs** 1024-batch | Mid-slice Tile-CoW restore **`105.5 µs`** (673× faster via lazy digest) |
| **B14**: Total War crowd (`50,000` soldiers × 4 actions × 3 axes + `200` regiments) | 1T / 4T | **4.32 ms** / **2.87 ms** *(min)* | **57 ns/soldier** at 4T; capture **`2.4 µs`**, restore **`3.4 µs`**; 500 casualties **`125.8 µs`** (**0** CoW page copies) |

### Shootout (Real Third-Party Crates), Paired Monte Carlo Eval, Playtester & Soak

| Suite | Result | Baseline / Gate |
| --- | --- | --- |
| **Shootout Task A**: `10k` agents × 4 actions × 4 targets × 4 axes (`v0.3.0`, Neon) | IAUS `5.13 ms` / Kernel `9.08 ms` *(**0** tick allocs)* | `emergent 1.9.0` (`3.83 ms`, **100,000** tick allocs) & handwritten scalar (`364 µs`, `0` allocs); 100% exact `(ActionId, TargetKey)` parity + tie/veto/permutation checks |
| **Shootout Task B**: `256 × 256 × 4` masked grid diffusion + capture | `345 µs` sweep / **`2.38 µs`** capture *(0 alloc)* | Capture **8.2× faster** than `Vec::clone` (`19.4 µs`, 8 allocs); exact peak `3.04364` |
| **Shootout Task C**: `200×` backtracking HTN decompositions | **`0.12 / 0.21 µs`** *(0 alloc)* | **6.8× tighter p99** vs recursive `Vec`-cloning baseline (`0.17 / 1.42 µs`, 1,800 allocs) |
| **Shootout Task D**: `512` agents × `64` ticks reactive hierarchy (`StateScope` + IAUS) | **`54.3 / 150.1 µs`** *(**0** tick allocs)* | **2.4× faster p50** than `bonsai-bt 0.14.0` (`131.8 / 336.3 µs`, **292,864** tick allocs); 32,768/32,768 exact action, cooldown & outcome parity |
| **Paired Balance Eval** (`krisix_eval --pairs 500`, 1,000 2v2 matches) | **`+0.7800` delta** *(95% CI `[+0.7436, +0.8164]`)* | `lookahead_tt` `890-0-110` vs `greedy_1step` (`40,974` TT hits, `8,301` cutoffs, `0` incomplete); mirror self-play `paired_delta == 0.0` |
| **L5 Synthetic Playtester** (`playtester`) | **4/4 controls PASS, 4/4 mutants DETECTED** | Plus 3/3 starvation, livelock, and independent HTN fault-rewind oracle gates |
| **20k-Tick Churn Soak** (`soak20k`, 100 joint 8-frame rollbacks) | `3.17 µs` early → `2.17 µs` late *(0 alloc)* | Zero latency creep, zero page leaks (`max_pages = 16/16`, `retained = 0`), bit-exact |

[Qualification & workloads](bench/README.md) · [Shootout harness](shootout/README.md) · [Fuzz targets](fuzz/README.md)

## Workspace architecture

Six publishable crates ship together at **`v0.3.0`** in a strict dependency DAG of maximum depth **2** (enforced by [`ci/check_boundaries.py`](ci/check_boundaries.py)):

| Depth | Crate | Role | Runtime Mode | MSRV | `unsafe` |
| ---: | --- | --- | --- | ---: | --- |
| 0 | [`krisix`](crates/krisix) | Core identity (`GroupId`, `SlotKey::Group`, `CooldownGroupId`, 24 B `TargetKey::Positioned`), canonical scores, stateless SIMD IAUS & Top-K (`TopKSoftmax`, `TopKFallback`), `ActionWeightOverlay`, `DecisionSet` / `tick_agent`, 7-stage `Kernel`, dual-pool 8-mode `QuotaKeying`, `explain`, `reconcile`, hot-reload, snapshots, Wire v1 | `#![no_std]`, `default = []` | 1.88 | Forbidden |
| 1 | [`krisix-spatial`](crates/krisix-spatial) | 2.5D influence grids (per-layer diffusion, `clear_layer`, true zero-CoW static layers, `Cylinder` queries, typed stamps, Tile-CoW), weighted multi-goal `FlowField` + `shift_origin` + forward `reachable_from_into`, dynamic-weight CSR graphs (`reachable_from_into`), sliced & immediate EQS (`GridCylinder`) & ranked reservations | `#![no_std]`, `default = []` | 1.88 | Forbidden |
| 1 | [`krisix-htn`](crates/krisix-htn) | Bounded total-order HTN planner with flat undo stack, method executing monitors, `resolve_step_commit_outcome`, read-only `preview_plan_into`, `finish_slices`, `HtnTraceSink`, F+1 publication, and `HTN_PLANNER_SET` Wire v1 | `#![no_std]`, `default = []` | 1.88 | Forbidden |
| 1 | [`krisix-crowd`](crates/krisix-crowd) | 10k–50k cross-unit SIMD crowd AI (`1..=16` workers), split `alive_bits`/`sleep_bits` + 256-unit CoW pages, per-group cadence, `CrowdGroupWeightOverlay`, stable transitions, commander histograms, F+1 regiment orders | `#![no_std]`, `default = []` | 1.88 | Forbidden |
| 1 | [`krisix-search`](crates/krisix-search) | Non-recursive caller-buffered bounded Beam, Minimax/Alpha-Beta, and Expectimax (`ContinueActor`, `OpponentReply`, `Chance`), PV-safe deterministic TT (`tree_search_with_tt_into`), `ActorAction<A>` multi-actor seeding, fixed-point `SearchScore`, PV diagnostics, and `iaus` Top-K action seeding | `#![no_std]`, `default = []` | 1.88 | Forbidden |
| 2 | [`krisix-cook`](crates/krisix-cook) | Builders + optional `serde` `authoring::BundleDocument`, multi-diagnostics & static lints, `CookedBundle` Wire v1, 16-table `DEBUG_SYMBOLS`, hot-reload classifier, structural `diff_checkpoints` | `#![no_std]` + `default = ["std"]` | 1.88 | Forbidden |

The unpublished `krisix-oracle` crate sits outside the DAG and cross-checks all six published crates against seven independent zero-dependency pure-scalar reference models (`m1_ref`, `m2_ref`, `m3_ref`, `flow_ref`, `crowd_ref`, `reachability_ref`, `search_ref`).

## Cargo features

All five runtime crates default to `default = []` (pure `#![no_std]`, caller-owned slice buffers via `from_buffers`). Enable `alloc` for owned convenience constructors (`new_owned` / `new_shared`):

| Crate(s) | Feature | Default | Effect |
| --- | --- | --- | --- |
| `krisix`, `krisix-spatial`, `krisix-htn`, `krisix-crowd`, `krisix-search` | `alloc` | off | Owned constructors (`new_owned`, `new_shared`, owned search engines), owned snapshots/outputs, and owned Wire v1 decode helpers |
| `krisix`, `krisix-spatial`, `krisix-htn`, `krisix-crowd`, `krisix-search` | `std` | off | Implies `alloc` and forwards `verim/std` runtime AVX2 detection (runtimes stay `#![no_std]`) |
| `krisix-cook` | `std` | **on** | Includes `alloc` and forwards standard library support |
| `krisix-cook` | `alloc` | via `std` | Builders, diagnostics, `CookedBundle` codecs, debug symbols, and structural checkpoint diffing |
| `krisix-cook` | `spatial`, `htn`, `crowd` | off | Independently enable spatial, HTN, and crowd authoring, bundling, and structural diffing |
| `krisix-cook` | `serde` | off | Isolated `serde` declarative `authoring::*Document` DTOs plus `CookedBundle`, diagnostics, `DebugSymbolTable`, traces, and diff reports |

For WebAssembly, compile for `wasm32-unknown-unknown` with `-C target-feature=+simd128` when SIMD128 is available (without it, `Scalar4` yields bit-identical digests).

## Examples

| Example | Command | What it demonstrates |
| --- | --- | --- |
| [hello_kernel](crates/krisix/examples/hello_kernel.rs) | `cargo run -p krisix --features alloc --example hello_kernel` | Direct depth-0 `CompiledBrain::bind`, capacity-1 `QuotaPool`, `Auto` vs `Scalar4 Exhaustive` rollback parity |
| [spatial_flow_field](crates/krisix-spatial/examples/spatial_flow_field.rs) | `cargo run -p krisix-spatial --features alloc --example spatial_flow_field` | 2.5D danger grid + gradient, sliced multi-floor `FlowField` with portal, wall breach reroute, `shift_origin`/`set_origin`, and Tile-CoW rewind |
| [htn_tactical_plan](crates/krisix-htn/examples/htn_tactical_plan.rs) | `cargo run -p krisix-htn --features alloc --example htn_tactical_plan` | Compound HTN decomposition, method executing monitors, strict F+1 visibility, rejection isolation, `FeedbackKey` settlement, and rewind |
| [crowd_50k_regiments](crates/krisix-crowd/examples/crowd_50k_regiments.rs) | `cargo run -p krisix-crowd --features std --release --example crowd_50k_regiments` | 50,000-soldier `CrowdWorld`, F+1 regiment orders, `CrowdGroupCadence`, 1T == 4T worker parity, and 0-page-copy scattered casualties |
| [tactical_2ap_search](crates/krisix-search/examples/tactical_2ap_search.rs) | `cargo run -p krisix-search --features std --example tactical_2ap_search` | 2-AP tactical lookahead combining `ContinueActor` combos (`PourOil -> FireArrow`), 75%/25% `Chance` Expectimax, `OpponentReply` counter-threat avoidance, and PV breakdown |
| [cook_and_diff](crates/krisix-cook/examples/cook_and_diff.rs) | `cargo run -p krisix-cook --all-features --example cook_and_diff` | Multi-asset `BrainBuilder` + `CrowdConfigBuilder`, `diagnose_bundle`, `CookedBundle` round-trip, and structural `diff_checkpoints` |
| [authoring_and_hot_reload](crates/krisix-cook/examples/authoring_and_hot_reload.rs) | `cargo run -p krisix-cook --features serde --example authoring_and_hot_reload` | Declarative `BundleDocument::compile()`, `classify_bundle_compatibility`, and live `Kernel::try_hot_reload_brain` preserving slot state |
| [ecs_integration](sandbox/src/bin/ecs_integration.rs) | `cargo run --manifest-path sandbox/Cargo.toml --bin ecs_integration` | Full 4-subsystem host loop (Core + Grid + EQS + HTN), `krisix::reconcile`, `KRISIXCP` v1 checkpointing, and live BLAKE3 verification |

## Excluded verification & demo workspaces

Four standalone workspaces live outside the root `Cargo.lock` so benchmark, fuzzing, and browser dependencies never taint the six published crates:

- [`bench/`](bench): B1–B14 qualification runner (`krisix_bench`), 500-pair side-swapped Monte Carlo balance harness (`krisix_eval`), L5 synthetic playtester (`playtester`), 20,000-tick zero-alloc soak (`soak20k`), and cache-topology benchmark (`cache_topology`).
- [`shootout/`](shootout): Shared-judge comparisons against handwritten scalar Rust baselines and pinned third-party crates (`emergent = "=1.9.0"`, `bonsai-bt = "=0.14.0"`).
- [`fuzz/`](fuzz): Deterministic 5-harness corpus & mutation fuzzer for `KRISIXBN`, `KRISIXCP`, and `KRISIXDL` Wire v1, checkpoint diffing, and stateful kernel lifecycles.
- [`sandbox/`](sandbox): Bilingual (`EN / 简体中文`) interactive WASM32 SIMD128 browser sandbox, `ecs_integration` host binary, and `krisix_diff` checkpoint diff CLI.

## Known boundaries (`v0.3.0`)

- **Wire v1 layout refresh**: `v0.3.0` retains `version = 1` framing and `schema_version = 1` while refreshing pre-1.0 `CORE` and 16-table `DEBUG_SYMBOLS` layouts (dual-pool `QuotaBindings`, `SlotKey::Group` / `KRISIXDL` bit 7, `CooldownGroupId`, `TargetKey::Positioned` tag `4`, `QuotaKeying` tags `6`/`7`, and `GridCylinder` tag `3`); re-cook `v0.2.0` bundles and checkpoints on upgrade.
- **Delta bases**: `KRISIXDL` Core and Grid deltas require matching base digests; multi-subsystem relays carry full Graph, EQS, FlowField, HTN planner-set, and Crowd payloads alongside the two deltas.
- **Peer `KernelConfig` parity on restore**: Peers restoring `KRISIXCP` must bind the same `CompiledBrain` hash and matching `KernelConfig` / `MandatoryLimits` bounds for identical post-restore overload semantics.
- **External `shootout/` adapters**: `shootout/` pins and verifies `emergent = "=1.9.0"` (Task A) and `bonsai-bt = "=0.14.0"` (Task D); `Cranium`, `bevy_stigmergy`, `htn-rs`, `BehaviorTree.CPP`, and `dogoap` remain `Uncovered`.

## Documentation & contributing

- **Live WASM Sandbox**: [latias94.github.io/krisix](https://latias94.github.io/krisix/)
- **Host Integration Guide**: [English](docs/host-integration.md) · [简体中文](docs/host-integration.zh-CN.md)
- **Architecture & ADRs**: [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/adr/README.md](docs/adr/README.md)
- **Release History**: [CHANGELOG.md](CHANGELOG.md)
- **Verification Gates**: Run the full check matrix in [AGENTS.md](AGENTS.md) before opening a PR.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
