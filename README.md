# Krisix

A pure-Rust, `#![no_std]`, `#![forbid(unsafe_code)]`, cross-ISA bit-exact deterministic game AI microkernel.

Krisix separates **decision arbitration** from the host game loop: the host owns world state, ECS storage, thread pools, rollback rings, and effect execution, while Krisix deterministically scores target-paired actions, resolves channel/resource conflicts and global quota leases, updates spatial influence fields and EQS queries, and advances bounded HTN plans through one atomic commit barrier.

## Key Guarantees

- **Zero `unsafe` & `#![no_std]` by default**: all four published crates use `#![forbid(unsafe_code)]`; the three runtime crates (`krisix`, `krisix-spatial`, `krisix-htn`) ship `#![no_std]` with `default = []`, caller-owned slice construction, and zero hot-loop heap allocations.
- **5/5 cross-ISA bit-exact SIMD parity**: mandatory `verim` arithmetic with software subnormal/signed-zero canonicalization and explicit `DeterministicFpGuard` produces bit-identical BLAKE3 canonical state digests and Wire v1 checkpoints across `Scalar4`, `Sse2`, `Avx2`, `Neon`, and `Wasm128`.
- **Single-commit 7-stage pipeline**: `plan_tick -> run_batch -> prepare_commit / publish_commit` guarantees worker-count and merge-order independence (`1..=16` workers), mandatory-before-optional admission, atomic rollback on failure, and `TraceOff == TraceOn`.
- **Joint atomic rollback & Tile-CoW snapshots**: hot snapshots recycle caller-owned memory with `O(1)` tile copy-on-write on 2.5D grids, and joint restore validates and prepares every participant before publishing any change.
- **Frozen Wire v1 (`KRISIXBN v1` & `KRISIXCP v1`)**: portable cooked brain bundles and cross-ISA simulation checkpoints with strict upfront DoS bounds, streaming BLAKE3 digest verification, and zero physical-layout leakage.

## Crate Architecture

Four crates ship together at `v0.1.0` with maximum dependency DAG depth 2:

| Depth | Crate | Runtime Mode | Responsibilities |
| --- | --- | --- | --- |
| 0 | [`krisix`](crates/krisix) | `#![no_std]`, `default = []` | Identity, canonical scores, target-paired IAUS SIMD scoring, hierarchical scopes, 7-stage `Kernel`, global `QuotaPool` leases, snapshots, Wire v1 codecs |
| 1 | [`krisix-spatial`](crates/krisix-spatial) | `#![no_std]`, `default = []` | Masked 2.5D chunked influence grids with SIMD Neumann diffusion and Tile-CoW snapshots, CSR tactical graphs, sliced F+1 EQS pool, Wire v1 sections |
| 1 | [`krisix-htn`](crates/krisix-htn) | `#![no_std]`, `default = []` | Bounded total-order HTN planner with flat undo stack, F+1 step publication, atomic plan continuation, Wire v1 sections |
| 2 | [`krisix-cook`](crates/krisix-cook) | `default = ["std"]` | Fluent `BrainBuilder` and `HtnDomainBuilder`, offline validation, lowering, `KRISIXBN v1` bundle cooking, optional `DebugSymbolTable` and `serde` |

See [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/adr/README.md](docs/adr/README.md) for the full design and architectural decision records.

## Quickstart

Add `krisix` (with `alloc` for owned buffers) and `krisix-cook` to your `Cargo.toml`:

```toml
[dependencies]
krisix = { version = "0.1.0", features = ["alloc"] }
krisix-cook = "0.1.0"
verim = "0.2"
```

Build a compiled brain, attach a read-only `WorldView`, and run a deterministic tick:

```rust
use krisix::{
    brain::{Aggregation, InputSource, ResponseCurve},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::UnhandledCompletionPolicy,
    pipeline::{BatchOutput, Kernel, KernelConfig},
    score::NormalizedScore,
    tick::Tick,
    world::{Candidate, CandidateBatch, NoopTrace, WorldView},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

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

fn main() -> Result<(), KrisixError> {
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
                ResponseCurve::Polynomial {
                    exponent: 2,
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    builder.scope_action(root, attack);
    let built = builder.build().expect("valid brain");

    let mut kernel = Kernel::new_owned(&built.brain, KernelConfig::uniform(64, 16))?;
    kernel.spawn_agent(AgentId(1), PhaseSlot(0))?;

    let mut batch = BatchOutput::new_owned(64, 64, false);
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

## Verification & Performance Snapshot

All numbers below were measured in `--release` on a single core of an Apple M4 (macOS `aarch64`, `SimdMode::Auto -> Neon`, `DeterministicFpGuard`), with cross-ISA parity independently executed across macOS `aarch64` (`Scalar4`, `Neon`), Windows `x86_64` (`Scalar4`, `Sse2`, `Avx2`), and `wasm32-wasip1` via `wasmtime -W simd=y` (`Scalar4`, `Wasm128`).

### Cross-ISA Parity (5/5 Executed SIMD Backends)

| Target | Executed Backends | Frozen `KRISIXCP v1` Wire Prefix | Core State Digest Prefix | Grid State Digest Prefix |
| --- | --- | --- | --- | --- |
| macOS `aarch64` | `Scalar4`, `Neon` | `024ef994172e0a78` | `deb3934fcc37f9d9` | `f8a64d1efb6de4e2` |
| Windows `x86_64` | `Scalar4`, `Sse2`, `Avx2` | `024ef994172e0a78` | `deb3934fcc37f9d9` | `f8a64d1efb6de4e2` |
| `wasm32-wasip1` (`wasmtime -W simd=y`) | `Scalar4`, `Wasm128` | `024ef994172e0a78` | `deb3934fcc37f9d9` | `f8a64d1efb6de4e2` |

### Selected Benchmarks & Qualification Gates (Apple M4, 1 Worker, `--release`)

| Workload | Result (p50 / p99) | Hot-Loop Allocs | Baseline / Gate |
| --- | --- | --- | --- |
| Shootout Task A: 10,000 agents × 4 actions × 4 targets × 4 axes (full 7-stage kernel) | `4.65 ms` / `4.87 ms` | `0` | 10,000/10,000 exact winners vs scalar judge |
| Shootout Task B: 256×256×4 masked influence diffusion + snapshot | `324 µs` sweep / `2.29 µs` capture | `0` | Capture 7.1× faster than `Vec::clone` (`16.3 µs`, 8 allocs); exact peak `3.04364` |
| Shootout Task C: 200× backtracking HTN decompositions | `0.08 µs` / `0.12 µs` | `0` | 2.1× faster p50, 10× tighter p99 vs recursive `Vec`-cloning baseline (1,800 allocs) |
| B3/B4 Sleep scalability (`active = 200`, `sleepers = 0 / 1,000 / 5,000`) | `268 µs` / `263 µs` / `274 µs` | `0` | Flat `O(active)` scaling (`1.02×` ratio) |
| B5 Mandatory-only overload (`1,000` agents, `optional = 0`, `128` mandatory) | `16.25 µs` | `0` | Atomic fail-closed overload preservation |
| L5 Synthetic Playtester (`playtester`) | 4/4 controls PASS, 4/4 mutants DETECTED | — | Plus 3/3 starvation, livelock, and HTN fault-rewind gates |
| 2,000-tick churn soak (`soak20k`) | `2.08 µs` early -> `1.96 µs` late | `0` | Zero latency creep, zero storage watermark drift |

## Excluded Verification & Demo Workspaces

Four standalone workspaces live outside the root Cargo lockfile so their dev/benchmark/browser dependencies never taint the four published crates:

- [`bench/`](bench): B1–B12 qualification runner (`krisix_bench`), L5 synthetic playtester (`playtester`), long-horizon zero-alloc soak (`soak20k`), and cache-topology benchmark (`cache_topology`).
- [`shootout/`](shootout): common-judge comparisons against handwritten scalar baselines.
- [`fuzz/`](fuzz): deterministic corpus & mutation harnesses for `KRISIXBN v1`, `KRISIXCP v1`, and stateful kernel lifecycles.
- [`sandbox/`](sandbox): browser WASM32 interactive demo (32-agent tactical squad & 10,000-agent RTS presets) with live canonical digest parity against native builds.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
