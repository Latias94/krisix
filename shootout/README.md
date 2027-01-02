# Krisix Fair Shootout

This isolated workspace compares implementations on four different tasks under
[ADR-0013 §6](../docs/adr/0013-dual-pool-leases-group-blackboard-and-transposition-search.md)
and the [qualification contract](../bench/README.md). Each task checks its own
outcomes before printing timings. A failed assertion stops the run.

Run from the repository root with Rust 1.88 or newer.

```sh
cargo test --manifest-path shootout/Cargo.toml --locked
cargo run --manifest-path shootout/Cargo.toml --locked --release
```

Append `-- --samples` to the run command for JSON lines with task, adapter, tick, warmup, ns and alloc_delta.

Only this workspace depends on the two external adapters. The lockfile resolves
one copy of `verim 0.4.2`.

```toml
emergent = "=1.9.0"
bonsai-bt = { version = "=0.14.0", default-features = false }
```

## A. Target-paired utility arbitration

All four contenders evaluate the same 10,000 agents on tick 0 and ten timed ticks.
Each agent has four actions, four target slots per action and four axes per pair.
Multiply the squared inputs in axis order. A zero factor vetoes the pair. If all
pairs score zero, the result is no action.

| Contender | Work inside each sample |
| --- | --- |
| Handwritten Rust | Scalar products and selection, also used as the reference |
| Krisix stateless IAUS | `score_scope_top_k_into` with K = 1, automatic SIMD dispatch and pruning |
| Krisix full Kernel | `tick_all` including channel arbitration, lease expiry and grants, and intent lifecycle |
| emergent 1.9.0 | One reusable `Reasoner` with 16 states, each with four quadratic considerations, `EvaluatorProduct` and `NoTask` |

Compare utility scoring using the stateless line. The full Kernel exercises a
one-tick global lease with capacity for every agent. Expiry removes incumbent
preference before the next decision. The emergent adapter clears the previous
active state before each decision because a veto can leave it unchanged.
Its custom `ReasonerStateSelector` orders positive `f32` scores exactly, breaking
ties by ascending `(ActionId, TargetKey)` regardless of hash map iteration order.

The judge compares every complete winner pair and an ordered winner digest on
every tick. Separate fixtures check ties, partial and complete vetoes, and
permuted target enumeration. Tick 0 is excluded from timing and allocation totals.

## B. Influence diffusion and snapshot

Eight steps on a 256 × 256 × 4 field compare `krisix-spatial` SIMD sweeps and
Tile-CoW capture with a scalar double buffer and a cloned vector. The judge
checks the final peak cell with absolute error below `1e-5`. Capture measures
in-memory snapshots. The [fuzz workspace](../fuzz/README.md) covers portable
Wire v1 checkpoints and deltas.

## C. Bounded HTN backtracking

The flat `krisix-htn` planner and a recursive Rust planner that clones its state
run 200 plans with a failing first branch. The judge compares the complete final
plan's action IDs. Behavior trees are evaluated separately in D.

## D. Reactive hierarchical behavior

512 agents run for 64 ticks with staggered contact, attack openings and incoming
hits. A critical hit triggers a one-tick heal even during a committed attack or
when contact is lost simultaneously. Otherwise the agent patrols without contact
and chooses attack or guard in combat. An attack holds for at least three ticks
unless interrupted. Exiting on tick T allows another attack starting at T + 3.

- Krisix uses a parent StateScope emergency transition inherited by combat and
  patrol, one action channel, IAUS scoring, priorities, `min_commit` and cooldown.
- Each bonsai-bt agent owns a persistent `BT`. A `While` loop ticks a reactive
  `Select` with guarded `Sequence` branches. Action leaves return `Running` and the
  blackboard stores the current action and absolute hold and cooldown deadlines.

An independent countdown model judges all 32,768 agent-ticks per adapter. It
checks committed actions, attack holds, cooldowns and the resulting health, hit
count, blocks and patrol distance. The same frozen observations feed both trees
and the Kernel. The judge runs outside the timed sections.

## Reading the measurements

- Wall-clock p50 and p99 use sorted sample index `floor((n - 1) × p / 100)`.
  A and D measure one whole population tick per sample. Small sample counts
  make tail estimates coarse. Compare results on the same host and build.
- `CountingAlloc` counts allocation calls across the single-threaded runner.
  In A and D, `setup_allocs` covers adapter construction, including brain cooking,
  agent and batch storage, reasoner construction or per-agent trees. Both Krisix
  lines in A include the shared brain's construction cost. `tick_allocs` sums
  calls during all measured ticks. Fixture, judge, sample and output buffers
  allocated by the harness are excluded. B and C retain their combined loop counts.
- emergent collects scored states into a vector per decision. bonsai-bt can
  allocate while rebuilding reactive child cursors. Both costs are included.

**Uncovered** — Cranium, bevy_stigmergy, htn-rs, BehaviorTree.CPP, dogoap.
