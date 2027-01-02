# Krisix qualification contract

This document defines the workloads, behavioral arenas, soak tests, cache
topology experiments, and evidence rules required to qualify Krisix `v0.1.0`.
The four excluded workspaces (`bench/`, `shootout/`, `fuzz/`, and `sandbox/`)
implement these harnesses outside the shipping graph and root lockfile. See
the root [README](../README.md) for current measured snapshots.

[ADR-0010](../docs/adr/0010-independent-oracles-and-qualification.md) defines
the seven verification layers and four release blockers.

## Evidence per run

- Pin the revision, fixture, seed, tick rate, input log, feature set, compiler,
  optimization flags, target, CPU, SIMD backend and actual worker count.
  Record the host probe implementation and floating-point configuration.
- Declare warmup, measured ticks, repetitions and timed region before the run.
  Preserve per-run samples. Report wall-time p50 and p99, work completed,
  allocation counts, capacity watermarks and the first divergent stage.
- Separate correctness, coverage and speed. A correctness failure blocks the
  result. Mark missing backend evidence `Uncovered` and disclose it in the
  release report. Establish timing baselines before setting regression limits.
- Measure normal ticks and rollback bursts separately. For an eight-frame
  burst, time one restore plus eight replay steps and eight captures as a
  single sample. Compute the p99 from whole bursts.

## B1–B14 behavior and throughput

Use identical frozen inputs for the reference and measured runs. Compare
committed outcomes before interpreting timings. Include arbitration and
commit in end-to-end tick costs. Report host probe cost separately.

| Gate | Workload | Required observations |
| --- | --- | --- |
| B1 | 10,000 awake agents, target-paired IAUS, 8 actions × 4 targets × 4 axes | Compare winners with exhaustive evaluation. Count pruned pairs and time the full tick. |
| B2 | 10,000-unit mixed RTS combat | Track target changes, missed opportunities, completed orders and wake latency. |
| B3 | 50,000 sleepers plus 200 active agents with leases | Count bucket and lease visits. Process due entries without scanning all sleepers or leases. |
| B4 | Hold 200 active agents and due work fixed, vary sleepers across 0, 5k, 20k and 50k | Plot p99 and visits against sleeper count. Investigate any full-population traversal. |
| B5 | 10,000 agents, `Optional = 0` burst with simultaneous deaths, events, feedback, due execution deadlines, expiring leases and mandatory EQS/HTN timeouts | Verify admission at the bound and atomic overload one item above it. Count lost or repeated work. |
| B6 | 32-agent squad with simultaneous channel preemption | Check exit order, execution identity and exclusive masks across channels. |
| B7 | 10,000 workers competing for scarce task quotas | Check capacity, idempotent renewal, wait time, lease turnover and completed jobs. |
| B8 | Open `256 × 256 × 4` field diffusion | Compare every sample with the scalar stencil and report time per sweep. |
| B9 | Masked `256 × 256 × 4` field, tile seams, portals and a sparse CSR graph | Check zero wall leakage, uniform-field gradients, rebasing and graph parity. |
| B10 | Concurrent sliced EQS, 64 queries × 256 candidates, 2,048 candidates per tick | Check eight ticks of static work, restart caps, deadline outcomes and Top-K revalidation under churn. |
| B11 | HTN deep chains, failed branches and cycles, 32 planners × 64 expansions per tick | Compare small domains with exhaustive search. Count undo depth, resumptions and bounded exits. |
| B12 | Full colony simulation with continuous disturbances and rollback | Track completed jobs, stranded leases, joint replay digests and rejected planner steps. |
| B13 | `256 × 256 × 2` 2.5D siege `FlowField` with rampart walls, mud weights, breachable gate and cross-floor ramp portals | Verify exact integer reverse-Dijkstra parity against `flow_ref`, F+1 visibility, slice-budget invariance, `sample_flow_batch` throughput and mid-slice Tile-CoW rollback restoration. |
| B14 | 50,000-soldier Total War crowd (`CrowdWorld`) + 200 Regiments (`Kernel`) + `256 × 256 × 4` Grid + `256 × 256` `FlowField` | Verify 1T vs 4T bit-exact parity, F+1 regiment order projection, 500 scattered casualties with **zero** `CrowdPage` CoW copies on retained snapshots, and microsecond CoW capture/restore. |

B5 reserves the full simultaneous bound from ADR-0004.

```text
MandatoryCapacity >= max_feedback + max_events_and_invalidations + max_due_deadlines + max_expiring_leases + max_extension_mandatory
```

Include sleeping agents. Charge each execution deadline, lease expiry and
mandatory extension timeout once in its own class. Verify that coalescing
wakes preserves every obligation. In B10, distinguish the last
completed slice from the first frame allowed to consume its result.

## D1–D11 determinism and recovery

Compare canonical BLAKE3 digests by fixture, logical step and stage. Retain
the first differing record and replay input. Exact parity requires zero
bit differences. A compilation check alone supplies no execution evidence.

| Gate | Protocol and acceptance |
| --- | --- |
| D1 | Run `Scalar4`, `Sse2`, `Avx2`, `Neon` and `Wasm128` on matching inputs. Require exact parity. Identify the backend chosen by automatic dispatch. |
| D2 | Sweep every worker count `1..=16`, reversed completion order and partial SIMD tails. Match the single-worker trajectory. |
| D3 | Run 10,000 ticks with a 16-slot history and nested 1–8 frame rewinds. Compare each replayed frame with the corrected input oracle. |
| D4 | Record snapshot bytes per slot, total ring bytes, dirty tiles and peak retained tiles. Verify declared storage bounds. |
| D5 | Report separate p99 values for capture, restore and a complete eight-frame burst using the D4 workload. |
| D6 | Increase cold state with fixed active and dirty sets. Plot Tile-CoW copied bytes and capture cost. Check that unchanged tiles remain shared. |
| D7 | After reservation, measure 1,000 steady ticks with `CountingAlloc`. Require zero allocations and reallocations in step, queries, capture and restore. |
| D8 | Repeat the zero-allocation check at pool exhaustion, ring wrap, failed plans and EQS restarts. Verify typed capacity errors and intact state. |
| D9 | Remove, recreate and reorder agents. Replay reused execution IDs across branches. Reject abandoned callbacks and accept rebound surviving callbacks once. |
| D10 | Require `TraceOff == On`, `Pruned == Exhaustive`, `Sliced == Full`, `Builder == BN` and `Direct == CP` at equivalent logical boundaries. |
| D11 | Run small models under Miri and fuzz all three Wire v1 envelopes (`KRISIXBN`, `KRISIXCP` and `KRISIXDL`). Inject failures into each participant's validation and preparation. Require intact state, feedback, leases and CoW free-page counts. |

For D10, compare completed sliced work at equal input revisions. Check F+1
visibility separately. For D11, run the [restore and mutation checks](../fuzz/README.md)
and retain malformed and historical fixtures,
including unaligned input, overlapping ranges and unknown required sections.

## Synthetic Playtester arenas

These four headless scenarios (implemented in `bench/src/bin/playtester.rs`)
use independent judges. Derive scores
from world events, occupancy and progress observed by the harness. Keep the
runtime's own utility scores out of the verdict.

| Arena | Deliberate mutation | Evidence the judge must detect |
| --- | --- | --- |
| Objective duel | Disable action-target hysteresis near a tie | Repeated target switches interrupt an otherwise finishable objective. |
| Colony job queue | Disable aging under sustained contention | A continuously eligible worker starves while later arrivals finish jobs. |
| RTS interception | Choose only the nearest target | A nearby decoy draws defenders away from an interceptable threat. |
| Tactical squad | Disable exclusive cover claims | Two live agents occupy the same single-capacity cover slot. |

Freeze seeds, opportunity windows, observation horizons and pass criteria
before comparing the healthy control with each single mutation. Replay each
pair on identical inputs. Require the control to pass and the judge to flag
the intended regression consistently across repeated runs. A crash or an
unrelated failure cannot count as detection. Retain a witness trace for each
verdict. An undetected mutant blocks release.

Run three additional checks across suitable arenas.

1. Sweep `PhaseSlot × period × event phase`. Count actionable windows missed
   and the longest wait to detect phase starvation.
2. Track repeated states without progress, lease turnover and completion
   rates on continuously feasible tasks to expose reservation livelock.
3. Inject rejection, cancellation and rewind at every HTN action. Compare
   facts, expected effects and method cursors with an independent planner
   rebuilt from committed facts.

## Paired tactical evaluation

Run `krisix_eval` from the repository root. The default Monte Carlo run plays
500 pairs (1,000 matches). Use `--quick` for 25 pairs or `--pairs N` to set
another count. `--json-out FILE` copies the stdout report to a file.

```sh
cargo run --manifest-path bench/Cargo.toml --locked --release --bin krisix_eval -- --pairs 500
cargo run --manifest-path bench/Cargo.toml --locked --release --bin krisix_eval -- --replay 1592591105 --leg 1
```

Two squads of two alternate turns on a mirrored two-floor grid. Side 0 acts
first. Each actor reserves a firing cell and an enemy for two AP. Action IDs
0–4 denote rifle, oil, fire, counterattack and healing. Fire hits 75% of the
time and ignites oil. Heat decays each turn. Elimination ends play, with
remaining squad HP deciding ties at the 24-turn limit.

`--policy-a lookahead_tt` searches IAUS candidates through both AP and the
defender's best reply. `--policy-b greedy_1step` takes the IAUS maximum each
AP. Both flags accept either policy. A plays side 0 in leg 0 and side 1 in
leg 1. Pair `i` uses `--seed` (default `0x5EED_0300`) plus `i` modulo 2^64.
BLAKE3 keys each event by pair seed, mirrored squad slot, round, event kind
and ordinal. Both sides share draws for corresponding events, even when
an earlier action changes or skips a roll.

Score A's wins, draws and losses as 1, 0.5 and 0. For `N` pairs, use
`d_i = s0 + s1 - 1` and `paired_delta = mean(d_i)`. The paired 95% interval
`ci95` is `paired_delta ± t(0.975, N−1) × se`, where `sd` uses divisor `N−1`
and `se = sd / sqrt(N)`. All three uncertainty fields are null for one pair.

JSON includes `a_wdl` and `b_wdl` in win/draw/loss order, side win rates,
`mean_turns`, incomplete searches, TT hits and cutoffs, and a BLAKE3 `digest`
over ordered leg outcomes and final states. `elapsed_ms` varies independently.
Pass any of the five or fewer `anomalies[].replay_args` after `--` to reproduce
that leg. Compare the final `digest` and the peak exchange's `state_digest`,
`played` actions, ranked IAUS `explain` axes and `pv` steps and chance branches.
A greedy actor's diagnostic PV is marked `counterfactual`.

## Long runs and failure reduction

`soak20k` runs 20,000 ticks of deterministic churn, including spawn and
removal, sleep and wake, lease expiry, field updates, sliced work and nested
rewinds. Compare the early [20%, 40%] and late [80%, 100%] windows at matched
load. Publish four drift curves and investigate sustained growth.

1. **Allocations** must remain at zero for reserved hot operations.
2. **Latency** tracks median and p99 tick and fixed-size query costs.
3. **Storage** tracks occupied slots, lease counts, retained tiles and
   snapshot bytes against configured bounds.
4. **Progress** tracks spurious wakes, wait times, lease churn and completed
   tasks per opportunity. Check for orphan claims and stalled cycles.

Extend state-machine generation to one million ticks nightly. Preserve the
seed and first failure. The `krisix-oracle` differential shrinker (`ddmin`)
reduces failing decision sequences while preserving the original
[failure class](../docs/adr/0010-independent-oracles-and-qualification.md).
Save a replayable JSON case and a Rust regression test.

## Cache topology

The `bench/src/bin/cache_topology.rs` protocol isolates layout effects on B8 and
B9. Record last-level cache (LLC) capacity, working-set bytes, alignment,
tile dimensions, row stride and actual buffer offsets for every sample.

| Condition | Preparation before each timed sample |
| --- | --- |
| Hot | Prime and immediately reuse the same field buffers. |
| Warm | Rotate through primed buffers that together fit in LLC but exceed private cache where possible. |
| Cold | Traverse a seeded randomized linked list spanning 2–4× LLC, touching every line before the measured sweep. |

Keep priming, eviction, input reset and digest checks outside the timer.
Record how LLC size was obtained and disclose unknown cache sizes. Sweep
added stride padding from `+0` through `+4096 B`, including both endpoints.
Record the increment and vary base skew independently. Hold logical data,
backend, iteration count and update order fixed. Repeat with randomized
sample order. Report p50, p99 and the worst-to-best ratio per condition.
Compare every layout with the scalar digest before attributing a slowdown
to cache-set conflicts. Include the unskewed baseline in every report.

## Fair comparisons

The `shootout/` workspace compares shared subtasks under an independent judge.
In `v0.1.0`, `shootout/` ships handwritten scalar Rust baselines for Tasks A–C;
third-party ecosystem adapters (Cranium, bonsai-bt, bevy_stigmergy, emergent,
htn-rs, BehaviorTree.CPP) remain `Uncovered` until pinned in a future milestone.
Pin each revision and publish adapters, compiler settings and feature
coverage. Use separate rankings for each shared subtask.

- Feed identical fixtures, seeds, inputs and work budgets to each adapter.
  Match worker limits and disclose setup, conversion and host query costs.
- Specify equivalent semantics and timing boundaries before collecting data.
  Mark unsupported tasks explicitly and leave them unranked.
- Use an independent judge. Publish failed cases and exclude incorrect
  results from performance rankings. Keep all repetitions in the report.
- Report performance alongside qualification evidence. The v0.1.0 decision
  also requires the four release blockers to be clear and all four published
  crates to compile independently in consumer projects.
