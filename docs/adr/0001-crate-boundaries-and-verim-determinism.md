# ADR-0001: Crate boundaries and verim determinism

- **Status**: Accepted
- **Date**: 2026-12-25

## Context & Decision Drivers

- A host needs to run the same brain on native workers and WebAssembly.
  A one-bit score difference can change the next action and every later tick.
- A game may need spatial queries, planning, both, or just the decision kernel.
  Each choice should leave the other runtime dependencies optional.
- Asset compilation and independent verification need richer dependencies
  than the code that advances a simulation.

## Decision Outcome

M0 fixes the dependency graph and numerical contract for four packages
that ship together at v0.1.0. Count depth in published workspace edges
along the longest path to the core. The maximum depth is two.

| Crate | Depth | Allowed internal dependencies | Responsibility |
| --- | --- | --- | --- |
| `krisix` | 0 | None | Decision contracts, framing, snapshots and traces |
| `krisix-spatial` | 1 | `krisix` | Fields, spatial queries and reservations |
| `krisix-htn` | 1 | `krisix` | Bounded decomposition and plan execution |
| `krisix-cook` | 2 | Core and either or both optional extensions | Asset validation and lowering |

The host projects spatial results into facts for HTN. Both extensions
submit work through core contracts and own their section schemas.
Core owns the common envelope. M0 framing stays experimental until M4.

All four crates set `#![forbid(unsafe_code)]`. The three runtime crates
also set `#![no_std]` and start with empty default features. Additive
`alloc` and `std` features support setup and integration. Steady ticks
use preallocated storage, including on capacity and rejection paths.

Hosts supply `WorldView` inputs and schedule workers. ECS adapters, Tokio,
Rayon and internal thread pools stay outside the runtime graph. Cook owns
asset parsing and optional Serde support. Runtime iteration uses stable
keys and explicit ordering in place of `HashMap` or `HashSet` traversal.

`krisix-oracle` stays unpublished (`publish = false`) and depends on the
packages it checks. Published crates have no dependency on the oracle.
`bench/`, `shootout/`, `fuzz/` and `sandbox/` are reserved for separate
workspaces with independent dependency resolution.

### Numerical contract

Each runtime crate depends directly on `verim` with default features off.
Use its deterministic math and SIMD dispatch across the five backends
`Scalar4`, `Sse2`, `Avx2`, `Neon` and `Wasm128`. Backend choice may
change throughput only. Preserve operation order and rounding points.

The host scopes a `DeterministicFpGuard` around simulation work on each
participating thread, including workers. The required environment is
`FTZ=0`, `DAZ=0` and `RNE` (round to nearest, ties to even). Restore the
host environment on scope exit. Apply software subnormal canonicalization
consistently across backends, independent of hardware flush controls.

At the `NormalizedScore` and `UtilityValue` boundaries, validate the domain
first, rejecting negative nonzero values, infinities and NaNs. Map both
signed zeros and accepted IEEE binary32 subnormals to `+0.0` in software.
Preserve every in-range normal value bit-for-bit, including `f32::MIN_POSITIVE`,
`1e-30` and `1e-20`, across all five backends.

Core always depends on pure `blake3` with default features off. Hash
canonical state in separate domains so every feature set can compare
stage digests. D1 requires bitwise parity across the five backends.
Report any unexercised instruction set as `Uncovered`.

## Consequences & Trade-offs

- **Gains**: A core-only host can replay and compare digests without an
  allocator. Extensions share one numerical policy and one commit point.
- **Costs**: Hosts must guard each worker and provide deterministic inputs.
  Release qualification needs machines that exercise each backend.

## Considered Options

- **Shallow graph with direct verim dependencies**: Selected because each
  extension can ship independently of its sibling under one math contract.
- **Private SIMD dispatcher**: Rejected because it duplicates backend
  selection and creates a second set of rounding rules to qualify.
- **HTN linked to spatial**: Rejected because host-projected facts already
  carry the required observations and keep planning usable on its own.
