# `krisix`

Deterministic, `#![no_std]`, `#![forbid(unsafe_code)]` game AI decision microkernel and Wire v1 contracts.

## Highlights

- **Target-paired IAUS scoring** over mandatory `verim` horizontal SIMD (`Scalar4`, `Sse2`, `Avx2`, `Neon`, `Wasm128`) with software subnormal/signed-zero canonicalization, incumbent hysteresis, and exact upper-bound pruning.
- **Seven-stage single-commit pipeline** (`plan_tick -> run_batch -> prepare_commit / publish_commit`) with worker-count invariance, mandatory-before-optional admission, atomic `ResourceMask` conflict resolution, and ordered global `QuotaPool` leases.
- **Host-owned snapshots & Wire v1** (`KRISIXBN v1` cooked brains, `KRISIXCP v1` portable checkpoints, `KRISIXDL v1` sparse deltas) with borrowed `PreparedRestore<'a, 'snap>` tokens and canonical BLAKE3 digests independent of physical storage layout or host callback epochs.
- **Zero default features** (`default = []`): build purely `#![no_std]` with caller-provided buffers, or enable `alloc` / `std` for convenience owned constructors.

See the [workspace README](https://github.com/Latias94/krisix), [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md), and [architecture guide](https://github.com/Latias94/krisix/blob/main/ARCHITECTURE.md) for quickstart examples, extension crates (`krisix-spatial`, `krisix-htn`, `krisix-cook`), and cross-ISA parity details.

## License

Licensed under either of [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
