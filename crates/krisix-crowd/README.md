# `krisix-crowd`

Deterministic, `#![no_std]`, `#![forbid(unsafe_code)]` high-scale mass-crowd AI extension (`10,000–50,000+` soldiers/boids/regiment members) for [`krisix`](https://crates.io/crates/krisix).

## Highlights

- **Depth-1 isolation**: depends exclusively on `krisix` and `verim` (empty `default = []`, zero `HashMap`/`HashSet`, zero `unsafe`).
- **Full-width cross-unit `verim` SIMD**: evaluates contiguous `(archetype, group)` runs across `Scalar4`, `Sse2`, `Avx2`, `Neon`, and `Wasm128` using Core's shared stateless IAUS math primitives (`krisix::iaus`).
- **Split high-churn bitmaps + 256-unit CoW pages**: keeps `alive_bits` and `sleep_bits` separate from paged unit records with a versioned `slots_by_id` index so mass casualties and 8-frame rollback bursts stay deterministic and zero-allocation in the hot loop.
- **One-way F+1 regiment command projection**: pairs cleanly with `krisix::pipeline::Kernel` commanders (e.g., 200 regiments commanding 50,000 soldiers) via authoritative `CrowdGroupOrder` directives and frozen Wire v1 sections (`CROWD_CONFIG` / `CROWD_STATE`).

## License

Licensed under either of [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
