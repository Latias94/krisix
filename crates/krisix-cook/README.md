# `krisix-cook`

Offline brain and HTN domain authoring, validation, lowering, and `KRISIXBN v1` asset cooking for [`krisix`](https://crates.io/crates/krisix).

## Highlights

- **Typed fluent builders**: `BrainBuilder` / `ActionDraft` for hierarchical IAUS brains and optional `HtnDomainBuilder` (`htn` feature) for bounded HTN domains.
- **Offline validation & lowering**: validates scope graphs, acyclic `Always` transitions, LUT tables, quota pools, and canonical score bounds before emitting runtime tables.
- **Frozen `KRISIXBN v1` bundler**: packages Core brains with optional Spatial grid configs (`spatial` feature), HTN domains (`htn` feature), and optional `DebugSymbolTable` sections.
- **Isolated authoring features**: `std` is enabled by default; `spatial`, `htn`, and `serde` are independently opt-in so runtime crates stay `#![no_std]` and serde-free.

See the [workspace README](https://github.com/Latias94/krisix) for quickstart code and asset bundle workflows.

## License

Licensed under either of [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
