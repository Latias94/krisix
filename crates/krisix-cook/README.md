# `krisix-cook`

Offline brain and HTN domain authoring, validation, lowering, and `KRISIXBN v1` asset cooking for [`krisix`](https://crates.io/crates/krisix).

## Highlights

- **Typed fluent builders**: `BrainBuilder` / `ActionDraft` for hierarchical IAUS brains and optional `HtnDomainBuilder` (`htn` feature) for bounded HTN domains.
- **Offline & cross-asset validation**: validates scope graphs, acyclic `Always` transitions, LUT tables, quota pools, canonical score bounds, and HTN action/target bindings before emitting runtime tables.
- **Frozen `KRISIXBN v1` bundler**: packages and single-pass decodes (`cook_bundle` / `decode_bundle`) Core brains with optional Spatial grid configs (`spatial` feature), HTN domains (`htn` feature), and optional `DebugSymbolTable` sections.
- **Structural checkpoint diffing & isolated features**: `krisix_cook::diff::diff_checkpoints` compares `KRISIXCP v1` checkpoints with bounded budgets and optional `DiffOptions::with_symbols_brain_hash`-verified symbol hydration; `std` is enabled by default while `spatial`, `htn`, and `serde` (covering `CookedBrain`, `DebugSymbolTable`, `HydratedTrace`, and diff reports) are independently opt-in so runtime crates stay `#![no_std]` and serde-free.

See the [workspace README](https://github.com/Latias94/krisix) and [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md) for quickstart code and asset bundle workflows.

## License

Licensed under either of [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
