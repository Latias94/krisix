# Krisix Interactive Sandbox & Host Integration Examples

This isolated workspace contains two deliverables outside the published crate graph (`ADR-0010 L7`):

1. **Bilingual (`EN / 简体中文`) Browser WASM SIMD128 Interactive Sandbox & Trace Inspector** (`src/lib.rs` + `web/index.html`):
   - Compiles cleanly to `wasm32-unknown-unknown` with `+simd128` and zero JS bundler or `wasm-bindgen` toolchain required.
   - Renders a live HiDPI HTML5 Canvas of the **32-agent Tactical Squad** (masked `16×16` 2.5D influence diffusion around barricade walls, 4 exclusive cover slots `C1–C4`, and 32 agents competing for cover & suppression), alongside a real-time `DebugSymbolTable`-hydrated Trace Inspector, a **10,000-unit RTS** burst benchmark, and automatic Native-vs-WASM128 canonical BLAKE3 parity verification.
   - Build WASM:
     `RUSTFLAGS="-C target-feature=+simd128" cargo build --manifest-path sandbox/Cargo.toml --target wasm32-unknown-unknown --release --lib`
   - Serve locally: copy `krisix_sandbox.wasm` next to `sandbox/web/index.html` and run `python3 -m http.server`.
2. **Minimal Single-Component `KrisixAgent` Host/ECS Integration** (`src/bin/ecs_integration.rs`):
   - Demonstrates `decode_bundle`, `Kernel::prepared_verdict` joint Core + Spatial + HTN commit barriers, all three `EffectDelivery` modes (`Continuous`, `DeduplicatedEdge` `EffectId` ledger, `DeferredUntilSettlement`), zero-copy `SectionWriter::push_with` `KRISIXCP v1` save/load, and `DebugSymbolTable` trace hydration.
   - Run locally:
     `cargo run --manifest-path sandbox/Cargo.toml --bin ecs_integration`
