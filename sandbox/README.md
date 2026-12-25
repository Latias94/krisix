# Krisix Interactive Sandbox & Host Integration Examples

This isolated workspace contains two deliverables outside the published crate graph (`ADR-0010 L7`):

1. **Browser WASM Interactive Demo & Trace Inspector** (`src/lib.rs` + `web/index.html`):
   - Compiles cleanly to `wasm32-unknown-unknown` with `+simd128` and zero JS-bundler toolchain required.
   - Supports both the **32-agent Tactical Squad** (exclusive cover claims + 2.5D influence grid + trace hydration)
     and the **10,000-unit RTS** scenario, exposing canonical BLAKE3 digests and step-by-step trace records.
   - Build WASM:
     `RUSTFLAGS="-C target-feature=+simd128" cargo build --manifest-path sandbox/Cargo.toml --target wasm32-unknown-unknown --release --lib`
2. **Minimal Single-Component `KrisixAgent` Host/ECS Integration** (`src/bin/ecs_integration.rs`):
   - Shows a zero-ECS-coupling single-component bridge (`struct KrisixAgent { id: AgentId, phase: PhaseSlot }`)
     driving `Kernel` + `ChunkedGridField` + `EqsPool` + `HtnPlanner` + `KRISIXBN v1` + `KRISIXCP v1` save/load +
     optional `DebugSymbolTable` trace hydration.
   - Run locally:
     `cargo run --manifest-path sandbox/Cargo.toml --bin ecs_integration`
