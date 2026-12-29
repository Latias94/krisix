# Krisix Interactive Sandbox & Host Integration Examples

This isolated workspace contains three deliverables outside the published crate graph (`ADR-0010 L7`):

1. **Bilingual (`EN / 简体中文`) Interactive Causal WASM SIMD128 Sandbox** (`src/lib.rs` + `src/siege_flow.rs` + `src/crowd_bench.rs` + `web/index.html`):
   - Compiles cleanly to `wasm32-unknown-unknown +simd128` with zero JS bundler or `wasm-bindgen`.
   - **Tab 1 — 12-Unit Tactical Squad (`krisix` + `krisix-spatial` + `krisix-cook`)**: patrolling Enemy Threat Drone stamps live danger into a masked 2.5D `ChunkedGridField` (zero wall leakage); all 12 units compete for 4 exclusive `QuotaPool` (`capacity = 1`) cover leases (`C1–C4`), retreat downhill when cover is full, fire orthogonal Channel 1 suppression tracers, and trigger 2-handed `EmergencyMed` (`ResourceMask(0b11)`) under critical danger spikes. Clicking any unit runs real read-only **`Kernel::explain_agent_scoring`** (live `final_utility`, `+hyst` bonus, and exact `DecisionDisposition` badges) alongside `Core` / `Intent` / `Grid` BLAKE3 digests, 6-tick Tile-CoW rollback & replay, Tick 12 cross-ISA parity, and side-by-side **10k Core RTS** vs **50k `CrowdWorld` SIMD128** (zero-page-copy casualties) benchmarks.
   - **Tab 2 — 2.5D Siege `FlowField` (`krisix-spatial`)**: interactive `16 × 16 × 2` multi-floor fortress with destructible curtain wall, mud terrain (`cost = 3`), directed 2.5D stairwell portals (`Ground ↔ Battlements`), weighted multi-goal routing, animated marchers following `sample_direction_smooth` across floors, and one-click `FlowFieldSnapshot` Tile-CoW rollback verification.
   - Build WASM:
     `RUSTFLAGS="-C target-feature=+simd128 --remap-path-prefix=$PWD=/krisix --remap-path-prefix=$HOME=/home" cargo build --manifest-path sandbox/Cargo.toml --target wasm32-unknown-unknown --release --lib`
2. **Minimal Single-Component `KrisixAgent` Host/ECS Integration** (`src/bin/ecs_integration.rs`):
   - Loads a Wire v1 `KRISIXBN` bundle with `decode_bundle` and hydrates traces with `DebugSymbolTable`.
   - Demonstrates joint Core + Spatial + HTN commit barriers with `krisix_htn::resolve_step_commit_outcome` and `FeedbackKey` settlement identity, all three `EffectDelivery` modes (`Continuous`, `DeduplicatedEdge` with an `EffectId` ledger, and `DeferredUntilSettlement`), and zero-copy `KRISIXCP v1` save/load with `SectionWriter::push_with`.
   - Run locally:
     `cargo run --manifest-path sandbox/Cargo.toml --bin ecs_integration`
3. **Structural Checkpoint Diff CLI (`krisix_diff`)** (`src/bin/krisix_diff.rs`):
   - Compares two `KRISIXCP v1` checkpoints structurally with optional `--bundle <path>` per-side `brain_hash`-verified symbol hydration, `--max-diffs`, and exit codes `0` (identical), `1` (different), `2` (error).
   - Run locally:
     `cargo run --manifest-path sandbox/Cargo.toml --bin krisix_diff -- left.krisixcp right.krisixcp`
