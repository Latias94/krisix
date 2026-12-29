# Krisix Interactive Sandbox & Host Integration Examples

This isolated workspace contains three deliverables outside the published crate graph (`ADR-0010 L7`):

1. **Bilingual (`EN / 简体中文`) Interactive Causal WASM SIMD128 Sandbox** (`src/lib.rs` + `web/index.html`):
   - Compiles cleanly to `wasm32-unknown-unknown +simd128` with zero JS bundler or `wasm-bindgen`.
   - Closed-loop **12-unit Tactical Squad**: a patrolling Enemy Threat Drone stamps live danger into a masked 2.5D `ChunkedGridField` (zero wall leakage); all 12 units sample live danger via `WorldView`, move smoothly across the map, compete for 4 exclusive `QuotaPool` (`capacity = 1`) cover leases (`C1–C4`), retreat downhill when cover is full, fire orthogonal Channel 1 suppression tracers, and trigger 2-handed `EmergencyMed` (`ResourceMask(0b11)`) under critical danger spikes.
   - Interactive controls: click units to inspect live IAUS scores & decision explanations, click open ground to drop threat flares, click cells to toggle zero-leakage walls, run a real **6-tick `KrisixSnapshot` + `GridSnapshot` (Tile-CoW) Rollback & Replay** proof, verify Tick 12 cross-ISA parity, and benchmark 10,000-unit RTS throughput.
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
