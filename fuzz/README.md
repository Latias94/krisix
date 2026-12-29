# Krisix Wire v1 fuzz harnesses

Run the deterministic tests and mutation smoke runner from the repository root.

```sh
cargo test --manifest-path fuzz/Cargo.toml --release
cargo run --manifest-path fuzz/Cargo.toml --release -- --iters 1000
```

The runner checks publication of the valid seeds before mutating envelopes and
raw sections. The five harnesses cover Wire v1 assets (`KRISIXBN`), checkpoints
(`KRISIXCP`), deltas (`KRISIXDL`), checkpoint diffs and stateful lifecycle commands.

Checkpoint seeds include Core alone, Core with Grid, one `HTN_PLANNER`, one
`SPATIAL_FLOW_FIELD` and a full checkpoint with Core, Grid, Graph, EQS, two
planners in `HTN_PLANNER_SET`, FlowField and Crowd. The Core and Crowd snapshots
share a tick boundary. Delta seeds cover Core and Grid individually and together.

Each restore prepares all participants before publishing any of them. Success
must reproduce every target digest and preserve absent participants. The tests
retain snapshots, corrupt each section in turn and check that rejection leaves
all digests and Grid, FlowField and Crowd free-page counts unchanged. They then
retry the valid envelope on the same receivers.
