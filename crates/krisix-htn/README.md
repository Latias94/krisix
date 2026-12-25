# `krisix-htn`

Bounded `#![no_std]`, `#![forbid(unsafe_code)]` deterministic total-order Hierarchical Task Network (HTN) planner for [`krisix`](https://crates.io/crates/krisix).

## Highlights

- **Flat undo-stack backtracking** (`HtnPlanner`) with zero hot-loop heap allocations and explicit expansion, recursion-depth, and plan-length bounds.
- **Sliced F+1 execution**: heavy planning spans multiple ticks under fixed expansion budgets and publishes new plans atomically on the next frame boundary.
- **Atomic Kernel integration**: `StepCommitOutcome` binds explicit `FeedbackKey` settlement identity; rejected or cancelled in-flight steps preserve the active cursor and committed world facts without leaking speculative effects.
- **Wire v1 sections** for portable compiled domains, single-planner checkpoints, and multi-agent `HTN_PLANNER_SET` containers with zero-alloc entry views.

See the [workspace README](https://github.com/Latias94/krisix) and [Host Integration Guide](https://github.com/Latias94/krisix/blob/main/docs/host-integration.md) for full examples and integration contracts.

## License

Licensed under either of [MIT](https://github.com/Latias94/krisix/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/Latias94/krisix/blob/main/LICENSE-APACHE), at your option.
