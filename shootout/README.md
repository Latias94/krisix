# Krisix Fair Shootout Harness

This isolated workspace implements task-specific comparisons governed by a single common
world-outcome judge per subtask (see `bench/README.md` and `docs/adr/0010-independent-oracles-and-qualification.md`).

## Rules

- Identical frozen fixtures, seeds, input sequences and work budgets for every adapter.
- Task B measures in-memory snapshots. The [fuzz workspace](../fuzz/README.md)
  checks portable Wire v1 checkpoints and deltas separately.
- Common independent world-outcome judge runs before timing is reported; failed adapters are
  excluded from speed rankings.
- Separate rankings per shared subtask:
  - **Task A**: 10,000-agent target-paired utility arbitration (`krisix` vs idiomatic handwritten Rust baseline).
  - **Task B**: `256 x 256 x 4` masked influence field diffusion & rollback snapshot (`krisix-spatial` Tile-CoW + `verim` SIMD vs idiomatic handwritten scalar grid baseline).
  - **Task C**: Bounded tactical HTN planning with backtracking (`krisix-htn` zero-alloc flat planner vs idiomatic allocating recursive Rust HTN baseline).
- External ecosystem crates (Cranium, bonsai-bt, bevy_stigmergy, emergent, htn-rs, BehaviorTree.CPP)
  are marked `Uncovered` until pinned in dedicated comparison adapters; no external numbers are fabricated.
