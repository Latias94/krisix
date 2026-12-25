# Architecture decision records

These decisions define the v0.1.0 contracts. **Accepted** means the design
is agreed. Implementation and qualification proceed through M0–M5. The M0
wire framing remains experimental until the M4 freeze.

| ADR | Decision | Consult when changing |
| --- | --- | --- |
| [0001](0001-crate-boundaries-and-verim-determinism.md) | Crate boundaries and `verim` determinism | Runtime dependencies, SIMD or host floating-point setup |
| [0002](0002-identity-lifecycle-and-statescope.md) | Identity, lifecycle and `StateScope` | Re-entry, execution identity or channel completion |
| [0003](0003-single-commit-pipeline-and-target-paired-iaus.md) | Single commit and target-paired IAUS | Scoring, pruning, proposal order or intents |
| [0004](0004-scheduler-cadence-sleep-and-deadlines.md) | Scheduler cadence, sleep and deadlines | Mandatory capacity, wake timing or worker partitioning |
| [0005](0005-resource-masks-and-quota-pool.md) | Resource masks and quota pool | Claims, arbitration, renewal or expiry |
| [0006](0006-rollback-feedback-and-effect-delivery.md) | Rollback, feedback and effect delivery | Callback provenance, replay or settlement |
| [0007](0007-extension-transaction-and-restore.md) | Extension transactions and atomic restore | Result visibility, rejection or joint publication |
| [0008](0008-authoritative-state-and-wire-evolution.md) | Authoritative state and wire evolution | Digest coverage, snapshots, sections or compatibility |
| [0009](0009-bounded-work-and-progress-guarantees.md) | Bounded work and progress guarantees | Field updates, query restarts or planner limits |
| [0010](0010-independent-oracles-and-qualification.md) | Independent oracles and release qualification | Regression evidence, behavioral checks or release blockers |

See the [qualification contract](../../bench/README.md) for workload and
measurement details. To replace an accepted decision, add a numbered ADR
with `Supersedes: ADR-NNNN`, update the earlier status to `Superseded by
ADR-NNNN` and link the replacement here. Preserve the original rationale.
