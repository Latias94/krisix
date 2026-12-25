# ADR-0003: Single commit and target-paired IAUS

- **Status**: Accepted
- **Date**: 2026-12-25

## Context & Decision Drivers

- An action can be attractive against one target and infeasible against
  another. Choosing the action first loses that distinction.
- Two workers may prefer the same limited resource. Publishing either
  result early makes the outcome depend on completion order.
- Small changes in arithmetic order can flip a close decision. An
  optimization must preserve the winning pair and its lifecycle effects.

## Decision Outcome

M0 fixes the following stage order for the M1 kernel. A tick has one
publication point. Each stage before commit operates on frozen inputs
or staged changes that can be discarded together.

`TraceEvent` and `StageDigestEntry` use the same fixed `StageId` byte.
Reject codes outside `0..=6` when reading either representation.

| Code | StageId | Responsibility |
| --- | --- | --- |
| 0 | `FreezeValidate` | Freeze host observations and match feedback to live executions. |
| 1 | `MandatoryInvalidations` | Stage cancellations, expiries and releases before scoring. |
| 2 | `ReadOnlyProposals` | Evaluate eligible pairs in parallel against the same effective state. |
| 3 | `ChannelAndResourceArbitration` | Resolve channels and atomic `ResourceMask` claims per agent. |
| 4 | `GlobalQuotaArbitration` | Arbitrate surviving `QuotaPool` requests in deterministic order. |
| 5 | `AtomicCommit` | Publish accepted changes and consume handled feedback together. |
| 6 | `IntentPublication` | Expose committed pure-data intent slots and events for host delivery. |

`plan_tick` establishes the frozen view and admission budget. Each
`run_batch` writes proposals into its assigned storage. `commit_tick`
resolves conflicts and publishes once. Workers have no authority to
start executions, claim quotas or call the host to deliver effects.

A rejected proposal contributes no execution, lease or speculative plan
advance. A failed transaction leaves the prior state and pending feedback
intact. Extensions participate in this same transaction (ADR-0007).

### Pair scoring

Score each eligible `(ActionId, TargetKey)` as one IAUS candidate.
`TargetKey::None` represents an action without a target. Read all axes
for a pair from the same tick view. For example, distance to one enemy
and vulnerability of another cannot combine into a single attack score.

`WorldView::gather_candidates` returns target identities. Read each axis via
`read_input(agent, target, input)` with its own `InputKey`. Agent-only inputs
use `TargetKey::None` even when scoring a targeted action. Paired inputs use
the same concrete target for every axis. A `ProbeKind` selects the spatial
observation independently of the agent and target.

Use `NormalizedScore` for finite curve values in `[0, 1]`. Use
`UtilityValue` for finite nonnegative utility, including weighted values
above one. Reject NaN, infinity and out-of-domain values at the boundary.
Canonicalize either signed zero to `+0.0` before comparison and hashing.

Evaluate axes in fixed authored order. Use horizontal `verim` SIMD across
independent pairs, preserving that axis order in every lane. A partial
final vector must produce the same decisions as scalar evaluation.
Resolve ties with a total order over stable keys independent of lane,
dense position, candidate enumeration and worker completion order.

Apply hysteresis to the incumbent action **and** target. Switching from
one enemy to another with the same attack is a switch. An invalidated
pair loses incumbency before comparison.

### Safe pruning

Prune a partial evaluation only when a proven upper bound on its final
utility cannot beat the incumbent under the complete comparison rule.
Account for remaining axes, weights, rounding and hysteresis. At equality,
retain any pair that could still win the tie. Use exhaustive evaluation
when the bound is unknown.

Qualification compares pruned and exhaustive decisions against the
independent scalar interpreter, including exact ties, one-ULP gaps,
retargeting, invalidation and reversed batch completion.

## Consequences & Trade-offs

- **Gains**: The host sees a coherent action set. A trace can explain
  whether scoring, a local conflict or a global quota decided the result.
- **Costs**: Proposals need bounded scratch space. Global arbitration
  adds serial work and pruning requires a proof for each aggregation rule.

## Considered Options

- **Paired proposals with one commit**: Selected because eligibility,
  scoring, hysteresis and delivery all refer to the same target.
- **Choose action then target**: Rejected because the best action can
  depend on which target supplies its inputs.
- **Commit per worker**: Rejected because the first finisher could take
  a quota before a higher-ranked request becomes visible.
