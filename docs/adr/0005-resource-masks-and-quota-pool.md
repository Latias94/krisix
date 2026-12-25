# ADR-0005: Resource masks and the global quota pool

- **Status**: Accepted
- **Date**: 2026-12-25

## Context & Decision Drivers

- Two channels on one agent can compete for the same hand. Two agents
  can compete for the same cover slot even with disjoint local resources.
- A worker can observe a free slot while another worker proposes taking
  it. A read alone cannot establish ownership.
- Repeated requests, cancellation and rollback must preserve capacity.
  Long waits and rapid exchanges of ownership can hide lack of progress.

## Decision Outcome

M0 defines two levels of arbitration for M1. Local resources belong to
one agent. Shared capacity belongs to a global fixed-capacity `QuotaPool`.
Both levels participate in the single commit from ADR-0003.

### Local ownership

Each proposal identifies its agent, channel and complete `ResourceMask`.
Treat the `u32` mask as an indivisible claim on that agent's resources.
Resolve channel occupancy and mask conflicts against retained executions
and earlier local winners in deterministic order.

Two compatible channels may proceed when their masks are disjoint.
If a request needs both hands and one is occupied, it acquires neither.
The same mask on a different agent describes separate resources.
A local win remains provisional until global arbitration succeeds.

### Shared ownership

Use one lease model for exclusive slots and interchangeable tokens.

| Request | Capacity | Invariant |
| --- | --- | --- |
| Exclusive cover slot | `capacity = 1` | At most one live holder for the slot |
| Shared job tokens | `capacity = N` | At most N live tokens in the pool |

Identify the pool by `PoolId` and a named slot by `SlotId` when needed.
Associate each live grant with its owning execution. Renewing the same
lease to the same absolute `expires_at` is idempotent. A renewal updates
the existing deadline and consumes no additional token.

At `now >= expires_at`, stage expiry before evaluating new proposals.
Use the deadline buckets in ADR-0004. Check the current owner and deadline
so stale expiry or release records cannot evict a replacement holder.
Cancellation and owner removal release the associated claims together.

### Ordered arbitration

1. Workers read frozen availability and output proposals only. They may
   discover the same vacancy independently.
2. Pass locally eligible proposals to one global resolver. Rank by the
   declared priority, break ties by greater waiting age, then use stable
   request identities to complete the order.
3. Evaluate each request against staged capacity, including prior grants
   in that order. A denial leaves the requester with no new mask, quota
   or execution from that proposal.
4. Publish grants, releases, age changes and execution transitions in one
   atomic commit. Restore ownership, deadlines and arbitration age together
   so replay after a tie selects the same holder.

B6 must exercise channel preemption. B7 must test contention among 10,000
workers. Check occupancy after every commit and compare winners under
reversed batch completion. Track churn and task completion separately
so a legal sequence of swaps cannot hide reservation livelock.

## Consequences & Trade-offs

- **Gains**: One lease lifecycle covers both exclusive and shared claims.
  Duplicate renewal and delayed release have explicit outcomes.
- **Costs**: Global ordering adds serial work. Fixed capacity requires
  sizing up front. Aging resolves ties but cannot guarantee progress
  against a continuous stream of higher-priority requests.

## Considered Options

- **Local masks and ordered global leases**: Selected because local
  conflicts can be resolved independently before shared capacity changes.
- **Worker-side find and claim**: Rejected because observation and grant
  can race, making ownership depend on scheduling.
- **Separate slot and token allocators**: Rejected because they would
  duplicate expiry, renewal and rollback rules.
