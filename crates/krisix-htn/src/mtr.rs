//! Strict static Method Traversal Record (MTR) lexicographic ordering & safe prefix pruning (ADR-0009).

use core::cmp::Ordering;

/// Strict lexicographic comparison of two static Method Traversal Records.
///
/// 1. Compare at the first index where `candidate[i] != incumbent[i]`.
/// 2. If one record is a strict prefix of the other, the shorter record is smaller (`Less`).
/// 3. Identical records return `Ordering::Equal` (no strict improvement).
#[inline]
pub fn compare_mtr(candidate: &[u16], incumbent: &[u16]) -> Ordering {
    let common = candidate.len().min(incumbent.len());
    for i in 0..common {
        match candidate[i].cmp(&incumbent[i]) {
            Ordering::Equal => {}
            non_eq => return non_eq,
        }
    }
    candidate.len().cmp(&incumbent.len())
}

/// Return `true` iff `candidate` is strictly preferred over `incumbent` (`candidate < incumbent`).
///
/// Equal MTRs return `false`, guaranteeing zero replanning thrash on ties (ADR-0009).
#[inline]
pub fn is_strictly_better_mtr(candidate: &[u16], incumbent: &[u16]) -> bool {
    compare_mtr(candidate, incumbent) == Ordering::Less
}

/// Strict improvement check for an incomplete `PausePlan` prefix against an incumbent MTR.
///
/// Unlike a completed plan, a `PausePlan` prefix has NOT finished decomposing yet, so matching
/// a shorter prefix of a longer incumbent (`[1]` vs `[1, 0]`) must NOT claim strict improvement
/// (preventing infinite `PausePlan` replanning thrash). Requires an explicit strictly smaller
/// method index `candidate[i] < incumbent[i]` before any divergence.
#[inline]
pub fn is_strictly_better_mtr_for_pause(candidate: &[u16], incumbent: &[u16]) -> bool {
    let common = candidate.len().min(incumbent.len());
    for i in 0..common {
        match candidate[i].cmp(&incumbent[i]) {
            Ordering::Less => return true,
            Ordering::Greater => return false,
            Ordering::Equal => {}
        }
    }
    false
}

/// Return `true` iff NO possible extension of `prefix` can ever be strictly `< incumbent`.
///
/// Mathematically exact safe pruning condition for replanning:
/// - If at the first mismatch `prefix[i] > incumbent[i]`, every extension is `> incumbent`.
/// - If at the first mismatch `prefix[i] < incumbent[i]`, every extension is `< incumbent` (`false`).
/// - If `prefix` agrees with `incumbent` on all `common` indices:
///   - When `prefix.len() >= incumbent.len()`, any extension has length `>= incumbent.len()` and
///     matches `incumbent`, so it can only be `Equal` or `Greater` (never `Less`) -> prune (`true`).
///   - When `prefix.len() < incumbent.len()`, `prefix` itself or a lower branch can still be `Less` -> keep (`false`).
#[inline]
pub fn mtr_prefix_cannot_beat(prefix: &[u16], incumbent: &[u16]) -> bool {
    let common = prefix.len().min(incumbent.len());
    for i in 0..common {
        match prefix[i].cmp(&incumbent[i]) {
            Ordering::Less => return false,
            Ordering::Greater => return true,
            Ordering::Equal => {}
        }
    }
    prefix.len() >= incumbent.len()
}
