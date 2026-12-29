//! Optional host rollback bookkeeping. Keep these tables across restores and outside
//! simulation snapshots. The restore tick is the first tick that will be replayed.

use crate::{
    buf::MutBuf,
    prelude::{
        ActionFeedback, EffectDelivery, EffectId, FeedbackKey, IntentEvent, IntentSlot, Kernel,
        KrisixError, TaskStatus, Tick,
    },
};

/// Unique within the lifetime of one callback table.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegistrationId(pub u64);
/// Host branch generation, independent of simulation identity.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostBranchEpoch(pub u64);
/// A task callback's host identity and replayable destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallbackBinding {
    /// Stable handle retained by the callback.
    pub registration: RegistrationId,
    /// Tick that created the execution.
    pub origin_tick: Tick,
    /// Most recent surviving branch.
    pub epoch: HostBranchEpoch,
    /// Core execution destination.
    pub key: FeedbackKey,
}
/// Bounded registration table. Pass only the registration ID back from asynchronous work.
#[derive(Debug)]
pub struct CallbackEpochTable<'s> {
    entries: MutBuf<'s, Option<CallbackBinding>>,
    epoch: HostBranchEpoch,
    last: u64,
    len: usize,
}
impl<'s> CallbackEpochTable<'s> {
    /// Initialize an empty table, clearing any old entries.
    pub fn from_buffers(entries: &'s mut [Option<CallbackBinding>]) -> Self {
        entries.fill(None);
        Self::empty(MutBuf::borrowed(entries))
    }
    fn empty(entries: MutBuf<'s, Option<CallbackBinding>>) -> Self {
        Self {
            entries,
            epoch: HostBranchEpoch(0),
            last: 0,
            len: 0,
        }
    }
    /// Active host generation.
    pub const fn epoch(&self) -> HostBranchEpoch {
        self.epoch
    }
    /// Number of open registrations.
    pub const fn len(&self) -> usize {
        self.len
    }
    /// Whether the table has no registrations.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Fixed registration capacity.
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }
    /// Allocate a fresh handle even if an earlier branch used the same feedback key.
    pub fn register(
        &mut self,
        origin_tick: Tick,
        key: FeedbackKey,
    ) -> Result<CallbackBinding, KrisixError> {
        let dst = self
            .entries
            .get_mut(self.len)
            .ok_or(KrisixError::CapacityExceeded)?;
        self.last = self
            .last
            .checked_add(1)
            .ok_or(KrisixError::CapacityExceeded)?;
        let entry = CallbackBinding {
            registration: RegistrationId(self.last),
            origin_tick,
            epoch: self.epoch,
            key,
        };
        *dst = Some(entry);
        self.len += 1;
        Ok(entry)
    }
    /// Advance the branch and rebind only surviving pre-restore executions.
    pub fn on_restore(
        &mut self,
        restore_tick: Tick,
        is_live_at_restore: impl Fn(FeedbackKey) -> bool,
    ) -> Result<HostBranchEpoch, KrisixError> {
        let epoch = HostBranchEpoch(
            self.epoch
                .0
                .checked_add(1)
                .ok_or(KrisixError::CapacityExceeded)?,
        );
        let mut kept = 0;
        for i in 0..self.len {
            if let Some(mut entry) = self.entries[i]
                && entry.origin_tick < restore_tick
                && is_live_at_restore(entry.key)
            {
                entry.epoch = epoch;
                self.entries[kept] = Some(entry);
                kept += 1;
            }
        }
        self.entries[kept..self.len].fill(None);
        self.len = kept;
        self.epoch = epoch;
        Ok(epoch)
    }
    fn find(&self, id: RegistrationId) -> Option<usize> {
        self.entries[..self.len]
            .binary_search_by_key(&Some(id), |e| e.map(|b| b.registration))
            .ok()
    }
    /// Resolve a registration only if the current branch and live execution agree.
    pub fn validate_callback(
        &self,
        registration: RegistrationId,
        kernel: &Kernel<'_, '_>,
    ) -> Option<FeedbackKey> {
        let entry = self.entries[self.find(registration)?]?;
        (entry.epoch == self.epoch && kernel.validate_feedback(entry.key).is_ok())
            .then_some(entry.key)
    }
    /// Remove an open registration without reusing its ID.
    pub fn close(&mut self, registration: RegistrationId) -> bool {
        let Some(index) = self.find(registration) else {
            return false;
        };
        self.entries.copy_within(index + 1..self.len, index);
        self.len -= 1;
        self.entries[self.len] = None;
        true
    }
    /// Queue a valid callback. Terminal callbacks stay retryable on queue overload.
    pub fn admit_into(
        &mut self,
        registration: RegistrationId,
        status: TaskStatus,
        kernel: &mut Kernel<'_, '_>,
    ) -> Result<bool, KrisixError> {
        let Some(key) = self.validate_callback(registration, kernel) else {
            return Ok(false);
        };
        kernel.push_feedback(ActionFeedback { key, status })?;
        if status != TaskStatus::Running {
            self.close(registration);
        }
        Ok(true)
    }
}
#[cfg(feature = "alloc")]
impl CallbackEpochTable<'static> {
    /// Reserve the full table once.
    pub fn new_owned(capacity: usize) -> Self {
        Self::empty(MutBuf::owned_filled(capacity, None))
    }
}

/// Degraded behavior when the edge ledger fills.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeOverflowPolicy {
    /// Permit delivery and forget the oldest retained ID. Replay may fire it again.
    EvictOldest,
    /// Skip delivery until space is available.
    SuppressNew,
}
/// Delivered edge kept across replay.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LedgerEntry {
    /// Replay-stable identity.
    pub effect_id: EffectId,
    /// Origin tick.
    pub tick: Tick,
}
/// Pending effect to release at settlement.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DeferredEntry {
    /// Origin tick.
    pub tick: Tick,
    /// Committed intent.
    pub slot: IntentSlot,
}
/// Diagnostics for a single ingestion. Overflow never changes simulation state.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReconcileTickReport {
    /// New edges delivered.
    pub fired_edges: usize,
    /// Replay duplicates skipped.
    pub deduplicated_edges: usize,
    /// Old ledger IDs forgotten.
    pub evicted_edges: usize,
    /// New edges skipped due to capacity.
    pub suppressed_edges: usize,
    /// Effects queued for settlement.
    pub queued_deferred: usize,
    /// Effects dropped because the settlement queue was full.
    pub overflowed_deferred: usize,
}
/// Bounded effect history. Ingest committed events once per tick in publication order.
#[derive(Debug)]
pub struct EffectDeliveryReconciler<'s> {
    ledger: MutBuf<'s, LedgerEntry>,
    deferred: MutBuf<'s, DeferredEntry>,
    policy: EdgeOverflowPolicy,
    watermark: Option<Tick>,
    ledger_len: usize,
    deferred_len: usize,
    evicted: usize,
    suppressed: usize,
}
impl<'s> EffectDeliveryReconciler<'s> {
    /// Start empty using host-owned storage.
    pub fn from_buffers(
        ledger: &'s mut [LedgerEntry],
        deferred: &'s mut [DeferredEntry],
        overflow_policy: EdgeOverflowPolicy,
    ) -> Self {
        Self::empty(
            MutBuf::borrowed(ledger),
            MutBuf::borrowed(deferred),
            overflow_policy,
        )
    }
    fn empty(
        ledger: MutBuf<'s, LedgerEntry>,
        deferred: MutBuf<'s, DeferredEntry>,
        policy: EdgeOverflowPolicy,
    ) -> Self {
        Self {
            ledger,
            deferred,
            policy,
            watermark: None,
            ledger_len: 0,
            deferred_len: 0,
            evicted: 0,
            suppressed: 0,
        }
    }
    /// Deliver new edges and enqueue deferred effects only for ticks after settlement.
    /// Zero ledger capacity suppresses edges.
    pub fn ingest_tick(
        &mut self,
        tick: Tick,
        events: &[IntentEvent],
        mut on_fire_edge: impl FnMut(IntentSlot, EffectId),
    ) -> ReconcileTickReport {
        let mut report = ReconcileTickReport::default();
        if self.watermark.is_some_and(|w| tick <= w) {
            return report;
        }
        for &event in events {
            let IntentEvent::Enter(slot, delivery) = event else {
                continue;
            };
            match delivery {
                EffectDelivery::Continuous => {}
                EffectDelivery::DeduplicatedEdge { effect_id } => {
                    if self.ledger[..self.ledger_len]
                        .iter()
                        .any(|e| e.effect_id == effect_id)
                    {
                        report.deduplicated_edges += 1;
                        continue;
                    }
                    if self.ledger_len == self.ledger.len() {
                        if self.ledger.is_empty() || self.policy == EdgeOverflowPolicy::SuppressNew
                        {
                            report.suppressed_edges += 1;
                            continue;
                        }
                        self.ledger.copy_within(1..self.ledger_len, 0);
                        self.ledger_len -= 1;
                        report.evicted_edges += 1;
                    }
                    self.ledger[self.ledger_len] = LedgerEntry { tick, effect_id };
                    self.ledger_len += 1;
                    report.fired_edges += 1;
                    on_fire_edge(slot, effect_id);
                }
                EffectDelivery::DeferredUntilSettlement => {
                    if self.deferred_len == self.deferred.len() {
                        report.overflowed_deferred += 1;
                        continue;
                    }
                    let pos =
                        self.deferred[..self.deferred_len].partition_point(|e| e.tick <= tick);
                    self.deferred.copy_within(pos..self.deferred_len, pos + 1);
                    self.deferred[pos] = DeferredEntry { tick, slot };
                    self.deferred_len += 1;
                    report.queued_deferred += 1;
                }
            }
        }
        self.evicted = self.evicted.saturating_add(report.evicted_edges);
        self.suppressed = self.suppressed.saturating_add(report.suppressed_edges);
        report
    }
    /// `restore_tick` is the first tick to replay. Discard deferred effects from that tick onward.
    /// Delivered edge identities survive rollback until settlement. The inclusive
    /// [`Self::settled_watermark`] is irreversible. Replaying ticks at or below it
    /// neither fires edges nor queues deferred effects.
    pub fn on_rollback(&mut self, restore_tick: Tick) {
        self.deferred_len =
            self.deferred[..self.deferred_len].partition_point(|entry| entry.tick < restore_tick);
    }
    /// Release settled effects in tick and publication order and forget settled IDs.
    pub fn advance_settlement(
        &mut self,
        settled_tick: Tick,
        mut on_settled: impl FnMut(Tick, IntentSlot),
    ) -> Result<usize, KrisixError> {
        if self.watermark.is_some_and(|w| settled_tick < w) {
            return Err(KrisixError::InvalidInput);
        }
        let count = self.deferred[..self.deferred_len].partition_point(|e| e.tick <= settled_tick);
        for entry in &self.deferred[..count] {
            on_settled(entry.tick, entry.slot);
        }
        self.deferred.copy_within(count..self.deferred_len, 0);
        self.deferred_len -= count;
        let mut kept = 0;
        for i in 0..self.ledger_len {
            if self.ledger[i].tick > settled_tick {
                self.ledger[kept] = self.ledger[i];
                kept += 1;
            }
        }
        self.ledger_len = kept;
        self.watermark = Some(settled_tick);
        Ok(count)
    }
    /// Last confirmed tick.
    pub const fn settled_watermark(&self) -> Option<Tick> {
        self.watermark
    }
    /// Retained edge identities.
    pub const fn ledger_len(&self) -> usize {
        self.ledger_len
    }
    /// Pending settlement entries.
    pub const fn deferred_len(&self) -> usize {
        self.deferred_len
    }
    /// Cumulative ledger evictions.
    pub const fn total_evicted_edges(&self) -> usize {
        self.evicted
    }
    /// Cumulative capacity suppressions.
    pub const fn total_suppressed_edges(&self) -> usize {
        self.suppressed
    }
}
#[cfg(feature = "alloc")]
impl EffectDeliveryReconciler<'static> {
    /// Reserve both buffers once.
    pub fn new_owned(
        ledger_cap: usize,
        deferred_cap: usize,
        overflow_policy: EdgeOverflowPolicy,
    ) -> Self {
        Self::empty(
            MutBuf::owned_filled(ledger_cap, LedgerEntry::default()),
            MutBuf::owned_filled(deferred_cap, DeferredEntry::default()),
            overflow_policy,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settlement_skips_replayed_edges_through_the_watermark() {
        let mut ledger = [LedgerEntry::default(); 2];
        let mut effects = EffectDeliveryReconciler::from_buffers(
            &mut ledger,
            &mut [],
            EdgeOverflowPolicy::SuppressNew,
        );
        let edge = |id| {
            IntentEvent::Enter(
                IntentSlot::default(),
                EffectDelivery::DeduplicatedEdge {
                    effect_id: EffectId(id),
                },
            )
        };
        for t in [4, 5] {
            assert_eq!(
                effects
                    .ingest_tick(Tick(t), &[edge(t)], |_, _| {})
                    .fired_edges,
                1
            );
        }
        effects
            .advance_settlement(Tick(5), |_, _| panic!())
            .unwrap();
        effects.on_rollback(Tick(4));
        assert_eq!(effects.settled_watermark(), Some(Tick(5)));
        for t in [4, 5] {
            let report = effects.ingest_tick(Tick(t), &[edge(t)], |_, _| panic!());
            assert_eq!(report, ReconcileTickReport::default());
            assert_eq!(effects.ledger_len(), 0);
        }
        let mut fired = None;
        let report = effects.ingest_tick(Tick(6), &[edge(6)], |_, id| fired = Some(id));
        assert_eq!(fired, Some(EffectId(6)));
        assert_eq!(report.fired_edges, 1);
        assert_eq!(effects.ledger_len(), 1);
    }
}
