use super::*;
use crate::tick::TickDelta;

// The last committed tick is the latest possible grant or renewal time.
pub(super) fn max_lease_expires(min_next_tick: Tick, quota_lease_ticks: TickDelta) -> Tick {
    Tick(min_next_tick.0.saturating_sub(1))
        .checked_add(quota_lease_ticks)
        .unwrap_or(Tick(u64::MAX))
}

// Reversible mixing spreads consecutive IDs and separates prefix bits from probe bits.
fn mix_key(mut key: u64, salt: u64) -> u64 {
    key ^= salt;
    key = (key ^ (key >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    key = (key ^ (key >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    key ^ (key >> 31)
}

// Hashes choose buckets only. Full keys determine identity, including after a collision.
pub(super) fn lease_hash(key: LeaseKey) -> u64 {
    let seed = mix_key(
        key.group.map_or(0, |g| u64::from(g.0) + 1),
        u64::from(key.pool.0),
    );
    match key.target {
        TargetKey::None => seed,
        TargetKey::Slot(id) => mix_key(u64::from(id.0), seed ^ 1),
        TargetKey::Entity(id) | TargetKey::Positioned { entity: id, .. } => mix_key(id, seed ^ 2),
        TargetKey::Cell(c) => mix_key(
            (u64::from(c.chunk_x as u32) << 32) | u64::from(c.chunk_y as u32),
            mix_key(
                (u64::from(c.floor) << 32) | (u64::from(c.local_x) << 16) | u64::from(c.local_y),
                seed ^ 3,
            ),
        ),
    }
}
pub(super) fn validate_counts<K: Copy + Eq>(
    hash_key: impl Fn(K) -> u64,
    entries: impl Iterator<Item = (K, u32)> + Clone,
) -> Result<(), KrisixError> {
    // Split overflowing prefixes depth-first. At most one sibling per hash bit
    // plus the current prefix is pending, including a fully colliding bucket.
    const CAP: usize = 512;
    const LIMIT: usize = CAP * 3 / 4;
    let mut pending = [(0u64, 0u64); 65];
    let mut len = 1;
    while len != 0 {
        len -= 1;
        let (prefix, mask) = pending[len];
        let mut keys = [None::<K>; CAP];
        let mut counts = [0u32; CAP];
        let mut distinct = 0;
        for (key, limit) in entries.clone() {
            let hash = hash_key(key);
            if hash & mask != prefix {
                continue;
            }
            let mut index = hash as usize & (CAP - 1);
            while keys[index].is_some() && keys[index] != Some(key) {
                index = (index + 1) & (CAP - 1);
            }
            if keys[index].is_none() {
                if distinct == LIMIT {
                    // A pathological bucket may exhaust all 64 hash bits.
                    if mask == u64::MAX {
                        for (k, max) in entries.clone().filter(|(k, _)| hash_key(*k) == prefix) {
                            if entries.clone().filter(|(other, _)| *other == k).count()
                                > max as usize
                            {
                                return Err(KrisixError::RestoreFailed);
                            }
                        }
                        break;
                    }
                    let bit = 1u64 << (63 - mask.count_ones());
                    pending[len] = (prefix | bit, mask | bit);
                    pending[len + 1] = (prefix, mask | bit);
                    len += 2;
                    break;
                }
                keys[index] = Some(key);
                distinct += 1;
            }
            if counts[index] == limit {
                return Err(KrisixError::RestoreFailed);
            }
            counts[index] += 1;
        }
    }
    Ok(())
}

impl<'b, 's> Kernel<'b, 's> {
    /// Capture complete authoritative state into a preallocated [`KrisixSnapshot`] without
    /// allocating or computing BLAKE3. Use [Self::capture_with_digest] for an eager digest.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::CapacityExceeded`] if any slice inside `slot` is smaller than the
    /// live agent, lease, queue, or event counts.
    pub fn capture(&self, slot: &mut KrisixSnapshot<'_>) -> Result<(), KrisixError> {
        let num_ch = usize::from(self.brain.num_channels());
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();

        let group_stride = self.brain.group_slots().len();
        let values = group_stride * self.live_groups;
        if self.live_groups > slot.group_ids.len()
            || values > slot.group_slots.len()
            || self.live_agents > slot.agents.len()
            || self.live_agents * num_ch > slot.channels.len()
            || self.live_agents * tr_stride > slot.transient_slots.len()
            || self.live_agents * pe_stride > slot.persistent_slots.len()
            || self.live_agents * ac_stride > slot.cooldowns.len()
            || self.live_agents * qp_stride > slot.waiting_ages.len()
            || self.live_leases > slot.leases.len()
            || self.pending_feedback_len > slot.pending_feedback.len()
            || self.pending_events_len > slot.pending_events.len()
            || self.pending_invalidations_len > slot.pending_invalidations.len()
            || self.pending_ext_mandatory_len > slot.pending_ext_mandatory.len()
            || self.pending_external_proposals_len > slot.pending_external_proposals.len()
            || self.committed_events_len > slot.committed_events.len()
        {
            return Err(KrisixError::CapacityExceeded);
        }

        slot.group_stride = group_stride;
        slot.group_count = self.live_groups;
        slot.group_ids[..self.live_groups].copy_from_slice(&self.group_ids[..self.live_groups]);
        slot.group_slots[..values].copy_from_slice(&self.group_slots[..values]);
        for (dst, entry) in self.id_map[..self.live_agents].iter().enumerate() {
            let src = entry.idx.0 as usize;
            slot.agents[dst] = self.agents[src];
            slot.agents[dst].group_row = NO_GROUP_ROW;
            slot.channels[dst * num_ch..(dst + 1) * num_ch]
                .copy_from_slice(&self.channels[src * num_ch..(src + 1) * num_ch]);
            if tr_stride > 0 {
                let tr_defs = self.brain.transient_slots();
                let src_base = src * tr_stride;
                let dst_base = dst * tr_stride;
                let cur_act = self.agents[src].activation_id;
                for k in 0..tr_stride {
                    let entry = self.transient_slots[src_base + k];
                    slot.transient_slots[dst_base + k] = if entry.stamp == cur_act {
                        entry.value
                    } else {
                        tr_defs[k].initial
                    };
                }
            }
            if pe_stride > 0 {
                slot.persistent_slots[dst * pe_stride..(dst + 1) * pe_stride].copy_from_slice(
                    &self.persistent_slots[src * pe_stride..(src + 1) * pe_stride],
                );
            }
            if ac_stride > 0 {
                slot.cooldowns[dst * ac_stride..(dst + 1) * ac_stride]
                    .copy_from_slice(&self.cooldowns[src * ac_stride..(src + 1) * ac_stride]);
            }
            if qp_stride > 0 {
                slot.waiting_ages[dst * qp_stride..(dst + 1) * qp_stride]
                    .copy_from_slice(&self.waiting_ages[src * qp_stride..(src + 1) * qp_stride]);
            }
        }

        // Capture active leases in canonical `lease_id ASC` order directly from `active_lease_slots`.
        for (dst, &lslot) in self.active_lease_slots[..self.live_leases]
            .iter()
            .enumerate()
        {
            slot.leases[dst] = self.leases[lslot as usize];
        }

        slot.pending_feedback[..self.pending_feedback_len]
            .copy_from_slice(&self.pending_feedback[..self.pending_feedback_len]);
        slot.pending_events[..self.pending_events_len]
            .copy_from_slice(&self.pending_events[..self.pending_events_len]);
        slot.pending_invalidations[..self.pending_invalidations_len]
            .copy_from_slice(&self.pending_invalidations[..self.pending_invalidations_len]);
        slot.pending_ext_mandatory[..self.pending_ext_mandatory_len]
            .copy_from_slice(&self.pending_ext_mandatory[..self.pending_ext_mandatory_len]);
        slot.pending_external_proposals[..self.pending_external_proposals_len].copy_from_slice(
            &self.pending_external_proposals[..self.pending_external_proposals_len],
        );
        slot.committed_events[..self.committed_events_len]
            .copy_from_slice(&self.committed_events[..self.committed_events_len]);

        slot.brain_hash = self.brain.hash();
        slot.max_leases = self.config.max_leases as u32;
        slot.mandatory = self.config.mandatory;
        slot.min_next_tick = self.min_next_tick;
        slot.next_activation_id = self.next_activation_id;
        slot.next_execution_id = self.next_execution_id;
        slot.next_lease_id = self.next_lease_id;
        slot.num_channels = self.brain.num_channels();
        slot.transient_stride = tr_stride;
        slot.persistent_stride = pe_stride;
        slot.cooldown_stride = ac_stride;
        slot.waiting_age_stride = qp_stride;
        slot.agent_count = self.live_agents;
        slot.lease_count = self.live_leases;
        slot.pending_feedback_len = self.pending_feedback_len;
        slot.pending_events_len = self.pending_events_len;
        slot.pending_invalidations_len = self.pending_invalidations_len;
        slot.pending_ext_mandatory_len = self.pending_ext_mandatory_len;
        slot.pending_external_proposals_len = self.pending_external_proposals_len;
        slot.committed_events_len = self.committed_events_len;
        slot.canonical_digest = None;
        slot.valid = true;
        Ok(())
    }

    /// Capture state and compute its canonical BLAKE3 digest. Plain capture skips hashing.
    pub fn capture_with_digest(&self, slot: &mut KrisixSnapshot<'_>) -> Result<(), KrisixError> {
        self.capture(slot)?;
        slot.canonical_digest = Some(self.canonical_digest());
        Ok(())
    }
    /// Validate without changing live state.
    pub fn validate_snapshot(&self, slot: &KrisixSnapshot<'_>) -> Result<(), KrisixError> {
        self.prepare_restore(slot).map(|_| ())
    }
    /// Validate phase of atomic restore (ADR-0007).
    ///
    /// Any error leaves live state and pending queues 100% untouched. The returned token borrows
    /// `slot` until [`Kernel::publish_restore`] consumes it, preventing mismatched-slot publication.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::RestoreFailed`] if `slot` is invalid, mismatched with this kernel's
    /// brain hash or [`KernelConfig`], violates internal invariants, or fails its canonical BLAKE3
    /// digest check.
    pub fn prepare_restore<'a, 'snap>(
        &self,
        slot: &'a KrisixSnapshot<'snap>,
    ) -> Result<PreparedRestore<'a, 'snap>, KrisixError> {
        if !slot.valid
            || slot.brain_hash != self.brain.hash()
            || slot.max_leases as usize != self.config.max_leases
            || slot.mandatory != self.config.mandatory
            || slot.next_activation_id == 0
            || slot.next_execution_id == 0
            || slot.next_lease_id == 0
            || slot.num_channels != self.brain.num_channels()
            || slot.transient_stride != self.brain.transient_slots().len()
            || slot.persistent_stride != self.brain.persistent_slots().len()
            || slot.cooldown_stride != self.brain.actions().len()
            || slot.waiting_age_stride != self.brain.quota_pools().len()
            || slot.group_stride != self.brain.group_slots().len()
            || slot.group_count > self.config.max_groups
            || slot.group_count > slot.group_ids.len()
            || slot.group_count * slot.group_stride > slot.group_slots.len()
            || !slot.group_ids[..slot.group_count].is_sorted_by(|a, b| a < b)
            || slot.group_slots[..slot.group_count * slot.group_stride]
                .iter()
                .zip(self.brain.group_slots().iter().cycle())
                .any(|(&v, d)| !d.initial.same_kind(v))
            || slot.agent_count > self.config.max_agents
            || slot.lease_count > self.leases.len()
            || slot.pending_feedback_len > self.pending_feedback.len()
            || slot.pending_events_len > self.pending_events.len()
            || slot.pending_invalidations_len > self.pending_invalidations.len()
            || slot
                .pending_events_len
                .saturating_add(slot.pending_invalidations_len)
                > self.config.mandatory.max_events_and_invalidations as usize
            || slot.pending_ext_mandatory_len > self.pending_ext_mandatory.len()
            || slot.pending_external_proposals_len > self.pending_external_proposals.len()
            || slot.committed_events_len > self.committed_events.len()
        {
            return Err(KrisixError::RestoreFailed);
        }

        // Check the lease order, owners and pool indexes before counting keys.
        for i in 0..slot.lease_count {
            let l = slot.leases[i];
            if !l.active
                || l.lease_id == 0
                || l.lease_id >= slot.next_lease_id
                || l.owner.channel.0 >= self.brain.num_channels()
                || l.owner.activation.0 == 0
                || l.owner.activation.0 >= slot.next_activation_id
                || l.owner.execution.0 == 0
                || l.owner.execution.0 >= slot.next_execution_id
            {
                return Err(KrisixError::RestoreFailed);
            }
            if i > 0 && l.lease_id <= slot.leases[i - 1].lease_id {
                return Err(KrisixError::RestoreFailed);
            }
            let Some(pool_def) = self.brain.quota_pools().get(usize::from(l.key.pool.0)) else {
                return Err(KrisixError::RestoreFailed);
            };
            if pool_def.capacity == 0 || l.expires_at < slot.min_next_tick {
                return Err(KrisixError::RestoreFailed);
            }
        }

        let num_ch = usize::from(self.brain.num_channels());
        let tr_defs = self.brain.transient_slots();
        let pe_defs = self.brain.persistent_slots();
        let mut matched_leases = 0usize;
        for i in 0..slot.agent_count {
            let a = slot.agents[i];
            if i > 0 && a.id <= slot.agents[i - 1].id {
                return Err(KrisixError::RestoreFailed);
            }
            if a.cadence_period == 0
                || usize::from(a.active_scope.0) >= self.brain.scopes().len()
                || a.activation_id.0 == 0
                || a.activation_id.0 >= slot.next_activation_id
                || (a.last_optional_tick != u64::MAX
                    && a.last_optional_tick >= slot.min_next_tick.0)
            {
                return Err(KrisixError::RestoreFailed);
            }
            let scope_actions = self.brain.scopes()[usize::from(a.active_scope.0)]
                .actions
                .slice(self.brain.scope_actions())
                .ok_or(KrisixError::RestoreFailed)?;

            for (k, def) in tr_defs.iter().enumerate() {
                let val = slot.transient_slots[i * tr_defs.len() + k];
                if !val.same_kind(def.initial) {
                    return Err(KrisixError::RestoreFailed);
                }
            }
            for (k, def) in pe_defs.iter().enumerate() {
                let val = slot.persistent_slots[i * pe_defs.len() + k];
                if !val.same_kind(def.initial) {
                    return Err(KrisixError::RestoreFailed);
                }
            }

            let mut used_resources = 0u32;
            for c in 0..num_ch {
                match slot.channels[i * num_ch + c] {
                    None => {}
                    Some(exec) => {
                        let Some(def) = self.brain.actions().get(usize::from(exec.action.0)) else {
                            return Err(KrisixError::RestoreFailed);
                        };
                        if usize::from(def.channel.0) != c
                            || !scope_actions.contains(&exec.action)
                            || exec.resources != def.resources
                            || exec.priority != def.priority
                            || (used_resources & exec.resources.0) != 0
                            || exec.activation_id != a.activation_id
                            || exec.execution_id.0 == 0
                            || exec.execution_id.0 >= slot.next_execution_id
                            || exec.started_tick >= slot.min_next_tick
                            || def.targeted != (exec.target != TargetKey::None)
                        {
                            return Err(KrisixError::RestoreFailed);
                        }
                        used_resources |= exec.resources.0;

                        let deadline = match def.max_duration_ticks {
                            Some(d) => {
                                let dl = exec
                                    .started_tick
                                    .checked_add(d)
                                    .ok_or(KrisixError::RestoreFailed)?;
                                if dl < slot.min_next_tick {
                                    return Err(KrisixError::RestoreFailed);
                                }
                                Some(dl)
                            }
                            None => None,
                        };
                        if exec.started_tick.checked_add(def.min_commit_ticks)
                            != Some(exec.commit_until)
                            || exec.deadline != deadline
                        {
                            return Err(KrisixError::RestoreFailed);
                        }

                        if exec.lease_ids[def.quota_bindings.len()..]
                            .iter()
                            .any(|&id| id != 0)
                            || (exec.lease_ids[1] != 0
                                && exec.lease_ids[0].checked_add(1) != Some(exec.lease_ids[1]))
                        {
                            return Err(KrisixError::RestoreFailed);
                        }
                        let mut expires = None;
                        for (j, pool) in def.quota_bindings.iter().enumerate() {
                            let id = exec.lease_ids[j];
                            if id == 0 {
                                return Err(KrisixError::RestoreFailed);
                            }
                            let pool_def = &self.brain.quota_pools()[usize::from(pool.0)];
                            let Some(expected_key) =
                                lease_key_for_proposal(pool, pool_def.keying, a.group, exec.target)
                            else {
                                return Err(KrisixError::RestoreFailed);
                            };
                            let Ok(lpos) = slot.leases[..slot.lease_count]
                                .binary_search_by_key(&id, |l| l.lease_id)
                            else {
                                return Err(KrisixError::RestoreFailed);
                            };
                            let lease = slot.leases[lpos];
                            if expires
                                .replace(lease.expires_at)
                                .is_some_and(|prev| prev != lease.expires_at)
                                || lease.key != expected_key
                                || lease.owner != exec.feedback_key(a.id, ChannelId(c as u8))
                                || lease.expires_at
                                    > max_lease_expires(slot.min_next_tick, def.quota_lease_ticks)
                            {
                                return Err(KrisixError::RestoreFailed);
                            }
                            matched_leases += 1;
                        }
                    }
                }
            }
        }
        if matched_leases != slot.lease_count {
            return Err(KrisixError::RestoreFailed);
        }

        for inv in &slot.pending_invalidations[..slot.pending_invalidations_len] {
            self.validate_invalidation(inv)
                .map_err(|_| KrisixError::RestoreFailed)?;
        }
        for prop in &slot.pending_external_proposals[..slot.pending_external_proposals_len] {
            self.validate_proposal_static(prop)
                .map_err(|_| KrisixError::RestoreFailed)?;
        }
        for ev in &slot.committed_events[..slot.committed_events_len] {
            match *ev {
                IntentEvent::Enter(eslot, delivery) => {
                    let Some(def) = self.brain.actions().get(usize::from(eslot.action.0)) else {
                        return Err(KrisixError::RestoreFailed);
                    };
                    let delivery_matches = matches!(
                        (def.delivery, delivery),
                        (ActionDeliveryPolicy::Continuous, EffectDelivery::Continuous)
                            | (
                                ActionDeliveryPolicy::DeduplicatedEdge,
                                EffectDelivery::DeduplicatedEdge { .. }
                            )
                            | (
                                ActionDeliveryPolicy::DeferredUntilSettlement,
                                EffectDelivery::DeferredUntilSettlement
                            )
                    );
                    if eslot.key.channel != def.channel
                        || eslot.resources != def.resources
                        || def.targeted != (eslot.target != TargetKey::None)
                        || def.quota_bindings.iter().any(|id| {
                            !self.brain.quota_pools()[usize::from(id.0)]
                                .keying
                                .accepts_target(eslot.target)
                        })
                        || !delivery_matches
                        || eslot.key.activation.0 == 0
                        || eslot.key.activation.0 >= slot.next_activation_id
                        || eslot.key.execution.0 == 0
                        || eslot.key.execution.0 >= slot.next_execution_id
                    {
                        return Err(KrisixError::RestoreFailed);
                    }
                    // Despawned agents may still have historical events in this stream.
                    let key = eslot.key;
                    if let Ok(i) =
                        slot.agents[..slot.agent_count].binary_search_by_key(&key.agent, |a| a.id)
                        && let Some(exec) = slot.channels[i * num_ch + usize::from(key.channel.0)]
                        && exec.feedback_key(key.agent, key.channel) == key
                        && (exec.intent_slot(key.agent, key.channel) != eslot
                            || self.delivery_for(
                                exec.started_tick,
                                slot.agents[i].active_scope,
                                eslot,
                            ) != delivery)
                    {
                        return Err(KrisixError::RestoreFailed);
                    }
                }
                IntentEvent::Exit(key, _) => {
                    if key.channel.0 >= self.brain.num_channels()
                        || key.activation.0 == 0
                        || key.activation.0 >= slot.next_activation_id
                        || key.execution.0 == 0
                        || key.execution.0 >= slot.next_execution_id
                    {
                        return Err(KrisixError::RestoreFailed);
                    }
                }
            }
        }
        if let Some(expected) = slot.canonical_digest
            && expected != slot.compute_canonical_digest()
        {
            return Err(KrisixError::RestoreFailed);
        }
        validate_counts(
            lease_hash,
            slot.leases[..slot.lease_count].iter().map(|l| {
                (
                    l.key,
                    self.brain.quota_pools()[usize::from(l.key.pool.0)].capacity,
                )
            }),
        )?;
        validate_counts(
            |id| mix_key(id, 0x9e37_79b9_7f4a_7c15),
            slot.channels[..slot.agent_count * num_ch]
                .iter()
                .flatten()
                .map(|exec| (exec.execution_id.0, 1)),
        )?;

        Ok(PreparedRestore {
            slot,
            instance_id: self.instance_id,
            mutation_epoch: self.mutation_epoch,
        })
    }

    /// Infallible publish phase of atomic restore (ADR-0007): installs the exact snapshot borrowed
    /// by `prepared` and deterministically rebuilds all derived indexes (`id_map`, `SleepBitset`,
    /// `active_lease_slots`, and deadline heaps).
    ///
    /// # Panics
    ///
    /// Panics if `prepared` was created for a different [`Kernel`] instance or if the kernel has
    /// changed since preparation.
    pub fn publish_restore(&mut self, prepared: PreparedRestore<'_, '_>) {
        let slot = prepared.slot;
        assert_eq!(prepared.instance_id, self.instance_id);
        assert_eq!(
            prepared.mutation_epoch, self.mutation_epoch,
            "kernel mutated after prepare_restore"
        );
        self.bump_epoch();
        let num_ch = usize::from(self.brain.num_channels());
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();

        self.min_next_tick = slot.min_next_tick;
        self.next_activation_id = slot.next_activation_id;
        self.next_execution_id = slot.next_execution_id;
        self.next_lease_id = slot.next_lease_id;
        self.live_agents = slot.agent_count;
        self.live_groups = slot.group_count;
        self.group_ids[..self.live_groups].copy_from_slice(&slot.group_ids[..self.live_groups]);
        let len = self.live_groups * slot.group_stride;
        self.group_slots[..len].copy_from_slice(&slot.group_slots[..len]);
        let cg = usize::from(self.brain.num_cooldown_groups());
        self.group_cooldowns[..self.live_agents * cg].fill(Tick(0));
        self.live_leases = slot.lease_count;
        self.planned_tick = None;

        self.sleep_bits.fill(0);
        self.exec_heap.clear(&mut self.exec_heap_pos);
        self.lease_heap.clear(&mut self.lease_heap_pos);
        for lease in &mut *self.leases {
            lease.active = false;
        }

        for i in 0..slot.lease_count {
            let lease = slot.leases[i];
            self.leases[i] = lease;
            self.active_lease_slots[i] = i as u32;
            let _ = self.lease_heap.upsert(
                &mut self.lease_heap_nodes,
                &mut self.lease_heap_pos,
                DeadlineEntry {
                    deadline: lease.expires_at,
                    handle: i as u32,
                    generation: lease.lease_id,
                },
            );
        }

        self.committed_slots_len = 0;
        for i in 0..slot.agent_count {
            let hdr = slot.agents[i];
            self.agents[i] = hdr;
            self.agents[i].group_row = self.group_row(hdr.group);
            self.id_map[i] = IdMapEntry {
                id: hdr.id,
                idx: AgentIdx(i as u32),
            };
            if hdr.sleeping {
                bitset_set(&mut self.sleep_bits, i, true);
            }
            for c in 0..num_ch {
                let flat = i * num_ch + c;
                let mut exec_opt = slot.channels[flat];
                if let Some(ref mut exec) = exec_opt {
                    exec.lease_slots = exec.lease_ids.map(|id| {
                        if id != 0 {
                            self.leases[..slot.lease_count]
                                .binary_search_by_key(&id, |l| l.lease_id)
                                .map(|pos| pos as u32)
                                .unwrap_or(NO_LEASE_SLOT)
                        } else {
                            NO_LEASE_SLOT
                        }
                    });
                    if let Some(dl) = exec.deadline {
                        let _ = self.exec_heap.upsert(
                            &mut self.exec_heap_nodes,
                            &mut self.exec_heap_pos,
                            DeadlineEntry {
                                deadline: dl,
                                handle: flat as u32,
                                generation: exec.execution_id.0,
                            },
                        );
                    }
                    self.committed_slots[self.committed_slots_len] =
                        exec.intent_slot(hdr.id, ChannelId(c as u8));
                    self.committed_slots_len += 1;
                }
                self.channels[flat] = exec_opt;
            }
            if tr_stride > 0 {
                let base = i * tr_stride;
                for k in 0..tr_stride {
                    self.transient_slots[base + k] = TransientSlotEntry {
                        stamp: hdr.activation_id,
                        value: slot.transient_slots[base + k],
                    };
                }
            }
            if pe_stride > 0 {
                self.persistent_slots[i * pe_stride..(i + 1) * pe_stride]
                    .copy_from_slice(&slot.persistent_slots[i * pe_stride..(i + 1) * pe_stride]);
            }
            if ac_stride > 0 {
                self.cooldowns[i * ac_stride..(i + 1) * ac_stride]
                    .copy_from_slice(&slot.cooldowns[i * ac_stride..(i + 1) * ac_stride]);
                if cg > 0 {
                    for (j, a) in self.brain.actions().iter().enumerate() {
                        if let Some(g) = a.cooldown_group {
                            let deadline = &mut self.group_cooldowns[i * cg + usize::from(g.0)];
                            *deadline = (*deadline).max(self.cooldowns[i * ac_stride + j]);
                        }
                    }
                }
            }
            if qp_stride > 0 {
                self.waiting_ages[i * qp_stride..(i + 1) * qp_stride]
                    .copy_from_slice(&slot.waiting_ages[i * qp_stride..(i + 1) * qp_stride]);
            }
        }

        self.pending_feedback_len = slot.pending_feedback_len;
        self.pending_feedback[..slot.pending_feedback_len]
            .copy_from_slice(&slot.pending_feedback[..slot.pending_feedback_len]);
        self.pending_events_len = slot.pending_events_len;
        self.pending_events[..slot.pending_events_len]
            .copy_from_slice(&slot.pending_events[..slot.pending_events_len]);
        self.pending_invalidations_len = slot.pending_invalidations_len;
        self.pending_invalidations[..slot.pending_invalidations_len]
            .copy_from_slice(&slot.pending_invalidations[..slot.pending_invalidations_len]);
        self.pending_ext_mandatory_len = slot.pending_ext_mandatory_len;
        self.pending_ext_mandatory[..slot.pending_ext_mandatory_len]
            .copy_from_slice(&slot.pending_ext_mandatory[..slot.pending_ext_mandatory_len]);
        self.pending_external_proposals_len = slot.pending_external_proposals_len;
        self.pending_external_proposals[..slot.pending_external_proposals_len].copy_from_slice(
            &slot.pending_external_proposals[..slot.pending_external_proposals_len],
        );

        self.committed_events_len = slot.committed_events_len;
        self.committed_events[..slot.committed_events_len]
            .copy_from_slice(&slot.committed_events[..slot.committed_events_len]);
    }

    /// Convenience single-participant restore ([`Kernel::prepare_restore`] then
    /// [`Kernel::publish_restore`]).
    ///
    /// # Errors
    ///
    /// Forwards [`KrisixError::RestoreFailed`] from [`Kernel::prepare_restore`] without mutating
    /// committed state.
    pub fn restore(&mut self, slot: &KrisixSnapshot<'_>) -> Result<(), KrisixError> {
        let prepared = self.prepare_restore(slot)?;
        self.publish_restore(prepared);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn count_table_checks_whole_keys_even_when_hash_prefixes_are_exhausted() {
        let entries = (0..390).map(|i| {
            (
                LeaseKey {
                    group: Some(GroupId(i)),
                    target: TargetKey::Entity(u64::MAX),
                    ..Default::default()
                },
                1,
            )
        });
        assert_eq!(validate_counts(|_| 0, entries.clone()), Ok(()));
        assert_eq!(
            validate_counts(|_| 0, entries.clone().chain(entries.take(1))),
            Err(KrisixError::RestoreFailed)
        );
    }
}
