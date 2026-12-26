use super::digest::{hash_agent, hash_execution, hash_lease, hash_queues, state_digest};
use super::*;

// Reversible mixing spreads consecutive IDs and separates prefix bits from probe bits.
fn mix_key(mut key: u64, salt: u64) -> u64 {
    key ^= salt;
    key = (key ^ (key >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    key = (key ^ (key >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    key ^ (key >> 31)
}

// Split only overflowing hash prefixes. After 56 prefix bits a bucket can contain
// at most 256 distinct keys. Keep pending siblings on a fixed stack.
fn validate_counts(
    salt: u64,
    entries: impl Iterator<Item = (u64, u32)> + Clone,
) -> Result<(), KrisixError> {
    const CAP: usize = 512;
    const LIMIT: usize = CAP * 3 / 4;
    let mut pending = [(0u64, 0u64); 64];
    let mut len = 1;
    while len != 0 {
        len -= 1;
        let (prefix, mask) = pending[len];
        let mut keys = [0u64; CAP];
        let mut counts = [0u32; CAP];
        let mut distinct = 0;
        for (key, limit) in entries.clone() {
            let hash = mix_key(key, salt);
            if hash & mask != prefix {
                continue;
            }
            let mut index = hash as usize & (CAP - 1);
            while keys[index] != 0 && keys[index] != key {
                index = (index + 1) & (CAP - 1);
            }
            if keys[index] == 0 {
                if distinct == LIMIT {
                    let bit = 1u64 << (63 - mask.count_ones());
                    pending[len] = (prefix | bit, mask | bit);
                    pending[len + 1] = (prefix, mask | bit);
                    len += 2;
                    break;
                }
                keys[index] = key;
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
    /// allocating.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::CapacityExceeded`] if any slice inside `slot` is smaller than the
    /// live agent, lease, queue, or event counts.
    pub fn capture_snapshot(&self, slot: &mut KrisixSnapshot<'_>) -> Result<(), KrisixError> {
        let num_ch = usize::from(self.brain.num_channels());
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();

        if self.live_agents > slot.agents.len()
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

        for (dst, entry) in self.id_map[..self.live_agents].iter().enumerate() {
            let src = entry.idx.0 as usize;
            slot.agents[dst] = self.agents[src];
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
        slot.canonical_digest = self.canonical_digest();
        slot.capture_gen = slot.capture_gen.wrapping_add(1).max(1);
        slot.valid = true;
        Ok(())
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
            if l.key.slot.is_some() != pool_def.keyed_by_target_slot
                || pool_def.capacity == 0
                || l.expires_at < slot.min_next_tick
            {
                return Err(KrisixError::RestoreFailed);
            }
        }

        let num_ch = usize::from(self.brain.num_channels());
        let tr_defs = self.brain.transient_slots();
        let pe_defs = self.brain.persistent_slots();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();
        let mut matched_leases = 0usize;

        // Simultaneously verify all agent/channel/slot invariants AND recompute the exact
        // canonical BLAKE3 digest with zero allocation.
        let logical_config_hash = self.logical_config_hash();
        let mut h = state_digest(
            slot.brain_hash,
            logical_config_hash,
            slot.min_next_tick,
            slot.next_activation_id,
            slot.next_execution_id,
            slot.next_lease_id,
            slot.agent_count,
        );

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
            hash_agent(&mut h, a);

            for (k, def) in tr_defs.iter().enumerate() {
                let val = slot.transient_slots[i * tr_defs.len() + k];
                if !val.same_kind(def.initial) {
                    return Err(KrisixError::RestoreFailed);
                }
                val.hash_into(&mut h);
            }
            for (k, def) in pe_defs.iter().enumerate() {
                let val = slot.persistent_slots[i * pe_defs.len() + k];
                if !val.same_kind(def.initial) {
                    return Err(KrisixError::RestoreFailed);
                }
                val.hash_into(&mut h);
            }

            let mut used_resources = 0u32;
            for c in 0..num_ch {
                match slot.channels[i * num_ch + c] {
                    None => h.update(&[0]),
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

                        if let Some(pool) = def.quota_pool {
                            if exec.lease_id == 0 {
                                return Err(KrisixError::RestoreFailed);
                            }
                            let pool_def = &self.brain.quota_pools()[usize::from(pool.0)];
                            let Some(expected_key) = lease_key_for_proposal(
                                pool,
                                pool_def.keyed_by_target_slot,
                                exec.target,
                            ) else {
                                return Err(KrisixError::RestoreFailed);
                            };
                            let Ok(lpos) = slot.leases[..slot.lease_count]
                                .binary_search_by_key(&exec.lease_id, |l| l.lease_id)
                            else {
                                return Err(KrisixError::RestoreFailed);
                            };
                            let lease = slot.leases[lpos];
                            let max_lease_expires = Tick(slot.min_next_tick.0.saturating_sub(1))
                                .checked_add(def.quota_lease_ticks)
                                .unwrap_or(Tick(u64::MAX));
                            if lease.key != expected_key
                                || lease.owner != exec.feedback_key(a.id, ChannelId(c as u8))
                                || lease.expires_at > max_lease_expires
                            {
                                return Err(KrisixError::RestoreFailed);
                            }
                            matched_leases += 1;
                        } else if exec.lease_id != 0 {
                            return Err(KrisixError::RestoreFailed);
                        }

                        hash_execution(&mut h, exec);
                    }
                }
            }
            for &cd in &slot.cooldowns[i * ac_stride..(i + 1) * ac_stride] {
                h.update(&cd.0.to_le_bytes());
            }
            for &age in &slot.waiting_ages[i * qp_stride..(i + 1) * qp_stride] {
                h.update(&age.to_le_bytes());
            }
        }
        if matched_leases != slot.lease_count {
            return Err(KrisixError::RestoreFailed);
        }

        h.update(&(slot.lease_count as u64).to_le_bytes());
        for lease in &slot.leases[..slot.lease_count] {
            hash_lease(&mut h, lease);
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
                        || !delivery_matches
                        || eslot.key.activation.0 == 0
                        || eslot.key.activation.0 >= slot.next_activation_id
                        || eslot.key.execution.0 == 0
                        || eslot.key.execution.0 >= slot.next_execution_id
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
        hash_queues(
            &mut h,
            &slot.pending_feedback[..slot.pending_feedback_len],
            &slot.pending_events[..slot.pending_events_len],
            &slot.pending_invalidations[..slot.pending_invalidations_len],
            &slot.pending_ext_mandatory[..slot.pending_ext_mandatory_len],
            &slot.pending_external_proposals[..slot.pending_external_proposals_len],
            &slot.committed_events[..slot.committed_events_len],
        );
        if h.finalize() != slot.canonical_digest {
            return Err(KrisixError::RestoreFailed);
        }
        let salt = u64::from_le_bytes([
            slot.canonical_digest[0],
            slot.canonical_digest[1],
            slot.canonical_digest[2],
            slot.canonical_digest[3],
            slot.canonical_digest[4],
            slot.canonical_digest[5],
            slot.canonical_digest[6],
            slot.canonical_digest[7],
        ]);
        validate_counts(
            salt,
            slot.leases[..slot.lease_count].iter().map(|lease| {
                let key = lease.key;
                let packed =
                    (u64::from(key.pool.0) << 33) | key.slot.map_or(0, |s| u64::from(s.0) + 1);
                (
                    packed + 1,
                    self.brain.quota_pools()[usize::from(key.pool.0)].capacity,
                )
            }),
        )?;
        validate_counts(
            salt ^ 0x9e37_79b9_7f4a_7c15,
            slot.channels[..slot.agent_count * num_ch]
                .iter()
                .flatten()
                .map(|exec| (exec.execution_id.0, 1)),
        )?;

        Ok(PreparedRestore {
            slot,
            instance_id: self.instance_id,
            logical_config_hash,
            capture_gen: slot.capture_gen,
            brain_hash: slot.brain_hash,
            min_next_tick: slot.min_next_tick,
            agent_count: slot.agent_count,
            lease_count: slot.lease_count,
            canonical_digest: slot.canonical_digest,
        })
    }

    /// Infallible publish phase of atomic restore (ADR-0007): installs the exact snapshot borrowed
    /// by `prepared` and deterministically rebuilds all derived indexes (`id_map`, `SleepBitset`,
    /// `active_lease_slots`, and deadline heaps).
    ///
    /// # Panics
    ///
    /// Panics if `prepared` was created for a different [`Kernel`] instance or an incompatible
    /// snapshot generation.
    pub fn publish_restore(&mut self, prepared: PreparedRestore<'_, '_>) {
        let slot = prepared.slot;
        assert!(slot.valid, "invalid KrisixSnapshot");
        assert_eq!(prepared.instance_id, self.instance_id);
        assert_eq!(prepared.brain_hash, self.brain.hash());
        assert_eq!(prepared.logical_config_hash, self.logical_config_hash());
        assert_eq!(slot.max_leases as usize, self.config.max_leases);
        assert_eq!(slot.mandatory, self.config.mandatory);
        assert_eq!(prepared.capture_gen, slot.capture_gen);
        assert_eq!(prepared.brain_hash, slot.brain_hash);
        assert_eq!(prepared.agent_count, slot.agent_count);
        assert_eq!(prepared.lease_count, slot.lease_count);
        assert_eq!(prepared.canonical_digest, slot.canonical_digest);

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
                    exec.lease_slot = if exec.lease_id != 0 {
                        self.leases[..slot.lease_count]
                            .binary_search_by_key(&exec.lease_id, |l| l.lease_id)
                            .map(|pos| pos as u32)
                            .unwrap_or(NO_LEASE_SLOT)
                    } else {
                        NO_LEASE_SLOT
                    };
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
    pub fn restore_snapshot(&mut self, slot: &KrisixSnapshot<'_>) -> Result<(), KrisixError> {
        let prepared = self.prepare_restore(slot)?;
        self.publish_restore(prepared);
        Ok(())
    }
}

impl<'b, 's> SnapshotContract for Kernel<'b, 's> {
    type Snapshot = KrisixSnapshot<'s>;

    fn capture(&self, slot: &mut Self::Snapshot) -> Result<(), KrisixError> {
        self.capture_snapshot(slot)
    }

    fn restore(&mut self, slot: &Self::Snapshot) -> Result<(), KrisixError> {
        self.restore_snapshot(slot)
    }

    fn recycle(&mut self, slot: &mut Self::Snapshot) {
        slot.mark_recycled();
    }
}
