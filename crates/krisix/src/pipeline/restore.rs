use super::digest::{hash_agent, hash_execution, hash_lease, hash_queues, state_digest};
use super::*;

impl<'b, 's> Kernel<'b, 's> {
    /// Capture complete authoritative state into a preallocated [KrisixSnapshot] without allocating.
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
    /// `slot` until [Kernel::publish_restore] consumes it, preventing mismatched-slot publication.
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

        // Validate active leases FIRST (strictly ascending `lease_id`, valid pools/owners,
        // and exact per-`LeaseKey` capacity check using a stack bitset filter).
        let mut lease_key_bits = [0u64; 128];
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
            if l.key.slot.is_some() != pool_def.keyed_by_target_slot || pool_def.capacity == 0 {
                return Err(KrisixError::RestoreFailed);
            }
            let key_hash = u64::from(l.key.pool.0).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ l.key
                    .slot
                    .map_or(0, |s| u64::from(s.0).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            let bit = (key_hash as usize) & 8191;
            let word = bit >> 6;
            let mask = 1u64 << (bit & 63);
            if (lease_key_bits[word] & mask) != 0 {
                let mut seen = 0u32;
                for prev in &slot.leases[..i] {
                    if prev.key == l.key {
                        seen += 1;
                        if seen >= pool_def.capacity {
                            return Err(KrisixError::RestoreFailed);
                        }
                    }
                }
            } else {
                lease_key_bits[word] |= mask;
            }
        }

        let num_ch = usize::from(self.brain.num_channels());
        let tr_defs = self.brain.transient_slots();
        let pe_defs = self.brain.persistent_slots();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();
        let mut matched_leases = 0usize;
        let mut exec_id_bits = [0u64; 128];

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
            {
                return Err(KrisixError::RestoreFailed);
            }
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
                            || exec.resources != def.resources
                            || exec.priority != def.priority
                            || (used_resources & exec.resources.0) != 0
                            || exec.activation_id != a.activation_id
                            || exec.execution_id.0 == 0
                            || exec.execution_id.0 >= slot.next_execution_id
                            || def.targeted != (exec.target != TargetKey::None)
                        {
                            return Err(KrisixError::RestoreFailed);
                        }
                        used_resources |= exec.resources.0;

                        // Guarantee global `ExecutionId` uniqueness across all live executions.
                        let eid_hash = exec.execution_id.0.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        let bit = (eid_hash as usize) & 8191;
                        let word = bit >> 6;
                        let mask = 1u64 << (bit & 63);
                        if (exec_id_bits[word] & mask) != 0 {
                            for pi in 0..=i {
                                let pc_end = if pi == i { c } else { num_ch };
                                for pc in 0..pc_end {
                                    if let Some(prev_exec) = slot.channels[pi * num_ch + pc]
                                        && prev_exec.execution_id == exec.execution_id
                                    {
                                        return Err(KrisixError::RestoreFailed);
                                    }
                                }
                            }
                        } else {
                            exec_id_bits[word] |= mask;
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
                            if lease.key != expected_key
                                || lease.owner != exec.feedback_key(a.id, ChannelId(c as u8))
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

    /// Convenience single-participant restore (`prepare_restore` then `publish_restore`).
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
