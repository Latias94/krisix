use super::*;

impl<'b, 's> Kernel<'b, 's> {
    /// Clear all queued external action proposals (for recovery after a rejected prepare).
    pub fn clear_pending_external_proposals(&mut self) {
        self.pending_external_proposals_len = 0;
        self.frozen_external_proposals_len = 0;
        self.prepare_gen = self.prepare_gen.wrapping_add(1);
    }

    /// Spawn a new live agent with stable `id` and `phase_slot`.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `id` is already live, or
    /// [`KrisixError::CapacityExceeded`] if `max_agents` is reached.
    pub fn spawn_agent(&mut self, id: AgentId, phase_slot: PhaseSlot) -> Result<(), KrisixError> {
        self.spawn_agent_with_cadence(id, phase_slot, self.brain.default_cadence_period())
    }

    /// Spawn a new live agent with an explicit positive cadence period.
    ///
    /// Fail-closed: duplicate IDs or full capacity leave `next_activation_id` and state intact.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `cadence_period == 0` or `id` is already live,
    /// or [`KrisixError::CapacityExceeded`] if `max_agents` is reached or activation IDs wrap.
    pub fn spawn_agent_with_cadence(
        &mut self,
        id: AgentId,
        phase_slot: PhaseSlot,
        cadence_period: u32,
    ) -> Result<(), KrisixError> {
        if cadence_period == 0 {
            return Err(KrisixError::InvalidInput);
        }
        if self.live_agents >= self.config.max_agents {
            return Err(KrisixError::CapacityExceeded);
        }
        let next_act = self
            .next_activation_id
            .checked_add(1)
            .ok_or(KrisixError::CapacityExceeded)?;
        let activation = ActivationId(self.next_activation_id);
        let dense = self.live_agents;
        let new_len = id_map_insert(
            &mut self.id_map,
            self.live_agents,
            id,
            AgentIdx(dense as u32),
        )?;
        self.live_agents = new_len;
        self.next_activation_id = next_act;

        self.agents[dense] = AgentHeader {
            id,
            phase_slot,
            cadence_period,
            active_scope: self.brain.root_scope(),
            activation_id: activation,
            last_optional_tick: u64::MAX,
            sleeping: false,
        };
        bitset_set(&mut self.sleep_bits, dense, false);

        let ch = usize::from(self.brain.num_channels());
        for c in 0..ch {
            let flat = dense * ch + c;
            self.channels[flat] = None;
            self.exec_heap.remove(
                &mut self.exec_heap_nodes,
                &mut self.exec_heap_pos,
                flat as u32,
            );
        }

        let tr = self.brain.transient_slots().len();
        for (i, def) in self.brain.transient_slots().iter().enumerate() {
            self.transient_slots[dense * tr + i] = TransientSlotEntry {
                stamp: ActivationId(0),
                value: def.initial,
            };
        }

        let pe = self.brain.persistent_slots().len();
        for (i, def) in self.brain.persistent_slots().iter().enumerate() {
            self.persistent_slots[dense * pe + i] = def.initial;
        }

        let ac = self.brain.actions().len();
        self.cooldowns[dense * ac..(dense + 1) * ac].fill(Tick(0));

        let qp = self.brain.quota_pools().len();
        self.waiting_ages[dense * qp..(dense + 1) * qp].fill(0);

        self.planned_tick = None;
        Ok(())
    }

    /// Despawn `id` using dense `swap_remove`, releasing all executions and quota leases
    /// while preserving the relocated agent's `PhaseSlot`, cadence, and state (ADR-0002).
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `id` is not currently live.
    pub fn despawn_agent(&mut self, id: AgentId) -> Result<(), KrisixError> {
        let Some(idx) = id_map_find(&self.id_map[..self.live_agents], id) else {
            return Err(KrisixError::InvalidInput);
        };
        let dense = idx.0 as usize;
        let last = self.live_agents - 1;
        let ch = usize::from(self.brain.num_channels());

        // Release all live executions, deadlines, and verified quota leases of the removed agent.
        for c in 0..ch {
            let flat = dense * ch + c;
            if let Some(exec) = self.channels[flat].take() {
                self.exec_heap.remove(
                    &mut self.exec_heap_nodes,
                    &mut self.exec_heap_pos,
                    flat as u32,
                );
                self.release_lease_if_matching(exec.lease_slot, exec.lease_id);
            }
        }

        let moved = if dense != last {
            let moved_id = self.agents[last].id;
            self.agents[dense] = self.agents[last];
            let moved_sleeping = bitset_get(&self.sleep_bits, last);
            bitset_set(&mut self.sleep_bits, dense, moved_sleeping);
            bitset_set(&mut self.sleep_bits, last, false);

            // Relocate channels and re-index execution deadline handles from `last` -> `dense`.
            for c in 0..ch {
                let src_flat = last * ch + c;
                let dst_flat = dense * ch + c;
                let moved_exec = self.channels[src_flat].take();
                self.exec_heap.remove(
                    &mut self.exec_heap_nodes,
                    &mut self.exec_heap_pos,
                    src_flat as u32,
                );
                self.channels[dst_flat] = moved_exec;
                if let Some(exec) = moved_exec
                    && let Some(dl) = exec.deadline
                {
                    let _ = self.exec_heap.upsert(
                        &mut self.exec_heap_nodes,
                        &mut self.exec_heap_pos,
                        DeadlineEntry {
                            deadline: dl,
                            handle: dst_flat as u32,
                            generation: exec.execution_id.0,
                        },
                    );
                }
            }

            let tr = self.brain.transient_slots().len();
            if tr > 0 {
                self.transient_slots
                    .copy_within(last * tr..(last + 1) * tr, dense * tr);
            }
            let pe = self.brain.persistent_slots().len();
            if pe > 0 {
                self.persistent_slots
                    .copy_within(last * pe..(last + 1) * pe, dense * pe);
            }
            let ac = self.brain.actions().len();
            if ac > 0 {
                self.cooldowns
                    .copy_within(last * ac..(last + 1) * ac, dense * ac);
            }
            let qp = self.brain.quota_pools().len();
            if qp > 0 {
                self.waiting_ages
                    .copy_within(last * qp..(last + 1) * qp, dense * qp);
            }
            Some((moved_id, AgentIdx(dense as u32)))
        } else {
            bitset_set(&mut self.sleep_bits, dense, false);
            None
        };

        let new_len = id_map_remove_and_rebind(&mut self.id_map, self.live_agents, id, moved)
            .ok_or(KrisixError::InvalidInput)?;
        self.live_agents = new_len;
        // Feedback carries an execution generation and remains observable as stale.
        retain_prefix(
            &mut self.committed_slots,
            &mut self.committed_slots_len,
            |s| s.key.agent != id,
        );
        retain_prefix(
            &mut self.pending_events,
            &mut self.pending_events_len,
            |item| item.agent != id,
        );
        retain_prefix(
            &mut self.pending_invalidations,
            &mut self.pending_invalidations_len,
            |item| item.agent != id,
        );
        retain_prefix(
            &mut self.pending_ext_mandatory,
            &mut self.pending_ext_mandatory_len,
            |item| item.agent != id,
        );
        retain_prefix(
            &mut self.pending_external_proposals,
            &mut self.pending_external_proposals_len,
            |item| item.agent != id,
        );

        self.planned_tick = None;
        Ok(())
    }

    /// Atomically despawn a batch of `K` live agents in
    /// `O(N + K log N + L + (S + Q) log(K + 1))` time (plus per-agent state relocation and
    /// deadline heap updates) with zero allocations and bit-exact equivalence to sequential
    /// [Kernel::despawn_agent] calls.
    ///
    /// Fail-closed: if any ID in `ids` is unknown or duplicated, returns
    /// [KrisixError::InvalidInput] without mutating live state, pending queues, or any active
    /// uncommitted [TickPlan] / [PreparedCommit]. An empty `ids` slice is a no-op returning
    /// `Ok(0)` without invalidating `planned_tick`.
    pub fn despawn_agents(&mut self, ids: &[AgentId]) -> Result<usize, KrisixError> {
        let k = ids.len();
        if k == 0 {
            return Ok(0);
        }
        if k > self.live_agents {
            return Err(KrisixError::InvalidInput);
        }

        // Validate every ID into idle `optional_candidates` scratch before any state mutation
        // (zero `plan_gen` or `staged_overrides` interference!).
        for (i, &id) in ids.iter().enumerate() {
            let Some(idx) = id_map_find(&self.id_map[..self.live_agents], id) else {
                return Err(KrisixError::InvalidInput);
            };
            self.optional_candidates[i] = (0, id, idx);
        }
        self.optional_candidates[..k].sort_unstable_by_key(|entry| entry.1);
        for i in 1..k {
            if self.optional_candidates[i].1 == self.optional_candidates[i - 1].1 {
                return Err(KrisixError::InvalidInput);
            }
        }

        // All IDs verified unique and live — commit atomic batch removal.
        let old_live = self.live_agents;
        let new_live = old_live - k;
        let ch = usize::from(self.brain.num_channels());

        // 1. Release all executions, deadlines, and matching leases of doomed agents.
        let mut leases_released = false;
        for i in 0..k {
            let dense = self.optional_candidates[i].2.0 as usize;
            for c in 0..ch {
                let flat = dense * ch + c;
                if let Some(exec) = self.channels[flat].take() {
                    self.exec_heap.remove(
                        &mut self.exec_heap_nodes,
                        &mut self.exec_heap_pos,
                        flat as u32,
                    );
                    if exec.lease_slot != NO_LEASE_SLOT {
                        let lslot = exec.lease_slot as usize;
                        if lslot < self.leases.len()
                            && self.leases[lslot].active
                            && self.leases[lslot].lease_id == exec.lease_id
                        {
                            self.leases[lslot].active = false;
                            self.lease_heap.remove(
                                &mut self.lease_heap_nodes,
                                &mut self.lease_heap_pos,
                                exec.lease_slot,
                            );
                            leases_released = true;
                        }
                    }
                }
            }
        }

        // 2. Single linear compaction pass over `active_lease_slots` (preserving `lease_id ASC`).
        if leases_released {
            let mut kept_leases = 0usize;
            for i in 0..self.live_leases {
                let slot = self.active_lease_slots[i];
                if self.leases[slot as usize].active {
                    self.active_lease_slots[kept_leases] = slot;
                    kept_leases += 1;
                }
            }
            self.live_leases = kept_leases;
        }

        // 3. Relocate surviving tail agents (`new_live..old_live`) directly into vacated low dense
        //    slots (`0..new_live`) in a single 1-to-1 pass (zero double moves).
        let tr = self.brain.transient_slots().len();
        let pe = self.brain.persistent_slots().len();
        let ac = self.brain.actions().len();
        let qp = self.brain.quota_pools().len();

        let mut tail_cursor = new_live;
        for i in 0..k {
            let dst = self.optional_candidates[i].2.0 as usize;
            if dst >= new_live {
                bitset_set(&mut self.sleep_bits, dst, false);
                continue;
            }
            while tail_cursor < old_live
                && self.optional_candidates[..k]
                    .binary_search_by_key(&self.agents[tail_cursor].id, |e| e.1)
                    .is_ok()
            {
                bitset_set(&mut self.sleep_bits, tail_cursor, false);
                tail_cursor += 1;
            }
            let src = tail_cursor;
            tail_cursor += 1;
            let moved_id = self.agents[src].id;
            self.agents[dst] = self.agents[src];
            let moved_sleeping = bitset_get(&self.sleep_bits, src);
            bitset_set(&mut self.sleep_bits, dst, moved_sleeping);
            bitset_set(&mut self.sleep_bits, src, false);

            for c in 0..ch {
                let src_flat = src * ch + c;
                let dst_flat = dst * ch + c;
                let moved_exec = self.channels[src_flat].take();
                self.exec_heap.remove(
                    &mut self.exec_heap_nodes,
                    &mut self.exec_heap_pos,
                    src_flat as u32,
                );
                self.channels[dst_flat] = moved_exec;
                if let Some(exec) = moved_exec
                    && let Some(dl) = exec.deadline
                {
                    let _ = self.exec_heap.upsert(
                        &mut self.exec_heap_nodes,
                        &mut self.exec_heap_pos,
                        DeadlineEntry {
                            deadline: dl,
                            handle: dst_flat as u32,
                            generation: exec.execution_id.0,
                        },
                    );
                }
            }
            if tr > 0 {
                self.transient_slots
                    .copy_within(src * tr..(src + 1) * tr, dst * tr);
            }
            if pe > 0 {
                self.persistent_slots
                    .copy_within(src * pe..(src + 1) * pe, dst * pe);
            }
            if ac > 0 {
                self.cooldowns
                    .copy_within(src * ac..(src + 1) * ac, dst * ac);
            }
            if qp > 0 {
                self.waiting_ages
                    .copy_within(src * qp..(src + 1) * qp, dst * qp);
            }
            if let Ok(pos) = self.id_map[..old_live].binary_search_by_key(&moved_id, |e| e.id) {
                self.id_map[pos].idx = AgentIdx(dst as u32);
            }
        }
        while tail_cursor < old_live {
            bitset_set(&mut self.sleep_bits, tail_cursor, false);
            tail_cursor += 1;
        }

        // 4. Compact `id_map` in one linear two-pointer merge against sorted `optional_candidates[..k]`.
        let mut dst_map = 0usize;
        let mut del_cursor = 0usize;
        for src_map in 0..old_live {
            let entry = self.id_map[src_map];
            while del_cursor < k && self.optional_candidates[del_cursor].1 < entry.id {
                del_cursor += 1;
            }
            if del_cursor < k && self.optional_candidates[del_cursor].1 == entry.id {
                del_cursor += 1;
                continue;
            }
            self.id_map[dst_map] = entry;
            dst_map += 1;
        }
        debug_assert_eq!(dst_map, new_live);
        self.live_agents = new_live;

        // 5. Compact `committed_slots` and non-feedback pending queues in one linear pass each
        //    (preserving `pending_feedback` so late feedback remains observable as stale).
        let deleted = &self.optional_candidates[..k];
        let keep_agent = |agent: AgentId| deleted.binary_search_by_key(&agent, |e| e.1).is_err();
        retain_prefix(
            &mut self.committed_slots,
            &mut self.committed_slots_len,
            |s| keep_agent(s.key.agent),
        );
        retain_prefix(
            &mut self.pending_events,
            &mut self.pending_events_len,
            |item| keep_agent(item.agent),
        );
        retain_prefix(
            &mut self.pending_invalidations,
            &mut self.pending_invalidations_len,
            |item| keep_agent(item.agent),
        );
        retain_prefix(
            &mut self.pending_ext_mandatory,
            &mut self.pending_ext_mandatory_len,
            |item| keep_agent(item.agent),
        );
        retain_prefix(
            &mut self.pending_external_proposals,
            &mut self.pending_external_proposals_len,
            |item| keep_agent(item.agent),
        );

        self.planned_tick = None;
        Ok(k)
    }

    /// Put `agent` to sleep or wake it explicitly outside a tick.
    ///
    /// Invalidates any uncommitted [TickPlan] or [PreparedCommit], matching `spawn_agent` and
    /// `despawn_agent`.
    pub fn set_agent_sleep(&mut self, agent: AgentId, sleeping: bool) -> Result<(), KrisixError> {
        let Some(idx) = id_map_find(&self.id_map[..self.live_agents], agent) else {
            return Err(KrisixError::InvalidInput);
        };
        let dense = idx.0 as usize;
        self.agents[dense].sleeping = sleeping;
        bitset_set(&mut self.sleep_bits, dense, sleeping);
        self.planned_tick = None;
        Ok(())
    }

    /// Update an agent's positive optional-cadence period dynamically (for AI LOD / significance).
    ///
    /// Preserves live executions, cooldowns, slots, and quota leases. Invalidates any uncommitted
    /// [TickPlan] or [PreparedCommit], matching `set_agent_sleep`.
    pub fn set_agent_cadence(
        &mut self,
        agent: AgentId,
        cadence_period: u32,
    ) -> Result<(), KrisixError> {
        if cadence_period == 0 {
            return Err(KrisixError::InvalidInput);
        }
        let Some(idx) = id_map_find(&self.id_map[..self.live_agents], agent) else {
            return Err(KrisixError::InvalidInput);
        };
        self.agents[idx.0 as usize].cadence_period = cadence_period;
        self.planned_tick = None;
        Ok(())
    }

    /// Validate whether `feedback` matches a currently live execution (ADR-0002, ADR-0006).
    pub fn validate_feedback(&self, feedback: ActionFeedback) -> Result<(), KrisixError> {
        let Some(exec) = self.active_execution(feedback.key.agent, feedback.key.channel) else {
            return Err(KrisixError::StaleFeedback);
        };
        let idx = id_map_find(&self.id_map[..self.live_agents], feedback.key.agent)
            .ok_or(KrisixError::StaleFeedback)?;
        if self.agents[idx.0 as usize].activation_id != feedback.key.activation
            || exec.activation_id != feedback.key.activation
            || exec.execution_id != feedback.key.execution
        {
            return Err(KrisixError::StaleFeedback);
        }
        Ok(())
    }

    /// Queue a host [`ActionFeedback`] record (consumed atomically only on successful commit).
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::MandatoryOverload`] if the pending feedback queue is full.
    pub fn push_feedback(&mut self, feedback: ActionFeedback) -> Result<(), KrisixError> {
        if self.pending_feedback_len >= self.pending_feedback.len() {
            return Err(KrisixError::MandatoryOverload);
        }
        self.pending_feedback[self.pending_feedback_len] = feedback;
        self.pending_feedback_len += 1;
        Ok(())
    }

    /// Queue a mandatory host event (consumed atomically only on successful commit).
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::MandatoryOverload`] if the combined events/invalidations queue is full.
    pub fn push_event(&mut self, event: AgentEvent) -> Result<(), KrisixError> {
        if self
            .pending_events_len
            .saturating_add(self.pending_invalidations_len)
            >= self.config.mandatory.max_events_and_invalidations as usize
            || self.pending_events_len >= self.pending_events.len()
        {
            return Err(KrisixError::MandatoryOverload);
        }
        self.pending_events[self.pending_events_len] = event;
        self.pending_events_len += 1;
        Ok(())
    }

    pub(super) fn validate_invalidation(&self, inv: &AgentInvalidation) -> Result<(), KrisixError> {
        if let Some(ch) = inv.channel
            && ch.0 >= self.brain.num_channels()
        {
            return Err(KrisixError::InvalidInput);
        }
        Ok(())
    }

    /// Queue a mandatory channel or agent invalidation (consumed only on successful commit).
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `inv` references an out-of-range channel, or
    /// [`KrisixError::MandatoryOverload`] if the combined events/invalidations queue is full.
    pub fn push_invalidation(&mut self, inv: AgentInvalidation) -> Result<(), KrisixError> {
        self.validate_invalidation(&inv)?;
        if self
            .pending_events_len
            .saturating_add(self.pending_invalidations_len)
            >= self.config.mandatory.max_events_and_invalidations as usize
            || self.pending_invalidations_len >= self.pending_invalidations.len()
        {
            return Err(KrisixError::MandatoryOverload);
        }
        self.pending_invalidations[self.pending_invalidations_len] = inv;
        self.pending_invalidations_len += 1;
        Ok(())
    }

    /// Queue a mandatory extension obligation (EQS/HTN timeout or invalidation).
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::MandatoryOverload`] if the extension mandatory queue is full.
    pub fn push_extension_mandatory(
        &mut self,
        item: ExtensionMandatoryItem,
    ) -> Result<(), KrisixError> {
        if self.pending_ext_mandatory_len >= self.pending_ext_mandatory.len() {
            return Err(KrisixError::MandatoryOverload);
        }
        self.pending_ext_mandatory[self.pending_ext_mandatory_len] = item;
        self.pending_ext_mandatory_len += 1;
        Ok(())
    }

    /// Queue an external action proposal (e.g., from M3 HTN or M2 reservation) into single commit.
    ///
    /// Validates static [`crate::brain::ActionDef`] invariants upfront so structurally invalid
    /// proposals never enter the pending queue or poison snapshots.
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `proposal` violates action/channel/target/quota
    /// invariants, or [`KrisixError::CapacityExceeded`] if `max_external_proposals` is reached.
    pub fn push_external_proposal(&mut self, proposal: ActionProposal) -> Result<(), KrisixError> {
        self.validate_proposal_static(&proposal)?;
        if self.pending_external_proposals_len >= self.pending_external_proposals.len() {
            return Err(KrisixError::CapacityExceeded);
        }
        self.pending_external_proposals[self.pending_external_proposals_len] = proposal;
        self.pending_external_proposals_len += 1;
        Ok(())
    }
}

fn retain_prefix<T: Copy>(items: &mut [T], len: &mut usize, keep: impl Fn(&T) -> bool) {
    let mut dst = 0;
    for src in 0..*len {
        if keep(&items[src]) {
            items[dst] = items[src];
            dst += 1;
        }
    }
    *len = dst;
}
