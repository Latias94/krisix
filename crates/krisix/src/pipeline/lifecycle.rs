use super::*;

impl<'b, 's> Kernel<'b, 's> {
    /// Clear all queued external action proposals (for recovery after a rejected prepare).
    pub fn clear_pending_external_proposals(&mut self) {
        self.pending_external_proposals_len = 0;
        self.frozen_external_proposals_len = 0;
        self.prepare_gen = self.prepare_gen.wrapping_add(1);
    }

    /// Spawn a new live agent with stable `id` and `phase_slot`.
    pub fn spawn_agent(&mut self, id: AgentId, phase_slot: PhaseSlot) -> Result<(), KrisixError> {
        self.spawn_agent_with_cadence(id, phase_slot, self.brain.default_cadence_period())
    }

    /// Spawn a new live agent with an explicit positive cadence period.
    ///
    /// Fail-closed: duplicate IDs or full capacity leave `next_activation_id` and state intact.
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

    /// Queue a host [ActionFeedback] record (consumed atomically only on successful commit).
    pub fn push_feedback(&mut self, feedback: ActionFeedback) -> Result<(), KrisixError> {
        if self.pending_feedback_len >= self.pending_feedback.len() {
            return Err(KrisixError::MandatoryOverload);
        }
        self.pending_feedback[self.pending_feedback_len] = feedback;
        self.pending_feedback_len += 1;
        Ok(())
    }

    /// Queue a mandatory host event (consumed atomically only on successful commit).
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
    /// Validates static [crate::brain::ActionDef] invariants upfront so structurally invalid
    /// proposals never enter the pending queue or poison snapshots.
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
