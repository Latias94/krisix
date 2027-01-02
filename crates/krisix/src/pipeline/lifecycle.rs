use super::*;

impl<'b, 's> Kernel<'b, 's> {
    /// Clear all queued external action proposals (for recovery after a rejected prepare).
    pub fn clear_pending_external_proposals(&mut self) {
        self.pending_external_proposals_len = 0;
        self.frozen_external_proposals_len = 0;
        self.bump_epoch();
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
        self.spawn_agent_with_options(
            id,
            SpawnOptions {
                phase_slot,
                cadence_period: Some(cadence_period),
                ..Default::default()
            },
        )
    }
    /// Spawn in a specific scope with default cadence.
    pub fn spawn_agent_in_scope(
        &mut self,
        id: AgentId,
        phase_slot: PhaseSlot,
        scope: ScopeId,
    ) -> Result<(), KrisixError> {
        self.spawn_agent_with_options(
            id,
            SpawnOptions {
                phase_slot,
                initial_scope: Some(scope),
                ..Default::default()
            },
        )
    }
    /// Spawn after validating the requested initial state.
    pub fn spawn_agent_with_options(
        &mut self,
        id: AgentId,
        opts: SpawnOptions,
    ) -> Result<(), KrisixError> {
        let phase_slot = opts.phase_slot;
        let cadence_period = opts
            .cadence_period
            .unwrap_or(self.brain.default_cadence_period());
        let active_scope = opts.initial_scope.unwrap_or(self.brain.root_scope());
        if usize::from(active_scope.0) >= self.brain.scopes().len() || cadence_period == 0 {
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
            active_scope,
            group: opts.group,
            group_row: self.group_row(opts.group),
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
        let cg = usize::from(self.brain.num_cooldown_groups());
        self.group_cooldowns[dense * cg..(dense + 1) * cg].fill(Tick(0));
        self.cooldowns[dense * ac..(dense + 1) * ac].fill(Tick(0));

        let qp = self.brain.quota_pools().len();
        self.waiting_ages[dense * qp..(dense + 1) * qp].fill(0);

        self.bump_epoch();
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
                for (slot, id) in exec.leases() {
                    self.release_lease_if_matching(slot, id);
                }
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
                let cg = usize::from(self.brain.num_cooldown_groups());
                self.group_cooldowns
                    .copy_within(last * cg..(last + 1) * cg, dense * cg);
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

        self.bump_epoch();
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
                    for (slot, id) in exec.leases() {
                        let lslot = slot as usize;
                        if lslot < self.leases.len()
                            && self.leases[lslot].active
                            && self.leases[lslot].lease_id == id
                        {
                            self.leases[lslot].active = false;
                            self.lease_heap.remove(
                                &mut self.lease_heap_nodes,
                                &mut self.lease_heap_pos,
                                slot,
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
                let cg = usize::from(self.brain.num_cooldown_groups());
                self.group_cooldowns
                    .copy_within(src * cg..(src + 1) * cg, dst * cg);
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

        self.bump_epoch();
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
        self.bump_epoch();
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
        self.bump_epoch();
        self.planned_tick = None;
        Ok(())
    }

    /// Validate whether `feedback` matches a currently live execution (ADR-0002, ADR-0006).
    pub fn validate_feedback(&self, feedback: impl Into<FeedbackKey>) -> Result<(), KrisixError> {
        let key = feedback.into();
        let Some(exec) = self.active_execution(key.agent, key.channel) else {
            return Err(KrisixError::StaleFeedback);
        };
        let idx = id_map_find(&self.id_map[..self.live_agents], key.agent)
            .ok_or(KrisixError::StaleFeedback)?;
        if self.agents[idx.0 as usize].activation_id != key.activation
            || exec.activation_id != key.activation
            || exec.execution_id != key.execution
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
        self.bump_epoch();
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
        self.bump_epoch();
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
        self.bump_epoch();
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
        self.bump_epoch();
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
        self.push_external_proposals(core::slice::from_ref(&proposal))
    }
    /// Validate the entire batch before appending to the pending queue.
    pub fn push_external_proposals(
        &mut self,
        proposals: &[ActionProposal],
    ) -> Result<(), KrisixError> {
        let start = self.pending_external_proposals_len;
        if proposals.len() > self.pending_external_proposals.len() - start {
            return Err(KrisixError::CapacityExceeded);
        }
        for p in proposals {
            self.validate_proposal_static(p)?;
        }
        self.pending_external_proposals_len += proposals.len();
        self.pending_external_proposals[start..self.pending_external_proposals_len]
            .copy_from_slice(proposals);
        self.bump_epoch();
        Ok(())
    }
    pub(super) fn group_row(&self, group: GroupId) -> u32 {
        self.group_ids[..self.live_groups]
            .binary_search(&group)
            .map_or(NO_GROUP_ROW, |i| i as u32)
    }
    pub(super) fn group_values(&self, dense: usize) -> &[SlotValue] {
        let row = self.agents[dense].group_row;
        if row == NO_GROUP_ROW {
            return &[];
        }
        let start = row as usize * self.brain.group_slots().len();
        &self.group_slots[start..start + self.brain.group_slots().len()]
    }
    fn refresh_group_rows(&mut self) {
        for i in 0..self.live_agents {
            self.agents[i].group_row = self.group_row(self.agents[i].group);
        }
        self.planned_tick = None;
        self.bump_epoch();
    }
    /// Register a group and initialize its shared slots, including for existing agents.
    pub fn register_group(&mut self, group: GroupId) -> Result<(), KrisixError> {
        let n = self.live_groups;
        let Err(i) = self.group_ids[..n].binary_search(&group) else {
            return Err(KrisixError::InvalidInput);
        };
        if n == self.group_ids.len() {
            return Err(KrisixError::CapacityExceeded);
        }
        let stride = self.brain.group_slots().len();
        self.group_ids.copy_within(i..n, i + 1);
        self.group_ids[i] = group;
        self.group_slots
            .copy_within(i * stride..n * stride, (i + 1) * stride);
        for (j, d) in self.brain.group_slots().iter().enumerate() {
            self.group_slots[i * stride + j] = d.initial;
        }
        self.live_groups += 1;
        self.refresh_group_rows();
        Ok(())
    }
    /// Remove a registered group with no live members.
    pub fn unregister_group(&mut self, group: GroupId) -> Result<(), KrisixError> {
        let n = self.live_groups;
        let i = self.group_ids[..n]
            .binary_search(&group)
            .map_err(|_| KrisixError::InvalidInput)?;
        if self.agents[..self.live_agents]
            .iter()
            .any(|a| a.group == group)
        {
            return Err(KrisixError::InvalidInput);
        }
        let stride = self.brain.group_slots().len();
        self.group_ids.copy_within(i + 1..n, i);
        self.group_slots
            .copy_within((i + 1) * stride..n * stride, i * stride);
        self.live_groups -= 1;
        self.refresh_group_rows();
        Ok(())
    }
    /// Atomically assign shared values. Later updates win on duplicate keys.
    pub fn set_group_slots(
        &mut self,
        group: GroupId,
        updates: &[SlotUpdate],
    ) -> Result<(), KrisixError> {
        let row = self.group_ids[..self.live_groups]
            .binary_search(&group)
            .map_err(|_| KrisixError::InvalidInput)?;
        let defs = self.brain.group_slots();
        for u in updates {
            let SlotKey::Group(i) = u.key else {
                return Err(KrisixError::InvalidInput);
            };
            if !defs
                .get(usize::from(i))
                .is_some_and(|d| d.initial.same_kind(u.value))
            {
                return Err(KrisixError::InvalidInput);
            }
        }
        for u in updates {
            if let SlotKey::Group(i) = u.key {
                self.group_slots[row * defs.len() + usize::from(i)] = u.value;
            }
        }
        self.planned_tick = None;
        self.bump_epoch();
        Ok(())
    }
    /// Read a shared slot, falling back to its initial value for unregistered groups.
    pub fn read_group_slot(&self, group: GroupId, key: SlotKey) -> Result<SlotValue, KrisixError> {
        let SlotKey::Group(i) = key else {
            return Err(KrisixError::InvalidInput);
        };
        let defs = self.brain.group_slots();
        let i = usize::from(i);
        let def = defs.get(i).ok_or(KrisixError::InvalidInput)?;
        Ok(self.group_ids[..self.live_groups]
            .binary_search(&group)
            .map_or(def.initial, |row| self.group_slots[row * defs.len() + i]))
    }
    /// Current quota group.
    pub fn agent_group(&self, id: AgentId) -> Option<GroupId> {
        Some(self.agents[id_map_find(&self.id_map[..self.live_agents], id)?.0 as usize].group)
    }
    /// Reject group changes while any group-scoped lease is held.
    pub fn set_agent_group(&mut self, id: AgentId, group: GroupId) -> Result<(), KrisixError> {
        let idx = id_map_find(&self.id_map[..self.live_agents], id)
            .ok_or(KrisixError::InvalidInput)?
            .0 as usize;
        if self
            .active_leases()
            .any(|l| l.owner.agent == id && l.key.group.is_some())
        {
            return Err(KrisixError::InvalidInput);
        }
        self.agents[idx].group = group;
        self.agents[idx].group_row = self.group_row(group);
        self.bump_epoch();
        self.planned_tick = None;
        Ok(())
    }
    /// Read a committed slot with activation resets applied.
    pub fn read_slot(&self, agent: AgentId, key: SlotKey) -> Option<SlotValue> {
        match key {
            SlotKey::Group(_) => self.read_group_slot(self.agent_group(agent)?, key).ok(),
            SlotKey::Persistent(i) => self.agent_persistent_slot(agent, i),
            SlotKey::Transient(i) => self.agent_transient_slot(agent, i),
        }
    }
    /// Atomically assign slots. Later assignments to the same key take precedence.
    pub fn set_agent_slots(
        &mut self,
        agent: AgentId,
        updates: &[SlotUpdate],
    ) -> Result<(), KrisixError> {
        let idx = id_map_find(&self.id_map[..self.live_agents], agent)
            .ok_or(KrisixError::InvalidInput)?
            .0 as usize;
        for u in updates {
            let def = match u.key {
                SlotKey::Group(_) => None,
                SlotKey::Transient(i) => self.brain.transient_slots().get(usize::from(i)),
                SlotKey::Persistent(i) => self.brain.persistent_slots().get(usize::from(i)),
            };
            if !def.is_some_and(|d| d.initial.same_kind(u.value)) {
                return Err(KrisixError::InvalidInput);
            }
        }
        for &SlotUpdate { key, value } in updates {
            match key {
                SlotKey::Group(_) => unreachable!(),
                SlotKey::Transient(i) => {
                    self.transient_slots
                        [idx * self.brain.transient_slots().len() + usize::from(i)] =
                        TransientSlotEntry {
                            stamp: self.agents[idx].activation_id,
                            value,
                        }
                }
                SlotKey::Persistent(i) => {
                    self.persistent_slots
                        [idx * self.brain.persistent_slots().len() + usize::from(i)] = value
                }
            }
        }
        self.planned_tick = None;
        self.bump_epoch();
        Ok(())
    }
    /// Find an active lease in logarithmic time.
    pub fn lease_by_id(&self, lease_id: u64) -> Option<LeaseRecord> {
        let slots = &self.active_lease_slots[..self.live_leases];
        let i = slots
            .binary_search_by_key(&lease_id, |&s| self.leases[s as usize].lease_id)
            .ok()?;
        Some(self.leases[slots[i] as usize])
    }
    /// Live slots whose delivery requires continuous reconciliation.
    pub fn committed_continuous_slots(&self) -> impl Iterator<Item = IntentSlot> + '_ {
        self.committed_slots().iter().copied().filter(|slot| {
            self.brain.actions()[usize::from(slot.action.0)].delivery
                == ActionDeliveryPolicy::Continuous
        })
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
