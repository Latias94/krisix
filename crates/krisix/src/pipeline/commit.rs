use super::*;

impl<'b, 's> Kernel<'b, 's> {
    /// Stages 5 & 6 (Infallible Publish phase of ADR-0007): installs all prepared state,
    /// updates deadline heaps, consumes frozen pending prefixes, flushes ordered traces, and
    /// exposes pure-data intents and canonical digest.
    ///
    /// TraceSink MUST NOT panic during joint multi-participant publication.
    ///
    /// # Panics
    ///
    /// Panics if `prepared` is stale (does not match the latest `plan_tick` and `prepare_commit`)
    /// or if `digests` is `Some(_)` when `plan_tick` was invoked without stage recording.
    pub fn publish_commit<T: TraceSink + ?Sized>(
        &mut self,
        prepared: PreparedCommit,
        trace: &mut T,
        mut digests: Option<&mut StageDigestBuffer<'_>>,
    ) -> TickCommitReport {
        self.validate_prepared_commit(&prepared)
            .expect("stale PreparedCommit passed to publish_commit");
        let stamp = prepared.plan_gen;
        let prep_gen = prepared.prepare_gen;
        let tick = prepared.tick;
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();

        if let Some(ref mut db) = digests {
            assert!(
                prepared.has_stage_digests,
                "enable recording in plan_tick before requesting stage digests in publish_commit"
            );
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::FreezeValidate,
                digest: prepared.stage0_digest,
            });
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::MandatoryInvalidations,
                digest: prepared.stage1_digest,
            });
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::ReadOnlyProposals,
                digest: prepared.stage2_digest,
            });
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::ChannelAndResourceArbitration,
                digest: prepared.stage3_digest,
            });
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::GlobalQuotaArbitration,
                digest: prepared.stage4_digest,
            });
        }

        let tracing = trace.is_enabled();
        if tracing {
            self.trace_decisions(&prepared, trace);
        }
        self.committed_events_len = 0;

        // 1. Release leases expired/invalidated in Stage 1 or released in Stage 3/4.
        let mut kept = 0;
        for i in 0..self.live_leases {
            let handle = self.active_lease_slots[i];
            let slot = handle as usize;
            if self.stage1_lease_released_gen[slot] == stamp
                || (self.prepare_lease_released_gen[slot] >> 1) == prep_gen
            {
                self.leases[slot].active = false;
                self.lease_heap.remove(
                    &mut self.lease_heap_nodes,
                    &mut self.lease_heap_pos,
                    handle,
                );
            } else {
                self.active_lease_slots[kept] = handle;
                kept += 1;
            }
        }
        self.live_leases = kept;

        // 2. Apply Stage 1 exits, scope transitions, per-activation slot writes, wakeups,
        //    and optional tick stamps in canonical `AgentId ASC` order (`O(W)` — zero sleeper scan!).
        for wi_i in 0..self.staged_work_len {
            let wi = self.work_list[wi_i];
            let dense = wi.agent_idx.0 as usize;
            let ov = self.staged_overrides[dense];
            if ov.stamp != stamp {
                continue;
            }
            if ov.woken_mandatory && self.agents[dense].sleeping {
                self.agents[dense].sleeping = false;
                bitset_set(&mut self.sleep_bits, dense, false);
            }
            if ov.selected_optional {
                self.agents[dense].last_optional_tick = tick.0;
            }

            // Publish Stage 1 channel exits in ascending ChannelId order.
            let mut exit_mask = ov.exited_channel_mask;
            while exit_mask != 0 {
                let c = exit_mask.trailing_zeros() as u8;
                exit_mask &= exit_mask - 1;
                let ch = ChannelId(c);
                let flat = self.channel_flat_index(dense, ch);
                if let Some(exec) = self.channels[flat].take() {
                    self.exec_heap.remove(
                        &mut self.exec_heap_nodes,
                        &mut self.exec_heap_pos,
                        flat as u32,
                    );
                    self.start_cooldown(dense, exec.action, tick);
                    self.push_committed_event(IntentEvent::Exit(
                        exec.feedback_key(wi.agent_id, ch),
                        ov.exit_reasons[usize::from(c)],
                    ));
                }
            }

            // Apply staged scope transition(s), stamping each transition's transient writes with
            // its OWN activation so a subsequent transition invalidates earlier transient writes.
            if ov.scope_changed {
                self.agents[dense].active_scope = ov.new_scope;
                self.agents[dense].activation_id = ov.new_activation;
                let mut cursor = ov.first_transition;
                while cursor != NO_STAGED_TRANSITION {
                    let node = self.staged_transitions[cursor as usize];
                    cursor = node.next;
                    if let Some(tr) = self.brain.transitions().get(node.tr_idx as usize)
                        && let Some(writes) = tr.slot_writes.slice(self.brain.slot_writes())
                    {
                        let t_slice =
                            &mut self.transient_slots[dense * tr_stride..(dense + 1) * tr_stride];
                        let p_slice =
                            &mut self.persistent_slots[dense * pe_stride..(dense + 1) * pe_stride];
                        for &w in writes {
                            let _ =
                                apply_slot_write(&self.brain, node.activation, t_slice, p_slice, w);
                        }
                    }
                }
            }
        }
        self.next_activation_id = self.staged_next_activation_id;

        // 3. Apply Stage 3 & Stage 4 outcomes in canonical `(AgentId ASC, ChannelId ASC)` order
        //    using a two-phase per-agent commit: exit the union of all preempted old channels
        //    ONCE before installing any newly accepted executions (prevents cross-channel
        //    preemption from taking a newly installed channel on the same tick).
        let win_len = self.staged_local_winners_len;
        let mut max_assigned_lease_id = self.next_lease_id;
        let mut wi = 0usize;

        while wi < win_len {
            let agent_idx = self.local_winners[wi].agent_idx;
            let dense = agent_idx.0 as usize;
            let agent = self.agents[dense].id;
            let mut agent_end = wi + 1;
            while agent_end < win_len && self.local_winners[agent_end].agent_idx == agent_idx {
                agent_end += 1;
            }

            // Phase 3A: Exit the union of preempted old channels once in `ChannelId ASC` order.
            let mut preempt_union = 0u32;
            for k in wi..agent_end {
                let w = self.local_winners[k];
                if w.accepted() && !w.is_same_pair_renewal {
                    preempt_union |= w.preempted_mask;
                }
            }
            while preempt_union != 0 {
                let c = preempt_union.trailing_zeros() as u8;
                preempt_union &= preempt_union - 1;
                let ch = ChannelId(c);
                let flat = self.channel_flat_index(dense, ch);
                if let Some(old_exec) = self.channels[flat].take() {
                    self.exec_heap.remove(
                        &mut self.exec_heap_nodes,
                        &mut self.exec_heap_pos,
                        flat as u32,
                    );
                    self.start_cooldown(dense, old_exec.action, tick);
                    self.push_committed_event(IntentEvent::Exit(
                        old_exec.feedback_key(agent, ch),
                        ExitReason::Preempted,
                    ));
                }
            }

            self.update_waiting_ages(dense, wi..agent_end);
            // Phase 3B: Renew leases and install accepted executions.
            for k in wi..agent_end {
                let w = self.local_winners[k];
                if !w.accepted() {
                    continue;
                }
                let prop = self.merged_proposals[w.proposal_index as usize];

                if w.is_same_pair_renewal {
                    for j in 0..prop.quota_bindings.len() {
                        let lslot = w.lease_slots[j] as usize;
                        debug_assert!(
                            self.leases[lslot].active
                                && self.leases[lslot].lease_id == w.lease_ids()[j]
                        );
                        // Idempotent renewal of existing lease.
                        self.leases[lslot].expires_at = w.lease_expiry(tick, &prop);
                        let _ = self.lease_heap.upsert(
                            &mut self.lease_heap_nodes,
                            &mut self.lease_heap_pos,
                            DeadlineEntry {
                                deadline: w.lease_expiry(tick, &prop),
                                handle: w.lease_slots[j],
                                generation: self.leases[lslot].lease_id,
                            },
                        );
                    }
                    continue;
                }

                // Start the new execution with the exact pre-assigned monotonic ExecutionId.
                let exec_id = w.assigned_execution;
                debug_assert_eq!(exec_id.0, self.next_execution_id);
                self.next_execution_id += 1;
                let agent_hdr = self.agents[dense];
                let action_def = self.brain.actions()[usize::from(prop.action.0)];
                let commit_until = tick
                    .checked_add(action_def.min_commit_ticks)
                    .unwrap_or(Tick(u64::MAX));
                let deadline = action_def
                    .max_duration_ticks
                    .and_then(|d| tick.checked_add(d));

                let new_exec = ActiveExecution {
                    execution_id: exec_id,
                    activation_id: agent_hdr.activation_id,
                    action: prop.action,
                    target: prop.target,
                    resources: prop.resources,
                    priority: prop.priority,
                    started_tick: tick,
                    commit_until,
                    deadline,
                    lease_slots: w.lease_slots,
                    lease_ids: w.lease_ids(),
                };

                let flat = self.channel_flat_index(dense, prop.channel);
                self.channels[flat] = Some(new_exec);
                if let Some(dl) = deadline {
                    let _ = self.exec_heap.upsert(
                        &mut self.exec_heap_nodes,
                        &mut self.exec_heap_pos,
                        DeadlineEntry {
                            deadline: dl,
                            handle: flat as u32,
                            generation: exec_id.0,
                        },
                    );
                }

                // Install newly granted global quota lease if any.
                for (j, pool_id) in prop.quota_bindings.iter().enumerate() {
                    let pool_def = &self.brain.quota_pools()[usize::from(pool_id.0)];
                    let key = lease_key_for_proposal(
                        pool_id,
                        pool_def.keying,
                        self.agents[dense].group,
                        prop.target,
                    )
                    .expect("granted lease slot has validated quota key");
                    self.install_lease_slot(
                        w.lease_slots[j],
                        LeaseRecord {
                            lease_id: w.lease_ids()[j],
                            key,
                            owner: new_exec.feedback_key(prop.agent, prop.channel),
                            expires_at: w.lease_expiry(tick, &prop),
                            active: true,
                        },
                    );
                    if w.lease_ids()[j] >= max_assigned_lease_id {
                        max_assigned_lease_id = w.lease_ids()[j].saturating_add(1);
                    }
                }

                let slot = new_exec.intent_slot(prop.agent, prop.channel);
                self.push_committed_event(IntentEvent::Enter(
                    slot,
                    self.delivery_for(tick, agent_hdr.active_scope, slot),
                ));
            }
            wi = agent_end;
        }
        // Stage 4 grants IDs in quota order, while Phase 3B visits agents in ID order.
        // Every grant is newer than the surviving prefix.
        let grants = &mut self.active_lease_slots[kept..self.live_leases];
        let lease_id = |&slot: &u32| self.leases[slot as usize].lease_id;
        if !grants.is_sorted_by_key(lease_id) {
            grants.sort_unstable_by_key(lease_id);
        }
        self.next_lease_id = max_assigned_lease_id;

        // 4. Consume ONLY the frozen prefix of each pending queue, preserving any async host
        //    inputs pushed after `plan_tick` / `prepare_commit` for the next tick.
        let taken_fb = self.frozen_feedback_len.min(self.pending_feedback_len);
        self.pending_feedback
            .copy_within(taken_fb..self.pending_feedback_len, 0);
        self.pending_feedback_len -= taken_fb;

        let taken_ev = self.frozen_events_len.min(self.pending_events_len);
        self.pending_events
            .copy_within(taken_ev..self.pending_events_len, 0);
        self.pending_events_len -= taken_ev;

        let taken_inv = self
            .frozen_invalidations_len
            .min(self.pending_invalidations_len);
        self.pending_invalidations
            .copy_within(taken_inv..self.pending_invalidations_len, 0);
        self.pending_invalidations_len -= taken_inv;

        let taken_em = self
            .frozen_ext_mandatory_len
            .min(self.pending_ext_mandatory_len);
        self.pending_ext_mandatory
            .copy_within(taken_em..self.pending_ext_mandatory_len, 0);
        self.pending_ext_mandatory_len -= taken_em;

        let taken_ep = self
            .frozen_external_proposals_len
            .min(self.pending_external_proposals_len);
        self.pending_external_proposals
            .copy_within(taken_ep..self.pending_external_proposals_len, 0);
        self.pending_external_proposals_len -= taken_ep;

        self.frozen_feedback_len = 0;
        self.frozen_events_len = 0;
        self.frozen_invalidations_len = 0;
        self.frozen_ext_mandatory_len = 0;
        self.frozen_external_proposals_len = 0;
        self.bump_epoch();
        self.planned_tick = None;
        self.min_next_tick = Tick(tick.0 + 1);

        // 5. Stage 6: Incrementally maintain pure-data active IntentSlots in canonical
        //    `(AgentId ASC, ChannelId ASC)` in `O(active_slots + W_accepted)` steady state.
        //    Fast path: when zero Enter/Exit events were prepared (renewals only / idle tick),
        //    no IntentSlot was added, removed, or replaced so skip the scan in `O(1)`.
        if prepared.expected_events != 0 {
            let mut kept_len = 0usize;
            let mut id_cursor = 0usize;
            for i in 0..self.committed_slots_len {
                let prev = self.committed_slots[i];
                if let Some(idx) = id_map_find_monotonic(
                    &self.id_map[..self.live_agents],
                    &mut id_cursor,
                    prev.key.agent,
                ) {
                    let flat = self.channel_flat_index(idx.0 as usize, prev.key.channel);
                    if let Some(exec) = self.channels[flat] {
                        self.committed_slots[kept_len] =
                            exec.intent_slot(prev.key.agent, prev.key.channel);
                        kept_len += 1;
                    }
                }
            }
            let mut total_slots = kept_len;
            let mut kept_cursor = 0usize;
            for i in 0..self.staged_local_winners_len {
                let w = self.local_winners[i];
                if !w.accepted() || w.is_same_pair_renewal {
                    continue;
                }
                let prop = self.merged_proposals[w.proposal_index as usize];
                let key = (prop.agent, prop.channel);
                let mut found = false;
                if kept_cursor < kept_len {
                    let ck = (
                        self.committed_slots[kept_cursor].key.agent,
                        self.committed_slots[kept_cursor].key.channel,
                    );
                    if ck == key {
                        found = true;
                        kept_cursor += 1;
                    } else if ck < key {
                        let next = kept_cursor + 1;
                        if next < kept_len {
                            let nk = (
                                self.committed_slots[next].key.agent,
                                self.committed_slots[next].key.channel,
                            );
                            if nk == key {
                                found = true;
                                kept_cursor = next + 1;
                            } else if nk < key {
                                match self.committed_slots[next + 1..kept_len]
                                    .binary_search_by_key(&key, |s| (s.key.agent, s.key.channel))
                                {
                                    Ok(rel) => {
                                        found = true;
                                        kept_cursor = next + 1 + rel + 1;
                                    }
                                    Err(rel) => {
                                        kept_cursor = next + 1 + rel;
                                    }
                                }
                            } else {
                                kept_cursor = next;
                            }
                        } else {
                            kept_cursor = kept_len;
                        }
                    }
                }
                if !found {
                    let dense = w.agent_idx.0 as usize;
                    let flat = self.channel_flat_index(dense, prop.channel);
                    if let Some(exec) = self.channels[flat] {
                        self.committed_slots[total_slots] =
                            exec.intent_slot(prop.agent, prop.channel);
                        total_slots += 1;
                    }
                }
            }
            if total_slots > kept_len
                && !self.committed_slots[..total_slots]
                    .is_sorted_by_key(|s| (s.key.agent, s.key.channel))
            {
                self.committed_slots[..total_slots]
                    .sort_unstable_by_key(|s| (s.key.agent, s.key.channel));
            }
            self.committed_slots_len = total_slots;
        }
        #[cfg(debug_assertions)]
        {
            let num_ch = self.brain.num_channels();
            let mut idx = 0usize;
            for map_i in 0..self.live_agents {
                let entry = self.id_map[map_i];
                let dense = entry.idx.0 as usize;
                for c in 0..num_ch {
                    if let Some(exec) = self.channels[self.channel_flat_index(dense, ChannelId(c))]
                    {
                        debug_assert_eq!(
                            self.committed_slots[idx],
                            exec.intent_slot(entry.id, ChannelId(c))
                        );
                        idx += 1;
                    }
                }
            }
            debug_assert_eq!(idx, self.committed_slots_len);
        }

        if tracing {
            for wi in &self.work_list[..self.staged_work_len] {
                trace.record(TraceEvent {
                    agent: wi.agent_id,
                    tick,
                    stage_id: StageId::AtomicCommit,
                    detail: TraceDetail::AtomicCommit,
                });
            }
        }
        let final_digest = if let Some(ref mut db) = digests {
            let d = self.canonical_digest();
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::AtomicCommit,
                digest: d,
            });
            db.push(StageDigestEntry {
                step_index: tick.0,
                stage_id: StageId::IntentPublication,
                digest: self.intent_digest(),
            });
            Some(d)
        } else {
            None
        };

        TickCommitReport {
            tick,
            mandatory_count: prepared.mandatory_count,
            optional_count: prepared.optional_count,
            stale_feedback_count: prepared.stale_feedback_count,
            quotas_granted: prepared.quotas_granted,
            quotas_denied: prepared.quotas_denied,
            quotas_renewed: prepared.quotas_renewed,
            event_count: self.committed_events_len,
            canonical_digest: final_digest,
        }
    }

    /// Convenience single-participant commit executing [`Kernel::prepare_commit`] then
    /// [`Kernel::publish_commit`].
    ///
    /// # Errors
    ///
    /// Returns [`KrisixError::InvalidInput`] if `digests` is `Some(_)` without matching
    /// `plan_tick` digest recording, or forwards any error from [`Kernel::prepare_commit`].
    pub fn commit_tick<T: TraceSink + ?Sized>(
        &mut self,
        plan: &TickPlan,
        batches: &[BatchOutput<'_>],
        trace: &mut T,
        digests: Option<&mut StageDigestBuffer<'_>>,
    ) -> Result<TickCommitReport, KrisixError> {
        if digests.is_some() && !plan.record_digests {
            return Err(KrisixError::InvalidInput);
        }
        let prepared = self.prepare_commit(plan, batches)?;
        Ok(self.publish_commit(prepared, trace, digests))
    }

    /// Convenience serial tick ([`Kernel::plan_tick`] -> single [`Kernel::run_batch`] ->
    /// [`Kernel::prepare_commit`] -> [`Kernel::publish_commit`]).
    ///
    /// # Errors
    ///
    /// Forwards any error from [`Kernel::plan_tick`], [`Kernel::run_batch`], or
    /// [`Kernel::prepare_commit`] without mutating committed kernel state.
    #[allow(clippy::too_many_arguments)]
    pub fn tick_all<W: WorldView + ?Sized, T: TraceSink + ?Sized>(
        &mut self,
        world: &W,
        tick: Tick,
        optional_budget: u32,
        simd_mode: SimdMode,
        scoring_mode: ScoringMode,
        batch_out: &mut BatchOutput<'_>,
        trace: &mut T,
        digests: Option<&mut StageDigestBuffer<'_>>,
    ) -> Result<TickCommitReport, KrisixError> {
        let plan = self.plan_tick(world, tick, optional_budget, digests.is_some())?;
        self.run_serial(
            &plan,
            world,
            simd_mode,
            scoring_mode,
            batch_out,
            trace,
            digests,
        )
    }

    /// Serial ArgMax turn for one actor, including all global mandatory work.
    #[allow(clippy::too_many_arguments)]
    pub fn tick_agent<W: WorldView + ?Sized, T: TraceSink + ?Sized>(
        &mut self,
        world: &W,
        tick: Tick,
        agent: AgentId,
        simd_mode: SimdMode,
        scoring_mode: ScoringMode,
        batch_out: &mut BatchOutput<'_>,
        trace: &mut T,
        digests: Option<&mut StageDigestBuffer<'_>>,
    ) -> Result<TickCommitReport, KrisixError> {
        let plan = self.plan_tick_with_options(
            world,
            tick,
            1,
            digests.is_some(),
            TickOptions {
                decision_set: DecisionSet::Only(agent),
                ..TickOptions::default()
            },
        )?;
        self.run_serial(
            &plan,
            world,
            simd_mode,
            scoring_mode,
            batch_out,
            trace,
            digests,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_serial<W: WorldView + ?Sized, T: TraceSink + ?Sized>(
        &mut self,
        plan: &TickPlan,
        world: &W,
        simd_mode: SimdMode,
        scoring_mode: ScoringMode,
        batch_out: &mut BatchOutput<'_>,
        trace: &mut T,
        digests: Option<&mut StageDigestBuffer<'_>>,
    ) -> Result<TickCommitReport, KrisixError> {
        batch_out.clear(trace.is_enabled());
        self.run_batch(
            plan,
            0..plan.work_count,
            world,
            simd_mode,
            scoring_mode,
            batch_out,
        )?;
        let prepared = self.prepare_commit(plan, core::slice::from_ref(batch_out))?;
        Ok(self.publish_commit(prepared, trace, digests))
    }

    fn start_cooldown(&mut self, dense: usize, action: ActionId, tick: Tick) {
        let i = usize::from(action.0);
        let cd = self.brain.actions()[i].cooldown_ticks;
        if cd.0 > 0 {
            let until = Tick(tick.0.saturating_add(u64::from(cd.0)));
            let own = &mut self.cooldowns[dense * self.brain.actions().len() + i];
            *own = (*own).max(until);
            if let Some(g) = self.brain.actions()[i].cooldown_group {
                let shared = &mut self.group_cooldowns
                    [dense * usize::from(self.brain.num_cooldown_groups()) + usize::from(g.0)];
                *shared = (*shared).max(until);
            }
        }
    }

    // Stage 4 no longer needs its occupancy table. Reuse it to group outcomes
    // by pool, including denied proposals superseded on their own channel.
    fn update_waiting_ages(&mut self, dense: usize, range: Range<usize>) {
        if self.brain.quota_pools().is_empty() {
            return;
        }
        const GRANT: u32 = 1;
        const DENIAL: u32 = 2;
        let mut len = 0;
        for w in &self.local_winners[range] {
            if w.decision == Decision::Blocked {
                continue;
            }
            if w.is_same_pair_renewal {
                continue;
            }
            for (j, pool) in self.merged_proposals[w.proposal_index as usize]
                .quota_bindings
                .iter()
                .enumerate()
            {
                if !w.accepted() && w.denied_pool_mask & (1 << j) == 0 {
                    continue;
                }
                self.lease_occupancy_scratch[len] = (
                    LeaseKey {
                        pool,
                        ..Default::default()
                    },
                    if w.accepted() { GRANT } else { DENIAL },
                );
                len += 1;
            }
        }
        let outcomes = &mut self.lease_occupancy_scratch[..len];
        outcomes.sort_unstable_by_key(|(k, _)| k.pool);
        for pool in outcomes.chunk_by(|a, b| a.0.pool == b.0.pool) {
            let index = dense * self.brain.quota_pools().len() + usize::from(pool[0].0.pool.0);
            let age = &mut self.waiting_ages[index];
            match pool.iter().fold(0, |flags, (_, flag)| flags | flag) {
                GRANT => *age = 0,
                DENIAL => *age = age.saturating_add(1),
                _ => {} // Mixed outcomes preserve the previous age.
            }
        }
    }

    fn install_lease_slot(&mut self, slot: u32, record: LeaseRecord) {
        let idx = slot as usize;
        debug_assert!(!self.leases[idx].active);
        self.leases[idx] = record;
        self.active_lease_slots[self.live_leases] = slot;
        self.live_leases += 1;

        let _ = self.lease_heap.upsert(
            &mut self.lease_heap_nodes,
            &mut self.lease_heap_pos,
            DeadlineEntry {
                deadline: record.expires_at,
                handle: slot,
                generation: record.lease_id,
            },
        );
    }

    pub(super) fn release_lease_if_matching(&mut self, slot: u32, expected_lease_id: u64) {
        if slot == NO_LEASE_SLOT {
            return;
        }
        let idx = slot as usize;
        if idx < self.leases.len()
            && self.leases[idx].active
            && self.leases[idx].lease_id == expected_lease_id
        {
            self.release_lease_slot(slot);
        }
    }

    fn release_lease_slot(&mut self, slot: u32) {
        let idx = slot as usize;
        if idx < self.leases.len() && self.leases[idx].active {
            let lid = self.leases[idx].lease_id;
            if let Ok(pos) = self.active_lease_slots[..self.live_leases]
                .binary_search_by_key(&lid, |&s| self.leases[s as usize].lease_id)
            {
                self.active_lease_slots
                    .copy_within(pos + 1..self.live_leases, pos);
                self.live_leases -= 1;
            }
            self.leases[idx].active = false;
            self.lease_heap
                .remove(&mut self.lease_heap_nodes, &mut self.lease_heap_pos, slot);
        }
    }

    fn push_committed_event(&mut self, event: IntentEvent) {
        debug_assert!(
            self.committed_events_len < self.committed_events.len(),
            "prepare_commit expected_events undercounted committed_events"
        );
        if self.committed_events_len < self.committed_events.len() {
            self.committed_events[self.committed_events_len] = event;
            self.committed_events_len += 1;
        }
    }

    fn trace_decisions(&self, prepared: &PreparedCommit, trace: &mut (impl TraceSink + ?Sized)) {
        let tick = prepared.tick;
        let mut emit = |agent, stage_id, detail| {
            trace.record(TraceEvent {
                agent,
                tick,
                stage_id,
                detail,
            })
        };
        for fb in &self.feedback_scratch[..prepared.stale_feedback_count as usize] {
            emit(
                fb.key.agent,
                StageId::FreezeValidate,
                TraceDetail::StaleFeedback {
                    channel: fb.key.channel,
                    execution: fb.key.execution,
                },
            );
        }
        for wi in &self.work_list[..self.staged_work_len] {
            let agent = wi.agent_id;
            let dense = wi.agent_idx.0 as usize;
            let ov = self.staged_overrides[dense];
            let mut stage = |detail| emit(agent, StageId::MandatoryInvalidations, detail);
            if wi.is_mandatory {
                stage(TraceDetail::MandatoryScheduled);
            }
            if ov.stamp != prepared.plan_gen {
                continue;
            }
            let mut mask = ov.exited_channel_mask;
            while mask != 0 {
                let channel = ChannelId(mask.trailing_zeros() as u8);
                mask &= mask - 1;
                if let Some(exec) = self.channels[self.channel_flat_index(dense, channel)] {
                    stage(TraceDetail::MandatoryExit {
                        channel,
                        action: exec.action,
                        reason: ov.exit_reasons[usize::from(channel.0)],
                    });
                }
            }
            if ov.scope_changed {
                let mut from = self.agents[dense].active_scope;
                if let Some(to) = ov.failure_entry {
                    stage(TraceDetail::ScopeTransition { from, to });
                    from = to;
                }
                let mut node = ov.first_transition;
                while node != NO_STAGED_TRANSITION {
                    let tr = self.staged_transitions[node as usize];
                    let to = self.brain.transitions()[tr.tr_idx as usize].to;
                    stage(TraceDetail::ScopeTransition { from, to });
                    from = to;
                    node = tr.next;
                }
            }
        }
        for &(event, _) in &self.trace_scratch[..prepared.staged_trace_len] {
            emit(event.agent, event.stage_id, event.detail);
        }
        let winners = &self.local_winners[..self.staged_local_winners_len];
        for w in winners {
            let ActionProposal {
                agent,
                channel,
                action,
                target,
                utility,
                ..
            } = self.merged_proposals[w.proposal_index as usize];
            emit(
                agent,
                StageId::ChannelAndResourceArbitration,
                if w.decision == Decision::Blocked {
                    TraceDetail::LocalBlocked {
                        channel,
                        action,
                        target,
                        conflict_mask: crate::intent::ResourceMask(w.conflict_mask),
                    }
                } else {
                    TraceDetail::LocalWinner {
                        channel,
                        action,
                        target,
                        utility,
                    }
                },
            );
        }
        for w in winners {
            let ActionProposal {
                agent,
                channel,
                action,
                quota_bindings,
                ..
            } = self.merged_proposals[w.proposal_index as usize];
            for (j, pool) in quota_bindings.iter().enumerate() {
                if !w.accepted() && w.denied_pool_mask & (1 << j) == 0 {
                    continue;
                }
                if w.decision == Decision::Blocked {
                    continue;
                }
                let lease_id = w.lease_ids()[j];
                let detail = if !w.accepted() {
                    TraceDetail::QuotaDenied {
                        pool,
                        channel,
                        action,
                        waiting_age: self.waiting_ages[w.agent_idx.0 as usize
                            * self.brain.quota_pools().len()
                            + usize::from(pool.0)],
                    }
                } else if w.is_same_pair_renewal {
                    TraceDetail::QuotaRenewed {
                        pool,
                        channel,
                        action,
                        lease_id,
                    }
                } else {
                    TraceDetail::QuotaGranted {
                        pool,
                        channel,
                        action,
                        lease_id,
                    }
                };
                emit(agent, StageId::GlobalQuotaArbitration, detail);
            }
        }
    }
}
