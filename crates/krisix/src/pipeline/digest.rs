use super::*;

pub(crate) fn logical_config_hash(max_leases: u32, limits: MandatoryLimits) -> [u8; 32] {
    let mut h = CanonicalHasher::new(b"kernel.config.v1");
    h.update(&max_leases.to_le_bytes());
    h.update(&limits.max_feedback.to_le_bytes());
    h.update(&limits.max_events_and_invalidations.to_le_bytes());
    h.update(&limits.max_due_deadlines.to_le_bytes());
    h.update(&limits.max_expiring_leases.to_le_bytes());
    h.update(&limits.max_extension_mandatory.to_le_bytes());
    h.finalize()
}

impl<'b, 's> Kernel<'b, 's> {
    /// Compute canonical BLAKE3 digest of ALL authoritative M1 state in `O(N + L)` time (ADR-0008).
    ///
    /// Iterates strictly in canonical `AgentId ASC` and `lease_id ASC` order, completely
    /// independent of dense `AgentIdx`, heap layout, physical lease slots, or tracing.
    pub fn canonical_digest(&self) -> [u8; 32] {
        let mut h = state_digest(
            self.brain.hash(),
            logical_config_hash(self.config.max_leases as u32, self.config.mandatory),
            self.min_next_tick,
            self.next_activation_id,
            self.next_execution_id,
            self.next_lease_id,
            self.live_agents,
        );

        let num_ch = self.brain.num_channels();
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let ac_stride = self.brain.actions().len();
        let qp_stride = self.brain.quota_pools().len();

        for map_i in 0..self.live_agents {
            let entry = self.id_map[map_i];
            let dense = entry.idx.0 as usize;
            let a = self.agents[dense];
            hash_agent(&mut h, a);

            let t_slice = &self.transient_slots[dense * tr_stride..(dense + 1) * tr_stride];
            for s_idx in 0..tr_stride {
                let val = read_transient_slot(&self.brain, a.activation_id, t_slice, s_idx as u16)
                    .unwrap_or(SlotValue::Bool(false));
                val.hash_into(&mut h);
            }
            for &val in &self.persistent_slots[dense * pe_stride..(dense + 1) * pe_stride] {
                val.hash_into(&mut h);
            }
            for c in 0..num_ch {
                match self.channels[self.channel_flat_index(dense, ChannelId(c))] {
                    None => h.update(&[0]),
                    Some(exec) => {
                        hash_execution(&mut h, exec);
                    }
                }
            }
            for &cd in &self.cooldowns[dense * ac_stride..(dense + 1) * ac_stride] {
                h.update(&cd.0.to_le_bytes());
            }
            for &age in &self.waiting_ages[dense * qp_stride..(dense + 1) * qp_stride] {
                h.update(&age.to_le_bytes());
            }
        }

        hash_groups(
            &mut h,
            &self.group_ids[..self.live_groups],
            &self.group_slots,
            self.brain.group_slots().len(),
        );
        // Active leases hashed in `O(L)` linear time via `active_lease_slots` (`lease_id ASC`).
        h.update(&(self.live_leases as u64).to_le_bytes());
        for &slot in &self.active_lease_slots[..self.live_leases] {
            let lease = self.leases[slot as usize];
            hash_lease(&mut h, &lease);
        }

        hash_queues(
            &mut h,
            &self.pending_feedback[..self.pending_feedback_len],
            &self.pending_events[..self.pending_events_len],
            &self.pending_invalidations[..self.pending_invalidations_len],
            &self.pending_ext_mandatory[..self.pending_ext_mandatory_len],
            &self.pending_external_proposals[..self.pending_external_proposals_len],
            &self.committed_events[..self.committed_events_len],
        );
        h.finalize()
    }

    pub(super) fn stage0_hasher(
        &self,
        tick: Tick,
        fb_len: usize,
        decision_set: DecisionSet,
        selection: SelectionPolicy,
        overlay_hash: Option<[u8; 32]>,
    ) -> CanonicalHasher {
        let mut h = CanonicalHasher::new(b"stage.0.freeze.v1");
        h.update(&tick.0.to_le_bytes());
        h.update(&self.canonical_digest());
        match decision_set {
            DecisionSet::All => h.update(&[0]),
            DecisionSet::Only(id) => {
                h.update(&[1]);
                h.update(&id.0.to_le_bytes());
            }
        }
        match selection {
            SelectionPolicy::ArgMax => h.update(&[0]),
            SelectionPolicy::TopKSoftmax {
                k,
                temperature,
                min_score_ratio,
                seed,
                resample_incumbent,
            } => {
                h.update(&[1, k]);
                h.update(&temperature.to_bits().to_le_bytes());
                h.update(&min_score_ratio.to_bits().to_le_bytes());
                h.update(&seed.to_le_bytes());
                h.update(&[u8::from(resample_incumbent)]);
            }
            SelectionPolicy::TopKFallback { k } => h.update(&[2, k]),
        }
        h.update(overlay_hash.as_slice().as_flattened());
        h.update(&(fb_len as u64).to_le_bytes());
        for i in 0..fb_len {
            let fb = self.feedback_scratch[i];
            h.update(&fb.key.agent.0.to_le_bytes());
            h.update(&fb.key.activation.0.to_le_bytes());
            h.update(&[fb.key.channel.0, fb.status as u8]);
            h.update(&fb.key.execution.0.to_le_bytes());
        }
        h
    }
    pub(super) fn stage1_digest(&self, tick: Tick, stamp: u64, work_len: usize) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"stage.1.mandatory.v1");
        h.update(&tick.0.to_le_bytes());
        h.update(&(work_len as u64).to_le_bytes());
        for i in 0..work_len {
            let wi = self.work_list[i];
            let ov = &self.staged_overrides[wi.agent_idx.0 as usize];
            h.update(&wi.agent_id.0.to_le_bytes());
            h.update(&[u8::from(wi.is_mandatory), u8::from(wi.is_optional)]);
            if ov.stamp == stamp {
                h.update(&[u8::from(ov.scope_changed)]);
                h.update(&ov.new_scope.0.to_le_bytes());
                h.update(&ov.new_activation.0.to_le_bytes());
                h.update(&ov.exited_channel_mask.to_le_bytes());
                for c in 0..self.brain.num_channels() {
                    if ov.exited_channel_mask & (1 << c) != 0 {
                        h.update(&[ov.exit_reasons[usize::from(c)] as u8]);
                    }
                }
                h.update(&ov.applied_transition_len.to_le_bytes());
                let mut cursor = ov.first_transition;
                while cursor != NO_STAGED_TRANSITION {
                    let node = self.staged_transitions[cursor as usize];
                    h.update(&node.tr_idx.to_le_bytes());
                    h.update(&node.activation.0.to_le_bytes());
                    cursor = node.next;
                }
            }
        }
        h.finalize()
    }

    pub(crate) fn hash_merged_proposals(tick: Tick, proposals: &[ActionProposal]) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"stage.2.proposals.v1");
        h.update(&tick.0.to_le_bytes());
        h.update(&(proposals.len() as u64).to_le_bytes());
        for p in proposals {
            hash_proposal(p, &mut h);
        }
        h.finalize()
    }

    pub(crate) fn hash_local_winners(
        tick: Tick,
        proposals: &[ActionProposal],
        winners: &[LocalWinner],
    ) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"stage.3.local.v1");
        h.update(&tick.0.to_le_bytes());
        let selected = winners.iter().filter(|w| w.decision != Decision::Blocked);
        h.update(&(selected.clone().count() as u64).to_le_bytes());
        for w in selected {
            hash_proposal(&proposals[w.proposal_index as usize], &mut h);
            h.update(&w.preempted_mask.to_le_bytes());
            h.update(&[u8::from(w.is_same_pair_renewal), u8::from(w.accepted())]);
        }
        h.finalize()
    }

    pub(crate) fn hash_stage4_verdicts(
        tick: Tick,
        proposals: &[ActionProposal],
        winners: &[LocalWinner],
    ) -> [u8; 32] {
        let mut h = CanonicalHasher::new(b"stage.4.quota.v1");
        h.update(&tick.0.to_le_bytes());
        h.update(&(winners.len() as u64).to_le_bytes());
        for w in winners {
            hash_proposal(&proposals[w.proposal_index as usize], &mut h);
            h.update(&w.preempted_mask.to_le_bytes());
            h.update(&[u8::from(w.is_same_pair_renewal), u8::from(w.accepted())]);
            for id in w.lease_ids() {
                h.update(&id.to_le_bytes());
            }
            h.update(&[w.denied_pool_mask]);
            h.update(
                &w.lease_expiry(tick, &proposals[w.proposal_index as usize])
                    .0
                    .to_le_bytes(),
            );
        }
        h.finalize()
    }

    /// Compute the canonical pre-filter BLAKE3 digest of currently committed intents
    /// ([`Kernel::committed_slots`] and [`Kernel::committed_events`]) in
    /// `O(committed_slots + committed_events)` time with zero allocations.
    ///
    /// Matches StageId::IntentPublication immediately after publish. Compare before
    /// out-of-tick despawns, which change live slots but preserve the last tick's edges.
    pub fn intent_digest(&self) -> [u8; 32] {
        intent_stream_digest(
            self.brain.hash(),
            self.min_next_tick,
            self.committed_slots_len,
            self.committed_slots().iter().copied(),
            self.committed_events(),
        )
    }
}

pub(crate) fn intent_stream_digest(
    brain_hash: [u8; 32],
    min_next_tick: Tick,
    count: usize,
    slots: impl Iterator<Item = IntentSlot>,
    events: &[IntentEvent],
) -> [u8; 32] {
    let mut h = CanonicalHasher::new(b"kernel.intent.v1");
    h.update(&brain_hash);
    h.update(&min_next_tick.0.to_le_bytes());
    hash_intent_stream(count, slots, events, &mut h);
    h.finalize()
}

fn hash_proposal(p: &ActionProposal, h: &mut CanonicalHasher) {
    h.update(&p.agent.0.to_le_bytes());
    h.update(&[p.channel.0, u8::from(p.is_incumbent)]);
    h.update(&p.action.0.to_le_bytes());
    h.update_target_key(p.target);
    h.update(&p.priority.to_le_bytes());
    h.update(&p.resources.0.to_le_bytes());
    h.update(&p.utility.to_bits().to_le_bytes());
    for word in p.quota_bindings.as_array() {
        h.update(&word.to_le_bytes());
    }
    h.update(&p.quota_lease_ticks.0.to_le_bytes());
}

pub(crate) fn hash_intent_slot(slot: IntentSlot, h: &mut CanonicalHasher) {
    h.update(&slot.key.agent.0.to_le_bytes());
    h.update(&slot.key.activation.0.to_le_bytes());
    h.update(&[slot.key.channel.0]);
    h.update(&slot.key.execution.0.to_le_bytes());
    h.update(&slot.action.0.to_le_bytes());
    h.update_target_key(slot.target);
    h.update(&slot.resources.0.to_le_bytes());
}

pub(crate) fn hash_intent_event(ev: &IntentEvent, h: &mut CanonicalHasher) {
    match *ev {
        IntentEvent::Enter(slot, delivery) => {
            h.update(&[0]);
            hash_intent_slot(slot, h);
            match delivery {
                EffectDelivery::Continuous => h.update(&[0]),
                EffectDelivery::DeduplicatedEdge { effect_id } => {
                    h.update(&[1]);
                    h.update(&effect_id.0.to_le_bytes());
                }
                EffectDelivery::DeferredUntilSettlement => h.update(&[2]),
            }
        }
        IntentEvent::Exit(key, reason) => {
            h.update(&[1]);
            h.update(&key.agent.0.to_le_bytes());
            h.update(&key.activation.0.to_le_bytes());
            h.update(&[key.channel.0, reason as u8]);
            h.update(&key.execution.0.to_le_bytes());
        }
    }
}

fn hash_intent_stream(
    slot_count: usize,
    slots: impl Iterator<Item = IntentSlot>,
    events: &[IntentEvent],
    h: &mut CanonicalHasher,
) {
    h.update(&(slot_count as u64).to_le_bytes());
    let mut hashed = 0usize;
    for slot in slots {
        hash_intent_slot(slot, h);
        hashed += 1;
    }
    debug_assert_eq!(hashed, slot_count);
    h.update(&(events.len() as u64).to_le_bytes());
    for ev in events {
        hash_intent_event(ev, h);
    }
}

// Live and snapshot state use identical canonical field encodings. The caller
// supplies the logical order and projects transient slots for each activation.
pub(crate) fn state_digest(
    brain: [u8; 32],
    config: [u8; 32],
    min_next_tick: Tick,
    next_activation_id: u64,
    next_execution_id: u64,
    next_lease_id: u64,
    agent_count: usize,
) -> CanonicalHasher {
    let mut h = CanonicalHasher::new(b"kernel.state.v1");
    h.update(&brain);
    h.update(&config);
    h.update(&min_next_tick.0.to_le_bytes());
    h.update(&next_activation_id.to_le_bytes());
    h.update(&next_execution_id.to_le_bytes());
    h.update(&next_lease_id.to_le_bytes());
    h.update(&(agent_count as u64).to_le_bytes());
    h
}

pub(crate) fn hash_agent(h: &mut CanonicalHasher, a: AgentHeader) {
    h.update(&a.id.0.to_le_bytes());
    h.update(&a.group.0.to_le_bytes());
    h.update(&a.phase_slot.0.to_le_bytes());
    h.update(&a.cadence_period.to_le_bytes());
    h.update(&a.active_scope.0.to_le_bytes());
    h.update(&a.activation_id.0.to_le_bytes());
    h.update(&a.last_optional_tick.to_le_bytes());
    h.update(&[u8::from(a.sleeping)]);
}

pub(crate) fn hash_execution(h: &mut CanonicalHasher, exec: ActiveExecution) {
    h.update(&[1]);
    h.update(&exec.execution_id.0.to_le_bytes());
    h.update(&exec.activation_id.0.to_le_bytes());
    h.update(&exec.action.0.to_le_bytes());
    h.update_target_key(exec.target);
    h.update(&exec.resources.0.to_le_bytes());
    h.update(&exec.priority.to_le_bytes());
    h.update(&exec.started_tick.0.to_le_bytes());
    h.update(&exec.commit_until.0.to_le_bytes());
    match exec.deadline {
        None => h.update(&[0]),
        Some(d) => {
            h.update(&[1]);
            h.update(&d.0.to_le_bytes());
        }
    }
    for id in exec.lease_ids {
        h.update(&id.to_le_bytes());
    }
}

pub(crate) fn hash_lease(h: &mut CanonicalHasher, lease: &LeaseRecord) {
    h.update(&lease.lease_id.to_le_bytes());
    h.update(&lease.key.pool.0.to_le_bytes());
    match lease.key.group {
        None => h.update(&[0]),
        Some(s) => {
            h.update(&[1]);
            h.update(&s.0.to_le_bytes());
        }
    }
    h.update_target_key(lease.key.target);
    h.update(&lease.owner.agent.0.to_le_bytes());
    h.update(&lease.owner.activation.0.to_le_bytes());
    h.update(&[lease.owner.channel.0]);
    h.update(&lease.owner.execution.0.to_le_bytes());
    h.update(&lease.expires_at.0.to_le_bytes());
}

pub(crate) fn hash_queues(
    h: &mut CanonicalHasher,
    pending_feedback: &[ActionFeedback],
    pending_events: &[AgentEvent],
    pending_invalidations: &[AgentInvalidation],
    pending_ext_mandatory: &[ExtensionMandatoryItem],
    pending_external_proposals: &[ActionProposal],
    committed_events: &[IntentEvent],
) {
    h.update(&(pending_feedback.len() as u64).to_le_bytes());
    for fb in pending_feedback {
        h.update(&fb.key.agent.0.to_le_bytes());
        h.update(&fb.key.activation.0.to_le_bytes());
        h.update(&[fb.key.channel.0]);
        h.update(&fb.key.execution.0.to_le_bytes());
        h.update(&[fb.status as u8]);
    }
    h.update(&(pending_events.len() as u64).to_le_bytes());
    for ev in pending_events {
        h.update(&ev.agent.0.to_le_bytes());
        h.update(&ev.event_code.to_le_bytes());
    }
    h.update(&(pending_invalidations.len() as u64).to_le_bytes());
    for inv in pending_invalidations {
        h.update(&inv.agent.0.to_le_bytes());
        match inv.channel {
            None => h.update(&[0]),
            Some(c) => h.update(&[1, c.0]),
        }
    }
    h.update(&(pending_ext_mandatory.len() as u64).to_le_bytes());
    for ex in pending_ext_mandatory {
        h.update(&ex.agent.0.to_le_bytes());
        h.update(&ex.tag.to_le_bytes());
    }
    h.update(&(pending_external_proposals.len() as u64).to_le_bytes());
    for prop in pending_external_proposals {
        hash_proposal(prop, h);
    }
    h.update(&(committed_events.len() as u64).to_le_bytes());
    for ev in committed_events {
        hash_intent_event(ev, h);
    }
}

pub(crate) fn hash_groups(
    h: &mut CanonicalHasher,
    ids: &[GroupId],
    slots: &[SlotValue],
    stride: usize,
) {
    h.update(&(ids.len() as u64).to_le_bytes());
    for (i, id) in ids.iter().enumerate() {
        h.update(&id.0.to_le_bytes());
        for v in &slots[i * stride..(i + 1) * stride] {
            v.hash_into(h);
        }
    }
}
