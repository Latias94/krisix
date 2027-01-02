use super::*;
use alloc::sync::Arc;

fn compatible(old: &CompiledBrain<'_>, new: &CompiledBrain<'_>) -> bool {
    let kinds_match = |a: &[crate::brain::SlotDef], b: &[crate::brain::SlotDef]| {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.initial.same_kind(b.initial))
    };
    old.num_channels() == new.num_channels()
        && old.scopes().len() == new.scopes().len()
        && old
            .scopes()
            .iter()
            .zip(new.scopes())
            .all(|(a, b)| a.parent == b.parent && a.depth == b.depth)
        && old.actions().len() == new.actions().len()
        && old.actions().iter().zip(new.actions()).all(|(a, b)| {
            a.id == b.id
                && a.channel == b.channel
                && a.targeted == b.targeted
                && a.quota_bindings == b.quota_bindings
                && a.cooldown_group == b.cooldown_group
                && a.delivery == b.delivery
        })
        && old.quota_pools().len() == new.quota_pools().len()
        && old
            .quota_pools()
            .iter()
            .zip(new.quota_pools())
            .all(|(a, b)| a.keying == b.keying)
        && kinds_match(old.transient_slots(), new.transient_slots())
        && old.group_slots() == new.group_slots()
        && old.num_cooldown_groups() == new.num_cooldown_groups()
        && kinds_match(old.persistent_slots(), new.persistent_slots())
}

impl Kernel<'static, 'static> {
    /// Replace a structurally compatible brain between ticks. Validate live executions,
    /// quotas, and pending proposals before touching state. Recompute deadlines from
    /// original start ticks and refresh resource masks on live slots and retained enters.
    /// Existing leases keep their expiration ticks. A shorter lease duration must
    /// still allow every live lease as of the last committed tick.
    /// Current slot values survive. New transient defaults apply on the next activation.
    /// A larger transition table may require a one-time scratch allocation.
    pub fn try_hot_reload_brain(
        &mut self,
        new_brain: Arc<CompiledBrain<'static>>,
    ) -> Result<(), KrisixError> {
        let invalid = KrisixError::InvalidBrain;
        if !compatible(&self.brain, &new_brain) {
            return Err(invalid);
        }
        let req = KernelRequirements::compute(&new_brain, self.config)?;
        for p in &self.pending_external_proposals[..self.pending_external_proposals_len] {
            Self::validate_proposal_for(&new_brain, p).map_err(|_| invalid)?;
        }
        let stride = usize::from(new_brain.num_channels());
        for (i, agent) in self.agents[..self.live_agents].iter().enumerate() {
            let actions = new_brain.scopes()[usize::from(agent.active_scope.0)]
                .actions
                .slice(new_brain.scope_actions())
                .ok_or(invalid)?;
            let mut used = crate::intent::ResourceMask::NONE;
            for exec in self.channels[i * stride..(i + 1) * stride].iter().flatten() {
                let def = &new_brain.actions()[usize::from(exec.action.0)];
                if !actions.contains(&exec.action)
                    || used.intersects(def.resources)
                    || exec
                        .started_tick
                        .checked_add(def.min_commit_ticks)
                        .is_none()
                    || def.max_duration_ticks.is_some_and(|d| {
                        exec.started_tick
                            .checked_add(d)
                            .is_none_or(|t| t < self.min_next_tick)
                    })
                {
                    return Err(invalid);
                }
                for (slot, id) in exec.leases() {
                    let lease = self.leases.get(slot as usize).ok_or(invalid)?;
                    if !lease.active
                        || lease.lease_id != id
                        || lease.owner != exec.feedback_key(agent.id, def.channel)
                        || lease.expires_at
                            > restore::max_lease_expires(self.min_next_tick, def.quota_lease_ticks)
                    {
                        return Err(invalid);
                    }
                }
                used |= def.resources;
            }
        }
        restore::validate_counts(
            restore::lease_hash,
            self.active_lease_slots[..self.live_leases]
                .iter()
                .map(|&i| {
                    let key = self.leases[i as usize].key;
                    (
                        key,
                        new_brain.quota_pools()[usize::from(key.pool.0)].capacity,
                    )
                }),
        )
        .map_err(|_| invalid)?;
        if req.staged_transitions > self.staged_transitions.len() {
            self.staged_transitions =
                MutBuf::owned_filled(req.staged_transitions, StagedTransitionNode::default());
        }
        // Materialize old defaults before swapping the brain. Restored agents already
        // have current stamps and must behave identically to never-restored agents.
        let defaults = self.brain.transient_slots();
        for (i, agent) in self.agents[..self.live_agents].iter().enumerate() {
            for (j, def) in defaults.iter().enumerate() {
                let entry = &mut self.transient_slots[i * defaults.len() + j];
                if entry.stamp != agent.activation_id {
                    *entry = TransientSlotEntry {
                        stamp: agent.activation_id,
                        value: def.initial,
                    };
                }
            }
        }
        self.exec_heap.clear(&mut self.exec_heap_pos);
        for (flat, entry) in self.channels[..self.live_agents * stride]
            .iter_mut()
            .enumerate()
        {
            let Some(exec) = entry else {
                continue;
            };
            let def = &new_brain.actions()[usize::from(exec.action.0)];
            exec.priority = def.priority;
            exec.resources = def.resources;
            exec.commit_until = exec
                .started_tick
                .checked_add(def.min_commit_ticks)
                .expect("validated commit window");
            exec.deadline = def
                .max_duration_ticks
                .and_then(|d| exec.started_tick.checked_add(d));
            if let Some(deadline) = exec.deadline {
                self.exec_heap
                    .upsert(
                        &mut self.exec_heap_nodes,
                        &mut self.exec_heap_pos,
                        DeadlineEntry {
                            deadline,
                            handle: flat as u32,
                            generation: exec.execution_id.0,
                        },
                    )
                    .expect("one reserved deadline per channel");
            }
        }
        for slot in self.committed_slots[..self.committed_slots_len]
            .iter_mut()
            .chain(
                self.committed_events[..self.committed_events_len]
                    .iter_mut()
                    .filter_map(|e| match e {
                        IntentEvent::Enter(slot, _) => Some(slot),
                        _ => None,
                    }),
            )
        {
            slot.resources = new_brain.actions()[usize::from(slot.action.0)].resources;
        }
        self.brain = BrainRef::Shared(new_brain);
        self.planned_tick = None;
        self.bump_epoch();
        Ok(())
    }
}
