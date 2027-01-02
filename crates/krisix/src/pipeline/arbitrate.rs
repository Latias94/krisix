use super::*;

// At most one entry per channel, regardless of the number of cooldown groups.
#[derive(Default)]
struct LocalClaims {
    channels: u32,
    resources: u32,
    preemptions: u32,
    entries: [ActionId; crate::brain::MAX_CHANNELS as usize],
    count: usize,
}

impl LocalClaims {
    fn record(&mut self, p: &ActionProposal, mask: u32, grouped_entry: bool) {
        self.channels |= 1 << p.channel.0;
        self.resources |= p.resources.0;
        self.preemptions |= mask;
        if grouped_entry {
            self.entries[self.count] = p.action;
            self.count += 1;
        }
    }
}

#[derive(Default)]
struct QuotaRound {
    requests: usize,
    granted: u32,
    renewed: u32,
    denied: u32,
    capacity_freed: bool,
}

#[derive(Clone, Copy)]
struct FrozenOccupancy {
    keys: usize,
    leases: usize,
}

#[inline(always)]
fn sort_small_by<T>(slice: &mut [T], mut cmp: impl FnMut(&T, &T) -> core::cmp::Ordering) {
    if slice.len() == 2 {
        if cmp(&slice[1], &slice[0]) == core::cmp::Ordering::Less {
            slice.swap(0, 1);
        }
    } else if slice.len() > 2 && !slice.is_sorted_by(|a, b| cmp(a, b).is_le()) {
        slice.sort_unstable_by(cmp);
    }
}

// The source boundary tags the two runs without changing ActionProposal. Within
// each channel compare the current IAUS head against the best external priority.
// Use the not-yet-live winner rows for the source-to-destination permutation.
fn merge_external(proposals: &mut [ActionProposal], iaus_len: usize, rows: &mut [LocalWinner]) {
    let key = |p: &ActionProposal| (p.agent, p.channel);
    proposals[iaus_len..].sort_unstable_by(|a, b| key(a).cmp(&key(b)).then_with(|| b.cmp_local(a)));
    if iaus_len == 0 {
        return;
    }
    let (mut worker, mut external) = (0, iaus_len);
    for dest in 0..proposals.len() {
        let take_worker = worker < iaus_len
            && (external == proposals.len() || {
                let (a, b) = (&proposals[worker], &proposals[external]);
                key(a).cmp(&key(b)).then_with(|| b.cmp_local(a)).is_le()
            });
        let src = if take_worker {
            &mut worker
        } else {
            &mut external
        };
        rows[*src].proposal_index = dest as u32;
        *src += 1;
    }
    for i in 0..proposals.len() {
        while rows[i].proposal_index as usize != i {
            let dest = rows[i].proposal_index as usize;
            proposals.swap(i, dest);
            rows.swap(i, dest);
        }
    }
}

// A fallback channel is a queue in attempt order. Compare only queue heads
// by local priority. Comparing same-channel and cross-channel pairs with two
// different comparators in one sort would not define a transitive order.
struct ChannelHeads {
    next: [usize; crate::brain::MAX_CHANNELS as usize],
    mask: u32,
    end: usize,
}
impl ChannelHeads {
    fn new(proposals: &[ActionProposal], range: Range<usize>) -> Self {
        let mut heads = Self {
            next: [0; crate::brain::MAX_CHANNELS as usize],
            mask: 0,
            end: range.end,
        };
        for i in range.rev() {
            let channel = proposals[i].channel.0;
            heads.mask |= 1 << channel;
            heads.next[usize::from(channel)] = i;
        }
        heads
    }
    fn pop<const PROBE: bool>(
        &mut self,
        proposals: &[ActionProposal],
        rows: &[LocalWinner],
    ) -> Option<usize> {
        let mut mask = self.mask;
        let mut best: Option<usize> = None;
        while mask != 0 {
            let c = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let index = &mut self.next[c];
            while *index < self.end
                && usize::from(proposals[*index].channel.0) == c
                && rows[*index].decision.excluded(PROBE)
            {
                *index += 1;
            }
            if *index == self.end || usize::from(proposals[*index].channel.0) != c {
                self.mask &= !(1 << c);
            } else if best.is_none_or(|prev| proposals[*index].cmp_local(&proposals[prev]).is_gt())
            {
                best = Some(*index);
            }
        }
        if let Some(i) = best {
            self.next[usize::from(proposals[i].channel.0)] += 1;
        }
        best
    }
}

fn coalesce(rows: &mut [(LeaseKey, u32)]) -> usize {
    rows.sort_unstable_by_key(|row| row.0);
    let mut len = 0;
    for i in 0..rows.len() {
        if len != 0 && rows[len - 1].0 == rows[i].0 {
            rows[len - 1].1 += rows[i].1;
        } else {
            rows[len] = rows[i];
            len += 1;
        }
    }
    len
}

impl<'b, 's> Kernel<'b, 's> {
    /// Stages 3 & 4 (Prepare phase of the ADR-0007 joint publication barrier):
    /// validates all worker and external proposals, resolves per-agent channels and atomic
    /// [`crate::intent::ResourceMask`]s, arbitrates global quota leases (crediting self-preempted
    /// leases), and validates output capacities.
    ///
    /// Retryable on failure: uses an isolated `prepare_gen` so a failed `prepare_commit` (or
    /// sibling extension failure) never corrupts Stage 1 state or committed queues.
    ///
    /// # Errors
    ///
    /// - [`KrisixError::InvalidInput`]: `plan` is stale, any [`BatchOutput`] failed or belongs to
    ///   another plan, or `batches` fail to partition `0..plan.work_count` with zero overlap/gaps.
    /// - [`KrisixError::CapacityExceeded`]: merged proposals, quota leases, or committed events
    ///   exceed preallocated kernel storage.
    pub fn prepare_commit(
        &mut self,
        plan: &TickPlan,
        batches: &[BatchOutput<'_>],
    ) -> Result<PreparedCommit, KrisixError> {
        self.prepare_commit_impl::<true>(plan, batches)
    }

    #[cfg(all(test, feature = "alloc"))]
    pub(crate) fn prepare_commit_naive(
        &mut self,
        plan: &TickPlan,
        batches: &[BatchOutput<'_>],
    ) -> Result<PreparedCommit, KrisixError> {
        self.prepare_commit_impl::<false>(plan, batches)
    }

    fn prepare_commit_impl<const FAST: bool>(
        &mut self,
        plan: &TickPlan,
        batches: &[BatchOutput<'_>],
    ) -> Result<PreparedCommit, KrisixError> {
        if self.instance_id != plan.instance_id
            || self.planned_tick != Some(plan.tick)
            || self.plan_gen != plan.plan_gen
        {
            return Err(KrisixError::InvalidInput);
        }
        let stamp = plan.plan_gen;
        let tick = plan.tick;

        self.advance_prepare_generation();

        // Validate batch plan bindings, completion status, and exact disjoint coverage of
        // `0..self.staged_work_len` (zero allocations, independent of worker count or order).
        let mut covered_work = 0usize;
        for (bi, batch) in batches.iter().enumerate() {
            if !batch.completed
                || batch.instance_id != self.instance_id
                || batch.tick != tick
                || batch.plan_gen != stamp
                || batch.range_start > batch.range_end
                || batch.range_end > self.staged_work_len
            {
                return Err(KrisixError::InvalidInput);
            }
            let span = batch.range_end - batch.range_start;
            if span == 0 {
                continue;
            }
            covered_work = covered_work
                .checked_add(span)
                .ok_or(KrisixError::InvalidInput)?;
            for other in &batches[..bi] {
                if other.range_start < other.range_end
                    && batch.range_end > other.range_start
                    && other.range_end > batch.range_start
                {
                    return Err(KrisixError::InvalidInput);
                }
            }
        }
        if covered_work != self.staged_work_len {
            return Err(KrisixError::InvalidInput);
        }

        // Gather and validate all worker and external proposals against bound `ActionDef`.
        // External proposals that fail *structural* validation fail the batch, whereas temporal
        // runtime ineligibility (agent despawned, active/same-tick cooldown, or Stage 1 scope
        // transition removing the action) cleanly declines that proposal in arbitration so one
        // agent's cooldown or scope switch never aborts the entire simulation tick.
        let mut merged_len = 0usize;
        let mut staged_trace_len = 0;
        for batch in batches {
            // Check the reservation independent of trace mode, including manually
            // supplied batches with more worker slots than the kernel reserved.
            if batch.proposal_len > self.trace_scratch.len() - merged_len {
                return Err(KrisixError::CapacityExceeded);
            }
            if batch.trace_len != 0 {
                let end = staged_trace_len + batch.trace_len;
                self.trace_scratch
                    .get_mut(staged_trace_len..end)
                    .ok_or(KrisixError::CapacityExceeded)?
                    .copy_from_slice(&batch.traces[..batch.trace_len]);
                staged_trace_len = end;
            }
            for i in 0..batch.proposal_len {
                let p = batch.proposals[i];
                self.validate_proposal_static(&p)?;
                if merged_len >= self.merged_proposals.len() {
                    return Err(KrisixError::CapacityExceeded);
                }
                self.merged_proposals[merged_len] = p;
                merged_len += 1;
            }
        }
        let iaus_len = merged_len;
        let ext_prop_len = self.pending_external_proposals_len;
        for i in 0..ext_prop_len {
            let mut p = self.pending_external_proposals[i];
            if !plan.decision_set.admits(p.agent) {
                return Err(KrisixError::InvalidInput);
            }
            self.validate_proposal_static(&p)?;
            if !self.external_proposal_eligible(&mut p, tick, stamp)? {
                continue;
            }
            if merged_len >= self.merged_proposals.len() {
                return Err(KrisixError::CapacityExceeded);
            }
            self.merged_proposals[merged_len] = p;
            merged_len += 1;
        }

        // Strict canonical sort independent of worker count, split boundaries, or completion order.
        // When worker batches arrive in ascending `AgentId` order (the steady-state common path),
        // sort only each agent's tiny slice instead of running a global `O(N log N)` sort.
        let proposals = &mut self.merged_proposals[..merged_len];
        let fallback = matches!(plan.selection, SelectionPolicy::TopKFallback { k: 2.. });
        if fallback {
            let candidate = |p: &ActionProposal| ScoredCandidate {
                action: p.action,
                target: p.target,
                priority: p.priority,
                is_incumbent: p.is_incumbent,
                utility: p.utility,
            };
            proposals[..iaus_len].sort_unstable_by(|a, b| {
                (a.agent, a.channel)
                    .cmp(&(b.agent, b.channel))
                    .then_with(|| candidate(b).cmp_rank(&candidate(a)))
            });
            if iaus_len < merged_len {
                merge_external(proposals, iaus_len, &mut self.local_winners[..merged_len]);
            }
        } else if proposals.is_sorted_by_key(|p| p.agent) {
            for slice in proposals.chunk_by_mut(|a, b| a.agent == b.agent) {
                sort_small_by(slice, |a, b| b.cmp_local(a));
            }
        } else {
            proposals.sort_unstable_by(|a, b| a.agent.cmp(&b.agent).then_with(|| b.cmp_local(a)));
        }

        let stage2_digest = if plan.record_digests {
            Self::hash_merged_proposals(tick, &self.merged_proposals[..merged_len])
        } else {
            [0u8; 32]
        };

        // Keep a scratch row at the same index as each sorted proposal until the
        // final verdicts are sorted. Each retry permanently excludes at least
        // one denied proposal, bounding retries by the number of proposals.
        let mut cursor = 0;
        let mut id_cursor = 0;
        while cursor < merged_len {
            let agent = self.merged_proposals[cursor].agent;
            let end = self.agent_end(cursor, merged_len);
            let idx =
                id_map_find_monotonic(&self.id_map[..self.live_agents], &mut id_cursor, agent)
                    .ok_or(KrisixError::InvalidInput)?;
            for row in &mut self.local_winners[cursor..end] {
                row.decision = Decision::Blocked;
            }
            self.select_local::<false>(cursor..end, idx, tick, stamp, fallback);
            cursor = end;
        }
        let stage3_digest = if plan.record_digests {
            Self::hash_local_winners(
                tick,
                &self.merged_proposals[..merged_len],
                &self.local_winners[..merged_len],
            )
        } else {
            [0; 32]
        };

        let mut quotas_denied = 0u64;
        let (quotas_granted, quotas_renewed) = if self.brain.quota_pools().is_empty()
            && self.live_leases == 0
        {
            (0, 0)
        } else {
            let mut frozen = None;
            let dual = self.merged_proposals[..merged_len]
                .iter()
                .any(|p| p.quota_bindings.len() == 2);
            loop {
                let round = self.resolve_quotas(merged_len, tick, stamp, &mut frozen)?;
                quotas_denied += u64::from(round.denied);
                // IAUS ranks by utility first. A later fallback on the same key
                // can have higher quota priority, so it must compete explicitly.
                if FAST && !dual && !fallback && round.denied != 0 && !round.capacity_freed {
                    quotas_denied +=
                        self.skip_stable_denials(round.requests, merged_len, tick, stamp);
                }
                if round.denied == 0 || !self.retry_denied_agents(merged_len, tick, stamp, fallback)
                {
                    break (round.granted, round.renewed);
                }
                if !FAST {
                    frozen = None;
                }
                self.advance_prepare_generation();
            }
        };
        // Keep blocked rows for the public verdict stream, including losing channels.
        let winners_len = merged_len;
        // Validate execution ID overflow, deadline arithmetic, and exact upper bound on events (`O(W)`).
        let mut new_exec_count = 0u64;
        let mut expected_events = self.staged_exited_channels_count;
        #[cfg(debug_assertions)]
        {
            let mut counted = 0usize;
            for i in 0..self.staged_work_len {
                let dense = self.work_list[i].agent_idx.0 as usize;
                let ov = &self.staged_overrides[dense];
                if ov.stamp == stamp {
                    counted += ov.exited_channel_mask.count_ones() as usize;
                }
            }
            debug_assert_eq!(expected_events, counted);
        }
        // Sort winners in canonical commit order now so we can compute exact per-agent union of
        // preempted channels without double counting and prepare Stage 4 digest deterministically.
        // Because `merged_proposals` is sorted by `agent ASC`,
        // `local_winners[..winners_len]` is already grouped by `agent_idx`: sort per-agent slices only.
        {
            let proposals = &self.merged_proposals[..merged_len];
            let winners_slice = &mut self.local_winners[..winners_len];
            debug_assert!(
                winners_slice.is_sorted_by_key(|w| proposals[w.proposal_index as usize].agent)
            );
            let order = |a: &LocalWinner, b: &LocalWinner| {
                let pa = &proposals[a.proposal_index as usize];
                let pb = &proposals[b.proposal_index as usize];
                (pa.channel, !a.accepted())
                    .cmp(&(pb.channel, !b.accepted()))
                    .then_with(|| a.proposal_index.cmp(&b.proposal_index))
            };
            for slice in winners_slice.chunk_by_mut(|a, b| a.agent_idx == b.agent_idx) {
                sort_small_by(slice, order);
            }
        }
        let mut next_exec_id = self.next_execution_id;
        let mut wi = 0usize;
        while wi < winners_len {
            let agent_idx = self.local_winners[wi].agent_idx;
            let dense = agent_idx.0 as usize;
            let mut agent_preempt_union = 0u32;
            while wi < winners_len && self.local_winners[wi].agent_idx == agent_idx {
                let w = &mut self.local_winners[wi];
                let prop = self.merged_proposals[w.proposal_index as usize];
                if !w.accepted() {
                    w.assigned_execution = ExecutionId(0);
                } else if w.is_same_pair_renewal {
                    let flat = dense * usize::from(self.brain.num_channels())
                        + usize::from(prop.channel.0);
                    let incumbent = self.channels[flat].ok_or(KrisixError::InvalidInput)?;
                    w.assigned_execution = incumbent.execution_id;
                } else {
                    let action = &self.brain.actions()[usize::from(prop.action.0)];
                    if tick.checked_add(action.min_commit_ticks).is_none() {
                        return Err(KrisixError::InvalidInput);
                    }
                    if let Some(md) = action.max_duration_ticks
                        && tick.checked_add(md).is_none()
                    {
                        return Err(KrisixError::InvalidInput);
                    }
                    let exec_id = ExecutionId(next_exec_id);
                    next_exec_id = next_exec_id
                        .checked_add(1)
                        .ok_or(KrisixError::CapacityExceeded)?;
                    w.assigned_execution = exec_id;
                    agent_preempt_union |= w.preempted_mask;
                    new_exec_count += 1;
                    expected_events += 1;
                }
                wi += 1;
            }
            expected_events += agent_preempt_union.count_ones() as usize;
        }
        if self.next_execution_id.checked_add(new_exec_count).is_none() {
            return Err(KrisixError::CapacityExceeded);
        }
        if expected_events > self.committed_events.len() {
            return Err(KrisixError::CapacityExceeded);
        }

        let stage4_digest = if plan.record_digests {
            Self::hash_stage4_verdicts(
                tick,
                &self.merged_proposals[..merged_len],
                &self.local_winners[..winners_len],
            )
        } else {
            [0u8; 32]
        };
        self.staged_local_winners_len = winners_len;
        self.frozen_external_proposals_len = ext_prop_len;

        if staged_trace_len > 1 {
            self.trace_scratch[..staged_trace_len]
                .sort_unstable_by_key(|(e, seq)| (e.agent, e.stage_id, *seq));
        }
        Ok(PreparedCommit {
            staged_trace_len,
            tick,
            plan_gen: stamp,
            prepare_gen: self.prepare_gen,
            instance_id: self.instance_id,
            stage0_digest: plan.stage0_digest,
            stage1_digest: plan.stage1_digest,
            mandatory_count: self.staged_mandatory_count,
            optional_count: self.staged_optional_count,
            stale_feedback_count: self.staged_stale_feedback,
            quotas_granted,
            quotas_denied: u32::try_from(quotas_denied).unwrap_or(u32::MAX),
            quotas_renewed,
            expected_events,
            has_stage_digests: plan.record_digests,
            stage2_digest,
            stage3_digest,
            stage4_digest,
        })
    }

    fn advance_prepare_generation(&mut self) {
        // Fresh prepare generation isolates Stage 3/4 release marks from Stage 1's `plan_gen`.
        // Keep `prepare_gen` within `1..(1 << 62)` so bit 0 encodes released-free vs reassigned.
        self.prepare_gen = self.prepare_gen.wrapping_add(1);
        if self.prepare_gen == 0 || self.prepare_gen >= (1u64 << 62) {
            self.prepare_lease_released_gen.fill(0);
            self.prepare_gen = 1;
        }
    }

    fn agent_end(&self, start: usize, len: usize) -> usize {
        let agent = self.merged_proposals[start].agent;
        let mut end = start + 1;
        while end < len && self.merged_proposals[end].agent == agent {
            end += 1;
        }
        end
    }

    fn retargets_during_cooldown(
        &self,
        retained: Option<ActiveExecution>,
        p: &ActionProposal,
    ) -> bool {
        retained.is_some_and(|e| {
            (e.action != p.action || e.target != p.target)
                && self.brain.actions()[usize::from(e.action.0)]
                    .exit_blocks(&self.brain.actions()[usize::from(p.action.0)])
        })
    }

    // Check both directions, including tentative exits that cannot yet release resources.
    fn cooldown_conflict(
        &self,
        dense: usize,
        claims: &LocalClaims,
        entry: ActionId,
        mask: u32,
    ) -> bool {
        let actions = self.brain.actions();
        let blocks = |mut exits: u32, entries: &[ActionId]| {
            while exits != 0 {
                let channel = ChannelId(exits.trailing_zeros() as u8);
                exits &= exits - 1;
                if let Some(old) = self.channels[self.channel_flat_index(dense, channel)]
                    && entries.iter().any(|id| {
                        actions[usize::from(old.action.0)].exit_blocks(&actions[usize::from(id.0)])
                    })
                {
                    return true;
                }
            }
            false
        };
        (actions[usize::from(entry.0)].cooldown_group.is_some()
            && blocks(claims.preemptions, &[entry]))
            || (claims.count != 0 && blocks(mask, &claims.entries[..claims.count]))
    }

    // Stage 3. A provisional quota claim blocks conflicting proposals for one
    // round only. Only unconditional winners can release retained executions.
    #[inline(always)]
    fn select_local<const PROBE: bool>(
        &mut self,
        range: Range<usize>,
        idx: AgentIdx,
        tick: Tick,
        stamp: u64,
        fallback: bool,
    ) -> LocalClaims {
        if fallback {
            let mut heads = ChannelHeads::new(&self.merged_proposals, range);
            self.select_in_order::<PROBE>(idx, tick, stamp, |proposals, rows| {
                heads.pop::<PROBE>(proposals, rows)
            })
        } else {
            let mut linear = range;
            self.select_in_order::<PROBE>(idx, tick, stamp, |_, _| linear.next())
        }
    }

    #[inline(never)]
    fn select_in_order<const PROBE: bool>(
        &mut self,
        idx: AgentIdx,
        tick: Tick,
        stamp: u64,
        mut next: impl FnMut(&[ActionProposal], &[LocalWinner]) -> Option<usize>,
    ) -> LocalClaims {
        let mut promoted = LocalClaims::default();
        let dense = idx.0 as usize;
        let ov = &self.staged_overrides[dense];
        let exited = if ov.stamp == stamp {
            ov.exited_channel_mask
        } else {
            0
        };
        let mut claims = LocalClaims::default();
        let mut preempted = 0u32;
        'proposal: while let Some(i) = next(&self.merged_proposals, &self.local_winners) {
            if self.local_winners[i].decision.excluded(PROBE) {
                continue;
            }
            let p = self.merged_proposals[i];
            if !PROBE {
                self.local_winners[i] = LocalWinner {
                    proposal_index: i as u32,
                    agent_idx: idx,
                    decision: Decision::Blocked,
                    conflict_mask: claims.resources & p.resources.0,
                    ..Default::default()
                };
            }
            let bit = 1u32 << p.channel.0;
            if claims.channels & bit != 0 || claims.resources & p.resources.0 != 0 {
                continue;
            }
            let retained = if exited & bit == 0 {
                self.channels[self.channel_flat_index(dense, p.channel)]
            } else {
                None
            };
            let renewal = retained.filter(|e| e.action == p.action && e.target == p.target);
            let mut mask = 0;
            if renewal.is_some() {
                if preempted & bit != 0 {
                    continue;
                }
            } else {
                if self.retargets_during_cooldown(retained, &p)
                    || retained.is_some_and(|e| tick < e.commit_until && p.priority <= e.priority)
                {
                    continue;
                }
                if retained.is_some() {
                    mask = bit;
                }
                if p.resources.0 != 0 {
                    for c in 0..self.brain.num_channels() {
                        let other = 1u32 << c;
                        if (bit | exited | preempted) & other != 0 {
                            continue;
                        }
                        if let Some(exec) =
                            self.channels[self.channel_flat_index(dense, ChannelId(c))]
                            && exec.resources.0 & p.resources.0 != 0
                        {
                            if p.priority <= exec.priority
                                || self.retargets_during_cooldown(Some(exec), &p)
                            {
                                if !PROBE {
                                    self.local_winners[i].conflict_mask =
                                        exec.resources.0 & p.resources.0;
                                }
                                continue 'proposal;
                            }
                            mask |= other;
                        }
                    }
                }
                if self.brain.num_cooldown_groups() != 0
                    && self.cooldown_conflict(dense, &claims, p.action, mask)
                {
                    continue;
                }
            }
            let grouped_entry = renewal.is_none()
                && self.brain.actions()[usize::from(p.action.0)]
                    .cooldown_group
                    .is_some();
            claims.record(&p, mask, grouped_entry);
            let decision = if !p.quota_bindings.is_empty() {
                Decision::Provisional
            } else {
                preempted |= mask;
                Decision::Accepted
            };
            if PROBE {
                if self.local_winners[i].decision == Decision::Blocked {
                    promoted.record(&p, mask, grouped_entry);
                }
                continue;
            }
            self.local_winners[i] = LocalWinner {
                conflict_mask: 0,
                assigned_execution: ExecutionId(0),
                first_lease_id: renewal.map_or(0, |e| e.lease_ids[0]),
                denied_pool_mask: 0,
                proposal_index: i as u32,
                agent_idx: idx,
                preempted_mask: mask,
                lease_slots: renewal.map_or([NO_LEASE_SLOT; 2], |e| e.lease_slots),
                is_same_pair_renewal: renewal.is_some(),
                decision,
            };
        }
        promoted
    }

    fn retry_denied_agents(&mut self, len: usize, tick: Tick, stamp: u64, fallback: bool) -> bool {
        let mut start = 0;
        let mut retry = false;
        while start < len {
            let end = self.agent_end(start, len);
            let group = &mut self.local_winners[start..end];
            let mut denied = None;
            let mut blocked = false;
            for w in group.iter() {
                match w.decision {
                    Decision::Provisional => denied = Some(w.agent_idx),
                    Decision::Blocked => blocked = true,
                    _ => {}
                }
            }
            if blocked && let Some(idx) = denied {
                // Replay without provisional claims, leaving grants and lease assignments
                // untouched. A blocked row can still be ineligible (e.g. commit lock).
                let promoted = self.select_local::<true>(start..end, idx, tick, stamp, fallback);
                let mut advanced = false;
                for i in start..end {
                    let p = self.merged_proposals[i];
                    let w = &self.local_winners[i];
                    if w.decision == Decision::Provisional
                        && (promoted.channels & (1 << p.channel.0) != 0
                            || promoted.resources & p.resources.0 != 0
                            || (!w.is_same_pair_renewal
                                && self.cooldown_conflict(
                                    idx.0 as usize,
                                    &promoted,
                                    p.action,
                                    w.preempted_mask,
                                )))
                    {
                        self.local_winners[i].decision = Decision::Denied;
                        advanced = true;
                    }
                }
                if advanced {
                    self.select_local::<false>(start..end, idx, tick, stamp, fallback);
                    retry = true;
                }
            }
            start = end;
        }
        retry
    }

    // With one channel per denied agent, each retry advances one independent cursor.
    // A lower-ranked claim on the same key with identical self-credit cannot fare
    // better: waiting age is fixed, grants never increase available capacity, and no incumbent
    // is renewed by these claims. Stop the entire wave BEFORE any other promotion,
    // since even one non-quota fallback can release a lease for another agent.
    fn skip_stable_denials(&mut self, requests: usize, len: usize, tick: Tick, stamp: u64) -> u64 {
        let mut pending = 0;
        for i in 0..requests {
            let req = self.quota_requests[i];
            let index = req.proposal_index as usize;
            if self.local_winners[index].decision != Decision::Provisional {
                continue;
            }
            let proposals = &self.merged_proposals[..len];
            let start = proposals[..index].partition_point(|p| p.agent < req.agent_id);
            let end = self.agent_end(index, len);
            if proposals[start..end]
                .iter()
                .any(|p| p.channel != req.channel)
            {
                return 0;
            }
            self.quota_requests[pending] = req;
            pending += 1;
        }

        if pending == 0 {
            return 0;
        }
        let mut skipped = 0;
        loop {
            let mut any_advanced = false;
            // Pass A: validate the whole skipped round before mutating any prior Provisional
            // decision. Any non-equivalent fallback aborts the entire wave cleanly.
            for i in 0..pending {
                let req = self.quota_requests[i];
                let previous = req.proposal_index as usize;
                let prev_preempted = self.local_winners[previous].preempted_mask;
                for index in previous + 1..len {
                    let p = self.merged_proposals[index];
                    if p.agent != req.agent_id {
                        break;
                    }
                    // Earlier candidates have already lost. A singleton selection applies
                    // the exact same cooldown, lock and retained resource checks.
                    let saved = self.local_winners[index];
                    self.select_local::<false>(index..index + 1, req.agent_idx, tick, stamp, false);
                    let candidate = self.local_winners[index];
                    self.local_winners[index] = saved;
                    if candidate.decision == Decision::Blocked {
                        // Pass B also visits agents that do not advance. Replaying
                        // an isolated lock failure must not erase their resource trace.
                        if candidate.conflict_mask != saved.conflict_mask {
                            return skipped;
                        }
                        continue;
                    }
                    let pool = req.keys[0].pool;
                    if p.quota_bindings.first() != Some(pool)
                        || p.resources != self.merged_proposals[previous].resources
                        || candidate.is_same_pair_renewal
                        || candidate.preempted_mask != prev_preempted
                        || lease_key_for_proposal(
                            pool,
                            self.brain.quota_pools()[usize::from(pool.0)].keying,
                            self.agents[req.agent_idx.0 as usize].group,
                            p.target,
                        ) != Some(req.keys[0])
                    {
                        return skipped;
                    }
                    any_advanced = true;
                    break;
                }
            }
            if !any_advanced {
                break;
            }
            // Pass B: commit the validated wave atomically. Advancing agents mark their
            // previous Provisional proposal Denied and promote the next equivalent proposal
            // to Provisional; non-advancing agents remain Provisional and are counted in the
            // skipped round's denial total just like the unoptimized multi-round loop.
            for i in 0..pending {
                let mut req = self.quota_requests[i];
                let previous = req.proposal_index as usize;
                for index in previous + 1..len {
                    let p = self.merged_proposals[index];
                    if p.agent != req.agent_id {
                        break;
                    }
                    self.select_local::<false>(index..index + 1, req.agent_idx, tick, stamp, false);
                    if self.local_winners[index].decision == Decision::Blocked {
                        continue;
                    }
                    self.local_winners[previous].decision = Decision::Denied;
                    self.local_winners[index].denied_pool_mask = 1;
                    req.proposal_index = index as u32;
                    self.quota_requests[i] = req;
                    break;
                }
            }
            skipped += pending as u64;
        }
        skipped
    }

    fn freeze_occupancy(&mut self, stamp: u64) -> FrozenOccupancy {
        let mut leases = 0;
        for &slot in &self.active_lease_slots[..self.live_leases] {
            let slot = slot as usize;
            if self.stage1_lease_released_gen[slot] != stamp {
                self.lease_occupancy_scratch[leases] = (self.leases[slot].key, 1);
                leases += 1;
            }
        }
        let keys = coalesce(&mut self.lease_occupancy_scratch[..leases]);
        FrozenOccupancy { keys, leases }
    }

    fn resolve_quotas(
        &mut self,
        winners_len: usize,
        tick: Tick,
        stamp: u64,
        frozen: &mut Option<FrozenOccupancy>,
    ) -> Result<QuotaRound, KrisixError> {
        let prep_gen = self.prepare_gen;
        let prep_free_tag = prep_gen << 1;
        let prep_taken_tag = prep_free_tag | 1;
        let num_ch = self.brain.num_channels();
        let pools = self.brain.quota_pools();
        let mut quota_req_len = 0;
        for (i, w) in self.local_winners[..winners_len].iter_mut().enumerate() {
            if matches!(w.decision, Decision::Blocked | Decision::Denied) {
                continue;
            }
            let p = self.merged_proposals[w.proposal_index as usize];
            let count = p.quota_bindings.len();
            if count == 0 {
                continue;
            }
            let dense = w.agent_idx.0 as usize;
            let mut keys = [LeaseKey::default(); 2];
            let mut waiting_age = 0;
            w.decision = Decision::Provisional;
            w.denied_pool_mask = 0;
            if !w.is_same_pair_renewal {
                w.lease_slots = [NO_LEASE_SLOT; 2];
                w.first_lease_id = 0;
            }
            for (j, pool) in p.quota_bindings.iter().enumerate() {
                let index = usize::from(pool.0);
                keys[j] = lease_key_for_proposal(
                    pool,
                    pools[index].keying,
                    self.agents[dense].group,
                    p.target,
                )
                .ok_or(KrisixError::InvalidInput)?;
                waiting_age = waiting_age.max(self.waiting_ages[dense * pools.len() + index]);
                if w.is_same_pair_renewal {
                    let slot = w.lease_slots[j] as usize;
                    if !self.leases.get(slot).is_some_and(|l| {
                        l.active && l.lease_id == w.lease_ids()[j] && l.key == keys[j]
                    }) || self.stage1_lease_released_gen[slot] == stamp
                    {
                        return Err(KrisixError::InvalidInput);
                    }
                }
            }
            self.quota_requests[quota_req_len] = StagedQuotaRequest {
                proposal_index: i as u32,
                agent_id: p.agent,
                agent_idx: w.agent_idx,
                channel: p.channel,
                action: p.action,
                target: p.target,
                priority: p.priority,
                utility: p.utility,
                keys,
                count,
                waiting_age,
                lease_ticks: p.quota_lease_ticks,
                renewal: w.is_same_pair_renewal,
            };
            quota_req_len += 1;
        }
        // Reserve the prefix for the frozen Stage 1 counts. Only materialize keys
        // requested this round in the tail, including newly promoted fallback keys.
        let mut round = QuotaRound {
            requests: quota_req_len,
            ..QuotaRound::default()
        };
        let base = if quota_req_len == 0 {
            FrozenOccupancy { keys: 0, leases: 0 }
        } else {
            *frozen.get_or_insert_with(|| self.freeze_occupancy(stamp))
        };
        let mut surviving_lease_count = base.leases;
        let (counts, scratch) = self.lease_occupancy_scratch.split_at_mut(base.keys);
        let mut n = 0;
        for req in &self.quota_requests[..quota_req_len] {
            for &key in &req.keys[..req.count] {
                scratch[n] = (key, 0);
                n += 1;
            }
        }
        let rows = &mut scratch[..n];
        let occ_len = coalesce(rows);
        let occupancy = &mut rows[..occ_len];
        for (key, count) in occupancy.iter_mut() {
            if let Ok(i) = counts.binary_search_by_key(key, |row| row.0) {
                *count = counts[i].1;
            }
        }

        // Mark leases released by finalized non-quota Stage 3 preemptions using `prep_gen`.
        if self.live_leases > 0 {
            for i in 0..winners_len {
                let w = self.local_winners[i];
                if w.accepted() && w.preempted_mask != 0 {
                    let dense = w.agent_idx.0 as usize;
                    let mut mask = w.preempted_mask;
                    while mask != 0 {
                        let c = mask.trailing_zeros() as u8;
                        mask &= mask - 1;
                        if let Some(exec) =
                            self.channels[dense * usize::from(num_ch) + usize::from(c)]
                        {
                            for (slot, id) in exec.leases() {
                                let slot = slot as usize;
                                if !self.leases[slot].active || self.leases[slot].lease_id != id {
                                    continue;
                                }
                                if quota_req_len != 0
                                    && self.stage1_lease_released_gen[slot] != stamp
                                    && self.prepare_lease_released_gen[slot] != prep_free_tag
                                {
                                    surviving_lease_count -= 1;
                                    let key = self.leases[slot].key;
                                    if let Ok(i) = occupancy.binary_search_by_key(&key, |row| row.0)
                                    {
                                        occupancy[i].1 -= 1;
                                    }
                                }
                                self.prepare_lease_released_gen[slot] = prep_free_tag;
                            }
                        }
                    }
                }
            }
        }

        if quota_req_len > 0 {
            let mut staged_lease_id = self.next_lease_id;
            let mut free_scan_cursor = 0usize;

            // First process idempotent renewals (consume zero extra capacity).
            for i in 0..quota_req_len {
                let req = self.quota_requests[i];
                if req.renewal {
                    tick.checked_add(req.lease_ticks)
                        .ok_or(KrisixError::InvalidInput)?;
                    let w = &mut self.local_winners[req.proposal_index as usize];
                    w.decision = Decision::Accepted;

                    round.renewed += 1;
                }
            }

            // Sort new quota requests in strict ADR-0005 arbitration order.
            self.quota_requests[..quota_req_len]
                .sort_unstable_by(StagedQuotaRequest::cmp_arbitration_order);

            for i in 0..quota_req_len {
                let req = self.quota_requests[i];
                if req.renewal {
                    continue;
                }
                let win_idx = req.proposal_index as usize;
                let w_preempted = self.local_winners[win_idx].preempted_mask;
                let dense = req.agent_idx.0 as usize;

                // Credit any surviving leases on channels this requester itself would preempt (fixes
                // capacity = 1 / max_leases self-lockout and frees capacity for later requests).
                let mut self_freed_slots = [NO_LEASE_SLOT; 64];
                let mut self_freed_len = 0usize;
                let mut credits = [0u32; 2];
                let mut mask = w_preempted;
                while mask != 0 {
                    let c = mask.trailing_zeros() as u8;
                    mask &= mask - 1;
                    if let Some(exec) = self.channels[dense * usize::from(num_ch) + usize::from(c)]
                    {
                        for (slot, id) in exec.leases() {
                            let s = slot as usize;
                            let lease = self.leases[s];
                            if lease.active
                                && lease.lease_id == id
                                && self.stage1_lease_released_gen[s] != stamp
                                && self.prepare_lease_released_gen[s] >> 1 != prep_gen
                            {
                                self_freed_slots[self_freed_len] = slot;
                                self_freed_len += 1;
                                if let Some(j) =
                                    req.keys[..req.count].iter().position(|k| *k == lease.key)
                                {
                                    credits[j] += 1;
                                }
                            }
                        }
                    }
                }
                let mut denied = 0u8;
                let mut positions = [0; 2];
                for (j, &key) in req.keys[..req.count].iter().enumerate() {
                    let pos = occupancy
                        .binary_search_by_key(&key, |e| e.0)
                        .expect("request key inserted");
                    positions[j] = pos;
                    if occupancy[pos].1 - credits[j]
                        >= self.brain.quota_pools()[usize::from(key.pool.0)].capacity
                    {
                        denied |= 1 << j;
                    }
                }
                if denied == 0
                    && self.leases.len() - (surviving_lease_count - self_freed_len) < req.count
                {
                    denied = (1 << req.count) - 1;
                }
                if denied == 0 {
                    tick.checked_add(req.lease_ticks)
                        .ok_or(KrisixError::InvalidInput)?;
                    let end_id = staged_lease_id
                        .checked_add(req.count as u64)
                        .ok_or(KrisixError::CapacityExceeded)?;

                    // Release requester's own preempted leases immediately in staged Stage 4 state
                    // and rewind `free_scan_cursor` so low freed slots are always visible to later
                    // requests without layout dependence.
                    // Only one release per matching key is offset by the new grant.
                    round.capacity_freed |=
                        self_freed_len > credits.iter().filter(|&&n| n != 0).count();
                    for &freed_slot in &self_freed_slots[..self_freed_len] {
                        let fs = freed_slot as usize;
                        let fk = self.leases[fs].key;
                        self.prepare_lease_released_gen[fs] = prep_free_tag;
                        if fs < free_scan_cursor {
                            free_scan_cursor = fs;
                        }
                        if let Ok(fpos) = occupancy.binary_search_by_key(&fk, |e| e.0) {
                            occupancy[fpos].1 = occupancy[fpos].1.saturating_sub(1);
                        }
                        surviving_lease_count = surviving_lease_count.saturating_sub(1);
                    }

                    // Allocate the lowest available free or released lease slot and mark it
                    // `prep_taken_tag` so it can never be double-assigned even after cursor rewind.
                    for (j, &pos) in positions[..req.count].iter().enumerate() {
                        let mut chosen_slot = NO_LEASE_SLOT;
                        while free_scan_cursor < self.leases.len() {
                            let s = free_scan_cursor;
                            free_scan_cursor += 1;
                            let tag = self.prepare_lease_released_gen[s];
                            if tag != prep_taken_tag
                                && (!self.leases[s].active
                                    || self.stage1_lease_released_gen[s] == stamp
                                    || tag == prep_free_tag)
                            {
                                self.prepare_lease_released_gen[s] = prep_taken_tag;
                                chosen_slot = s as u32;
                                break;
                            }
                        }
                        if chosen_slot == NO_LEASE_SLOT {
                            return Err(KrisixError::CapacityExceeded);
                        }
                        occupancy[pos].1 += 1;
                        surviving_lease_count += 1;
                        let w = &mut self.local_winners[win_idx];
                        w.lease_slots[j] = chosen_slot;
                    }
                    self.local_winners[win_idx].first_lease_id = staged_lease_id;
                    staged_lease_id = end_id;
                    let w = &mut self.local_winners[win_idx];
                    w.decision = Decision::Accepted;

                    round.granted += 1;
                } else {
                    // Denied: provisional Stage 3 win does NOT commit (no mask, lease, or preemption).
                    self.local_winners[win_idx].denied_pool_mask = denied;
                    round.denied += 1;
                }
            }
        }

        Ok(round)
    }

    pub(super) fn validate_proposal_static(&self, p: &ActionProposal) -> Result<(), KrisixError> {
        Self::validate_proposal_for(&self.brain, p)
    }
    pub(super) fn validate_proposal_for(
        brain: &CompiledBrain<'_>,
        p: &ActionProposal,
    ) -> Result<(), KrisixError> {
        let Some(def) = brain.actions().get(usize::from(p.action.0)) else {
            return Err(KrisixError::InvalidInput);
        };
        if p.channel != def.channel
            || p.resources != def.resources
            || p.priority != def.priority
            || p.quota_bindings != def.quota_bindings
            || crate::quota::QuotaBindings::from_raw_pair(p.quota_bindings.as_array()).is_err()
            || p.quota_lease_ticks != def.quota_lease_ticks
            || def.targeted != (p.target != TargetKey::None)
            || p.utility == crate::score::UtilityValue::ZERO
        {
            return Err(KrisixError::InvalidInput);
        }
        for pool_id in p.quota_bindings.iter() {
            let Some(pool_def) = brain.quota_pools().get(usize::from(pool_id.0)) else {
                return Err(KrisixError::InvalidInput);
            };
            if !pool_def.keying.accepts_target(p.target) {
                return Err(KrisixError::InvalidInput);
            }
        }
        Ok(())
    }

    /// Check temporal runtime eligibility of an external proposal at Stage 2 without aborting the
    /// whole tick when an agent's cooldown or Stage 1 scope transition invalidates one proposal.
    fn external_proposal_eligible(
        &self,
        p: &mut ActionProposal,
        tick: Tick,
        stamp: u64,
    ) -> Result<bool, KrisixError> {
        let Some(idx) = id_map_find(&self.id_map[..self.live_agents], p.agent) else {
            return Ok(false);
        };
        let dense = idx.0 as usize;
        let ov = &self.staged_overrides[dense];
        if self.agents[dense].sleeping && !(ov.stamp == stamp && ov.woken_mandatory) {
            return Ok(false);
        }
        let (eff_scope, _, exited) = self.effective_agent_scope_and_exit(dense, stamp, p.channel);
        if !self.action_ready(
            dense,
            p.action,
            tick,
            if ov.stamp == stamp {
                ov.exited_channel_mask
            } else {
                0
            },
        ) {
            return Ok(false);
        }
        let retained = if exited {
            None
        } else {
            self.channels[self.channel_flat_index(dense, p.channel)]
        };
        p.is_incumbent = retained.is_some_and(|e| e.action == p.action && e.target == p.target);
        if self.retargets_during_cooldown(retained, p) {
            return Ok(false);
        }
        let scope_acts = self.brain.scopes()[usize::from(eff_scope.0)]
            .actions
            .slice(self.brain.scope_actions())
            .ok_or(KrisixError::InvalidBrain)?;
        Ok(scope_acts.contains(&p.action))
    }
}
