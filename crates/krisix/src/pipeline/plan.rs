use super::*;

impl<'b, 's> Kernel<'b, 's> {
    /// Stage 0 & Stage 1: freeze world observations, validate feedback, admit all five mandatory
    /// classes before optional work, and build a deterministic worker partition list.
    ///
    /// Set `record_stage_digests` when publication will receive a digest buffer.
    /// Trace capacity does not affect planning. Workers count excess trace events
    /// in [`BatchOutput::dropped_traces`] and continue scoring.
    /// On error, committed state and pending queues remain untouched.
    ///
    /// # Errors
    ///
    /// - [`KrisixError::InvalidInput`]: `tick` is `u64::MAX`, regresses below
    ///   [`Kernel::min_next_tick`], or a `WorldView` transition guard reads a non-canonical input.
    /// - [`KrisixError::MandatoryOverload`]: any of the five mandatory classes or their sum
    ///   exceeds [`MandatoryLimits`].
    /// - [`KrisixError::UnhandledCompletion`]: a scope with `UnhandledCompletionPolicy::Error`
    ///   finished without a matching transition.
    /// - [`KrisixError::CapacityExceeded`]: staged transitions exceed the preallocated work buffer
    ///   or the per-chain limit, or the activation ID space is exhausted.
    pub fn plan_tick<W: WorldView + ?Sized>(
        &mut self,
        world: &W,
        tick: Tick,
        optional_budget: u32,
        record_stage_digests: bool,
    ) -> Result<TickPlan, KrisixError> {
        self.plan_tick_with_options(
            world,
            tick,
            optional_budget,
            record_stage_digests,
            TickOptions::default(),
        )
    }

    /// Freeze decision options alongside all global mandatory obligations. Explicit
    /// actors bypass optional budget and cadence, but do not wake just by being named.
    pub fn plan_tick_with_options<W: WorldView + ?Sized>(
        &mut self,
        world: &W,
        tick: Tick,
        optional_budget: u32,
        record_stage_digests: bool,
        options: TickOptions<'_>,
    ) -> Result<TickPlan, KrisixError> {
        let TickOptions {
            decision_set,
            selection,
            overlay,
        } = options;
        selection.validate()?;
        let overlay_hash = overlay.map(|o| o.validate(&self.brain)).transpose()?;
        let actor = match decision_set {
            DecisionSet::All => None,
            DecisionSet::Only(id) => Some((
                id,
                id_map_find(&self.id_map[..self.live_agents], id)
                    .ok_or(KrisixError::UnknownAgent)?,
            )),
        };
        if tick.0 == u64::MAX || tick < self.min_next_tick {
            return Err(KrisixError::InvalidInput);
        }

        // Advance staging generation (invalidates previous uncommitted plan in O(1)).
        self.plan_gen = self.plan_gen.wrapping_add(1);
        if self.plan_gen == 0 {
            for ov in &mut *self.staged_overrides {
                ov.stamp = 0;
            }
            self.stage1_lease_released_gen.fill(0);
            self.plan_gen = 1;
        }
        let stamp = self.plan_gen;
        self.planned_tick = None;
        self.staged_next_activation_id = self.next_activation_id;
        self.staged_work_len = 0;
        self.staged_exited_channels_count = 0;
        self.staged_stale_feedback = 0;
        self.staged_transitions_len = 0;

        // Collect due execution deadlines and expiring leases WITHOUT mutating the heaps.
        let max_dl = self.config.mandatory.max_due_deadlines as usize;
        let due_exec_count = if max_dl == 0 {
            if self
                .exec_heap
                .peek_due(&self.exec_heap_nodes, tick)
                .is_some()
            {
                return Err(KrisixError::MandatoryOverload);
            }
            0
        } else {
            self.exec_heap.collect_due_readonly(
                &self.exec_heap_nodes,
                tick,
                &mut self.due_exec_scratch[..max_dl],
                &mut self.heap_walk_stack,
            )?
        };

        let max_ls = self.config.mandatory.max_expiring_leases as usize;
        let due_lease_count = if max_ls == 0 {
            if self
                .lease_heap
                .peek_due(&self.lease_heap_nodes, tick)
                .is_some()
            {
                return Err(KrisixError::MandatoryOverload);
            }
            0
        } else {
            self.lease_heap.collect_due_readonly(
                &self.lease_heap_nodes,
                tick,
                &mut self.due_lease_scratch[..max_ls],
                &mut self.heap_walk_stack,
            )?
        };

        // Enforce strict five-class mandatory admission accounting BEFORE wake coalescing.
        let mandatory_cap = self.config.mandatory.total_capacity()?;
        let c_fb = self.pending_feedback_len as u32;
        let c_ev = (self.pending_events_len + self.pending_invalidations_len) as u32;
        let c_dl = due_exec_count as u32;
        let c_ls = due_lease_count as u32;
        let c_ex = self.pending_ext_mandatory_len as u32;
        let total_mandatory = c_fb
            .checked_add(c_ev)
            .and_then(|v| v.checked_add(c_dl))
            .and_then(|v| v.checked_add(c_ls))
            .and_then(|v| v.checked_add(c_ex))
            .ok_or(KrisixError::MandatoryOverload)?;
        if c_fb > self.config.mandatory.max_feedback
            || c_ev > self.config.mandatory.max_events_and_invalidations
            || c_dl > self.config.mandatory.max_due_deadlines
            || c_ls > self.config.mandatory.max_expiring_leases
            || c_ex > self.config.mandatory.max_extension_mandatory
            || total_mandatory > mandatory_cap
        {
            return Err(KrisixError::MandatoryOverload);
        }

        // Canonicalize all Stage 0/1 input queues into scratch slices (host push-order invariant,
        // without mutating authoritative pending queues if Stage 1 fails!).
        let fb_len = self.pending_feedback_len;
        self.feedback_scratch[..fb_len].copy_from_slice(&self.pending_feedback[..fb_len]);
        self.feedback_scratch[..fb_len].sort_unstable_by(|a, b| {
            a.key
                .agent
                .cmp(&b.key.agent)
                .then_with(|| a.key.channel.cmp(&b.key.channel))
                .then_with(|| status_order_rank(a.status).cmp(&status_order_rank(b.status)))
                .then_with(|| a.key.activation.cmp(&b.key.activation))
                .then_with(|| a.key.execution.cmp(&b.key.execution))
        });

        // Hash the frozen ordering before compacting stale entries into the same scratch.
        let freeze = record_stage_digests
            .then(|| self.stage0_hasher(tick, fb_len, decision_set, selection, overlay_hash));
        let ev_len = self.pending_events_len;
        self.event_scratch[..ev_len].copy_from_slice(&self.pending_events[..ev_len]);
        self.event_scratch[..ev_len].sort_unstable_by(|a, b| {
            a.agent
                .cmp(&b.agent)
                .then_with(|| a.event_code.cmp(&b.event_code))
        });

        let inv_len = self.pending_invalidations_len;
        self.invalidation_scratch[..inv_len]
            .copy_from_slice(&self.pending_invalidations[..inv_len]);
        self.invalidation_scratch[..inv_len].sort_unstable_by(|a, b| {
            a.agent
                .cmp(&b.agent)
                .then_with(|| a.channel.cmp(&b.channel))
        });

        self.due_exec_scratch[..due_exec_count].sort_unstable_by(|a, b| {
            (a.deadline.0, a.generation, a.handle).cmp(&(b.deadline.0, b.generation, b.handle))
        });
        self.due_lease_scratch[..due_lease_count].sort_unstable_by(|a, b| {
            (a.deadline.0, a.generation, a.handle).cmp(&(b.deadline.0, b.generation, b.handle))
        });

        // Stage 0: Freeze & Validate feedback in canonical `(AgentId, ChannelId, status)` order.
        let mut work_len = 0usize;
        for fi in 0..fb_len {
            let fb = self.feedback_scratch[fi];
            if fb.key.channel.0 >= self.brain.num_channels() {
                self.stage_stale_feedback(fb);
                continue;
            }
            let Some(idx) = id_map_find(&self.id_map[..self.live_agents], fb.key.agent) else {
                self.stage_stale_feedback(fb);
                continue;
            };
            let dense = idx.0 as usize;
            let flat = self.channel_flat_index(dense, fb.key.channel);
            let Some(exec) = self.channels[flat] else {
                self.stage_stale_feedback(fb);
                continue;
            };
            let (eff_scope, eff_act, already_exited) =
                self.effective_agent_scope_and_exit(dense, stamp, fb.key.channel);
            if already_exited
                || eff_act != fb.key.activation
                || exec.activation_id != fb.key.activation
                || exec.execution_id != fb.key.execution
            {
                self.stage_stale_feedback(fb);
                continue;
            }
            match fb.status {
                TaskStatus::Running => {}
                TaskStatus::Success | TaskStatus::Failure => {
                    let reason = if fb.status == TaskStatus::Success {
                        ExitReason::Success
                    } else {
                        ExitReason::Failure
                    };
                    self.stage_channel_exit(dense, stamp, fb.key.channel, reason);
                    if exec.lease_slot != NO_LEASE_SLOT {
                        self.stage1_lease_released_gen[exec.lease_slot as usize] = stamp;
                    }
                    self.mark_mandatory_agent(dense, stamp, &mut work_len);
                    self.stage_completion_routing(
                        dense,
                        stamp,
                        eff_scope,
                        eff_act,
                        fb.key.channel,
                        exec.action,
                        fb.status,
                        world,
                    )?;
                }
            }
        }

        // Stage 1A: Expiring quota leases -> stage lease release + invalidate owning execution.
        for i in 0..due_lease_count {
            let entry = self.due_lease_scratch[i];
            let slot = entry.handle as usize;
            if slot >= self.leases.len() {
                continue;
            }
            let lease = self.leases[slot];
            if !lease.active || lease.lease_id != entry.generation || !lease.expires_at.is_due(tick)
            {
                continue;
            }
            self.stage1_lease_released_gen[slot] = stamp;
            if let Some(idx) = id_map_find(&self.id_map[..self.live_agents], lease.owner.agent) {
                let dense = idx.0 as usize;
                let flat = self.channel_flat_index(dense, lease.owner.channel);
                if let Some(exec) = self.channels[flat] {
                    let (_, _, exited) =
                        self.effective_agent_scope_and_exit(dense, stamp, lease.owner.channel);
                    if !exited && exec.execution_id == lease.owner.execution {
                        self.stage_channel_exit(
                            dense,
                            stamp,
                            lease.owner.channel,
                            ExitReason::Invalidated,
                        );
                        self.mark_mandatory_agent(dense, stamp, &mut work_len);
                    }
                }
            }
        }

        // Stage 1B: Due execution deadlines (including sleeping agents!).
        let num_ch = usize::from(self.brain.num_channels());
        for i in 0..due_exec_count {
            let entry = self.due_exec_scratch[i];
            let flat = entry.handle as usize;
            if flat >= self.channels.len() {
                continue;
            }
            let dense = flat / num_ch;
            let ch = ChannelId((flat % num_ch) as u8);
            if dense >= self.live_agents {
                continue;
            }
            let Some(exec) = self.channels[flat] else {
                continue;
            };
            if exec.execution_id.0 != entry.generation
                || !exec.deadline.is_some_and(|d| d.is_due(tick))
            {
                continue;
            }
            let (_, _, exited) = self.effective_agent_scope_and_exit(dense, stamp, ch);
            if !exited {
                self.stage_channel_exit(dense, stamp, ch, ExitReason::Invalidated);
                if exec.lease_slot != NO_LEASE_SLOT {
                    self.stage1_lease_released_gen[exec.lease_slot as usize] = stamp;
                }
                self.mark_mandatory_agent(dense, stamp, &mut work_len);
            }
        }

        // Stage 1C: Host invalidations (canonical order).
        for i in 0..inv_len {
            let inv = self.invalidation_scratch[i];
            let Some(idx) = id_map_find(&self.id_map[..self.live_agents], inv.agent) else {
                continue;
            };
            let dense = idx.0 as usize;
            self.mark_mandatory_agent(dense, stamp, &mut work_len);
            match inv.channel {
                Some(ch) if ch.0 < self.brain.num_channels() => {
                    self.stage_active_channel_exit(dense, stamp, ch, ExitReason::Invalidated);
                }
                None => {
                    for c in 0..self.brain.num_channels() {
                        self.stage_active_channel_exit(
                            dense,
                            stamp,
                            ChannelId(c),
                            ExitReason::Invalidated,
                        );
                    }
                }
                _ => {}
            }
        }

        // Stage 1D: Host events (`OnEvent` + follow-up `Always` ONLY, in canonical AgentId order).
        for i in 0..ev_len {
            let ev = self.event_scratch[i];
            let Some(idx) = id_map_find(&self.id_map[..self.live_agents], ev.agent) else {
                continue;
            };
            let dense = idx.0 as usize;
            self.mark_mandatory_agent(dense, stamp, &mut work_len);
            self.stage_transitions(
                dense,
                stamp,
                Some(ev.event_code),
                TransitionFilter::EventAndAlways,
                world,
            )?;
        }

        // Stage 1E: Extension mandatory obligations (wake agents).
        for i in 0..self.pending_ext_mandatory_len {
            let ext = self.pending_ext_mandatory[i];
            if let Some(idx) = id_map_find(&self.id_map[..self.live_agents], ext.agent) {
                self.mark_mandatory_agent(idx.0 as usize, stamp, &mut work_len);
            }
        }

        // Stage 1F: Select optional agents via exact SleepBitset + PhaseSlot cadence + fairness.
        let mut optional_selected = 0u32;
        if let Some((agent_id, agent_idx)) = actor {
            let dense = agent_idx.0 as usize;
            if !self.agents[dense].sleeping && !self.ensure_override(dense, stamp).woken_mandatory {
                self.staged_overrides[dense].selected_optional = true;
                self.work_list[work_len] = WorkItem {
                    agent_id,
                    agent_idx,
                    is_mandatory: false,
                    is_optional: true,
                };
                work_len += 1;
                optional_selected = 1;
            }
        } else if optional_budget > 0 && self.live_agents > 0 {
            let mut opt_cand_len = 0usize;
            let full_words = self.live_agents / 64;
            let rem_bits = self.live_agents % 64;
            let word_count = full_words + usize::from(rem_bits > 0);
            for w in 0..word_count {
                let valid_mask = if w < full_words {
                    u64::MAX
                } else {
                    (1u64 << rem_bits) - 1
                };
                // Skip 64 sleeping agents in one instruction.
                let mut awake_mask = (!self.sleep_bits[w]) & valid_mask;
                while awake_mask != 0 {
                    let bit = awake_mask.trailing_zeros() as usize;
                    awake_mask &= awake_mask - 1;
                    let dense = w * 64 + bit;
                    let ov = &self.staged_overrides[dense];
                    if ov.stamp == stamp && ov.woken_mandatory {
                        continue;
                    }
                    let agent = self.agents[dense];
                    if !phase_matches(tick, agent.phase_slot, agent.cadence_period) {
                        continue;
                    }
                    let wait_ticks = if agent.last_optional_tick == u64::MAX {
                        u64::MAX
                    } else {
                        tick.0.saturating_sub(agent.last_optional_tick)
                    };
                    self.optional_candidates[opt_cand_len] =
                        (wait_ticks, agent.id, AgentIdx(dense as u32));
                    opt_cand_len += 1;
                }
            }

            // Anti-starvation order: longest wait DESC, tie-break AgentId ASC (strict total order).
            // Partition in `O(N)` only when candidates exceed budget; when all fit, take all directly.
            let take = opt_cand_len.min(optional_budget as usize);
            if opt_cand_len > take && take > 0 {
                self.optional_candidates[..opt_cand_len]
                    .select_nth_unstable_by(take - 1, |a, b| {
                        b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
            }
            for i in 0..take {
                let (_, id, idx) = self.optional_candidates[i];
                let dense = idx.0 as usize;
                let ov = self.ensure_override(dense, stamp);
                let need_push = !ov.woken_mandatory && !ov.selected_optional;
                ov.selected_optional = true;
                if need_push {
                    self.work_list[work_len] = WorkItem {
                        agent_id: id,
                        agent_idx: idx,
                        is_mandatory: false,
                        is_optional: true,
                    };
                    work_len += 1;
                }
                optional_selected += 1;
            }
        }

        // Canonical `AgentId ASC` ordering in `O(W)` steady-state or `O(W log W)` without scanning sleepers.
        if !self.work_list[..work_len].is_sorted_by_key(|w| w.agent_id) {
            self.work_list[..work_len].sort_unstable_by_key(|w| w.agent_id);
        }

        // Single pass of conditional/slot/Always transitions in canonical `AgentId ASC` order.
        if !self.brain.transitions().is_empty() {
            for i in 0..work_len {
                let dense = self.work_list[i].agent_idx.0 as usize;
                self.stage_transitions(
                    dense,
                    stamp,
                    None,
                    TransitionFilter::ConditionAndAlways,
                    world,
                )?;
            }
        }

        // All fallible steps in `plan_tick` succeeded — now commit plan metadata, frozen queue
        // prefixes and frozen digest values. Publication owns all observable writes.
        self.staged_work_len = work_len;
        self.staged_mandatory_count = total_mandatory;
        self.staged_optional_count = optional_selected;
        self.frozen_feedback_len = fb_len;
        self.frozen_events_len = ev_len;
        self.frozen_invalidations_len = inv_len;
        self.frozen_ext_mandatory_len = self.pending_ext_mandatory_len;
        self.planned_tick = Some(tick);

        let record_digests = record_stage_digests;
        let (stage0_digest, stage1_digest) = if let Some(mut h) = freeze {
            h.update(&self.staged_stale_feedback.to_le_bytes());
            (h.finalize(), self.stage1_digest(tick, stamp, work_len))
        } else {
            ([0; 32], [0; 32])
        };
        Ok(TickPlan {
            decision_set,
            selection,
            overlay_hash,
            instance_id: self.instance_id,
            stage0_digest,
            stage1_digest,
            tick,
            work_count: work_len,
            mandatory_count: total_mandatory,
            optional_count: optional_selected,
            stale_feedback_count: self.staged_stale_feedback,
            plan_gen: stamp,
            record_digests,
        })
    }

    /// Stage 2: purely read-only parallel batch evaluation over `range` of `plan.work_count`.
    ///
    /// Takes `&self` so callers may safely invoke disjoint ranges across `1..=N` worker threads
    /// in any order and write only into private [`BatchOutput`] slices. Every participating thread
    /// must hold an active [`verim::fp_guard::DeterministicFpGuard`].
    /// Once the trace buffer fills, scoring continues and each additional enabled
    /// trace event increments [`BatchOutput::dropped_traces`].
    ///
    /// # Errors
    ///
    /// - [`KrisixError::InvalidInput`]: `plan` is stale or belongs to another kernel, `range` is
    ///   out of bounds, or [`WorldView::read_input`] / [`WorldView::read_input_batch`] returns an
    ///   invalid score.
    /// - [`KrisixError::CapacityExceeded`]: `out` does not have enough proposal slots.
    pub fn run_batch<W: WorldView + ?Sized>(
        &self,
        plan: &TickPlan,
        range: Range<usize>,
        world: &W,
        simd_mode: SimdMode,
        scoring_mode: ScoringMode,
        out: &mut BatchOutput<'_>,
    ) -> Result<(), KrisixError> {
        self.run_batch_with_overlay(plan, range, world, simd_mode, scoring_mode, None, out)
    }

    /// Run a worker with the overlay contents frozen at planning, even for empty ranges.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_with_overlay<W: WorldView + ?Sized>(
        &self,
        plan: &TickPlan,
        range: Range<usize>,
        world: &W,
        simd_mode: SimdMode,
        scoring_mode: ScoringMode,
        overlay: Option<&ActionWeightOverlay<'_>>,
        out: &mut BatchOutput<'_>,
    ) -> Result<(), KrisixError> {
        out.clear(out.trace_enabled);
        self.validate_scoring_plan(plan, overlay)?;
        if range.start > range.end || range.end > self.staged_work_len {
            return Err(KrisixError::InvalidInput);
        }
        out.instance_id = self.instance_id;
        out.tick = plan.tick;
        out.plan_gen = plan.plan_gen;
        out.range_start = range.start;
        out.range_end = range.end;

        let level = SimdLevel::resolve(simd_mode);
        // The sorted work list also drives mandatory publication. Narrow only
        // the scoring slice, leaving the complete range bound to the batch.
        let work = &self.work_list[range];
        let work = match plan.decision_set {
            DecisionSet::All => work,
            DecisionSet::Only(actor) => match work.binary_search_by_key(&actor, |wi| wi.agent_id) {
                Ok(i) => &work[i..=i],
                Err(_) => &[],
            },
        };
        match scoring_mode {
            ScoringMode::Pruned => {
                self.run_batch_mode::<true, W>(plan, work, world, level, overlay, out)?
            }
            ScoringMode::Exhaustive => {
                self.run_batch_mode::<false, W>(plan, work, world, level, overlay, out)?
            }
        }
        out.completed = true;
        Ok(())
    }

    /// Outlined per-`ScoringMode` dispatch keeps `Pruned` and `Exhaustive` in separate compact
    /// machine-code functions so non-LTO host crates never suffer combined-frame register spills.
    #[inline(never)]
    fn run_batch_mode<const PRUNED: bool, W: WorldView + ?Sized>(
        &self,
        plan: &TickPlan,
        work: &[WorkItem],
        world: &W,
        level: SimdLevel,
        overlay: Option<&ActionWeightOverlay<'_>>,
        out: &mut BatchOutput<'_>,
    ) -> Result<(), KrisixError> {
        struct RunBatchKernel<
            'k,
            'brain,
            's,
            'w,
            'o,
            'ob,
            const PRUNED: bool,
            W: WorldView + ?Sized,
        > {
            kernel: &'k Kernel<'brain, 's>,
            plan: &'k TickPlan,
            overlay: Option<&'k ActionWeightOverlay<'k>>,
            work: &'k [WorkItem],
            world: &'w W,
            out: &'o mut BatchOutput<'ob>,
        }

        impl<const PRUNED: bool, W: WorldView + ?Sized> SimdDispatch
            for RunBatchKernel<'_, '_, '_, '_, '_, '_, PRUNED, W>
        {
            type Output = Result<(), KrisixError>;

            #[inline(always)]
            fn call<S: Simd>(self, s: S) -> Self::Output {
                // Specialize once per batch. The common path needs a single stack
                // slot and no per-action overlay or sampling branches.
                if self.overlay.is_none() && self.plan.selection.k() == 1 {
                    self.evaluate::<1, _>(s)
                } else {
                    self.evaluate::<MAX_TOP_K, _>(s)
                }
            }
        }
        impl<const PRUNED: bool, W: WorldView + ?Sized> RunBatchKernel<'_, '_, '_, '_, '_, '_, PRUNED, W> {
            #[inline(always)]
            fn evaluate<const CAPACITY: usize, S: Simd>(self, s: S) -> Result<(), KrisixError> {
                let mut target_scratch = [TargetKey::None; 64];
                let mut agent_y_cache = [0.0_f32; AGENT_CACHE_LEN];
                let mut agent_input_cache = AgentInputCache::new();
                let kernel = self.kernel;
                let brain = kernel.brain();
                let plan = self.plan;
                let actions = brain.actions();
                let ac_stride = actions.len();

                #[derive(Clone, Copy)]
                struct ScopeChannelCache {
                    scope: ScopeId,
                    valid: bool,
                    ch_mask: u32,
                    contiguous: bool,
                    ranges: [(u32, u32); 32],
                }

                impl ScopeChannelCache {
                    #[cold]
                    #[inline(never)]
                    fn refresh<'a>(
                        &mut self,
                        brain: &'a CompiledBrain<'_>,
                        scope: ScopeId,
                    ) -> Result<&'a [ActionId], KrisixError> {
                        let scope_def = &brain.scopes()[usize::from(scope.0)];
                        let scope_actions = scope_def
                            .actions
                            .slice(brain.scope_actions())
                            .ok_or(KrisixError::InvalidBrain)?;
                        let actions = brain.actions();
                        let mut mask = 0u32;
                        let mut contiguous = true;
                        let mut prev_ch: Option<u8> = None;
                        for (idx, &aid) in scope_actions.iter().enumerate() {
                            let act = actions
                                .get(usize::from(aid.0))
                                .ok_or(KrisixError::InvalidBrain)?;
                            let ch = act.channel.0;
                            let bit = 1u32 << ch;
                            let idx_u32 = idx as u32;
                            if prev_ch == Some(ch) {
                                self.ranges[usize::from(ch)].1 = idx_u32 + 1;
                            } else if (mask & bit) != 0 {
                                contiguous = false;
                            } else {
                                mask |= bit;
                                self.ranges[usize::from(ch)] = (idx_u32, idx_u32 + 1);
                            }
                            prev_ch = Some(ch);
                        }
                        self.scope = scope;
                        self.valid = true;
                        self.ch_mask = mask;
                        self.contiguous = contiguous;
                        Ok(scope_actions)
                    }
                }

                // Cache per-scope active channel bitmask and contiguous channel sub-ranges across
                // agents so empty channels are skipped and grouped scopes avoid rescanning actions.
                let mut cache = ScopeChannelCache {
                    scope: ScopeId(0),
                    valid: false,
                    ch_mask: 0,
                    contiguous: false,
                    ranges: [(0, 0); 32],
                };
                let mut cached_scope_actions: &[ActionId] = &[];

                let mut finalists = [ScoredCandidate::default(); CAPACITY];
                let (selection, overlay) = if CAPACITY == 1 {
                    (SelectionPolicy::ArgMax, None)
                } else {
                    (plan.selection, self.overlay)
                };
                for wi in self.work {
                    agent_input_cache.reset();
                    let dense = wi.agent_idx.0 as usize;
                    let ov = &kernel.staged_overrides[dense];
                    let eff_scope = if ov.stamp == plan.plan_gen && ov.scope_changed {
                        ov.new_scope
                    } else {
                        kernel.agents[dense].active_scope
                    };
                    let exited_mask = if ov.stamp == plan.plan_gen {
                        ov.exited_channel_mask
                    } else {
                        0
                    };

                    if !cache.valid || cache.scope != eff_scope {
                        cached_scope_actions = cache.refresh(brain, eff_scope)?;
                    }
                    let agent_cooldowns =
                        &kernel.cooldowns[dense * ac_stride..(dense + 1) * ac_stride];

                    let slots = kernel.scoring_slots(dense, Some(plan), self.world);
                    let mut ch_mask = cache.ch_mask;
                    while ch_mask != 0 {
                        let c = ch_mask.trailing_zeros() as u8;
                        ch_mask &= ch_mask - 1;
                        let channel = ChannelId(c);
                        let (incumbent, commit_lock) =
                            kernel.channel_competition(dense, channel, exited_mask, plan.tick);
                        let policy = selection.competition(incumbent.is_some());
                        let is_ready = |aid: ActionId| -> bool {
                            if plan.tick < agent_cooldowns[usize::from(aid.0)] {
                                return false;
                            }
                            if exited_mask == 0 {
                                return true;
                            }
                            !kernel.exited_with_cooldown(dense, exited_mask, aid)
                        };

                        let ch_actions = if cache.contiguous {
                            let (start, end) = cache.ranges[usize::from(c)];
                            &cached_scope_actions[start as usize..end as usize]
                        } else {
                            cached_scope_actions
                        };

                        let mut top = TopKBuffer::new(&mut finalists[..policy.k()]);
                        score_channel_actions_with_simd::<PRUNED, _, _>(
                            s,
                            brain,
                            ch_actions,
                            channel,
                            wi.agent_id,
                            is_ready,
                            incumbent,
                            commit_lock,
                            self.world,
                            &mut target_scratch,
                            &mut agent_y_cache,
                            &mut agent_input_cache,
                            Some(&|key| crate::state::read_effective_slot(brain, &slots, key)),
                            overlay,
                            &mut top,
                        )?;
                        let ranked = top.ranked();
                        let proposals = if ranked.len() <= 1 {
                            ranked
                        } else {
                            match policy.sample(ranked, plan.tick, wi.agent_id, channel, eff_scope)
                            {
                                Some(sample) => core::slice::from_ref(&ranked[sample.index]),
                                None => ranked,
                            }
                        };
                        for cand in proposals {
                            let action_def = &actions[usize::from(cand.action.0)];
                            self.out.push_proposal(ActionProposal {
                                agent: wi.agent_id,
                                channel,
                                action: cand.action,
                                target: cand.target,
                                priority: action_def.priority,
                                resources: action_def.resources,
                                utility: cand.utility,
                                is_incumbent: cand.is_incumbent,
                                quota_pool: action_def.quota_pool,
                                quota_lease_ticks: action_def.quota_lease_ticks,
                            })?;
                            if self.out.trace_enabled {
                                self.out.push_trace(TraceEvent {
                                    detail: TraceDetail::ProposalWon {
                                        channel,
                                        action: cand.action,
                                        target: cand.target,
                                        utility: cand.utility,
                                    },
                                    tick: plan.tick,
                                    agent: wi.agent_id,
                                    stage_id: StageId::ReadOnlyProposals,
                                });
                            }
                        }
                    }
                }

                Ok(())
            }
        }

        dispatch_simd(
            level,
            RunBatchKernel::<PRUNED, _> {
                kernel: self,
                overlay,
                plan,
                work,
                world,
                out,
            },
        )
    }

    pub(super) fn exited_with_cooldown(
        &self,
        dense: usize,
        exited_mask: u32,
        aid: ActionId,
    ) -> bool {
        let def = &self.brain.actions()[usize::from(aid.0)];
        def.cooldown_ticks.0 > 0
            && exited_mask & (1 << def.channel.0) != 0
            && self.channels[self.channel_flat_index(dense, def.channel)]
                .is_some_and(|exec| exec.action == aid)
    }

    fn alloc_staged_activation_id(&mut self) -> Result<ActivationId, KrisixError> {
        let id = ActivationId(self.staged_next_activation_id);
        self.staged_next_activation_id = self
            .staged_next_activation_id
            .checked_add(1)
            .ok_or(KrisixError::CapacityExceeded)?;
        Ok(id)
    }

    #[inline]
    fn ensure_override(&mut self, dense: usize, stamp: u64) -> &mut StagedAgentOverride {
        let ov = &mut self.staged_overrides[dense];
        if ov.stamp != stamp {
            // Only reset header fields (`exit_reasons` and `applied_transitions` are strictly
            // gated by `exited_channel_mask` and `applied_transition_len`), avoiding ~288 B of
            // cold array overwrites per active agent per tick.
            ov.stamp = stamp;
            ov.woken_mandatory = false;
            ov.selected_optional = false;
            ov.scope_changed = false;
            ov.failure_entry = None;
            ov.new_scope = ScopeId(0);
            ov.new_activation = ActivationId(0);
            ov.exited_channel_mask = 0;
            ov.first_transition = NO_STAGED_TRANSITION;
            ov.last_transition = NO_STAGED_TRANSITION;
            ov.applied_transition_len = 0;
        }
        ov
    }

    fn stage_stale_feedback(&mut self, fb: ActionFeedback) {
        // The compacted prefix cannot overlap unread feedback.
        self.feedback_scratch[self.staged_stale_feedback as usize] = fb;
        self.staged_stale_feedback += 1;
    }

    fn mark_mandatory_agent(&mut self, dense: usize, stamp: u64, work_len: &mut usize) {
        let agent_id = self.agents[dense].id;
        let ov = self.ensure_override(dense, stamp);
        let need_push = !ov.woken_mandatory && !ov.selected_optional;
        ov.woken_mandatory = true;
        if need_push {
            self.work_list[*work_len] = WorkItem {
                agent_id,
                agent_idx: AgentIdx(dense as u32),
                is_mandatory: true,
                is_optional: false,
            };
            *work_len += 1;
        }
    }

    fn stage_channel_exit(&mut self, dense: usize, stamp: u64, ch: ChannelId, reason: ExitReason) {
        let ov = self.ensure_override(dense, stamp);
        let bit = 1u32 << ch.0;
        if (ov.exited_channel_mask & bit) == 0 {
            ov.exited_channel_mask |= bit;
            ov.exit_reasons[usize::from(ch.0)] = reason;
            self.staged_exited_channels_count += 1;
        }
    }

    pub(super) fn effective_agent_scope_and_exit(
        &self,
        dense: usize,
        stamp: u64,
        ch: ChannelId,
    ) -> (ScopeId, ActivationId, bool) {
        let ov = &self.staged_overrides[dense];
        if ov.stamp == stamp {
            let scope = if ov.scope_changed {
                ov.new_scope
            } else {
                self.agents[dense].active_scope
            };
            let act = if ov.scope_changed {
                ov.new_activation
            } else {
                self.agents[dense].activation_id
            };
            let exited = (ov.exited_channel_mask & (1u32 << ch.0)) != 0;
            (scope, act, exited)
        } else {
            (
                self.agents[dense].active_scope,
                self.agents[dense].activation_id,
                false,
            )
        }
    }

    fn stage_active_channel_exit(
        &mut self,
        dense: usize,
        stamp: u64,
        ch: ChannelId,
        reason: ExitReason,
    ) {
        let flat = self.channel_flat_index(dense, ch);
        if let Some(exec) = self.channels[flat] {
            let (_, _, exited) = self.effective_agent_scope_and_exit(dense, stamp, ch);
            if !exited {
                self.stage_channel_exit(dense, stamp, ch, reason);
                if exec.lease_slot != NO_LEASE_SLOT {
                    self.stage1_lease_released_gen[exec.lease_slot as usize] = stamp;
                }
            }
        }
    }

    fn stage_scope_entry(
        &mut self,
        dense: usize,
        stamp: u64,
        to_scope: ScopeId,
        transition_idx: Option<u32>,
    ) -> Result<ActivationId, KrisixError> {
        let new_act = self.alloc_staged_activation_id()?;
        let num_ch = self.brain.num_channels();
        for c in 0..num_ch {
            self.stage_active_channel_exit(dense, stamp, ChannelId(c), ExitReason::Invalidated);
        }
        let ov = self.ensure_override(dense, stamp);
        ov.scope_changed = true;
        ov.new_scope = to_scope;
        ov.new_activation = new_act;
        if let Some(tr_idx) = transition_idx {
            let node_idx = self.staged_transitions_len;
            if node_idx >= self.staged_transitions.len() {
                return Err(KrisixError::CapacityExceeded);
            }
            self.staged_transitions[node_idx] = StagedTransitionNode {
                tr_idx,
                activation: new_act,
                next: NO_STAGED_TRANSITION,
            };
            self.staged_transitions_len = node_idx + 1;
            let idx_u32 = node_idx as u32;
            let ov = &mut self.staged_overrides[dense];
            if ov.last_transition == NO_STAGED_TRANSITION {
                ov.first_transition = idx_u32;
            } else {
                self.staged_transitions[ov.last_transition as usize].next = idx_u32;
            }
            ov.last_transition = idx_u32;
            ov.applied_transition_len += 1;
        } else {
            ov.failure_entry = Some(to_scope);
        }
        Ok(new_act)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_completion_routing<W: WorldView + ?Sized>(
        &mut self,
        dense: usize,
        stamp: u64,
        eff_scope: ScopeId,
        eff_act: ActivationId,
        channel: ChannelId,
        action: ActionId,
        status: TaskStatus,
        world: &W,
    ) -> Result<(), KrisixError> {
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        let head = self.staged_transitions_head(dense, stamp);
        let ctx = TransitionContext {
            agent: self.agents[dense].id,
            activation: eff_act,
            completion: Some((channel, action, status)),
            event_code: None,
            transient: &self.transient_slots[dense * tr_stride..(dense + 1) * tr_stride],
            persistent: &self.persistent_slots[dense * pe_stride..(dense + 1) * pe_stride],
            staged_transitions_pool: &self.staged_transitions[..self.staged_transitions_len],
            staged_transitions_head: head,
            world,
        };
        if let Some((tr_idx, tr)) = select_best_transition(
            &self.brain,
            eff_scope,
            &ctx,
            TransitionFilter::CompletionOnly,
        )? {
            self.stage_scope_entry(dense, stamp, tr.to, Some(tr_idx))?;
        } else {
            let scope_def = &self.brain.scopes()[usize::from(eff_scope.0)];
            match scope_def.unhandled_completion {
                UnhandledCompletionPolicy::Stay => return Ok(()),
                UnhandledCompletionPolicy::FailScope => {
                    let target = scope_def
                        .failure_target
                        .or(scope_def.parent)
                        .ok_or(KrisixError::InvalidBrain)?;
                    self.stage_scope_entry(dense, stamp, target, None)?;
                }
                UnhandledCompletionPolicy::Fault => return Err(KrisixError::UnhandledCompletion),
            }
        }
        self.stage_transitions(dense, stamp, None, TransitionFilter::AlwaysOnly, world)
    }

    fn stage_transitions<W: WorldView + ?Sized>(
        &mut self,
        dense: usize,
        stamp: u64,
        mut event_code: Option<u32>,
        mut filter: TransitionFilter,
        world: &W,
    ) -> Result<(), KrisixError> {
        let tr_stride = self.brain.transient_slots().len();
        let pe_stride = self.brain.persistent_slots().len();
        // Bound zero-time `Always` chains per trigger without capping distinct queued events.
        let mut always_hops = 0usize;
        loop {
            let (eff_scope, eff_act, _) =
                self.effective_agent_scope_and_exit(dense, stamp, ChannelId(0));
            let head = self.staged_transitions_head(dense, stamp);
            let ctx = TransitionContext {
                agent: self.agents[dense].id,
                activation: eff_act,
                completion: None,
                event_code,
                transient: &self.transient_slots[dense * tr_stride..(dense + 1) * tr_stride],
                persistent: &self.persistent_slots[dense * pe_stride..(dense + 1) * pe_stride],
                staged_transitions_pool: &self.staged_transitions[..self.staged_transitions_len],
                staged_transitions_head: head,
                world,
            };
            let Some((tr_idx, tr)) = select_best_transition(&self.brain, eff_scope, &ctx, filter)?
            else {
                return Ok(());
            };
            if matches!(tr.trigger, TransitionTrigger::Always) {
                if always_hops >= MAX_STAGED_TRANSITIONS_PER_TICK {
                    return Err(KrisixError::CapacityExceeded);
                }
                always_hops += 1;
            }
            self.stage_scope_entry(dense, stamp, tr.to, Some(tr_idx))?;
            if !matches!(tr.trigger, TransitionTrigger::Always) {
                always_hops = 0;
                event_code = None;
                filter = TransitionFilter::AlwaysOnly;
            }
        }
    }

    pub(super) fn staged_transitions_head(&self, dense: usize, stamp: u64) -> u32 {
        let ov = &self.staged_overrides[dense];
        if ov.stamp == stamp {
            ov.first_transition
        } else {
            NO_STAGED_TRANSITION
        }
    }
}

#[inline(always)]
const fn status_order_rank(status: TaskStatus) -> u8 {
    match status {
        TaskStatus::Running => 0,
        TaskStatus::Success => 1,
        TaskStatus::Failure => 2,
    }
}
