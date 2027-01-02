use super::*;

impl Kernel<'_, '_> {
    pub(super) fn validate_scoring_plan(
        &self,
        plan: &TickPlan,
        overlay: Option<&ActionWeightOverlay<'_>>,
    ) -> Result<(), KrisixError> {
        if self.instance_id != plan.instance_id
            || self.planned_tick != Some(plan.tick)
            || self.plan_gen != plan.plan_gen
            || overlay.map(|o| o.validate(&self.brain)).transpose()? != plan.overlay_hash
        {
            return Err(KrisixError::InvalidInput);
        }
        Ok(())
    }

    pub(super) fn scoring_slots<'a, W: WorldView + ?Sized>(
        &'a self,
        dense: usize,
        plan: Option<&TickPlan>,
        world: &'a W,
    ) -> TransitionContext<'a, W> {
        let tr = self.brain.transient_slots().len();
        let pe = self.brain.persistent_slots().len();
        let agent = self.agents[dense];
        TransitionContext {
            agent: agent.id,
            activation: plan.map_or(agent.activation_id, |p| {
                self.effective_agent_scope_and_exit(dense, p.plan_gen, ChannelId(0))
                    .1
            }),
            completion: None,
            event_code: None,
            transient: &self.transient_slots[dense * tr..(dense + 1) * tr],
            persistent: &self.persistent_slots[dense * pe..(dense + 1) * pe],
            staged_transitions_pool: &self.staged_transitions,
            staged_transitions_head: plan.map_or(NO_STAGED_TRANSITION, |p| {
                self.staged_transitions_head(dense, p.plan_gen)
            }),
            world,
        }
    }

    #[inline]
    pub(super) fn channel_competition(
        &self,
        dense: usize,
        channel: ChannelId,
        exited: u32,
        tick: Tick,
    ) -> (Option<ChannelIncumbent>, Option<CommitLock>) {
        if exited & (1 << channel.0) != 0 {
            return (None, None);
        }
        let retained = self.channels[self.channel_flat_index(dense, channel)];
        let incumbent = retained.map(|e| ChannelIncumbent {
            action: e.action,
            target: e.target,
        });
        let lock = retained
            .filter(|e| tick < e.commit_until)
            .map(|e| CommitLock {
                action: e.action,
                target: e.target,
                priority: e.priority,
            });
        (incumbent, lock)
    }

    /// Rank a committed channel without staging transitions or settling pending inputs.
    /// The output length sets K. Only the returned prefix is initialized with finalists.
    #[allow(clippy::too_many_arguments)]
    pub fn score_agent_top_k_into<W: WorldView + ?Sized>(
        &self,
        agent: AgentId,
        channel: ChannelId,
        world: &W,
        tick: Tick,
        simd_mode: SimdMode,
        scoring_mode: ScoringMode,
        overlay: Option<&ActionWeightOverlay<'_>>,
        out: &mut [ScoredCandidate],
    ) -> Result<usize, KrisixError> {
        self.query_channel(
            None,
            agent,
            channel,
            world,
            tick,
            simd_mode,
            scoring_mode,
            overlay,
            out,
        )
    }

    /// Preview a channel after this plan's transitions, slot writes and exits.
    /// Queries do not schedule agents or mutate the plan. Supply the frozen overlay.
    #[allow(clippy::too_many_arguments)]
    pub fn score_planned_agent_top_k_into<W: WorldView + ?Sized>(
        &self,
        plan: &TickPlan,
        agent: AgentId,
        channel: ChannelId,
        world: &W,
        simd_mode: SimdMode,
        scoring_mode: ScoringMode,
        overlay: Option<&ActionWeightOverlay<'_>>,
        out: &mut [ScoredCandidate],
    ) -> Result<usize, KrisixError> {
        self.validate_scoring_plan(plan, overlay)?;
        self.query_channel(
            Some(plan),
            agent,
            channel,
            world,
            plan.tick,
            simd_mode,
            scoring_mode,
            overlay,
            out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn query_channel<W: WorldView + ?Sized>(
        &self,
        plan: Option<&TickPlan>,
        agent: AgentId,
        channel: ChannelId,
        world: &W,
        tick: Tick,
        simd_mode: SimdMode,
        scoring_mode: ScoringMode,
        overlay: Option<&ActionWeightOverlay<'_>>,
        out: &mut [ScoredCandidate],
    ) -> Result<usize, KrisixError> {
        let dense = id_map_find(&self.id_map[..self.live_agents], agent)
            .ok_or(KrisixError::UnknownAgent)?
            .0 as usize;
        let brain = self.brain();
        if channel.0 >= brain.num_channels() {
            return Err(KrisixError::InvalidInput);
        }
        let ov = &self.staged_overrides[dense];
        let staged = plan.is_some_and(|p| p.plan_gen == ov.stamp);
        let scope = if staged && ov.scope_changed {
            ov.new_scope
        } else {
            self.agents[dense].active_scope
        };
        let exited = if staged { ov.exited_channel_mask } else { 0 };
        let ids = brain.scopes()[usize::from(scope.0)]
            .actions
            .slice(brain.scope_actions())
            .ok_or(KrisixError::InvalidBrain)?;
        let slots = self.scoring_slots(dense, plan, world);
        let (incumbent, lock) = self.channel_competition(dense, channel, exited, tick);
        let ready = |id: ActionId| {
            tick >= self.cooldowns[dense * brain.actions().len() + usize::from(id.0)]
                && !self.exited_with_cooldown(dense, exited, id)
        };
        iaus::score_ranked(
            brain,
            ids,
            channel,
            agent,
            ready,
            incumbent,
            lock,
            world,
            simd_mode,
            scoring_mode,
            &mut [TargetKey::None; 64],
            Some(&|key| crate::state::read_effective_slot(brain, &slots, key)),
            overlay,
            out,
        )
    }
}
