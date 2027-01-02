use super::*;
use core::ops::Range;
use krisix::{
    iaus::{self, ScoredCandidate},
    identity::{ActionId, InputKey, TargetKey},
    score::NormalizedScore,
};
use verim::simd::{
    MAX_SIMD_LANES as LANES, Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd,
};
const WORKERS: usize = 16;

/// Immutable per-tick inputs. Each batch contains one archetype and group.
/// Repeated keys may reuse raw samples within a logical block of up to eight units.
pub trait CrowdWorldView {
    /// Sample an input for one unit.
    fn read_unit_input(
        &self,
        unit: CrowdUnitId,
        group: CrowdGroup,
        input: InputKey,
    ) -> Result<NormalizedScore, CrowdError>;
    /// Fill all requested lanes in order. The runtime validates raw scores before use.
    fn read_unit_input_batch(
        &self,
        units: &[CrowdUnitId],
        group: CrowdGroup,
        input: InputKey,
        out: &mut [f32],
    ) -> Result<(), CrowdError> {
        if out.len() < units.len() {
            return Err(CapacityExceeded);
        }
        for (dst, &unit) in out[..units.len()].iter_mut().zip(units) {
            *dst = self.read_unit_input(unit, group, input)?.get();
        }
        Ok(())
    }
}

/// Immutable binding to a particular planning generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrowdPlan {
    overlay_hash: Option<[u8; 32]>,
    instance_id: u64,
    plan_gen: u64,
    /// Evaluation time.
    pub tick: Tick,
    /// Number of logical pages to cover.
    pub page_count: usize,
}

impl CrowdPlan {
    /// Content hash frozen for all batches of this plan.
    pub const fn overlay_hash(&self) -> Option<[u8; 32]> {
        self.overlay_hash
    }

    /// Contiguous partition for one of 1 through 16 workers. Invalid workers get no pages.
    pub fn worker_range(&self, worker_idx: usize, num_workers: usize) -> Range<usize> {
        if worker_idx >= num_workers || num_workers > WORKERS {
            return self.page_count..self.page_count;
        }
        let base = self.page_count / num_workers;
        let rem = self.page_count % num_workers;
        let start = worker_idx * base + worker_idx.min(rem);
        start..start + base + usize::from(worker_idx < rem)
    }
}

/// A changed action in a single plan. Equality ignores the physical slot,
/// which expires at publication and may change on wire restore.
#[derive(Debug, Default, Clone, Copy)]
pub struct CrowdDecision {
    pub(crate) slot: u32,
    /// Stable unit identity.
    pub unit: CrowdUnitId,
    /// Unit's regiment or independent group.
    pub group: CrowdGroup,
    /// Action active before this tick's commit.
    pub previous: Option<CrowdActionId>,
    /// Action committed by this tick.
    pub current: Option<CrowdActionId>,
    /// Whether the committed action changed (`previous != current`).
    pub changed: bool,
}

impl PartialEq for CrowdDecision {
    fn eq(&self, other: &Self) -> bool {
        self.unit == other.unit
            && self.group == other.group
            && self.previous == other.previous
            && self.current == other.current
            && self.changed == other.changed
    }
}

impl Eq for CrowdDecision {}

/// Reusable worker-local output. Reserve one decision per assigned slot for worst-case churn.
#[derive(Debug)]
pub struct CrowdBatchOutput<'s> {
    decisions: MutBuf<'s, CrowdDecision>,
    len: usize,
    evaluated: usize,
    completed: Option<CrowdPlan>,
    pages: Range<usize>,
    run_id: u64,
}

impl<'s> CrowdBatchOutput<'s> {
    fn init(decisions: MutBuf<'s, CrowdDecision>) -> Self {
        Self {
            decisions,
            len: 0,
            evaluated: 0,
            completed: None,
            pages: 0..0,
            run_id: 0,
        }
    }

    /// Use caller storage for proposals.
    pub fn from_buffers(decisions: &'s mut [CrowdDecision]) -> Self {
        Self::init(MutBuf::borrowed(decisions))
    }

    /// Allocate exactly the requested number of proposal slots.
    #[cfg(feature = "alloc")]
    pub fn new_owned(capacity: usize) -> Self {
        Self::init(MutBuf::owned_filled(capacity, Default::default()))
    }

    /// Changed units in physical traversal order. Failed runs expose no proposals.
    pub fn decisions(&self) -> &[CrowdDecision] {
        if self.completed.is_some() {
            &self.decisions[..self.len]
        } else {
            &[]
        }
    }

    /// Iterate changed units. Consume these proposals after successful publication.
    pub fn transitions(&self) -> impl Iterator<Item = CrowdDecision> + '_ {
        self.decisions().iter().copied().filter(|d| d.changed)
    }

    /// Whether the most recent run completed successfully.
    pub fn completed(&self) -> bool {
        self.completed.is_some()
    }
}

/// Validated commit bound to the exact completed runs and pool generation.
#[derive(Debug)]
pub struct PreparedCrowdCommit {
    plan: CrowdPlan,
    pool_epoch: u64,
    runs: [u64; WORKERS],
    report: CrowdCommitReport,
}

impl PreparedCrowdCommit {
    /// Number of transitions ready to publish.
    pub fn changed_count(&self) -> usize {
        self.report.changed_units
    }
}

/// Outcome of a committed tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrowdCommitReport {
    /// Committed simulation tick.
    pub tick: Tick,
    /// Awake live units scored on this tick, excluding skipped groups.
    pub evaluated_units: usize,
    /// Units entering, switching or leaving an action.
    pub changed_units: usize,
}

#[derive(Clone, Copy, Default)]
struct Lane {
    incumbent: Option<CrowdActionId>,
    locked: bool,
    priority: u16,
    ready: bool,
    best: Option<ScoredCandidate>,
}

impl Lane {
    #[inline]
    fn compete(&mut self, id: CrowdActionId, priority: u16, utility: UtilityValue) {
        let is_incumbent = self.incumbent == Some(id);
        if utility == UtilityValue::ZERO
            || (!is_incumbent && (!self.ready || (self.locked && priority <= self.priority)))
        {
            return;
        }
        let candidate = ScoredCandidate {
            action: ActionId(id.0),
            target: TargetKey::None,
            priority,
            is_incumbent,
            utility,
        };
        if self
            .best
            .is_none_or(|best| candidate.cmp_rank(&best).is_gt())
        {
            self.best = Some(candidate);
        }
    }
}

struct Worker<'a, 's, 'o, W: ?Sized> {
    overlay: Option<&'a CrowdGroupWeightOverlay<'a>>,
    world: &'a CrowdWorld<'s>,
    view: &'a W,
    tick: Tick,
    out: &'a mut CrowdBatchOutput<'o>,
}

impl<W: CrowdWorldView + ?Sized> SimdDispatch for Worker<'_, '_, '_, W> {
    type Output = Result<(), CrowdError>;
    fn call<S: Simd>(self, s: S) -> Self::Output {
        let mut slots = [0usize; PAGE];
        let mut scratch = [Lane::default(); PAGE];
        for p in self.out.pages.clone() {
            let page = self.world.page(p);
            let mut len = 0;
            for (i, &alive) in self
                .world
                .alive_bits
                .iter()
                .skip(p * WORDS_PER_PAGE)
                .take(WORDS_PER_PAGE)
                .enumerate()
            {
                let mut awake = alive & !self.world.sleep_bits[p * WORDS_PER_PAGE + i];
                while awake != 0 {
                    slots[len] = i * 64 + awake.trailing_zeros() as usize;
                    len += 1;
                    awake &= awake - 1;
                }
            }
            for run in slots[..len].chunk_by(|&i, &j| {
                page.groups[i] == page.groups[j] && page.archetypes[i] == page.archetypes[j]
            }) {
                let group = page.groups[run[0]];
                if !self.world.group_due(group, self.tick) {
                    continue;
                }
                self.out.evaluated += run.len();
                let order = match group {
                    CrowdGroup::Independent => None,
                    CrowdGroup::Regiment(id) => self.world.group_order(id),
                };
                let scales = self.overlay.and_then(|o| o.scales(group));
                let spec = self.world.config.as_spec();
                let archetype = spec.archetypes[page.archetypes[run[0]].0 as usize];
                let actions = archetype
                    .actions
                    .slice(spec.archetype_actions)
                    .expect("validated compiled crowd config");
                let lanes = &mut scratch[..run.len()];
                for (lane, &i) in lanes.iter_mut().zip(run) {
                    let incumbent = page.active_actions[i];
                    *lane = Lane {
                        incumbent,
                        locked: self.tick < page.commit_until[i],
                        priority: incumbent.map_or(0, |a| spec.actions[a.0 as usize].priority),
                        ready: self.tick >= page.cooldown_until[i],
                        best: None,
                    };
                }

                // Arbitrarily long action lists use bounded tiles. Reuse each tile
                // across the entire run before moving to the next authored action.
                let mut weights = [UtilityValue::ZERO; 32];
                for tile in actions.chunks(weights.len()) {
                    for (&id, weight) in tile.iter().zip(&mut weights) {
                        let base = spec.actions[usize::from(id.0)].weight;
                        *weight = scales.map_or(base, |row| {
                            UtilityValue::saturate_nonnegative(
                                base.get() * row[usize::from(id.0)].get(),
                            )
                        });
                    }
                    for (chunk, block) in run.chunks(LANES).zip(lanes.chunks_mut(LANES)) {
                        self.score_chunk(s, page, chunk, block, tile, &weights)?;
                    }
                }
                for (lane, &i) in lanes.iter_mut().zip(run) {
                    // Orders already carry final utility. Never apply local bonuses twice.
                    if let Some(o) = order {
                        lane.compete(o.action, o.priority, o.utility);
                    }
                    let action = lane.best.map(|c| CrowdActionId(c.action.0));
                    if lane.incumbent != action {
                        *self
                            .out
                            .decisions
                            .get_mut(self.out.len)
                            .ok_or(CapacityExceeded)? = CrowdDecision {
                            slot: (p * PAGE + i) as u32,
                            unit: page.ids[i],
                            group,
                            previous: lane.incumbent,
                            current: action,
                            changed: true,
                        };
                        self.out.len += 1;
                    }
                }
            }
        }
        Ok(())
    }
}

impl<W: CrowdWorldView + ?Sized> Worker<'_, '_, '_, W> {
    #[inline]
    fn score_chunk<S: Simd>(
        &self,
        s: S,
        page: &CrowdPage,
        chunk: &[usize],
        lanes: &mut [Lane],
        actions: &[CrowdActionId],
        weights: &[UtilityValue],
    ) -> Result<(), CrowdError> {
        let spec = self.world.config.as_spec();
        let n = chunk.len();
        debug_assert!(S::LANES >= 4 && LANES.is_multiple_of(S::LANES));
        let group = page.groups[chunk[0]];
        let mut ids = [CrowdUnitId(0); LANES];
        for (l, &i) in chunk.iter().enumerate() {
            ids[l] = page.ids[i];
        }
        // Cache raw samples only. Keep validation and curve evaluation in authored order.
        const CACHE_SIZE: usize = 16;
        let mut keys = [InputKey(0); CACHE_SIZE];
        let mut samples = [[0.0; LANES]; CACHE_SIZE];
        let mut cached = 0;
        for (&id, &weight) in actions.iter().zip(weights) {
            let action = &spec.actions[id.0 as usize];
            if weight == UtilityValue::ZERO {
                continue;
            }
            let axes = action
                .considerations
                .slice(spec.considerations)
                .expect("validated compiled crowd config");
            let mut acc = [s.splat_f32(1.0); LANES / 4];
            for c in axes {
                let raw = if let Some(i) = keys[..cached].iter().position(|&key| key == c.input) {
                    samples[i]
                } else {
                    let mut raw = [0.0; LANES];
                    raw[..n].fill(f32::NAN);
                    self.view
                        .read_unit_input_batch(&ids[..n], group, c.input, &mut raw[..n])?;
                    if cached < CACHE_SIZE {
                        keys[cached] = c.input;
                        samples[cached] = raw;
                        cached += 1;
                    }
                    raw
                };
                let mut off = 0usize;
                let mut vec_idx = 0usize;
                while off < n {
                    let sub = (n - off).min(S::LANES);
                    let full_mask = (1u32 << sub) - 1;
                    let (valid, x) =
                        iaus::validate_and_canonicalize_batch_simd(s, s.load_f32s(&raw[off..]));
                    if s.bitmask(valid) & full_mask != full_mask {
                        return Err(InvalidInput);
                    }
                    let y = iaus::eval_consideration_simd(
                        s,
                        x,
                        c.domain_min,
                        c.domain_max,
                        c.curve,
                        spec.lut_table,
                    )
                    .map_err(|_| InvalidConfig)?;
                    acc[vec_idx] =
                        iaus::accumulate_axis_simd(s, acc[vec_idx], y, action.aggregation);
                    off += S::LANES;
                    vec_idx += 1;
                }
            }
            let mut values = [0.0; LANES];
            let mut off = 0usize;
            let mut vec_idx = 0usize;
            while off < n {
                let scores =
                    iaus::finalize_aggregate_simd(s, acc[vec_idx], action.aggregation, axes.len());
                s.store_f32s(scores, &mut values[off..]);
                off += S::LANES;
                vec_idx += 1;
            }
            for (lane, value) in lanes[..n].iter_mut().zip(values) {
                let utility = iaus::apply_weight_and_hysteresis_raw(
                    NormalizedScore::clamp_finite(value),
                    weight,
                    action.hysteresis_multiplier,
                    action.hysteresis_additive,
                    lane.incumbent == Some(id),
                );
                lane.compete(id, action.priority, utility);
            }
        }
        Ok(())
    }
}

impl CrowdWorld<'_> {
    /// Reserve output for a given number of pages, capped at the world's unit limit.
    #[cfg(feature = "alloc")]
    pub fn alloc_batch_output(&self, page_count: usize) -> CrowdBatchOutput<'static> {
        CrowdBatchOutput::new_owned(page_count.saturating_mul(PAGE).min(self.cfg.max_units))
    }

    /// Start a new generation. A failed attempt leaves the existing plan intact.
    ///
    /// # Errors
    ///
    /// Returns [`CrowdError::InvalidState`] if `tick` is `u64::MAX`, regresses below
    /// [`Self::min_next_tick`], or plan generations wrap.
    pub fn plan_tick(&mut self, tick: Tick) -> Result<CrowdPlan, CrowdError> {
        self.plan_tick_with_overlay(tick, None)
    }
    /// Bind an optional immutable overlay to this plan and its worker batches.
    pub fn plan_tick_with_overlay(
        &mut self,
        tick: Tick,
        overlay: Option<&CrowdGroupWeightOverlay<'_>>,
    ) -> Result<CrowdPlan, CrowdError> {
        let overlay_hash = overlay.map(|o| o.validate(&self.config)).transpose()?;
        if tick.0 == u64::MAX || tick < self.min_next_tick {
            return Err(InvalidState);
        }
        self.plan_gen = self.plan_gen.checked_add(1).ok_or(InvalidState)?;
        self.planned_tick = Some(tick);
        self.bump_epoch();
        Ok(CrowdPlan {
            overlay_hash,
            instance_id: self.instance_id,
            plan_gen: self.plan_gen,
            tick,
            page_count: self.page_count(),
        })
    }

    fn valid_plan(&self, plan: &CrowdPlan) -> bool {
        plan.instance_id == self.instance_id
            && plan.plan_gen == self.plan_gen
            && self.planned_tick == Some(plan.tick)
            && plan.page_count == self.page_count()
    }

    /// Score a disjoint range in a single SIMD dispatch with no authoritative writes.
    ///
    /// # Errors
    ///
    /// Returns [`CrowdError::InvalidState`] if `plan` is stale or `page_range` is out of bounds,
    /// [`CrowdError::CapacityExceeded`] if `out` has too few decision slots, or forwards any
    /// [`CrowdWorldView`] input error (including [`CrowdError::InvalidInput`]).
    pub fn run_batch<W: CrowdWorldView + ?Sized>(
        &self,
        plan: &CrowdPlan,
        page_range: Range<usize>,
        world: &W,
        simd_mode: SimdMode,
        out: &mut CrowdBatchOutput<'_>,
    ) -> Result<(), CrowdError> {
        self.run_batch_with_overlay(plan, page_range, world, simd_mode, out, None)
    }
    /// Score a disjoint page range with the overlay frozen at planning time.
    pub fn run_batch_with_overlay<W: CrowdWorldView + ?Sized>(
        &self,
        plan: &CrowdPlan,
        page_range: Range<usize>,
        world: &W,
        simd_mode: SimdMode,
        out: &mut CrowdBatchOutput<'_>,
        overlay: Option<&CrowdGroupWeightOverlay<'_>>,
    ) -> Result<(), CrowdError> {
        out.completed = None;
        out.len = 0;
        out.evaluated = 0;
        if overlay.map(|o| o.validate(&self.config)).transpose()? != plan.overlay_hash
            || !self.valid_plan(plan)
            || page_range.start > page_range.end
            || page_range.end > plan.page_count
        {
            return Err(InvalidState);
        }
        out.pages = page_range;
        dispatch_simd(
            SimdLevel::resolve(simd_mode),
            Worker {
                overlay,
                world: self,
                view: world,
                tick: plan.tick,
                out,
            },
        )?;
        out.run_id = next_id()?;
        out.completed = Some(*plan);
        Ok(())
    }

    fn deadlines(&self, d: &CrowdDecision, tick: Tick) -> Result<(Tick, Tick), CrowdError> {
        let slot = d.slot as usize;
        let page = self.page(slot / PAGE);
        let i = slot % PAGE;
        let commit = match d.current {
            Some(id) => tick
                .checked_add(
                    self.config
                        .action(id)
                        .expect("validated crowd action")
                        .min_commit_ticks,
                )
                .ok_or(InvalidState)?,
            None => Tick(0),
        };
        let cooldown = match d.previous {
            Some(id) => {
                let exit_cd = tick
                    .checked_add(
                        self.config
                            .action(id)
                            .expect("validated crowd action")
                            .cooldown_ticks,
                    )
                    .ok_or(InvalidState)?;
                if exit_cd > page.cooldown_until[i] {
                    exit_cd
                } else {
                    page.cooldown_until[i]
                }
            }
            None => page.cooldown_until[i],
        };
        Ok((commit, cooldown))
    }

    /// Check complete nonoverlapping coverage, deadlines and exact shared page demand.
    ///
    /// # Errors
    ///
    /// Returns [`CrowdError::InvalidState`] if `plan` is stale, `batches` are empty, exceed 16
    /// workers, fail to partition `0..plan.page_count` without overlap/gaps, or overflow tick
    /// deadlines; or [`CrowdError::CapacityExceeded`] if CoW free pages are insufficient for the
    /// touched shared pages.
    pub fn prepare_commit(
        &self,
        plan: &CrowdPlan,
        batches: &[CrowdBatchOutput<'_>],
    ) -> Result<PreparedCrowdCommit, CrowdError> {
        if !self.valid_plan(plan) || batches.is_empty() || batches.len() > WORKERS {
            return Err(InvalidState);
        }
        let mut report = CrowdCommitReport {
            tick: plan.tick,
            evaluated_units: 0,
            changed_units: 0,
        };
        let mut covered = 0;
        let mut needed = 0;
        let mut runs = [0; WORKERS];
        for (i, b) in batches.iter().enumerate() {
            if b.completed != Some(*plan)
                || (!b.pages.is_empty()
                    && batches[..i].iter().any(|prev| {
                        !prev.pages.is_empty()
                            && prev.pages.start < b.pages.end
                            && b.pages.start < prev.pages.end
                    }))
            {
                return Err(InvalidState);
            }
            covered += b.pages.len();
            runs[i] = b.run_id;
            report.evaluated_units += b.evaluated;
            report.changed_units += b.len;
            // The only producer writes strictly increasing slots within its range.
            let mut last = None;
            for d in b.decisions() {
                self.deadlines(d, plan.tick)?;
                let p = d.slot as usize / PAGE;
                if last != Some(p) {
                    needed += usize::from(self.shared(p));
                    last = Some(p);
                }
            }
        }
        if covered != self.page_count() {
            return Err(InvalidState);
        }
        if needed > self.free_pages() {
            return Err(CapacityExceeded);
        }
        runs.sort_unstable();
        Ok(PreparedCrowdCommit {
            plan: *plan,
            pool_epoch: self.pool_epoch,
            runs,
            report,
        })
    }

    /// Publish once, installing all prepared page decisions and advancing `min_next_tick`.
    ///
    /// # Panics
    ///
    /// Panics before mutation if `prepared` is stale, belongs to another world, or `batches` do
    /// not match the exact worker runs validated by [`Self::prepare_commit`].
    pub fn publish_commit(
        &mut self,
        prepared: PreparedCrowdCommit,
        batches: &[CrowdBatchOutput<'_>],
    ) -> CrowdCommitReport {
        assert!(self.valid_plan(&prepared.plan));
        assert_eq!(self.pool_epoch, prepared.pool_epoch);
        assert!(batches.len() <= WORKERS);
        let mut runs = [0; WORKERS];
        for (i, b) in batches.iter().enumerate() {
            assert_eq!(b.completed, Some(prepared.plan));
            runs[i] = b.run_id;
        }
        runs.sort_unstable();
        assert_eq!(runs, prepared.runs);
        let tick = prepared.plan.tick;
        for b in batches {
            for d in b.decisions() {
                let (commit, cooldown) = self.deadlines(d, tick).expect("validated deadlines");
                let slot = d.slot as usize;
                let page = self.writable_page(slot / PAGE);
                let i = slot % PAGE;
                page.active_actions[i] = d.current;
                page.commit_until[i] = commit;
                page.cooldown_until[i] = cooldown;
            }
        }
        self.min_next_tick = Tick(tick.0 + 1);
        self.invalidate();
        prepared.report
    }

    /// Execute a full plan on one thread, reusing the supplied output.
    ///
    /// # Errors
    ///
    /// Forwards any error from [`Self::plan_tick`], [`Self::run_batch`], or
    /// [`Self::prepare_commit`] without mutating live world state.
    pub fn tick_all<W: CrowdWorldView + ?Sized>(
        &mut self,
        world: &W,
        tick: Tick,
        mode: SimdMode,
        out: &mut CrowdBatchOutput<'_>,
    ) -> Result<CrowdCommitReport, CrowdError> {
        let plan = self.plan_tick(tick)?;
        self.run_batch(&plan, 0..plan.page_count, world, mode, out)?;
        let batches = core::slice::from_ref(out);
        let prepared = self.prepare_commit(&plan, batches)?;
        Ok(self.publish_commit(prepared, batches))
    }
}
