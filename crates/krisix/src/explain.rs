//! Read-only Stage 2 scoring diagnostics for the agent's committed state.
//!
//! The inherent [`Kernel::explain_agent_scoring_into`] method uses caller-provided
//! storage. With `alloc`, `Kernel::explain_agent_scoring` collects owned results.
//! Both read the committed scope and slots, excluding staged transitions and writes.
//! Use the same frozen world, tick and deterministic floating-point guard as scoring.
//! See [`Kernel::prepared_verdicts`] for local resource and global quota decisions.

use crate::{
    brain::{ActionDef, InputSource, MAX_CHANNELS, UnavailableProbePolicy},
    error::KrisixError,
    iaus::{self, ActionWeightOverlay, MAX_TOP_K, ScoredCandidate, SelectionPolicy, TopKBuffer},
    identity::{ActionId, AgentId, ChannelId, InputKey, ScopeId, TargetKey},
    pipeline::Kernel,
    score::{NormalizedScore, UtilityValue},
    tick::Tick,
    world::{ProbeResult, SpatialProbe, WorldView},
};
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use verim::simd::{Scalar4Token, Simd};

/// Outcome before local and global arbitration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecisionDisposition {
    /// Primary proposal, including a sampled winner.
    Selected,
    /// Another pair won the comparison.
    #[default]
    Outscored,
    /// Active cooldown or forbidden retargeting.
    OnCooldown,
    /// A retained execution has a protected commit window.
    CommitLocked,
    /// The action's upper bound cannot reach the current winner.
    ZeroAxisPruned,
    /// A targeted action returned no candidates.
    NoCandidates,
    /// A required observation was unavailable.
    ProbeUnavailable,
    /// The weighted utility was zero.
    ConsiderationVeto,
    /// Target does not satisfy the quota partition rule.
    FilteredByQuotaKey,
    /// A finalist below the softmax ratio cutoff.
    FilteredByMinScoreRatio,
}
/// One axis, including unavailable and skipped observations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsiderationBreakdown {
    /// Declared input axis.
    pub source: InputSource,
    /// Sample before domain normalization, including any configured fallback.
    pub raw_input: Option<f32>,
    /// Clamped domain position.
    pub normalized_t: Option<f32>,
    /// Response at that position.
    pub curve_y: Option<f32>,
    /// Whether the curve was evaluated.
    pub evaluated: bool,
}
impl Default for ConsiderationBreakdown {
    fn default() -> Self {
        Self {
            source: InputSource::Agent(InputKey(0)),
            raw_input: None,
            normalized_t: None,
            curve_y: None,
            evaluated: false,
        }
    }
}
/// One action and target pair, or a summary row for a skipped action.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CandidateBreakdown {
    /// Competing channel.
    pub channel: ChannelId,
    /// Authored action.
    pub action: ActionId,
    /// Concrete target when enumerated.
    pub target: TargetKey,
    /// Whether this pair matches a live execution.
    pub is_incumbent: bool,
    /// Weighted utility before incumbent hysteresis.
    pub base_score: UtilityValue,
    /// Effective utility after hysteresis.
    pub final_utility: UtilityValue,
    /// Zero-based rank within the unique channel finalists.
    pub rank: Option<u8>,
    /// Quantized probability of primary selection before arbitration. Fallback
    /// proposes a ranked list without a random draw, so its rows report zero.
    pub selection_probability: NormalizedScore,
    /// Result of scoring.
    pub disposition: DecisionDisposition,
    /// First stored axis in the flat consideration buffer.
    pub consideration_start: usize,
    /// Number of axes actually stored.
    pub consideration_len: usize,
}
/// Caller-owned bounded diagnostic output.
#[derive(Debug)]
pub struct ExplainBuffers<'a> {
    /// Rows in scope and candidate order.
    pub candidates: &'a mut [CandidateBreakdown],
    /// Flat per-row axes.
    pub considerations: &'a mut [ConsiderationBreakdown],
}
/// Filled prefix lengths and omitted row counts.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ExplainSummary {
    /// Scope evaluated.
    pub scope: ScopeId,
    /// Stored rows.
    pub candidate_count: usize,
    /// Stored axes.
    pub consideration_count: usize,
    /// Omitted rows.
    pub truncated_candidates: usize,
    /// Omitted axes, including axes of omitted rows.
    pub truncated_considerations: usize,
}
#[cfg(feature = "alloc")]
/// Unbounded diagnostic output for one agent.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct AgentExplanation {
    /// Scope evaluated.
    pub scope: ScopeId,
    /// All action and target rows.
    pub candidates: Vec<CandidateBreakdown>,
    /// Flat axis records.
    pub considerations: Vec<ConsiderationBreakdown>,
}
#[cfg(feature = "alloc")]
impl AgentExplanation {
    /// Borrow the axes belonging to a row in this explanation.
    pub fn considerations_for(&self, c: &CandidateBreakdown) -> &[ConsiderationBreakdown] {
        self.considerations
            .get(c.consideration_start..c.consideration_start.saturating_add(c.consideration_len))
            .unwrap_or_default()
    }
}

enum Output<'a> {
    Fixed(ExplainBuffers<'a>),
    #[cfg(feature = "alloc")]
    Owned(&'a mut AgentExplanation),
}
struct Recorder<'a> {
    output: Output<'a>,
    summary: ExplainSummary,
    best: [Option<(ScoredCandidate, usize)>; MAX_CHANNELS as usize],
}
impl Recorder<'_> {
    fn axis(&mut self, row: ConsiderationBreakdown) {
        let n = self.summary.consideration_count;
        match &mut self.output {
            Output::Fixed(out) => {
                if n >= out.considerations.len()
                    || self.summary.candidate_count >= out.candidates.len()
                {
                    self.summary.truncated_considerations += 1;
                    return;
                }
                out.considerations[n] = row;
            }
            #[cfg(feature = "alloc")]
            Output::Owned(out) => out.considerations.push(row),
        }
        self.summary.consideration_count += 1;
    }
    fn finish_row(&mut self, mut row: CandidateBreakdown, priority: u16) {
        let i = self.summary.candidate_count;
        row.consideration_len = self.summary.consideration_count - row.consideration_start;
        if row.disposition == DecisionDisposition::Outscored {
            let candidate = ScoredCandidate {
                action: row.action,
                target: row.target,
                priority,
                is_incumbent: row.is_incumbent,
                utility: row.final_utility,
            };
            let best = &mut self.best[usize::from(row.channel.0)];
            if best.is_none_or(|(other, _)| candidate.cmp_rank(&other).is_gt()) {
                *best = Some((candidate, i));
            }
        }
        match &mut self.output {
            Output::Fixed(out) => {
                if i >= out.candidates.len() {
                    self.summary.truncated_candidates += 1;
                    return;
                }
                out.candidates[i] = row;
            }
            #[cfg(feature = "alloc")]
            Output::Owned(out) => out.candidates.push(row),
        }
        self.summary.candidate_count += 1;
    }
    fn evaluate(
        &mut self,
        k: &Kernel<'_, '_>,
        world: &(impl WorldView + ?Sized),
        agent: AgentId,
        action: &ActionDef,
        mut row: CandidateBreakdown,
    ) -> Result<(), KrisixError> {
        use DecisionDisposition::*;
        let axes = action
            .considerations
            .slice(k.brain().considerations())
            .ok_or(KrisixError::InvalidBrain)?;
        let s = Scalar4Token;
        let mut acc = s.splat_f32(1.0);
        for axis in axes {
            let source = axis.source;
            let mut record = ConsiderationBreakdown {
                source,
                ..Default::default()
            };
            if row.disposition == Outscored {
                let input = match source {
                    InputSource::Agent(key) => {
                        Some(world.read_input(agent, TargetKey::None, key)?)
                    }
                    InputSource::TargetPaired(key) => {
                        Some(world.read_input(agent, row.target, key)?)
                    }
                    InputSource::Slot { key } => Some(iaus::slot_score(
                        k.read_slot(agent, key).ok_or(KrisixError::InvalidBrain)?,
                    )?),
                    InputSource::SpatialProbe {
                        kind,
                        on_unavailable,
                    } => match world.spatial_probe(SpatialProbe {
                        kind,
                        agent,
                        target: row.target,
                    }) {
                        ProbeResult::Sample(value) => Some(value),
                        ProbeResult::Unavailable => match on_unavailable {
                            UnavailableProbePolicy::Fallback(value) => Some(value),
                            UnavailableProbePolicy::RejectCandidate => None,
                        },
                    },
                };
                if let Some(x) = input {
                    let t = iaus::normalize_domain_simd(
                        s,
                        s.splat_f32(x.get()),
                        axis.domain_min,
                        axis.domain_max,
                    );
                    let y = iaus::eval_curve_simd(s, t, axis.curve, k.brain().lut_table())?;
                    let mut lane = [0.0; 4];
                    s.store_f32s(t, &mut lane);
                    record.normalized_t = Some(lane[0]);
                    s.store_f32s(y, &mut lane);
                    record.raw_input = Some(x.get());
                    record.curve_y = Some(lane[0]);
                    record.evaluated = true;
                    acc = iaus::accumulate_axis_simd(s, acc, y, action.aggregation);
                } else {
                    row.disposition = ProbeUnavailable;
                }
            }
            self.axis(record);
        }
        if row.disposition == Outscored {
            let mut lane = [0.0; 4];
            s.store_f32s(
                iaus::finalize_aggregate_simd(s, acc, action.aggregation, axes.len()),
                &mut lane,
            );
            row.base_score = iaus::apply_weight_and_hysteresis(lane[0], action, false);
            row.final_utility =
                iaus::apply_weight_and_hysteresis(lane[0], action, row.is_incumbent);
            if row.final_utility == UtilityValue::ZERO {
                row.disposition = ConsiderationVeto;
            }
        }
        self.finish_row(row, action.priority);
        Ok(())
    }
}
impl Kernel<'_, '_> {
    /// Score every action in the committed scope without changing the kernel or allocating.
    /// Truncation limits output only. A winner outside the stored prefix still beats earlier rows.
    pub fn explain_agent_scoring_into<W: WorldView + ?Sized>(
        &self,
        agent: AgentId,
        world: &W,
        tick: Tick,
        buffers: ExplainBuffers<'_>,
    ) -> Result<ExplainSummary, KrisixError> {
        self.explain_agent_scoring_with_options_into(
            agent,
            world,
            tick,
            SelectionPolicy::ArgMax,
            None,
            buffers,
        )
    }
    /// Explain committed scoring with the same overlay and selection as a worker.
    /// Only the first occurrence of a repeated finalist receives its probability.
    pub fn explain_agent_scoring_with_options_into<W: WorldView + ?Sized>(
        &self,
        agent: AgentId,
        world: &W,
        tick: Tick,
        selection: SelectionPolicy,
        overlay: Option<&ActionWeightOverlay<'_>>,
        buffers: ExplainBuffers<'_>,
    ) -> Result<ExplainSummary, KrisixError> {
        self.explain(
            agent,
            world,
            tick,
            selection,
            overlay,
            Output::Fixed(buffers),
        )
    }
    /// Collect scoring diagnostics for the committed scope with owned storage.
    #[cfg(feature = "alloc")]
    pub fn explain_agent_scoring<W: WorldView + ?Sized>(
        &self,
        agent: AgentId,
        world: &W,
        tick: Tick,
    ) -> Result<AgentExplanation, KrisixError> {
        self.explain_agent_scoring_with_options(agent, world, tick, SelectionPolicy::ArgMax, None)
    }
    /// Collect all committed rows and their Stage 2 selection probabilities.
    #[cfg(feature = "alloc")]
    pub fn explain_agent_scoring_with_options<W: WorldView + ?Sized>(
        &self,
        agent: AgentId,
        world: &W,
        tick: Tick,
        selection: SelectionPolicy,
        overlay: Option<&ActionWeightOverlay<'_>>,
    ) -> Result<AgentExplanation, KrisixError> {
        let mut out = AgentExplanation::default();
        out.scope = self
            .explain(
                agent,
                world,
                tick,
                selection,
                overlay,
                Output::Owned(&mut out),
            )?
            .scope;
        Ok(out)
    }
    fn explain(
        &self,
        agent: AgentId,
        world: &(impl WorldView + ?Sized),
        tick: Tick,
        selection: SelectionPolicy,
        overlay: Option<&ActionWeightOverlay<'_>>,
        output: Output<'_>,
    ) -> Result<ExplainSummary, KrisixError> {
        use DecisionDisposition::*;
        selection.validate()?;
        if let Some(o) = overlay {
            o.validate(self.brain())?;
        }
        let (scope, _) = self.agent_scope(agent).ok_or(KrisixError::InvalidInput)?;
        let brain = self.brain();
        let ids = brain.scopes()[usize::from(scope.0)]
            .actions
            .slice(brain.scope_actions())
            .ok_or(KrisixError::InvalidBrain)?;
        let mut r = Recorder {
            output,
            summary: ExplainSummary {
                scope,
                ..Default::default()
            },
            best: [None; MAX_CHANNELS as usize],
        };
        let mut page = [TargetKey::None; 64];
        for &id in ids {
            let a = &brain.actions()[usize::from(id.0)];
            let scaled;
            let a = if let Some(o) = overlay {
                scaled = o.scaled(a);
                &scaled
            } else {
                a
            };
            let channel = a.channel;
            let incumbent = self.active_execution(agent, channel);
            let same_action = incumbent.is_some_and(|e| e.action == id);
            let locked =
                incumbent.is_some_and(|e| tick < e.commit_until && a.priority <= e.priority);
            let reason = if self.agent_cooldown(agent, id).is_some_and(|cd| tick < cd) {
                OnCooldown
            } else if locked && !same_action {
                CommitLocked
            } else if overlay.is_some() && a.weight == UtilityValue::ZERO {
                ConsiderationVeto
            } else if selection.competition(incumbent.is_some()).k() == 1
                && r.best[usize::from(channel.0)].is_some_and(|(best, _)| {
                    iaus::apply_weight_and_hysteresis(1.0, a, same_action) < best.utility
                })
            {
                ZeroAxisPruned
            } else {
                Outscored
            };
            let mut record = |target, mut disposition| {
                let is_incumbent = same_action && incumbent.is_some_and(|e| e.target == target);
                if disposition == Outscored {
                    if locked && !is_incumbent {
                        disposition = CommitLocked;
                    } else if same_action && !is_incumbent && a.cooldown_ticks.0 > 0 {
                        disposition = OnCooldown;
                    } else if a.targeted && target == TargetKey::None
                        || a.quota_pool.is_some_and(|pool| {
                            !brain.quota_pools()[usize::from(pool.0)]
                                .keying
                                .accepts_target(target)
                        })
                    {
                        disposition = FilteredByQuotaKey;
                    }
                }
                r.evaluate(
                    self,
                    world,
                    agent,
                    a,
                    CandidateBreakdown {
                        action: id,
                        channel,
                        target,
                        is_incumbent,
                        disposition,
                        consideration_start: r.summary.consideration_count,
                        ..Default::default()
                    },
                )
            };
            if !a.targeted || reason != Outscored {
                record(TargetKey::None, reason)?;
                continue;
            }
            let mut cursor = Some(0);
            let mut seen = false;
            while let Some(start) = cursor {
                let progress = iaus::candidate_page(world, agent, id, start, &mut page)?;
                for &target in &page[..progress.written] {
                    seen = true;
                    record(target, Outscored)?;
                }
                cursor = progress.next;
            }
            if !seen {
                record(TargetKey::None, NoCandidates)?;
            }
        }
        let rows = match r.output {
            Output::Fixed(out) => out.candidates,
            #[cfg(feature = "alloc")]
            Output::Owned(out) => out.candidates.as_mut_slice(),
        };
        let rows = &mut rows[..r.summary.candidate_count];
        let mut scratch = [ScoredCandidate::default(); MAX_TOP_K];
        for (c, best) in r.best.into_iter().enumerate() {
            let Some((winner, index)) = best else {
                continue;
            };
            let channel = ChannelId(c as u8);
            let policy = selection.competition(self.active_execution(agent, channel).is_some());
            if policy.k() == 1 {
                if let Some(row) = rows.get_mut(index) {
                    row.rank = Some(0);
                    row.disposition = Selected;
                    if !matches!(policy, SelectionPolicy::TopKFallback { .. }) {
                        row.selection_probability = NormalizedScore::ONE;
                    }
                }
                continue;
            }
            // Replay the frozen channel only if the recorder omitted candidates.
            // Otherwise all scored pairs are already available in scope order.
            let out = &mut scratch[..policy.k()];
            let count = if r.summary.truncated_candidates != 0 {
                self.score_agent_top_k_into(
                    agent,
                    channel,
                    world,
                    tick,
                    verim::simd::SimdMode::Scalar4,
                    iaus::ScoringMode::Exhaustive,
                    overlay,
                    out,
                )?
            } else {
                let mut top = TopKBuffer::new(out);
                for row in rows
                    .iter()
                    .filter(|r| r.channel == channel && r.disposition == Outscored)
                {
                    top.insert(ScoredCandidate {
                        action: row.action,
                        target: row.target,
                        priority: brain.actions()[usize::from(row.action.0)].priority,
                        is_incumbent: row.is_incumbent,
                        utility: row.final_utility,
                    });
                }
                top.ranked().len()
            };
            let ranked = &out[..count];
            debug_assert_eq!(ranked.first(), Some(&winner));
            let sample = policy.sample(ranked, tick, agent, channel, scope);
            for (rank, candidate) in ranked.iter().enumerate() {
                let Some(row) = rows.iter_mut().find(|row| {
                    row.action == candidate.action
                        && row.target == candidate.target
                        && row.final_utility == candidate.utility
                }) else {
                    continue;
                };
                row.rank = Some(rank as u8);
                if let Some(ref sample) = sample {
                    row.selection_probability = sample.probability(rank);
                    if rank >= sample.eligible {
                        row.disposition = FilteredByMinScoreRatio;
                    } else if rank == sample.index {
                        row.disposition = Selected;
                    }
                } else if rank == 0 {
                    row.disposition = Selected;
                }
            }
        }
        Ok(r.summary)
    }
}
