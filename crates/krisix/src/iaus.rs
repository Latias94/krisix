//! Target-paired IAUS scoring, horizontal `verim` SIMD evaluation, hysteresis, and safe pruning.

use core::cmp::Ordering;

use verim::{
    math::{floor_f32, min_f32, next_up_f32},
    simd::{MAX_SIMD_LANES, Scalar4Token, Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd},
};

use crate::{
    brain::{
        ActionDef, Aggregation, CompiledBrain, ConsiderationDef, InputSource, ResponseCurve,
        UnavailableProbePolicy,
    },
    error::KrisixError,
    identity::{ActionId, AgentId, ChannelId, TargetKey},
    score::{NormalizedScore, UtilityValue, canonicalize_nonnegative_f32},
    world::{ProbeResult, SpatialProbe, WorldView},
};

/// Toggle between provably conservative upper-bound pruning and full exhaustive evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScoringMode {
    /// Skip remaining consideration axes only when a proven upper bound cannot tie or beat incumbent.
    ///
    /// Requires valid inputs for every eligible pair. Pruning can skip reads and their
    /// errors. With valid inputs the winner matches exhaustive scoring at every SIMD width.
    #[default]
    Pruned,
    /// Evaluate every consideration axis for every candidate pair.
    Exhaustive,
}

/// Scored candidate pair competing on a single action channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScoredCandidate {
    /// Action identifier.
    pub action: ActionId,
    /// Paired target identity (`TargetKey::None` for untargeted actions).
    pub target: TargetKey,
    /// Action priority from the compiled brain.
    pub priority: u16,
    /// Whether this exact `(action, target)` pair is the live valid incumbent on its channel.
    pub is_incumbent: bool,
    /// Final effective utility after aggregation, weighting, and optional incumbent hysteresis.
    pub utility: UtilityValue,
}

impl ScoredCandidate {
    /// Total deterministic comparison order independent of lane, batch, or enumeration order.
    ///
    /// Returns `Ordering::Greater` when `self` beats `other`.
    #[inline]
    pub fn cmp_rank(&self, other: &Self) -> Ordering {
        self.utility
            .cmp(&other.utility)
            .then_with(|| self.priority.cmp(&other.priority))
            .then_with(|| self.is_incumbent.cmp(&other.is_incumbent))
            .then_with(|| other.action.cmp(&self.action))
            .then_with(|| other.target.cmp(&self.target))
    }
}

/// Live incumbent on one channel before scoring (invalidated executions are `None`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelIncumbent {
    /// Currently executing action.
    pub action: ActionId,
    /// Currently paired target.
    pub target: TargetKey,
}

/// Flush true IEEE-754 binary32 subnormals and `-0.0` to `+0.0` per SIMD lane.
#[inline(always)]
fn flush_subnormal_exact_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    let exp_bits = s.bit_and_u32(s.f32_to_bits(x), s.splat_u32(0x7F80_0000));
    let zero_or_sub = s.cmp_eq_u32(exp_bits, s.splat_u32(0));
    s.select(zero_or_sub, s.splat_f32(0.0), x)
}

/// Clamp finite lane values to `[0.0, 1.0]` with exact subnormal and zero canonicalization.
#[inline(always)]
fn clamp_canonical01_simd<S: Simd>(s: S, x: S::F32s) -> S::F32s {
    let zero = s.splat_f32(0.0);
    let one = s.splat_f32(1.0);
    let clamped = s.min(s.max(x, zero), one);
    flush_subnormal_exact_simd(s, clamped)
}

/// Linear interpolation `y0 + (y1 - y0) * t` with exact endpoints at `t == 0` and `t == 1`.
#[inline(always)]
fn lerp_endpoints_simd<S: Simd>(
    s: S,
    y0: NormalizedScore,
    y1: NormalizedScore,
    t: S::F32s,
) -> S::F32s {
    if y0 == NormalizedScore::ZERO && y1 == NormalizedScore::ONE {
        return t;
    }
    let y0v = s.splat_f32(y0.get());
    let y1v = s.splat_f32(y1.get());
    let zero = s.splat_f32(0.0);
    let one = s.splat_f32(1.0);
    let raw = s.add(y0v, s.mul(s.sub(y1v, y0v), t));
    let clamped = clamp_canonical01_simd(s, raw);
    let with_hi = s.select(s.cmp_eq(t, one), y1v, clamped);
    s.select(s.cmp_eq(t, zero), y0v, with_hi)
}

/// Map `x in [0, 1]` into normalized domain `[domain_min, domain_max] -> [0, 1]`.
#[inline(always)]
fn normalize_domain_simd<S: Simd>(
    s: S,
    x: S::F32s,
    domain_min: NormalizedScore,
    domain_max: NormalizedScore,
) -> S::F32s {
    if domain_min == NormalizedScore::ZERO && domain_max == NormalizedScore::ONE {
        return x;
    }
    let lo = s.splat_f32(domain_min.get());
    let hi = s.splat_f32(domain_max.get());
    let span = s.splat_f32(domain_max.get() - domain_min.get());
    let t_raw = s.div(s.sub(x, lo), span);
    let t = clamp_canonical01_simd(s, t_raw);
    let with_hi = s.select(s.cmp_ge(x, hi), s.splat_f32(1.0), t);
    s.select(s.cmp_le(x, lo), s.splat_f32(0.0), with_hi)
}

/// Evaluate one [ResponseCurve] lane-wise across `S::LANES` normalized inputs.
#[inline(always)]
fn eval_curve_simd<S: Simd>(
    s: S,
    t: S::F32s,
    curve: ResponseCurve,
    lut_table: &[NormalizedScore],
) -> Result<S::F32s, KrisixError> {
    Ok(match curve {
        ResponseCurve::Linear { y0, y1 } => lerp_endpoints_simd(s, y0, y1, t),
        ResponseCurve::Step {
            threshold,
            below,
            above,
        } => {
            let mask = s.cmp_lt(t, s.splat_f32(threshold.get()));
            s.select(mask, s.splat_f32(below.get()), s.splat_f32(above.get()))
        }
        ResponseCurve::Smoothstep { y0, y1 } => {
            // s = (t * t) * (3.0 - (2.0 * t))
            let t2 = s.mul(t, t);
            let factor = s.sub(s.splat_f32(3.0), s.mul(s.splat_f32(2.0), t));
            let shaped = clamp_canonical01_simd(s, s.mul(t2, factor));
            let shaped = s.select(s.cmp_eq(t, s.splat_f32(1.0)), s.splat_f32(1.0), shaped);
            let shaped = s.select(s.cmp_eq(t, s.splat_f32(0.0)), s.splat_f32(0.0), shaped);
            lerp_endpoints_simd(s, y0, y1, shaped)
        }
        ResponseCurve::Polynomial { exponent, y0, y1 } => {
            let mut acc = t;
            let mut step = 1u8;
            while step < exponent {
                acc = flush_subnormal_exact_simd(s, s.mul(acc, t));
                step += 1;
            }
            lerp_endpoints_simd(s, y0, y1, acc)
        }
        ResponseCurve::RationalSigmoid { k, y0, y1 } => {
            let zero = s.splat_f32(0.0);
            let one = s.splat_f32(1.0);
            let two = s.splat_f32(2.0);
            let half = s.splat_f32(0.5);
            let kv = s.splat_f32(k);
            // u = (2.0 * t) - 1.0
            let u = s.sub(s.mul(two, t), one);
            // g = ((1.0 + k) * u) / (1.0 + (k * |u|))
            let num = s.mul(s.add(one, kv), u);
            let den = s.add(one, s.mul(kv, s.abs(u)));
            let g = s.div(num, den);
            let shaped = clamp_canonical01_simd(s, s.mul(half, s.add(g, one)));
            let shaped = s.select(s.cmp_eq(t, one), one, shaped);
            let shaped = s.select(s.cmp_eq(t, zero), zero, shaped);
            lerp_endpoints_simd(s, y0, y1, shaped)
        }
        ResponseCurve::BakedLut { offset, len } => {
            let mut lanes = [0.0_f32; MAX_SIMD_LANES];
            s.store_f32s(t, &mut lanes);
            let mut out = [0.0_f32; MAX_SIMD_LANES];
            let count = usize::from(len);
            let lut = crate::brain::IndexRange::new(offset, u32::from(len))
                .slice(lut_table)
                .filter(|lut| lut.len() >= 2)
                .ok_or(KrisixError::InvalidBrain)?;
            let sample = |i: usize| lut.get(i).map(|v| v.get()).ok_or(KrisixError::InvalidBrain);
            let max_seg = (count - 1) as f32;
            let last_idx = count - 1;
            let mut i = 0;
            while i < S::LANES {
                let tv = lanes[i];
                out[i] = if tv <= 0.0 {
                    sample(0)?
                } else if tv >= 1.0 {
                    sample(last_idx)?
                } else {
                    let scaled = tv * max_seg;
                    let fl = floor_f32(scaled);
                    let idx = (fl as usize).min(last_idx - 1);
                    let frac = scaled - (idx as f32);
                    let a = sample(idx)?;
                    let b = sample(idx + 1)?;
                    if frac <= 0.0 {
                        a
                    } else if frac >= 1.0 {
                        b
                    } else {
                        NormalizedScore::clamp_finite(a + (b - a) * frac).get()
                    }
                };
                i += 1;
            }
            s.load_f32s(&out)
        }
    })
}

/// Evaluate one consideration on a single scalar input with bit-exact SIMD parity.
/// Returns [KrisixError::InvalidBrain] for invalid domains, curves or LUT ranges.
pub fn eval_consideration_scalar(
    input: NormalizedScore,
    consideration: &ConsiderationDef,
    lut_table: &[NormalizedScore],
) -> Result<NormalizedScore, KrisixError> {
    consideration.validate(lut_table.len())?;
    let s = Scalar4Token;
    let x = s.splat_f32(input.get());
    let t = normalize_domain_simd(s, x, consideration.domain_min, consideration.domain_max);
    let y = eval_curve_simd(s, t, consideration.curve, lut_table)?;
    let mut out = [0.0_f32; MAX_SIMD_LANES];
    s.store_f32s(y, &mut out);
    Ok(NormalizedScore::clamp_finite(out[0]))
}

/// Apply aggregation compensation (for `CompensatedProduct`) in exact SIMD arithmetic.
#[inline(always)]
fn finalize_aggregate_simd<S: Simd>(
    s: S,
    acc: S::F32s,
    aggregation: Aggregation,
    consideration_count: usize,
) -> S::F32s {
    match aggregation {
        Aggregation::Product | Aggregation::Minimum => acc,
        Aggregation::CompensatedProduct => {
            if consideration_count <= 1 {
                return acc;
            }
            let one = s.splat_f32(1.0);
            let mod_factor = s.splat_f32(1.0 - (1.0 / (consideration_count as f32)));
            let make_up = s.mul(s.sub(one, acc), mod_factor);
            let compensated = s.add(acc, s.mul(make_up, acc));
            clamp_canonical01_simd(s, compensated)
        }
    }
}

/// Compute a provably conservative upper bound on final effective utility for pruning.
///
/// The bound is guaranteed `>= final_effective_utility` under IEEE-754 RNE for every valid
/// continuation of remaining considerations in `[0, 1]`.
#[inline(always)]
fn upper_bound_utility(
    acc: f32,
    aggregation: Aggregation,
    consideration_count: usize,
    action: &ActionDef,
    is_incumbent: bool,
) -> UtilityValue {
    let score_upper = match aggregation {
        Aggregation::Product | Aggregation::Minimum => acc,
        Aggregation::CompensatedProduct => {
            if acc <= 0.0 {
                0.0
            } else if consideration_count <= 1 {
                acc
            } else {
                let mod_factor = 1.0 - (1.0 / (consideration_count as f32));
                let make_up = (1.0 - acc) * mod_factor;
                let comp = NormalizedScore::clamp_finite(acc + (make_up * acc)).get();
                // Add 2-ULP conservative safety margin so RNE rounding can never under-bound.
                min_f32(1.0, next_up_f32(next_up_f32(comp)))
            }
        }
    };
    apply_weight_and_hysteresis(score_upper, action, is_incumbent)
}

/// Apply action weight and optional incumbent hysteresis in fixed non-FMA order.
///
/// A zero base utility (consideration veto) remains zero even for an incumbent.
#[inline(always)]
pub(crate) fn apply_weight_and_hysteresis(
    aggregated_score: f32,
    action: &ActionDef,
    is_incumbent: bool,
) -> UtilityValue {
    let base = UtilityValue::saturate_nonnegative(aggregated_score * action.weight.get());
    if base == UtilityValue::ZERO || !is_incumbent {
        return base;
    }
    let mul = action.hysteresis_multiplier.get();
    let add = action.hysteresis_additive.get();
    let scaled = if mul == 1.0 {
        base.get()
    } else {
        UtilityValue::saturate_nonnegative(base.get() * mul).get()
    };
    if add == 0.0 {
        UtilityValue::saturate_nonnegative(scaled)
    } else {
        UtilityValue::saturate_nonnegative(scaled + add)
    }
}

/// Read one consideration's frozen input from `WorldView`.
/// Returns `Ok(None)` when a spatial probe is unavailable under `RejectCandidate`.
#[inline(always)]
fn read_consideration_input<W: WorldView + ?Sized>(
    world: &W,
    agent: AgentId,
    target: TargetKey,
    source: InputSource,
) -> Result<Option<NormalizedScore>, KrisixError> {
    match source {
        InputSource::Agent(key) => world.read_input(agent, TargetKey::None, key).map(Some),
        InputSource::TargetPaired(key) => world.read_input(agent, target, key).map(Some),
        InputSource::SpatialProbe {
            kind,
            on_unavailable,
        } => match world.spatial_probe(SpatialProbe {
            kind,
            agent,
            target,
        }) {
            ProbeResult::Sample(score) => Ok(Some(score)),
            ProbeResult::Unavailable => match on_unavailable {
                UnavailableProbePolicy::RejectCandidate => Ok(None),
                UnavailableProbePolicy::Fallback(score) => Ok(Some(score)),
            },
        },
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn score_action_targets_simd<S: Simd, W: WorldView + ?Sized>(
    s: S,
    brain: &CompiledBrain<'_>,
    action: &ActionDef,
    agent: AgentId,
    targets: &[TargetKey],
    incumbent: Option<ChannelIncumbent>,
    world: &W,
    scoring_mode: ScoringMode,
    mut best: Option<ScoredCandidate>,
) -> Result<Option<ScoredCandidate>, KrisixError> {
    let considerations = action
        .considerations
        .slice(brain.considerations())
        .ok_or(KrisixError::InvalidBrain)?;
    let lut_table = brain.lut_table();
    let c_len = considerations.len();
    for chunk in targets.chunks(S::LANES) {
        let chunk_len = chunk.len();
        let mut active = [false; MAX_SIMD_LANES];
        let mut is_inc = [false; MAX_SIMD_LANES];
        let mut lane_targets = [TargetKey::None; MAX_SIMD_LANES];

        for (lane, &target) in chunk.iter().enumerate() {
            lane_targets[lane] = target;
            active[lane] = true;
            is_inc[lane] =
                incumbent.is_some_and(|inc| inc.action == action.id && inc.target == target);
        }

        let mut acc = s.splat_f32(1.0);
        let mut pruned_all = false;

        // Pre-check zero-axis upper bound (before even reading world inputs) when pruning.
        if scoring_mode == ScoringMode::Pruned
            && let Some(ref best_so_far) = best
        {
            let mut any_viable = false;
            for &lane_inc in &is_inc[..chunk_len] {
                let ub = upper_bound_utility(1.0, action.aggregation, c_len, action, lane_inc);
                if ub >= best_so_far.utility {
                    any_viable = true;
                    break;
                }
            }
            if !any_viable {
                pruned_all = true;
            }
        }

        if !pruned_all {
            for (c_idx, cons) in considerations.iter().enumerate() {
                let mut raw_inputs = [0.0_f32; MAX_SIMD_LANES];
                let mut any_active = false;
                for lane in 0..chunk_len {
                    if !active[lane] {
                        continue;
                    }
                    match read_consideration_input(world, agent, lane_targets[lane], cons.source)? {
                        Some(score) => {
                            raw_inputs[lane] = score.get();
                            any_active = true;
                        }
                        None => {
                            active[lane] = false;
                        }
                    }
                }
                if !any_active {
                    pruned_all = true;
                    break;
                }

                let x = s.load_f32s(&raw_inputs);
                let t = normalize_domain_simd(s, x, cons.domain_min, cons.domain_max);
                let y = eval_curve_simd(s, t, cons.curve, lut_table)?;

                acc = match action.aggregation {
                    Aggregation::Product | Aggregation::CompensatedProduct => {
                        flush_subnormal_exact_simd(s, s.mul(acc, y))
                    }
                    Aggregation::Minimum => s.min(acc, y),
                };

                // Skip upper-bound check on the final consideration (no remaining axes to save!).
                if scoring_mode == ScoringMode::Pruned && c_idx + 1 < c_len {
                    let min_viable = best.map_or(UtilityValue::ZERO, |b| b.utility);
                    let mut acc_lanes = [0.0_f32; MAX_SIMD_LANES];
                    s.store_f32s(acc, &mut acc_lanes);
                    let mut any_viable = false;
                    for lane in 0..chunk_len {
                        if !active[lane] {
                            continue;
                        }
                        let ub = upper_bound_utility(
                            acc_lanes[lane],
                            action.aggregation,
                            c_len,
                            action,
                            is_inc[lane],
                        );
                        // Zero utility is vetoed; strict `<` retains exact ties.
                        if ub == UtilityValue::ZERO || ub < min_viable {
                            active[lane] = false;
                        } else {
                            any_viable = true;
                        }
                    }
                    if !any_viable {
                        pruned_all = true;
                        break;
                    }
                }
            }
        }

        if !pruned_all {
            let final_scores = finalize_aggregate_simd(s, acc, action.aggregation, c_len);
            let mut scores_buf = [0.0_f32; MAX_SIMD_LANES];
            s.store_f32s(final_scores, &mut scores_buf);
            for lane in 0..chunk_len {
                if !active[lane] {
                    continue;
                }
                let utility = apply_weight_and_hysteresis(
                    canonicalize_nonnegative_f32(scores_buf[lane]),
                    action,
                    is_inc[lane],
                );
                if utility == UtilityValue::ZERO {
                    continue;
                }
                let candidate = ScoredCandidate {
                    action: action.id,
                    target: lane_targets[lane],
                    priority: action.priority,
                    is_incumbent: is_inc[lane],
                    utility,
                };
                let replace = match best {
                    None => true,
                    Some(ref prev) => candidate.cmp_rank(prev) == Ordering::Greater,
                };
                if replace {
                    best = Some(candidate);
                }
            }
        }
    }

    Ok(best)
}

struct ActionBatchScorer<'a, 'b, W: WorldView + ?Sized> {
    brain: &'a CompiledBrain<'b>,
    action: &'a ActionDef,
    agent: AgentId,
    targets: &'a [TargetKey],
    incumbent: Option<ChannelIncumbent>,
    world: &'a W,
    scoring_mode: ScoringMode,
    best: Option<ScoredCandidate>,
}

impl<W: WorldView + ?Sized> SimdDispatch for ActionBatchScorer<'_, '_, W> {
    type Output = Result<Option<ScoredCandidate>, KrisixError>;

    #[inline(always)]
    fn call<S: Simd>(self, s: S) -> Self::Output {
        score_action_targets_simd(
            s,
            self.brain,
            self.action,
            self.agent,
            self.targets,
            self.incumbent,
            self.world,
            self.scoring_mode,
            self.best,
        )
    }
}

/// Score all eligible targets for one action on one agent using the requested `verim` SIMD mode.
///
/// Updates `best` in place if a higher-ranked `(ActionId, TargetKey)` pair is found.
#[allow(clippy::too_many_arguments)]
pub fn score_action_targets<W: WorldView + ?Sized>(
    brain: &CompiledBrain<'_>,
    action: &ActionDef,
    agent: AgentId,
    targets: &[TargetKey],
    incumbent: Option<ChannelIncumbent>,
    world: &W,
    simd_mode: SimdMode,
    scoring_mode: ScoringMode,
    best: Option<ScoredCandidate>,
) -> Result<Option<ScoredCandidate>, KrisixError> {
    if targets.is_empty() {
        return Ok(best);
    }
    let level = SimdLevel::resolve(simd_mode);
    dispatch_simd(
        level,
        ActionBatchScorer {
            brain,
            action,
            agent,
            targets,
            incumbent,
            world,
            scoring_mode,
            best,
        },
    )
}

/// Active commit-window lock on one channel (`tick < commit_until`).
///
/// While locked, only the exact incumbent `(action, target)` renewal or a strictly higher-priority
/// action may compete on this channel during Stage 2 scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitLock {
    /// Currently executing action.
    pub action: ActionId,
    /// Currently paired target.
    pub target: TargetKey,
    /// Priority of the locked execution.
    pub priority: u16,
}

/// Evaluate all eligible actions for an agent on a single channel using an already-dispatched SIMD token.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn score_channel_actions_with_simd<S: Simd, W: WorldView + ?Sized>(
    s: S,
    brain: &CompiledBrain<'_>,
    action_ids: &[ActionId],
    channel: ChannelId,
    agent: AgentId,
    is_action_ready: impl Fn(ActionId) -> bool,
    incumbent: Option<ChannelIncumbent>,
    commit_lock: Option<CommitLock>,
    world: &W,
    scoring_mode: ScoringMode,
    target_scratch: &mut [TargetKey],
) -> Result<Option<ScoredCandidate>, KrisixError> {
    let mut best: Option<ScoredCandidate> = None;
    if channel.0 >= brain.num_channels() {
        return Err(KrisixError::InvalidBrain);
    }
    let untargeted = [TargetKey::None];

    for &aid in action_ids {
        let action = brain
            .actions()
            .get(usize::from(aid.0))
            .ok_or(KrisixError::InvalidBrain)?;
        if action.channel != channel || !is_action_ready(aid) {
            continue;
        }
        if let Some(lock) = commit_lock
            && action.priority <= lock.priority
            && aid != lock.action
        {
            continue;
        }
        if !action.targeted {
            if let Some(lock) = commit_lock
                && action.priority <= lock.priority
                && (aid != lock.action || TargetKey::None != lock.target)
            {
                continue;
            }
            best = score_action_targets_simd(
                s,
                brain,
                action,
                agent,
                &untargeted,
                incumbent,
                world,
                scoring_mode,
                best,
            )?;
        } else {
            let batch = world.gather_candidates(agent, aid);
            if batch.0.is_empty() {
                continue;
            }
            if target_scratch.is_empty() {
                return Err(KrisixError::CapacityExceeded);
            }
            let required_target = commit_lock
                .filter(|lock| action.priority <= lock.priority)
                .map(|lock| lock.target)
                .or_else(|| {
                    incumbent
                        .filter(|inc| inc.action == aid && action.cooldown_ticks.0 > 0)
                        .map(|inc| inc.target)
                });
            let pool = action
                .quota_pool
                .map(|id| {
                    brain
                        .quota_pools()
                        .get(usize::from(id.0))
                        .ok_or(KrisixError::InvalidBrain)
                })
                .transpose()?;
            let mut candidates =
                batch
                    .0
                    .iter()
                    .map(|candidate| candidate.target)
                    .filter(|&target| {
                        target != TargetKey::None
                            && required_target.is_none_or(|required| required == target)
                            && pool.is_none_or(|pool| {
                                crate::quota::lease_key_for_proposal(
                                    pool.id,
                                    pool.keyed_by_target_slot,
                                    target,
                                )
                                .is_some()
                            })
                    });
            loop {
                let mut filled = 0;
                for (dst, target) in target_scratch.iter_mut().zip(&mut candidates) {
                    *dst = target;
                    filled += 1;
                }
                if filled == 0 {
                    break;
                }
                let targets = target_scratch
                    .get(..filled)
                    .ok_or(KrisixError::InvalidBrain)?;
                best = score_action_targets_simd(
                    s,
                    brain,
                    action,
                    agent,
                    targets,
                    incumbent,
                    world,
                    scoring_mode,
                    best,
                )?;
                if filled < target_scratch.len() {
                    break;
                }
            }
        }
    }

    Ok(best)
}

/// Evaluate all eligible actions for an agent on a single channel and return the best pair.
///
/// `target_scratch` is a caller-provided buffer used to extract `TargetKey`s from
/// `WorldView::gather_candidates` without allocating; if a batch exceeds `target_scratch.len()`,
/// candidates are processed in deterministic chunks of `target_scratch.len()`.
#[allow(clippy::too_many_arguments)]
pub fn score_channel_actions<W: WorldView + ?Sized>(
    brain: &CompiledBrain<'_>,
    action_ids: &[ActionId],
    channel: ChannelId,
    agent: AgentId,
    is_action_ready: impl Fn(ActionId) -> bool,
    incumbent: Option<ChannelIncumbent>,
    commit_lock: Option<CommitLock>,
    world: &W,
    simd_mode: SimdMode,
    scoring_mode: ScoringMode,
    target_scratch: &mut [TargetKey],
) -> Result<Option<ScoredCandidate>, KrisixError> {
    struct ChannelScorer<'a, 'b, F, W: WorldView + ?Sized> {
        brain: &'a CompiledBrain<'b>,
        action_ids: &'a [ActionId],
        channel: ChannelId,
        agent: AgentId,
        is_action_ready: F,
        incumbent: Option<ChannelIncumbent>,
        commit_lock: Option<CommitLock>,
        world: &'a W,
        scoring_mode: ScoringMode,
        target_scratch: &'a mut [TargetKey],
    }
    impl<F: Fn(ActionId) -> bool, W: WorldView + ?Sized> SimdDispatch for ChannelScorer<'_, '_, F, W> {
        type Output = Result<Option<ScoredCandidate>, KrisixError>;
        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> Self::Output {
            score_channel_actions_with_simd(
                s,
                self.brain,
                self.action_ids,
                self.channel,
                self.agent,
                self.is_action_ready,
                self.incumbent,
                self.commit_lock,
                self.world,
                self.scoring_mode,
                self.target_scratch,
            )
        }
    }
    dispatch_simd(
        SimdLevel::resolve(simd_mode),
        ChannelScorer {
            brain,
            action_ids,
            channel,
            agent,
            is_action_ready,
            incumbent,
            commit_lock,
            world,
            scoring_mode,
            target_scratch,
        },
    )
}
