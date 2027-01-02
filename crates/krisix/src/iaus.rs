//! Target-paired IAUS scoring, horizontal `verim` SIMD evaluation, hysteresis, and safe pruning.

mod selection;

pub(crate) use selection::TopKBuffer;
pub use selection::{
    ActionWeightOverlay, MAX_TOP_K, SelectionPolicy, SoftmaxSelection, select_softmax_q24,
    softmax_draw_u32,
};

use core::cmp::Ordering;
use verim::{
    math::{floor_f32, max_zero_f32, min_f32, next_down_f32, next_up_f32},
    simd::{MAX_SIMD_LANES, Scalar4Token, Simd, SimdDispatch, SimdLevel, SimdMode, dispatch_simd},
};

use crate::{
    brain::{
        ActionDef, Aggregation, CompiledBrain, ConsiderationDef, InputSource, ResponseCurve,
        SlotKey, SlotValue, UnavailableProbePolicy,
    },
    error::KrisixError,
    identity::{ActionId, AgentId, ChannelId, InputKey, ScopeId, TargetKey},
    score::{NormalizedScore, UtilityValue, canonicalize_nonnegative_f32},
    world::{ProbeResult, SpatialProbe, WorldView},
};

type SlotLookup<'a> = dyn Fn(SlotKey) -> Result<SlotValue, KrisixError> + 'a;

pub(crate) fn slot_score(value: SlotValue) -> Result<NormalizedScore, KrisixError> {
    match value {
        SlotValue::Bool(true) => Ok(NormalizedScore::ONE),
        SlotValue::Bool(false) => Ok(NormalizedScore::ZERO),
        SlotValue::Score(s) => Ok(s),
        _ => Err(KrisixError::InvalidBrain),
    }
}
pub(crate) fn candidate_page(
    world: &(impl WorldView + ?Sized),
    agent: AgentId,
    action: ActionId,
    start: u32,
    out: &mut [TargetKey],
) -> Result<crate::world::CandidatePage, KrisixError> {
    let page = world.gather_candidates_into(agent, action, start, out)?;
    if page.written > out.len()
        || page
            .next
            .is_some_and(|next| next <= start || page.written == 0)
    {
        return Err(KrisixError::InvalidInput);
    }
    Ok(page)
}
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
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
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

/// Validate every lane is finite and within `[0.0, 1.0]` (accepting `-0.0` and positive
/// subnormals, rejecting NaN, ±Inf, negative normals, and negative subnormals even under
/// hardware FTZ) and return `(valid_mask, canonical_safe_values)`.
///
/// Invalid lanes map to `+0.0` in the returned vector so downstream curve evaluation never
/// observes NaN/Inf/out-of-range floats while callers defer a single `s.bitmask` check until
/// the end of the chunk (zero per-axis SIMD-to-GPR stalls).
#[inline(always)]
pub fn validate_and_canonicalize_batch_simd<S: Simd>(s: S, x: S::F32s) -> (S::Mask, S::F32s) {
    let bits = s.f32_to_bits(x);
    let sign_mask = s.splat_u32(0x8000_0000);
    let zero_u32 = s.splat_u32(0);
    // Non-negative bit pattern (sign == 0) OR exact `-0.0` (`0x8000_0000`).
    // Rejects negative normals, negative subnormals (even if FTZ=1), `-inf`, and `-NaN`.
    let nonneg_or_neg_zero = s.mask_or(
        s.cmp_eq_u32(s.bit_and_u32(bits, sign_mask), zero_u32),
        s.cmp_eq_u32(bits, sign_mask),
    );
    // `x <= 1.0` rejects `> 1.0`, `+inf`, and `+NaN`.
    let valid = s.mask_and(nonneg_or_neg_zero, s.cmp_le(x, s.splat_f32(1.0)));
    let exp_bits = s.bit_and_u32(bits, s.splat_u32(0x7F80_0000));
    let zero_or_sub = s.cmp_eq_u32(exp_bits, zero_u32);
    let keep_x = s.mask_andnot(zero_or_sub, valid);
    (valid, s.select(keep_x, x, s.splat_f32(0.0)))
}

#[inline(always)]
pub(crate) fn validate_and_canonicalize_batch_lane<S: Simd>(
    s: S,
    x: S::F32s,
) -> (S::Mask, S::F32s) {
    validate_and_canonicalize_batch_simd(s, x)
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
pub(crate) fn normalize_domain_simd<S: Simd>(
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

/// Cold scalar LUT evaluator outlined so `BakedLut` never bloats hot SIMD register allocation.
#[cold]
#[inline(never)]
fn eval_baked_lut_lanes(
    lanes: &[f32; MAX_SIMD_LANES],
    lane_count: usize,
    offset: u32,
    len: u16,
    lut_table: &[NormalizedScore],
) -> Result<[f32; MAX_SIMD_LANES], KrisixError> {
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
    while i < lane_count {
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
    Ok(out)
}

/// Evaluate one [ResponseCurve] lane-wise across `S::LANES` normalized inputs.
#[inline(always)]
pub(crate) fn eval_curve_simd<S: Simd>(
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
            let acc = match exponent {
                0 | 1 => t,
                2 => flush_subnormal_exact_simd(s, s.mul(t, t)),
                3 => {
                    let t2 = flush_subnormal_exact_simd(s, s.mul(t, t));
                    flush_subnormal_exact_simd(s, s.mul(t2, t))
                }
                _ => {
                    let mut acc = t;
                    let mut step = 1u8;
                    while step < exponent {
                        acc = flush_subnormal_exact_simd(s, s.mul(acc, t));
                        step += 1;
                    }
                    acc
                }
            };
            lerp_endpoints_simd(s, y0, y1, acc)
        }
        ResponseCurve::RationalSigmoid { k, y0, y1 } => {
            if k == 0.0 {
                return Ok(lerp_endpoints_simd(s, y0, y1, t));
            }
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
            let out = eval_baked_lut_lanes(&lanes, S::LANES, offset, len, lut_table)?;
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

/// Validate a consideration's domain/curve parameters and evaluate `S::LANES` canonical `[0, 1]`
/// inputs with bit-exact 5-backend SIMD parity.
///
/// Reuses [ConsiderationDef] validation as the single validation source of truth.
#[inline(always)]
pub fn eval_consideration_simd<S: Simd>(
    s: S,
    x: S::F32s,
    domain_min: NormalizedScore,
    domain_max: NormalizedScore,
    curve: ResponseCurve,
    lut_table: &[NormalizedScore],
) -> Result<S::F32s, KrisixError> {
    let def = ConsiderationDef {
        source: InputSource::Agent(InputKey(0)),
        domain_min,
        domain_max,
        curve,
    };
    def.validate(lut_table.len())?;
    let t = normalize_domain_simd(s, x, domain_min, domain_max);
    eval_curve_simd(s, t, curve, lut_table)
}

/// Accumulate one evaluated consideration axis `y` into `acc` using exact Core semantics.
///
/// Flushes binary32 subnormals to `+0.0` on every `Product` / `CompensatedProduct`
/// multiplication so cross-ISA veto behavior stays bit-exact.
#[inline(always)]
pub fn accumulate_axis_simd<S: Simd>(
    s: S,
    acc: S::F32s,
    y: S::F32s,
    aggregation: Aggregation,
) -> S::F32s {
    match aggregation {
        Aggregation::Product | Aggregation::CompensatedProduct => {
            flush_subnormal_exact_simd(s, s.mul(acc, y))
        }
        Aggregation::Minimum => s.min(acc, y),
    }
}

/// Apply aggregation compensation (for `CompensatedProduct`) in exact SIMD arithmetic.
#[inline(always)]
pub fn finalize_aggregate_simd<S: Simd>(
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

/// Compute a provably conservative accumulator threshold `thresh` in `[0.0, 1.0]` such that every
/// lane with `acc <= thresh` is guaranteed to finish with `final_utility == 0` or strictly
/// `< min_viable` (retaining exact ties).
///
/// For `CompensatedProduct`, uses the linear tangent upper bound `g(a) = a + (1-a)*m*a <= a*(1+m)`
/// (`m = 1 - 1/n`), avoiding `sqrt_f32` and secondary divisions while preserving 100% conservative
/// soundness via a direct post-condition check with 4-ULP RNE rounding margin.
///
/// A lane remains potentially viable only when `acc > thresh`.
#[inline]
pub(crate) fn conservative_prune_acc_threshold(
    aggregation: Aggregation,
    consideration_count: usize,
    action: &ActionDef,
    is_incumbent: bool,
    min_viable: UtilityValue,
) -> f32 {
    let w = action.weight.get();
    if w <= 0.0 {
        return 1.0;
    }
    if min_viable == UtilityValue::ZERO {
        return 0.0;
    }
    if apply_weight_and_hysteresis(1.0, action, is_incumbent) < min_viable {
        return 1.0;
    }

    let mv = min_viable.get();
    let min_normal_bits = f32::MIN_POSITIVE.to_bits();
    if !is_incumbent && aggregation == Aggregation::CompensatedProduct && consideration_count > 1 {
        // `g_real(a) = a*(2 - 1/n) - (1 - 1/n)*a^2 <= a*((2n - 1)/n)` for all `a in [0, 1]`.
        // Single-division fast path for non-incumbent `CompensatedProduct` in normal float range.
        let n_f = consideration_count as f32;
        let two_n_minus_1 = (2 * consideration_count - 1) as f32;
        if mv < 1.0e30 && w < 1.0e30 && consideration_count <= 1024 {
            let rhs = mv * n_f;
            let denom = w * two_n_minus_1;
            let est = rhs / denom;
            if !est.is_finite() || est <= 0.0 {
                return 0.0;
            }
            let bits = est.to_bits();
            if bits <= min_normal_bits.saturating_add(8) {
                return 0.0;
            }
            let t = f32::from_bits(bits - 8);
            if next_up_4_ulps(t * denom) < next_down_f32(rhs) {
                return t;
            }
            return 0.0;
        }
    }

    let score_est = if !is_incumbent {
        mv / w
    } else {
        let add = action.hysteresis_additive.get();
        if mv <= add {
            return 0.0;
        }
        let mul = action.hysteresis_multiplier.get();
        if mul <= 0.0 {
            return 0.0;
        }
        ((mv - add) / mul) / w
    };
    if !score_est.is_finite() || score_est <= 0.0 {
        return 0.0;
    }
    let score_clamped = min_f32(1.0, score_est);

    if aggregation == Aggregation::CompensatedProduct && consideration_count > 1 {
        let n_f = consideration_count as f32;
        let two_n_minus_1 = (2 * consideration_count - 1) as f32;
        let est = (score_clamped * n_f) / two_n_minus_1;
        if !est.is_finite() || est <= 0.0 {
            return 0.0;
        }
        let bits = est.to_bits();
        if bits <= min_normal_bits.saturating_add(8) {
            return 0.0;
        }
        let factor = two_n_minus_1 / n_f;
        let mut t = f32::from_bits(bits - 8);
        let mut steps = 0u8;
        while t > 0.0 {
            let lin_upper = min_f32(1.0, next_up_4_ulps(t * factor));
            if apply_weight_and_hysteresis(lin_upper, action, is_incumbent) < min_viable {
                return t;
            }
            if steps >= 8 {
                return 0.0;
            }
            let tb = t.to_bits();
            if tb <= min_normal_bits.saturating_add(4) {
                return 0.0;
            }
            t = f32::from_bits(tb - 4);
            steps += 1;
        }
        return 0.0;
    }

    let mut t = next_down_f32(score_clamped);
    let mut steps = 0u8;
    while t > 0.0 && apply_weight_and_hysteresis(t, action, is_incumbent) >= min_viable {
        if steps >= 8 {
            return 0.0;
        }
        t = next_down_f32(t);
        steps += 1;
    }
    if t < f32::MIN_POSITIVE {
        0.0
    } else {
        max_zero_f32(t)
    }
}

#[inline(always)]
fn next_up_4_ulps(x: f32) -> f32 {
    next_up_f32(next_up_f32(next_up_f32(next_up_f32(x))))
}

#[inline(always)]
fn apply_probe_result(
    res: ProbeResult,
    on_unavailable: UnavailableProbePolicy,
    lane: usize,
    raw_inputs: &mut [f32; MAX_SIMD_LANES],
    probe_alive_mask: &mut u32,
    viable_mask: &mut u32,
) {
    match res {
        ProbeResult::Sample(score) => raw_inputs[lane] = score.get(),
        ProbeResult::Unavailable => match on_unavailable {
            UnavailableProbePolicy::RejectCandidate => {
                let clear = !(1u32 << lane);
                *probe_alive_mask &= clear;
                *viable_mask &= clear;
            }
            UnavailableProbePolicy::Fallback(score) => {
                raw_inputs[lane] = score.get();
            }
        },
    }
}

/// Apply action weight and optional incumbent hysteresis in fixed non-FMA order using typed
/// score primitives.
///
/// A zero base utility (consideration veto) remains zero even for an incumbent.
#[inline(always)]
pub fn apply_weight_and_hysteresis_raw(
    aggregated_score: NormalizedScore,
    weight: UtilityValue,
    hysteresis_multiplier: UtilityValue,
    hysteresis_additive: UtilityValue,
    is_incumbent: bool,
) -> UtilityValue {
    let base = UtilityValue::saturate_nonnegative(aggregated_score.get() * weight.get());
    apply_hysteresis(
        base,
        hysteresis_multiplier,
        hysteresis_additive,
        is_incumbent,
    )
}

#[inline(always)]
fn apply_hysteresis(
    base: UtilityValue,
    hysteresis_multiplier: UtilityValue,
    hysteresis_additive: UtilityValue,
    is_incumbent: bool,
) -> UtilityValue {
    if base == UtilityValue::ZERO || !is_incumbent {
        return base;
    }
    let mul = hysteresis_multiplier.get();
    let add = hysteresis_additive.get();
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

/// Apply action weight and optional incumbent hysteresis in fixed non-FMA order.
///
/// A zero base utility (consideration veto) remains zero even for an incumbent.
#[inline(always)]
pub(crate) fn apply_weight_and_hysteresis(
    aggregated_score: f32,
    action: &ActionDef,
    is_incumbent: bool,
) -> UtilityValue {
    apply_weight_and_hysteresis_raw(
        NormalizedScore::clamp_finite(aggregated_score),
        action.weight,
        action.hysteresis_multiplier,
        action.hysteresis_additive,
        is_incumbent,
    )
}

pub(crate) const AGENT_CACHE_LEN: usize = 16;

/// Stack-allocated per-agent lazy raw-input cache shared across actions within one `WorkItem`.
///
/// Only caches successful `InputSource::Agent(key)` reads (never speculatively pre-reads, never
/// shares with `TargetPaired`, and uses an explicit length instead of a sentinel `InputKey`).
#[derive(Clone, Copy)]
pub(crate) struct AgentInputCache {
    entries: [(InputKey, NormalizedScore); AGENT_CACHE_LEN],
    len: u8,
}

impl AgentInputCache {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            entries: [(InputKey(0), NormalizedScore::ZERO); AGENT_CACHE_LEN],
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn reset(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    pub(crate) fn get_or_read<W: WorldView + ?Sized>(
        &mut self,
        world: &W,
        agent: AgentId,
        key: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let len = usize::from(self.len);
        for &(k, v) in &self.entries[..len] {
            if k == key {
                return Ok(v);
            }
        }
        let val = world.read_input(agent, TargetKey::None, key)?;
        if len < AGENT_CACHE_LEN {
            self.entries[len] = (key, val);
            self.len = (len + 1) as u8;
        }
        Ok(val)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn score_action_targets_simd<const PRUNED: bool, S: Simd, W: WorldView + ?Sized>(
    s: S,
    brain: &CompiledBrain<'_>,
    action: &ActionDef,
    agent: AgentId,
    targets: &[TargetKey],
    incumbent: Option<ChannelIncumbent>,
    world: &W,
    top: &mut TopKBuffer<'_>,
    agent_y_cache: &mut [f32; AGENT_CACHE_LEN],
    agent_input_cache: &mut AgentInputCache,
    slots: Option<&SlotLookup<'_>>,
) -> Result<(), KrisixError> {
    let considerations = action
        .considerations
        .slice(brain.considerations())
        .ok_or(KrisixError::InvalidBrain)?;
    let lut_table = brain.lut_table();
    let c_len = considerations.len();
    let action_inc_target = incumbent
        .filter(|inc| inc.action == action.id)
        .map(|i| i.target);

    // Pre-check action-wide zero-axis ceiling before scanning chunks or reading world inputs.
    let ub_non_inc_max = action.weight;
    let ub_inc_max = if PRUNED {
        if action_inc_target.is_some() {
            let inc_ub = apply_weight_and_hysteresis(1.0, action, true);
            if inc_ub > ub_non_inc_max {
                inc_ub
            } else {
                ub_non_inc_max
            }
        } else {
            ub_non_inc_max
        }
    } else {
        UtilityValue::MAX
    };
    if PRUNED
        && let Some(cutoff) = top.threshold()
        && ub_inc_max < cutoff
    {
        return Ok(());
    }

    let multi_chunk = targets.len() > S::LANES;
    let mut agent_y_valid = 0u16;

    // Cache conservative `acc` thresholds across chunks while the cutoff is unchanged.
    let mut cached_min_viable = UtilityValue::ZERO;
    let mut thresh_ready = false;
    let mut thresh_non_inc = 0.0_f32;
    let mut thresh_inc = 0.0_f32;

    for chunk in targets.chunks(S::LANES) {
        let chunk_len = chunk.len();
        let full_mask = (1u32 << chunk_len) - 1;
        // `probe_alive_mask` tracks non-rejected candidates (only cleared by `SpatialProbe`
        // `RejectCandidate` or zero-axis non-incumbent elimination) so `TargetPaired` reads stay
        // straight-line full-SIMD without per-lane branch mispredictions.
        let mut probe_alive_mask = full_mask;
        let mut inc_mask = 0u32;
        if let Some(inc_target) = action_inc_target {
            for (lane, &target) in chunk.iter().enumerate() {
                if target == inc_target {
                    inc_mask |= 1u32 << lane;
                }
            }
        }

        if PRUNED
            && let Some(cutoff) = top.threshold()
            && ub_non_inc_max < cutoff
        {
            if inc_mask == 0 || ub_inc_max < cutoff {
                continue;
            }
            // Only the incumbent lane in this chunk can possibly reach the cutoff.
            probe_alive_mask &= inc_mask;
        }

        let mut viable_mask = probe_alive_mask;
        let (has_prune_thresh, thresh_vec) = if PRUNED && c_len > 1 {
            let min_viable = top.threshold().unwrap_or(UtilityValue::ZERO);
            if !thresh_ready || min_viable != cached_min_viable {
                cached_min_viable = min_viable;
                thresh_non_inc = conservative_prune_acc_threshold(
                    action.aggregation,
                    c_len,
                    action,
                    false,
                    min_viable,
                );
                thresh_inc = if action_inc_target.is_some() {
                    conservative_prune_acc_threshold(
                        action.aggregation,
                        c_len,
                        action,
                        true,
                        min_viable,
                    )
                } else {
                    thresh_non_inc
                };
                thresh_ready = true;
            }
            let tv = if inc_mask == 0 {
                s.splat_f32(thresh_non_inc)
            } else {
                let mut t = [thresh_non_inc; MAX_SIMD_LANES];
                let mut im = inc_mask;
                while im != 0 {
                    let lane = im.trailing_zeros() as usize;
                    im &= im - 1;
                    t[lane] = thresh_inc;
                }
                s.load_f32s(&t)
            };
            (
                thresh_non_inc > 0.0 || (inc_mask != 0 && thresh_inc > 0.0),
                tv,
            )
        } else {
            (false, s.splat_f32(0.0))
        };

        let mut acc = s.splat_f32(1.0);
        let mut pruned_all = false;
        let mut batch_all_valid = s.cmp_eq_u32(s.splat_u32(0), s.splat_u32(0));
        let mut used_batch_read = false;

        'cons: for (c_idx, cons) in considerations.iter().enumerate() {
            let mut is_agent_miss = false;
            let y = 'eval_y: {
                let x = match cons.source {
                    InputSource::Slot { key } => {
                        let lookup = slots.ok_or(KrisixError::InvalidInput)?;
                        s.splat_f32(slot_score(lookup(key)?)?.get())
                    }
                    InputSource::Agent(key) => {
                        if multi_chunk
                            && c_idx < AGENT_CACHE_LEN
                            && (agent_y_valid & (1u16 << c_idx)) != 0
                        {
                            break 'eval_y s.splat_f32(agent_y_cache[c_idx]);
                        }
                        is_agent_miss = multi_chunk && c_idx < AGENT_CACHE_LEN;
                        s.splat_f32(agent_input_cache.get_or_read(world, agent, key)?.get())
                    }
                    InputSource::TargetPaired(key) => {
                        let mut raw_inputs = [0.0_f32; MAX_SIMD_LANES];
                        if probe_alive_mask == full_mask {
                            if chunk_len == S::LANES {
                                world.read_input_batch(
                                    agent,
                                    &chunk[..S::LANES],
                                    key,
                                    &mut raw_inputs[..S::LANES],
                                )?;
                            } else {
                                world.read_input_batch(
                                    agent,
                                    chunk,
                                    key,
                                    &mut raw_inputs[..chunk_len],
                                )?;
                            }
                            let (valid_m, canon_v) =
                                validate_and_canonicalize_batch_lane(s, s.load_f32s(&raw_inputs));
                            batch_all_valid = s.mask_and(batch_all_valid, valid_m);
                            used_batch_read = true;
                            canon_v
                        } else {
                            let mut m = probe_alive_mask;
                            while m != 0 {
                                let lane = m.trailing_zeros() as usize;
                                m &= m - 1;
                                raw_inputs[lane] = world.read_input(agent, chunk[lane], key)?.get();
                            }
                            s.load_f32s(&raw_inputs)
                        }
                    }
                    InputSource::SpatialProbe {
                        kind,
                        on_unavailable,
                    } => {
                        // Batch-probe when every lane is viable; otherwise probe only surviving
                        // lanes so pruned candidates never pay for expensive spatial queries.
                        let mut raw_inputs = [0.0_f32; MAX_SIMD_LANES];
                        if viable_mask == full_mask {
                            let mut probes = [ProbeResult::Unavailable; MAX_SIMD_LANES];
                            if chunk_len == S::LANES {
                                world.spatial_probe_batch(
                                    kind,
                                    agent,
                                    &chunk[..S::LANES],
                                    &mut probes[..S::LANES],
                                )?;
                            } else {
                                world.spatial_probe_batch(
                                    kind,
                                    agent,
                                    chunk,
                                    &mut probes[..chunk_len],
                                )?;
                            }
                            for (lane, &res) in probes[..chunk_len].iter().enumerate() {
                                apply_probe_result(
                                    res,
                                    on_unavailable,
                                    lane,
                                    &mut raw_inputs,
                                    &mut probe_alive_mask,
                                    &mut viable_mask,
                                );
                            }
                        } else {
                            // Unprobed pruned lanes were never verified against a RejectCandidate
                            // probe; drop them from `probe_alive_mask` so subsequent TargetPaired
                            // reads stay identical across 4-lane and 8-lane SIMD widths.
                            if matches!(on_unavailable, UnavailableProbePolicy::RejectCandidate) {
                                probe_alive_mask &= viable_mask;
                            }
                            let mut m = viable_mask;
                            while m != 0 {
                                let lane = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let res = world.spatial_probe(SpatialProbe {
                                    kind,
                                    agent,
                                    target: chunk[lane],
                                });
                                apply_probe_result(
                                    res,
                                    on_unavailable,
                                    lane,
                                    &mut raw_inputs,
                                    &mut probe_alive_mask,
                                    &mut viable_mask,
                                );
                            }
                        }
                        if viable_mask == 0 {
                            pruned_all = true;
                            break 'cons;
                        }
                        s.load_f32s(&raw_inputs)
                    }
                };
                // Single unified `normalize_domain_simd` + `eval_curve_simd` call site keeps
                // L1 instruction footprint compact and prevents 3x code explosion per source arm.
                let t = normalize_domain_simd(s, x, cons.domain_min, cons.domain_max);
                let y = eval_curve_simd(s, t, cons.curve, lut_table)?;
                if is_agent_miss {
                    let mut tmp = [0.0_f32; MAX_SIMD_LANES];
                    s.store_f32s(y, &mut tmp);
                    agent_y_cache[c_idx] = tmp[0];
                    agent_y_valid |= 1u16 << c_idx;
                }
                y
            };

            // On axis 0, `acc` is `1.0` and `y` is already canonical subnormal-flushed `[0, 1]`.
            acc = if c_idx == 0 {
                y
            } else {
                accumulate_axis_simd(s, acc, y, action.aggregation)
            };

            // Whole-chunk early exit on intermediate axes when a positive threshold eliminates
            // every lane (final axis uses the exact SIMD winner filter right below).
            if PRUNED && has_prune_thresh && c_idx + 1 < c_len {
                viable_mask &= s.bitmask(s.cmp_gt(acc, thresh_vec));
                if viable_mask == 0 {
                    pruned_all = true;
                    break 'cons;
                }
            }
        }

        // Single deferred SIMD-to-GPR validation check per chunk (covers both full and early-exit
        // paths so invalid batch inputs are always rejected deterministically).
        if used_batch_read && (s.bitmask(batch_all_valid) & full_mask) != full_mask {
            return Err(KrisixError::InvalidInput);
        }

        if !pruned_all {
            let final_scores = finalize_aggregate_simd(s, acc, action.aggregation, c_len);
            // Aggregates are canonical [0, 1]. Multiply once for both filtering
            // and finalization. The incumbent can still win below the base cutoff.
            let weighted = s.mul(final_scores, s.splat_f32(action.weight.get()));
            let keep = if let Some(cutoff) = top.threshold() {
                s.bitmask(s.cmp_ge(weighted, s.splat_f32(cutoff.get()))) | inc_mask
            } else {
                s.bitmask(s.cmp_gt(weighted, s.splat_f32(0.0)))
            };
            viable_mask &= keep;
            if viable_mask == 0 {
                continue;
            }
            let mut scores_buf = [0.0_f32; MAX_SIMD_LANES];
            s.store_f32s(weighted, &mut scores_buf);
            let mut m = viable_mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                let is_lane_inc = (inc_mask & (1u32 << lane)) != 0;
                let utility = apply_hysteresis(
                    UtilityValue::saturate_nonnegative(scores_buf[lane]),
                    action.hysteresis_multiplier,
                    action.hysteresis_additive,
                    is_lane_inc,
                );
                if utility == UtilityValue::ZERO {
                    continue;
                }
                let candidate = ScoredCandidate {
                    action: action.id,
                    target: chunk[lane],
                    priority: action.priority,
                    is_incumbent: is_lane_inc,
                    utility,
                };
                top.insert(candidate);
            }
        }
    }

    Ok(())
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
        let mut agent_y_cache = [0.0_f32; AGENT_CACHE_LEN];
        let mut agent_input_cache = AgentInputCache::new();
        let mut entry = [self.best.unwrap_or_default()];
        let mut top = TopKBuffer::new(&mut entry);
        if let Some(best) = self.best {
            top.insert(best);
        }
        match self.scoring_mode {
            ScoringMode::Pruned => score_action_targets_simd::<true, _, _>(
                s,
                self.brain,
                self.action,
                self.agent,
                self.targets,
                self.incumbent,
                self.world,
                &mut top,
                &mut agent_y_cache,
                &mut agent_input_cache,
                None,
            ),
            ScoringMode::Exhaustive => score_action_targets_simd::<false, _, _>(
                s,
                self.brain,
                self.action,
                self.agent,
                self.targets,
                self.incumbent,
                self.world,
                &mut top,
                &mut agent_y_cache,
                &mut agent_input_cache,
                None,
            ),
        }?;
        Ok(top.ranked().first().copied())
    }
}

/// Score all eligible targets for one action on one agent using the requested `verim` SIMD mode.
///
/// Stateless scoring returns KrisixError::InvalidInput if it reaches a slot axis.
/// Use Kernel::run_batch to supply effective agent slots.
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
    if action.hysteresis_multiplier.get() < 1.0 {
        return Err(KrisixError::InvalidBrain);
    }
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
pub(crate) fn score_channel_actions_with_simd<
    const PRUNED: bool,
    S: Simd,
    W: WorldView + ?Sized,
>(
    s: S,
    brain: &CompiledBrain<'_>,
    action_ids: &[ActionId],
    channel: ChannelId,
    agent: AgentId,
    is_action_ready: impl Fn(ActionId) -> bool,
    incumbent: Option<ChannelIncumbent>,
    commit_lock: Option<CommitLock>,
    world: &W,
    target_scratch: &mut [TargetKey],
    agent_y_cache: &mut [f32; AGENT_CACHE_LEN],
    agent_input_cache: &mut AgentInputCache,
    slots: Option<&SlotLookup<'_>>,
    overlay: Option<&ActionWeightOverlay<'_>>,
    top: &mut TopKBuffer<'_>,
) -> Result<(), KrisixError> {
    if channel.0 >= brain.num_channels() {
        return Err(KrisixError::InvalidBrain);
    }
    let untargeted = [TargetKey::None];

    for &aid in action_ids {
        let action = brain
            .actions()
            .get(usize::from(aid.0))
            .ok_or(KrisixError::InvalidBrain)?;
        if action.channel != channel
            || !is_action_ready(aid)
            || incumbent.is_some_and(|inc| {
                inc.action != aid
                    && brain
                        .actions()
                        .get(usize::from(inc.action.0))
                        .is_some_and(|old| old.exit_blocks(action))
            })
        {
            continue;
        }
        if let Some(lock) = commit_lock
            && action.priority <= lock.priority
            && aid != lock.action
        {
            continue;
        }
        let scaled;
        let action = if let Some(overlay) = overlay {
            scaled = overlay.scaled(action);
            if scaled.weight == UtilityValue::ZERO {
                continue;
            }
            &scaled
        } else {
            action
        };
        // Action-wide zero-axis ceiling check BEFORE `gather_candidates` when pruning.
        if PRUNED && let Some(cutoff) = top.threshold() {
            let has_inc = incumbent.is_some_and(|inc| inc.action == aid);
            if action.weight < cutoff
                && (!has_inc || apply_weight_and_hysteresis(1.0, action, true) < cutoff)
            {
                continue;
            }
        }
        if !action.targeted {
            if let Some(lock) = commit_lock
                && action.priority <= lock.priority
                && TargetKey::None != lock.target
            {
                continue;
            }
            score_action_targets_simd::<PRUNED, _, _>(
                s,
                brain,
                action,
                agent,
                &untargeted,
                incumbent,
                world,
                top,
                agent_y_cache,
                agent_input_cache,
                slots,
            )?;
        } else {
            let required_target = commit_lock
                .filter(|lock| action.priority <= lock.priority)
                .map(|lock| lock.target)
                .or_else(|| {
                    incumbent
                        .filter(|inc| inc.action == aid && action.cooldown_ticks.0 > 0)
                        .map(|inc| inc.target)
                });
            let mut cursor = Some(0);
            while let Some(start) = cursor {
                let page = candidate_page(world, agent, aid, start, target_scratch)?;
                cursor = page.next;
                let mut filled = 0;
                for i in 0..page.written {
                    let target = target_scratch[i];
                    if target != TargetKey::None
                        && required_target.is_none_or(|r| r == target)
                        && action.quota_bindings.iter().all(|p| {
                            brain.quota_pools()[usize::from(p.0)]
                                .keying
                                .accepts_target(target)
                        })
                    {
                        target_scratch[filled] = target;
                        filled += 1;
                    }
                }
                if filled == 0 {
                    continue;
                }
                let targets = target_scratch
                    .get(..filled)
                    .ok_or(KrisixError::InvalidBrain)?;
                score_action_targets_simd::<PRUNED, _, _>(
                    s,
                    brain,
                    action,
                    agent,
                    targets,
                    incumbent,
                    world,
                    top,
                    agent_y_cache,
                    agent_input_cache,
                    slots,
                )?;
            }
        }
    }

    Ok(())
}

/// Evaluate all eligible actions for an agent on a single channel and return the best pair.
///
/// Stateless scoring returns KrisixError::InvalidInput if it reaches a slot axis.
/// Use Kernel::run_batch to supply effective agent slots.
///
/// `target_scratch` is a caller-provided buffer used to extract `TargetKey`s from
/// `WorldView::gather_candidates_into` without allocating; if a batch exceeds `target_scratch.len()`,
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
    let mut out = [ScoredCandidate::default()];
    let n = score_ranked(
        brain,
        action_ids,
        channel,
        agent,
        is_action_ready,
        incumbent,
        commit_lock,
        world,
        simd_mode,
        scoring_mode,
        target_scratch,
        None,
        None,
        &mut out,
    )?;
    Ok(out[..n].first().copied())
}

/// Rank one channel without a kernel. The output length specifies K (1 through 16).
/// Supply a pure slot lookup for scopes with slot inputs. All slot axes are checked
/// before pruning, including disabled actions. No incumbent or cooldown is assumed.
#[allow(clippy::too_many_arguments)]
pub fn score_scope_top_k_into<W: WorldView + ?Sized>(
    brain: &CompiledBrain<'_>,
    scope: ScopeId,
    channel: ChannelId,
    agent: AgentId,
    world: &W,
    simd_mode: SimdMode,
    scoring_mode: ScoringMode,
    target_scratch: &mut [TargetKey],
    slots: Option<&dyn Fn(SlotKey) -> Result<SlotValue, KrisixError>>,
    overlay: Option<&ActionWeightOverlay<'_>>,
    out: &mut [ScoredCandidate],
) -> Result<usize, KrisixError> {
    let ids = brain
        .scopes()
        .get(usize::from(scope.0))
        .ok_or(KrisixError::InvalidInput)?
        .actions
        .slice(brain.scope_actions())
        .ok_or(KrisixError::InvalidBrain)?;
    for id in ids {
        let action = &brain.actions()[usize::from(id.0)];
        for axis in action
            .considerations
            .slice(brain.considerations())
            .ok_or(KrisixError::InvalidBrain)?
        {
            if let InputSource::Slot { key } = axis.source {
                let value = slots.ok_or(KrisixError::InvalidInput)?(key)?;
                let def = match key {
                    SlotKey::Transient(i) => brain.transient_slots().get(usize::from(i)),
                    SlotKey::Group(i) => brain.group_slots().get(usize::from(i)),
                    SlotKey::Persistent(i) => brain.persistent_slots().get(usize::from(i)),
                };
                if !def.is_some_and(|d| d.initial.same_kind(value)) {
                    return Err(KrisixError::InvalidInput);
                }
                slot_score(value)?;
            }
        }
    }
    score_ranked(
        brain,
        ids,
        channel,
        agent,
        |_| true,
        None,
        None,
        world,
        simd_mode,
        scoring_mode,
        target_scratch,
        slots,
        overlay,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn score_ranked<W: WorldView + ?Sized>(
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
    slots: Option<&SlotLookup<'_>>,
    overlay: Option<&ActionWeightOverlay<'_>>,
    out: &mut [ScoredCandidate],
) -> Result<usize, KrisixError> {
    if !(1..=MAX_TOP_K).contains(&out.len()) {
        return Err(KrisixError::InvalidInput);
    }
    if let Some(o) = overlay {
        o.validate(brain)?;
    }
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
        slots: Option<&'a SlotLookup<'a>>,
        overlay: Option<&'a ActionWeightOverlay<'a>>,
        out: &'a mut [ScoredCandidate],
    }
    impl<F: Fn(ActionId) -> bool, W: WorldView + ?Sized> SimdDispatch for ChannelScorer<'_, '_, F, W> {
        type Output = Result<usize, KrisixError>;
        #[inline(always)]
        fn call<S: Simd>(self, s: S) -> Self::Output {
            let mut agent_y_cache = [0.0_f32; AGENT_CACHE_LEN];
            let mut agent_input_cache = AgentInputCache::new();
            let mut top = TopKBuffer::new(self.out);
            match self.scoring_mode {
                ScoringMode::Pruned => score_channel_actions_with_simd::<true, _, _>(
                    s,
                    self.brain,
                    self.action_ids,
                    self.channel,
                    self.agent,
                    self.is_action_ready,
                    self.incumbent,
                    self.commit_lock,
                    self.world,
                    self.target_scratch,
                    &mut agent_y_cache,
                    &mut agent_input_cache,
                    self.slots,
                    self.overlay,
                    &mut top,
                ),
                ScoringMode::Exhaustive => score_channel_actions_with_simd::<false, _, _>(
                    s,
                    self.brain,
                    self.action_ids,
                    self.channel,
                    self.agent,
                    self.is_action_ready,
                    self.incumbent,
                    self.commit_lock,
                    self.world,
                    self.target_scratch,
                    &mut agent_y_cache,
                    &mut agent_input_cache,
                    self.slots,
                    self.overlay,
                    &mut top,
                ),
            }?;
            Ok(top.ranked().len())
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
            slots,
            overlay,
            out,
        },
    )
}
