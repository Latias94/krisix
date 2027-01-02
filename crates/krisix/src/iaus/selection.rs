//! Bounded ranking and deterministic selection for one channel.
use super::*;
use crate::{snapshot::CanonicalHasher, tick::Tick};

/// Maximum number of distinct action/target pairs retained per channel.
pub const MAX_TOP_K: usize = 16;

/// Immutable, action-indexed scales bound to one compiled brain.
#[derive(Debug, Clone, Copy)]
pub struct ActionWeightOverlay<'a> {
    brain_hash: [u8; 32],
    scales: &'a [UtilityValue],
    hash: [u8; 32],
}

impl<'a> ActionWeightOverlay<'a> {
    /// Bind exactly one scale per action. The content digest is computed once at binding.
    pub fn new(brain: &CompiledBrain<'_>, scales: &'a [UtilityValue]) -> Result<Self, KrisixError> {
        if brain.actions().len() != scales.len() {
            return Err(KrisixError::InvalidInput);
        }
        let brain_hash = brain.hash();
        let mut h = CanonicalHasher::new(b"krisix.action-weight-overlay.v1");
        h.update(&brain_hash);
        for scale in scales {
            h.update(&scale.to_bits().to_le_bytes());
        }
        Ok(Self {
            brain_hash,
            scales,
            hash: h.finalize(),
        })
    }
    /// Compiled brain this overlay was built for.
    pub const fn brain_hash(&self) -> [u8; 32] {
        self.brain_hash
    }
    /// Scale for a bound action. Unknown IDs are disabled.
    pub fn scale(&self, action: ActionId) -> UtilityValue {
        self.scales
            .get(usize::from(action.0))
            .copied()
            .unwrap_or(UtilityValue::ZERO)
    }
    pub(crate) fn validate(&self, brain: &CompiledBrain<'_>) -> Result<[u8; 32], KrisixError> {
        if self.brain_hash != brain.hash() {
            return Err(KrisixError::InvalidBrain);
        }
        Ok(self.hash)
    }
    pub(crate) fn scaled(&self, action: &ActionDef) -> ActionDef {
        ActionDef {
            weight: UtilityValue::saturate_nonnegative(
                action.weight.get() * self.scale(action.id).get(),
            ),
            ..*action
        }
    }
}

/// How Stage 2 turns ranked pairs into proposals.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SelectionPolicy {
    /// Propose the best pair.
    #[default]
    ArgMax,
    /// Sample one of the best pairs using quantized probability intervals.
    TopKSoftmax {
        /// Number of finalists, from 1 through 16.
        k: u8,
        /// Temperature in utility units. Zero chooses the best pair.
        temperature: UtilityValue,
        /// Minimum fraction of the highest utility to remain eligible.
        min_score_ratio: NormalizedScore,
        /// Host-provided deterministic seed.
        seed: u64,
        /// Sample again even when a live incumbent is competing.
        resample_incumbent: bool,
    },
    /// Offer ranked alternatives for same-tick arbitration.
    TopKFallback {
        /// Maximum proposals per channel, from 1 through 16.
        k: u8,
    },
}
impl SelectionPolicy {
    /// Reject capacities outside the bounded reducer's range.
    pub fn validate(self) -> Result<(), KrisixError> {
        if !(1..=MAX_TOP_K).contains(&self.k()) {
            return Err(KrisixError::InvalidInput);
        }
        Ok(())
    }
    pub(crate) fn k(self) -> usize {
        match self {
            Self::ArgMax => 1,
            Self::TopKSoftmax { k, .. } | Self::TopKFallback { k } => usize::from(k),
        }
    }
    pub(crate) fn competition(self, incumbent: bool) -> Self {
        match self {
            Self::TopKSoftmax {
                resample_incumbent: false,
                ..
            } if incumbent => Self::ArgMax,
            _ => self,
        }
    }
    pub(crate) fn sample(
        self,
        top: &[ScoredCandidate],
        tick: Tick,
        agent: AgentId,
        channel: ChannelId,
        scope: ScopeId,
    ) -> Option<SoftmaxSelection> {
        let Self::TopKSoftmax {
            temperature,
            min_score_ratio,
            seed,
            ..
        } = self
        else {
            return None;
        };
        let draw = if temperature == UtilityValue::ZERO || top.len() <= 1 {
            0
        } else {
            softmax_draw_u32(seed, tick, agent, channel, scope)
        };
        select_softmax_q24(top, temperature, min_score_ratio, draw)
    }
}

/// A sample and its exact partition of the 32-bit draw domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoftmaxSelection {
    /// Zero-based index in the supplied ranking.
    pub index: usize,
    /// Number of finalists passing the ratio cutoff (including zero-width intervals).
    pub eligible: usize,
    /// Number of draws selecting each rank. Unused entries are zero.
    pub widths: [u64; MAX_TOP_K],
}
impl SoftmaxSelection {
    /// Convert the exact interval width to a canonical binary32 probability.
    pub fn probability(&self, rank: usize) -> NormalizedScore {
        let width = self.widths.get(rank).copied().unwrap_or(0);
        NormalizedScore::clamp_finite((width as f64 / 4_294_967_296.0) as f32)
    }
}

/// Sample a descending ranking of up to 16 positive utilities. Empty or oversized
/// rankings yield no sample. Thresholds are exclusive at the upper endpoint.
pub fn select_softmax_q24(
    top_k: &[ScoredCandidate],
    temperature: UtilityValue,
    min_score_ratio: NormalizedScore,
    draw_u32: u32,
) -> Option<SoftmaxSelection> {
    const DOMAIN: u64 = 1 << 32;
    let max = top_k.first()?.utility.get();
    if top_k.len() > MAX_TOP_K {
        return None;
    }
    let cutoff = canonicalize_nonnegative_f32(max * min_score_ratio.get());
    let eligible = top_k.partition_point(|c| c.utility.get() >= cutoff);
    let mut result = SoftmaxSelection {
        index: 0,
        eligible,
        widths: [0; MAX_TOP_K],
    };
    if temperature == UtilityValue::ZERO || eligible == 1 {
        result.widths[0] = DOMAIN;
        return Some(result);
    }
    let mut total = 0;
    for (slot, c) in result.widths.iter_mut().zip(&top_k[..eligible]) {
        let delta = (c.utility.get() - max) / temperature.get();
        let raw = verim::math::exp(delta);
        let weight = if raw.to_bits() & 0x7f80_0000 == 0 || raw <= 0.0 {
            0.0
        } else {
            min_f32(raw, 1.0)
        };
        total += floor_f32(weight * 16_777_216.0) as u64;
        *slot = total;
    }
    let mut previous = 0;
    for (i, prefix) in result.widths[..eligible].iter_mut().enumerate() {
        let end = if i + 1 == eligible {
            DOMAIN
        } else {
            ((u128::from(*prefix) << 32) / u128::from(total)) as u64
        };
        if (previous..end).contains(&u64::from(draw_u32)) {
            result.index = i;
        }
        *prefix = end - previous;
        previous = end;
    }
    Some(result)
}

/// Counter-based draw independent of evaluation order and worker assignment.
pub fn softmax_draw_u32(
    seed: u64,
    tick: Tick,
    agent: AgentId,
    channel: ChannelId,
    scope: ScopeId,
) -> u32 {
    let mut h = CanonicalHasher::new(b"krisix.softmax.v1");
    h.update(&seed.to_le_bytes());
    h.update(&tick.0.to_le_bytes());
    h.update(&agent.0.to_le_bytes());
    h.update(&channel.0.to_le_bytes());
    h.update(&scope.0.to_le_bytes());
    let [a, b, c, d, ..] = h.finalize();
    u32::from_le_bytes([a, b, c, d])
}

/// Borrow exactly K slots so single-winner callers need only one stack entry.
pub(crate) struct TopKBuffer<'a> {
    entries: &'a mut [ScoredCandidate],
    len: usize,
}
impl<'a> TopKBuffer<'a> {
    pub(crate) fn new(entries: &'a mut [ScoredCandidate]) -> Self {
        debug_assert!((1..=MAX_TOP_K).contains(&entries.len()));
        Self { entries, len: 0 }
    }
    pub(crate) fn ranked(&self) -> &[ScoredCandidate] {
        &self.entries[..self.len]
    }
    #[inline(always)]
    pub(crate) fn threshold(&self) -> Option<UtilityValue> {
        (self.len == self.entries.len()).then(|| self.entries[self.len - 1].utility)
    }
    #[inline(always)]
    pub(crate) fn insert(&mut self, c: ScoredCandidate) {
        if self.entries.len() == 1 {
            if self.len == 0 || c.cmp_rank(&self.entries[0]).is_gt() {
                self.entries[0] = c;
                self.len = 1;
            }
            return;
        }
        self.insert_ranked(c);
    }
    fn insert_ranked(&mut self, c: ScoredCandidate) {
        // An evicted duplicate cannot re-enter unless it improves, since the cutoff
        // never falls. A better duplicate only moves toward the front.
        let mut end = self.len;
        for (i, prev) in self.ranked().iter().enumerate() {
            if (prev.action, prev.target) == (c.action, c.target) {
                if !c.cmp_rank(prev).is_gt() {
                    return;
                }
                end = i;
                break;
            }
        }
        let index = self.entries[..end].partition_point(|other| other.cmp_rank(&c).is_gt());
        if index == self.entries.len() {
            return;
        }
        let last = end.min(self.entries.len() - 1);
        self.entries.copy_within(index..last, index + 1);
        self.entries[index] = c;
        self.len = self.len.max(last + 1);
    }
}
