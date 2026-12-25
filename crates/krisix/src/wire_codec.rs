//! Frozen v1 binary codecs for Core `KRISIXBN v1` brains and `KRISIXCP v1` portable checkpoints.
//!
//! All encoding and snapshot decoding paths are `#![no_std]` and zero-allocation, strictly
//! little-endian, bounds-checked, and reject unknown tags, non-canonical floats, or trailing bytes.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::{
    brain::{
        ActionDef, ConsiderationDef, OwnedBrainSpec, QuotaPoolDef, ScopeDef, SlotDef, SlotWrite,
        TransitionDef,
    },
    identity::{InputKey, ProbeKind},
    wire::KRISIXBN_MAGIC,
};
use crate::{
    brain::{
        ActionDeliveryPolicy, Aggregation, CompareOp, CompiledBrain, CompletionMatch, IndexRange,
        InputSource, ResponseCurve, SlotValue, SlotWriteOp, TransitionTrigger,
        UnavailableProbePolicy,
    },
    error::KrisixError,
    identity::{
        ActionId, ActivationId, AgentId, CellKey, ChannelId, ExecutionId, PhaseSlot, PoolId,
        ScopeId, SlotId, TargetKey,
    },
    intent::{
        ActionFeedback, EffectDelivery, EffectId, ExitReason, FeedbackKey, IntentEvent, IntentSlot,
        ResourceMask, TaskStatus, UnhandledCompletionPolicy,
    },
    quota::{ActionProposal, LeaseKey, LeaseRecord},
    scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem},
    score::{NormalizedScore, UtilityValue},
    snapshot::KrisixSnapshot,
    state::{ActiveExecution, AgentHeader, NO_LEASE_SLOT, TransientSlotEntry},
    tick::{Tick, TickDelta},
    wire::{
        EnvelopeView, KRISIXCP_MAGIC, SectionFlags, SectionKind, SectionWriter, WireError,
        WireLimits,
    },
};

/// Frozen Core schema version for both `KRISIXBN v1` and `KRISIXCP v1`.
pub const CORE_SCHEMA_VERSION: u16 = 1;

/// Dual-mode little-endian writer: computes exact byte length when `dst` is `None`, or writes bytes.
struct ByteWriter<'a> {
    dst: Option<&'a mut [u8]>,
    pos: usize,
}

impl<'a> ByteWriter<'a> {
    fn sizing() -> Self {
        Self { dst: None, pos: 0 }
    }

    fn writing(dst: &'a mut [u8]) -> Self {
        Self {
            dst: Some(dst),
            pos: 0,
        }
    }

    #[inline]
    fn write_bytes(&mut self, src: &[u8]) -> Result<(), WireError> {
        let end = self.pos.checked_add(src.len()).ok_or(WireError::Overflow)?;
        if let Some(dst) = self.dst.as_deref_mut() {
            let slice = dst.get_mut(self.pos..end).ok_or(WireError::OutOfBounds)?;
            slice.copy_from_slice(src);
        }
        self.pos = end;
        Ok(())
    }

    #[inline]
    fn u8(&mut self, v: u8) -> Result<(), WireError> {
        self.write_bytes(&[v])
    }

    #[inline]
    fn bool(&mut self, v: bool) -> Result<(), WireError> {
        self.u8(u8::from(v))
    }

    #[inline]
    fn u16(&mut self, v: u16) -> Result<(), WireError> {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn u32(&mut self, v: u32) -> Result<(), WireError> {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn i32(&mut self, v: i32) -> Result<(), WireError> {
        self.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn u64(&mut self, v: u64) -> Result<(), WireError> {
        self.write_bytes(&v.to_le_bytes())
    }

    fn target(&mut self, tk: TargetKey) -> Result<(), WireError> {
        match tk {
            TargetKey::None => self.u8(0),
            TargetKey::Entity(id) => {
                self.u8(1)?;
                self.u64(id)
            }
            TargetKey::Cell(c) => {
                self.u8(2)?;
                self.i32(c.chunk_x)?;
                self.i32(c.chunk_y)?;
                self.u16(c.floor)?;
                self.u16(c.local_x)?;
                self.u16(c.local_y)
            }
            TargetKey::Slot(s) => {
                self.u8(3)?;
                self.u32(s.0)
            }
        }
    }

    fn slot_value(&mut self, v: SlotValue) -> Result<(), WireError> {
        match v {
            SlotValue::Bool(b) => {
                self.u8(0)?;
                self.bool(b)
            }
            SlotValue::Int(i) => {
                self.u8(1)?;
                self.i32(i)
            }
            SlotValue::Score(s) => {
                self.u8(2)?;
                self.u32(s.to_bits())
            }
            SlotValue::Target(t) => {
                self.u8(3)?;
                self.target(t)
            }
        }
    }

    fn index_range(&mut self, r: IndexRange) -> Result<(), WireError> {
        self.u32(r.start)?;
        self.u32(r.len)
    }

    fn feedback_key(&mut self, fk: FeedbackKey) -> Result<(), WireError> {
        self.u64(fk.agent.0)?;
        self.u64(fk.activation.0)?;
        self.u8(fk.channel.0)?;
        self.u64(fk.execution.0)
    }

    fn intent_slot(&mut self, s: IntentSlot) -> Result<(), WireError> {
        self.feedback_key(s.key)?;
        self.u16(s.action.0)?;
        self.target(s.target)?;
        self.u32(s.resources.0)
    }

    fn proposal(&mut self, p: ActionProposal) -> Result<(), WireError> {
        self.u64(p.agent.0)?;
        self.u8(p.channel.0)?;
        self.u16(p.action.0)?;
        self.target(p.target)?;
        self.u16(p.priority)?;
        self.u32(p.resources.0)?;
        self.u32(p.utility.to_bits())?;
        self.bool(p.is_incumbent)?;
        match p.quota_pool {
            None => self.u8(0)?,
            Some(pid) => {
                self.u8(1)?;
                self.u16(pid.0)?;
            }
        }
        self.u32(p.quota_lease_ticks.0)
    }
}

/// Bounds-checked, unaligned-safe little-endian reader.
struct ByteReader<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    #[inline]
    fn take<const N: usize>(&mut self) -> Result<[u8; N], KrisixError> {
        let end = self
            .pos
            .checked_add(N)
            .ok_or(KrisixError::Wire(WireError::Overflow))?;
        let slice = self
            .src
            .get(self.pos..end)
            .ok_or(KrisixError::Wire(WireError::OutOfBounds))?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        self.pos = end;
        Ok(out)
    }

    #[inline]
    fn ensure_eof(&self) -> Result<(), KrisixError> {
        if self.pos == self.src.len() {
            Ok(())
        } else {
            Err(KrisixError::Wire(WireError::OutOfBounds))
        }
    }

    #[inline]
    fn u8(&mut self) -> Result<u8, KrisixError> {
        Ok(self.take::<1>()?[0])
    }

    #[inline]
    fn bool(&mut self) -> Result<bool, KrisixError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(KrisixError::Wire(WireError::InvalidFlags)),
        }
    }

    #[inline]
    fn u16(&mut self) -> Result<u16, KrisixError> {
        Ok(u16::from_le_bytes(self.take::<2>()?))
    }

    #[inline]
    fn u32(&mut self) -> Result<u32, KrisixError> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }

    #[inline]
    fn i32(&mut self) -> Result<i32, KrisixError> {
        Ok(i32::from_le_bytes(self.take::<4>()?))
    }

    #[inline]
    fn u64(&mut self) -> Result<u64, KrisixError> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }

    #[inline]
    fn normalized_score(&mut self) -> Result<NormalizedScore, KrisixError> {
        let bits = self.u32()?;
        let score = NormalizedScore::try_new(f32::from_bits(bits))?;
        // Reject non-canonical wire bit patterns (e.g. `-0.0` or subnormals).
        if score.to_bits() != bits {
            return Err(KrisixError::InvalidInput);
        }
        Ok(score)
    }

    #[inline]
    fn utility_value(&mut self) -> Result<UtilityValue, KrisixError> {
        let bits = self.u32()?;
        let val = UtilityValue::try_new(f32::from_bits(bits))?;
        if val.to_bits() != bits {
            return Err(KrisixError::InvalidInput);
        }
        Ok(val)
    }

    fn target(&mut self) -> Result<TargetKey, KrisixError> {
        match self.u8()? {
            0 => Ok(TargetKey::None),
            1 => Ok(TargetKey::Entity(self.u64()?)),
            2 => Ok(TargetKey::Cell(CellKey {
                chunk_x: self.i32()?,
                chunk_y: self.i32()?,
                floor: self.u16()?,
                local_x: self.u16()?,
                local_y: self.u16()?,
            })),
            3 => Ok(TargetKey::Slot(SlotId(self.u32()?))),
            _ => Err(KrisixError::Wire(WireError::InvalidFlags)),
        }
    }

    fn slot_value(&mut self) -> Result<SlotValue, KrisixError> {
        match self.u8()? {
            0 => Ok(SlotValue::Bool(self.bool()?)),
            1 => Ok(SlotValue::Int(self.i32()?)),
            2 => Ok(SlotValue::Score(self.normalized_score()?)),
            3 => Ok(SlotValue::Target(self.target()?)),
            _ => Err(KrisixError::Wire(WireError::InvalidFlags)),
        }
    }

    #[cfg(feature = "alloc")]
    fn index_range(&mut self) -> Result<IndexRange, KrisixError> {
        Ok(IndexRange::new(self.u32()?, self.u32()?))
    }

    fn feedback_key(&mut self) -> Result<FeedbackKey, KrisixError> {
        Ok(FeedbackKey {
            agent: AgentId(self.u64()?),
            activation: ActivationId(self.u64()?),
            channel: ChannelId(self.u8()?),
            execution: ExecutionId(self.u64()?),
        })
    }

    fn intent_slot(&mut self) -> Result<IntentSlot, KrisixError> {
        Ok(IntentSlot {
            key: self.feedback_key()?,
            action: ActionId(self.u16()?),
            target: self.target()?,
            resources: ResourceMask(self.u32()?),
        })
    }

    fn proposal(&mut self) -> Result<ActionProposal, KrisixError> {
        let agent = AgentId(self.u64()?);
        let channel = ChannelId(self.u8()?);
        let action = ActionId(self.u16()?);
        let target = self.target()?;
        let priority = self.u16()?;
        let resources = ResourceMask(self.u32()?);
        let utility = self.utility_value()?;
        let is_incumbent = self.bool()?;
        let quota_pool = match self.u8()? {
            0 => None,
            1 => Some(PoolId(self.u16()?)),
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        let quota_lease_ticks = TickDelta(self.u32()?);
        Ok(ActionProposal {
            agent,
            channel,
            action,
            target,
            priority,
            resources,
            utility,
            is_incumbent,
            quota_pool,
            quota_lease_ticks,
        })
    }
}

// =========================================================================
// KRISIXBN v1 — Core CompiledBrain payload codec
// =========================================================================

fn write_brain(brain: &CompiledBrain<'_>, w: &mut ByteWriter<'_>) -> Result<(), WireError> {
    w.write_bytes(&brain.hash())?;
    w.u8(brain.num_channels())?;
    w.u16(brain.root_scope().0)?;
    w.u32(brain.default_cadence_period())?;

    // Scopes
    let scopes = brain.scopes();
    w.u32(u32::try_from(scopes.len()).map_err(|_| WireError::Overflow)?)?;
    for s in scopes {
        w.u16(s.id.0)?;
        match s.parent {
            None => w.u8(0)?,
            Some(p) => {
                w.u8(1)?;
                w.u16(p.0)?;
            }
        }
        w.u16(s.depth)?;
        w.index_range(s.actions)?;
        w.index_range(s.transitions)?;
        w.u8(match s.unhandled_completion {
            UnhandledCompletionPolicy::Stay => 0,
            UnhandledCompletionPolicy::FailScope => 1,
            UnhandledCompletionPolicy::Fault => 2,
        })?;
        match s.failure_target {
            None => w.u8(0)?,
            Some(ft) => {
                w.u8(1)?;
                w.u16(ft.0)?;
            }
        }
    }

    // Scope actions
    let scope_actions = brain.scope_actions();
    w.u32(u32::try_from(scope_actions.len()).map_err(|_| WireError::Overflow)?)?;
    for a in scope_actions {
        w.u16(a.0)?;
    }

    // Actions
    let actions = brain.actions();
    w.u32(u32::try_from(actions.len()).map_err(|_| WireError::Overflow)?)?;
    for a in actions {
        w.u16(a.id.0)?;
        w.u8(a.channel.0)?;
        w.u16(a.priority)?;
        w.u32(a.resources.0)?;
        w.bool(a.targeted)?;
        w.u8(match a.aggregation {
            Aggregation::Product => 0,
            Aggregation::CompensatedProduct => 1,
            Aggregation::Minimum => 2,
        })?;
        w.u32(a.weight.to_bits())?;
        w.u32(a.hysteresis_multiplier.to_bits())?;
        w.u32(a.hysteresis_additive.to_bits())?;
        w.index_range(a.considerations)?;
        w.u32(a.min_commit_ticks.0)?;
        w.u32(a.cooldown_ticks.0)?;
        match a.max_duration_ticks {
            None => w.u8(0)?,
            Some(d) => {
                w.u8(1)?;
                w.u32(d.0)?;
            }
        }
        match a.quota_pool {
            None => w.u8(0)?,
            Some(p) => {
                w.u8(1)?;
                w.u16(p.0)?;
            }
        }
        w.u32(a.quota_lease_ticks.0)?;
        w.u8(match a.delivery {
            ActionDeliveryPolicy::Continuous => 0,
            ActionDeliveryPolicy::DeduplicatedEdge => 1,
            ActionDeliveryPolicy::DeferredUntilSettlement => 2,
        })?;
    }

    // Considerations
    let considerations = brain.considerations();
    w.u32(u32::try_from(considerations.len()).map_err(|_| WireError::Overflow)?)?;
    for c in considerations {
        match c.source {
            InputSource::Agent(k) => {
                w.u8(0)?;
                w.u16(k.0)?;
            }
            InputSource::TargetPaired(k) => {
                w.u8(1)?;
                w.u16(k.0)?;
            }
            InputSource::SpatialProbe {
                kind,
                on_unavailable,
            } => {
                w.u8(2)?;
                w.u16(kind.0)?;
                match on_unavailable {
                    UnavailableProbePolicy::RejectCandidate => w.u8(0)?,
                    UnavailableProbePolicy::Fallback(s) => {
                        w.u8(1)?;
                        w.u32(s.to_bits())?;
                    }
                }
            }
        }
        w.u32(c.domain_min.to_bits())?;
        w.u32(c.domain_max.to_bits())?;
        match c.curve {
            ResponseCurve::Linear { y0, y1 } => {
                w.u8(0)?;
                w.u32(y0.to_bits())?;
                w.u32(y1.to_bits())?;
            }
            ResponseCurve::Step {
                threshold,
                below,
                above,
            } => {
                w.u8(1)?;
                w.u32(threshold.to_bits())?;
                w.u32(below.to_bits())?;
                w.u32(above.to_bits())?;
            }
            ResponseCurve::Smoothstep { y0, y1 } => {
                w.u8(2)?;
                w.u32(y0.to_bits())?;
                w.u32(y1.to_bits())?;
            }
            ResponseCurve::Polynomial { exponent, y0, y1 } => {
                w.u8(3)?;
                w.u8(exponent)?;
                w.u32(y0.to_bits())?;
                w.u32(y1.to_bits())?;
            }
            ResponseCurve::RationalSigmoid { k, y0, y1 } => {
                w.u8(4)?;
                let ku = UtilityValue::try_new(k).map_err(|_| WireError::InvalidFlags)?;
                w.u32(ku.to_bits())?;
                w.u32(y0.to_bits())?;
                w.u32(y1.to_bits())?;
            }
            ResponseCurve::BakedLut { offset, len } => {
                w.u8(5)?;
                w.u32(offset)?;
                w.u16(len)?;
            }
        }
    }

    // LUT table
    let lut = brain.lut_table();
    w.u32(u32::try_from(lut.len()).map_err(|_| WireError::Overflow)?)?;
    for s in lut {
        w.u32(s.to_bits())?;
    }

    // Transitions
    let transitions = brain.transitions();
    w.u32(u32::try_from(transitions.len()).map_err(|_| WireError::Overflow)?)?;
    for tr in transitions {
        w.u16(tr.from.0)?;
        w.u16(tr.to.0)?;
        w.u8(tr.tier)?;
        w.u16(tr.priority)?;
        w.u16(tr.declaration_order)?;
        match tr.trigger {
            TransitionTrigger::OnCompletion {
                channel,
                action,
                status,
            } => {
                w.u8(0)?;
                w.u8(channel.0)?;
                match action {
                    None => w.u8(0)?,
                    Some(a) => {
                        w.u8(1)?;
                        w.u16(a.0)?;
                    }
                }
                w.u8(match status {
                    CompletionMatch::Success => 0,
                    CompletionMatch::Failure => 1,
                    CompletionMatch::AnyTerminal => 2,
                })?;
            }
            TransitionTrigger::OnEvent(code) => {
                w.u8(1)?;
                w.u32(code)?;
            }
            TransitionTrigger::OnInputThreshold {
                input,
                op,
                threshold,
            } => {
                w.u8(2)?;
                w.u16(input.0)?;
                w.u8(match op {
                    CompareOp::Lt => 0,
                    CompareOp::Le => 1,
                    CompareOp::Gt => 2,
                    CompareOp::Ge => 3,
                })?;
                w.u32(threshold.to_bits())?;
            }
            TransitionTrigger::OnSlotEquals {
                persistent,
                slot_index,
                expected,
            } => {
                w.u8(3)?;
                w.bool(persistent)?;
                w.u16(slot_index)?;
                w.slot_value(expected)?;
            }
            TransitionTrigger::Always => w.u8(4)?,
        }
        w.index_range(tr.slot_writes)?;
    }

    // Slot writes
    let sws = brain.slot_writes();
    w.u32(u32::try_from(sws.len()).map_err(|_| WireError::Overflow)?)?;
    for sw in sws {
        w.bool(sw.persistent)?;
        w.u16(sw.slot_index)?;
        match sw.op {
            SlotWriteOp::Set(v) => {
                w.u8(0)?;
                w.slot_value(v)?;
            }
            SlotWriteOp::AddInt(d) => {
                w.u8(1)?;
                w.i32(d)?;
            }
        }
    }

    // Transient & persistent slots
    let tr_slots = brain.transient_slots();
    w.u32(u32::try_from(tr_slots.len()).map_err(|_| WireError::Overflow)?)?;
    for s in tr_slots {
        w.slot_value(s.initial)?;
    }
    let pe_slots = brain.persistent_slots();
    w.u32(u32::try_from(pe_slots.len()).map_err(|_| WireError::Overflow)?)?;
    for s in pe_slots {
        w.slot_value(s.initial)?;
    }

    // Quota pools
    let pools = brain.quota_pools();
    w.u32(u32::try_from(pools.len()).map_err(|_| WireError::Overflow)?)?;
    for p in pools {
        w.u16(p.id.0)?;
        w.u32(p.capacity)?;
        w.bool(p.keyed_by_target_slot)?;
    }
    Ok(())
}

/// Exact encoded byte length of a `SectionKind::CORE` payload for `brain`.
pub fn brain_payload_len(brain: &CompiledBrain<'_>) -> Result<usize, WireError> {
    let mut w = ByteWriter::sizing();
    write_brain(brain, &mut w)?;
    Ok(w.pos)
}

/// Encode `brain` into a `SectionKind::CORE` payload slice (zero heap allocation).
pub fn encode_brain_payload(brain: &CompiledBrain<'_>, dst: &mut [u8]) -> Result<usize, WireError> {
    let mut w = ByteWriter::writing(dst);
    write_brain(brain, &mut w)?;
    Ok(w.pos)
}

/// Decode and bind a `SectionKind::CORE` brain payload, verifying all invariants and `brain_hash`.
#[cfg(feature = "alloc")]
pub fn decode_brain_payload_owned(payload: &[u8]) -> Result<CompiledBrain<'static>, KrisixError> {
    let mut r = ByteReader::new(payload);
    let expected_hash = r.take::<32>()?;
    let num_channels = r.u8()?;
    let root_scope = ScopeId(r.u16()?);
    let default_cadence_period = r.u32()?;

    let read_len = |r: &mut ByteReader<'_>, min_elem_bytes: usize| -> Result<usize, KrisixError> {
        let count =
            usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
        let remaining = r.src.len().saturating_sub(r.pos);
        if count.saturating_mul(min_elem_bytes) > remaining {
            return Err(KrisixError::Wire(WireError::OutOfBounds));
        }
        Ok(count)
    };

    const PREALLOC_CAP: usize = 4096;
    let max_u16 = usize::from(u16::MAX);

    let scope_count = read_len(&mut r, 23)?;
    if scope_count == 0 || scope_count > max_u16 {
        return Err(KrisixError::InvalidBrain);
    }
    let mut scopes = Vec::with_capacity(scope_count.min(PREALLOC_CAP));
    for _ in 0..scope_count {
        let id = ScopeId(r.u16()?);
        let parent = match r.u8()? {
            0 => None,
            1 => Some(ScopeId(r.u16()?)),
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        let depth = r.u16()?;
        let actions = r.index_range()?;
        let transitions = r.index_range()?;
        let unhandled_completion = match r.u8()? {
            0 => UnhandledCompletionPolicy::Stay,
            1 => UnhandledCompletionPolicy::FailScope,
            2 => UnhandledCompletionPolicy::Fault,
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        let failure_target = match r.u8()? {
            0 => None,
            1 => Some(ScopeId(r.u16()?)),
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        scopes.push(ScopeDef {
            id,
            parent,
            depth,
            actions,
            transitions,
            unhandled_completion,
            failure_target,
        });
    }

    let sa_count = read_len(&mut r, 2)?;
    let mut scope_actions = Vec::with_capacity(sa_count.min(PREALLOC_CAP));
    for _ in 0..sa_count {
        scope_actions.push(ActionId(r.u16()?));
    }

    let action_count = read_len(&mut r, 40)?;
    if action_count > max_u16 {
        return Err(KrisixError::InvalidBrain);
    }
    let mut actions = Vec::with_capacity(action_count.min(PREALLOC_CAP));
    for _ in 0..action_count {
        let id = ActionId(r.u16()?);
        let channel = ChannelId(r.u8()?);
        let priority = r.u16()?;
        let resources = ResourceMask(r.u32()?);
        let targeted = r.bool()?;
        let aggregation = match r.u8()? {
            0 => Aggregation::Product,
            1 => Aggregation::CompensatedProduct,
            2 => Aggregation::Minimum,
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        let weight = r.utility_value()?;
        let hysteresis_multiplier = r.utility_value()?;
        let hysteresis_additive = r.utility_value()?;
        let considerations = r.index_range()?;
        let min_commit_ticks = TickDelta(r.u32()?);
        let cooldown_ticks = TickDelta(r.u32()?);
        let max_duration_ticks = match r.u8()? {
            0 => None,
            1 => Some(TickDelta(r.u32()?)),
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        let quota_pool = match r.u8()? {
            0 => None,
            1 => Some(PoolId(r.u16()?)),
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        let quota_lease_ticks = TickDelta(r.u32()?);
        let delivery = match r.u8()? {
            0 => ActionDeliveryPolicy::Continuous,
            1 => ActionDeliveryPolicy::DeduplicatedEdge,
            2 => ActionDeliveryPolicy::DeferredUntilSettlement,
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        actions.push(ActionDef {
            id,
            channel,
            priority,
            resources,
            targeted,
            aggregation,
            weight,
            hysteresis_multiplier,
            hysteresis_additive,
            considerations,
            min_commit_ticks,
            cooldown_ticks,
            max_duration_ticks,
            quota_pool,
            quota_lease_ticks,
            delivery,
        });
    }

    let cons_count = read_len(&mut r, 15)?;
    let mut considerations = Vec::with_capacity(cons_count.min(PREALLOC_CAP));
    for _ in 0..cons_count {
        let source = match r.u8()? {
            0 => InputSource::Agent(InputKey(r.u16()?)),
            1 => InputSource::TargetPaired(InputKey(r.u16()?)),
            2 => {
                let kind = ProbeKind(r.u16()?);
                let on_unavailable = match r.u8()? {
                    0 => UnavailableProbePolicy::RejectCandidate,
                    1 => UnavailableProbePolicy::Fallback(r.normalized_score()?),
                    _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
                };
                InputSource::SpatialProbe {
                    kind,
                    on_unavailable,
                }
            }
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        let domain_min = r.normalized_score()?;
        let domain_max = r.normalized_score()?;
        let curve = match r.u8()? {
            0 => ResponseCurve::Linear {
                y0: r.normalized_score()?,
                y1: r.normalized_score()?,
            },
            1 => ResponseCurve::Step {
                threshold: r.normalized_score()?,
                below: r.normalized_score()?,
                above: r.normalized_score()?,
            },
            2 => ResponseCurve::Smoothstep {
                y0: r.normalized_score()?,
                y1: r.normalized_score()?,
            },
            3 => ResponseCurve::Polynomial {
                exponent: r.u8()?,
                y0: r.normalized_score()?,
                y1: r.normalized_score()?,
            },
            4 => ResponseCurve::RationalSigmoid {
                k: r.utility_value()?.get(),
                y0: r.normalized_score()?,
                y1: r.normalized_score()?,
            },
            5 => ResponseCurve::BakedLut {
                offset: r.u32()?,
                len: r.u16()?,
            },
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        considerations.push(ConsiderationDef {
            source,
            domain_min,
            domain_max,
            curve,
        });
    }

    let lut_count = read_len(&mut r, 4)?;
    let mut lut_table = Vec::with_capacity(lut_count.min(PREALLOC_CAP));
    for _ in 0..lut_count {
        lut_table.push(r.normalized_score()?);
    }

    let tr_count = read_len(&mut r, 18)?;
    let mut transitions = Vec::with_capacity(tr_count.min(PREALLOC_CAP));
    for _ in 0..tr_count {
        let from = ScopeId(r.u16()?);
        let to = ScopeId(r.u16()?);
        let tier = r.u8()?;
        let priority = r.u16()?;
        let declaration_order = r.u16()?;
        let trigger = match r.u8()? {
            0 => {
                let channel = ChannelId(r.u8()?);
                let action = match r.u8()? {
                    0 => None,
                    1 => Some(ActionId(r.u16()?)),
                    _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
                };
                let status = match r.u8()? {
                    0 => CompletionMatch::Success,
                    1 => CompletionMatch::Failure,
                    2 => CompletionMatch::AnyTerminal,
                    _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
                };
                TransitionTrigger::OnCompletion {
                    channel,
                    action,
                    status,
                }
            }
            1 => TransitionTrigger::OnEvent(r.u32()?),
            2 => {
                let input = InputKey(r.u16()?);
                let op = match r.u8()? {
                    0 => CompareOp::Lt,
                    1 => CompareOp::Le,
                    2 => CompareOp::Gt,
                    3 => CompareOp::Ge,
                    _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
                };
                let threshold = r.normalized_score()?;
                TransitionTrigger::OnInputThreshold {
                    input,
                    op,
                    threshold,
                }
            }
            3 => TransitionTrigger::OnSlotEquals {
                persistent: r.bool()?,
                slot_index: r.u16()?,
                expected: r.slot_value()?,
            },
            4 => TransitionTrigger::Always,
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        let slot_writes = r.index_range()?;
        transitions.push(TransitionDef {
            from,
            to,
            tier,
            priority,
            declaration_order,
            trigger,
            slot_writes,
        });
    }

    let sw_count = read_len(&mut r, 5)?;
    let mut slot_writes = Vec::with_capacity(sw_count.min(PREALLOC_CAP));
    for _ in 0..sw_count {
        let persistent = r.bool()?;
        let slot_index = r.u16()?;
        let op = match r.u8()? {
            0 => SlotWriteOp::Set(r.slot_value()?),
            1 => SlotWriteOp::AddInt(r.i32()?),
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        slot_writes.push(SlotWrite {
            persistent,
            slot_index,
            op,
        });
    }

    let ts_count = read_len(&mut r, 2)?;
    if ts_count > max_u16 {
        return Err(KrisixError::InvalidBrain);
    }
    let mut transient_slots = Vec::with_capacity(ts_count.min(PREALLOC_CAP));
    for _ in 0..ts_count {
        transient_slots.push(SlotDef {
            initial: r.slot_value()?,
        });
    }

    let ps_count = read_len(&mut r, 2)?;
    if ps_count > max_u16 {
        return Err(KrisixError::InvalidBrain);
    }
    let mut persistent_slots = Vec::with_capacity(ps_count.min(PREALLOC_CAP));
    for _ in 0..ps_count {
        persistent_slots.push(SlotDef {
            initial: r.slot_value()?,
        });
    }

    let qp_count = read_len(&mut r, 7)?;
    if qp_count > max_u16 {
        return Err(KrisixError::InvalidBrain);
    }
    let mut quota_pools = Vec::with_capacity(qp_count.min(PREALLOC_CAP));
    for _ in 0..qp_count {
        quota_pools.push(QuotaPoolDef {
            id: PoolId(r.u16()?),
            capacity: r.u32()?,
            keyed_by_target_slot: r.bool()?,
        });
    }

    r.ensure_eof()?;

    let brain = CompiledBrain::bind_owned(OwnedBrainSpec {
        num_channels,
        root_scope,
        default_cadence_period,
        scopes: scopes.into_boxed_slice(),
        scope_actions: scope_actions.into_boxed_slice(),
        actions: actions.into_boxed_slice(),
        considerations: considerations.into_boxed_slice(),
        lut_table: lut_table.into_boxed_slice(),
        transitions: transitions.into_boxed_slice(),
        slot_writes: slot_writes.into_boxed_slice(),
        transient_slots: transient_slots.into_boxed_slice(),
        persistent_slots: persistent_slots.into_boxed_slice(),
        quota_pools: quota_pools.into_boxed_slice(),
    })?;

    if brain.hash() != expected_hash {
        return Err(KrisixError::InvalidBrain);
    }
    Ok(brain)
}

/// Parse a `KRISIXBN v1` envelope and bind its required `SectionKind::CORE` brain section.
#[cfg(feature = "alloc")]
pub fn decode_brain_envelope_owned(
    bytes: &[u8],
    limits: &WireLimits,
) -> Result<CompiledBrain<'static>, KrisixError> {
    let view = EnvelopeView::parse_with_limits(bytes, limits)?;
    if view.header().magic != KRISIXBN_MAGIC {
        return Err(KrisixError::Wire(WireError::InvalidMagic));
    }
    let (entry, payload) = view
        .section_entry(SectionKind::CORE)
        .ok_or(KrisixError::Wire(WireError::UnknownRequired(
            SectionKind::CORE,
        )))?;
    if entry.schema_version != CORE_SCHEMA_VERSION {
        return Err(KrisixError::Wire(WireError::UnknownRequired(
            SectionKind::CORE,
        )));
    }
    decode_brain_payload_owned(payload)
}

// =========================================================================
// KRISIXCP v1 — Core KrisixSnapshot portable checkpoint codec (zero-alloc!)
// =========================================================================

fn write_snapshot(snap: &KrisixSnapshot<'_>, w: &mut ByteWriter<'_>) -> Result<(), WireError> {
    if !snap.valid {
        return Err(WireError::InvalidFlags);
    }
    w.write_bytes(&snap.brain_hash)?;
    w.write_bytes(&snap.canonical_digest)?;
    w.u64(snap.min_next_tick.0)?;
    w.u64(snap.next_activation_id)?;
    w.u64(snap.next_execution_id)?;
    w.u64(snap.next_lease_id)?;
    w.u8(snap.num_channels)?;
    w.u32(u32::try_from(snap.transient_stride).map_err(|_| WireError::Overflow)?)?;
    w.u32(u32::try_from(snap.persistent_stride).map_err(|_| WireError::Overflow)?)?;
    w.u32(u32::try_from(snap.cooldown_stride).map_err(|_| WireError::Overflow)?)?;
    w.u32(u32::try_from(snap.waiting_age_stride).map_err(|_| WireError::Overflow)?)?;
    w.u32(u32::try_from(snap.agent_count).map_err(|_| WireError::Overflow)?)?;

    let num_ch = usize::from(snap.num_channels);
    for i in 0..snap.agent_count {
        let a = snap.agents[i];
        w.u64(a.id.0)?;
        w.u32(a.phase_slot.0)?;
        w.u32(a.cadence_period)?;
        w.u16(a.active_scope.0)?;
        w.u64(a.activation_id.0)?;
        w.u64(a.last_optional_tick)?;
        w.bool(a.sleeping)?;

        for c in 0..num_ch {
            match snap.channels[i * num_ch + c] {
                None => w.u8(0)?,
                Some(exec) => {
                    w.u8(1)?;
                    w.u64(exec.execution_id.0)?;
                    w.u64(exec.activation_id.0)?;
                    w.u16(exec.action.0)?;
                    w.target(exec.target)?;
                    w.u32(exec.resources.0)?;
                    w.u16(exec.priority)?;
                    w.u64(exec.started_tick.0)?;
                    w.u64(exec.commit_until.0)?;
                    match exec.deadline {
                        None => w.u8(0)?,
                        Some(d) => {
                            w.u8(1)?;
                            w.u64(d.0)?;
                        }
                    }
                    // Exclude derived `lease_slot`; emit authoritative `lease_id` only!
                    w.u64(exec.lease_id)?;
                    w.u8(match exec.status {
                        TaskStatus::Running => 0,
                        TaskStatus::Success => 1,
                        TaskStatus::Failure => 2,
                    })?;
                }
            }
        }
        for k in 0..snap.transient_stride {
            let e = snap.transient_slots[i * snap.transient_stride + k];
            w.u64(e.stamp.0)?;
            w.slot_value(e.value)?;
        }
        for k in 0..snap.persistent_stride {
            w.slot_value(snap.persistent_slots[i * snap.persistent_stride + k])?;
        }
        for k in 0..snap.cooldown_stride {
            w.u64(snap.cooldowns[i * snap.cooldown_stride + k].0)?;
        }
        for k in 0..snap.waiting_age_stride {
            w.u32(snap.waiting_ages[i * snap.waiting_age_stride + k])?;
        }
    }

    // Active leases in canonical `lease_id ASC` order
    w.u32(u32::try_from(snap.lease_count).map_err(|_| WireError::Overflow)?)?;
    for i in 0..snap.lease_count {
        let l = snap.leases[i];
        w.u64(l.lease_id)?;
        w.u16(l.key.pool.0)?;
        match l.key.slot {
            None => w.u8(0)?,
            Some(s) => {
                w.u8(1)?;
                w.u32(s.0)?;
            }
        }
        w.feedback_key(l.owner)?;
        w.u64(l.expires_at.0)?;
    }

    // Pending queues & committed events
    w.u32(u32::try_from(snap.pending_feedback_len).map_err(|_| WireError::Overflow)?)?;
    for fb in &snap.pending_feedback[..snap.pending_feedback_len] {
        w.feedback_key(fb.key)?;
        w.u8(match fb.status {
            TaskStatus::Running => 0,
            TaskStatus::Success => 1,
            TaskStatus::Failure => 2,
        })?;
    }

    w.u32(u32::try_from(snap.pending_events_len).map_err(|_| WireError::Overflow)?)?;
    for ev in &snap.pending_events[..snap.pending_events_len] {
        w.u64(ev.agent.0)?;
        w.u32(ev.event_code)?;
    }

    w.u32(u32::try_from(snap.pending_invalidations_len).map_err(|_| WireError::Overflow)?)?;
    for inv in &snap.pending_invalidations[..snap.pending_invalidations_len] {
        w.u64(inv.agent.0)?;
        match inv.channel {
            None => w.u8(0)?,
            Some(c) => {
                w.u8(1)?;
                w.u8(c.0)?;
            }
        }
    }

    w.u32(u32::try_from(snap.pending_ext_mandatory_len).map_err(|_| WireError::Overflow)?)?;
    for item in &snap.pending_ext_mandatory[..snap.pending_ext_mandatory_len] {
        w.u64(item.agent.0)?;
        w.u32(item.tag)?;
    }

    w.u32(u32::try_from(snap.pending_external_proposals_len).map_err(|_| WireError::Overflow)?)?;
    for prop in &snap.pending_external_proposals[..snap.pending_external_proposals_len] {
        w.proposal(*prop)?;
    }

    w.u32(u32::try_from(snap.committed_events_len).map_err(|_| WireError::Overflow)?)?;
    for ev in &snap.committed_events[..snap.committed_events_len] {
        match *ev {
            IntentEvent::Enter(slot, delivery) => {
                w.u8(0)?;
                w.intent_slot(slot)?;
                match delivery {
                    EffectDelivery::Continuous => w.u8(0)?,
                    EffectDelivery::DeduplicatedEdge { effect_id } => {
                        w.u8(1)?;
                        w.u64(effect_id.0)?;
                    }
                    EffectDelivery::DeferredUntilSettlement => w.u8(2)?,
                }
            }
            IntentEvent::Exit(key, reason) => {
                w.u8(1)?;
                w.feedback_key(key)?;
                w.u8(match reason {
                    ExitReason::Success => 0,
                    ExitReason::Failure => 1,
                    ExitReason::Preempted => 2,
                    ExitReason::Invalidated => 3,
                })?;
            }
        }
    }

    Ok(())
}

/// Exact encoded byte length of a `SectionKind::CORE` checkpoint payload for `snap`.
pub fn snapshot_payload_len(snap: &KrisixSnapshot<'_>) -> Result<usize, WireError> {
    let mut w = ByteWriter::sizing();
    write_snapshot(snap, &mut w)?;
    Ok(w.pos)
}

/// Encode a captured `KrisixSnapshot` into a `SectionKind::CORE` checkpoint payload (zero-alloc).
pub fn encode_snapshot_payload(
    snap: &KrisixSnapshot<'_>,
    dst: &mut [u8],
) -> Result<usize, WireError> {
    let mut w = ByteWriter::writing(dst);
    write_snapshot(snap, &mut w)?;
    Ok(w.pos)
}

/// Encode a standalone single-section `KRISIXCP v1` envelope for Core `snap` (zero-alloc).
pub fn encode_core_checkpoint<'a>(
    snap: &KrisixSnapshot<'_>,
    payload_scratch: &mut [u8],
    envelope_dst: &'a mut [u8],
) -> Result<&'a [u8], WireError> {
    let n = encode_snapshot_payload(snap, payload_scratch)?;
    let mut writer = SectionWriter::new(envelope_dst, KRISIXCP_MAGIC, 1)?;
    writer.push(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        &payload_scratch[..n],
    )?;
    writer.finish()
}

/// Decode a `SectionKind::CORE` checkpoint payload into a preallocated `#![no_std]` [KrisixSnapshot].
///
/// Fails closed (`dst.valid = false`) on any malformed field, capacity overrun, or trailing bytes.
/// Pass the resulting `dst` into `Kernel::prepare_restore` + `Kernel::publish_restore`.
pub fn decode_snapshot_payload_into(
    payload: &[u8],
    dst: &mut KrisixSnapshot<'_>,
) -> Result<(), KrisixError> {
    dst.valid = false;
    let mut r = ByteReader::new(payload);

    let brain_hash = r.take::<32>()?;
    let canonical_digest = r.take::<32>()?;
    let min_next_tick = Tick(r.u64()?);
    let next_activation_id = r.u64()?;
    let next_execution_id = r.u64()?;
    let next_lease_id = r.u64()?;
    let num_channels = r.u8()?;
    let transient_stride =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    let persistent_stride =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    let cooldown_stride =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    let waiting_age_stride =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    let agent_count =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;

    let num_ch = usize::from(num_channels);
    if agent_count > dst.agents.len()
        || agent_count
            .checked_mul(num_ch)
            .is_none_or(|n| n > dst.channels.len())
        || agent_count
            .checked_mul(transient_stride)
            .is_none_or(|n| n > dst.transient_slots.len())
        || agent_count
            .checked_mul(persistent_stride)
            .is_none_or(|n| n > dst.persistent_slots.len())
        || agent_count
            .checked_mul(cooldown_stride)
            .is_none_or(|n| n > dst.cooldowns.len())
        || agent_count
            .checked_mul(waiting_age_stride)
            .is_none_or(|n| n > dst.waiting_ages.len())
    {
        return Err(KrisixError::CapacityExceeded);
    }

    for i in 0..agent_count {
        dst.agents[i] = AgentHeader {
            id: AgentId(r.u64()?),
            phase_slot: PhaseSlot(r.u32()?),
            cadence_period: r.u32()?,
            active_scope: ScopeId(r.u16()?),
            activation_id: ActivationId(r.u64()?),
            last_optional_tick: r.u64()?,
            sleeping: r.bool()?,
        };
        for c in 0..num_ch {
            dst.channels[i * num_ch + c] = match r.u8()? {
                0 => None,
                1 => {
                    let execution_id = ExecutionId(r.u64()?);
                    let activation_id = ActivationId(r.u64()?);
                    let action = ActionId(r.u16()?);
                    let target = r.target()?;
                    let resources = ResourceMask(r.u32()?);
                    let priority = r.u16()?;
                    let started_tick = Tick(r.u64()?);
                    let commit_until = Tick(r.u64()?);
                    let deadline = match r.u8()? {
                        0 => None,
                        1 => Some(Tick(r.u64()?)),
                        _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
                    };
                    let lease_id = r.u64()?;
                    let status = match r.u8()? {
                        0 => TaskStatus::Running,
                        1 => TaskStatus::Success,
                        2 => TaskStatus::Failure,
                        _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
                    };
                    Some(ActiveExecution {
                        execution_id,
                        activation_id,
                        action,
                        target,
                        resources,
                        priority,
                        started_tick,
                        commit_until,
                        deadline,
                        lease_slot: NO_LEASE_SLOT,
                        lease_id,
                        status,
                    })
                }
                _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
            };
        }
        for k in 0..transient_stride {
            dst.transient_slots[i * transient_stride + k] = TransientSlotEntry {
                stamp: ActivationId(r.u64()?),
                value: r.slot_value()?,
            };
        }
        for k in 0..persistent_stride {
            dst.persistent_slots[i * persistent_stride + k] = r.slot_value()?;
        }
        for k in 0..cooldown_stride {
            dst.cooldowns[i * cooldown_stride + k] = Tick(r.u64()?);
        }
        for k in 0..waiting_age_stride {
            dst.waiting_ages[i * waiting_age_stride + k] = r.u32()?;
        }
    }

    let lease_count =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    if lease_count > dst.leases.len() {
        return Err(KrisixError::CapacityExceeded);
    }
    for i in 0..lease_count {
        let lease_id = r.u64()?;
        let pool = PoolId(r.u16()?);
        let slot = match r.u8()? {
            0 => None,
            1 => Some(SlotId(r.u32()?)),
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        let owner = r.feedback_key()?;
        let expires_at = Tick(r.u64()?);
        dst.leases[i] = LeaseRecord {
            lease_id,
            key: LeaseKey { pool, slot },
            owner,
            expires_at,
            active: true,
        };
    }

    let pending_feedback_len =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    if pending_feedback_len > dst.pending_feedback.len() {
        return Err(KrisixError::CapacityExceeded);
    }
    for i in 0..pending_feedback_len {
        let key = r.feedback_key()?;
        let status = match r.u8()? {
            0 => TaskStatus::Running,
            1 => TaskStatus::Success,
            2 => TaskStatus::Failure,
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        dst.pending_feedback[i] = ActionFeedback { key, status };
    }

    let pending_events_len =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    if pending_events_len > dst.pending_events.len() {
        return Err(KrisixError::CapacityExceeded);
    }
    for i in 0..pending_events_len {
        dst.pending_events[i] = AgentEvent {
            agent: AgentId(r.u64()?),
            event_code: r.u32()?,
        };
    }

    let pending_invalidations_len =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    if pending_invalidations_len > dst.pending_invalidations.len() {
        return Err(KrisixError::CapacityExceeded);
    }
    for i in 0..pending_invalidations_len {
        let agent = AgentId(r.u64()?);
        let channel = match r.u8()? {
            0 => None,
            1 => Some(ChannelId(r.u8()?)),
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        dst.pending_invalidations[i] = AgentInvalidation { agent, channel };
    }

    let pending_ext_mandatory_len =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    if pending_ext_mandatory_len > dst.pending_ext_mandatory.len() {
        return Err(KrisixError::CapacityExceeded);
    }
    for i in 0..pending_ext_mandatory_len {
        dst.pending_ext_mandatory[i] = ExtensionMandatoryItem {
            agent: AgentId(r.u64()?),
            tag: r.u32()?,
        };
    }

    let pending_external_proposals_len =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    if pending_external_proposals_len > dst.pending_external_proposals.len() {
        return Err(KrisixError::CapacityExceeded);
    }
    for i in 0..pending_external_proposals_len {
        dst.pending_external_proposals[i] = r.proposal()?;
    }

    let committed_events_len =
        usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
    if committed_events_len > dst.committed_events.len() {
        return Err(KrisixError::CapacityExceeded);
    }
    for i in 0..committed_events_len {
        dst.committed_events[i] = match r.u8()? {
            0 => {
                let slot = r.intent_slot()?;
                let delivery = match r.u8()? {
                    0 => EffectDelivery::Continuous,
                    1 => EffectDelivery::DeduplicatedEdge {
                        effect_id: EffectId(r.u64()?),
                    },
                    2 => EffectDelivery::DeferredUntilSettlement,
                    _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
                };
                IntentEvent::Enter(slot, delivery)
            }
            1 => {
                let key = r.feedback_key()?;
                let reason = match r.u8()? {
                    0 => ExitReason::Success,
                    1 => ExitReason::Failure,
                    2 => ExitReason::Preempted,
                    3 => ExitReason::Invalidated,
                    _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
                };
                IntentEvent::Exit(key, reason)
            }
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
    }

    r.ensure_eof()?;

    dst.brain_hash = brain_hash;
    dst.canonical_digest = canonical_digest;
    dst.min_next_tick = min_next_tick;
    dst.next_activation_id = next_activation_id;
    dst.next_execution_id = next_execution_id;
    dst.next_lease_id = next_lease_id;
    dst.num_channels = num_channels;
    dst.transient_stride = transient_stride;
    dst.persistent_stride = persistent_stride;
    dst.cooldown_stride = cooldown_stride;
    dst.waiting_age_stride = waiting_age_stride;
    dst.agent_count = agent_count;
    dst.lease_count = lease_count;
    dst.pending_feedback_len = pending_feedback_len;
    dst.pending_events_len = pending_events_len;
    dst.pending_invalidations_len = pending_invalidations_len;
    dst.pending_ext_mandatory_len = pending_ext_mandatory_len;
    dst.pending_external_proposals_len = pending_external_proposals_len;
    dst.committed_events_len = committed_events_len;
    dst.capture_gen = dst.capture_gen.wrapping_add(1).max(1);
    dst.valid = true;
    Ok(())
}

/// Parse a `KRISIXCP v1` envelope and decode its required `SectionKind::CORE` checkpoint payload.
pub fn decode_core_checkpoint_into(
    bytes: &[u8],
    limits: &WireLimits,
    dst: &mut KrisixSnapshot<'_>,
) -> Result<(), KrisixError> {
    dst.valid = false;
    let view = EnvelopeView::parse_with_limits(bytes, limits)?;
    if view.header().magic != KRISIXCP_MAGIC {
        return Err(KrisixError::Wire(WireError::InvalidMagic));
    }
    let (entry, payload) = view
        .section_entry(SectionKind::CORE)
        .ok_or(KrisixError::Wire(WireError::UnknownRequired(
            SectionKind::CORE,
        )))?;
    if entry.schema_version != CORE_SCHEMA_VERSION {
        return Err(KrisixError::Wire(WireError::UnknownRequired(
            SectionKind::CORE,
        )));
    }
    decode_snapshot_payload_into(payload, dst)
}

/// Encode a single-section `KRISIXBN v1` brain envelope into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_brain_envelope_owned(brain: &CompiledBrain<'_>) -> Result<Vec<u8>, WireError> {
    let payload_len = brain_payload_len(brain)?;
    let total = SectionWriter::envelope_len(1, payload_len)?;
    let mut buf = alloc::vec![0u8; total];
    let mut w = SectionWriter::new(&mut buf, KRISIXBN_MAGIC, 1)?;
    w.push_with(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |dst| encode_brain_payload(brain, dst),
    )?;
    let written = w.finish()?.len();
    buf.truncate(written);
    Ok(buf)
}

/// Encode a single-section `KRISIXCP v1` core checkpoint envelope into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_core_checkpoint_owned(snap: &KrisixSnapshot<'_>) -> Result<Vec<u8>, KrisixError> {
    let payload_len = snapshot_payload_len(snap)?;
    let total = SectionWriter::envelope_len(1, payload_len)?;
    let mut buf = alloc::vec![0u8; total];
    let mut w = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 1)?;
    w.push_with(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |dst| encode_snapshot_payload(snap, dst),
    )?;
    let written = w.finish()?.len();
    buf.truncate(written);
    Ok(buf)
}
