//! Wire v1 binary codecs for Core `KRISIXBN` brains, `KRISIXCP` checkpoints and `KRISIXDL` deltas.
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
        InputSource, ResponseCurve, SlotKey, SlotValue, SlotWriteOp, TransitionTrigger,
        UnavailableProbePolicy,
    },
    error::KrisixError,
    identity::{
        ActionId, ActivationId, AgentId, ChannelId, ExecutionId, GroupId, PhaseSlot, PoolId,
        ScopeId,
    },
    intent::{
        ActionFeedback, EffectDelivery, EffectId, ExitReason, FeedbackKey, IntentEvent, IntentSlot,
        ResourceMask, TaskStatus, UnhandledCompletionPolicy,
    },
    quota::{ActionProposal, LeaseKey, LeaseRecord, QuotaBindings},
    scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem, MandatoryLimits},
    score::{NormalizedScore, UtilityValue},
    snapshot::KrisixSnapshot,
    state::{ActiveExecution, AgentHeader, NO_LEASE_SLOT},
    tick::{Tick, TickDelta},
    wire::{
        EnvelopeView, KRISIXCP_MAGIC, KRISIXDL_MAGIC, SectionFlags, SectionKind, SectionWriter,
        WireError, WireLimits, WireReader, WireWriter,
    },
};

/// Frozen Core schema version for brains, checkpoints and deltas.
pub const CORE_SCHEMA_VERSION: u16 = 1;

impl WireWriter<'_> {
    // Size-only passes must not hash a lazy snapshot.
    fn snapshot_digest(&mut self, s: &KrisixSnapshot<'_>) -> Result<(), WireError> {
        if self.is_sizing() {
            self.hash32(&[0; 32])
        } else {
            self.hash32(&s.wire_digest())
        }
    }
    fn slot_key(&mut self, key: SlotKey) -> Result<(), WireError> {
        let (p, i) = key.parts();
        self.u8(p)?;
        self.u16(i)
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
        for id in p.quota_bindings.as_array() {
            self.u16(id)?;
        }
        self.u32(p.quota_lease_ticks.0)
    }
}

impl WireReader<'_> {
    // Core brain and snapshot decoders historically report invalid scalar values
    // separately from framing errors, including truncated fields.
    fn score_input(&mut self) -> Result<f32, KrisixError> {
        self.canon_nonneg_f32().map_err(|error| match error {
            WireError::InvalidFlags => KrisixError::InvalidInput,
            other => other.into(),
        })
    }

    #[inline]
    fn normalized_score(&mut self) -> Result<NormalizedScore, KrisixError> {
        NormalizedScore::try_new(self.score_input()?)
    }

    #[inline]
    fn utility_value(&mut self) -> Result<UtilityValue, KrisixError> {
        UtilityValue::try_new(self.score_input()?)
    }

    #[cfg(feature = "alloc")]
    fn slot_key(&mut self) -> Result<SlotKey, KrisixError> {
        match self.u8()? {
            0 => Ok(SlotKey::Transient(self.u16()?)),
            1 => Ok(SlotKey::Persistent(self.u16()?)),
            2 => Ok(SlotKey::Group(self.u16()?)),
            _ => Err(WireError::InvalidFlags.into()),
        }
    }
    #[cfg(feature = "alloc")]
    fn compare_op(&mut self) -> Result<CompareOp, KrisixError> {
        match self.u8()? {
            0 => Ok(CompareOp::Lt),
            1 => Ok(CompareOp::Le),
            2 => Ok(CompareOp::Gt),
            3 => Ok(CompareOp::Ge),
            _ => Err(WireError::InvalidFlags.into()),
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
        let quota_bindings = QuotaBindings::from_raw_pair([self.u16()?, self.u16()?])?;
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
            quota_bindings,
            quota_lease_ticks,
        })
    }
}

// =========================================================================
// KRISIXBN — Core CompiledBrain payload codec
// =========================================================================

fn write_brain(brain: &CompiledBrain<'_>, w: &mut WireWriter<'_>) -> Result<(), WireError> {
    w.hash32(&brain.hash())?;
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
        for id in a.quota_bindings.as_array() {
            w.u16(id)?;
        }
        w.u16(a.cooldown_group.map_or(u16::MAX, |g| g.0))?;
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
            InputSource::Slot { key } => {
                w.u8(3)?;
                w.slot_key(key)?;
            }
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
            TransitionTrigger::OnSlotEquals { key, expected } => {
                w.u8(3)?;
                w.slot_key(key)?;
                w.slot_value(expected)?;
            }
            TransitionTrigger::OnSlotCompare { key, op, expected } => {
                w.u8(5)?;
                w.slot_key(key)?;
                w.u8(op as u8)?;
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
        w.slot_key(sw.key)?;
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

    w.u16(brain.num_cooldown_groups())?;
    w.count(brain.group_slots().len())?;
    for d in brain.group_slots() {
        w.slot_value(d.initial)?;
    }
    // Quota pools
    let pools = brain.quota_pools();
    w.u32(u32::try_from(pools.len()).map_err(|_| WireError::Overflow)?)?;
    for p in pools {
        w.u16(p.id.0)?;
        w.u32(p.capacity)?;
        w.u8(p.keying as u8)?;
    }
    Ok(())
}

/// Exact encoded byte length of a `SectionKind::CORE` payload for `brain`.
pub fn brain_payload_len(brain: &CompiledBrain<'_>) -> Result<usize, WireError> {
    let mut w = WireWriter::sizing();
    write_brain(brain, &mut w)?;
    Ok(w.finish())
}

/// Encode `brain` into a `SectionKind::CORE` payload slice (zero heap allocation).
pub fn encode_brain_payload(brain: &CompiledBrain<'_>, dst: &mut [u8]) -> Result<usize, WireError> {
    let mut w = WireWriter::writing(dst);
    write_brain(brain, &mut w)?;
    Ok(w.finish())
}

/// Decode and bind a `SectionKind::CORE` brain payload, verifying all invariants and `brain_hash`.
#[cfg(feature = "alloc")]
pub fn decode_brain_payload_owned(payload: &[u8]) -> Result<CompiledBrain<'static>, KrisixError> {
    let mut r = WireReader::new(payload);
    let expected_hash = r.hash32()?;
    let num_channels = r.u8()?;
    let root_scope = ScopeId(r.u16()?);
    let default_cadence_period = r.u32()?;

    let read_len = |r: &mut WireReader<'_>, min_elem_bytes: usize| -> Result<usize, KrisixError> {
        let count =
            usize::try_from(r.u32()?).map_err(|_| KrisixError::Wire(WireError::Overflow))?;
        let remaining = r.remaining();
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
        let quota_bindings = QuotaBindings::from_raw_pair([r.u16()?, r.u16()?])?;
        let cg = r.u16()?;
        let cooldown_group = (cg != u16::MAX).then_some(crate::identity::CooldownGroupId(cg));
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
            quota_bindings,
            cooldown_group,
            quota_lease_ticks,
            delivery,
        });
    }

    let cons_count = read_len(&mut r, 15)?;
    let mut considerations = Vec::with_capacity(cons_count.min(PREALLOC_CAP));
    for _ in 0..cons_count {
        let source = match r.u8()? {
            3 => InputSource::Slot { key: r.slot_key()? },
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
                let op = r.compare_op()?;
                let threshold = r.normalized_score()?;
                TransitionTrigger::OnInputThreshold {
                    input,
                    op,
                    threshold,
                }
            }
            3 => TransitionTrigger::OnSlotEquals {
                key: r.slot_key()?,
                expected: r.slot_value()?,
            },
            4 => TransitionTrigger::Always,
            5 => TransitionTrigger::OnSlotCompare {
                key: r.slot_key()?,
                op: r.compare_op()?,
                expected: r.slot_value()?,
            },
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
        let key = r.slot_key()?;
        let op = match r.u8()? {
            0 => SlotWriteOp::Set(r.slot_value()?),
            1 => SlotWriteOp::AddInt(r.i32()?),
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
        slot_writes.push(SlotWrite { key, op });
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

    let num_cooldown_groups = r.u16()?;
    let gs_count = read_len(&mut r, 2)?;
    if gs_count > max_u16 {
        return Err(KrisixError::InvalidBrain);
    }
    let mut group_slots = Vec::with_capacity(gs_count.min(PREALLOC_CAP));
    for _ in 0..gs_count {
        group_slots.push(SlotDef {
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
            keying: {
                use crate::brain::QuotaKeying::*;
                match r.u8()? {
                    0 => Global,
                    1 => ByTargetSlot,
                    2 => ByTarget,
                    3 => ByGroup,
                    4 => ByGroupAndTarget,
                    5 => ByGroupAndSlot,
                    6 => ByVantageCell,
                    7 => ByGroupAndVantageCell,
                    _ => return Err(WireError::InvalidFlags.into()),
                }
            },
        });
    }

    r.finish()?;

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
        group_slots: group_slots.into_boxed_slice(),
        num_cooldown_groups,
        quota_pools: quota_pools.into_boxed_slice(),
    })?;

    if brain.hash() != expected_hash {
        return Err(KrisixError::InvalidBrain);
    }
    Ok(brain)
}

/// Parse a `KRISIXBN` envelope and bind its required `SectionKind::CORE` brain section.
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
        .ok_or(WireError::MissingSection(SectionKind::CORE))?;
    if entry.schema_version != CORE_SCHEMA_VERSION {
        return Err(KrisixError::Wire(WireError::UnknownRequired(
            SectionKind::CORE,
        )));
    }
    decode_brain_payload_owned(payload)
}

// =========================================================================
// KRISIXCP — Core KrisixSnapshot portable checkpoint codec (zero-alloc!)
// =========================================================================

fn write_limits(snap: &KrisixSnapshot<'_>, w: &mut WireWriter<'_>) -> Result<(), WireError> {
    w.u32(snap.max_leases)?;
    w.u32(snap.mandatory.max_feedback)?;
    w.u32(snap.mandatory.max_events_and_invalidations)?;
    w.u32(snap.mandatory.max_due_deadlines)?;
    w.u32(snap.mandatory.max_expiring_leases)?;
    w.u32(snap.mandatory.max_extension_mandatory)
}

fn read_limits(r: &mut WireReader<'_>) -> Result<(u32, MandatoryLimits), KrisixError> {
    let max_leases = r.u32()?;
    let mandatory = MandatoryLimits {
        max_feedback: r.u32()?,
        max_events_and_invalidations: r.u32()?,
        max_due_deadlines: r.u32()?,
        max_expiring_leases: r.u32()?,
        max_extension_mandatory: r.u32()?,
    };
    Ok((max_leases, mandatory))
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct AgentLayout {
    channels: u8,
    cooldowns: usize,
    transient: usize,
    persistent: usize,
    waiting_ages: usize,
}

impl AgentLayout {
    fn of(s: &KrisixSnapshot<'_>) -> Self {
        Self {
            channels: s.num_channels,
            cooldowns: s.cooldown_stride,
            transient: s.transient_stride,
            persistent: s.persistent_stride,
            waiting_ages: s.waiting_age_stride,
        }
    }

    fn bind(self, dst: &mut KrisixSnapshot<'_>) {
        dst.num_channels = self.channels;
        dst.cooldown_stride = self.cooldowns;
        dst.transient_stride = self.transient;
        dst.persistent_stride = self.persistent;
        dst.waiting_age_stride = self.waiting_ages;
    }

    fn dimensions(self, s: &KrisixSnapshot<'_>) -> [(usize, usize); 5] {
        [
            (usize::from(self.channels), s.channels.len()),
            (self.cooldowns, s.cooldowns.len()),
            (self.transient, s.transient_slots.len()),
            (self.persistent, s.persistent_slots.len()),
            (self.waiting_ages, s.waiting_ages.len()),
        ]
    }

    // A zero stride places no constraint on the number of rows.
    fn capacity(self, s: &KrisixSnapshot<'_>) -> usize {
        self.dimensions(s)
            .into_iter()
            .filter_map(|(stride, len)| len.checked_div(stride))
            .fold(s.agents.len(), usize::min)
    }

    fn matches_slot(self, dst: &KrisixSnapshot<'_>) -> bool {
        let current = Self::of(dst);
        // Fresh slots have zero metadata. Check their exact preallocated dimensions.
        current == self
            || (current == Self::default()
                && self
                    .dimensions(dst)
                    .into_iter()
                    .all(|(stride, len)| dst.agents.len().checked_mul(stride) == Some(len)))
    }
}

// ActiveExecution equality deliberately ignores the physical lease slot.
#[derive(PartialEq, Eq)]
struct AgentRecord<'a> {
    header: AgentHeader,
    channels: &'a [Option<ActiveExecution>],
    transient: &'a [SlotValue],
    persistent: &'a [SlotValue],
    cooldowns: &'a [Tick],
    waiting_ages: &'a [u32],
}

// Callers check all buffer dimensions before accessing any row.
fn row(i: usize, stride: usize) -> core::ops::Range<usize> {
    i * stride..(i + 1) * stride
}

fn agent_record<'a>(s: &'a KrisixSnapshot<'_>, i: usize) -> AgentRecord<'a> {
    AgentRecord {
        header: s.agents[i],
        channels: &s.channels[row(i, usize::from(s.num_channels))],
        transient: &s.transient_slots[row(i, s.transient_stride)],
        persistent: &s.persistent_slots[row(i, s.persistent_stride)],
        cooldowns: &s.cooldowns[row(i, s.cooldown_stride)],
        waiting_ages: &s.waiting_ages[row(i, s.waiting_age_stride)],
    }
}

fn write_agent(record: AgentRecord<'_>, w: &mut WireWriter<'_>) -> Result<(), WireError> {
    let a = record.header;
    w.u64(a.id.0)?;
    w.u32(a.group.0)?;
    w.u32(a.phase_slot.0)?;
    w.u32(a.cadence_period)?;
    w.u16(a.active_scope.0)?;
    w.u64(a.activation_id.0)?;
    w.u64(a.last_optional_tick)?;
    w.bool(a.sleeping)?;

    for &channel in record.channels {
        match channel {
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
                // Only logical IDs survive slot relocation.
                for id in exec.lease_ids {
                    w.u64(id)?;
                }
            }
        }
    }
    for &value in record.transient.iter().chain(record.persistent) {
        w.slot_value(value)?;
    }
    for &tick in record.cooldowns {
        w.u64(tick.0)?;
    }
    for &age in record.waiting_ages {
        w.u32(age)?;
    }
    Ok(())
}

fn read_agent(
    r: &mut WireReader<'_>,
    id: AgentId,
    dst: &mut KrisixSnapshot<'_>,
    i: usize,
    layout: AgentLayout,
) -> Result<(), KrisixError> {
    dst.agents[i] = AgentHeader {
        id,
        group: GroupId(r.u32()?),
        group_row: crate::state::NO_GROUP_ROW,
        phase_slot: PhaseSlot(r.u32()?),
        cadence_period: r.u32()?,
        active_scope: ScopeId(r.u16()?),
        activation_id: ActivationId(r.u64()?),
        last_optional_tick: r.u64()?,
        sleeping: r.bool()?,
    };
    for channel in &mut dst.channels[row(i, usize::from(layout.channels))] {
        *channel = match r.u8()? {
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
                let lease_ids = [r.u64()?, r.u64()?];
                if lease_ids[1] != 0 && (lease_ids[0] == 0 || lease_ids[0] >= lease_ids[1]) {
                    return Err(WireError::InvalidFlags.into());
                }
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
                    lease_slots: [NO_LEASE_SLOT; 2],
                    lease_ids,
                })
            }
            _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
        };
    }
    for value in &mut dst.transient_slots[row(i, layout.transient)] {
        *value = r.slot_value()?;
    }
    for value in &mut dst.persistent_slots[row(i, layout.persistent)] {
        *value = r.slot_value()?;
    }
    for value in &mut dst.cooldowns[row(i, layout.cooldowns)] {
        *value = Tick(r.u64()?);
    }
    for value in &mut dst.waiting_ages[row(i, layout.waiting_ages)] {
        *value = r.u32()?;
    }
    Ok(())
}

const LEASES: u8 = 1 << 0;
const FEEDBACK: u8 = 1 << 1;
const EVENTS: u8 = 1 << 2;
const INVALIDATIONS: u8 = 1 << 3;
const EXT_MANDATORY: u8 = 1 << 4;
const PROPOSALS: u8 = 1 << 5;
const COMMITTED: u8 = 1 << 6;
const GROUPS: u8 = 1 << 7;
const ALL_ARRAYS: u8 = u8::MAX;
fn same_groups(a: &KrisixSnapshot<'_>, b: &KrisixSnapshot<'_>) -> bool {
    a.group_stride == b.group_stride
        && a.group_ids[..a.group_count] == b.group_ids[..b.group_count]
        && a.group_slots[..a.group_count * a.group_stride]
            == b.group_slots[..b.group_count * b.group_stride]
}

fn changed_arrays(base: &KrisixSnapshot<'_>, target: &KrisixSnapshot<'_>) -> u8 {
    let mut flags = 0;
    if !same_groups(base, target) {
        flags |= GROUPS;
    }
    if base.leases[..base.lease_count] != target.leases[..target.lease_count] {
        flags |= LEASES;
    }
    if base.pending_feedback[..base.pending_feedback_len]
        != target.pending_feedback[..target.pending_feedback_len]
    {
        flags |= FEEDBACK;
    }
    if base.pending_events[..base.pending_events_len]
        != target.pending_events[..target.pending_events_len]
    {
        flags |= EVENTS;
    }
    if base.pending_invalidations[..base.pending_invalidations_len]
        != target.pending_invalidations[..target.pending_invalidations_len]
    {
        flags |= INVALIDATIONS;
    }
    if base.pending_ext_mandatory[..base.pending_ext_mandatory_len]
        != target.pending_ext_mandatory[..target.pending_ext_mandatory_len]
    {
        flags |= EXT_MANDATORY;
    }
    if base.pending_external_proposals[..base.pending_external_proposals_len]
        != target.pending_external_proposals[..target.pending_external_proposals_len]
    {
        flags |= PROPOSALS;
    }
    if base.committed_events[..base.committed_events_len]
        != target.committed_events[..target.committed_events_len]
    {
        flags |= COMMITTED;
    }
    flags
}

fn write_arrays(
    snap: &KrisixSnapshot<'_>,
    flags: u8,
    w: &mut WireWriter<'_>,
) -> Result<(), WireError> {
    if flags & GROUPS != 0 {
        w.count(snap.group_stride)?;
        w.count(snap.group_count)?;
        for (i, id) in snap.group_ids[..snap.group_count].iter().enumerate() {
            w.u32(id.0)?;
            for &v in &snap.group_slots[row(i, snap.group_stride)] {
                w.slot_value(v)?;
            }
        }
    }
    if flags & LEASES != 0 {
        w.count(snap.lease_count)?;
        for i in 0..snap.lease_count {
            let l = snap.leases[i];
            w.u64(l.lease_id)?;
            w.u16(l.key.pool.0)?;
            match l.key.group {
                None => w.u8(0)?,
                Some(s) => {
                    w.u8(1)?;
                    w.u32(s.0)?;
                }
            }
            w.target(l.key.target)?;
            w.feedback_key(l.owner)?;
            w.u64(l.expires_at.0)?;
        }
    }
    if flags & FEEDBACK != 0 {
        w.count(snap.pending_feedback_len)?;
        for fb in &snap.pending_feedback[..snap.pending_feedback_len] {
            w.feedback_key(fb.key)?;
            w.u8(match fb.status {
                TaskStatus::Running => 0,
                TaskStatus::Success => 1,
                TaskStatus::Failure => 2,
            })?;
        }
    }
    if flags & EVENTS != 0 {
        w.count(snap.pending_events_len)?;
        for ev in &snap.pending_events[..snap.pending_events_len] {
            w.u64(ev.agent.0)?;
            w.u32(ev.event_code)?;
        }
    }
    if flags & INVALIDATIONS != 0 {
        w.count(snap.pending_invalidations_len)?;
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
    }
    if flags & EXT_MANDATORY != 0 {
        w.count(snap.pending_ext_mandatory_len)?;
        for item in &snap.pending_ext_mandatory[..snap.pending_ext_mandatory_len] {
            w.u64(item.agent.0)?;
            w.u32(item.tag)?;
        }
    }
    if flags & PROPOSALS != 0 {
        w.count(snap.pending_external_proposals_len)?;
        for prop in &snap.pending_external_proposals[..snap.pending_external_proposals_len] {
            w.proposal(*prop)?;
        }
    }
    if flags & COMMITTED != 0 {
        w.count(snap.committed_events_len)?;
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
    }
    Ok(())
}

fn read_array<T: Copy + Eq>(
    r: &mut WireReader<'_>,
    dst: &mut [T],
    base: Option<&[T]>,
    changed: bool,
    decode: impl Fn(&mut WireReader<'_>) -> Result<T, KrisixError>,
) -> Result<usize, KrisixError> {
    if !changed {
        let src = base.ok_or(WireError::InvalidFlags)?;
        dst.get_mut(..src.len())
            .ok_or(KrisixError::CapacityExceeded)?
            .copy_from_slice(src);
        return Ok(src.len());
    }
    let count = r.count()?;
    let values = dst.get_mut(..count).ok_or(KrisixError::CapacityExceeded)?;
    for value in values.iter_mut() {
        *value = decode(r)?;
    }
    if base.is_some_and(|src| src == values) {
        return Err(WireError::InvalidFlags.into());
    }
    Ok(count)
}

fn read_arrays(
    r: &mut WireReader<'_>,
    dst: &mut KrisixSnapshot<'_>,
    base: Option<&KrisixSnapshot<'_>>,
    flags: u8,
) -> Result<(), KrisixError> {
    let changed = flags & GROUPS != 0;
    let (stride, count) = if changed {
        (r.count()?, r.count()?)
    } else {
        let s = base.ok_or(WireError::InvalidFlags)?;
        (s.group_stride, s.group_count)
    };
    if stride > usize::from(u16::MAX) || base.is_some_and(|s| s.group_stride != stride) {
        return Err(WireError::InvalidFlags.into());
    }
    let len = stride.checked_mul(count).ok_or(WireError::Overflow)?;
    if count > dst.group_ids.len() || len > dst.group_slots.len() {
        return Err(KrisixError::CapacityExceeded);
    }
    dst.group_count = count;
    dst.group_stride = stride;
    if changed {
        for i in 0..count {
            let id = GroupId(r.u32()?);
            if i > 0 && dst.group_ids[i - 1] >= id {
                return Err(WireError::Unsorted.into());
            }
            dst.group_ids[i] = id;
            for v in &mut dst.group_slots[row(i, stride)] {
                *v = r.slot_value()?;
            }
        }
        if base.is_some_and(|s| same_groups(s, dst)) {
            return Err(WireError::InvalidFlags.into());
        }
    } else if let Some(s) = base {
        dst.group_ids[..count].copy_from_slice(&s.group_ids[..count]);
        dst.group_slots[..len].copy_from_slice(&s.group_slots[..len]);
    }
    dst.lease_count = read_array(
        r,
        &mut dst.leases,
        base.map(|s| &s.leases[..s.lease_count]),
        flags & LEASES != 0,
        |r| {
            let lease_id = r.u64()?;
            let pool = PoolId(r.u16()?);
            let group = match r.u8()? {
                0 => None,
                1 => Some(GroupId(r.u32()?)),
                _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
            };
            let target = r.target()?;
            let owner = r.feedback_key()?;
            let expires_at = Tick(r.u64()?);
            Ok(LeaseRecord {
                lease_id,
                key: LeaseKey {
                    pool,
                    group,
                    target,
                },
                owner,
                expires_at,
                active: true,
            })
        },
    )?;
    dst.pending_feedback_len = read_array(
        r,
        &mut dst.pending_feedback,
        base.map(|s| &s.pending_feedback[..s.pending_feedback_len]),
        flags & FEEDBACK != 0,
        |r| {
            let key = r.feedback_key()?;
            let status = match r.u8()? {
                0 => TaskStatus::Running,
                1 => TaskStatus::Success,
                2 => TaskStatus::Failure,
                _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
            };
            Ok(ActionFeedback { key, status })
        },
    )?;
    dst.pending_events_len = read_array(
        r,
        &mut dst.pending_events,
        base.map(|s| &s.pending_events[..s.pending_events_len]),
        flags & EVENTS != 0,
        |r| {
            Ok(AgentEvent {
                agent: AgentId(r.u64()?),
                event_code: r.u32()?,
            })
        },
    )?;
    dst.pending_invalidations_len = read_array(
        r,
        &mut dst.pending_invalidations,
        base.map(|s| &s.pending_invalidations[..s.pending_invalidations_len]),
        flags & INVALIDATIONS != 0,
        |r| {
            let agent = AgentId(r.u64()?);
            let channel = match r.u8()? {
                0 => None,
                1 => Some(ChannelId(r.u8()?)),
                _ => return Err(KrisixError::Wire(WireError::InvalidFlags)),
            };
            Ok(AgentInvalidation { agent, channel })
        },
    )?;
    dst.pending_ext_mandatory_len = read_array(
        r,
        &mut dst.pending_ext_mandatory,
        base.map(|s| &s.pending_ext_mandatory[..s.pending_ext_mandatory_len]),
        flags & EXT_MANDATORY != 0,
        |r| {
            Ok(ExtensionMandatoryItem {
                agent: AgentId(r.u64()?),
                tag: r.u32()?,
            })
        },
    )?;
    dst.pending_external_proposals_len = read_array(
        r,
        &mut dst.pending_external_proposals,
        base.map(|s| &s.pending_external_proposals[..s.pending_external_proposals_len]),
        flags & PROPOSALS != 0,
        |r| r.proposal(),
    )?;
    dst.committed_events_len = read_array(
        r,
        &mut dst.committed_events,
        base.map(|s| &s.committed_events[..s.committed_events_len]),
        flags & COMMITTED != 0,
        |r| {
            Ok(match r.u8()? {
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
            })
        },
    )?;
    Ok(())
}

fn write_snapshot(snap: &KrisixSnapshot<'_>, w: &mut WireWriter<'_>) -> Result<(), WireError> {
    if !snap.valid {
        return Err(WireError::InvalidFlags);
    }
    w.hash32(&snap.brain_hash)?;
    w.snapshot_digest(snap)?;
    write_limits(snap, w)?;
    w.u64(snap.min_next_tick.0)?;
    w.u64(snap.next_activation_id)?;
    w.u64(snap.next_execution_id)?;
    w.u64(snap.next_lease_id)?;
    w.u8(snap.num_channels)?;
    w.count(snap.transient_stride)?;
    w.count(snap.persistent_stride)?;
    w.count(snap.cooldown_stride)?;
    w.count(snap.waiting_age_stride)?;
    w.count(snap.agent_count)?;
    for i in 0..snap.agent_count {
        write_agent(agent_record(snap, i), w)?;
    }
    write_arrays(snap, ALL_ARRAYS, w)
}

/// Exact encoded byte length of a `SectionKind::CORE` checkpoint payload for `snap`.
pub fn snapshot_payload_len(snap: &KrisixSnapshot<'_>) -> Result<usize, WireError> {
    let mut w = WireWriter::sizing();
    write_snapshot(snap, &mut w)?;
    Ok(w.finish())
}

/// Encode a captured `KrisixSnapshot` into a `SectionKind::CORE` checkpoint payload (zero-alloc).
pub fn encode_snapshot_payload(
    snap: &KrisixSnapshot<'_>,
    dst: &mut [u8],
) -> Result<usize, WireError> {
    let mut w = WireWriter::writing(dst);
    write_snapshot(snap, &mut w)?;
    Ok(w.finish())
}

/// Encode a standalone single-section `KRISIXCP` envelope for Core `snap` (zero-alloc).
pub fn encode_core_checkpoint<'a>(
    slot: &KrisixSnapshot<'_>,
    out: &'a mut [u8],
) -> Result<&'a [u8], WireError> {
    let mut writer = SectionWriter::new(out, KRISIXCP_MAGIC, 1)?;
    writer.push_with(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |dst| encode_snapshot_payload(slot, dst),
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
    dst.canonical_digest = None;
    let mut r = WireReader::new(payload);

    let brain_hash = r.hash32()?;
    let canonical_digest = r.hash32()?;
    let (max_leases, mandatory) = read_limits(&mut r)?;
    let min_next_tick = Tick(r.u64()?);
    let next_activation_id = r.u64()?;
    let next_execution_id = r.u64()?;
    let next_lease_id = r.u64()?;
    let layout = AgentLayout {
        channels: r.u8()?,
        transient: r.count()?,
        persistent: r.count()?,
        cooldowns: r.count()?,
        waiting_ages: r.count()?,
    };
    let agent_count = r.count()?;
    if !layout.matches_slot(dst) || agent_count > layout.capacity(dst) {
        return Err(KrisixError::CapacityExceeded);
    }
    for i in 0..agent_count {
        let id = AgentId(r.u64()?);
        read_agent(&mut r, id, dst, i, layout)?;
    }
    read_arrays(&mut r, dst, None, ALL_ARRAYS)?;
    r.finish()?;

    dst.brain_hash = brain_hash;
    dst.max_leases = max_leases;
    dst.mandatory = mandatory;
    dst.canonical_digest = Some(canonical_digest);
    dst.min_next_tick = min_next_tick;
    dst.next_activation_id = next_activation_id;
    dst.next_execution_id = next_execution_id;
    dst.next_lease_id = next_lease_id;
    layout.bind(dst);
    dst.agent_count = agent_count;

    dst.valid = true;
    Ok(())
}

/// Parse a `KRISIXCP` envelope and decode its required `SectionKind::CORE` checkpoint payload.
pub fn decode_core_checkpoint_into(
    bytes: &[u8],
    limits: &WireLimits,
    dst: &mut KrisixSnapshot<'_>,
) -> Result<(), KrisixError> {
    dst.valid = false;
    dst.canonical_digest = None;
    let view = EnvelopeView::parse_with_limits(bytes, limits)?;
    if view.header().magic != KRISIXCP_MAGIC {
        return Err(KrisixError::Wire(WireError::InvalidMagic));
    }
    let (entry, payload) = view
        .section_entry(SectionKind::CORE)
        .ok_or(WireError::MissingSection(SectionKind::CORE))?;
    if entry.schema_version != CORE_SCHEMA_VERSION {
        return Err(KrisixError::Wire(WireError::UnknownRequired(
            SectionKind::CORE,
        )));
    }
    decode_snapshot_payload_into(payload, dst)
}

/// Encode a raw Core brain section payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_brain_payload_owned(brain: &CompiledBrain<'_>) -> Result<Vec<u8>, WireError> {
    let payload_len = brain_payload_len(brain)?;
    let mut buf = alloc::vec![0u8; payload_len];
    let written = encode_brain_payload(brain, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

/// Encode a single-section `KRISIXBN` brain envelope into a freshly allocated `Vec<u8>`.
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

/// Encode a single-section `KRISIXCP` core checkpoint envelope into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_core_checkpoint_owned(snap: &KrisixSnapshot<'_>) -> Result<Vec<u8>, KrisixError> {
    let payload_len = snapshot_payload_len(snap)?;
    let total = SectionWriter::envelope_len(1, payload_len)?;
    let mut buf = alloc::vec![0u8; total];
    encode_core_checkpoint(snap, &mut buf)?;
    Ok(buf)
}

/// Encode a raw Core snapshot section payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_snapshot_payload_owned(snap: &KrisixSnapshot<'_>) -> Result<Vec<u8>, KrisixError> {
    let payload_len = snapshot_payload_len(snap)?;
    let mut buf = alloc::vec![0u8; payload_len];
    let written = encode_snapshot_payload(snap, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

// =========================================================================
// KRISIXDL — Core incremental checkpoints
// =========================================================================

fn validate_delta_snapshot(s: &KrisixSnapshot<'_>) -> Result<(), WireError> {
    if !s.valid
        || s.agent_count > AgentLayout::of(s).capacity(s)
        || s.group_stride > usize::from(u16::MAX)
        || s.group_count > s.group_ids.len()
        || s.group_count
            .checked_mul(s.group_stride)
            .is_none_or(|n| n > s.group_slots.len())
    {
        return Err(WireError::InvalidFlags);
    }
    if !s.agents[..s.agent_count].is_sorted_by(|a, b| a.id < b.id)
        || !s.group_ids[..s.group_count].is_sorted_by(|a, b| a < b)
    {
        return Err(WireError::Unsorted);
    }
    Ok(())
}

// Backfill the count so each sparse list needs only one linear walk.
fn write_counted(
    w: &mut WireWriter<'_>,
    emit: impl FnOnce(&mut WireWriter<'_>) -> Result<usize, WireError>,
) -> Result<(), WireError> {
    let start = w.pos();
    w.u32(0)?;
    let count = u32::try_from(emit(w)?).map_err(|_| WireError::Overflow)?;
    w.backfill_u32(start, count);
    Ok(())
}

fn write_core_delta(
    base: &KrisixSnapshot<'_>,
    target: &KrisixSnapshot<'_>,
    w: &mut WireWriter<'_>,
) -> Result<(), WireError> {
    validate_delta_snapshot(base)?;
    validate_delta_snapshot(target)?;
    let old = &base.agents[..base.agent_count];
    let new = &target.agents[..target.agent_count];
    if base.brain_hash != target.brain_hash
        || base.group_stride != target.group_stride
        || AgentLayout::of(base) != AgentLayout::of(target)
    {
        return Err(WireError::InvalidFlags);
    }
    w.hash32(&base.brain_hash)?;
    w.snapshot_digest(base)?;
    w.snapshot_digest(target)?;
    w.u8(target.num_channels)?;
    w.count(target.cooldown_stride)?;
    w.count(target.transient_stride)?;
    w.count(target.persistent_stride)?;
    w.count(target.waiting_age_stride)?;
    w.u64(target.min_next_tick.0)?;
    w.u64(target.next_activation_id)?;
    w.u64(target.next_execution_id)?;
    w.u64(target.next_lease_id)?;
    write_limits(target, w)?;
    let flags = changed_arrays(base, target);
    w.u8(flags)?;

    write_counted(w, |w| {
        let mut j = 0;
        let mut removed = 0;
        for a in old {
            while j < new.len() && new[j].id < a.id {
                j += 1;
            }
            if j == new.len() || new[j].id != a.id {
                w.u64(a.id.0)?;
                removed += 1;
            }
        }
        Ok(removed)
    })?;
    write_counted(w, |w| {
        let mut i = 0;
        let mut upserted = 0;
        for (j, a) in new.iter().enumerate() {
            while i < old.len() && old[i].id < a.id {
                i += 1;
            }
            let record = agent_record(target, j);
            if i == old.len() || old[i].id != a.id || agent_record(base, i) != record {
                write_agent(record, w)?;
                upserted += 1;
            }
        }
        Ok(upserted)
    })?;
    write_arrays(target, flags, w)
}

/// Exact byte length of the Core delta payload, with the same checks as [encode_core_delta].
pub fn core_delta_len(
    base: &KrisixSnapshot<'_>,
    target: &KrisixSnapshot<'_>,
) -> Result<usize, WireError> {
    let mut w = WireWriter::sizing();
    write_core_delta(base, target, &mut w)?;
    Ok(w.finish())
}

/// Encode a sparse `KRISIXDL` Core payload into caller storage.
pub fn encode_core_delta(
    base: &KrisixSnapshot<'_>,
    target: &KrisixSnapshot<'_>,
    out: &mut [u8],
) -> Result<usize, WireError> {
    let mut w = WireWriter::writing(out);
    write_core_delta(base, target, &mut w)?;
    Ok(w.finish())
}

fn copy_agent(src: AgentRecord<'_>, dst: &mut KrisixSnapshot<'_>, i: usize) {
    dst.agents[i] = src.header;
    let channels = &mut dst.channels[row(i, usize::from(dst.num_channels))];
    channels.copy_from_slice(src.channels);
    for exec in channels.iter_mut().flatten() {
        exec.lease_slots = [NO_LEASE_SLOT; 2];
    }
    dst.transient_slots[row(i, dst.transient_stride)].copy_from_slice(src.transient);
    dst.persistent_slots[row(i, dst.persistent_stride)].copy_from_slice(src.persistent);
    dst.cooldowns[row(i, dst.cooldown_stride)].copy_from_slice(src.cooldowns);
    dst.waiting_ages[row(i, dst.waiting_age_stride)].copy_from_slice(src.waiting_ages);
}

fn merge_agents(
    base: &KrisixSnapshot<'_>,
    r: &mut WireReader<'_>,
    dst: &mut KrisixSnapshot<'_>,
) -> Result<(), KrisixError> {
    let layout = AgentLayout::of(base);
    let old = &base.agents[..base.agent_count];
    let count = r.count()?;
    if count > old.len() {
        return Err(WireError::InvalidFlags.into());
    }
    let bytes = r.bytes(count.checked_mul(8).ok_or(WireError::Overflow)?)?;
    let mut removed = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| AgentId(u64::from_le_bytes(*b)))
        .peekable();
    let upserts = r.count()?;
    let capacity = layout.capacity(dst);
    if upserts.max(old.len() - count) > capacity {
        return Err(KrisixError::CapacityExceeded);
    }
    let mut i = 0;
    let mut n = 0;
    let mut previous = None;
    // A final pass without an upsert drains the remaining base rows, including u64::MAX.
    for j in 0..=upserts {
        let next = if j < upserts {
            Some(AgentId(r.u64()?))
        } else {
            None
        };
        while i < old.len() && next.is_none_or(|id| old[i].id < id) {
            if removed.next_if_eq(&old[i].id).is_none() {
                if n >= capacity {
                    return Err(KrisixError::CapacityExceeded);
                }
                copy_agent(agent_record(base, i), dst, n);
                n += 1;
            }
            i += 1;
        }
        let Some(id) = next else { break };
        if previous.is_some_and(|prev| id <= prev) {
            return Err(WireError::Unsorted.into());
        }
        previous = Some(id);
        if n >= capacity {
            return Err(KrisixError::CapacityExceeded);
        }
        read_agent(r, id, dst, n, layout)?;
        if i < old.len() && old[i].id == id {
            if agent_record(base, i) == agent_record(dst, n) {
                return Err(WireError::InvalidFlags.into());
            }
            i += 1;
        }
        n += 1;
    }
    // Only untouched base rows consume removals, in strict ID order. Any leftover
    // implies a duplicate, out-of-order, absent or simultaneously upserted ID.
    if removed.next().is_some() {
        return Err(WireError::InvalidFlags.into());
    }
    dst.agent_count = n;
    Ok(())
}

fn read_core_delta(
    base: &KrisixSnapshot<'_>,
    r: &mut WireReader<'_>,
    dst: &mut KrisixSnapshot<'_>,
) -> Result<(), KrisixError> {
    validate_delta_snapshot(base)?;
    let brain_hash = r.hash32()?;
    let base_digest = r.hash32()?;
    let target_digest = r.hash32()?;
    let layout = AgentLayout {
        channels: r.u8()?,
        cooldowns: r.count()?,
        transient: r.count()?,
        persistent: r.count()?,
        waiting_ages: r.count()?,
    };
    if brain_hash != base.brain_hash
        || base_digest != base.wire_digest()
        || layout != AgentLayout::of(base)
    {
        return Err(WireError::InvalidFlags.into());
    }
    if !layout.matches_slot(dst) {
        return Err(KrisixError::CapacityExceeded);
    }
    dst.min_next_tick = Tick(r.u64()?);
    dst.next_activation_id = r.u64()?;
    dst.next_execution_id = r.u64()?;
    dst.next_lease_id = r.u64()?;
    (dst.max_leases, dst.mandatory) = read_limits(r)?;
    let flags = r.u8()?;
    layout.bind(dst);
    merge_agents(base, r, dst)?;
    read_arrays(r, dst, Some(base), flags)?;
    r.finish()?;
    dst.brain_hash = brain_hash;
    dst.canonical_digest = Some(target_digest);

    dst.valid = true;
    Ok(())
}

/// Merge a Core delta into a preallocated slot. Insufficient storage returns
/// [KrisixError::CapacityExceeded]. Malformed payloads return [KrisixError::Wire].
/// Any failure invalidates `dst`.
/// [crate::pipeline::Kernel::prepare_restore] verifies the reconstructed target digest.
pub fn apply_core_delta_into(
    base: &KrisixSnapshot<'_>,
    payload: &[u8],
    dst: &mut KrisixSnapshot<'_>,
) -> Result<(), KrisixError> {
    dst.valid = false;
    dst.canonical_digest = None;
    read_core_delta(base, &mut WireReader::new(payload), dst).map_err(|error| match error {
        KrisixError::InvalidInput => WireError::InvalidFlags.into(),
        other => other,
    })
}

/// Encode one required Core section directly into a `KRISIXDL` envelope.
pub fn encode_core_delta_envelope(
    base: &KrisixSnapshot<'_>,
    target: &KrisixSnapshot<'_>,
    out: &mut [u8],
) -> Result<usize, WireError> {
    let mut writer = SectionWriter::new(out, KRISIXDL_MAGIC, 1)?;
    writer.push_with(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        |buf| encode_core_delta(base, target, buf),
    )?;
    Ok(writer.finish()?.len())
}

/// Validate a `KRISIXDL` envelope and apply its required Core delta into `dst`.
pub fn apply_core_delta_envelope_into(
    base: &KrisixSnapshot<'_>,
    envelope: &[u8],
    limits: &WireLimits,
    dst: &mut KrisixSnapshot<'_>,
) -> Result<(), WireError> {
    dst.valid = false;
    dst.canonical_digest = None;
    let view = EnvelopeView::parse_with_limits(envelope, limits)?;
    if view.header().magic != KRISIXDL_MAGIC {
        return Err(WireError::InvalidMagic);
    }
    let (entry, payload) = view
        .section_entry(SectionKind::CORE)
        .ok_or(WireError::MissingSection(SectionKind::CORE))?;
    if entry.schema_version != CORE_SCHEMA_VERSION {
        return Err(WireError::UnknownRequired(SectionKind::CORE));
    }
    // Preserve the framing helper's WireError API. The payload API distinguishes capacity.
    apply_core_delta_into(base, payload, dst).map_err(|error| match error {
        KrisixError::Wire(e) => e,
        KrisixError::CapacityExceeded => WireError::OutOfBounds,
        _ => WireError::InvalidFlags,
    })
}

/// Encode a raw `KRISIXDL` Core delta section payload into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_core_delta_owned(
    base: &KrisixSnapshot<'_>,
    target: &KrisixSnapshot<'_>,
) -> Result<Vec<u8>, WireError> {
    let payload_len = core_delta_len(base, target)?;
    let mut buf = alloc::vec![0u8; payload_len];
    let written = encode_core_delta(base, target, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}

/// Encode a single-section `KRISIXDL` Core delta envelope into a freshly allocated `Vec<u8>`.
#[cfg(feature = "alloc")]
pub fn encode_core_delta_envelope_owned(
    base: &KrisixSnapshot<'_>,
    target: &KrisixSnapshot<'_>,
) -> Result<Vec<u8>, WireError> {
    let payload_len = core_delta_len(base, target)?;
    let total = SectionWriter::envelope_len(1, payload_len)?;
    let mut buf = alloc::vec![0u8; total];
    let written = encode_core_delta_envelope(base, target, &mut buf)?;
    buf.truncate(written);
    Ok(buf)
}
