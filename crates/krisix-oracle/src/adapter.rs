//! Test adapter translating production `krisix` state and `WorldView` into `m1_ref` types.
//!
//! Kept strictly separate from `reference.rs` and `m1_ref.rs` so the independent
//! scalar specifications never import `krisix` or `verim`.

use std::collections::BTreeMap;

use krisix::{
    brain::{
        ActionDeliveryPolicy, Aggregation, CompareOp, CompiledBrain, CompletionMatch, InputSource,
        QuotaKeying, ResponseCurve, SlotKey, SlotValue, SlotWriteOp, TransitionTrigger,
        UnavailableProbePolicy,
    },
    error::KrisixError,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, ScopeId, SlotId, TargetKey},
    intent::{EffectDelivery, EffectId, ExitReason, IntentEvent, UnhandledCompletionPolicy},
    pipeline::Kernel,
    score::NormalizedScore,
    tick::Tick,
    world::{Candidate, CandidateBatch, ProbeResult, SpatialProbe, WorldView},
};

use crate::m1_ref::{
    RefAction, RefAgg, RefBrain, RefCmpOp, RefCommittedState, RefConsideration, RefCurve,
    RefDeliveryPolicy, RefEffectDelivery, RefExitReason, RefInputSource, RefIntentEvent, RefLease,
    RefPool, RefScope, RefSlotVal, RefSlotWrite, RefSlotWriteOp, RefTarget, RefTransition,
    RefTrigger, RefUnhandledPolicy, RefWorld,
};

/// Simple deterministic SplitMix64 generator for seeded model checking.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Seed a new generator.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Generate the next `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generate a canonical unit score in `[0.0, 1.0]` quantized to 1/1024 steps.
    pub fn next_score(&mut self) -> f32 {
        ((self.next_u64() % 1025) as f32) / 1024.0
    }

    /// Generate a uniform `usize` in `0..bound`.
    pub fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
}

/// Map-backed frozen `WorldView` usable with both `Kernel` and `RefKernel`.
#[derive(Debug, Default, Clone)]
pub struct MapWorld {
    /// Frozen normalized inputs `(agent, target, input) -> NormalizedScore`.
    pub inputs: BTreeMap<(AgentId, TargetKey, InputKey), NormalizedScore>,
    /// Frozen candidate lists `(agent, action) -> Vec<Candidate>`.
    pub candidates: BTreeMap<(AgentId, ActionId), Vec<Candidate>>,
    /// Frozen spatial probes `(agent, target, probe_kind) -> NormalizedScore`.
    pub probes: BTreeMap<(AgentId, TargetKey, u16), NormalizedScore>,
}

impl MapWorld {
    /// Insert one frozen input score.
    pub fn set_input(&mut self, agent: AgentId, target: TargetKey, input: InputKey, value: f32) {
        self.inputs.insert(
            (agent, target, input),
            NormalizedScore::try_new(value).unwrap(),
        );
    }

    /// Set candidate targets for `(agent, action)`.
    pub fn set_candidates(&mut self, agent: AgentId, action: ActionId, targets: &[TargetKey]) {
        self.candidates.insert(
            (agent, action),
            targets.iter().map(|&target| Candidate { target }).collect(),
        );
    }

    /// Insert one spatial probe sample.
    pub fn set_probe(&mut self, agent: AgentId, target: TargetKey, kind: u16, value: f32) {
        self.probes.insert(
            (agent, target, kind),
            NormalizedScore::try_new(value).unwrap(),
        );
    }

    /// Project this frozen world into the independent `RefWorld`.
    pub fn to_ref_world(&self) -> RefWorld {
        let mut rw = RefWorld::default();
        for (&(a, t, k), &s) in &self.inputs {
            rw.inputs.insert((a.0, to_ref_target(t), k.0), s.get());
        }
        for (&(a, act), list) in &self.candidates {
            rw.candidates.insert(
                (a.0, act.0),
                list.iter().map(|c| to_ref_target(c.target)).collect(),
            );
        }
        for (&(a, t, kind), &s) in &self.probes {
            rw.probes.insert((a.0, to_ref_target(t), kind), s.get());
        }
        rw
    }
}

impl WorldView for MapWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        self.inputs
            .get(&(agent, target, input))
            .copied()
            .ok_or(KrisixError::InvalidInput)
    }

    fn gather_candidates(&self, agent: AgentId, action: ActionId) -> CandidateBatch<'_> {
        match self.candidates.get(&(agent, action)) {
            Some(list) => CandidateBatch(list.as_slice()),
            None => CandidateBatch::default(),
        }
    }

    fn spatial_probe(&self, probe: SpatialProbe) -> ProbeResult {
        match self
            .probes
            .get(&(probe.agent, probe.target, probe.kind.0))
            .copied()
        {
            Some(s) => ProbeResult::Sample(s),
            None => ProbeResult::Unavailable,
        }
    }
}

/// Convert `TargetKey` to `RefTarget`.
pub fn to_ref_target(t: TargetKey) -> RefTarget {
    match t {
        TargetKey::None => RefTarget::None,
        TargetKey::Entity(id) => RefTarget::Entity(id),
        TargetKey::Cell(CellKey {
            chunk_x,
            chunk_y,
            floor,
            local_x,
            local_y,
        }) => RefTarget::Cell(chunk_x, chunk_y, floor, local_x, local_y),
        TargetKey::Slot(SlotId(id)) => RefTarget::Slot(id),
        TargetKey::Positioned {
            chunk_x,
            chunk_y,
            floor,
            local_x,
            local_y,
            entity,
        } => RefTarget::Positioned(chunk_x, chunk_y, floor, local_x, local_y, entity),
    }
}

/// Convert `SlotValue` to `RefSlotVal`.
pub fn to_ref_slot_val(v: SlotValue) -> RefSlotVal {
    match v {
        SlotValue::Bool(b) => RefSlotVal::Bool(b),
        SlotValue::Int(i) => RefSlotVal::Int(i),
        SlotValue::Score(s) => RefSlotVal::Score(s.to_bits()),
        SlotValue::Target(t) => RefSlotVal::Target(to_ref_target(t)),
    }
}

fn slot_parts(key: SlotKey) -> (u8, u16) {
    match key {
        SlotKey::Persistent(i) => (1, i),
        SlotKey::Group(i) => (2, i),
        SlotKey::Transient(i) => (0, i),
    }
}
fn ref_pool(p: &krisix::brain::QuotaPoolDef) -> RefPool {
    use QuotaKeying::*;
    RefPool {
        id: p.id.0,
        capacity: p.capacity,
        by_group: matches!(
            p.keying,
            ByGroup | ByGroupAndSlot | ByGroupAndTarget | ByGroupAndVantageCell
        ),
        by_target: !matches!(p.keying, Global | ByGroup),
        vantage: matches!(p.keying, ByVantageCell | ByGroupAndVantageCell),
        slots_only: matches!(p.keying, ByTargetSlot | ByGroupAndSlot),
    }
}
/// Translate a bound [CompiledBrain] into the independent [RefBrain] specification.
pub fn to_ref_brain(brain: &CompiledBrain<'_>) -> RefBrain {
    let lut = brain.lut_table();
    let actions = brain
        .actions()
        .iter()
        .map(|a| {
            let cons = a
                .considerations
                .slice(brain.considerations())
                .unwrap()
                .iter()
                .map(|c| RefConsideration {
                    source: match c.source {
                        InputSource::Slot { key } => {
                            let (p, i) = slot_parts(key);
                            RefInputSource::Slot(p, i)
                        }
                        InputSource::Agent(k) => RefInputSource::Agent(k.0),
                        InputSource::TargetPaired(k) => RefInputSource::TargetPaired(k.0),
                        InputSource::SpatialProbe {
                            kind,
                            on_unavailable,
                        } => RefInputSource::SpatialProbe {
                            kind: kind.0,
                            fallback: match on_unavailable {
                                UnavailableProbePolicy::RejectCandidate => None,
                                UnavailableProbePolicy::Fallback(s) => Some(s.get()),
                            },
                        },
                    },
                    domain_min: c.domain_min.get(),
                    domain_max: c.domain_max.get(),
                    curve: match c.curve {
                        ResponseCurve::Linear { y0, y1 } => RefCurve::Linear {
                            y0: y0.get(),
                            y1: y1.get(),
                        },
                        ResponseCurve::Step {
                            threshold,
                            below,
                            above,
                        } => RefCurve::Step {
                            threshold: threshold.get(),
                            below: below.get(),
                            above: above.get(),
                        },
                        ResponseCurve::Smoothstep { y0, y1 } => RefCurve::Smoothstep {
                            y0: y0.get(),
                            y1: y1.get(),
                        },
                        ResponseCurve::Polynomial { exponent, y0, y1 } => RefCurve::Polynomial {
                            exponent,
                            y0: y0.get(),
                            y1: y1.get(),
                        },
                        ResponseCurve::RationalSigmoid { k, y0, y1 } => RefCurve::RationalSigmoid {
                            k,
                            y0: y0.get(),
                            y1: y1.get(),
                        },
                        ResponseCurve::BakedLut { offset, len } => {
                            let base = offset as usize;
                            let end = base + usize::from(len);
                            RefCurve::BakedLut(lut[base..end].iter().map(|s| s.get()).collect())
                        }
                    },
                })
                .collect();
            RefAction {
                id: a.id.0,
                channel: a.channel.0,
                priority: a.priority,
                resources: a.resources.0,
                targeted: a.targeted,
                aggregation: match a.aggregation {
                    Aggregation::Product => RefAgg::Product,
                    Aggregation::CompensatedProduct => RefAgg::CompensatedProduct,
                    Aggregation::Minimum => RefAgg::Minimum,
                },
                weight: a.weight.get(),
                hysteresis_mul: a.hysteresis_multiplier.get(),
                hysteresis_add: a.hysteresis_additive.get(),
                considerations: cons,
                min_commit: a.min_commit_ticks.0,
                cooldown: a.cooldown_ticks.0,
                max_duration: a.max_duration_ticks.map(|d| d.0),
                quota_pools: [a.quota_bindings.first(), a.quota_bindings.second()]
                    .map(|p| p.map(|id| id.0)),
                cooldown_group: a.cooldown_group.map(|g| g.0),
                quota_lease_ticks: a.quota_lease_ticks.0,
                delivery: match a.delivery {
                    ActionDeliveryPolicy::Continuous => RefDeliveryPolicy::Continuous,
                    ActionDeliveryPolicy::DeduplicatedEdge => RefDeliveryPolicy::DeduplicatedEdge,
                    ActionDeliveryPolicy::DeferredUntilSettlement => {
                        RefDeliveryPolicy::DeferredUntilSettlement
                    }
                },
            }
        })
        .collect();

    let scopes = brain
        .scopes()
        .iter()
        .map(|s| {
            let acts = s
                .actions
                .slice(brain.scope_actions())
                .unwrap()
                .iter()
                .map(|a| a.0)
                .collect();
            let trs = s
                .transitions
                .slice(brain.transitions())
                .unwrap()
                .iter()
                .map(|tr| {
                    let writes = tr
                        .slot_writes
                        .slice(brain.slot_writes())
                        .unwrap()
                        .iter()
                        .map(|w| RefSlotWrite {
                            persistent: slot_parts(w.key).0 == 1,
                            index: slot_parts(w.key).1,
                            op: match w.op {
                                SlotWriteOp::Set(v) => RefSlotWriteOp::Set(to_ref_slot_val(v)),
                                SlotWriteOp::AddInt(d) => RefSlotWriteOp::AddInt(d),
                            },
                        })
                        .collect();
                    RefTransition {
                        from: tr.from.0,
                        to: tr.to.0,
                        tier: tr.tier,
                        priority: tr.priority,
                        declaration_order: tr.declaration_order,
                        trigger: match tr.trigger {
                            TransitionTrigger::OnCompletion {
                                channel,
                                action,
                                status,
                            } => RefTrigger::OnCompletion {
                                channel: channel.0,
                                action: action.map(|a| a.0),
                                match_kind: match status {
                                    CompletionMatch::Success => 0,
                                    CompletionMatch::Failure => 1,
                                    CompletionMatch::AnyTerminal => 2,
                                },
                            },
                            TransitionTrigger::OnEvent(c) => RefTrigger::OnEvent(c),
                            TransitionTrigger::OnInputThreshold {
                                input,
                                op,
                                threshold,
                            } => RefTrigger::OnInputThreshold {
                                input: input.0,
                                op: match op {
                                    CompareOp::Lt => RefCmpOp::Lt,
                                    CompareOp::Le => RefCmpOp::Le,
                                    CompareOp::Gt => RefCmpOp::Gt,
                                    CompareOp::Ge => RefCmpOp::Ge,
                                },
                                threshold: threshold.get(),
                            },
                            TransitionTrigger::OnSlotEquals { key, expected } => {
                                RefTrigger::OnSlotEquals {
                                    kind: slot_parts(key).0,
                                    index: slot_parts(key).1,
                                    expected: to_ref_slot_val(expected),
                                }
                            }
                            TransitionTrigger::OnSlotCompare { key, op, expected } => {
                                let (p, i) = slot_parts(key);
                                RefTrigger::OnSlotCompare(
                                    p,
                                    i,
                                    match op {
                                        CompareOp::Lt => RefCmpOp::Lt,
                                        CompareOp::Le => RefCmpOp::Le,
                                        CompareOp::Gt => RefCmpOp::Gt,
                                        CompareOp::Ge => RefCmpOp::Ge,
                                    },
                                    to_ref_slot_val(expected),
                                )
                            }
                            TransitionTrigger::Always => RefTrigger::Always,
                        },
                        writes,
                    }
                })
                .collect();
            RefScope {
                id: s.id.0,
                parent: s.parent.map(|p| p.0),
                depth: s.depth,
                actions: acts,
                transitions: trs,
                unhandled: match s.unhandled_completion {
                    UnhandledCompletionPolicy::Stay => RefUnhandledPolicy::Stay,
                    UnhandledCompletionPolicy::FailScope => RefUnhandledPolicy::FailScope,
                    UnhandledCompletionPolicy::Fault => RefUnhandledPolicy::Fault,
                },
                failure_target: s.failure_target.map(|f| f.0),
            }
        })
        .collect();

    RefBrain {
        num_channels: brain.num_channels(),
        root_scope: brain.root_scope().0,
        default_cadence: brain.default_cadence_period(),
        scopes,
        actions,
        transient_inits: brain
            .transient_slots()
            .iter()
            .map(|d| to_ref_slot_val(d.initial))
            .collect(),
        group_inits: brain
            .group_slots()
            .iter()
            .map(|d| to_ref_slot_val(d.initial))
            .collect(),
        persistent_inits: brain
            .persistent_slots()
            .iter()
            .map(|d| to_ref_slot_val(d.initial))
            .collect(),
        pools: brain.quota_pools().iter().map(ref_pool).collect(),
    }
}

/// Extract comparable committed state from a live production [Kernel].
pub fn extract_kernel_state(
    kernel: &Kernel<'_, '_>,
    agent_ids: &[AgentId],
    stale_feedback: u32,
) -> RefCommittedState {
    let mut agents = BTreeMap::new();
    let num_ch = kernel.brain().num_channels();
    for &id in agent_ids {
        let Some((scope, act)) = kernel.agent_scope(id) else {
            continue;
        };
        let sleeping = kernel.is_agent_sleeping(id).unwrap();
        let mut ch = Vec::with_capacity(usize::from(num_ch));
        for c in 0..num_ch {
            let slot = kernel
                .active_execution(id, ChannelId(c))
                .map(|e| (e.action.0, to_ref_target(e.target), e.execution_id.0));
            ch.push(slot);
        }
        agents.insert(id.0, (scope.0, act.0, sleeping, ch));
    }

    let mut leases = BTreeMap::new();
    for lease in kernel.active_leases() {
        let owner = lease.owner;
        let exec = kernel
            .active_execution(owner.agent, owner.channel)
            .expect("orphan lease");
        assert!(exec.lease_ids.contains(&lease.lease_id));
        assert_eq!(exec.activation_id, owner.activation);
        assert_eq!(exec.execution_id, owner.execution);
        let record = RefLease {
            lease_id: lease.lease_id,
            key: (
                lease.key.pool.0,
                lease.key.group.map(|g| g.0),
                to_ref_target(lease.key.target),
            ),
            owner: (
                owner.agent.0,
                owner.activation.0,
                owner.channel.0,
                owner.execution.0,
            ),
            expires_at: lease.expires_at.0,
        };
        assert!(leases.insert(record.lease_id, record).is_none());
    }
    for id in kernel.live_agent_ids() {
        for c in 0..num_ch {
            let Some(exec) = kernel.active_execution(id, ChannelId(c)) else {
                continue;
            };
            let bindings = kernel.brain().actions()[usize::from(exec.action.0)].quota_bindings;
            assert!(exec.lease_ids[bindings.len()..].iter().all(|&id| id == 0));
            for (j, pool) in bindings.iter().enumerate() {
                let expected = ref_pool(&kernel.brain().quota_pools()[usize::from(pool.0)])
                    .partition(
                        kernel.agent_group(id).unwrap().0,
                        to_ref_target(exec.target),
                    )
                    .unwrap();
                let lease = &leases[&exec.lease_ids[j]];
                assert_eq!(
                    lease.owner,
                    (id.0, exec.activation_id.0, c, exec.execution_id.0)
                );
                assert_eq!(lease.key, expected);
            }
        }
    }
    RefCommittedState {
        agents,
        leases,
        stale_feedback,
        committed_events: Vec::new(),
    }
}

/// Convert a `RefTarget` back into a production [TargetKey] for `EffectId` verification.
pub fn from_ref_target(t: RefTarget) -> TargetKey {
    match t {
        RefTarget::None => TargetKey::None,
        RefTarget::Entity(id) => TargetKey::Entity(id),
        RefTarget::Cell(chunk_x, chunk_y, floor, local_x, local_y) => TargetKey::Cell(CellKey {
            chunk_x,
            chunk_y,
            floor,
            local_x,
            local_y,
        }),
        RefTarget::Slot(id) => TargetKey::Slot(SlotId(id)),
        RefTarget::Positioned(chunk_x, chunk_y, floor, local_x, local_y, entity) => {
            TargetKey::Positioned {
                chunk_x,
                chunk_y,
                floor,
                local_x,
                local_y,
                entity,
            }
        }
    }
}

/// Assert that production [Kernel::committed_events] matches independent [RefIntentEvent]s
/// including exact event order, exit reasons, and `EffectDelivery` (`EffectId` included).
pub fn assert_committed_events_match(
    kernel: &Kernel<'_, '_>,
    expected: &[RefIntentEvent],
    context: &str,
) {
    let actual = kernel.committed_events();
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: committed_events length mismatch (actual={actual:?}, expected={expected:?})"
    );
    for (idx, (act, exp)) in actual.iter().zip(expected.iter()).enumerate() {
        match (*act, *exp) {
            (
                IntentEvent::Exit(key, reason),
                RefIntentEvent::Exit {
                    agent,
                    activation,
                    channel,
                    execution,
                    reason: exp_reason,
                },
            ) => {
                assert_eq!(
                    (
                        key.agent.0,
                        key.activation.0,
                        key.channel.0,
                        key.execution.0
                    ),
                    (agent, activation, channel, execution),
                    "{context}: event[{idx}] exit key mismatch"
                );
                let act_ref_reason = match reason {
                    ExitReason::Success => RefExitReason::Success,
                    ExitReason::Failure => RefExitReason::Failure,
                    ExitReason::Preempted => RefExitReason::Preempted,
                    ExitReason::Invalidated => RefExitReason::Invalidated,
                };
                assert_eq!(
                    act_ref_reason, exp_reason,
                    "{context}: event[{idx}] exit reason mismatch"
                );
            }
            (
                IntentEvent::Enter(slot, delivery),
                RefIntentEvent::Enter {
                    agent,
                    activation,
                    channel,
                    execution,
                    action,
                    target,
                    resources,
                    delivery: exp_delivery,
                },
            ) => {
                assert_eq!(
                    (
                        slot.key.agent.0,
                        slot.key.activation.0,
                        slot.key.channel.0,
                        slot.key.execution.0,
                        slot.action.0,
                        to_ref_target(slot.target),
                        slot.resources.0,
                    ),
                    (
                        agent, activation, channel, execution, action, target, resources
                    ),
                    "{context}: event[{idx}] enter slot mismatch"
                );
                match (delivery, exp_delivery) {
                    (EffectDelivery::Continuous, RefEffectDelivery::Continuous)
                    | (
                        EffectDelivery::DeferredUntilSettlement,
                        RefEffectDelivery::DeferredUntilSettlement,
                    ) => {}
                    (
                        EffectDelivery::DeduplicatedEdge { effect_id },
                        RefEffectDelivery::DeduplicatedEdge {
                            origin_tick,
                            scope,
                            edge_ordinal,
                        },
                    ) => {
                        let expected_id = EffectId::from_edge(
                            Tick(origin_tick),
                            AgentId(agent),
                            ScopeId(scope),
                            ActionId(action),
                            from_ref_target(target),
                            edge_ordinal,
                        );
                        assert_eq!(
                            effect_id, expected_id,
                            "{context}: event[{idx}] DeduplicatedEdge EffectId mismatch"
                        );
                    }
                    (a, e) => panic!("{context}: event[{idx}] delivery mismatch: {a:?} != {e:?}"),
                }
            }
            (a, e) => panic!("{context}: event[{idx}] kind mismatch: {a:?} != {e:?}"),
        }
    }
}

/// Assert that production [Kernel] state matches independent [RefCommittedState] on every agent
/// and every active lease (comparing lease IDs, keys, and owners).
pub fn assert_matches_reference(
    kernel: &Kernel<'_, '_>,
    agent_ids: &[AgentId],
    stale_feedback: u32,
    expected: &RefCommittedState,
    context: &str,
) {
    let actual = extract_kernel_state(kernel, agent_ids, stale_feedback);
    assert_eq!(
        actual.agents, expected.agents,
        "{context}: agent state mismatch"
    );
    assert_eq!(
        actual.stale_feedback, expected.stale_feedback,
        "{context}: stale feedback count mismatch"
    );
    assert_eq!(
        kernel.live_leases(),
        expected.leases.len(),
        "{context}: live lease count mismatch"
    );
    assert_eq!(
        actual.leases.len(),
        expected.leases.len(),
        "{context}: active execution lease link count mismatch"
    );
    for (lid, exp_l) in &expected.leases {
        let act_l = actual
            .leases
            .get(lid)
            .unwrap_or_else(|| panic!("{context}: missing lease {lid}"));
        assert_eq!(
            act_l.expires_at, exp_l.expires_at,
            "{context}: lease {lid} expiry mismatch"
        );
        assert_eq!(act_l.key, exp_l.key, "{context}: lease {lid} key mismatch");
        assert_eq!(
            act_l.owner, exp_l.owner,
            "{context}: lease {lid} owner mismatch"
        );
    }
    assert_committed_events_match(kernel, &expected.committed_events, context);
}
