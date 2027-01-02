use super::*;
use krisix::{
    brain::{
        ActionDeliveryPolicy, CompareOp, CompletionMatch, InputSource, QuotaKeying, SlotKey,
        SlotValue, SlotWrite, SlotWriteOp, TransitionTrigger, UnavailableProbePolicy,
    },
    identity::{ChannelId, ProbeKind},
    intent::{ResourceMask, UnhandledCompletionPolicy},
};
choices!(
    QuotaKeyingDoc,
    QuotaKeying,
    Global,
    ByTargetSlot,
    ByTarget,
    ByGroup,
    ByGroupAndTarget,
    ByGroupAndSlot,
    ByVantageCell,
    ByGroupAndVantageCell
);
choices!(
    DeliveryDoc,
    ActionDeliveryPolicy,
    Continuous,
    DeduplicatedEdge,
    DeferredUntilSettlement
);
choices!(CompareOpDoc, CompareOp, Lt, Le, Gt, Ge);
choices!(
    CompletionMatchDoc,
    CompletionMatch,
    AnyTerminal,
    Success,
    Failure
);
choices!(
    UnhandledCompletionDoc,
    UnhandledCompletionPolicy,
    Stay,
    FailScope,
    Fault
);
/// Core schema with name-referenced declarations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BrainDocument {
    /// Must match SCHEMA_VERSION.
    pub schema_version: u16,
    /// Number of available action channels.
    pub num_channels: u8,
    /// Default cadence in ticks.
    pub default_cadence_period: u32,
    /// Initial scope name.
    pub root_scope: String,
    /// Enable deterministic pruning order.
    #[serde(default)]
    pub optimize_scope_action_order: bool,
    /// Channel labels.
    #[serde(default, deserialize_with = "crate::symbols::symbol_map::deserialize")]
    pub channels: BTreeMap<u8, String>,
    /// Zero-based resource bit labels.
    #[serde(default, deserialize_with = "crate::symbols::symbol_map::deserialize")]
    pub resource_bits: BTreeMap<u8, String>,
    /// Event labels.
    #[serde(default, deserialize_with = "crate::symbols::symbol_map::deserialize")]
    pub events: BTreeMap<u32, String>,
    /// Probe labels.
    #[serde(default, deserialize_with = "crate::symbols::symbol_map::deserialize")]
    pub probes: BTreeMap<u16, String>,
    /// Host input labels.
    #[serde(default, deserialize_with = "crate::symbols::symbol_map::deserialize")]
    pub inputs: BTreeMap<u16, String>,
    /// Global quota definitions.
    #[serde(default)]
    pub quota_pools: Vec<QuotaPoolDoc>,
    /// Slots reset on scope activation.
    #[serde(default)]
    pub transient_slots: Vec<SlotDoc>,
    /// Slots preserved across activations.
    #[serde(default)]
    pub persistent_slots: Vec<SlotDoc>,
    /// Host-managed slots.
    #[serde(default)]
    pub group_slots: Vec<SlotDoc>,
    /// Named cooldown domains in ID order.
    #[serde(default)]
    pub cooldown_groups: Vec<String>,
    /// Scope declarations.
    pub scopes: Vec<ScopeDoc>,
    /// Action declarations.
    #[serde(default)]
    pub actions: Vec<ActionDoc>,
    /// Transitions in tie-breaking order.
    #[serde(default)]
    pub transitions: Vec<TransitionDoc>,
}
/// A bounded reservation pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuotaPoolDoc {
    /// Unique pool name.
    pub name: String,
    /// Capacity per key.
    pub capacity: u32,
    /// Partition rule.
    #[serde(default)]
    pub keying: QuotaKeyingDoc,
}
/// Typed state slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlotDoc {
    /// Unique slot name.
    pub name: String,
    /// Initial value and storage kind.
    pub initial: SlotValueDoc,
}
/// A typed slot literal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SlotValueDoc {
    /// Boolean flag.
    Bool(bool),
    /// Integer counter.
    Int(i32),
    /// Normalized score.
    Score(f32),
    /// World target.
    Target(TargetDoc),
}
/// Scope bindings resolved after all declarations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopeDoc {
    /// Unique scope name.
    pub name: String,
    /// Parent scope name.
    pub parent: Option<String>,
    /// Attached action names.
    #[serde(default)]
    pub actions: Vec<String>,
    /// Unhandled completion policy.
    #[serde(default)]
    pub unhandled_completion: UnhandledCompletionDoc,
    /// Failure scope name.
    pub failure_target: Option<String>,
}
/// Utility action with Core targeting, timing and quota options.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionDoc {
    /// Unique action name.
    pub name: String,
    /// Channel name or ID.
    pub channel: IdDoc<u8>,
    /// Required resources.
    #[serde(default)]
    pub resources: ResourcesDoc,
    /// Whether the action requires a target.
    #[serde(default)]
    pub targeted: bool,
    /// Tie-breaking priority.
    #[serde(default)]
    pub priority: u16,
    /// Ordered scoring rule.
    #[serde(default)]
    pub aggregation: AggregationDoc,
    /// Base utility multiplier.
    #[serde(default = "one")]
    pub weight: f32,
    /// Incumbent multiplier.
    #[serde(default = "one")]
    pub hysteresis_multiplier: f32,
    /// Incumbent bonus.
    #[serde(default)]
    pub hysteresis_additive: f32,
    /// Minimum commitment in ticks.
    #[serde(default)]
    pub min_commit: u32,
    /// Restart delay in ticks.
    #[serde(default)]
    pub cooldown: u32,
    /// Optional duration in ticks.
    pub max_duration: Option<u32>,
    /// Pool name.
    pub quota_pool: Option<String>,
    /// Optional second pool sharing the same duration.
    pub secondary_quota_pool: Option<String>,
    /// Optional cooldown group name.
    pub cooldown_group: Option<String>,
    /// Lease duration in ticks.
    #[serde(default)]
    pub quota_lease_ticks: u32,
    /// Intent delivery policy.
    #[serde(default)]
    pub delivery: DeliveryDoc,
    /// Ordered scoring inputs.
    #[serde(default)]
    pub considerations: Vec<ConsiderationDoc>,
}
/// Named resource bits or an explicit host mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResourcesDoc {
    /// Named resource bits.
    Names(Vec<String>),
    /// Raw bit mask.
    Mask(u32),
}
impl Default for ResourcesDoc {
    fn default() -> Self {
        Self::Mask(0)
    }
}
/// A scoring axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsiderationDoc {
    /// Source to sample.
    pub source: InputSourceDoc,
    /// Lower clamp limit.
    #[serde(default)]
    pub domain_min: f32,
    /// Upper clamp limit.
    #[serde(default = "one")]
    pub domain_max: f32,
    /// Scoring curve.
    pub curve: ResponseCurveDoc,
}
/// Source for a Core consideration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum InputSourceDoc {
    /// Agent input.
    Agent(IdDoc<u16>),
    /// Paired target input.
    TargetPaired(IdDoc<u16>),
    /// Boolean or score slot by name.
    Slot(String),
    /// Spatial query.
    SpatialProbe {
        /// Kind.
        kind: IdDoc<u16>,
        /// On unavailable.
        on_unavailable: UnavailableProbeDoc,
    },
}
/// Handling for a missing spatial sample.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum UnavailableProbeDoc {
    /// Exclude the candidate.
    RejectCandidate,
    /// Use a fixed score.
    Fallback(f32),
}
/// A directed transition between two named scopes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransitionDoc {
    /// Source scope.
    pub from: String,
    /// Destination scope.
    pub to: String,
    /// Transition tier.
    #[serde(default)]
    pub tier: u8,
    /// Tie-breaking priority.
    #[serde(default)]
    pub priority: u16,
    /// Activation condition.
    pub trigger: TransitionTriggerDoc,
    /// Ordered writes on activation.
    #[serde(default)]
    pub slot_writes: Vec<SlotWriteDoc>,
}
/// Event or predicate that activates a transition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TransitionTriggerDoc {
    /// Match completion with an optional action filter.
    OnCompletion {
        /// Channel.
        channel: IdDoc<u8>,
        /// Action.
        action: Option<String>,
        /// Status.
        status: CompletionMatchDoc,
    },
    /// Match a host event.
    OnEvent(IdDoc<u32>),
    /// Test an input.
    OnInputThreshold {
        /// Input.
        input: IdDoc<u16>,
        /// Op.
        op: CompareOpDoc,
        /// Threshold.
        threshold: f32,
    },
    /// Match an exact value.
    OnSlotEquals {
        /// Slot.
        slot: String,
        /// Expected.
        expected: SlotValueDoc,
    },
    /// Compare integers or scores.
    OnSlotCompare {
        /// Slot.
        slot: String,
        /// Op.
        op: CompareOpDoc,
        /// Expected.
        expected: SlotValueDoc,
    },
    /// Unconditional transition.
    Always,
}
/// Mutation of a named slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlotWriteDoc {
    /// Destination slot.
    pub slot: String,
    /// Mutation.
    pub op: SlotWriteOpDoc,
}
/// Slot mutation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SlotWriteOpDoc {
    /// Assign a typed literal.
    Set(SlotValueDoc),
    /// Add an integer delta.
    AddInt(i32),
}
impl SlotValueDoc {
    fn lower(&self) -> Checked<SlotValue> {
        Ok(match *self {
            Self::Bool(v) => SlotValue::Bool(v),
            Self::Int(v) => SlotValue::Int(v),
            Self::Score(v) => SlotValue::Score(score_at(
                v,
                Code::InvalidBrainStructure,
                "brain.slot.score",
            )?),
            Self::Target(v) => SlotValue::Target(v.into()),
        })
    }
}

impl BrainDocument {
    /// Resolve references and validate the resulting Core tables with the runtime binder.
    pub fn compile(&self) -> Result<BuiltBrain, CookDiagnostics> {
        self.build(&mut CookDiagnostics::default())
    }
    pub(super) fn build(&self, report: &mut CookDiagnostics) -> Checked<BuiltBrain> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(invalid(
                "schema_version",
                format!("Expected {SCHEMA_VERSION}, got {}", self.schema_version),
            ));
        }
        let mut b = BrainBuilder::new(self.num_channels, self.default_cadence_period);
        let channels = Names::symbols("channel", &self.channels)?;
        let bits = Names::symbols("resource bit", &self.resource_bits)?;
        let events = Names::symbols("event", &self.events)?;
        let probes = Names::symbols("probe", &self.probes)?;
        let inputs = Names::symbols("input", &self.inputs)?;
        for (&id, n) in &self.channels {
            if id >= self.num_channels {
                return Err(invalid(n, "Channel out of range"));
            }
            b.name_channel(ChannelId(id), n);
        }
        for (&id, n) in &self.resource_bits {
            if id >= 32 {
                return Err(invalid(n, "Resource bit out of range"));
            }
            b.name_resource_bit(id, n);
        }
        for (&id, n) in &self.events {
            b.name_event(id, n);
        }
        for (&id, n) in &self.probes {
            b.name_probe(ProbeKind(id), n);
        }
        for (&id, n) in &self.inputs {
            b.add_input_name(InputKey(id), n);
        }
        let mut pools = Names::new("quota pool");
        for p in &self.quota_pools {
            pools.insert(
                &p.name,
                b.add_quota_pool(&p.name, p.capacity, p.keying.into()),
            )?;
        }
        let mut slots = Names::<SlotKey>::new("slot");
        for v in &self.transient_slots {
            slots.insert(
                &v.name,
                b.add_transient_slot(&v.name, v.initial.lower()?).key(),
            )?;
        }
        for v in &self.persistent_slots {
            slots.insert(
                &v.name,
                b.add_persistent_slot(&v.name, v.initial.lower()?).key(),
            )?;
        }
        for v in &self.group_slots {
            slots.insert(&v.name, b.add_group_slot(&v.name, v.initial.lower()?).key())?;
        }
        let mut cooldowns = Names::new("cooldown group");
        for name in &self.cooldown_groups {
            cooldowns.insert(name, b.add_cooldown_group(name))?;
        }
        let mut actions = Names::new("action");
        for a in &self.actions {
            let fields = ActionFields {
                asset: "brain",
                name: &a.name,
                code: Code::InvalidBrainStructure,
            };
            let resources = match &a.resources {
                ResourcesDoc::Mask(mask) => *mask,
                ResourcesDoc::Names(names) => {
                    let mut mask = 0;
                    for n in names {
                        mask |= 1u32 << bits.get(n)?;
                    }
                    mask
                }
            };
            let mut draft = ActionDraft::new(ChannelId(channels.resolve(&a.channel)?))
                .resources(ResourceMask(resources))
                .targeted(a.targeted)
                .priority(a.priority)
                .aggregation(a.aggregation.into())
                .weight(fields.utility("weight", a.weight)?)
                .hysteresis(
                    fields.utility("hysteresis_multiplier", a.hysteresis_multiplier)?,
                    fields.utility("hysteresis_additive", a.hysteresis_additive)?,
                )
                .min_commit(TickDelta(a.min_commit))
                .cooldown(TickDelta(a.cooldown))
                .delivery(a.delivery.into());
            if let Some(t) = a.max_duration {
                draft = draft.max_duration(TickDelta(t));
            }
            if let Some(g) = cooldowns.optional(&a.cooldown_group)? {
                draft = draft.cooldown_group(g);
            }
            if let Some(p) = pools.optional(&a.secondary_quota_pool)? {
                draft = draft.secondary_quota_pool(p);
            }
            if let Some(pool) = pools.optional(&a.quota_pool)? {
                draft = draft.quota(pool, TickDelta(a.quota_lease_ticks));
            } else if a.quota_lease_ticks != 0 {
                return Err(invalid(&a.name, "Lease duration requires a quota pool"));
            }
            for (index, c) in a.considerations.iter().enumerate() {
                let source = match &c.source {
                    InputSourceDoc::Slot(n) => InputSource::Slot { key: slots.get(n)? },
                    InputSourceDoc::Agent(id) => InputSource::Agent(InputKey(inputs.resolve(id)?)),
                    InputSourceDoc::TargetPaired(id) => {
                        InputSource::TargetPaired(InputKey(inputs.resolve(id)?))
                    }
                    InputSourceDoc::SpatialProbe {
                        kind,
                        on_unavailable,
                    } => InputSource::SpatialProbe {
                        kind: ProbeKind(probes.resolve(kind)?),
                        on_unavailable: match on_unavailable {
                            UnavailableProbeDoc::Fallback(v) => UnavailableProbePolicy::Fallback(
                                fields.score(index, "source.SpatialProbe.on_unavailable", *v)?,
                            ),
                            UnavailableProbeDoc::RejectCandidate => {
                                UnavailableProbePolicy::RejectCandidate
                            }
                        },
                    },
                };
                draft = draft.consideration_window(
                    source,
                    fields.score(index, "domain_min", c.domain_min)?,
                    fields.score(index, "domain_max", c.domain_max)?,
                    c.curve.lower(&fields, index, |v| b.add_lut(v))?,
                );
            }
            actions.insert(&a.name, b.add_action(&a.name, draft))?;
        }
        // Declare every scope first so forward parent and failure links preserve IDs.
        let mut scopes = Names::new("scope");
        for s in &self.scopes {
            scopes.insert(
                &s.name,
                b.add_scope(&s.name, None, s.unhandled_completion.into()),
            )?;
        }
        b.set_root_scope(scopes.get(&self.root_scope)?);
        for s in &self.scopes {
            let id = scopes.get(&s.name)?;
            if let Some(parent) = scopes.optional(&s.parent)? {
                b.set_parent(id, parent);
            }
            if let Some(target) = scopes.optional(&s.failure_target)? {
                b.set_failure_target(id, target);
            }
            for name in &s.actions {
                b.scope_action(id, actions.get(name)?);
            }
        }
        for t in &self.transitions {
            let trigger = match &t.trigger {
                TransitionTriggerDoc::Always => TransitionTrigger::Always,
                TransitionTriggerDoc::OnEvent(e) => TransitionTrigger::OnEvent(events.resolve(e)?),
                TransitionTriggerDoc::OnCompletion {
                    channel,
                    action,
                    status,
                } => TransitionTrigger::OnCompletion {
                    channel: ChannelId(channels.resolve(channel)?),
                    action: actions.optional(action)?.map(|a| a.0),
                    status: (*status).into(),
                },
                TransitionTriggerDoc::OnInputThreshold {
                    input,
                    op,
                    threshold,
                } => TransitionTrigger::OnInputThreshold {
                    input: InputKey(inputs.resolve(input)?),
                    op: (*op).into(),
                    threshold: score_at(
                        *threshold,
                        Code::InvalidBrainStructure,
                        "brain.transitions.trigger.threshold",
                    )?,
                },
                TransitionTriggerDoc::OnSlotEquals { slot, expected } => {
                    TransitionTrigger::OnSlotEquals {
                        key: slots.get(slot)?,
                        expected: expected.lower()?,
                    }
                }
                TransitionTriggerDoc::OnSlotCompare { slot, op, expected } => {
                    TransitionTrigger::OnSlotCompare {
                        key: slots.get(slot)?,
                        op: (*op).into(),
                        expected: expected.lower()?,
                    }
                }
            };
            let mut writes = Vec::new();
            for w in &t.slot_writes {
                let op = match &w.op {
                    SlotWriteOpDoc::Set(v) => SlotWriteOp::Set(v.lower()?),
                    SlotWriteOpDoc::AddInt(d) => SlotWriteOp::AddInt(*d),
                };
                writes.push(SlotWrite {
                    key: slots.get(&w.slot)?,
                    op,
                });
            }
            b.add_transition(
                scopes.get(&t.from)?,
                scopes.get(&t.to)?,
                t.tier,
                t.priority,
                trigger,
                &writes,
            );
        }
        if self.optimize_scope_action_order {
            b.optimize_scope_action_order();
        }
        report.extend(b.diagnose());
        if report.has_errors() {
            return Err(core::mem::take(report));
        }
        b.build()
            .map_err(|e| build_failure(Code::InvalidBrainStructure, "brain", e))
    }
}
