//! Independent pure-`std` scalar reference interpreter for the M1 decision kernel.
//!
//! Shares ZERO decision, scoring, scheduling, or arbitration code with `krisix` or `verim`.

use core::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet};

use crate::reference;

pub use crate::reference::RefTarget;

/// Independent slot value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefSlotVal {
    /// Boolean flag.
    Bool(bool),
    /// Signed integer.
    Int(i32),
    /// Canonical score bit pattern.
    Score(u32),
    /// Target key.
    Target(RefTarget),
}

/// Independent slot write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefSlotWrite {
    /// Persistent (`true`) or transient (`false`).
    pub persistent: bool,
    /// Slot index.
    pub index: u16,
    /// Set value or saturating int delta.
    pub op: RefSlotWriteOp,
}

/// Independent slot mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefSlotWriteOp {
    /// Constant assignment.
    Set(RefSlotVal),
    /// Saturating integer add.
    AddInt(i32),
}

/// Independent input source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RefInputSource {
    /// Slot lifetime and index.
    Slot(u8, u16),
    /// Agent-only input key.
    Agent(u16),
    /// Target-paired input key.
    TargetPaired(u16),
    /// Spatial probe with optional fallback score (`None` rejects candidate).
    SpatialProbe {
        /// Probe kind.
        kind: u16,
        /// Optional fallback score when unavailable.
        fallback: Option<f32>,
    },
}

/// Independent curve specification.
#[derive(Debug, Clone, PartialEq)]
pub enum RefCurve {
    /// Linear interpolation with exact endpoints.
    Linear {
        /// Output at `t == 0`.
        y0: f32,
        /// Output at `t == 1`.
        y1: f32,
    },
    /// Threshold step.
    Step {
        /// Split threshold.
        threshold: f32,
        /// Output for `t < threshold`.
        below: f32,
        /// Output for `t >= threshold`.
        above: f32,
    },
    /// Cubic smoothstep.
    Smoothstep {
        /// Output at `t == 0`.
        y0: f32,
        /// Output at `t == 1`.
        y1: f32,
    },
    /// Positive integer monomial `t^exponent`.
    Polynomial {
        /// Exponent `>= 1`.
        exponent: u8,
        /// Output at `t == 0`.
        y0: f32,
        /// Output at `t == 1`.
        y1: f32,
    },
    /// Rational sigmoid `g(u) = ((1 + k) * u) / (1 + k * |u|)`.
    RationalSigmoid {
        /// Steepness `k >= 0`.
        k: f32,
        /// Output at `t == 0`.
        y0: f32,
        /// Output at `t == 1`.
        y1: f32,
    },
    /// Piecewise-linear lookup table.
    BakedLut(Vec<f32>),
}

/// Independent consideration definition.
#[derive(Debug, Clone, PartialEq)]
pub struct RefConsideration {
    /// Input source.
    pub source: RefInputSource,
    /// Domain lower clamp.
    pub domain_min: f32,
    /// Domain upper clamp.
    pub domain_max: f32,
    /// Response curve.
    pub curve: RefCurve,
}

/// Independent aggregation rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefAgg {
    /// Raw product.
    Product,
    /// Dave Mark's make-up compensated product.
    CompensatedProduct,
    /// Minimum score.
    Minimum,
}

/// Independent delivery policy stamped onto committed `Enter` edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RefDeliveryPolicy {
    /// Reconcile continuously with the active slot.
    #[default]
    Continuous,
    /// Emit a deterministic deduplicated edge keyed by `(tick, agent, scope, action, target, ordinal)`.
    DeduplicatedEdge,
    /// Defer delivery until tick settlement.
    DeferredUntilSettlement,
}

/// Independent action definition.
#[derive(Debug, Clone)]
pub struct RefAction {
    /// Action identifier.
    pub id: u16,
    /// Target channel.
    pub channel: u8,
    /// Priority.
    pub priority: u16,
    /// Per-agent atomic resource mask.
    pub resources: u32,
    /// Whether targets are gathered from the world.
    pub targeted: bool,
    /// Aggregator.
    pub aggregation: RefAgg,
    /// Weight.
    pub weight: f32,
    /// Hysteresis multiplier (`>= 1.0`).
    pub hysteresis_mul: f32,
    /// Hysteresis additive bonus (`>= 0.0`).
    pub hysteresis_add: f32,
    /// Considerations in fixed authored order.
    pub considerations: Vec<RefConsideration>,
    /// Minimum commit duration.
    pub min_commit: u32,
    /// Cooldown duration after exit.
    pub cooldown: u32,
    /// Shared cooldown domain.
    pub cooldown_group: Option<u16>,
    /// Optional absolute execution deadline.
    pub max_duration: Option<u32>,
    /// Bound pool IDs.
    pub quota_pools: [Option<u16>; 2],
    /// Quota lease duration.
    pub quota_lease_ticks: u32,
    /// Delivery policy for committed `Enter` edges.
    pub delivery: RefDeliveryPolicy,
}

/// Independent completion policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefUnhandledPolicy {
    /// Stay in current scope.
    Stay,
    /// Transition to failure target or parent.
    FailScope,
    /// Fail the tick atomically.
    Fault,
}

/// Independent comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefCmpOp {
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
}

/// Independent transition trigger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RefTrigger {
    /// Match completion on channel (0 = Success, 1 = Failure, 2 = Any).
    OnCompletion {
        /// Channel ID.
        channel: u8,
        /// Optional action filter.
        action: Option<u16>,
        /// Required match kind (`0=Success, 1=Failure, 2=Any`).
        match_kind: u8,
    },
    /// Match host event code.
    OnEvent(u32),
    /// Match agent-only input threshold.
    OnInputThreshold {
        /// Input key.
        input: u16,
        /// Operator.
        op: RefCmpOp,
        /// Threshold.
        threshold: f32,
    },
    /// Match slot value.
    OnSlotEquals {
        /// Transient, persistent or group.
        kind: u8,
        /// Slot index.
        index: u16,
        /// Expected value.
        expected: RefSlotVal,
    },
    /// Numeric slot predicate (lifetime, index, comparison, bound).
    OnSlotCompare(u8, u16, RefCmpOp, RefSlotVal),
    /// Unconditional.
    Always,
}

/// Independent transition definition.
#[derive(Debug, Clone)]
pub struct RefTransition {
    /// Source scope.
    pub from: u16,
    /// Destination scope.
    pub to: u16,
    /// Priority tier.
    pub tier: u8,
    /// Fine priority.
    pub priority: u16,
    /// Authored order.
    pub declaration_order: u16,
    /// Trigger condition.
    pub trigger: RefTrigger,
    /// Slot writes executed on transition.
    pub writes: Vec<RefSlotWrite>,
}

/// Independent scope definition.
#[derive(Debug, Clone)]
pub struct RefScope {
    /// Scope ID.
    pub id: u16,
    /// Optional parent scope.
    pub parent: Option<u16>,
    /// Depth from root.
    pub depth: u16,
    /// Eligible action IDs.
    pub actions: Vec<u16>,
    /// Outgoing transitions.
    pub transitions: Vec<RefTransition>,
    /// Unhandled completion policy.
    pub unhandled: RefUnhandledPolicy,
    /// Optional failure destination.
    pub failure_target: Option<u16>,
}

/// Independent quota pool definition.
#[derive(Debug, Clone, Copy)]
pub struct RefPool {
    /// Pool ID.
    pub id: u16,
    /// Maximum simultaneous holders.
    pub capacity: u32,
    /// Partition leases by group.
    pub by_group: bool,
    /// Partition leases by target.
    pub by_target: bool,
    /// Restrict concrete targets to slots.
    pub slots_only: bool,
    /// Project the vantage cell.
    pub vantage: bool,
}

/// Pool, optional group and target partition.
pub type RefLeaseKey = (u16, Option<u32>, RefTarget);
impl RefPool {
    pub(crate) fn partition(self, group: u32, target: RefTarget) -> Option<RefLeaseKey> {
        if (self.slots_only && !matches!(target, RefTarget::Slot(_)))
            || (self.by_target && target == RefTarget::None)
        {
            return None;
        }
        Some((
            self.id,
            self.by_group.then_some(group),
            if self.vantage {
                match target {
                    RefTarget::Positioned(x, y, f, u, v, _) => RefTarget::Cell(x, y, f, u, v),
                    RefTarget::Cell(..) => target,
                    _ => return None,
                }
            } else if self.by_target {
                match target {
                    RefTarget::Positioned(.., id) => RefTarget::Entity(id),
                    other => other,
                }
            } else {
                RefTarget::None
            },
        ))
    }
}
/// Independent compiled brain model.
#[derive(Debug, Clone)]
pub struct RefBrain {
    /// Number of fixed channels.
    pub num_channels: u8,
    /// Initial scope.
    pub root_scope: u16,
    /// Default cadence period.
    pub default_cadence: u32,
    /// Scopes.
    pub scopes: Vec<RefScope>,
    /// Actions.
    pub actions: Vec<RefAction>,
    /// Transient initial values.
    pub transient_inits: Vec<RefSlotVal>,
    /// Persistent initial values.
    pub persistent_inits: Vec<RefSlotVal>,
    /// Group defaults.
    pub group_inits: Vec<RefSlotVal>,
    /// Global quota pools.
    pub pools: Vec<RefPool>,
}

/// Independent frozen world observations for one tick.
#[derive(Debug, Default, Clone)]
pub struct RefWorld {
    /// `(agent, target, input_key) -> f32` score in `[0, 1]`.
    pub inputs: BTreeMap<(u64, RefTarget, u16), f32>,
    /// `(agent, action) -> Vec<RefTarget>`.
    pub candidates: BTreeMap<(u64, u16), Vec<RefTarget>>,
    /// `(agent, target, probe_kind) -> Option<f32>`.
    pub probes: BTreeMap<(u64, RefTarget, u16), f32>,
}

/// Canonical subnormal-flushing clamp onto `[0, 1]`.
pub fn ref_clamp01(x: f32) -> f32 {
    if x <= 0.0 {
        0.0
    } else if x >= 1.0 {
        1.0
    } else {
        reference::score(x).unwrap_or(0.0)
    }
}

/// Canonical saturating nonnegative utility.
pub fn ref_saturate_utility(x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 {
        0.0
    } else if x >= f32::MAX || x.is_infinite() {
        f32::MAX
    } else {
        reference::utility(x).unwrap_or(0.0)
    }
}

/// Independently evaluate one consideration curve on a canonical input in `[0, 1]`.
pub fn ref_eval_consideration(x: f32, cons: &RefConsideration) -> f32 {
    let x = reference::score(x).expect("valid input score");
    let t = if cons.domain_min == 0.0 && cons.domain_max == 1.0 {
        x
    } else if x <= cons.domain_min {
        0.0
    } else if x >= cons.domain_max {
        1.0
    } else {
        ref_clamp01((x - cons.domain_min) / (cons.domain_max - cons.domain_min))
    };

    match &cons.curve {
        RefCurve::Linear { y0, y1 } => {
            if t == 0.0 {
                *y0
            } else if t == 1.0 {
                *y1
            } else {
                ref_clamp01(*y0 + (*y1 - *y0) * t)
            }
        }
        RefCurve::Step {
            threshold,
            below,
            above,
        } => {
            if t < *threshold {
                *below
            } else {
                *above
            }
        }
        RefCurve::Smoothstep { y0, y1 } => {
            let s = if t == 0.0 {
                0.0
            } else if t == 1.0 {
                1.0
            } else {
                ref_clamp01((t * t) * (3.0 - (2.0 * t)))
            };
            if s == 0.0 {
                *y0
            } else if s == 1.0 {
                *y1
            } else {
                ref_clamp01(*y0 + (*y1 - *y0) * s)
            }
        }
        RefCurve::Polynomial { exponent, y0, y1 } => {
            let s = if t == 0.0 {
                0.0
            } else if t == 1.0 {
                1.0
            } else {
                let mut acc = t;
                for _ in 1..*exponent {
                    acc = reference::utility(acc * t).unwrap_or(0.0);
                }
                ref_clamp01(acc)
            };
            if s == 0.0 {
                *y0
            } else if s == 1.0 {
                *y1
            } else {
                ref_clamp01(*y0 + (*y1 - *y0) * s)
            }
        }
        RefCurve::RationalSigmoid { k, y0, y1 } => {
            let s = if *k == 0.0 || t == 0.0 || t == 1.0 {
                t
            } else {
                let u = (2.0 * t) - 1.0;
                let g = ((1.0 + *k) * u) / (1.0 + (*k * u.abs()));
                ref_clamp01(0.5 * (g + 1.0))
            };
            if s == 0.0 {
                *y0
            } else if s == 1.0 {
                *y1
            } else {
                ref_clamp01(*y0 + (*y1 - *y0) * s)
            }
        }
        RefCurve::BakedLut(lut) => {
            if t <= 0.0 {
                lut[0]
            } else if t >= 1.0 {
                lut[lut.len() - 1]
            } else {
                let max_seg = (lut.len() - 1) as f32;
                let scaled = t * max_seg;
                let idx = (scaled.floor() as usize).min(lut.len() - 2);
                let frac = scaled - (idx as f32);
                if frac <= 0.0 {
                    lut[idx]
                } else if frac >= 1.0 {
                    lut[idx + 1]
                } else {
                    ref_clamp01(lut[idx] + (lut[idx + 1] - lut[idx]) * frac)
                }
            }
        }
    }
}

/// Independently score one `(action, target)` pair against `world`.
/// Returns `None` if a spatial probe rejected the candidate or final utility is `0.0`.
/// A missing required axis fails the tick with InvalidInput.
pub fn ref_score_pair(
    action: &RefAction,
    agent: u64,
    target: RefTarget,
    is_incumbent: bool,
    world: &RefWorld,
) -> Result<Option<f32>, &'static str> {
    score_with_slots(action, agent, target, is_incumbent, world, |_, _| None)
}
fn score_with_slots(
    action: &RefAction,
    agent: u64,
    target: RefTarget,
    is_incumbent: bool,
    world: &RefWorld,
    read: impl Fn(u8, u16) -> Option<RefSlotVal>,
) -> Result<Option<f32>, &'static str> {
    let mut acc = 1.0_f32;
    for c in &action.considerations {
        let raw = match c.source {
            RefInputSource::Slot(p, i) => match read(p, i) {
                Some(RefSlotVal::Bool(v)) => f32::from(u8::from(v)),
                Some(RefSlotVal::Score(bits)) => f32::from_bits(bits),
                _ => return Err("InvalidInput"),
            },
            RefInputSource::Agent(k) => *world
                .inputs
                .get(&(agent, RefTarget::None, k))
                .ok_or("InvalidInput")?,
            RefInputSource::TargetPaired(k) => *world
                .inputs
                .get(&(agent, target, k))
                .ok_or("InvalidInput")?,
            RefInputSource::SpatialProbe { kind, fallback } => {
                match world.probes.get(&(agent, target, kind)).copied() {
                    Some(v) => v,
                    None => match fallback {
                        Some(value) => value,
                        None => return Ok(None),
                    },
                }
            }
        };
        let y = ref_eval_consideration(raw, c);
        acc = match action.aggregation {
            RefAgg::Product | RefAgg::CompensatedProduct => {
                reference::utility(acc * y).unwrap_or(0.0)
            }
            RefAgg::Minimum => {
                if acc < y {
                    acc
                } else {
                    y
                }
            }
        };
    }

    let score = match action.aggregation {
        RefAgg::Product | RefAgg::Minimum => acc,
        RefAgg::CompensatedProduct => {
            if action.considerations.len() <= 1 {
                acc
            } else {
                let mod_factor = 1.0 - (1.0 / (action.considerations.len() as f32));
                let make_up = (1.0 - acc) * mod_factor;
                ref_clamp01(acc + (make_up * acc))
            }
        }
    };

    let base = ref_saturate_utility(score * action.weight);
    if base == 0.0 {
        return Ok(None);
    }
    if !is_incumbent {
        return Ok(Some(base));
    }
    let scaled = if action.hysteresis_mul == 1.0 {
        base
    } else {
        ref_saturate_utility(base * action.hysteresis_mul)
    };
    let final_u = if action.hysteresis_add == 0.0 {
        scaled
    } else {
        ref_saturate_utility(scaled + action.hysteresis_add)
    };
    Ok((final_u != 0.0).then_some(final_u))
}

/// Active channel execution in the independent reference model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefExec {
    /// Execution ID.
    pub execution_id: u64,
    /// Activation ID.
    pub activation_id: u64,
    /// Action ID.
    pub action: u16,
    /// Paired target.
    pub target: RefTarget,
    /// Resource mask.
    pub resources: u32,
    /// Action priority.
    pub priority: u16,
    /// Commit until tick.
    pub commit_until: u64,
    /// Optional deadline.
    pub deadline: Option<u64>,
    /// Associated lease ID (`0` = none).
    pub lease_ids: [u64; 2],
}

/// Active quota lease in the independent reference model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefLease {
    /// Lease ID.
    pub lease_id: u64,
    /// `(pool_id, optional_group, target)`.
    pub key: RefLeaseKey,
    /// Owner `(agent, activation, channel, execution)`.
    pub owner: (u64, u64, u8, u64),
    /// Expiration tick.
    pub expires_at: u64,
}

/// Per-agent state in the independent reference model.
#[derive(Debug, Clone)]
pub struct RefAgent {
    /// Group partition for quota arbitration.
    pub group: u32,
    /// Stable ID.
    pub id: u64,
    /// Stable phase slot.
    pub phase_slot: u32,
    /// Positive cadence period.
    pub cadence_period: u32,
    /// Active scope.
    pub scope: u16,
    /// Current activation ID.
    pub activation_id: u64,
    /// Last optional evaluation tick (`u64::MAX` = never).
    pub last_optional_tick: u64,
    /// Exact sleep flag.
    pub sleeping: bool,
    /// Generation-stamped transient slots `(stamp, val)`.
    pub transient: Vec<(u64, RefSlotVal)>,
    /// Persistent slots.
    pub persistent: Vec<RefSlotVal>,
    /// Per-channel executions.
    pub channels: Vec<Option<RefExec>>,
    /// Per-action cooldown until tick.
    pub cooldowns: Vec<u64>,
    /// Per-pool waiting ages.
    pub waiting_ages: Vec<u32>,
}

/// Reference feedback submission (`status`: `0=Running, 1=Success, 2=Failure`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefFeedback {
    /// Agent ID.
    pub agent: u64,
    /// Activation ID.
    pub activation: u64,
    /// Channel ID.
    pub channel: u8,
    /// Execution ID.
    pub execution: u64,
    /// Task status (`0=Running, 1=Success, 2=Failure`).
    pub status: u8,
}

/// Independent committed exit reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefExitReason {
    /// Task reported success.
    Success,
    /// Task reported failure.
    Failure,
    /// Higher-priority action took over.
    Preempted,
    /// Mandatory invalidation, timeout, lease expiry, or scope exit ended execution.
    Invalidated,
}

/// Independent committed effect delivery descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefEffectDelivery {
    /// Continuous reconciliation.
    Continuous,
    /// Deduplicated edge origin coordinates (hashed independently in the test adapter).
    DeduplicatedEdge {
        /// Tick where the edge committed.
        origin_tick: u64,
        /// Active scope of the agent when the edge committed.
        scope: u16,
        /// Zero-based ordinal among matching `(agent, action, target)` enters on this tick.
        edge_ordinal: u32,
    },
    /// Wait for tick settlement.
    DeferredUntilSettlement,
}

/// Independent committed intent lifecycle event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefIntentEvent {
    /// New execution started on a channel.
    Enter {
        /// Agent ID.
        agent: u64,
        /// Activation ID.
        activation: u64,
        /// Channel ID.
        channel: u8,
        /// Execution ID.
        execution: u64,
        /// Action ID.
        action: u16,
        /// Paired target.
        target: RefTarget,
        /// Acquired resource mask.
        resources: u32,
        /// Delivery semantics.
        delivery: RefEffectDelivery,
    },
    /// Existing execution terminated on a channel.
    Exit {
        /// Agent ID.
        agent: u64,
        /// Activation ID.
        activation: u64,
        /// Channel ID.
        channel: u8,
        /// Execution ID.
        execution: u64,
        /// Exit cause.
        reason: RefExitReason,
    },
}

/// Independent external action proposal queued into Stage 2/3 single-commit arbitration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefExternalProposal {
    /// Agent ID.
    pub agent: u64,
    /// Action channel.
    pub channel: u8,
    /// Action ID.
    pub action: u16,
    /// Paired target.
    pub target: RefTarget,
    /// Action priority (must match `RefAction::priority`).
    pub priority: u16,
    /// Resource mask (must match `RefAction::resources`).
    pub resources: u32,
    /// Strict positive utility score.
    pub utility: f32,
    /// Bound pools in ID order.
    pub quota_pools: [Option<u16>; 2],
    /// Quota lease ticks (must match `RefAction::quota_lease_ticks`).
    pub quota_lease_ticks: u32,
}

/// Comparable per-agent snapshot in the independent reference model.
pub type RefAgentSnapshot = (u16, u64, bool, Vec<Option<(u16, RefTarget, u64)>>);

/// Reference committed channel snapshot for differential verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefCommittedState {
    /// `agent_id -> (scope, activation_id, sleeping, Vec<Option<(action, target, execution_id)>>)`.
    pub agents: BTreeMap<u64, RefAgentSnapshot>,
    /// Active leases keyed by `lease_id`.
    pub leases: BTreeMap<u64, RefLease>,
    /// Stale feedback rejected in the last step.
    pub stale_feedback: u32,
    /// Canonical committed enter/exit lifecycle events emitted by the last tick.
    pub committed_events: Vec<RefIntentEvent>,
}

/// Independent pure-`std` reference interpreter mirroring the complete M1 specification.
#[derive(Debug, Clone)]
pub struct RefKernel {
    /// Registered group rows.
    pub groups: BTreeMap<u32, Vec<RefSlotVal>>,
    /// Bound brain specification.
    pub brain: RefBrain,
    /// Live agents keyed strictly by `AgentId`.
    pub agents: BTreeMap<u64, RefAgent>,
    /// Live leases keyed by `lease_id`.
    pub leases: BTreeMap<u64, RefLease>,
    /// Maximum live leases across all keys.
    pub max_leases: usize,
    /// Earliest admissible tick after the previous commit.
    pub min_next_tick: u64,
    /// Global monotonic activation counter.
    pub next_activation_id: u64,
    /// Global monotonic execution counter.
    pub next_execution_id: u64,
    /// Global monotonic lease counter.
    pub next_lease_id: u64,
    /// Queued host feedback.
    pub pending_feedback: Vec<RefFeedback>,
    /// Queued host events `(agent, code)`.
    pub pending_events: Vec<(u64, u32)>,
    /// Queued host invalidations `(agent, Option<channel>)`.
    pub pending_invalidations: Vec<(u64, Option<u8>)>,
    /// Queued extension mandatory items `(agent, tag)`.
    pub pending_ext: Vec<(u64, u32)>,
    /// Queued external proposals (e.g., HTN step proposals or EQS reservations).
    pub pending_external_proposals: Vec<RefExternalProposal>,
}

impl RefKernel {
    /// Construct a fresh reference interpreter for `brain`.
    pub fn new(brain: RefBrain, max_leases: usize) -> Self {
        Self {
            brain,
            groups: BTreeMap::new(),
            agents: BTreeMap::new(),
            leases: BTreeMap::new(),
            max_leases,
            min_next_tick: 0,
            next_activation_id: 1,
            next_execution_id: 1,
            next_lease_id: 1,
            pending_feedback: Vec::new(),
            pending_events: Vec::new(),
            pending_invalidations: Vec::new(),
            pending_ext: Vec::new(),
            pending_external_proposals: Vec::new(),
        }
    }

    /// Queue an external action proposal validated against static brain definitions.
    pub fn push_external_proposal(
        &mut self,
        prop: RefExternalProposal,
    ) -> Result<(), &'static str> {
        let Some(def) = self.brain.actions.get(usize::from(prop.action)) else {
            return Err("InvalidInput");
        };
        let u = reference::utility(prop.utility).ok_or("InvalidInput")?;
        if prop.channel != def.channel
            || prop.resources != def.resources
            || prop.priority != def.priority
            || prop.quota_pools != def.quota_pools
            || prop.quota_lease_ticks != def.quota_lease_ticks
            || def.targeted != (prop.target != RefTarget::None)
            || u == 0.0
        {
            return Err("InvalidInput");
        }
        for pid in prop.quota_pools.into_iter().flatten() {
            let Some(pdef) = self.brain.pools.get(usize::from(pid)) else {
                return Err("InvalidInput");
            };
            if pdef.partition(0, prop.target).is_none() {
                return Err("InvalidInput");
            }
        }
        self.pending_external_proposals.push(prop);
        Ok(())
    }

    /// Spawn a live agent.
    pub fn spawn(&mut self, id: u64, phase_slot: u32, cadence_period: u32) {
        let act = self.next_activation_id;
        self.next_activation_id += 1;
        let transient = self
            .brain
            .transient_inits
            .iter()
            .map(|&v| (0u64, v))
            .collect();
        self.agents.insert(
            id,
            RefAgent {
                group: 0,
                id,
                phase_slot,
                cadence_period,
                scope: self.brain.root_scope,
                activation_id: act,
                last_optional_tick: u64::MAX,
                sleeping: false,
                transient,
                persistent: self.brain.persistent_inits.clone(),
                channels: vec![None; usize::from(self.brain.num_channels)],
                cooldowns: vec![0; self.brain.actions.len()],
                waiting_ages: vec![0; self.brain.pools.len()],
            },
        );
    }

    /// Despawn a live agent and release its leases.
    pub fn despawn(&mut self, id: u64) {
        if let Some(a) = self.agents.remove(&id) {
            for exec in a.channels.into_iter().flatten() {
                for id in exec.lease_ids {
                    self.leases.remove(&id);
                }
            }
        }
    }

    /// Set sleeping flag.
    pub fn set_sleep(&mut self, id: u64, sleeping: bool) {
        if let Some(a) = self.agents.get_mut(&id) {
            a.sleeping = sleeping;
        }
    }

    fn read_transient(&self, agent: &RefAgent, idx: u16) -> RefSlotVal {
        let (stamp, val) = agent.transient[usize::from(idx)];
        if stamp == agent.activation_id {
            val
        } else {
            self.brain.transient_inits[usize::from(idx)]
        }
    }

    fn read_slot(&self, a: &RefAgent, kind: u8, i: u16) -> RefSlotVal {
        match kind {
            0 => self.read_transient(a, i),
            1 => a.persistent[usize::from(i)],
            2 => self.groups.get(&a.group).unwrap_or(&self.brain.group_inits)[usize::from(i)],
            _ => unreachable!(),
        }
    }
    fn ready(&self, a: &RefAgent, id: u16, tick: u64) -> bool {
        let def = &self.brain.actions[usize::from(id)];
        if tick < a.cooldowns[usize::from(id)] {
            return false;
        }
        let Some(group) = def.cooldown_group else {
            return true;
        };
        // Scan authoritative per-action deadlines independently of the kernel cache.
        !self.brain.actions.iter().any(|b| {
            b.cooldown_group == Some(group)
                && (tick < a.cooldowns[usize::from(b.id)]
                    || (b.id != id
                        && b.cooldown > 0
                        && (b.channel == def.channel || b.resources & def.resources != 0)
                        && a.channels[usize::from(b.channel)].is_some_and(|e| e.action == b.id)))
        })
    }
    fn select_transition(
        &self,
        agent: &RefAgent,
        completion: Option<(u8, u16, u8)>,
        event_code: Option<u32>,
        world: &RefWorld,
        filter_mode: u8,
    ) -> Result<Option<RefTransition>, &'static str> {
        let mut best: Option<(RefTransition, u16)> = None;
        let mut cur = Some(agent.scope);
        while let Some(sid) = cur {
            let scope = &self.brain.scopes[usize::from(sid)];
            for tr in &scope.transitions {
                let eligible = match filter_mode {
                    0 => matches!(tr.trigger, RefTrigger::OnCompletion { .. }),
                    1 => matches!(tr.trigger, RefTrigger::OnEvent(_) | RefTrigger::Always),
                    _ => matches!(
                        tr.trigger,
                        RefTrigger::OnInputThreshold { .. }
                            | RefTrigger::OnSlotEquals { .. }
                            | RefTrigger::OnSlotCompare(..)
                            | RefTrigger::Always
                    ),
                };
                if !eligible {
                    continue;
                }
                let matched = match tr.trigger {
                    RefTrigger::OnCompletion {
                        channel,
                        action,
                        match_kind,
                    } => completion.is_some_and(|(c, a, s)| {
                        c == channel
                            && action.is_none_or(|ea| ea == a)
                            && matches!((match_kind, s), (0, 1) | (1, 2) | (2, 1 | 2))
                    }),
                    RefTrigger::OnEvent(code) => event_code == Some(code),
                    RefTrigger::OnInputThreshold {
                        input,
                        op,
                        threshold,
                    } => {
                        let v = world
                            .inputs
                            .get(&(agent.id, RefTarget::None, input))
                            .copied()
                            .and_then(reference::score)
                            .ok_or("InvalidInput")?;
                        match op {
                            RefCmpOp::Lt => v < threshold,
                            RefCmpOp::Le => v <= threshold,
                            RefCmpOp::Gt => v > threshold,
                            RefCmpOp::Ge => v >= threshold,
                        }
                    }
                    RefTrigger::OnSlotEquals {
                        kind,
                        index,
                        expected,
                    } => {
                        let actual = self.read_slot(agent, kind, index);
                        actual == expected
                    }
                    RefTrigger::OnSlotCompare(kind, index, op, expected) => {
                        let actual = self.read_slot(agent, kind, index);
                        let ordering = match (actual, expected) {
                            (RefSlotVal::Int(x), RefSlotVal::Int(y)) => x.cmp(&y),
                            (RefSlotVal::Score(x), RefSlotVal::Score(y)) => x.cmp(&y),
                            _ => return Err("InvalidInput"),
                        };
                        match op {
                            RefCmpOp::Lt => ordering.is_lt(),
                            RefCmpOp::Le => ordering.is_le(),
                            RefCmpOp::Gt => ordering.is_gt(),
                            RefCmpOp::Ge => ordering.is_ge(),
                        }
                    }
                    RefTrigger::Always => true,
                };
                if !matched {
                    continue;
                }
                let replace = match &best {
                    None => true,
                    Some((prev, prev_d)) => {
                        let key_new = (
                            tr.tier,
                            tr.priority,
                            scope.depth,
                            Reverse(tr.declaration_order),
                            Reverse(tr.from),
                            Reverse(tr.to),
                        );
                        let key_old = (
                            prev.tier,
                            prev.priority,
                            *prev_d,
                            Reverse(prev.declaration_order),
                            Reverse(prev.from),
                            Reverse(prev.to),
                        );
                        key_new > key_old
                    }
                };
                if replace {
                    best = Some((tr.clone(), scope.depth));
                }
            }
            cur = scope.parent;
        }
        Ok(best.map(|(t, _)| t))
    }

    /// Execute one complete M1 reference tick atomically (returns `Err("UnhandledCompletion")`
    /// leaving `self` unchanged if a scope with `Fault` hits an unmatched completion).
    pub fn step_tick(
        &mut self,
        world: &RefWorld,
        tick: u64,
        optional_budget: u32,
    ) -> Result<RefCommittedState, &'static str> {
        if tick == u64::MAX || tick < self.min_next_tick {
            return Err("InvalidInput");
        }
        let future = |delta: u32| tick.checked_add(u64::from(delta)).ok_or("InvalidInput");
        let mut next = self.clone();
        next.min_next_tick = tick + 1;
        let mut stale_feedback = 0u32;
        let mut mandatory_agents: BTreeSet<u64> = BTreeSet::new();
        let mut exited_channels: BTreeMap<(u64, u8), (RefExec, RefExitReason)> = BTreeMap::new();
        let mut pending_writes: BTreeMap<u64, Vec<RefSlotWrite>> = BTreeMap::new();
        let mut committed_events: Vec<RefIntentEvent> = Vec::new();

        // Helper closure to exit a channel cleanly and record its first Stage 1 exit reason.
        let exit_channel = |k: &mut RefKernel,
                            exited: &mut BTreeMap<(u64, u8), (RefExec, RefExitReason)>,
                            agent_id: u64,
                            ch: u8,
                            reason: RefExitReason| {
            if exited.contains_key(&(agent_id, ch)) {
                return;
            }
            if let Some(a) = k.agents.get_mut(&agent_id)
                && let Some(exec) = a.channels[usize::from(ch)].take()
            {
                for id in exec.lease_ids {
                    k.leases.remove(&id);
                }
                let cd = k.brain.actions[usize::from(exec.action)].cooldown;
                if cd > 0 {
                    a.cooldowns[usize::from(exec.action)] = tick.saturating_add(u64::from(cd));
                }
                exited.insert((agent_id, ch), (exec, reason));
            }
        };

        let enter_scope = |k: &mut RefKernel,
                           exited: &mut BTreeMap<(u64, u8), (RefExec, RefExitReason)>,
                           agent_id: u64,
                           to: u16| {
            let new_act = k.next_activation_id;
            k.next_activation_id += 1;
            let num_ch = k.brain.num_channels;
            for c in 0..num_ch {
                exit_channel(k, exited, agent_id, c, RefExitReason::Invalidated);
            }
            let a = k.agents.get_mut(&agent_id).unwrap();
            a.scope = to;
            a.activation_id = new_act;
        };

        let apply_writes = |k: &mut RefKernel, agent_id: u64, writes: &[RefSlotWrite]| {
            let a = k.agents.get_mut(&agent_id).unwrap();
            let act = a.activation_id;
            for w in writes {
                let idx = usize::from(w.index);
                if w.persistent {
                    match w.op {
                        RefSlotWriteOp::Set(v) => a.persistent[idx] = v,
                        RefSlotWriteOp::AddInt(d) => {
                            if let RefSlotVal::Int(c) = a.persistent[idx] {
                                a.persistent[idx] = RefSlotVal::Int(c.saturating_add(d));
                            }
                        }
                    }
                } else {
                    let cur = if a.transient[idx].0 == act {
                        a.transient[idx].1
                    } else {
                        k.brain.transient_inits[idx]
                    };
                    let nv = match w.op {
                        RefSlotWriteOp::Set(v) => v,
                        RefSlotWriteOp::AddInt(d) => match cur {
                            RefSlotVal::Int(c) => RefSlotVal::Int(c.saturating_add(d)),
                            other => other,
                        },
                    };
                    a.transient[idx] = (act, nv);
                }
            }
        };

        // Stage 0: Feedback sorted canonically by (agent, channel, status, activation, execution).
        let mut feedbacks = next.pending_feedback.clone();
        feedbacks.sort_by(|a, b| {
            a.agent
                .cmp(&b.agent)
                .then_with(|| a.channel.cmp(&b.channel))
                .then_with(|| a.status.cmp(&b.status))
                .then_with(|| a.activation.cmp(&b.activation))
                .then_with(|| a.execution.cmp(&b.execution))
        });
        for fb in &feedbacks {
            if fb.channel >= next.brain.num_channels {
                stale_feedback += 1;
                continue;
            }
            let valid = next.agents.get(&fb.agent).and_then(|a| {
                let exec = a.channels[usize::from(fb.channel)]?;
                if !exited_channels.contains_key(&(fb.agent, fb.channel))
                    && a.activation_id == fb.activation
                    && exec.activation_id == fb.activation
                    && exec.execution_id == fb.execution
                {
                    Some(exec.action)
                } else {
                    None
                }
            });
            let Some(action_id) = valid else {
                stale_feedback += 1;
                continue;
            };
            if fb.status == 1 || fb.status == 2 {
                let reason = if fb.status == 1 {
                    RefExitReason::Success
                } else {
                    RefExitReason::Failure
                };
                exit_channel(
                    &mut next,
                    &mut exited_channels,
                    fb.agent,
                    fb.channel,
                    reason,
                );
                mandatory_agents.insert(fb.agent);
                let agent_snap = next.agents[&fb.agent].clone();
                if let Some(tr) = next.select_transition(
                    &agent_snap,
                    Some((fb.channel, action_id, fb.status)),
                    None,
                    world,
                    0,
                )? {
                    enter_scope(&mut next, &mut exited_channels, fb.agent, tr.to);
                    apply_writes(&mut next, fb.agent, &tr.writes);
                } else {
                    let scope_def = &next.brain.scopes[usize::from(agent_snap.scope)];
                    match scope_def.unhandled {
                        RefUnhandledPolicy::Stay => {}
                        RefUnhandledPolicy::FailScope => {
                            let tgt = scope_def.failure_target.or(scope_def.parent).unwrap();
                            enter_scope(&mut next, &mut exited_channels, fb.agent, tgt);
                        }
                        RefUnhandledPolicy::Fault => return Err("UnhandledCompletion"),
                    }
                }
            }
        }
        let _ = &mut pending_writes;

        // Stage 1A: Expiring leases.
        let expired_leases: Vec<RefLease> = next
            .leases
            .values()
            .copied()
            .filter(|l| l.expires_at <= tick)
            .collect();
        for l in expired_leases {
            next.leases.remove(&l.lease_id);
            let (aid, _, ch, exec_id) = l.owner;
            if next
                .agents
                .get(&aid)
                .and_then(|a| a.channels[usize::from(ch)])
                .is_some_and(|e| e.execution_id == exec_id)
            {
                exit_channel(
                    &mut next,
                    &mut exited_channels,
                    aid,
                    ch,
                    RefExitReason::Invalidated,
                );
                mandatory_agents.insert(aid);
            }
        }

        // Stage 1B: Due execution deadlines.
        let mut due_execs = Vec::new();
        for a in next.agents.values() {
            for (c, exec_opt) in a.channels.iter().enumerate() {
                if let Some(exec) = exec_opt
                    && exec.deadline.is_some_and(|d| d <= tick)
                {
                    due_execs.push((a.id, c as u8));
                }
            }
        }
        for (aid, ch) in due_execs {
            exit_channel(
                &mut next,
                &mut exited_channels,
                aid,
                ch,
                RefExitReason::Invalidated,
            );
            mandatory_agents.insert(aid);
        }

        // Stage 1C: Host invalidations (canonical order).
        let mut invs = next.pending_invalidations.clone();
        invs.sort();
        for (aid, ch_opt) in invs {
            if !next.agents.contains_key(&aid) {
                continue;
            }
            mandatory_agents.insert(aid);
            match ch_opt {
                Some(c) if c < next.brain.num_channels => {
                    exit_channel(
                        &mut next,
                        &mut exited_channels,
                        aid,
                        c,
                        RefExitReason::Invalidated,
                    );
                }
                None => {
                    for c in 0..next.brain.num_channels {
                        exit_channel(
                            &mut next,
                            &mut exited_channels,
                            aid,
                            c,
                            RefExitReason::Invalidated,
                        );
                    }
                }
                _ => {}
            }
        }

        // Stage 1D: Host events (canonical order, OnEvent + Always only).
        let mut events = next.pending_events.clone();
        events.sort();
        for (aid, code) in events {
            if !next.agents.contains_key(&aid) {
                continue;
            }
            mandatory_agents.insert(aid);
            let mut ev_code = Some(code);
            let mut conditional_taken = false;
            let mut always_hops = 0usize;
            loop {
                let a_snap = next.agents[&aid].clone();
                let Some(tr) = next.select_transition(&a_snap, None, ev_code, world, 1)? else {
                    break;
                };
                let is_always = matches!(tr.trigger, RefTrigger::Always);
                if is_always {
                    if always_hops >= 16 {
                        return Err("CapacityExceeded");
                    }
                    always_hops += 1;
                } else {
                    if conditional_taken {
                        break;
                    }
                    always_hops = 0;
                    ev_code = None;
                    conditional_taken = true;
                }
                enter_scope(&mut next, &mut exited_channels, aid, tr.to);
                apply_writes(&mut next, aid, &tr.writes);
            }
        }

        // Stage 1E: Extension mandatory wakes.
        for &(aid, _) in &next.pending_ext {
            if next.agents.contains_key(&aid) {
                mandatory_agents.insert(aid);
            }
        }

        // Stage 1F: Optional selection (fair longest-wait DESC, AgentId ASC).
        let mut opt_cands: Vec<(u64, u64)> = Vec::new();
        if optional_budget > 0 {
            for a in next.agents.values() {
                if a.sleeping || mandatory_agents.contains(&a.id) {
                    continue;
                }
                let period = u64::from(a.cadence_period);
                if period > 1 && (tick % period) != (u64::from(a.phase_slot) % period) {
                    continue;
                }
                let wait = if a.last_optional_tick == u64::MAX {
                    u64::MAX
                } else {
                    tick.saturating_sub(a.last_optional_tick)
                };
                opt_cands.push((wait, a.id));
            }
            opt_cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            opt_cands.truncate(optional_budget as usize);
        }
        let optional_set: BTreeSet<u64> = opt_cands.iter().map(|&(_, id)| id).collect();

        // Combine work_list in canonical AgentId ASC order.
        let work_agents: Vec<u64> = next
            .agents
            .keys()
            .copied()
            .filter(|id| mandatory_agents.contains(id) || optional_set.contains(id))
            .collect();

        // Non-completion transitions (ConditionAndAlways) for work_list in canonical AgentId ASC order.
        for &aid in &work_agents {
            let mut conditional_taken = false;
            for _ in 0..next.brain.scopes.len().min(16) {
                let a_snap = next.agents[&aid].clone();
                let Some(tr) = next.select_transition(&a_snap, None, None, world, 2)? else {
                    break;
                };
                let is_always = matches!(tr.trigger, RefTrigger::Always);
                if !is_always && conditional_taken {
                    break;
                }
                enter_scope(&mut next, &mut exited_channels, aid, tr.to);
                apply_writes(&mut next, aid, &tr.writes);
                if !is_always {
                    conditional_taken = true;
                }
            }
        }

        // Apply wakeups and last_optional_tick.
        for &aid in &mandatory_agents {
            if let Some(a) = next.agents.get_mut(&aid) {
                a.sleeping = false;
            }
        }
        for &aid in &optional_set {
            if let Some(a) = next.agents.get_mut(&aid) {
                a.last_optional_tick = tick;
            }
        }

        // Emit Stage 1 exits in canonical `(AgentId ASC, ChannelId ASC)` order.
        for (&(agent, channel), &(exec, reason)) in &exited_channels {
            committed_events.push(RefIntentEvent::Exit {
                agent,
                activation: exec.activation_id,
                channel,
                execution: exec.execution_id,
                reason,
            });
        }

        // Stage 2: Exhaustive scalar IAUS proposals per work agent per channel, merged with
        // temporally eligible external proposals.
        #[derive(Clone, Copy)]
        struct Prop {
            agent: u64,
            channel: u8,
            action: u16,
            target: RefTarget,
            priority: u16,
            resources: u32,
            utility: f32,
            is_incumbent: bool,
            quota_pools: [Option<u16>; 2],
            quota_lease_ticks: u32,
        }
        let mut proposals: Vec<Prop> = Vec::new();
        for &aid in &work_agents {
            let a = &next.agents[&aid];
            let scope_def = &next.brain.scopes[usize::from(a.scope)];
            for c in 0..next.brain.num_channels {
                let retained = a.channels[usize::from(c)];
                let inc = retained.map(|e| (e.action, e.target));
                let commit_lock = retained.and_then(|e| {
                    if tick < e.commit_until {
                        Some((e.action, e.target, e.priority))
                    } else {
                        None
                    }
                });
                let mut best: Option<Prop> = None;
                for &act_id in &scope_def.actions {
                    let act = &next.brain.actions[usize::from(act_id)];
                    if act.channel != c || !next.ready(a, act_id, tick) {
                        continue;
                    }
                    let targets: Vec<RefTarget> = if !act.targeted {
                        vec![RefTarget::None]
                    } else {
                        world
                            .candidates
                            .get(&(aid, act_id))
                            .cloned()
                            .unwrap_or_default()
                    };
                    for target in targets {
                        if act.targeted && target == RefTarget::None {
                            continue;
                        }
                        if act.quota_pools.into_iter().flatten().any(|pool| {
                            next.brain.pools[usize::from(pool)]
                                .partition(a.group, target)
                                .is_none()
                        }) {
                            continue;
                        }
                        if let Some((la, lt, lp)) = commit_lock
                            && act.priority <= lp
                            && (act_id != la || target != lt)
                        {
                            continue;
                        }
                        if retained.is_some_and(|e| e.action == act_id && e.target != target)
                            && act.cooldown > 0
                        {
                            continue;
                        }
                        let is_inc = inc == Some((act_id, target));
                        let Some(u) = score_with_slots(act, aid, target, is_inc, world, |p, i| {
                            Some(next.read_slot(a, p, i))
                        })?
                        else {
                            continue;
                        };
                        let cand = Prop {
                            agent: aid,
                            channel: c,
                            action: act_id,
                            target,
                            priority: act.priority,
                            resources: act.resources,
                            utility: u,
                            is_incumbent: is_inc,
                            quota_pools: act.quota_pools,
                            quota_lease_ticks: act.quota_lease_ticks,
                        };
                        let better = match best {
                            None => true,
                            Some(prev) => {
                                let cmp = cand
                                    .utility
                                    .to_bits()
                                    .cmp(&prev.utility.to_bits())
                                    .then_with(|| cand.priority.cmp(&prev.priority))
                                    .then_with(|| cand.is_incumbent.cmp(&prev.is_incumbent))
                                    .then_with(|| prev.action.cmp(&cand.action))
                                    .then_with(|| prev.target.cmp(&cand.target));
                                cmp == Ordering::Greater
                            }
                        };
                        if better {
                            best = Some(cand);
                        }
                    }
                }
                if let Some(p) = best {
                    proposals.push(p);
                }
            }
        }
        // Merge temporally eligible external proposals.
        for &ep in &next.pending_external_proposals {
            let Some(a) = next.agents.get(&ep.agent) else {
                continue;
            };
            if a.sleeping || !next.ready(a, ep.action, tick) {
                continue;
            }
            let act_def = &next.brain.actions[usize::from(ep.action)];
            let scope_def = &next.brain.scopes[usize::from(a.scope)];
            if !scope_def.actions.contains(&ep.action) {
                continue;
            }
            let retained = a.channels[usize::from(ep.channel)];
            if retained.is_some_and(|e| e.action == ep.action && e.target != ep.target)
                && act_def.cooldown > 0
            {
                continue;
            }
            let is_incumbent =
                retained.is_some_and(|e| e.action == ep.action && e.target == ep.target);
            proposals.push(Prop {
                agent: ep.agent,
                channel: ep.channel,
                action: ep.action,
                target: ep.target,
                priority: ep.priority,
                resources: ep.resources,
                utility: reference::utility(ep.utility).ok_or("InvalidInput")?,
                is_incumbent,
                quota_pools: ep.quota_pools,
                quota_lease_ticks: ep.quota_lease_ticks,
            });
        }

        // Stage 3 & Stage 4: Iterative per-agent local selection + global QuotaPool arbitration
        // with exact quota-denial fallback retries (ADR-0005).
        #[derive(Clone, Copy)]
        struct Winner {
            prop: Prop,
            preempted_mask: u32,
            is_renewal: bool,
            accepted: bool,
            lease_ids: [u64; 2],
            assigned_expires: u64,
            prop_index: usize,
        }
        proposals.sort_by(|a, b| {
            a.agent
                .cmp(&b.agent)
                .then_with(|| b.priority.cmp(&a.priority))
                .then_with(|| b.utility.to_bits().cmp(&a.utility.to_bits()))
                .then_with(|| b.is_incumbent.cmp(&a.is_incumbent))
                .then_with(|| a.channel.cmp(&b.channel))
                .then_with(|| a.action.cmp(&b.action))
                .then_with(|| a.target.cmp(&b.target))
        });

        let mut denied = vec![BTreeSet::new(); proposals.len()];
        let mut excluded = vec![false; proposals.len()];
        let blocks = |agent: &RefAgent, exits: u32, action: u16| {
            let group = next.brain.actions[usize::from(action)].cooldown_group;
            agent.channels.iter().enumerate().any(|(c, exec)| {
                exits & (1 << c) != 0
                    && exec.is_some_and(|e| {
                        let old = &next.brain.actions[usize::from(e.action)];
                        old.cooldown > 0
                            && (e.action == action
                                || group.is_some() && old.cooldown_group == group)
                    })
            })
        };
        let select = |excluded: &[bool]| {
            let mut winners: Vec<Winner> = Vec::new();

            let mut pi = 0usize;
            while pi < proposals.len() {
                let aid = proposals[pi].agent;
                let mut pend = pi + 1;
                while pend < proposals.len() && proposals[pend].agent == aid {
                    pend += 1;
                }
                let a = &next.agents[&aid];
                let start = winners.len();
                let mut decided_mask = 0u32;
                let mut used_res = 0u32;
                let mut preempted_so_far = 0u32;

                for (idx_p, &p) in proposals[pi..pend].iter().enumerate() {
                    let abs_idx = pi + idx_p;
                    if excluded[abs_idx] {
                        continue;
                    }
                    let cbit = 1u32 << p.channel;
                    if (decided_mask & cbit) != 0 {
                        continue;
                    }
                    let retained = a.channels[usize::from(p.channel)];
                    if let Some(exec) = retained {
                        if exec.action == p.action && exec.target == p.target {
                            if (preempted_so_far & cbit) != 0 || (used_res & p.resources) != 0 {
                                continue;
                            }
                            decided_mask |= cbit;
                            used_res |= p.resources;
                            winners.push(Winner {
                                prop: p,
                                preempted_mask: 0,
                                is_renewal: true,
                                accepted: true,
                                lease_ids: exec.lease_ids,
                                assigned_expires: 0,
                                prop_index: abs_idx,
                            });
                            continue;
                        }
                        if tick < exec.commit_until && p.priority <= exec.priority {
                            continue;
                        }
                    }
                    if (used_res & p.resources) != 0 {
                        continue;
                    }
                    let mut pm = if retained.is_some() { cbit } else { 0 };
                    let mut blocked = false;
                    for oc in 0..next.brain.num_channels {
                        if oc == p.channel || (preempted_so_far & (1u32 << oc)) != 0 {
                            continue;
                        }
                        if let Some(other) = a.channels[usize::from(oc)]
                            && (other.resources & p.resources) != 0
                        {
                            if p.priority > other.priority {
                                pm |= 1u32 << oc;
                            } else {
                                blocked = true;
                                break;
                            }
                        }
                    }
                    if blocked
                        || blocks(a, pm, p.action)
                        || winners[start..].iter().any(|prior| {
                            !prior.is_renewal
                                && (blocks(a, prior.preempted_mask, p.action)
                                    || blocks(a, pm, prior.prop.action))
                        })
                    {
                        continue;
                    }
                    decided_mask |= cbit;
                    used_res |= p.resources;
                    if p.quota_pools[0].is_none() {
                        preempted_so_far |= pm;
                    }
                    winners.push(Winner {
                        prop: p,
                        preempted_mask: pm,
                        is_renewal: false,
                        accepted: p.quota_pools[0].is_none(),
                        lease_ids: [0; 2],
                        assigned_expires: 0,
                        prop_index: abs_idx,
                    });
                }
                pi = pend;
            }

            winners
        };
        let (mut winners, final_leases_after_stage4, final_next_lease_id) = loop {
            let mut trial_leases = next.leases.clone();
            let mut trial_next_lease_id = next.next_lease_id;
            let mut winners = select(&excluded);
            // Stage 4: Global QuotaPool arbitration on `trial_leases`.
            for w in &winners {
                if w.accepted && w.preempted_mask != 0 {
                    let a = &next.agents[&w.prop.agent];
                    for c in 0..next.brain.num_channels {
                        if (w.preempted_mask & (1u32 << c)) != 0
                            && let Some(exec) = a.channels[usize::from(c)]
                        {
                            for id in exec.lease_ids {
                                trial_leases.remove(&id);
                            }
                        }
                    }
                }
            }

            let mut used_map: BTreeMap<RefLeaseKey, u32> = BTreeMap::new();
            let mut occupied = trial_leases.len();
            for l in trial_leases.values() {
                *used_map.entry(l.key).or_default() += 1;
            }

            for w in &mut winners {
                if w.is_renewal && w.lease_ids[0] != 0 {
                    w.assigned_expires = future(w.prop.quota_lease_ticks)?;
                }
            }

            let mut req_indices: Vec<usize> = winners
                .iter()
                .enumerate()
                .filter(|(_, w)| !w.accepted)
                .map(|(i, _)| i)
                .collect();
            req_indices.sort_by(|&ia, &ib| {
                let a = winners[ia].prop;
                let b = winners[ib].prop;
                let age = |p: Prop| {
                    p.quota_pools
                        .into_iter()
                        .flatten()
                        .map(|id| next.agents[&p.agent].waiting_ages[usize::from(id)])
                        .max()
                        .unwrap()
                };
                let (age_a, age_b) = (age(a), age(b));
                b.priority
                    .cmp(&a.priority)
                    .then_with(|| age_b.cmp(&age_a))
                    .then_with(|| b.utility.to_bits().cmp(&a.utility.to_bits()))
                    .then_with(|| a.agent.cmp(&b.agent))
                    .then_with(|| a.channel.cmp(&b.channel))
                    .then_with(|| a.action.cmp(&b.action))
                    .then_with(|| a.target.cmp(&b.target))
            });

            let mut retry_needed = false;
            for idx in req_indices {
                let w = &mut winners[idx];
                let aid = w.prop.agent;
                let a = &next.agents[&aid];
                let keys: Vec<_> = w
                    .prop
                    .quota_pools
                    .into_iter()
                    .flatten()
                    .map(|pool| {
                        next.brain.pools[usize::from(pool)]
                            .partition(a.group, w.prop.target)
                            .unwrap()
                    })
                    .collect();
                let mut released = Vec::new();
                for (c, e) in a.channels.iter().enumerate() {
                    if w.preempted_mask & (1 << c) != 0
                        && let Some(e) = e
                    {
                        for id in e.lease_ids {
                            if let Some(l) = trial_leases.get(&id) {
                                released.push(*l);
                            }
                        }
                    }
                }
                let blocked = &mut denied[w.prop_index];
                blocked.clear();
                for &key in &keys {
                    let credit = released.iter().filter(|l| l.key == key).count() as u32;
                    if used_map.get(&key).copied().unwrap_or(0) - credit
                        >= next.brain.pools[usize::from(key.0)].capacity
                    {
                        blocked.insert(key.0);
                    }
                }
                if blocked.is_empty() && occupied - released.len() + keys.len() > next.max_leases {
                    blocked.extend(keys.iter().map(|k| k.0));
                }
                if blocked.is_empty() {
                    occupied = occupied - released.len() + keys.len();
                    for l in released {
                        trial_leases.remove(&l.lease_id);
                        *used_map.get_mut(&l.key).unwrap() -= 1;
                    }
                    for (j, key) in keys.into_iter().enumerate() {
                        *used_map.entry(key).or_default() += 1;
                        w.lease_ids[j] = trial_next_lease_id;
                        trial_next_lease_id = trial_next_lease_id
                            .checked_add(1)
                            .ok_or("CapacityExceeded")?;
                    }
                    w.accepted = true;
                    w.assigned_expires = future(w.prop.quota_lease_ticks)?;
                }
            }

            // Replay without all refused requests. Only newly eligible proposals
            // can displace a refusal. Independent requests may win in a later round.
            if winners.iter().any(|w| !w.accepted) {
                let mut probe = excluded.clone();
                let mut selected = vec![false; proposals.len()];
                for w in &winners {
                    probe[w.prop_index] = !w.accepted;
                    selected[w.prop_index] = true;
                }
                for promoted in select(&probe).iter().filter(|w| !selected[w.prop_index]) {
                    let p = promoted.prop;
                    let agent = &next.agents[&p.agent];
                    for w in winners
                        .iter()
                        .filter(|w| !w.accepted && w.prop.agent == p.agent)
                    {
                        if w.prop.channel == p.channel
                            || w.prop.resources & p.resources != 0
                            || (!promoted.is_renewal
                                && (blocks(agent, w.preempted_mask, p.action)
                                    || blocks(agent, promoted.preempted_mask, w.prop.action)))
                        {
                            excluded[w.prop_index] = true;
                            retry_needed = true;
                        }
                    }
                }
            }

            if !retry_needed {
                // Keep any previously excluded denied proposals as denied winners so waiting_ages
                // increment identically to production!
                for (abs_idx, &was_excluded) in excluded.iter().enumerate() {
                    if was_excluded {
                        let p = proposals[abs_idx];
                        winners.push(Winner {
                            prop: p,
                            preempted_mask: 0,
                            is_renewal: false,
                            accepted: false,
                            lease_ids: [0; 2],
                            assigned_expires: 0,
                            prop_index: abs_idx,
                        });
                    }
                }
                break (winners, trial_leases, trial_next_lease_id);
            }
        };
        next.leases = final_leases_after_stage4;
        next.next_lease_id = final_next_lease_id;

        // Stage 5: Two-phase per-agent commit in canonical `(AgentId ASC, ChannelId ASC)` order.
        winners.sort_by(|a, b| {
            a.prop
                .agent
                .cmp(&b.prop.agent)
                .then_with(|| a.prop.channel.cmp(&b.prop.channel))
        });
        let mut wi = 0usize;
        while wi < winners.len() {
            let agent = winners[wi].prop.agent;
            let mut end = wi + 1;
            while end < winners.len() && winners[end].prop.agent == agent {
                end += 1;
            }
            let agent_events_start = committed_events.len();
            let mut preempt_union = 0u32;
            for w in &winners[wi..end] {
                if w.accepted && !w.is_renewal {
                    preempt_union |= w.preempted_mask;
                }
            }
            if preempt_union != 0 {
                for c in 0..next.brain.num_channels {
                    if (preempt_union & (1u32 << c)) != 0 {
                        let a = next.agents.get_mut(&agent).unwrap();
                        if let Some(old) = a.channels[usize::from(c)].take() {
                            for id in old.lease_ids {
                                next.leases.remove(&id);
                            }
                            let cd = next.brain.actions[usize::from(old.action)].cooldown;
                            if cd > 0 {
                                a.cooldowns[usize::from(old.action)] =
                                    tick.saturating_add(u64::from(cd));
                            }
                            committed_events.push(RefIntentEvent::Exit {
                                agent,
                                activation: old.activation_id,
                                channel: c,
                                execution: old.execution_id,
                                reason: RefExitReason::Preempted,
                            });
                        }
                    }
                }
            }
            // Update waiting ages per pool: non-renewal grants reset to 0, denials increment
            // once per pool, and mixed grant+denial preserves the previous waiting age.
            let mut granted_pools: BTreeSet<u16> = BTreeSet::new();
            let mut denied_pools: BTreeSet<u16> = BTreeSet::new();
            for w in &winners[wi..end] {
                if w.accepted && !w.is_renewal {
                    granted_pools.extend(w.prop.quota_pools.into_iter().flatten());
                }
                if !w.accepted {
                    denied_pools.extend(&denied[w.prop_index]);
                }
            }
            {
                let a = next.agents.get_mut(&agent).unwrap();
                for pid in &denied_pools {
                    if !granted_pools.contains(pid) {
                        a.waiting_ages[usize::from(*pid)] =
                            a.waiting_ages[usize::from(*pid)].saturating_add(1);
                    }
                }
                for pid in &granted_pools {
                    if !denied_pools.contains(pid) {
                        a.waiting_ages[usize::from(*pid)] = 0;
                    }
                }
            }
            for w in &winners[wi..end] {
                if !w.accepted {
                    continue;
                }
                if w.is_renewal {
                    for id in w.lease_ids {
                        if let Some(l) = next.leases.get_mut(&id) {
                            l.expires_at = w.assigned_expires;
                        }
                    }
                    continue;
                }
                let exec_id = next.next_execution_id;
                next.next_execution_id += 1;
                let act_def = &next.brain.actions[usize::from(w.prop.action)];
                let a = next.agents.get_mut(&w.prop.agent).unwrap();
                let exec = RefExec {
                    execution_id: exec_id,
                    activation_id: a.activation_id,
                    action: w.prop.action,
                    target: w.prop.target,
                    resources: w.prop.resources,
                    priority: w.prop.priority,
                    commit_until: future(act_def.min_commit)?,
                    deadline: act_def.max_duration.map(future).transpose()?,
                    lease_ids: w.lease_ids,
                };
                a.channels[usize::from(w.prop.channel)] = Some(exec);
                for (j, pool) in w.prop.quota_pools.into_iter().flatten().enumerate() {
                    let key = next.brain.pools[usize::from(pool)]
                        .partition(a.group, w.prop.target)
                        .unwrap();
                    next.leases.insert(
                        w.lease_ids[j],
                        RefLease {
                            lease_id: w.lease_ids[j],
                            key,
                            owner: (w.prop.agent, a.activation_id, w.prop.channel, exec_id),
                            expires_at: w.assigned_expires,
                        },
                    );
                }
                let delivery = match act_def.delivery {
                    RefDeliveryPolicy::Continuous => RefEffectDelivery::Continuous,
                    RefDeliveryPolicy::DeferredUntilSettlement => {
                        RefEffectDelivery::DeferredUntilSettlement
                    }
                    RefDeliveryPolicy::DeduplicatedEdge => {
                        let ordinal = committed_events[agent_events_start..]
                            .iter()
                            .filter(|ev| {
                                matches!(
                                    ev,
                                    RefIntentEvent::Enter {
                                        agent: ea,
                                        action: eact,
                                        target: et,
                                        ..
                                    } if *ea == w.prop.agent
                                        && *eact == w.prop.action
                                        && *et == w.prop.target
                                )
                            })
                            .count() as u32;
                        RefEffectDelivery::DeduplicatedEdge {
                            origin_tick: tick,
                            scope: a.scope,
                            edge_ordinal: ordinal,
                        }
                    }
                };
                committed_events.push(RefIntentEvent::Enter {
                    agent: w.prop.agent,
                    activation: a.activation_id,
                    channel: w.prop.channel,
                    execution: exec_id,
                    action: w.prop.action,
                    target: w.prop.target,
                    resources: w.prop.resources,
                    delivery,
                });
            }
            wi = end;
        }

        next.pending_feedback.clear();
        next.pending_events.clear();
        next.pending_invalidations.clear();
        next.pending_ext.clear();
        next.pending_external_proposals.clear();

        *self = next;
        let agents = self
            .agents
            .iter()
            .map(|(&id, a)| {
                let ch = a
                    .channels
                    .iter()
                    .map(|e| e.map(|x| (x.action, x.target, x.execution_id)))
                    .collect();
                (id, (a.scope, a.activation_id, a.sleeping, ch))
            })
            .collect();
        Ok(RefCommittedState {
            agents,
            leases: self.leases.clone(),
            stale_feedback,
            committed_events,
        })
    }
}

/// Independent exhaustive ranking for a fresh channel without slot axes.
/// Score every occurrence before deduplicating and sorting the complete set.
pub fn ref_top_k(
    brain: &RefBrain,
    world: &RefWorld,
    agent: u64,
    scope: u16,
    channel: u8,
    scales: &[f32],
    k: usize,
) -> Vec<(u16, RefTarget, f32)> {
    let mut utilities = BTreeMap::new();
    for &id in &brain.scopes[usize::from(scope)].actions {
        let mut action = brain.actions[usize::from(id)].clone();
        if action.channel != channel {
            continue;
        }
        action.weight = ref_saturate_utility(action.weight * scales[usize::from(id)]);
        let targets = if action.targeted {
            world
                .candidates
                .get(&(agent, id))
                .map_or(&[][..], Vec::as_slice)
        } else {
            &[RefTarget::None]
        };
        for &target in targets {
            if action.targeted && target == RefTarget::None
                || action.quota_pools.into_iter().flatten().any(|pool| {
                    brain.pools[usize::from(pool)]
                        .partition(0, target)
                        .is_none()
                })
            {
                continue;
            }
            if let Some(value) = ref_score_pair(&action, agent, target, false, world).unwrap() {
                let best = utilities.entry((id, target)).or_insert(0.0);
                if value > *best {
                    *best = value;
                }
            }
        }
    }
    let mut result: Vec<_> = utilities
        .into_iter()
        .map(|((id, target), value)| (id, target, value))
        .collect();
    result.sort_by_key(|&(id, target, utility)| {
        (
            Reverse(utility.to_bits()),
            Reverse(brain.actions[usize::from(id)].priority),
            id,
            target,
        )
    });
    result.truncate(k);
    result
}

/// Independent inverse CDF. The adapter supplies the specified binary32 exponential.
/// Recompute each prefix separately. With at most 16 Q24 terms the shifted sum fits u64.
pub fn ref_softmax(
    utilities: &[f32],
    temperature: f32,
    ratio: f32,
    draw: u32,
    exp: impl Fn(f32) -> f32,
) -> (usize, Vec<u64>) {
    let max = utilities[0];
    let cutoff = ref_saturate_utility(max * ratio);
    let weights: Vec<u64> = utilities
        .iter()
        .enumerate()
        .map(|(i, &u)| {
            if temperature == 0.0 {
                return u64::from(i == 0);
            }
            if u < cutoff {
                return 0;
            }
            let w = exp((u - max) / temperature);
            (ref_clamp01(w) * (1u32 << 24) as f32) as u64
        })
        .collect();
    let sum: u64 = weights.iter().sum();
    let cdf: Vec<_> = (0..=weights.len())
        .map(|n| (weights[..n].iter().sum::<u64>() << 32) / sum)
        .collect();
    let chosen = cdf
        .iter()
        .skip(1)
        .position(|&end| end > u64::from(draw))
        .unwrap();
    (chosen, cdf.windows(2).map(|w| w[1] - w[0]).collect())
}
