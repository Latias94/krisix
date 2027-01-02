#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use krisix::{
    brain::{
        ActionDeliveryPolicy, Aggregation, CompletionMatch, InputSource, ResponseCurve, SlotValue,
        SlotWrite, SlotWriteOp, TransitionTrigger,
    },
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, ChannelId, InputKey, PhaseSlot, PoolId, SlotId, TargetKey},
    intent::{
        ActionFeedback, EffectDelivery, EffectId, FeedbackKey, IntentEvent, ResourceMask,
        TaskStatus, UnhandledCompletionPolicy,
    },
    pipeline::{BatchOutput, Kernel, KernelConfig, TickPlan},
    quota::LeaseKey,
    scheduler::{AgentEvent, AgentInvalidation, ExtensionMandatoryItem, MandatoryLimits},
    score::{NormalizedScore, UtilityValue},
    snapshot::KrisixSnapshot,
    tick::{Tick, TickDelta},
    world::{Candidate, CandidateBatch, NoopTrace, TraceEvent, TraceSink, WorldView},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder, BuiltBrain};
use krisix_oracle::{
    adapter::{MapWorld, SplitMix64, assert_matches_reference, to_ref_brain},
    ddmin,
    failure::FailureClass,
    m1_ref::{RefFeedback, RefKernel},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

/// Lightweight procedural world for 10,000-agent differential qualification without huge maps.
struct Procedural10kWorld {
    tick: u64,
    candidates: [Candidate; 4],
}

impl Procedural10kWorld {
    fn new(tick: u64) -> Self {
        Self {
            tick,
            candidates: [
                Candidate {
                    target: TargetKey::Slot(SlotId(1)),
                },
                Candidate {
                    target: TargetKey::Slot(SlotId(2)),
                },
                Candidate {
                    target: TargetKey::Slot(SlotId(3)),
                },
                Candidate {
                    target: TargetKey::Slot(SlotId(4)),
                },
            ],
        }
    }

    fn eval_raw(tick: u64, agent: u64, target_salt: u64, input: u16) -> f32 {
        let mut h = agent.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ tick.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ target_salt.wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ u64::from(input).wrapping_mul(131);
        h ^= h >> 30;
        ((h % 901) + 100) as f32 / 1000.0
    }
}

impl WorldView for Procedural10kWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let salt = match target {
            TargetKey::None => 0,
            TargetKey::Entity(e) => e,
            TargetKey::Positioned { .. } => {
                let mut h = krisix::snapshot::CanonicalHasher::new(b"torture.target");
                h.update_target_key(target);
                u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
            }
            TargetKey::Slot(SlotId(s)) => u64::from(s) + 1000,
            TargetKey::Cell(c) => (c.local_x as u64) << 16 | (c.local_y as u64),
        };
        NormalizedScore::try_new(Self::eval_raw(self.tick, agent.0, salt, input.0))
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&self.candidates)
    }
}

fn build_rich_m1_brain() -> BuiltBrain {
    let mut b = BrainBuilder::new(2, 4);
    let cover_pool = b.add_quota_pool("cover_slot", 1, krisix::brain::QuotaKeying::ByTargetSlot);
    let squad_pool = b.add_quota_pool("attack_token", 4, krisix::brain::QuotaKeying::Global);
    let tr_step = b.add_transient_slot("cursor", SlotValue::Int(0));
    let pe_done = b.add_persistent_slot("completed", SlotValue::Int(0));

    let patrol = b.add_scope("patrol", None, UnhandledCompletionPolicy::Stay);
    let combat = b.add_scope("combat", Some(patrol), UnhandledCompletionPolicy::FailScope);

    let act_patrol = b.add_action(
        "patrol_move",
        ActionDraft::new(ChannelId(0))
            .priority(5)
            .resources(ResourceMask(0b01))
            .min_commit(TickDelta(2))
            .max_duration(TickDelta(6))
            .delivery(ActionDeliveryPolicy::Continuous)
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::Linear {
                    y0: NormalizedScore::try_new(0.1).unwrap(),
                    y1: NormalizedScore::try_new(0.9).unwrap(),
                },
            ),
    );
    let act_cover = b.add_action(
        "take_cover",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .resources(ResourceMask(0b01))
            .aggregation(Aggregation::CompensatedProduct)
            .hysteresis(
                UtilityValue::try_new(1.15).unwrap(),
                UtilityValue::try_new(0.05).unwrap(),
            )
            .quota(cover_pool, TickDelta(4))
            .cooldown(TickDelta(2))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(1)),
                ResponseCurve::Smoothstep {
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            )
            .consideration(
                InputSource::Agent(InputKey(0)),
                ResponseCurve::RationalSigmoid {
                    k: 3.0,
                    y0: NormalizedScore::try_new(0.1).unwrap(),
                    y1: NormalizedScore::ONE,
                },
            ),
    );
    let act_attack = b.add_action(
        "fire",
        ActionDraft::new(ChannelId(1))
            .targeted(true)
            .priority(12)
            .resources(ResourceMask(0b10))
            .aggregation(Aggregation::Product)
            .weight(UtilityValue::try_new(1.5).unwrap())
            .quota(squad_pool, TickDelta(3))
            .max_duration(TickDelta(5))
            .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
            .consideration(
                InputSource::TargetPaired(InputKey(2)),
                ResponseCurve::Polynomial {
                    exponent: 2,
                    y0: NormalizedScore::try_new(0.05).unwrap(),
                    y1: NormalizedScore::ONE,
                },
            ),
    );

    b.scope_action(patrol, act_patrol);
    b.scope_action(patrol, act_cover);
    b.scope_action(combat, act_cover);
    b.scope_action(combat, act_attack);

    b.add_transition(
        patrol,
        combat,
        10,
        10,
        TransitionTrigger::OnEvent(99),
        &[
            SlotWrite {
                key: krisix::brain::SlotKey::Transient(tr_step.0),
                op: SlotWriteOp::Set(SlotValue::Int(1)),
            },
            SlotWrite {
                key: krisix::brain::SlotKey::Persistent(pe_done.0),
                op: SlotWriteOp::AddInt(1),
            },
        ],
    );
    b.add_transition(
        combat,
        patrol,
        5,
        5,
        TransitionTrigger::OnCompletion {
            channel: ChannelId(1),
            action: None,
            status: CompletionMatch::Success,
        },
        &[SlotWrite {
            key: krisix::brain::SlotKey::Persistent(pe_done.0),
            op: SlotWriteOp::AddInt(1),
        }],
    );

    b.build().unwrap()
}

mod admission_and_reference;
mod rollback;
mod workers;
