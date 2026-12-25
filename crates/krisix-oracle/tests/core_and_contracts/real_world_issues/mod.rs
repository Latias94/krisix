//! Regression contracts for identity reuse and rollback.
#![forbid(unsafe_code)]

use krisix::{
    brain::{
        CompletionMatch, InputSource, ResponseCurve, SlotValue, SlotWrite, SlotWriteOp,
        TransitionTrigger,
    },
    error::KrisixError,
    iaus::ScoringMode,
    identity::*,
    intent::{ActionFeedback, FeedbackKey, ResourceMask, TaskStatus, UnhandledCompletionPolicy},
    pipeline::{BatchOutput, Kernel, KernelConfig},
    quota::LeaseKey,
    scheduler::AgentEvent,
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
    world::NoopTrace,
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use krisix_oracle::adapter::MapWorld;
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

mod real_world_arbitration;
mod real_world_lifecycle;
mod real_world_validation;
