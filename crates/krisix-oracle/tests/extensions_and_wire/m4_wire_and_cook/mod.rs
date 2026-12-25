//! M4 Frozen Wire v1 (`KRISIXBN v1`, `KRISIXCP v1` & `KRISIXDL v1`), `krisix-cook` bundler, cross-layout
//! portable checkpoints, joint failure injection, and hostile payload suite (ADR-0007, ADR-0008).
#![forbid(unsafe_code)]

use krisix::{
    brain::{InputSource, ResponseCurve, SlotValue},
    error::KrisixError,
    iaus::ScoringMode,
    identity::{ActionId, AgentId, CellKey, ChannelId, InputKey, PhaseSlot, SlotId, TargetKey},
    intent::UnhandledCompletionPolicy,
    pipeline::{BatchOutput, Kernel, KernelConfig},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
    snapshot::{SnapshotContract, StageId},
    tick::{Tick, TickDelta},
    wire::{
        EnvelopeView, KRISIXBN_MAGIC, KRISIXCP_MAGIC, SectionFlags, SectionKind, SectionWriter,
        WireError, WireLimits,
    },
    wire_codec::{
        CORE_SCHEMA_VERSION, decode_brain_envelope_owned, decode_brain_payload_owned,
        decode_core_checkpoint_into, decode_snapshot_payload_into, encode_core_checkpoint,
        encode_snapshot_payload, snapshot_payload_len,
    },
    world::{NoopTrace, TraceEvent},
};
use krisix_cook::{
    BundleExtras, CookError, DecodeOptions,
    builder::{ActionDraft, BrainBuilder},
    cook_brain, cook_bundle, decode_bundle, extract_debug_symbols,
    htn_builder::{HtnDomainBuilder, PrimitiveDraft},
    symbols::DebugSymbolTable,
};
use krisix_htn::{
    PlannerLimits,
    domain::TaskId,
    planner::{HtnPlanner, StepCommitOutcome},
    wire_section::{
        HTN_SCHEMA_VERSION, decode_domain_payload_owned, decode_htn_checkpoint_into,
        encode_htn_checkpoint, htn_checkpoint_len,
    },
};
use krisix_oracle::{adapter::SplitMix64, inspect_cooked};
use krisix_spatial::{
    FieldLayoutSkew, UpdatePolicy,
    eqs::{EqsPool, EqsRequest, EqsRestartPolicy},
    graph::{GraphConfig, TacticalGraphField},
    grid::{ChunkedGridField, FloorPortal, GridConfig},
    wire_section::{
        SPATIAL_SCHEMA_VERSION, decode_eqs_checkpoint_into, decode_graph_checkpoint_into,
        decode_grid_config, encode_eqs_checkpoint, encode_graph_checkpoint, encode_grid_checkpoint,
        eqs_checkpoint_len, graph_checkpoint_len, grid_checkpoint_len, prepare_grid_wire_restore,
        publish_grid_wire_restore,
    },
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

#[path = "../../support/wire.rs"]
mod wire_fixture;
use wire_fixture::{StaticWorld, build_rich_htn_domain};

fn build_rich_core_brain() -> krisix_cook::builder::BuiltBrain {
    wire_fixture::rich_core_builder().0.build().unwrap()
}

mod regressions;

mod roundtrips;
mod transactions;
mod validation;
