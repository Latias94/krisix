//! Offline brain cooking, Wire v1 `KRISIXBN v1` asset emission, and debug symbol hydration.
//!
//! `krisix-cook` sits at depth 2 of the Krisix workspace DAG and is the **only** published crate
//! that may depend on both `krisix-spatial` and `krisix-htn`, and the **only** crate that exposes
//! optional `serde` support. Runtime games can either cook assets offline in build tools and load
//! only the lightweight `KRISIXBN v1` bytes at runtime, or embed `krisix-cook` directly in tools
//! and editor sandboxes.
//!
//! # Modules & Capabilities
//!
//! - [`builder`]: Fluent [`builder::BrainBuilder`] and [`builder::ActionDraft`] authoring API.
//! - `htn_builder` (under `alloc` + `htn`): Fluent `HtnDomainBuilder` and `PrimitiveDraft`.
//! - [`cook_brain`], [`cook_bundle`], [`decode_bundle`]: Cross-asset validation and single-pass
//!   `KRISIXBN v1` bundle encoding/decoding.
//! - [`diff`] (under `alloc`): Structural `KRISIXCP v1` checkpoint diffing
//!   (`diff_checkpoints`, `CheckpointDiff`, `SectionDiff`, `FieldDiff`).
//! - [`symbols`]: Optional `DEBUG_SYMBOLS` section extraction and trace/intent hydration.
//! - `serde` feature: Enables `serde::Serialize` / `serde::Deserialize` on `CookedBrain` and
//!   `DebugSymbolTable`, and `serde::Serialize` on `HydratedTrace`, `CheckpointDiff`,
//!   `SectionComparison`, `SectionDiff`, and `FieldDiff`.
//!
//! # Feature Flags
//!
//! | Feature | Default | Effect |
//! | --- | --- | --- |
//! | `std` | **on** | Implies `alloc`. |
//! | `alloc` | via `std` | Enables builders, `cook_brain`, `cook_bundle`, `decode_bundle`, `diff`, and `symbols`. |
//! | `spatial` | off | Enables `SPATIAL_GRID` sections in `BundleExtras`, `DecodeOptions`, and `DecodedBundle`. |
//! | `htn` | off | Enables `htn_builder` and cross-validated `HTN_DOMAIN` bundle sections. |
//! | `serde` | off | Adds `serde` traits on `CookedBrain`, `DebugSymbolTable`, `HydratedTrace`, and checkpoint diff reports. |
//!
//! # Quick Example (Build, Cook, Decode, Run & Hydrate)
//!
//! ```rust
//! # #[cfg(all(feature = "alloc", feature = "htn"))]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use krisix::prelude::*;
//! use krisix_cook::prelude::*;
//! use krisix_htn::prelude::*;
//!
//! let _fp = DeterministicFpGuard::enter();
//!
//! // 1. Author a Core brain and a matching HTN domain offline.
//! let mut bb = BrainBuilder::new(1, 1);
//! let root = bb.add_scope("combat", None, UnhandledCompletionPolicy::Stay);
//! let patrol = bb.add_action(
//!     "patrol",
//!     ActionDraft::new(ChannelId(0))
//!         .priority(10)
//!         .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
//! );
//! bb.scope_action(root, patrol);
//! bb.add_input_name(InputKey(0), "alertness");
//! let built = bb.build()?;
//!
//! let mut hb = HtnDomainBuilder::new();
//! let _done = hb.add_bool_fact("done", false);
//! let step = hb.add_primitive("patrol_step", PrimitiveDraft::new(patrol.0));
//! let htn_dom = hb.build()?;
//!
//! // 2. Cross-validate and cook into a frozen KRISIXBN v1 bundle (with debug symbols).
//! let cooked = cook_bundle(
//!     &built,
//!     BundleExtras::new()
//!         .with_htn_domain(&htn_dom)
//!         .with_symbols(true),
//! )?;
//!
//! // 3. Decode the bundle in one pass at runtime (fixed arity across all feature sets).
//! let decoded = decode_bundle(&cooked.0, &WireLimits::default(), DecodeOptions::new())?;
//! assert_eq!(decoded.brain.hash(), built.brain.hash());
//! assert_eq!(
//!     decoded.symbols.as_ref().unwrap().input_name(InputKey(0)),
//!     Some("alertness")
//! );
//!
//! // 4. Run a joint Core + HTN tick with `prepared_verdict` before publish.
//! struct World;
//! impl WorldView for World {
//!     fn read_input(
//!         &self,
//!         _agent: AgentId,
//!         _target: TargetKey,
//!         _input: InputKey,
//!     ) -> Result<NormalizedScore, KrisixError> {
//!         NormalizedScore::try_new(0.25)
//!     }
//! }
//!
//! let mut kernel = Kernel::new_owned(
//!     &decoded.brain,
//!     KernelConfig::for_brain(&decoded.brain, 8, 4),
//! )?;
//! kernel.spawn_agent(AgentId(1), PhaseSlot(0))?;
//!
//! let dom = decoded.htn_domain.unwrap();
//! let mut planner = HtnPlanner::new_owned(
//!     &dom,
//!     PlannerLimits {
//!         max_depth: 4,
//!         max_frames: 8,
//!         max_facts: 4,
//!         max_expansions: 16,
//!         max_plan_steps: 4,
//!         max_undo_entries: 16,
//!     },
//!     AgentId(1),
//! )?;
//! planner.begin_plan(step.0, Tick(0), TickDelta(4), false)?;
//! assert_eq!(planner.step_plan(Tick(0), 8).0, PlanOutcome::Ready);
//! planner.commit(Tick(1), StepCommitOutcome::None)?;
//!
//! if let Some(prop) =
//!     planner.propose_current_step(&decoded.brain.actions()[0], UtilityValue::ONE, false)?
//! {
//!     kernel.push_external_proposal(prop)?;
//! }
//! let mut batch = kernel.alloc_batch_output(false);
//! let mut trace = NoopTrace;
//! let plan = kernel.plan_tick(&World, Tick(1), 8, &mut trace, None)?;
//! kernel.run_batch(
//!     &plan,
//!     plan.worker_range(0, 1),
//!     &World,
//!     SimdMode::Auto,
//!     ScoringMode::Pruned,
//!     &mut batch,
//! )?;
//! let prepared_k = kernel.prepare_commit(&plan, core::slice::from_ref(&batch))?;
//! let verdict = kernel
//!     .prepared_verdict(&prepared_k, AgentId(1), ChannelId(0))?
//!     .expect("proposal verdict available before publish");
//! let outcome = if verdict.accepted {
//!     StepCommitOutcome::AcceptedInFlight(
//!         verdict.feedback_key.expect("accepted verdict carries feedback key"),
//!     )
//! } else {
//!     StepCommitOutcome::Rejected
//! };
//! let prepared_h = planner.prepare_commit(Tick(1), outcome)?;
//! let _report = kernel.publish_commit(prepared_k, core::slice::from_ref(&batch), &mut trace, None);
//! planner.publish_commit(prepared_h);
//! assert!(planner.is_active_step_in_flight());
//! Ok(())
//! # }
//! # #[cfg(not(all(feature = "alloc", feature = "htn")))]
//! # fn main() {}
//! ```
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

use krisix::wire::WireError;
#[cfg(feature = "alloc")]
use krisix::{
    wire::{EnvelopeView, KRISIXBN_MAGIC, SectionFlags, SectionKind, SectionWriter, WireLimits},
    wire_codec::{CORE_SCHEMA_VERSION, brain_payload_len, encode_brain_payload},
};

/// Asset validation and output errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CookError {
    /// Invalid action, scope or input binding.
    InvalidBrain,
    /// Asset exceeds a declared bound.
    CapacityExceeded,
    /// Invalid spatial definition.
    #[cfg(feature = "spatial")]
    Spatial(krisix_spatial::SpatialError),
    /// Invalid planner definition.
    #[cfg(feature = "htn")]
    Htn(krisix_htn::HtnError),
    /// Output envelope error.
    Wire(WireError),
}

impl From<WireError> for CookError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

#[cfg(feature = "spatial")]
impl From<krisix_spatial::SpatialError> for CookError {
    fn from(e: krisix_spatial::SpatialError) -> Self {
        Self::Spatial(e)
    }
}

#[cfg(feature = "htn")]
impl From<krisix_htn::HtnError> for CookError {
    fn from(e: krisix_htn::HtnError) -> Self {
        Self::Htn(e)
    }
}

impl core::fmt::Display for CookError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidBrain => f.write_str("krisix-cook invalid brain or cross-asset binding"),
            Self::CapacityExceeded => f.write_str("krisix-cook asset exceeds declared capacity"),
            #[cfg(feature = "spatial")]
            Self::Spatial(e) => write!(f, "krisix-cook spatial error: {e}"),
            #[cfg(feature = "htn")]
            Self::Htn(e) => write!(f, "krisix-cook HTN error: {e}"),
            Self::Wire(e) => write!(f, "krisix-cook wire error: {e}"),
        }
    }
}

impl core::error::Error for CookError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            #[cfg(feature = "spatial")]
            Self::Spatial(e) => Some(e),
            #[cfg(feature = "htn")]
            Self::Htn(e) => Some(e),
            Self::Wire(e) => Some(e),
            _ => None,
        }
    }
}

/// Owned cooked brain bytes (`KRISIXBN v1`). Binding still validates all required sections.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CookedBrain(pub Vec<u8>);

pub mod builder;
#[cfg(feature = "alloc")]
pub mod diff;
#[cfg(all(feature = "alloc", feature = "htn"))]
pub mod htn_builder;
pub mod lower;
pub mod symbols;
pub mod validate;

/// Commonly imported types for authoring and cooking Krisix assets offline.
pub mod prelude {
    pub use crate::CookError;
    #[cfg(all(feature = "alloc", feature = "htn"))]
    pub use crate::htn_builder::{
        BuiltHtnDomain, FactHandle, HtnDomainBuilder, PrimitiveDraft, TaskHandle,
    };
    #[cfg(feature = "alloc")]
    pub use crate::{
        BundleExtras, CookedBrain, DecodeOptions, DecodedBundle,
        builder::{
            ActionDraft, ActionHandle, BrainBuilder, BuiltBrain, LutHandle, PersistentSlotHandle,
            PoolHandle, ScopeHandle, TransientSlotHandle,
        },
        cook_brain, cook_bundle, decode_bundle,
        diff::{
            self, CheckpointDiff, DiffOptions, FieldDiff, SectionComparison, SectionDiff,
            diff_checkpoints,
        },
        extract_debug_symbols,
        symbols::{DebugSymbolTable, HydratedTrace},
    };
}

/// Cook a validated [builder::BuiltBrain] into a frozen `KRISIXBN v1` envelope.
///
/// Always emits `SectionKind::CORE` (`SectionFlags::REQUIRED`, schema 1).
/// When `include_symbols` is `true`, appends `SectionKind::DEBUG_SYMBOLS` (`SectionFlags::OPTIONAL`, schema 1).
#[cfg(feature = "alloc")]
pub fn cook_brain(
    built: &builder::BuiltBrain,
    include_symbols: bool,
) -> Result<CookedBrain, CookError> {
    cook_bundle(built, BundleExtras::new().with_symbols(include_symbols))
}

/// Optional extension sections bundled into a unified `KRISIXBN v1` envelope.
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
pub struct BundleExtras<'a> {
    /// Optional spatial 2.5D grid config (encoded as `REQUIRED` `SectionKind::SPATIAL_GRID`,
    /// strictly excluding physical `FieldLayoutSkew` and page pool sizing).
    #[cfg(feature = "spatial")]
    pub spatial_grid: Option<&'a krisix_spatial::grid::GridConfig>,
    /// Optional compiled HTN domain (encoded as `REQUIRED` `SectionKind::HTN_DOMAIN`).
    #[cfg(feature = "htn")]
    pub htn_domain: Option<&'a htn_builder::BuiltHtnDomain>,
    /// Whether to append optional `SectionKind::DEBUG_SYMBOLS`.
    pub include_symbols: bool,
    _marker: core::marker::PhantomData<&'a ()>,
}

#[cfg(feature = "alloc")]
impl<'a> BundleExtras<'a> {
    /// Create empty bundle extras (Core brain only, no debug symbols).
    pub const fn new() -> Self {
        Self {
            #[cfg(feature = "spatial")]
            spatial_grid: None,
            #[cfg(feature = "htn")]
            htn_domain: None,
            include_symbols: false,
            _marker: core::marker::PhantomData,
        }
    }

    /// Attach a `REQUIRED` 2.5D spatial grid config section.
    #[cfg(feature = "spatial")]
    pub const fn with_spatial_grid(mut self, cfg: &'a krisix_spatial::grid::GridConfig) -> Self {
        self.spatial_grid = Some(cfg);
        self
    }

    /// Attach a `REQUIRED` compiled HTN domain section.
    #[cfg(feature = "htn")]
    pub const fn with_htn_domain(mut self, domain: &'a htn_builder::BuiltHtnDomain) -> Self {
        self.htn_domain = Some(domain);
        self
    }

    /// Toggle inclusion of the optional `SectionKind::DEBUG_SYMBOLS` table.
    pub const fn with_symbols(mut self, include: bool) -> Self {
        self.include_symbols = include;
        self
    }
}

/// Decoded contents of a `KRISIXBN v1` asset bundle loaded via [decode_bundle].
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub struct DecodedBundle {
    /// Validated Core compiled brain.
    pub brain: krisix::brain::CompiledBrain<'static>,
    /// Optional decoded 2.5D spatial grid config (bound with local `FieldLayoutSkew` & pool pages).
    #[cfg(feature = "spatial")]
    pub spatial_grid: Option<krisix_spatial::grid::GridConfig>,
    /// Optional validated compiled HTN domain.
    #[cfg(feature = "htn")]
    pub htn_domain: Option<krisix_htn::domain::CompiledDomain<'static>>,
    /// Optional offline debug symbol table (never affects simulation state).
    pub symbols: Option<symbols::DebugSymbolTable>,
}

/// Local host options for [decode_bundle] (keeps arity fixed across Cargo feature combinations).
#[cfg(feature = "alloc")]
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Local host physical tile layout skew applied if a `SectionKind::SPATIAL_GRID` section is present.
    #[cfg(feature = "spatial")]
    pub spatial_skew: krisix_spatial::FieldLayoutSkew,
    /// Local host Tile-CoW page pool budget applied if a `SectionKind::SPATIAL_GRID` section is present.
    #[cfg(feature = "spatial")]
    pub spatial_tile_pool_pages: usize,
}

#[cfg(feature = "alloc")]
impl Default for DecodeOptions {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "alloc")]
impl DecodeOptions {
    /// Create default decode options (`FieldLayoutSkew(0)` and `0` pool pages when `spatial` is enabled).
    pub const fn new() -> Self {
        Self {
            #[cfg(feature = "spatial")]
            spatial_skew: krisix_spatial::FieldLayoutSkew(0),
            #[cfg(feature = "spatial")]
            spatial_tile_pool_pages: 0,
        }
    }

    /// Supply local host physical storage parameters for decoding a `SectionKind::SPATIAL_GRID` section.
    #[cfg(feature = "spatial")]
    pub const fn with_spatial(
        mut self,
        skew: krisix_spatial::FieldLayoutSkew,
        tile_pool_pages: usize,
    ) -> Self {
        self.spatial_skew = skew;
        self.spatial_tile_pool_pages = tile_pool_pages;
        self
    }
}

/// Shared cross-asset validator verifying that every HTN primitive task matches its bound Core
/// action's existence, `targeted` contract, and `keyed_by_target_slot` quota-pool requirement.
#[cfg(all(feature = "alloc", feature = "htn"))]
fn validate_htn_against_brain(
    brain: &krisix::brain::CompiledBrain<'_>,
    facts: &[krisix_htn::domain::FactDef],
    tasks: &[krisix_htn::domain::TaskDef],
    effects: &[krisix_htn::domain::FactEffect],
) -> Result<(), CookError> {
    use krisix::identity::TargetKey;
    use krisix_htn::{FactValue, domain::FactEffectOp};

    // A different primitive may write a target consumed by a slot-keyed action.
    let mut slot_facts = vec![false; facts.len()];
    for task in tasks {
        if let krisix_htn::domain::TaskDef::Primitive {
            action,
            default_target,
            target_fact,
            ..
        } = *task
        {
            let Some(act_def) = brain.actions().get(usize::from(action.0)) else {
                return Err(CookError::InvalidBrain);
            };
            let keyed = act_def
                .quota_pool
                .and_then(|id| brain.quota_pools().get(usize::from(id.0)))
                .is_some_and(|pool| pool.keyed_by_target_slot);
            if let Some(fk) = target_fact {
                let Some(fdef) = facts.get(usize::from(fk.0)) else {
                    return Err(CookError::InvalidBrain);
                };
                if fdef.kind != krisix_htn::FactKind::Target || !act_def.targeted {
                    return Err(CookError::InvalidBrain);
                }
                if keyed {
                    if !matches!(
                        fdef.default,
                        FactValue::Target(TargetKey::Slot(_) | TargetKey::None)
                    ) {
                        return Err(CookError::InvalidBrain);
                    }
                    slot_facts[usize::from(fk.0)] = true;
                }
            } else if act_def.targeted != (default_target != TargetKey::None)
                || (keyed && !matches!(default_target, TargetKey::Slot(_)))
            {
                return Err(CookError::InvalidBrain);
            }
        }
    }
    for effect in effects {
        if slot_facts.get(usize::from(effect.key.0)) == Some(&true)
            && matches!(
                effect.op,
                FactEffectOp::Set(FactValue::Target(TargetKey::Entity(_) | TargetKey::Cell(_)))
            )
        {
            return Err(CookError::InvalidBrain);
        }
    }
    Ok(())
}

/// Cook a full `KRISIXBN v1` asset bundle containing Core brain plus optional Spatial, HTN, and
/// debug symbol sections in strictly ascending `SectionKind` directory order.
///
/// When `htn` is enabled and `extras.htn_domain` is present, validates cross-asset consistency:
/// every HTN primitive task's `ActionId` must exist in `built.brain` and satisfy its `targeted`
/// and `keyed_by_target_slot` quota-pool contracts.
#[cfg(feature = "alloc")]
pub fn cook_bundle(
    built: &builder::BuiltBrain,
    extras: BundleExtras<'_>,
) -> Result<CookedBrain, CookError> {
    #[cfg(feature = "htn")]
    if let Some(dom) = extras.htn_domain {
        validate_htn_against_brain(&built.brain, dom.facts(), dom.tasks(), dom.effects())?;
    }

    let core_len = brain_payload_len(&built.brain).map_err(CookError::Wire)?;
    let mut core_payload = vec![0u8; core_len];
    let n = encode_brain_payload(&built.brain, &mut core_payload).map_err(CookError::Wire)?;
    core_payload.truncate(n);

    #[cfg(feature = "spatial")]
    let spatial_payload = match extras.spatial_grid {
        Some(cfg) => {
            let slen = krisix_spatial::wire_section::grid_config_payload_len(cfg)
                .map_err(CookError::Spatial)?;
            let mut buf = vec![0u8; slen];
            let wn = krisix_spatial::wire_section::encode_grid_config(cfg, &mut buf)
                .map_err(CookError::Spatial)?;
            buf.truncate(wn);
            Some(buf)
        }
        None => None,
    };

    #[cfg(feature = "htn")]
    let htn_payload = match extras.htn_domain {
        Some(dom) => Some(dom.encode_wire_payload()?),
        None => None,
    };

    let sym_payload = if extras.include_symbols {
        Some(built.symbols.encode_payload()?)
    } else {
        None
    };

    let mut sections: Vec<(SectionKind, u16, SectionFlags, Vec<u8>)> = Vec::new();
    sections.push((
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        core_payload,
    ));
    #[cfg(feature = "spatial")]
    if let Some(p) = spatial_payload {
        sections.push((
            SectionKind::SPATIAL_GRID,
            krisix_spatial::wire_section::SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            p,
        ));
    }
    #[cfg(feature = "htn")]
    if let Some(p) = htn_payload {
        sections.push((
            SectionKind::HTN_DOMAIN,
            krisix_htn::wire_section::HTN_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            p,
        ));
    }
    if let Some(p) = sym_payload {
        sections.push((
            SectionKind::DEBUG_SYMBOLS,
            symbols::DEBUG_SYMBOLS_SCHEMA_VERSION,
            SectionFlags::OPTIONAL,
            p,
        ));
    }

    let section_count = u32::try_from(sections.len()).map_err(|_| CookError::CapacityExceeded)?;
    let mut payload_total = 0usize;
    for s in &sections {
        payload_total = payload_total
            .checked_add(s.3.len())
            .ok_or(CookError::Wire(WireError::Overflow))?;
    }
    let total_len =
        SectionWriter::envelope_len(section_count, payload_total).map_err(CookError::Wire)?;
    let mut env = vec![0u8; total_len];
    let mut writer =
        SectionWriter::new(&mut env, KRISIXBN_MAGIC, section_count).map_err(CookError::Wire)?;
    for (kind, ver, flags, payload) in &sections {
        writer
            .push(*kind, *ver, *flags, payload)
            .map_err(CookError::Wire)?;
    }
    let finished_len = writer.finish().map_err(CookError::Wire)?.len();
    env.truncate(finished_len);
    Ok(CookedBrain(env))
}

/// Decode a `KRISIXBN v1` asset bundle in a single validated envelope pass.
///
/// Uses [DecodeOptions] so the function signature remains identical across all Cargo feature
/// combinations (preserving Cargo feature additivity). When `htn` is enabled and a
/// `SectionKind::HTN_DOMAIN` section is present, runs the exact same cross-asset validation
/// against the decoded Core brain as [cook_bundle].
#[cfg(feature = "alloc")]
pub fn decode_bundle(
    bytes: &[u8],
    limits: &WireLimits,
    options: DecodeOptions,
) -> Result<DecodedBundle, CookError> {
    #[cfg(not(feature = "spatial"))]
    let _ = options;
    let view = EnvelopeView::parse_with_support(bytes, limits, |kind, ver| {
        #[cfg(feature = "spatial")]
        if kind == SectionKind::SPATIAL_GRID
            && ver == krisix_spatial::wire_section::SPATIAL_SCHEMA_VERSION
        {
            return true;
        }
        #[cfg(feature = "htn")]
        if kind == SectionKind::HTN_DOMAIN && ver == krisix_htn::wire_section::HTN_SCHEMA_VERSION {
            return true;
        }
        let _ = (kind, ver);
        false
    })
    .map_err(CookError::Wire)?;
    if view.header().magic != KRISIXBN_MAGIC {
        return Err(CookError::Wire(WireError::InvalidMagic));
    }
    let (core_entry, core_payload) =
        view.section_entry(SectionKind::CORE)
            .ok_or(CookError::Wire(WireError::MissingSection(
                SectionKind::CORE,
            )))?;
    if core_entry.schema_version != CORE_SCHEMA_VERSION {
        return Err(CookError::Wire(WireError::UnsupportedVersion));
    }
    let brain = krisix::wire_codec::decode_brain_payload_owned(core_payload)
        .map_err(validate::map_bind_error)?;

    #[cfg(feature = "spatial")]
    let spatial_grid = match view.section_entry(SectionKind::SPATIAL_GRID) {
        Some((e, payload)) => {
            if e.schema_version != krisix_spatial::wire_section::SPATIAL_SCHEMA_VERSION {
                return Err(CookError::Wire(WireError::UnsupportedVersion));
            }
            Some(
                krisix_spatial::wire_section::decode_grid_config(
                    payload,
                    options.spatial_skew,
                    options.spatial_tile_pool_pages,
                )
                .map_err(CookError::Spatial)?,
            )
        }
        None => None,
    };

    #[cfg(feature = "htn")]
    let htn_domain = match view.section_entry(SectionKind::HTN_DOMAIN) {
        Some((e, payload)) => {
            if e.schema_version != krisix_htn::wire_section::HTN_SCHEMA_VERSION {
                return Err(CookError::Wire(WireError::UnsupportedVersion));
            }
            let dom = krisix_htn::wire_section::decode_domain_payload_owned(payload)
                .map_err(CookError::Htn)?;
            validate_htn_against_brain(&brain, dom.facts(), dom.tasks(), dom.effects())?;
            Some(dom)
        }
        None => None,
    };

    let symbols = match view.section_entry(SectionKind::DEBUG_SYMBOLS) {
        Some((e, payload)) if e.schema_version == symbols::DEBUG_SYMBOLS_SCHEMA_VERSION => {
            Some(symbols::DebugSymbolTable::decode_payload(payload)?)
        }
        // `DEBUG_SYMBOLS` is OPTIONAL metadata: skip unknown future schema versions during
        // bundle decoding (explicit `extract_debug_symbols` remains strict).
        Some(_) | None => None,
    };

    Ok(DecodedBundle {
        brain,
        #[cfg(feature = "spatial")]
        spatial_grid,
        #[cfg(feature = "htn")]
        htn_domain,
        symbols,
    })
}

/// Extract and decode the optional `SectionKind::DEBUG_SYMBOLS` table from a `KRISIXBN v1` asset.
///
/// Tolerates required extension sections so offline tools can inspect symbols without loading
/// every extension runtime.
#[cfg(feature = "alloc")]
pub fn extract_debug_symbols(
    bytes: &[u8],
    limits: &WireLimits,
) -> Result<Option<symbols::DebugSymbolTable>, CookError> {
    let view =
        EnvelopeView::parse_with_support(bytes, limits, |_, _| true).map_err(CookError::Wire)?;
    if view.header().magic != KRISIXBN_MAGIC {
        return Err(CookError::Wire(WireError::InvalidMagic));
    }
    let Some((entry, payload)) = view.section_entry(SectionKind::DEBUG_SYMBOLS) else {
        return Ok(None);
    };
    if entry.schema_version != symbols::DEBUG_SYMBOLS_SCHEMA_VERSION {
        return Err(CookError::Wire(WireError::UnsupportedVersion));
    }
    symbols::DebugSymbolTable::decode_payload(payload).map(Some)
}

#[cfg(feature = "serde")]
impl serde::Serialize for CookedBrain {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CookedBrain {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BytesVisitor;
        impl<'de> serde::de::Visitor<'de> for BytesVisitor {
            type Value = CookedBrain;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("a byte buffer or sequence of u8 containing a KRISIXBN v1 envelope")
            }

            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(CookedBrain(v.to_vec()))
            }

            fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(CookedBrain(v))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1 << 20));
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(CookedBrain(out))
            }
        }
        deserializer.deserialize_byte_buf(BytesVisitor)
    }
}

#[cfg(all(test, feature = "alloc", feature = "htn"))]
mod target_fact_tests {
    use super::prelude::*;
    use alloc::vec;
    use krisix::{
        prelude::*,
        wire_codec::{brain_payload_len, encode_brain_payload},
    };
    use krisix_htn::prelude::*;

    fn assets(default: TargetKey, write: Option<TargetKey>) -> (BuiltBrain, BuiltHtnDomain) {
        let mut brain = BrainBuilder::new(1, 1);
        let scope = brain.add_scope("root", None, UnhandledCompletionPolicy::Stay);
        let pool = brain.add_quota_pool("cover", 1, true);
        let action = brain.add_action(
            "reserve",
            ActionDraft::new(ChannelId(0))
                .targeted(true)
                .quota(pool, TickDelta(2))
                .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
        );
        brain.scope_action(scope, action);
        let mut domain = HtnDomainBuilder::new();
        let target = domain.add_target_fact("target", default);
        domain.add_primitive("reserve", PrimitiveDraft::new(action.0).target_fact(target));
        if let Some(value) = write {
            domain.add_primitive(
                "update",
                PrimitiveDraft::new(action.0)
                    .target(TargetKey::Slot(SlotId(1)))
                    .effect(FactEffect {
                        key: target.0,
                        op: FactEffectOp::Set(FactValue::Target(value)),
                        effect_type: EffectType::PlanOnly,
                    }),
            );
        }
        (brain.build().unwrap(), domain.build().unwrap())
    }

    #[test]
    fn slot_quota_rejects_non_slot_defaults_and_writes_on_cook_and_decode() {
        let _fp = DeterministicFpGuard::enter();
        let cell = CellKey {
            chunk_x: 0,
            chunk_y: 0,
            floor: 0,
            local_x: 0,
            local_y: 0,
        };
        for bad in [TargetKey::Entity(7), TargetKey::Cell(cell)] {
            for (default, write) in [(bad, None), (TargetKey::None, Some(bad))] {
                let (built, domain) = assets(default, write);
                assert_eq!(
                    cook_bundle(&built, BundleExtras::new().with_htn_domain(&domain)),
                    Err(CookError::InvalidBrain)
                );
                // Encode the individually valid sections without invoking cook_bundle.
                let htn = domain.encode_wire_payload().unwrap();
                let len = brain_payload_len(&built.brain).unwrap() + htn.len();
                let mut buf = vec![0; SectionWriter::envelope_len(2, len).unwrap()];
                let mut w = SectionWriter::new(&mut buf, KRISIXBN_MAGIC, 2).unwrap();
                w.push_with(SectionKind::CORE, 1, SectionFlags::REQUIRED, |out| {
                    encode_brain_payload(&built.brain, out)
                })
                .unwrap();
                w.push(SectionKind::HTN_DOMAIN, 1, SectionFlags::REQUIRED, &htn)
                    .unwrap();
                assert_eq!(
                    decode_bundle(
                        w.finish().unwrap(),
                        &WireLimits::default(),
                        DecodeOptions::new()
                    )
                    .unwrap_err(),
                    CookError::InvalidBrain
                );
            }
        }
    }

    #[test]
    fn slot_quota_allows_slot_and_unset_defaults_and_writes() {
        let _fp = DeterministicFpGuard::enter();
        for default in [TargetKey::None, TargetKey::Slot(SlotId(7))] {
            let (built, domain) = assets(default, Some(default));
            let bundle = cook_bundle(&built, BundleExtras::new().with_htn_domain(&domain)).unwrap();
            decode_bundle(&bundle.0, &WireLimits::default(), DecodeOptions::new()).unwrap();
        }
    }

    #[test]
    fn decode_bundle_skips_unknown_optional_debug_symbols_version() {
        let _fp = DeterministicFpGuard::enter();
        let (built, _) = assets(TargetKey::None, None);
        let core_len = brain_payload_len(&built.brain).unwrap();
        let dummy_sym = [0u8; 4];
        let mut buf =
            vec![0u8; SectionWriter::envelope_len(2, core_len + dummy_sym.len()).unwrap()];
        let mut w = SectionWriter::new(&mut buf, KRISIXBN_MAGIC, 2).unwrap();
        w.push_with(SectionKind::CORE, 1, SectionFlags::REQUIRED, |out| {
            encode_brain_payload(&built.brain, out)
        })
        .unwrap();
        w.push(
            SectionKind::DEBUG_SYMBOLS,
            2,
            SectionFlags::OPTIONAL,
            &dummy_sym,
        )
        .unwrap();
        let bytes = w.finish().unwrap();

        let decoded = decode_bundle(bytes, &WireLimits::default(), DecodeOptions::new()).unwrap();
        assert!(decoded.symbols.is_none());
        assert_eq!(decoded.brain.hash(), built.brain.hash());
        assert_eq!(
            extract_debug_symbols(bytes, &WireLimits::default()).unwrap_err(),
            CookError::Wire(WireError::UnsupportedVersion)
        );
    }
}
