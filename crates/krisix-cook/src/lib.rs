//! Author and validate Krisix assets offline, emit Wire v1 bundles, and inspect checkpoints.
//!
//! # Compilation passes
//!
//! 1. Declare scopes, actions and quotas with `BrainBuilder` (see [`builder`]). The optional
//!    `HtnDomainBuilder` and `CrowdConfigBuilder` own separate tables and offline names, with
//!    `into_domain()` / `into_config()` ownership handoff for `new_shared`.
//! 2. Call `diagnose()` to collect independent issues before `build()` lowers and binds the
//!    tables. Use [`validate`] for the cross-asset `diagnose_bundle` pass.
//! 3. Call `cook_brain` or `cook_bundle` to emit `CookedBundle` (`AsRef<[u8]>`, `into_bytes`,
//!    `From<CookedBundle> for Vec<u8>`). Both cooking and `decode_bundle` enforce the same HTN
//!    action, target and quota contracts. Cloning a `DecodedBundle` is `O(1)` (`Arc`-backed tables
//!    and debug symbols).
//! 4. Use `DecodedBundle::diff_options` to bind [`symbols`] to each asset when comparing
//!    `KRISIXCP v1` checkpoints. `extract_debug_symbols_with_hash` verifies only Core provenance.
//!
//! # Features
//!
//! | Feature | Effect |
//! | --- | --- |
//! | `std` | Enabled by default. Includes `alloc` and forwards standard library support. |
//! | `alloc` | Builders, diagnostic passes, bundle codecs, symbols and checkpoint comparison. |
//! | `spatial` | Grid assets and structural grid, graph, EQS and flow checkpoint comparison. |
//! | `htn` | HTN domain authoring, cross-asset validation and planner checkpoint comparison. |
//! | `crowd` | Crowd configuration authoring and keyed crowd state comparison. |
//! | `serde` | Name-referenced authoring documents and round trips for bundles, symbols and diagnostics, plus trace and diff serialization. |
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
//! assert!(!bb.diagnose().has_errors());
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
//! let decoded = decode_bundle(cooked.as_bytes(), &WireLimits::default(), DecodeOptions::new())?;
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
//! planner.begin_plan(step.0, Tick(0), TickDelta(4), krisix_htn::planner::ReplanMode::Replace)?;
//! assert_eq!(planner.step_plan(Tick(0), 8).0, PlanOutcome::Ready);
//! planner.commit(Tick(1), StepCommitOutcome::None)?;
//!
//! let proposed = if let Some(prop) =
//!     planner.propose_current_step(&decoded.brain.actions()[0], UtilityValue::ONE, false)?
//! {
//!     kernel.push_external_proposal(prop)?;
//!     planner.current_step()
//! } else { None };
//! let mut batch = kernel.alloc_batch_output(false);
//! let mut trace = NoopTrace;
//! let plan = kernel.plan_tick(&World, Tick(1), 8, false)?;
//! kernel.run_batch(
//!     &plan,
//!     plan.worker_range(0, 1),
//!     &World,
//!     SimdMode::Auto,
//!     ScoringMode::Pruned,
//!     &mut batch,
//! )?;
//! let prepared_k = kernel.prepare_commit(&plan, core::slice::from_ref(&batch))?;
//! let outcome = planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed)?;
//! let prepared_h = planner.prepare_commit(Tick(1), outcome)?;
//! let _report = kernel.publish_commit(prepared_k, &mut trace, None);
//! planner.publish_commit(prepared_h);
//! assert!(planner.is_active_step_in_flight());
//! Ok(())
//! # }
//! # #[cfg(not(all(feature = "alloc", feature = "htn")))]
//! # fn main() {}
//! ```
#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(
    all(doctest, feature = "alloc", feature = "crowd"),
    doc = include_str!("../README.md")
)]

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
#[non_exhaustive]
pub enum CookError {
    /// Invalid action, scope or input binding.
    InvalidBrain,
    /// A handle was invalid at its point of use.
    InvalidHandle,
    /// The same action was attached twice to one scope or archetype.
    DuplicateBinding,
    /// Individually valid assets have incompatible action or target contracts.
    CrossAssetMismatch,
    /// Asset exceeds a declared bound.
    CapacityExceeded,
    /// Invalid spatial definition.
    #[cfg(feature = "spatial")]
    Spatial(krisix_spatial::SpatialError),
    /// Invalid planner definition.
    #[cfg(feature = "htn")]
    Htn(krisix_htn::HtnError),
    /// Invalid crowd definition.
    #[cfg(feature = "crowd")]
    Crowd(krisix_crowd::CrowdError),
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

#[cfg(feature = "crowd")]
impl From<krisix_crowd::CrowdError> for CookError {
    fn from(e: krisix_crowd::CrowdError) -> Self {
        Self::Crowd(e)
    }
}

impl core::fmt::Display for CookError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidBrain => f.write_str("krisix-cook invalid brain"),
            Self::InvalidHandle => f.write_str("invalid builder handle"),
            Self::DuplicateBinding => f.write_str("duplicate action binding"),
            Self::CrossAssetMismatch => f.write_str("incompatible cross-asset binding"),
            Self::CapacityExceeded => f.write_str("krisix-cook asset exceeds declared capacity"),
            #[cfg(feature = "spatial")]
            Self::Spatial(e) => write!(f, "krisix-cook spatial error: {e}"),
            #[cfg(feature = "htn")]
            Self::Htn(e) => write!(f, "krisix-cook HTN error: {e}"),
            #[cfg(feature = "crowd")]
            Self::Crowd(e) => write!(f, "krisix-cook crowd error: {e}"),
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
            #[cfg(feature = "crowd")]
            Self::Crowd(e) => Some(e),
            Self::Wire(e) => Some(e),
            _ => None,
        }
    }
}

/// Owned asset bundle bytes (`KRISIXBN v1`). Binding still validates all required sections.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CookedBundle(pub Vec<u8>);

#[cfg(feature = "alloc")]
impl CookedBundle {
    /// Borrow the entire Wire v1 envelope.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Consume the bundle and return the owned Wire v1 bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}

#[cfg(feature = "alloc")]
impl AsRef<[u8]> for CookedBundle {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

#[cfg(feature = "alloc")]
impl From<CookedBundle> for Vec<u8> {
    fn from(bundle: CookedBundle) -> Self {
        bundle.0
    }
}

#[cfg(feature = "serde")]
pub mod authoring;
pub mod builder;
mod compatibility;
#[cfg(feature = "alloc")]
pub use compatibility::classify_bundle_compatibility;
pub use compatibility::{AssetCompatibility, classify_brain_compatibility};
pub use symbols::SYMBOLS_SCHEMA_VERSION;
#[cfg(all(feature = "alloc", feature = "crowd"))]
pub mod crowd_builder;
#[cfg(feature = "alloc")]
pub mod diff;
#[cfg(all(feature = "alloc", feature = "htn"))]
pub mod htn_builder;
pub mod lower;
pub mod symbols;
pub mod validate;

/// Commonly imported types for authoring and cooking Krisix assets offline.
pub mod prelude {
    #[cfg(all(feature = "serde", feature = "crowd"))]
    pub use crate::authoring::CrowdDocument;
    #[cfg(all(feature = "serde", feature = "htn"))]
    pub use crate::authoring::HtnDocument;
    #[cfg(feature = "serde")]
    pub use crate::authoring::{BrainDocument, BundleDocument, CompiledAuthoring};
    #[cfg(feature = "alloc")]
    pub use crate::classify_bundle_compatibility;
    #[cfg(all(feature = "alloc", feature = "crowd"))]
    pub use crate::crowd_builder::{
        BuiltCrowdConfig, CrowdActionDraft, CrowdActionHandle, CrowdArchetypeHandle,
        CrowdConfigBuilder,
    };
    #[cfg(all(feature = "alloc", feature = "htn"))]
    pub use crate::htn_builder::{
        BuiltHtnDomain, FactHandle, HtnDomainBuilder, MethodDraft, PrimitiveDraft, TaskHandle,
    };
    pub use crate::{AssetCompatibility, CookError, classify_brain_compatibility};
    #[cfg(feature = "alloc")]
    pub use crate::{
        BundleExtras, CookedBundle, DecodeOptions, DecodedBundle, ExtractedSymbols,
        builder::{
            ActionDraft, ActionHandle, BrainBuilder, BuiltBrain, GroupSlotHandle, LutHandle,
            PersistentSlotHandle, PoolHandle, ScopeHandle, TransientSlotHandle,
        },
        cook_brain, cook_bundle, decode_bundle,
        diff::{
            self, CheckpointDiff, DiffOptions, FieldDiff, SectionComparison, SectionDiff,
            diff_checkpoints,
        },
        extract_debug_symbols, extract_debug_symbols_with_hash,
        symbols::{DebugSymbolTable, HydratedTrace},
        validate::{
            CookDiagnostic, CookDiagnostics, DiagnosticCode, DiagnosticSeverity, diagnose_bundle,
        },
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
) -> Result<CookedBundle, CookError> {
    cook_bundle(built, BundleExtras::new().with_symbols(include_symbols))
}

/// Optional extension sections bundled into a unified `KRISIXBN v1` envelope.
#[cfg(feature = "alloc")]
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct BundleExtras<'a> {
    /// Optional spatial 2.5D grid config (encoded as `REQUIRED` `SectionKind::SPATIAL_GRID`,
    /// strictly excluding physical `FieldLayoutSkew` and page pool sizing).
    #[cfg(feature = "spatial")]
    spatial_grid: Option<&'a krisix_spatial::grid::GridConfig>,
    /// Optional compiled HTN domain (encoded as `REQUIRED` `SectionKind::HTN_DOMAIN`).
    #[cfg(feature = "htn")]
    htn_domain: Option<&'a htn_builder::BuiltHtnDomain>,
    /// Optional compiled crowd config (encoded as `REQUIRED` `SectionKind::CROWD_CONFIG`).
    #[cfg(feature = "crowd")]
    crowd_config: Option<&'a crowd_builder::BuiltCrowdConfig>,
    /// Whether to append optional `SectionKind::DEBUG_SYMBOLS`.
    include_symbols: bool,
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
            #[cfg(feature = "crowd")]
            crowd_config: None,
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

    /// Attach a required crowd configuration section.
    #[cfg(feature = "crowd")]
    pub const fn with_crowd_config(mut self, crowd: &'a crowd_builder::BuiltCrowdConfig) -> Self {
        self.crowd_config = Some(crowd);
        self
    }
    /// Whether to include offline symbols.
    pub const fn include_symbols(&self) -> bool {
        self.include_symbols
    }

    /// Borrow the attached spatial grid.
    #[cfg(feature = "spatial")]
    pub const fn spatial_grid(&self) -> Option<&'a krisix_spatial::grid::GridConfig> {
        self.spatial_grid
    }
    /// Borrow the attached htn domain.
    #[cfg(feature = "htn")]
    pub const fn htn_domain(&self) -> Option<&'a htn_builder::BuiltHtnDomain> {
        self.htn_domain
    }
    /// Borrow the attached crowd config.
    #[cfg(feature = "crowd")]
    pub const fn crowd_config(&self) -> Option<&'a crowd_builder::BuiltCrowdConfig> {
        self.crowd_config
    }
    /// Toggle inclusion of the optional `SectionKind::DEBUG_SYMBOLS` table.
    pub const fn with_symbols(mut self, include: bool) -> Self {
        self.include_symbols = include;
        self
    }
}

/// Decoded contents of a `KRISIXBN v1` asset bundle loaded via [decode_bundle].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DecodedBundle {
    /// Validated Core compiled brain.
    pub brain: krisix::brain::CompiledBrain<'static>,
    /// Optional decoded 2.5D spatial grid config (bound with local `FieldLayoutSkew` & pool pages).
    #[cfg(feature = "spatial")]
    pub spatial_grid: Option<krisix_spatial::grid::GridConfig>,
    /// Optional validated compiled HTN domain.
    #[cfg(feature = "htn")]
    pub htn_domain: Option<krisix_htn::domain::CompiledDomain<'static>>,
    /// Optional validated compiled crowd config.
    #[cfg(feature = "crowd")]
    pub crowd_config: Option<krisix_crowd::CompiledCrowdConfig<'static>>,
    /// Optional offline debug symbol table (shared via `Arc` for `O(1)` `DecodedBundle::clone`;
    /// never affects simulation state).
    pub symbols: Option<alloc::sync::Arc<symbols::DebugSymbolTable>>,
}

#[cfg(feature = "alloc")]
impl DecodedBundle {
    /// Bind names to each decoded asset and resolve coordinates with its grid.
    pub fn diff_options(&self) -> Result<diff::DiffOptions, CookError> {
        let opts = diff::DiffOptions::new().with_symbols_brain_hash(self.brain.hash());
        #[cfg(feature = "htn")]
        let opts = match &self.htn_domain {
            Some(domain) => opts.with_symbols_htn_domain_hash(domain.hash()),
            None => opts,
        };
        #[cfg(feature = "crowd")]
        let opts = match &self.crowd_config {
            Some(config) => opts.with_symbols_crowd_config_hash(config.config_hash()),
            None => opts,
        };
        #[cfg(feature = "spatial")]
        if let Some(grid) = &self.spatial_grid {
            return opts.with_grid_config(grid);
        }
        Ok(opts)
    }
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

#[cfg(feature = "alloc")]
fn bundle_symbols<'a>(
    built: &'a builder::BuiltBrain,
    extras: &BundleExtras<'_>,
) -> alloc::borrow::Cow<'a, symbols::DebugSymbolTable> {
    let table = alloc::borrow::Cow::Borrowed(&built.symbols);
    #[cfg(any(feature = "htn", feature = "crowd"))]
    let mut table = table;
    #[cfg(feature = "htn")]
    if let Some(h) = extras.htn_domain() {
        table.to_mut().htn_facts = h
            .fact_names()
            .iter()
            .map(|(k, v)| (k.0, v.clone()))
            .collect();
        table.to_mut().htn_tasks = h
            .task_names()
            .iter()
            .map(|(k, v)| (k.0, v.clone()))
            .collect();
    }
    #[cfg(feature = "crowd")]
    if let Some(c) = extras.crowd_config() {
        table.to_mut().crowd_archetypes = c
            .archetype_names()
            .iter()
            .map(|(k, v)| (k.0, v.clone()))
            .collect();
        table.to_mut().crowd_actions = c
            .action_names()
            .iter()
            .map(|(k, v)| (k.0, v.clone()))
            .collect();
    }
    #[cfg(not(any(feature = "htn", feature = "crowd")))]
    let _ = extras;
    table
}

/// Cook a full `KRISIXBN v1` asset bundle containing Core brain plus optional Spatial, HTN, Crowd and
/// debug symbol sections in strictly ascending `SectionKind` directory order.
///
/// When `htn` is enabled and `extras.htn_domain` is present, validates cross-asset consistency:
/// every HTN primitive task's `ActionId` must exist in `built.brain` and satisfy its `targeted`
/// and `QuotaKeying` quota-pool contracts.
///
/// # Errors
///
/// Returns [`CookError::CrossAssetMismatch`] on HTN/Brain contract violations,
/// [`CookError::CapacityExceeded`] if section counts exceed Wire v1 bounds, or forwards spatial,
/// HTN, crowd, or wire encoding errors.
#[cfg(feature = "alloc")]
pub fn cook_bundle(
    built: &builder::BuiltBrain,
    extras: BundleExtras<'_>,
) -> Result<CookedBundle, CookError> {
    #[cfg(feature = "htn")]
    if let Some(dom) = extras.htn_domain {
        validate::validate_htn_against_brain(&built.brain, dom.domain())?;
    }

    let mut core_payload = vec![0; brain_payload_len(&built.brain)?];
    let n = encode_brain_payload(&built.brain, &mut core_payload)?;
    core_payload.truncate(n);
    let mut sections = vec![(
        SectionKind::CORE,
        CORE_SCHEMA_VERSION,
        SectionFlags::REQUIRED,
        core_payload,
    )];
    #[cfg(feature = "spatial")]
    if let Some(cfg) = extras.spatial_grid {
        use krisix_spatial::wire_section::{
            SPATIAL_SCHEMA_VERSION, encode_grid_config, grid_config_payload_len,
        };
        let mut bytes = vec![0; grid_config_payload_len(cfg)?];
        let n = encode_grid_config(cfg, &mut bytes)?;
        bytes.truncate(n);
        sections.push((
            SectionKind::SPATIAL_GRID,
            SPATIAL_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            bytes,
        ));
    }
    #[cfg(feature = "htn")]
    if let Some(domain) = extras.htn_domain {
        sections.push((
            SectionKind::HTN_DOMAIN,
            krisix_htn::wire_section::HTN_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            domain.encode_wire_payload()?,
        ));
    }
    #[cfg(feature = "crowd")]
    if let Some(crowd) = extras.crowd_config {
        sections.push((
            SectionKind::CROWD_CONFIG,
            krisix_crowd::CROWD_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            crowd.encode_wire_payload()?,
        ));
    }
    if extras.include_symbols {
        sections.push((
            SectionKind::DEBUG_SYMBOLS,
            SYMBOLS_SCHEMA_VERSION,
            SectionFlags::OPTIONAL,
            bundle_symbols(built, &extras).encode_payload()?,
        ));
    }

    let section_count = u32::try_from(sections.len()).map_err(|_| CookError::CapacityExceeded)?;
    let mut payload_total = 0usize;
    for s in &sections {
        payload_total = payload_total
            .checked_add(s.3.len())
            .ok_or(CookError::Wire(WireError::Overflow))?;
    }
    let total_len = SectionWriter::envelope_len(section_count, payload_total)?;
    let mut env = vec![0u8; total_len];
    let mut writer = SectionWriter::new(&mut env, KRISIXBN_MAGIC, section_count)?;
    for (kind, ver, flags, payload) in &sections {
        writer.push(*kind, *ver, *flags, payload)?;
    }
    let finished_len = writer.finish()?.len();
    env.truncate(finished_len);
    Ok(CookedBundle(env))
}

/// Decode a `KRISIXBN v1` asset bundle in a single validated envelope pass.
///
/// Uses [`DecodeOptions`] so the function signature remains identical across all Cargo feature
/// combinations (preserving Cargo feature additivity). When `htn` is enabled and a
/// `SectionKind::HTN_DOMAIN` section is present, runs the exact same cross-asset validation
/// against the decoded Core brain as [`cook_bundle`].
///
/// # Errors
///
/// Returns [`CookError::Wire`] on malformed framing, unknown required sections, bad magic, or
/// unsupported schema versions; [`CookError::CrossAssetMismatch`] on HTN/Brain mismatch; or the
/// corresponding extension/core validation error.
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
        #[cfg(feature = "crowd")]
        if kind == SectionKind::CROWD_CONFIG && ver == krisix_crowd::CROWD_SCHEMA_VERSION {
            return true;
        }
        let _ = (kind, ver);
        false
    })?;
    if view.header().magic != KRISIXBN_MAGIC {
        return Err(CookError::Wire(WireError::InvalidMagic));
    }
    let brain = decode_core(&view)?;

    #[cfg(feature = "spatial")]
    let spatial_grid = match view.section_entry(SectionKind::SPATIAL_GRID) {
        Some((e, payload)) => {
            if e.schema_version != krisix_spatial::wire_section::SPATIAL_SCHEMA_VERSION {
                return Err(CookError::Wire(WireError::UnsupportedVersion));
            }
            Some(krisix_spatial::wire_section::decode_grid_config(
                payload,
                options.spatial_skew,
                options.spatial_tile_pool_pages,
            )?)
        }
        None => None,
    };

    #[cfg(feature = "htn")]
    let htn_domain = match view.section_entry(SectionKind::HTN_DOMAIN) {
        Some((e, payload)) => {
            if e.schema_version != krisix_htn::wire_section::HTN_SCHEMA_VERSION {
                return Err(CookError::Wire(WireError::UnsupportedVersion));
            }
            let dom = krisix_htn::wire_section::decode_domain_payload_owned(payload)?;
            validate::validate_htn_against_brain(&brain, &dom)?;
            Some(dom)
        }
        None => None,
    };

    #[cfg(feature = "crowd")]
    let crowd_config = match view.section_entry(SectionKind::CROWD_CONFIG) {
        Some((e, payload)) => {
            if e.schema_version != krisix_crowd::CROWD_SCHEMA_VERSION {
                return Err(WireError::UnsupportedVersion.into());
            }
            Some(krisix_crowd::wire_section::decode_crowd_config_owned(
                payload,
            )?)
        }
        None => None,
    };
    let symbols = match view.section_entry(SectionKind::DEBUG_SYMBOLS) {
        Some((e, payload)) if e.schema_version == SYMBOLS_SCHEMA_VERSION => Some(
            alloc::sync::Arc::new(symbols::DebugSymbolTable::decode_payload(payload)?),
        ),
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
        #[cfg(feature = "crowd")]
        crowd_config,
        symbols,
    })
}

#[cfg(feature = "alloc")]
fn decode_core(
    view: &EnvelopeView<'_>,
) -> Result<krisix::brain::CompiledBrain<'static>, CookError> {
    let (core_entry, core_payload) =
        view.section_entry(SectionKind::CORE)
            .ok_or(CookError::Wire(WireError::MissingSection(
                SectionKind::CORE,
            )))?;
    if core_entry.schema_version != CORE_SCHEMA_VERSION {
        return Err(CookError::Wire(WireError::UnsupportedVersion));
    }
    krisix::wire_codec::decode_brain_payload_owned(core_payload).map_err(validate::map_bind_error)
}

/// Offline names paired with their validated source brain.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedSymbols {
    /// Canonical hash of the Core brain in the same bundle.
    pub brain_hash: [u8; 32],
    /// Decoded offline symbol table.
    pub symbols: symbols::DebugSymbolTable,
}

/// Extract names and verify the Core payload hash without loading extensions.
#[cfg(feature = "alloc")]
pub fn extract_debug_symbols_with_hash(
    bytes: &[u8],
    limits: &WireLimits,
) -> Result<Option<ExtractedSymbols>, CookError> {
    let view = EnvelopeView::parse_with_support(bytes, limits, |_, _| true)?;
    if view.header().magic != KRISIXBN_MAGIC {
        return Err(CookError::Wire(WireError::InvalidMagic));
    }
    let brain_hash = decode_core(&view)?.hash();
    let Some(symbols) = extract_symbols(&view)? else {
        return Ok(None);
    };
    Ok(Some(ExtractedSymbols {
        brain_hash,
        symbols,
    }))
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
    let view = EnvelopeView::parse_with_support(bytes, limits, |_, _| true)?;
    extract_symbols(&view)
}

#[cfg(feature = "alloc")]
fn extract_symbols(
    view: &EnvelopeView<'_>,
) -> Result<Option<symbols::DebugSymbolTable>, CookError> {
    if view.header().magic != KRISIXBN_MAGIC {
        return Err(CookError::Wire(WireError::InvalidMagic));
    }
    let Some((entry, payload)) = view.section_entry(SectionKind::DEBUG_SYMBOLS) else {
        return Ok(None);
    };
    if entry.schema_version != SYMBOLS_SCHEMA_VERSION {
        return Err(CookError::Wire(WireError::UnsupportedVersion));
    }
    symbols::DebugSymbolTable::decode_payload(payload).map(Some)
}

#[cfg(feature = "serde")]
impl serde::Serialize for CookedBundle {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for CookedBundle {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BytesVisitor;
        impl<'de> serde::de::Visitor<'de> for BytesVisitor {
            type Value = CookedBundle;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("a byte buffer or sequence of u8 containing a KRISIXBN v1 envelope")
            }

            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(CookedBundle(v.to_vec()))
            }

            fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(CookedBundle(v))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(1 << 20));
                while let Some(b) = seq.next_element::<u8>()? {
                    out.push(b);
                }
                Ok(CookedBundle(out))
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
        let pool = brain.add_quota_pool("cover", 1, krisix::brain::QuotaKeying::ByTargetSlot);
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
        for bad in [
            TargetKey::Entity(7),
            TargetKey::Cell(cell),
            TargetKey::positioned(cell, 7),
        ] {
            for (default, write) in [(bad, None), (TargetKey::None, Some(bad))] {
                let (built, domain) = assets(default, write);
                assert_eq!(
                    cook_bundle(&built, BundleExtras::new().with_htn_domain(&domain)),
                    Err(CookError::CrossAssetMismatch)
                );
                // Encode the individually valid sections without invoking cook_bundle.
                let htn = domain.encode_wire_payload().unwrap();
                let len = brain_payload_len(&built.brain).unwrap() + htn.len();
                let mut buf = vec![0; SectionWriter::envelope_len(2, len).unwrap()];
                let mut w = SectionWriter::new(&mut buf, KRISIXBN_MAGIC, 2).unwrap();
                w.push_with(
                    SectionKind::CORE,
                    crate::CORE_SCHEMA_VERSION,
                    SectionFlags::REQUIRED,
                    |out| encode_brain_payload(&built.brain, out),
                )
                .unwrap();
                w.push(
                    SectionKind::HTN_DOMAIN,
                    krisix_htn::wire_section::HTN_SCHEMA_VERSION,
                    SectionFlags::REQUIRED,
                    &htn,
                )
                .unwrap();
                assert_eq!(
                    decode_bundle(
                        w.finish().unwrap(),
                        &WireLimits::default(),
                        DecodeOptions::new()
                    )
                    .unwrap_err(),
                    CookError::CrossAssetMismatch
                );
            }
        }
    }

    #[test]
    fn dual_vantage_constraint_propagates_through_copy_chain() {
        let _fp = DeterministicFpGuard::enter();
        let mut builder = BrainBuilder::new(1, 1);
        let root = builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
        let enemy = builder.add_quota_pool("enemy", 1, QuotaKeying::ByTarget);
        let cell = builder.add_quota_pool("vantage", 1, QuotaKeying::ByGroupAndVantageCell);
        let aim = builder.add_action(
            "aim",
            ActionDraft::new(ChannelId(0))
                .targeted(true)
                .quota_pools(enemy, cell, TickDelta(2)),
        );
        builder.scope_action(root, aim);
        let brain = builder.build().unwrap();
        let mut domain = HtnDomainBuilder::new();
        let src = domain.add_target_fact("src", TargetKey::Entity(7));
        let mid = domain.add_target_fact("mid", TargetKey::None);
        let dst = domain.add_target_fact("dst", TargetKey::None);
        domain.add_primitive(
            "aim",
            PrimitiveDraft::new(aim.0)
                .target_fact(dst)
                .effect(mid.copy_from(src))
                .effect(dst.copy_from(mid)),
        );
        let domain = domain.build().unwrap();
        assert_eq!(
            cook_bundle(&brain, BundleExtras::new().with_htn_domain(&domain)),
            Err(CookError::CrossAssetMismatch)
        );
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
        w.push_with(
            SectionKind::CORE,
            crate::CORE_SCHEMA_VERSION,
            SectionFlags::REQUIRED,
            |out| encode_brain_payload(&built.brain, out),
        )
        .unwrap();
        w.push(
            SectionKind::DEBUG_SYMBOLS,
            crate::SYMBOLS_SCHEMA_VERSION + 1,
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
    #[cfg(feature = "spatial")]
    pub(super) fn grid_config() -> krisix_spatial::grid::GridConfig {
        use krisix_spatial::prelude::*;
        GridConfig {
            chunk_size: 2,
            chunks_x: 2,
            chunks_y: 1,
            floors: 2,
            layers: 2,
            origin_chunk_x: -1,
            origin_chunk_y: 0,
            update_policy: UpdatePolicy::EveryTick,
            layer_params: [None; krisix_spatial::MAX_LAYERS],
            diffusion: 0.0,
            decay: 0.0,
            max_portals: 2,
            tile_pool_pages: 32,
            layout_skew: FieldLayoutSkew(0),
        }
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn frozen_v1_bundle() {
        let _fp = DeterministicFpGuard::enter();
        let (built, domain) = assets(TargetKey::Slot(SlotId(7)), Some(TargetKey::None));
        let grid = grid_config();
        let bytes = cook_bundle(
            &built,
            BundleExtras::new()
                .with_spatial_grid(&grid)
                .with_htn_domain(&domain)
                .with_symbols(true),
        )
        .unwrap();
        let mut h = krisix::snapshot::CanonicalHasher::new(b"cook.v1.fixture");
        h.update(&bytes.0);
        assert_eq!(
            h.finalize(),
            [
                241, 122, 65, 217, 110, 134, 148, 47, 153, 164, 101, 25, 214, 226, 23, 221, 180,
                103, 129, 44, 184, 175, 249, 161, 193, 181, 90, 165, 108, 15, 65, 174
            ]
        );
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests;
