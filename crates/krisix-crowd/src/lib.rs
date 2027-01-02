//! Deterministic `#![no_std]` high-scale mass-crowd AI extension (10k–50k units) for [`krisix`].
//!
//! `krisix-crowd` is a depth-1 runtime extension above [`krisix`] built for *Total War*–scale
//! regiments and hordes. It evaluates homogeneous `(archetype, group)` runs with full-width
//! cross-unit SIMD (reusing `krisix::iaus` over mandatory `verim 0.4`), projects committed
//! commander intents from frame `F` as F+1 [`CrowdGroupOrder`]s, isolates casualties to top-level
//! `alive_bits` (**zero** 256-unit [`CrowdPage`] CoW copies on mass [`CrowdWorld::despawn_units`]),
//! and supports worker-count invariant `1..=16` parallel batches with microsecond lazy-digest CoW
//! snapshots (`capture()` vs `capture_with_digest()`).
//!
//! # Components
//!
//! - [`config`]: Immutable flat crowd tables ([`CompiledCrowdConfig`], `O(1)` `Arc`-backed `Clone`),
//!   archetype/action/consideration definitions, `From<KrisixError> for CrowdError`, and canonical
//!   configuration hashing.
//! - [`world`]: [`CrowdWorld`] runtime, [`CrowdWorldView`] input trait (fixed 8-lane logical input
//!   blocks feeding 4-lane or 8-lane SIMD), `plan_tick -> run_batch -> prepare_commit / publish_commit`
//!   pipeline, [`CrowdSnapshot`] Page-CoW rollback (`capture`, `capture_with_digest`, `prepare_restore`,
//!   `restore`, `recycle`), and Wire v1 `CROWD_CONFIG` / `CROWD_STATE` codecs including
//!   [`restore_crowd_wire`].
//! - [`prelude`]: Commonly imported types for rapid integration.
//!
//! # Feature Flags
//!
//! | Feature | Default | Effect |
//! | --- | --- | --- |
//! | `alloc` | off | Enables `CrowdWorld::new_owned`, `CrowdWorld::new_shared` (`Send + Sync + 'static`), `CompiledCrowdConfig::bind_owned`, owned snapshots/outputs, and owned Wire v1 helpers (`encode_crowd_config_owned`, `encode_crowd_checkpoint_owned`, `decode_crowd_config_owned`). |
//! | `std` | off | Implies `alloc` and forwards `verim/std` (runtime remains `#![no_std]`). |
//!
//! # Quick Example (Regiment Order, Tick & Microsecond CoW Rollback)
//!
//! ```rust
//! # #[cfg(feature = "alloc")]
//! # fn main() -> Result<(), krisix_crowd::CrowdError> {
//! use krisix::{brain::IndexRange, prelude::*};
//! use krisix_crowd::prelude::*;
//!
//! struct Inputs;
//! impl CrowdWorldView for Inputs {
//!     fn read_unit_input(
//!         &self,
//!         _: CrowdUnitId,
//!         _: CrowdGroup,
//!         _: InputKey,
//!     ) -> Result<NormalizedScore, CrowdError> {
//!         Ok(NormalizedScore::ONE)
//!     }
//! }
//!
//! let _fp = DeterministicFpGuard::enter();
//! let spec = CrowdConfigSpec {
//!     archetypes: &[CrowdArchetypeDef {
//!         id: CrowdArchetypeId(0),
//!         actions: IndexRange::new(0, 1),
//!     }],
//!     archetype_actions: &[CrowdActionId(0)],
//!     actions: &[CrowdActionDef {
//!         id: CrowdActionId(0),
//!         priority: 1,
//!         aggregation: Aggregation::Product,
//!         weight: UtilityValue::ONE,
//!         hysteresis_multiplier: UtilityValue::ONE,
//!         hysteresis_additive: UtilityValue::ZERO,
//!         considerations: IndexRange::new(0, 1),
//!         min_commit_ticks: TickDelta(3),
//!         cooldown_ticks: TickDelta(2),
//!     }],
//!     considerations: &[CrowdConsideration {
//!         input: InputKey(0),
//!         domain_min: NormalizedScore::ZERO,
//!         domain_max: NormalizedScore::ONE,
//!         curve: ResponseCurve::identity(),
//!     }],
//!     lut_table: &[],
//! };
//! let config = CompiledCrowdConfig::bind(spec)?;
//! let mut world = CrowdWorld::new_owned(&config, CrowdWorldConfig::new(256, 4, 4))?;
//! let mut out = world.alloc_batch_output(world.page_count());
//! let mut saved = world.alloc_snapshot();
//!
//! world.spawn_unit(CrowdUnitId(0), CrowdGroup::Regiment(AgentId(0)), CrowdArchetypeId(0))?;
//! world.capture(&mut saved)?;
//! world.tick_all(&Inputs, Tick(0), SimdMode::Auto, &mut out)?;
//! let change = out.transitions().next().unwrap();
//! assert_eq!(change.unit, CrowdUnitId(0));
//! assert_eq!((change.previous, change.current), (None, Some(CrowdActionId(0))));
//! assert_eq!(world.unit_state(CrowdUnitId(0)).unwrap().active_action, Some(CrowdActionId(0)));
//!
//! let restore = world.prepare_restore(&saved)?;
//! assert_eq!(restore.canonical_digest(), None);
//! world.publish_restore(restore);
//! assert_eq!(world.unit_state(CrowdUnitId(0)).unwrap().active_action, None);
//! world.recycle(&mut saved)?;
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "alloc"))]
//! # fn main() {}
//! ```
#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(all(doctest, feature = "alloc"), doc = include_str!("../README.md"))]
#[cfg(feature = "alloc")]
extern crate alloc;
mod buf;
pub mod config;
pub mod world;
pub use config::*;
pub use snapshot::*;
pub use wire_section::*;
pub use world::*;

/// Commonly imported types for deterministic high-scale crowd decisions.
pub mod prelude {
    #[cfg(feature = "alloc")]
    pub use crate::config::OwnedCrowdConfigSpec;
    pub use crate::config::{
        CROWD_PAGE_UNITS, CROWD_SCHEMA_VERSION, CompiledCrowdConfig, CrowdActionDef, CrowdActionId,
        CrowdArchetypeDef, CrowdArchetypeId, CrowdConfigRef, CrowdConfigSpec, CrowdConsideration,
        CrowdError, CrowdGroup, CrowdUnitId,
    };
    #[cfg(feature = "alloc")]
    pub use crate::world::wire_section::{
        decode_crowd_config_owned, encode_crowd_checkpoint_owned, encode_crowd_config_owned,
    };
    pub use crate::world::{
        CrowdActionCount, CrowdBatchOutput, CrowdCommitReport, CrowdDecision, CrowdGroupCadence,
        CrowdGroupOrder, CrowdGroupSummary, CrowdGroupWeightOverlay, CrowdGroupWeightRow,
        CrowdPage, CrowdPlan, CrowdUnitState, CrowdWorld, CrowdWorldBuffers, CrowdWorldConfig,
        CrowdWorldView, PreparedCrowdCommit,
        snapshot::{CrowdSnapshot, CrowdSnapshotBuffers, PreparedCrowdRestore},
        wire_section::{
            CrowdConfigBuffers, PreparedCrowdWireRestore, crowd_checkpoint_len,
            crowd_config_payload_len, decode_crowd_config_payload, encode_crowd_checkpoint,
            encode_crowd_config_payload, prepare_crowd_wire_restore, publish_crowd_wire_restore,
            restore_crowd_wire,
        },
    };
}

#[cfg(test)]
mod no_std_tests;
