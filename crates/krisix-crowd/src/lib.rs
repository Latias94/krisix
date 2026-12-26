#![doc = include_str!("../README.md")]
#![no_std]
#![forbid(unsafe_code)]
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
    pub use crate::world::wire_section::decode_crowd_config_owned;
    pub use crate::world::{
        CrowdBatchOutput, CrowdCommitReport, CrowdDecision, CrowdGroupOrder, CrowdPage, CrowdPlan,
        CrowdUnitState, CrowdWorld, CrowdWorldBuffers, CrowdWorldConfig, CrowdWorldView,
        PreparedCrowdCommit,
        snapshot::{CrowdSnapshot, CrowdSnapshotBuffers, PreparedCrowdRestore},
        wire_section::{
            CrowdConfigBuffers, PreparedCrowdWireRestore, crowd_config_payload_len,
            crowd_state_payload_len, decode_crowd_config_payload, encode_crowd_config_payload,
            encode_crowd_state_payload, prepare_crowd_wire_restore, publish_crowd_wire_restore,
        },
    };
}

#[cfg(test)]
mod no_std_tests;
