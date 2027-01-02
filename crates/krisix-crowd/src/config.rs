//! Immutable archetypes, action tables and stable identities.
use crate::buf::RoBuf;
pub use crate::world::wire_section::CROWD_SCHEMA_VERSION;
#[cfg(feature = "alloc")]
use alloc::{sync::Arc, vec::Vec};
use core::{fmt, ops::Deref};
use krisix::{
    brain::{Aggregation, ConsiderationDef, IndexRange, InputSource, ResponseCurve},
    identity::{AgentId, InputKey},
    score::{NormalizedScore, UtilityValue},
    tick::TickDelta,
    wire::WireError,
};

/// Number of physical slots per copy-on-write page.
pub const CROWD_PAGE_UNITS: usize = 256;
/// Stable unit identity. Zero is valid.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CrowdUnitId(pub u64);
/// Stable archetype identity. Zero is valid.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CrowdArchetypeId(pub u16);
/// Stable action identity. Zero is valid.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CrowdActionId(pub u16);
/// Optional link to a commander, including commander zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CrowdGroup {
    /// No projected order.
    #[default]
    Independent,
    /// Stable commander key.
    Regiment(AgentId),
}

/// Errors reported before publishing authoritative state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrowdError {
    /// Invalid compiled tables or storage dimensions.
    InvalidConfig,
    /// Unknown identity, duplicate key or malformed input.
    InvalidInput,
    /// Insufficient fixed storage or reference headroom.
    CapacityExceeded,
    /// Stale token, incomplete partition or invalid time.
    InvalidState,
    /// Foreign, inconsistent or corrupt checkpoint.
    RestoreFailed,
    /// Core wire codec error.
    Wire(WireError),
}

impl fmt::Display for CrowdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidConfig => "invalid crowd configuration",
            Self::InvalidInput => "invalid crowd input",
            Self::CapacityExceeded => "crowd capacity exceeded",
            Self::InvalidState => "invalid crowd state",
            Self::RestoreFailed => "invalid crowd checkpoint",
            Self::Wire(e) => return e.fmt(f),
        })
    }
}

impl core::error::Error for CrowdError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        if let Self::Wire(e) = self {
            Some(e)
        } else {
            None
        }
    }
}

impl From<WireError> for CrowdError {
    fn from(e: WireError) -> Self {
        Self::Wire(e)
    }
}

impl From<krisix::error::KrisixError> for CrowdError {
    fn from(e: krisix::error::KrisixError) -> Self {
        match e {
            krisix::error::KrisixError::InvalidBrain => Self::InvalidConfig,
            krisix::error::KrisixError::UnknownAgent | krisix::error::KrisixError::InvalidInput => {
                Self::InvalidInput
            }
            krisix::error::KrisixError::CapacityExceeded
            | krisix::error::KrisixError::MandatoryOverload => Self::CapacityExceeded,
            krisix::error::KrisixError::RestoreFailed => Self::RestoreFailed,
            krisix::error::KrisixError::Wire(w) => Self::Wire(w),
            krisix::error::KrisixError::UnhandledCompletion
            | krisix::error::KrisixError::StaleFeedback => Self::InvalidState,
        }
    }
}

/// One normalized input axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrowdConsideration {
    /// Host input key.
    pub input: InputKey,
    /// Lower end of the domain.
    pub domain_min: NormalizedScore,
    /// Upper end of the domain.
    pub domain_max: NormalizedScore,
    /// Core response curve.
    pub curve: ResponseCurve,
}

/// A single untargeted behavior.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrowdActionDef {
    /// Index in the action table.
    pub id: CrowdActionId,
    /// Tie breaker and commit lock preemption priority.
    pub priority: u16,
    /// Fold rule in authored axis order.
    pub aggregation: Aggregation,
    /// Base score multiplier.
    pub weight: UtilityValue,
    /// Incumbent multiplier of at least one.
    pub hysteresis_multiplier: UtilityValue,
    /// Bonus for a nonzero incumbent score.
    pub hysteresis_additive: UtilityValue,
    /// Range in the consideration table.
    pub considerations: IndexRange,
    /// Commitment duration measured from entry.
    pub min_commit_ticks: TickDelta,
    /// Global restart delay measured from exit.
    pub cooldown_ticks: TickDelta,
}

/// Authored set of local actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrowdArchetypeDef {
    /// Index in the archetype table.
    pub id: CrowdArchetypeId,
    /// Range in the archetype action ID table.
    pub actions: IndexRange,
}

/// Borrowed tables for configuration binding.
#[derive(Debug, Clone, Copy)]
pub struct CrowdConfigSpec<'a> {
    /// Dense archetypes.
    pub archetypes: &'a [CrowdArchetypeDef],
    /// Flattened local action lists.
    pub archetype_actions: &'a [CrowdActionId],
    /// Dense actions.
    pub actions: &'a [CrowdActionDef],
    /// Flattened axes.
    pub considerations: &'a [CrowdConsideration],
    /// Baked samples.
    pub lut_table: &'a [NormalizedScore],
}

/// Movable tables for configuration binding.
#[cfg(feature = "alloc")]
#[derive(Debug, Default, Clone)]
pub struct OwnedCrowdConfigSpec {
    /// Dense archetypes.
    pub archetypes: Vec<CrowdArchetypeDef>,
    /// Flattened local action lists.
    pub archetype_actions: Vec<CrowdActionId>,
    /// Dense actions.
    pub actions: Vec<CrowdActionDef>,
    /// Flattened axes.
    pub considerations: Vec<CrowdConsideration>,
    /// Baked samples.
    pub lut_table: Vec<NormalizedScore>,
}

/// Validated immutable tables shared by any number of simulations.
#[derive(Debug, Clone)]
pub struct CompiledCrowdConfig<'a> {
    archetypes: RoBuf<'a, CrowdArchetypeDef>,
    archetype_actions: RoBuf<'a, CrowdActionId>,
    actions: RoBuf<'a, CrowdActionDef>,
    considerations: RoBuf<'a, CrowdConsideration>,
    lut_table: RoBuf<'a, NormalizedScore>,
    hash: [u8; 32],
}

impl<'a> CompiledCrowdConfig<'a> {
    /// Validate without allocating or copying any table.
    ///
    /// # Errors
    ///
    /// Returns [`CrowdError::InvalidConfig`] if tables are empty, action/archetype IDs are not
    /// densely indexed, hysteresis is `< 1.0`, or any consideration / LUT range is invalid.
    pub fn bind(spec: CrowdConfigSpec<'a>) -> Result<Self, CrowdError> {
        Self {
            archetypes: RoBuf::borrowed(spec.archetypes),
            archetype_actions: RoBuf::borrowed(spec.archetype_actions),
            actions: RoBuf::borrowed(spec.actions),
            considerations: RoBuf::borrowed(spec.considerations),
            lut_table: RoBuf::borrowed(spec.lut_table),
            hash: [0; 32],
        }
        .validate()
    }

    fn validate(mut self) -> Result<Self, CrowdError> {
        use CrowdError::InvalidConfig;
        let spec = self.as_spec();
        if spec.archetypes.is_empty()
            || spec.actions.is_empty()
            || spec
                .archetype_actions
                .iter()
                .any(|id| usize::from(id.0) >= spec.actions.len())
        {
            return Err(InvalidConfig);
        }
        for (i, a) in spec.archetypes.iter().enumerate() {
            if usize::from(a.id.0) != i || a.actions.slice(spec.archetype_actions).is_none() {
                return Err(InvalidConfig);
            }
        }
        for (i, a) in spec.actions.iter().enumerate() {
            if usize::from(a.id.0) != i
                || a.hysteresis_multiplier < UtilityValue::ONE
                || a.considerations.slice(spec.considerations).is_none()
            {
                return Err(InvalidConfig);
            }
        }
        for c in spec.considerations {
            // Core keeps ConsiderationDef::validate crate-private. This entry
            // point runs it before evaluating even a single sample.
            krisix::iaus::eval_consideration_scalar(
                c.domain_min,
                &ConsiderationDef {
                    source: InputSource::Agent(c.input),
                    domain_min: c.domain_min,
                    domain_max: c.domain_max,
                    curve: c.curve,
                },
                spec.lut_table,
            )
            .map_err(|_| InvalidConfig)?;
        }
        self.hash = crate::wire_section::config_hash(spec)?;
        Ok(self)
    }

    /// Canonical identity of every authored table.
    pub const fn config_hash(&self) -> [u8; 32] {
        self.hash
    }

    /// All local actions in dense ID order.
    pub fn actions(&self) -> &[CrowdActionDef] {
        &self.actions
    }

    /// Borrow all five tables.
    pub fn as_spec(&self) -> CrowdConfigSpec<'_> {
        CrowdConfigSpec {
            archetypes: &self.archetypes,
            archetype_actions: &self.archetype_actions,
            actions: &self.actions,
            considerations: &self.considerations,
            lut_table: &self.lut_table,
        }
    }

    /// Look up a validated action.
    pub fn action(&self, id: CrowdActionId) -> Option<&CrowdActionDef> {
        self.actions.get(usize::from(id.0))
    }

    /// Look up a validated archetype.
    pub fn archetype(&self, id: CrowdArchetypeId) -> Option<&CrowdArchetypeDef> {
        self.archetypes.get(usize::from(id.0))
    }
}

#[cfg(feature = "alloc")]
impl CompiledCrowdConfig<'static> {
    /// Take ownership of tables (backed by `Arc<[T]>` for `O(1)` cloning) and run the same
    /// validation as [`CompiledCrowdConfig::bind`].
    ///
    /// # Errors
    ///
    /// Returns [`CrowdError::InvalidConfig`] if any table violates [`CompiledCrowdConfig::bind`]
    /// invariants.
    pub fn bind_owned(spec: OwnedCrowdConfigSpec) -> Result<Self, CrowdError> {
        Self {
            archetypes: RoBuf::owned(spec.archetypes.into_boxed_slice()),
            archetype_actions: RoBuf::owned(spec.archetype_actions.into_boxed_slice()),
            actions: RoBuf::owned(spec.actions.into_boxed_slice()),
            considerations: RoBuf::owned(spec.considerations.into_boxed_slice()),
            lut_table: RoBuf::owned(spec.lut_table.into_boxed_slice()),
            hash: [0; 32],
        }
        .validate()
    }
}

/// Storage-independent configuration reference.
#[derive(Debug, Clone)]
pub enum CrowdConfigRef<'a> {
    /// Caller-owned immutable tables.
    Borrowed(&'a CompiledCrowdConfig<'a>),
    /// Shared ownership for a self-contained world.
    #[cfg(feature = "alloc")]
    Shared(Arc<CompiledCrowdConfig<'static>>),
}

impl<'a> Deref for CrowdConfigRef<'a> {
    type Target = CompiledCrowdConfig<'a>;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(c) => c,
            #[cfg(feature = "alloc")]
            Self::Shared(c) => c,
        }
    }
}
