//! Name-referenced documents for offline compilation. Lists assign IDs in declaration
//! order. Each namespace is independent except that both slot lifetimes share one.
use crate::{prelude::*, validate::DiagnosticCode as Code};
use alloc::{collections::BTreeMap, format, string::String, vec::Vec};
use krisix::{
    brain::{Aggregation, ResponseCurve},
    identity::{CellKey, InputKey, SlotId, TargetKey},
    score::{NormalizedScore, UtilityValue},
    tick::TickDelta,
};
use serde::{Deserialize, Serialize};

/// Document schema accepted by the compiler.
pub const SCHEMA_VERSION: u16 = 2;

/// A complete portable source asset. Compiling it also performs cross-asset checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleDocument {
    /// Required Core asset.
    pub brain: BrainDocument,
    /// Optional planning domain.
    #[cfg(feature = "htn")]
    pub htn: Option<HtnDocument>,
    /// Optional crowd configuration.
    #[cfg(feature = "crowd")]
    pub crowd: Option<CrowdDocument>,
    /// Emit the merged debug section.
    #[serde(default)]
    pub include_symbols: bool,
}

/// Bound runtime assets, portable bytes and nonblocking warnings.
#[derive(Debug, Clone)]
pub struct CompiledAuthoring {
    /// Bound Core tables and names.
    pub built_brain: BuiltBrain,
    /// Bound planner tables and names.
    #[cfg(feature = "htn")]
    pub built_htn: Option<BuiltHtnDomain>,
    /// Bound crowd tables and names.
    #[cfg(feature = "crowd")]
    pub built_crowd: Option<BuiltCrowdConfig>,
    /// Wire v2 bundle.
    pub cooked: CookedBundle,
    /// Builder and cross-asset diagnostics.
    pub diagnostics: CookDiagnostics,
}

impl BundleDocument {
    /// Resolve names, bind each asset, diagnose the combination and cook the bundle.
    pub fn compile(&self) -> Result<CompiledAuthoring, CookDiagnostics> {
        let mut diagnostics = CookDiagnostics::default();
        let built_brain = self.brain.build(&mut diagnostics)?;
        let extras = BundleExtras::new().with_symbols(self.include_symbols);
        #[cfg(feature = "htn")]
        let built_htn = self
            .htn
            .as_ref()
            .map(|h| h.build(&built_brain, &mut diagnostics))
            .transpose()?;
        #[cfg(feature = "htn")]
        let extras = match &built_htn {
            Some(h) => extras.with_htn_domain(h),
            None => extras,
        };
        #[cfg(feature = "crowd")]
        let built_crowd = self
            .crowd
            .as_ref()
            .map(|c| c.build(&mut diagnostics))
            .transpose()?;
        #[cfg(feature = "crowd")]
        let extras = match &built_crowd {
            Some(c) => extras.with_crowd_config(c),
            None => extras,
        };
        diagnostics.extend(diagnose_bundle(&built_brain, &extras));
        if diagnostics.has_errors() {
            return Err(diagnostics);
        }
        let cooked = cook_bundle(&built_brain, extras)
            .map_err(|e| failure(Code::InvalidBrainStructure, "bundle", e))?;
        Ok(CompiledAuthoring {
            built_brain,
            #[cfg(feature = "htn")]
            built_htn,
            #[cfg(feature = "crowd")]
            built_crowd,
            cooked,
            diagnostics,
        })
    }
}

type Checked<T> = Result<T, CookDiagnostics>;
fn failure(code: Code, subject: &str, error: impl core::fmt::Display) -> CookDiagnostics {
    let mut report = CookDiagnostics::default();
    report.error(code, subject, format!("{error}"));
    report
}
fn invalid(subject: &str, error: impl core::fmt::Display) -> CookDiagnostics {
    failure(Code::InvalidBrainStructure, subject, error)
}
fn score(value: f32) -> Checked<NormalizedScore> {
    NormalizedScore::try_new(value).map_err(|_| {
        invalid(
            "score",
            format!("Expected a finite score in [0, 1], got {value}"),
        )
    })
}
fn utility(value: f32) -> Checked<UtilityValue> {
    UtilityValue::try_new(value).map_err(|_| invalid("utility", format!("Invalid utility {value}")))
}
fn one() -> f32 {
    1.0
}

struct Names<'a, T> {
    kind: &'static str,
    by_name: BTreeMap<&'a str, T>,
}
impl<'a, T: Copy> Names<'a, T> {
    fn new(kind: &'static str) -> Self {
        Self {
            kind,
            by_name: BTreeMap::new(),
        }
    }
    fn insert(&mut self, name: &'a str, id: T) -> Checked<()> {
        if name.trim().is_empty() || self.by_name.insert(name, id).is_some() {
            return Err(failure(
                Code::InvalidHandle,
                self.kind,
                format!("Empty or duplicate name '{name}'"),
            ));
        }
        Ok(())
    }
    fn get(&self, name: &str) -> Checked<T> {
        self.by_name.get(name).copied().ok_or_else(|| {
            failure(
                Code::InvalidHandle,
                self.kind,
                format!("Unknown {} '{name}'", self.kind),
            )
        })
    }
    fn optional(&self, name: &Option<String>) -> Checked<Option<T>> {
        name.as_deref().map(|n| self.get(n)).transpose()
    }
}
impl<'a, T: Copy + Ord> Names<'a, T> {
    fn symbols(kind: &'static str, table: &'a BTreeMap<T, String>) -> Checked<Self> {
        let mut names = Self::new(kind);
        for (&id, name) in table {
            names.insert(name, id)?;
        }
        Ok(names)
    }
    fn resolve(&self, id: &IdDoc<T>) -> Checked<T> {
        match id {
            IdDoc::Name(n) => self.get(n),
            IdDoc::Id(i) => Ok(*i),
        }
    }
}

/// Host-defined identifiers can use an explicit ID or a name from a symbol map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum IdDoc<T> {
    /// Symbolic reference.
    Name(String),
    /// Explicit host ID.
    Id(T),
}

/// Stable world target, independent of the declaration-order asset IDs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum TargetDoc {
    /// No target.
    #[default]
    None,
    /// Host entity.
    Entity(u64),
    /// Reservation slot.
    Slot(u32),
    /// Logical grid cell.
    Cell {
        /// Chunk column.
        chunk_x: i32,
        /// Chunk row.
        chunk_y: i32,
        /// Floor index.
        floor: u16,
        /// Local column.
        local_x: u16,
        /// Local row.
        local_y: u16,
    },
}
impl From<TargetDoc> for TargetKey {
    fn from(v: TargetDoc) -> Self {
        match v {
            TargetDoc::None => Self::None,
            TargetDoc::Entity(id) => Self::Entity(id),
            TargetDoc::Slot(id) => Self::Slot(SlotId(id)),
            TargetDoc::Cell {
                chunk_x,
                chunk_y,
                floor,
                local_x,
                local_y,
            } => Self::Cell(CellKey {
                chunk_x,
                chunk_y,
                floor,
                local_x,
                local_y,
            }),
        }
    }
}

// Keep spelling and exhaustive conversions aligned with the runtime enums.
macro_rules! choices {
    ($name:ident,$runtime:ident,$first:ident $(,$item:ident)*)=>{
        #[doc=concat!("Serializable choices for ",stringify!($runtime),".")]
        #[derive(Debug,Clone,Copy,PartialEq,Serialize,Deserialize,Default)]
        pub enum $name {
            #[doc=concat!("See [",stringify!($runtime),"::",stringify!($first),"].")]
            #[default] $first,
            $(#[doc=concat!("See [",stringify!($runtime),"::",stringify!($item),"].")] $item,)*
        }
        impl From<$name> for $runtime {
            fn from(v:$name)->Self {match v {$name::$first=>Self::$first,$($name::$item=>Self::$item,)*}}
        }
    };
}
choices!(
    AggregationDoc,
    Aggregation,
    Product,
    CompensatedProduct,
    Minimum
);

/// Curve parameters in normalized units. LUT offsets are assigned during compilation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum ResponseCurveDoc {
    /// Linear interpolation.
    Linear {
        /// Left endpoint.
        y0: f32,
        /// Right endpoint.
        y1: f32,
    },
    /// Two constant levels separated by a threshold.
    Step {
        /// Switch point.
        threshold: f32,
        /// Lower level.
        below: f32,
        /// Upper level.
        above: f32,
    },
    /// Smooth interpolation.
    Smoothstep {
        /// Left endpoint.
        y0: f32,
        /// Right endpoint.
        y1: f32,
    },
    /// Integer power response.
    Polynomial {
        /// Positive exponent.
        exponent: u8,
        /// Left endpoint.
        y0: f32,
        /// Right endpoint.
        y1: f32,
    },
    /// Rational sigmoid response.
    RationalSigmoid {
        /// Shape parameter.
        k: f32,
        /// Left endpoint.
        y0: f32,
        /// Right endpoint.
        y1: f32,
    },
    /// At least two equally spaced samples.
    BakedLut(Vec<f32>),
}
impl ResponseCurveDoc {
    fn lower(
        &self,
        lut: impl FnOnce(&[NormalizedScore]) -> Result<LutHandle, CookError>,
    ) -> Checked<ResponseCurve> {
        Ok(match *self {
            Self::Linear { y0, y1 } => ResponseCurve::linear(score(y0)?, score(y1)?),
            Self::Step {
                threshold,
                below,
                above,
            } => ResponseCurve::Step {
                threshold: score(threshold)?,
                below: score(below)?,
                above: score(above)?,
            },
            Self::Smoothstep { y0, y1 } => ResponseCurve::Smoothstep {
                y0: score(y0)?,
                y1: score(y1)?,
            },
            Self::Polynomial { exponent, y0, y1 } => ResponseCurve::Polynomial {
                exponent,
                y0: score(y0)?,
                y1: score(y1)?,
            },
            Self::RationalSigmoid { k, y0, y1 } => ResponseCurve::RationalSigmoid {
                k,
                y0: score(y0)?,
                y1: score(y1)?,
            },
            Self::BakedLut(ref values) => lut(&values
                .iter()
                .copied()
                .map(score)
                .collect::<Checked<Vec<_>>>()?)
            .map_err(|e| invalid("BakedLut", e))?
            .as_curve(),
        })
    }
}

mod brain;
pub use brain::*;
#[cfg(feature = "htn")]
mod htn;
#[cfg(feature = "htn")]
pub use htn::*;
#[cfg(feature = "crowd")]
mod crowd;
#[cfg(feature = "crowd")]
pub use crowd::*;
