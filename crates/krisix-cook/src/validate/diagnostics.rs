use alloc::{string::String, vec::Vec};
use core::fmt;

macro_rules! categories {
    ($(#[$attr:meta])* pub enum $name:ident { $($(#[$doc:meta])* $variant:ident,)* }) => {
        $(#[$attr])*
        #[non_exhaustive]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        pub enum $name { $($(#[$doc])* $variant,)* }

        #[cfg(feature = "serde")]
        impl serde::Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(match self {
                    $(Self::$variant => stringify!($variant),)*
                })
            }
        }

        #[cfg(feature = "serde")]
        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let value = String::deserialize(d)?;
                match value.as_str() {
                    $(stringify!($variant) => Ok(Self::$variant),)*
                    other => Err(serde::de::Error::unknown_variant(
                        other, &[$(stringify!($variant),)*],
                    )),
                }
            }
        }
    }
}

categories! {
    /// Whether an issue prevents compilation.
    pub enum DiagnosticSeverity {
        /// The asset cannot be compiled.
        Error,
        /// The asset may be compiled but warrants review.
        Warning,
    }
}
categories! {
    /// Stable categories for editor filtering and reporting.
    pub enum DiagnosticCode {
        /// No initial scope exists.
        MissingRootScope,
        /// Unknown handle at the point of use.
        InvalidHandle,
        /// Repeated action in a scope.
        DuplicateScopeAction,
        /// Core binding invariant failed.
        InvalidBrainStructure,
        /// An index or table exceeds its representation.
        CapacityExceeded,
        /// No path from the root.
        UnreachableScope,
        /// No scope references the action.
        UnusedAction,
        /// No action uses this pool.
        UnusedQuotaPool,
        /// Planner domain invariant failed.
        HtnInvalidDomain,
        /// Missing Core action.
        HtnUnknownAction,
        /// Incompatible targeting contract.
        HtnTargetMismatch,
        /// Non-slot target for a slot-keyed quota.
        HtnSlotQuotaViolation,
        /// Missing cell for a vantage-keyed quota.
        HtnVantageQuotaViolation,
        /// Unreferenced planner fact.
        HtnUnusedFact,
        /// No decomposition is available.
        HtnEmptyCompound,
        /// Invalid logical spatial configuration.
        SpatialInvalidGrid,
        /// Crowd binding invariant failed.
        CrowdInvalidConfig,
        /// Repeated action in an archetype.
        CrowdDuplicateArchetypeAction,
        /// No archetype references this action.
        CrowdUnusedAction,
        /// No local actions for this archetype.
        CrowdEmptyArchetype,
    }
}

/// One issue tied to an authored name or table.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CookDiagnostic {
    /// Impact on compilation.
    pub severity: DiagnosticSeverity,
    /// Machine-readable category.
    pub code: DiagnosticCode,
    /// Authored name or table path.
    pub subject: String,
    /// Human-readable explanation.
    pub message: String,
}
impl fmt::Display for CookDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} [{:?}] {}: {}",
            self.severity, self.code, self.subject, self.message
        )
    }
}

/// Deterministically ordered errors and non-blocking warnings.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CookDiagnostics {
    entries: Vec<CookDiagnostic>,
}
impl CookDiagnostics {
    /// All issues in pass order.
    pub fn entries(&self) -> &[CookDiagnostic] {
        &self.entries
    }
    /// Blocking issues.
    pub fn errors(&self) -> impl Iterator<Item = &CookDiagnostic> {
        self.entries
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
    }
    /// Advisory issues.
    pub fn warnings(&self) -> impl Iterator<Item = &CookDiagnostic> {
        self.entries
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Warning)
    }
    /// Whether any error was found.
    pub fn has_errors(&self) -> bool {
        self.errors().next().is_some()
    }
    /// Whether no issues were found.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// Total number of issues.
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[cfg(feature = "serde")]
    pub(crate) fn extend(&mut self, other: Self) {
        self.entries.extend(other.entries);
    }
    pub(crate) fn error(
        &mut self,
        code: DiagnosticCode,
        subject: impl Into<String>,
        message: impl Into<String>,
    ) {
        self.entries.push(CookDiagnostic {
            severity: DiagnosticSeverity::Error,
            code,
            subject: subject.into(),
            message: message.into(),
        });
    }
    pub(crate) fn warn(
        &mut self,
        code: DiagnosticCode,
        subject: impl Into<String>,
        message: impl Into<String>,
    ) {
        self.entries.push(CookDiagnostic {
            severity: DiagnosticSeverity::Warning,
            code,
            subject: subject.into(),
            message: message.into(),
        });
    }
}
impl fmt::Display for CookDiagnostics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, d) in self.entries.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            d.fmt(f)?;
        }
        Ok(())
    }
}

#[cfg(feature = "serde")]
mod serialization {
    use super::*;
    use serde::{
        Deserialize, Serialize,
        de::{Error, MapAccess, SeqAccess, Visitor},
        ser::SerializeStruct,
    };
    // The workspace enables serde with alloc only. Support both named fields and sequences.
    macro_rules! record {
        ($ty:ident, $($key:ident),+) => {
            impl Serialize for $ty {
                fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                    let count = [$(stringify!($key)),+].len();
                    let mut fields = s.serialize_struct(stringify!($ty), count)?;
                    $(fields.serialize_field(stringify!($key), &self.$key)?;)+
                    fields.end()
                }
            }

            impl<'de> Deserialize<'de> for $ty {
                fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                    struct Fields;
                    impl<'de> Visitor<'de> for Fields {
                        type Value = $ty;
                        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                            f.write_str(stringify!($ty))
                        }
                        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<$ty, A::Error> {
                            Ok($ty {
                                $($key: seq.next_element()?
                                    .ok_or_else(|| A::Error::missing_field(stringify!($key)))?,)+
                            })
                        }
                        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<$ty, A::Error> {
                            $(let mut $key = None;)+
                            while let Some(key) = map.next_key::<String>()? {
                                match key.as_str() {
                                    $(stringify!($key) => {
                                        if $key.is_some() {
                                            return Err(A::Error::duplicate_field(stringify!($key)));
                                        }
                                        $key = Some(map.next_value()?);
                                    })+
                                    _ => { map.next_value::<serde::de::IgnoredAny>()?; }
                                }
                            }
                            Ok($ty {
                                $($key: $key.ok_or_else(|| A::Error::missing_field(stringify!($key)))?,)+
                            })
                        }
                    }
                    d.deserialize_struct(stringify!($ty), &[$(stringify!($key)),+], Fields)
                }
            }
        };
    }
    record!(CookDiagnostic, severity, code, subject, message);
    record!(CookDiagnostics, entries);
}
