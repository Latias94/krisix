//! Structural comparison of KRISIXCP v1 without runtime instances.
//!
//! Checks framing, field encodings and record order without enforcing restore
//! invariants. A stale simulation digest must never hide a changed field.
//! Disabled extensions use domain-separated BLAKE3 over their raw payloads.

use crate::{CookError, symbols::DebugSymbolTable};
use alloc::{
    format,
    string::{String, ToString},
    vec::Vec,
};
use core::fmt::{self, Write};
use krisix::{
    identity::{ActionId, PoolId, ScopeId, TargetKey},
    snapshot::CanonicalHasher,
    wire::{
        EnvelopeView, KRISIXCP_MAGIC, SectionEntry, SectionKind as Kind, WireError, WireLimits,
        WireReader as Reader,
    },
};

#[cfg(feature = "crowd")]
mod crowd;
#[cfg(feature = "htn")]
mod htn;
mod kernel;
#[cfg(feature = "spatial")]
mod spatial;

/// Report limits and symbol provenance. Parsing and counting continue beyond the budget.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffOptions {
    /// Maximum number of detailed entries to retain in each section.
    pub max_entries_per_section: usize,
    /// Maximum detailed entries across all sections.
    pub max_total_entries: usize,
    /// Maximum combined UTF-8 bytes in retained paths and both rendered values.
    pub max_total_bytes: usize,
    /// Maximum bytes per rendered value, including the truncation marker.
    pub max_value_bytes: usize,
    /// Bind names to matching CORE hashes. Without a hash, both brains must agree.
    pub symbols_brain_hash: Option<[u8; 32]>,
    /// Bind HTN facts and tasks to this domain. Without a hash, both domains must agree.
    pub symbols_htn_domain_hash: Option<[u8; 32]>,
    /// Bind Crowd actions and archetypes to this config. Without a hash, both configs must agree.
    pub symbols_crowd_config_hash: Option<[u8; 32]>,
    #[cfg(feature = "spatial")]
    grid: Option<spatial::Geometry>,
    #[cfg(feature = "spatial")]
    flow: Option<spatial::Geometry>,
}

impl DiffOptions {
    /// Retain up to 64 differences per section.
    pub const fn new() -> Self {
        Self {
            max_entries_per_section: 64,
            max_total_entries: 512,
            max_total_bytes: 256 * 1024,
            max_value_bytes: 256,
            symbols_brain_hash: None,
            symbols_htn_domain_hash: None,
            symbols_crowd_config_hash: None,
            #[cfg(feature = "spatial")]
            grid: None,
            #[cfg(feature = "spatial")]
            flow: None,
        }
    }

    /// Associate the supplied debug symbols with their originating brain.
    pub const fn with_symbols_brain_hash(mut self, brain_hash: [u8; 32]) -> Self {
        self.symbols_brain_hash = Some(brain_hash);
        self
    }

    /// Associate HTN symbols with their originating domain.
    pub const fn with_symbols_htn_domain_hash(mut self, hash: [u8; 32]) -> Self {
        self.symbols_htn_domain_hash = Some(hash);
        self
    }

    /// Associate Crowd symbols with their originating configuration.
    pub const fn with_symbols_crowd_config_hash(mut self, hash: [u8; 32]) -> Self {
        self.symbols_crowd_config_hash = Some(hash);
        self
    }
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// A single change, in left-to-right order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldDiff {
    /// Logical field path within the section.
    pub path: String,
    /// Original value or a missing marker.
    pub left: String,
    /// Compared value or a missing marker.
    pub right: String,
}

#[cfg(feature = "serde")]
impl serde::Serialize for FieldDiff {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut s = serializer.serialize_struct("FieldDiff", 3)?;
        s.serialize_field("path", &self.path)?;
        s.serialize_field("left", &self.left)?;
        s.serialize_field("right", &self.right)?;
        s.end()
    }
}

/// How the section was compared, independent of the report budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionComparison {
    /// Parsed both payloads field by field.
    Structural,
    /// Compared opaque payloads by length and bytes, reporting BLAKE3 hashes.
    RawBytes,
    /// Only one directory contained this section.
    PresenceMismatch,
    /// The two schema versions differ.
    VersionMismatch,
}

#[cfg(feature = "serde")]
impl serde::Serialize for SectionComparison {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let name = match self {
            Self::Structural => "Structural",
            Self::RawBytes => "RawBytes",
            Self::PresenceMismatch => "PresenceMismatch",
            Self::VersionMismatch => "VersionMismatch",
        };
        serializer.serialize_unit_variant("SectionComparison", *self as u32, name)
    }
}

/// Result for one section in the union of the two directories.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionDiff {
    /// Wire kind name.
    pub section: &'static str,
    /// Comparison performed for this section.
    pub comparison: SectionComparison,
    /// Whether the schema and payload agree.
    pub identical: bool,
    /// Original payload bytes, zero when absent.
    pub left_len: usize,
    /// Compared payload bytes, zero when absent.
    pub right_len: usize,
    /// Changes retained in traversal order.
    pub diffs: Vec<FieldDiff>,
    /// Number of additional changes beyond the budget.
    pub truncated_count: usize,
}

/// Complete checkpoint comparison in wire kind order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointDiff {
    /// True when all sections match.
    pub identical: bool,
    /// Includes matching sections.
    pub sections: Vec<SectionDiff>,
}

#[cfg(feature = "serde")]
impl serde::Serialize for SectionDiff {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut s = serializer.serialize_struct("SectionDiff", 7)?;
        s.serialize_field("section", &self.section)?;
        s.serialize_field("comparison", &self.comparison)?;
        s.serialize_field("identical", &self.identical)?;
        s.serialize_field("left_len", &self.left_len)?;
        s.serialize_field("right_len", &self.right_len)?;
        s.serialize_field("diffs", &self.diffs)?;
        s.serialize_field("truncated_count", &self.truncated_count)?;
        s.end()
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for CheckpointDiff {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut s = serializer.serialize_struct("CheckpointDiff", 2)?;
        s.serialize_field("identical", &self.identical)?;
        s.serialize_field("sections", &self.sections)?;
        s.end()
    }
}

impl CheckpointDiff {
    /// Whether both checkpoints agree, even with a zero entry budget.
    pub fn is_identical(&self) -> bool {
        self.identical
    }
    /// Count all changes including omitted entries.
    pub fn total_diffs(&self) -> usize {
        self.sections
            .iter()
            .map(|s| s.diffs.len() + s.truncated_count)
            .sum()
    }
    /// Render a deterministic human-readable report.
    pub fn format_report(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for CheckpointDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = |same| if same { "identical" } else { "different" };
        let total = self.total_diffs();
        writeln!(
            f,
            "KRISIXCP {} ({total} difference{})",
            status(self.identical),
            if total == 1 { "" } else { "s" }
        )?;
        for s in &self.sections {
            writeln!(
                f,
                "[{}] {} ({:?}, {} -> {} bytes)",
                s.section,
                status(s.identical),
                s.comparison,
                s.left_len,
                s.right_len
            )?;
            for d in &s.diffs {
                writeln!(f, "  {}: {} -> {}", d.path, d.left, d.right)?;
            }
            if s.truncated_count != 0 {
                writeln!(f, "  ... {} omitted (truncated)", s.truncated_count)?;
            }
        }
        Ok(())
    }
}

type ResultWire<T = ()> = Result<T, WireError>;
const MISSING: &str = "<missing>";

fn section_name(kind: Kind) -> Option<&'static str> {
    Some(match kind {
        Kind::CORE => "CORE",
        Kind::SPATIAL_GRID => "SPATIAL_GRID",
        Kind::SPATIAL_GRAPH => "SPATIAL_GRAPH",
        Kind::SPATIAL_EQS => "SPATIAL_EQS",
        Kind::SPATIAL_FLOW_FIELD => "SPATIAL_FLOW_FIELD",
        Kind::CROWD_STATE => "CROWD_STATE",
        Kind::HTN_PLANNER => "HTN_PLANNER",
        Kind::HTN_PLANNER_SET => "HTN_PLANNER_SET",
        _ => return None,
    })
}

fn directory(bytes: &[u8], limits: &WireLimits) -> ResultWire<Vec<SectionEntry>> {
    if !bytes.starts_with(&KRISIXCP_MAGIC) {
        return Err(WireError::InvalidMagic);
    }
    let view = EnvelopeView::parse_directory_with_versions(bytes, limits, |kind| {
        section_name(kind).is_some()
    })?;
    let entries: Vec<_> = view.entries().collect();
    if !entries.iter().any(|e| e.kind == Kind::CORE) {
        return Err(WireError::MissingSection(Kind::CORE));
    }
    Ok(entries)
}

/// Compare full `KRISIXCP v1` checkpoints without instantiating runtime engines.
///
/// Each checkpoint requires `SectionKind::CORE`; unknown required sections fail parsing.
/// Supported v1 payloads are validated even when presence or version differs. Grid v1 stores only
/// a configuration hash: supply a matching grid config in `options` (for example via
/// [`crate::DecodedBundle::diff_options`]) for floor/row/column labels, otherwise paths use linear
/// indices per layer.
///
/// # Errors
///
/// Returns [`CookError::Wire`] on invalid envelope framing, bad magic, unsupported required
/// sections, or malformed payloads; or [`CookError::CapacityExceeded`] if decoding bounds in
/// `limits` are exceeded.
pub fn diff_checkpoints(
    left: &[u8],
    right: &[u8],
    limits: &WireLimits,
    symbols: Option<&DebugSymbolTable>,
    options: DiffOptions,
) -> Result<CheckpointDiff, CookError> {
    let a = directory(left, limits)?;
    let b = directory(right, limits)?;
    let mut sections = Vec::new();
    let mut budget = Budget {
        entries: options.max_total_entries,
        bytes: options.max_total_bytes,
    };
    // CORE precedes all extensions that can reference action symbols.
    let mut core_symbols = [None; 2];
    let mut dirs = [a.as_slice(), b.as_slice()];
    while let Some(kind) = dirs.iter().filter_map(|d| d.first().map(|e| e.kind)).min() {
        let mut versions = [None; 2];
        let mut payloads = [&[][..]; 2];
        for (i, bytes) in [left, right].into_iter().enumerate() {
            if let Some((e, rest)) = dirs[i].split_first().filter(|(e, _)| e.kind == kind) {
                dirs[i] = rest;
                versions[i] = Some(e.schema_version);
                // EnvelopeView checked both endpoints against this slice.
                payloads[i] = &bytes[e.offset as usize..(e.offset + e.length) as usize];
            }
        }
        let mut section = SectionDiff {
            section: if kind == Kind::DEBUG_SYMBOLS {
                "DEBUG_SYMBOLS"
            } else {
                section_name(kind).unwrap_or("OPTIONAL")
            },
            comparison: SectionComparison::Structural,
            identical: true,
            left_len: payloads[0].len(),
            right_len: payloads[1].len(),
            diffs: Vec::new(),
            truncated_count: 0,
        };
        let mut w = Walk {
            inputs: payloads,
            enabled: [true; 2],
            report: &mut section,
            prefix: String::new(),
            source_symbols: symbols,
            core_symbols,
            symbols: [None; 2],
            budget: &mut budget,
            options,
            silent: false,
        };
        if w.report.section == "OPTIONAL" {
            let _ = write!(w.prefix, "kind[{}].", kind.0);
        }
        let supported = match kind {
            #[cfg(feature = "spatial")]
            Kind::SPATIAL_GRID
            | Kind::SPATIAL_GRAPH
            | Kind::SPATIAL_EQS
            | Kind::SPATIAL_FLOW_FIELD => krisix_spatial::wire_section::SPATIAL_SCHEMA_VERSION,
            #[cfg(feature = "crowd")]
            Kind::CROWD_STATE => krisix_crowd::CROWD_SCHEMA_VERSION,
            #[cfg(feature = "htn")]
            Kind::HTN_PLANNER | Kind::HTN_PLANNER_SET => {
                krisix_htn::wire_section::HTN_SCHEMA_VERSION
            }
            _ => krisix::wire_codec::CORE_SCHEMA_VERSION,
        };
        if versions[0] != versions[1] {
            if versions.contains(&None) {
                w.report.comparison = SectionComparison::PresenceMismatch;
                w.compare("presence", versions, |out, _, v| {
                    write!(out, "present (v{v})")
                });
            } else {
                w.report.comparison = SectionComparison::VersionMismatch;
                w.compare("schema_version", versions, |out, _, v| write!(out, "{v}"));
            }
            // Walk only the supported side. The mismatch already counts as one change.
            w.silent = true;
            w.enabled = versions.map(|v| v == Some(supported));
            for (input, enabled) in w.inputs.iter_mut().zip(w.enabled) {
                if !enabled {
                    *input = &[];
                }
            }
        }
        match (kind, versions.contains(&Some(supported))) {
            (Kind::CORE, true) => {
                w.core()?;
                core_symbols = w.core_symbols;
            }
            #[cfg(feature = "spatial")]
            (Kind::SPATIAL_GRID, true) => w.grid()?,
            #[cfg(feature = "spatial")]
            (Kind::SPATIAL_GRAPH, true) => w.graph()?,
            #[cfg(feature = "spatial")]
            (Kind::SPATIAL_EQS, true) => w.eqs()?,
            #[cfg(feature = "spatial")]
            (Kind::SPATIAL_FLOW_FIELD, true) => w.flow()?,
            #[cfg(feature = "crowd")]
            (Kind::CROWD_STATE, true) => w.crowd_state()?,
            #[cfg(feature = "htn")]
            (Kind::HTN_PLANNER, true) => w.planner()?,
            #[cfg(feature = "htn")]
            (Kind::HTN_PLANNER_SET, true) => w.planner_set()?,
            _ if w.silent => w.inputs = [&[]; 2],
            _ => {
                w.report.comparison = SectionComparison::RawBytes;
                w.raw();
            }
        }
        w.eof()?;
        sections.push(section);
    }
    Ok(CheckpointDiff {
        identical: sections.iter().all(|s| s.identical),
        sections,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Digest([u8; 32]);
impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Float(u32);
impl fmt::Debug for Float {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:08x} ({})", self.0, f32::from_bits(self.0))
    }
}

#[cfg(feature = "spatial")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Float64(u64);
#[cfg(feature = "spatial")]
impl fmt::Debug for Float64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:016x} ({})", self.0, f64::from_bits(self.0))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Bool(bool),
    Int(i32),
    Score(Float),
    Target(TargetKey),
}

fn digest(r: &mut Reader<'_>) -> ResultWire<Digest> {
    r.hash32().map(Digest)
}

// Compare the exact wire bits, including noncanonical values in damaged checkpoints.
fn float(r: &mut Reader<'_>) -> ResultWire<Float> {
    r.u32().map(Float)
}

fn optional<'a, T>(
    r: &mut Reader<'a>,
    read: fn(&mut Reader<'a>) -> ResultWire<T>,
) -> ResultWire<Option<T>> {
    r.bool()?.then(|| read(r)).transpose()
}

fn value(r: &mut Reader<'_>) -> ResultWire<Value> {
    Ok(match r.u8()? {
        0 => Value::Bool(r.bool()?),
        1 => Value::Int(r.i32()?),
        2 => Value::Score(float(r)?),
        3 => Value::Target(r.target()?),
        _ => return Err(WireError::InvalidFlags),
    })
}

fn label(r: &mut Reader<'_>, labels: &[&'static str]) -> ResultWire<&'static str> {
    labels
        .get(r.u8()? as usize)
        .copied()
        .ok_or(WireError::InvalidFlags)
}

struct Budget {
    entries: usize,
    bytes: usize,
}

// Stop formatting even a very long debug name as soon as the value is full.
struct ValueWriter {
    text: String,
    limit: usize,
}

impl fmt::Write for ValueWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let remaining = self.limit - self.text.len();
        if s.len() <= remaining {
            self.text.push_str(s);
            return Ok(());
        }
        let marker = &"..."[..self.limit.min(3)];
        let end = self.limit - marker.len();
        if self.text.len() > end {
            self.text.truncate(char_boundary(&self.text, end));
        } else {
            self.text
                .push_str(&s[..char_boundary(s, end - self.text.len())]);
        }
        self.text.push_str(marker);
        Err(fmt::Error)
    }
}

// str::floor_char_boundary is newer than the workspace MSRV.
fn char_boundary(s: &str, mut end: usize) -> usize {
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

// A disabled reader stays exactly where it is until its peer finishes the
// optional field or unmatched record. Only retained differences own strings.
struct Walk<'a, 'b, 'sym> {
    // Keep unread slices so keyed records can be peeked without consuming either side.
    inputs: [&'a [u8]; 2],
    enabled: [bool; 2],
    report: &'b mut SectionDiff,
    prefix: String,
    source_symbols: Option<&'sym DebugSymbolTable>,
    // HTN steps reference Core actions and channels even when the domain differs.
    core_symbols: [Option<&'sym DebugSymbolTable>; 2],
    symbols: [Option<&'sym DebugSymbolTable>; 2],
    budget: &'b mut Budget,
    options: DiffOptions,
    silent: bool,
}

type Counts = [usize; 2];
fn present(pair: [Option<bool>; 2]) -> [bool; 2] {
    pair.map(|v| v == Some(true))
}

impl<'a> Walk<'a, '_, '_> {
    fn eof(&self) -> ResultWire {
        if self.inputs.iter().any(|r| !r.is_empty()) {
            return Err(WireError::OutOfBounds);
        }
        Ok(())
    }
    fn raw(&mut self) {
        let payloads = self.inputs.map(Some);
        self.compare(
            "length",
            payloads.map(|p| p.map(<[u8]>::len)),
            |out, _, n| write!(out, "{n}"),
        );
        self.compare("blake3", payloads, |out, _, p| {
            let mut hash = CanonicalHasher::new(b"checkpoint.diff.raw.v1");
            hash.update(p);
            write!(out, "{:?}", Digest(hash.finalize()))
        });
        self.inputs = [&[]; 2];
    }
    fn compare<T: PartialEq>(
        &mut self,
        path: impl fmt::Display,
        pair: [Option<T>; 2],
        render: impl Fn(&mut dyn fmt::Write, usize, T) -> fmt::Result,
    ) {
        if self.silent || pair[0] == pair[1] {
            return;
        }
        self.report.identical = false;
        if self.report.diffs.len() >= self.options.max_entries_per_section
            || self.budget.entries == 0
            || self.budget.bytes == 0
        {
            self.report.truncated_count += 1;
            return;
        }
        let path = format!("{}{path}", self.prefix);
        let [left, right] = pair;
        let value = |side, item| {
            let mut out = ValueWriter {
                text: String::new(),
                limit: self.options.max_value_bytes,
            };
            // ValueWriter returns fmt::Error as soon as it has appended the marker.
            let _ = match item {
                Some(v) => render(&mut out, side, v),
                None => out.write_str(MISSING),
            };
            out.text
        };
        let left = value(0, left);
        let right = value(1, right);
        let bytes = path.len() + left.len() + right.len();
        if bytes > self.budget.bytes {
            // Keep a stable prefix even if a later, shorter change would fit.
            self.budget.entries = 0;
            self.report.truncated_count += 1;
            return;
        }
        self.budget.entries -= 1;
        self.budget.bytes -= bytes;
        self.report.diffs.push(FieldDiff { path, left, right });
    }
    fn read<T>(
        &mut self,
        decode: impl Fn(&mut Reader<'a>) -> ResultWire<T>,
    ) -> ResultWire<[Option<T>; 2]> {
        let mut pair = [None, None];
        for (i, input) in self.inputs.iter_mut().enumerate() {
            if self.enabled[i] {
                let mut reader = Reader::new(input);
                pair[i] = Some(decode(&mut reader)?);
                *input = &input[reader.pos()..];
            }
        }
        Ok(pair)
    }
    fn field<T: Copy + fmt::Debug + Eq>(
        &mut self,
        path: impl fmt::Display,
        decode: impl Fn(&mut Reader<'a>) -> ResultWire<T>,
    ) -> ResultWire<[Option<T>; 2]> {
        let pair = self.read(decode)?;
        self.compare(path, pair, |out, _, v| write!(out, "{v:?}"));
        Ok(pair)
    }
    fn count(&mut self, path: &str) -> ResultWire<Counts> {
        Ok(self
            .field(path, Reader::count)?
            .map(Option::unwrap_or_default))
    }
    fn bind_symbols(&mut self, hashes: [Option<Digest>; 2], expected: Option<[u8; 32]>) {
        self.symbols = match expected {
            Some(hash) => hashes.map(|id| self.source_symbols.filter(|_| id == Some(Digest(hash)))),
            None if hashes[0] == hashes[1] => [self.source_symbols; 2],
            None => [None; 2],
        };
    }
    fn symbol<T: Copy + fmt::Debug + Eq>(
        &mut self,
        path: impl fmt::Display,
        decode: impl Fn(&mut Reader<'a>) -> ResultWire<T>,
        lookup: impl Fn(&DebugSymbolTable, T) -> Option<&str>,
    ) -> ResultWire {
        let symbols = self.symbols;
        let pair = self.read(decode)?;
        self.compare(path, pair, |out, side, v| {
            named(out, v, symbols[side].and_then(|s| lookup(s, v)))
        });
        Ok(())
    }
    fn action(&mut self) -> ResultWire {
        self.channel_action(None)
    }
    fn channel_action(&mut self, channel: Option<u8>) -> ResultWire {
        let symbols = self.core_symbols;
        let pair = self.read(|r| Ok(ActionId(r.u16()?)))?;
        self.compare("action", pair, |out, side, v| {
            named(out, v, symbols[side].and_then(|s| s.action_name(v)))?;
            if let Some(label) = channel.and_then(|id| symbols[side]?.channels.get(&id)) {
                write!(out, " on {label:?}")?;
            }
            Ok(())
        });
        Ok(())
    }
    fn branch(
        &mut self,
        enabled: [bool; 2],
        body: impl FnOnce(&mut Self) -> ResultWire,
    ) -> ResultWire {
        let prev = self.enabled;
        self.enabled = [prev[0] && enabled[0], prev[1] && enabled[1]];
        if self.enabled.contains(&true) {
            body(self)?;
        }
        self.enabled = prev;
        Ok(())
    }
    fn extent(&self, counts: Counts) -> usize {
        (0..2)
            .filter(|&i| self.enabled[i])
            .map(|i| counts[i])
            .max()
            .unwrap_or(0)
    }
    fn indexed(
        &mut self,
        name: &str,
        counts: Counts,
        mut body: impl FnMut(&mut Self) -> ResultWire,
    ) -> ResultWire {
        let len = self.prefix.len();
        for i in 0..self.extent(counts) {
            let _ = write!(self.prefix, "{name}[{i}].");
            self.branch(counts.map(|n| i < n), &mut body)?;
            self.prefix.truncate(len);
        }
        Ok(())
    }
    // Merge sorted ID streams. A one-sided record is still parsed in full,
    // but its presence accounts for a single change instead of one per field.
    fn keyed<K: Copy + Ord + fmt::Debug>(
        &mut self,
        name: &str,
        id_type: &str,
        mut remaining: Counts,
        peek: impl Fn(&mut Reader<'a>) -> ResultWire<K>,
        mut body: impl FnMut(&mut Self) -> ResultWire,
    ) -> ResultWire {
        let mut previous = None;
        while remaining != [0; 2] {
            let mut ids = [None; 2];
            for i in 0..2 {
                if remaining[i] > 0 {
                    ids[i] = Some(peek(&mut Reader::new(self.inputs[i]))?);
                }
            }
            let id = ids
                .into_iter()
                .flatten()
                .min()
                .ok_or(WireError::OutOfBounds)?;
            if previous.is_some_and(|p| p >= id) {
                return Err(WireError::Unsorted);
            }
            previous = Some(id);
            let take = ids.map(|v| v == Some(id));
            self.compare(
                format_args!("{name}[{id:?}]"),
                take.map(|yes| yes.then_some(id)),
                |out, _, v| write!(out, "{id_type}({v:?})"),
            );
            let len = self.prefix.len();
            let _ = write!(self.prefix, "{name}[{id:?}].");
            let silent = self.silent;
            self.silent |= ids[0] != ids[1];
            self.branch(take, &mut body)?;
            self.silent = silent;
            self.prefix.truncate(len);
            for i in 0..2 {
                remaining[i] -= usize::from(take[i]);
            }
        }
        Ok(())
    }
}

fn named(out: &mut dyn fmt::Write, v: impl fmt::Debug, name: Option<&str>) -> fmt::Result {
    match name {
        Some(s) => write!(out, "{v:?} ({s:?})"),
        None => write!(out, "{v:?}"),
    }
}

#[cfg(any(feature = "spatial", feature = "htn"))]
impl<'a> Walk<'a, '_, '_> {
    fn sequence<T: Copy + fmt::Debug + Eq>(
        &mut self,
        name: &str,
        counts: Counts,
        decode: fn(&mut Reader<'a>) -> ResultWire<T>,
    ) -> ResultWire {
        for i in 0..self.extent(counts) {
            self.branch(counts.map(|n| i < n), |w| {
                w.field(format_args!("{name}[{i}]"), decode)?;
                Ok(())
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(any(feature = "spatial", feature = "crowd"))]
    mod extensions;
    use super::{CheckpointDiff, DiffOptions, Kind, SectionComparison, diff_checkpoints};
    use crate::{
        CookError,
        builder::{ActionDraft, BrainBuilder},
        symbols::DebugSymbolTable,
    };
    use alloc::{vec, vec::Vec};
    use krisix::{
        prelude::*,
        wire_codec::{encode_snapshot_payload, snapshot_payload_len},
    };

    fn envelope(parts: &[(Kind, u16, &[u8])]) -> Vec<u8> {
        let count = parts.len() as u32;
        let len =
            SectionWriter::envelope_len(count, parts.iter().map(|p| p.2.len()).sum()).unwrap();
        let mut buf = vec![0; len];
        let mut w = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, count).unwrap();
        for &(kind, version, bytes) in parts {
            let flags = if kind >= Kind::DEBUG_SYMBOLS {
                SectionFlags::OPTIONAL
            } else {
                SectionFlags::REQUIRED
            };
            w.push(kind, version, flags, bytes).unwrap();
        }
        w.finish().unwrap();
        buf
    }

    fn diff(a: &[u8], b: &[u8]) -> CheckpointDiff {
        diff_checkpoints(a, b, &WireLimits::default(), None, DiffOptions::new()).unwrap()
    }

    struct World;
    impl WorldView for World {
        fn read_input(
            &self,
            _: AgentId,
            _: TargetKey,
            _: InputKey,
        ) -> Result<NormalizedScore, KrisixError> {
            Ok(NormalizedScore::ONE)
        }
    }

    #[test]
    fn group_only_diff_uses_stable_ids_and_named_slots() {
        let _fp = DeterministicFpGuard::enter();
        let mut builder = BrainBuilder::new(1, 1);
        builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
        let slot = builder.add_group_slot("alarm", SlotValue::Int(0));
        let built = builder.build().unwrap();
        let mut k =
            Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 1, 0)).unwrap();
        k.register_group(GroupId(88)).unwrap();
        let [a, b] = [3, 4].map(|v| {
            k.set_group_slots(
                GroupId(88),
                &[SlotUpdate {
                    key: slot.key(),
                    value: SlotValue::Int(v),
                }],
            )
            .unwrap();
            let mut s = k.alloc_snapshot();
            k.capture(&mut s).unwrap();
            krisix::wire_codec::encode_core_checkpoint_owned(&s).unwrap()
        });
        let report = diff_checkpoints(
            &a,
            &b,
            &WireLimits::default(),
            Some(&built.symbols),
            DiffOptions::new(),
        )
        .unwrap();
        assert!(
            report.sections[0]
                .diffs
                .iter()
                .any(|d| d.path.contains("88")
                    && d.path.ends_with("group_slot[0]")
                    && d.right.contains("alarm")),
            "{report:?}"
        );
    }
    #[test]
    fn positioned_checkpoints_and_delta_report_a_vantage_only_change() {
        use krisix::wire_codec::{
            apply_core_delta_envelope_into, decode_core_checkpoint_into,
            encode_core_checkpoint_owned, encode_core_delta_envelope_owned,
        };
        let _fp = DeterministicFpGuard::enter();
        let mut builder = BrainBuilder::new(1, 1);
        let scope = builder.add_scope("root", None, UnhandledCompletionPolicy::Stay);
        let pool = builder.add_quota_pool("enemy", 1, QuotaKeying::ByTarget);
        let cell = builder.add_quota_pool("cell", 1, QuotaKeying::ByVantageCell);
        let action = builder.add_action(
            "aim",
            ActionDraft::new(ChannelId(0))
                .targeted(true)
                .quota_pools(pool, cell, TickDelta(5)),
        );
        builder.scope_action(scope, action);
        let built = builder.build().unwrap();
        let [left, right] = [7, 8].map(|local_x| {
            let mut kernel =
                Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 1, 2))
                    .unwrap();
            let agent = AgentId(1);
            kernel.spawn_agent(agent, PhaseSlot(0)).unwrap();
            let target = TargetKey::positioned(
                CellKey {
                    chunk_x: -3,
                    chunk_y: 2,
                    floor: 1,
                    local_x,
                    local_y: 9,
                },
                42,
            );
            kernel
                .push_external_proposal(ActionProposal {
                    agent,
                    action: action.0,
                    target,
                    utility: UtilityValue::ONE,
                    quota_bindings: krisix::quota::QuotaBindings::from_pair(pool.0, cell.0)
                        .unwrap(),
                    quota_lease_ticks: TickDelta(5),
                    ..Default::default()
                })
                .unwrap();
            let plan = kernel.plan_tick(&World, Tick(1), 0, false).unwrap();
            let prepared = kernel.prepare_commit(&plan, &[]).unwrap();
            kernel.publish_commit(prepared, &mut NoopTrace, None);
            assert_eq!(kernel.committed_slots()[0].target, target);
            let mut snap = kernel.alloc_snapshot();
            kernel.capture_with_digest(&mut snap).unwrap();
            let cp = encode_core_checkpoint_owned(&snap).unwrap();
            decode_core_checkpoint_into(&cp, &WireLimits::DEFAULT, &mut snap).unwrap();
            kernel.validate_snapshot(&snap).unwrap();
            (snap, cp)
        });
        assert_ne!(left.0.intent_digest(), right.0.intent_digest());
        let report = diff(&left.1, &right.1);
        let changes = &report.sections[0].diffs;
        assert!(changes.iter().any(|d| d.path.ends_with(".target")
            && d.left.contains("local_x: 7")
            && d.right.contains("local_x: 8")
            && d.right.contains("entity: 42")));
        assert!(
            changes
                .iter()
                .all(|d| d.path.ends_with(".target") || d.path == "canonical_digest")
        );
        let delta = encode_core_delta_envelope_owned(&left.0, &right.0).unwrap();
        let mut restored = right.0;
        restored.mark_recycled();
        apply_core_delta_envelope_into(&left.0, &delta, &WireLimits::DEFAULT, &mut restored)
            .unwrap();
        assert_eq!(encode_core_checkpoint_owned(&restored).unwrap(), right.1);
    }

    // Drive real ticks to exercise the runtime writer, including all seven arrays.
    fn core_payload(combat: bool, extra: Option<u64>) -> (Vec<u8>, DebugSymbolTable) {
        let (bytes, built) = snapshot(combat, extra, 1);
        (bytes, built.symbols)
    }

    fn snapshot(
        combat: bool,
        extra: Option<u64>,
        cadence: u32,
    ) -> (Vec<u8>, crate::builder::BuiltBrain) {
        let _fp = DeterministicFpGuard::enter();
        let mut b = BrainBuilder::new(1, cadence);
        b.name_channel(ChannelId(0), "movement");
        b.name_resource_bit(3, "legs");
        b.name_event(11, "reinforce");
        let pool = b.add_quota_pool("positions", 3, krisix::brain::QuotaKeying::ByGroup);
        b.add_transient_slot("alert", SlotValue::Bool(false));
        b.add_persistent_slot("visits", SlotValue::Int(7));
        let idle = b.add_scope("idle", None, UnhandledCompletionPolicy::Stay);
        let fight = b.add_scope("combat", Some(idle), UnhandledCompletionPolicy::Stay);
        for (name, scope, ticks) in [("patrol", idle, 4), ("take_cover", fight, 9)] {
            let action = b.add_action(
                name,
                ActionDraft::new(ChannelId(0))
                    .resources(krisix::intent::ResourceMask(if ticks == 9 { 8 } else { 0 }))
                    .quota(pool, TickDelta(ticks))
                    .max_duration(TickDelta(12))
                    .delivery(ActionDeliveryPolicy::DeduplicatedEdge)
                    .consideration(InputSource::Agent(InputKey(0)), ResponseCurve::identity()),
            );
            b.scope_action(scope, action);
        }
        b.add_transition(
            idle,
            fight,
            0,
            1,
            TransitionTrigger::OnEvent(42),
            &[
                SlotWrite {
                    key: krisix::brain::SlotKey::Persistent(0),
                    op: SlotWriteOp::AddInt(2),
                },
                SlotWrite {
                    key: krisix::brain::SlotKey::Transient(0),
                    op: SlotWriteOp::Set(SlotValue::Bool(true)),
                },
            ],
        );
        let built = b.build().unwrap();
        let mut k =
            Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 4, 4)).unwrap();
        let agent = AgentId(73);
        k.spawn_agent_with_options(
            agent,
            krisix::pipeline::SpawnOptions {
                group: krisix::identity::GroupId(u32::from(combat)),
                phase_slot: PhaseSlot(0),
                cadence_period: None,
                initial_scope: None,
            },
        )
        .unwrap();
        if combat {
            k.push_event(AgentEvent {
                agent,
                event_code: 42,
            })
            .unwrap();
        }
        let mut batch = k.alloc_batch_output(false);
        k.tick_all(
            &World,
            Tick(1),
            4,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
        if let Some(id) = extra {
            k.spawn_agent(AgentId(id), PhaseSlot(1)).unwrap();
        }
        if combat {
            k.push_feedback(ActionFeedback {
                key: k.committed_slots()[0].key,
                status: TaskStatus::Running,
            })
            .unwrap();
            k.push_event(AgentEvent {
                agent,
                event_code: 11,
            })
            .unwrap();
            k.push_invalidation(AgentInvalidation {
                agent,
                channel: Some(ChannelId(0)),
            })
            .unwrap();
            k.push_extension_mandatory(ExtensionMandatoryItem { agent, tag: 5 })
                .unwrap();
            k.push_external_proposal(ActionProposal {
                agent,
                utility: UtilityValue::ONE,
                quota_bindings: krisix::quota::QuotaBindings::from_single(Some(pool.0)),
                quota_lease_ticks: TickDelta(4),
                ..Default::default()
            })
            .unwrap();
        }
        let mut snap = k.alloc_snapshot();
        k.capture(&mut snap).unwrap();
        let mut bytes = vec![0; snapshot_payload_len(&snap).unwrap()];
        encode_snapshot_payload(&snap, &mut bytes).unwrap();
        (bytes, built)
    }

    #[test]
    fn rejects_noncanonical_core_pairs_even_when_identical() {
        let (payload, _) = core_payload(true, None);
        let good = envelope(&[(Kind::CORE, 1, &payload)]);
        let corrupt = |pattern: &[u8], offset: usize, replacement: &[u8]| {
            let mut matches = payload
                .windows(pattern.len())
                .enumerate()
                .filter(|(_, v)| *v == pattern);
            let start = matches.next().unwrap().0 + offset;
            assert!(matches.next().is_none());
            let mut bytes = payload.clone();
            bytes[start..start + replacement.len()].copy_from_slice(replacement);
            let bad = envelope(&[(Kind::CORE, 1, &bytes)]);
            for peer in [&good, &bad] {
                assert_eq!(
                    diff_checkpoints(peer, &bad, &WireLimits::default(), None, DiffOptions::new()),
                    Err(CookError::Wire(WireError::InvalidFlags))
                );
            }
        };
        // Optional deadline (tick 1 + duration 12), followed by the lease pair.
        let execution = [
            &[1u8][..],
            &13u64.to_le_bytes(),
            &1u64.to_le_bytes(),
            &0u64.to_le_bytes(),
        ]
        .concat();
        for pair in [[0u64, 1], [1, 1], [2, 1]] {
            corrupt(&execution, 9, &pair.map(u64::to_le_bytes).concat());
        }
        // Pending proposal with pool 0 and a four-tick lease.
        for pair in [[u16::MAX, 0], [0, 0], [1, 0]] {
            corrupt(
                &[0, 0, 255, 255, 4, 0, 0, 0],
                0,
                &pair.map(u16::to_le_bytes).concat(),
            );
        }
    }

    #[test]
    fn identical_sections_and_id_merge() {
        let (core, _) = core_payload(true, Some(12));
        let a = envelope(&[(Kind::CORE, 1, &core), (Kind::DEBUG_SYMBOLS, 1, b"meta")]);
        let same = diff(&a, &a);
        assert!(same.is_identical());
        assert_eq!(same.sections.len(), 2);
        assert_eq!(same.total_diffs(), 0);
        let (other, _) = core_payload(true, Some(99));
        let b = envelope(&[(Kind::CORE, 1, &other)]);
        let d = diff(&a, &b);
        let report = d.format_report();
        assert!(
            report.contains("agent[12]: AgentId(12) -> <missing>"),
            "{report}"
        );
        assert!(report.contains("agent[99]: <missing> -> AgentId(99)"));
        assert!(!report.contains("agent[73]."));
        assert_eq!(
            d.sections[1].comparison,
            SectionComparison::PresenceMismatch
        );
        assert_eq!(d.sections[1].diffs[0].path, "presence");
    }

    #[test]
    fn core_hydration_and_budget() {
        let (idle, symbols) = core_payload(false, None);
        let (combat, _) = core_payload(true, None);
        let a = envelope(&[(Kind::CORE, 1, &idle)]);
        let b = envelope(&[(Kind::CORE, 1, &combat)]);
        let compare = |max| {
            let mut opts = DiffOptions::new();
            opts.max_entries_per_section = max;
            diff_checkpoints(&a, &b, &WireLimits::default(), Some(&symbols), opts).unwrap()
        };
        let all = compare(64);
        let report = all.format_report();
        for expected in [
            r#"agent[73].scope: ScopeId(0) ("idle") -> ScopeId(1) ("combat")"#,
            r#"agent[73].channel[0].action: ActionId(0) ("patrol") on "movement" -> ActionId(1) ("take_cover") on "movement""#,
            r#"agent[73].persistent[0]: Int(7) ("visits") -> Int(9) ("visits")"#,
            "leases[1].expires_at: 5 -> 10",
            "agent[73].group: 0 -> 1",
            "leases[1].group: Some(0) -> Some(1)",
            "movement",
            "legs",
            "reinforce",
            "pending_feedback[0].status",
            "pending_events[0].event_code",
            "pending_invalidations[0].channel",
            "pending_ext_mandatory[0].tag",
            "pending_external_proposals[0].utility",
            "committed_events[0].action",
        ] {
            assert!(report.contains(expected), "missing {expected} in {report}");
        }
        for max in [0, 1, 4] {
            let d = compare(max);
            assert!(!d.is_identical());
            assert_eq!(d.sections[0].diffs.len(), max);
            assert_eq!(d.sections[0].truncated_count, all.total_diffs() - max);
            assert!(d.format_report().contains("truncated"));
        }
    }

    #[test]
    fn unknown_optional_payloads_report_raw_comparison() {
        let (core, _) = core_payload(false, None);
        let left = envelope(&[(Kind::CORE, 1, &core), (Kind(101), 1, b"old")]);
        let right = envelope(&[(Kind::CORE, 1, &core), (Kind(101), 1, b"new")]);
        let report = diff(&left, &right);
        assert_eq!(report.sections[1].comparison, SectionComparison::RawBytes);
        assert_eq!(report.sections[1].diffs[0].path, "kind[101].blake3");
        assert_eq!(report.total_diffs(), 1);
    }

    #[test]
    fn full_checkpoints_require_core_on_both_sides() {
        let (core, _) = core_payload(false, None);
        let valid = envelope(&[(Kind::CORE, 1, &core)]);
        for missing in [
            envelope(&[]),
            envelope(&[(Kind::DEBUG_SYMBOLS, 1, b"extra")]),
        ] {
            for (a, b) in [(&missing, &valid), (&valid, &missing), (&missing, &missing)] {
                assert_eq!(
                    diff_checkpoints(a, b, &WireLimits::default(), None, DiffOptions::new()),
                    Err(CookError::Wire(WireError::MissingSection(Kind::CORE)))
                );
            }
        }
    }

    #[cfg(any(feature = "htn", feature = "spatial"))]
    #[test]
    fn corrupt_v1_extensions_fail_even_without_a_matching_peer() {
        let (core, _) = core_payload(false, None);
        let base = envelope(&[(Kind::CORE, 1, &core)]);
        for kind in [
            #[cfg(feature = "spatial")]
            Kind::SPATIAL_GRID,
            #[cfg(feature = "spatial")]
            Kind::SPATIAL_GRAPH,
            #[cfg(feature = "spatial")]
            Kind::SPATIAL_EQS,
            #[cfg(feature = "htn")]
            Kind::HTN_PLANNER,
            #[cfg(feature = "htn")]
            Kind::HTN_PLANNER_SET,
        ] {
            let bad = envelope(&[(Kind::CORE, 1, &core), (kind, 1, &[0; 3])]);
            let future = envelope(&[(Kind::CORE, 1, &core), (kind, 2, b"future")]);
            for peer in [&base, &future] {
                for (a, b) in [(&bad, peer), (peer, &bad)] {
                    assert_eq!(
                        diff_checkpoints(a, b, &WireLimits::default(), None, DiffOptions::new()),
                        Err(CookError::Wire(WireError::OutOfBounds)),
                        "{kind:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn cross_brain_symbols_require_a_matching_hash_on_each_side() {
        let (idle, a) = snapshot(false, None, 1);
        let (combat, b) = snapshot(true, None, 2);
        assert_ne!(a.brain.hash(), b.brain.hash());
        let left = envelope(&[(Kind::CORE, 1, &idle)]);
        let right = envelope(&[(Kind::CORE, 1, &combat)]);
        let compare = |l: &[u8], r: &[u8], opts| {
            diff_checkpoints(l, r, &WireLimits::default(), Some(&a.symbols), opts).unwrap()
        };
        let opts = DiffOptions::new().with_symbols_brain_hash(a.brain.hash());
        let report = compare(&left, &right, opts).format_report();
        for expected in [
            r#"scope: ScopeId(0) ("idle") -> ScopeId(1)"#,
            r#"action: ActionId(0) ("patrol") -> ActionId(1)"#,
            r#"persistent[0]: Int(7) ("visits") -> Int(9)"#,
        ] {
            assert!(
                report.lines().any(|line| line.ends_with(expected)),
                "{report}"
            );
        }
        assert!(!report.contains("take_cover"));
        assert!(
            compare(&right, &left, opts)
                .format_report()
                .contains(r#"action: ActionId(1) -> ActionId(0) ("patrol")"#)
        );
        assert_eq!(
            compare(&left, &right, DiffOptions::new()),
            diff(&left, &right)
        );
    }

    #[test]
    fn global_limits_keep_exact_counts_across_sections() {
        let (idle, _) = core_payload(false, None);
        let (combat, _) = core_payload(true, None);
        let left = envelope(&[(Kind::CORE, 1, &idle), (Kind::DEBUG_SYMBOLS, 1, b"a")]);
        let right = envelope(&[(Kind::CORE, 1, &combat), (Kind::DEBUG_SYMBOLS, 1, b"bc")]);
        let all = diff(&left, &right);
        assert_eq!(all.sections[0].comparison, SectionComparison::Structural);
        assert_eq!(all.sections[1].comparison, SectionComparison::RawBytes);
        let entries = all.total_diffs() - 1;
        let bytes = all
            .sections
            .iter()
            .flat_map(|s| &s.diffs)
            .take(entries)
            .map(|d| d.path.len() + d.left.len() + d.right.len())
            .sum::<usize>();
        for (count, size, kept) in [
            (entries, usize::MAX, entries),
            (usize::MAX, bytes, entries),
            (usize::MAX, bytes - 1, entries - 1),
            (0, bytes, 0),
            (entries, 0, 0),
        ] {
            let mut options = DiffOptions::new();
            options.max_total_entries = count;
            options.max_total_bytes = size;
            let report =
                diff_checkpoints(&left, &right, &WireLimits::default(), None, options).unwrap();
            assert!(!report.is_identical());
            assert_eq!(report.total_diffs(), all.total_diffs());
            assert_eq!(
                report.sections.iter().map(|s| s.diffs.len()).sum::<usize>(),
                kept
            );
            for (section, original) in report.sections.iter().zip(&all.sections) {
                assert_eq!(section.diffs, original.diffs[..section.diffs.len()]);
                assert_eq!(
                    section.truncated_count,
                    original.diffs.len() - section.diffs.len()
                );
            }
            assert!(
                diff_checkpoints(&left, &left, &WireLimits::default(), None, options)
                    .unwrap()
                    .is_identical()
            );
        }
    }

    #[test]
    fn values_truncate_at_utf8_boundaries_including_the_marker() {
        let (idle, mut symbols) = core_payload(false, None);
        let (combat, _) = core_payload(true, None);
        symbols.actions.insert(ActionId(0), "巡逻".repeat(1000));
        let a = envelope(&[(Kind::CORE, 1, &idle)]);
        let b = envelope(&[(Kind::CORE, 1, &combat)]);
        for (limit, expected) in [
            (0, ""),
            (1, "."),
            (2, ".."),
            (3, "..."),
            (22, r#"ActionId(0) ("巡..."#),
        ] {
            let mut options = DiffOptions::new();
            options.max_value_bytes = limit;
            let d =
                diff_checkpoints(&a, &b, &WireLimits::default(), Some(&symbols), options).unwrap();
            assert!(!d.is_identical());
            assert_eq!(d.total_diffs(), diff(&a, &b).total_diffs());
            let changes = &d.sections[0].diffs;
            assert!(
                changes
                    .iter()
                    .all(|v| v.left.len() <= limit && v.right.len() <= limit)
            );
            assert_eq!(
                changes
                    .iter()
                    .find(|v| v.path.ends_with("channel[0].action"))
                    .unwrap()
                    .left,
                expected
            );
        }
    }

    #[test]
    fn schema_limits_wrong_magic_and_truncated_payloads() {
        let (core, _) = core_payload(true, None);
        let a = envelope(&[(Kind::CORE, 1, &core)]);
        let b = envelope(&[(Kind::CORE, 2, b"future")]);
        let mismatch = diff(&a, &b);
        assert_eq!(
            mismatch.sections[0].comparison,
            SectionComparison::VersionMismatch
        );
        assert_eq!(mismatch.sections[0].diffs[0].path, "schema_version");
        assert_eq!(mismatch.total_diffs(), 1);
        assert_eq!(
            diff(&b, &b).sections[0].comparison,
            SectionComparison::RawBytes
        );
        let bad = envelope(&[(Kind::CORE, 1, &core[..core.len() - 1])]);
        for (left, right) in [(&bad, &b), (&b, &bad)] {
            assert_eq!(
                diff_checkpoints(
                    left,
                    right,
                    &WireLimits::default(),
                    None,
                    DiffOptions::new()
                ),
                Err(CookError::Wire(WireError::OutOfBounds))
            );
        }
        let mut wrong = a.clone();
        wrong[..8].copy_from_slice(&KRISIXBN_MAGIC);
        let compare = |b: &[u8], limits: &WireLimits| {
            diff_checkpoints(&a, b, limits, None, DiffOptions::default())
        };
        assert_eq!(
            compare(&wrong, &WireLimits::default()),
            Err(CookError::Wire(WireError::InvalidMagic))
        );
        let limits = WireLimits {
            max_sections: 0,
            ..Default::default()
        };
        assert_eq!(
            compare(&a, &limits),
            Err(CookError::Wire(WireError::LimitExceeded))
        );
        for n in 0..core.len() {
            let bad = envelope(&[(Kind::CORE, 1, &core[..n])]);
            assert!(
                compare(&bad, &WireLimits::default()).is_err(),
                "accepted prefix {n}"
            );
        }
    }

    #[cfg(not(all(feature = "spatial", feature = "htn", feature = "crowd")))]
    #[test]
    fn disabled_extensions_compare_raw_bytes() {
        let (core, _) = core_payload(false, None);
        let check = |kind| {
            let a = envelope(&[(Kind::CORE, 1, &core), (kind, 1, b"abc")]);
            let b = envelope(&[(Kind::CORE, 1, &core), (kind, 1, b"abd")]);
            let d = diff(&a, &b);
            assert_eq!(d.total_diffs(), 1);
            assert_eq!(d.sections[1].comparison, SectionComparison::RawBytes);
            assert_eq!(d.sections[1].diffs[0].path, "blake3");
            assert_eq!(d.sections[1].diffs[0].left.len(), 64);
        };
        #[cfg(not(feature = "spatial"))]
        {
            check(Kind::SPATIAL_GRID);
            check(Kind::SPATIAL_FLOW_FIELD);
        }
        #[cfg(not(feature = "crowd"))]
        check(Kind::CROWD_STATE);
        #[cfg(not(feature = "htn"))]
        check(Kind::HTN_PLANNER);
    }
    #[cfg(feature = "spatial")]
    #[test]
    fn grid_coordinates_interleaving_and_one_ulp() {
        use krisix_spatial::{prelude::*, wire_section::*};
        let _fp = DeterministicFpGuard::enter();
        let cfg = grid_config();
        let (core, _) = core_payload(false, None);
        let make = |changed: bool| {
            let mut grid = ChunkedGridField::new_owned(cfg).unwrap();
            let from = grid.local_to_cell(0, 0, 0).unwrap();
            let to = grid.local_to_cell(1, 1, 3).unwrap();
            grid.set_wall(grid.local_to_cell(1, 0, 2).unwrap(), changed)
                .unwrap();
            grid.add_portal(FloorPortal {
                from,
                to,
                weight: NormalizedScore::try_new(if changed { 0.75 } else { 0.5 }).unwrap(),
            })
            .unwrap();
            let bits = 0x3f800000 + u32::from(changed);
            grid.set_cell(1, to, UtilityValue::try_new(f32::from_bits(bits)).unwrap())
                .unwrap();
            grid.step_slice(Tick(1), 64, SimdMode::Auto).unwrap();
            let mut payload = vec![0; grid_checkpoint_len(&grid).unwrap()];
            encode_grid_checkpoint(&grid, &mut payload).unwrap();
            envelope(&[(Kind::CORE, 1, &core), (Kind::SPATIAL_GRID, 1, &payload)])
        };
        let a = make(false);
        let b = make(true);
        assert!(
            diff(&a, &b)
                .format_report()
                .contains("front[layer=1,linear=15]")
        );
        let mut bundle = vec![
            0;
            SectionWriter::envelope_len(1, grid_config_payload_len(&cfg).unwrap())
                .unwrap()
        ];
        let mut writer = SectionWriter::new(&mut bundle, KRISIXBN_MAGIC, 1).unwrap();
        let mut payload = vec![0; grid_config_payload_len(&cfg).unwrap()];
        encode_grid_config(&cfg, &mut payload).unwrap();
        writer
            .push(Kind::SPATIAL_GRID, 1, SectionFlags::REQUIRED, &payload)
            .unwrap();
        let limits = WireLimits::default();
        let options = DiffOptions::new()
            .with_grid_bundle(writer.finish().unwrap(), &limits)
            .unwrap();
        let d = diff_checkpoints(&a, &b, &limits, None, options).unwrap();
        let report = d.format_report();
        for expected in [
            "wall[floor=1,y=0,x=2]: false -> true",
            "front[layer=1,floor=1,y=1,x=3]: 0x3f800000 (1) -> 0x3f800001 (1.0000001)",
            "back[layer=1,floor=1,y=1,x=3]",
            "portal[0].weight: 0x3f000000 (0.5) -> 0x3f400000 (0.75)",
        ] {
            assert!(report.contains(expected), "missing {expected} in {report}");
        }
        let wrong = GridConfig {
            chunks_x: 1,
            chunks_y: 2,
            ..cfg
        };
        let options = DiffOptions::new().with_grid_config(&wrong).unwrap();
        assert_eq!(
            diff_checkpoints(&a, &b, &limits, None, options).unwrap(),
            diff(&a, &b)
        );
    }

    #[cfg(feature = "spatial")]
    fn grid_config() -> krisix_spatial::grid::GridConfig {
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
    fn periodic_and_dirty_grid_hashes_control_coordinate_labels() {
        use crate::{BundleExtras, cook_bundle};
        use krisix_spatial::{prelude::*, wire_section::*};
        let _fp = DeterministicFpGuard::enter();
        let (core, built) = snapshot(false, None, 1);
        let limits = WireLimits::default();
        let make = |cfg, wall| {
            let mut grid = ChunkedGridField::new_owned(cfg).unwrap();
            grid.set_wall(grid.local_to_cell(1, 0, 2).unwrap(), wall)
                .unwrap();
            let mut payload = vec![0; grid_checkpoint_len(&grid).unwrap()];
            encode_grid_checkpoint(&grid, &mut payload).unwrap();
            envelope(&[(Kind::CORE, 1, &core), (Kind::SPATIAL_GRID, 1, &payload)])
        };
        let periodic = GridConfig {
            update_policy: UpdatePolicy::Periodic { period: 3 },
            ..grid_config()
        };
        let dirty = GridConfig {
            update_policy: UpdatePolicy::DirtyEvent,
            ..grid_config()
        };
        for (cfg, other) in [(periodic, dirty), (dirty, periodic)] {
            let bundle = cook_bundle(&built, BundleExtras::new().with_spatial_grid(&cfg)).unwrap();
            let opts = DiffOptions::new()
                .with_grid_bundle(&bundle.0, &limits)
                .unwrap();
            let compare = |right| {
                diff_checkpoints(&make(cfg, false), &make(right, true), &limits, None, opts)
                    .unwrap()
                    .format_report()
            };
            assert!(compare(cfg).contains("wall[floor=1,y=0,x=2]"));
            let mixed = compare(other);
            assert!(mixed.contains("config_hash:"));
            assert!(mixed.contains("wall[linear=10]"));
        }
    }

    #[cfg(feature = "spatial")]
    #[test]
    fn graph_and_eqs_values() {
        use krisix_spatial::{prelude::*, wire_section::*};
        let _fp = DeterministicFpGuard::enter();
        let (core, _) = core_payload(false, None);
        let make = |changed: bool| {
            let cfg = GraphConfig {
                layers: 1,
                update_policy: UpdatePolicy::EveryTick,
                layer_params: {
                    let mut rates = [None; krisix_spatial::MAX_LAYERS];
                    if changed {
                        rates[0] = Some(krisix_spatial::LayerDiffusion {
                            diffusion: 0.0,
                            decay: 0.0,
                        });
                    }
                    rates
                },
                diffusion: 0.0,
                decay: 0.0,
            };
            let mut graph = TacticalGraphField::new_owned(
                cfg,
                &[TargetKey::Entity(1), TargetKey::Entity(2)],
                &[0, 1, 2],
                &[1, 0],
                &[NormalizedScore::ONE; 2],
            )
            .unwrap();
            let value = UtilityValue::try_new(if changed { 2.0 } else { 1.0 }).unwrap();
            if changed {
                graph.set_edge_weight(0, 0, NormalizedScore::ZERO).unwrap();
            }
            graph.set_node_value(0, 0, value).unwrap();
            graph.set_node_blocked(1, changed).unwrap();
            graph.step_slice(Tick(0), 10).unwrap();
            let mut pool = EqsPool::new_owned(2, 2).unwrap();
            let restart_policy = if changed {
                EqsRestartPolicy::FailOnChange
            } else {
                EqsRestartPolicy::RestartOnChange { max_restarts: 2 }
            };
            pool.submit(
                EqsRequest {
                    generator: if changed {
                        krisix_spatial::eqs::EqsGenerator::GraphHops {
                            root_node: 0,
                            max_hops: 1,
                        }
                    } else {
                        krisix_spatial::eqs::EqsGenerator::FullSource
                    },
                    query_tag: u32::from(changed),
                    agent: AgentId(7),
                    top_k: 1,
                    restart_policy,
                    timeout: TickDelta(5),
                },
                graph.source_stamp(),
                Tick(0),
            )
            .unwrap();
            pool.step_queries(
                Tick(1),
                2,
                &graph,
                |_, _| Some(value),
                &mut [ExtensionMandatoryItem::default(); 2],
            )
            .unwrap();
            let mut g = graph.alloc_snapshot();
            graph.capture(&mut g).unwrap();
            let mut e = pool.alloc_snapshot();
            pool.capture(&mut e).unwrap();
            let mut graph_bytes = vec![0; graph_checkpoint_len(&g).unwrap()];
            let mut eqs_bytes = vec![0; eqs_checkpoint_len(&e).unwrap()];
            encode_graph_checkpoint(&g, &mut graph_bytes).unwrap();
            encode_eqs_checkpoint(&e, &mut eqs_bytes).unwrap();
            envelope(&[
                (Kind::CORE, 1, &core),
                (Kind::SPATIAL_GRAPH, 1, &graph_bytes),
                (Kind::SPATIAL_EQS, 1, &eqs_bytes),
            ])
        };
        let a = make(false);
        assert!(diff(&a, &a).is_identical());
        let b = make(true);
        let full = diff(&a, &b);
        let mut options = DiffOptions::new();
        options.max_entries_per_section = 1;
        let limited = diff_checkpoints(&a, &b, &WireLimits::default(), None, options).unwrap();
        assert_eq!(limited.total_diffs(), full.total_diffs());
        for (section, original) in limited.sections.iter().zip(&full.sections).skip(1) {
            assert_eq!(section.diffs, original.diffs[..1]);
            assert_eq!(section.truncated_count, original.diffs.len() - 1);
            assert!(section.truncated_count > 0);
        }
        let report = full.format_report();
        for expected in [
            "open_nodes[1]: true -> false",
            "edge_weights[0]",
            "query[1].query_tag",
            "query[1].generator.root_node",
            "layer_params[0].diffusion",
            "front[0]: 0x3f800000 (1) -> 0x40000000 (2)",
            "back[0]",
            "query[1].restart_policy",
            "query[1].top_k[0].score: 0x3f800000 (1) -> 0x40000000 (2)",
        ] {
            assert!(report.contains(expected), "missing {expected} in {report}");
        }
    }

    #[cfg(feature = "htn")]
    #[test]
    fn planner_continuation_and_set_membership() {
        use crate::htn_builder::{HtnDomainBuilder, PrimitiveDraft};
        use krisix_htn::{prelude::*, wire_section::*};
        let _fp = DeterministicFpGuard::enter();
        let mut b = HtnDomainBuilder::new();
        let flag = b.add_bool_fact("ready", false);
        let root = b.add_compound("move");
        let step = b.add_primitive("walk", PrimitiveDraft::new(ActionId(9)));
        b.add_method_draft(
            root,
            crate::htn_builder::MethodDraft::new()
                .exec_condition(flag.equals(FactValue::Bool(true)))
                .subtask(step)
                .subtask(step),
        )
        .unwrap();
        let built = b.build().unwrap();
        let domain = built.domain();
        let limits = PlannerLimits {
            max_depth: 4,
            max_frames: 8,
            max_facts: 4,
            max_expansions: 16,
            max_plan_steps: 4,
            max_undo_entries: 8,
        };
        let make = |id, phase| {
            let mut p = HtnPlanner::new_owned(domain, limits, AgentId(id)).unwrap();
            p.set_fact(flag.0, FactValue::Bool(phase != 0)).unwrap();
            p.begin_plan(
                root.0,
                Tick(1),
                TickDelta(9),
                krisix_htn::planner::ReplanMode::Replace,
            )
            .unwrap();
            p.step_plan(Tick(1), if phase == 0 { 1 } else { 12 });
            if phase == 2 {
                p.commit(Tick(2), StepCommitOutcome::None).unwrap();
            }
            let mut s = p.alloc_snapshot();
            p.capture(&mut s).unwrap();
            s
        };
        let (core, _) = core_payload(false, None);
        let single = |s: &HtnSnapshot<'_>| {
            let mut raw = vec![0; htn_checkpoint_len(s).unwrap()];
            encode_htn_checkpoint(s, &mut raw).unwrap();
            envelope(&[(Kind::CORE, 1, &core), (Kind::HTN_PLANNER, 1, &raw)])
        };
        let set = |ss: &[&HtnSnapshot<'_>]| {
            let mut raw = vec![0; htn_planner_set_len(ss).unwrap()];
            encode_htn_planner_set(ss, &mut raw).unwrap();
            envelope(&[(Kind::CORE, 1, &core), (Kind::HTN_PLANNER_SET, 1, &raw)])
        };
        let (search, staged, active) = (make(8, 0), make(8, 1), make(8, 2));
        let report = diff(&single(&search), &single(&staged)).format_report();
        for expected in [
            "committed_facts[0]: Bool(false) -> Bool(true)",
            "search_active: true -> false",
            "staged_plan[0].action",
            "frame_len",
            "undo_len",
            "last_outcome",
        ] {
            assert!(report.contains(expected), "missing {expected} in {report}");
        }
        let mut symbols = DebugSymbolTable::default();
        symbols.htn_tasks.insert(step.0.0, "walk".into());
        symbols.htn_facts.insert(flag.0.0, "ready".into());
        let hydrated = diff_checkpoints(
            &single(&search),
            &single(&staged),
            &WireLimits::default(),
            Some(&symbols),
            DiffOptions::new(),
        )
        .unwrap()
        .format_report();
        for name in ["walk", "ready", "staged_monitors[0].method[0]"] {
            assert!(hydrated.contains(name), "{hydrated}");
        }
        let a = set(&[&make(3, 0), &staged]);
        let b = set(&[&active, &make(10, 2)]);
        let report = diff(&a, &b).format_report();
        for expected in [
            "planner[3]: AgentId(3) -> <missing>",
            "planner[8].active_plan[0].action",
            "planner[8].active_mtr[0]",
            "planner[10]: <missing> -> AgentId(10)",
        ] {
            assert!(report.contains(expected), "missing {expected} in {report}");
        }
        let base = envelope(&[(Kind::CORE, 1, &core)]);
        let only_set = diff(&base, &a);
        assert_eq!(only_set.total_diffs(), 1);
        assert_eq!(
            only_set.sections[1].comparison,
            SectionComparison::PresenceMismatch
        );
        let mut bad = a.clone();
        let offset = SectionWriter::HEADER_BYTES + 2 * SectionWriter::ENTRY_BYTES + core.len() + 36;
        bad[offset..offset + 4].copy_from_slice(&71u32.to_le_bytes());
        for peer in [&a, &base] {
            assert!(
                diff_checkpoints(peer, &bad, &WireLimits::default(), None, DiffOptions::new())
                    .is_err()
            );
        }
    }
}

#[cfg(all(test, feature = "serde"))]
mod serialization_tests;
