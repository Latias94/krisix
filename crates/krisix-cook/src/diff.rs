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
    identity::{ActionId, CellKey, PoolId, ScopeId, SlotId, TargetKey},
    snapshot::CanonicalHasher,
    wire::{
        EnvelopeView, KRISIXCP_MAGIC, SectionEntry, SectionKind as Kind, SectionWriter, WireError,
        WireLimits,
    },
};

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
    #[cfg(feature = "spatial")]
    grid: Option<spatial::Geometry>,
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
            #[cfg(feature = "spatial")]
            grid: None,
        }
    }

    /// Associate the supplied debug symbols with their originating brain.
    pub const fn with_symbols_brain_hash(mut self, brain_hash: [u8; 32]) -> Self {
        self.symbols_brain_hash = Some(brain_hash);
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
        Kind::HTN_PLANNER => "HTN_PLANNER",
        Kind::HTN_PLANNER_SET => "HTN_PLANNER_SET",
        _ => return None,
    })
}

fn directory(bytes: &[u8], limits: &WireLimits) -> ResultWire<Vec<SectionEntry>> {
    if !bytes.starts_with(&KRISIXCP_MAGIC) {
        return Err(WireError::InvalidMagic);
    }
    let support = |kind, _| section_name(kind).is_some();
    let entries: Vec<_> = match EnvelopeView::parse_with_support(bytes, limits, support) {
        Ok(view) => view.entries().collect(),
        Err(WireError::UnknownRequired(Kind::CORE)) => {
            // EnvelopeView hard-codes CORE v1 before consulting the callback.
            // Revalidate framing with just that version normalized, then restore
            // the real version for reporting. The input is never modified.
            let mut copy = bytes.to_vec();
            let index = bytes[SectionWriter::HEADER_BYTES..]
                .as_chunks::<{ SectionWriter::ENTRY_BYTES }>()
                .0
                .iter()
                .position(|e| e[..4] == Kind::CORE.0.to_le_bytes())
                .ok_or(WireError::OutOfBounds)?;
            let offset = SectionWriter::HEADER_BYTES + index * SectionWriter::ENTRY_BYTES + 4;
            let version = u16::from_le_bytes([copy[offset], copy[offset + 1]]);
            copy[offset..offset + 2].copy_from_slice(&1u16.to_le_bytes());
            let view = EnvelopeView::parse_with_support(&copy, limits, support)?;
            view.entries()
                .map(|mut e| {
                    if e.kind == Kind::CORE {
                        e.schema_version = version;
                    }
                    e
                })
                .collect()
        }
        Err(e) => return Err(e),
    };
    if !entries.iter().any(|e| e.kind == Kind::CORE) {
        // Match the core decoder's error for an absent required section.
        return Err(WireError::UnknownRequired(Kind::CORE));
    }
    Ok(entries)
}

/// Compare full checkpoints. Each requires CORE. Unknown required kinds fail parsing.
/// Validate supported v1 payloads even when presence or version differs.
/// Grid v1 stores only a configuration hash. Supply a matching grid configuration
/// for floor, row and column labels, otherwise paths use linear indices per layer.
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
    let mut bound_symbols = [None; 2];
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
            readers: payloads.map(Reader),
            enabled: [true; 2],
            report: &mut section,
            prefix: String::new(),
            symbols: bound_symbols,
            budget: &mut budget,
            options,
            silent: false,
        };
        if w.report.section == "OPTIONAL" {
            write!(w.prefix, "kind[{}].", kind.0).unwrap();
        }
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
            w.enabled = versions.map(|v| v == Some(1));
            for (reader, enabled) in w.readers.iter_mut().zip(w.enabled) {
                if !enabled {
                    *reader = Reader(&[]);
                }
            }
        }
        match (kind, versions.contains(&Some(1))) {
            (Kind::CORE, true) => {
                w.core(symbols)?;
                bound_symbols = w.symbols;
            }
            #[cfg(feature = "spatial")]
            (Kind::SPATIAL_GRID, true) => w.grid()?,
            #[cfg(feature = "spatial")]
            (Kind::SPATIAL_GRAPH, true) => w.graph()?,
            #[cfg(feature = "spatial")]
            (Kind::SPATIAL_EQS, true) => w.eqs()?,
            #[cfg(feature = "htn")]
            (Kind::HTN_PLANNER, true) => w.planner()?,
            #[cfg(feature = "htn")]
            (Kind::HTN_PLANNER_SET, true) => w.planner_set()?,
            _ if w.silent => w.readers = [Reader(&[]); 2],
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

#[derive(Clone, Copy)]
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> ResultWire<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(n).ok_or(WireError::OutOfBounds)?;
        self.0 = rest;
        Ok(bytes)
    }
    fn bytes<const N: usize>(&mut self) -> ResultWire<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| WireError::OutOfBounds)
    }
    fn u8(&mut self) -> ResultWire<u8> {
        Ok(self.bytes::<1>()?[0])
    }
    fn u16(&mut self) -> ResultWire<u16> {
        Ok(u16::from_le_bytes(self.bytes()?))
    }
    fn u32(&mut self) -> ResultWire<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn i32(&mut self) -> ResultWire<i32> {
        Ok(i32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> ResultWire<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn digest(&mut self) -> ResultWire<Digest> {
        Ok(Digest(self.bytes()?))
    }
    fn float(&mut self) -> ResultWire<Float> {
        Ok(Float(self.u32()?))
    }
    #[cfg(feature = "spatial")]
    fn float64(&mut self) -> ResultWire<Float64> {
        Ok(Float64(self.u64()?))
    }
    fn flag(&mut self) -> ResultWire<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(WireError::InvalidFlags),
        }
    }
    fn optional<T>(&mut self, read: fn(&mut Self) -> ResultWire<T>) -> ResultWire<Option<T>> {
        self.flag()?.then(|| read(self)).transpose()
    }
    fn cell(&mut self) -> ResultWire<CellKey> {
        Ok(CellKey {
            chunk_x: self.i32()?,
            chunk_y: self.i32()?,
            floor: self.u16()?,
            local_x: self.u16()?,
            local_y: self.u16()?,
        })
    }
    fn target(&mut self) -> ResultWire<TargetKey> {
        Ok(match self.u8()? {
            0 => TargetKey::None,
            1 => TargetKey::Entity(self.u64()?),
            2 => TargetKey::Cell(self.cell()?),
            3 => TargetKey::Slot(SlotId(self.u32()?)),
            _ => return Err(WireError::InvalidFlags),
        })
    }
    fn value(&mut self) -> ResultWire<Value> {
        Ok(match self.u8()? {
            0 => Value::Bool(self.flag()?),
            1 => Value::Int(self.i32()?),
            2 => Value::Score(self.float()?),
            3 => Value::Target(self.target()?),
            _ => return Err(WireError::InvalidFlags),
        })
    }
    fn label(&mut self, labels: &[&'static str]) -> ResultWire<&'static str> {
        labels
            .get(self.u8()? as usize)
            .copied()
            .ok_or(WireError::InvalidFlags)
    }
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
    readers: [Reader<'a>; 2],
    enabled: [bool; 2],
    report: &'b mut SectionDiff,
    prefix: String,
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
        if self.readers.iter().any(|r| !r.0.is_empty()) {
            return Err(WireError::OutOfBounds);
        }
        Ok(())
    }
    fn raw(&mut self) {
        let payloads = self.readers.map(|r| Some(r.0));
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
        self.readers = [Reader(&[]); 2];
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
        let [l, r] = &mut self.readers;
        Ok([
            self.enabled[0].then(|| decode(l)).transpose()?,
            self.enabled[1].then(|| decode(r)).transpose()?,
        ])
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
            .field(path, Reader::u32)?
            .map(|v| v.unwrap_or_default() as usize))
    }
    fn action(&mut self) -> ResultWire {
        let symbols = self.symbols;
        let pair = self.read(|r| Ok(ActionId(r.u16()?)))?;
        self.compare("action", pair, |out, side, v| {
            named(out, v, symbols[side].and_then(|s| s.action_name(v)))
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
            write!(self.prefix, "{name}[{i}].").unwrap();
            self.branch(counts.map(|n| i < n), &mut body)?;
            self.prefix.truncate(len);
        }
        Ok(())
    }
    // Merge sorted ID streams. A one-sided record is still parsed in full,
    // but its presence accounts for a single change instead of one per field.
    fn keyed(
        &mut self,
        name: &str,
        id_type: &str,
        mut remaining: Counts,
        peek: impl Fn(&mut Reader<'a>) -> ResultWire<u64>,
        mut body: impl FnMut(&mut Self) -> ResultWire,
    ) -> ResultWire {
        let mut previous = None;
        while remaining != [0; 2] {
            let mut ids = [None; 2];
            for i in 0..2 {
                if remaining[i] > 0 {
                    let mut reader = self.readers[i];
                    ids[i] = Some(peek(&mut reader)?);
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
                format_args!("{name}[{id}]"),
                take.map(|yes| yes.then_some(id)),
                |out, _, v| write!(out, "{id_type}({v})"),
            );
            let len = self.prefix.len();
            write!(self.prefix, "{name}[{id}].").unwrap();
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
        let pool = b.add_quota_pool("positions", 3, false);
        b.add_transient_slot("alert", SlotValue::Bool(false));
        b.add_persistent_slot("visits", SlotValue::Int(7));
        let idle = b.add_scope("idle", None, UnhandledCompletionPolicy::Stay);
        let fight = b.add_scope("combat", Some(idle), UnhandledCompletionPolicy::Stay);
        for (name, scope, ticks) in [("patrol", idle, 4), ("take_cover", fight, 9)] {
            let action = b.add_action(
                name,
                ActionDraft::new(ChannelId(0))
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
                    persistent: true,
                    slot_index: 0,
                    op: SlotWriteOp::AddInt(2),
                },
                SlotWrite {
                    persistent: false,
                    slot_index: 0,
                    op: SlotWriteOp::Set(SlotValue::Bool(true)),
                },
            ],
        );
        let built = b.build().unwrap();
        let mut k =
            Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 4, 4)).unwrap();
        let agent = AgentId(73);
        k.spawn_agent(agent, PhaseSlot(0)).unwrap();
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
                quota_pool: Some(pool.0),
                quota_lease_ticks: TickDelta(4),
                ..Default::default()
            })
            .unwrap();
        }
        let mut snap = k.alloc_snapshot().unwrap();
        k.capture_snapshot(&mut snap).unwrap();
        let mut bytes = vec![0; snapshot_payload_len(&snap).unwrap()];
        encode_snapshot_payload(&snap, &mut bytes).unwrap();
        (bytes, built)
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
            r#"agent[73].channel[0].action: ActionId(0) ("patrol") -> ActionId(1) ("take_cover")"#,
            r#"agent[73].persistent[0]: Int(7) ("visits") -> Int(9) ("visits")"#,
            "leases[1].expires_at: 5 -> 10",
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
                    Err(CookError::Wire(WireError::UnknownRequired(Kind::CORE)))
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

    #[cfg(not(all(feature = "spatial", feature = "htn")))]
    #[test]
    fn disabled_extensions_compare_raw_bytes() {
        let (core, _) = core_payload(false, None);
        for kind in [
            #[cfg(not(feature = "spatial"))]
            Kind::SPATIAL_GRID,
            #[cfg(not(feature = "htn"))]
            Kind::HTN_PLANNER,
        ] {
            let a = envelope(&[(Kind::CORE, 1, &core), (kind, 1, b"abc")]);
            let b = envelope(&[(Kind::CORE, 1, &core), (kind, 1, b"abd")]);
            let d = diff(&a, &b);
            assert_eq!(d.total_diffs(), 1);
            assert_eq!(d.sections[1].comparison, SectionComparison::RawBytes);
            assert_eq!(d.sections[1].diffs[0].path, "blake3");
            assert_eq!(d.sections[1].diffs[0].left.len(), 64);
        }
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
        b.add_method(root, vec![], [step, step]).unwrap();
        let built = b.build().unwrap();
        let domain = built.bind().unwrap();
        let limits = PlannerLimits {
            max_depth: 4,
            max_frames: 8,
            max_facts: 4,
            max_expansions: 16,
            max_plan_steps: 4,
            max_undo_entries: 8,
        };
        let make = |id, phase| {
            let mut p = HtnPlanner::new_owned(&domain, limits, AgentId(id)).unwrap();
            p.set_fact(flag.0, FactValue::Bool(phase != 0)).unwrap();
            p.begin_plan(root.0, Tick(1), TickDelta(9), false).unwrap();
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
mod serialization_tests {
    use super::*;
    use crate::CookedBrain;
    use serde::{
        Serialize, Serializer,
        de::value::Error,
        ser::{Impossible, SerializeStruct},
    };

    // Check the public data model without a format-specific dependency.
    #[derive(Debug, PartialEq)]
    enum Shape {
        Struct(&'static str, Vec<&'static str>),
        Variant(&'static str),
        Bytes(Vec<u8>),
    }

    struct Probe;
    struct Fields(&'static str, usize, Vec<&'static str>);
    impl SerializeStruct for Fields {
        type Ok = Shape;
        type Error = Error;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            _: &T,
        ) -> Result<(), Error> {
            self.2.push(key);
            Ok(())
        }
        fn end(self) -> Result<Shape, Error> {
            assert_eq!(self.1, self.2.len());
            Ok(Shape::Struct(self.0, self.2))
        }
    }

    macro_rules! unsupported {
        ($($name:ident ($($arg:ty),*) -> $result:ty; )*) => {$(
            fn $name(self, $(_: $arg),*) -> Result<$result, Error> { panic!(stringify!($name)) }
        )*};
    }
    type Unsupported = Impossible<Shape, Error>;
    impl Serializer for Probe {
        type Ok = Shape;
        type Error = Error;
        type SerializeStruct = Fields;
        type SerializeSeq = Unsupported;
        type SerializeTuple = Unsupported;
        type SerializeTupleStruct = Unsupported;
        type SerializeTupleVariant = Unsupported;
        type SerializeMap = Unsupported;
        type SerializeStructVariant = Unsupported;
        fn serialize_struct(self, name: &'static str, n: usize) -> Result<Fields, Error> {
            Ok(Fields(name, n, Vec::new()))
        }
        fn serialize_bytes(self, bytes: &[u8]) -> Result<Shape, Error> {
            Ok(Shape::Bytes(bytes.to_vec()))
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            name: &'static str,
        ) -> Result<Shape, Error> {
            Ok(Shape::Variant(name))
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<Shape, Error> {
            panic!()
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: &T,
        ) -> Result<Shape, Error> {
            panic!()
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<Shape, Error> {
            panic!()
        }
        unsupported! {
            serialize_bool(bool) -> Shape; serialize_char(char) -> Shape; serialize_str(&str) -> Shape;
            serialize_i8(i8) -> Shape; serialize_i16(i16) -> Shape; serialize_i32(i32) -> Shape; serialize_i64(i64) -> Shape;
            serialize_u8(u8) -> Shape; serialize_u16(u16) -> Shape; serialize_u32(u32) -> Shape; serialize_u64(u64) -> Shape;
            serialize_f32(f32) -> Shape; serialize_f64(f64) -> Shape;
            serialize_unit() -> Shape; serialize_unit_struct(&'static str) -> Shape; serialize_none() -> Shape;
            serialize_seq(Option<usize>) -> Unsupported; serialize_tuple(usize) -> Unsupported;
            serialize_map(Option<usize>) -> Unsupported; serialize_tuple_struct(&'static str, usize) -> Unsupported;
            serialize_tuple_variant(&'static str, u32, &'static str, usize) -> Unsupported;
            serialize_struct_variant(&'static str, u32, &'static str, usize) -> Unsupported;
        }
    }

    #[test]
    fn reports_and_assets_serialize_with_stable_field_names() {
        use alloc::vec;
        let field = FieldDiff {
            path: "scope".into(),
            left: "0".into(),
            right: "1".into(),
        };
        assert_eq!(
            field.serialize(Probe).unwrap(),
            Shape::Struct("FieldDiff", vec!["path", "left", "right"])
        );
        let section = SectionDiff {
            section: "CORE",
            comparison: SectionComparison::Structural,
            identical: false,
            left_len: 1,
            right_len: 1,
            diffs: vec![field],
            truncated_count: 0,
        };
        assert_eq!(
            section.comparison.serialize(Probe).unwrap(),
            Shape::Variant("Structural")
        );
        assert_eq!(
            section.serialize(Probe).unwrap(),
            Shape::Struct(
                "SectionDiff",
                vec![
                    "section",
                    "comparison",
                    "identical",
                    "left_len",
                    "right_len",
                    "diffs",
                    "truncated_count"
                ]
            )
        );
        let report = CheckpointDiff {
            identical: false,
            sections: vec![section],
        };
        assert_eq!(
            report.serialize(Probe).unwrap(),
            Shape::Struct("CheckpointDiff", vec!["identical", "sections"])
        );
        assert_eq!(
            CookedBrain(vec![1, 2]).serialize(Probe).unwrap(),
            Shape::Bytes(vec![1, 2])
        );
        assert_eq!(
            DebugSymbolTable::default().serialize(Probe).unwrap(),
            Shape::Struct(
                "DebugSymbolTable",
                vec![
                    "scopes",
                    "actions",
                    "quota_pools",
                    "transient_slots",
                    "persistent_slots",
                    "inputs"
                ]
            )
        );
    }
}
