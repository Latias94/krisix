//! Wire v1 uses the version 1 envelope framing with Core schema 1.
//! Payload validation belongs to each section owner.
//! All integers are little-endian and offsets start at the envelope magic.

mod bytes;
pub use bytes::{WireReader, WireWriter};

/// Cooked brain magic.
pub const KRISIXBN_MAGIC: [u8; 8] = *b"KRISIXBN";

/// Portable full checkpoint magic.
pub const KRISIXCP_MAGIC: [u8; 8] = *b"KRISIXCP";

/// Portable incremental delta checkpoint magic.
pub const KRISIXDL_MAGIC: [u8; 8] = *b"KRISIXDL";
const HEADER: usize = 16;
const ENTRY: usize = 24;

/// Stable section identifier.
///
/// Numbering reservations for forward-compatible wire evolution:
/// - `1..=99`: official Krisix authoritative sections (`SectionFlags::REQUIRED`).
/// - `100..=199`: official Krisix optional metadata sections (`SectionFlags::OPTIONAL`).
/// - `0x8000_0000..=u32::MAX`: host-defined custom extension sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SectionKind(pub u32);

impl SectionKind {
    /// Core section shared by both families (`KRISIXBN` brain / `KRISIXCP` snapshot). Always required.
    pub const CORE: Self = Self(1);
    /// Spatial 2.5D chunked grid config (`KRISIXBN`) or logical state (`KRISIXCP`). Required when present.
    pub const SPATIAL_GRID: Self = Self(2);
    /// Spatial CSR tactical graph checkpoint state (`KRISIXCP`). Required when present.
    pub const SPATIAL_GRAPH: Self = Self(3);
    /// Spatial sliced EQS pool checkpoint state (`KRISIXCP`). Required when present.
    pub const SPATIAL_EQS: Self = Self(4);
    /// Compiled HTN domain definition (`KRISIXBN`). Required when present.
    pub const HTN_DOMAIN: Self = Self(5);
    /// HTN planner checkpoint state (`KRISIXCP` / `KRISIXDL`). Required when present.
    pub const HTN_PLANNER: Self = Self(6);
    /// Multi-agent HTN planner container section (`KRISIXCP` / `KRISIXDL`, sorted by `AgentId ASC`). Required when present.
    pub const HTN_PLANNER_SET: Self = Self(7);
    /// Deterministic 2.5D sliced flow-field state (`KRISIXCP`). Required when present.
    pub const SPATIAL_FLOW_FIELD: Self = Self(8);
    /// Compiled mass-crowd archetype/behavior config (`KRISIXBN`). Required when present.
    pub const CROWD_CONFIG: Self = Self(9);
    /// Authoritative mass-crowd state (`KRISIXCP` / `KRISIXDL`, sorted by `CrowdUnitId ASC`). Required when present.
    pub const CROWD_STATE: Self = Self(10);
    /// Optional human-readable debug symbol table (`KRISIXBN`). May be skipped by runtime readers.
    pub const DEBUG_SYMBOLS: Self = Self(100);
}

/// Whether a reader must understand the section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionFlags(u16);

impl SectionFlags {
    /// Unknown readers may skip this section.
    pub const OPTIONAL: Self = Self(0);
    /// Readers must support the kind and schema.
    pub const REQUIRED: Self = Self(1);

    fn validate(self, kind: SectionKind) -> Result<(), WireError> {
        let authoritative = matches!(
            kind,
            SectionKind::CORE
                | SectionKind::SPATIAL_GRID
                | SectionKind::SPATIAL_GRAPH
                | SectionKind::SPATIAL_EQS
                | SectionKind::HTN_DOMAIN
                | SectionKind::HTN_PLANNER
                | SectionKind::HTN_PLANNER_SET
                | SectionKind::SPATIAL_FLOW_FIELD
                | SectionKind::CROWD_CONFIG
                | SectionKind::CROWD_STATE
        );
        match self {
            Self::REQUIRED => Ok(()),
            Self::OPTIONAL if !authoritative => Ok(()),
            _ => Err(WireError::InvalidFlags),
        }
    }
}

/// One entry in the strictly sorted directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionEntry {
    /// Logical type.
    pub kind: SectionKind,
    /// Payload schema local to this kind.
    pub schema_version: u16,
    /// Compatibility policy.
    pub flags: SectionFlags,
    /// Absolute byte offset.
    pub offset: u64,
    /// Byte count.
    pub length: u64,
}

/// Common header. The reserved word after the version must be zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvelopeHeader {
    /// Brain or checkpoint identifier.
    pub magic: [u8; 8],
    /// Envelope version.
    pub version: u16,
    /// Number of directory entries.
    pub section_count: u32,
}

/// Resource limits applied before traversing payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WireLimits {
    /// Maximum total bytes including framing.
    pub max_bytes: u64,
    /// Maximum directory entries.
    pub max_sections: u32,
    /// Maximum size of a single section.
    pub max_section_bytes: u64,
}

impl WireLimits {
    /// Standard envelope limits.
    pub const DEFAULT: Self = Self::new(64 << 20, 1024, 32 << 20);
    /// Configure independent envelope, directory and section bounds.
    pub const fn new(max_bytes: u64, max_sections: u32, max_section_bytes: u64) -> Self {
        Self {
            max_bytes,
            max_sections,
            max_section_bytes,
        }
    }
}
impl Default for WireLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Structural framing error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    /// Unrecognized envelope type.
    InvalidMagic,
    /// Unsupported framing version.
    UnsupportedVersion,
    /// Reserved bits are set or the core section is marked optional.
    InvalidFlags,
    /// The byte or section budget was exceeded.
    LimitExceeded,
    /// A length calculation overflowed.
    Overflow,
    /// Truncated input or insufficient destination capacity.
    OutOfBounds,
    /// Repeated directory key.
    DuplicateKind,
    /// Kind order is descending.
    Unsorted,
    /// Payload does not immediately follow the directory or previous payload.
    Overlap,
    /// A required section was absent from the directory.
    MissingSection(SectionKind),
    /// No decoder for a required kind and version.
    UnknownRequired(SectionKind),
    /// Writer section count differs from the declaration.
    SectionCount,
}

impl core::fmt::Display for WireError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("unrecognized wire envelope magic"),
            Self::UnsupportedVersion => f.write_str("unsupported wire framing version"),
            Self::InvalidFlags => f.write_str("invalid section flags"),
            Self::LimitExceeded => f.write_str("wire envelope or section limit exceeded"),
            Self::Overflow => f.write_str("wire length calculation overflowed"),
            Self::OutOfBounds => f.write_str("wire input truncated or destination too small"),
            Self::DuplicateKind => f.write_str("duplicate section kind in wire directory"),
            Self::Unsorted => f.write_str("wire section directory is not sorted ascending"),
            Self::Overlap => f.write_str("wire section payload overlaps directory or prior data"),
            Self::MissingSection(kind) => {
                write!(f, "missing required wire section kind {}", kind.0)
            }
            Self::UnknownRequired(kind) => {
                write!(f, "unknown required wire section kind {}", kind.0)
            }
            Self::SectionCount => f.write_str("wire section count mismatch"),
        }
    }
}

impl core::error::Error for WireError {}

fn check_magic(magic: [u8; 8]) -> Result<(), WireError> {
    match magic {
        KRISIXBN_MAGIC | KRISIXCP_MAGIC | KRISIXDL_MAGIC => Ok(()),
        _ => Err(WireError::InvalidMagic),
    }
}

fn directory_end(count: u32) -> Result<usize, WireError> {
    usize::try_from(count)
        .ok()
        .and_then(|n| n.checked_mul(ENTRY))
        .and_then(|n| n.checked_add(HEADER))
        .ok_or(WireError::Overflow)
}

fn check_order(previous: Option<SectionKind>, next: SectionKind) -> Result<(), WireError> {
    match previous {
        Some(k) if k == next => Err(WireError::DuplicateKind),
        Some(k) if k > next => Err(WireError::Unsorted),
        _ => Ok(()),
    }
}

// Fixed-size arrays prove every field read is in bounds without aligned loads.
fn decode(b: &[u8; ENTRY]) -> SectionEntry {
    SectionEntry {
        kind: SectionKind(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        schema_version: u16::from_le_bytes([b[4], b[5]]),
        flags: SectionFlags(u16::from_le_bytes([b[6], b[7]])),
        offset: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        length: u64::from_le_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
    }
}

/// Borrowed view of a structurally validated envelope.
#[derive(Debug, Clone, Copy)]
pub struct EnvelopeView<'a> {
    header: EnvelopeHeader,
    directory: &'a [[u8; ENTRY]],
    bytes: &'a [u8],
}

impl<'a> EnvelopeView<'a> {
    /// Parse with Core schema 1 support. Unknown optional sections remain accessible.
    pub fn parse_with_limits(bytes: &'a [u8], limits: &WireLimits) -> Result<Self, WireError> {
        Self::parse_with_support(bytes, limits, |_, _| false)
    }

    /// Admit additional required schemas supported by the host's extension decoders.
    pub fn parse_with_support(
        bytes: &'a [u8],
        limits: &WireLimits,
        supports: impl Fn(SectionKind, u16) -> bool,
    ) -> Result<Self, WireError> {
        Self::parse_directory(bytes, limits, |kind, version| {
            if kind == SectionKind::CORE {
                version == crate::wire_codec::CORE_SCHEMA_VERSION
            } else {
                supports(kind, version)
            }
        })
    }

    /// Validate framing and required kinds without interpreting payload schema versions.
    /// The callback must admit every required kind, including CORE. Inspect the version
    /// on each entry before decoding its borrowed payload.
    pub fn parse_directory_with_versions(
        bytes: &'a [u8],
        limits: &WireLimits,
        mut is_supported_kind: impl FnMut(SectionKind) -> bool,
    ) -> Result<Self, WireError> {
        Self::parse_directory(bytes, limits, |kind, _| is_supported_kind(kind))
    }

    fn parse_directory(
        bytes: &'a [u8],
        limits: &WireLimits,
        mut supports: impl FnMut(SectionKind, u16) -> bool,
    ) -> Result<Self, WireError> {
        if bytes.len() as u64 > limits.max_bytes {
            return Err(WireError::LimitExceeded);
        }
        let b = bytes
            .first_chunk::<HEADER>()
            .ok_or(WireError::OutOfBounds)?;
        let magic = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        check_magic(magic)?;
        let version = u16::from_le_bytes([b[8], b[9]]);
        if version != 1 {
            return Err(WireError::UnsupportedVersion);
        }
        if b[10] != 0 || b[11] != 0 {
            return Err(WireError::InvalidFlags);
        }
        let section_count = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        if section_count > limits.max_sections {
            return Err(WireError::LimitExceeded);
        }
        let end = directory_end(section_count)?;
        let (directory, _) = bytes
            .get(HEADER..end)
            .ok_or(WireError::OutOfBounds)?
            .as_chunks::<ENTRY>();
        let mut previous = None;
        let mut cursor = end as u64;
        for e in directory.iter().map(decode) {
            check_order(previous, e.kind)?;
            previous = Some(e.kind);
            if e.length > limits.max_section_bytes {
                return Err(WireError::LimitExceeded);
            }
            if e.offset != cursor {
                return Err(WireError::Overlap);
            }
            cursor = e.offset.checked_add(e.length).ok_or(WireError::Overflow)?;
            if cursor > bytes.len() as u64 {
                return Err(WireError::OutOfBounds);
            }
            e.flags.validate(e.kind)?;
            if e.flags == SectionFlags::REQUIRED && !supports(e.kind, e.schema_version) {
                return Err(WireError::UnknownRequired(e.kind));
            }
        }
        if cursor != bytes.len() as u64 {
            return Err(WireError::OutOfBounds);
        }
        Ok(Self {
            bytes,
            directory,
            header: EnvelopeHeader {
                magic,
                version,
                section_count,
            },
        })
    }

    /// Return the validated header.
    pub fn header(&self) -> EnvelopeHeader {
        self.header
    }

    /// Iterate without storing a decoded copy of the directory.
    pub fn entries(&self) -> impl ExactSizeIterator<Item = SectionEntry> + '_ {
        self.directory.iter().map(decode)
    }

    /// Look up payload bytes by kind. Validate the schema before binding.
    pub fn section(&self, kind: SectionKind) -> Option<&'a [u8]> {
        self.section_entry(kind).map(|(_, payload)| payload)
    }

    /// Look up schema metadata and borrowed payload in one directory search.
    pub fn section_entry(&self, kind: SectionKind) -> Option<(SectionEntry, &'a [u8])> {
        let index = self
            .directory
            .binary_search_by_key(&kind, |b| decode(b).kind)
            .ok()?;
        let e = decode(&self.directory[index]);
        // Parsing proved both endpoints fit this slice and therefore usize.
        let payload = self
            .bytes
            .get(e.offset as usize..(e.offset + e.length) as usize)?;
        Some((e, payload))
    }
}

/// Sequential writer over caller-provided storage.
#[derive(Debug)]
pub struct SectionWriter<'a> {
    bytes: &'a mut [u8],
    next: usize,
    end: usize,
    cursor: usize,
    previous: Option<SectionKind>,
}

impl<'a> SectionWriter<'a> {
    /// Fixed envelope header size in bytes (`magic` + `version` + `reserved` + `section_count`).
    pub const HEADER_BYTES: usize = HEADER;

    /// Fixed section directory entry size in bytes.
    pub const ENTRY_BYTES: usize = ENTRY;

    /// Compute the exact envelope byte length for `section_count` sections and `payload_bytes`
    /// total payload bytes.
    pub fn envelope_len(section_count: u32, payload_bytes: usize) -> Result<usize, WireError> {
        directory_end(section_count)?
            .checked_add(payload_bytes)
            .ok_or(WireError::Overflow)
    }

    /// Reserve the exact directory before writing any payloads.
    pub fn new(bytes: &'a mut [u8], magic: [u8; 8], count: u32) -> Result<Self, WireError> {
        check_magic(magic)?;
        let end = directory_end(count)?;
        if end > bytes.len() {
            return Err(WireError::OutOfBounds);
        }
        bytes[..8].copy_from_slice(&magic);
        bytes[8..12].copy_from_slice(&[1, 0, 0, 0]);
        bytes[12..HEADER].copy_from_slice(&count.to_le_bytes());
        Ok(Self {
            bytes,
            next: HEADER,
            end,
            cursor: end,
            previous: None,
        })
    }

    /// Append one section in kind order. A failed append leaves the writer unchanged.
    pub fn push(
        &mut self,
        kind: SectionKind,
        schema_version: u16,
        flags: SectionFlags,
        payload: &[u8],
    ) -> Result<(), WireError> {
        if self.next == self.end {
            return Err(WireError::SectionCount);
        }
        check_order(self.previous, kind)?;
        flags.validate(kind)?;
        let stop = self
            .cursor
            .checked_add(payload.len())
            .ok_or(WireError::Overflow)?;
        if stop > self.bytes.len() {
            return Err(WireError::OutOfBounds);
        }
        let entry = &mut self.bytes[self.next..self.end][..ENTRY];
        entry[..4].copy_from_slice(&kind.0.to_le_bytes());
        entry[4..6].copy_from_slice(&schema_version.to_le_bytes());
        entry[6..8].copy_from_slice(&flags.0.to_le_bytes());
        entry[8..16].copy_from_slice(&(self.cursor as u64).to_le_bytes());
        entry[16..].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        self.bytes[self.cursor..stop].copy_from_slice(payload);
        self.previous = Some(kind);
        self.next += ENTRY;
        self.cursor = stop;
        Ok(())
    }

    /// Append one section by encoding directly into the remaining envelope buffer without an
    /// intermediate copy.
    ///
    /// `encode` writes the section payload into the provided tail slice and returns the exact
    /// number of bytes written. A failed encode leaves the writer unchanged.
    pub fn push_with<E>(
        &mut self,
        kind: SectionKind,
        schema_version: u16,
        flags: SectionFlags,
        encode: impl FnOnce(&mut [u8]) -> Result<usize, E>,
    ) -> Result<(), E>
    where
        E: From<WireError>,
    {
        if self.next == self.end {
            return Err(WireError::SectionCount.into());
        }
        check_order(self.previous, kind)?;
        flags.validate(kind)?;
        let written = encode(&mut self.bytes[self.cursor..])?;
        let stop = self
            .cursor
            .checked_add(written)
            .ok_or(WireError::Overflow)?;
        if stop > self.bytes.len() {
            return Err(WireError::OutOfBounds.into());
        }
        let entry = &mut self.bytes[self.next..self.end][..ENTRY];
        entry[..4].copy_from_slice(&kind.0.to_le_bytes());
        entry[4..6].copy_from_slice(&schema_version.to_le_bytes());
        entry[6..8].copy_from_slice(&flags.0.to_le_bytes());
        entry[8..16].copy_from_slice(&(self.cursor as u64).to_le_bytes());
        entry[16..].copy_from_slice(&(written as u64).to_le_bytes());
        self.previous = Some(kind);
        self.next += ENTRY;
        self.cursor = stop;
        Ok(())
    }

    /// Borrow exactly the written envelope after all entries have been supplied.
    pub fn finish(self) -> Result<&'a [u8], WireError> {
        if self.next != self.end {
            return Err(WireError::SectionCount);
        }
        Ok(&self.bytes[..self.cursor])
    }
}

#[cfg(test)]
mod tests;
