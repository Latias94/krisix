//! Scalar specifications. This module uses only the standard library.

/// Independent target representation matching declaration tie-break order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RefTarget {
    /// Untargeted.
    None,
    /// World entity ID.
    Entity(u64),
    /// Logical grid cell `(chunk_x, chunk_y, floor, local_x, local_y)`.
    Cell(i32, i32, u16, u16, u16),
    /// Reservable slot ID.
    Slot(u32),
    /// Vantage coordinates followed by the entity ID.
    Positioned(i32, i32, u16, u16, u16, u64),
}

impl RefTarget {
    /// Wire v1 fields in order. Concatenate for wire or length-prefix each for hashing.
    pub fn fields(self) -> Vec<Vec<u8>> {
        match self {
            Self::None => vec![vec![0]],
            Self::Entity(id) => vec![vec![1], id.to_le_bytes().to_vec()],
            Self::Slot(id) => vec![vec![3], id.to_le_bytes().to_vec()],
            Self::Cell(x, y, z, i, j) | Self::Positioned(x, y, z, i, j, _) => {
                let mut fields = vec![
                    vec![2],
                    x.to_le_bytes().to_vec(),
                    y.to_le_bytes().to_vec(),
                    z.to_le_bytes().to_vec(),
                    i.to_le_bytes().to_vec(),
                    j.to_le_bytes().to_vec(),
                ];
                if let Self::Positioned(.., id) = self {
                    fields[0][0] = 4;
                    fields.push(id.to_le_bytes().to_vec());
                }
                fields
            }
        }
    }
}

/// Classify a nonnegative binary32 input by bits, including negative zero.
pub fn utility(value: f32) -> Option<f32> {
    match value.to_bits() {
        0..=0x007f_ffff | 0x8000_0000 => Some(0.0),
        0x0080_0000..=0x7f7f_ffff => Some(value),
        _ => None,
    }
}

/// Reference unit-interval score.
pub fn score(value: f32) -> Option<f32> {
    utility(value).filter(|v| *v <= 1.0)
}

/// Reference linear response between two unit endpoints.
pub fn linear_curve(x: f32, low: f32, high: f32) -> Option<f32> {
    let (t, a, b) = (score(x)?, score(low)?, score(high)?);
    if t == 0.0 {
        Some(a)
    } else if t == 1.0 {
        Some(b)
    } else {
        score(a + (b - a) * t)
    }
}

/// Move an absolute tick by a signed offset using a wider accumulator.
pub fn tick(start: u64, delta: i64) -> Option<u64> {
    u64::try_from(i128::from(start) + i128::from(delta)).ok()
}

/// Independently decoded envelope header.
#[derive(Debug, PartialEq, Eq)]
pub struct RefHeader {
    /// Envelope family.
    pub magic: [u8; 8],
    /// Framing version.
    pub version: u16,
    /// Declared entry count.
    pub section_count: u32,
}

/// Raw directory fields with their referenced bytes.
#[derive(Debug, PartialEq, Eq)]
pub struct RefEntry<'a> {
    /// Numeric section identifier.
    pub kind: u32,
    /// Payload schema.
    pub schema_version: u16,
    /// Compatibility flags.
    pub flags: u16,
    /// Absolute byte position.
    pub offset: u64,
    /// Declared byte count.
    pub length: u64,
    /// Borrowed contents.
    pub payload: &'a [u8],
}

/// Structural failures under the default limits.
#[derive(Debug, PartialEq, Eq)]
pub enum RefWireError {
    /// Unexpected family.
    InvalidMagic,
    /// Unsupported framing version.
    UnsupportedVersion,
    /// Reserved bits or optional core.
    InvalidFlags,
    /// Size or count above policy.
    LimitExceeded,
    /// End position outside the wire integer range.
    Overflow,
    /// Missing bytes.
    OutOfBounds,
    /// Duplicate identifier.
    DuplicateKind,
    /// Descending identifiers.
    Unsorted,
    /// Payload intersects earlier data.
    Overlap,
    /// Unsupported required schema for this kind.
    UnknownRequired(u32),
}

/// Decode a Wire v1 asset using a sequential reader and wide arithmetic (Core-only support).
pub fn wire(bytes: &[u8]) -> Result<(RefHeader, Vec<RefEntry<'_>>), RefWireError> {
    wire_with_support(bytes, |_, _| false)
}

/// Decode a Wire v1 asset with an explicit required-section support predicate.
pub fn wire_with_support(
    bytes: &[u8],
    supports: impl Fn(u32, u16) -> bool,
) -> Result<(RefHeader, Vec<RefEntry<'_>>), RefWireError> {
    use RefWireError::*;
    use std::io::Read;
    fn take<const N: usize>(input: &mut &[u8]) -> Result<[u8; N], RefWireError> {
        let mut out = [0; N];
        input.read_exact(&mut out).map_err(|_| OutOfBounds)?;
        Ok(out)
    }

    if bytes.len() > 67_108_864 {
        return Err(LimitExceeded);
    }
    let (mut input, directory) = bytes.split_at_checked(16).ok_or(OutOfBounds)?;
    let magic = take::<8>(&mut input)?;
    if magic != *b"KRISIXCP" && magic != *b"KRISIXBN" && magic != *b"KRISIXDL" {
        return Err(InvalidMagic);
    }
    let version = u16::from_le_bytes(take(&mut input)?);
    if version != 1 {
        return Err(UnsupportedVersion);
    }
    if take::<2>(&mut input)? != [0; 2] {
        return Err(InvalidFlags);
    }
    let section_count = u32::from_le_bytes(take(&mut input)?);
    if section_count > 1024 {
        return Err(LimitExceeded);
    }
    let size = 24 * section_count as usize;
    let mut records = directory.get(..size).ok_or(OutOfBounds)?;
    let mut minimum = (16 + size) as u128;
    let mut sections: Vec<RefEntry<'_>> = Vec::new();
    while !records.is_empty() {
        let kind = u32::from_le_bytes(take(&mut records)?);
        let schema_version = u16::from_le_bytes(take(&mut records)?);
        let flags = u16::from_le_bytes(take(&mut records)?);
        let offset = u64::from_le_bytes(take(&mut records)?);
        let length = u64::from_le_bytes(take(&mut records)?);
        if let Some(last) = sections.last() {
            if kind == last.kind {
                return Err(DuplicateKind);
            }
            if kind < last.kind {
                return Err(Unsorted);
            }
        }
        if length > 33_554_432 {
            return Err(LimitExceeded);
        }
        if u128::from(offset) != minimum {
            return Err(Overlap);
        }
        let end = u128::from(offset) + u128::from(length);
        if end > u128::from(u64::MAX) {
            return Err(Overflow);
        }
        if end > bytes.len() as u128 {
            return Err(OutOfBounds);
        }
        match (kind, schema_version, flags) {
            (1..=10, _, 0) => return Err(InvalidFlags),
            (_, _, 0) | (1, 1, 1) => (),
            (1, _, 1) => return Err(UnknownRequired(kind)),
            (k, v, 1) if supports(k, v) => (),
            (_, _, 1) => return Err(UnknownRequired(kind)),
            _ => return Err(InvalidFlags),
        }
        let payload = &bytes[offset as usize..end as usize];
        sections.push(RefEntry {
            kind,
            schema_version,
            flags,
            offset,
            length,
            payload,
        });
        minimum = end;
    }
    if minimum != bytes.len() as u128 {
        return Err(OutOfBounds);
    }
    Ok((
        RefHeader {
            magic,
            version,
            section_count,
        },
        sections,
    ))
}

/// Independent error type for pure `BTreeMap`-based `KRISIXDL` reference delta application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefDeltaError {
    /// Input IDs or coordinates were not strictly ascending.
    UnsortedOrDuplicate,
    /// Attempted to remove a key absent from the base state.
    MissingKey,
    /// Upserted entry is byte-for-byte identical to the existing base entry.
    RedundantEntry,
    /// Same key appeared in both removal and upsert lists.
    ConflictingKey,
}

/// Independent `BTreeMap`-semantics reference model for Core `KRISIXDL` agent map updates.
///
/// Enforces strictly sorted unique `removed` and `upserted` IDs, rejects missing removals,
/// conflicting remove+upsert keys, and redundant no-op updates.
pub fn ref_apply_core_delta_map<V: Clone + PartialEq>(
    base: &std::collections::BTreeMap<u64, V>,
    removed: &[u64],
    upserted: &[(u64, V)],
) -> Result<std::collections::BTreeMap<u64, V>, RefDeltaError> {
    for pair in removed.windows(2) {
        if pair[0] >= pair[1] {
            return Err(RefDeltaError::UnsortedOrDuplicate);
        }
    }
    for pair in upserted.windows(2) {
        if pair[0].0 >= pair[1].0 {
            return Err(RefDeltaError::UnsortedOrDuplicate);
        }
    }
    let mut out = base.clone();
    let mut removed_set = std::collections::BTreeSet::new();
    for &id in removed {
        if out.remove(&id).is_none() {
            return Err(RefDeltaError::MissingKey);
        }
        removed_set.insert(id);
    }
    for (id, value) in upserted {
        if removed_set.contains(id) {
            return Err(RefDeltaError::ConflictingKey);
        }
        if base.get(id) == Some(value) {
            return Err(RefDeltaError::RedundantEntry);
        }
        out.insert(*id, value.clone());
    }
    Ok(out)
}

/// Logical spatial tile coordinate `(chunk_x, chunk_y, floor)`.
pub type RefTileCoord = (i32, i32, u16);

/// Independent `BTreeMap`-semantics reference model for Spatial Grid `KRISIXDL` tile deltas.
///
/// Enforces strictly sorted `(chunk_x, chunk_y, floor)` keys, rejects removing an absent tile,
/// rejects conflicting remove+upsert coords, and rejects redundant unchanged tile payloads.
pub fn ref_apply_grid_delta_tiles<V: Clone + PartialEq>(
    base: &std::collections::BTreeMap<RefTileCoord, V>,
    removed: &[RefTileCoord],
    upserted: &[(RefTileCoord, V)],
) -> Result<std::collections::BTreeMap<RefTileCoord, V>, RefDeltaError> {
    for pair in removed.windows(2) {
        if pair[0] >= pair[1] {
            return Err(RefDeltaError::UnsortedOrDuplicate);
        }
    }
    for pair in upserted.windows(2) {
        if pair[0].0 >= pair[1].0 {
            return Err(RefDeltaError::UnsortedOrDuplicate);
        }
    }
    let mut out = base.clone();
    let mut removed_set = std::collections::BTreeSet::new();
    for &coord in removed {
        if out.remove(&coord).is_none() {
            return Err(RefDeltaError::MissingKey);
        }
        removed_set.insert(coord);
    }
    for (coord, payload) in upserted {
        if removed_set.contains(coord) {
            return Err(RefDeltaError::ConflictingKey);
        }
        if base.get(coord) == Some(payload) {
            return Err(RefDeltaError::RedundantEntry);
        }
        out.insert(*coord, payload.clone());
    }
    Ok(out)
}
