use super::WireError;
use crate::identity::{CellKey, SlotId, TargetKey};

// Reject noncanonical representations instead of silently changing their bits.
fn canonical(value: f32, signed: bool) -> Result<f32, WireError> {
    if value.to_bits() == 0 || (value.is_normal() && (signed || value.is_sign_positive())) {
        Ok(value)
    } else {
        Err(WireError::InvalidFlags)
    }
}

/// Dual-mode little-endian writer: computes exact byte length when `dst` is `None`, or writes bytes.
#[derive(Debug)]
pub struct WireWriter<'a> {
    dst: Option<&'a mut [u8]>,
    pos: usize,
}

impl<'a> WireWriter<'a> {
    /// Measure encoded length without writing.
    pub fn sizing() -> Self {
        Self { dst: None, pos: 0 }
    }

    pub(crate) fn is_sizing(&self) -> bool {
        self.dst.is_none()
    }

    /// Encode directly into a borrowed slice.
    pub fn writing(dst: &'a mut [u8]) -> Self {
        Self {
            dst: Some(dst),
            pos: 0,
        }
    }

    /// Append unframed bytes.
    #[inline]
    pub fn bytes(&mut self, src: &[u8]) -> Result<(), WireError> {
        let end = self.pos.checked_add(src.len()).ok_or(WireError::Overflow)?;
        if let Some(dst) = self.dst.as_deref_mut() {
            let slice = dst.get_mut(self.pos..end).ok_or(WireError::OutOfBounds)?;
            slice.copy_from_slice(src);
        }
        self.pos = end;
        Ok(())
    }

    /// Little-endian u8 value.
    #[inline]
    pub fn u8(&mut self, v: u8) -> Result<(), WireError> {
        self.bytes(&[v])
    }

    /// Boolean encoded as zero or one.
    #[inline]
    pub fn bool(&mut self, v: bool) -> Result<(), WireError> {
        self.u8(u8::from(v))
    }

    /// Little-endian u16 value.
    #[inline]
    pub fn u16(&mut self, v: u16) -> Result<(), WireError> {
        self.bytes(&v.to_le_bytes())
    }

    /// Little-endian u32 value.
    #[inline]
    pub fn u32(&mut self, v: u32) -> Result<(), WireError> {
        self.bytes(&v.to_le_bytes())
    }

    /// Little-endian i32 value.
    #[inline]
    pub fn i32(&mut self, v: i32) -> Result<(), WireError> {
        self.bytes(&v.to_le_bytes())
    }

    /// Little-endian u64 value.
    #[inline]
    pub fn u64(&mut self, v: u64) -> Result<(), WireError> {
        self.bytes(&v.to_le_bytes())
    }

    /// Checked 32-bit length.
    pub fn count(&mut self, n: usize) -> Result<(), WireError> {
        self.u32(u32::try_from(n).map_err(|_| WireError::Overflow)?)
    }

    /// Tagged target in the frozen Core format.
    pub fn target(&mut self, tk: TargetKey) -> Result<(), WireError> {
        match tk {
            TargetKey::None => self.u8(0),
            TargetKey::Entity(id) => {
                self.u8(1)?;
                self.u64(id)
            }
            TargetKey::Cell(c) => {
                self.u8(2)?;
                self.cell(c)
            }
            TargetKey::Slot(s) => {
                self.u8(3)?;
                self.u32(s.0)
            }
            TargetKey::Positioned {
                chunk_x,
                chunk_y,
                floor,
                local_x,
                local_y,
                entity,
            } => {
                self.u8(4)?;
                self.cell(CellKey {
                    chunk_x,
                    chunk_y,
                    floor,
                    local_x,
                    local_y,
                })?;
                self.u64(entity)
            }
        }
    }

    fn cell(&mut self, c: CellKey) -> Result<(), WireError> {
        self.i32(c.chunk_x)?;
        self.i32(c.chunk_y)?;
        self.u16(c.floor)?;
        self.u16(c.local_x)?;
        self.u16(c.local_y)
    }

    /// Create a writer over caller storage.
    pub fn new(dst: &'a mut [u8]) -> Self {
        Self::writing(dst)
    }

    /// Number of bytes written or measured.
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Remaining capacity, using usize::MAX as the sizing limit.
    pub fn remaining(&self) -> usize {
        self.dst.as_ref().map_or(usize::MAX, |s| s.len()) - self.pos
    }

    /// Consume the writer and return the encoded length in either mode.
    pub fn finish(self) -> usize {
        self.pos
    }

    /// Write the unmodified IEEE 754 binary32 representation.
    pub fn f32_bits(&mut self, v: f32) -> Result<(), WireError> {
        self.u32(v.to_bits())
    }

    /// Write the unmodified IEEE 754 binary64 representation.
    pub fn f64_bits(&mut self, v: f64) -> Result<(), WireError> {
        self.u64(v.to_bits())
    }

    /// Write positive zero or a positive normal value.
    pub fn canon_nonneg_f32(&mut self, v: f32) -> Result<(), WireError> {
        self.f32_bits(canonical(v, false)?)
    }

    /// Write positive zero or a signed normal value.
    pub fn canon_signed_f32(&mut self, v: f32) -> Result<(), WireError> {
        self.f32_bits(canonical(v, true)?)
    }

    /// Write a fixed 32-byte digest.
    pub fn hash32(&mut self, hash: &[u8; 32]) -> Result<(), WireError> {
        self.bytes(hash)
    }

    pub(crate) fn backfill_u32(&mut self, start: usize, value: u32) {
        if let Some(dst) = self.dst.as_deref_mut() {
            dst[start..start + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
}

/// Bounds-checked, unaligned-safe little-endian reader.
#[derive(Debug)]
pub struct WireReader<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    /// Read from a borrowed slice.
    pub fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    /// Borrow the next n bytes.
    #[inline]
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8], WireError> {
        let end = self.pos.checked_add(n).ok_or(WireError::Overflow)?;
        let slice = self.src.get(self.pos..end).ok_or(WireError::OutOfBounds)?;
        self.pos = end;
        Ok(slice)
    }

    /// Copy a fixed-size byte array.
    #[inline]
    pub fn take<const N: usize>(&mut self) -> Result<[u8; N], WireError> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.bytes(N)?);
        Ok(out)
    }

    /// Checked 32-bit length.
    pub fn count(&mut self) -> Result<usize, WireError> {
        usize::try_from(self.u32()?).map_err(|_| WireError::Overflow)
    }

    /// Reject trailing bytes.
    #[inline]
    pub fn finish(&self) -> Result<(), WireError> {
        if self.pos == self.src.len() {
            Ok(())
        } else {
            Err(WireError::OutOfBounds)
        }
    }

    /// Little-endian u8 value.
    #[inline]
    pub fn u8(&mut self) -> Result<u8, WireError> {
        Ok(self.take::<1>()?[0])
    }

    /// Boolean encoded as zero or one.
    #[inline]
    pub fn bool(&mut self) -> Result<bool, WireError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(WireError::InvalidFlags),
        }
    }

    /// Little-endian u16 value.
    #[inline]
    pub fn u16(&mut self) -> Result<u16, WireError> {
        Ok(u16::from_le_bytes(self.take::<2>()?))
    }

    /// Little-endian u32 value.
    #[inline]
    pub fn u32(&mut self) -> Result<u32, WireError> {
        Ok(u32::from_le_bytes(self.take::<4>()?))
    }

    /// Little-endian i32 value.
    #[inline]
    pub fn i32(&mut self) -> Result<i32, WireError> {
        Ok(i32::from_le_bytes(self.take::<4>()?))
    }

    /// Little-endian u64 value.
    #[inline]
    pub fn u64(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.take::<8>()?))
    }

    /// Tagged target in the frozen Core format.
    pub fn target(&mut self) -> Result<TargetKey, WireError> {
        match self.u8()? {
            0 => Ok(TargetKey::None),
            1 => Ok(TargetKey::Entity(self.u64()?)),
            2 => Ok(TargetKey::Cell(self.cell()?)),
            3 => Ok(TargetKey::Slot(SlotId(self.u32()?))),
            4 => Ok(TargetKey::positioned(self.cell()?, self.u64()?)),
            _ => Err(WireError::InvalidFlags),
        }
    }

    fn cell(&mut self) -> Result<CellKey, WireError> {
        Ok(CellKey {
            chunk_x: self.i32()?,
            chunk_y: self.i32()?,
            floor: self.u16()?,
            local_x: self.u16()?,
            local_y: self.u16()?,
        })
    }

    /// Borrow the next len bytes and advance the cursor.
    pub fn take_slice(&mut self, len: usize) -> Result<&'a [u8], WireError> {
        self.bytes(len)
    }

    /// Number of consumed bytes.
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Number of unread bytes.
    pub const fn remaining(&self) -> usize {
        self.src.len() - self.pos
    }

    /// Read a binary32 value without canonicalization.
    pub fn f32_bits(&mut self) -> Result<f32, WireError> {
        Ok(f32::from_bits(self.u32()?))
    }

    /// Read a binary64 value without canonicalization.
    pub fn f64_bits(&mut self) -> Result<f64, WireError> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// Require positive zero or a positive normal value.
    pub fn canon_nonneg_f32(&mut self) -> Result<f32, WireError> {
        canonical(self.f32_bits()?, false)
    }

    /// Require positive zero or a signed normal value.
    pub fn canon_signed_f32(&mut self) -> Result<f32, WireError> {
        canonical(self.f32_bits()?, true)
    }

    /// Read a fixed 32-byte digest.
    pub fn hash32(&mut self) -> Result<[u8; 32], WireError> {
        self.take()
    }
}
