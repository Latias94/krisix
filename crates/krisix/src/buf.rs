//! Fixed-capacity borrowed or preallocated slice storage for `#![no_std]` and `alloc`.

use core::ops::{Deref, DerefMut};

/// Read-only fixed slice backed by borrowed memory or a shared immutable `Arc<[T]>`.
#[derive(Debug)]
pub(crate) enum RoBuf<'a, T> {
    Borrowed(&'a [T]),
    #[cfg(feature = "alloc")]
    Owned(alloc::sync::Arc<[T]>),
}

impl<'a, T> RoBuf<'a, T> {
    #[inline]
    pub(crate) const fn borrowed(slice: &'a [T]) -> Self {
        Self::Borrowed(slice)
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn owned(boxed: alloc::boxed::Box<[T]>) -> Self {
        Self::Owned(alloc::sync::Arc::from(boxed))
    }
}

impl<T> Deref for RoBuf<'_, T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        match self {
            Self::Borrowed(slice) => slice,
            #[cfg(feature = "alloc")]
            Self::Owned(shared) => shared,
        }
    }
}

impl<T> Clone for RoBuf<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Borrowed(slice) => Self::Borrowed(slice),
            #[cfg(feature = "alloc")]
            Self::Owned(shared) => Self::Owned(alloc::sync::Arc::clone(shared)),
        }
    }
}

/// Mutable fixed-capacity slice backed by caller storage or a one-time `alloc` box.
///
/// Capacity never grows during ticking, enforcing zero hot-path allocation.
#[derive(Debug)]
pub(crate) enum MutBuf<'a, T> {
    Borrowed(&'a mut [T]),
    #[cfg(feature = "alloc")]
    Owned(alloc::boxed::Box<[T]>),
}

impl<'a, T> MutBuf<'a, T> {
    #[inline]
    pub(crate) fn borrowed(slice: &'a mut [T]) -> Self {
        Self::Borrowed(slice)
    }

    /// Prepare replacement owned scratch during setup, retaining all initialized entries.
    #[cfg(feature = "alloc")]
    pub(crate) fn grown_to(&self, len: usize) -> Result<Option<Self>, crate::error::KrisixError>
    where
        T: Copy,
    {
        if self.len() >= len {
            return Ok(None);
        }
        let Self::Owned(rows) = self else {
            return Err(crate::error::KrisixError::CapacityExceeded);
        };
        let fill = *rows
            .first()
            .ok_or(crate::error::KrisixError::CapacityExceeded)?;
        let mut grown = alloc::vec::Vec::new();
        grown
            .try_reserve_exact(len)
            .map_err(|_| crate::error::KrisixError::CapacityExceeded)?;
        grown.extend_from_slice(rows);
        grown.resize(len, fill);
        Ok(Some(Self::Owned(grown.into_boxed_slice())))
    }

    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn owned_filled(len: usize, value: T) -> Self
    where
        T: Clone,
    {
        Self::Owned(alloc::vec![value; len].into_boxed_slice())
    }
}

impl<T> Deref for MutBuf<'_, T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        match self {
            Self::Borrowed(slice) => slice,
            #[cfg(feature = "alloc")]
            Self::Owned(boxed) => boxed,
        }
    }
}

impl<T> DerefMut for MutBuf<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Self::Borrowed(slice) => slice,
            #[cfg(feature = "alloc")]
            Self::Owned(boxed) => boxed,
        }
    }
}
