//! Fixed-capacity borrowed or one-time `alloc` storage for `#![no_std]` spatial runtimes.

use core::ops::{Deref, DerefMut};

/// Mutable fixed-capacity slice backed by caller memory or a one-time `alloc` box.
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
            Self::Borrowed(s) => s,
            #[cfg(feature = "alloc")]
            Self::Owned(b) => b,
        }
    }
}

impl<T> DerefMut for MutBuf<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Self::Borrowed(s) => s,
            #[cfg(feature = "alloc")]
            Self::Owned(b) => b,
        }
    }
}

/// Reject byte lengths that exceed the target's addressable allocation size.
pub(crate) fn check_layout<T>(len: usize) -> Result<(), crate::SpatialError> {
    core::alloc::Layout::array::<T>(len)
        .map(|_| ())
        .map_err(|_| crate::SpatialError::CapacityExceeded)
}
