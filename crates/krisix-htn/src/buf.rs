//! `#![no_std]` buffer wrappers supporting borrowed slices and fixed-capacity owned `Arc<[T]>` / `Box<[T]>`.

#[cfg(feature = "alloc")]
use alloc::{boxed::Box, sync::Arc, vec};
use core::ops::{Deref, DerefMut};

/// Fixed-capacity read-only buffer backed by either a borrowed slice or an owned `Arc<[T]>`.
#[derive(Debug, Clone)]
pub(crate) enum RoBuf<'a, T> {
    Borrowed(&'a [T]),
    #[cfg(feature = "alloc")]
    Owned(Arc<[T]>),
}

impl<'a, T> RoBuf<'a, T> {
    #[inline]
    pub(crate) fn borrowed(slice: &'a [T]) -> Self {
        Self::Borrowed(slice)
    }
}

#[cfg(feature = "alloc")]
impl<T: Clone> RoBuf<'static, T> {
    #[inline]
    pub(crate) fn owned_from_slice(slice: &[T]) -> Self {
        Self::Owned(Arc::from(slice))
    }
}

impl<T> Deref for RoBuf<'_, T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match self {
            Self::Borrowed(s) => s,
            #[cfg(feature = "alloc")]
            Self::Owned(b) => b,
        }
    }
}

/// Fixed-capacity mutable buffer backed by either a borrowed slice or an owned `Box<[T]>`.
#[derive(Debug)]
pub(crate) enum MutBuf<'a, T> {
    Borrowed(&'a mut [T]),
    #[cfg(feature = "alloc")]
    Owned(Box<[T]>),
}

impl<'a, T> MutBuf<'a, T> {
    #[inline]
    pub(crate) fn borrowed(slice: &'a mut [T]) -> Self {
        Self::Borrowed(slice)
    }
}

#[cfg(feature = "alloc")]
impl<T: Clone> MutBuf<'static, T> {
    #[inline]
    pub(crate) fn owned_filled(len: usize, value: T) -> Self {
        Self::Owned(vec![value; len].into_boxed_slice())
    }
}

impl<T> Deref for MutBuf<'_, T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match self {
            Self::Borrowed(s) => s,
            #[cfg(feature = "alloc")]
            Self::Owned(b) => b,
        }
    }
}

impl<T> DerefMut for MutBuf<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Self::Borrowed(s) => s,
            #[cfg(feature = "alloc")]
            Self::Owned(b) => b,
        }
    }
}
