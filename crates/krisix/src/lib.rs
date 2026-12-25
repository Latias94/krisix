//! Deterministic game AI decision kernel and wire contracts.
#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;

mod buf;

pub mod brain;
pub mod error;
pub mod iaus;
pub mod identity;
pub mod intent;
pub mod pipeline;
pub mod quota;
pub mod scheduler;
pub mod score;
pub mod snapshot;
pub mod state;
pub mod tick;
pub mod wire;
pub mod wire_codec;
pub mod world;
