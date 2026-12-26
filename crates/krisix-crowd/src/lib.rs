#![doc = include_str!("../README.md")]
#![no_std]
#![forbid(unsafe_code)]
#[cfg(feature = "alloc")]
extern crate alloc;
mod buf;
pub mod config;
pub mod world;
pub use config::*;
pub use snapshot::*;
pub use wire_section::*;
pub use world::*;
#[cfg(test)]
mod no_std_tests;
