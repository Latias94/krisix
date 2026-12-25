//! Torture suite.
#![forbid(unsafe_code)]

mod five_subsystem_fuzz;
#[path = "../support/integrated_world.rs"]
mod integrated_world;
mod orthogonal_torture;
mod torture;
#[path = "../support/wire.rs"]
mod wire_fixture;
