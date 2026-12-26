//! The phone's own apps: kept in versions, run within limits, tested before
//! they replace anything, and taken back when they fail.
//!
//! What is here is trusted, what it runs is not. An app reaches the outside
//! only through [`applang::vm::Host`], with the uses the owner granted, and
//! can neither see nor change its limits, its trusted tests, or its versions.
//! See `docs/self-evolution/`: `APP-API.md`, `PERSISTENCE.md`,
//! `HOT-RELOAD.md`, `RECOVERY.md`, `EVOLUTION.md`.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod builder;
pub mod builtin;
pub mod catalogue;
pub mod dashboard;
pub mod evolve;
pub mod experience;
pub mod manager;
pub mod model;
pub mod propose;
pub mod score;
pub mod store;
pub mod tools;
pub mod trial;
pub mod workflow;

/// The top directories in which this crate keeps files, for a platform that
/// carries them elsewhere.
pub const DIRS: [&str; 7] = [
    store::ROOT,
    store::TRUSTED_ROOT,
    store::HEALTH_ROOT,
    evolve::DIR,
    experience::DIR,
    workflow::DIR,
    propose::DIR,
];
