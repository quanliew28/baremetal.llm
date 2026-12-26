//! Xiaomi Redmi Note 9 Pro (`joyeuse`, Snapdragon 720G / SM7125) platform crate.
//!
//! M2 keeps this crate host-testable and free of MMIO or `unsafe` code. It does
//! not describe a bootable joyeuse kernel. Hardware-specific runtime services
//! are added only after the relevant firmware-matched facts are documented.
#![cfg_attr(not(test), no_std)]

pub mod board;
pub mod facts;
pub mod inventory;
pub mod topology;
