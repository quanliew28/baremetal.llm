//! Xiaomi Redmi Note 9 Pro (`joyeuse`, Snapdragon 720G / SM7125) platform crate.
//!
//! M2 keeps this crate host-testable and free of MMIO or `unsafe` code. M3-A
//! adds host-only boot-entry and fail-closed memory-safety contracts without
//! introducing any device entry point, MMU/cache setup, or allocator.
#![cfg_attr(not(test), no_std)]

pub mod board;
pub mod boot_contract;
pub mod contract_memory;
pub mod dtb;
pub mod entry_state;
pub mod facts;
pub mod gicv3;
pub mod inventory;
pub mod joyeuse_gic;
pub mod memory_model;
pub mod topology;
