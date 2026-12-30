//! Framebuffer terminal UI shared by the bare-metal edition (QEMU + Alioth)
//! and testable on the host with an in-memory framebuffer.
//!
//! `no_std + alloc`, no `unsafe`. Draws only through
//! `platform_api::Framebuffer`; reads input only as `platform_api::InputEvent`.
//!
//! Module ownership (parallel agents, no cross-editing):
//! * `render/*`, `app.rs`, `screens/*` — Agent B (display, font, TUI screens)
//! * `input/*`                         — Agent C (gestures, keyboard, queue)
//!
//! The contract between them is the types in `input` (`Gesture`, `UiAction`,
//! `KeyboardLayout`) and `render::Theme`.
#![no_std]
// Safe ownership is enforced by `ModelSlot`; the single unsafe constructor in
// `model_host` is individually allowed and documented.
#![deny(unsafe_code)]

extern crate alloc;

/// The types of the context panel, for front ends and the kernel.
pub use context_memory;

pub mod app;
#[cfg(feature = "apps")]
pub mod apps;
pub mod bench;
pub mod camera;
pub mod commands;
pub mod engine;
pub mod files_host;
pub mod guest;
pub mod input;
pub mod inset;
pub mod layout;
pub mod midstep;
pub mod model_host;
pub mod power;
pub mod render;
pub mod screens;
pub mod shadow;
pub mod storage;
pub mod transfer;
pub mod widgets;
