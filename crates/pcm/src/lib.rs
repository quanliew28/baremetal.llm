//! Sound on its way: buffers, sample rates, speech detection, the voice conversation.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod conversation;
pub mod convert;
pub mod frame;
pub mod resample;
pub mod ring;
pub mod sentence;
pub mod stream;
pub mod vad;

/// Samples a second that sound may come in or go out at.
pub const RATES: [u32; 6] = [8_000, 16_000, 22_050, 24_000, 44_100, 48_000];
