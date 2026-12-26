//! The audio DSP: its image, its start, its links and the sound commands it takes.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod apr;
pub mod audio;
mod bytes;
pub mod dsp;
pub mod glink;
pub mod mdt;
pub mod q6;
pub mod qmp;
pub mod scm;
pub mod session;
pub mod shared;
pub mod smem;
pub mod smmu;
pub mod smp2p;
