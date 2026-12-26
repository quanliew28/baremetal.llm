//! The phone's own cameras: from nothing to a RAW10 frame in memory and a
//! plain RGB picture, with no image-processor firmware.
//!
//! The hardware is behind [`hw::Hw`] and [`mem::Memory`]. Every change is
//! entered in a journal and undone in reverse, on success and on the first
//! surprise. Facts (addresses, values, order) are listed in
//! `docs/provenance.md`. The focus motor is never touched.
//!
//! NOT RUN on the phone.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

mod capture;
mod clocks;
mod csiphy;
pub mod exposure;
pub mod hw;
mod i2c;
pub mod isp;
pub mod mem;
mod once;
mod path;
mod pm8008;
mod power;
pub mod queue;
mod request;
pub mod sensor;
mod smmu;
pub mod table;

pub use capture::{capture, identify, look, test_pattern, Options, Pattern, Say, Stream};
pub use once::Once;
pub use request::{Request, Step};
pub use sensor::Sensor;

use hw::Reg;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Table(table::TableError),
    /// The mode asked for is not in the table.
    Mode,
    /// A lane assignment or rate not known here.
    Lanes,
    FrameSize,
    /// The frames' memory is too small or not page aligned.
    Buffer,
    Memory,
    Busy(&'static str),
    Pin(u8),
    /// A clock at this offset did not start.
    Clock(u32),
    PowerDomain,
    /// An RPMh level vote was not taken.
    Level,
    Pll,
    Rail(&'static str),
    Readback(Reg),
    Pm8008Silent,
    Pm8008Write,
    LdoVoltage(u8),
    LdoNotReady(u8),
    OverCurrent(u8),
    SensorSilent,
    ChipId(u16),
    /// A register write to the sensor was not acknowledged.
    SensorWrite(u16),
    Smmu(&'static str),
    Fault {
        status: u32,
        global: u32,
        address: u32,
    },
    Reset(&'static str),
    NoFrame,
    /// A guard byte around the frames changed.
    Guard,
    Isp(isp::IspError),
    NotPutBack(&'static str),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::Table(e) => write!(f, "the sensor's table is refused: {e:?}"),
            Self::Mode => f.write_str("no such mode in the table"),
            Self::Lanes => f.write_str("lanes or rate not known here"),
            Self::FrameSize => f.write_str("the frame is too large"),
            Self::Buffer => f.write_str("the frames' memory does not fit"),
            Self::Memory => f.write_str("out of memory"),
            Self::Busy(what) => f.write_str(what),
            Self::Pin(n) => write!(f, "gpio{n} does not read back"),
            Self::Clock(at) => write!(f, "the clock at {at:#x} does not run"),
            Self::PowerDomain => f.write_str("camcc's power domain does not come on"),
            Self::Level => f.write_str("RPMh did not take a level vote"),
            Self::Pll => f.write_str("camcc's PLL0 does not lock"),
            Self::Rail(name) => write!(f, "RPMh did not take {name}"),
            Self::Readback(at) => write!(f, "{:?} {:#x} does not read back", at.block, at.offset),
            Self::Pm8008Silent => f.write_str("the PM8008 does not answer"),
            Self::Pm8008Write => f.write_str("a PM8008 write does not hold"),
            Self::LdoVoltage(n) => write!(f, "LDO{n} is on at another voltage"),
            Self::LdoNotReady(n) => write!(f, "LDO{n} is not ready"),
            Self::OverCurrent(n) => write!(f, "LDO{n} reports over-current"),
            Self::SensorSilent => f.write_str("the sensor does not answer"),
            Self::ChipId(id) => write!(f, "another chip answers: ID {id:#06x}"),
            Self::SensorWrite(at) => write!(f, "the sensor did not take register {at:#06x}"),
            Self::Smmu(why) => f.write_str(why),
            Self::Fault {
                status,
                global,
                address,
            } => write!(
                f,
                "the SMMU refused the camera: {status:#x} {global:#x} at {address:#x}"
            ),
            Self::Reset(what) => write!(f, "the {what} does not reset"),
            Self::NoFrame => f.write_str("no frame arrived"),
            Self::Guard => f.write_str("a guard byte around the frames changed"),
            Self::Isp(e) => write!(f, "the frame cannot be developed: {e:?}"),
            Self::NotPutBack(what) => write!(f, "not put back: {what}"),
        }
    }
}

impl core::error::Error for Error {}

#[cfg(test)]
mod tests;
