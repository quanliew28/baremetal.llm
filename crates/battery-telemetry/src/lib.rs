//! Read-only battery telemetry for the PM8150B fuel gauge and charger on the
//! POCO F3: raw registers to values with a unit, a source, a time and the
//! reason when there is no value. Addresses, scales and what is not certain
//! are in `docs/phase35/BATTERY.md`.
//!
//! The hardware is behind [`PmicRead`], which can only read, so nothing here
//! can express a PMIC write. The one for the phone is
//! `platform/alioth/src/spmi.rs`.

#![no_std]
#![forbid(unsafe_code)]

mod estimate;

pub use estimate::{Estimator, NoEstimate, RunTime};

/// Slave id of the PM8150B (gauge and charger).
pub const SID_PM8150B: u8 = 2;
/// Slave id of the PM8150, whose scratch memory holds the gauge's records.
pub const SID_PM8150: u8 = 0;

const REVID_TYPE: u16 = 0x0104;
const PMIC_TYPE_QUALCOMM: u8 = 0x51;
const PMIC_SUBTYPE_PM8150B: u8 = 0x20;
const SOC: u16 = 0x4009;
const VBATT: u16 = 0x41A0;
const VBATT_COPY: u16 = 0x41A6;
const IBATT: u16 = 0x41A2;
const IBATT_COPY: u16 = 0x41A8;
const BATT_INT_STS: u16 = 0x4210;
const CHARGER_STATUS: u16 = 0x1006;
const USB_INT_STS: u16 = 0x1310;
const DC_INT_STS: u16 = 0x1410;
const SDAM_COOKIE: u16 = 0xB180;
const SDAM_CYCLES: u16 = 0xB181;
const SDAM_CAPACITY: u16 = 0xB191;
const SDAM_COOKIE_VALUE: u8 = 0xA5;
const BUCKETS: usize = 8;

/// How often a register and its copy are read before giving up.
const TRIES: u32 = 5;

/// Limits outside which a reading is refused. A single lithium cell, 4520 mAh
/// design, charged at no more than 6 A.
const MICROVOLTS: core::ops::RangeInclusive<u32> = 2_500_000..=4_600_000;
const MAX_MICROAMPS: u32 = 10_000_000;
const MILLIAMP_HOURS: core::ops::RangeInclusive<u16> = 1_000..=5_500;
const MAX_CYCLES: u16 = 5_000;

/// Why an SPMI read gave no data: the arbiter's status, or no channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    NoChannel,
    Timeout,
    Denied,
    Failed,
    Dropped,
}

/// The only access to the PMICs.
pub trait PmicRead {
    /// Reads `buf.len()` (1 to 8) registers from `addr` of slave `sid`.
    fn read(&mut self, sid: u8, addr: u16, buf: &mut [u8]) -> Result<(), ReadError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    Percent,
    Microvolt,
    /// Positive is discharge.
    Microamp,
    DeciCelsius,
    MilliampHour,
    Cycles,
    State,
}

/// The first register a value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub sid: u8,
    pub addr: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unavailable {
    Read(ReadError),
    /// The register and its copy never agreed.
    Incoherent,
    /// A value no working battery gives.
    Impossible(i64),
    /// The record was never written.
    NotSet,
    NoBattery,
    /// Only the gauge's memory has it, and asking for that needs writes.
    NeedsGaugeMemory,
    /// The revision registers are not a PM8150B.
    WrongPmic,
    /// The gauge's voltage is unusable, so its percentage is not believed.
    GaugeSuspect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading<T> {
    pub value: Result<T, Unavailable>,
    pub unit: Unit,
    pub source: Option<Source>,
    /// When it was read. How old the register's content was is not known.
    pub taken_ms: u64,
}

impl<T: Copy> Reading<T> {
    pub fn age_ms(&self, now_ms: u64) -> u64 {
        now_ms.saturating_sub(self.taken_ms)
    }

    /// The value, unless there is none or it is older than `max_age_ms`.
    pub fn fresh(&self, now_ms: u64, max_age_ms: u64) -> Option<T> {
        self.value
            .ok()
            .filter(|_| self.age_ms(now_ms) <= max_age_ms)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChargerState {
    Inhibited,
    Trickle,
    Precharge,
    FullOn,
    Taper,
    Done,
    Paused,
    Disabled,
}

impl ChargerState {
    fn from_register(value: u8) -> Self {
        match value & 7 {
            0 => Self::Inhibited,
            1 => Self::Trickle,
            2 => Self::Precharge,
            3 => Self::FullOn,
            4 => Self::Taper,
            5 => Self::Done,
            6 => Self::Paused,
            _ => Self::Disabled,
        }
    }
}

/// The gauge's state of charge, 0..=255, as a percentage. Only empty and full
/// read 0 and 100. Android remaps this value and shows a different number.
pub fn percent_from_raw(raw: u8) -> u8 {
    match raw {
        0 => 0,
        255 => 100,
        _ => ((u32::from(raw) * 100 + 127) / 255).clamp(1, 99) as u8,
    }
}

pub fn microvolts_from_raw(raw: u16) -> Result<u32, Unavailable> {
    let value = (u64::from(raw) * 122_070 / 1000) as u32;
    if MICROVOLTS.contains(&value) {
        Ok(value)
    } else {
        Err(Unavailable::Impossible(value.into()))
    }
}

pub fn microamps_from_raw(raw: i16) -> Result<i32, Unavailable> {
    let value = (i64::from(raw) * 488_281 / 1000) as i32;
    if value.unsigned_abs() <= MAX_MICROAMPS {
        Ok(value)
    } else {
        Err(Unavailable::Impossible(value.into()))
    }
}

fn bytes<const N: usize>(
    bus: &mut dyn PmicRead,
    sid: u8,
    addr: u16,
) -> Result<[u8; N], Unavailable> {
    let mut buf = [0; N];
    bus.read(sid, addr, &mut buf).map_err(Unavailable::Read)?;
    Ok(buf)
}

/// A two-byte register that has a copy: both must agree.
fn copied(bus: &mut dyn PmicRead, addr: u16, copy: u16) -> Result<[u8; 2], Unavailable> {
    for _ in 0..TRIES {
        let value = bytes::<2>(bus, SID_PM8150B, addr)?;
        if value == bytes::<2>(bus, SID_PM8150B, copy)? {
            return Ok(value);
        }
    }
    Err(Unavailable::Incoherent)
}

/// The state of charge and its copy are neighbours, read together.
fn state_of_charge(bus: &mut dyn PmicRead) -> Result<u8, Unavailable> {
    for _ in 0..TRIES {
        let [value, copy] = bytes::<2>(bus, SID_PM8150B, SOC)?;
        if value == copy {
            return Ok(percent_from_raw(value));
        }
    }
    Err(Unavailable::Incoherent)
}

fn record_valid(bus: &mut dyn PmicRead) -> Result<(), Unavailable> {
    match bytes::<1>(bus, SID_PM8150, SDAM_COOKIE)? {
        [SDAM_COOKIE_VALUE] => Ok(()),
        _ => Err(Unavailable::NotSet),
    }
}

fn full_capacity(bus: &mut dyn PmicRead) -> Result<u16, Unavailable> {
    record_valid(bus)?;
    let value = u16::from_le_bytes(bytes(bus, SID_PM8150, SDAM_CAPACITY)?);
    if MILLIAMP_HOURS.contains(&value) {
        Ok(value)
    } else {
        Err(Unavailable::Impossible(value.into()))
    }
}

/// The average of the gauge's eight charge ranges.
fn cycle_count(bus: &mut dyn PmicRead) -> Result<u16, Unavailable> {
    record_valid(bus)?;
    let mut sum = 0u32;
    for bucket in 0..BUCKETS as u16 {
        let count = u16::from_le_bytes(bytes(bus, SID_PM8150, SDAM_CYCLES + 2 * bucket)?);
        if count > MAX_CYCLES {
            return Err(Unavailable::Impossible(count.into()));
        }
        sum += u32::from(count);
    }
    Ok((sum / BUCKETS as u32) as u16)
}

fn present(bus: &mut dyn PmicRead, addr: u16) -> Result<bool, Unavailable> {
    Ok(bytes::<1>(bus, SID_PM8150B, addr)?[0] & (1 << 4) != 0)
}

/// Everything that plain reads give, taken at one time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub percent: Reading<u8>,
    pub microvolts: Reading<u32>,
    /// Positive is discharge.
    pub microamps: Reading<i32>,
    /// Always unavailable: see the document.
    pub deci_celsius: Reading<i32>,
    pub charger: Reading<ChargerState>,
    pub usb_present: Reading<bool>,
    pub dc_present: Reading<bool>,
    pub full_milliamp_hours: Reading<u16>,
    pub cycles: Reading<u16>,
}

impl Snapshot {
    /// Reads nothing but the revision registers unless they name a PM8150B.
    pub fn read(bus: &mut dyn PmicRead, now_ms: u64) -> Self {
        let pmic = bytes::<2>(bus, SID_PM8150B, REVID_TYPE).and_then(|id| {
            if id == [PMIC_TYPE_QUALCOMM, PMIC_SUBTYPE_PM8150B] {
                Ok(())
            } else {
                Err(Unavailable::WrongPmic)
            }
        });
        // A missing battery, or not knowing, rules out the gauge's values.
        let battery =
            pmic.and_then(
                |()| match bytes::<1>(bus, SID_PM8150B, BATT_INT_STS)?[0] & 1 {
                    0 => Ok(()),
                    _ => Err(Unavailable::NoBattery),
                },
            );

        let microvolts = battery
            .and_then(|()| copied(bus, VBATT, VBATT_COPY))
            .and_then(|b| microvolts_from_raw(u16::from_le_bytes(b)));
        let microamps = battery
            .and_then(|()| copied(bus, IBATT, IBATT_COPY))
            .and_then(|b| microamps_from_raw(i16::from_le_bytes(b)));
        let percent = battery
            .and_then(|()| state_of_charge(bus))
            .and_then(|p| match microvolts {
                Ok(_) => Ok(p),
                Err(_) => Err(Unavailable::GaugeSuspect),
            });
        let charger = pmic.and_then(|()| {
            bytes::<1>(bus, SID_PM8150B, CHARGER_STATUS)
                .map(|[value]| ChargerState::from_register(value))
        });
        let usb_present = pmic.and_then(|()| present(bus, USB_INT_STS));
        let dc_present = pmic.and_then(|()| present(bus, DC_INT_STS));
        let full = battery.and_then(|()| full_capacity(bus));
        let cycles = battery.and_then(|()| cycle_count(bus));

        fn reading<T>(
            value: Result<T, Unavailable>,
            unit: Unit,
            sid: u8,
            addr: u16,
            taken_ms: u64,
        ) -> Reading<T> {
            Reading {
                value,
                unit,
                source: Some(Source { sid, addr }),
                taken_ms,
            }
        }
        let gauge = SID_PM8150B;
        Self {
            percent: reading(percent, Unit::Percent, gauge, SOC, now_ms),
            microvolts: reading(microvolts, Unit::Microvolt, gauge, VBATT, now_ms),
            microamps: reading(microamps, Unit::Microamp, gauge, IBATT, now_ms),
            deci_celsius: Reading {
                value: Err(Unavailable::NeedsGaugeMemory),
                unit: Unit::DeciCelsius,
                source: None,
                taken_ms: now_ms,
            },
            charger: reading(charger, Unit::State, gauge, CHARGER_STATUS, now_ms),
            usb_present: reading(usb_present, Unit::State, gauge, USB_INT_STS, now_ms),
            dc_present: reading(dc_present, Unit::State, gauge, DC_INT_STS, now_ms),
            full_milliamp_hours: reading(
                full,
                Unit::MilliampHour,
                SID_PM8150,
                SDAM_CAPACITY,
                now_ms,
            ),
            cycles: reading(cycles, Unit::Cycles, SID_PM8150, SDAM_CYCLES, now_ms),
        }
    }
}
