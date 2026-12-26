//! Read-only Qualcomm TSENS v2 (v2.x, as on SM8250) temperature driver.
//!
//! Register layout from mainline Linux v6.12 commit
//! `adc218676eef25575469234709c2d87185ca223a`:
//! `drivers/thermal/qcom/tsens-v2.c`, `drivers/thermal/qcom/tsens.c`,
//! `drivers/thermal/qcom/tsens.h` and the DT binding
//! `Documentation/devicetree/bindings/thermal/qcom-tsens.yaml`.
//!
//! SROT region (`tsens_srot_physical`):
//! * `+0x00` HW version: major [31:28], minor [27:16], step [15:0]
//! * `+0x04` CTRL: `TSENS_EN` bit 0 (read-only check; never written here)
//!
//! TM region (`tsens_tm_physical`):
//! * `+0x00a0 + 4*n` sensor `n` status
//! * `+0x00e4` TRDY, bit 0 (temperature data ready)
//!
//! Sensor status bits: `LAST_TEMP` [11:0] is a 12-bit two's-complement value
//! in deci-Celsius; `VALID` is bit 21. Temperature is
//! `sign_extend_12(LAST_TEMP) * 100` milliCelsius.
//!
//! Alioth addresses (vendor/mainline DTB, `docs/hardware/raw/proc-iomem.txt`):
//! * TSENS0: TM `0x0c263000`, SROT `0x0c222000`, 16 sensors
//! * TSENS1: TM `0x0c265000`, SROT `0x0c223000`, 9 sensors
//!
//! This module performs **no writes** of any kind. If `TSENS_EN` is clear at
//! handoff, `read_sensor` returns `None` (callers report `N/A`). It does not
//! enable interrupts, program thresholds or reset the block.

use platform_api::{ThermalSensor, CPU_TEMP_MAX_MILLICELSIUS, CPU_TEMP_MIN_MILLICELSIUS};

/// TSENS0 TM physical base on alioth (`tsens_tm_physical`).
pub const TSENS0_TM_BASE: usize = 0x0c26_3000;
/// TSENS0 SROT physical base on alioth (`tsens_srot_physical`).
pub const TSENS0_SROT_BASE: usize = 0x0c22_2000;
/// Number of TSENS0 sensors (mainline `sm8250.dtsi` `#qcom,sensors = <16>`).
pub const TSENS0_SENSORS: u8 = 16;
/// TSENS1 TM physical base on alioth.
pub const TSENS1_TM_BASE: usize = 0x0c26_5000;
/// TSENS1 SROT physical base on alioth.
pub const TSENS1_SROT_BASE: usize = 0x0c22_3000;
/// Number of TSENS1 sensors (mainline `sm8250.dtsi` `#qcom,sensors = <9>`).
pub const TSENS1_SENSORS: u8 = 9;

const SROT_HW_VER: usize = 0x00;
const SROT_CTRL: usize = 0x04;
const TM_SN_STATUS: usize = 0x00a0;
const TM_TRDY: usize = 0x00e4;

const STATUS_VALID: u32 = 1 << 21;
/// Re-reads while TRDY/VALID are transiently clear for one sensor read
/// (bounded: ~100 us).
const VALID_RETRIES: usize = 200;
/// Multi-sensor hottest pass is called from the timer IRQ (`cpufreq::on_tick`
/// via `ThermalSensor::read_millicelsius`), so it is bounded by a total MMIO
/// read budget rather than per-channel retry loops (old worst case 14×200×2).
/// Channels that already returned a VALID sample are latched, and only the
/// channels still mid-update are re-read, so a transient VALID gap on one
/// channel under full load no longer fails the whole snapshot (physical run
/// 2026-12-16: 8 whole-snapshot passes produced a spurious `SensorLost`).
/// 512 reads is about 2.5× the old single-channel budget (~250 us worst case).
/// Fail-closed is unchanged: a channel still invalid when the budget runs
/// out, or any implausible value, returns `None`.
const HOTTEST_READ_BUDGET: usize = 512;
/// Most channels one TSENS controller exposes (`TSENS0` has 16).
const MAX_SENSORS: usize = 16;
const STATUS_TEMP_MASK: u32 = 0x0fff;

/// CPU/cluster sensor ids on TSENS0 from mainline `sm8250.dtsi` thermal-zones.
///
/// * 1..=4: `cpu0-thermal` .. `cpu3-thermal` (little cores, one each)
/// * 5: `cluster0-thermal`, 6: `cluster1-thermal`
/// * 7..=10: `cpu4-top-thermal` .. `cpu7-top-thermal`
/// * 11..=14: `cpu4-bottom-thermal` .. `cpu7-bottom-thermal`
/// * 0: `aoss0-thermal`, 15: `gpu-top-thermal` (not CPU)
pub const CPU_SENSORS: [u8; 14] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TsensError {
    BadVersion(u32),
    InvalidSensorCount,
    MisalignedBase,
}

/// A single TSENS controller (e.g. TSENS0 or TSENS1).
#[derive(Clone, Copy, Debug)]
pub struct Tsens {
    tm_base: usize,
    srot_base: usize,
    sensors: u8,
}

impl Tsens {
    /// A controller whose version [`Tsens::new`] has already accepted: the
    /// register cannot change, so it is not read again.
    ///
    /// # Safety
    ///
    /// [`Tsens::new`] returned `Ok` for these arguments earlier.
    pub const unsafe fn checked(tm_base: usize, srot_base: usize, sensors: u8) -> Self {
        Self {
            tm_base,
            srot_base,
            sensors,
        }
    }

    /// Binds a controller after validating the v2 hardware version register.
    ///
    /// # Safety
    ///
    /// `tm_base` and `srot_base` must be live identity-mapped device MMIO
    /// windows (at least 0x1ff bytes each) and exclusively accessed through
    /// this driver (reads only).
    pub unsafe fn new(tm_base: usize, srot_base: usize, sensors: u8) -> Result<Self, TsensError> {
        if sensors == 0 || sensors > 16 {
            return Err(TsensError::InvalidSensorCount);
        }
        if !tm_base.is_multiple_of(4) || !srot_base.is_multiple_of(4) {
            return Err(TsensError::MisalignedBase);
        }
        let dev = Self {
            tm_base,
            srot_base,
            sensors,
        };
        let ver = dev.read_srot(SROT_HW_VER);
        if (ver >> 28) != 2 {
            return Err(TsensError::BadVersion(ver));
        }
        Ok(dev)
    }

    /// Alioth TSENS0 (16 sensors, includes all CPU/cluster sensors).
    ///
    /// # Safety
    ///
    /// See [`Tsens::new`].
    pub unsafe fn alioth_tsens0() -> Result<Self, TsensError> {
        // SAFETY: forwarded caller contract.
        unsafe { Self::new(TSENS0_TM_BASE, TSENS0_SROT_BASE, TSENS0_SENSORS) }
    }

    /// Alioth TSENS1 (9 sensors: aoss1, wlan, video, mem, q6-hvx, camera,
    /// compute, npu, gpu-bottom).
    ///
    /// # Safety
    ///
    /// See [`Tsens::new`].
    pub unsafe fn alioth_tsens1() -> Result<Self, TsensError> {
        // SAFETY: forwarded caller contract.
        unsafe { Self::new(TSENS1_TM_BASE, TSENS1_SROT_BASE, TSENS1_SENSORS) }
    }

    fn read_srot(&self, off: usize) -> u32 {
        // SAFETY: `srot_base + off` is a fixed register offset inside the
        // constructor's validated SROT window (4-byte aligned).
        unsafe { crate::mmio::read32(self.srot_base + off) }
    }

    fn read_tm(&self, off: usize) -> u32 {
        // SAFETY: `tm_base + off` is a fixed register offset inside the
        // constructor's validated TM window (4-byte aligned, <= 0x1ff).
        unsafe { crate::mmio::read32(self.tm_base + off) }
    }

    pub fn sensor_count(&self) -> u8 {
        self.sensors
    }

    /// SROT `TSENS_EN` bit as left by firmware/bootloader.
    pub fn enabled(&self) -> bool {
        self.read_srot(SROT_CTRL) & 1 != 0
    }

    /// Raw SROT hardware version register.
    pub fn hw_version(&self) -> u32 {
        self.read_srot(SROT_HW_VER)
    }

    /// TM `TRDY` bit (temperature data ready).
    pub fn ready(&self) -> bool {
        self.read_tm(TM_TRDY) & 1 != 0
    }

    /// Reads sensor `id` in milliCelsius, or `None` if out of range,
    /// the controller is not enabled, data is not ready, or the sensor's
    /// VALID bit is clear.
    pub fn read_sensor(&self, id: u8) -> Option<i32> {
        self.read_sensor_counted(id).0
    }

    /// [`Tsens::read_sensor`], and how often it had to read again because no
    /// sample was there.
    pub fn read_sensor_counted(&self, id: u8) -> (Option<i32>, u32) {
        if id >= self.sensors || !self.enabled() {
            return (None, 0);
        }
        // TRDY and a sensor's VALID bit read 0 briefly while a measurement
        // updates (the mainline Linux TSENS driver re-reads VALID until set);
        // retry both a bounded number of times (~1 us per MMIO pair).
        for again in 0..VALID_RETRIES as u32 {
            if self.ready() {
                if let Some(t) = decode_status(self.read_tm(TM_SN_STATUS + id as usize * 4)) {
                    return (Some(t), again);
                }
            }
            core::hint::spin_loop();
        }
        (None, VALID_RETRIES as u32)
    }

    /// Hottest reading among `ids` when every selected sensor has a plausible
    /// sample. Still requires all selected channels (a missing hottest
    /// channel must not make the reported temperature fall) but bounds the
    /// whole snapshot to [`HOTTEST_READ_BUDGET`] MMIO reads so the timer IRQ
    /// path cannot spend up to 14×200 retries on stuck MMIO.
    pub fn read_hottest(&self, ids: &[u8]) -> Option<i32> {
        if ids.is_empty() || ids.iter().any(|&id| id >= self.sensors) || !self.enabled() {
            return None;
        }
        gather_hottest(
            ids,
            HOTTEST_READ_BUDGET,
            || self.ready(),
            |id| self.read_tm(TM_SN_STATUS + id as usize * 4),
        )
    }
}

/// Bounded hottest-of-`ids` snapshot: latches each channel's first VALID
/// sample and re-reads only missing channels until every channel has one or
/// `budget` MMIO reads (TRDY polls included) are spent. Pure so it is
/// host-testable with scripted register sequences.
fn gather_hottest(
    ids: &[u8],
    budget: usize,
    mut ready: impl FnMut() -> bool,
    mut read_status: impl FnMut(u8) -> u32,
) -> Option<i32> {
    if ids.is_empty() || ids.len() > MAX_SENSORS {
        return None;
    }
    let mut latched = [None::<i32>; MAX_SENSORS];
    let mut missing = ids.len();
    let mut reads = 0usize;
    while missing > 0 && reads < budget {
        reads += 1;
        if !ready() {
            core::hint::spin_loop();
            continue;
        }
        for (slot, &id) in latched.iter_mut().zip(ids) {
            if slot.is_some() {
                continue;
            }
            if reads >= budget {
                break;
            }
            reads += 1;
            if let Some(temp) = decode_status(read_status(id)) {
                *slot = Some(temp);
                missing -= 1;
            }
        }
    }
    if missing > 0 {
        return None;
    }
    hottest_complete(latched[..ids.len()].iter().copied())
}

fn hottest_complete(samples: impl Iterator<Item = Option<i32>>) -> Option<i32> {
    let mut hottest = None::<i32>;
    for sample in samples {
        let temp = sample?;
        if !(CPU_TEMP_MIN_MILLICELSIUS..=CPU_TEMP_MAX_MILLICELSIUS).contains(&temp) {
            return None;
        }
        hottest = Some(hottest.map_or(temp, |previous| previous.max(temp)));
    }
    hottest
}

/// Decodes a TM `Sn_STATUS` word into milliCelsius.
///
/// Returns `None` when the VALID bit (21) is clear.
pub const fn decode_status(status: u32) -> Option<i32> {
    if status & STATUS_VALID == 0 {
        return None;
    }
    Some(sign_extend_12(status & STATUS_TEMP_MASK) * 100)
}

/// Sign-extends the low 12 bits (two's-complement deci-Celsius).
pub const fn sign_extend_12(value: u32) -> i32 {
    let v = (value & 0x0fff) as i32;
    if v & 0x0800 != 0 {
        v - 0x1000
    } else {
        v
    }
}

/// `ThermalSensor` for the CPU/cluster sensors of alioth TSENS0.
///
/// `read_millicelsius` requires a valid sample from each CPU/cluster sensor.
/// Losing the hottest channel must not make the reported temperature fall.
#[derive(Clone, Copy, Debug)]
pub struct AliothCpuThermal {
    tsens: Tsens,
}

impl AliothCpuThermal {
    /// # Safety
    ///
    /// TSENS0 MMIO windows must be mapped as device memory and read-only for
    /// this driver (see [`Tsens::new`]).
    pub unsafe fn new() -> Result<Self, TsensError> {
        // SAFETY: forwarded caller contract.
        let tsens = unsafe { Tsens::alioth_tsens0() }?;
        Ok(Self { tsens })
    }

    pub fn tsens(&self) -> &Tsens {
        &self.tsens
    }
}

impl ThermalSensor for AliothCpuThermal {
    fn read_millicelsius(&self) -> Option<i32> {
        self.tsens.read_hottest(&CPU_SENSORS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hottest_cpu_sample_requires_every_channel() {
        assert_eq!(
            hottest_complete([Some(40_000), Some(60_000)].into_iter()),
            Some(60_000)
        );
        for invalid in [None, Some(-20_100), Some(125_100)] {
            assert_eq!(hottest_complete([Some(40_000), invalid].into_iter()), None);
        }
        assert_eq!(hottest_complete(core::iter::empty()), None);
    }

    const fn valid(deci_c: u32) -> u32 {
        STATUS_VALID | (deci_c & STATUS_TEMP_MASK)
    }

    #[test]
    fn hottest_snapshot_read_budget_is_bounded_for_irq() {
        const {
            assert!(HOTTEST_READ_BUDGET < VALID_RETRIES * CPU_SENSORS.len() * 2 / 8);
        }
        // Stuck not-ready: exactly the budget in TRDY polls, then None.
        let mut polls = 0;
        let got = gather_hottest(
            &CPU_SENSORS,
            HOTTEST_READ_BUDGET,
            || {
                polls += 1;
                false
            },
            |_| 0,
        );
        assert_eq!(got, None);
        assert_eq!(polls, HOTTEST_READ_BUDGET);
        // Ready but every channel stuck invalid: total reads never exceed the budget.
        let mut reads = 0;
        let got = gather_hottest(
            &CPU_SENSORS,
            HOTTEST_READ_BUDGET,
            || {
                reads += 1;
                true
            },
            |_| 0,
        );
        assert_eq!(got, None);
        assert!(reads <= HOTTEST_READ_BUDGET);
    }

    #[test]
    fn hottest_latches_valid_channels_across_transient_gaps() {
        // Channel 3 is mid-update (VALID clear) for its first 5 reads; the
        // others are valid at once. Old 8-whole-pass logic needed every
        // channel valid in the same pass; latching tolerates the gap.
        let mut ch3_reads = 0;
        let got = gather_hottest(
            &[1, 2, 3],
            HOTTEST_READ_BUDGET,
            || true,
            |id| match id {
                1 => valid(400),
                2 => valid(455),
                _ => {
                    ch3_reads += 1;
                    if ch3_reads <= 5 {
                        0
                    } else {
                        valid(420)
                    }
                }
            },
        );
        assert_eq!(got, Some(45_500));
        // Channels already latched are not re-read.
        let mut per = [0u32; 4];
        let _ = gather_hottest(
            &[1, 2, 3],
            HOTTEST_READ_BUDGET,
            || true,
            |id| {
                per[id as usize] += 1;
                if id == 3 && per[3] <= 2 {
                    0
                } else {
                    valid(400)
                }
            },
        );
        assert_eq!(per[1..], [1, 1, 3]);
    }

    #[test]
    fn hottest_stays_fail_closed() {
        // A channel that never becomes valid, or an implausible value, is None.
        assert_eq!(
            gather_hottest(
                &[1, 2],
                64,
                || true,
                |id| if id == 1 { valid(400) } else { 0 }
            ),
            None
        );
        assert_eq!(
            gather_hottest(
                &[1, 2],
                64,
                || true,
                |id| if id == 1 { valid(400) } else { valid(2000) }
            ),
            None
        );
        assert_eq!(gather_hottest(&[], 64, || true, |_| valid(400)), None);
        assert_eq!(
            hottest_complete([Some(40_000), Some(60_000)].into_iter()),
            Some(60_000)
        );
    }

    #[test]
    fn sign_extension_boundaries() {
        assert_eq!(sign_extend_12(0), 0);
        assert_eq!(sign_extend_12(2047), 2047);
        assert_eq!(sign_extend_12(2048), -2048);
        assert_eq!(sign_extend_12(0x0fff), -1);
        assert_eq!(sign_extend_12(0x0e70), -400); // -40.0 C
    }

    #[test]
    fn status_decoding_uses_valid_bit_and_deci_celsius() {
        // 350 -> 35.0 C with VALID set.
        assert_eq!(decode_status(350 | STATUS_VALID), Some(35_000));
        // Negative temperature: -400 deci-C = 0xE70 with VALID.
        assert_eq!(
            decode_status((0x0e70 & STATUS_TEMP_MASK) | STATUS_VALID),
            Some(-40_000)
        );
        // Maximum positive 12-bit value: 2047 -> 204.7 C.
        assert_eq!(decode_status(2047 | STATUS_VALID), Some(204_700));
        // Status/other flag bits do not affect temperature decoding.
        assert_eq!(decode_status(0x001f_0010 | STATUS_VALID), Some(1_600));
        // VALID clear -> None even when the temperature field looks sane.
        assert_eq!(decode_status(350), None);
        assert_eq!(decode_status(0), None);
    }

    #[test]
    fn sensor_ranges_and_addresses() {
        assert_eq!(TSENS0_TM_BASE, 0x0c26_3000);
        assert_eq!(TSENS0_SROT_BASE, 0x0c22_2000);
        assert_eq!(TSENS1_TM_BASE, 0x0c26_5000);
        assert_eq!(TSENS1_SROT_BASE, 0x0c22_3000);
        assert_eq!(TSENS0_SENSORS, 16);
        assert_eq!(TSENS1_SENSORS, 9);
        assert_eq!(CPU_SENSORS.len(), 14);
        // CPU sensors all belong to TSENS0's 0..16 range.
        assert!(CPU_SENSORS.iter().all(|&s| s < TSENS0_SENSORS));
        // Highest sensor status offset (15) stays inside the TM window.
        let last_status_end = TM_SN_STATUS + (TSENS0_SENSORS as usize) * 4;
        assert!(last_status_end <= 0x1ff);
    }

    #[test]
    fn invalid_sensor_count_and_alignment_rejected_without_access() {
        // These must fail before dereferencing the (invalid) bases.
        // SAFETY: rejected before any MMIO access because the sensor count
        // or alignment is invalid (no dereference occurs).
        let r = unsafe { Tsens::new(0, 0, 0) };
        assert!(matches!(r, Err(TsensError::InvalidSensorCount)));
        // SAFETY: same; count 17 is rejected before dereferencing.
        let r = unsafe { Tsens::new(0, 0, 17) };
        assert!(matches!(r, Err(TsensError::InvalidSensorCount)));
        // SAFETY: alignment rejected before any MMIO read (base 3).
        let r = unsafe { Tsens::new(3, 4, 16) };
        assert!(matches!(r, Err(TsensError::MisalignedBase)));
    }
}
