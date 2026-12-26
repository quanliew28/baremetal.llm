//! Read-only Qualcomm EPSS CPU frequency observer (SM8250 `qcom,cpufreq-epss`).
//!
//! Register layout from mainline Linux v6.12 commit
//! `adc218676eef25575469234709c2d87185ca223a`,
//! `drivers/cpufreq/qcom-cpufreq-hw.c` (`epss_soc_data`) and
//! `arch/arm64/boot/dts/qcom/sm8250.dtsi`:
//!
//! * per-domain bases: `0x1859_1000` (domain 0, CPUs 0-3), `0x1859_2000`
//!   (domain 1, CPUs 4-6), `0x1859_3000` (domain 2, CPU 7), each 0x1000 bytes
//! * `+0x000` ENABLE, bit 0 hardware-enabled (checked, never written)
//! * `+0x020` DOMAIN_STATE, bits [7:0] current L-value (the running clock
//!   after hardware LMh throttling); `freq = xo_hz * lval / 1000` kHz
//! * `+0x100` FREQ_LUT, 40 rows of 4 bytes:
//!   clock select [31:30], L-value [7:0]. A row with a non-zero select runs from
//!   the same XO multiplier as DOMAIN_STATE; select 0 is a fixed-rate row
//! * `+0x320` PERF_STATE, requested LUT index (read-only; **not** the
//!   running frequency, so `current_khz*` reads `DOMAIN_STATE` instead)
//!
//! This is genuinely read-only: no writes are performed. Unlike the OS driver
//! it cannot ask a clock framework for the XO rate or the fixed row's rate, so
//! the caller supplies them. If they are unknown (or the domain is
//! disabled), reads return `None` and callers record `N/A`.
//!
//! Bare-metal caveat: with no OS cpufreq governor, the perf state is whatever
//! firmware/ABL left or whatever the hardware autonomous DVFS last selected.
//! Treat the value as a confounder note, not an Apple-to-Apple comparison with
//! Android's schedutil.

use platform_api::CpuFrequency;

/// EPSS frequency-domain bases on alioth.
pub const EPSS_DOMAIN_BASES: [usize; 3] = [0x1859_1000, 0x1859_2000, 0x1859_3000];
/// XO crystal rate on SM8250 (RPMH CXO clock) in Hz.
pub const XO_HZ: u64 = 19_200_000;
/// Linux `LUT_MAX_ENTRIES`.
pub const LUT_MAX_ENTRIES: u32 = 40;

const REG_ENABLE: usize = 0x000;
const REG_DOMAIN_STATE: usize = 0x020;
const REG_FREQ_LUT: usize = 0x100;
const REG_PERF_STATE: usize = 0x320;

#[derive(Clone, Copy, Debug)]
pub struct EpssFreq {
    bases: [usize; 3],
    xo_hz: u64,
    /// Rate in kHz of the fixed-rate LUT row; 0 means unknown.
    fixed_row_khz: u32,
}

impl EpssFreq {
    /// Binds the alioth EPSS register windows.
    ///
    /// # Safety
    ///
    /// The three 0x1000-byte EPSS domains must be identity-mapped device
    /// memory. The driver only reads them.
    pub const unsafe fn alioth(xo_hz: u64, fixed_row_khz: u32) -> Self {
        Self {
            bases: EPSS_DOMAIN_BASES,
            xo_hz,
            fixed_row_khz,
        }
    }

    fn read32(&self, base: usize, off: usize) -> u32 {
        // SAFETY: constructor contract guarantees the 0x1000-byte MMIO domain;
        // every offset used here is fixed and 4-byte aligned.
        unsafe { crate::mmio::read32(base + off) }
    }

    /// Maps a logical CPU index 0..=7 to its EPSS frequency domain.
    pub const fn domain_for_cpu(cpu: usize) -> Option<usize> {
        match cpu {
            0..=3 => Some(0),
            4..=6 => Some(1),
            7 => Some(2),
            _ => None,
        }
    }

    /// Reads the requested PERF_STATE LUT index of `domain` (0..=2), if
    /// enabled. This is the OS/hardware request, not the clock actually
    /// running (which LMh may have throttled; see [`Self::current_khz_domain`]).
    pub fn perf_state(&self, domain: usize) -> Option<u32> {
        let base = *self.bases.get(domain)?;
        if self.read32(base, REG_ENABLE) & 1 == 0 {
            return None;
        }
        let index = self.read32(base, REG_PERF_STATE);
        Some(index.min(LUT_MAX_ENTRIES - 1))
    }

    /// Raw DOMAIN_STATE L-value (bits [7:0]) of `domain`, if enabled.
    pub fn domain_state_lval(&self, domain: usize) -> Option<u32> {
        let base = *self.bases.get(domain)?;
        if self.read32(base, REG_ENABLE) & 1 == 0 {
            return None;
        }
        Some(self.read32(base, REG_DOMAIN_STATE) & 0xff)
    }

    /// Reads the frequency `domain` is actually running in kHz from
    /// `DOMAIN_STATE`, if enabled and the XO rate is known.
    pub fn current_khz_domain(&self, domain: usize) -> Option<u32> {
        let lval = self.domain_state_lval(domain)?;
        decode_domain_state(lval, self.xo_hz)
    }

    /// Decodes the requested PERF_STATE LUT row (diagnostic only; does not
    /// reflect LMh throttling). Kept separate from [`Self::current_khz_domain`].
    pub fn requested_khz_domain(&self, domain: usize) -> Option<u32> {
        let base = *self.bases.get(domain)?;
        let index = self.perf_state(domain)?;
        let row = self.read32(base, REG_FREQ_LUT + index as usize * 4);
        lut_row_khz(row, self.xo_hz, self.fixed_row_khz)
    }
}

/// Decodes DOMAIN_STATE bits [7:0] (current L-value) into kHz:
/// `xo_hz * lval / 1000`. Returns `None` when the rate is unknown or the
/// result does not fit in `u32`.
pub const fn decode_domain_state(lval: u32, xo_hz: u64) -> Option<u32> {
    let lval = (lval & 0xff) as u64;
    let khz = match xo_hz.checked_mul(lval) {
        Some(v) => v / 1000,
        None => return None,
    };
    if khz == 0 || khz > u32::MAX as u64 {
        None
    } else {
        Some(khz as u32)
    }
}

fn current_cpu_index() -> Option<usize> {
    #[cfg(target_arch = "aarch64")]
    {
        let mpidr: u64;
        // SAFETY: reading MPIDR_EL1 has no side effects and is allowed at EL1.
        unsafe {
            core::arch::asm!("mrs {}, mpidr_el1", out(reg) mpidr, options(nostack));
        }
        Some((mpidr & 0xff) as usize)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        None
    }
}

impl CpuFrequency for EpssFreq {
    fn current_khz(&self, cpu: usize) -> Option<u32> {
        let domain = Self::domain_for_cpu(cpu)?;
        self.current_khz_domain(domain)
    }

    fn current_khz_this_core(&self) -> Option<u32> {
        current_cpu_index().and_then(|cpu| self.current_khz(cpu))
    }
}

/// Reads MPIDR_EL1 Aff0 of the current core on AArch64 (for tests of the
/// helper wiring only; `None` on other hosts).
pub fn current_core_id() -> Option<usize> {
    current_cpu_index()
}

/// Rate in kHz that one LUT row selects, or `None` if it cannot be known.
///
/// A row names either the fixed clock, whose rate only the caller knows, or an
/// XO multiple in the DOMAIN_STATE encoding, so that decoder does the work.
pub const fn lut_row_khz(row: u32, xo_hz: u64, fixed_row_khz: u32) -> Option<u32> {
    const CLOCK_SELECT: u32 = 0b11 << 30;
    if row & CLOCK_SELECT != 0 {
        return decode_domain_state(row, xo_hz);
    }
    match fixed_row_khz {
        0 => None,
        khz => Some(khz),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_to_domain_mapping() {
        for cpu in 0..=3 {
            assert_eq!(EpssFreq::domain_for_cpu(cpu), Some(0));
        }
        for cpu in 4..=6 {
            assert_eq!(EpssFreq::domain_for_cpu(cpu), Some(1));
        }
        assert_eq!(EpssFreq::domain_for_cpu(7), Some(2));
        assert_eq!(EpssFreq::domain_for_cpu(8), None);
    }

    #[test]
    fn lut_rows_use_the_multiplier_or_the_fixed_rate() {
        const FIXED: u32 = 300_000;
        for select in 1..=3u32 {
            for lval in 1..=0xffu32 {
                // Bits between the two fields must not change the result.
                let row = select << 30 | 0x00ab_cd00 | lval;
                assert_eq!(lut_row_khz(row, XO_HZ, FIXED), Some(19_200 * lval));
            }
            assert_eq!(lut_row_khz(select << 30, XO_HZ, FIXED), None);
            assert_eq!(lut_row_khz(select << 30 | 100, 0, FIXED), None);
        }
        for low in [0, 5, 0xff, 0x3fff_ffff] {
            assert_eq!(lut_row_khz(low, XO_HZ, FIXED), Some(FIXED));
            assert_eq!(lut_row_khz(low, XO_HZ, 0), None);
        }
        assert_eq!(lut_row_khz(1 << 30 | 0xff, u64::MAX, FIXED), None);
    }

    #[test]
    fn domain_state_decodes_running_clock() {
        // 100 -> 19.2 MHz * 100 / 1000 = 1,920,000 kHz.
        assert_eq!(decode_domain_state(100, XO_HZ), Some(1_920_000));
        // Only bits [7:0] are the L-value.
        assert_eq!(decode_domain_state(0x1_0064, XO_HZ), Some(1_920_000));
        assert_eq!(decode_domain_state(0, XO_HZ), None);
        assert_eq!(decode_domain_state(100, 0), None);
        assert_eq!(decode_domain_state(0xff, u64::MAX), None);
    }
}
