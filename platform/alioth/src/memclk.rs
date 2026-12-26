//! Opt-in DDR/LLCC bandwidth request for alioth (`bmllm.memclk=<MHz>`).
//!
//! Without it the memory system keeps whatever the boot loader requested;
//! Android raises it under load (`bw_hwmon` / `mem_latency` devfreq
//! governors). This sends one active-only RPMh request with the peak votes
//! Linux would send for the same operating point. RPMh takes the maximum over
//! all requesters, so it can only raise the clocks, and a reset drops it.
//!
//! Accepted rates are rows of the alioth live DT `ddr-bw-opp-table` that
//! Android uses under load on this phone; the LLCC runs at the top row
//! of `llcc-bw-opp-table`. Encoding sources: see `sm8250::rpmh`.

use sm8250::rpmh::{self, RpmhError};

/// `ddr-bw-opp-table` rows (MHz) that may be requested. The 2736 MHz row is
/// left out: on the phone it measured exactly like 2092 MHz.
const DDR_MHZ: [u32; 2] = [1804, 2092];
/// `llcc-bw-opp-table` top row.
const LLCC_HZ: u64 = 1_000_000_000;
/// `chm_apps` is twice as wide (32 B) as `qns_llcc` (16 B).
const APPS_PORT_HZ: u64 = LLCC_HZ / 2;
/// `bcm_acv.enable_mask` in mainline `sm8250.c`.
const ACV_MASK: u32 = 1 << 3;

fn request(ddr_mhz: u32) -> Result<(), RpmhError> {
    // SAFETY: the apps RSC DRV-2 window is device MMIO in the default
    // Device-nGnRE low mapping; the version register is read-only.
    let id = unsafe { crate::mmio::read32(rpmh::ALIOTH_APPS_RSC_DRV2) };
    let layout = rpmh::RscLayout::for_version(id)?;
    let bcm = |name| {
        rpmh::cmd_db_bcm(
            rpmh::ALIOTH_CMD_DB_SIZE,
            // SAFETY: the offset is bounds-checked by `cmd_db_bcm` against
            // the reserved, mapped and here read-only cmd_db region.
            |off| unsafe { ((rpmh::ALIOTH_CMD_DB_BASE + off) as *const u8).read_volatile() },
            name,
        )
    };
    let names = ["MC0", "ACV", "SH0", "SH4"];
    let mut bcms = [bcm(names[0])?; 4];
    for (slot, name) in bcms.iter_mut().zip(names) {
        *slot = bcm(name)?;
        crate::uart::print(format_args!("BMLLM: memclk {} {:x?}\n", name, slot));
    }
    let [mc0, acv, sh0, sh4] = bcms;
    let votes = [
        (mc0, mc0.peak_vote(ddr_mhz as u64 * 1_000_000)?),
        (acv, ACV_MASK),
        (sh0, sh0.peak_vote(LLCC_HZ)?),
        (sh4, sh4.peak_vote(APPS_PORT_HZ)?),
    ];
    crate::uart::print(format_args!(
        "BMLLM: memclk votes MC0={} ACV={} SH0={} SH4={}\n",
        votes[0].1, votes[1].1, votes[2].1, votes[3].1
    ));
    let tcs = rpmh::ALIOTH_APPS_RSC_DRV2 + rpmh::ALIOTH_TCS_OFFSET;
    rpmh::send_active(
        layout,
        rpmh::ALIOTH_ACTIVE_TCS,
        &rpmh::bcm_peak_cmds(votes),
        // SAFETY: TCS registers of the apps RSC (device MMIO); only the first
        // ACTIVE TCS is used and `send_active` refuses it if already in use.
        |off| unsafe { crate::mmio::read32(tcs + off) },
        // SAFETY: same window and single-owner contract (boot core only).
        |off, v| unsafe { crate::mmio::write32(tcs + off, v) },
        1_000_000,
    )
}

/// Reads `bmllm.memclk=<MHz>`; call after the failsafe and cpufreq guard are up.
pub fn configure(bootargs: Option<&str>) {
    let Some(value) = bootargs.and_then(|a| {
        a.split_whitespace()
            .find_map(|t| t.strip_prefix("bmllm.memclk="))
    }) else {
        return;
    };
    let Some(mhz) = value.parse().ok().filter(|m| DDR_MHZ.contains(m)) else {
        crate::uart::print(format_args!(
            "BMLLM: memclk refused: {} is not one of {:?} MHz\n",
            value, DDR_MHZ
        ));
        return;
    };
    if !crate::cpufreq::guard_running_cool() {
        crate::uart::print(format_args!(
            "BMLLM: memclk refused: needs bmllm.cpufreq=max|<index> with its thermal guard running and a cool sensor\n"
        ));
        return;
    }
    let result = request(mhz);
    crate::uart::print(format_args!(
        "BMLLM: memclk request {} MHz {:?}\n",
        mhz, result
    ));
}
