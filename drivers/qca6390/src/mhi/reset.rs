// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2020 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Ported from Linux 6.12 drivers/net/wireless/ath/ath11k/{pci.c,mhi.c}.
//! The chip's global reset, as `ath11k` does it for QCA6390.

use super::regs::{CTRL, CTRL_RESET, STATUS};
use crate::{Bus, Error, LinkRegs, Say};

const SOC_GLOBAL_RESET: u32 = 0x3008;
const SOC_WAKE: u32 = 0x3004;
const PARF_LTSSM: u32 = 0x01e0_81b0;
const LTSSM_ON: u32 = 0x111;
const PCIE_HOT_RST: u32 = 0x01e4_02bc;
const HOT_RST_BIT: u32 = 0x10;
const INT_ALL_CLEAR: u32 = 0x01e0_8228;
const QFPROM_PWR_CTRL: u32 = 0x01f8_031c;
const VDD4BLOW: u32 = 0x4;
const SYSCLK_EN_SEL: u32 = 0x01e0_c0ac;
const OSC_DTCT: u32 = 0x01e0_c628;
const Q6_COOKIE: u32 = 0x01f8_0500;
const WARM_SW_ENTRY: u32 = 0x01f8_0504;
const RESET_CAUSE: u32 = 0x01f8_060c;
/// The BHIE vector doorbells and statuses at the fixed places `ath11k` clears
/// (it does not look at `BHIEOFF` here; this phone's chip reports 0x224).
const VECTORS: [u32; 4] = [0x360, 0x368, 0x394, 0x39c];

fn set_link_register(
    bus: &mut impl Bus,
    link: &mut impl LinkRegs,
    at: u32,
    value: u32,
    mask: u32,
) -> bool {
    let mut v = link.read(bus, at);
    for _ in 0..10 {
        if v & mask == value {
            return true;
        }
        link.write(bus, at, (v & !mask) | value);
        v = link.read(bus, at);
        if v & mask == value {
            return true;
        }
        bus.delay_us(2000);
    }
    false
}

fn power_on(bus: &mut impl Bus, link: &mut impl LinkRegs, say: &mut Say<'_>) {
    let mut ltssm = link.read(bus, PARF_LTSSM);
    for _ in 0..5 {
        if ltssm == LTSSM_ON {
            break;
        }
        if ltssm == u32::MAX {
            bus.delay_us(5000);
        }
        link.write(bus, PARF_LTSSM, LTSSM_ON);
        ltssm = link.read(bus, PARF_LTSSM);
    }
    let hot = link.read(bus, PCIE_HOT_RST);
    link.write(bus, PCIE_HOT_RST, hot | HOT_RST_BIT);
    let _ = link.read(bus, PCIE_HOT_RST);
    bus.delay_us(5000);
    link.write(bus, INT_ALL_CLEAR, u32::MAX);
    let power = link.read(bus, QFPROM_PWR_CTRL);
    link.write(bus, QFPROM_PWR_CTRL, power & !VDD4BLOW);
    let fixed = [
        (SYSCLK_EN_SEL, 0x10, u32::MAX),
        (OSC_DTCT, 0x02, 0xff),
        (OSC_DTCT + 0x4, 0x52, 0xff),
        (OSC_DTCT + 0xc, 0xff, 0xff),
    ]
    .iter()
    .all(|&(at, value, mask)| set_link_register(bus, link, at, value, mask));
    say(format_args!(
        "wifi: ltssm {ltssm:#x}, l1ss fix {}",
        if fixed { "set" } else { "NOT taken" }
    ));
}

/// Resets the chip. `starting`: also prepare the link registers for loading.
pub(super) fn reset(
    bus: &mut impl Bus,
    link: &mut impl LinkRegs,
    starting: bool,
    say: &mut Say<'_>,
) -> Result<(), Error> {
    bus.delay_us(100_000);
    if starting {
        power_on(bus, link, say);
    }
    for at in VECTORS {
        link.write(bus, at, 0);
    }
    let cookie = link.read(bus, Q6_COOKIE);
    bus.delay_us(10_000);
    link.write(bus, WARM_SW_ENTRY, 0);
    bus.delay_us(10_000);
    let cause = link.read(bus, RESET_CAUSE);
    say(format_args!(
        "wifi: q6 cookie {cookie:#x}, reset cause {cause:#x}"
    ));
    let v = link.read(bus, SOC_GLOBAL_RESET);
    link.write(bus, SOC_GLOBAL_RESET, v | 1);
    bus.delay_us(10_000);
    link.write(bus, SOC_GLOBAL_RESET, v & !1);
    bus.delay_us(10_000);
    if link.read(bus, SOC_GLOBAL_RESET) == u32::MAX {
        return Err(Error::FirmwareGone);
    }
    // The global reset can leave SYSERR set; the MHI reset clears it.
    let status = link.read(bus, STATUS);
    link.write(bus, CTRL, CTRL_RESET);
    bus.delay_us(10_000);
    say(format_args!("wifi: reset done, status before {status:#x}"));
    Ok(())
}

/// Keeps the MAC awake after the firmware is in mission mode.
pub(super) fn wake(bus: &mut impl Bus, link: &mut impl LinkRegs) {
    link.write(bus, SOC_WAKE, 1);
}
