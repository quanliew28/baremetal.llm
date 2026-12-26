//! A made-up phone for `pcie`: registers with just enough behaviour, the link
//! coming up only after power, clocks, PHY and reset, and an endpoint behind
//! it. What the driver must never do is recorded in `violations`.

use alloc::collections::{BTreeMap, BTreeSet};
use std::format;
use std::string::String;
use std::vec::Vec;

use crate::{Bus, Memory};

const GCC: u32 = 0x0010_0000;
const TLMM: u32 = 0x0f90_0000;
const PARF: u32 = 0x01c0_0000;
const PHY: u32 = 0x01c0_6000;
const DBI: u32 = 0x6000_0000;
const CONF: u32 = 0x6010_0000;
const BAR: u32 = 0x6030_0000;

pub const ARENA: u32 = 0x9000_0000;

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub struct Faults {
    pub refuse_supply: Option<&'static str>,
    pub no_gdsc: bool,
    pub no_phy: bool,
    pub no_link: bool,
    pub wrong_id: bool,
    pub small_bar: bool,
    pub refuse_confine: bool,
    pub loop_caps: bool,
    pub wlaon_stuck: bool,
    pub smmu_fault: bool,
}

pub struct Sim {
    pub regs: BTreeMap<u32, u32>,
    /// Chip registers reached through the window.
    pub chip: BTreeMap<u32, u32>,
    pub supplies: BTreeMap<String, u32>,
    pub faults: Faults,
    pub confined: bool,
    pub violations: BTreeSet<String>,
    pub writes: Vec<u32>,
    now: u64,
}

impl Sim {
    pub fn new(faults: Faults) -> Sim {
        let mut regs = BTreeMap::new();
        // GDSC collapsed, gates off, resets released, sources on PLLs.
        regs.insert(GCC + 0x6b004, 0x0022_2001);
        regs.insert(GCC + 0x52008, 0x4000);
        regs.insert(GCC + 0x6b038 + 4, 0x0101);
        regs.insert(GCC + 0x6f014 + 4, 0x010b);
        for n in [20, 79, 80, 81] {
            regs.insert(TLMM + 0x1000 * n, 1);
        }
        regs.insert(PARF + 0x2c00, 1);
        regs.insert(PARF + 0x2004, 0xdead_0000);
        regs.insert(CONF + 4, 0x0010_0000);
        regs.insert(CONF + 0x10, 4);
        regs.insert(CONF + 0x34, 0x40);
        let next = if faults.loop_caps { 0x40 } else { 0x50 };
        regs.insert(CONF + 0x40, next << 8 | 1);
        // MSI: 64-bit, 32 messages, per-vector masks.
        regs.insert(CONF + 0x50, 0x018a << 16 | 0x70 << 8 | 5);
        regs.insert(BAR, 0x100);
        regs.insert(BAR + 0x08, 0xdead_beef);
        regs.insert(BAR + 0x28, 0x100);
        regs.insert(BAR + 0x2c, 0x224);
        regs.insert(BAR + 0x104, 1);
        let mut chip = BTreeMap::new();
        chip.insert(0x01f8_031c, 0x6);
        Sim {
            regs,
            chip,
            supplies: BTreeMap::new(),
            faults,
            confined: false,
            violations: BTreeSet::new(),
            writes: Vec::new(),
            now: 0,
        }
    }

    pub fn reg(&self, at: u32) -> u32 {
        self.regs.get(&at).copied().unwrap_or(0)
    }

    fn pin_high(&self, n: u32) -> bool {
        let at = TLMM + 0x1000 * n;
        self.reg(at) & 1 << 9 != 0 && self.reg(at + 4) & 2 != 0
    }

    fn powered(&self) -> bool {
        self.pin_high(20)
            && [
                "smpa4", "smpa6", "smpa5", "smpc8", "ldoa9", "ldoa5", "cx.lvl",
            ]
            .iter()
            .all(|s| self.supplies.contains_key(*s))
    }

    fn gdsc_on(&self) -> bool {
        self.reg(GCC + 0x6b004) & 1 == 0 && !self.faults.no_gdsc
    }

    fn clocked(&self) -> bool {
        self.gdsc_on() && self.reg(GCC + 0x52008) & 0x2f == 0x2f
    }

    fn phy_up(&self) -> bool {
        self.clocked()
            && self.reg(PHY + 0x844) == 3
            && self.reg(PHY + 0x840) == 3
            && self.reg(GCC + 0x52008) & 0x10 != 0
            && !self.faults.no_phy
    }

    pub fn linked(&self) -> bool {
        self.powered()
            && self.phy_up()
            && self.pin_high(79)
            && self.reg(PARF + 0x1b0) & 1 << 8 != 0
            && !self.faults.no_link
    }

    /// The controller's registers hang the phone without their clocks.
    fn check_clocks(&mut self, at: u32) {
        let controller = (PARF..PARF + 0x3000).contains(&at)
            || (PHY..PHY + 0x1000).contains(&at)
            || (DBI..BAR + 0x10_0000).contains(&at);
        if controller && !self.clocked() {
            self.violations.insert(format!("{at:#x} without clocks"));
        }
    }

    fn endpoint_decodes(&self) -> bool {
        self.linked() && self.reg(CONF + 4) & 2 != 0 && self.reg(DBI + 4) & 2 != 0
    }

    fn window(&self, at: u32) -> Option<u32> {
        let select = self.reg(BAR + 0x310c);
        (at >= BAR + 0x8_0000 && select & 0x4000_0000 != 0)
            .then(|| (select & 0x3f) * 0x8_0000 + (at - BAR - 0x8_0000))
    }
}

impl Bus for Sim {
    fn read(&mut self, at: u32) -> u32 {
        assert!(crate::pcie::is_register(at), "read {at:#x}");
        self.check_clocks(at);
        if (BAR..BAR + 0x10_0000).contains(&at) {
            if !self.endpoint_decodes() {
                self.violations
                    .insert(format!("BAR read {at:#x} with no endpoint"));
                return !0;
            }
            if at >= BAR + 0x8_0000 {
                return self
                    .window(at)
                    .map_or(!0, |c| self.chip.get(&c).copied().unwrap_or(0));
            }
            return self.reg(at);
        }
        if (CONF..CONF + 0x1000).contains(&at) && !self.linked() {
            return !0;
        }
        let value = self.reg(at);
        if at == CONF {
            return if self.faults.wrong_id {
                0x0108_17cb
            } else {
                0x1101_17cb
            };
        }
        if at == CONF + 0x10 && value == !0 {
            return if self.faults.small_bar {
                !0xfff
            } else {
                !0xf_ffff
            } | 4;
        }
        if at == DBI + 0x80 {
            return u32::from(self.linked()) * (1 << 29 | 1 << 20 | 2 << 16);
        }
        if at == DBI + 0xf28 {
            return u32::from(self.linked()) << 10;
        }
        if at == PHY + 0x814 {
            return u32::from(!self.phy_up()) << 6;
        }
        if at == GCC + 0x6b004 {
            return value & !(1 << 31) | u32::from(self.gdsc_on()) << 31;
        }
        // Branches enabled by their own bit.
        if [0x8c004, 0x6f02c, 0x9000c, 0x8d058].contains(&(at.wrapping_sub(GCC))) {
            return value & !(1 << 31) | u32::from(value & 1 == 0) << 31;
        }
        // Voted branches.
        if [0x6b010, 0x6b014, 0x6b01c, 0x6b024, 0x6b028].contains(&(at.wrapping_sub(GCC))) {
            return value & !(1 << 31) | u32::from(!self.clocked()) << 31;
        }
        value
    }

    fn write(&mut self, at: u32, value: u32) {
        assert!(crate::pcie::is_register(at), "write {at:#x}");
        self.check_clocks(at);
        self.writes.push(at);
        if (BAR..BAR + 0x10_0000).contains(&at) {
            if !self.endpoint_decodes() {
                self.violations
                    .insert(format!("BAR write {at:#x} with no endpoint"));
                return;
            }
            if at >= BAR + 0x8_0000 {
                if let Some(c) = self.window(at) {
                    if !(self.faults.wlaon_stuck && c == 0x01f8_031c) {
                        self.chip.insert(c, value);
                    }
                }
                return;
            }
        }
        // An RCG's update bit clears itself.
        let value = if at == GCC + 0x6b038 || at == GCC + 0x6f014 {
            value & !1
        } else {
            value
        };
        if at == DBI + 4 && value & 4 != 0 && !self.confined {
            self.violations.insert("root master unconfined".into());
        }
        if at == CONF + 4 && value & 4 != 0 && !self.confined {
            self.violations.insert("endpoint master unconfined".into());
        }
        self.regs.insert(at, value);
    }

    fn delay_us(&mut self, us: u32) {
        self.now += u64::from(us);
    }

    fn now_us(&mut self) -> u64 {
        self.now
    }

    fn supply(&mut self, resource: &str, millivolts: u32) -> bool {
        if self.faults.refuse_supply == Some(resource) {
            return false;
        }
        if self.pin_high(20) {
            self.violations
                .insert("supply voted with the chip on".into());
        }
        self.supplies.insert(resource.into(), millivolts);
        true
    }

    fn confine(&mut self) -> bool {
        self.confined = !self.faults.refuse_confine;
        self.confined
    }

    fn release(&mut self) {
        if self.pin_high(79) || self.pin_high(20) {
            self.violations.insert("released with the chip on".into());
        }
        self.confined = false;
    }

    fn fault(&mut self) -> Option<(u32, u64)> {
        (self.confined && self.faults.smmu_fault).then_some((2, 0x1234))
    }
}

/// The arena alone, so that a test can hold it and the bus at once.
pub struct Ram(pub Vec<u8>);

impl Memory for Ram {
    fn arena(&self) -> (u32, u32) {
        (ARENA, self.0.len() as u32)
    }

    fn read(&mut self, at: u32, out: &mut [u8]) {
        let start = at.wrapping_sub(ARENA) as usize;
        match self.0.get(start..start + out.len()) {
            Some(bytes) => out.copy_from_slice(bytes),
            None => out.fill(0),
        }
    }

    fn write(&mut self, at: u32, data: &[u8]) {
        let start = at.wrapping_sub(ARENA) as usize;
        if let Some(bytes) = self.0.get_mut(start..start + data.len()) {
            bytes.copy_from_slice(data);
        }
    }
}
