//! PCIe root complex 0 of the POCO F3 and the chip behind it: supplies, pins,
//! GCC, the PHY, the link, the chip's BAR, and its right to reach memory.
//!
//! Every change that can be put back is entered in a journal and undone in
//! reverse by [`Link::stop`], on success and on the first surprise. Supplies
//! are voted up and stay; the endpoint's reset and the chip's enable pin end
//! low. Facts and their sources are listed in `docs/wifi/LINK.md`.
//!
//! NOT RUN on the phone.

mod phy;
pub mod smmu;

use alloc::vec::Vec;

use crate::{Arena, Bus, Error, LinkRegs, Memory, Say};

const GCC: u32 = 0x0010_0000;
/// The TLMM's north tile; every pin here is in it.
const TLMM: u32 = 0x0f90_0000;
const PARF: u32 = 0x01c0_0000;
const PHY: u32 = 0x01c0_6000;
/// The root port's own configuration registers.
const DBI: u32 = 0x6000_0000;
/// The address translation unit, 0x200 bytes for each window.
const ATU: u32 = 0x6000_1000;
/// Where the chip's configuration space appears (window 0).
const CONF: u32 = 0x6010_0000;
/// Where BAR 0 is put (window 1).
const BAR: u32 = 0x6030_0000;
const BAR_SIZE: u32 = 0x10_0000;

/// Whether `at` is in a block of registers this driver works: GCC, PCIe0's
/// own and its PHY's, the pins' tile, and the PCIe window. A platform gives
/// [`Bus`] no other.
pub fn is_register(at: u32) -> bool {
    [
        (GCC, 0x10_0000),
        (PARF, 0x8000),
        (TLMM, 0x10_0000),
        (DBI, 0x400_0000),
    ]
    .iter()
    .any(|&(base, size)| at >= base && at - base < size)
}

pub const CHIP_ID: u32 = 0x1101_17cb;
/// The data of MSI vector 0; vector n writes this plus n.
pub const MSI_DATA: u32 = 0x800;

/// Below this BAR offset is direct; from it on, a window onto the chip.
const WINDOW: u32 = 0x8_0000;
const WINDOW_REG: u32 = 0x310c;
const WINDOW_ON: u32 = 0x4000_0000;
/// The window field is six bits above the window's size.
const CHIP_LIMIT: u32 = 64 * WINDOW;
const WLAON_PWR_CTRL: u32 = 0x01f8_031c;
/// `SHUTDOWN_EN` and `VDD4BLOW_SW_EN`, cleared before the chip's first MHI.
const WLAON_CLEAR: u32 = 0x5;

const PERST: u32 = 79;
const CLKREQ: u32 = 80;
const WAKE: u32 = 81;
const WLAN_EN: u32 = 20;
const BT_EN: u32 = 21;
const fn pin(n: u32) -> u32 {
    TLMM + 0x1000 * n
}
const fn pin_io(n: u32) -> u32 {
    pin(n) + 4
}
const OUTPUT: u32 = 1 << 9;
const PIN_BITS: u32 = 0x3ff;

/// (resource, millivolts), in the order Android turns them on; then the PHY's.
/// For `cx.lvl` the number is a level.
const SUPPLIES: [(&str, u32); 7] = [
    ("smpa4", 1800),
    ("smpa6", 950),
    ("smpa5", 1900),
    ("smpc8", 1350),
    ("ldoa9", 1200),
    ("ldoa5", 880),
    ("cx.lvl", 256),
];
/// Between the chip's supplies and its enable pin (with Bluetooth off).
const ENABLE_WAIT_US: u32 = 100_000;

const GDSC: u32 = GCC + 0x6b004;
const GDSC_ON: u32 = 1 << 31;
const CLOCK_VOTE: u32 = GCC + 0x52008;
/// PCIe0's votes: slave AXI, master AXI, config AHB, aux, slave Q2A.
const VOTES: u32 = 0x2f;
const PIPE_VOTE: u32 = 1 << 4;
const AUX_RCG: u32 = GCC + 0x6b038;
const REFGEN_RCG: u32 = GCC + 0x6f014;
const RCG_FIELDS: u32 = 0x371f;
/// The crystal, undivided.
const RCG_XO: u32 = 1;
/// Branches enabled by their own bit: clock reference, PHY refgen, TBU,
/// DDR TBU.
const BRANCHES: [u32; 4] = [0x8c004, 0x6f02c, 0x9000c, 0x8d058];
/// Branches enabled by a vote; their status is waited for.
const VOTED: [u32; 5] = [0x6b010, 0x6b014, 0x6b01c, 0x6b024, 0x6b028];
/// (branch, bits cleared): no hardware gating or retention while we drive it.
const GATING: [(u32, u32); 4] = [
    (0x6b01c, 0x6000),
    (0x6b014, 0x6002),
    (0x6b024, 0x0002),
    (0x6b02c, 0x6000),
];
/// The core's reset and the PHY's.
const RESETS: [u32; 2] = [0x6b000, 0x6c01c];
const CLOCK_OFF: u32 = 1 << 31;

const PARF_SYS_CTRL: u32 = 0x000;
const PARF_PM_CTRL: u32 = 0x040;
const PARF_MHI_CLOCK: u32 = 0x174;
const PARF_AXI_WR_HALT: u32 = 0x1a8;
const PARF_LTSSM: u32 = 0x1b0;
const PARF_INT_MASK: u32 = 0x22c;
const PARF_SLV_ADDR_MSB: u32 = 0x350;
const PARF_SLV_SPACE: u32 = 0x358;
const PARF_DEVICE_TYPE: u32 = 0x1000;
const PARF_BDF_TABLE: u32 = 0x2000;
const PARF_BDF_CFG: u32 = 0x2c00;
const LTSSM_ON: u32 = 1 << 8;

const PHY_POWER: u32 = 0x840;
const PHY_STATUS: u32 = 0x814;
const PHY_BUSY: u32 = 1 << 6;

/// Link status and control, in the root port's capability.
const DBI_LINK: u32 = 0x80;
const LINK_ACTIVE: u32 = 1 << 29;
/// The controller's own word that the link is up.
const DBI_UP: u32 = 0xf28;
const DBI_UP_BIT: u32 = 1 << 10;

const PCI_COMMAND: u32 = 0x04;
const PCI_BAR0: u32 = 0x10;
const PCI_CAPS: u32 = 0x34;
const MEMORY: u32 = 1 << 1;
const MASTER: u32 = 1 << 2;
const NO_INTX: u32 = 1 << 10;
const MSI_ID: u32 = 5;

/// The endpoint is bus 1, device 0, function 0.
const BDF: u16 = 0x0100;
/// Its stream is the controller's base (0x1c00) plus this.
const SID_OFFSET: u32 = 1;

/// Where the chip's table of bus addresses has the entry: CRC-8 (x^8+x^2+x+1)
/// of the two bytes.
fn bdf_slot(bdf: u16) -> u32 {
    let mut hash = 0u8;
    for byte in bdf.to_be_bytes() {
        hash ^= byte;
        for _ in 0..8 {
            hash = (hash << 1) ^ if hash & 0x80 != 0 { 7 } else { 0 };
        }
    }
    u32::from(hash)
}

/// How far [`Link::bring`] goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// Power, link and the chip's ID.
    Link,
    /// BAR 0, the MHI registers readable and WLAON power control.
    Bar,
}

/// One register to put back: the bits of `mask` become those of `old`.
#[derive(Clone, Copy, Debug)]
struct Undo {
    at: u32,
    mask: u32,
    old: u32,
    /// An RCG's command register: have it take the settings again.
    update: bool,
}

/// The link and what was changed to get it. [`Link::stop`] puts it back;
/// dropping it does not.
#[derive(Debug, Default)]
pub struct Link {
    journal: Vec<Undo>,
    /// The controller's registers can be reached.
    clocked: bool,
    /// The endpoint's BAR can be reached.
    bar: bool,
    confined: bool,
    master: bool,
    msi_cap: u32,
    msi_at: u32,
}

/// Polls every 10 us for at most `us`.
fn wait(bus: &mut dyn Bus, at: u32, mask: u32, want: u32, us: u32) -> bool {
    for _ in 0..=us / 10 {
        if bus.read(at) & mask == want {
            return true;
        }
        bus.delay_us(10);
    }
    false
}

fn expect(
    bus: &mut dyn Bus,
    at: u32,
    mask: u32,
    want: u32,
    us: u32,
    what: &'static str,
) -> Result<(), Error> {
    if wait(bus, at, mask, want, us) {
        Ok(())
    } else {
        Err(Error::Timeout(what))
    }
}

fn update(bus: &mut dyn Bus, at: u32, clear: u32, set: u32) {
    let value = bus.read(at);
    bus.write(at, (value & !clear) | set);
}

/// Reads of pins and GCC; nothing is written and nothing powered.
pub fn look(bus: &mut dyn Bus, say: &mut Say<'_>) {
    say(format_args!(
        "look: reads TLMM pins 20 21 79 80 81 and PCIe0's GCC registers; writes nothing"
    ));
    for (name, n) in [
        ("wlan_en", WLAN_EN),
        ("bt_en", BT_EN),
        ("perst", PERST),
        ("clkreq", CLKREQ),
        ("wake", WAKE),
    ] {
        let (ctl, io) = (bus.read(pin(n)), bus.read(pin_io(n)));
        say(format_args!("gpio{n} {name}: ctl {ctl:#x} io {io:#x}"));
    }
    for (name, at) in [
        ("gdsc", GDSC),
        ("votes", CLOCK_VOTE),
        ("core reset", GCC + RESETS[0]),
        ("phy reset", GCC + RESETS[1]),
        ("aux", GCC + 0x6b028),
        ("cfg ahb", GCC + 0x6b024),
        ("pipe", GCC + 0x6b02c),
        ("clkref", GCC + BRANCHES[0]),
    ] {
        let value = bus.read(at);
        say(format_args!("gcc {name}: {value:#x}"));
    }
}

impl Link {
    /// Supplies, pins, clocks, PHY, link, ID, BAR 0 and WLAON power control.
    /// The chip cannot reach memory: see [`Link::master`]. Everything is put
    /// back on failure.
    pub fn start(bus: &mut dyn Bus) -> Result<Link, Error> {
        Link::bring(bus, Stage::Bar, &mut |_| {})
    }

    pub fn bring(bus: &mut dyn Bus, to: Stage, say: &mut Say<'_>) -> Result<Link, Error> {
        let mut link = Link::default();
        match link.run_up(bus, to, say) {
            Ok(()) => Ok(link),
            Err(e) => {
                link.stop(bus);
                Err(e)
            }
        }
    }

    fn run_up(&mut self, bus: &mut dyn Bus, to: Stage, say: &mut Say<'_>) -> Result<(), Error> {
        self.journal.try_reserve(40).map_err(|_| Error::ArenaFull)?;
        self.power(bus, say)?;
        self.clocks(bus, say)?;
        self.train(bus, say)?;
        self.endpoint(bus, say)?;
        if to >= Stage::Bar {
            self.open_bar(bus, say)?;
            self.wlaon(bus, say)?;
        }
        Ok(())
    }

    /// Changes `mask` of a register to `value` and remembers what was there.
    fn set(&mut self, bus: &mut dyn Bus, at: u32, mask: u32, value: u32) -> Result<u32, Error> {
        let old = bus.read(at);
        if old == !0 {
            return Err(Error::Surprise {
                what: "a register reads all ones",
                found: at,
            });
        }
        self.journal.push(Undo {
            at,
            mask,
            old,
            update: false,
        });
        bus.write(at, (old & !mask) | (value & mask));
        Ok(old)
    }

    fn output(&mut self, bus: &mut dyn Bus, n: u32, high: bool, config: u32) {
        // The level before the output is enabled, so that nothing glitches.
        // These two pins are not journalled: they end low.
        update(bus, pin_io(n), 2, if high { 2 } else { 0 });
        update(bus, pin(n), PIN_BITS, config | OUTPUT);
    }

    fn power(&mut self, bus: &mut dyn Bus, say: &mut Say<'_>) -> Result<(), Error> {
        say(format_args!(
            "power: gpio79 (PERST) and gpio20 (WLAN_EN) low; votes smpa4 1800, smpa6 950, \
             smpa5 1900, smpc8 1350, ldoa9 1200, ldoa5 880 mV, cx NOM (none is turned off again)"
        ));
        // Endpoint in reset, pull-down; chip off.
        self.output(bus, PERST, false, 1);
        self.output(bus, WLAN_EN, false, 1);
        for (resource, millivolts) in SUPPLIES {
            if !bus.supply(resource, millivolts) {
                return Err(Error::Supply(resource));
            }
            bus.delay_us(1000);
        }
        bus.delay_us(ENABLE_WAIT_US);
        // CLKREQ is the controller's (function 1), pull-up; WAKE an input.
        self.set(bus, pin(CLKREQ), PIN_BITS, 3 | 1 << 2)?;
        self.set(bus, pin(WAKE), PIN_BITS, 3)?;
        say(format_args!("power: gpio20 high, 16 mA"));
        self.output(bus, WLAN_EN, true, 3 | 7 << 6);
        bus.delay_us(10_000);
        Ok(())
    }

    fn rcg(&mut self, bus: &mut dyn Bus, cmd: u32) -> Result<(), Error> {
        let old = bus.read(cmd + 4);
        if old == !0 {
            return Err(Error::Surprise {
                what: "a register reads all ones",
                found: cmd + 4,
            });
        }
        // Undone last first: the old settings, then the update.
        self.journal.push(Undo {
            at: cmd,
            mask: 1,
            old: 1,
            update: true,
        });
        self.journal.push(Undo {
            at: cmd + 4,
            mask: RCG_FIELDS,
            old,
            update: false,
        });
        bus.write(cmd + 4, (old & !RCG_FIELDS) | RCG_XO);
        update(bus, cmd, 0, 1);
        expect(bus, cmd, 1, 0, 10_000, "a clock source update")
    }

    fn clocks(&mut self, bus: &mut dyn Bus, say: &mut Say<'_>) -> Result<(), Error> {
        say(format_args!(
            "clocks: GCC PCIe0 power domain, sources, branches, votes and two resets"
        ));
        self.set(bus, GDSC, 7, 0)?;
        bus.delay_us(1);
        expect(bus, GDSC, GDSC_ON, GDSC_ON, 10_000, "PCIe0's power domain")?;
        self.rcg(bus, AUX_RCG)?;
        self.rcg(bus, REFGEN_RCG)?;
        for offset in BRANCHES {
            self.set(bus, GCC + offset, 1, 1)?;
            expect(bus, GCC + offset, CLOCK_OFF, 0, 10_000, "a clock branch")?;
        }
        for (offset, bits) in GATING {
            self.set(bus, GCC + offset, bits, 0)?;
        }
        self.set(bus, CLOCK_VOTE, VOTES, VOTES)?;
        for offset in VOTED {
            expect(bus, GCC + offset, CLOCK_OFF, 0, 10_000, "a voted clock")?;
        }
        for offset in RESETS {
            self.set(bus, GCC + offset, 1, 1)?;
            bus.delay_us(1000);
            update(bus, GCC + offset, 1, 0);
        }
        bus.delay_us(1000);
        self.clocked = true;
        Ok(())
    }

    fn train(&mut self, bus: &mut dyn Bus, say: &mut Say<'_>) -> Result<(), Error> {
        say(format_args!(
            "link: PARF, {} PHY registers, then PERST released and link training",
            phy::SEQUENCE.len()
        ));
        bus.write(PARF + PARF_DEVICE_TYPE, 4);
        update(bus, PARF + PARF_PM_CTRL, 1, 0);
        bus.write(PARF + PARF_SLV_ADDR_MSB, 0);
        bus.write(PARF + PARF_SYS_CTRL, 0x365e);
        update(bus, PARF + PARF_MHI_CLOCK, 0, 1 << 4);
        bus.write(PARF + PARF_INT_MASK, 0);
        bus.write(PARF + PARF_SLV_SPACE, 0x0400_0000);
        update(bus, PARF + PARF_AXI_WR_HALT, 0, 1 << 31);
        for (offset, value) in phy::SEQUENCE {
            bus.write(PHY + offset, value);
        }
        bus.delay_us(1000);
        // The PIPE clock comes from the PHY; its halt bit is not to be waited on.
        self.set(bus, CLOCK_VOTE, PIPE_VOTE, PIPE_VOTE)?;
        expect(bus, PHY + PHY_STATUS, PHY_BUSY, 0, 100_000, "the PHY")?;
        say(format_args!("link: PHY ready"));
        bus.delay_us(10_000);
        update(bus, pin_io(PERST), 0, 2);
        bus.delay_us(1000);
        // One lane, 5 GT/s, 128-byte reads.
        update(bus, DBI + 0x80c, 0x1f00, 0x100);
        bus.write(DBI + 0x8a8, 0x20);
        update(bus, DBI + 0x890, 1, 0);
        update(bus, DBI + 0x8bc, 0, 1);
        bus.write(DBI + 0x154, 0x5555_5555);
        update(bus, DBI + 0x8bc, 1, 0);
        update(bus, DBI + 0xa0, 0xf, 2);
        let control = bus.read(DBI + 0x78);
        // The upper half is write-one-to-clear: written as zero.
        bus.write(DBI + 0x78, control & 0xffff & !0x7000);
        update(bus, PARF + PARF_LTSSM, 0, LTSSM_ON);
        expect(
            bus,
            DBI + DBI_UP,
            DBI_UP_BIT,
            DBI_UP_BIT,
            200_000,
            "the link",
        )?;
        expect(
            bus,
            DBI + DBI_LINK,
            LINK_ACTIVE,
            LINK_ACTIVE,
            200_000,
            "the data link layer",
        )?;
        let status = bus.read(DBI + DBI_LINK);
        say(format_args!(
            "link: up, speed {} width {}",
            status >> 16 & 0xf,
            status >> 20 & 0x3f
        ));
        Ok(())
    }

    /// Opens translation window `n` from `base` to `base + size - 1`.
    fn translate(
        bus: &mut dyn Bus,
        n: u32,
        kind: u32,
        base: u32,
        size: u32,
        target: u32,
    ) -> Result<(), Error> {
        let at = ATU + 0x200 * n;
        for (offset, value) in [
            (4, 0),
            (0, kind),
            (8, base),
            (12, 0),
            (16, base + (size - 1)),
            (20, target),
            (24, 0),
            (4, 1 << 31),
        ] {
            bus.write(at + offset, value);
        }
        expect(bus, at + 4, 1 << 31, 1 << 31, 1000, "an address window")
    }

    fn endpoint(&mut self, bus: &mut dyn Bus, say: &mut Say<'_>) -> Result<(), Error> {
        // Buses: primary 0, secondary and subordinate 1; the bridge's window.
        bus.write(DBI + 0x18, 0x0001_0100);
        bus.write(DBI + 0x20, 0x6030_6030);
        // The aux clock in MHz, rounded up.
        bus.write(DBI + 0xb40, 0x14);
        Self::translate(bus, 0, 4, CONF, 0x1000, u32::from(BDF) << 16)?;
        let mut id = 0;
        for _ in 0..200 {
            id = bus.read(CONF);
            if id == CHIP_ID {
                break;
            }
            bus.delay_us(1000);
        }
        say(format_args!("endpoint: ID {id:#010x}"));
        if id != CHIP_ID {
            return Err(Error::Surprise {
                what: "the endpoint's ID",
                found: id,
            });
        }
        Ok(())
    }

    fn command(bus: &mut dyn Bus) -> Result<u32, Error> {
        let command = bus.read(CONF + PCI_COMMAND);
        if command == !0 {
            return Err(Error::Surprise {
                what: "the endpoint does not answer",
                found: command,
            });
        }
        // The upper half is status, write-one-to-clear.
        Ok(command & 0xffff)
    }

    fn open_bar(&mut self, bus: &mut dyn Bus, say: &mut Say<'_>) -> Result<(), Error> {
        say(format_args!(
            "bar: endpoint BAR0 sized and set to {BAR:#x}, memory decoding on, bus mastering off"
        ));
        let command = Self::command(bus)? & !(MEMORY | MASTER);
        bus.write(CONF + PCI_COMMAND, command | NO_INTX);
        let bar = bus.read(CONF + PCI_BAR0);
        let wide = bar & 6 == 4;
        if bar & 1 != 0 || !matches!(bar & 6, 0 | 4) {
            return Err(Error::Surprise {
                what: "BAR 0's kind",
                found: bar,
            });
        }
        bus.write(CONF + PCI_BAR0, !0);
        let mask = bus.read(CONF + PCI_BAR0) & !0xf;
        if (!mask).wrapping_add(1) != BAR_SIZE {
            return Err(Error::Surprise {
                what: "BAR 0's size",
                found: mask,
            });
        }
        bus.write(CONF + PCI_BAR0, BAR);
        if wide {
            bus.write(CONF + PCI_BAR0 + 4, 0);
        }
        if bus.read(CONF + PCI_BAR0) & !0xf != BAR {
            return Err(Error::Surprise {
                what: "BAR 0 does not hold",
                found: bus.read(CONF + PCI_BAR0),
            });
        }
        Self::translate(bus, 1, 0, BAR, BAR_SIZE, BAR)?;
        bus.write(DBI + PCI_COMMAND, MEMORY);
        bus.write(CONF + PCI_COMMAND, command | NO_INTX | MEMORY);
        if Self::command(bus)? & (MEMORY | MASTER) != MEMORY {
            return Err(Error::State("the endpoint did not take memory decoding"));
        }
        self.bar = true;
        Ok(())
    }

    fn wlaon(&mut self, bus: &mut dyn Bus, say: &mut Say<'_>) -> Result<(), Error> {
        say(format_args!(
            "wlaon: chip register {WLAON_PWR_CTRL:#x}, bits {WLAON_CLEAR:#x} cleared"
        ));
        let before = self.read(bus, WLAON_PWR_CTRL);
        if before == !0 || before == 0xdead_beef {
            return Err(Error::Surprise {
                what: "WLAON power control",
                found: before,
            });
        }
        self.write(bus, WLAON_PWR_CTRL, before & !WLAON_CLEAR);
        let after = self.read(bus, WLAON_PWR_CTRL);
        say(format_args!("wlaon: {before:#x} then {after:#x}"));
        if after != before & !WLAON_CLEAR {
            return Err(Error::Surprise {
                what: "WLAON power control does not hold",
                found: after,
            });
        }
        Ok(())
    }

    /// Where a chip offset is, after moving the window if need be.
    fn resolve(&self, bus: &mut dyn Bus, offset: u32) -> Option<u32> {
        if !self.bar || offset >= CHIP_LIMIT || !offset.is_multiple_of(4) {
            return None;
        }
        if offset < WINDOW {
            return Some(BAR + offset);
        }
        let select = WINDOW_ON | (offset / WINDOW);
        bus.write(BAR + WINDOW_REG, select);
        if bus.read(BAR + WINDOW_REG) != select {
            return None;
        }
        Some(BAR + WINDOW + offset % WINDOW)
    }

    fn alive(&self, bus: &mut dyn Bus) -> bool {
        self.bar && bus.read(DBI + DBI_LINK) & LINK_ACTIVE != 0
    }

    /// A chip register: BAR 0 below 512 KiB, the window above. All ones if the
    /// link is not up or the offset is not a register.
    pub fn read(&mut self, bus: &mut dyn Bus, offset: u32) -> u32 {
        if !self.alive(bus) {
            return !0;
        }
        self.resolve(bus, offset).map_or(!0, |at| bus.read(at))
    }

    /// As [`Link::read`]; dropped where that would answer all ones.
    pub fn write(&mut self, bus: &mut dyn Bus, offset: u32, value: u32) {
        if !self.alive(bus) {
            return;
        }
        if let Some(at) = self.resolve(bus, offset) {
            bus.write(at, value);
        }
    }

    /// Confines the chip to the arena, points its MSI at `msi_at` (a word of
    /// the arena nobody else uses) and only then lets it reach memory.
    pub fn master(
        &mut self,
        bus: &mut dyn Bus,
        msi_at: u32,
        say: &mut Say<'_>,
    ) -> Result<(), Error> {
        if !self.bar || self.master {
            return Err(Error::State("bus mastering needs a link with BAR, once"));
        }
        if !msi_at.is_multiple_of(4) {
            return Err(Error::State("the MSI address is not a word"));
        }
        say(format_args!(
            "dma: an SMMU context for stream 0x1c01 over the arena only"
        ));
        if !bus.confine() {
            return Err(Error::NotConfined);
        }
        self.confined = true;
        say(format_args!(
            "dma: confined; SID table, then MSI, then bus mastering"
        ));
        self.sid_table(bus)?;
        self.msi_setup(bus, msi_at)?;
        let command = Self::command(bus)?;
        self.master = true;
        bus.write(DBI + PCI_COMMAND, MEMORY | MASTER);
        bus.write(CONF + PCI_COMMAND, command | MASTER);
        if Self::command(bus)? & (MEMORY | MASTER) != MEMORY | MASTER {
            return Err(Error::State("the endpoint did not take bus mastering"));
        }
        self.fault(bus)
    }

    /// The first thing the SMMU refused, if any.
    pub fn fault(&mut self, bus: &mut dyn Bus) -> Result<(), Error> {
        match bus.fault() {
            None => Ok(()),
            Some((status, address)) => Err(Error::Fault { status, address }),
        }
    }

    fn sid_table(&mut self, bus: &mut dyn Bus) -> Result<(), Error> {
        for n in 0..256 {
            let at = PARF + PARF_BDF_TABLE + 4 * n;
            bus.write(at, 0);
            if bus.read(at) != 0 {
                return Err(Error::State("the bus address table does not clear"));
            }
        }
        let at = PARF + PARF_BDF_TABLE + 4 * bdf_slot(BDF);
        let entry = u32::from(BDF) << 16 | SID_OFFSET << 8;
        bus.write(at, entry);
        // Off the bypass, so that the table is used.
        update(bus, PARF + PARF_BDF_CFG, 1, 0);
        if bus.read(at) != entry || bus.read(PARF + PARF_BDF_CFG) & 1 != 0 {
            return Err(Error::State("the bus address table does not hold"));
        }
        Ok(())
    }

    fn msi_setup(&mut self, bus: &mut dyn Bus, to: u32) -> Result<(), Error> {
        let bad = |found| Error::Surprise {
            what: "the endpoint's capabilities",
            found,
        };
        let mut cap = bus.read(CONF + PCI_CAPS) & 0xfc;
        // One bit for each word of the space, against a loop in the list.
        let mut seen = 0u64;
        while cap != 0 {
            if cap < 0x40 || seen & 1 << (cap / 4) != 0 {
                return Err(bad(cap));
            }
            seen |= 1 << (cap / 4);
            let header = bus.read(CONF + cap);
            if header & 0xff == MSI_ID {
                let control = header >> 16;
                let wide = control & 0x80 != 0;
                let data = cap + if wide { 12 } else { 8 };
                // 32 vectors wanted.
                if control >> 1 & 7 < 5 || data + 8 > 0x100 {
                    return Err(bad(header));
                }
                bus.write(CONF + cap, header & !(1 << 16));
                bus.write(CONF + cap + 4, to);
                if wide {
                    bus.write(CONF + cap + 8, 0);
                }
                bus.write(CONF + data, MSI_DATA);
                if control & 0x100 != 0 {
                    bus.write(CONF + data + 4, 0);
                }
                // Enabled, 32 messages.
                self.msi_cap = cap;
                self.msi_at = to;
                bus.write(CONF + cap, (header & !(0x71 << 16)) | 0x51 << 16);
                if bus.read(CONF + cap) & 1 << 16 == 0 {
                    return Err(Error::State("MSI did not turn on"));
                }
                return Ok(());
            }
            cap = header >> 8 & 0xfc;
        }
        Err(bad(0))
    }

    /// Where MSI writes go, once [`Link::master`] has succeeded.
    pub fn msi(&self) -> Option<(u32, u32)> {
        self.master.then_some((self.msi_at, MSI_DATA))
    }

    /// Bus mastering off, endpoint in reset, chip off, then the SMMU released
    /// and the registers put back. The supplies stay.
    pub fn stop(&mut self, bus: &mut dyn Bus) {
        if self.master {
            if self.msi_cap != 0 {
                let header = bus.read(CONF + self.msi_cap);
                if header != !0 {
                    bus.write(CONF + self.msi_cap, header & !(1 << 16));
                }
            }
            if let Ok(command) = Self::command(bus) {
                bus.write(CONF + PCI_COMMAND, command & !MASTER);
            }
            bus.write(DBI + PCI_COMMAND, MEMORY);
        }
        self.bar = false;
        self.master = false;
        self.msi_cap = 0;
        update(bus, pin_io(PERST), 2, 0);
        bus.delay_us(1000);
        update(bus, pin_io(WLAN_EN), 2, 0);
        bus.delay_us(1000);
        // The chip is off: nothing of it can still be under way.
        if self.confined {
            bus.release();
            self.confined = false;
        }
        if self.clocked {
            update(bus, PARF + PARF_LTSSM, LTSSM_ON, 0);
            bus.write(PHY + PHY_POWER, 0);
            self.clocked = false;
        }
        while let Some(u) = self.journal.pop() {
            if u.update {
                update(bus, u.at, 0, 1);
                wait(bus, u.at, 1, 0, 10_000);
            } else {
                update(bus, u.at, u.mask, u.old & u.mask);
            }
        }
    }
}

impl LinkRegs for Link {
    fn read(&mut self, bus: &mut impl Bus, offset: u32) -> u32 {
        Link::read(self, bus, offset)
    }

    fn write(&mut self, bus: &mut impl Bus, offset: u32, value: u32) {
        Link::write(self, bus, offset, value);
    }
}

/// The steps of `bmllm.wifi_step=0..3`. Each says what it will touch before it
/// does, and all but the supplies is put back.
pub fn run(
    bus: &mut dyn Bus,
    memory: &mut dyn Memory,
    step: u8,
    say: &mut Say<'_>,
) -> Result<(), Error> {
    if step == 0 {
        look(bus, say);
        return Ok(());
    }
    if step > 3 {
        return Err(Error::State("there are steps 0 to 3"));
    }
    let to = if step == 1 { Stage::Link } else { Stage::Bar };
    // Before anything is powered.
    let msi = match step {
        3 => {
            let (start, len) = memory.arena();
            let mut arena = Arena {
                next: start,
                end: start.saturating_add(len),
            };
            let at = arena.take(4096, 4096)?;
            memory.write(at, &[0; 16]);
            Some(at)
        }
        _ => None,
    };
    let mut link = Link::bring(bus, to, say)?;
    let mut result = Ok(());
    if step >= 2 {
        report_mhi(bus, &mut link, say);
    }
    if let Some(at) = msi {
        result = link.master(bus, at, say);
        if result.is_ok() {
            bus.delay_us(100_000);
            let word = memory.read32(at);
            say(format_args!("dma: after 100 ms the MSI word is {word:#x}"));
            result = link.fault(bus);
        }
    }
    say(format_args!(
        "stopping: chip to reset and off, registers put back"
    ));
    link.stop(bus);
    result
}

/// The MHI registers a cold chip answers with, for the log.
fn report_mhi(bus: &mut dyn Bus, link: &mut Link, say: &mut Say<'_>) {
    for (name, at) in [
        ("MHIREGLEN", 0x00),
        ("MHIVER", 0x08),
        ("MHICFG", 0x10),
        ("CHDBOFF", 0x18),
        ("ERDBOFF", 0x20),
        ("BHIOFF", 0x28),
        ("BHIEOFF", 0x2c),
        ("MHICTRL", 0x38),
        ("MHISTATUS", 0x48),
        ("SOC version (0x224)", 0x224),
        ("SOC version (window 0x3c)", 0x01e0_0224),
    ] {
        let value = link.read(bus, at);
        say(format_args!("mhi: {name} {value:#x}"));
    }
    // BHI is where the boot loader says; only a plausible offset is followed.
    let bhi = link.read(bus, 0x28);
    if (0x100..0x1000).contains(&bhi) && bhi.is_multiple_of(4) {
        for (name, at) in [("BHI version", 0x04), ("BHI execution environment", 0x28)] {
            let value = link.read(bus, bhi + at);
            say(format_args!("mhi: {name} {value:#x}"));
        }
    }
}

#[cfg(test)]
mod tests;
