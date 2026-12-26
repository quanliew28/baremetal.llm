//! A made-up phone: registers with just enough behaviour, the I2C slaves at
//! the pins' level, and a write master that goes through the SMMU tables.

use std::collections::{BTreeMap, BTreeSet};
use std::vec::Vec;

use crate::hw::{reg, Block, Hw, Reg};
use crate::mem::{Memory, BUFFER_BYTES};
use crate::sensor::{Sensor, Supply};

const OFF: u32 = 1 << 31;
pub const PHYS: u64 = 0x9_0000_0000;
/// Time a frame takes.
const FRAME_US: u64 = 33_000;

pub struct Buffer(pub Vec<u8>);

impl Buffer {
    pub fn new() -> Self {
        Self(std::vec![0; BUFFER_BYTES as usize])
    }
}

impl Memory for Buffer {
    fn phys(&self) -> u64 {
        PHYS
    }
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn write(&mut self, at: u64, data: &[u8]) {
        self.0[at as usize..at as usize + data.len()].copy_from_slice(data);
    }
    fn read(&mut self, at: u64, into: &mut [u8]) {
        into.copy_from_slice(&self.0[at as usize..at as usize + into.len()]);
    }
    fn flush(&mut self, _: u64, _: u64) {}
}

/// A device with 16-bit register addresses.
#[derive(Default)]
pub struct Device {
    pub regs: BTreeMap<u16, u8>,
    pub writes: Vec<(u16, Vec<u8>)>,
}

#[derive(Default)]
struct Wire {
    sda: bool,
    scl: bool,
    /// The slave holds the data line down.
    pull: bool,
    bits: u8,
    count: u8,
    bytes: Vec<u8>,
    address: Option<u8>,
    pointer: u16,
    reading: bool,
    out: u8,
    /// The byte just taken was the address.
    addressing: bool,
    active: bool,
}

pub struct Sim {
    pub regs: BTreeMap<Reg, u32>,
    pub devices: BTreeMap<u8, Device>,
    wires: BTreeMap<u8, Wire>,
    pub sensor: Sensor,
    pub rails: BTreeSet<&'static str>,
    pub marked: bool,
    pub votes: Vec<std::string::String>,
    now: u64,
    frame_due: Option<u64>,
    latched: u32,
    pub frames: u32,
    /// What the write master writes: a frame's bytes.
    pub picture: Vec<u8>,
    /// Bytes the write master writes past a frame.
    pub spill: usize,
    /// Writes to this register do nothing.
    pub stuck: Option<Reg>,
    pub written: BTreeSet<Reg>,
    pub refuse_rail: bool,
    /// An LDO somebody else switched on.
    pub foreign_ldo: Option<u8>,
    pub refuse_level: bool,
    pub over_current: bool,
    /// The sensor stops answering after this many transfers.
    pub sensor_dies_after: Option<u32>,
    transfers: u32,
    current_bus: u8,
    pub no_frames: bool,
    /// Every time something is powered, the mark was on.
    pub unmarked_power: bool,
    pub memory: Buffer,
}

fn tlmm_pin(n: u8) -> Reg {
    crate::i2c::pin(n)
}

impl Sim {
    pub fn new(sensor: Sensor) -> Self {
        let d = sensor.desc();
        let mut s = Sim {
            regs: BTreeMap::new(),
            devices: BTreeMap::new(),
            wires: BTreeMap::new(),
            sensor,
            rails: BTreeSet::new(),
            marked: false,
            votes: Vec::new(),
            now: 0,
            frame_due: None,
            latched: 0,
            frames: 0,
            picture: Vec::new(),
            spill: 100,
            stuck: None,
            written: BTreeSet::new(),
            refuse_rail: false,
            foreign_ldo: None,
            refuse_level: false,
            over_current: false,
            sensor_dies_after: None,
            transfers: 0,
            current_bus: 0,
            no_frames: false,
            unmarked_power: false,
            memory: Buffer(Vec::new()),
        };
        s.regs.insert(reg(Block::Camcc, 0xc144), 1);
        // Unmatched streams fault; 32 match entries, one in use; 64 contexts.
        s.set(Block::Smmu, 0x000, 1 << 10);
        s.set(Block::Smmu, 0x020, 32);
        s.set(Block::Smmu, 0x024, 6 << 28 | 64);
        s.set(Block::Smmu, 0x800, 1 << 31 | 0x20);
        s.set(Block::Smmu, 0xc00, 0);
        // The PM8008 held in reset, its reset pin an input.
        s.regs.insert(tlmm_pin(77), 1);
        let mut chip = Device::default();
        chip.regs.insert(0x0100, 0x01);
        s.devices.insert(0x08, chip);
        s.devices.insert(0x09, Device::default());
        let mut part = Device::default();
        let [hi, lo] = d.id.to_be_bytes();
        part.regs.insert(d.id_at, hi);
        part.regs.insert(d.id_at + 1, lo);
        s.devices.insert(d.slave, part);
        s
    }

    fn set(&mut self, block: Block, offset: u32, value: u32) {
        self.regs.insert(reg(block, offset), value);
    }

    fn get(&self, at: Reg) -> u32 {
        self.regs.get(&at).copied().unwrap_or(0)
    }

    /// Everything that must be as it was after a step.
    pub fn state(&self) -> BTreeMap<Reg, u32> {
        let mut out = BTreeMap::new();
        for (&at, &v) in &self.regs {
            let mask = match at.block {
                Block::TlmmSouth | Block::TlmmNorth => {
                    if at.offset % 0x1000 == 0 {
                        0x3ff
                    } else {
                        2
                    }
                }
                Block::Gcc => 1,
                Block::Camcc => match at.offset {
                    0x00 => 1 | 1 << 2,
                    0x0c => 7,
                    0x38 => 1,
                    0xc144 => 1,
                    0x04..=0x40 => 0,
                    o if self.is_branch(o) => 1,
                    // RCGs.
                    _ => 0x371f,
                },
                Block::Smmu => match at.offset {
                    0x800..=0xfff => !0,
                    o if o >= 0x8_0000 && o % 0x1000 == 0 => 1,
                    _ => 0,
                },
                _ => 0,
            };
            if v & mask != 0 {
                out.insert(at, v & mask);
            }
        }
        out
    }

    fn is_branch(&self, o: u32) -> bool {
        let phy = (0x6000..0x6100).contains(&o) && matches!(o % 0x20, 0x18 | 0x1c);
        phy || matches!(
            o,
            0x5018
                | 0x5034
                | 0x5050
                | 0x506c
                | 0xc0f4
                | 0xc040
                | 0xc018
                | 0xc034
                | 0xc03c
                | 0xc11c
                | 0xc114
                | 0xc044
        )
    }

    fn ldo_enabled(&self, n: u8) -> bool {
        let at = 0x4000 + 0x100 * u16::from(n - 1) + 0x46;
        self.devices[&9]
            .regs
            .get(&at)
            .is_some_and(|v| v & 0x80 != 0)
    }

    fn supplied(&self, supply: Supply) -> bool {
        match supply {
            Supply::None => true,
            Supply::Pm8008(n, _) => self.ldo_enabled(n),
            Supply::Rpmh { name, .. } => self.rails.contains(name),
        }
    }

    pub fn sensor_powered(&self) -> bool {
        let d = self.sensor.desc();
        let mclk = self.get(reg(Block::Camcc, 0x5018 + 0x1c * u32::from(d.mclk)));
        self.get(crate::i2c::pin_io(d.reset)) & 2 != 0
            && mclk & 1 != 0
            && [d.vana, d.vdig, d.vio, d.custom1]
                .into_iter()
                .all(|s| self.supplied(s))
    }

    /// Any supply of the sensor on.
    pub fn anything_powered(&self) -> bool {
        !self.rails.is_empty() || (1..=7).any(|n| self.ldo_enabled(n))
    }

    fn output(&self, n: u8) -> bool {
        let cfg = self.get(tlmm_pin(n));
        // An output drives its value, an input is pulled up.
        cfg & 1 << 9 == 0 || self.get(crate::i2c::pin_io(n)) & 2 != 0
    }

    fn level(&self, n: u8) -> bool {
        self.output(n) && !self.wires.get(&n).is_some_and(|w| w.pull)
    }

    /// Feeds a change of a bus into its slave.
    fn i2c(&mut self, sda_pin: u8, scl_pin: u8) {
        let (sda, scl) = (self.output(sda_pin), self.output(scl_pin));
        let mut w = self.wires.remove(&sda_pin).unwrap_or(Wire {
            sda: true,
            scl: true,
            ..Wire::default()
        });
        if w.scl && scl && w.sda && !sda && !w.pull {
            (w.active, w.count, w.bits, w.address, w.reading) = (true, 0, 0, None, false);
            w.bytes.clear();
        } else if w.scl && scl && !w.sda && sda {
            if w.active && !w.reading {
                self.finish(&mut w);
            }
            (w.active, w.pull) = (false, false);
        } else if w.active && !w.scl && scl {
            // Data is taken on the rising edge.
            if w.count < 8 && !w.reading {
                w.bits = w.bits << 1 | u8::from(sda);
            }
            if w.reading && !w.addressing && w.count == 8 && sda {
                w.active = false;
            }
            w.count += 1;
        } else if w.active && w.scl && !scl {
            if w.count == 8 {
                if w.reading {
                    w.pull = false;
                } else {
                    w.addressing = w.address.is_none();
                    w.pull = self.byte(&mut w);
                }
            } else if w.count >= 9 {
                w.count = 0;
                w.addressing = false;
                w.pull = false;
                w.bits = 0;
                if w.reading {
                    let a = w.address.unwrap_or(0);
                    w.out = self.devices[&a].regs.get(&w.pointer).copied().unwrap_or(0);
                    w.pointer = w.pointer.wrapping_add(1);
                    w.pull = w.out & 0x80 == 0;
                }
            } else if w.reading && w.count > 0 {
                w.pull = w.out & (0x80 >> w.count) == 0;
            }
        }
        (w.sda, w.scl) = (sda, scl);
        self.wires.insert(sda_pin, w);
    }

    fn answers(&mut self, address: u8, bus: u8) -> bool {
        let d = self.sensor.desc();
        if bus == 48 {
            return address == 0x08 || address == 0x09;
        }
        if address != d.slave || bus != d.sda || !self.sensor_powered() {
            return false;
        }
        self.transfers += 1;
        self.sensor_dies_after.is_none_or(|n| self.transfers <= n)
    }

    /// A whole byte has arrived; whether it is acknowledged.
    fn byte(&mut self, w: &mut Wire) -> bool {
        let byte = w.bits;
        let Some(_) = w.address else {
            if !self.answers(byte >> 1, self.current_bus) {
                w.active = false;
                return false;
            }
            w.address = Some(byte >> 1);
            w.reading = byte & 1 != 0;
            return true;
        };
        w.bytes.push(byte);
        if w.bytes.len() == 2 {
            w.pointer = u16::from_be_bytes([w.bytes[0], w.bytes[1]]);
        }
        true
    }

    fn finish(&mut self, w: &mut Wire) {
        let Some(address) = w.address else { return };
        if w.bytes.len() > 2 {
            let data = w.bytes[2..].to_vec();
            let pm_ldo = address == 9;
            let device = self.devices.get_mut(&address).expect("addressed");
            for (i, &b) in data.iter().enumerate() {
                device.regs.insert(w.pointer + i as u16, b);
            }
            device.writes.push((w.pointer, data.clone()));
            if pm_ldo && w.pointer & 0xff == 0x46 {
                let status = if data[0] & 0x80 == 0 {
                    0
                } else if self.over_current {
                    0xa3
                } else {
                    0x83
                };
                device.regs.insert((w.pointer & 0xff00) + 0x08, status);
                if data[0] & 0x80 != 0 && !self.marked {
                    self.unmarked_power = true;
                }
            }
        }
    }

    /// Where the device's address leads, through the SMMU as programmed.
    fn translate(&self, iova: u64) -> Option<u64> {
        let smr_n = (0..32).find(|n| {
            let smr = self.get(reg(Block::Smmu, 0x800 + 4 * n));
            let (id, mask) = (smr & 0x7fff, smr >> 16 & 0x7fff);
            smr & 1 << 31 != 0 && (id ^ 0x800) & !mask == 0
        })?;
        let cb = self.get(reg(Block::Smmu, 0xc00 + 4 * smr_n)) & 0xff;
        let base = (128 + cb) * 0x1000;
        if self.get(reg(Block::Smmu, base)) & 1 == 0 {
            return None;
        }
        let ttbr = u64::from(self.get(reg(Block::Smmu, base + 0x20)))
            | u64::from(self.get(reg(Block::Smmu, base + 0x24))) << 32;
        let mut table = ttbr & 0x0000_ffff_ffff_f000;
        for shift in [30, 21, 12] {
            let at = (table - PHYS + (iova >> shift & 0x1ff) * 8) as usize;
            let entry = u64::from_le_bytes(self.memory.0[at..at + 8].try_into().ok()?);
            if entry & 1 == 0 {
                return None;
            }
            table = entry & 0x0000_00ff_ffff_f000;
        }
        Some(table + (iova & 0xfff))
    }

    fn streaming(&self) -> bool {
        if self.no_frames || self.get(reg(Block::Ife, 0x1c00)) & 1 == 0 {
            return false;
        }
        let pattern = self.get(reg(Block::Csid, 0x600)) != 0;
        let d = self.sensor.desc();
        let part = self.devices[&d.slave]
            .regs
            .get(&0x0100)
            .is_some_and(|&v| v == 1);
        pattern || (part && self.sensor_powered())
    }

    /// Writes one frame where the write master was told to before it began.
    fn frame(&mut self) {
        let len = self.picture.len() + self.spill;
        let mut page = 0;
        for i in 0..len {
            let iova = u64::from(self.latched) + i as u64;
            if i == 0 || iova.is_multiple_of(4096) {
                let Some(pa) = self.translate(iova) else {
                    self.set(Block::Smmu, 0x8_0000 + 0x58, 2);
                    break;
                };
                page = (pa - PHYS) as usize - (iova % 4096) as usize;
            }
            let byte = self.picture.get(i).copied().unwrap_or(0x11);
            self.memory.0[page + (iova % 4096) as usize] = byte;
        }
        self.frames += 1;
        let status = reg(Block::Ife, 0x1a28);
        self.regs.insert(status, self.get(status) | 1 << 4);
        self.latched = self.get(reg(Block::Ife, 0x1c04));
    }
}

impl Hw for Sim {
    fn read(&mut self, at: Reg) -> u32 {
        let v = self.get(at);
        match at.block {
            Block::TlmmSouth | Block::TlmmNorth if at.offset % 0x1000 == 4 => {
                let n = (at.offset / 0x1000) as u8;
                (v & !1) | u32::from(self.level(n))
            }
            Block::Gcc => (v & 1) | if v & 1 == 0 { OFF } else { 0 },
            Block::Camcc if self.is_branch(at.offset) => (v & 1) | if v & 1 == 0 { OFF } else { 0 },
            Block::Camcc if at.offset == 0xc144 => (v & !OFF) | if v & 1 == 0 { OFF } else { 0 },
            Block::Camcc if at.offset == 0 => {
                let run = self.get(reg(Block::Camcc, 0x38)) == 1 && v & 1 << 2 != 0;
                (v & !OFF) | if run { OFF } else { 0 }
            }
            _ => v,
        }
    }

    fn write(&mut self, at: Reg, value: u32) {
        let block = at.block;
        if matches!(block, Block::Camcc) {
            assert_eq!(
                self.get(reg(Block::Gcc, 0xb008)) & 1,
                1,
                "camcc without its clock"
            );
        }
        if matches!(block, Block::Csid | Block::Ife | Block::Csiphy(_)) {
            for o in [0xc018, 0xc034, 0xc0f4] {
                assert_eq!(
                    self.get(reg(Block::Camcc, o)) & 1,
                    1,
                    "block without its clock"
                );
            }
        }
        self.written.insert(at);
        if self.stuck == Some(at) {
            return;
        }
        let mut value = value;
        match (block, at.offset) {
            // Fault status: ones clear.
            (Block::Smmu, o) if o >= 0x8_0000 && o % 0x1000 == 0x58 => {
                value = self.get(at) & !value;
            }
            (Block::Camcc, o)
                if o % 4 == 0
                    && matches!(
                        o,
                        0x5000
                            | 0x501c
                            | 0x5038
                            | 0x5054
                            | 0x7058
                            | 0xc0f8
                            | 0xa068
                            | 0xc01c
                            | 0xc000
                            | 0x6000
                            | 0x6020
                            | 0x6040
                            | 0x6060
                            | 0x6080
                    ) =>
            {
                value &= !1;
            }
            (Block::Csid, 0x010) => {
                self.set(Block::Csid, 0x070, 1);
                // The registers' reset.
                if value & 1 != 0 {
                    self.set(Block::Csid, 0x074, 0);
                    self.set(Block::Csid, 0x078, 0);
                }
            }
            // The command takes the clear register, whatever wrote it last.
            (Block::Csid, 0x080) if value & 1 != 0 => {
                let s = self.get(reg(Block::Csid, 0x070)) & !self.get(reg(Block::Csid, 0x078));
                self.set(Block::Csid, 0x070, s);
            }
            (Block::Ife, 0x000c) => {
                self.set(Block::Ife, 0x0040, 1 << 17);
                self.set(Block::Ife, 0x1c00, 0);
            }
            (Block::Ife, 0x0034) => {
                let s = self.get(reg(Block::Ife, 0x0040)) & !value;
                self.set(Block::Ife, 0x0040, s);
            }
            (Block::Ife, 0x1a20) => {
                let s = self.get(reg(Block::Ife, 0x1a28)) & !value;
                self.set(Block::Ife, 0x1a28, s);
            }
            (Block::Ife, 0x1c00) if value & 1 != 0 => {
                self.latched = self.get(reg(Block::Ife, 0x1c04));
            }
            _ => {}
        }
        self.regs.insert(at, value);
        if matches!(block, Block::TlmmNorth | Block::TlmmSouth) {
            let n = (at.offset / 0x1000) as u8;
            let d = self.sensor.desc();
            for (sda, scl) in [(48, 49), (d.sda, d.scl)] {
                if n == sda || n == scl {
                    self.current_bus = sda;
                    self.i2c(sda, scl);
                }
            }
        }
    }

    fn delay_us(&mut self, us: u32) {
        self.now += u64::from(us);
        if !self.streaming() {
            self.frame_due = None;
            return;
        }
        let due = *self.frame_due.get_or_insert(self.now + FRAME_US);
        if self.now >= due {
            self.frame();
            self.frame_due = Some(due + FRAME_US);
        }
    }

    fn level_nom(&mut self, resource: &str) -> bool {
        self.votes.push(resource.into());
        !self.refuse_level
    }

    fn rail(&mut self, resource: &str, mv: u32, on: bool) -> bool {
        let name = match (resource, mv) {
            ("ldoc2", 1200) => "ldoc2",
            ("ldoc3", 1200) => "ldoc3",
            ("ldoc5", 1800) => "ldoc5",
            _ => panic!("a rail or voltage the device tree does not give: {resource} {mv}"),
        };
        if !on {
            assert_ne!(name, "ldoc2", "the display's rail voted off");
            self.rails.remove(name);
            return true;
        }
        if self.refuse_rail {
            return false;
        }
        self.unmarked_power |= !self.marked;
        self.rails.insert(name);
        true
    }

    fn mark(&mut self, on: bool) {
        assert!(
            on || !self.anything_powered_but_kept(),
            "unmarked while powered"
        );
        self.marked = on;
    }
}

impl Sim {
    fn anything_powered_but_kept(&self) -> bool {
        self.rails.iter().any(|&r| r != "ldoc2")
            || (1..=7).any(|n| self.foreign_ldo != Some(n) && self.ldo_enabled(n))
    }
}
