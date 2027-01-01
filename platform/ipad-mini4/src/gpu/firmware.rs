//! What the GPU's firmware finds in memory when it starts: a table of
//! objects, rings to talk to it, its power limits and its timers.
//!
//! Offsets and values follow the `powervr` driver of Orchard Linux for this
//! firmware build (`g4p_b0`; `pvr_apple_s8003.c`, MIT; see NOTICE).

use super::image::Thread;
use super::memory::Memory;

/// The firmware's addresses, as the GPU sees them.
pub const IMAGE: u64 = 0xE1_C000_0000;
pub const SHARED: u64 = 0xE1_C020_0000;
pub const ROOT: u64 = 0xE1_C320_0000;
pub const REGISTERS: u64 = 0xE1_C420_0000;
pub const TIME: u64 = REGISTERS + 0x8000;
pub const RAISE: u64 = REGISTERS + 0xC000;
/// Tables for programs that every address space must have here.
pub const TABLES: u64 = 0x8_0000_0000;
pub const TABLE_OFFSETS: [u64; 4] = [0, 0x4000, 0x8000, 0x1_0000];
pub const TABLE_SIZE: usize = 0x4000;
pub const BORDER_SIZE: usize = 0x800;

pub const ROOT_SIZE: usize = 0x3_6000;
pub const SHARED_SIZE: usize = 0x6_E000;
pub const FENDER_SIZE: u64 = 0x5000;
/// Programs' addresses count from here.
pub const PROGRAMS: u64 = 0x3_0000_0000;

const COMPUTE_CHANNEL: usize = 0x1_8000;
const GEOMETRY_CHANNEL: usize = 0x2_0000;
const FRAGMENT_CHANNEL: usize = 0x2_4000;

pub const FENDER: u64 = 0x2_01E0_0000;
pub const RGX: u64 = 0x2_0100_0000;
pub const AIC: u64 = 0x2_0E10_0000;
/// The interrupt that the firmware raises. Nobody listens to it here.
const INTERRUPT: u32 = 138;

/// The objects, in the order in which they are packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Object {
    Init,
    Channel0,
    Channel1,
    Channel2,
    Policy,
    O4b,
    O4c,
    Platform,
    O4e,
    TagSeen,
    // From here on in the shared memory.
    Control,
    EventIndex,
    LogIndex,
    StatsIndex,
    TraceIndex,
    Events,
    Logs,
    O4f,
    Stats,
    Trace,
    Work0Index,
    Work1Index,
    Work2Index,
    CommandIndex,
    Work0,
    Work1,
    Work2,
    Commands,
    TagHost,
    Roots,
}

const INDEX: usize = 0x30;
const SIZES: [usize; 30] = [
    0x1118,
    0x990,
    0x8E0,
    0x8C0,
    0x1058,
    0x28,
    0x10,
    0x4DC,
    0x84,
    0x20, // root
    0x1528,
    INDEX,
    4 * INDEX,
    INDEX,
    INDEX,
    0x2C00,
    0xB000,
    0x3_6000,
    0x2C00,
    0x2400, // shared
    INDEX,
    INDEX,
    INDEX,
    INDEX,
    0x1400,
    0x1400,
    0x1400,
    0x1400,
    0x20,
    0x40,
];

impl Object {
    const fn shared(self) -> bool {
        self as usize >= Self::Control as usize
    }

    const fn offset(self) -> usize {
        let mut i = if self.shared() {
            Self::Control as usize
        } else {
            0
        };
        let mut at = 0;
        while i < self as usize {
            at = (at + SIZES[i] + 63) & !63;
            i += 1;
        }
        at
    }

    /// The firmware's own 32-bit name for the object's place.
    pub const fn address(self) -> u32 {
        let base = if self.shared() { SHARED } else { ROOT };
        name(base + self.offset() as u64)
    }
}

/// The firmware's own 32-bit name for one of the addresses above.
pub const fn name(address: u64) -> u32 {
    let range = if address >= ROOT && address < ROOT + (16 << 20) {
        0x4000_0000
    } else {
        0xC000_0000
    };
    (address as u32).wrapping_add(0x4000_0000) | range
}

/// What the host and the firmware share.
#[derive(Clone, Copy, Debug)]
pub struct Shared {
    pub root: Memory,
    pub shared: Memory,
    pub tables: [Memory; 4],
}

const YUV: [u32; 30] = [
    0x0000_0000,
    0x0000_2000,
    0x0000_2000,
    0x0000_0000,
    0x2000_0000,
    0x0000_0000,
    0x0000_2543,
    0xE423_3312,
    0xF377_2543,
    0x10F2_E5FD,
    0x408D_2543,
    0xDD65_0000,
    0x0000_2543,
    0xE0FD_395E,
    0xF92D_2543,
    0x099C_EEF2,
    0x4396_2543,
    0xDBE1_0000,
    0x0000_2000,
    0xE991_2CDD,
    0xF4FD_2000,
    0x10EE_E926,
    0x38B4_2000,
    0xE3A6_0000,
    0x0000_2000,
    0xE73B_3189,
    0xFA02_2000,
    0x0A7D_F105,
    0x3B5E_2000,
    0xE251_0000,
];

/// The governor's constants, as iOS sets them.
const POLICY: [(usize, u32); 45] = [
    (0x04, 0x10),
    (0x10, 0x3F80_0000),
    (0x28, 1),
    (0x2C, 1),
    (0x3C, 100),
    (0x40, 0x4294_FC36),
    (0x44, 0x4004_1A37),
    (0x48, 0x4219_BA44),
    (0xE0, 0x4284_9D8B),
    (0x164, 0x3F80_0000),
    (0x168, 0x3FAA_B021),
    (0x16C, 0x3FC8_20C5),
    (0x170, 0x3FE9_D495),
    (0x634, 0x271),
    (0x640, 0x3F7F_2E9F),
    (0x648, 0x3B51_6154),
    (0x650, 0x3CA5_9586),
    (0x65C, 0x452B_A000),
    (0x660, 0x40A9_0FDB),
    (0x668, 0xBDDF_BE5E),
    (0x66C, 0xFFFF_FEFC),
    (0x674, 0x12C),
    (0x67C, 0xABA),
    (0x694, 0x12C),
    (0x72C, 0x5F),
    (0x730, 6),
    (0x734, 1),
    (0x73C, 0x3F4C_CCCD),
    (0x744, 0x3E4C_CCCD),
    (0x740, 0x3F7A_E148),
    (0x748, 0x3CA3_D70A),
    (0x74C, 0x40FC_A970),
    (0x750, 0x3E4A_2121),
    (0x758, 0x42BE_0000),
    (0x75C, 0x416B_53D1),
    (0x760, 0x40DB_53D0),
    (0x764, 0x4006_BCA2),
    (0x76C, 0xC8),
    (0x770, 0x64),
    (0x778, 0x5F),
    (0x790, 0x64),
    (0x7A8, 0x42C8_0000),
    (0x7AC, 300),
    (0x7B4, 0x3F4C_CCCD),
    (0x7B8, 0x3E4C_CCCD),
];
const POLICY_LAST: (usize, u32) = (0x904, 300);

const FLAGS: [(usize, u32); 16] = [
    (0x250, 1),
    (0x254, 1),
    (0x258, 1),
    (0x274, 1),
    (0x278, 1),
    (0x27C, 1),
    (0x280, 24_000),
    (0x284, 0x10),
    (0x290, 1),
    (0x294, 1),
    (0x29C, 1),
    (0x2B4, 0x1F),
    (0x2DC, 1),
    (0x4C8, 0xFFFF),
    (0x4CC, 7),
    (0x4D0, 7),
];

const MHZ: [u32; 7] = [0, 365, 450, 500, 182, 225, 250];
const MILLIVOLTS: [u32; 7] = [600, 871, 896, 912, 871, 896, 912];

impl Shared {
    pub fn object(&self, object: Object) -> Memory {
        let memory = if object.shared() {
            self.shared
        } else {
            self.root
        };
        memory.part(object.offset(), SIZES[object as usize])
    }

    /// The compute channel, with the page behind it.
    pub fn channel(&self) -> Memory {
        self.root.part(COMPUTE_CHANNEL, 0x2000)
    }

    /// Writes everything for a start. `top` is the firmware's page table,
    /// `now` the time counter, `states` the lowest and highest clock state.
    pub fn build(&self, thread: Thread, border: &[u8], top: u64, now: u64, states: (u32, u32)) {
        use Object::*;
        self.root.clear();
        self.shared.clear();
        for table in &self.tables {
            table.clear();
        }
        self.tables[2].put_bytes(0, border);

        let init = self.object(Init);
        let rings = [
            Work0Index,
            Work0,
            Work1Index,
            Work1,
            Work2Index,
            Work2,
            CommandIndex,
            Commands,
            EventIndex,
            Events,
            LogIndex,
            Logs,
            StatsIndex,
            Stats,
            TraceIndex,
            Trace,
        ];
        init.put_words(0, &rings.map(Object::address));
        let objects = [Channel0, Channel1, Channel2, Policy, O4b];
        init.put_words(0x88, &objects.map(Object::address));
        let tail = [O4e, O4c, Platform, TagSeen, O4f];
        init.put_words(0x470, &tail.map(Object::address));
        // No fast memory to fill: the end of the image, and no bytes.
        let end = IMAGE + super::image::SIZE as u64;
        init.put32(0x4A4, (end as u32).wrapping_add(0x4000_0000) | 0x4000_0000);
        init.put64(0x4A8, end);
        for channel in [Channel0, Channel1, Channel2] {
            let at = channel.address();
            self.object(channel).put_words(0, &[0, at, 0, at + 8]);
        }

        let policy = self.object(Policy);
        for (at, value) in POLICY.into_iter().chain([POLICY_LAST]) {
            policy.put32(at, value);
        }
        policy.put64(0x1008, now);

        let control = self.object(Control);
        control.put32(0x28, 1);
        control.put32(0x34, 0x78); // The highest temperature.
        control.put32(0x4A, 1);
        control.put32(0xC66, 1867); // The power it may take, in mW.
        control.put32(0xC6A, 100 * states.0);
        control.put32(0xC6E, 100 * states.1);
        control.put32(0xD0E, TagHost.address());
        control.put32(0xD12, Roots.address());
        control.put32(0xD16, 1);
        self.object(Roots).put64(0, top);

        self.platform(thread);
        self.channels(control_knob());
    }

    fn platform(&self, thread: Thread) {
        let platform = self.object(Object::Platform);
        let bases = [
            0x5_0000_0000,
            0x6_0000_0000,
            0x1_0000_0000,
            0x1_0000_0000,
            PROGRAMS,
            PROGRAMS,
            TABLES + TABLE_OFFSETS[0],
        ];
        for (i, base) in bases.into_iter().enumerate() {
            platform.put64(8 * i, base);
        }
        platform.put_words(0x38, &YUV);
        platform.put64(0x188, TABLES + TABLE_OFFSETS[2]);
        let windows = [
            (FENDER, name(REGISTERS), FENDER_SIZE as u32),
            (AIC + 0x1000, name(TIME), 0x1000),
            (AIC + 0x4000, name(RAISE), 0x1000),
            (RGX, 0, 0x2_0000),
        ];
        for (i, (physical, at, size)) in windows.into_iter().enumerate() {
            platform.put64(0x190 + 16 * i, physical);
            platform.put32(0x198 + 16 * i, at);
            platform.put32(0x19C + 16 * i, size);
        }
        for (at, value) in FLAGS {
            platform.put32(at, value);
        }
        platform.put_words(0x300, &[2, 4, 4]);
        platform.put32(0x30C, 3); // Clock states above 0,
        platform.put32(0x310, 16); // and rows in the table.
        platform.put_words(0x314, &MHZ);
        platform.put_words(0x354, &MILLIVOLTS);
        platform.put_words(0x494, &[4 * (INTERRUPT / 32), 1 << (INTERRUPT % 32), 0x20]);
        platform.put_words(0x4A0, &[thread.entry, thread.stack]);
        platform.put64(0x4A8, TABLES + TABLE_OFFSETS[3]);
        platform.put64(0x4B0, IMAGE);
        platform.put64(0x4B8, 0x7_0000_0000);
        let o4c = self.object(Object::O4c);
        o4c.put64(0, TABLES + TABLE_OFFSETS[1]);
        o4c.put64(8, TABLES + TABLE_OFFSETS[3]);
    }

    fn channels(&self, knob: u32) {
        channel(&self.channel(), name(ROOT + COMPUTE_CHANNEL as u64), 0x900);
        for (offset, object) in [
            (GEOMETRY_CHANNEL, Object::Channel0),
            (FRAGMENT_CHANNEL, Object::Channel1),
        ] {
            // Not used, but the firmware knows them.
            let (p, at) = (self.root.part(offset, 0x3000), name(ROOT + offset as u64));
            channel(&p, at, 0x1800);
            p.part(0, 0x80).clear();
            p.put_words(0, &[at + 0x2000, at + 0x2060, knob, 2, 0xFF00_0000]);
            p.put32(0x18, u32::MAX);
            p.put32(0x2C, object.address());
            p.put32(0x34, object.address() + 8);
            p.put32(0x4C, 0x21);
            p.put32(0x54, 0x640);
            p.part(CHANNEL_INDEX, 0x60).clear();
            p.put32(0x2050, 0x144);
        }
    }
}

fn control_knob() -> u32 {
    Object::Control.address() + 0xC
}

pub const COMPUTE: u32 = name(ROOT + COMPUTE_CHANNEL as u64);
pub const CHANNEL_INDEX: usize = 0x100;
pub const CHANNEL_RING: usize = 0x200;
pub const CHANNEL_ENTRIES: u32 = 16;

fn channel(p: &Memory, at: u32, queue: usize) {
    // The dependencies follow 0x80 or 0x100 behind the time queue.
    let after = if queue == 0x900 { 0x980 } else { 0x1900 };
    let time = at + queue as u32;
    p.put_words(
        0,
        &[at + CHANNEL_INDEX as u32, at + CHANNEL_RING as u32, time, 4],
    );
    p.put32(0x18, u32::MAX);
    p.put32(CHANNEL_INDEX + 0x50, CHANNEL_ENTRIES);
    p.put32(queue + 4, time);
    p.put64(after + 0x30, 1);
    p.put64(after + 0x48, u64::MAX);
    p.put32(after + 0x50, u32::MAX);
    for i in 0..32 {
        p.put32(after + 0x78 + 0x10 * i, 0xF);
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::memory::tests::memory;
    use super::*;

    pub fn shared() -> Shared {
        Shared {
            root: memory(ROOT_SIZE, 0),
            shared: memory(SHARED_SIZE, 0),
            tables: core::array::from_fn(|_| memory(TABLE_SIZE, 0)),
        }
    }

    #[test]
    fn objects_do_not_overlap_the_channels() {
        assert_eq!(Object::Channel0.offset(), 0x1140);
        assert!(Object::TagSeen.offset() + 0x20 <= COMPUTE_CHANNEL);
        assert_eq!(Object::Control.offset(), 0);
        assert_eq!(Object::EventIndex.offset(), 0x1540);
        assert!(Object::Roots.offset() + 0x40 <= 0x6_0000);
    }

    #[test]
    fn names_depend_on_the_memory() {
        assert_eq!(name(ROOT), 0x4320_0000);
        assert_eq!(name(ROOT + 0x1_8200), 0x4321_8200);
        assert_eq!(name(SHARED), 0xC020_0000);
        assert_eq!(name(IMAGE), 0xC000_0000);
        // Behind the root memory, but within its 16 MiB.
        assert_eq!(name(REGISTERS), 0xC420_0000);
    }

    #[test]
    fn the_first_object_names_the_others() {
        let s = shared();
        let thread = Thread {
            entry: 0x11,
            stack: 0x22,
        };
        s.build(thread, &[9; BORDER_SIZE], 0x8_1234_5000, 77, (1, 3));
        let init = s.object(Object::Init);
        assert_eq!(init.get32(0x18), Object::CommandIndex.address());
        assert_eq!(init.get32(0x88 + 12), Object::Policy.address());
        assert_eq!(init.get32(0x4A4), 0x4002_4000);
        assert_eq!((init.get32(0x4A8), init.get32(0x4AC)), (0xC002_4000, 0xE1));
        let platform = s.object(Object::Platform);
        assert_eq!(
            (platform.get32(0x494), platform.get32(0x498)),
            (0x10, 0x400)
        );
        assert_eq!((platform.get32(0x4A0), platform.get32(0x4A4)), (0x11, 0x22));
        assert_eq!((platform.get32(0x30), platform.get32(0x34)), (0, 8));
        let control = s.object(Object::Control);
        assert_eq!((control.get32(0xC6A), control.get32(0xC6E)), (100, 300));
        assert_eq!(s.object(Object::Roots).get32(0), 0x1234_5000);
        assert_eq!(s.object(Object::Policy).get32(0x904), 300);
        assert_eq!(s.tables[2].get32(0x7FC), 0x0909_0909);
        let channel = s.channel();
        assert_eq!(channel.get32(0), COMPUTE + 0x100);
        assert_eq!(channel.get32(8), COMPUTE + 0x900);
        assert_eq!(channel.get32(0x150), 16);
        assert_eq!(channel.get32(0x980 + 0x70 + 0x1F0 + 8), 0xF);
    }
}
