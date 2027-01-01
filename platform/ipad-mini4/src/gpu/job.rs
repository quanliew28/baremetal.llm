//! A compute job: the control stream that starts programs, and the record
//! that hands the stream to the firmware.
//!
//! The words follow Mesa's A8 paths of OrchardLinux (`g5p_cdm.h`, `g9p_cdm.h`,
//! `pvr_arch_g5p_compute.c`, MIT) and the `powervr` driver (see NOTICE).

use super::firmware::{Object, CHANNEL_ENTRIES, CHANNEL_INDEX, CHANNEL_RING, COMPUTE, PROGRAMS};
use super::memory::Memory;

/// Lanes of one task, and the size of a workgroup here.
pub const LANES: u32 = 32;
/// Buffers a program may name.
pub const BUFFERS: usize = 8;

/// A program in the GPU's code, as the compiler described it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Program {
    /// Offset from [`PROGRAMS`].
    pub code: u32,
    pub registers: u32,
    pub lanes: u32,
}

/// Memory that is filled from the start, with the address the GPU has for it.
#[derive(Clone, Copy, Debug)]
pub struct Filler {
    memory: Memory,
    address: u64,
    used: usize,
}

impl Filler {
    pub fn new(memory: Memory, address: u64) -> Self {
        Self {
            memory,
            address,
            used: 0,
        }
    }

    pub fn reset(&mut self, used: usize) {
        self.used = used;
    }

    pub fn used(&self) -> usize {
        self.used
    }

    pub fn put(&mut self, words: &[u32], align: usize) -> Option<u64> {
        let at = self.used.next_multiple_of(align);
        if at + 4 * words.len() > self.memory.len {
            return None;
        }
        self.memory.put_words(at, words);
        self.used = at + 4 * words.len();
        Some(self.address + at as u64)
    }

    pub fn put_code(&mut self, code: &[u8]) -> Option<u64> {
        let at = self.used.next_multiple_of(64);
        if at + code.len() > self.memory.len {
            return None;
        }
        self.memory.put_bytes(at, code);
        self.used = at + code.len();
        Some(self.address + at as u64)
    }
}

// The instructions of the small processor that starts tasks.
const HALT: u32 = 0xD300_0000;
const END: u32 = 1 << 26;
const CONDITION: u32 = 1 << 27;
const COPY: u32 = 0;
const WRITE: u32 = 1;
const START: u32 = 2;
const FENCE: u32 = 5;
const DATA: u32 = 0;
const TEMPS: u32 = 2;
const LAST: u32 = 1 << 31;
const TO_STORE: u32 = 1 << 28;

const fn out(kind: u32, source: u32, space: u32, control: u32, flags: u32) -> u32 {
    0xF000_0000 | flags | control << 16 | (space << 5 | source) << 8 | kind
}

const fn unless_first(target: u32) -> u32 {
    0xC2C0_0000 | target
}

/// The pieces that every job needs once.
#[derive(Clone, Copy, Debug)]
pub struct Tail {
    kick: (u32, u32),
    fence: (u32, u32),
    /// Data and code of a program that only stops.
    halt: u64,
}

/// Data, then code, of a start program; their offsets.
fn start_program(programs: &mut Filler, data: &[u32], code: &[u32]) -> Option<(u32, u32)> {
    let data = programs.put(data, 16)?;
    let code = programs.put(code, 32)?;
    Some(((data - PROGRAMS) as u32, (code - PROGRAMS) as u32))
}

impl Tail {
    pub fn new(programs: &mut Filler) -> Option<Self> {
        // A jump to the end, which starts the next 64 bytes.
        let mut empty = [0xC000u16; 40];
        empty[..3].copy_from_slice(&[0x0100, 0x0140, 0]);
        empty[32] = 0x8000;
        let mut words = [0u32; 20];
        for (word, pair) in words.iter_mut().zip(empty.chunks_exact(2)) {
            *word = u32::from(pair[0]) | u32::from(pair[1]) << 16;
        }
        let empty = (programs.put(&words, 64)? - PROGRAMS) as u32;
        let start = out(START, 0, DATA, 0, END | CONDITION);
        let kick = start_program(
            programs,
            &[empty, 0x10, 0, 0],
            &[unless_first(2), HALT, start, HALT],
        )?;
        let fence = start_program(
            programs,
            &[0; 4],
            &[unless_first(2), HALT, out(FENCE, 0, DATA, 0, 0), HALT],
        )?;
        let halt = programs.put(&[0, 0, 0, 0, HALT], 16)? - PROGRAMS;
        Some(Self {
            kick,
            fence,
            halt: halt << 32 | (halt + 16),
        })
    }
}

/// One start of a program over `groups` workgroups.
#[derive(Clone, Copy, Debug)]
pub struct Dispatch<'a> {
    pub program: Program,
    pub buffers: &'a [u64],
    pub groups: [u32; 3],
}

/// Writes the control stream for `dispatches`, in that order; its address
/// and the address of its last word. `programs` and `data` take what the
/// stream names; they may be used again when the job is done.
pub fn stream(
    programs: &mut Filler,
    data: &mut Filler,
    tail: &Tail,
    dispatches: &[Dispatch<'_>],
    records: &mut Filler,
) -> Option<(u64, u64)> {
    let first = records.put(&[], 64)?;
    for d in dispatches {
        let n = d.buffers.len();
        if n > BUFFERS || d.groups.contains(&0) || d.program.lanes == 0 || d.program.lanes > LANES {
            return None;
        }
        // Where each buffer is, and how many lanes there are, go into the
        // store that the lanes share.
        let mut table = [0u32; 2 * BUFFERS];
        for (pair, buffer) in table.chunks_exact_mut(2).zip(d.buffers) {
            pair.copy_from_slice(&[*buffer as u32, (*buffer >> 32) as u32]);
        }
        let table = data.put(&table[..2 * n], 64)?;
        let lanes = data.put(&[d.program.lanes | d.program.lanes << 16, 0, 0, 0], 64)?;
        let copies = n + 1;
        let (mut bind, mut code) = ([0u32; 3 * (BUFFERS + 1) + 3], [HALT; BUFFERS + 2]);
        for k in 0..copies {
            let last = k + 1 == copies;
            let (from, size) = if last {
                (lanes, 1)
            } else {
                (table + 8 * k as u64, 2)
            };
            bind[2 * k] = from as u32;
            bind[2 * k + 1] = (from >> 32) as u32;
            let control = 2 * copies + k;
            bind[control] = if last { LAST } else { 0 } | TO_STORE | (2 * k as u32) << 13 | size;
            code[k] = out(
                COPY,
                k as u32,
                DATA,
                control as u32,
                if last { END } else { 0 },
            );
        }
        let bind_words = (3 * copies).next_multiple_of(4);
        let bind = start_program(programs, &bind[..bind_words], &code[..copies + 1])?;
        let blocks = d.program.registers.div_ceil(8).max(1);
        let kernel = start_program(
            programs,
            &[
                d.program.code,
                0x10 * blocks,
                LAST | TO_STORE | 2, // 64 bits: the workgroup's x and y.
                LAST,
            ],
            &[
                unless_first(3),
                out(WRITE, 0, TEMPS, 2, 0),
                HALT,
                out(WRITE, 0, TEMPS, 3, 0),
                out(START, 0, DATA, 0, END | CONDITION),
                HALT,
            ],
        )?;
        let store = (2 * n as u32 + 1).div_ceil(16);
        records.put(
            &[
                (bind_words as u32 / 4) << 2 | store << 18,
                bind.0 | 2,
                bind.1,
                0,
                0,
                0,
                8 << 27,
            ],
            4,
        )?;
        let lanes = d.program.lanes;
        // Workgroups of less than a task share one: 8 of them, or as many as fit.
        let together = match lanes {
            LANES => 0,
            1..5 => 8 * lanes,
            _ => LANES / lanes * lanes,
        } & 31;
        records.put(
            &[
                0x100 | (2 * blocks) << 12 | 1 << 18 | 1 << 2 | 2,
                kernel.0,
                kernel.1,
                d.groups[0] - 1,
                d.groups[1] - 1,
                d.groups[2] - 1,
                (lanes - 1) << 18 | together << 27,
            ],
            4,
        )?;
    }
    records.put(
        &[1 << 2, tail.kick.0 | 0xA, tail.kick.1, 0, 0, 0, 8 << 27],
        4,
    )?;
    records.put(&[7, tail.fence.0 | 4, tail.fence.1, 0, 0, 0, 8 << 27], 4)?;
    let last = records.put(&[2 << 30], 4)?;
    Some((first, last))
}

const RECORD: usize = 0x400;
const STEPS: usize = 0x800;
const STAMPS: usize = 0x940;
const DEPENDENCIES: usize = 0x980;
/// Every second job uses the page behind the channel's.
const RECORD_1: usize = 0x1000;
const STEPS_1: usize = 0x1400;
const STEPS_SIZE: usize = 0xC0;
const RECORD_SIZE: usize = 0x298;

/// The number of the last job that is done, and of the last one whose record
/// may be written again.
pub fn done(channel: &Memory) -> (u32, u32) {
    (channel.get32(STAMPS + 4), channel.get32(STAMPS))
}

/// What the firmware does when job `number` is done.
#[cfg(test)]
pub fn end(channel: &Memory, number: u32) {
    channel.put32(STAMPS + 4, number);
    channel.put32(STAMPS, number);
}

/// Two times that the firmware wrote for job `number`, in its counter's
/// ticks.
pub fn times(channel: &Memory, number: u32) -> [u64; 2] {
    let record = if number & 1 == 1 { RECORD_1 } else { RECORD };
    let at = |i| u64::from(channel.get32(record + 0x280 + i));
    [at(0) | at(4) << 32, at(8) | at(12) << 32]
}

/// Writes job `number` (from 1) into the channel, for the address space in
/// `slot`; how far the ring is filled then. `state` is 32 KiB of the GPU's.
pub fn write(
    channel: &Memory,
    number: u32,
    slot: u32,
    tail: &Tail,
    (first, last): (u64, u64),
    state: u64,
) -> u32 {
    let (record, steps) = if number & 1 == 1 {
        (RECORD_1, STEPS_1)
    } else {
        (RECORD, STEPS)
    };
    let stamp = COMPUTE + STAMPS as u32;
    let engine = Object::Channel2.address() + 0x720;
    let before = number - 1;
    let w = COMPUTE + record as u32;
    let list = [
        0x32,
        w + 0x18,
        w + 0x68,
        engine,
        COMPUTE,
        slot,
        before,
        before,
        0,
        w + 0x1F0,
        1,
        0,
        number,
        0x8000_0018,
        w + 0x280,
        w + 0x288,
        w + 0x288,
        number,
        0x101,
        0x004A_000A,
        1,
        1,
        0x18,
        w + 0x280,
        w + 0x288,
        w + 0x28C,
        number,
        0x33,
        engine,
        COMPUTE,
        slot,
        w + 0x1F0,
        1,
        0,
        number,
        stamp + 4,
        number,
        -0x6Ci32 as u32,
        0x4000_0017,
    ];
    let place = channel.part(steps, STEPS_SIZE);
    place.clear();
    place.put_words(0, &list);
    let r = channel.part(record, RECORD_SIZE);
    r.clear();
    r.put32(0, 3);
    r.put32(8, slot);
    r.put32(0xC, COMPUTE + DEPENDENCIES as u32);
    r.put32(0x18, 0x4020_0003);
    r.put64(0x68, state + 0x6020);
    r.put64(0x70, tail.halt);
    r.put64(0x78, first);
    r.put32(0x1E8, COMPUTE + steps as u32);
    r.put32(0x1EC, STEPS_SIZE as u32);
    for i in 0..4 {
        r.put64(0x1F4 + 8 * i, state + 4 * i as u64);
    }
    r.put64(0x214, state + 0x6020);
    r.put64(0x21C, last);
    r.put64(0x224, tail.halt);
    r.put64(0x234, tail.halt);
    r.put64(0x244, tail.halt);
    r.put32(0x24C, 0x0090_0004);
    r.put32(0x260, stamp);
    r.put32(0x264, stamp + 4);
    r.put32(0x268, number);
    r.put32(0x278, number);
    r.put32(0x27C, before);
    let slot = before % CHANNEL_ENTRIES;
    channel.put32(CHANNEL_RING + 4 * slot as usize, w);
    number % CHANNEL_ENTRIES
}

/// Tells how far the ring is filled.
pub fn fill(channel: &Memory, end: u32) {
    channel.put32(CHANNEL_INDEX + 0x40, end);
}

#[cfg(test)]
mod tests {
    use super::super::memory::tests::memory;
    use super::*;

    fn fillers() -> (Filler, Filler, Filler) {
        (
            Filler::new(memory(4096, 0), PROGRAMS),
            Filler::new(memory(4096, 0), 0x1_0000_0000),
            Filler::new(memory(4096, 0), 0x1_0001_0000),
        )
    }

    #[test]
    fn the_stream_has_the_words_that_apples_driver_writes() {
        let (mut programs, mut data, mut records) = fillers();
        let tail = Tail::new(&mut programs).unwrap();
        let program = Program {
            code: 0x1000,
            registers: 6,
            lanes: 32,
        };
        let d = Dispatch {
            program,
            buffers: &[0x1_1234_5678],
            groups: [4, 1, 1],
        };
        let (first, last) = stream(&mut programs, &mut data, &tail, &[d], &mut records).unwrap();
        assert_eq!((first, last), (0x1_0001_0000, 0x1_0001_0070));
        let r = |i: usize| records.memory.get32(4 * i);
        assert_eq!(r(0), 0x0004_0008);
        assert_eq!(r(7), 0x0004_2106);
        assert_eq!((r(10), r(11), r(12), r(13)), (3, 0, 0, 31 << 18));
        assert_eq!((r(14), r(15) & 0xF, r(20)), (4, 0xA, 0x4000_0000));
        assert_eq!((r(21), r(22) & 0xF), (7, 4));
        assert_eq!(r(28), 0x8000_0000);
        let p = |offset: u32| programs.memory.get32(offset as usize);
        let code = r(9);
        assert_eq!(
            [0, 4, 8, 12, 16, 20].map(|i| p(code + i)),
            [
                0xC2C0_0003,
                0xF002_4001,
                HALT,
                0xF003_4001,
                0xFC00_0002,
                HALT
            ]
        );
        let bind = r(1) & !2;
        assert_eq!(p(bind + 16), 0x1000_0002);
        assert_eq!(p(bind + 20), 0x9000_4001);
        assert_eq!(data.memory.get32(0), 0x1234_5678);
        assert_eq!(data.memory.get32(64), 0x0020_0020);
    }

    #[test]
    fn a_job_that_does_not_fit_is_refused() {
        let (mut programs, mut data, mut records) = fillers();
        let tail = Tail::new(&mut programs).unwrap();
        let program = Program {
            code: 0,
            registers: 6,
            lanes: 32,
        };
        let d = Dispatch {
            program,
            buffers: &[1; 3],
            groups: [1, 1, 1],
        };
        let empty = Dispatch {
            groups: [0, 1, 1],
            ..d
        };
        assert!(stream(&mut programs, &mut data, &tail, &[empty], &mut records).is_none());
        assert!(stream(&mut programs, &mut data, &tail, &[d; 100], &mut records).is_none());
    }

    #[test]
    fn two_records_take_turns() {
        let (mut programs, ..) = fillers();
        let tail = Tail::new(&mut programs).unwrap();
        let channel = memory(0x2000, 0);
        assert_eq!(write(&channel, 1, 1, &tail, (0x10, 0x20), 0x1_0000_0000), 1);
        assert_eq!(write(&channel, 2, 1, &tail, (0x10, 0x20), 0x1_0000_0000), 2);
        assert_eq!(channel.get32(0x200), COMPUTE + 0x1000);
        assert_eq!(channel.get32(0x204), COMPUTE + 0x400);
        assert_eq!(channel.get32(0x1000 + 0x268), 1);
        assert_eq!(channel.get32(0x400 + 0x268), 2);
        assert_eq!(channel.get32(0x800 + 4 * 6), 1);
        assert_eq!(write(&channel, 16, 1, &tail, (0, 0), 0), 0);
        assert_eq!(channel.get32(0x200 + 60), COMPUTE + 0x400);
    }
}
