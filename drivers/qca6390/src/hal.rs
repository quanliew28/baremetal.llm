// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported from Linux 6.12 drivers/net/wireless/ath/ath11k (hal.c, pcic.c)
// Copyright (c) 2018-2021 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Changes Copyright 2026 The baremetal.llm contributors.

//! The chip's shared rings (SRNG), for copy engines and data alike.
//!
//! A ring is memory of the arena plus a head and a tail counted in words. In a
//! source ring the host fills entries and moves the head; the chip moves the
//! tail. In a destination ring the chip fills and moves the head; the host moves
//! the tail. The chip writes its pointer into memory; the host writes its own to
//! a shadow register, or to memory for the rings the firmware sets up.
//!
//! Ownership: an entry from [`Ring::next_to_fill`] is the host's until
//! [`Ring::publish`], then the chip's; an entry from [`Ring::next_done`] is the
//! host's until the next `publish`.

pub mod table;

use alloc::vec::Vec;

use crate::{Arena, Error, Memory};
pub use table::{Direction, RingType};

/// The chip's registers by BAR offset, the register window handled inside.
pub trait Regs {
    fn read(&mut self, offset: u32) -> u32;
    fn write(&mut self, offset: u32, value: u32);
    /// Keeps the chip out of its sleep states until [`Regs::sleep`]; needed
    /// before registers at [`ALWAYS_AWAKE`] and above. `false`: it did not wake.
    fn wake(&mut self) -> bool {
        true
    }
    fn sleep(&mut self) {}
}

/// Registers below this offset may be used while the chip sleeps.
pub const ALWAYS_AWAKE: u32 = 0xfe0;

/// Ring bases are multiples of this.
const BASE_ALIGN: u32 = 8;

/// What the rings share: the arrays of pointers and a word that takes the
/// chip's message-signalled interrupts, which nothing reads.
#[derive(Debug)]
pub struct Hal {
    /// Pointers the chip writes, one word a ring id.
    chip: u32,
    /// Pointers the host writes for firmware rings, one word a ring.
    host: u32,
    msi: u32,
    shadow: Vec<u32>,
}

impl Hal {
    pub fn new(memory: &mut impl Memory, arena: &mut Arena) -> Result<Hal, Error> {
        let chip = zeroed(memory, arena, table::RING_IDS * 4)?;
        let host = zeroed(memory, arena, table::LMAC_RINGS * 4)?;
        let msi = zeroed(memory, arena, 4)?;
        Ok(Hal {
            chip,
            host,
            msi,
            shadow: table::shadow_targets(),
        })
    }

    /// What to tell the firmware: see [`table::shadow_targets`].
    pub fn shadow_targets(&self) -> &[u32] {
        &self.shadow
    }

    /// Where a ring's message-signalled interrupts are written.
    pub fn msi_address(&self) -> u32 {
        self.msi
    }

    pub fn write(&self, regs: &mut impl Regs, offset: u32, value: u32) -> Result<(), Error> {
        awake(regs, offset, |regs| regs.write(offset, value))
    }

    pub fn read(&self, regs: &mut impl Regs, offset: u32) -> Result<u32, Error> {
        awake(regs, offset, |regs| regs.read(offset))
    }
}

fn awake<R: Regs, T>(
    regs: &mut R,
    offset: u32,
    access: impl FnOnce(&mut R) -> T,
) -> Result<T, Error> {
    if offset < ALWAYS_AWAKE {
        return Ok(access(regs));
    }
    if !regs.wake() {
        return Err(Error::Timeout("chip wake"));
    }
    let out = access(regs);
    regs.sleep();
    Ok(out)
}

fn zeroed(memory: &mut impl Memory, arena: &mut Arena, len: u32) -> Result<u32, Error> {
    let at = arena.take(len, BASE_ALIGN)?;
    let zero = [0u8; 256];
    let mut done = 0;
    while done < len {
        let part = (len - done).min(256);
        memory.write(at + done, zero.get(..part as usize).unwrap_or(&zero));
        done += part;
    }
    Ok(at)
}

/// How one ring is made.
#[derive(Clone, Copy, Debug)]
pub struct Setup {
    pub kind: RingType,
    pub num: u8,
    /// Which MAC, for firmware (`lmac`) rings.
    pub mac: u8,
    pub entries: u32,
    /// Message-signalled interrupt data, if the ring is to raise one.
    pub msi: Option<u32>,
    pub timer_us: u32,
    /// Entries for an interrupt.
    pub batch: u32,
    /// Source rings: interrupt when fewer entries than this are left.
    pub low_threshold: Option<u32>,
    /// Copy-engine destination rings: the largest buffer.
    pub max_buffer: u32,
}

impl Setup {
    pub fn new(kind: RingType, num: u8, entries: u32) -> Setup {
        Setup {
            kind,
            num,
            mac: 0,
            entries,
            msi: None,
            timer_us: 0,
            batch: 0,
            low_threshold: None,
            max_buffer: 0,
        }
    }
}

/// One entry of a ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    /// Which entry, `0..entries`: the host keeps its buffers by this.
    pub index: u32,
    /// The entry's address in the arena.
    pub at: u32,
}

#[derive(Debug)]
pub struct Ring {
    direction: Direction,
    id: u8,
    base: u32,
    /// Words in an entry, and in the ring.
    entry: u32,
    size: u32,
    /// The host's pointer: head of a source ring, tail of a destination ring.
    mine: u32,
    /// Source rings: up to where consumed entries were reported.
    reaped: u32,
    /// Where the chip writes its pointer.
    theirs: u32,
    publish: Publish,
    /// For the firmware rings, the host's own word.
    host_word: u32,
}

#[derive(Clone, Copy, Debug)]
enum Publish {
    Register(u32),
    Memory(u32),
}

impl Ring {
    pub fn setup(
        hal: &Hal,
        regs: &mut impl Regs,
        memory: &mut impl Memory,
        arena: &mut Arena,
        setup: Setup,
    ) -> Result<Ring, Error> {
        let info = table::info(setup.kind);
        if setup.num >= info.rings || setup.mac >= table::MACS || (!info.lmac && setup.mac != 0) {
            return Err(Error::State("no such ring"));
        }
        let size = setup
            .entries
            .checked_mul(info.entry)
            .filter(|&s| setup.entries > 1 && s <= info.max_words)
            .ok_or(Error::State("ring size"))?;
        let id = info.first_id + setup.num + setup.mac * table::IDS_PER_MAC;
        let base = zeroed(memory, arena, size * 4)?;
        let theirs = hal.chip + u32::from(id) * 4;
        memory.write32(theirs, 0);
        let (host_word, publish) = if info.lmac {
            let word = hal.host + u32::from(id - table::FIRST_LMAC_ID) * 4;
            memory.write32(word, 0);
            (word, Publish::Memory(word))
        } else {
            let (_, pointers) =
                table::registers(setup.kind, setup.num).ok_or(Error::State("no such ring"))?;
            let tail = info.direction == Direction::Destination;
            let target = pointers + if tail { 4 } else { 0 };
            let n = hal
                .shadow
                .iter()
                .position(|&t| t == target)
                .ok_or(Error::State("ring without shadow register"))?;
            (0, Publish::Register(table::shadow(n as u32)))
        };
        let ring = Ring {
            direction: info.direction,
            id,
            base,
            entry: info.entry,
            size,
            mine: 0,
            reaped: 0,
            theirs,
            publish,
            host_word,
        };
        if !info.lmac {
            ring.program(hal, regs, &setup)?;
        }
        Ok(ring)
    }

    fn program(&self, hal: &Hal, regs: &mut impl Regs, setup: &Setup) -> Result<(), Error> {
        let (r0, r2) =
            table::registers(setup.kind, setup.num).ok_or(Error::State("no such ring"))?;
        let mut write = |offset: u32, value: u32| hal.write(regs, offset, value);
        let source = self.direction == Direction::Source;
        if let Some(data) = setup.msi {
            write(r0 + 0x48, hal.msi)?;
            write(r0 + 0x4c, 1 << 8)?;
            write(r0 + 0x50, data)?;
        }
        write(r0, self.base)?;
        write(r0 + 4, self.size << 8)?;
        let batch = (setup.batch.saturating_mul(self.entry)).min(0x7fff);
        if source {
            write(r0 + 8, self.entry)?;
            write(r0 + 0x30, (setup.timer_us.min(0xffff) << 16) | batch)?;
            let low = setup
                .low_threshold
                .map_or(0, |n| n.saturating_mul(self.entry).min(0xffff));
            write(r0 + 0x34, low)?;
            if setup.kind != RingType::WbmIdleLink {
                write(r0 + 0x1c, self.theirs)?;
                write(r0 + 0x20, 0)?;
            }
        } else {
            write(r0 + 8, (u32::from(self.id) << 8) | self.entry)?;
            write(r0 + 0x24, ((setup.timer_us >> 3).min(0xffff) << 16) | batch)?;
            write(r0 + 0x14, self.theirs)?;
            write(r0 + 0x18, 0)?;
        }
        write(r2, 0)?;
        write(r2 + 4, 0)?;
        // Source rings count no loops; both are enabled by bit 6.
        write(r0 + 0x10, if source { 0x42 } else { 0x40 })?;
        if setup.kind == RingType::CeDst {
            let ctrl = r0 + 0xb0;
            let old = hal.read(regs, ctrl)?;
            hal.write(regs, ctrl, (old & !0xffff) | setup.max_buffer.min(0xffff))?;
        }
        Ok(())
    }

    pub fn id(&self) -> u8 {
        self.id
    }

    pub fn base(&self) -> u32 {
        self.base
    }

    pub fn entries(&self) -> u32 {
        self.size / self.entry
    }

    pub fn entry_bytes(&self) -> u32 {
        self.entry * 4
    }

    /// Where the head and tail of a firmware ring are kept, for HTT: `(head,
    /// tail)`.
    pub fn pointer_addresses(&self) -> (u32, u32) {
        match self.direction {
            Direction::Source => (self.host_word, self.theirs),
            Direction::Destination => (self.theirs, self.host_word),
        }
    }

    fn slot(&self, words: u32) -> Slot {
        Slot {
            index: words / self.entry,
            at: self.base + words * 4,
        }
    }

    fn step(&self, words: u32) -> u32 {
        (words + self.entry) % self.size
    }

    /// The chip's pointer. It is checked: what it says is not to be trusted.
    fn chip_pointer(&self, memory: &mut impl Memory) -> Result<u32, Error> {
        let at = memory.read32(self.theirs);
        if at >= self.size || !at.is_multiple_of(self.entry) {
            return Err(Error::Surprise {
                what: "ring pointer",
                found: at,
            });
        }
        Ok(at)
    }

    /// Source rings: how many more entries can be filled.
    pub fn free(&self, memory: &mut impl Memory) -> Result<u32, Error> {
        if self.direction != Direction::Source {
            return Err(Error::State("not a source ring"));
        }
        let tail = self.chip_pointer(memory)?;
        let used = (self.size + self.mine - tail) % self.size;
        Ok((self.size - used) / self.entry - 1)
    }

    /// Source rings: the next entry to write, or `None` when the ring is full.
    pub fn next_to_fill(&mut self, memory: &mut impl Memory) -> Result<Option<Slot>, Error> {
        if self.free(memory)? == 0 {
            return Ok(None);
        }
        let slot = self.slot(self.mine);
        self.mine = self.step(self.mine);
        // A reaper nobody called must not be taken for ahead.
        if self.reaped == self.mine {
            self.reaped = self.step(self.reaped);
        }
        Ok(Some(slot))
    }

    /// Destination rings: the next entry the chip filled. Source rings: the next
    /// entry the chip consumed that was not yet reported.
    pub fn next_done(&mut self, memory: &mut impl Memory) -> Result<Option<Slot>, Error> {
        let theirs = self.chip_pointer(memory)?;
        let source = self.direction == Direction::Source;
        let here = if source { self.reaped } else { self.mine };
        if here == theirs || (source && here == self.mine) {
            return Ok(None);
        }
        let next = self.step(here);
        if source {
            self.reaped = next;
        } else {
            self.mine = next;
        }
        Ok(Some(self.slot(here)))
    }

    /// Source rings: whether the chip has yet to take something published.
    pub fn untaken(&self, memory: &mut impl Memory) -> Result<bool, Error> {
        Ok(self.direction == Direction::Source && self.chip_pointer(memory)? != self.mine)
    }

    /// Makes what was filled, or taken, visible to the chip.
    pub fn publish(
        &self,
        hal: &Hal,
        regs: &mut impl Regs,
        memory: &mut impl Memory,
    ) -> Result<(), Error> {
        match self.publish {
            Publish::Register(offset) => hal.write(regs, offset, self.mine),
            Publish::Memory(at) => {
                memory.write32(at, self.mine);
                Ok(())
            }
        }
    }
}
