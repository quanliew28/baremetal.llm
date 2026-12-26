//! A simulated QCA6390 as the data path sees it: the arena, rings with their
//! pointers in memory (standing in for `hal`), and a chip that takes empty
//! buffers, writes frames, completes, rejects and answers, and can lie.

use super::desc::{self, BufAddr, Encap, LINK_MSDU_AT, LINK_MSDU_SIZE, TCL_ENTRY};
use super::rxdesc::{self, RxDesc, RX_DESC};
use crate::hal::{table, Regs, RingType};
use crate::Memory;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::vec;
use std::vec::Vec;

pub const BASE: u32 = 0x4000_0000;
pub const SIZE: u32 = 4 << 20;

pub struct Ram {
    bytes: Vec<u8>,
    /// Accesses outside the arena.
    pub stray: u32,
}

impl Ram {
    pub fn new() -> Ram {
        Ram {
            bytes: vec![0; SIZE as usize],
            stray: 0,
        }
    }

    fn range(&mut self, at: u32, len: usize) -> Option<core::ops::Range<usize>> {
        let from = at.checked_sub(BASE).map(|o| o as usize);
        match from {
            Some(from) if from + len <= self.bytes.len() => Some(from..from + len),
            _ => {
                self.stray += 1;
                None
            }
        }
    }
}

impl Memory for Ram {
    fn arena(&self) -> (u32, u32) {
        (BASE, SIZE)
    }
    fn read(&mut self, at: u32, out: &mut [u8]) {
        match self.range(at, out.len()) {
            Some(r) => out.copy_from_slice(&self.bytes[r]),
            None => out.fill(0),
        }
    }
    fn write(&mut self, at: u32, data: &[u8]) {
        if let Some(r) = self.range(at, data.len()) {
            self.bytes[r].copy_from_slice(data);
        }
    }
}

/// The chip's registers: what was written, by offset.
#[derive(Default)]
pub struct Registers(pub BTreeMap<u32, u32>);

impl Regs for Registers {
    fn read(&mut self, offset: u32) -> u32 {
        self.0.get(&offset).copied().unwrap_or(0)
    }
    fn write(&mut self, offset: u32, value: u32) {
        self.0.insert(offset, value);
    }
}

/// The rings the data path makes, in its names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    TclData,
    TxDone,
    IdleLinks,
    LinkReturn,
    ReoDest(u8),
    ReoException,
    RxRelease,
    ReoCommand,
    ReoStatus,
    RxRefill,
    RxdmaError(u8),
}

impl Which {
    pub const fn host_fills(self) -> bool {
        matches!(
            self,
            Which::TclData
                | Which::IdleLinks
                | Which::LinkReturn
                | Which::ReoCommand
                | Which::RxRefill
        )
    }

    fn ring(self) -> (RingType, u8, u8) {
        use RingType::*;
        match self {
            Which::TclData => (TclData, 0, 0),
            Which::TxDone => (WbmSwRelease, 0, 0),
            Which::IdleLinks => (WbmIdleLink, 0, 0),
            Which::LinkReturn => (SwWbmRelease, 0, 0),
            Which::ReoDest(n) => (ReoDst, n, 0),
            Which::ReoException => (ReoException, 0, 0),
            Which::RxRelease => (WbmSwRelease, 3, 0),
            Which::ReoCommand => (ReoCmd, 0, 0),
            Which::ReoStatus => (ReoStatus, 0, 0),
            Which::RxRefill => (RxdmaBuf, 0, 0),
            Which::RxdmaError(mac) => (RxdmaDst, 0, mac),
        }
    }
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Buffer {
    pub addr: u32,
    pub cookie: u32,
}

pub struct TxFrame {
    pub buffer: BufAddr,
    pub bytes: Vec<u8>,
    pub encap: u32,
    pub info0: u32,
}

/// How the chip rejects a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reject {
    /// The WBM release ring, with the REO's code.
    Release {
        code: u32,
    },
    Exception,
    Rxdma(usize),
}

/// Where the host publishes its pointer.
#[derive(Clone, Copy)]
pub enum Pointer {
    Register(u32),
    Word(u32),
}

/// The chip's end of one ring; indices count entries.
#[derive(Clone, Copy)]
pub struct End {
    base: u32,
    pub entries: u32,
    entry_bytes: u32,
    /// Where the chip writes its pointer, in words.
    pub at: u32,
    pub host: Pointer,
    own: u32,
}

impl End {
    fn new(pointers_at: u32, which: Which, base: u32, entries: u32) -> End {
        let (kind, num, mac) = which.ring();
        let info = table::info(kind);
        let id = info.first_id + num + mac * table::IDS_PER_MAC;
        // `hal`'s arrays of pointers lie first in the arena: the chip's by
        // ring id, then the host's words for the firmware rings.
        let at = pointers_at + u32::from(id) * 4;
        let host = if info.lmac {
            Pointer::Word(
                pointers_at + table::RING_IDS * 4 + u32::from(id - table::FIRST_LMAC_ID) * 4,
            )
        } else {
            let (_, pointers) = table::registers(kind, num).expect("registers");
            let target = pointers + if which.host_fills() { 0 } else { 4 };
            let n = table::shadow_targets().iter().position(|&t| t == target);
            Pointer::Register(table::shadow(n.expect("shadow") as u32))
        };
        End {
            base,
            entries,
            entry_bytes: info.entry * 4,
            at,
            host,
            own: 0,
        }
    }

    fn host_index(&self, ram: &mut impl Memory, regs: &Registers) -> u32 {
        let words = match self.host {
            Pointer::Register(offset) => regs.0.get(&offset).copied().unwrap_or(0),
            Pointer::Word(at) => ram.read32(at),
        };
        words / (self.entry_bytes / 4)
    }

    fn step(&mut self) -> u32 {
        let at = self.base + self.own * self.entry_bytes;
        self.own = (self.own + 1) % self.entries;
        at
    }

    fn tell(&self, ram: &mut impl Memory) {
        ram.write32(self.at, self.own * (self.entry_bytes / 4));
    }
}

/// The chip's side of every ring.
#[derive(Default)]
pub struct Chip {
    rings: Vec<(Which, End)>,
    pub regs: Registers,
    pub empty: VecDeque<Buffer>,
    /// Link descriptors in WBM's idle list.
    pub idle: BTreeSet<u64>,
    pub tx: Vec<TxFrame>,
    /// REO commands: tag, address, number, wants status.
    pub reo: Vec<(u32, u64, u16, bool)>,
}

impl Chip {
    /// Learns the rings from what the host wrote into their registers, and the
    /// firmware rings from their places in the arena.
    pub fn new(regs: Registers, firmware: &[(Which, u32, u32)]) -> Chip {
        Chip::over(BASE, regs, firmware)
    }

    /// With `hal`'s arrays of pointers at `pointers_at`.
    pub fn over(pointers_at: u32, regs: Registers, firmware: &[(Which, u32, u32)]) -> Chip {
        let mut chip = Chip {
            regs,
            ..Chip::default()
        };
        let by_registers = [
            Which::TclData,
            Which::TxDone,
            Which::IdleLinks,
            Which::LinkReturn,
            Which::ReoDest(0),
            Which::ReoDest(1),
            Which::ReoDest(2),
            Which::ReoDest(3),
            Which::ReoException,
            Which::RxRelease,
            Which::ReoCommand,
            Which::ReoStatus,
        ];
        for which in by_registers {
            let (kind, num, _) = which.ring();
            let (r0, _) = table::registers(kind, num).expect("registers");
            let base = chip.regs.0[&r0];
            let entries = (chip.regs.0[&(r0 + 4)] >> 8) / table::info(kind).entry;
            chip.rings
                .push((which, End::new(pointers_at, which, base, entries)));
        }
        for &(which, base, entries) in firmware {
            chip.rings
                .push((which, End::new(pointers_at, which, base, entries)));
        }
        chip
    }

    pub fn end(&mut self, which: Which) -> &mut End {
        &mut self
            .rings
            .iter_mut()
            .find(|r| r.0 == which)
            .expect("ring")
            .1
    }

    /// The next entry the host filled.
    pub fn pop(&mut self, ram: &mut impl Memory, which: Which) -> Option<u32> {
        let end = *self.end(which);
        if end.host_index(ram, &self.regs) == end.own {
            return None;
        }
        let end = self.end(which);
        let at = end.step();
        end.tell(ram);
        Some(at)
    }

    pub fn room(&mut self, ram: &mut impl Memory, which: Which) -> usize {
        let end = *self.end(which);
        let tail = end.host_index(ram, &self.regs) % end.entries;
        ((tail + end.entries - end.own - 1) % end.entries) as usize
    }

    pub fn push(&mut self, ram: &mut impl Memory, which: Which, words: &[u32]) -> bool {
        if self.room(ram, which) == 0 {
            return false;
        }
        let end = self.end(which);
        let bytes = end.entry_bytes as usize;
        let at = end.step();
        ram.write(at, &vec![0; bytes]);
        for (i, &word) in words.iter().enumerate() {
            ram.write32(at + 4 * i as u32, word);
        }
        end.tell(ram);
        true
    }

    /// Takes what the host offers: empty buffers, link descriptors.
    pub fn collect(&mut self, ram: &mut impl Memory) {
        while let Some(at) = self.pop(ram, Which::RxRefill) {
            let addr = BufAddr::parse([ram.read32(at), ram.read32(at + 4)]);
            assert_eq!(addr.rbm, desc::RBM_RX_REFILL);
            assert!(addr.cookie != 0);
            self.empty.push_back(Buffer {
                addr: addr.addr as u32,
                cookie: addr.cookie,
            });
        }
        for which in [Which::IdleLinks, Which::LinkReturn] {
            while let Some(at) = self.pop(ram, which) {
                let addr = BufAddr::parse([ram.read32(at), ram.read32(at + 4)]);
                assert_eq!(addr.rbm, desc::RBM_IDLE_LINK);
                if which == Which::LinkReturn {
                    assert_eq!(ram.read32(at + 8), 4 | 1 << 6);
                }
                assert!(self.idle.insert(addr.addr), "a link descriptor twice");
            }
        }
    }

    pub fn take_tx(&mut self, ram: &mut impl Memory) {
        while let Some(at) = self.pop(ram, Which::TclData) {
            let mut entry = [0; TCL_ENTRY];
            ram.read(at, &mut entry);
            let word = |i: usize| u32::from_le_bytes(entry[4 * i..4 * i + 4].try_into().unwrap());
            assert_eq!(word(0), desc::tlv(desc::TLV_TCL_DATA_CMD, 28));
            let buffer = BufAddr::parse([word(1), word(2)]);
            assert_eq!(buffer.rbm, desc::RBM_TX_DONE);
            let mut bytes = vec![0; (word(4) & 0xffff) as usize];
            ram.read(buffer.addr as u32, &mut bytes);
            let info0 = word(3);
            self.tx.push(TxFrame {
                buffer,
                bytes,
                encap: info0 >> 2 & 3,
                info0,
            });
        }
    }

    /// Completes one tx frame by the queue manager or the firmware.
    pub fn complete(
        &mut self,
        ram: &mut impl Memory,
        index: usize,
        firmware: bool,
        acked: bool,
    ) -> bool {
        if self.room(ram, Which::TxDone) == 0 {
            return false;
        }
        let frame = self.tx.remove(index);
        let [a0, a1] = frame.buffer.words();
        let info0 = if firmware {
            3 | u32::from(!acked) << 9
        } else {
            u32::from(!acked) << 13
        };
        self.push(ram, Which::TxDone, &[a0, a1, info0])
    }

    /// Writes one frame into as many buffers as it takes. `l3_pad` and the
    /// verdict go into the last descriptor, the length into the first.
    pub fn write_frame(
        &mut self,
        ram: &mut impl Memory,
        data: &[u8],
        mut desc: RxDesc,
    ) -> Option<Vec<Buffer>> {
        let room = 2048 - RX_DESC;
        let first_room = room - desc.l3_pad;
        let count = 1 + data.len().saturating_sub(first_room).div_ceil(room);
        if self.empty.len() < count {
            return None;
        }
        desc.msdu_len = data.len();
        let mut used = Vec::new();
        let mut at = 0;
        for i in 0..count {
            let buffer = self.empty.pop_front()?;
            let last = i + 1 == count;
            let this = RxDesc {
                msdu_len: if i == 0 { desc.msdu_len } else { 0 },
                decap: if i == 0 { desc.decap } else { 0 },
                l3_pad: if last { desc.l3_pad } else { 0 },
                done: last && desc.done,
                error: last && desc.error,
                deciphered: last && desc.deciphered,
                group: desc.group,
                group_pn: if i == 0 { desc.group_pn } else { None },
            };
            ram.write(buffer.addr, &rxdesc::build(&this));
            let (offset, take) = if i == 0 {
                (RX_DESC + desc.l3_pad, first_room.min(data.len()))
            } else {
                (RX_DESC, room.min(data.len() - at))
            };
            ram.write(buffer.addr + offset as u32, &data[at..at + take]);
            at += take;
            used.push(buffer);
        }
        Some(used)
    }

    fn words_of(buffer: Buffer) -> [u32; 2] {
        BufAddr {
            addr: buffer.addr.into(),
            rbm: 6,
            cookie: buffer.cookie,
        }
        .words()
    }

    /// The frame's entries in a REO destination ring, all or none.
    pub fn route(&mut self, ram: &mut impl Memory, ring: u8, buffers: &[Buffer]) -> bool {
        if self.room(ram, Which::ReoDest(ring)) < buffers.len() {
            return false;
        }
        for (i, &buffer) in buffers.iter().enumerate() {
            let [a0, a1] = Self::words_of(buffer);
            let more = u32::from(i + 1 < buffers.len()) << 2;
            // Push reason "routing instruction".
            self.push(
                ram,
                Which::ReoDest(ring),
                &[a0, a1, 1, 0, more, 0, 0, 1 << 9],
            );
        }
        true
    }

    /// Hands the buffers back as rejected. `false`: no room, nothing done.
    pub fn reject(&mut self, ram: &mut impl Memory, how: Reject, buffers: &[Buffer]) -> bool {
        match how {
            Reject::Release { code } => {
                if self.room(ram, Which::RxRelease) < buffers.len() {
                    return false;
                }
                for &buffer in buffers {
                    let [a0, a1] = Self::words_of(buffer);
                    self.push(ram, Which::RxRelease, &[a0, a1, 2 | code << 26]);
                }
                true
            }
            Reject::Exception | Reject::Rxdma(_) => {
                let which = match how {
                    Reject::Rxdma(mac) => Which::RxdmaError(mac as u8),
                    _ => Which::ReoException,
                };
                assert!(buffers.len() <= 6);
                if self.room(ram, which) == 0 {
                    return false;
                }
                let Some(link) = self.idle.pop_first() else {
                    return false;
                };
                ram.write(link as u32, &[0; 128]);
                for (i, &buffer) in buffers.iter().enumerate() {
                    let [a0, a1] = Self::words_of(buffer);
                    let at = link as u32 + LINK_MSDU_AT + i as u32 * LINK_MSDU_SIZE;
                    ram.write32(at, a0);
                    ram.write32(at + 4, a1);
                }
                let [a0, a1] = BufAddr {
                    addr: link,
                    rbm: 1,
                    cookie: 0,
                }
                .words();
                match how {
                    Reject::Rxdma(_) => self.push(ram, which, &[a0, a1]),
                    // Buffer type "link descriptor", push reason "error".
                    _ => self.push(ram, which, &[a0, a1, 0, 0, 0, 0, 0, 1 << 8]),
                }
            }
        }
    }

    /// Takes the REO commands and reports on those that ask for it.
    pub fn serve_reo(&mut self, ram: &mut impl Memory) {
        while let Some(at) = self.pop(ram, Which::ReoCommand) {
            let tag = ram.read32(at) >> 1 & 0x1ff;
            let head = ram.read32(at + 4);
            let address =
                u64::from(ram.read32(at + 8)) | u64::from(ram.read32(at + 12) & 0xff) << 32;
            let number = head as u16;
            let wants = head & 1 << 16 != 0;
            self.reo.push((tag, address, number, wants));
            if wants {
                self.push(ram, Which::ReoStatus, &[0, number.into()]);
            }
        }
    }
}

/// The Ethernet II frame number `n` of `len` bytes.
pub fn frame(n: u32, len: usize, destination: [u8; 6], source: [u8; 6]) -> Vec<u8> {
    let mut out = vec![0; len.max(18)];
    out[..6].copy_from_slice(&destination);
    out[6..12].copy_from_slice(&source);
    out[12..14].copy_from_slice(&[0x08, 0x00]);
    out[14..18].copy_from_slice(&n.to_be_bytes());
    for (i, byte) in out.iter_mut().enumerate().skip(18) {
        *byte = (n as usize + i) as u8;
    }
    out
}

/// The same frame as the chip hands it over with native Wi-Fi decapsulation.
pub fn as_native_wifi(ether: &[u8]) -> Vec<u8> {
    let mut out = vec![0x08, 0x02, 0, 0];
    out.extend_from_slice(&ether[..6]);
    out.extend_from_slice(&[2, 0, 0, 0, 0, 1]);
    out.extend_from_slice(&ether[6..12]);
    out.extend_from_slice(&[0, 0, 0xaa, 0xaa, 3, 0, 0, 0]);
    out.extend_from_slice(&ether[12..]);
    out
}

/// A plain good frame's descriptor.
pub fn good(encap: Encap) -> RxDesc {
    RxDesc {
        msdu_len: 0,
        l3_pad: 2,
        decap: encap.code(),
        done: true,
        error: false,
        group: false,
        deciphered: true,
        group_pn: None,
    }
}
