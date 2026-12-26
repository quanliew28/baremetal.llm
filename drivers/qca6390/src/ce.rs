// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported from Linux 6.12 drivers/net/wireless/ath/ath11k (ce.c, ce.h, hw.c, hal.c)
// Copyright (c) 2018-2021 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Changes Copyright 2026 The baremetal.llm contributors.

//! The copy engines: the pipes that carry whole messages to the chip and back.
//!
//! Ownership: a send buffer is the chip's from `send` until the source ring's
//! tail passed it, then it is wiped (it may have held a key). A receive buffer
//! is the chip's from posting until its status entry arrived; then it is copied
//! out and posted again.

use alloc::vec::Vec;

use crate::hal::table::CE_RINGS;
use crate::{Arena, Error, Hal, Memory, Regs, Ring, RingType, Setup, Slot};

/// Largest message a pipe carries.
pub const BUFFER: u32 = 2048;

/// What the host does with a pipe.
#[derive(Clone, Copy, Debug)]
struct Attr {
    /// Entries of the source ring, and bytes of each send buffer.
    send: (u32, u32),
    /// Buffers kept posted for receiving.
    receive: u32,
    interrupt: bool,
}

const fn attr(send: (u32, u32), receive: u32, interrupt: bool) -> Attr {
    Attr {
        send,
        receive,
        interrupt,
    }
}

/// ath11k's host configuration with rings small enough for the arena: CE0 HTC
/// control, CE1 HTT and HTC control in, CE2 WMI in, CE3 WMI out, CE4 HTT out,
/// CE5 packet log in, CE7 WMI out for a second MAC (unused).
const PIPES: [Attr; 9] = [
    attr((16, BUFFER), 0, true),
    attr((0, 0), 64, true),
    attr((0, 0), 128, true),
    attr((32, BUFFER), 0, true),
    attr((64, 256), 0, false),
    attr((0, 0), 16, true),
    attr((0, 0), 0, false),
    attr((32, 0), 0, true),
    attr((0, 0), 0, false),
];

/// One entry of the firmware's copy-engine table (`ce_pipe_config`), which it is
/// told over WLFW before it starts. All fields little-endian words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetPipe {
    pub pipe: u32,
    /// 1 to the host, 2 to the chip, 3 both, 4 host to host.
    pub direction: u32,
    pub entries: u32,
    pub max_bytes: u32,
    pub flags: u32,
}

const fn target(pipe: u32, direction: u32, entries: u32, max_bytes: u32, flags: u32) -> TargetPipe {
    TargetPipe {
        pipe,
        direction,
        entries,
        max_bytes,
        flags,
    }
}

/// Interrupts off.
const NO_INTERRUPT: u32 = 8;

pub const TARGET_PIPES: [TargetPipe; 9] = [
    target(0, 2, 32, 2048, 0),
    target(1, 1, 32, 2048, 0),
    target(2, 1, 32, 2048, 0),
    target(3, 2, 32, 2048, 0),
    target(4, 2, 256, 256, NO_INTERRUPT),
    target(5, 1, 32, 2048, 0),
    target(6, 3, 32, 16384, 0),
    target(7, 4, 0, 0, NO_INTERRUPT),
    target(8, 3, 32, 16384, 0),
];

/// HTC service numbers this host names.
pub mod service {
    pub const CONTROL: u16 = 0x0001;
    pub const WMI_CONTROL: u16 = 0x0100;
    pub const WMI_DATA_BE: u16 = 0x0101;
    pub const WMI_DATA_BK: u16 = 0x0102;
    pub const WMI_DATA_VI: u16 = 0x0103;
    pub const WMI_DATA_VO: u16 = 0x0104;
    pub const HTT: u16 = 0x0300;
}

/// The firmware's service map: `(service, direction, pipe)`, also told over
/// WLFW. Direction 2 is to the chip, 1 to the host.
pub const SERVICE_MAP: [(u16, u32, u32); 14] = [
    (service::WMI_DATA_VO, 2, 3),
    (service::WMI_DATA_VO, 1, 2),
    (service::WMI_DATA_BK, 2, 3),
    (service::WMI_DATA_BK, 1, 2),
    (service::WMI_DATA_BE, 2, 3),
    (service::WMI_DATA_BE, 1, 2),
    (service::WMI_DATA_VI, 2, 3),
    (service::WMI_DATA_VI, 1, 2),
    (service::WMI_CONTROL, 2, 3),
    (service::WMI_CONTROL, 1, 2),
    (service::CONTROL, 2, 0),
    (service::CONTROL, 1, 2),
    (service::HTT, 2, 4),
    (service::HTT, 1, 1),
];

/// The pipes `(to the chip, to the host)` of a service.
pub fn pipes_of(service: u16) -> Option<(u8, u8)> {
    let find = |direction| {
        SERVICE_MAP
            .iter()
            .find(|&&(s, d, _)| s == service && d == direction)
            .map(|&(_, _, p)| p as u8)
    };
    Some((find(2)?, find(1)?))
}

#[derive(Debug)]
struct Sender {
    ring: Ring,
    buffers: u32,
    size: u32,
}

#[derive(Debug)]
struct Receiver {
    ring: Ring,
    status: Ring,
    buffers: u32,
    /// The buffer the next status entry is about.
    next: u32,
}

#[derive(Debug)]
pub struct Ce {
    senders: [Option<Sender>; 9],
    receivers: [Option<Receiver>; 9],
    /// Status entries with an impossible length.
    pub bad_lengths: u32,
}

impl Ce {
    /// Sets up all rings and posts the receive buffers.
    pub fn new(
        hal: &Hal,
        regs: &mut impl Regs,
        memory: &mut impl Memory,
        arena: &mut Arena,
    ) -> Result<Ce, Error> {
        let mut senders: [Option<Sender>; 9] = Default::default();
        let mut receivers: [Option<Receiver>; 9] = Default::default();
        let slots = senders.iter_mut().zip(receivers.iter_mut());
        for (((num, attr), (has_source, has_dest)), (sender, receiver)) in
            (0u8..).zip(PIPES).zip(CE_RINGS).zip(slots)
        {
            let msi = |data| attr.interrupt.then_some(data);
            if has_source {
                let (entries, size) = attr.send;
                let mut setup = Setup::new(RingType::CeSrc, num, entries);
                setup.msi = msi(u32::from(num));
                setup.batch = u32::from(attr.interrupt);
                let ring = Ring::setup(hal, regs, memory, arena, setup)?;
                let buffers = arena.take(entries * size, 8)?;
                *sender = Some(Sender {
                    ring,
                    buffers,
                    size,
                });
            }
            if has_dest {
                let entries = attr.receive;
                let mut setup = Setup::new(RingType::CeDst, num, entries);
                setup.msi = msi(u32::from(num));
                setup.max_buffer = BUFFER;
                if attr.interrupt {
                    setup.timer_us = 1024;
                    setup.low_threshold = Some(entries - 3);
                }
                let mut ring = Ring::setup(hal, regs, memory, arena, setup)?;
                let mut setup = Setup::new(RingType::CeDstStatus, num, entries);
                setup.msi = msi(u32::from(num));
                if attr.interrupt {
                    setup.batch = 1;
                    setup.timer_us = 0x1000;
                }
                let status = Ring::setup(hal, regs, memory, arena, setup)?;
                let buffers = arena.take(entries * BUFFER, 8)?;
                while let Some(slot) = ring.next_to_fill(memory)? {
                    post(memory, buffers, slot);
                }
                ring.publish(hal, regs, memory)?;
                *receiver = Some(Receiver {
                    ring,
                    status,
                    buffers,
                    next: 0,
                });
            }
        }
        Ok(Ce {
            senders,
            receivers,
            bad_lengths: 0,
        })
    }

    /// Takes back the send buffers the chip has read, and wipes them.
    pub fn reclaim(&mut self, memory: &mut impl Memory) -> Result<(), Error> {
        for sender in self.senders.iter_mut().flatten() {
            let zero = [0u8; BUFFER as usize];
            while let Some(slot) = sender.ring.next_done(memory)? {
                let at = sender.buffers + slot.index * sender.size;
                memory.write(at, zero.get(..sender.size as usize).unwrap_or(&zero));
            }
        }
        Ok(())
    }

    /// Room on a pipe for one more message.
    pub fn can_send(&self, memory: &mut impl Memory, pipe: u8) -> Result<bool, Error> {
        match self.senders.get(usize::from(pipe)) {
            Some(Some(s)) => Ok(s.ring.free(memory)? > 0),
            _ => Err(Error::State("pipe does not send")),
        }
    }

    pub fn send(
        &mut self,
        hal: &Hal,
        regs: &mut impl Regs,
        memory: &mut impl Memory,
        pipe: u8,
        id: u16,
        message: &[u8],
    ) -> Result<(), Error> {
        self.reclaim(memory)?;
        let sender = self
            .senders
            .get_mut(usize::from(pipe))
            .and_then(Option::as_mut)
            .ok_or(Error::State("pipe does not send"))?;
        let len = u32::try_from(message.len())
            .ok()
            .filter(|&n| n > 0 && n <= sender.size)
            .ok_or(Error::State("message size"))?;
        let slot = sender.ring.next_to_fill(memory)?.ok_or(Error::Full)?;
        let buffer = sender.buffers + slot.index * sender.size;
        memory.write(buffer, message);
        let mut entry = [0u8; 16];
        let words = [buffer, len << 16, u32::from(id), 0];
        for (out, word) in entry.chunks_exact_mut(4).zip(words) {
            out.copy_from_slice(&word.to_le_bytes());
        }
        memory.write(slot.at, &entry);
        sender.ring.publish(hal, regs, memory)
    }

    /// The next message that arrived on a pipe.
    pub fn receive(
        &mut self,
        hal: &Hal,
        regs: &mut impl Regs,
        memory: &mut impl Memory,
        pipe: u8,
    ) -> Result<Option<Vec<u8>>, Error> {
        let Some(receiver) = self
            .receivers
            .get_mut(usize::from(pipe))
            .and_then(Option::as_mut)
        else {
            return Ok(None);
        };
        let Some(slot) = receiver.status.next_done(memory)? else {
            return Ok(None);
        };
        let len = memory.read32(slot.at) >> 16;
        // So that an entry is never read twice.
        memory.write32(slot.at, 0);
        receiver.status.publish(hal, regs, memory)?;
        // The entry used up a buffer, whatever it says of its length.
        let entries = receiver.ring.entries();
        let buffer = receiver.buffers + receiver.next * BUFFER;
        receiver.next = (receiver.next + 1) % entries;
        let message = if len != 0 && len <= BUFFER {
            let mut message = alloc::vec![0; len as usize];
            memory.read(buffer, &mut message);
            Some(message)
        } else {
            self.bad_lengths += 1;
            None
        };
        // Every free slot, so that one missed because the chip's pointer lagged
        // is made up for.
        while let Some(slot) = receiver.ring.next_to_fill(memory)? {
            post(memory, receiver.buffers, slot);
        }
        receiver.ring.publish(hal, regs, memory)?;
        Ok(message)
    }
}

/// Puts the buffer of a slot into it.
fn post(memory: &mut impl Memory, buffers: u32, slot: Slot) {
    memory.write32(slot.at, buffers + slot.index * BUFFER);
    memory.write32(slot.at + 4, 0);
}
