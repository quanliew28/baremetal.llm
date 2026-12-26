//! GLINK over shared memory: two byte queues and the channels in them.
//! Nothing waits: [`Glink::pump`] takes what has come, [`Glink::send`] puts
//! what fits.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use crate::bytes::{u16_at, u32_at};
use crate::shared::Shared;
use crate::smem;

pub const ITEM_DESCRIPTOR: u16 = 478;
pub const ITEM_OUR_QUEUE: u16 = 479;
pub const ITEM_THEIR_QUEUE: u16 = 480;
/// Bytes of the queue we make.
pub const QUEUE_BYTES: u32 = 0x4000;

const VERSION: u16 = 0;
const VERSION_ACK: u16 = 1;
const OPEN: u16 = 2;
const CLOSE: u16 = 3;
const OPEN_ACK: u16 = 4;
const INTENT: u16 = 5;
const DONE: u16 = 6;
const INTENT_REQUEST: u16 = 7;
const INTENT_REQUEST_ACK: u16 = 8;
const DATA: u16 = 9;
const CLOSE_ACK: u16 = 11;
const DATA_MORE: u16 = 12;
const READ_NOTIFY: u16 = 13;
const DONE_REUSE: u16 = 14;
const SIGNALS: u16 = 15;

const VERSION_1: u16 = 1;
const INTENT_REUSE: u32 = 1;

// The four marks in the descriptor.
const OUR_TAIL: u32 = 0;
const OUR_HEAD: u32 = 4;
const THEIR_TAIL: u32 = 8;
const THEIR_HEAD: u32 = 12;
/// Room always left in our queue.
const RESERVE: u32 = 16;

/// Messages received and not yet taken.
pub const MAX_WAITING: usize = 32;
/// The DSP's intents remembered per channel.
const MAX_INTENTS: usize = 64;
/// Messages handled by one [`Glink::pump`].
const PUMP_LIMIT: usize = 64;

/// The channels we speak.
pub const APR: usize = 0;
pub const QRTR: usize = 1;
const NAMES: [&[u8]; 2] = [b"apr_audio_svc", b"IPCRTR"];
/// Buffers we offer the DSP: how big, how many.
const OFFERS: [[(u32, usize); 3]; 2] = [
    [(0x200, 8), (0x1000, 4), (0x2000, 2)],
    [(0x800, 5), (0x2000, 3), (0x4400, 2)],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlinkError {
    /// The items are not all there, or not of a shape this knows.
    Missing,
    /// The DSP wrote something this does not believe; nothing more is read.
    Broken,
}

#[derive(Clone, Copy, Debug)]
struct Intent {
    id: u32,
    size: u32,
    busy: bool,
}

#[derive(Debug, Default)]
struct Channel {
    /// The DSP's number for it, 0 while it has not opened it.
    theirs: u16,
    asked: bool,
    acknowledged: bool,
    open: bool,
    requested: bool,
    intents: Vec<Intent>,
    /// What we offered: size and what has arrived of a message.
    offered: Vec<(u32, Vec<u8>)>,
}

#[derive(Debug)]
pub struct Message {
    pub channel: usize,
    pub data: Vec<u8>,
}

#[derive(Debug)]
pub struct Glink {
    descriptor: u32,
    ours: (u32, u32),
    theirs: (u32, u32),
    channels: [Channel; 2],
    waiting: VecDeque<Message>,
    broken: bool,
    agreed: bool,
    /// Our queue grew: ring the DSP.
    ring: bool,
}

impl Glink {
    /// Finds the descriptor and both queues in the shared memory.
    pub fn find(s: &mut dyn Shared) -> Result<Glink, GlinkError> {
        let d = smem::find(s, ITEM_DESCRIPTOR).ok_or(GlinkError::Missing)?;
        let ours = smem::find(s, ITEM_OUR_QUEUE).ok_or(GlinkError::Missing)?;
        let theirs = smem::find(s, ITEM_THEIR_QUEUE).ok_or(GlinkError::Missing)?;
        let fits = |i: smem::Item| {
            (1024..=0x10_0000).contains(&i.size)
                && i.size.is_multiple_of(8)
                && i.at.is_multiple_of(4)
        };
        if d.size < 16 || d.at % 4 != 0 || !fits(ours) || !fits(theirs) {
            return Err(GlinkError::Missing);
        }
        Ok(Glink {
            descriptor: d.at,
            ours: (ours.at, ours.size),
            theirs: (theirs.at, theirs.size),
            channels: Default::default(),
            waiting: VecDeque::new(),
            broken: false,
            agreed: false,
            ring: false,
        })
    }

    /// Our two marks, set to zero before the DSP is started.
    pub fn reset_marks(s: &mut dyn Shared, descriptor: u32) {
        s.write32(descriptor + OUR_HEAD, 0);
        s.write32(descriptor + THEIR_TAIL, 0);
        s.barrier();
    }

    /// Says our version: the start of the conversation.
    pub fn start(&mut self, s: &mut dyn Shared) {
        self.put(s, VERSION, VERSION_1, INTENT_REUSE, &[]);
    }

    pub fn is_open(&self, channel: usize) -> bool {
        self.channels.get(channel).is_some_and(|c| c.open)
    }

    pub fn agreed(&self) -> bool {
        self.agreed
    }

    pub fn broken(&self) -> bool {
        self.broken
    }

    /// Whether the DSP should be rung, asked once.
    pub fn take_ring(&mut self) -> bool {
        core::mem::take(&mut self.ring)
    }

    pub fn receive(&mut self) -> Option<Message> {
        self.waiting.pop_front()
    }

    fn room(&mut self, s: &mut dyn Shared) -> u32 {
        let (head, tail) = (
            s.word(self.descriptor + OUR_HEAD),
            s.word(self.descriptor + OUR_TAIL),
        );
        let size = self.ours.1;
        if head >= size || tail >= size || head % 8 != 0 {
            return 0;
        }
        let free = if tail <= head {
            size - head + tail
        } else {
            tail - head
        };
        free.saturating_sub(RESERVE)
    }

    /// One message into our queue, padded to 8 bytes. False when it does not fit.
    fn put(&mut self, s: &mut dyn Shared, cmd: u16, p1: u16, p2: u32, more: &[u8]) -> bool {
        let padded = (8 + more.len()).next_multiple_of(8);
        if padded > self.room(s) as usize {
            return false;
        }
        let head = s.word(self.descriptor + OUR_HEAD);
        let mut head_bytes = [0; 8];
        head_bytes[..2].copy_from_slice(&cmd.to_le_bytes());
        head_bytes[2..4].copy_from_slice(&p1.to_le_bytes());
        head_bytes[4..].copy_from_slice(&p2.to_le_bytes());
        let byte = |i: usize| match i {
            0..8 => head_bytes[i],
            _ => more.get(i - 8).copied().unwrap_or(0),
        };
        for i in (0..padded).step_by(4) {
            let word = [byte(i), byte(i + 1), byte(i + 2), byte(i + 3)];
            let at = (head + i as u32) % self.ours.1;
            s.write32(self.ours.0 + at, u32::from_le_bytes(word));
        }
        s.barrier();
        s.write32(
            self.descriptor + OUR_HEAD,
            (head + padded as u32) % self.ours.1,
        );
        s.barrier();
        self.ring = true;
        true
    }

    /// Sends one message on a channel. False while the channel is not open,
    /// the DSP has no buffer for it, or our queue is full: try again later.
    pub fn send(&mut self, s: &mut dyn Shared, channel: usize, data: &[u8]) -> bool {
        let Some(c) = self.channels.get(channel) else {
            return false;
        };
        let len = data.len() as u64;
        if self.broken || !c.open || len == 0 || len > u64::from(self.ours.1 / 2) {
            return false;
        }
        let len = len as u32;
        let free = c
            .intents
            .iter()
            .enumerate()
            .filter(|(_, i)| !i.busy && i.size >= len)
            .min_by_key(|(_, i)| i.size)
            .map(|(n, i)| (n, i.id));
        let Some((n, id)) = free else {
            let fits = c.intents.iter().any(|i| i.size >= len);
            if !fits && !c.requested && self.put(s, INTENT_REQUEST, channel as u16 + 1, len, &[]) {
                self.channels[channel].requested = true;
            }
            return false;
        };
        let mut more = Vec::with_capacity(8 + data.len());
        more.extend_from_slice(&len.to_le_bytes());
        more.extend_from_slice(&0u32.to_le_bytes());
        more.extend_from_slice(data);
        let sent = self.put(s, DATA, channel as u16 + 1, id, &more);
        if sent {
            self.channels[channel].intents[n].busy = true;
        }
        sent
    }

    fn offer(&mut self, s: &mut dyn Shared, channel: usize, size: u32) -> bool {
        let c = &mut self.channels[channel];
        if c.offered.len() >= 24 || !(1..=0x1_0000).contains(&size) {
            return false;
        }
        c.offered.push((size, Vec::new()));
        let id = c.offered.len() as u32;
        let mut more = [0; 8];
        more[..4].copy_from_slice(&size.to_le_bytes());
        more[4..].copy_from_slice(&id.to_le_bytes());
        self.put(s, INTENT, channel as u16 + 1, 1, &more)
    }

    fn channel_of(&self, theirs: u16) -> Option<usize> {
        self.channels
            .iter()
            .position(|c| theirs != 0 && c.theirs == theirs)
    }

    /// Reads `out.len()` bytes `from` bytes past our mark in their queue.
    fn peek(&mut self, s: &mut dyn Shared, from: u32, out: &mut [u8]) {
        let size = self.theirs.1;
        let tail = s.word(self.descriptor + THEIR_TAIL) % size;
        let at = ((u64::from(tail) + u64::from(from)) % u64::from(size)) as u32;
        let first = out.len().min((size - at) as usize);
        let (a, b) = out.split_at_mut(first);
        s.read(self.theirs.0 + at, a);
        s.read(self.theirs.0, b);
    }

    fn advance(&mut self, s: &mut dyn Shared, len: u32) {
        let tail = s.word(self.descriptor + THEIR_TAIL);
        let next = ((u64::from(tail) + u64::from(len)) % u64::from(self.theirs.1)) as u32;
        s.write32(self.descriptor + THEIR_TAIL, next);
        s.barrier();
    }

    /// Takes messages out of the DSP's queue and acts on them.
    pub fn pump(&mut self, s: &mut dyn Shared) {
        for _ in 0..PUMP_LIMIT {
            if self.broken || self.waiting.len() >= MAX_WAITING || !self.one(s) {
                break;
            }
        }
        self.settle(s);
    }

    /// One message. False when none is complete.
    fn one(&mut self, s: &mut dyn Shared) -> bool {
        let size = self.theirs.1;
        let head = s.word(self.descriptor + THEIR_HEAD);
        let tail = s.word(self.descriptor + THEIR_TAIL);
        if head >= size || tail >= size {
            self.broken = true;
            return false;
        }
        let waiting = (head + size - tail) % size;
        if waiting < 8 {
            return false;
        }
        let mut h = [0; 16];
        self.peek(s, 0, &mut h);
        let cmd = u16_at(&h, 0).unwrap_or(0);
        let p1 = u16_at(&h, 2).unwrap_or(0);
        let p2 = u32_at(&h, 4).unwrap_or(0);
        let chunk = u32_at(&h, 8).unwrap_or(0);
        let left = u32_at(&h, 12).unwrap_or(0);
        // In 64 bits: the DSP writes the fields this comes from.
        let len = match cmd {
            OPEN => 8 + u64::from(p2),
            INTENT => 8 + 8 * u64::from(p2),
            DATA | DATA_MORE if waiting >= 16 => 16 + u64::from(chunk),
            DATA | DATA_MORE => return false,
            _ => 8,
        }
        .next_multiple_of(8);
        if len > u64::from(size - 8) {
            self.broken = true;
            return false;
        }
        let len = len as u32;
        if waiting < len {
            return false;
        }
        match cmd {
            VERSION => {
                let features = if p1 == VERSION_1 {
                    p2 & INTENT_REUSE
                } else {
                    0
                };
                self.advance(s, len);
                self.put(s, VERSION_ACK, VERSION_1, features, &[]);
            }
            VERSION_ACK => {
                self.advance(s, len);
                if p1 == VERSION_1 && p2 == INTENT_REUSE {
                    self.agreed = true;
                } else if p1 != 0 && !self.agreed {
                    self.broken = true;
                }
            }
            OPEN => {
                let mut name = [0; 32];
                let n = (p2 as usize).min(name.len());
                self.peek(s, 8, &mut name[..n]);
                self.advance(s, len);
                self.opened(s, p1, &name[..n]);
            }
            OPEN_ACK => {
                self.advance(s, len);
                let c = usize::from(p1).wrapping_sub(1);
                if let Some(c) = self.channels.get_mut(c) {
                    c.acknowledged = true;
                }
            }
            INTENT => {
                if let Some(c) = self.channel_of(p1) {
                    for i in 0..p2.min(MAX_INTENTS as u32) {
                        let mut e = [0; 8];
                        self.peek(s, 8 + 8 * i, &mut e);
                        let (size, id) = (u32_at(&e, 0).unwrap_or(0), u32_at(&e, 4).unwrap_or(0));
                        let list = &mut self.channels[c].intents;
                        list.retain(|old| old.id != id);
                        if list.len() < MAX_INTENTS {
                            list.push(Intent {
                                id,
                                size,
                                busy: false,
                            });
                        }
                        self.channels[c].requested = false;
                    }
                }
                self.advance(s, len);
            }
            DONE | DONE_REUSE => {
                if let Some(c) = self.channel_of(p1) {
                    let list = &mut self.channels[c].intents;
                    if cmd == DONE {
                        list.retain(|i| i.id != p2);
                    } else {
                        list.iter_mut()
                            .filter(|i| i.id == p2)
                            .for_each(|i| i.busy = false);
                    }
                }
                self.advance(s, len);
            }
            INTENT_REQUEST => {
                self.advance(s, len);
                if let Some(c) = self.channel_of(p1) {
                    let granted = self.offer(s, c, p2);
                    self.put(s, INTENT_REQUEST_ACK, c as u16 + 1, granted.into(), &[]);
                }
            }
            INTENT_REQUEST_ACK => {
                self.advance(s, len);
                if let (Some(c), 0) = (self.channel_of(p1), p2) {
                    self.channels[c].requested = false;
                }
            }
            DATA | DATA_MORE => self.data(s, p1, p2, chunk, left, len),
            CLOSE => {
                self.advance(s, len);
                self.put(s, CLOSE_ACK, p1, 0, &[]);
                if let Some(c) = self.channel_of(p1) {
                    self.channels[c] = Channel::default();
                }
            }
            READ_NOTIFY => {
                self.advance(s, len);
                self.ring = true;
            }
            CLOSE_ACK | SIGNALS => self.advance(s, len),
            _ => {
                self.broken = true;
                return false;
            }
        }
        true
    }

    fn opened(&mut self, s: &mut dyn Shared, theirs: u16, name: &[u8]) {
        let name = name.split(|&b| b == 0).next().unwrap_or(&[]);
        let Some(c) = NAMES.iter().position(|n| *n == name) else {
            return; // Left unanswered: nobody here speaks it.
        };
        self.channels[c].theirs = theirs;
        self.put(s, OPEN_ACK, theirs, 0, &[]);
        if !self.channels[c].asked {
            let mut n = Vec::from(NAMES[c]);
            n.push(0);
            self.channels[c].asked = self.put(s, OPEN, c as u16 + 1, n.len() as u32, &n);
        }
    }

    fn data(&mut self, s: &mut dyn Shared, theirs: u16, id: u32, chunk: u32, left: u32, len: u32) {
        let target = self.channel_of(theirs).and_then(|c| {
            let slot = (id as usize).wrapping_sub(1);
            let (size, got) = self.channels[c].offered.get(slot)?;
            (got.len() as u64 + u64::from(chunk) <= u64::from(*size)).then_some((c, slot))
        });
        let Some((c, slot)) = target else {
            self.advance(s, len);
            return;
        };
        let mut part = alloc::vec![0; chunk as usize];
        self.peek(s, 16, &mut part);
        self.channels[c].offered[slot].1.extend_from_slice(&part);
        self.advance(s, len);
        if left == 0 {
            let data = core::mem::take(&mut self.channels[c].offered[slot].1);
            self.waiting.push_back(Message { channel: c, data });
            self.put(s, DONE_REUSE, c as u16 + 1, id, &[]);
        }
    }

    /// Channels open both ways are told our buffers.
    fn settle(&mut self, s: &mut dyn Shared) {
        for (c, offers) in OFFERS.iter().enumerate() {
            let channel = &mut self.channels[c];
            if channel.theirs != 0 && channel.acknowledged && !channel.open {
                channel.open = true;
                for &(size, count) in offers {
                    for _ in 0..count {
                        self.offer(s, c, size);
                    }
                }
            }
        }
    }
}

/// A QRTR hello from the DSP gets our own; other packets (the services it
/// lists) are dropped. A packet is a header of 32 bytes (version, type, from
/// node and port, confirm, size, to node and port) and a control message of 20.
pub fn qrtr_answer(packet: &[u8]) -> Option<[u8; 52]> {
    const HELLO: u32 = 2;
    const CONTROL_PORT: u32 = 0xffff_fffe;
    const US: u32 = 1;
    let (version, kind) = (u32_at(packet, 0)?, u32_at(packet, 4)?);
    if version != 1 || kind != HELLO {
        return None;
    }
    let source = u32_at(packet, 8)?;
    let mut out = [0; 52];
    let words = [
        1,
        HELLO,
        US,
        CONTROL_PORT,
        0,
        20,
        source,
        CONTROL_PORT,
        HELLO,
    ];
    for (chunk, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        chunk.copy_from_slice(&w.to_le_bytes());
    }
    Some(out)
}
