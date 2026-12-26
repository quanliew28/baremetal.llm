//! MHI: how the host loads the chip's firmware and then talks to it. Only the
//! IPCR channels (20 out, 21 in), two event rings and the command ring, polled.
//!
//! Owners: the host writes TX and command elements and RX buffers' elements and
//! the context write pointers; the chip writes event elements and the context
//! read pointers. An RX buffer is the chip's from its element being posted
//! until its completion event; a TX buffer from the doorbell until completion.

mod boot;
mod regs;
mod reset;
mod ring;

use alloc::vec;
use alloc::vec::Vec;

pub use regs::LinkRegs;
pub(crate) use regs::*;

pub use boot::CrashDump;
use boot::{deadline, wait, Image, Offsets};
use ring::{element, put_element, zero, Ring};

use crate::{Arena, Bus, Error, Memory, Say};

pub(crate) const CH_TX: u32 = 20;
pub(crate) const CH_RX: u32 = 21;
pub(crate) const CHANNELS: u32 = 128;
/// Event ring 0 is for control, ring 1 for the channels (`ath11k`'s table).
pub(crate) const EVENT_ELEMENTS: [u32; 2] = [32, 256];
pub(crate) const COMMAND_ELEMENTS: u32 = 128;
pub(crate) const CHANNEL_ELEMENTS: u32 = 64;
/// Size of one IPCR buffer.
pub const BUFFER: u32 = 8192;
const RX_BUFFERS: u32 = 32;

pub struct Mhi {
    offsets: Offsets,
    sequence: u32,
    events: [Ring; 2],
    /// Next event element to read, per ring.
    consumer: [u32; 2],
    command: Ring,
    command_next: u32,
    tx: Ring,
    rx: Ring,
    tx_buffers: u32,
    /// Free running: elements written and completed.
    tx_head: u32,
    tx_tail: u32,
    rx_head: u32,
    rx_tail: u32,
    /// The buffer behind each RX element, as the host knows it.
    rx_buffer: [u32; CHANNEL_ELEMENTS as usize],
    /// Command element address and its completion code, when seen.
    command_done: Option<(u64, u32)>,
    inbox: Vec<Vec<u8>>,
    gone: bool,
}

impl core::fmt::Debug for Mhi {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Mhi")
            .field("gone", &self.gone)
            .finish_non_exhaustive()
    }
}

impl Mhi {
    /// Resets the chip and loads `amss`; returns in mission mode with the IPCR
    /// channels running. Takes named, bounded steps. The chip must already be
    /// confined to the arena and a bus master. On an error the chip may still
    /// be reading the arena: hold it in reset before wiping.
    pub fn start(
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        arena: &mut Arena,
        link: &mut impl LinkRegs,
        amss: &[u8],
        say: &mut Say<'_>,
    ) -> Result<Mhi, Error> {
        let offsets = Offsets::read(bus, link, say)?;
        let image = Image::new(mem, arena, amss)?;

        let channels = arena.take(CHANNELS * CONTEXT, 4096)?;
        let events = arena.take(2 * CONTEXT, 4096)?;
        let commands = arena.take(CONTEXT, 4096)?;
        zero(mem, channels, CHANNELS * CONTEXT);
        zero(mem, events, 2 * CONTEXT);
        zero(mem, commands, CONTEXT);
        let event0 = Ring::new(mem, arena, EVENT_ELEMENTS[0], events)?;
        let event1 = Ring::new(mem, arena, EVENT_ELEMENTS[1], events + CONTEXT)?;
        // Moderation 0 and 1 ms; type "valid"; MSI vectors 1 and 2.
        for (i, ctx) in [events, events + CONTEXT].into_iter().enumerate() {
            mem.write32(ctx, (i as u32) << 16);
            mem.write32(ctx + 4, 1);
            mem.write32(ctx + 8, i as u32 + 1);
        }
        let command = Ring::new(mem, arena, COMMAND_ELEMENTS, commands)?;
        let tx = Ring::new(mem, arena, CHANNEL_ELEMENTS, channels + CH_TX * CONTEXT)?;
        let rx = Ring::new(mem, arena, CHANNEL_ELEMENTS, channels + CH_RX * CONTEXT)?;
        // Disabled, burst mode off; outbound 1 and inbound 2; event ring 1.
        for (channel, direction) in [(CH_TX, 1), (CH_RX, 2)] {
            let ctx = channels + channel * CONTEXT;
            mem.write32(ctx, 2 << 8);
            mem.write32(ctx + 4, direction);
            mem.write32(ctx + 8, 1);
        }
        let tx_buffers = arena.take(CHANNEL_ELEMENTS * BUFFER, 4096)?;
        let rx_buffers = arena.take(RX_BUFFERS * BUFFER, 4096)?;

        let mut mhi = Mhi {
            offsets,
            sequence: 0,
            events: [event0, event1],
            consumer: [0, 0],
            command,
            command_next: 0,
            tx,
            rx,
            tx_buffers,
            tx_head: 0,
            tx_tail: 0,
            rx_head: 0,
            rx_tail: 0,
            rx_buffer: [0; CHANNEL_ELEMENTS as usize],
            command_done: None,
            inbox: Vec::new(),
            gone: false,
        };

        reset::reset(bus, link, true, say)?;
        mhi.send_first(bus, link, &image)?;
        say(format_args!("wifi: first image taken"));
        mhi.ready(bus, link)?;
        mhi.configure(bus, mem, link, channels, events, commands)?;
        say(format_args!("wifi: mhi ready, contexts set, M0 asked for"));
        mhi.until_environment(bus, mem, link, &[EE_SBL], "second loader")?;
        mhi.until_m0(bus, mem, link)?;
        mhi.send_whole(bus, link, &image)?;
        say(format_args!(
            "wifi: whole image taken ({} bytes)",
            image.len
        ));
        let ee = mhi.until_environment(bus, mem, link, &[EE_AMSS, EE_WFW], "mission mode")?;
        say(format_args!("wifi: mission mode, environment {ee}"));
        reset::wake(bus, link);
        // The last channel doorbell keeps the chip out of its sleep states:
        // there is no interrupt that would tell when it wants to sleep.
        Self::doorbell(bus, link, mhi.offsets.chdb + (CHANNELS - 1) * 8, 1);
        mhi.start_channel(bus, mem, link, CH_TX)?;
        mhi.start_channel(bus, mem, link, CH_RX)?;
        for i in 0..RX_BUFFERS {
            mhi.post(mem, rx_buffers + i * BUFFER);
        }
        mhi.ring_rx(bus, mem, link);
        say(format_args!("wifi: channels {CH_TX} and {CH_RX} running"));
        Ok(mhi)
    }

    /// Resets the chip so that it stops using the arena. Then the link holds
    /// it in reset.
    pub fn stop(
        &mut self,
        bus: &mut impl Bus,
        link: &mut impl LinkRegs,
        say: &mut Say<'_>,
    ) -> Result<(), Error> {
        self.gone = true;
        link.write(bus, CTRL, CTRL_RESET);
        let end = deadline(bus, boot::COMMAND_MS);
        let mhi_reset = loop {
            let ctrl = link.read(bus, CTRL);
            if ctrl != u32::MAX && ctrl & CTRL_RESET == 0 {
                break Ok(());
            }
            if let Err(e) = wait(bus, end, "MHI reset") {
                break Err(e);
            }
        };
        reset::reset(bus, link, false, say)?;
        mhi_reset
    }

    fn ready(&mut self, bus: &mut impl Bus, link: &mut impl LinkRegs) -> Result<(), Error> {
        let end = deadline(bus, boot::READY_MS);
        loop {
            let ctrl = link.read(bus, CTRL);
            let status = link.read(bus, STATUS);
            if status == u32::MAX || status & STATUS_SYSERR != 0 {
                return Err(Error::FirmwareGone);
            }
            if ctrl & CTRL_RESET == 0 && status & STATUS_READY != 0 {
                return Ok(());
            }
            wait(bus, end, "MHI ready")?;
        }
    }

    fn configure(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
        channels: u32,
        events: u32,
        commands: u32,
    ) -> Result<(), Error> {
        let (start, len) = mem.arena();
        let limit = start.saturating_add(len);
        for (at, value) in [
            (CCABAP, channels),
            (ECABAP, events),
            (CRCBAP, commands),
            (CTRLBASE, start),
            (DATABASE, start),
            (CTRLLIMIT, limit),
            (DATALIMIT, limit),
        ] {
            link.write(bus, at + 4, 0);
            link.write(bus, at, value);
        }
        // Two software event rings, no hardware ones.
        let cfg = link.read(bus, CFG);
        link.write(bus, CFG, (cfg & 0x0000_ffff) | 2 << 16);
        for i in 0..2 {
            // The ring is all the chip's but one element.
            let last = self.events[i].n - 1;
            let wp = self.events[i].set_wp(mem, last);
            self.ring_event(bus, link, i, wp);
        }
        let ctrl = link.read(bus, CTRL);
        link.write(bus, CTRL, (ctrl & !CTRL_STATE) | STATE_M0 << 8);
        Ok(())
    }

    fn doorbell(bus: &mut impl Bus, link: &mut impl LinkRegs, at: u32, value: u32) {
        link.write(bus, at + 4, 0);
        link.write(bus, at, value);
    }

    fn ring_event(&self, bus: &mut impl Bus, link: &mut impl LinkRegs, i: usize, wp: u32) {
        Self::doorbell(bus, link, self.offsets.erdb + i as u32 * 8, wp);
    }

    fn until_environment(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
        wanted: &[u32],
        what: &'static str,
    ) -> Result<u32, Error> {
        let end = deadline(bus, boot::MISSION_MS);
        loop {
            self.drain(bus, mem, link)?;
            self.healthy(bus, link)?;
            let ee = self.environment(bus, link)?;
            if wanted.contains(&ee) {
                return Ok(ee);
            }
            wait(bus, end, what)?;
        }
    }

    fn until_m0(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
    ) -> Result<(), Error> {
        let end = deadline(bus, boot::READY_MS);
        loop {
            self.drain(bus, mem, link)?;
            self.healthy(bus, link)?;
            if (link.read(bus, STATUS) & CTRL_STATE) >> 8 == STATE_M0 {
                return Ok(());
            }
            wait(bus, end, "M0")?;
        }
    }

    fn start_channel(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
        channel: u32,
    ) -> Result<(), Error> {
        let ring = if channel == CH_TX { &self.tx } else { &self.rx };
        mem.write32(ring.ctx, 1 | 2 << 8);
        let at = self.command.at(self.command_next);
        put_element(mem, at, 0, 0, channel << 24 | TYPE_START_CHAN << 16);
        self.command_next = (self.command_next + 1) % self.command.n;
        let wp = self.command.set_wp(mem, self.command_next);
        self.command_done = None;
        Self::doorbell(bus, link, CRDB, wp);
        let end = deadline(bus, boot::COMMAND_MS);
        loop {
            self.drain(bus, mem, link)?;
            self.healthy(bus, link)?;
            match self.command_done {
                Some((done, code)) if done == u64::from(at) => {
                    return if code == CC_SUCCESS {
                        Ok(())
                    } else {
                        Err(Error::Refused {
                            what: "channel start",
                            code,
                        })
                    };
                }
                _ => wait(bus, end, "channel start")?,
            }
        }
    }

    /// Gives one RX buffer to the chip.
    fn post(&mut self, mem: &mut impl Memory, buffer: u32) {
        let i = self.rx_head % self.rx.n;
        self.rx_buffer[i as usize] = buffer;
        put_element(
            mem,
            self.rx.at(i),
            buffer,
            BUFFER,
            TYPE_TRANSFER << 16 | TRE_IEOT,
        );
        self.rx_head = self.rx_head.wrapping_add(1);
    }

    fn ring_rx(&mut self, bus: &mut impl Bus, mem: &mut impl Memory, link: &mut impl LinkRegs) {
        let wp = self.rx.set_wp(mem, self.rx_head % self.rx.n);
        Self::doorbell(bus, link, self.offsets.chdb + CH_RX * 8, wp);
    }

    /// Elements written and completed, `(out, out done, in, in done)`.
    pub fn counts(&self) -> (u32, u32, u32, u32) {
        (self.tx_head, self.tx_tail, self.rx_head, self.rx_tail)
    }

    /// Sends one packet on the IPCR channel. `Full`: poll and try again.
    pub fn send(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
        data: &[u8],
    ) -> Result<(), Error> {
        if self.gone {
            return Err(Error::FirmwareGone);
        }
        if data.is_empty() || data.len() > BUFFER as usize {
            return Err(Error::Malformed("packet size"));
        }
        // One element stays free so that full and empty differ.
        if self.tx_head.wrapping_sub(self.tx_tail) >= self.tx.n - 1 {
            return Err(Error::Full);
        }
        let i = self.tx_head % self.tx.n;
        let buffer = self.tx_buffers + i * BUFFER;
        mem.write(buffer, data);
        put_element(
            mem,
            self.tx.at(i),
            buffer,
            data.len() as u32,
            TYPE_TRANSFER << 16 | TRE_IEOT,
        );
        self.tx_head = self.tx_head.wrapping_add(1);
        let wp = self.tx.set_wp(mem, self.tx_head % self.tx.n);
        Self::doorbell(bus, link, self.offsets.chdb + CH_TX * 8, wp);
        Ok(())
    }

    /// Takes what has arrived. At most one pass over each event ring.
    pub fn poll(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
    ) -> Result<Vec<Vec<u8>>, Error> {
        if self.gone {
            return Err(Error::FirmwareGone);
        }
        let result = self
            .drain(bus, mem, link)
            .and_then(|()| self.healthy(bus, link));
        if let Err(e) = result {
            self.gone = true;
            // What arrived before the crash is not worth acting on.
            self.inbox.clear();
            return Err(e);
        }
        Ok(core::mem::take(&mut self.inbox))
    }

    fn drain(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
    ) -> Result<(), Error> {
        for r in 0..2 {
            let produced = self.events[r].chip_index(mem)?;
            let n = self.events[r].n;
            let mut seen = 0;
            while self.consumer[r] != produced && seen < n {
                let (ptr, d0, d1) = element(mem, self.events[r].at(self.consumer[r]));
                self.consumer[r] = (self.consumer[r] + 1) % n;
                seen += 1;
                self.event(bus, mem, link, ptr, d0, d1)?;
            }
            if seen > 0 {
                let wp = self.events[r].set_wp(mem, (self.consumer[r] + n - 1) % n);
                self.ring_event(bus, link, r, wp);
            }
        }
        Ok(())
    }

    fn event(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
        ptr: u64,
        d0: u32,
        d1: u32,
    ) -> Result<(), Error> {
        match (d1 >> 16) & 0xff {
            TYPE_STATE_EVENT if d0 >> 24 == STATE_SYS_ERR => return Err(Error::FirmwareGone),
            TYPE_EE_EVENT if d0 >> 24 == EE_RDDM => return Err(Error::FirmwareGone),
            TYPE_COMMAND_EVENT => self.command_done = Some((ptr, d0 >> 24)),
            TYPE_TX_EVENT => match d1 >> 24 {
                CH_TX => self.sent(ptr)?,
                CH_RX => self.received(bus, mem, link, ptr, d0)?,
                _ => return Err(Error::Malformed("event channel")),
            },
            // State and environment changes are read from the registers.
            _ => {}
        }
        Ok(())
    }

    fn sent(&mut self, ptr: u64) -> Result<(), Error> {
        let i = self.tx.index(ptr).ok_or(Error::Malformed("TX pointer"))?;
        let n = self.tx.n;
        let done = (i + n - self.tx_tail % n) % n + 1;
        if done > self.tx_head.wrapping_sub(self.tx_tail) {
            return Err(Error::Malformed("TX completion"));
        }
        self.tx_tail = self.tx_tail.wrapping_add(done);
        Ok(())
    }

    fn received(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
        ptr: u64,
        d0: u32,
    ) -> Result<(), Error> {
        let i = self.rx.index(ptr).ok_or(Error::Malformed("RX pointer"))?;
        let n = self.rx.n;
        let done = (i + n - self.rx_tail % n) % n + 1;
        if done > self.rx_head.wrapping_sub(self.rx_tail) {
            return Err(Error::Malformed("RX completion"));
        }
        let code = d0 >> 24;
        for k in 0..done {
            let slot = self.rx_tail % n;
            let buffer = self.rx_buffer[slot as usize];
            if k + 1 == done && code == CC_EOT {
                let mut data = vec![0; (d0 & 0xffff).min(BUFFER) as usize];
                mem.read(buffer, &mut data);
                self.inbox.push(data);
            }
            self.rx_tail = self.rx_tail.wrapping_add(1);
            self.post(mem, buffer);
        }
        self.ring_rx(bus, mem, link);
        Ok(())
    }
}
