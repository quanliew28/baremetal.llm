//! The start part joined up: MHI carries QRTR, which carries WLFW. The caller
//! polls; each poll does bounded work.

use crate::pcie::{Link, Stage};
use crate::qrtr::{Event, Qrtr};
use crate::wlfw::{Firmware, Host, Wlfw, INSTANCE, SERVICE};
use crate::{Arena, Bus, Error, LinkRegs, Memory, Mhi, Say};

use alloc::collections::VecDeque;
use alloc::vec::Vec;

/// QMI messages waiting for the ring or flow control.
const BACKLOG: usize = 8;
/// Time for the service to appear after mission mode (Android: 0.7 s).
const SERVICE_MS: u64 = 10_000;

/// Everything the start part holds after the firmware is loaded.
#[derive(Debug)]
pub struct Control {
    pub mhi: Mhi,
    pub wlfw: Wlfw,
    qrtr: Qrtr,
    /// QRTR packets ready to go.
    raw: VecDeque<Vec<u8>>,
    /// QMI messages not yet wrapped.
    queued: VecDeque<Vec<u8>>,
    service_deadline: u64,
}

impl Control {
    /// Loads the firmware and says hello. See [`Mhi::start`].
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        arena: &mut Arena,
        link: &mut impl LinkRegs,
        firmware: &Firmware<'_>,
        calibrated: bool,
        say: &mut Say<'_>,
    ) -> Result<Control, Error> {
        let mhi = Mhi::start(bus, mem, arena, link, firmware.amss, say)?;
        let mut control = Control {
            mhi,
            wlfw: Wlfw::new(calibrated),
            qrtr: Qrtr::new(SERVICE, INSTANCE),
            raw: VecDeque::new(),
            queued: VecDeque::new(),
            service_deadline: bus.now_us().saturating_add(SERVICE_MS * 1000),
        };
        control.raw.push_back(Qrtr::hello());
        control.flush(bus, mem, link)?;
        Ok(control)
    }

    /// Takes what arrived, answers it, and checks the step's deadline.
    pub fn poll(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        arena: &mut Arena,
        link: &mut impl LinkRegs,
        firmware: &Firmware<'_>,
        say: &mut Say<'_>,
    ) -> Result<(), Error> {
        let packets = self.mhi.poll(bus, mem, link)?;
        let now_us = bus.now_us();
        let mut host = Host {
            mem,
            arena,
            firmware,
            say,
            now_us,
        };
        for packet in packets {
            let received = self.qrtr.receive(&packet)?;
            self.raw.extend(received.send);
            match received.event {
                Some(Event::Found) => {
                    (host.say)(format_args!("wifi: firmware's service found"));
                    let m = self.wlfw.start(&mut host)?;
                    self.queued.push_back(m);
                }
                Some(Event::Lost) => return Err(Error::FirmwareGone),
                Some(Event::Data(message)) => {
                    let next = self.wlfw.handle(&mut host, &message)?;
                    self.queued.extend(next);
                }
                None => {}
            }
        }
        if self.queued.len() > BACKLOG || self.raw.len() > BACKLOG {
            return Err(Error::Full);
        }
        if !self.qrtr.found() && now_us >= self.service_deadline {
            return Err(Error::Timeout("firmware's service"));
        }
        self.wlfw.tick(now_us)?;
        self.flush(bus, host.mem, link)
    }

    /// Where a start that failed had got to.
    fn report(&self, say: &mut Say<'_>) {
        say(format_args!("wlfw: {}", self.wlfw.progress()));
        say(format_args!("{:?}", self.qrtr));
        say(format_args!(
            "mhi: {:?}; waiting: {} packets, {} messages",
            self.mhi.counts(),
            self.raw.len(),
            self.queued.len()
        ));
    }

    /// Mission mode, with the registers the rings shadow. See [`Wlfw::run`].
    pub fn run(
        &mut self,
        chip: &mut Chip<'_, '_, impl Bus, impl Memory, impl LinkRegs>,
        shadow: &[u32],
        say: &mut Say<'_>,
    ) -> Result<(), Error> {
        let now_us = chip.bus.now_us();
        let message = self.wlfw.run(
            &mut Host {
                mem: &mut *chip.mem,
                arena: &mut *chip.arena,
                firmware: chip.firmware,
                say,
                now_us,
            },
            shadow,
        )?;
        self.send(chip.bus, chip.mem, chip.link, message)
    }

    /// Queues what `wlfw.run`, `calibrate` or `stop` returned.
    pub fn send(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
        message: Vec<u8>,
    ) -> Result<(), Error> {
        self.queued.push_back(message);
        self.flush(bus, mem, link)
    }

    fn flush(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
    ) -> Result<(), Error> {
        loop {
            if self.raw.is_empty() {
                let Some(message) = self.queued.front() else {
                    return Ok(());
                };
                match self.qrtr.data(message) {
                    Ok(packet) => {
                        self.queued.pop_front();
                        self.raw.push_back(packet);
                    }
                    Err(Error::Full) => return Ok(()),
                    Err(e) => return Err(e),
                }
            }
            if let Some(packet) = self.raw.front() {
                match self.mhi.send(bus, mem, link, packet) {
                    Ok(()) => {
                        self.raw.pop_front();
                    }
                    Err(Error::Full) => return Ok(()),
                    Err(e) => return Err(e),
                }
            }
        }
    }
}

/// The longest the firmware may take from the first image to "ready".
const READY_MS: u64 = 60_000;

/// `bmllm.wifi_step=4`: the link, the chip confined, its firmware started until
/// it says it is ready, then everything off again. No radio is turned on: the
/// firmware is not put in a mode. With `country` (step 5) it is: see
/// [`crate::listen`].
pub fn trial(
    bus: &mut impl Bus,
    mem: &mut impl Memory,
    firmware: &Firmware<'_>,
    country: Option<[u8; 2]>,
    say: &mut Say<'_>,
) -> Result<(), Error> {
    let mut arena = Arena::new(mem);
    let msi = arena.take(4096, 4096)?;
    mem.write(msi, &[0; 16]);
    let mut link = Link::bring(bus, Stage::Bar, say)?;
    let result = link
        .master(bus, msi, say)
        .and_then(|()| until_ready(bus, mem, &mut arena, &mut link, firmware, country, say));
    if result.is_err() {
        if let Some((status, address)) = bus.fault() {
            say(format_args!("SMMU fault {status:#x} at {address:#x}"));
        }
    }
    say(format_args!("arena: {} KiB left", arena.left() >> 10));
    say(format_args!("stopping: chip to reset and off"));
    link.stop(bus);
    result
}

/// All that a started chip is reached with.
#[allow(missing_debug_implementations)] // the caller's own parts
pub struct Chip<'a, 'f, B, M, L = Link> {
    pub bus: &'a mut B,
    pub mem: &'a mut M,
    pub arena: &'a mut Arena,
    pub link: &'a mut L,
    pub firmware: &'a Firmware<'f>,
}

#[allow(clippy::too_many_arguments)]
fn until_ready(
    bus: &mut impl Bus,
    mem: &mut impl Memory,
    arena: &mut Arena,
    link: &mut Link,
    firmware: &Firmware<'_>,
    country: Option<[u8; 2]>,
    say: &mut Say<'_>,
) -> Result<(), Error> {
    let begun = bus.now_us();
    let mut control = Control::start(bus, mem, arena, link, firmware, false, say)?;
    let end = begun.saturating_add(READY_MS * 1000);
    let mut result = Ok(());
    while !control.wlfw.ready() {
        result = control.poll(bus, mem, arena, link, firmware, say);
        if result.is_ok() && bus.now_us() >= end {
            result = Err(Error::Timeout("firmware ready"));
        }
        if result.is_err() {
            break;
        }
        bus.delay_us(500);
    }
    if result.is_ok() {
        let ms = (bus.now_us() - begun) / 1000;
        say(format_args!("firmware ready after {ms} ms"));
        if let Some(country) = country {
            let mut chip = Chip {
                bus,
                mem,
                arena,
                link,
                firmware,
            };
            result = crate::listen::listen(&mut chip, &mut control, country, say);
        }
    }
    if result.is_err() {
        control.report(say);
    }
    if let Err(e) = control.mhi.stop(bus, link, say) {
        say(format_args!("stopping the firmware: {e:?}"));
    }
    result
}
