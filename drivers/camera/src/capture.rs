//! The steps: look, identify, the test pattern, and a sensor's frames.

use alloc::vec::Vec;

use image_prep::Rgb;

use crate::exposure::{self, Exposure};
use crate::hw::{reg, undo_plain, Block, Hw, Journal, Undo};
use crate::mem::{Layout, Memory, FILL};
use crate::path::Source;
use crate::queue::Queue;
use crate::sensor::Sensor;
use crate::table::Table;
use crate::{clocks, csiphy, isp, mem, path, pm8008, power, smmu, Error};

/// Where each step says what it will touch and what it found.
pub type Say<'a> = dyn FnMut(core::fmt::Arguments<'_>) + 'a;

/// The test pattern's size.
const PATTERN: (u32, u32) = (1600, 1200);
/// How long a frame is waited for, in polls of 2 ms.
const FRAME_POLLS: u32 = 1000;
/// A sensor gets this long after its stream stops.
const STREAM_OFF_US: u32 = 30_000;
/// The PM8008's LDOs are looked at once in this many frames.
const HEALTH_EVERY: u32 = 30;
/// The exposure follows one frame in this many: a change shows two later.
const METER_EVERY: u32 = 3;

/// Runs the journal to its end. Goes on past a failure and reports it.
pub(crate) fn unwind(hw: &mut impl Hw, journal: &mut Journal) -> Result<(), Error> {
    let mut result = Ok(());
    while let Some(undo) = journal.pop() {
        match undo {
            Undo::Pm8008Off { ldo } => {
                if !pm8008::undo_ldo(hw, ldo) {
                    result = Err(Error::NotPutBack("a PM8008 LDO may still be on"));
                }
            }
            Undo::Pm8008Enable { old } => {
                if !pm8008::undo_enable(hw, old) {
                    result = Err(Error::NotPutBack("the PM8008's chip enable"));
                }
            }
            Undo::RailOff(name, mv) => {
                if !hw.rail(name, mv, false) {
                    result = Err(Error::NotPutBack("an RPMh rail"));
                }
            }
            other => undo_plain(hw, other),
        }
    }
    result
}

/// Runs `work`, then puts everything back whatever it said. The first error
/// is the one returned.
fn bracket<H: Hw, T>(
    hw: &mut H,
    say: &mut Say<'_>,
    work: impl FnOnce(&mut H, &mut Journal, &mut Say<'_>) -> Result<T, Error>,
) -> Result<T, Error> {
    let mut journal = Journal::default();
    let result = work(hw, &mut journal, say);
    if let Err(e) = &result {
        say(format_args!("stopped: {e}; putting back"));
    }
    let back = unwind(hw, &mut journal);
    match &back {
        Ok(()) => say(format_args!("put back")),
        Err(e) => say(format_args!("NOT ALL PUT BACK: {e}")),
    }
    result.and_then(|v| back.map(|()| v))
}

/// Step 1: reads only. The one thing written is the PM8008's two bus pins, to
/// ask it, when it is out of reset; they are put back.
pub fn look(hw: &mut impl Hw, sensor: Sensor, say: &mut Say<'_>) {
    let desc = sensor.desc();
    say(format_args!(
        "look: reads GCC, the pins, the SMMU, camcc if its clocks run, the PM8008 if out of reset"
    ));
    for (name, at) in [("ahb", clocks::GCC_AHB), ("xo", clocks::GCC_XO)] {
        let v = hw.read(reg(Block::Gcc, at));
        say(format_args!("GCC camera {name} {v:#010x}"));
    }
    if clocks::camcc_reachable(hw) {
        let mclk = 0x5018 + 0x1c * u32::from(desc.mclk);
        for (name, at) in [
            ("titan GDSC", clocks::TITAN_GDSC),
            ("sensor MCLK", mclk),
            ("PLL0 mode", 0),
        ] {
            let v = hw.read(clocks::camcc(at));
            say(format_args!("camcc {name} {v:#010x}"));
        }
    } else {
        say(format_args!(
            "camcc not read: its GCC clocks are not running"
        ));
    }
    for n in [desc.reset, desc.mclk_pin, desc.sda, desc.scl, 48, 49, 77] {
        let (cfg, io) = (hw.read(crate::i2c::pin(n)), hw.read(crate::i2c::pin_io(n)));
        say(format_args!("gpio{n} cfg {cfg:#05x} io {io:#x}"));
    }
    let [scr0, idr0, idr1] = smmu::ids(hw);
    say(format_args!(
        "SMMU SCR0 {scr0:#010x} IDR0 {idr0:#010x} IDR1 {idr1:#010x}"
    ));
    let s = smmu::look(hw);
    say(format_args!(
        "SMMU: {} of {} match entries free, {} contexts, unmatched streams {}, IFE streams {}{}",
        s.free_entries,
        s.match_entries,
        s.contexts,
        if s.unmatched_faults { "fault" } else { "pass" },
        if s.taken { "TAKEN" } else { "unused" },
        if s.disabled { ", SMMU OFF" } else { "" },
    ));
    if !pm8008::out_of_reset(hw) {
        return say(format_args!("PM8008 held in reset: not asked"));
    }
    match pm8008::revision(hw).and_then(|r| Ok((r, pm8008::chip_enabled(hw)?))) {
        Ok((r, on)) => say(format_args!("PM8008 revision {r:02x?}, chip enable {on}")),
        Err(e) => return say(format_args!("PM8008: {e}")),
    }
    for n in 1..=7 {
        match pm8008::ldo_state(hw, n) {
            Ok((status, mv, enable)) => say(format_args!(
                "PM8008 LDO{n}: status {status:#04x}, set {mv} mV, enable {enable:#04x}"
            )),
            Err(e) => return say(format_args!("PM8008 LDO{n}: {e}")),
        }
    }
}

fn announce_power(sensor: Sensor, say: &mut Say<'_>) {
    let d = sensor.desc();
    say(format_args!(
        "{}: will drive gpio{} (reset), gpio{} (MCLK), the I2C pins gpio{}/{} and 48/49, gpio77",
        d.name, d.reset, d.mclk_pin, d.sda, d.scl
    ));
    say(format_args!(
        "will switch on camcc's power domain and MCLK{}, the PM8008 and supplies {:?} {:?} {:?} {:?}",
        d.mclk, d.vana, d.vdig, d.vio, d.custom1
    ));
}

/// Step 2: power the sensor up, read its chip ID, power it down.
pub fn identify(
    hw: &mut impl Hw,
    sensor: Sensor,
    table: &Table,
    say: &mut Say<'_>,
) -> Result<u16, Error> {
    announce_power(sensor, say);
    bracket(hw, say, |hw, journal, say| {
        let ldos = power::up(hw, journal, sensor, table)?;
        pm8008::healthy(hw, &ldos)?;
        let id = power::chip_id(hw, sensor, table.id_mask)?;
        say(format_args!("chip ID {id:#06x}, as expected"));
        pm8008::healthy(hw, &ldos)?;
        Ok(id)
    })
}

/// What a test pattern run found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pattern {
    pub polls: u32,
    /// Bytes written past the frame.
    pub spill: u64,
    pub first: [u8; 10],
}

/// Step 3: the CSID's test pattern through IFE-lite into `memory`.
pub fn test_pattern(
    hw: &mut impl Hw,
    memory: &mut impl Memory,
    sensor: Sensor,
    allow_open: bool,
    say: &mut Say<'_>,
) -> Result<Pattern, Error> {
    let layout = Layout::new(PATTERN.0, PATTERN.1)?;
    let phy = sensor.desc().csiphy;
    say(format_args!(
        "test pattern: will switch on camcc's power domain, PLL0 and clocks, vote MMCX and MX at NOM (not taken back),"
    ));
    say(format_args!(
        "take two SMMU match entries and a context, and run CSID-lite 0 and IFE-lite 0; no sensor is powered"
    ));
    let root = mem::prepare(memory, &layout)?;
    bracket(hw, say, |hw, journal, say| {
        clocks::power_domain(hw, journal)?;
        clocks::titan(hw, journal, phy)?;
        let context = smmu::up(hw, journal, root, allow_open)?;
        let address = layout.iova(0) as u32;
        path::up(hw, journal, Source::Pattern, address, PATTERN.0, PATTERN.1)?;
        path::pattern_start(hw)?;
        let mut polls = 0;
        while !path::done(hw) {
            context.faults(hw)?;
            if polls == FRAME_POLLS {
                return Err(Error::NoFrame);
            }
            polls += 1;
            hw.delay_us(2000);
        }
        context.faults(hw)?;
        say(format_args!("a frame is written after {polls} polls"));
        Ok(polls)
    })
    .and_then(|polls| {
        // Looked at with the path down.
        let spill = mem::check(memory, &layout)?;
        let mut first = [0; 10];
        memory.read(layout.slot_at(0), &mut first);
        if first.iter().all(|&b| b == FILL) {
            return Err(Error::NoFrame);
        }
        say(format_args!(
            "guards intact, {spill} bytes past the frame; it starts {first:02x?}"
        ));
        Ok(Pattern {
            polls,
            spill,
            first,
        })
    })
}

/// How a sensor's frames are asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// The table's mode; without it the one with the fewest pixels.
    pub mode: Option<usize>,
    /// Go on although the SMMU passes streams nobody matches.
    pub allow_open_smmu: bool,
    /// Follow the light with the exposure.
    pub auto_exposure: bool,
}

fn pick(table: &Table, options: &Options) -> Result<usize, Error> {
    let pixels = |m: &crate::table::Mode| u32::from(m.width) * u32::from(m.height);
    let n = match options.mode {
        Some(n) => n,
        None => (0..table.modes.len())
            .min_by_key(|&i| pixels(&table.modes[i]))
            .ok_or(Error::Mode)?,
    };
    table.modes.get(n).map(|_| n).ok_or(Error::Mode)
}

/// A running sensor. [`Stream::poll`] never waits; [`Stream::close`] puts
/// everything back and must be called.
pub struct Stream {
    sensor: Sensor,
    table: Table,
    mode: usize,
    layout: Layout,
    journal: Journal,
    context: smmu::Context,
    ldos: Vec<u8>,
    queue: Queue,
    auto: Option<Exposure>,
    bright: u32,
    /// The slot the write master has the address of.
    writing: usize,
    /// Frames finished since it got that address.
    since: u32,
    written: [bool; 2],
    delivered: u32,
}

impl core::fmt::Debug for Stream {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Stream({}, mode {}, {:?})",
            self.sensor.desc().name,
            self.mode,
            self.queue
        )
    }
}

impl Stream {
    pub fn open(
        hw: &mut impl Hw,
        memory: &mut impl Memory,
        sensor: Sensor,
        table: Table,
        options: Options,
        say: &mut Say<'_>,
    ) -> Result<Stream, Error> {
        let n = pick(&table, &options)?;
        let mode = table.modes[n];
        let layout = Layout::new(mode.width.into(), mode.height.into())?;
        let desc = sensor.desc();
        announce_power(sensor, say);
        say(format_args!(
            "mode {n}: {}x{} on {} {}; will vote MMCX and MX at NOM (not taken back), take SMMU entries,",
            mode.width,
            mode.height,
            mode.lanes,
            if mode.cphy { "C-PHY trios" } else { "D-PHY lanes" },
        ));
        say(format_args!(
            "write the sensor's registers, run CSIPHY {}, CSID-lite 0 and IFE-lite 0, and start the sensor",
            desc.csiphy
        ));
        let root = mem::prepare(memory, &layout)?;
        let mut journal = Journal::default();
        let mut up = || -> Result<_, Error> {
            let ldos = power::up(hw, &mut journal, sensor, &table)?;
            pm8008::healthy(hw, &ldos)?;
            let id = power::chip_id(hw, sensor, table.id_mask)?;
            say(format_args!("chip ID {id:#06x}, as expected"));
            power::write(hw, sensor, &table.init)?;
            power::write(hw, sensor, &table.res[n])?;
            pm8008::healthy(hw, &ldos)?;
            clocks::titan(hw, &mut journal, desc.csiphy)?;
            let context = smmu::up(hw, &mut journal, root, options.allow_open_smmu)?;
            let source = Source::Phy {
                index: desc.csiphy,
                lanes: mode.lanes,
                lane_assign: table.lane_assign,
                cphy: mode.cphy,
            };
            let address = layout.iova(0) as u32;
            path::up(
                hw,
                &mut journal,
                source,
                address,
                layout.width,
                layout.height,
            )?;
            csiphy::up(hw, &mut journal, desc.csiphy, &table, &mode)?;
            Ok((ldos, context))
        };
        let (ldos, context) = match up() {
            Ok(v) => v,
            Err(e) => {
                say(format_args!("stopped: {e}; putting back"));
                if let Err(back) = unwind(hw, &mut journal) {
                    say(format_args!("NOT ALL PUT BACK: {back}"));
                }
                return Err(e);
            }
        };
        let mut stream = Stream {
            sensor,
            table,
            mode: n,
            layout,
            journal,
            context,
            ldos,
            queue: Queue::default(),
            auto: None,
            bright: 0,
            writing: 0,
            since: 0,
            written: [false; 2],
            delivered: 0,
        };
        if options.auto_exposure {
            stream.auto = Exposure::new(mode.frame_length);
        }
        let started = match &stream.auto {
            Some(auto) => power::write(hw, sensor, &auto.writes(sensor)),
            None => Ok(()),
        }
        .and_then(|()| power::write(hw, sensor, &stream.table.on));
        if let Err(e) = started {
            say(format_args!("stopped: {e}; putting back"));
            if let Err(back) = stream.close(hw) {
                say(format_args!("NOT ALL PUT BACK: {back}"));
            }
            return Err(e);
        }
        Ok(stream)
    }

    /// Takes a finished frame into the queue, if there is a new one. An error
    /// means: close.
    ///
    /// A new address counts from some later frame on, so a slot is read only
    /// after two frames have finished since the address left it.
    pub fn poll(&mut self, hw: &mut impl Hw, memory: &mut impl Memory) -> Result<bool, Error> {
        self.context.faults(hw)?;
        if !path::done(hw) {
            return Ok(false);
        }
        self.since += 1;
        let mut queued = false;
        let mut address = self.writing;
        if self.since >= 2 {
            let other = 1 - self.writing;
            if self.written[other] {
                self.take(hw, memory, other)?;
                queued = true;
            }
            (address, self.writing, self.since) = (other, other, 0);
        }
        self.written[self.writing] = true;
        path::next(hw, self.layout.iova(address) as u32);
        Ok(queued)
    }

    fn take(
        &mut self,
        hw: &mut impl Hw,
        memory: &mut impl Memory,
        slot: usize,
    ) -> Result<(), Error> {
        if self.delivered.is_multiple_of(HEALTH_EVERY) {
            pm8008::healthy(hw, &self.ldos)?;
        }
        self.delivered = self.delivered.wrapping_add(1);
        let len = self.layout.frame as usize;
        let mut frame = self.queue.spare();
        frame.clear();
        frame.try_reserve_exact(len).map_err(|_| Error::Memory)?;
        frame.resize(len, 0);
        let at = self.layout.slot_at(slot);
        memory.flush(at, self.layout.frame);
        memory.read(at, &mut frame);
        if self.delivered.is_multiple_of(METER_EVERY) {
            self.expose(hw, &frame)?;
        }
        self.queue.push(frame);
        Ok(())
    }

    fn expose(&mut self, hw: &mut impl Hw, frame: &[u8]) -> Result<(), Error> {
        let stride = self.layout.stride as usize;
        let (Some(auto), Some((mean, clipped))) = (&mut self.auto, exposure::meter(frame, stride))
        else {
            return Ok(());
        };
        self.bright = mean;
        if auto.follow(mean, clipped) {
            power::write(hw, self.sensor, &auto.writes(self.sensor))?;
        }
        Ok(())
    }

    /// The newest frame as upright RGB of at most `max_pixels`.
    pub fn picture(&mut self, max_pixels: usize) -> Option<Result<Rgb, Error>> {
        let frame = self.queue.latest()?;
        let mode = &self.table.modes[self.mode];
        let raw = isp::Raw {
            data: &frame,
            width: mode.width.into(),
            height: mode.height.into(),
            stride: self.layout.stride as usize,
            cfa: mode.cfa,
        };
        let roll = self.sensor.desc().roll;
        Some(isp::develop(&raw, roll, max_pixels).map_err(Error::Isp))
    }

    /// Lines, gain in 1/256 and the last measured brightness of 0..=239.
    pub fn exposure(&self) -> Option<(u32, u32, u32)> {
        let auto = self.auto.as_ref()?;
        Some((auto.lines, auto.gain, self.bright))
    }

    pub fn dropped(&self) -> u64 {
        self.queue.dropped()
    }

    /// Stops the sensor and puts everything back.
    pub fn close(mut self, hw: &mut impl Hw) -> Result<(), Error> {
        let off = power::write(hw, self.sensor, &self.table.off);
        hw.delay_us(STREAM_OFF_US);
        unwind(hw, &mut self.journal).and(off)
    }
}

/// Steps 4 and 5: opens the stream, delivers `count` pictures to `each`, and
/// closes it.
#[allow(clippy::too_many_arguments)]
pub fn capture(
    hw: &mut impl Hw,
    memory: &mut impl Memory,
    sensor: Sensor,
    table: Table,
    options: Options,
    count: u32,
    max_pixels: usize,
    each: &mut dyn FnMut(u32, Rgb),
    say: &mut Say<'_>,
) -> Result<(), Error> {
    let mut stream = Stream::open(hw, memory, sensor, table, options, say)?;
    let mut run = || -> Result<(), Error> {
        for i in 0..count {
            let mut polls = 0;
            while !stream.poll(hw, memory)? {
                if polls == FRAME_POLLS {
                    return Err(Error::NoFrame);
                }
                polls += 1;
                hw.delay_us(2000);
            }
            if let Some(picture) = stream.picture(max_pixels) {
                each(i, picture?);
            }
        }
        Ok(())
    };
    let result = run();
    if let Err(e) = &result {
        say(format_args!("stopped: {e}; putting back"));
    }
    let layout = stream.layout;
    let back = stream.close(hw);
    match &back {
        Ok(()) => say(format_args!("put back")),
        Err(e) => say(format_args!("NOT ALL PUT BACK: {e}")),
    }
    result?;
    back?;
    let spill = mem::check(memory, &layout)?;
    say(format_args!(
        "guards intact, at most {spill} bytes past a frame"
    ));
    Ok(())
}
