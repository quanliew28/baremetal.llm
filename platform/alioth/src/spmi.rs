//! Battery telemetry read over the SPMI arbiter's observer channels
//! (`bmllm.battery=probe|on`, default off). Register facts and what is not
//! certain: `docs/phase35/BATTERY.md`.
//!
//! No PMIC register is ever written. The one store in this module (checked by
//! `tools/ci/device-write-guard.py`) is an observer channel's command word,
//! and a [`cmd::Command`] can only say "read these allowed registers". The
//! arbiter's read/write channels are never mapped.
//!
//! Used at boot by core 0 and then by the main loop, which runs on core 7 by
//! default: one core at a time, never an interrupt or a panic. The probe has
//! run on the phone (`docs/phase35/BATTERY.md`).

use core::fmt::{self, Write as _};
use core::ops::Range;

use battery_telemetry::{
    microamps_from_raw, microvolts_from_raw, percent_from_raw, Estimator, PmicRead, ReadError,
    Snapshot, Unavailable, SID_PM8150, SID_PM8150B,
};
use spin_mutex::Mutex;

use self::cmd::{Command, ReadSpan};

pub mod buttons;

const CORE: u64 = 0x0C44_0000;
const CORE_SIZE: u32 = 0x1100;
const CNFG: u64 = 0x0C40_A000;
const OBSERVER: u64 = 0x0E60_0000;
/// The execution environment the device tree gives the application cores.
const EE: u64 = 0;

const APIDS: u16 = 512;
const APID_MAP: u32 = 0x900;
const OWNERS: u32 = 0x700;
// The map ends inside the core region.
const _: () = assert!(APID_MAP + 4 * APIDS as u32 <= CORE_SIZE);

const STATUS: u32 = 0x08;
const RDATA0: u32 = 0x18;
const RDATA1: u32 = 0x1C;
const DONE: u32 = 1;
const FAILURE: u32 = 1 << 1;
const DENIED: u32 = 1 << 2;
const DROPPED: u32 = 1 << 3;

const TIMEOUT_US: u64 = 1_000;
/// Ends the wait even if the clock does not move.
const MAX_POLLS: u32 = 1_000_000;
const SAMPLE_EVERY_US: u64 = 5_000_000;

/// The peripherals read, as `(slave id, address bits 15:8)`. The last one is
/// the other PMIC's scratch memory, which `probe` does not touch.
const PERIPHERALS: [(u8, u8); 10] = [
    (SID_PM8150B, 0x01),
    (SID_PM8150B, 0x40),
    (SID_PM8150B, 0x41),
    (SID_PM8150B, 0x42),
    (SID_PM8150B, 0x10),
    (SID_PM8150B, 0x13),
    (SID_PM8150B, 0x14),
    (SID_PM8150, 0xB1),
    // The buttons: power and volume down, then the pin of volume up.
    (SID_PM8150, 0x08),
    (SID_PM8150, 0xC5),
];
/// Those of them that are the battery's; the others are the buttons'.
const BATTERY: usize = 8;
const PROBE_PERIPHERALS: usize = 7;

/// The only way to make a command word: the fields cannot be set from outside.
mod cmd {
    use super::{SID_PM8150, SID_PM8150B};

    /// What may be read: `(slave id, first, last)`.
    pub const ALLOWED: [(u8, u16, u16); 13] = [
        // Revision, type and subtype.
        (SID_PM8150B, 0x0101, 0x0105),
        // State of charge and its copy.
        (SID_PM8150B, 0x4009, 0x400A),
        // Voltage, current, resistance and their copies.
        (SID_PM8150B, 0x41A0, 0x41A9),
        // Battery missing.
        (SID_PM8150B, 0x4210, 0x4210),
        // Charger state, USB and DC input.
        (SID_PM8150B, 0x1006, 0x1006),
        (SID_PM8150B, 0x1310, 0x1310),
        (SID_PM8150B, 0x1410, 0x1410),
        // The gauge's records.
        (SID_PM8150, 0xB180, 0xB192),
        // The state of power and volume down; GPIO 6: subtype, state, mode
        // and enable.
        (SID_PM8150, 0x0810, 0x0810),
        (SID_PM8150, 0xC505, 0xC505),
        (SID_PM8150, 0xC510, 0xC510),
        (SID_PM8150, 0xC540, 0xC540),
        (SID_PM8150, 0xC546, 0xC546),
    ];

    /// 1 to 8 allowed registers.
    #[derive(Clone, Copy, Debug)]
    pub struct ReadSpan {
        sid: u8,
        addr: u16,
        len: u8,
    }

    impl ReadSpan {
        pub fn new(sid: u8, addr: u16, len: usize) -> Option<Self> {
            if !(1..=8).contains(&len) {
                return None;
            }
            let last = u32::from(addr) + len as u32 - 1;
            ALLOWED
                .iter()
                .any(|&(s, from, to)| s == sid && addr >= from && last <= u32::from(to))
                .then_some(Self {
                    sid,
                    addr,
                    len: len as u8,
                })
        }

        pub fn peripheral(self) -> (u8, u8) {
            (self.sid, (self.addr >> 8) as u8)
        }

        pub fn len(self) -> usize {
            usize::from(self.len)
        }
    }

    /// An arbiter command: "extended read long" (opcode 1) of a span.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Command(u32);

    impl Command {
        pub fn read(span: ReadSpan) -> Self {
            Self((1 << 27) | (u32::from(span.addr & 0xFF) << 4) | u32::from(span.len - 1))
        }

        pub fn word(self) -> u32 {
            self.0
        }
    }
}

/// The arbiter as the reader sees it, so that the host can stand in for it.
/// Offsets are in bytes.
trait Arbiter {
    fn core(&mut self, offset: u32) -> u32;
    fn cnfg(&mut self, offset: u32) -> u32;
    /// Makes the observer channel of `apid` reachable.
    fn open(&mut self, apid: u16) -> bool;
    fn command(&mut self, apid: u16, command: Command);
    fn observer(&mut self, apid: u16, offset: u32) -> u32;
    fn now_us(&mut self) -> u64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Probe,
    On,
}

/// `bmllm.battery=probe|on`; anything else is off.
pub fn mode(bootargs: Option<&str>) -> Mode {
    let value = bootargs.and_then(|args| {
        args.split_whitespace()
            .find_map(|t| t.strip_prefix("bmllm.battery="))
    });
    match value {
        Some("probe") => Mode::Probe,
        Some("on") => Mode::On,
        _ => Mode::Off,
    }
}

type Log<'a> = &'a mut dyn FnMut(fmt::Arguments<'_>);

/// Why nothing more is read in this boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    Version(u32),
    NoChannel(u8, u8),
    Unmapped(u16),
    Read(ReadError, u8, u16, u32),
    Revision([u8; 2]),
}

impl Stop {
    fn error(self) -> ReadError {
        match self {
            Self::Read(error, ..) => error,
            Self::NoChannel(..) | Self::Unmapped(_) => ReadError::NoChannel,
            Self::Version(_) | Self::Revision(_) => ReadError::Failed,
        }
    }
}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Version(v) => write!(f, "arbiter version 0x{v:08x} is not 5"),
            Self::NoChannel(sid, periph) => {
                write!(f, "no channel for sid {sid} peripheral 0x{periph:02x}")
            }
            Self::Unmapped(apid) => write!(f, "observer page of apid {apid} not mapped"),
            Self::Read(error, sid, addr, status) => {
                let what = match error {
                    ReadError::Denied => "denied",
                    ReadError::Failed => "failed",
                    ReadError::Dropped => "dropped",
                    ReadError::Timeout => "timeout",
                    ReadError::NoChannel => "no channel",
                };
                write!(
                    f,
                    "{what} at sid {sid} addr 0x{addr:04x} status 0x{status:02x}"
                )
            }
            Self::Revision([kind, subtype]) => write!(
                f,
                "unexpected revision: type 0x{kind:02x} subtype 0x{subtype:02x}"
            ),
        }
    }
}

struct Reader<A> {
    /// For the console.
    name: &'static str,
    arbiter: A,
    /// The APID of each of [`PERIPHERALS`].
    apids: [Option<u16>; PERIPHERALS.len()],
    stopped: Option<Stop>,
    /// The stop's line has been printed.
    reported: bool,
}

impl<A: Arbiter> Reader<A> {
    fn new(arbiter: A) -> Self {
        Self::named("battery", arbiter)
    }

    fn named(name: &'static str, arbiter: A) -> Self {
        Self {
            name,
            arbiter,
            apids: [None; PERIPHERALS.len()],
            stopped: None,
            reported: false,
        }
    }

    fn stop(&mut self, why: Stop) -> ReadError {
        self.stopped.get_or_insert(why);
        why.error()
    }

    fn report(&mut self, log: Log) {
        if let (Some(why), false) = (self.stopped, self.reported) {
            self.reported = true;
            log(format_args!("BMLLM: {} stopped: {why}\n", self.name));
        }
    }

    /// Checks the version and finds the channels of those of [`PERIPHERALS`].
    /// Stores nothing.
    fn channels(&mut self, which: Range<usize>, log: Log) -> Result<(), ReadError> {
        let name = self.name;
        // Printed before the first load: a bus that hangs leaves this line last.
        log(format_args!(
            "BMLLM: {name} stage1 reading the arbiter (first access)\n"
        ));
        let version = self.arbiter.core(0);
        log(format_args!(
            "BMLLM: {name} stage1 arbiter version=0x{version:08x}\n"
        ));
        if !(0x5000_0000..0x7000_0000).contains(&version) {
            return Err(self.stop(Stop::Version(version)));
        }
        for i in which {
            let (sid, periph) = PERIPHERALS[i];
            let ppid = (u32::from(sid) << 8) | u32::from(periph);
            // Several channels may carry one peripheral: the last one this EE
            // owns, else the first.
            let mut found: Option<(u16, u32, u64)> = None;
            for apid in 0..APIDS {
                let word = self.arbiter.core(APID_MAP + 4 * u32::from(apid));
                if word == 0 || (word >> 8) & 0xFFF != ppid {
                    continue;
                }
                let owner = u64::from(self.arbiter.cnfg(OWNERS + 4 * u32::from(apid)) & 7);
                if found.is_none() || owner == EE {
                    found = Some((apid, word, owner));
                }
            }
            let Some((apid, word, owner)) = found else {
                return Err(self.stop(Stop::NoChannel(sid, periph)));
            };
            log(format_args!(
                "BMLLM: {name} stage1 sid={sid} periph=0x{periph:02x} apid={apid} owner_ee={owner} map=0x{word:08x}\n"
            ));
            self.apids[i] = Some(apid);
        }
        Ok(())
    }

    /// One transaction: command, bounded wait, data.
    fn transact(&mut self, span: ReadSpan, addr: u16, buf: &mut [u8]) -> Result<(), ReadError> {
        let (sid, periph) = span.peripheral();
        let apid = PERIPHERALS
            .iter()
            .position(|&p| p == (sid, periph))
            .and_then(|i| self.apids[i]);
        let Some(apid) = apid else {
            return Err(self.stop(Stop::NoChannel(sid, periph)));
        };
        if !self.arbiter.open(apid) {
            return Err(self.stop(Stop::Unmapped(apid)));
        }
        self.arbiter.command(apid, Command::read(span));
        let start = self.arbiter.now_us();
        let mut status = 0;
        for _ in 0..MAX_POLLS {
            status = self.arbiter.observer(apid, STATUS);
            if status & DONE != 0 || self.arbiter.now_us().saturating_sub(start) >= TIMEOUT_US {
                break;
            }
            core::hint::spin_loop();
        }
        let error = if status & DONE == 0 {
            Some(ReadError::Timeout)
        } else if status & DENIED != 0 {
            Some(ReadError::Denied)
        } else if status & FAILURE != 0 {
            Some(ReadError::Failed)
        } else if status & DROPPED != 0 {
            Some(ReadError::Dropped)
        } else {
            None
        };
        if let Some(error) = error {
            return Err(self.stop(Stop::Read(error, sid, addr, status)));
        }
        let low = self.arbiter.observer(apid, RDATA0).to_le_bytes();
        let high = if span.len() > 4 {
            self.arbiter.observer(apid, RDATA1).to_le_bytes()
        } else {
            [0; 4]
        };
        for (i, out) in buf.iter_mut().enumerate() {
            *out = if i < 4 { low[i] } else { high[i - 4] };
        }
        Ok(())
    }

    fn bytes<const N: usize>(&mut self, sid: u8, addr: u16) -> Result<[u8; N], ReadError> {
        let mut buf = [0; N];
        self.read(sid, addr, &mut buf)?;
        Ok(buf)
    }

    /// Stage 1: the channels, then the revision registers.
    fn identify(&mut self, count: usize, log: Log) -> Result<(), ReadError> {
        self.channels(0..count, log)?;
        let [rev2, rev3, rev4, kind, subtype] = self.bytes::<5>(SID_PM8150B, 0x0101)?;
        log(format_args!(
            "BMLLM: battery stage1 rev2=0x{rev2:02x} rev3=0x{rev3:02x} rev4=0x{rev4:02x} type=0x{kind:02x} subtype=0x{subtype:02x} match\n"
        ));
        Ok(())
    }

    /// A register pair and its copy, up to five times until they agree.
    fn pair(&mut self, addr: u16, copy: u16) -> Result<([u8; 2], [u8; 2]), ReadError> {
        let mut read = ([0; 2], [0; 2]);
        for _ in 0..5 {
            read = (
                self.bytes(SID_PM8150B, addr)?,
                self.bytes(SID_PM8150B, copy)?,
            );
            if read.0 == read.1 {
                break;
            }
        }
        Ok(read)
    }

    /// Stages 1 to 3, raw values beside what they decode to.
    fn probe(&mut self, log: Log) -> Result<(), ReadError> {
        self.identify(PROBE_PERIPHERALS, log)?;

        let mut soc = [0; 2];
        for _ in 0..5 {
            soc = self.bytes(SID_PM8150B, 0x4009)?;
            if soc[0] == soc[1] {
                break;
            }
        }
        log(format_args!(
            "BMLLM: battery stage2 soc_raw={} copy={} percent={}{}\n",
            soc[0],
            soc[1],
            percent_from_raw(soc[0]),
            if soc[0] == soc[1] { "" } else { " differ" }
        ));

        let (value, copy) = self.pair(0x41A0, 0x41A6)?;
        let raw = u16::from_le_bytes(value);
        let mut line = Line::new();
        let _ = write!(line, "vbatt_raw={raw} copy={}", u16::from_le_bytes(copy));
        line.field("uv", &microvolts_from_raw(raw));
        if value != copy {
            let _ = line.write_str(" differ");
        }
        log(format_args!("BMLLM: battery stage3 {}\n", line.as_str()));

        let (value, copy) = self.pair(0x41A2, 0x41A8)?;
        let raw = i16::from_le_bytes(value);
        let mut line = Line::new();
        let _ = write!(line, "ibatt_raw={raw} copy={}", i16::from_le_bytes(copy));
        line.field("ua", &microamps_from_raw(raw));
        if value != copy {
            let _ = line.write_str(" differ");
        }
        log(format_args!("BMLLM: battery stage3 {}\n", line.as_str()));

        let [charger] = self.bytes(SID_PM8150B, 0x1006)?;
        let [usb] = self.bytes(SID_PM8150B, 0x1310)?;
        let [dc] = self.bytes(SID_PM8150B, 0x1410)?;
        let [gauge] = self.bytes(SID_PM8150B, 0x4210)?;
        log(format_args!(
            "BMLLM: battery stage3 charger=0x{charger:02x} state={} usb_sts=0x{usb:02x} usb={} dc_sts=0x{dc:02x} dc={} batt_missing={}\n",
            charger & 7,
            (usb >> 4) & 1,
            (dc >> 4) & 1,
            gauge & 1
        ));
        log(format_args!("BMLLM: battery probe done\n"));
        Ok(())
    }
}

impl<A: Arbiter> PmicRead for Reader<A> {
    /// After the first failure nothing more is stored.
    fn read(&mut self, sid: u8, addr: u16, buf: &mut [u8]) -> Result<(), ReadError> {
        if let Some(why) = self.stopped {
            return Err(why.error());
        }
        // Not an allowed read: refused here, with nothing stored.
        let Some(span) = ReadSpan::new(sid, addr, buf.len()) else {
            return Err(ReadError::NoChannel);
        };
        self.transact(span, addr, buf)?;
        // Every read of the type and subtype must still name a PM8150B.
        if sid == SID_PM8150B && addr <= 0x0104 && usize::from(addr) + buf.len() > 0x0105 {
            let at = usize::from(0x0104 - addr);
            let id = [buf[at], buf[at + 1]];
            if id != [0x51, 0x20] {
                return Err(self.stop(Stop::Revision(id)));
            }
        }
        Ok(())
    }
}

/// A line built without the heap; what does not fit is cut.
struct Line {
    buf: [u8; 256],
    len: usize,
}

impl Line {
    fn new() -> Self {
        Self {
            buf: [0; 256],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    /// ` name=value`, or ` name=n/a(why)`.
    fn field<T: fmt::Display>(&mut self, name: &str, value: &Result<T, Unavailable>) {
        let _ = match value {
            Ok(v) => write!(self, " {name}={v}"),
            Err(why) => write!(self, " {name}=n/a({why:?})"),
        };
    }
}

impl fmt::Write for Line {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let n = s.len().min(self.buf.len() - self.len);
        self.buf[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

/// The reader, its history and when the next sample is due.
struct Sampler<A> {
    reader: Reader<A>,
    estimator: Estimator,
    due_us: u64,
    level: Option<(u64, Level)>,
}

/// The last sample's charge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub percent: u8,
    /// Current goes into the battery. A full one on its cable is not charging.
    pub charging: Option<bool>,
}

impl<A: Arbiter> Sampler<A> {
    /// Runs what `mode` asks for at boot. Returns the sampler only for `on`
    /// with stage 1 matched.
    fn start(mode: Mode, arbiter: A, log: Log) -> Option<Self> {
        let mut reader = Reader::new(arbiter);
        let ready = match mode {
            Mode::Off => return None,
            Mode::Probe => {
                let _ = reader.probe(log);
                false
            }
            Mode::On => reader.identify(BATTERY, log).is_ok(),
        };
        reader.report(log);
        ready.then_some(Self {
            reader,
            estimator: Estimator::new(),
            due_us: 0,
            level: None,
        })
    }

    fn poll(&mut self, now_us: u64, log: Log) {
        if self.reader.stopped.is_some() || now_us < self.due_us {
            return;
        }
        self.due_us = now_us.saturating_add(SAMPLE_EVERY_US);
        let s = Snapshot::read(&mut self.reader, now_us / 1000);
        self.level = s.percent.value.ok().map(|percent| {
            use battery_telemetry::ChargerState as C;
            let into = |c| matches!(c, C::Trickle | C::Precharge | C::FullOn | C::Taper);
            let charging = s.charger.value.ok().map(into);
            (now_us, Level { percent, charging })
        });
        let left = self.estimator.update(&s);
        let mut line = Line::new();
        line.field("percent", &s.percent.value);
        line.field("uv", &s.microvolts.value);
        line.field("ua", &s.microamps.value);
        match s.charger.value {
            Ok(state) => {
                let _ = write!(line, " charger={state:?}");
            }
            Err(why) => {
                let _ = write!(line, " charger=n/a({why:?})");
            }
        }
        line.field("usb", &s.usb_present.value);
        line.field("dc", &s.dc_present.value);
        line.field("full_mah", &s.full_milliamp_hours.value);
        line.field("cycles", &s.cycles.value);
        let _ = match left {
            Ok(run) => write!(line, " left_min={}", run.minutes),
            Err(why) => write!(line, " left_min=n/a({why:?})"),
        };
        log(format_args!("BMLLM: battery{}\n", line.as_str()));
        self.reader.report(log);
    }
}

impl<A> Sampler<A> {
    /// A sample three times overdue tells nothing of now.
    fn level(&self, now_us: u64) -> Option<Level> {
        let (at, level) = self.level?;
        (now_us.saturating_sub(at) <= 3 * SAMPLE_EVERY_US).then_some(level)
    }
}

/// The hardware. Its pages are mapped only as they are needed.
struct Hardware;

impl Hardware {
    fn load(address: u64) -> u32 {
        // SAFETY: the callers pass an aligned register in a page of the
        // arbiter that `Hardware` has mapped Device.
        unsafe { crate::mmio::read32(address as usize) }
    }

    fn channel(apid: u16) -> u64 {
        OBSERVER + 0x10000 * EE + 0x80 * u64::from(apid)
    }
}

impl Arbiter for Hardware {
    fn core(&mut self, offset: u32) -> u32 {
        Self::load(CORE + u64::from(offset))
    }

    fn cnfg(&mut self, offset: u32) -> u32 {
        Self::load(CNFG + u64::from(offset))
    }

    fn open(&mut self, apid: u16) -> bool {
        apid < APIDS && crate::mmu::map_arbiter_page(Self::channel(apid) & !0xFFF, true).is_ok()
    }

    fn command(&mut self, apid: u16, command: Command) {
        // SAFETY: the command register of an observer channel that `open`
        // mapped; a `Command` only asks for a read.
        unsafe { crate::mmio::write32(Self::channel(apid) as usize, command.word()) }
    }

    fn observer(&mut self, apid: u16, offset: u32) -> u32 {
        Self::load(Self::channel(apid) + u64::from(offset))
    }

    fn now_us(&mut self) -> u64 {
        crate::failsafe::now_us()
    }
}

static SAMPLER: Mutex<Option<Sampler<Hardware>>> = Mutex::new(None);

fn console(args: fmt::Arguments<'_>) {
    crate::uart::print(args);
}

/// Core and ownership registers, read-only for the CPU.
fn map(name: &str) -> bool {
    for page in [CORE, CORE + 0x1000, CNFG] {
        if crate::mmu::map_arbiter_page(page, false).is_err() {
            console(format_args!(
                "BMLLM: {name} stopped: page 0x{page:08x} not mapped\n"
            ));
            return false;
        }
    }
    true
}

/// At boot, on core 0, after the MMU is on and the console is up.
pub fn configure(bootargs: Option<&str>) {
    let mode = mode(bootargs);
    if mode == Mode::Off {
        return;
    }
    if !map("battery") {
        return;
    }
    *SAMPLER.lock() = Sampler::start(mode, Hardware, &mut console);
}

/// From the main loop, on whichever core runs it: a sample every 5 s with `bmllm.battery=on`,
/// otherwise nothing.
pub fn poll() {
    if let Some(sampler) = SAMPLER.lock().as_mut() {
        sampler.poll(crate::failsafe::now_us(), &mut console);
    }
}

/// The battery's charge, with `bmllm.battery=on` and a sample not long ago.
pub fn level() -> Option<Level> {
    SAMPLER.lock().as_ref()?.level(crate::failsafe::now_us())
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::collections::BTreeMap;
    use std::string::{String, ToString};
    use std::vec::Vec;

    use super::cmd::ALLOWED;
    use super::*;

    /// An arbiter with a map table and PMIC registers behind it.
    pub(super) struct Sim {
        version: u32,
        /// APID to (slave, peripheral, owner).
        map: BTreeMap<u16, (u8, u8, u32)>,
        pub(super) regs: BTreeMap<(u8, u16), u8>,
        /// The status every command ends with; 0 never ends.
        pub(super) status: u32,
        /// Registers that end with another status.
        bad: BTreeMap<(u8, u16), u32>,
        /// `(apid, command word)`, in order.
        commands: Vec<(u16, u32)>,
        pending: (u32, [u8; 8]),
        clock: u64,
    }

    impl Sim {
        /// Full, on a charger: Android's figures of 2026-12-15 as raw values.
        pub(super) fn good() -> Self {
            let mut sim = Self {
                version: 0x5000_0000,
                map: BTreeMap::new(),
                regs: BTreeMap::new(),
                status: DONE,
                bad: BTreeMap::new(),
                commands: Vec::new(),
                pending: (0, [0; 8]),
                clock: 0,
            };
            for (i, &(sid, periph)) in PERIPHERALS.iter().enumerate() {
                sim.map.insert(40 * i as u16 + 3, (sid, periph, 0));
            }
            sim.set(2, 0x0101, &[0, 0, 2, 0x51, 0x20]);
            sim.set(2, 0x4009, &[255, 255]);
            for addr in [0x41A0, 0x41A6] {
                sim.set(2, addr, &35922u16.to_le_bytes());
            }
            for addr in [0x41A2, 0x41A8] {
                sim.set(2, addr, &6i16.to_le_bytes());
            }
            sim.set(2, 0x4210, &[0]);
            sim.set(2, 0x1006, &[5]);
            sim.set(2, 0x1310, &[0x10]);
            sim.set(2, 0x1410, &[0]);
            sim.set(0, 0xB180, &[0xA5]);
            sim.set(0, 0xB191, &3446u16.to_le_bytes());
            for i in 0..8 {
                sim.set(0, 0xB181 + 2 * i, &11u16.to_le_bytes());
            }
            sim
        }

        fn set(&mut self, sid: u8, addr: u16, bytes: &[u8]) {
            for (i, &b) in bytes.iter().enumerate() {
                self.regs.insert((sid, addr + i as u16), b);
            }
        }
    }

    impl Arbiter for &mut Sim {
        fn core(&mut self, offset: u32) -> u32 {
            assert!(offset < CORE_SIZE);
            if offset == 0 {
                return self.version;
            }
            if offset < APID_MAP {
                return 0;
            }
            let apid = ((offset - APID_MAP) / 4) as u16;
            self.map.get(&apid).map_or(0, |&(sid, periph, _)| {
                (u32::from(sid) << 16) | (u32::from(periph) << 8) | (1 << 24)
            })
        }

        fn cnfg(&mut self, offset: u32) -> u32 {
            assert!(offset < 0x1000);
            let apid = ((offset - OWNERS) / 4) as u16;
            self.map.get(&apid).map_or(0, |m| m.2)
        }

        fn open(&mut self, apid: u16) -> bool {
            apid < APIDS
        }

        fn command(&mut self, apid: u16, command: Command) {
            let word = command.word();
            assert_eq!(word >> 27, 1, "not a read");
            self.commands.push((apid, word));
            let (sid, periph, _) = self.map[&apid];
            let addr = (u16::from(periph) << 8) | ((word >> 4) & 0xFF) as u16;
            let len = (word & 7) as u16 + 1;
            let mut data = [0; 8];
            for i in 0..len {
                data[usize::from(i)] = self.regs.get(&(sid, addr + i)).copied().unwrap_or(0);
            }
            let status = self.bad.get(&(sid, addr)).copied().unwrap_or(self.status);
            self.pending = (status, data);
        }

        fn observer(&mut self, _: u16, offset: u32) -> u32 {
            let (status, d) = self.pending;
            match offset {
                STATUS => status,
                RDATA0 => u32::from_le_bytes([d[0], d[1], d[2], d[3]]),
                RDATA1 => u32::from_le_bytes([d[4], d[5], d[6], d[7]]),
                _ => panic!("offset {offset:#x}"),
            }
        }

        fn now_us(&mut self) -> u64 {
            self.clock += 10;
            self.clock
        }
    }

    /// Runs `mode` at boot, then `samples` polls 5 s apart.
    fn run(sim: &mut Sim, mode: Mode, samples: u64) -> String {
        let mut out = String::new();
        let mut log = |args: fmt::Arguments<'_>| out.push_str(&args.to_string());
        if let Some(mut sampler) = Sampler::start(mode, sim, &mut log) {
            for i in 0..samples {
                sampler.poll(1 + i * SAMPLE_EVERY_US, &mut log);
                sampler.poll(2 + i * SAMPLE_EVERY_US, &mut log);
            }
        }
        out
    }

    fn count(text: &str, needle: &str) -> usize {
        text.matches(needle).count()
    }

    #[test]
    fn the_level_is_of_a_sample_not_long_ago() {
        let mut log = |_: fmt::Arguments<'_>| {};
        let mut sim = Sim::good();
        let mut sampler = Sampler::start(Mode::On, &mut sim, &mut log).unwrap();
        assert_eq!(sampler.level(0), None, "nothing sampled");
        sampler.poll(1, &mut log);
        let full = Level {
            percent: 100,
            charging: Some(false),
        };
        assert_eq!(sampler.level(1), Some(full));
        assert_eq!(sampler.level(2 + 3 * SAMPLE_EVERY_US), None, "too old");
        sampler.reader.arbiter.set(2, 0x1006, &[3]);
        sampler.poll(1 + SAMPLE_EVERY_US, &mut log);
        let level = sampler.level(1 + SAMPLE_EVERY_US).unwrap();
        assert_eq!(level.charging, Some(true));
        sampler.reader.arbiter.status = 0;
        sampler.poll(1 + 2 * SAMPLE_EVERY_US, &mut log);
        assert_eq!(sampler.level(1 + 2 * SAMPLE_EVERY_US), None, "not read");
    }

    #[test]
    fn only_the_listed_reads_can_be_built() {
        let mut built = 0u32;
        for sid in 0..16u8 {
            for addr in 0..=u16::MAX {
                for len in 0..=9usize {
                    if let Some(span) = ReadSpan::new(sid, addr, len) {
                        built += 1;
                        assert!((1..=8).contains(&len));
                        assert!((0..len as u32).all(|i| {
                            let at = u32::from(addr) + i;
                            matches!(
                                (sid, at),
                                (2, 0x0101..=0x0105)
                                    | (2, 0x4009..=0x400A)
                                    | (2, 0x41A0..=0x41A9)
                                    | (2, 0x4210 | 0x1006 | 0x1310 | 0x1410)
                                    | (0, 0xB180..=0xB192)
                                    | (0, 0x0810 | 0xC505 | 0xC510 | 0xC540 | 0xC546)
                            )
                        }));
                        let word = Command::read(span).word();
                        assert_eq!(word >> 27, 1);
                        assert_eq!(word & 7, len as u32 - 1);
                        assert_eq!((word >> 4) & 0xFF, u32::from(addr & 0xFF));
                        assert_eq!(word & 0x07FF_F000, 0);
                    }
                }
            }
        }
        // Every span of up to 8 registers inside a range of n.
        let expected: u32 = ALLOWED
            .iter()
            .map(|&(_, from, to)| {
                let n = u32::from(to - from) + 1;
                (1..=n.min(8)).map(|len| n - len + 1).sum::<u32>()
            })
            .sum();
        assert_eq!(built, expected);
    }

    #[test]
    fn a_read_outside_the_list_stores_nothing() {
        let mut sim = Sim::good();
        let mut reader = Reader::new(&mut sim);
        reader.channels(0..PERIPHERALS.len(), &mut |_| {}).unwrap();
        // The temperature candidates among them.
        for (sid, addr) in [(2, 0x4288), (2, 0x4150), (2, 0x4340), (0, 0x4009)] {
            assert!(reader.read(sid, addr, &mut [0; 2]).is_err());
        }
        assert_eq!(reader.stopped, None);
        assert!(sim.commands.is_empty());
    }

    #[test]
    fn mode_is_off_unless_asked_exactly() {
        assert_eq!(mode(None), Mode::Off);
        assert_eq!(mode(Some("bmllm.mode=tui")), Mode::Off);
        assert_eq!(mode(Some("bmllm.battery=probe")), Mode::Probe);
        assert_eq!(mode(Some("a bmllm.battery=on b")), Mode::On);
        for other in ["off", "ON", "probe,on", "1", ""] {
            let args = std::format!("bmllm.battery={other}");
            assert_eq!(mode(Some(&args)), Mode::Off, "{other}");
        }
        let mut sim = Sim::good();
        assert_eq!(run(&mut sim, Mode::Off, 3), "");
        assert!(sim.commands.is_empty());
    }

    #[test]
    fn probe_prints_three_stages_once() {
        let mut sim = Sim::good();
        let out = run(&mut sim, Mode::Probe, 3);
        for line in [
            "stage1 arbiter version=0x50000000\n",
            "stage1 sid=2 periph=0x01 apid=3 owner_ee=0 map=0x01020100\n",
            "stage1 rev2=0x00 rev3=0x00 rev4=0x02 type=0x51 subtype=0x20 match\n",
            "stage2 soc_raw=255 copy=255 percent=100\n",
            "stage3 vbatt_raw=35922 copy=35922 uv=4384998\n",
            "stage3 ibatt_raw=6 copy=6 ua=2929\n",
            "stage3 charger=0x05 state=5 usb_sts=0x10 usb=1 dc_sts=0x00 dc=0 batt_missing=0\n",
            "probe done\n",
        ] {
            assert_eq!(count(&out, line), 1, "{line}{out}");
        }
        assert!(!out.contains("sid=0"), "{out}");
        assert!(!out.contains("stopped"), "{out}");
        // Stage 1's map lines come before anything that needs a command.
        assert!(out.find("periph=0x14").unwrap() < out.find("rev2=").unwrap());
        assert_eq!(sim.commands.len(), 10);
    }

    #[test]
    fn on_samples_every_five_seconds() {
        let mut sim = Sim::good();
        let out = run(&mut sim, Mode::On, 3);
        let line = "BMLLM: battery percent=100 uv=4384998 ua=2929 charger=Done usb=true dc=false \
                    full_mah=3446 cycles=11 left_min=n/a(NotDischarging)\n";
        assert_eq!(count(&out, line), 3, "{out}");
    }

    #[test]
    fn unplugged_gives_a_time_left_after_history() {
        let mut sim = Sim::good();
        sim.set(2, 0x4009, &[128, 128]);
        for addr in [0x41A2, 0x41A8] {
            sim.set(2, addr, &1024i16.to_le_bytes());
        }
        sim.set(2, 0x1310, &[0]);
        let out = run(&mut sim, Mode::On, 16);
        assert_eq!(count(&out, "usb=false"), 16, "{out}");
        assert_eq!(count(&out, "left_min=n/a(TooShort)"), 15, "{out}");
        assert_eq!(count(&out, "left_min=206"), 1, "{out}");
    }

    #[test]
    fn each_failure_stops_the_boot_with_one_line() {
        for (status, word) in [
            (DONE | DENIED, "denied"),
            (DONE | FAILURE, "failed"),
            (DONE | DROPPED, "dropped"),
            (0, "timeout"),
        ] {
            for mode in [Mode::Probe, Mode::On] {
                let mut sim = Sim::good();
                sim.status = status;
                let out = run(&mut sim, mode, 5);
                let line = std::format!("battery stopped: {word} at sid 2 addr 0x0101");
                assert_eq!(count(&out, &line), 1, "{out}");
                assert_eq!(sim.commands.len(), 1);
                // A stuck channel is given up on after 1 ms.
                assert!(sim.clock <= TIMEOUT_US + 20);
            }
        }
    }

    #[test]
    fn a_failure_while_sampling_stops_later_samples() {
        let mut sim = Sim::good();
        sim.bad.insert((2, 0x1006), DONE | DENIED);
        let out = run(&mut sim, Mode::On, 4);
        assert_eq!(count(&out, "battery percent="), 1, "{out}");
        assert_eq!(count(&out, "stopped: denied at sid 2 addr 0x1006"), 1);
        assert!(out.contains("uv=4384998"), "{out}");
        assert!(out.contains("usb=n/a(Read(Denied))"), "{out}");
        let last = sim.commands.last().unwrap();
        assert_eq!((last.1 >> 4) & 0xFF, 0x06, "a command after the failure");
    }

    #[test]
    fn a_wrong_version_stores_nothing() {
        for version in [0x3000_0000, 0x7000_0000, 0xFFFF_FFFF, 0] {
            let mut sim = Sim::good();
            sim.version = version;
            let out = run(&mut sim, Mode::On, 3);
            assert_eq!(count(&out, "stopped: arbiter version"), 1, "{out}");
            assert!(sim.commands.is_empty());
        }
    }

    #[test]
    fn a_missing_channel_stores_nothing() {
        let mut sim = Sim::good();
        sim.map.retain(|_, m| m.1 != 0x41);
        let out = run(&mut sim, Mode::Probe, 0);
        assert!(out.contains("stopped: no channel for sid 2 peripheral 0x41"));
        assert!(sim.commands.is_empty());
    }

    #[test]
    fn an_unexpected_revision_stops_everything() {
        for (addr, value) in [(0x0104, 0x50), (0x0105, 0x1E)] {
            for mode in [Mode::Probe, Mode::On] {
                let mut sim = Sim::good();
                sim.set(2, addr, &[value]);
                let out = run(&mut sim, mode, 3);
                assert_eq!(count(&out, "stopped: unexpected revision"), 1, "{out}");
                assert_eq!(sim.commands.len(), 1);
                assert!(!out.contains("stage2"));
            }
        }
    }

    #[test]
    fn of_duplicate_channels_the_owned_one_is_used() {
        let mut sim = Sim::good();
        // Peripheral 0x01 is at APID 3 (owned by EE 0).
        sim.map.insert(1, (2, 0x01, 3));
        sim.map.insert(500, (2, 0x01, 2));
        let out = run(&mut sim, Mode::Probe, 0);
        assert!(out.contains("periph=0x01 apid=3 owner_ee=0"), "{out}");
        // With none of them owned, the first.
        sim.map.get_mut(&3).unwrap().2 = 1;
        let out = run(&mut sim, Mode::Probe, 0);
        assert!(out.contains("periph=0x01 apid=1 owner_ee=3"), "{out}");
    }

    #[test]
    fn copies_that_differ_are_said_not_believed() {
        let mut sim = Sim::good();
        sim.set(2, 0x4009, &[100, 101]);
        sim.set(2, 0x41A6, &[0]);
        let out = run(&mut sim, Mode::Probe, 0);
        assert!(
            out.contains("soc_raw=100 copy=101 percent=39 differ"),
            "{out}"
        );
        assert!(out.contains("uv=4384998 differ"), "{out}");
        assert!(out.contains("probe done"), "{out}");
        let out = run(&mut sim, Mode::On, 1);
        assert!(
            out.contains("percent=n/a(Incoherent) uv=n/a(Incoherent)"),
            "{out}"
        );
    }
}
