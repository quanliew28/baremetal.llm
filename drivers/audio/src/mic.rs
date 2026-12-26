//! The main microphone (`bmllm.mic=N`), in steps:
//!
//! 1. a look: registers read, nothing written;
//! 2. the codec answers on SoundWire with its id;
//! 3. listened to for a while, the level only said;
//! 4. 16 kHz mono in `pcm` frames for the voice conversation.
//!
//! Every step begins with the DSP's votes and clocks and ends by giving back
//! all of it. Nothing of the sound is kept or logged.

use alloc::vec::Vec;

use pcm::convert;
use pcm::frame::Header;
use pcm::resample::{Method, Resampler};

use crate::codec::{Codec, TX_ID};
use crate::journal::Journal;
use crate::swr::{self, Device, Master};
use crate::{lpass, pins, Bus, Dsp, DspError, Fault, Log};

/// Listening, at least and at most.
pub const LISTEN_DEFAULT_S: u32 = 10;
pub const LISTEN_MAX_S: u32 = 30;
/// Samples at 16 kHz in one frame: 20 ms.
pub const FRAME: usize = 320;
const READ: usize = 960;
/// The first samples must have come by now.
const SILENT_US: u64 = 1_500_000;
/// The longest [`Capture`], in samples at 16 kHz.
pub const CAPTURE_MAX: usize = LISTEN_MAX_S as usize * 16_000;

/// Takes the frames of step 4.
pub trait Sink {
    /// A header and its payload. Says whether to go on.
    fn frame(&mut self, header: &Header, payload: &[u8]) -> bool;
}

/// Runs step `step` for at most `seconds` (3 and 4).
#[allow(clippy::too_many_arguments)]
pub fn run(
    step: u32,
    seconds: u32,
    bus: &mut impl Bus,
    dsp: Option<&mut dyn Dsp>,
    sink: Option<&mut dyn Sink>,
    log: &mut dyn Log,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<(), Fault> {
    if step == 0 {
        return Ok(());
    }
    let Some(dsp) = dsp else {
        log.line(format_args!(
            "mic {step}: needs the audio DSP's votes and clocks: nothing touched"
        ));
        return Err(Fault::Dsp(DspError::NotReady));
    };
    log.line(format_args!(
        "mic {step}: will ask the DSP for two votes and the TX clocks"
    ));
    dsp.lpass_on()?;
    let mut state = State::default();
    let result = state.steps(step, seconds, bus, dsp, sink, log, cancel);
    state.undo(bus, dsp);
    log.line(format_args!("mic {step}: all given back"));
    result
}

#[derive(Default)]
struct State {
    pins: Journal,
    clocks: Journal,
    decimator: Journal,
    master: Master,
    capture: bool,
    /// Muted 0, unmuted 1, settled 2.
    stage: u8,
}

impl State {
    /// In the reverse order of the way up.
    fn undo(&mut self, bus: &mut impl Bus, dsp: &mut dyn Dsp) {
        if core::mem::take(&mut self.capture) {
            dsp.capture_close();
        }
        if !self.decimator.is_empty() {
            lpass::quiet(bus, &mut self.decimator);
            self.decimator.restore(bus);
        }
        self.master.stop(bus);
        self.clocks.restore(bus);
        self.pins.restore(bus);
        dsp.lpass_off();
    }

    #[allow(clippy::too_many_arguments)]
    fn steps(
        &mut self,
        step: u32,
        seconds: u32,
        bus: &mut impl Bus,
        dsp: &mut dyn Dsp,
        sink: Option<&mut dyn Sink>,
        log: &mut dyn Log,
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<(), Fault> {
        if step == 1 {
            return look(bus, log);
        }
        log.line(format_args!(
            "mic {step}: will release the codec's reset (GPIO32), mux LPASS pins 0-2, \
             start the TX macro's clocks and the SoundWire master"
        ));
        let device = self.find(bus, log)?;
        if step == 2 {
            return Ok(());
        }
        log.line(format_args!(
            "mic {step}: will set up the codec, ADC1 and decimator 0, and open the DSP's capture"
        ));
        self.record(device, bus, dsp)?;
        let listen = seconds.clamp(1, LISTEN_MAX_S);
        let sink = sink.filter(|_| step >= 4);
        listen_for(listen, bus, dsp, self, device, sink, log, cancel)
    }

    fn codec(&mut self, device: Device) -> Codec<'_> {
        Codec {
            master: &mut self.master,
            device,
        }
    }

    /// The codec out of reset and answering on SoundWire.
    fn find(&mut self, bus: &mut impl Bus, log: &mut dyn Log) -> Result<Device, Fault> {
        pins::codec_release(bus, &mut self.pins)?;
        pins::soundwire_on(bus, &mut self.pins)?;
        lpass::clocks_on(bus, &mut self.clocks)?;
        self.master.start(bus)?;
        bus.delay_us(5_000);
        let device = self.master.wait_for(bus, TX_ID)?;
        let mut codec = self.codec(device);
        codec.greet(bus);
        let id = codec.chip_id(bus)?;
        log.line(format_args!(
            "mic: the codec is device {} on SoundWire, chip id {id:02x?}",
            device.0
        ));
        Ok(device)
    }

    /// Codec, decimator and the DSP's capture, still muted.
    fn record(
        &mut self,
        device: Device,
        bus: &mut impl Bus,
        dsp: &mut dyn Dsp,
    ) -> Result<(), Fault> {
        lpass::check_version(bus)?;
        self.codec(device).init(bus)?;
        dsp.capture_open()?;
        self.capture = true;
        lpass::decimator_on(bus, &mut self.decimator)?;
        self.codec(device).adc1_on(bus)?;
        self.codec(device).datapath_on(bus)
    }

    /// Unmutes and lets the filter go, at their times after the start. True
    /// once both are done: what is heard before is dropped.
    fn settle(&mut self, device: Device, elapsed: u64, bus: &mut impl Bus) -> Result<bool, Fault> {
        if self.stage == 0 && elapsed >= 200_000 {
            lpass::unmute(bus, &mut self.decimator)?;
            self.stage = 1;
        }
        if self.stage == 1 && elapsed >= 300_000 {
            self.codec(device).settled(bus)?;
            lpass::settle(bus, &mut self.decimator)?;
            self.stage = 2;
        }
        Ok(self.stage == 2)
    }
}

/// The microphone held open and read a piece at a time.
pub struct Capture {
    state: State,
    device: Device,
    resampler: Resampler,
    start: u64,
    heard: u64,
    taken: usize,
    open: bool,
}

/// No sound in it.
impl core::fmt::Debug for Capture {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Capture")
            .field("taken", &self.taken)
            .finish_non_exhaustive()
    }
}

impl Capture {
    /// Opens it, muted. Blocks for about 0.1 s and the DSP's answers; every
    /// wait inside is bounded.
    pub fn open(bus: &mut impl Bus, dsp: &mut dyn Dsp, log: &mut dyn Log) -> Result<Self, Fault> {
        let resampler = Resampler::new(48_000, 16_000, Method::Sinc)
            .map_err(|_| Fault::Limit("no memory for the resampler"))?;
        log.line(format_args!(
            "mic: will ask the DSP for votes and clocks, release the codec (GPIO32), \
             run SoundWire and ADC1 and open the DSP's capture"
        ));
        dsp.lpass_on()?;
        let mut state = State::default();
        let up = state.find(bus, log).and_then(|device| {
            state.record(device, bus, dsp)?;
            Ok(device)
        });
        match up {
            Ok(device) => {
                let start = bus.now_us();
                Ok(Self {
                    state,
                    device,
                    resampler,
                    start,
                    heard: start,
                    taken: 0,
                    open: true,
                })
            }
            Err(fault) => {
                state.undo(bus, dsp);
                Err(fault)
            }
        }
    }

    /// Whether what is said now is kept: from 0.3 s after [`Self::open`].
    pub fn listening(&self) -> bool {
        self.open && self.state.stage == 2
    }

    /// Appends what has come, as 16 kHz mono, and never waits. At most
    /// [`CAPTURE_MAX`] samples in all. A fault closes the capture.
    pub fn read(
        &mut self,
        bus: &mut impl Bus,
        dsp: &mut dyn Dsp,
        into: &mut Vec<i16>,
    ) -> Result<usize, Fault> {
        if !self.open {
            return Err(Fault::Limit("the microphone is closed"));
        }
        let result = self.take(bus, dsp, into);
        if result.is_err() {
            self.close(bus, dsp);
        }
        result
    }

    fn take(
        &mut self,
        bus: &mut impl Bus,
        dsp: &mut dyn Dsp,
        into: &mut Vec<i16>,
    ) -> Result<usize, Fault> {
        let now = bus.now_us();
        let settled = self
            .state
            .settle(self.device, now.wrapping_sub(self.start), bus)?;
        let mut read = [0i16; READ];
        let n = dsp.capture_read(&mut read)?.min(READ);
        if n == 0 {
            if now.wrapping_sub(self.heard) > SILENT_US {
                return Err(Fault::Timeout("microphone samples"));
            }
            return Ok(0);
        }
        self.heard = now;
        if !settled {
            return Ok(0);
        }
        let mut scaled = [0.0f32; READ];
        let n = convert::i16_to_f32(&read[..n], &mut scaled);
        let before = into.len();
        let room = CAPTURE_MAX - self.taken;
        self.resampler.process(&scaled[..n], |s| {
            if into.len() - before < room {
                into.push(convert::to_i16(s));
            }
        });
        self.taken += into.len() - before;
        Ok(into.len() - before)
    }

    /// Gives everything back. Safe to call again.
    pub fn close(&mut self, bus: &mut impl Bus, dsp: &mut dyn Dsp) {
        if core::mem::take(&mut self.open) {
            self.state.undo(bus, dsp);
        }
    }
}

fn look(bus: &mut impl Bus, log: &mut dyn Log) -> Result<(), Fault> {
    log.line(format_args!(
        "mic 1: will read the macros, the SoundWire master's version and the codec's reset pin; nothing written"
    ));
    for (name, at) in lpass::LOOK {
        let value = bus.read(at);
        log.line(format_args!("mic 1: {name} ({at:#010x}) = {value:#010x}"));
    }
    let version = swr::version(bus);
    let reset = bus.read(pins::tlmm(pins::CODEC_RESET));
    log.line(format_args!(
        "mic 1: SoundWire master version {version:#010x}, GPIO32 config {reset:#x}"
    ));
    if version >> 16 != 0x0105 {
        return Err(Fault::Surprise {
            what: "SoundWire master version",
            found: version,
        });
    }
    Ok(())
}

/// Level of a second of sound, said as dBFS in tenths.
#[derive(Default)]
struct Meter {
    squares: u64,
    count: u32,
    peak: u16,
    /// Goertzel's filter at 1 kHz: a test tone says whether the sound comes
    /// whole and at the right speed.
    tone: (f64, f64),
    /// Times the sound, without what is below about 370 Hz, turned positive.
    rises: u32,
    smooth: (f32, f32),
    /// One-pole low-passes at [`EDGES`] and the power between them.
    low: [f32; 4],
    bands: [f32; 5],
}

/// 300 Hz, 1, 3 and 8 kHz at 48 kHz, as one-pole factors.
const EDGES: [f32; 4] = [0.0385, 0.1227, 0.3248, 0.6491];

/// `2 cos(2 pi 1000 / 48000)`.
const TONE: f64 = 1.982_889_722_747_621;

impl Meter {
    fn take(&mut self, samples: &[i16]) {
        for &s in samples {
            self.squares += u64::from(s.unsigned_abs()) * u64::from(s.unsigned_abs());
            self.peak = self.peak.max(s.unsigned_abs());
            let x = f32::from(s);
            self.tone = (f64::from(x) + TONE * self.tone.0 - self.tone.1, self.tone.0);
            let out = 0.95 * (self.smooth.1 + x - self.smooth.0);
            self.rises += u32::from(self.smooth.1 < 0.0 && out >= 0.0);
            self.smooth = (x, out);
            let mut below = 0.0;
            for ((low, edge), band) in self.low.iter_mut().zip(EDGES).zip(&mut self.bands) {
                *low += edge * (x - *low);
                *band += (*low - below) * (*low - below);
                below = *low;
            }
            self.bands[4] += (x - below) * (x - below);
        }
        self.count += samples.len() as u32;
    }

    fn say(&mut self, second: u32, log: &mut dyn Log) {
        let mean = self.squares / u64::from(self.count.max(1));
        let rms = tenths_of_db(mean, 1 << 30);
        let peak = tenths_of_db(u64::from(self.peak) * u64::from(self.peak), 1 << 30);
        let (a, b) = self.tone;
        let n = f64::from(self.count.max(1));
        let tone = 2.0 * (a * a + b * b - TONE * a * b) / (n * n);
        log.line(format_args!(
            "mic: second {second}: {} samples, rms {} dBFS, peak {} dBFS, {} % of it at 1000 Hz, turns {} times",
            self.count,
            Db(rms),
            Db(peak),
            (100.0 * tone / mean.max(1) as f64) as u32,
            self.rises
        ));
        let all = self.bands.iter().sum::<f32>().max(1.0);
        let [a, b, c, d, e] = self.bands.map(|band| (100.0 * band / all) as u32);
        log.line(format_args!(
            "mic: second {second}: about {a} % below 300 Hz, {b} to 1 kHz, {c} to 3, {d} to 8, {e} above"
        ));
        let low = self.low;
        *self = Self {
            low,
            ..Self::default()
        };
    }
}

pub(crate) struct Db(pub(crate) i32);

impl core::fmt::Display for Db {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let sign = if self.0 < 0 { "-" } else { "" };
        write!(f, "{sign}{}.{}", self.0.abs() / 10, self.0.abs() % 10)
    }
}

/// `10 log10(power / full)` in tenths of a dB, to about 0.3 dB; silence is -999.
pub(crate) fn tenths_of_db(power: u64, full: u64) -> i32 {
    // log2 in 1/256 from the leading bit and the eight below it.
    fn log2(v: u64) -> i32 {
        let top = 63 - v.leading_zeros();
        let below = if top >= 8 {
            v >> (top - 8)
        } else {
            v << (8 - top)
        };
        (top as i32) * 256 + (below & 0xff) as i32
    }
    if power == 0 {
        return -999;
    }
    // 10 log10(2) = 3.0103 dB a doubling.
    (log2(power) - log2(full)) * 30_103 / 256_000
}

#[allow(clippy::too_many_arguments)]
fn listen_for(
    seconds: u32,
    bus: &mut impl Bus,
    dsp: &mut dyn Dsp,
    state: &mut State,
    device: Device,
    mut sink: Option<&mut dyn Sink>,
    log: &mut dyn Log,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<(), Fault> {
    let mut resampler = Resampler::new(48_000, 16_000, Method::Sinc)
        .map_err(|_| Fault::Limit("no memory for the resampler"))?;
    let mut framer = Framer::default();
    let start = bus.now_us();
    let mut got_any = false;
    let mut meter = Meter::default();
    let mut second = 1;
    loop {
        if cancel() {
            return Err(Fault::Cancelled);
        }
        let elapsed = bus.now_us().wrapping_sub(start);
        let settled = state.settle(device, elapsed, bus)?;
        if elapsed >= u64::from(seconds) * 1_000_000 {
            break;
        }
        let mut read = [0i16; READ];
        let n = dsp.capture_read(&mut read)?.min(READ);
        let samples = &read[..n];
        if n == 0 {
            if !got_any && elapsed > SILENT_US {
                return Err(Fault::Timeout("microphone samples"));
            }
            bus.delay_us(2_000);
        } else if settled {
            got_any = true;
            meter.take(samples);
            if let Some(sink) = sink.as_mut() {
                if !framer.take(&mut resampler, samples, &mut **sink) {
                    break;
                }
            }
        } else {
            got_any = true;
        }
        if elapsed >= u64::from(second) * 1_000_000 {
            meter.say(second, log);
            second += 1;
        }
    }
    if meter.count > 0 {
        meter.say(second, log);
    }
    if let Some(sink) = sink {
        framer.end(sink);
    }
    if !got_any {
        return Err(Fault::Timeout("microphone samples"));
    }
    Ok(())
}

/// Makes 16 kHz frames of 20 ms.
struct Framer {
    samples: [i16; FRAME],
    have: usize,
    sequence: u32,
    time: u64,
}

impl Default for Framer {
    fn default() -> Self {
        Self {
            samples: [0; FRAME],
            have: 0,
            sequence: 0,
            time: 0,
        }
    }
}

impl Framer {
    /// One stream for one run: the voice conversation takes a new one each time.
    const STREAM: u32 = 1;

    fn take(&mut self, resampler: &mut Resampler, from: &[i16], sink: &mut dyn Sink) -> bool {
        let mut floats = [0.0; READ];
        let n = pcm::convert::i16_to_f32(from, &mut floats);
        let mut go_on = true;
        resampler.process(&floats[..n], |sample| {
            self.samples[self.have] = pcm::convert::to_i16(sample);
            self.have += 1;
            if self.have == FRAME {
                go_on &= self.send(sink, false);
            }
        });
        go_on
    }

    fn send(&mut self, sink: &mut dyn Sink, end: bool) -> bool {
        let header = Header {
            stream: Self::STREAM,
            sequence: self.sequence,
            time: self.time,
            rate: 16_000,
            channels: 1,
            samples: self.have as u32,
            end,
        };
        let mut payload = [0; 2 * FRAME];
        for (out, s) in payload.chunks_exact_mut(2).zip(&self.samples[..self.have]) {
            out.copy_from_slice(&s.to_le_bytes());
        }
        let go_on = sink.frame(&header, &payload[..2 * self.have]);
        self.sequence = self.sequence.wrapping_add(1);
        self.time += self.have as u64;
        self.have = 0;
        // The sound leaves this buffer with the frame.
        self.samples = [0; FRAME];
        go_on
    }

    fn end(&mut self, sink: &mut dyn Sink) {
        self.send(sink, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_in_tenths_of_a_db() {
        assert_eq!(tenths_of_db(1 << 30, 1 << 30), 0);
        assert_eq!(tenths_of_db(1 << 29, 1 << 30), -30);
        // A tenth of the amplitude is -20 dB.
        let v = tenths_of_db(3_277 * 3_277, 1 << 30);
        assert!((-204..=-196).contains(&v), "{v}");
        assert_eq!(tenths_of_db(0, 1 << 30), -999);
    }
}

#[cfg(test)]
mod run_tests {
    use super::*;
    use crate::sim::{FakeDsp, Lines, Sim};
    use std::vec::Vec;

    #[derive(Default)]
    struct Frames(Vec<(Header, Vec<u8>)>, u32);

    impl Sink for Frames {
        fn frame(&mut self, header: &Header, payload: &[u8]) -> bool {
            self.0.push((*header, payload.to_vec()));
            self.1 == 0 || self.0.len() < self.1 as usize
        }
    }

    fn go(step: u32, sim: &mut Sim, dsp: &mut FakeDsp) -> (Result<(), Fault>, Frames, Lines) {
        let (mut frames, mut log) = (Frames::default(), Lines::default());
        let r = run(
            step,
            1,
            sim,
            Some(dsp),
            Some(&mut frames),
            &mut log,
            &mut || false,
        );
        (r, frames, log)
    }

    /// Every register outside the SoundWire master is as it was found, the DSP
    /// gives back what it gave, the master is off.
    fn put_back(sim: &Sim, dsp: &FakeDsp) {
        let fresh = Sim::new();
        for (&at, &v) in &sim.regs {
            if at >> 16 == 0x0323 || sim.stuck.contains(&at) {
                continue;
            }
            // FREQ_MCLK and the gain are written from what reads back.
            assert_eq!(v, fresh.regs.get(&at).copied().unwrap_or(0), "{at:#010x}");
        }
        assert!(!dsp.lpass && !dsp.capture, "left open");
        assert_eq!(
            sim.regs.get(&0x0323_0004).copied().unwrap_or(0),
            0,
            "master on"
        );
    }

    #[test]
    fn step_0_and_no_dsp_touch_nothing() {
        let mut sim = Sim::new();
        let (r, _, _) = go(0, &mut sim, &mut FakeDsp::default());
        assert!(r.is_ok() && sim.written.is_empty());
        let r = run(
            2,
            1,
            &mut sim,
            None,
            None,
            &mut Lines::default(),
            &mut || false,
        );
        assert!(r.is_err() && sim.written.is_empty());
    }

    #[test]
    fn a_refused_vote_touches_no_register() {
        let mut sim = Sim::new();
        let mut dsp = FakeDsp {
            fail_lpass: true,
            ..FakeDsp::default()
        };
        let (r, _, _) = go(3, &mut sim, &mut dsp);
        assert_eq!(r, Err(Fault::Dsp(DspError::Refused(3))));
        assert!(sim.written.is_empty());
    }

    #[test]
    fn step_1_writes_nothing() {
        let (mut sim, mut dsp) = (Sim::new(), FakeDsp::default());
        let (r, _, log) = go(1, &mut sim, &mut dsp);
        assert!(r.is_ok(), "{r:?}");
        assert!(sim.written.is_empty() && log.0.len() > 8);
        put_back(&sim, &dsp);
        sim.version = 0x0106_0000;
        assert!(go(1, &mut sim, &mut dsp).0.is_err());
    }

    #[test]
    fn step_2_finds_the_codec_and_reads_its_id() {
        let (mut sim, mut dsp) = (Sim::new(), FakeDsp::default());
        let (r, _, log) = go(2, &mut sim, &mut dsp);
        assert!(r.is_ok(), "{r:?}");
        assert!(log.0.iter().any(|l| l.contains("[0d, 01, 00, 01]")));
        assert!(!sim.codec.contains_key(&0x3001), "codec set up in step 2");
        put_back(&sim, &dsp);
    }

    #[test]
    fn step_3_listens_and_says_only_levels() {
        let (mut sim, mut dsp) = (Sim::new(), FakeDsp::default());
        let (r, frames, log) = go(3, &mut sim, &mut dsp);
        assert!(r.is_ok(), "{r:?}");
        assert!(frames.0.is_empty());
        assert!(
            log.0
                .iter()
                .any(|l| l.contains("rms -20.") || l.contains("rms -21.")),
            "{:?}",
            log.0
        );
        assert_eq!(sim.codec[&0x3001] & 0x80, 0x80);
        put_back(&sim, &dsp);
    }

    #[test]
    fn step_4_gives_16_khz_frames_that_the_receiver_takes() {
        let (mut sim, mut dsp) = (Sim::new(), FakeDsp::default());
        let (r, frames, _) = go(4, &mut sim, &mut dsp);
        assert!(r.is_ok(), "{r:?}");
        let mut receiver = pcm::stream::Receiver::new();
        receiver.start(1, 16_000, 1).unwrap();
        let mut ring = pcm::ring::Ring::new(32_000, 16_000, pcm::ring::Policy::Refuse).unwrap();
        for (header, payload) in &frames.0 {
            let frame = pcm::frame::Frame {
                header: *header,
                payload,
            };
            receiver.accept(&frame, &mut ring, 0).unwrap();
        }
        assert!(frames.0.last().unwrap().0.end);
        assert!(ring.len() > 10_000, "{}", ring.len());
        put_back(&sim, &dsp);
    }

    #[test]
    fn the_sink_can_stop_it_and_lost_or_silent_streams_end_it() {
        let (mut sim, mut dsp) = (Sim::new(), FakeDsp::default());
        let mut frames = Frames(Vec::new(), 2);
        run(
            4,
            1,
            &mut sim,
            Some(&mut dsp),
            Some(&mut frames),
            &mut Lines::default(),
            &mut || false,
        )
        .unwrap();
        assert!(frames.0.len() <= 4);
        put_back(&sim, &dsp);

        for dsp_fault in [
            FakeDsp {
                lose_after: Some(5),
                ..FakeDsp::default()
            },
            FakeDsp {
                deaf: true,
                ..FakeDsp::default()
            },
            FakeDsp {
                fail_open: true,
                ..FakeDsp::default()
            },
        ] {
            let (mut sim, mut dsp) = (Sim::new(), dsp_fault);
            assert!(go(3, &mut sim, &mut dsp).0.is_err());
            put_back(&sim, &dsp);
        }
    }

    #[test]
    fn missing_link_codec_or_answer_is_an_error_and_is_undone() {
        for set in [
            (|s: &mut Sim| s.no_link = true) as fn(&mut Sim),
            |s| s.no_codec = true,
            |s| s.silent_codec = true,
            |s| s.version = 0x0200_0000,
            |s| s.codec_stuck.push(0x3001),
        ] {
            let (mut sim, mut dsp) = (Sim::new(), FakeDsp::default());
            set(&mut sim);
            let (r, _, _) = go(3, &mut sim, &mut dsp);
            assert!(r.is_err());
            put_back(&sim, &dsp);
            assert_eq!(dsp.offs, 1);
        }
    }

    #[test]
    fn a_stuck_register_anywhere_is_undone() {
        let (mut sim, mut dsp) = (Sim::new(), FakeDsp::default());
        go(3, &mut sim, &mut dsp).0.unwrap();
        let mut touched = sim.written.clone();
        touched.sort_unstable();
        touched.dedup();
        let mut faults = 0;
        for at in touched.into_iter().filter(|a| a >> 16 != 0x0323) {
            let (mut sim, mut dsp) = (Sim::new(), FakeDsp::default());
            sim.stuck.push(at);
            faults += u32::from(go(3, &mut sim, &mut dsp).0.is_err());
            put_back(&sim, &dsp);
        }
        assert!(faults >= 15, "{faults}");
    }

    #[test]
    fn cancel_stops_listening() {
        let (mut sim, mut dsp) = (Sim::new(), FakeDsp::default());
        let mut left = 3;
        let r = run(
            3,
            30,
            &mut sim,
            Some(&mut dsp),
            None,
            &mut Lines::default(),
            &mut || {
                left -= 1;
                left < 0
            },
        );
        assert_eq!(r, Err(Fault::Cancelled));
        put_back(&sim, &dsp);
    }
}
