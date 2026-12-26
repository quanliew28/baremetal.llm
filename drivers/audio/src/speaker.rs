//! The loudspeaker (`bmllm.speaker=N`), in steps:
//!
//! 1. both amplifiers' ids read;
//! 2. both set up and left muted and off;
//! 3. a tone of one second from the loudspeaker;
//! 4. speech from the caller's samples.
//!
//! The earpiece amplifier is never powered up. Every way out ends with the
//! reset line low, then as it was found.

use crate::cs35l41::{Amp, EARPIECE, SPEAKER};
use crate::i2c::I2c;
use crate::journal::Journal;
use crate::limiter::{Limiter, BLOCK};
use crate::pins::{self, AMP_RESET};
use crate::{Bus, Dsp, Fault, Log};

/// The tone: 1 kHz at -20 dBFS, with 100 ms of rise and of fall.
pub const TONE_MS: u32 = 1_000;
const TONE_PEAK: i32 = 3_277;
const RAMP: u32 = 4_800;
/// The longest utterance.
pub const SPEECH_MS: u32 = 10_000;
/// Sound in one call of [`run`].
const BLOCK_MS: u32 = 10;
/// Sound queued ahead of what is being played, at most: the protection bits
/// are read at the pace of the sound.
const LEAD_US: u64 = 30_000;
/// Waits for the DSP to take a block before giving up.
const STALL_US: u64 = 500_000;

/// One period of 1 kHz at 48 kHz, full scale.
const SINE: [i16; 48] = [
    0, 4277, 8481, 12539, 16383, 19947, 23170, 25996, 28377, 30273, 31650, 32487, 32767, 32487,
    31650, 30273, 28377, 25996, 23170, 19947, 16383, 12539, 8481, 4277, 0, -4277, -8481, -12539,
    -16383, -19947, -23170, -25996, -28377, -30273, -31650, -32487, -32767, -32487, -31650, -30273,
    -28377, -25996, -23170, -19947, -16383, -12539, -8481, -4277,
];

/// Where the sound of step 4 comes from: 48 kHz, one channel.
pub trait Source {
    /// Fills the front of `out`; 0 at the end.
    fn fill(&mut self, out: &mut [i16]) -> usize;
}

struct Tone(u32);

impl Source for Tone {
    fn fill(&mut self, out: &mut [i16]) -> usize {
        let total = TONE_MS * 48;
        let mut n = 0;
        for sample in out.iter_mut() {
            if self.0 >= total {
                break;
            }
            let ramp = self.0.min(total - 1 - self.0).min(RAMP) as i32;
            let level = TONE_PEAK * ramp / RAMP as i32;
            *sample = (i32::from(SINE[(self.0 % 48) as usize]) * level / 32_767) as i16;
            self.0 += 1;
            n += 1;
        }
        n
    }
}

/// Holds the amplifiers in reset: silent whatever their registers say. Needs
/// no I2C, so it works from a panic.
pub fn quiesce(bus: &mut impl Bus) {
    pins::drive_low(bus, AMP_RESET);
}

/// Runs step `step`. `cancel` is asked before every block.
pub fn run<B: Bus>(
    step: u32,
    bus: &mut B,
    i2c: &mut impl I2c<B>,
    dsp: Option<&mut dyn Dsp>,
    speech: Option<&mut dyn Source>,
    log: &mut dyn Log,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<(), Fault> {
    if step == 0 {
        return Ok(());
    }
    if step >= 3 && dsp.is_none() {
        log.line(format_args!(
            "speaker {step}: needs the audio DSP: nothing touched"
        ));
        return Err(Fault::Dsp(crate::DspError::NotReady));
    }
    log.line(format_args!(
        "speaker {step}: will use GPIO119/120 as I2C and pulse GPIO114 (the amplifiers' reset){}",
        if step >= 3 {
            ", GPIO133/135/137 and the DSP's MI2S port"
        } else {
            ""
        }
    ));
    let mut journal = Journal::default();
    let result = amps(step, bus, i2c, dsp, speech, log, cancel, &mut journal);
    // Silence first, then as it was found.
    quiesce(bus);
    bus.delay_us(2_000);
    journal.restore(bus);
    log.line(format_args!(
        "speaker {step}: the amplifiers reset, pins put back"
    ));
    result
}

#[allow(clippy::too_many_arguments)]
fn amps<B: Bus>(
    step: u32,
    bus: &mut B,
    i2c: &mut impl I2c<B>,
    mut dsp: Option<&mut dyn Dsp>,
    speech: Option<&mut dyn Source>,
    log: &mut dyn Log,
    cancel: &mut dyn FnMut() -> bool,
    journal: &mut Journal,
) -> Result<(), Fault> {
    identify(bus, i2c, log, journal)?;
    if step == 1 {
        return Ok(());
    }
    set_up(bus, i2c, log)?;
    let Some(dsp) = dsp.as_mut().filter(|_| step >= 3) else {
        return Ok(());
    };
    let amp = Amp(SPEAKER);
    pins::i2s_on(bus, journal)?;
    dsp.playback_open()?;
    let result = play(step, amp, bus, i2c, &mut **dsp, speech, log, cancel);
    if result.is_err() {
        // Mute before anything else, whatever the I2C bus does.
        quiesce(bus);
    }
    amp.shut_down(bus, i2c);
    dsp.playback_close();
    result
}

#[allow(clippy::too_many_arguments)]
fn play<B: Bus>(
    step: u32,
    amp: Amp,
    bus: &mut B,
    i2c: &mut impl I2c<B>,
    dsp: &mut dyn Dsp,
    speech: Option<&mut dyn Source>,
    log: &mut dyn Log,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<(), Fault> {
    let mut tone = Tone(0);
    let (source, limit_ms): (&mut dyn Source, u32) = match (step, speech) {
        (3, _) => (&mut tone, TONE_MS),
        (_, Some(speech)) => (speech, SPEECH_MS),
        _ => return Err(Fault::Limit("no speech given")),
    };
    let silence = [0i16; 2 * BLOCK];
    raise(amp, bus, i2c, dsp, log)?;
    let mut limiter = Limiter::new();
    let mut sent_ms = 0;
    let start = bus.now_us();
    loop {
        if cancel() {
            return Err(Fault::Cancelled);
        }
        let mut mono = [0i16; BLOCK];
        let got = source.fill(&mut mono).min(BLOCK);
        if got == 0 {
            break;
        }
        if sent_ms >= limit_ms {
            return Err(Fault::Limit("sound longer than allowed"));
        }
        // Protection before every block, the settings ten times a second.
        amp.check(bus, i2c)?;
        if sent_ms % 100 == 0 {
            amp.verify_level(bus, i2c)?;
        }
        limiter.block(&mut mono[..got]);
        let mut stereo = [0i16; 2 * BLOCK];
        for (frame, &s) in stereo.chunks_exact_mut(2).zip(&mono) {
            frame[1] = s;
        }
        send(bus, dsp, &stereo)?;
        sent_ms += BLOCK_MS;
        wait_until(bus, start, sent_ms);
    }
    send(bus, dsp, &silence)?;
    // The last of it has left the queue before the amplifier is muted.
    wait_until(
        bus,
        start,
        sent_ms + 2 * BLOCK_MS + (LEAD_US / 1_000) as u32,
    );
    log.line(format_args!("speaker {step}: {sent_ms} ms played"));
    Ok(())
}

/// Releases the reset and reads both ids.
fn identify<B: Bus>(
    bus: &mut B,
    i2c: &mut impl I2c<B>,
    log: &mut dyn Log,
    journal: &mut Journal,
) -> Result<(), Fault> {
    pins::amps_release(bus, journal)?;
    for amp in [Amp(EARPIECE), Amp(SPEAKER)] {
        let (id, revision) = amp.identify(bus, i2c)?;
        log.line(format_args!(
            "speaker: amplifier {:#x}: id {id:#x}, revision {revision:#x}",
            amp.0
        ));
    }
    Ok(())
}

/// Both set up, muted and off.
fn set_up<B: Bus>(bus: &mut B, i2c: &mut impl I2c<B>, log: &mut dyn Log) -> Result<(), Fault> {
    log.line(format_args!(
        "speaker: will set both up: boost off, gain 0, volume muted, output off"
    ));
    for amp in [Amp(EARPIECE), Amp(SPEAKER)] {
        amp.set_up(bus, i2c)?;
        amp.check(bus, i2c)?;
    }
    log.line(format_args!("speaker: both set up, muted and off"));
    Ok(())
}

/// Powers the loudspeaker up and unmutes it, over silence. The DSP's port must
/// be open.
fn raise<B: Bus>(
    amp: Amp,
    bus: &mut B,
    i2c: &mut impl I2c<B>,
    dsp: &mut dyn Dsp,
    log: &mut dyn Log,
) -> Result<(), Fault> {
    // Silence while the clock locks and the output comes up.
    send(bus, dsp, &[0i16; 2 * BLOCK])?;
    log.line(format_args!(
        "speaker: powering up the loudspeaker only, then -40 dB digital, peaks at -12 dBFS"
    ));
    amp.power_up(bus, i2c)?;
    amp.unmute(bus, i2c)
}

/// Waits until no more than [`LEAD_US`] of `sent_ms` is still to be played.
fn wait_until(bus: &mut impl Bus, start: u64, sent_ms: u32) {
    while u64::from(sent_ms) * 1_000 > bus.now_us().wrapping_sub(start) + LEAD_US {
        bus.delay_us(1_000);
    }
}

/// Sound queued ahead by [`Playback`], at most. The DSP holds 160 ms.
pub const LEAD_POLL_US: u64 = 100_000;
/// [`Playback::check`] keeps at least this much queued, in silence.
const PAD_US: u64 = 40_000;
/// The caller fed nothing for this long: closed.
pub const IDLE_US: u64 = 30_000_000;
/// One [`Playback`], at most.
pub const PLAY_MAX_US: u64 = 120_000_000;
/// The protection bits are checked every block; the level this often.
const VERIFY_US: u64 = 100_000;

/// The loudspeaker held open and fed a block at a time, with the same
/// protection as the steps. Every fault closes it: reset low, then as found.
pub struct Playback {
    journal: Journal,
    limiter: Limiter,
    /// A block the DSP has not wholly taken yet.
    stereo: [i16; 2 * BLOCK],
    at: usize,
    len: usize,
    /// When what is queued will have been played.
    until: u64,
    opened: u64,
    fed: u64,
    verified: u64,
    moved: u64,
    ending: bool,
    /// Silent blocks still to go after the end.
    tail: u8,
    open: bool,
}

/// No sound in it.
impl core::fmt::Debug for Playback {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Playback")
            .field("open", &self.open)
            .finish_non_exhaustive()
    }
}

impl Playback {
    /// Powers the loudspeaker up, silent. Blocks for under a second (reset,
    /// set-up over I2C, a 180 ms volume ramp) and the DSP's answers.
    pub fn open<B: Bus>(
        bus: &mut B,
        i2c: &mut impl I2c<B>,
        dsp: &mut dyn Dsp,
        log: &mut dyn Log,
    ) -> Result<Self, Fault> {
        log.line(format_args!(
            "speaker: will use GPIO119/120 as I2C, pulse GPIO114 and open the DSP's MI2S port \
             (GPIO133/135/137)"
        ));
        let mut journal = Journal::default();
        let up = identify(bus, i2c, log, &mut journal)
            .and_then(|()| set_up(bus, i2c, log))
            .and_then(|()| pins::i2s_on(bus, &mut journal))
            .and_then(|()| Ok(dsp.playback_open()?))
            .and_then(|()| {
                raise(Amp(SPEAKER), bus, i2c, dsp, log).inspect_err(|_| {
                    quiesce(bus);
                    Amp(SPEAKER).shut_down(bus, i2c);
                    dsp.playback_close();
                })
            });
        if let Err(fault) = up {
            quiesce(bus);
            bus.delay_us(2_000);
            journal.restore(bus);
            return Err(fault);
        }
        let now = bus.now_us();
        Ok(Self {
            journal,
            limiter: Limiter::new(),
            stereo: [0; 2 * BLOCK],
            at: 0,
            len: 0,
            until: now,
            opened: now,
            fed: now,
            verified: now,
            moved: now,
            ending: false,
            tail: 0,
            open: true,
        })
    }

    /// Mono samples (48 kHz) that [`Self::push`] would take now.
    pub fn room(&self, bus: &mut impl Bus) -> usize {
        if !self.open || self.ending || self.at < self.len {
            return 0;
        }
        let ahead = self.until.saturating_sub(bus.now_us());
        ((LEAD_POLL_US.saturating_sub(ahead) * 48 / 1_000) as usize).min(BLOCK)
    }

    /// Takes at most a block of 48 kHz mono, never waiting; returns how many
    /// samples were taken. The protection bits are read first.
    pub fn push<B: Bus>(
        &mut self,
        bus: &mut B,
        i2c: &mut impl I2c<B>,
        dsp: &mut dyn Dsp,
        mono: &[i16],
    ) -> Result<usize, Fault> {
        let result = self.guard(bus, i2c, dsp).and_then(|()| {
            let n = self.room(bus).min(mono.len());
            if n == 0 {
                return Ok(0);
            }
            let mut block = [0i16; BLOCK];
            block[..n].copy_from_slice(&mono[..n]);
            self.fed = bus.now_us();
            self.queue(bus, dsp, &mut block[..n])?;
            Ok(n)
        });
        self.close_on_error(bus, i2c, dsp, result)
    }

    /// To be called often while open: checks the protection, keeps the stream
    /// alive with silence and closes what has run too long.
    pub fn check<B: Bus>(
        &mut self,
        bus: &mut B,
        i2c: &mut impl I2c<B>,
        dsp: &mut dyn Dsp,
    ) -> Result<(), Fault> {
        // Silence only when nothing waited at the start: a caller's sound that
        // has just gone out leaves the next turn to the caller.
        let empty = self.at == self.len;
        let result = self.guard(bus, i2c, dsp).and_then(|()| {
            let now = bus.now_us();
            if now.wrapping_sub(self.fed) > IDLE_US {
                return Err(Fault::Timeout("no sound to play"));
            }
            let low = !self.ending && self.until.saturating_sub(now) < PAD_US;
            if empty && self.at == self.len && (low || self.tail > 0) {
                self.tail = self.tail.saturating_sub(1);
                self.queue(bus, dsp, &mut [0; BLOCK])?;
            }
            Ok(())
        });
        self.close_on_error(bus, i2c, dsp, result)
    }

    /// Nothing more comes: [`Self::check`] pushes the last of it out with
    /// 40 ms of silence, as the DSP plays whole periods of 20 ms only.
    pub fn end(&mut self) {
        if self.open && !self.ending {
            self.ending = true;
            self.tail = 4;
        }
    }

    /// After [`Self::end`]: all of it has been played.
    pub fn drained(&self, bus: &mut impl Bus) -> bool {
        self.ending && self.tail == 0 && self.at == self.len && bus.now_us() >= self.until
    }

    /// Mutes, powers down and puts everything back. Safe to call again.
    pub fn close<B: Bus>(&mut self, bus: &mut B, i2c: &mut impl I2c<B>, dsp: &mut dyn Dsp) {
        if !core::mem::take(&mut self.open) {
            return;
        }
        Amp(SPEAKER).shut_down(bus, i2c);
        quiesce(bus);
        dsp.playback_close();
        bus.delay_us(2_000);
        self.journal.restore(bus);
    }

    fn close_on_error<T, B: Bus>(
        &mut self,
        bus: &mut B,
        i2c: &mut impl I2c<B>,
        dsp: &mut dyn Dsp,
        result: Result<T, Fault>,
    ) -> Result<T, Fault> {
        if result.is_err() {
            // Mute before anything else, whatever the I2C bus does.
            quiesce(bus);
            self.close(bus, i2c, dsp);
        }
        result
    }

    /// The protection bits, the level, the time, and what is still to be taken.
    fn guard<B: Bus>(
        &mut self,
        bus: &mut B,
        i2c: &mut impl I2c<B>,
        dsp: &mut dyn Dsp,
    ) -> Result<(), Fault> {
        if !self.open {
            return Err(Fault::Limit("the loudspeaker is closed"));
        }
        let now = bus.now_us();
        if now.wrapping_sub(self.opened) >= PLAY_MAX_US {
            return Err(Fault::Limit("sound longer than allowed"));
        }
        Amp(SPEAKER).check(bus, i2c)?;
        if now.wrapping_sub(self.verified) >= VERIFY_US {
            self.verified = now;
            Amp(SPEAKER).verify_level(bus, i2c)?;
        }
        self.flush(bus, dsp)
    }

    /// Limits `mono` (at most a block) and queues it in the right slot.
    fn queue(
        &mut self,
        bus: &mut impl Bus,
        dsp: &mut dyn Dsp,
        mono: &mut [i16],
    ) -> Result<(), Fault> {
        self.limiter.block(mono);
        self.stereo = [0; 2 * BLOCK];
        for (frame, &s) in self.stereo.chunks_exact_mut(2).zip(mono.iter()) {
            frame[1] = s;
        }
        self.at = 0;
        self.len = 2 * mono.len();
        let now = bus.now_us();
        self.until = self.until.max(now) + mono.len() as u64 * 1_000 / 48;
        self.moved = now;
        self.flush(bus, dsp)
    }

    fn flush(&mut self, bus: &mut impl Bus, dsp: &mut dyn Dsp) -> Result<(), Fault> {
        // Also with nothing to write: a lost DSP is heard of.
        let rest = &self.stereo[self.at..self.len];
        let taken = dsp.playback_write(rest)?.min(rest.len());
        self.at += taken;
        let now = bus.now_us();
        if taken > 0 || self.at == self.len {
            self.moved = now;
        } else if now.wrapping_sub(self.moved) > STALL_US {
            return Err(Fault::Timeout("playback"));
        }
        Ok(())
    }
}

/// Writes a whole block, waiting a bounded time for room.
fn send(bus: &mut impl Bus, dsp: &mut dyn Dsp, mut samples: &[i16]) -> Result<(), Fault> {
    let start = bus.now_us();
    while !samples.is_empty() {
        let taken = dsp.playback_write(samples)?.min(samples.len());
        samples = &samples[taken..];
        if taken == 0 {
            if bus.now_us().wrapping_sub(start) > STALL_US {
                return Err(Fault::Timeout("playback"));
            }
            bus.delay_us(1_000);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limiter::PEAK;
    use crate::sim::{Amps, FakeDsp, Lines, Sim};
    use std::vec::Vec;

    struct Out {
        sim: Sim,
        amps: Amps,
        dsp: FakeDsp,
        log: Lines,
        result: Result<(), Fault>,
    }

    fn go(step: u32, set: impl FnOnce(&mut Amps, &mut FakeDsp, &mut Sim)) -> Out {
        let (mut sim, mut amps, mut dsp) = (Sim::new(), Amps::new(), FakeDsp::default());
        set(&mut amps, &mut dsp, &mut sim);
        let mut log = Lines::default();
        let result = run(
            step,
            &mut sim,
            &mut amps,
            Some(&mut dsp),
            None,
            &mut log,
            &mut || false,
        );
        Out {
            sim,
            amps,
            dsp,
            log,
            result,
        }
    }

    /// The reset and sound pins are as they were, and nothing is left open.
    fn put_back(o: &Out) {
        let fresh = Sim::new();
        for pin in [114, 133, 135, 137] {
            let at = pins::tlmm(pin);
            assert_eq!(
                o.sim.regs.get(&at).copied().unwrap_or(0),
                fresh.regs.get(&at).copied().unwrap_or(0),
                "GPIO{pin}"
            );
        }
        assert!(!o.dsp.playback);
    }

    #[test]
    fn step_0_does_nothing() {
        let o = go(0, |_, _, _| {});
        assert!(o.result.is_ok() && o.sim.written.is_empty() && o.amps.transfers == 0);
        assert!(o.log.0.is_empty());
    }

    #[test]
    fn step_1_reads_both_ids_and_writes_no_amplifier_register() {
        let o = go(1, |_, _, _| {});
        assert!(o.result.is_ok());
        assert_eq!(o.amps.transfers, 4);
        assert!(o.log.0[0].contains("will use GPIO119/120"));
        put_back(&o);
    }

    #[test]
    fn step_2_sets_up_muted_and_off() {
        let o = go(2, |_, _, _| {});
        assert!(o.result.is_ok(), "{:?}", o.result);
        for device in [0x40, 0x41] {
            assert_eq!(o.amps.regs[&(device, 0x2024)] & 0x10, 0x10);
            assert_eq!(o.amps.regs[&(device, 0x2014)], 0);
            assert_eq!(o.amps.regs[&(device, 0x2018)], 0);
            assert_eq!(o.amps.regs[&(device, 0x6c04)], 0);
            assert_eq!(o.amps.regs[&(device, 0x4c00)], 0x08);
        }
        assert!(!o.dsp.playback && o.dsp.played.is_empty());
        put_back(&o);
    }

    #[test]
    fn the_tone_is_quiet_short_ramped_and_only_the_loudspeaker() {
        let o = go(3, |_, _, _| {});
        assert!(o.result.is_ok(), "{:?}", o.result);
        assert_eq!(o.amps.loudest, 320);
        let right: Vec<i16> = o.dsp.played.iter().skip(1).step_by(2).copied().collect();
        assert!(o.dsp.played.iter().step_by(2).all(|&s| s == 0), "left slot");
        // At most one second of tone, plus 10 ms of silence before and after.
        assert!(right.len() <= 48_000 + 2 * BLOCK);
        assert!(right.iter().all(|&s| s.unsigned_abs() <= 3_300));
        assert!(right[BLOCK..BLOCK + 100]
            .iter()
            .all(|&s| s.unsigned_abs() < 200));
        assert_eq!(o.amps.regs[&(0x41, 0x2024)] & 0x10, 0x10, "muted again");
        assert_eq!(o.amps.regs[&(0x41, 0x2014)], 0);
        put_back(&o);
    }

    struct Loud(u32);
    impl Source for Loud {
        fn fill(&mut self, out: &mut [i16]) -> usize {
            if self.0 == 0 {
                return 0;
            }
            self.0 -= 1;
            for (n, s) in out.iter_mut().enumerate() {
                *s = if n / 12 % 2 == 0 { i16::MAX } else { i16::MIN };
            }
            out.len()
        }
    }

    #[test]
    fn the_sound_is_fed_at_the_pace_it_plays() {
        let o = go(3, |_, _, _| {});
        // One second of tone takes at least that long to feed.
        assert!(o.sim.us >= 1_000_000);
    }

    fn speak(blocks: u32) -> (Result<(), Fault>, FakeDsp, Amps) {
        let (mut sim, mut amps, mut dsp) = (Sim::new(), Amps::new(), FakeDsp::default());
        let r = run(
            4,
            &mut sim,
            &mut amps,
            Some(&mut dsp),
            Some(&mut Loud(blocks)),
            &mut Lines::default(),
            &mut || false,
        );
        (r, dsp, amps)
    }

    #[test]
    fn speech_is_held_under_the_peak_and_the_volume() {
        let (r, dsp, amps) = speak(100);
        assert!(r.is_ok(), "{r:?}");
        assert_eq!(amps.loudest, 320);
        assert!(dsp.played.iter().all(|&s| s.unsigned_abs() <= PEAK as u16));
    }

    #[test]
    fn speech_stops_at_its_time_limit() {
        let (r, dsp, _) = speak(u32::MAX);
        assert_eq!(r, Err(Fault::Limit("sound longer than allowed")));
        assert!(!dsp.playback);
        assert!(dsp.played.len() <= 2 * (SPEECH_MS as usize * 48 + BLOCK));
    }

    #[test]
    fn a_protection_bit_ends_the_sound_at_once() {
        for bit in [0x8000_0000, 0x2_0000, 0x8000, 0x100, 0x80, 0x40] {
            let o = go(3, |a, _, _| a.trip_after_reads = Some((20, bit)));
            assert_eq!(
                o.result,
                Err(Fault::Protection {
                    amplifier: 0x41,
                    status: bit
                })
            );
            assert!(o.dsp.played.len() < 40_000);
            put_back(&o);
        }
    }

    #[test]
    fn a_failure_at_any_transfer_leaves_the_amplifiers_reset() {
        let all = go(3, |_, _, _| {}).amps.transfers;
        for k in 1..=all {
            let o = go(3, |a, _, _| a.fail_from = k);
            // The last transfers are the shutdown, whose failure cannot be undone.
            put_back(&o);
            assert!(o.amps.loudest >= 320, "transfer {k}");
        }
    }

    #[test]
    fn a_wrong_id_stops_before_any_write() {
        let o = go(3, |a, _, _| a.wrong_id = true);
        assert!(matches!(o.result, Err(Fault::Surprise { .. })));
        assert!(o
            .amps
            .regs
            .keys()
            .all(|k| k.1 == 0 || k.1 == 4 || k.1 == 0x1001c));
        assert!(o.dsp.played.is_empty());
        put_back(&o);
    }

    #[test]
    fn no_dsp_means_nothing_touched_and_no_bit_clock_means_no_output() {
        let (mut sim, mut amps) = (Sim::new(), Amps::new());
        let r = run(
            3,
            &mut sim,
            &mut amps,
            None,
            None,
            &mut Lines::default(),
            &mut || false,
        );
        assert!(r.is_err() && sim.written.is_empty() && amps.transfers == 0);
        let o = go(3, |_, d, _| d.fail_open = true);
        assert!(o.result.is_err() && o.amps.loudest == u32::MAX);
        put_back(&o);
    }

    #[test]
    fn an_amplifier_that_never_powers_up_and_a_full_dsp_are_bounded() {
        let o = go(3, |a, _, _| a.never_up = true);
        assert_eq!(o.result, Err(Fault::Timeout("amplifier power-up")));
        put_back(&o);
        let o = go(3, |_, d, _| d.stall = true);
        assert_eq!(o.result, Err(Fault::Timeout("playback")));
        put_back(&o);
    }

    #[test]
    fn cancel_ends_the_tone() {
        let (mut sim, mut amps, mut dsp) = (Sim::new(), Amps::new(), FakeDsp::default());
        let mut left = 3;
        let r = run(
            3,
            &mut sim,
            &mut amps,
            Some(&mut dsp),
            None,
            &mut Lines::default(),
            &mut || {
                left -= 1;
                left < 0
            },
        );
        assert_eq!(r, Err(Fault::Cancelled));
        assert!(!dsp.playback);
    }
}
