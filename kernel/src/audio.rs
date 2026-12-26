//! `bmllm.mic=N` (1 to 4, `bmllm.mic_secs=`) and `bmllm.speaker=N` (1 to 4):
//! the steps of `phone-audio`. Without those words nothing happens.

use lpass_dsp::audio::{
    Audio, AudioError, CaptureConfig, Clock, CoreVote, DataLine, Event, PlaybackConfig, Ticket,
};
use phone_audio::i2c::BitBang;
use phone_audio::mic::{self, Sink};
use phone_audio::speaker::{self, Source};
use phone_audio::{Bus, Dsp, DspError, Log};
use platform_alioth::audio::{mark, Registers};

/// The longest one sequence of the DSP may take.
const SEQUENCE_US: u64 = 3_000_000;

pub(crate) struct Console;

impl Log for Console {
    fn line(&mut self, text: core::fmt::Arguments<'_>) {
        println!("BMLLM: {text}");
    }
}

fn number(args: &str, key: &str) -> Option<u32> {
    args.split_whitespace()
        .find_map(|t| t.strip_prefix(key))
        .and_then(|v| v.parse().ok())
}

/// Runs what the boot words ask for, with the audio DSP started for it and
/// stopped after it when a step needs one.
pub fn boot(dtb: &'static [u8], bootargs: Option<&str>) {
    let args = bootargs.unwrap_or("");
    let mic = number(args, "bmllm.mic=").is_some_and(|n| (1..=4).contains(&n));
    let speaker = number(args, "bmllm.speaker=").is_some_and(|n| (3..=4).contains(&n));
    if !mic && !speaker {
        return run(bootargs, None, None, None);
    }
    match crate::adsp::start(dtb, 8) {
        Ok(Some(mut adsp)) => {
            run(bootargs, Some(&mut adsp), None, None);
            if !crate::adsp::stop(adsp) {
                println!("BMLLM: audio: the DSP is not shut down: restart the phone");
            }
        }
        Ok(None) => println!("BMLLM: audio: no DSP"),
        Err(why) => println!("BMLLM: audio: no DSP: {}", why),
    }
}

/// Runs what the boot words ask for. `dsp` is the audio DSP once it is up,
/// `frames` takes the microphone's frames (step 4) and `speech` gives the
/// loudspeaker its sound (step 4).
pub fn run(
    bootargs: Option<&str>,
    mut dsp: Option<&mut dyn Audio>,
    frames: Option<&mut dyn Sink>,
    speech: Option<&mut dyn Source>,
) {
    let args = bootargs.unwrap_or("");
    let step = |key| number(args, key).filter(|n| (1..=4).contains(n));
    if let Some(step) = step("bmllm.mic=") {
        let seconds = number(args, "bmllm.mic_secs=").unwrap_or(mic::LISTEN_DEFAULT_S);
        let mut link = dsp.as_mut().map(|audio| Link::new(&mut **audio));
        if step >= 3 {
            println!("BMLLM: MICROPHONE ON");
            mark(true);
        }
        let result = mic::run(
            step,
            seconds,
            &mut Registers::take(),
            link.as_mut().map(|l| l as &mut dyn Dsp),
            frames,
            &mut Console,
            &mut || false,
        );
        if step >= 3 {
            mark(false);
            println!("BMLLM: MICROPHONE OFF");
        }
        println!("BMLLM: mic {step}: {result:?}");
    }
    if let Some(step) = step("bmllm.speaker=") {
        let mut link = dsp.map(Link::new);
        if step >= 3 {
            println!("BMLLM: SPEAKER ON");
            mark(true);
        }
        let result = speaker::run(
            step,
            &mut Registers::with_speaker(),
            &mut BitBang::default(),
            link.as_mut().map(|l| l as &mut dyn Dsp),
            speech,
            &mut Console,
            &mut || false,
        );
        if step >= 3 {
            mark(false);
            println!("BMLLM: SPEAKER OFF");
        }
        println!("BMLLM: speaker {step}: {result:?}");
    }
}

/// The DSP's tickets and events, as calls that wait a bounded time.
pub(crate) struct Link<'a, 'b> {
    audio: &'a mut (dyn Audio + 'b),
    /// The DSP gave up.
    pub(crate) lost: bool,
}

fn error(e: AudioError) -> DspError {
    match e {
        AudioError::Timeout => DspError::Timeout,
        AudioError::Refused(status) => DspError::Refused(status),
        AudioError::NotReady => DspError::NotReady,
        _ => DspError::Lost,
    }
}

impl<'a, 'b> Link<'a, 'b> {
    pub(crate) fn new(audio: &'a mut (dyn Audio + 'b)) -> Self {
        Self { audio, lost: false }
    }

    /// Moves the DSP on; the ticket's result, if it came.
    fn pump(&mut self, ticket: Option<Ticket>) -> Option<Result<(), DspError>> {
        self.audio.poll(Registers::take().now_us() / 1_000);
        let mut done = None;
        while let Some(event) = self.audio.next_event() {
            match event {
                Event::Done { ticket: t, result } if Some(t) == ticket => {
                    done = Some(result.map_err(error));
                }
                Event::Dead | Event::BufferError => self.lost = true,
                _ => {}
            }
        }
        done
    }

    fn finish(&mut self, started: Result<Ticket, AudioError>) -> Result<(), DspError> {
        let ticket = started.map_err(error)?;
        let mut bus = Registers::take();
        let end = bus.now_us() + SEQUENCE_US;
        while bus.now_us() < end {
            if let Some(result) = self.pump(Some(ticket)) {
                return result;
            }
            bus.delay_us(1_000);
        }
        Err(DspError::Timeout)
    }

    /// Gives back everything, after a failure or at the end.
    fn cancel(&mut self) {
        let started = self.audio.cancel();
        if let Err(why) = self.finish(started) {
            println!("BMLLM: audio DSP did not give everything back: {why:?}");
        }
    }

    fn votes_and_clocks(&mut self) -> Result<(), DspError> {
        for vote in [CoreVote::Macro, CoreVote::Dcodec] {
            let started = self.audio.vote(vote);
            self.finish(started)?;
        }
        for clock in [Clock::TX_CORE, Clock::TX_NPL] {
            let started = self.audio.set_clock(clock, true);
            self.finish(started)?;
        }
        Ok(())
    }

    fn speaker_port(&mut self) -> Result<(), DspError> {
        let started = self.audio.set_clock(Clock::TERTIARY_MI2S_BIT, true);
        self.finish(started)?;
        let started = self.audio.open_playback(PlaybackConfig {
            port: PlaybackConfig::TERTIARY_MI2S,
            line: DataLine::Sd1,
            channels: 2,
        });
        self.finish(started)
    }

    pub(crate) fn check(&mut self) -> Result<(), DspError> {
        self.pump(None);
        if self.lost {
            Err(DspError::Lost)
        } else {
            Ok(())
        }
    }
}

impl Dsp for Link<'_, '_> {
    fn lpass_on(&mut self) -> Result<(), DspError> {
        if !self.audio.ready() {
            return Err(DspError::NotReady);
        }
        self.votes_and_clocks().inspect_err(|_| self.cancel())
    }

    fn lpass_off(&mut self) {
        self.cancel();
    }

    fn capture_open(&mut self) -> Result<(), DspError> {
        let started = self.audio.open_capture(CaptureConfig {
            port: CaptureConfig::TX_CDC_DMA_TX_3,
            channels: 1,
            mask: 1,
        });
        self.finish(started)
    }

    fn capture_read(&mut self, out: &mut [i16]) -> Result<usize, DspError> {
        self.check()?;
        Ok(self.audio.read(out))
    }

    fn capture_close(&mut self) {
        let started = self.audio.close_capture();
        let _ = self.finish(started);
    }

    fn playback_open(&mut self) -> Result<(), DspError> {
        if !self.audio.ready() {
            return Err(DspError::NotReady);
        }
        self.speaker_port().inspect_err(|_| self.cancel())
    }

    fn playback_write(&mut self, stereo: &[i16]) -> Result<usize, DspError> {
        self.check()?;
        Ok(self.audio.write(stereo))
    }

    fn playback_close(&mut self) {
        self.cancel();
    }
}
