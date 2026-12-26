//! A spoken conversation with the phone alone, a turn of the main loop at a
//! time: a press, the microphone until the speech ends, the model, its reply
//! out of the loudspeaker. `docs/phase37/VOICE-CONVERSATION.md`.
//!
//! The microphone and the loudspeaker are never open together. Sound is held in
//! memory, dropped when the turn ends and never logged.

use alloc::vec::Vec;

use pcm::conversation::{Actions, Conversation, Event, State};
use pcm::convert;
use pcm::resample::{Method, Resampler};
use pcm::vad::{self, Vad, VadConfig};

use crate::i2c::I2c;
use crate::mic::{tenths_of_db, Capture, Db, CAPTURE_MAX};
use crate::speaker::{Playback, PLAY_MAX_US};
use crate::{Bus, Dsp, Fault, Log};

/// The least that is sent: 0.2 s at 16 kHz.
const LEAST: usize = 3_200;
/// The most of one reply, in samples at 48 kHz.
const PLAY_MOST: u64 = PLAY_MAX_US * 48 / 1_000;
/// Reply samples (24 kHz) resampled at a time: 10 ms.
const PIECE: usize = 240;
/// Resampled sound kept ready, 0.5 s, made at most 40 ms in a turn: what the
/// loudspeaker is fed from while a step of the model holds the loop.
const AHEAD: usize = 24_000;
const PIECES_A_TURN: usize = 4;
/// Bytes before the samples of the reply's WAV file.
const WAV_HEAD: usize = 44;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    /// Volume up: start listening, send what was said, or stop the reply.
    Talk,
    /// Volume down: stop.
    Stop,
}

/// The audio DSP as this needs it: started at the first use, and left running
/// until a restart, as it cannot be started twice (`lpass_dsp::dsp`).
pub trait DspHost: Dsp {
    /// Takes seconds; bounded. Nothing to do if it is up.
    fn start(&mut self) -> Result<(), &'static str>;
    fn stop(&mut self);
    /// False once a DSP that was started has given up.
    fn alive(&mut self) -> bool;
}

/// The model.
pub trait Assistant {
    /// Asks it, with 16 kHz mono sound.
    fn send(&mut self, sound: Vec<i16>) -> Result<(), &'static str>;
    /// Has the reply said, as it is written.
    fn speak(&mut self) -> Result<(), &'static str>;
    /// The reply's sound so far: a WAV file, 24 kHz, 16 bits, mono.
    fn said(&self) -> Option<&[u8]>;
    /// Text or sound is still to come.
    fn busy(&self) -> bool;
    /// Nothing is being made, but some of the reply is not said yet: it wants
    /// [`Self::speak`] again.
    fn unsaid(&self) -> bool;
    /// It waits for the phone to cool, which takes as long as it takes.
    fn cooling(&self) -> bool;
    /// Changes while the reply moves on.
    fn progress(&self) -> u64;
    fn cancel(&mut self);
    /// The turn is over: its sound may be dropped.
    fn forget(&mut self);
}

/// What the person sees.
pub trait Screen {
    /// Called at every turn while voice is on, and when it changes.
    fn show(&mut self, microphone: bool, line: Option<&'static str>);
}

/// What a turn may touch.
#[allow(missing_debug_implementations)]
pub struct Io<'a, B: Bus, C: I2c<B>> {
    pub bus: &'a mut B,
    pub i2c: &'a mut C,
    pub dsp: &'a mut dyn DspHost,
    pub ai: &'a mut dyn Assistant,
    pub screen: &'a mut dyn Screen,
    pub log: &'a mut dyn Log,
}

#[derive(Debug, Default)]
enum Open {
    #[default]
    Nothing,
    Microphone(Capture),
    Speaker(alloc::boxed::Box<Playback>),
}

/// Takes what is below about 130 Hz out of what the detector hears: hum and
/// handling, which are louder than a voice across a room.
#[derive(Debug, Default)]
struct Hum {
    before: f32,
    out: f32,
}

impl Hum {
    fn take(&mut self, sound: &mut [f32]) {
        for x in sound {
            self.out = 0.95 * (self.out + *x - self.before);
            self.before = *x;
            *x = self.out;
        }
    }
}

/// The reply on its way to the loudspeaker.
#[derive(Debug)]
struct Reply {
    /// 24 to 48 kHz.
    up: Resampler,
    /// Resampled and not yet taken.
    ready: Vec<i16>,
    /// Samples of the WAV taken.
    used: usize,
    /// Samples given to the loudspeaker.
    played: u64,
    flushed: bool,
    progress: u64,
    /// The rest cannot be said.
    cut: bool,
}

impl Reply {
    fn new() -> Result<Self, &'static str> {
        Ok(Self {
            up: Resampler::new(24_000, 48_000, Method::Sinc).map_err(|_| "no memory")?,
            ready: Vec::new(),
            used: 0,
            played: 0,
            flushed: false,
            progress: 0,
            cut: false,
        })
    }

    fn fill(&mut self, wav: &[u8]) {
        let samples = wav.get(WAV_HEAD..).unwrap_or_default();
        for _ in 0..PIECES_A_TURN {
            if self.ready.len() >= AHEAD || self.used >= samples.len() / 2 {
                break;
            }
            let n = (samples.len() / 2 - self.used).min(PIECE);
            let mut piece = [0.0f32; PIECE];
            let bytes = samples[2 * self.used..2 * (self.used + n)].chunks_exact(2);
            for (out, b) in piece.iter_mut().zip(bytes) {
                *out = convert::to_f32(i16::from_le_bytes([b[0], b[1]]));
            }
            let ready = &mut self.ready;
            self.up
                .process(&piece[..n], |s| ready.push(convert::to_i16(s)));
            self.used += n;
        }
    }

    fn flush(&mut self) {
        if !core::mem::replace(&mut self.flushed, true) {
            let ready = &mut self.ready;
            self.up.finish(|s| ready.push(convert::to_i16(s)));
        }
    }
}

/// See the module. Off until [`Self::new`] is given `true`.
#[derive(Debug)]
pub struct Voice {
    on: bool,
    conversation: Conversation,
    open: Open,
    vad: Vad,
    /// What has been heard, 16 kHz.
    heard: Vec<i16>,
    /// Of `heard`, what the detector has had.
    judged: usize,
    /// Where in `heard` the speech begins and ends, once known.
    speech: (usize, Option<usize>),
    hum: Hum,
    /// Mean square of the quietest and the loudest 20 ms heard.
    levels: (f32, f32),
    /// Mean square of each half second, for the log.
    halves: Vec<f32>,
    reply: Option<Reply>,
    dsp_up: bool,
    /// Listening was asked for: turns until it starts, so that the screen says
    /// so before the DSP's start holds the loop.
    starting: u8,
    line: Option<&'static str>,
    /// Seen during a step of the model, for the next turn.
    pressed: Option<Press>,
    fault: Option<Fault>,
}

impl Voice {
    pub fn new(on: bool) -> Result<Self, &'static str> {
        Ok(Self {
            on,
            conversation: Conversation::default(),
            open: Open::Nothing,
            vad: Vad::new(16_000, VadConfig::default()).map_err(|_| "voice detector")?,
            heard: Vec::new(),
            judged: 0,
            speech: (0, None),
            hum: Hum::default(),
            levels: (1.0, 0.0),
            halves: Vec::new(),
            reply: None,
            dsp_up: false,
            starting: 0,
            line: None,
            pressed: None,
            fault: None,
        })
    }

    pub fn is_on(&self) -> bool {
        self.on
    }

    /// A turn is under way.
    pub fn busy(&self) -> bool {
        self.starting != 0 || self.conversation.state() != State::Idle
    }

    pub fn state(&self) -> State {
        self.conversation.state()
    }

    /// Whether the microphone is open.
    pub fn listening(&self) -> bool {
        matches!(self.open, Open::Microphone(_))
    }

    pub fn press<B: Bus, C: I2c<B>>(&mut self, press: Press, io: &mut Io<'_, B, C>) {
        if !self.on {
            return;
        }
        match (self.conversation.state(), press) {
            _ if self.starting != 0 => {
                if press == Press::Stop {
                    self.starting = 0;
                    self.say(io, None);
                }
            }
            (State::Idle, Press::Talk) => {
                self.starting = 2;
                self.say(io, Some("Starting the audio..."));
            }
            (State::Idle, Press::Stop) => {}
            (State::Listening, Press::Talk) => self.event(Event::TalkReleased, io),
            _ => self.stop(io),
        }
    }

    /// During a long step of the model, which holds what [`Self::turn`] needs:
    /// feeds the loudspeaker and checks it.
    pub fn between<B: Bus>(&mut self, bus: &mut B, i2c: &mut impl I2c<B>, dsp: &mut dyn DspHost) {
        if let (Err(fault), _) = self.feed(bus, i2c, dsp) {
            // The loudspeaker has closed itself; the next turn says why.
            self.open = Open::Nothing;
            self.fault = Some(fault);
        }
    }

    /// A press seen during such a step: kept for the next turn. True if the
    /// step is to be given up, with the sound already off.
    pub fn interrupt<B: Bus>(
        &mut self,
        press: Press,
        bus: &mut B,
        i2c: &mut impl I2c<B>,
        dsp: &mut dyn DspHost,
    ) -> bool {
        if !self.on {
            return false;
        }
        self.pressed = Some(press);
        let answering = self.reply.is_some();
        if answering {
            if let Open::Speaker(speaker) = &mut self.open {
                speaker.close(bus, i2c, dsp);
                self.open = Open::Nothing;
            }
        }
        answering
    }

    /// Ends the turn at once: the sound first, then the model.
    pub fn stop<B: Bus, C: I2c<B>>(&mut self, io: &mut Io<'_, B, C>) {
        self.starting = 0;
        self.close(io);
        self.event(Event::Cancel, io);
        self.event(Event::CancelDone, io);
        self.over(io);
    }

    /// Ends everything, the DSP too: before a restart.
    pub fn shutdown<B: Bus, C: I2c<B>>(&mut self, io: &mut Io<'_, B, C>) {
        if self.busy() {
            self.stop(io);
        }
        self.close(io);
        if core::mem::take(&mut self.dsp_up) {
            io.dsp.stop();
        }
    }

    /// Once a turn of the main loop, and during long steps of the model. Never
    /// holds it long, but for the opening of the DSP, the microphone and the
    /// loudspeaker.
    pub fn turn<B: Bus, C: I2c<B>>(&mut self, io: &mut Io<'_, B, C>) {
        if !self.on {
            return;
        }
        if let Some(press) = self.pressed.take() {
            self.press(press, io);
        }
        if let Some(fault) = self.fault.take() {
            self.sound_ended(fault, io);
        }
        if !self.on {
            return;
        }
        let now = io.bus.now_us();
        if self.dsp_up && !io.dsp.alive() {
            return self.fail("Voice is off: the audio DSP stopped.", None, io);
        }
        if self.starting != 0 {
            self.starting -= 1;
            if self.starting == 0 {
                self.listen(io);
            }
        }
        let state = self.conversation.state();
        let actions = self.conversation.tick(now / 1_000);
        if state != State::Idle && self.conversation.state() == State::Error {
            return self.fail("Voice is off: a turn took too long.", None, io);
        }
        self.apply(actions, io);
        match self.conversation.state() {
            State::Listening => self.hear(io),
            State::GeneratingText | State::GeneratingAudio | State::Speaking => self.play(io),
            _ => {}
        }
        if self.on && (self.busy() || self.line.is_some()) {
            io.screen.show(self.listening(), self.line);
        }
    }

    fn say<B: Bus, C: I2c<B>>(&mut self, io: &mut Io<'_, B, C>, line: Option<&'static str>) {
        self.line = line;
        io.screen.show(self.listening(), line);
    }

    /// The hardware failed: said once, and voice is off until the next boot.
    fn fail<B: Bus, C: I2c<B>>(
        &mut self,
        line: &'static str,
        fault: Option<Fault>,
        io: &mut Io<'_, B, C>,
    ) {
        match fault {
            Some(fault) => io.log.line(format_args!("voice: {line} ({fault:?})")),
            None => io.log.line(format_args!("voice: {line}")),
        }
        self.close(io);
        if self.reply.is_some() {
            io.ai.cancel();
        }
        self.over(io);
        self.conversation = Conversation::default();
        self.starting = 0;
        if core::mem::take(&mut self.dsp_up) {
            io.dsp.stop();
        }
        self.on = false;
        self.say(io, Some(line));
    }

    /// The model would not: the turn ends, voice stays on.
    fn refused<B: Bus, C: I2c<B>>(&mut self, why: &'static str, io: &mut Io<'_, B, C>) {
        io.log.line(format_args!("voice: {why}"));
        self.close(io);
        // Not an event: what the model was doing for others goes on.
        self.conversation = Conversation::default();
        self.over(io);
        self.say(io, Some(why));
    }

    fn close<B: Bus, C: I2c<B>>(&mut self, io: &mut Io<'_, B, C>) {
        match core::mem::take(&mut self.open) {
            Open::Nothing => {}
            Open::Microphone(mut m) => m.close(io.bus, io.dsp),
            Open::Speaker(mut s) => s.close(io.bus, io.i2c, io.dsp),
        }
    }

    /// Drops the turn's sound.
    fn over<B: Bus, C: I2c<B>>(&mut self, io: &mut Io<'_, B, C>) {
        if !self.heard.is_empty() {
            self.heard.fill(0);
        }
        self.heard = Vec::new();
        self.judged = 0;
        self.reply = None;
        io.ai.forget();
        self.say(io, None);
    }

    fn event<B: Bus, C: I2c<B>>(&mut self, event: Event, io: &mut Io<'_, B, C>) {
        let actions = self.conversation.handle(event, io.bus.now_us() / 1_000);
        self.apply(actions, io);
    }

    fn apply<B: Bus, C: I2c<B>>(&mut self, actions: Actions, io: &mut Io<'_, B, C>) {
        if actions.stop_playback {
            if let Open::Speaker(_) = self.open {
                self.close(io);
            }
        }
        if actions.stop_work {
            io.ai.cancel();
        }
        if actions.discard {
            self.heard.fill(0);
            self.heard = Vec::new();
            self.judged = 0;
        }
        if actions.close_mic {
            if let Open::Microphone(_) = self.open {
                self.close(io);
            }
        }
        if actions.ask_permission {
            // The press was the permission.
            self.event(Event::PermissionGranted, io);
        }
        if actions.submit {
            self.submit(io);
        }
    }

    /// The DSP up, then the microphone open.
    fn listen<B: Bus, C: I2c<B>>(&mut self, io: &mut Io<'_, B, C>) {
        if let Err(why) = io.dsp.start() {
            io.log.line(format_args!("voice: audio DSP: {why}"));
            return self.fail("Voice is off: the audio DSP did not start.", None, io);
        }
        self.dsp_up = true;
        self.close(io);
        match Capture::open(io.bus, io.dsp, io.log) {
            Ok(microphone) => self.open = Open::Microphone(microphone),
            Err(fault) => {
                return self.fail("Voice is off: the microphone failed.", Some(fault), io)
            }
        }
        self.vad.reset();
        self.hum = Hum::default();
        self.levels = (1.0, 0.0);
        self.halves.clear();
        self.speech = (0, None);
        if self.heard.try_reserve_exact(CAPTURE_MAX).is_err() {
            return self.fail("Voice is off: no memory.", None, io);
        }
        self.event(Event::TalkPressed, io);
        self.say(io, Some("Listening: volume up sends, volume down stops"));
    }

    fn hear<B: Bus, C: I2c<B>>(&mut self, io: &mut Io<'_, B, C>) {
        let Open::Microphone(microphone) = &mut self.open else {
            return;
        };
        if let Err(fault) = microphone.read(io.bus, io.dsp, &mut self.heard) {
            return self.fail("Voice is off: the microphone failed.", Some(fault), io);
        }
        let mut chunk = [0.0f32; 320];
        let mut said = [None; 2];
        while self.judged < self.heard.len() {
            let n = convert::i16_to_f32(&self.heard[self.judged..], &mut chunk);
            self.judged += n;
            self.hum.take(&mut chunk[..n]);
            if n == chunk.len() {
                let mean = chunk.iter().map(|x| x * x).sum::<f32>() / n as f32;
                self.levels = (self.levels.0.min(mean), self.levels.1.max(mean));
                let half = self.judged / 8_000;
                if half >= self.halves.len() {
                    self.halves.push(0.0);
                }
                if let Some(sum) = self.halves.last_mut() {
                    *sum += mean / 25.0;
                }
            }
            self.vad.push(&chunk[..n], |e| match e {
                vad::Event::SpeechStart(at) => {
                    self.speech = (at as usize, None);
                    said[0] = Some(Event::SpeechStart);
                }
                vad::Event::SpeechEnd(at) | vad::Event::TooLong(at) => {
                    self.speech.1 = Some(at as usize);
                    said[1] = Some(Event::TalkReleased);
                }
                vad::Event::Silence => said[1] = Some(Event::Cancel),
            });
        }
        chunk.fill(0.0);
        if self.heard.len() >= CAPTURE_MAX {
            said[1] = Some(Event::TalkReleased);
        }
        if said[1].is_some() {
            let db = |mean: f32| Db(tenths_of_db((mean * (1u64 << 30) as f32) as u64, 1 << 30));
            io.log.line(format_args!(
                "voice: {} ms heard, 20 ms of it at {} to {} dBFS above 130 Hz",
                self.heard.len() / 16,
                db(self.levels.0),
                db(self.levels.1)
            ));
            // Sixteen to a line: how loud, never what.
            for part in self.halves.chunks(16) {
                let mut line = alloc::string::String::new();
                for &mean in part {
                    let _ = core::fmt::Write::write_fmt(&mut line, format_args!(" {}", db(mean)));
                }
                io.log
                    .line(format_args!("voice: each half second, dBFS:{line}"));
            }
        }
        for event in said.into_iter().flatten() {
            if self.conversation.state() == State::Listening {
                self.event(event, io);
                if event == Event::Cancel {
                    self.over(io);
                    self.say(io, Some("Nothing was said."));
                }
            }
        }
    }

    fn submit<B: Bus, C: I2c<B>>(&mut self, io: &mut Io<'_, B, C>) {
        self.close(io);
        let mut sound = core::mem::take(&mut self.heard);
        self.judged = 0;
        // The quiet before and after is not the model's business.
        let end = self.speech.1.unwrap_or(sound.len()).min(sound.len());
        let start = self.speech.0.min(end);
        sound.copy_within(start..end, 0);
        sound[end - start..].fill(0);
        sound.truncate(end - start);
        if sound.len() < LEAST {
            self.event(Event::Cancel, io);
            self.over(io);
            return self.say(io, Some("That was too short."));
        }
        if let Err(why) = io.ai.send(sound) {
            return self.refused(why, io);
        }
        self.event(Event::Submitted, io);
        self.event(Event::Transcribed, io);
        self.event(Event::TextStarted, io);
        match Reply::new() {
            Ok(reply) => self.reply = Some(reply),
            Err(why) => return self.refused(why, io),
        }
        if let Err(why) = io.ai.speak() {
            return self.refused(why, io);
        }
        self.say(io, Some("Answering: a volume key stops"));
    }

    fn play<B: Bus, C: I2c<B>>(&mut self, io: &mut Io<'_, B, C>) {
        let Some(reply) = self.reply.as_mut() else {
            return self.stop(io);
        };
        let mut busy = io.ai.busy();
        // What is whole only at the end of the reply is asked for again.
        if !busy && !reply.cut && io.ai.unsaid() {
            match io.ai.speak() {
                Ok(()) => busy = true,
                Err(why) => {
                    io.log
                        .line(format_args!("voice: the rest is not said: {why}"));
                    reply.cut = true;
                }
            }
        }
        let wav = io.ai.said().unwrap_or_default();
        let samples = wav.len().saturating_sub(WAV_HEAD) / 2;
        // Cancelled or replaced on the screen or from the web page.
        if samples < reply.used {
            return self.stop(io);
        }
        let had = reply.used;
        reply.fill(wav);
        let all = !busy && reply.used >= samples;
        if all {
            reply.flush();
        }
        let progress = io.ai.progress();
        let moved = reply.used != had || progress != reply.progress || io.ai.cooling();
        reply.progress = progress;
        let waiting = !reply.ready.is_empty();
        if moved {
            self.event(Event::Progress, io);
        }
        if waiting && matches!(self.open, Open::Nothing) {
            match Playback::open(io.bus, io.i2c, io.dsp, io.log) {
                Ok(speaker) => self.open = Open::Speaker(alloc::boxed::Box::new(speaker)),
                Err(fault) => {
                    return self.fail("Voice is off: the loudspeaker failed.", Some(fault), io)
                }
            }
            self.event(Event::SpeechQueued, io);
            self.event(Event::PlaybackStarted, io);
        }
        if all && self.reply.as_ref().is_some_and(|r| r.ready.is_empty()) {
            if let Open::Speaker(speaker) = &mut self.open {
                speaker.end();
            }
        }
        let (result, pushed) = self.feed(io.bus, io.i2c, io.dsp);
        if let Err(fault) = result {
            self.open = Open::Nothing;
            return self.sound_ended(fault, io);
        }
        if pushed {
            self.event(Event::Progress, io);
        }
        let Some(reply) = self.reply.as_ref() else {
            return;
        };
        if reply.played >= PLAY_MOST {
            return self.stop(io);
        }
        let drained = match &self.open {
            Open::Speaker(speaker) => speaker.drained(io.bus),
            _ => true,
        };
        if all && reply.ready.is_empty() && drained {
            self.close(io);
            self.event(Event::PlaybackDone, io);
            self.event(Event::ReplyDone, io);
            self.over(io);
        }
    }

    /// Gives the loudspeaker what it has room for and checks it; also whether
    /// anything was taken.
    fn feed<B: Bus>(
        &mut self,
        bus: &mut B,
        i2c: &mut impl I2c<B>,
        dsp: &mut dyn DspHost,
    ) -> (Result<(), Fault>, bool) {
        let (Open::Speaker(speaker), Some(reply)) = (&mut self.open, self.reply.as_mut()) else {
            return (Ok(()), false);
        };
        let mut pushed = false;
        while !reply.ready.is_empty() {
            match speaker.push(bus, i2c, dsp, &reply.ready) {
                Ok(0) => break,
                Ok(n) => {
                    reply.ready.drain(..n);
                    reply.played += n as u64;
                    pushed = true;
                }
                Err(fault) => return (Err(fault), pushed),
            }
        }
        (speaker.check(bus, i2c, dsp), pushed)
    }

    /// The loudspeaker closed on its own.
    fn sound_ended<B: Bus, C: I2c<B>>(&mut self, fault: Fault, io: &mut Io<'_, B, C>) {
        // Nothing to say for a long while: the next of it opens it again.
        if fault == Fault::Timeout("no sound to play") {
            return self.event(Event::PlaybackDone, io);
        }
        self.fail("Voice is off: the loudspeaker failed.", Some(fault), io)
    }
}

#[cfg(test)]
mod tests;
