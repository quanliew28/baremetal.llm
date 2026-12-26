use super::*;
use crate::limiter::PEAK;
use crate::pins;
use crate::sim::{Amps, FakeDsp, Lines, Sim};
use std::vec::Vec;

/// A model that answers with `reply` samples of sound, `step` of them a turn
/// after `think` turns.
#[derive(Default)]
struct Model {
    think: u32,
    step: usize,
    reply: usize,
    asked: Vec<usize>,
    wav: Vec<u8>,
    waited: u32,
    working: bool,
    cancels: u32,
    forgot: u32,
    refuse: Option<&'static str>,
    /// Samples said only when asked for once more, after the reply is whole.
    late: usize,
    speaks: u32,
    cooling: bool,
}

impl Model {
    fn new() -> Self {
        Self {
            think: 3,
            step: 4_800,
            reply: 24_000,
            ..Self::default()
        }
    }

    /// One turn of the main loop for the engine.
    fn run(&mut self) {
        if !self.working {
            return;
        }
        if self.waited < self.think {
            self.waited += 1;
            return;
        }
        if self.wav.is_empty() {
            self.wav = std::vec![0; WAV_HEAD];
        }
        let have = (self.wav.len() - WAV_HEAD) / 2;
        for n in have..(have + self.step).min(self.reply) {
            let s: i16 = if n / 12 % 2 == 0 { 30_000 } else { -30_000 };
            self.wav.extend_from_slice(&s.to_le_bytes());
        }
        self.working = (self.wav.len() - WAV_HEAD) / 2 < self.reply;
    }
}

impl Assistant for Model {
    fn send(&mut self, sound: Vec<i16>) -> Result<(), &'static str> {
        if let Some(why) = self.refuse {
            return Err(why);
        }
        self.asked.push(sound.len());
        self.wav.clear();
        self.waited = 0;
        self.working = true;
        Ok(())
    }
    fn speak(&mut self) -> Result<(), &'static str> {
        self.speaks += 1;
        if self.unsaid() {
            self.reply += core::mem::take(&mut self.late);
            self.working = true;
        }
        Ok(())
    }
    fn unsaid(&self) -> bool {
        !self.working && self.late > 0 && !self.asked.is_empty()
    }
    fn cooling(&self) -> bool {
        self.cooling
    }
    fn said(&self) -> Option<&[u8]> {
        Some(&self.wav[..]).filter(|w| !w.is_empty())
    }
    fn busy(&self) -> bool {
        self.working
    }
    fn progress(&self) -> u64 {
        self.wav.len() as u64
    }
    fn cancel(&mut self) {
        self.cancels += 1;
        self.working = false;
    }
    fn forget(&mut self) {
        self.forgot += 1;
        self.wav = Vec::new();
    }
}

#[derive(Default)]
struct Shown {
    microphone: bool,
    lines: Vec<&'static str>,
}

impl Screen for Shown {
    fn show(&mut self, microphone: bool, line: Option<&'static str>) {
        self.microphone = microphone;
        if let Some(line) = line {
            if self.lines.last() != Some(&line) {
                self.lines.push(line);
            }
        }
    }
}

struct Rig {
    voice: Voice,
    sim: Sim,
    amps: Amps,
    dsp: FakeDsp,
    model: Model,
    shown: Shown,
    log: Lines,
}

impl Rig {
    fn new() -> Self {
        let dsp = FakeDsp {
            // Quiet, then words, then quiet.
            speech: Some((300, 600)),
            ..FakeDsp::default()
        };
        Self {
            voice: Voice::new(true).unwrap(),
            sim: Sim::new(),
            amps: Amps::new(),
            dsp,
            model: Model::new(),
            shown: Shown::default(),
            log: Lines::default(),
        }
    }

    fn with(&mut self, f: impl FnOnce(&mut Voice, &mut Io<'_, Sim, Amps>)) {
        let mut io = Io {
            bus: &mut self.sim,
            i2c: &mut self.amps,
            dsp: &mut self.dsp,
            ai: &mut self.model,
            screen: &mut self.shown,
            log: &mut self.log,
        };
        f(&mut self.voice, &mut io);
    }

    fn press(&mut self, press: Press) {
        self.with(|v, io| v.press(press, io));
    }

    /// A turn of the main loop, 5 ms later.
    fn turn(&mut self) {
        self.sim.us += 5_000;
        self.model.run();
        self.with(|v, io| v.turn(io));
        assert!(
            !(self.dsp.capture && self.dsp.playback),
            "microphone and loudspeaker together"
        );
        assert_eq!(self.voice.listening(), self.dsp.capture);
    }

    fn until(&mut self, what: impl Fn(&Rig) -> bool) {
        for _ in 0..60_000 {
            if what(self) {
                return;
            }
            self.turn();
        }
        panic!("never, in {:?}: {:?}", self.voice.state(), self.log.0);
    }

    fn whole_turn(&mut self) {
        self.dsp.speech = Some((self.dsp.reads + 300, self.dsp.reads + 600));
        self.press(Press::Talk);
        self.until(|r| r.voice.busy() && r.voice.state() != State::Idle);
        self.until(|r| !r.voice.busy());
    }

    /// Everything closed, and the pins as they were found.
    fn quiet(&self) {
        assert!(!self.dsp.capture && !self.dsp.playback && !self.dsp.lpass);
        let fresh = Sim::new();
        for pin in [32, 114, 133, 135, 137] {
            let at = pins::tlmm(pin);
            assert_eq!(
                self.sim.regs.get(&at).copied().unwrap_or(0),
                fresh.regs.get(&at).copied().unwrap_or(0),
                "GPIO{pin}"
            );
        }
        assert!(!self.shown.microphone);
        assert!(self.voice.heard.is_empty() && self.voice.reply.is_none());
    }
}

#[test]
fn off_does_nothing() {
    let mut r = Rig::new();
    r.voice = Voice::new(false).unwrap();
    r.press(Press::Talk);
    r.turn();
    assert!(r.sim.written.is_empty() && r.dsp.starts == 0 && r.amps.transfers == 0);
    assert!(r.shown.lines.is_empty());
}

#[test]
fn nothing_listens_without_a_press() {
    let mut r = Rig::new();
    for _ in 0..1_000 {
        r.turn();
    }
    r.press(Press::Stop);
    assert!(r.sim.written.is_empty() && r.dsp.starts == 0);
}

#[test]
fn a_whole_turn_by_the_end_of_speech() {
    let mut r = Rig::new();
    r.whole_turn();
    assert_eq!(r.model.asked.len(), 1, "{:?}", r.log.0);
    // About 1 s of speech with its margins, at 16 kHz.
    assert!(r.model.asked[0] > 3_200 && r.model.asked[0] < CAPTURE_MAX);
    // All of the reply went out, limited, in the right slot, at -40 dB.
    assert!(r.dsp.played.len() >= 2 * 47_000);
    assert!(r
        .dsp
        .played
        .iter()
        .all(|&s| s.unsigned_abs() <= PEAK as u16));
    assert!(r.dsp.played.iter().step_by(2).all(|&s| s == 0));
    assert_eq!(r.amps.loudest, 320);
    assert_eq!(r.model.cancels, 0);
    assert_eq!(r.model.forgot, 1);
    assert!(r.shown.lines[0].starts_with("Starting"));
    r.quiet();
}

#[test]
fn a_second_press_sends_at_once() {
    let mut r = Rig::new();
    r.dsp.speech = None;
    r.press(Press::Talk);
    r.until(|r| r.voice.listening());
    assert!(r.shown.microphone);
    for _ in 0..400 {
        r.turn();
    }
    r.press(Press::Talk);
    assert_eq!(r.model.asked.len(), 1, "{:?}", r.log.0);
    r.until(|r| !r.voice.busy());
    r.quiet();
}

#[test]
fn talking_stops_at_thirty_seconds() {
    let mut r = Rig::new();
    r.dsp.speech = None;
    r.press(Press::Talk);
    r.until(|r| !r.model.asked.is_empty() || !r.voice.busy() && r.dsp.starts == 1);
    assert!(r.model.asked.iter().all(|&n| n <= CAPTURE_MAX));
}

#[test]
fn silence_sends_nothing() {
    let mut r = Rig::new();
    r.dsp.speech = Some((u32::MAX - 1, u32::MAX));
    r.press(Press::Talk);
    r.until(|r| r.voice.listening());
    r.until(|r| !r.voice.busy());
    assert!(r.model.asked.is_empty(), "{:?}", r.log.0);
    assert_eq!(r.shown.lines.last(), Some(&"Nothing was said."));
    r.quiet();
}

/// Where a stop or a death may fall.
const PLACES: [fn(&Rig) -> bool; 5] = [
    |r| r.voice.starting != 0,
    |r| r.voice.listening(),
    |r| r.voice.state() == State::GeneratingText,
    |r| r.voice.state() == State::Speaking && r.model.working,
    |r| r.voice.state() == State::Speaking && !r.model.working,
];

#[test]
fn stop_in_every_state_ends_the_sound_at_once() {
    for (i, place) in PLACES.iter().enumerate() {
        for press in [Press::Stop, Press::Talk] {
            // A press of volume up while listening or starting is not a stop.
            if press == Press::Talk && i < 2 {
                continue;
            }
            let mut r = Rig::new();
            r.model.reply = 96_000;
            r.press(Press::Talk);
            r.until(place);
            r.press(press);
            assert!(!r.voice.busy(), "place {i}");
            let played = r.dsp.played.len();
            for _ in 0..50 {
                r.turn();
            }
            assert_eq!(r.dsp.played.len(), played, "place {i}");
            assert!(!r.model.working);
            r.quiet();
            // And the next turn works.
            r.whole_turn();
            r.quiet();
        }
    }
}

#[test]
fn the_dsp_dying_in_every_state_turns_voice_off_once() {
    for (i, place) in PLACES.iter().enumerate().skip(1) {
        let mut r = Rig::new();
        r.model.reply = 96_000;
        r.press(Press::Talk);
        r.until(place);
        r.dsp.dead = true;
        r.turn();
        assert!(!r.voice.is_on(), "place {i}");
        assert_eq!(r.dsp.stops, 1);
        assert!(r.shown.lines.last().unwrap().starts_with("Voice is off"));
        r.quiet();
        let lines = r.shown.lines.len();
        r.press(Press::Talk);
        r.turn();
        assert_eq!((r.shown.lines.len(), r.dsp.starts), (lines, 1));
    }
}

#[test]
fn failures_of_the_hardware_turn_voice_off() {
    type Break = fn(&mut Rig);
    let breaks: [Break; 6] = [
        |r| r.dsp.fail_start = true,
        |r| r.dsp.fail_lpass = true,
        |r| r.sim.no_codec = true,
        |r| r.dsp.deaf = true,
        |r| r.amps.wrong_id = true,
        |r| r.amps.trip_after_reads = Some((10, 0x8000_0000)),
    ];
    for (i, broken) in breaks.iter().enumerate() {
        let mut r = Rig::new();
        broken(&mut r);
        r.press(Press::Talk);
        r.until(|r| !r.voice.is_on());
        assert!(
            r.shown.lines.last().unwrap().starts_with("Voice is off"),
            "{i}"
        );
        if i > 0 {
            assert!(!r.dsp.capture && !r.dsp.playback, "{i}");
        }
    }
}

#[test]
fn a_model_that_will_not_leaves_voice_on() {
    let mut r = Rig::new();
    r.model.refuse = Some("No model is loaded.");
    r.press(Press::Talk);
    r.until(|r| !r.shown.lines.is_empty() && !r.voice.busy());
    assert!(r.voice.is_on());
    assert_eq!(r.shown.lines.last(), Some(&"No model is loaded."));
    r.quiet();
}

#[test]
fn a_slow_loudspeaker_loses_nothing() {
    let mut fast = Rig::new();
    fast.whole_turn();
    let mut slow = Rig::new();
    slow.dsp.most = Some(100);
    slow.whole_turn();
    let loud = |d: &FakeDsp| d.played.iter().filter(|s| s.unsigned_abs() > 100).count();
    assert!(slow.voice.is_on(), "{:?}", slow.log.0);
    let (a, b) = (loud(&fast.dsp), loud(&slow.dsp));
    assert!(a > 30_000 && a.abs_diff(b) < a / 50, "{a} {b}");
}

#[test]
fn a_slow_model_gets_silence_between_and_is_said_whole() {
    let mut r = Rig::new();
    r.model.step = 24;
    r.model.reply = 24_000;
    r.whole_turn();
    assert!(r.voice.is_on(), "{:?}", r.log.0);
    assert!(r.dsp.played.len() >= 2 * 47_000);
    r.quiet();
}

#[test]
fn a_model_that_stops_for_long_closes_the_loudspeaker_until_it_goes_on() {
    let mut r = Rig::new();
    r.model.step = 4_800;
    r.press(Press::Talk);
    r.until(|r| r.voice.state() == State::Speaking);
    // It goes on thinking and makes nothing for 40 s.
    r.model.think = u32::MAX;
    r.model.waited = 0;
    for _ in 0..8_000 {
        r.turn();
    }
    assert!(!r.dsp.playback && r.voice.busy() && r.voice.is_on());
    r.model.think = 0;
    r.until(|r| !r.voice.busy());
    assert!(r.voice.is_on(), "{:?}", r.log.0);
    r.quiet();
}

#[test]
fn a_reply_replaced_from_elsewhere_stops() {
    let mut r = Rig::new();
    r.model.reply = 96_000;
    r.press(Press::Talk);
    r.until(|r| r.voice.state() == State::Speaking);
    r.model.working = false;
    r.model.wav.truncate(WAV_HEAD);
    r.turn();
    assert!(!r.voice.busy());
    r.quiet();
}

#[test]
fn the_dsp_stays_up_until_a_restart() {
    let mut r = Rig::new();
    r.whole_turn();
    assert_eq!((r.dsp.starts, r.dsp.stops), (1, 0));
    // It cannot be started twice.
    r.sim.us += 600_000_000;
    r.turn();
    assert_eq!(r.dsp.stops, 0);
    r.whole_turn();
    r.with(|v, io| v.shutdown(io));
    assert_eq!(r.dsp.stops, 1);
    r.quiet();
}

#[test]
fn a_hundred_turns_keep_nothing() {
    let mut r = Rig::new();
    r.model.step = 24_000;
    for turn in 0..100 {
        r.whole_turn();
        assert!(r.voice.is_on(), "turn {turn}: {:?}", r.log.0);
        r.quiet();
        assert_eq!(r.voice.heard.capacity(), 0);
        r.dsp.played = Vec::new();
        r.sim.written = Vec::new();
    }
    assert_eq!(r.model.asked.len(), 100);
}

#[test]
fn a_long_step_of_the_model_keeps_the_sound_going_and_can_be_stopped() {
    let mut r = Rig::new();
    r.model.reply = 96_000;
    r.model.step = 96_000;
    r.press(Press::Talk);
    r.until(|r| r.voice.state() == State::Speaking);
    for _ in 0..200 {
        r.turn();
    }
    let before = r.dsp.played.len();
    // 0.3 s in which no turn is taken.
    for _ in 0..60 {
        r.sim.us += 5_000;
        r.voice.between(&mut r.sim, &mut r.amps, &mut r.dsp);
    }
    // At least 0.25 s of stereo went out, and it was speech.
    let more = &r.dsp.played[before..];
    assert!(more.len() > 24_000, "{}", more.len());
    assert!(more.iter().filter(|s| s.unsigned_abs() > 100).count() > 10_000);
    assert!(r
        .voice
        .interrupt(Press::Stop, &mut r.sim, &mut r.amps, &mut r.dsp));
    assert!(!r.dsp.playback);
    r.turn();
    assert!(!r.voice.busy() && !r.model.working);
    r.quiet();
}

#[test]
fn a_reply_of_one_sentence_is_said() {
    let mut r = Rig::new();
    // Nothing is said while it is written; all of it when asked for again.
    r.model.reply = 0;
    r.model.late = 24_000;
    r.press(Press::Talk);
    r.until(|r| r.voice.state() == State::Speaking);
    r.until(|r| !r.voice.busy());
    assert_eq!(r.model.speaks, 2);
    r.quiet();
}

#[test]
fn a_long_pause_to_cool_is_no_failure() {
    let mut r = Rig::new();
    r.model.cooling = true;
    r.model.think = 100_000;
    r.press(Press::Talk);
    r.until(|r| r.voice.state() == State::GeneratingText);
    for _ in 0..30 {
        r.sim.us += 10_000_000;
        r.turn();
    }
    assert!(r.voice.is_on() && r.voice.busy());
    r.press(Press::Stop);
    r.quiet();
}
