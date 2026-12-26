//! `bmllm.voice=on`: a spoken conversation with the phone alone
//! (`phone_audio::voice`). Volume up (or `talk` on the console) starts and
//! sends, volume down (or `hush`) stops. Without the word nothing here does
//! anything. `docs/phase37/VOICE-CONVERSATION.md`.

use alloc::vec::Vec;

use lpass_dsp::audio::Audio;
use phone_audio::i2c::BitBang;
use phone_audio::voice::{Assistant, DspHost, Io, Press, Screen};
use phone_audio::{Dsp, DspError};
use platform_alioth::audio::{mark, Registers};
use platform_alioth::failsafe;
use tui::app::App;
use tui::engine::Media;
use tui::input::UiAction;

use crate::adsp::Adsp;
use crate::audio::{Console, Link};

/// What is asked with what was said, as the companion page asks.
const QUESTION: &str = "Answer what is said.";

/// The audio DSP's session, started at the first use.
struct Host {
    dtb: &'static [u8],
    adsp: Option<Adsp>,
    lost: bool,
}

impl Host {
    fn link<T>(&mut self, f: impl FnOnce(&mut Link<'_, '_>) -> T) -> Option<T> {
        let adsp = self.adsp.as_mut()?;
        let mut link = Link::new(adsp);
        link.lost = self.lost;
        let out = f(&mut link);
        self.lost = link.lost;
        Some(out)
    }
}

impl Dsp for Host {
    fn lpass_on(&mut self) -> Result<(), DspError> {
        self.link(|l| l.lpass_on())
            .unwrap_or(Err(DspError::NotReady))
    }
    fn lpass_off(&mut self) {
        self.link(|l| l.lpass_off());
    }
    fn capture_open(&mut self) -> Result<(), DspError> {
        self.link(|l| l.capture_open())
            .unwrap_or(Err(DspError::NotReady))
    }
    fn capture_read(&mut self, out: &mut [i16]) -> Result<usize, DspError> {
        self.link(|l| l.capture_read(out))
            .unwrap_or(Err(DspError::NotReady))
    }
    fn capture_close(&mut self) {
        self.link(|l| l.capture_close());
    }
    fn playback_open(&mut self) -> Result<(), DspError> {
        self.link(|l| l.playback_open())
            .unwrap_or(Err(DspError::NotReady))
    }
    fn playback_write(&mut self, stereo: &[i16]) -> Result<usize, DspError> {
        self.link(|l| l.playback_write(stereo))
            .unwrap_or(Err(DspError::NotReady))
    }
    fn playback_close(&mut self) {
        self.link(|l| l.playback_close());
    }
}

impl DspHost for Host {
    fn start(&mut self) -> Result<(), &'static str> {
        if self.adsp.is_none() {
            println!("BMLLM: voice: starting the audio DSP");
            // Seconds, and bounded inside.
            let _long = failsafe::long_step();
            self.lost = false;
            self.adsp = crate::adsp::start(self.dtb, 8)?;
        }
        self.adsp.as_ref().map(|_| ()).ok_or("no DSP")
    }

    fn stop(&mut self) {
        if let Some(adsp) = self.adsp.take() {
            let _long = failsafe::long_step();
            if !crate::adsp::stop(adsp) {
                println!("BMLLM: voice: the DSP is not shut down: restart the phone");
            }
        }
    }

    fn alive(&mut self) -> bool {
        // Also while nothing is open, so that a death is heard of.
        self.link(|l| l.check().is_ok());
        !self.lost && self.adsp.as_ref().is_none_or(|a| a.ready())
    }
}

struct Model<'a> {
    app: &'a mut App,
    /// A question of ours was asked and its sound is not yet dropped.
    asked: &'a mut bool,
}

impl Assistant for Model<'_> {
    fn send(&mut self, sound: Vec<i16>) -> Result<(), &'static str> {
        self.app.web_send(QUESTION, Some(Media::Sound(sound)))?;
        *self.asked = true;
        Ok(())
    }
    fn speak(&mut self) -> Result<(), &'static str> {
        self.app.web_speak()
    }
    fn said(&self) -> Option<&[u8]> {
        self.app.web_said()
    }
    fn busy(&self) -> bool {
        self.app.web_busy()
    }
    fn unsaid(&self) -> bool {
        self.app.web_unsaid()
    }
    fn cooling(&self) -> bool {
        self.app.web_cooling()
    }
    fn progress(&self) -> u64 {
        self.app.web_version()
    }
    fn cancel(&mut self) {
        if self.app.web_busy() {
            self.app.on_action(UiAction::Cancel);
        }
    }
    fn forget(&mut self) {
        if core::mem::take(self.asked) {
            self.app.web_forget_said();
        }
    }
}

#[derive(Default)]
struct Shown {
    line: Option<&'static str>,
    marked: bool,
}

/// The line and the red bar. The bar is drawn again while the microphone is on,
/// as the screen is drawn over it.
struct View<'a> {
    shown: &'a mut Shown,
    line: &'a mut Option<Option<&'static str>>,
}

impl Screen for View<'_> {
    fn show(&mut self, microphone: bool, line: Option<&'static str>) {
        if microphone || self.shown.marked {
            mark(microphone);
        }
        if microphone != self.shown.marked {
            println!(
                "BMLLM: MICROPHONE {}",
                if microphone { "ON" } else { "OFF" }
            );
        }
        self.shown.marked = microphone;
        if line != self.shown.line {
            self.shown.line = line;
            println!("BMLLM: voice: {}", line.unwrap_or("done"));
            *self.line = Some(line);
        }
    }
}

pub(crate) struct Voice {
    inner: phone_audio::voice::Voice,
    host: Host,
    i2c: BitBang,
    shown: Shown,
    asked: bool,
}

impl Voice {
    /// `None` without `bmllm.voice=on`.
    pub(crate) fn new(dtb: &'static [u8], bootargs: Option<&str>) -> Option<Self> {
        bootargs?
            .split_whitespace()
            .find(|w| *w == "bmllm.voice=on")?;
        let inner = phone_audio::voice::Voice::new(true)
            .map_err(|why| println!("BMLLM: voice: off: {why}"))
            .ok()?;
        println!("BMLLM: voice on: volume up talks, volume down stops (console: talk, hush)");
        Some(Self {
            inner,
            host: Host {
                dtb,
                adsp: None,
                lost: false,
            },
            i2c: BitBang::default(),
            shown: Shown::default(),
            asked: false,
        })
    }

    fn with(
        &mut self,
        app: &mut App,
        f: impl FnOnce(&mut phone_audio::voice::Voice, &mut Io<'_, Registers, BitBang>),
    ) {
        let mut line = None;
        let mut bus = Registers::with_speaker();
        let mut io = Io {
            bus: &mut bus,
            i2c: &mut self.i2c,
            dsp: &mut self.host,
            ai: &mut Model {
                app: &mut *app,
                asked: &mut self.asked,
            },
            screen: &mut View {
                shown: &mut self.shown,
                line: &mut line,
            },
            log: &mut Console,
        };
        f(&mut self.inner, &mut io);
        if let Some(line) = line {
            app.set_voice_line(line);
        }
    }

    pub(crate) fn press(&mut self, app: &mut App, talk: bool) {
        self.with(app, |v, io| v.press(press_of(talk), io));
    }

    /// Once a turn of the main loop.
    pub(crate) fn turn(&mut self, app: &mut App) {
        self.with(app, |v, io| v.turn(io));
    }

    /// A turn of the conversation is under way.
    pub(crate) fn busy(&self) -> bool {
        self.inner.busy()
    }

    /// During a long step of the model: the sound goes on.
    pub(crate) fn between(&mut self) {
        let mut bus = Registers::with_speaker();
        self.inner.between(&mut bus, &mut self.i2c, &mut self.host);
    }

    /// A press during such a step; true if the step is to be given up.
    pub(crate) fn interrupt(&mut self, talk: bool) -> bool {
        let mut bus = Registers::with_speaker();
        self.inner
            .interrupt(press_of(talk), &mut bus, &mut self.i2c, &mut self.host)
    }

    /// Before a restart.
    pub(crate) fn shutdown(&mut self, app: &mut App) {
        self.with(app, |v, io| v.shutdown(io));
    }
}

fn press_of(talk: bool) -> Press {
    if talk {
        Press::Talk
    } else {
        Press::Stop
    }
}
