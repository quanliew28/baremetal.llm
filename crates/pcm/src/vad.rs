//! Speech found by its energy above a noise floor that adapts. It cannot tell
//! speech from another loud sound that lasts. docs/phase37/VOICE-ACTIVITY.md

/// A floor taken from the first frame is at most this: -30 dBFS.
const FIRST_FLOOR: f32 = 1e-3;
/// How far the floor moves to a frame: down, up in silence, up in speech.
const FALL: f32 = 0.3;
const RISE: f32 = 0.05;
const CREEP: f32 = 0.002;
/// Loud sound needed to say that speech goes on after a pause.
const RESUME_MS: u32 = 40;
pub const MAX_UTTERANCE_MS: u32 = 60_000;
pub const MAX_WAIT_MS: u32 = 600_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VadConfig {
    /// 10, 20 or 40.
    pub frame_ms: u32,
    /// A frame this many times the floor's power begins speech.
    pub start_ratio: f32,
    /// Speech goes on above this many times the floor.
    pub stop_ratio: f32,
    /// Mean square below which nothing is speech, full scale being 1.
    pub min_power: f32,
    /// Speech shorter than this is nothing.
    pub min_speech_ms: u32,
    /// Quiet that ends an utterance.
    pub end_delay_ms: u32,
    /// Sound kept from before the start.
    pub pre_roll_ms: u32,
    /// Sound kept after the last loud frame.
    pub post_roll_ms: u32,
    pub max_utterance_ms: u32,
    /// No speech for this long is reported; 0 never.
    pub silence_timeout_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            frame_ms: 20,
            // 9 dB and 5 dB above the floor.
            start_ratio: 8.0,
            stop_ratio: 3.0,
            // -50 dBFS.
            min_power: 1e-5,
            min_speech_ms: 100,
            end_delay_ms: 700,
            pre_roll_ms: 300,
            post_roll_ms: 200,
            max_utterance_ms: 30_000,
            silence_timeout_ms: 8_000,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    Rate,
    Frame,
    Ratio,
    Time,
}

/// Positions count the samples pushed since `new` or `reset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// Speech began; the position includes the pre-roll.
    SpeechStart(u64),
    /// It ended; the position includes the post-roll.
    SpeechEnd(u64),
    /// It was cut at the longest utterance.
    TooLong(u64),
    /// Nothing was said for the silence timeout.
    Silence,
}

#[derive(Clone, Copy, Debug)]
enum State {
    Quiet,
    /// Loud, but not for long enough yet.
    Maybe {
        start: u64,
        loud: u64,
    },
    Speech {
        start: u64,
        /// The end of the last loud frame.
        heard: u64,
        resumed: u64,
    },
}

#[derive(Debug)]
pub struct Vad {
    config: VadConfig,
    rate: u32,
    frame: u32,
    /// The frame being filled.
    sum: f32,
    filled: u32,
    position: u64,
    floor: Option<f32>,
    state: State,
    /// Where the last utterance ended: a pre-roll does not reach before it.
    last_end: u64,
    /// Since when nothing was said, and whether that was reported.
    quiet_since: u64,
    told: bool,
}

impl Vad {
    pub fn new(rate: u32, config: VadConfig) -> Result<Self, ConfigError> {
        let c = &config;
        if !crate::RATES.contains(&rate) {
            return Err(ConfigError::Rate);
        }
        if ![10, 20, 40].contains(&c.frame_ms) {
            return Err(ConfigError::Frame);
        }
        if !(c.stop_ratio >= 1.0
            && c.start_ratio >= c.stop_ratio
            && c.start_ratio.is_finite()
            && c.min_power > 0.0
            && c.min_power <= FIRST_FLOOR)
        {
            return Err(ConfigError::Ratio);
        }
        let times = [
            c.min_speech_ms,
            c.end_delay_ms,
            c.pre_roll_ms,
            c.post_roll_ms,
        ];
        if times.iter().any(|&t| t > 10_000)
            || c.max_utterance_ms > MAX_UTTERANCE_MS
            || c.max_utterance_ms <= c.min_speech_ms
            || c.silence_timeout_ms > MAX_WAIT_MS
            || c.post_roll_ms > c.end_delay_ms
        {
            return Err(ConfigError::Time);
        }
        Ok(Self {
            config,
            rate,
            frame: rate * config.frame_ms / 1000,
            sum: 0.0,
            filled: 0,
            position: 0,
            floor: None,
            state: State::Quiet,
            last_end: 0,
            quiet_since: 0,
            told: false,
        })
    }

    pub fn config(&self) -> &VadConfig {
        &self.config
    }

    pub fn in_speech(&self) -> bool {
        matches!(self.state, State::Speech { .. })
    }

    /// The noise floor's mean square.
    pub fn floor(&self) -> f32 {
        self.floor.unwrap_or(self.config.min_power)
    }

    pub fn reset(&mut self) {
        self.sum = 0.0;
        self.filled = 0;
        self.position = 0;
        self.floor = None;
        self.state = State::Quiet;
        self.last_end = 0;
        self.quiet_since = 0;
        self.told = false;
    }

    /// Takes mono samples in pieces of any size.
    pub fn push(&mut self, samples: &[f32], mut on: impl FnMut(Event)) {
        for &s in samples {
            if s.is_finite() {
                self.sum += s.clamp(-1.0, 1.0) * s.clamp(-1.0, 1.0);
            }
            self.filled += 1;
            self.position += 1;
            if self.filled == self.frame {
                let power = self.sum / self.frame as f32;
                self.sum = 0.0;
                self.filled = 0;
                self.judge(power, &mut on);
            }
        }
    }

    fn samples(&self, ms: u32) -> u64 {
        u64::from(ms) * u64::from(self.rate) / 1000
    }

    fn judge(&mut self, power: f32, on: &mut impl FnMut(Event)) {
        let c = self.config;
        let floor = *self
            .floor
            .get_or_insert(power.clamp(c.min_power, FIRST_FLOOR));
        let loud = power > (floor * c.start_ratio).max(c.min_power);
        let held = power > (floor * c.stop_ratio).max(c.min_power);
        let frame = u64::from(self.frame);
        let begin = self.position - frame;

        let step = match self.state {
            _ if power < floor => FALL,
            State::Quiet if !loud => RISE,
            _ => CREEP,
        };
        self.floor = Some((floor + step * (power - floor)).max(c.min_power));

        self.state = match self.state {
            State::Quiet if loud => State::Maybe {
                start: begin,
                loud: frame,
            },
            State::Maybe { start, loud } if held => State::Maybe {
                start,
                loud: loud + frame,
            },
            State::Speech {
                start,
                heard,
                resumed,
            } => {
                // A lone loud frame in the quiet after speech, such as a key,
                // does not put the end off.
                let resumed = if held { resumed + frame } else { 0 };
                let goes_on = resumed >= self.samples(RESUME_MS) || (resumed > 0 && heard == begin);
                State::Speech {
                    start,
                    heard: if goes_on { self.position } else { heard },
                    resumed,
                }
            }
            _ => State::Quiet,
        };

        if let State::Maybe { start, loud } = self.state {
            if loud >= self.samples(c.min_speech_ms) {
                let from = start
                    .saturating_sub(self.samples(c.pre_roll_ms))
                    .max(self.last_end);
                on(Event::SpeechStart(from));
                self.state = State::Speech {
                    start: from,
                    heard: self.position,
                    resumed: loud,
                };
            }
        }

        match self.state {
            State::Speech { start, heard, .. } => {
                if self.position - start >= self.samples(c.max_utterance_ms) {
                    let end = start + self.samples(c.max_utterance_ms);
                    on(Event::TooLong(end));
                    // What is still sounding is taken for noise from here on.
                    self.floor = Some(power.max(c.min_power));
                    self.close(end);
                } else if self.position - heard >= self.samples(c.end_delay_ms) {
                    let end = (heard + self.samples(c.post_roll_ms)).min(self.position);
                    on(Event::SpeechEnd(end));
                    self.close(end);
                }
            }
            State::Quiet => {
                let wait = self.samples(c.silence_timeout_ms);
                if wait > 0 && !self.told && self.position - self.quiet_since >= wait {
                    self.told = true;
                    on(Event::Silence);
                }
            }
            State::Maybe { .. } => {}
        }
    }

    fn close(&mut self, end: u64) {
        self.state = State::Quiet;
        self.last_end = end;
        self.quiet_since = self.position;
        self.told = false;
    }
}
