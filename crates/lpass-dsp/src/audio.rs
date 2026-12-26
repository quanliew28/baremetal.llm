//! What the codec and amplifier code may ask of the audio DSP.
//!
//! Nothing here waits. A call starts a sequence of commands and returns a
//! [`Ticket`]; [`Audio::poll`] moves it on, and [`Event::Done`] with the same
//! ticket says how it ended. One sequence runs at a time: while one does, the
//! calls that start another give [`AudioError::Busy`].

/// Samples a second, both ways.
pub const RATE: u32 = 48_000;

/// The DSP's own clock and power switches of the LPASS macros ("votes").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreVote {
    /// `LPASS_HW_MACRO`: the codec macros.
    Macro,
    /// `LPASS_HW_DCODEC`: the digital codec.
    Dcodec,
}

/// A clock the DSP switches for us.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    /// The DSP's number for it.
    pub id: u32,
    pub hz: u32,
    /// The DSP's "attribute": how the clock is coupled or inverted.
    pub attribute: u16,
}

impl Clock {
    /// The bit clock of the tertiary MI2S interface (the speakers' on this
    /// phone), for two slots of 16 bits at [`RATE`].
    pub const TERTIARY_MI2S_BIT: Clock = Clock {
        id: 0x104,
        hz: RATE * 16 * 2,
        attribute: 1,
    };
    /// The transmit codec macro's core clock.
    pub const TX_CORE: Clock = Clock {
        id: 0x30c,
        hz: 19_200_000,
        attribute: 1,
    };
    /// The transmit codec macro's second ("NPL") clock.
    pub const TX_NPL: Clock = Clock {
        id: 0x30d,
        hz: 19_200_000,
        attribute: 1,
    };
}

/// The data line of an I2S port.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DataLine {
    Sd0,
    Sd1,
    Sd2,
    Sd3,
}

/// Sound out, through an I2S port: 16 bits, [`RATE`], one or two channels.
/// The pins of the port are the caller's to set, and so is its bit clock
/// ([`Audio::set_clock`], before [`Audio::open_playback`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaybackConfig {
    /// The DSP's number of the port.
    pub port: u16,
    pub line: DataLine,
    /// 1 or 2.
    pub channels: u8,
}

impl PlaybackConfig {
    /// `TERTIARY_MI2S_RX`, data line 1: the speakers' port on this phone.
    pub const TERTIARY_MI2S: u16 = 0x1004;
}

/// Sound in, from a codec DMA port: 16 bits, [`RATE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureConfig {
    /// The DSP's number of the port.
    pub port: u16,
    /// 1 or 2.
    pub channels: u8,
    /// Which channels of the port are live, a bit each.
    pub mask: u16,
}

impl CaptureConfig {
    /// `TX_CDC_DMA_TX_3`: the microphones' decimators.
    pub const TX_CDC_DMA_TX_3: u16 = 0xb037;
}

/// Names a sequence that was started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioError {
    /// The DSP is not up, or has given up.
    NotReady,
    /// Another sequence is running.
    Busy,
    /// Open already, or not open.
    State,
    /// A value this does not do.
    Config,
    /// The DSP did not answer in time.
    Timeout,
    /// The DSP refused, with its status.
    Refused(u32),
    /// The link to the DSP took nothing.
    Link,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// The sequence of that ticket ended. A failed open has been undone.
    Done {
        ticket: Ticket,
        result: Result<(), AudioError>,
    },
    /// The playback ran out of samples.
    Underflow,
    /// Recorded samples were lost: [`Audio::read`] was not called in time.
    Overrun,
    /// The DSP refused or failed a buffer.
    BufferError,
    /// The DSP gave up or restarted. Every stream is closed.
    Dead,
}

/// The DSP's audio services.
///
/// Buffers are bounded: [`Audio::write`] takes only what fits, and
/// [`Audio::read`] gives only what has come. `close_*` and [`Audio::cancel`]
/// drop what is queued.
pub trait Audio {
    /// Whether the DSP's audio services are up.
    fn ready(&self) -> bool;
    /// Takes what the DSP has sent and moves the running sequence on.
    fn poll(&mut self, now_ms: u64);
    fn next_event(&mut self) -> Option<Event>;

    fn vote(&mut self, vote: CoreVote) -> Result<Ticket, AudioError>;
    fn devote(&mut self, vote: CoreVote) -> Result<Ticket, AudioError>;
    fn set_clock(&mut self, clock: Clock, on: bool) -> Result<Ticket, AudioError>;

    fn open_playback(&mut self, config: PlaybackConfig) -> Result<Ticket, AudioError>;
    /// Takes interleaved samples, whole frames only; returns how many samples.
    /// They are sent in periods of 960 frames; a part of one left at
    /// [`Audio::close_playback`] is dropped, so pad the end with zeros.
    fn write(&mut self, samples: &[i16]) -> usize;
    fn close_playback(&mut self) -> Result<Ticket, AudioError>;

    fn open_capture(&mut self, config: CaptureConfig) -> Result<Ticket, AudioError>;
    /// Gives interleaved samples that have been recorded; returns how many.
    fn read(&mut self, out: &mut [i16]) -> usize;
    fn close_capture(&mut self) -> Result<Ticket, AudioError>;

    /// Closes every stream, gives back every vote and clock it holds, and
    /// forgets a sequence that runs. The ticket ends when all that is done.
    fn cancel(&mut self) -> Result<Ticket, AudioError>;
}
