//! The frames a live stream of sound comes in. docs/phase37/MICROPHONE-BRIDGE.md
//! has the format.

use alloc::vec::Vec;

use crate::RATES;

pub const MAGIC: [u8; 4] = *b"PCM1";
pub const VERSION: u8 = 1;
pub const HEADER: usize = 36;
/// Signed 16-bit, little-endian, channels interleaved.
pub const ENCODING_I16: u8 = 1;
/// The last frame of a stream.
pub const FLAG_END: u8 = 1;
/// The most samples of one channel in a frame: 100 ms at 48 kHz.
pub const MAX_SAMPLES: u32 = 4_800;
pub const MAX_CHANNELS: u8 = 2;
pub const MAX_PAYLOAD: usize = MAX_SAMPLES as usize * MAX_CHANNELS as usize * 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub stream: u32,
    pub sequence: u32,
    /// Samples of one channel sent before this frame.
    pub time: u64,
    pub rate: u32,
    pub channels: u8,
    /// Samples of one channel in this frame.
    pub samples: u32,
    pub end: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    NotAFrame,
    Version,
    Flags,
    Encoding,
    Channels,
    Rate,
    /// The sample count or the payload length is wrong.
    Length,
    NoMemory,
}

impl Header {
    pub fn payload_len(&self) -> usize {
        self.samples as usize * usize::from(self.channels) * 2
    }

    /// The bytes of the header. For senders and tests; checks nothing.
    pub fn encode(&self) -> [u8; HEADER] {
        let mut out = [0; HEADER];
        out[..4].copy_from_slice(&MAGIC);
        out[4] = VERSION;
        out[5] = if self.end { FLAG_END } else { 0 };
        out[6] = ENCODING_I16;
        out[7] = self.channels;
        out[8..12].copy_from_slice(&self.stream.to_le_bytes());
        out[12..16].copy_from_slice(&self.sequence.to_le_bytes());
        out[16..24].copy_from_slice(&self.time.to_le_bytes());
        out[24..28].copy_from_slice(&self.rate.to_le_bytes());
        out[28..32].copy_from_slice(&self.samples.to_le_bytes());
        out[32..36].copy_from_slice(&(self.payload_len() as u32).to_le_bytes());
        out
    }

    pub fn parse(b: &[u8; HEADER]) -> Result<Self, FrameError> {
        let word = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        if b[..4] != MAGIC {
            return Err(FrameError::NotAFrame);
        }
        if b[4] != VERSION {
            return Err(FrameError::Version);
        }
        if b[5] & !FLAG_END != 0 {
            return Err(FrameError::Flags);
        }
        if b[6] != ENCODING_I16 {
            return Err(FrameError::Encoding);
        }
        let header = Self {
            stream: word(8),
            sequence: word(12),
            time: u64::from(word(16)) | u64::from(word(20)) << 32,
            rate: word(24),
            channels: b[7],
            samples: word(28),
            end: b[5] & FLAG_END != 0,
        };
        if !(1..=MAX_CHANNELS).contains(&header.channels) {
            return Err(FrameError::Channels);
        }
        if !RATES.contains(&header.rate) {
            return Err(FrameError::Rate);
        }
        // Only the last frame may be empty.
        if header.samples > MAX_SAMPLES
            || (header.samples == 0 && !header.end)
            || word(32) as usize != header.payload_len()
        {
            return Err(FrameError::Length);
        }
        Ok(header)
    }
}

/// A whole frame.
pub struct Frame<'a> {
    pub header: Header,
    pub payload: &'a [u8],
}

impl core::fmt::Debug for Frame<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Frame")
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}

/// Puts frames together from pieces of any size.
pub struct Reader {
    head: [u8; HEADER],
    have: usize,
    header: Option<Header>,
    payload: Vec<u8>,
    failed: Option<FrameError>,
}

impl core::fmt::Debug for Reader {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Reader")
            .field("header", &self.header)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

impl Reader {
    pub fn new() -> Result<Self, FrameError> {
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(MAX_PAYLOAD)
            .map_err(|_| FrameError::NoMemory)?;
        Ok(Self {
            head: [0; HEADER],
            have: 0,
            header: None,
            payload,
            failed: None,
        })
    }

    /// Takes bytes up to the end of one frame. Says how many, and the frame if
    /// it is whole. After an error there is no finding the next frame: the
    /// error stays until `reset`.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<(usize, Option<Frame<'_>>), FrameError> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        let mut used = 0;
        // With the whole header in, the payload is being read.
        let header = match self.header.filter(|_| self.have == HEADER) {
            Some(header) => header,
            None => {
                self.header = None;
                used = bytes.len().min(HEADER - self.have);
                self.head[self.have..self.have + used].copy_from_slice(&bytes[..used]);
                self.have += used;
                if self.have < HEADER {
                    return Ok((used, None));
                }
                let header = Header::parse(&self.head).inspect_err(|&e| self.failed = Some(e))?;
                self.header = Some(header);
                self.payload.clear();
                header
            }
        };
        let want = header.payload_len() - self.payload.len();
        let take = want.min(bytes.len() - used);
        self.payload.extend_from_slice(&bytes[used..used + take]);
        used += take;
        if take < want {
            return Ok((used, None));
        }
        self.have = 0;
        Ok((
            used,
            Some(Frame {
                header,
                payload: &self.payload,
            }),
        ))
    }

    /// Whether a frame is part way in.
    pub fn is_partial(&self) -> bool {
        self.have > 0
    }

    pub fn reset(&mut self) {
        self.have = 0;
        self.header = None;
        self.payload.clear();
        self.failed = None;
    }
}
