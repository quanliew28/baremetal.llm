//! One stream of sound going into a ring: which frames belong, and what is missing.

use crate::convert::to_f32;
use crate::frame::{Frame, MAX_CHANNELS};
use crate::ring::Ring;
use crate::RATES;

/// Sample frames converted at once.
const CHUNK: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejected {
    /// No stream is open, or it has ended.
    Closed,
    /// Of another stream.
    Stale,
    /// Not the rate or the channels the stream started with.
    Format,
    /// The sequence or the sample time went back.
    Repeated,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Accepted {
    /// Samples put in the ring.
    pub stored: usize,
    /// Sound was lost before this frame.
    pub gap: bool,
    pub end: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub frames: u64,
    pub rejected: u64,
    pub gaps: u64,
    pub lost_frames: u64,
    pub lost_samples: u64,
}

#[derive(Clone, Copy, Debug)]
struct Open {
    id: u32,
    rate: u32,
    channels: u8,
    next_sequence: u64,
    next_time: u64,
    paused: bool,
    /// Sound was left out by a pause.
    broken: bool,
    /// When the first frame came, and its sample time.
    first: Option<(u64, u64)>,
}

#[derive(Debug, Default)]
pub struct Receiver {
    open: Option<Open>,
    counts: Counts,
}

impl Receiver {
    pub fn new() -> Self {
        Self::default()
    }

    /// Opens stream `id`; the frames of any other are stale from here on. The
    /// caller empties the ring, or keeps another one, so that two streams are
    /// not joined. The ring is at the stream's rate and takes mono.
    pub fn start(&mut self, id: u32, rate: u32, channels: u8) -> Result<(), Rejected> {
        if !RATES.contains(&rate) || !(1..=MAX_CHANNELS).contains(&channels) {
            self.open = None;
            return Err(Rejected::Format);
        }
        self.counts = Counts::default();
        self.open = Some(Open {
            id,
            rate,
            channels,
            next_sequence: 0,
            next_time: 0,
            paused: false,
            broken: false,
            first: None,
        });
        Ok(())
    }

    /// Frames are followed but their sound is dropped.
    pub fn pause(&mut self) {
        if let Some(open) = &mut self.open {
            open.paused = true;
            open.broken = true;
        }
    }

    pub fn resume(&mut self) {
        if let Some(open) = &mut self.open {
            open.paused = false;
        }
    }

    pub fn stop(&mut self) {
        self.open = None;
    }

    pub fn stream(&self) -> Option<u32> {
        self.open.map(|o| o.id)
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// Milliseconds the sender's samples are behind the clock since the first
    /// frame; negative when ahead. Includes the delay of the link.
    pub fn drift_ms(&self, now_ms: u64) -> Option<i64> {
        let open = self.open?;
        let (then, time) = open.first?;
        let sent = (open.next_time - time).saturating_mul(1000) / u64::from(open.rate);
        Some(now_ms.saturating_sub(then) as i64 - sent as i64)
    }

    pub fn accept(
        &mut self,
        frame: &Frame<'_>,
        ring: &mut Ring,
        now_ms: u64,
    ) -> Result<Accepted, Rejected> {
        let result = self.take(frame, ring, now_ms);
        match result {
            Ok(_) => self.counts.frames += 1,
            Err(_) => self.counts.rejected += 1,
        }
        result
    }

    fn take(
        &mut self,
        frame: &Frame<'_>,
        ring: &mut Ring,
        now_ms: u64,
    ) -> Result<Accepted, Rejected> {
        let h = frame.header;
        let open = self.open.as_mut().ok_or(Rejected::Closed)?;
        if h.stream != open.id {
            return Err(Rejected::Stale);
        }
        if h.rate != open.rate
            || h.rate != ring.rate()
            || h.channels != open.channels
            || frame.payload.len() != h.payload_len()
        {
            return Err(Rejected::Format);
        }
        let sequence = u64::from(h.sequence);
        if sequence < open.next_sequence || h.time < open.next_time {
            return Err(Rejected::Repeated);
        }
        let lost_frames = sequence - open.next_sequence;
        let lost_samples = h.time - open.next_time;
        let gap = lost_frames > 0 || lost_samples > 0;
        if gap {
            self.counts.gaps += 1;
            self.counts.lost_frames += lost_frames;
            self.counts.lost_samples = self.counts.lost_samples.saturating_add(lost_samples);
        }
        open.next_sequence = sequence + 1;
        open.next_time = h.time.saturating_add(u64::from(h.samples));
        open.first.get_or_insert((now_ms, h.time));
        if gap {
            open.broken = true;
        }
        let mut stored = 0;
        if !open.paused && h.samples > 0 {
            if core::mem::take(&mut open.broken) {
                ring.mark_gap();
            }
            stored = store(frame.payload, usize::from(h.channels), ring, now_ms);
        }
        if h.end {
            self.open = None;
        }
        Ok(Accepted {
            stored,
            gap,
            end: h.end,
        })
    }
}

fn store(payload: &[u8], channels: usize, ring: &mut Ring, now_ms: u64) -> usize {
    let mut mono = [0.0; CHUNK];
    let mut stored = 0;
    for chunk in payload.chunks(CHUNK * channels * 2) {
        let mut count = 0;
        for (out, group) in mono.iter_mut().zip(chunk.chunks_exact(channels * 2)) {
            let sum: f32 = group
                .chunks_exact(2)
                .map(|b| to_f32(i16::from_le_bytes([b[0], b[1]])))
                .sum();
            *out = sum / channels as f32;
            count += 1;
        }
        stored += ring.push(&mono[..count], now_ms);
    }
    stored
}
