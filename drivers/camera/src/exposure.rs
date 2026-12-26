//! Simple automatic exposure by the registers every SMIA sensor has: coarse
//! integration `0x0202` in lines, analog gain `0x0204` (Sony's: the code
//! `1024 - 1024/gain`; Samsung's: 32 for 1x) and the group hold `0x0104`.

use crate::{table::Write, Sensor};

const HOLD: u16 = 0x0104;
const INTEGRATION: u16 = 0x0202;
const GAIN: u16 = 0x0204;
/// Lines of a frame that are not exposure.
const MARGIN: u16 = 40;
const MIN_LINES: u32 = 4;
/// Gain in 1/256: 1x to 16x, the code 960.
const UNITY: u32 = 256;
const MAX_GAIN: u32 = 16 * UNITY;
/// The mean wanted above black, of 0..=239 (the frame's upper eight bits).
const TARGET: u32 = 43;
/// Black level in the upper eight bits.
const BLACK: u32 = 16;
/// Nothing is changed for a correction this close to 1, in 1/256.
const STILL: core::ops::RangeInclusive<u32> = 218..=300;

/// How bright a RAW10 frame is: the mean above black of a sample of the upper
/// eight bits, and whether more than one in sixteen is at the top.
pub fn meter(frame: &[u8], stride: usize) -> Option<(u32, bool)> {
    let (mut sum, mut n, mut high) = (0u64, 0u64, 0u64);
    // Two lines of every sixteen, so that all colours are in it.
    for (y, line) in frame.chunks_exact(stride.max(5)).enumerate() {
        if y % 16 > 1 {
            continue;
        }
        for group in line.chunks_exact(5).step_by(8) {
            for &v in &group[..4] {
                sum += u64::from(v);
                high += u64::from(v >= 250);
                n += 1;
            }
        }
    }
    let mean = u32::try_from(sum.checked_div(n)?).ok()?;
    Some((mean.saturating_sub(BLACK), high * 16 > n))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exposure {
    pub lines: u32,
    /// In 1/256.
    pub gain: u32,
    max_lines: u32,
}

impl Exposure {
    /// A quarter of the longest exposure at 1x. `None`: the frame is too short.
    pub fn new(frame_length: u16) -> Option<Exposure> {
        let max_lines = u32::from(frame_length.checked_sub(MARGIN)?);
        (max_lines >= MIN_LINES).then(|| Exposure {
            lines: (max_lines / 4).max(MIN_LINES),
            gain: UNITY,
            max_lines,
        })
    }

    /// Follows a measurement: at most a doubling or a halving, lines before
    /// gain. `true`: write it to the sensor.
    pub fn follow(&mut self, mean: u32, clipped: bool) -> bool {
        let mut ratio = (TARGET * 256 / mean.max(1)).clamp(128, 512);
        if clipped {
            ratio = ratio.min(180);
        }
        if STILL.contains(&ratio) {
            return false;
        }
        let now = u64::from(self.lines) * u64::from(self.gain);
        let most = u64::from(self.max_lines) * u64::from(MAX_GAIN);
        let least = u64::from(MIN_LINES * UNITY);
        let next = (now * u64::from(ratio) / 256).clamp(least, most);
        let lines = u32::try_from(next / u64::from(UNITY))
            .unwrap_or(u32::MAX)
            .clamp(MIN_LINES, self.max_lines);
        let gain = u32::try_from(next / u64::from(lines))
            .unwrap_or(u32::MAX)
            .clamp(UNITY, MAX_GAIN);
        let changed = (lines, gain) != (self.lines, self.gain);
        (self.lines, self.gain) = (lines, gain);
        changed
    }

    /// The writes that set it.
    pub fn writes(&self, sensor: Sensor) -> [Write; 4] {
        let code = match sensor {
            Sensor::Wide | Sensor::Ultra => {
                (1024 - (1024 * UNITY + self.gain / 2) / self.gain).min(960)
            }
            Sensor::Front | Sensor::Macro => self.gain / 8,
        };
        let write = |at, value, two| Write {
            at,
            value,
            two,
            delay_us: 0,
        };
        [
            write(HOLD, 1, false),
            write(INTEGRATION, self.lines as u16, true),
            write(GAIN, code as u16, true),
            write(HOLD, 0, false),
        ]
    }
}
