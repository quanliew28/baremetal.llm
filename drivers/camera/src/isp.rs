//! RAW10 to RGB, two lines at a time: black level off, one pixel per 2x2
//! Bayer cell (the two greens averaged), grey-world white balance, gamma; then
//! `image_prep::prepare` turns it upright. Whole numbers only.

use alloc::vec::Vec;

use image_prep::{Format, Frame, Options, Orientation, Rgb, Size};

/// The colour order of a cell, as its first two lines read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cfa {
    Rggb,
    Grbg,
    Gbrg,
    Bggr,
}

impl Cfa {
    pub fn from_code(code: u8) -> Option<Cfa> {
        [Cfa::Rggb, Cfa::Grbg, Cfa::Gbrg, Cfa::Bggr]
            .get(usize::from(code))
            .copied()
    }

    /// Places of red and blue in a cell: 0 1 on the first line, 2 3 below.
    pub fn places(self) -> (usize, usize) {
        match self {
            Cfa::Rggb => (0, 3),
            Cfa::Grbg => (1, 2),
            Cfa::Gbrg => (2, 1),
            Cfa::Bggr => (3, 0),
        }
    }
}

/// The black level of a 10-bit sample.
pub const BLACK: u16 = 64;
const WHITE: u32 = 1023 - BLACK as u32;
/// White-balance gains are kept within this factor of one.
const MAX_GAIN: u64 = 4;

/// Linear (0..=1023 after black) to 8 bits with gamma 2.2: the smallest y with
/// (y/255)^11 >= (v/959)^5.
const GAMMA: [u8; 1024] = gamma();

const fn power(x: f64, n: u32) -> f64 {
    let mut out = 1.0;
    let mut i = 0;
    while i < n {
        out *= x;
        i += 1;
    }
    out
}

const fn gamma() -> [u8; 1024] {
    let mut table = [255u8; 1024];
    let mut y = 0u32;
    let mut v = 0;
    while v <= WHITE as usize {
        let want = power(v as f64 / WHITE as f64, 5);
        while y < 255 && power(y as f64 / 255.0, 11) < want {
            y += 1;
        }
        table[v] = y as u8;
        v += 1;
    }
    table
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IspError {
    /// Sizes or stride do not fit the data.
    Shape,
    Memory,
}

/// A RAW10 picture: four pixels in five bytes, lines `stride` apart.
#[derive(Clone, Copy)]
pub struct Raw<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub cfa: Cfa,
}

impl core::fmt::Debug for Raw<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Raw({}x{}, {:?})", self.width, self.height, self.cfa)
    }
}

/// The values of the cell at column pair `x` of the two lines, black off.
fn cell(top: &[u8], bottom: &[u8], x: usize) -> [u32; 4] {
    let group = x / 2;
    let o = (x % 2) * 2;
    let sample = |line: &[u8], i: usize| {
        let g = &line[group * 5..group * 5 + 5];
        let v = u16::from(g[i]) << 2 | u16::from(g[4] >> (2 * i) & 3);
        u32::from(v.saturating_sub(BLACK))
    };
    [
        sample(top, o),
        sample(top, o + 1),
        sample(bottom, o),
        sample(bottom, o + 1),
    ]
}

fn rows<'a>(raw: &Raw<'a>, y: usize) -> (&'a [u8], &'a [u8]) {
    let line = raw.width / 4 * 5;
    let at = y * 2 * raw.stride;
    (
        &raw.data[at..at + line],
        &raw.data[at + raw.stride..at + raw.stride + line],
    )
}

/// Red, green and blue of the cell.
fn colours(v: [u32; 4], cfa: Cfa) -> [u32; 3] {
    let (r, b) = cfa.places();
    let green = (v[0] + v[1] + v[2] + v[3] - v[r] - v[b]) / 2;
    [v[r], green, v[b]]
}

/// Gains in 256ths that make the average of the cells grey. Cells near white
/// or black are left out.
fn grey_world(raw: &Raw<'_>) -> [u64; 3] {
    let mut sum = [0u64; 3];
    for y in (0..raw.height / 2).step_by(4) {
        let (top, bottom) = rows(raw, y);
        for x in (0..raw.width / 2).step_by(4) {
            let v = cell(top, bottom, x);
            let c = colours(v, raw.cfa);
            if v.iter().any(|&s| s >= WHITE * 9 / 10) || c[1] < 8 {
                continue;
            }
            for (s, c) in sum.iter_mut().zip(c) {
                *s += u64::from(c);
            }
        }
    }
    sum.map(|s| {
        if s == 0 || sum[1] == 0 {
            256
        } else {
            (sum[1] * 256 / s).clamp(256 / MAX_GAIN, 256 * MAX_GAIN)
        }
    })
}

/// Half-size RGB from `raw`, turned clockwise by `roll` degrees and no larger
/// than `max_pixels`.
pub fn develop(raw: &Raw<'_>, roll: u16, max_pixels: usize) -> Result<Rgb, IspError> {
    let (w, h) = (raw.width, raw.height);
    let ok = w >= 4
        && h >= 2
        && w % 4 == 0
        && h % 2 == 0
        && w <= image_prep::MAX_SIDE
        && h <= image_prep::MAX_SIDE
        && raw.stride >= w / 4 * 5
        && raw.data.len() >= (h - 1) * raw.stride + w / 4 * 5;
    if !ok {
        return Err(IspError::Shape);
    }
    let (width, height) = (w / 2, h / 2);
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(width * height * 3)
        .map_err(|_| IspError::Memory)?;
    let gains = grey_world(raw);
    for y in 0..height {
        let (top, bottom) = rows(raw, y);
        for x in 0..width {
            let c = colours(cell(top, bottom, x), raw.cfa);
            for (c, gain) in c.into_iter().zip(gains) {
                let v = (u64::from(c) * gain / 256).min(u64::from(WHITE));
                rgb.push(GAMMA[v as usize]);
            }
        }
    }
    let frame =
        Frame::new(Format::Rgb, width, height, width * 3, &rgb).map_err(|_| IspError::Shape)?;
    let turned = match roll {
        90 => Orientation::from_exif(6),
        180 => Orientation::from_exif(3),
        270 => Orientation::from_exif(8),
        _ => Some(Orientation::Normal),
    };
    let options = Options {
        orientation: turned.unwrap_or(Orientation::Normal),
        size: Size::Within(max_pixels),
        ..Options::default()
    };
    image_prep::prepare(&frame, &options).map_err(|e| match e {
        image_prep::Error::Memory => IspError::Memory,
        _ => IspError::Shape,
    })
}
