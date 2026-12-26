//! Pictures on their way to a model: colours, orientation, cropping, sizes.
//!
//! [`prepare`] takes raw pixels as a camera or a browser gives them and returns
//! upright RGB, the input of the image encoder, which resamples to its own
//! patch grid. No file format is decoded here; of EXIF only the orientation is
//! read ([`exif_orientation`]) and nothing else is looked at, kept or logged.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod color;
mod exif;
mod frame;
mod orient;
mod resize;

pub use color::{Matrix, Range, Yuv};
pub use exif::exif_orientation;
pub use frame::{Format, Frame};
pub use orient::Orientation;

use alloc::vec::Vec;

/// The longest side of an input or an output.
pub const MAX_SIDE: usize = 16 * 1024;
/// Pixels of the largest input: what the image encoder takes at most.
pub const MAX_INPUT_PIXELS: usize = 16 * 1024 * 1024;
/// Pixels of the largest output.
pub const MAX_OUTPUT_PIXELS: usize = 16 * 1024 * 1024;
/// What the web page sends at most, and the usual cap here.
pub const DEFAULT_MAX_PIXELS: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A side or the area is zero or beyond the limits.
    Size,
    /// A row is longer than the stride.
    Stride,
    /// The data ends before the last row does.
    Short,
    /// The crop is empty or leaves the picture.
    Crop,
    Memory,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Size => "the picture's size is not taken",
            Self::Stride => "a row is longer than the stride",
            Self::Short => "the picture's data is cut short",
            Self::Crop => "the crop is outside the picture",
            Self::Memory => "out of memory",
        })
    }
}

impl core::error::Error for Error {}

/// Part of the upright picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size {
    /// As cropped.
    Keep,
    Exact(usize, usize),
    /// No more than this many pixels, the shape kept; never enlarged.
    Within(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub orientation: Orientation,
    pub crop: Option<Rect>,
    pub size: Size,
    /// How YUV inputs are read.
    pub yuv: Yuv,
    /// What shows through transparent pixels: white, as on the web page.
    pub background: [u8; 3],
}

impl Default for Options {
    fn default() -> Self {
        Self {
            orientation: Orientation::Normal,
            crop: None,
            size: Size::Within(DEFAULT_MAX_PIXELS),
            yuv: Yuv::default(),
            background: [255; 3],
        }
    }
}

/// Red, green and blue bytes, row by row, without padding. `Debug` shows the
/// size only.
#[derive(Clone, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl core::fmt::Debug for Rgb {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Rgb({}x{})", self.width, self.height)
    }
}

fn check_size(width: usize, height: usize, max: usize) -> Result<usize, Error> {
    let fits = (1..=MAX_SIDE).contains(&width) && (1..=MAX_SIDE).contains(&height);
    width
        .checked_mul(height)
        .filter(|&n| fits && n <= max)
        .ok_or(Error::Size)
}

fn zeroed<T: Clone + Default>(len: usize) -> Result<Vec<T>, Error> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| Error::Memory)?;
    out.resize(len, T::default());
    Ok(out)
}

/// The largest size of the same shape with at most `max` pixels.
fn within(width: usize, height: usize, max: usize) -> (usize, usize) {
    if width * height <= max {
        return (width, height);
    }
    // All below 2^52: the sides and `max` are bounded.
    let w = ((max as u64 * width as u64 / height as u64).isqrt() as usize).clamp(1, width);
    let w = w.min(max);
    let h = ((w as u64 * height as u64 / width as u64) as usize).clamp(1, max / w);
    (w, h)
}

/// Turns, crops and resizes `frame` into RGB. Besides the result it holds only
/// a few rows.
pub fn prepare(frame: &Frame<'_>, options: &Options) -> Result<Rgb, Error> {
    let upright = options.orientation.size(frame.width(), frame.height());
    let crop = options.crop.unwrap_or(Rect {
        x: 0,
        y: 0,
        width: upright.0,
        height: upright.1,
    });
    let inside = |at: usize, len: usize, end: usize| {
        len > 0 && at.checked_add(len).is_some_and(|sum| sum <= end)
    };
    if !inside(crop.x, crop.width, upright.0) || !inside(crop.y, crop.height, upright.1) {
        return Err(Error::Crop);
    }
    let (width, height) = match options.size {
        Size::Keep => (crop.width, crop.height),
        Size::Exact(w, h) => (w, h),
        Size::Within(0) => return Err(Error::Size),
        Size::Within(max) => within(crop.width, crop.height, max.min(MAX_OUTPUT_PIXELS)),
    };
    let pixels = check_size(width, height, MAX_OUTPUT_PIXELS)?;
    let source = frame.reader(options.yuv, options.background);
    let turn = options.orientation;
    let row = |y: usize, out: &mut [u8]| {
        for (x, pixel) in out.chunks_exact_mut(3).enumerate() {
            let (sx, sy) = turn.source(crop.x + x, crop.y + y, frame.width(), frame.height());
            pixel.copy_from_slice(&source.pixel(sx, sy));
        }
    };
    let mut data = zeroed(pixels * 3)?;
    resize::resize((crop.width, crop.height), (width, height), row, &mut data)?;
    Ok(Rgb {
        width,
        height,
        data,
    })
}
