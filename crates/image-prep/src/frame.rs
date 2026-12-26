//! The pixels as they come, checked before any of them is read.

use crate::color::{Factors, Yuv};
use crate::{check_size, Error, MAX_INPUT_PIXELS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Rgb,
    Rgba,
    Bgr,
    Bgra,
    /// Y0 U Y1 V for two pixels. An odd width has a whole last pair.
    Yuy2,
    /// A plane of Y, then one of U and V in turn, a pair for 2x2 pixels.
    Nv12,
}

/// A checked picture in somebody's memory.
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    format: Format,
    width: usize,
    height: usize,
    data: &'a [u8],
    stride: usize,
    uv: &'a [u8],
    uv_stride: usize,
}

impl core::fmt::Debug for Frame<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Frame({:?} {}x{})", self.format, self.width, self.height)
    }
}

/// That `rows` rows of `row` bytes, `stride` apart, are all in `data`; the
/// last needs no padding.
fn plane(data: &[u8], stride: usize, row: usize, rows: usize) -> Result<(), Error> {
    if stride < row {
        return Err(Error::Stride);
    }
    let need = stride
        .checked_mul(rows - 1)
        .and_then(|n| n.checked_add(row));
    if need.is_none_or(|need| data.len() < need) {
        return Err(Error::Short);
    }
    Ok(())
}

impl<'a> Frame<'a> {
    /// Any format with one plane. For NV12 the second plane follows the first
    /// after `height` rows of the same stride.
    pub fn new(
        format: Format,
        width: usize,
        height: usize,
        stride: usize,
        data: &'a [u8],
    ) -> Result<Self, Error> {
        check_size(width, height, MAX_INPUT_PIXELS)?;
        if format == Format::Nv12 {
            let split = stride.checked_mul(height).ok_or(Error::Short)?;
            let (y, uv) = data.split_at_checked(split).ok_or(Error::Short)?;
            return Self::nv12(width, height, y, stride, uv, stride);
        }
        let row = match format {
            Format::Rgb | Format::Bgr => width * 3,
            Format::Rgba | Format::Bgra => width * 4,
            _ => width.div_ceil(2) * 4,
        };
        plane(data, stride, row, height)?;
        Ok(Self {
            format,
            width,
            height,
            data,
            stride,
            uv: &[],
            uv_stride: 0,
        })
    }

    pub fn nv12(
        width: usize,
        height: usize,
        y: &'a [u8],
        y_stride: usize,
        uv: &'a [u8],
        uv_stride: usize,
    ) -> Result<Self, Error> {
        check_size(width, height, MAX_INPUT_PIXELS)?;
        plane(y, y_stride, width, height)?;
        plane(uv, uv_stride, width.div_ceil(2) * 2, height.div_ceil(2))?;
        Ok(Self {
            format: Format::Nv12,
            width,
            height,
            data: y,
            stride: y_stride,
            uv,
            uv_stride,
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub(crate) fn reader(&self, yuv: Yuv, background: [u8; 3]) -> Reader<'a> {
        Reader {
            frame: *self,
            factors: yuv.factors(),
            background,
        }
    }
}

pub(crate) struct Reader<'a> {
    frame: Frame<'a>,
    factors: Factors,
    background: [u8; 3],
}

impl Reader<'_> {
    fn over(&self, rgb: [u8; 3], alpha: u8) -> [u8; 3] {
        let a = u32::from(alpha);
        core::array::from_fn(|i| {
            let under = u32::from(self.background[i]) * (255 - a);
            ((u32::from(rgb[i]) * a + under + 127) / 255) as u8
        })
    }

    /// The pixel at `x`, `y`, inside the frame. Colour is that of the pair or
    /// square the pixel is in.
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let f = &self.frame;
        let row = y * f.stride;
        let d = f.data;
        match f.format {
            Format::Rgb => {
                let at = row + x * 3;
                [d[at], d[at + 1], d[at + 2]]
            }
            Format::Bgr => {
                let at = row + x * 3;
                [d[at + 2], d[at + 1], d[at]]
            }
            Format::Rgba => {
                let at = row + x * 4;
                self.over([d[at], d[at + 1], d[at + 2]], d[at + 3])
            }
            Format::Bgra => {
                let at = row + x * 4;
                self.over([d[at + 2], d[at + 1], d[at]], d[at + 3])
            }
            Format::Yuy2 => {
                let at = row + x / 2 * 4;
                self.factors.rgb(d[at + x % 2 * 2], d[at + 1], d[at + 3])
            }
            Format::Nv12 => {
                let at = y / 2 * f.uv_stride + x / 2 * 2;
                self.factors.rgb(d[row + x], f.uv[at], f.uv[at + 1])
            }
        }
    }
}
