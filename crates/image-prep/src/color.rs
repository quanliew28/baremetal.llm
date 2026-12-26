//! YUV to RGB in 16-bit fixed point.

/// The weights of luma and colour differences.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Matrix {
    /// What a USB camera without a colour descriptor is taken to use.
    #[default]
    Bt601,
    Bt709,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Range {
    /// Luma 16 to 235, colour 16 to 240.
    #[default]
    Limited,
    /// 0 to 255, as in JPEG.
    Full,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Yuv {
    pub matrix: Matrix,
    pub range: Range,
}

/// Luma's offset and scale, then `v` to red, `u` to green, `v` to green and `u`
/// to blue.
#[derive(Clone, Copy)]
pub(crate) struct Factors([i32; 6]);

const fn q16(x: f64) -> i32 {
    (x * 65536.0 + 0.5) as i32
}

impl Yuv {
    pub(crate) fn factors(self) -> Factors {
        let [rv, gu, gv, bu]: [f64; 4] = match self.matrix {
            Matrix::Bt601 => [1.402, 0.344_136, 0.714_136, 1.772],
            Matrix::Bt709 => [1.5748, 0.187_324, 0.468_124, 1.8556],
        };
        let (offset, luma, chroma) = match self.range {
            Range::Limited => (16, 255.0 / 219.0, 255.0 / 224.0),
            Range::Full => (0, 1.0, 1.0),
        };
        Factors([
            offset,
            q16(luma),
            q16(rv * chroma),
            q16(gu * chroma),
            q16(gv * chroma),
            q16(bu * chroma),
        ])
    }
}

impl Factors {
    pub fn rgb(self, y: u8, u: u8, v: u8) -> [u8; 3] {
        let [offset, luma, rv, gu, gv, bu] = self.0;
        let y = (i32::from(y) - offset) * luma + (1 << 15);
        let (u, v) = (i32::from(u) - 128, i32::from(v) - 128);
        let byte = |x: i32| (x >> 16).clamp(0, 255) as u8;
        [
            byte(y + rv * v),
            byte(y - gu * u - gv * v),
            byte(y + bu * u),
        ]
    }
}
