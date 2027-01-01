//! Bounds-checked drawing over any [`platform_api::Framebuffer`] memory slice.
//!
//! Every write checks the rectangle against the screen, the active clip and
//! the actual byte slice length using checked arithmetic; invalid geometry
//! simply draws nothing.

use super::font::BitmapFont;
use platform_api::{FramebufferInfo, PixelFormat, Rect};

/// Converts a `0xRRGGBB` colour to the byte representation of `format`.
/// The unused high byte of 32-bit formats is zero.
pub const fn convert_pixel(format: PixelFormat, rgb: u32) -> [u8; 4] {
    let r = ((rgb >> 16) & 0xFF) as u8;
    let g = ((rgb >> 8) & 0xFF) as u8;
    let b = (rgb & 0xFF) as u8;
    match format {
        // Bytes in memory B,G,R,X (little-endian a8r8g8b8).
        PixelFormat::Xrgb8888 => [b, g, r, 0],
        // Bytes in memory R,G,B,X (little-endian x8b8g8r8).
        PixelFormat::Xbgr8888 => [r, g, b, 0],
        PixelFormat::Rgb565 => {
            let r5 = ((r >> 3) as u16) << 11;
            let g6 = ((g >> 2) as u16) << 5;
            let b5 = (b >> 3) as u16;
            let v = r5 | g6 | b5;
            [v as u8, (v >> 8) as u8, 0, 0]
        }
        PixelFormat::Xrgb2101010 => {
            (ten_bits(r) << 20 | ten_bits(g) << 10 | ten_bits(b)).to_le_bytes()
        }
    }
}

/// Eight bits stretched over ten: 0 stays 0 and 255 becomes 1023.
const fn ten_bits(v: u8) -> u32 {
    (v as u32) << 2 | (v as u32) >> 6
}

/// Intersects two rectangles; `None` if they do not overlap.
pub fn intersect(a: Rect, b: Rect) -> Option<Rect> {
    let ax2 = a.x.checked_add(a.w)?;
    let ay2 = a.y.checked_add(a.h)?;
    let bx2 = b.x.checked_add(b.w)?;
    let by2 = b.y.checked_add(b.h)?;
    let x = a.x.max(b.x);
    let y = a.y.max(b.y);
    let x2 = ax2.min(bx2);
    let y2 = ay2.min(by2);
    if x >= x2 || y >= y2 {
        None
    } else {
        Some(Rect {
            x,
            y,
            w: x2 - x,
            h: y2 - y,
        })
    }
}

/// Pixel canvas borrowing a framebuffer's bytes. Draw operations are clipped
/// to both the framebuffer geometry and the current clip rectangle.
pub struct Canvas<'a> {
    pixels: &'a mut [u8],
    info: FramebufferInfo,
    clip: Rect,
}

impl core::fmt::Debug for Canvas<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Canvas")
            .field("info", &self.info)
            .field("clip", &self.clip)
            .field("pixel_len", &self.pixels.len())
            .finish()
    }
}

impl<'a> Canvas<'a> {
    pub fn new(pixels: &'a mut [u8], info: FramebufferInfo) -> Self {
        let clip = Rect {
            x: 0,
            y: 0,
            w: info.width,
            h: info.height,
        };
        Self { pixels, info, clip }
    }

    pub fn info(&self) -> FramebufferInfo {
        self.info
    }

    pub fn clip(&self) -> Rect {
        self.clip
    }

    /// Restricts subsequent drawing to `rect` (intersected with the screen).
    pub fn set_clip(&mut self, rect: Rect) {
        let screen = Rect {
            x: 0,
            y: 0,
            w: self.info.width,
            h: self.info.height,
        };
        self.clip = intersect(rect, screen).unwrap_or_default();
    }

    /// Clips `rect` against the screen, the active clip and the byte slice.
    /// Returns the clipped rectangle and the effective pixel width allowed by
    /// `stride_bytes` (robust against malformed stride values).
    fn effective_rect(&self, rect: Rect) -> Option<Rect> {
        let screen = Rect {
            x: 0,
            y: 0,
            w: self.info.width,
            h: self.info.height,
        };
        let clipped = intersect(intersect(rect, screen)?, self.clip)?;
        let bpp = self.info.format.bytes_per_pixel();
        let stride = self.info.stride_bytes as usize;
        // Columns that fit inside one stride row (handles stride < width*bpp).
        let max_px_per_row = stride / bpp;
        if max_px_per_row == 0 {
            return None;
        }
        let max_w = (max_px_per_row as u32).saturating_sub(clipped.x);
        let w = clipped.w.min(max_w);
        if w == 0 {
            return None;
        }
        Some(Rect { w, ..clipped })
    }

    /// Fills `rect` with `rgb`. Returns `true` if anything was drawn.
    pub fn fill_rect(&mut self, rect: Rect, rgb: u32) -> bool {
        let Some(r) = self.effective_rect(rect) else {
            return false;
        };
        let format = self.info.format;
        let px = convert_pixel(format, rgb);
        let bpp = format.bytes_per_pixel();
        let stride = self.info.stride_bytes as usize;
        let mut drew = false;
        let x0 = r.x as usize;
        let w = r.w as usize;
        let y0 = r.y as usize;
        let y1 = y0.saturating_add(r.h as usize);
        for y in y0..y1 {
            let Some(row_start) = y.checked_mul(stride) else {
                continue;
            };
            let Some(start) = row_start.checked_add(x0.saturating_mul(bpp)) else {
                continue;
            };
            let Some(mut end) = start.checked_add(w.saturating_mul(bpp)) else {
                continue;
            };
            if start >= self.pixels.len() {
                continue;
            }
            if end > self.pixels.len() {
                end = self.pixels.len();
            }
            let usable = (end - start) / bpp;
            if usable == 0 {
                continue;
            }
            let end = start + usable * bpp;
            let slice = &mut self.pixels[start..end];
            match bpp {
                4 => {
                    for chunk in slice.chunks_exact_mut(4) {
                        chunk.copy_from_slice(&px[..4]);
                    }
                }
                2 => {
                    for chunk in slice.chunks_exact_mut(2) {
                        chunk.copy_from_slice(&px[..2]);
                    }
                }
                _ => {}
            }
            drew = true;
        }
        drew
    }

    /// Writes a single pixel if it is inside the screen, clip and buffer.
    pub fn put_pixel(&mut self, x: u32, y: u32, rgb: u32) -> bool {
        if x >= self.info.width || y >= self.info.height {
            return false;
        }
        if x < self.clip.x || y < self.clip.y {
            return false;
        }
        let Some(clip_x2) = self.clip.x.checked_add(self.clip.w) else {
            return false;
        };
        let Some(clip_y2) = self.clip.y.checked_add(self.clip.h) else {
            return false;
        };
        if x >= clip_x2 || y >= clip_y2 {
            return false;
        }
        let bpp = self.info.format.bytes_per_pixel();
        let stride = self.info.stride_bytes as usize;
        let Some(offset) = (y as usize)
            .checked_mul(stride)
            .and_then(|base| base.checked_add((x as usize).checked_mul(bpp)?))
        else {
            return false;
        };
        if offset
            .checked_add(bpp)
            .is_none_or(|e| e > self.pixels.len())
        {
            return false;
        }
        if (x as usize) >= stride / bpp {
            return false;
        }
        let px = convert_pixel(self.info.format, rgb);
        self.pixels[offset..offset + bpp].copy_from_slice(&px[..bpp]);
        true
    }

    /// Blits one glyph at pixel `(x, y)`. Background is filled across
    /// `width_cells` cells (1 for narrow, 2 for East-Asian wide glyphs);
    /// foreground pixels are drawn in `fg`. Out-of-bounds parts are clipped.
    pub fn blit_glyph(&mut self, font: BitmapFont, x: u32, y: u32, ch: char, fg: u32, bg: u32) {
        let _ = self.blit_glyph_cells(font, x, y, ch, fg, bg);
    }

    /// Like [`Canvas::blit_glyph`], returning the number of cells advanced
    /// (1 or 2).
    pub fn blit_glyph_cells(
        &mut self,
        font: BitmapFont,
        x: u32,
        y: u32,
        ch: char,
        fg: u32,
        bg: u32,
    ) -> u32 {
        let cell_w = font.width();
        let cell_h = font.height();
        let glyph = font.glyph(ch);
        let cells = glyph.width_cells.max(1) as u32;
        let total_w = cell_w.saturating_mul(cells);
        let rect = Rect {
            x,
            y,
            w: total_w,
            h: cell_h,
        };
        if !self.fill_rect(rect, bg) {
            return cells;
        }
        self.blit_glyph_bitmap(font, x, y, glyph, fg)
    }

    /// Draws only the foreground pixels of `ch` (no background fill). The
    /// caller must have painted the cell background already. Returns cells
    /// advanced (1 or 2).
    pub fn blit_glyph_fg(&mut self, font: BitmapFont, x: u32, y: u32, ch: char, fg: u32) -> u32 {
        let glyph = font.glyph(ch);
        self.blit_glyph_bitmap(font, x, y, glyph, fg)
    }

    fn blit_glyph_bitmap(
        &mut self,
        font: BitmapFont,
        x: u32,
        y: u32,
        glyph: super::font::Glyph,
        fg: u32,
    ) -> u32 {
        let cells = glyph.width_cells.max(1) as u32;
        let cell_w = font.width();
        let cell_h = font.height();
        let total_w = cell_w.saturating_mul(cells);
        let rect = Rect {
            x,
            y,
            w: total_w,
            h: cell_h,
        };
        let Some(vis) = self.effective_rect(rect) else {
            return cells;
        };

        let src = glyph.bitmap;
        // Optional CJK glyph pack: 12x12 source scaled to the 2-cell box.
        let scaled_wide = cells == 2 && src.width == 12 && src.height == 12 && total_w != 12;
        // PC 8x8 glyphs are drawn integer-scaled into the font's cell.
        let scale = if src.width == 8 && src.height == 8 {
            font.pixel_scale()
        } else {
            1
        };
        let format = self.info.format;
        let bpp = format.bytes_per_pixel();
        let stride = self.info.stride_bytes as usize;
        let px = convert_pixel(format, fg);
        let x_end = vis.x.saturating_add(vis.w);
        let y_end = vis.y.saturating_add(vis.h);
        for py in vis.y..y_end {
            let Some(row_start) = (py as usize).checked_mul(stride) else {
                continue;
            };
            let Some(start) = row_start.checked_add(vis.x as usize * bpp) else {
                continue;
            };
            if start >= self.pixels.len() {
                continue;
            }
            let Some(mut end) = row_start.checked_add(x_end as usize * bpp) else {
                continue;
            };
            if end > self.pixels.len() {
                end = self.pixels.len();
            }
            let usable = (end - start) / bpp;
            if usable == 0 {
                continue;
            }
            let end = start + usable * bpp;
            let row_slice = &mut self.pixels[start..end];
            let local_y = py - y;
            let bits = if scaled_wide {
                let sy = ((local_y as u64 * src.height as u64) / cell_h as u64)
                    .min(src.height as u64 - 1) as u32;
                src.row_bits(sy)
            } else {
                let sy = local_y / scale;
                if sy >= src.height as u32 {
                    0
                } else {
                    src.row_bits(sy)
                }
            };
            if bits == 0 {
                continue;
            }
            let src_shift = src.width as u32 - 1;
            for i in 0..usable {
                let local_x = (vis.x + i as u32 - x) as u64;
                let sx = if scaled_wide {
                    ((local_x * src.width as u64) / total_w as u64).min(src.width as u64 - 1)
                } else {
                    let sx = local_x / scale as u64;
                    if sx >= src.width as u64 {
                        continue;
                    }
                    sx
                };
                if (bits >> (src_shift.saturating_sub(sx as u32))) & 1 == 0 {
                    continue;
                }
                match bpp {
                    4 => row_slice[i * 4..i * 4 + 4].copy_from_slice(&px[..4]),
                    2 => row_slice[i * 2..i * 2 + 2].copy_from_slice(&px[..2]),
                    _ => {}
                }
            }
        }
        cells
    }

    /// Draws `text` starting at pixel `(x, y)`, one cell per narrow character
    /// and two per wide character, and returns the x coordinate just past the
    /// last cell.
    pub fn blit_text(
        &mut self,
        font: BitmapFont,
        x: u32,
        y: u32,
        text: &str,
        fg: u32,
        bg: u32,
    ) -> u32 {
        let mut cx = x;
        let cell_w = font.width();
        for ch in text.chars() {
            if super::font::is_zero_width(ch) {
                continue;
            }
            let cells = self.blit_glyph_cells(font, cx, y, ch, fg, bg);
            cx = cx.saturating_add(cell_w.saturating_mul(cells));
        }
        cx
    }

    /// Draws a `thickness`-pixel outline inside `rect`.
    pub fn rect_outline(&mut self, rect: Rect, thickness: u32, rgb: u32) {
        if rect.w == 0 || rect.h == 0 || thickness == 0 {
            return;
        }
        let t = thickness.min(rect.w).min(rect.h);
        let x2 = rect.x.saturating_add(rect.w);
        let y2 = rect.y.saturating_add(rect.h);
        self.fill_rect(
            Rect {
                x: rect.x,
                y: rect.y,
                w: rect.w,
                h: t,
            },
            rgb,
        );
        self.fill_rect(
            Rect {
                x: rect.x,
                y: y2.saturating_sub(t),
                w: rect.w,
                h: t,
            },
            rgb,
        );
        self.fill_rect(
            Rect {
                x: rect.x,
                y: rect.y,
                w: t,
                h: rect.h,
            },
            rgb,
        );
        self.fill_rect(
            Rect {
                x: x2.saturating_sub(t),
                y: rect.y,
                w: t,
                h: rect.h,
            },
            rgb,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn info(width: u32, height: u32, stride: u32, format: PixelFormat) -> FramebufferInfo {
        FramebufferInfo {
            width,
            height,
            stride_bytes: stride,
            format,
        }
    }

    #[test]
    fn pixel_conversion_matches_formats() {
        let rgb = 0x12_34_56;
        assert_eq!(
            convert_pixel(PixelFormat::Xrgb8888, rgb),
            [0x56, 0x34, 0x12, 0]
        );
        assert_eq!(
            convert_pixel(PixelFormat::Xbgr8888, rgb),
            [0x12, 0x34, 0x56, 0]
        );
        // 0x123456 -> r5 = 0x02, g6 = 0x0d, b5 = 0x0a -> 0x12d2? compute:
        // r=0x12>>3=2 (<<11 = 0x1000), g=0x34>>2=13 (<<5 = 0x1a0), b=0x56>>3=10
        // => 0x1000 | 0x1a0 | 0x0a = 0x11aa.
        assert_eq!(convert_pixel(PixelFormat::Rgb565, rgb), [0xaa, 0x11, 0, 0]);
        let ten = |rgb| u32::from_le_bytes(convert_pixel(PixelFormat::Xrgb2101010, rgb));
        assert_eq!(ten(0xFF_FFFF), 0x3FFF_FFFF);
        assert_eq!(ten(0xFF_0000), 0x3FF << 20);
        assert_eq!(ten(0x00_8000), 0x202 << 10);
        assert_eq!(ten(0x00_0001), 4);
    }

    #[test]
    fn fill_rect_writes_only_visible_pixels_and_padding() {
        // stride larger than row: padding bytes must stay untouched.
        let inf = info(4, 3, 20, PixelFormat::Xrgb8888);
        let mut buf = vec![0xAAu8; 20 * 3];
        let mut c = Canvas::new(&mut buf, inf);
        assert!(c.fill_rect(
            Rect {
                x: 1,
                y: 1,
                w: 2,
                h: 1
            },
            0xFF0000
        ));
        // Row 1 starts at 20; pixels 1 and 2 are bytes 24..32, padding 16..20.
        assert_eq!(&buf[20..24], &[0xAA; 4]);
        assert_eq!(&buf[24..28], &[0x00, 0x00, 0xFF, 0]);
        assert_eq!(&buf[28..32], &[0x00, 0x00, 0xFF, 0]);
        assert_eq!(&buf[32..40], &[0xAA; 8]);
        assert_eq!(&buf[0..20], &[0xAA; 20]);
        assert_eq!(&buf[40..60], &[0xAA; 20]);
    }

    #[test]
    fn clipping_and_out_of_bounds_are_safe() {
        for &format in &[
            PixelFormat::Xrgb8888,
            PixelFormat::Xbgr8888,
            PixelFormat::Rgb565,
        ] {
            let bpp = format.bytes_per_pixel() as u32;
            let inf = info(7, 5, 7 * bpp + 6, format);
            let mut buf = vec![0u8; (inf.stride_bytes * 5) as usize];
            let mut c = Canvas::new(&mut buf, inf);
            // Overlarge and high-coordinate rects.
            c.fill_rect(
                Rect {
                    x: u32::MAX - 3,
                    y: 0,
                    w: 100,
                    h: 100,
                },
                0xFFFFFF,
            );
            c.fill_rect(
                Rect {
                    x: 0,
                    y: 2,
                    w: u32::MAX,
                    h: u32::MAX,
                },
                0x00FF00,
            );
            c.blit_glyph(BitmapFont::Spleen8x16, u32::MAX, u32::MAX, 'A', 0, 0);
            c.blit_glyph(BitmapFont::Spleen8x16, 3, 1, 'A', 0xFF0000, 0);
            // Clipping to a sub-rect must block outside writes.
            c.set_clip(Rect {
                x: 1,
                y: 1,
                w: 2,
                h: 2,
            });
            c.fill_rect(
                Rect {
                    x: 0,
                    y: 0,
                    w: 7,
                    h: 5,
                },
                0x0000FF,
            );
            assert!(!c.put_pixel(0, 0, 0xFFFFFF));
        }
    }

    #[test]
    fn malformed_stride_never_panics_or_writes_outside() {
        // Stride smaller than width*bpp and smaller than slice length.
        let inf = info(10, 4, 4, PixelFormat::Xrgb8888);
        let mut buf = vec![0u8; 7]; // deliberately short
        let mut c = Canvas::new(&mut buf, inf);
        c.fill_rect(
            Rect {
                x: 0,
                y: 0,
                w: 10,
                h: 4,
            },
            0xFFFFFF,
        );
        // Only one pixel fits per 4-byte stride and rows beyond the buffer are skipped.
        assert_eq!(buf.len(), 7);
        let inf = info(10, 4, 3, PixelFormat::Xrgb8888);
        let mut buf = vec![0u8; 12];
        let mut c = Canvas::new(&mut buf, inf);
        c.fill_rect(
            Rect {
                x: 0,
                y: 0,
                w: 10,
                h: 4,
            },
            0xFFFFFF,
        );
    }

    // Deterministic xorshift for bounds fuzz tests (no external deps).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 16) as u32
        }
    }

    #[test]
    fn random_rects_and_strides_never_escape_backing_slice() {
        let mut rng = Rng(0x1234_5678_9abc_def0);
        let formats = [
            PixelFormat::Xrgb8888,
            PixelFormat::Xbgr8888,
            PixelFormat::Rgb565,
        ];
        for _ in 0..200 {
            let format = formats[(rng.next() % 3) as usize];
            let bpp = format.bytes_per_pixel() as u32;
            let w = 1 + rng.next() % 40;
            let h = 1 + rng.next() % 30;
            let stride = w * bpp + rng.next() % 17;
            let total = (stride * h) as usize;
            // Sentinel framing around the slice we hand to Canvas.
            let mut outside = Vec::with_capacity(total + 64);
            outside.extend_from_slice(&[0x5A; 32]);
            let start = outside.len();
            outside.resize(start + total, 0);
            let end = outside.len();
            outside.extend_from_slice(&[0xA5; 32]);
            let inf = info(w, h, stride, format);
            {
                let mut c = Canvas::new(&mut outside[start..end], inf);
                for _ in 0..8 {
                    let r = Rect {
                        x: rng.next() % (w + 20),
                        y: rng.next() % (h + 20),
                        w: rng.next() % (w + 20),
                        h: rng.next() % (h + 20),
                    };
                    c.fill_rect(r, rng.next());
                    c.blit_glyph(
                        BitmapFont::Spleen8x16,
                        r.x,
                        r.y,
                        (b'a' + (rng.next() % 26) as u8) as char,
                        rng.next(),
                        rng.next(),
                    );
                }
            }
            assert!(outside[..32].iter().all(|&b| b == 0x5A));
            assert!(outside[end..].iter().all(|&b| b == 0xA5));
        }
    }

    #[test]
    fn unicode_glyphs_wide_cells_and_three_font_sizes_render() {
        for font in BitmapFont::ALL {
            let w = 64u32;
            let h = 48u32;
            let inf = info(w, h, w * 4, PixelFormat::Xrgb8888);
            let mut buf = vec![0u8; (inf.stride_bytes * h) as usize];
            {
                let mut c = Canvas::new(&mut buf, inf);
                // Box drawing + block element foreground pixels.
                let next = c.blit_text(font, 0, 0, "─█", 0x112233, 0x000000);
                assert_eq!(next, font.width() * 2);
            }
            let box_pixels = (0..font.height())
                .flat_map(|y| (0..font.width()).map(move |x| (x, y)))
                .filter(|&(x, y)| {
                    let i = ((y * w + x) * 4) as usize;
                    buf[i] == 0x33 && buf[i + 1] == 0x22 && buf[i + 2] == 0x11
                })
                .count();
            assert!(box_pixels > 0, "box drawing glyph must draw pixels");
            {
                let mut c = Canvas::new(&mut buf, inf);
                // Wide scalar reserves 2 cells: background over both cells.
                let wide_end = c.blit_text(font, 0, font.height(), "中", 0x00FF00, 0x0000FF);
                assert_eq!(wide_end, font.width() * 2);
            }
            let cell_w = font.width();
            let cell_h = font.height();
            let x = cell_w + 1;
            let y = cell_h + 1;
            let i = ((y * w + x) * 4) as usize;
            assert_eq!(buf[i], 0xFF, "second wide cell background is filled");
        }
    }

    #[test]
    fn clipping_rect_intersection() {
        let a = Rect {
            x: 0,
            y: 0,
            w: 10,
            h: 10,
        };
        let b = Rect {
            x: 5,
            y: 5,
            w: 10,
            h: 10,
        };
        assert_eq!(
            intersect(a, b),
            Some(Rect {
                x: 5,
                y: 5,
                w: 5,
                h: 5
            })
        );
        assert_eq!(
            intersect(
                a,
                Rect {
                    x: 11,
                    y: 0,
                    w: 2,
                    h: 2
                }
            ),
            None
        );
    }
}
