//! Sends what the screen shows to the host, as text: runs of one colour, and
//! `=` for a row like the one above.

use crate::usb;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use platform_api::PixelFormat;
use platform_qemu_virt::fdt::FramebufferRegion;

static BASE: AtomicUsize = AtomicUsize::new(0);
static STRIDE: AtomicUsize = AtomicUsize::new(0);
static WIDTH: AtomicU32 = AtomicU32::new(0);
static HEIGHT: AtomicU32 = AtomicU32::new(0);
/// Ten bits a colour, not eight.
static TEN: AtomicBool = AtomicBool::new(false);

/// # Safety
/// The framebuffer must be mapped from now on.
pub unsafe fn init(fb: &FramebufferRegion) {
    let info = &fb.info;
    let bytes = u64::from(info.stride_bytes) * u64::from(info.height);
    if !matches!(
        info.format,
        PixelFormat::Xrgb8888 | PixelFormat::Xrgb2101010
    ) || bytes > fb.size
        || info.stride_bytes / 4 < info.width
    {
        return;
    }
    STRIDE.store(info.stride_bytes as usize, Ordering::Relaxed);
    WIDTH.store(info.width, Ordering::Relaxed);
    HEIGHT.store(info.height, Ordering::Relaxed);
    TEN.store(info.format == PixelFormat::Xrgb2101010, Ordering::Relaxed);
    BASE.store(fb.base as usize, Ordering::Release);
}

struct Host;
impl Write for Host {
    fn write_str(&mut self, text: &str) -> core::fmt::Result {
        usb::write_str(text);
        Ok(())
    }
}

/// Writes one row as runs; nothing if it is the same as `above`.
fn row(
    out: &mut dyn Write,
    width: usize,
    above: Option<&dyn Fn(usize) -> u32>,
    pixel: &dyn Fn(usize) -> u32,
) -> core::fmt::Result {
    if above.is_some_and(|above| (0..width).all(|x| above(x) == pixel(x))) {
        return out.write_str("=\n");
    }
    let mut x = 0;
    while x < width {
        let color = pixel(x);
        let end = (x + 1..width).find(|x| pixel(*x) != color).unwrap_or(width);
        write!(out, "{:x}:{color:x} ", end - x)?;
        x = end;
    }
    out.write_str("\n")
}

pub fn send() {
    let base = BASE.load(Ordering::Acquire);
    let (width, height) = (
        WIDTH.load(Ordering::Relaxed),
        HEIGHT.load(Ordering::Relaxed),
    );
    let stride = STRIDE.load(Ordering::Relaxed);
    let bits = if TEN.load(Ordering::Relaxed) { 10 } else { 8 };
    // SAFETY: `init` was promised a mapped framebuffer and checked that these
    // rows are inside it; `x` stays below the width.
    let pixel = |x: usize, y: usize| unsafe {
        ((base + y * stride + x * 4) as *const u32).read_volatile() & ((1 << (3 * bits)) - 1)
    };
    let height = if base == 0 { 0 } else { height };
    let _ = writeln!(Host, "PICTURE {width} {height} {bits}");
    for y in 0..height as usize {
        let above = move |x| pixel(x, y - 1);
        let above: Option<&dyn Fn(usize) -> u32> = if y > 0 { Some(&above) } else { None };
        let _ = row(&mut Host, width as usize, above, &|x| pixel(x, y));
    }
    let _ = writeln!(Host, "PICTURE end");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_become_runs() {
        let mut out = String::new();
        let first = |x: usize| [5, 5, 5, 0x3FF][x];
        row(&mut out, 4, None, &first).unwrap();
        row(&mut out, 4, Some(&first), &first).unwrap();
        row(&mut out, 4, Some(&first), &|_| 0).unwrap();
        assert_eq!(out, "3:5 1:3ff \n=\n4:0 \n");
    }
}
