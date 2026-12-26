use std::vec::Vec;

use crate::isp::{develop, Cfa, IspError, Raw, BLACK};
use crate::mem::stride;
use crate::queue::{Queue, DEPTH};

const CFAS: [Cfa; 4] = [Cfa::Rggb, Cfa::Grbg, Cfa::Gbrg, Cfa::Bggr];

/// The colour of each place in a cell, as letters.
fn letters(cfa: Cfa) -> [usize; 4] {
    match cfa {
        Cfa::Rggb => [0, 1, 1, 2],
        Cfa::Grbg => [1, 0, 2, 1],
        Cfa::Gbrg => [1, 2, 0, 1],
        Cfa::Bggr => [2, 1, 1, 0],
    }
}

/// A RAW10 picture of `scene(cell x, cell y)` in linear RGB above black.
pub fn mosaic(
    width: usize,
    height: usize,
    cfa: Cfa,
    scene: impl Fn(usize, usize) -> [u16; 3],
) -> Vec<u8> {
    let line = stride(width as u32) as usize;
    let mut out = std::vec![0; line * height];
    let places = letters(cfa);
    for y in 0..height {
        for x in 0..width {
            let v = scene(x / 2, y / 2)[places[(y % 2) * 2 + x % 2]] + BLACK;
            let group = &mut out[y * line + x / 4 * 5..][..5];
            group[x % 4] = (v >> 2) as u8;
            group[4] |= ((v & 3) as u8) << (2 * (x % 4));
        }
    }
    out
}

fn raw(data: &[u8], width: usize, height: usize, cfa: Cfa) -> Raw<'_> {
    Raw {
        data,
        width,
        height,
        stride: stride(width as u32) as usize,
        cfa,
    }
}

fn pixel(rgb: &image_prep::Rgb, x: usize, y: usize) -> [u8; 3] {
    let at = (y * rgb.width + x) * 3;
    [rgb.data[at], rgb.data[at + 1], rgb.data[at + 2]]
}

/// Patches of red, green, blue and grey, two by two. Their sum is grey, so
/// the white balance leaves them alone.
fn patches(x: usize, y: usize) -> [u16; 3] {
    let colour = [[600, 40, 40], [40, 600, 40], [40, 40, 600], [300, 300, 300]];
    colour[usize::from(y >= 8) * 2 + usize::from(x >= 8)]
}

#[test]
fn colours_keep_their_order_in_every_pattern() {
    for cfa in CFAS {
        let data = mosaic(32, 32, cfa, patches);
        let rgb = develop(&raw(&data, 32, 32, cfa), 0, 1 << 20).expect("developed");
        assert_eq!((rgb.width, rgb.height), (16, 16));
        for (x, y, strongest) in [(2, 2, 0), (12, 2, 1), (2, 12, 2)] {
            let p = pixel(&rgb, x, y);
            for c in 0..3 {
                if c != strongest {
                    assert!(p[strongest] > p[c] + 100, "{cfa:?} {x},{y}: {p:?}");
                }
            }
        }
        let grey = pixel(&rgb, 12, 12);
        assert!(
            grey[0].abs_diff(grey[1]) <= 2 && grey[2].abs_diff(grey[1]) <= 2,
            "{grey:?}"
        );
    }
}

#[test]
fn reading_with_the_wrong_pattern_swaps_red_and_blue() {
    let data = mosaic(32, 32, Cfa::Rggb, patches);
    let rgb = develop(&raw(&data, 32, 32, Cfa::Bggr), 0, 1 << 20).expect("developed");
    let p = pixel(&rgb, 2, 2);
    assert!(p[2] > p[0], "{p:?}");
}

#[test]
fn grey_world_takes_a_cast_off() {
    for cfa in CFAS {
        let data = mosaic(32, 32, cfa, |_, _| [200, 400, 300]);
        let rgb = develop(&raw(&data, 32, 32, cfa), 0, 1 << 20).expect("developed");
        let p = pixel(&rgb, 5, 5);
        assert!(
            p[0].abs_diff(p[1]) <= 2 && p[2].abs_diff(p[1]) <= 2,
            "{p:?}"
        );
    }
}

#[test]
fn black_is_black_white_is_white_and_gamma_lifts_the_middle() {
    for (value, want) in [(0, 0), (959, 255), (240, 136)] {
        let data = mosaic(8, 4, Cfa::Rggb, |_, _| [value; 3]);
        let rgb = develop(&raw(&data, 8, 4, Cfa::Rggb), 0, 100).expect("developed");
        assert!(rgb.data[0].abs_diff(want) <= 1, "{value}: {}", rgb.data[0]);
    }
}

#[test]
fn the_picture_is_turned_upright_and_made_to_fit() {
    // Red left, blue right: turned clockwise by 90 the red is on top.
    let scene = |x, _| {
        if x < 8 {
            [600, 100, 100]
        } else {
            [100, 100, 600]
        }
    };
    let data = mosaic(32, 16, Cfa::Rggb, scene);
    let r = raw(&data, 32, 16, Cfa::Rggb);
    for (roll, red_at) in [(0, (0, 0)), (90, (0, 0)), (270, (0, 15)), (180, (15, 0))] {
        let rgb = develop(&r, roll, 1 << 20).expect("developed");
        let turned = roll % 180 != 0;
        assert_eq!(
            (rgb.width, rgb.height),
            if turned { (8, 16) } else { (16, 8) }
        );
        let p = pixel(&rgb, red_at.0, red_at.1);
        assert!(p[0] > p[2], "{roll}: {p:?}");
    }
    let small = develop(&r, 0, 32).expect("developed");
    assert!(small.width * small.height <= 32);
}

#[test]
fn shapes_that_do_not_fit_are_refused() {
    let data = [0u8; 100];
    for (width, height, stride, len) in [
        (0, 4, 16, 100),
        (6, 4, 16, 100),
        (8, 3, 16, 100),
        (8, 4, 8, 100),
        (8, 4, 16, 57),
    ] {
        let r = Raw {
            data: &data[..len],
            width,
            height,
            stride,
            cfa: Cfa::Rggb,
        };
        assert_eq!(develop(&r, 0, 100).err(), Some(IspError::Shape));
    }
}

#[test]
fn the_queue_drops_the_oldest() {
    let mut q = Queue::default();
    for i in 0..5u8 {
        let mut b = q.spare();
        b.clear();
        b.push(i);
        q.push(b);
        assert!(q.len() <= DEPTH);
    }
    assert_eq!(q.dropped(), 3);
    assert_eq!(q.latest(), Some(std::vec![4]));
    assert_eq!((q.dropped(), q.latest()), (4, None));
}

/// Host cost: `cargo test -p camera --release -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement"]
fn cost() {
    let (w, h) = (1920, 1080);
    let data = mosaic(w, h, Cfa::Rggb, |x, y| {
        [(x % 900) as u16, (y % 900) as u16, 300]
    });
    let best = (0..30)
        .map(|_| {
            let t = std::time::Instant::now();
            let rgb = develop(&raw(&data, w, h, Cfa::Rggb), 90, 2 << 20).expect("developed");
            std::hint::black_box(rgb);
            t.elapsed()
        })
        .min()
        .expect("runs");
    std::println!("1920x1080 RAW10 to 540x960 RGB: {best:?}");
}
