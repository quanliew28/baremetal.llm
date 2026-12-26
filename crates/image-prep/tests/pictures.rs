//! Against pictures made here.

use image_prep::*;

fn options() -> Options {
    Options {
        size: Size::Keep,
        ..Options::default()
    }
}

/// Grey values as RGB.
fn grey(width: usize, values: &[u8]) -> Vec<u8> {
    assert_eq!(values.len() % width, 0);
    values.iter().flat_map(|&v| [v; 3]).collect()
}

fn run(format: Format, w: usize, h: usize, stride: usize, data: &[u8], o: &Options) -> Rgb {
    let frame = Frame::new(format, w, h, stride, data).unwrap();
    let out = prepare(&frame, o).unwrap();
    assert_eq!(out.data.len(), out.width * out.height * 3);
    out
}

fn reds(out: &Rgb) -> Vec<u8> {
    out.data.chunks_exact(3).map(|p| p[0]).collect()
}

#[test]
fn packed_orders_and_alpha() {
    let o = options();
    let rgb = [10, 20, 30];
    assert_eq!(run(Format::Rgb, 1, 1, 3, &rgb, &o).data, rgb);
    assert_eq!(run(Format::Bgr, 1, 1, 3, &[30, 20, 10], &o).data, rgb);
    assert_eq!(run(Format::Rgba, 1, 1, 4, &[10, 20, 30, 255], &o).data, rgb);
    assert_eq!(run(Format::Bgra, 1, 1, 4, &[30, 20, 10, 255], &o).data, rgb);
    assert_eq!(
        run(Format::Rgba, 1, 1, 4, &[10, 20, 30, 0], &o).data,
        [255; 3]
    );
    let half = run(Format::Rgba, 1, 1, 4, &[0, 255, 100, 128], &o);
    assert_eq!(half.data, [127, 255, 177]);
    let black = Options {
        background: [0; 3],
        ..o
    };
    assert_eq!(
        run(Format::Rgba, 1, 1, 4, &[10, 20, 30, 0], &black).data,
        [0; 3]
    );
}

/// The colour bars' corners, from the standards' formulas.
#[test]
fn yuv_colours() {
    let convert = |y, u, v, matrix, range| {
        let o = Options {
            yuv: Yuv { matrix, range },
            ..options()
        };
        let yuy2 = run(Format::Yuy2, 2, 1, 4, &[y, u, y, v], &o).data;
        let nv12 = run(Format::Nv12, 2, 1, 2, &[y, y, u, v], &o).data;
        assert_eq!(yuy2, nv12);
        assert_eq!(yuy2[..3], yuy2[3..]);
        [yuy2[0], yuy2[1], yuy2[2]]
    };
    use Matrix::*;
    use Range::*;
    let near = |got: [u8; 3], want: [u8; 3]| {
        for (g, w) in got.iter().zip(want) {
            assert!(g.abs_diff(w) <= 1, "{got:?} {want:?}");
        }
    };
    for matrix in [Bt601, Bt709] {
        assert_eq!(convert(16, 128, 128, matrix, Limited), [0; 3]);
        assert_eq!(convert(235, 128, 128, matrix, Limited), [255; 3]);
        assert_eq!(convert(0, 128, 128, matrix, Full), [0; 3]);
        assert_eq!(convert(255, 128, 128, matrix, Full), [255; 3]);
        assert_eq!(convert(100, 128, 128, matrix, Full), [100; 3]);
        // Below black and above white are clipped.
        assert_eq!(convert(0, 128, 128, matrix, Limited), [0; 3]);
        assert_eq!(convert(255, 128, 128, matrix, Limited), [255; 3]);
    }
    near(convert(81, 90, 240, Bt601, Limited), [255, 0, 0]);
    near(convert(145, 54, 34, Bt601, Limited), [0, 255, 0]);
    near(convert(41, 240, 110, Bt601, Limited), [0, 0, 255]);
    near(convert(63, 102, 240, Bt709, Limited), [255, 0, 0]);
    near(convert(173, 42, 26, Bt709, Limited), [0, 255, 0]);
    near(convert(32, 240, 118, Bt709, Limited), [0, 0, 255]);
    near(convert(76, 85, 255, Bt601, Full), [254, 0, 0]);
    near(convert(54, 99, 255, Bt709, Full), [254, 0, 0]);
    assert_eq!(
        Yuv::default(),
        Yuv {
            matrix: Bt601,
            range: Limited
        }
    );
}

#[test]
fn strides_and_odd_sizes() {
    let o = Options {
        yuv: Yuv {
            range: Range::Full,
            ..Yuv::default()
        },
        ..options()
    };
    // 3x2 with padding that must not show; the last row has none.
    let data = [1, 1, 1, 2, 2, 2, 3, 3, 3, 9, 9, 4, 4, 4, 5, 5, 5, 6, 6, 6];
    assert_eq!(
        reds(&run(Format::Rgb, 3, 2, 11, &data, &o)),
        [1, 2, 3, 4, 5, 6]
    );
    // YUY2, width 3: two whole pairs a row.
    let data = [
        1, 128, 2, 128, 3, 128, 0, 128, 77, 4, 128, 5, 128, 6, 128, 0, 128,
    ];
    assert_eq!(
        reds(&run(Format::Yuy2, 3, 2, 9, &data, &o)),
        [1, 2, 3, 4, 5, 6]
    );
    // NV12 3x3: two rows of two colour pairs, each plane with its stride.
    let y = [10, 11, 12, 0, 13, 14, 15, 0, 16, 17, 18];
    let uv = [128, 128, 128, 128, 9, 128, 128, 128, 128];
    let frame = Frame::nv12(3, 3, &y, 4, &uv, 5).unwrap();
    let out = prepare(&frame, &o).unwrap();
    assert_eq!(reds(&out), [10, 11, 12, 13, 14, 15, 16, 17, 18]);
    // Each square of four takes its own colour.
    let uv = [128, 255, 128, 128, 128, 128, 128, 128];
    let frame = Frame::nv12(3, 3, &[100; 9], 3, &uv, 4).unwrap();
    let out = prepare(&frame, &o).unwrap();
    let red: Vec<bool> = out.data.chunks(3).map(|p| p[0] > 200).collect();
    assert_eq!(
        red,
        [true, true, false, true, true, false, false, false, false]
    );
}

/// A 3x2 picture `1 2 3 / 4 5 6` in all eight positions.
#[test]
fn orientations() {
    let data = grey(3, &[1, 2, 3, 4, 5, 6]);
    let want: [(usize, [u8; 6]); 8] = [
        (3, [1, 2, 3, 4, 5, 6]),
        (3, [3, 2, 1, 6, 5, 4]),
        (3, [6, 5, 4, 3, 2, 1]),
        (3, [4, 5, 6, 1, 2, 3]),
        (2, [1, 4, 2, 5, 3, 6]),
        (2, [4, 1, 5, 2, 6, 3]),
        (2, [6, 3, 5, 2, 4, 1]),
        (2, [3, 6, 2, 5, 1, 4]),
    ];
    let show = |turn| {
        let o = Options {
            orientation: turn,
            ..options()
        };
        run(Format::Rgb, 3, 2, 9, &data, &o)
    };
    for (value, (width, pixels)) in want.into_iter().enumerate() {
        let turn = Orientation::from_exif(value as u16 + 1).unwrap();
        let out = show(turn);
        assert_eq!(
            (out.width, reds(&out)),
            (width, pixels.to_vec()),
            "{turn:?}"
        );
        // The compositions, against doing the step on the shown picture.
        let (w, h) = (out.width, out.height);
        let mirrored: Vec<u8> = reds(&out)
            .chunks(w)
            .flat_map(|r| r.iter().rev().copied().collect::<Vec<_>>())
            .collect();
        assert_eq!(reds(&show(turn.then_mirrored())), mirrored, "{turn:?}");
        let turned: Vec<u8> = (0..w)
            .flat_map(|x| (0..h).rev().map(move |y| y * w + x))
            .map(|i| reds(&out)[i])
            .collect();
        assert_eq!(reds(&show(turn.then_turned())), turned, "{turn:?}");
    }
    assert_eq!(Orientation::from_exif(0), None);
    assert_eq!(Orientation::from_exif(9), None);
}

#[test]
fn crops() {
    let data = grey(4, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let crop = |x, y, width, height, turn| {
        let o = Options {
            crop: Some(Rect {
                x,
                y,
                width,
                height,
            }),
            orientation: turn,
            ..options()
        };
        let frame = Frame::new(Format::Rgb, 4, 3, 12, &data).unwrap();
        prepare(&frame, &o).map(|out| reds(&out))
    };
    use Orientation::{Normal, Turned90};
    assert_eq!(crop(1, 1, 2, 2, Normal).unwrap(), [6, 7, 10, 11]);
    assert_eq!(crop(3, 2, 1, 1, Normal).unwrap(), [12]);
    // Of the upright picture, which is 3 wide.
    assert_eq!(crop(0, 0, 3, 1, Turned90).unwrap(), [9, 5, 1]);
    for (x, y, w, h) in [
        (0, 0, 0, 1),
        (0, 0, 5, 1),
        (4, 0, 1, 1),
        (0, 3, 1, 1),
        (usize::MAX, 0, 2, 1),
        (1, 0, usize::MAX, 1),
    ] {
        assert_eq!(
            crop(x, y, w, h, Normal),
            Err(Error::Crop),
            "{x} {y} {w} {h}"
        );
    }
}

#[test]
fn smaller_is_the_area_average() {
    let to = |w, h, values: &[u8], size| {
        let o = Options { size, ..options() };
        let data = grey(w, values);
        reds(&run(Format::Rgb, w, h, w * 3, &data, &o))
    };
    assert_eq!(to(2, 2, &[0, 10, 20, 30], Size::Exact(1, 1)), [15]);
    assert_eq!(to(4, 1, &[0, 100, 200, 250], Size::Exact(2, 1)), [50, 225]);
    // 3 to 2: the middle sample is split in halves.
    assert_eq!(to(3, 1, &[30, 60, 240], Size::Exact(2, 1)), [40, 180]);
    assert_eq!(to(1, 3, &[30, 60, 240], Size::Exact(1, 2)), [40, 180]);
    // An edge stays sharp where it falls between samples.
    let edge = [0, 0, 255, 255, 0, 0, 255, 255];
    assert_eq!(to(4, 2, &edge, Size::Exact(2, 1)), [0, 255]);
    // A line of one pixel keeps its share of the light.
    assert_eq!(to(5, 1, &[0, 0, 255, 0, 0], Size::Exact(1, 1)), [51]);
}

#[test]
fn larger_is_bilinear() {
    let to = |w, values: &[u8], out| {
        let o = Options {
            size: Size::Exact(out, 1),
            ..options()
        };
        reds(&run(Format::Rgb, w, 1, w * 3, &grey(w, values), &o))
    };
    // Centres at -0.25, 0.25, 0.75, 1.25 of the input; edges repeat.
    assert_eq!(to(2, &[0, 100], 4), [0, 25, 75, 100]);
    assert_eq!(to(1, &[9], 5), [9; 5]);
    assert_eq!(to(2, &[10, 40], 6), [10, 10, 20, 30, 40, 40]);
    // One axis larger, the other smaller.
    let o = Options {
        size: Size::Exact(4, 1),
        ..options()
    };
    let out = run(Format::Rgb, 2, 2, 6, &grey(2, &[0, 100, 20, 120]), &o);
    assert_eq!(reds(&out), [10, 35, 85, 110]);
}

#[test]
fn flat_pictures_stay_flat_at_any_size() {
    for (w, h) in [(1, 1), (1, 7), (7, 1), (13, 5), (640, 481)] {
        let data = vec![201; w * h * 3];
        for (to_w, to_h) in [(1, 1), (2, 3), (9, 9), (31, 1), (641, 479)] {
            let o = Options {
                size: Size::Exact(to_w, to_h),
                ..options()
            };
            let out = run(Format::Rgb, w, h, w * 3, &data, &o);
            assert!(out.data.iter().all(|&v| v == 201), "{w}x{h} {to_w}x{to_h}");
        }
    }
}

#[test]
fn within_keeps_the_shape() {
    let size = |w: usize, h: usize, max| {
        let o = Options {
            size: Size::Within(max),
            ..options()
        };
        let data = vec![0; w * h * 3];
        let out = run(Format::Rgb, w, h, w * 3, &data, &o);
        assert!(out.width * out.height <= max);
        (out.width, out.height)
    };
    assert_eq!(size(40, 30, 10_000), (40, 30));
    assert_eq!(size(400, 300, 1200), (40, 30));
    assert_eq!(size(1000, 1, 10), (10, 1));
    assert_eq!(size(1, 1000, 10), (1, 10));
    assert_eq!(size(7, 5, 1), (1, 1));
    assert_eq!(Options::default().size, Size::Within(DEFAULT_MAX_PIXELS));
}

#[test]
fn refused() {
    let data = [0; 64];
    let new = |f, w, h, s| Frame::new(f, w, h, s, &data).map(|_| ());
    for (w, h) in [
        (0, 1),
        (1, 0),
        (MAX_SIDE + 1, 1),
        (MAX_SIDE, MAX_SIDE),
        (usize::MAX, usize::MAX),
    ] {
        assert_eq!(
            new(Format::Rgb, w, h, usize::MAX),
            Err(Error::Size),
            "{w} {h}"
        );
    }
    assert_eq!(new(Format::Rgb, 2, 2, 5), Err(Error::Stride));
    assert_eq!(new(Format::Yuy2, 3, 1, 6), Err(Error::Stride));
    assert_eq!(new(Format::Rgba, 4, 5, 16), Err(Error::Short));
    assert_eq!(new(Format::Rgb, 1, 3, usize::MAX), Err(Error::Short));
    assert_eq!(new(Format::Nv12, 2, 2, usize::MAX), Err(Error::Short));
    assert_eq!(new(Format::Nv12, 8, 8, 8), Err(Error::Short));
    assert!(new(Format::Nv12, 6, 6, 6).is_ok());
    let frame = Frame::new(Format::Rgb, 2, 2, 6, &data).unwrap();
    for (size, error) in [
        (Size::Within(0), Error::Size),
        (Size::Exact(0, 1), Error::Size),
        (Size::Exact(MAX_SIDE + 1, 1), Error::Size),
        (Size::Exact(MAX_SIDE, MAX_SIDE), Error::Size),
    ] {
        let o = Options { size, ..options() };
        assert_eq!(prepare(&frame, &o).map(|_| ()), Err(error), "{size:?}");
    }
}

/// A JPEG's start with an EXIF block that has a camera's name and an
/// orientation.
fn jpeg(orientation: u16, little: bool) -> Vec<u8> {
    let short = |v: u16| {
        if little {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    };
    let long = |v: u32| {
        if little {
            v.to_le_bytes()
        } else {
            v.to_be_bytes()
        }
    };
    let mut tiff = if little { b"II" } else { b"MM" }.to_vec();
    tiff.extend(short(42));
    tiff.extend(long(8));
    tiff.extend(short(2));
    for (tag, kind, value) in [(0x0110, 2u16, 0), (0x0112, 3, orientation)] {
        tiff.extend(short(tag));
        tiff.extend(short(kind));
        tiff.extend(long(1));
        tiff.extend(short(value));
        tiff.extend([0, 0]);
    }
    let mut out = vec![0xff, 0xd8, 0xff, 0xe0, 0, 4, 1, 2, 0xff, 0xff, 0xe1];
    out.extend((tiff.len() as u16 + 8).to_be_bytes());
    out.extend(b"Exif\0\0");
    out.extend(tiff);
    out
}

#[test]
fn exif() {
    for little in [false, true] {
        for value in 1..=8 {
            let file = jpeg(value, little);
            let want = Orientation::from_exif(value).unwrap();
            assert_eq!(exif_orientation(&file), want);
            // The block alone, with and without its name.
            let at = file.windows(6).position(|w| w == b"Exif\0\0").unwrap();
            assert_eq!(exif_orientation(&file[at..]), want);
            assert_eq!(exif_orientation(&file[at + 6..]), want);
            // Cut anywhere, or one byte damaged: no panic.
            for cut in 0..file.len() {
                let _ = exif_orientation(&file[..cut]);
                for byte in [0, 1, 0x7f, 0xff] {
                    let mut bad = file.clone();
                    bad[cut] = byte;
                    let _ = exif_orientation(&bad);
                }
            }
        }
        assert_eq!(exif_orientation(&jpeg(0, little)), Orientation::Normal);
        assert_eq!(exif_orientation(&jpeg(9, little)), Orientation::Normal);
    }
    assert_eq!(exif_orientation(b"\x89PNG"), Orientation::Normal);
    assert_eq!(
        exif_orientation(&[0xff, 0xd8, 0xff, 0xda, 0, 2]),
        Orientation::Normal
    );
}

#[test]
fn debug_shows_no_pixels() {
    let out = run(Format::Rgb, 1, 1, 3, &[7, 7, 7], &options());
    assert_eq!(format!("{out:?}"), "Rgb(1x1)");
    let frame = Frame::new(Format::Rgb, 1, 1, 3, &[7, 7, 7]).unwrap();
    assert_eq!(format!("{frame:?}"), "Frame(Rgb 1x1)");
}
