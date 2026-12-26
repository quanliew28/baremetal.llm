//! Host cost, printed: `cargo test -p image-prep --release --test cost -- --ignored --nocapture`.

use image_prep::*;
use std::hint::black_box;
use std::time::Instant;

#[test]
#[ignore = "a measurement, not a test"]
fn host_cost() {
    let (w, h) = (1920, 1080);
    let data = vec![120; w * h * 3];
    let turned = Orientation::Turned90;
    let cases = [
        (
            "RGB copy",
            Format::Rgb,
            w * 3,
            Orientation::Normal,
            Size::Keep,
        ),
        ("RGB turned", Format::Rgb, w * 3, turned, Size::Keep),
        ("YUY2", Format::Yuy2, w * 2, Orientation::Normal, Size::Keep),
        ("NV12", Format::Nv12, w, Orientation::Normal, Size::Keep),
        (
            "RGB to half",
            Format::Rgb,
            w * 3,
            Orientation::Normal,
            Size::Exact(960, 540),
        ),
        (
            "NV12 to 512x288",
            Format::Nv12,
            w,
            Orientation::Normal,
            Size::Exact(512, 288),
        ),
        (
            "RGB doubled",
            Format::Rgb,
            w * 3,
            Orientation::Normal,
            Size::Exact(3840, 2160),
        ),
    ];
    for (name, format, stride, orientation, size) in cases {
        let o = Options {
            orientation,
            size,
            ..Options::default()
        };
        let frame = Frame::new(format, w, h, stride, &data).unwrap();
        // The fastest of many, so that other work on the host counts less.
        let ms = (0..30)
            .map(|_| {
                let start = Instant::now();
                black_box(prepare(black_box(&frame), &o).unwrap());
                start.elapsed().as_secs_f64() * 1000.0
            })
            .fold(f64::MAX, f64::min);
        let input = (w * h) as f64 / 1e6;
        println!(
            "{name}: {ms:.2} ms, {:.2} ms per input megapixel",
            ms / input
        );
    }
}
