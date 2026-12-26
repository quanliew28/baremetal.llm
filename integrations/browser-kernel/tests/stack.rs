//! Nesting as deep as the adapter allows must fit the kernel's stack. An
//! overflow aborts the test process. Frames are larger without optimisation,
//! so this is a test of release builds: `cargo test --release`.
#![cfg(not(debug_assertions))]

use browser_kernel_adapter::MOST_DEPTH;
use web_core::{Budget, MemoryProfile, MemorySurface, PixelFormat, SurfaceInfo};
use web_engine::{Browser, Config};

/// The kernel's stack is 256 KiB; the main loop above the browser needs some.
const STACK: usize = 160 << 10;

#[test]
fn the_deepest_page_fits_the_kernels_stack() {
    for style in ["", "display:flex", "display:grid", "display:inline-block"] {
        let html = format!("<div style='{style}'>").repeat(200) + "text";
        std::thread::Builder::new()
            .stack_size(STACK)
            .spawn(move || {
                let mut config = Config::new(MemoryProfile::Compact, 1080, 2400, 2.75);
                config.limits.depth = MOST_DEPTH;
                let mut browser = Browser::new(config).unwrap();
                browser.load_html(&html).unwrap();
                let info = SurfaceInfo::packed(1080, 2400, PixelFormat::Bgrx8888);
                let mut surface = MemorySurface::new(&Budget::new(usize::MAX), info).unwrap();
                browser.paint(&mut surface).unwrap();
                assert!(browser.stats().boxes > MOST_DEPTH / 2);
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
