//! The guest on a framebuffer in memory, with the real `App` beside it.
#![allow(dead_code)] // each test file uses its own part

use browser_kernel_adapter::{BrowserGuest, Options};
use platform_api::{
    BootEnvironment, CpuFeatures, Framebuffer, FramebufferInfo, InputEvent, Key, PixelFormat,
    PlatformInfo, Rect, TouchPhase,
};
use tui::app::{App, AppConfig};
use tui::engine::{Engine, NullBenchRunner, NullEngine};
use tui::guest::{Guest, GuestContext};

pub const W: u32 = 1080;
pub const H: u32 = 2400;

pub struct Fb {
    pub pixels: Vec<u8>,
    pub format: PixelFormat,
    pub presented: u32,
}

impl Fb {
    pub fn new(format: PixelFormat) -> Self {
        Self {
            pixels: vec![0; (W * H) as usize * format.bytes_per_pixel()],
            format,
            presented: 0,
        }
    }
}

impl Framebuffer for Fb {
    fn info(&self) -> FramebufferInfo {
        FramebufferInfo {
            width: W,
            height: H,
            stride_bytes: W * self.format.bytes_per_pixel() as u32,
            format: self.format,
        }
    }
    fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }
    fn present(&mut self, dirty: Rect) {
        assert!(dirty.x + dirty.w <= W && dirty.y + dirty.h <= H);
        self.presented += 1;
    }
}

fn config(engine: Box<dyn Engine>) -> AppConfig {
    let platform = PlatformInfo {
        device: "test",
        boot_env: BootEnvironment::QemuVirt,
        cpu_features: CpuFeatures::default(),
        cpu_count: 1,
        ram_total_bytes: None,
    };
    AppConfig::new(platform, engine, Box::new(NullBenchRunner))
}

pub fn app_with(engine: Box<dyn Engine>) -> App {
    App::new(config(engine))
}

pub fn app_without_model() -> App {
    let mut config = config(Box::new(NullEngine));
    config.fail_model_load("none here");
    App::new(config)
}

pub struct Rig {
    pub guest: BrowserGuest,
    pub app: App,
    pub fb: Fb,
    pub context: GuestContext,
}

impl Rig {
    pub fn open(app: App, address: &str, format: PixelFormat) -> Self {
        let mut rig = Self {
            guest: BrowserGuest::new(Options::default()),
            app,
            fb: Fb::new(format),
            context: GuestContext {
                heap_total: 1 << 30,
                heap_free: 1 << 30,
                heap_largest: 1 << 30,
                ..GuestContext::default()
            },
        };
        rig.guest
            .open(address, &mut rig.fb, &rig.context)
            .expect("enough memory");
        rig.settle();
        rig
    }

    pub fn turn(&mut self) -> bool {
        self.context.now_ns += 16_000_000;
        self.app.tick(self.context.now_ns);
        self.guest.turn(&mut self.app, &mut self.fb, &self.context)
    }

    pub fn settle(&mut self) {
        for _ in 0..40 {
            assert!(self.turn());
        }
    }

    /// False if the browser asked to close.
    pub fn tap(&mut self, x: u32, y: u32) -> bool {
        for phase in [TouchPhase::Down, TouchPhase::Up] {
            let t_ns = self.context.now_ns;
            self.guest.input(InputEvent::Touch {
                slot: 0,
                phase,
                x,
                y,
                t_ns,
            });
            if !self.turn() {
                return false;
            }
        }
        true
    }

    pub fn wait(&mut self, ms: u64) {
        for _ in 0..ms / 16 {
            assert!(self.turn());
        }
    }

    pub fn tap_id(&mut self, id: &str) {
        let browser = self.guest.browser().expect("open");
        let (x, y) = browser.locate(id).expect("on the page");
        assert!(self.tap(x as u32, y as u32));
    }

    pub fn key(&mut self, key: Key) {
        let t_ns = self.context.now_ns;
        self.guest.input(InputEvent::Key {
            key,
            pressed: true,
            t_ns,
        });
        assert!(self.turn());
    }

    pub fn layout(&self) -> String {
        let mut out = String::new();
        let browser = self.guest.browser().expect("open");
        browser.dump_layout(&mut out).expect("a string");
        out
    }
}
