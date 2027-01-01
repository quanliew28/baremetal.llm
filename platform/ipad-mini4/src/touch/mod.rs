//! The touch screen. Its controller needs Apple's firmware at every start,
//! which is not part of this program: the host sends it
//! (`tools/ipad-mini4.py touch FILE`). Then the tick reads the fingers.

pub mod bus;
mod z2;

use crate::uart::print;
use crate::{loader::Area as _, mmio, reload, storage::Room};
use core::sync::atomic::{AtomicBool, Ordering};
use input_drivers::ft3658u::BusError;
use input_drivers::ring::TouchRing;
use input_drivers::sampler::{error_name, Sampler, TouchPort, TouchStats};
use platform_api::{InputEvent, InputSource, TouchPhase};

const NODE: [&str; 3] = ["soc", "spi@20a084000", "touchscreen@0"];
const PIXELS: (u32, u32) = (1536, 2048);
/// Frames that one tick may read; the controller makes at most 120 a second,
/// and there are 100 ticks.
const FRAMES: usize = 3;

struct Tick {
    port: Port,
    sampler: Sampler,
}

struct Port {
    spi: bus::Spi,
    reader: z2::Reader,
}

static ARMED: AtomicBool = AtomicBool::new(false);
static mut TICK: Tick = Tick {
    port: Port {
        spi: bus::Spi,
        reader: z2::Reader::new(PIXELS.0, PIXELS.1),
    },
    sampler: Sampler::new(0),
};
static RING: TouchRing<256> = TouchRing::new();
static STATS: TouchStats = TouchStats::new();

impl TouchPort for Port {
    fn take_edge(&mut self) -> bool {
        false // The line stays low as long as a frame waits.
    }

    fn line_low(&mut self) -> bool {
        bus::reports()
    }

    fn read(&mut self, t_ns: u64, sink: &mut dyn FnMut(InputEvent)) -> Result<(), BusError> {
        for _ in 0..FRAMES {
            if !bus::reports() || !self.reader.read(&mut self.spi, t_ns, sink)? {
                break;
            }
        }
        Ok(())
    }

    fn last_rx(&self) -> u64 {
        self.reader.last()
    }
}

/// Called from the tick.
pub fn tick() {
    if !ARMED.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: only the main core has this tick, it does not interrupt itself,
    // and nothing else uses `TICK` while `ARMED` is set.
    let tick = unsafe { &mut *core::ptr::addr_of_mut!(TICK) };
    tick.sampler
        .tick(&mut tick.port, &|| mmio::now_us() * 1000, &RING, &STATS);
}

/// Starts the controller with the firmware that the host sent.
pub fn start(firmware: &[u8]) {
    if !z2::is_firmware(firmware) {
        print(format_args!("BMLLM: TOUCH refused: not this firmware\n"));
        return;
    }
    ARMED.store(false, Ordering::Release);
    let (mut touch, mut prox) = ([0; 1024], [0; 128]);
    let touch_len = reload::property(&NODE, "apple,z2-cal-blob", &mut touch);
    let prox_len = reload::property(&NODE, "apple,z2-prox-cal-blob", &mut prox);
    print(format_args!(
        "BMLLM: TOUCH calibration bytes={touch_len:?} prox={prox_len:?}\n"
    ));
    let (Some(touch_len), Some(prox_len)) = (touch_len, prox_len) else {
        return;
    };
    let Some(mut work) = Room::new(firmware.len()) else {
        return;
    };
    work.push(firmware);
    let begin = mmio::now_us();
    let mut spi = bus::Spi;
    match bus::power_on(&mut spi) {
        Ok(old) => print(format_args!(
            "BMLLM: TOUCH power on, switches were {old:02x}\n"
        )),
        Err(e) => {
            print(format_args!("BMLLM: TOUCH failed: power {e:?}\n"));
            return;
        }
    }
    let calibration = z2::Calibration {
        touch: &touch[..touch_len],
        prox: &prox[..prox_len],
    };
    match z2::start(&mut spi, calibration, firmware, work.bytes_mut()) {
        Ok(version) => {
            // SAFETY: `ARMED` is clear and this is the main core, so the tick
            // does not look at `TICK` now.
            unsafe {
                (&raw mut TICK).write(Tick {
                    port: Port {
                        spi,
                        reader: z2::Reader::new(PIXELS.0, PIXELS.1),
                    },
                    sampler: Sampler::new(0),
                });
            }
            ARMED.store(true, Ordering::Release);
            let ms = (mmio::now_us() - begin) / 1000;
            print(format_args!(
                "BMLLM: TOUCH ready version={version:08x} ms={ms}\n"
            ));
        }
        Err(e) => {
            bus::power_off();
            print(format_args!("BMLLM: TOUCH failed: {e:x?}\n"));
        }
    }
}

/// What came of it so far, for the log.
pub fn report() {
    let count = |n: &core::sync::atomic::AtomicU32| n.load(Ordering::Relaxed);
    print(format_args!(
        "BMLLM: TOUCH on={} downs={} ups={} errors={}+{} last={}:{:016x} longest_us={}\n",
        ARMED.load(Ordering::Relaxed),
        count(&STATS.downs),
        count(&STATS.ups),
        count(&STATS.not_ready),
        count(&STATS.read_errors),
        error_name(count(&STATS.last_error)),
        STATS.last_rx.load(Ordering::Relaxed),
        STATS.longest_read_ns.load(Ordering::Relaxed) / 1000,
    ));
}

pub const NAME: &str = "n1";

/// Counters for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub downs: u32,
    pub ups: u32,
    pub dropped_moves: u32,
    pub lost_edges: u32,
    pub read_errors: u32,
    pub longest_read_us: u64,
}

pub fn counts() -> Counts {
    let count = |n: &core::sync::atomic::AtomicU32| n.load(Ordering::Relaxed);
    Counts {
        downs: count(&STATS.downs),
        ups: count(&STATS.ups),
        dropped_moves: RING.dropped_moves(),
        lost_edges: count(&STATS.lost_edges),
        read_errors: count(&STATS.read_errors),
        longest_read_us: STATS.longest_read_ns.load(Ordering::Relaxed) / 1000,
    }
}

/// Whether the controller runs.
pub fn init_state() -> bool {
    ARMED.load(Ordering::Relaxed)
}

/// Its fingers; before the host sent the firmware there are none.
pub fn take_input() -> Option<Fingers> {
    Some(Fingers)
}

/// The `index`-th thing that nobody has taken yet, left where it is.
pub fn peek(index: usize) -> Option<InputEvent> {
    RING.peek(index)
}

/// True while fingers did something that nobody has taken yet.
pub fn pending() -> bool {
    !RING.is_empty()
}

/// What the fingers did. There is one of it at a time, on the main core.
#[derive(Debug, Default)]
pub struct Fingers;

impl InputSource for Fingers {
    /// Up to the next lifted finger: what it touched may change the screen
    /// before the next touch.
    fn poll(&mut self, sink: &mut dyn FnMut(InputEvent)) {
        while let Some(event) = RING.pop() {
            sink(event);
            if matches!(
                event,
                InputEvent::Touch {
                    phase: TouchPhase::Up,
                    ..
                }
            ) {
                break;
            }
        }
    }
}
