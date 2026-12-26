//! `bmllm.cam=1..5`: the phone's cameras in steps, each saying what it will
//! touch before it does. `bmllm.camera=on`: the chat screen's camera. Without
//! a word nothing happens.
//!
//! 1 look; 2 power a sensor and read its ID; 3 the test pattern into memory;
//! 4 one frame, shown; 5 frames on demand. With `bmllm.cam_sensor=`,
//! `bmllm.cam_mode=` and `bmllm.cam_smmu=open`.

use alloc::boxed::Box;
use alloc::string::{String, ToString};

use platform_alioth::camera::{self, Live, Options, Request, Sensor, Step};
use tui::camera::Camera;
use tui::engine::Picture;

/// The most the delays of a table may add up to for the chat's camera.
const MAX_DELAYS_US: u64 = 2_000_000;

/// Each line reaches the computer before the next step is taken (at most 0.1 s
/// for one), so that the last line seen is where a hang was.
fn say(line: core::fmt::Arguments<'_>) {
    println!("BMLLM: cam {}", line);
    platform_alioth::usb::flush(1_920_000);
}

pub fn boot(bootargs: Option<&str>) {
    match Request::parse(bootargs.unwrap_or("")) {
        Ok(Some(request)) => camera::run(&request, &mut say),
        Ok(None) => {}
        Err(word) => println!("BMLLM: cam word not understood: {}", word),
    }
}

/// The main camera for the chat screen.
struct Main {
    sensor: Sensor,
    options: Options,
    live: Option<Live>,
}

impl Camera for Main {
    fn open(&mut self) -> Result<(), String> {
        self.close();
        // Power up and some thousand register writes over a slow bus.
        let _long = platform_alioth::failsafe::long_step();
        let sensor = self.sensor;
        let table = camera::load(sensor)?;
        let longest = (0..table.modes.len()).map(|n| table.delays_us(n)).max();
        if longest.unwrap_or(0) > MAX_DELAYS_US {
            return Err("the table asks for too long a wait".into());
        }
        let request = Request {
            step: Step::Frames,
            sensor,
            options: self.options,
        };
        self.live = Some(Live::open(&request, table, &mut say).map_err(|e| e.to_string())?);
        Ok(())
    }

    fn picture(&mut self, max_pixels: usize) -> Result<Option<Picture>, String> {
        let live = self.live.as_mut().ok_or("the camera is not open")?;
        let picture = live.try_picture(max_pixels).map_err(|e| e.to_string())?;
        Ok(picture.map(|rgb| Picture {
            width: rgb.width,
            height: rgb.height,
            rgb: rgb.data,
        }))
    }

    fn close(&mut self) {
        if let Some(live) = self.live.take() {
            if let Some((lines, gain, bright)) = live.exposure() {
                println!(
                    "BMLLM: cam exposure {} lines, gain {}/256, brightness {} of 239",
                    lines, gain, bright
                );
            }
            match live.close() {
                Ok(()) => println!("BMLLM: cam closed and put back"),
                Err(e) => println!("BMLLM: cam NOT ALL PUT BACK: {}", e),
            }
        }
    }
}

/// The chat screen's camera, only with `bmllm.camera=on`.
pub fn for_chat(bootargs: Option<&str>) -> Option<Box<dyn Camera>> {
    let (sensor, options) = Request::live(bootargs.unwrap_or(""))?;
    println!("BMLLM: cam chat camera allowed");
    Some(Box::new(Main {
        sensor,
        options,
        live: None,
    }))
}
