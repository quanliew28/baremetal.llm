//! `bmllm.mode=work`: this device as one of several, for a host that shares
//! questions or a model's layers between them (`crates/device-worker`,
//! `tools/devices/README.md`).

use alloc::string::String;
use benchmark::thermal_guard::ThermalGuard;
use compute::Backend;
#[cfg(feature = "ipad-mini4")]
use core::cell::Cell;
use core::fmt::Write as _;
use device_worker::{serve, Device, Loaded};
use inference_core::{KvType, Model, SessionOptions};
use model_format::Gguf;
use platform_api::{Clock, WorkerPool};
use tokenizer::Tokenizer;

use crate::board::KernelPlatform;
use crate::thermal::Phase;

/// Two steps of 16 rows of 1024 numbers: one that is calculated, and the next.
const INBOX: usize = 256 << 10;
/// So long after the last byte the next one is looked for without a pause;
/// then only with each tick.
const EAGER_US: u64 = 100_000;
const BATCH: usize = 16;
#[cfg(feature = "ipad-mini4")]
const BATTERY_US: u64 = 60_000_000;

/// The phone restarts by itself when this has not been heard for a minute.
fn turned() {
    #[cfg(feature = "alioth")]
    crate::board::failsafe::turned();
}

struct Port<'p> {
    platform: &'p KernelPlatform,
    guard: ThermalGuard<'p>,
    last: u64,
    #[cfg(feature = "ipad-mini4")]
    battery: Cell<(u64, u16)>,
}

impl<'p> Port<'p> {
    fn new(platform: &'p KernelPlatform) -> Self {
        crate::board::usb::open_inbox(INBOX);
        Port {
            platform,
            guard: crate::thermal::new_chat_guard(platform),
            last: 0,
            #[cfg(feature = "ipad-mini4")]
            battery: Cell::new((0, 0)),
        }
    }
}

/// `bmllm.model=usb`: the model, from the host.
#[cfg(feature = "alioth")]
pub fn receive_model(platform: &KernelPlatform) -> Option<model_store::LoadedModel> {
    println!("BMLLM: WORK waiting for a model");
    let mut port = Port::new(platform);
    device_worker::receive(&mut port, |len| {
        model_store::LoadedModel::blank(len, crate::model_store::budget(platform))
    })
}

impl Port<'_> {
    fn us(&self) -> u64 {
        self.platform.clock.now_ns() / 1000
    }
}

#[cfg(feature = "ipad-mini4")]
impl Port<'_> {
    /// An empty battery fails under load.
    fn battery_fact(&self, out: &mut String) {
        let (read_us, mut millivolts) = self.battery.get();
        if millivolts == 0 || self.us() - read_us > BATTERY_US {
            millivolts = crate::board::gauge::read_battery().map_or(0, |b| b.millivolts);
            self.battery.set((self.us(), millivolts));
        }
        if millivolts != 0 {
            let _ = write!(out, " battery_mv={}", millivolts);
        }
    }
}

impl Device for Port<'_> {
    fn read(&mut self, out: &mut [u8]) -> usize {
        turned();
        let n = crate::board::usb::read(out);
        if n > 0 {
            self.last = self.us();
            crate::thermal::phase(Phase::Decode);
        } else {
            // Another kernel, or a question about the heat.
            #[cfg(feature = "ipad-mini4")]
            crate::board::storage::serve();
        }
        n
    }
    fn is_closed(&self) -> bool {
        false
    }
    fn rest(&mut self) {
        if self.us() - self.last > EAGER_US {
            crate::thermal::phase(Phase::Idle);
            #[cfg(feature = "ipad-mini4")]
            self.platform.rest();
            // The phone's timer wakes another core than this one.
            #[cfg(feature = "alioth")]
            core::hint::spin_loop();
        }
    }
    fn write(&mut self, bytes: &[u8]) {
        crate::board::usb::write_bytes(bytes);
        self.last = self.us();
    }
    fn now_us(&self) -> u64 {
        self.us()
    }
    fn facts(&self, out: &mut String) {
        out.push_str(" system=baremetal");
        if let Some(t) = self.platform.thermal.and_then(|t| t.read_millicelsius()) {
            let _ = write!(out, " temp_mc={}", t);
        }
        #[cfg(feature = "ipad-mini4")]
        self.battery_fact(out);
    }
    fn may_work(&mut self) -> bool {
        turned();
        self.guard.check_now()
    }
    #[cfg(feature = "alioth")]
    fn restart(&mut self) {
        self.platform.serial_command("reboot");
    }
}

pub fn run(
    platform: &KernelPlatform,
    gguf: &Gguf<'_>,
    model: &Model<'_>,
    backend: &dyn Backend,
) -> bool {
    let tokenizer = match Tokenizer::from_gguf(gguf) {
        Ok(t) => t,
        Err(e) => {
            println!("BMLLM: WORK FAIL: tokenizer {:?}", e);
            return false;
        }
    };
    let context = platform
        .bootargs()
        .and_then(|a| {
            a.split_whitespace()
                .find_map(|t| t.strip_prefix("bmllm.ctx="))
        })
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1024)
        .clamp(64, model.config.max_seq_len.max(64));
    // As on the other devices, so that the parts of a model agree.
    let options = SessionOptions {
        kv_type: KvType::F32,
        context_len: context,
        max_bytes: 512 * 1024 * 1024,
    };
    let loaded = Loaded::new(gguf, model, &tokenizer);
    let pool: &dyn WorkerPool = &platform.workers;
    println!("BMLLM: WORK ready");
    let mut port = Port::new(platform);
    if let Err(e) = serve(&mut port, &loaded, options, BATCH, backend, pool) {
        println!("BMLLM: WORK FAIL: {:?}", e);
    }
    false
}
