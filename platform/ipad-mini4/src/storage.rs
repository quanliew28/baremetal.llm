//! Memory for files: the model beside the kernel, or one from the host.

use crate::loader::{crc32, Area, Kind, Load, Request};
use crate::uart::print;
use crate::{mmio, reload, usb, watchdog};
use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicUsize, Ordering};
use platform_api::ModelStore;
use platform_qemu_virt::heap::HeapAllocator;

const ALIGN: usize = 2 << 20;

/// A piece of heap that is filled from the start.
#[derive(Debug)]
pub struct Room {
    start: *mut u8,
    len: usize,
    filled: usize,
}

// SAFETY: a `Room` owns its memory; nothing in it belongs to one core.
unsafe impl Send for Room {}

impl Room {
    pub fn new(len: usize) -> Option<Self> {
        let layout = Layout::from_size_align(len, ALIGN).ok()?;
        if len == 0 {
            return None;
        }
        // SAFETY: the size is not zero. The kernel's global allocator is this
        // same heap.
        let start = unsafe { HeapAllocator::new().alloc(layout) };
        (!start.is_null()).then_some(Self {
            start,
            len,
            filled: 0,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the first `filled` bytes of memory that `self` owns were
        // written by `push`.
        unsafe { core::slice::from_raw_parts(self.start, self.filled) }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `bytes`, and `self` is borrowed alone.
        unsafe { core::slice::from_raw_parts_mut(self.start, self.filled) }
    }

    pub fn address(&self) -> usize {
        self.start as usize
    }

    /// Never given back: for a model, or a kernel to start.
    pub fn leak(self) -> &'static mut [u8] {
        let room = core::mem::ManuallyDrop::new(self);
        // SAFETY: as in `bytes`; the memory is not freed any more, and `self`,
        // its only owner, is gone.
        unsafe { core::slice::from_raw_parts_mut(room.start, room.filled) }
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        if let Ok(layout) = Layout::from_size_align(self.len, ALIGN) {
            // SAFETY: from the same allocator with the same layout.
            unsafe { HeapAllocator::new().dealloc(self.start, layout) };
        }
    }
}

impl Area for Room {
    fn push(&mut self, bytes: &[u8]) {
        let bytes = &bytes[..bytes.len().min(self.left())];
        // SAFETY: `left` bytes are free after `filled`, and `bytes` is not in
        // memory that `self` owns.
        unsafe {
            let to = self.start.add(self.filled);
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len());
        }
        self.filled += bytes.len();
    }
    fn left(&self) -> usize {
        self.len - self.filled
    }
}

static MODEL: AtomicPtr<u8> = AtomicPtr::new(core::ptr::null_mut());
static MODEL_LEN: AtomicUsize = AtomicUsize::new(0);

/// Who may touch the model's bytes: see [`ModelStore::rewrite`].
static USE: AtomicU8 = AtomicU8::new(READ);
/// Anyone may read them, from now on.
const READ: u8 = 0;
/// Nobody has them yet, and they may be changed.
const FRESH: u8 = 1;
/// They are being changed.
const CHANGING: u8 = 2;

/// The model's file name, written once, before [`MODEL`].
static mut NAME: [u8; 64] = [0; 64];
static NAME_LEN: AtomicUsize = AtomicUsize::new(0);

/// A model that came over USB, which this kernel may change.
fn receive_model(bytes: &'static mut [u8], name: &str) {
    if !has_model() && (1..=64).contains(&name.len()) {
        // SAFETY: this runs on the main core only, once: there is no model
        // yet, and `OneModel::name` reads this after there is one.
        unsafe {
            let to = (&raw mut NAME).cast::<u8>();
            core::ptr::copy_nonoverlapping(name.as_ptr(), to, name.len());
        }
        NAME_LEN.store(name.len(), Ordering::Relaxed);
    }
    USE.store(FRESH, Ordering::Relaxed);
    set_model(bytes);
}

/// A model beside the kernel. It stays as it is: the next kernel finds it too.
pub fn set_model(bytes: &'static [u8]) {
    MODEL_LEN.store(bytes.len(), Ordering::Relaxed);
    MODEL.store(bytes.as_ptr().cast_mut(), Ordering::Release);
}

pub fn has_model() -> bool {
    !MODEL.load(Ordering::Acquire).is_null()
}

struct OneModel;

impl ModelStore for OneModel {
    fn count(&self) -> usize {
        usize::from(has_model())
    }
    fn name(&self, i: usize) -> &str {
        if i >= self.count() {
            return "";
        }
        let len = NAME_LEN.load(Ordering::Relaxed);
        // SAFETY: `count` saw the model, so the name was written and does not
        // change any more; `len` bytes of it are a copy of a `str`.
        let name = unsafe {
            let bytes = core::slice::from_raw_parts((&raw const NAME).cast::<u8>(), len);
            core::str::from_utf8_unchecked(bytes)
        };
        if name.is_empty() {
            "model.gguf"
        } else {
            name
        }
    }
    fn bytes(&self, i: usize) -> Option<&[u8]> {
        let start = MODEL.load(Ordering::Acquire);
        if i != 0 || start.is_null() {
            return None;
        }
        let lent = USE.compare_exchange(FRESH, READ, Ordering::AcqRel, Ordering::Acquire);
        if lent == Err(CHANGING) {
            return None;
        }
        // SAFETY: `set_model` was given a slice that lives for ever, and set
        // the length before the start. `USE` is `READ` now and stays so: the
        // bytes do not change any more.
        Some(unsafe { core::slice::from_raw_parts(start, MODEL_LEN.load(Ordering::Relaxed)) })
    }
    fn rewrite(&self, i: usize, f: &mut dyn FnMut(&mut [u8])) -> bool {
        let start = MODEL.load(Ordering::Acquire);
        if i != 0
            || start.is_null()
            || USE
                .compare_exchange(FRESH, CHANGING, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return false;
        }
        // SAFETY: only `receive_model` makes `USE` `FRESH`, with memory it was
        // given for ever and alone. `bytes` hands out nothing before or while
        // `USE` is `CHANGING`, so this is the only reference.
        f(unsafe { core::slice::from_raw_parts_mut(start, MODEL_LEN.load(Ordering::Relaxed)) });
        USE.store(READ, Ordering::Release);
        true
    }
}

/// The model; without one, waits until the host sends it.
pub fn model_store() -> &'static dyn ModelStore {
    if !has_model() {
        print(format_args!(
            "BMLLM: no model: waiting for one over USB (tools/ipad-mini4.py model FILE)\n"
        ));
        while !has_model() {
            serve();
            if usb::read_byte().is_none() {
                crate::rest();
            }
        }
    }
    &OneModel
}

/// Does what the host asked for, if anything.
pub fn serve() {
    crate::charge::tend();
    let mut args = [0u8; reload::ARGS];
    let mut len = 0;
    let request = usb::take_request(&mut |text| {
        len = text.len().min(args.len());
        args[..len].copy_from_slice(&text.as_bytes()[..len]);
    });
    match request {
        None => {}
        Some(Request::Restart) => {
            print(format_args!("BMLLM: restarting the iPad\n"));
            usb::drain(200_000);
            watchdog::restart();
        }
        Some(Request::Args) => {
            let ok = reload::set_args(core::str::from_utf8(&args[..len]).unwrap_or(""));
            print(format_args!("BMLLM: LOAD args ok={ok}\n"));
        }
        Some(Request::Load(load)) => {
            // USB is read by the core itself, so this is work.
            crate::heat::set_busy(true);
            // `load`'s words: kind, length, checksum, and the name.
            let words = core::str::from_utf8(&args[..len]).unwrap_or("");
            receive(load, words.splitn(4, ' ').nth(3).unwrap_or(""));
            crate::heat::set_busy(false);
        }
        Some(Request::Battery) => {
            let start = mmio::now_us();
            let battery = crate::gauge::read_battery();
            let ms = (mmio::now_us() - start) / 1000;
            print(format_args!("BMLLM: BATTERY {battery:?} ms={ms}\n"));
            crate::charge::report();
            print(format_args!("BMLLM: USB {:?}\n", usb::counts()));
        }
        Some(Request::Gpu(on)) => {
            crate::gpu::share::report();
            let on = crate::gpu::share::allow(on);
            print(format_args!("BMLLM: GPU on={on}\n"));
        }
        Some(Request::Touch) => crate::touch::report(),
        Some(Request::Screen) => crate::picture::send(),
        Some(Request::Heat(n)) => {
            print(format_args!("BMLLM: HEAT"));
            for (ms, tenths, step) in crate::heat::history(n) {
                print(format_args!(" {ms},{tenths},{step}"));
            }
            print(format_args!(" end\n"));
        }
        Some(Request::Clock(step)) => {
            crate::heat::set_fastest(step);
            print(format_args!("BMLLM: CLOCK fastest={step}\n"));
        }
        Some(Request::Peek { address, words }) => peek(address, words),
        Some(Request::Poke { address, value }) => {
            let ok = debug_allows(address, 1);
            if ok {
                // SAFETY: a mapped device register. What it does is on the
                // person at the other end, who turned `bmllm.debug` on.
                unsafe { mmio::write(address, value) };
            }
            print(format_args!("BMLLM: POKE {address:x} ok={ok}\n"));
        }
    }
}

static DEBUG: AtomicBool = AtomicBool::new(false);

/// Lets the host read and write device registers.
pub fn allow_debug() {
    DEBUG.store(true, Ordering::Relaxed);
}

fn debug_allows(address: usize, words: usize) -> bool {
    let devices = 0x2_0000_0000..0x2_2000_0000;
    DEBUG.load(Ordering::Relaxed)
        && devices.contains(&address)
        && devices.contains(&(address + words * 4 - 1))
}

fn peek(address: usize, words: usize) {
    if !debug_allows(address, words) {
        print(format_args!("BMLLM: PEEK {address:x} refused\n"));
        return;
    }
    print(format_args!("BMLLM: PEEK {address:x}"));
    for i in 0..words {
        // SAFETY: a mapped device register, asked for by the person who turned
        // `bmllm.debug` on.
        let value = unsafe { mmio::read(address + 4 * i) };
        print(format_args!(" {value:08x}"));
    }
    print(format_args!("\n"));
}

fn receive(load: Load, name: &str) {
    if load.kind == Kind::Model && has_model() {
        print(format_args!("BMLLM: LOAD refused: there is a model\n"));
        return;
    }
    let Some(room) = Room::new(load.len) else {
        print(format_args!("BMLLM: LOAD refused: no memory\n"));
        return;
    };
    usb::receive(room);
    print(format_args!("BMLLM: LOAD ready {}\n", load.len));
    let start = mmio::now_us();
    let (mut left, mut moved) = (load.len, start);
    while left > 0 {
        let now = usb::left().unwrap_or(0);
        if now != left {
            (left, moved) = (now, mmio::now_us());
        } else if mmio::now_us() - moved > 5_000_000 {
            print(format_args!(
                "BMLLM: LOAD stopped with {left} bytes missing\n"
            ));
            drop(usb::take_file());
            return;
        }
    }
    let ms = (mmio::now_us() - start) / 1000;
    let Some(room) = usb::take_file() else { return };
    let crc = crc32(0, room.bytes());
    let good = crc == load.crc;
    print(format_args!(
        "BMLLM: LOAD {} bytes={} ms={ms} crc={crc:08x} {}\n",
        if good { "ok" } else { "refused: damaged," },
        load.len,
        if good { "" } else { "send it again" }
    ));
    if !good {
        return;
    }
    match load.kind {
        Kind::Model => receive_model(room.leak(), name),
        Kind::Kernel => reload::start(&room),
        Kind::Touch => crate::touch::start(room.bytes()),
        Kind::Gpu => crate::gpu::check::start(room.bytes()),
        Kind::GpuCheck => crate::gpu::check::run(room.bytes()),
    }
}
