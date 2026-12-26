//! Where the memory is, on the serial log, when files or the USB disk were
//! asked for. Every number is read from whoever keeps it; what nobody keeps is
//! "unknown". `MEMORY.md` explains each line.

use crate::board::{self, usb};
use crate::files::Shared;
use alloc::format;
use alloc::string::String;
use telemetry::MemoryBreakdown;

/// What only the caller knows.
pub struct Given {
    /// DTB `/memory`, all of it.
    pub ram: Option<u64>,
    /// The platform's memory source: image, reserved and framebuffer.
    pub platform: MemoryBreakdown,
    pub weights: Option<u64>,
    pub kv_cache: Option<u64>,
    pub scratch: Option<u64>,
    /// Heap taken by starting the web server: its sockets and buffers.
    pub web_buffers: Option<u64>,
}

fn number(value: Option<u64>) -> String {
    value.map_or_else(|| String::from("unknown"), |v| format!("{v}"))
}

fn line(name: &str, value: Option<u64>) {
    println!("BMLLM: MEMORY {} bytes={}", name, number(value));
}

pub fn print(bootargs: Option<&str>, files: &Shared, given: &Given) {
    let heap = board::heap::stats();
    line("ram", given.ram);
    line("reserved_firmware", given.platform.firmware_reserved_bytes);
    line("reserved_framebuffer", given.platform.framebuffer_bytes);
    line("kernel_image", given.platform.kernel_runtime_bytes);
    line(
        "usb_dma",
        usb::is_active().then(|| usb::dma_pool_size(bootargs)),
    );
    line("heap_total", heap.initialized.then_some(heap.total_bytes));
    line("model_weights", given.weights);
    line("kv_cache", given.kv_cache);
    line("scratch", given.scratch);
    line("web_buffers", given.web_buffers);
    // Held by someone else now: better unknown than waited for.
    let files = files.try_borrow();
    let memory = files.as_ref().ok().map(|f| {
        use file_share::Volume;
        f.volume.memory.info()
    });
    line("files_budget", memory.as_ref().map(|i| i.total));
    line(
        "files_used",
        memory.as_ref().map(|i| i.total.saturating_sub(i.free)),
    );
    // A boot without a disk has none, which is a number.
    line("usb_disk", files.as_ref().ok().map(|f| f.disk_bytes()));
    line("heap_free", heap.initialized.then_some(heap.free_bytes));
    line(
        "heap_largest_free_block",
        heap.initialized.then_some(heap.largest_free_block),
    );
}
